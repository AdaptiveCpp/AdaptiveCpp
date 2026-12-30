/*
 * This file is part of AdaptiveCpp, an implementation of SYCL and C++ standard
 * parallelism for CPUs and GPUs.
 *
 * Copyright The AdaptiveCpp Contributors
 *
 * AdaptiveCpp is released under the BSD 2-Clause "Simplified" License.
 * See file LICENSE in the project root for full license details.
 */
// SPDX-License-Identifier: BSD-2-Clause

#include "hipSYCL/compiler/llvm-to-backend/clspv/LocalPointersToOffsetsPass.hpp"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/Utils/Local.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Transforms/Utils/Local.h>

namespace hipsycl {
namespace compiler {

namespace {

constexpr unsigned LocalAddrSpace = 3;

class LocalPointersToOffsets {
public:
  explicit LocalPointersToOffsets(llvm::Function &F)
      : F(F), DL(F.getParent()->getDataLayout()) {}

  bool run() {
    llvm::SmallVector<llvm::Instruction *, 16> Work;
    bool Changed = false;
    for (auto &BB : F)
      for (auto &I : BB) {
        for (auto &Op : I.operands())
          if (auto *C = llvm::dyn_cast<llvm::ConstantExpr>(Op)) {
            Op = foldAddresses(C);
            Changed |= Op != C;
          }
        if (llvm::isa<llvm::PHINode, llvm::SelectInst>(I)
                ? I.getType()->isPointerTy()
                : llvm::isa<llvm::ICmpInst, llvm::PtrToIntInst>(I) &&
                      I.getOperand(0)->getType()->isPointerTy())
          Work.push_back(&I);
      }

    llvm::SmallVector<llvm::WeakTrackingVH, 16> Dead;
    // New pointers that stand for null for some values of their offset
    llvm::SmallVector<std::pair<llvm::Value *, llvm::Value *>, 4> Nullable;
    for (auto *I : Work) {
      bool HasNull = false;
      llvm::GlobalVariable *Array = findArray(I, &HasNull);
      if (!Array)
        continue;
      llvm::IRBuilder<> Builder(I);
      llvm::Value *New;
      if (auto *Cmp = llvm::dyn_cast<llvm::ICmpInst>(I)) {
        New = Builder.CreateICmp(Cmp->getPredicate(),
                                 getAddress(Builder, Cmp->getOperand(0)),
                                 getAddress(Builder, Cmp->getOperand(1)));
      } else if (llvm::isa<llvm::PtrToIntInst>(I)) {
        New = Builder.CreateZExtOrTrunc(getAddress(Builder, I->getOperand(0)),
                                        I->getType());
      } else {
        llvm::Value *Offset = getOffset(I);
        Builder.SetInsertPoint(I->getParent(),
                               llvm::isa<llvm::PHINode>(I)
                                   ? I->getParent()->getFirstInsertionPt()
                                   : I->getIterator());
        New = Builder.CreateAddrSpaceCast(
            Builder.CreateGEP(Builder.getInt8Ty(), Array, {Offset}),
            I->getType());
        if (HasNull)
          Nullable.push_back({New, Offset});
      }
      Replacements.push_back({I, New});
    }

    // Only now, since getOffset() looks at the original instructions
    for (auto &[Old, New] : Replacements) {
      for (auto &Op : Old->operands())
        if (llvm::isa<llvm::Instruction>(Op))
          Dead.push_back(Op.get());
      Old->replaceAllUsesWith(New);
      New->takeName(Old);
    }
    for (auto &[Old, New] : Replacements)
      Old->dropAllReferences();
    for (auto &[Old, New] : Replacements)
      Old->eraseFromParent();
    // Only now that the uses by the replaced instructions are gone
    for (auto &[Pointer, Offset] : Nullable)
      restoreNull(Pointer, Offset);
    llvm::RecursivelyDeleteTriviallyDeadInstructionsPermissive(Dead);
    return Changed || !Replacements.empty();
  }

private:
  static llvm::Value *getCastOperand(llvm::Value *V) {
    auto *Op = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(V);
    return Op ? Op->getPointerOperand() : nullptr;
  }

  static bool isNull(const llvm::Value *V) {
    return llvm::isa<llvm::ConstantPointerNull>(V->stripPointerCasts());
  }

  /// Whether U lets the pointer be observed by code that is not rewritten here.
  /// Builtins only access it, and must not get a select of pointers.
  static bool isEscape(const llvm::Use &U) {
    auto *User = U.getUser();
    if (llvm::isa<llvm::StoreInst>(User))
      return U.getOperandNo() == 0;
    if (auto *Call = llvm::dyn_cast<llvm::CallBase>(User)) {
      auto *Callee = Call->getCalledFunction();
      return !Callee || !Callee->isDeclaration();
    }
    return llvm::isa<llvm::ReturnInst, llvm::InsertValueInst,
                     llvm::InsertElementInst>(User);
  }

  /// Where Pointer escapes, gives null again for the offset that stands for it.
  static void restoreNull(llvm::Value *Pointer, llvm::Value *Offset) {
    llvm::SmallVector<llvm::Use *, 4> Escapes;
    for (auto &U : Pointer->uses())
      if (isEscape(U))
        Escapes.push_back(&U);
    for (auto *U : Escapes) {
      llvm::IRBuilder<> Builder(llvm::cast<llvm::Instruction>(U->getUser()));
      llvm::Value *IsNull = Builder.CreateICmpEQ(
          Offset,
          llvm::ConstantInt::getSigned(Offset->getType(), -ArrayAddress));
      // In the local address space: the casts are removed later
      llvm::Value *Local = getCastOperand(Pointer);
      if (!Local)
        Local = Pointer;
      U->set(Builder.CreateAddrSpaceCast(
          Builder.CreateSelect(
              IsNull, llvm::Constant::getNullValue(Local->getType()), Local),
          Pointer->getType()));
    }
  }

  /// Computes the ptrtoint of local pointers in the constant expression C.
  llvm::Constant *foldAddresses(llvm::Constant *C) {
    auto *Expr = llvm::dyn_cast<llvm::ConstantExpr>(C);
    if (!Expr)
      return C;
    if (Expr->getOpcode() == llvm::Instruction::PtrToInt && findArray(Expr)) {
      llvm::IRBuilder<> Builder(F.getContext());
      return llvm::cast<llvm::Constant>(Builder.CreateZExtOrTrunc(
          getAddress(Builder, Expr->getOperand(0)), Expr->getType()));
    }
    llvm::SmallVector<llvm::Constant *, 4> Operands;
    for (auto &Op : Expr->operands())
      Operands.push_back(foldAddresses(llvm::cast<llvm::Constant>(Op)));
    return Expr->getWithOperands(Operands);
  }

  /// The array that every pointer I is computed from points into, or nullptr
  /// if there is not exactly one. Sets HasNull if one of them can be null.
  static llvm::GlobalVariable *findArray(llvm::User *I,
                                         bool *HasNull = nullptr) {
    llvm::GlobalVariable *Array = nullptr;
    llvm::SmallPtrSet<llvm::Value *, 8> Visited;
    llvm::SmallVector<llvm::Value *, 8> Pointers;
    if (llvm::isa<llvm::PHINode, llvm::SelectInst>(I))
      Pointers.push_back(I);
    else
      Pointers.append(I->op_begin(), I->op_end());
    while (!Pointers.empty()) {
      llvm::Value *V = Pointers.pop_back_val();
      if (isNull(V)) {
        if (HasNull)
          *HasNull = true;
        continue;
      }
      if (!Visited.insert(V).second || llvm::isa<llvm::UndefValue>(V))
        continue;
      if (!V->getType()->isPointerTy()) // e.g. a vector of pointers
        return nullptr;
      if (auto *GEP = llvm::dyn_cast<llvm::GEPOperator>(V)) {
        Pointers.push_back(GEP->getPointerOperand());
      } else if (auto *Operand = getCastOperand(V)) {
        Pointers.push_back(Operand);
      } else if (auto *Phi = llvm::dyn_cast<llvm::PHINode>(V)) {
        Pointers.append(Phi->op_begin(), Phi->op_end());
      } else if (auto *Select = llvm::dyn_cast<llvm::SelectInst>(V)) {
        Pointers.push_back(Select->getTrueValue());
        Pointers.push_back(Select->getFalseValue());
      } else if (auto *GV = llvm::dyn_cast<llvm::GlobalVariable>(V);
                 GV && GV->getAddressSpace() == LocalAddrSpace &&
                 (!Array || GV == Array)) {
        Array = GV;
      } else {
        return nullptr;
      }
    }
    return Array;
  }

  /// Offset of V in its array, in bytes. Requires findArray() to succeed.
  llvm::Value *getOffset(llvm::Value *V) {
    llvm::Type *IdxTy = DL.getIndexType(V->getType());
    if (llvm::isa<llvm::GlobalVariable>(V))
      return llvm::ConstantInt::get(IdxTy, 0);
    if (isNull(V)) // so that its address is 0
      return llvm::ConstantInt::getSigned(IdxTy, -ArrayAddress);
    if (llvm::isa<llvm::UndefValue>(V))
      return llvm::UndefValue::get(IdxTy);
    if (llvm::Value *Operand = getCastOperand(V))
      return getOffset(Operand);
    if (llvm::Value *Known = Offsets.lookup(V))
      return Known;

    llvm::Value *Offset;
    if (auto *Phi = llvm::dyn_cast<llvm::PHINode>(V)) {
      auto *NewPhi =
          llvm::IRBuilder<>(Phi).CreatePHI(IdxTy, Phi->getNumIncomingValues());
      Offsets[V] = NewPhi; // before the incoming values, which may use it
      for (unsigned I = 0; I < Phi->getNumIncomingValues(); ++I)
        NewPhi->addIncoming(getOffset(Phi->getIncomingValue(I)),
                            Phi->getIncomingBlock(I));
      return NewPhi;
    }
    if (auto *Select = llvm::dyn_cast<llvm::SelectInst>(V)) {
      llvm::Value *True = getOffset(Select->getTrueValue());
      llvm::Value *False = getOffset(Select->getFalseValue());
      Offset = llvm::IRBuilder<>(Select).CreateSelect(Select->getCondition(),
                                                      True, False);
    } else {
      auto *GEP = llvm::cast<llvm::GEPOperator>(V);
      llvm::Value *Base = getOffset(GEP->getPointerOperand());
      llvm::IRBuilder<> Builder(F.getContext());
      if (auto *I = llvm::dyn_cast<llvm::Instruction>(V))
        Builder.SetInsertPoint(I);
      Offset = Builder.CreateAdd(Base, llvm::emitGEPOffset(&Builder, DL, GEP));
    }
    return Offsets[V] = Offset;
  }

  llvm::Value *getAddress(llvm::IRBuilder<> &Builder, llvm::Value *V) {
    llvm::Value *Offset = getOffset(V);
    return Builder.CreateAdd(
        Offset, llvm::ConstantInt::get(Offset->getType(), ArrayAddress));
  }

  // Local memory has no address in Vulkan. Any aligned value that is not null
  // will do, the address cannot be converted back to a pointer.
  static constexpr int64_t ArrayAddress = int64_t{1} << 60;

  llvm::Function &F;
  const llvm::DataLayout &DL;
  llvm::DenseMap<llvm::Value *, llvm::Value *> Offsets;
  llvm::SmallVector<std::pair<llvm::Instruction *, llvm::Value *>, 16>
      Replacements;
};

} // namespace

llvm::PreservedAnalyses
LocalPointersToOffsetsPass::run(llvm::Function &F,
                                llvm::FunctionAnalysisManager &) {
  return LocalPointersToOffsets(F).run() ? llvm::PreservedAnalyses::none()
                                         : llvm::PreservedAnalyses::all();
}

} // namespace compiler
} // namespace hipsycl
