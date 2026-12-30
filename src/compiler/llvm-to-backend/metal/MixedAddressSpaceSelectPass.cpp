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
#include "hipSYCL/compiler/llvm-to-backend/metal/MixedAddressSpaceSelectPass.hpp"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/ValueMapper.h>

using namespace llvm;

namespace hipsycl {
namespace compiler {

namespace {

constexpr unsigned UnknownAS = ~0u - 1;
constexpr unsigned WildAS = ~0u; // null: compatible with everything

// Cheap, local deduction of the physical address space of a pointer value.
unsigned deduceAS(const Value *V, unsigned Depth = 0) {
  if (Depth > 16 || !V->getType()->isPointerTy())
    return UnknownAS;
  if (isa<ConstantPointerNull>(V) || isa<UndefValue>(V))
    return WildAS;
  if (unsigned AS = V->getType()->getPointerAddressSpace())
    return AS;
  if (isa<AllocaInst>(V))
    return 5;
  if (auto *ASC = dyn_cast<AddrSpaceCastInst>(V))
    return deduceAS(ASC->getPointerOperand(), Depth + 1);
  if (auto *GEP = dyn_cast<GetElementPtrInst>(V))
    return deduceAS(GEP->getPointerOperand(), Depth + 1);
  if (auto *BC = dyn_cast<BitCastInst>(V))
    return deduceAS(BC->getOperand(0), Depth + 1);
  if (auto *Sel = dyn_cast<SelectInst>(V)) {
    unsigned T = deduceAS(Sel->getTrueValue(), Depth + 1);
    unsigned F = deduceAS(Sel->getFalseValue(), Depth + 1);
    if (T == WildAS) return F;
    if (F == WildAS) return T;
    return T == F ? T : UnknownAS;
  }
  return UnknownAS;
}

SelectInst *findMixedSelect(Function &F) {
  for (BasicBlock &BB : F) {
    for (Instruction &I : BB) {
      auto *Sel = dyn_cast<SelectInst>(&I);
      if (!Sel || !Sel->getType()->isPointerTy())
        continue;
      unsigned T = deduceAS(Sel->getTrueValue());
      unsigned F2 = deduceAS(Sel->getFalseValue());
      if (T == UnknownAS || F2 == UnknownAS || T == WildAS || F2 == WildAS)
        continue;
      if (T != F2)
        return Sel;
    }
  }
  return nullptr;
}

void cloneDominatedRegion(BasicBlock *Tail, ValueToValueMapTy &VMap) {
  Function &F = *Tail->getParent();
  DominatorTree DT(F);
  SmallVector<BasicBlock *, 16> Region;
  SmallPtrSet<BasicBlock *, 16> RegionSet;
  for (BasicBlock &BB : F) {
    if (DT.dominates(Tail, &BB)) {
      Region.push_back(&BB);
      RegionSet.insert(&BB);
    }
  }

  SmallVector<BasicBlock *, 16> Clones;
  for (BasicBlock *BB : Region) {
    BasicBlock *C = CloneBasicBlock(BB, VMap, ".acpp.as", &F);
    VMap[BB] = C;
    Clones.push_back(C);
  }
  for (BasicBlock *C : Clones)
    for (Instruction &I : *C)
      RemapInstruction(&I, VMap, RF_NoModuleLevelChanges | RF_IgnoreMissingLocals);

  // Frontier phis get an incoming edge from the clone as well.
  for (BasicBlock *BB : Region) {
    BasicBlock *CBB = cast<BasicBlock>(VMap[BB]);
    for (BasicBlock *Succ : successors(BB)) {
      if (RegionSet.count(Succ))
        continue;
      for (PHINode &Phi : Succ->phis()) {
        Value *V = Phi.getIncomingValueForBlock(BB);
        auto It = VMap.find(V);
        Phi.addIncoming(It != VMap.end() ? static_cast<Value *>(It->second) : V, CBB);
      }
    }
  }

}

bool versionOnSelect(Function &F, SelectInst *Sel) {
  Value *Cond = Sel->getCondition();
  Value *TrueV = Sel->getTrueValue();
  Value *FalseV = Sel->getFalseValue();

  BasicBlock *Head = Sel->getParent();
  BasicBlock *Tail = Head->splitBasicBlock(Sel->getIterator(), "acpp.as.tail");
  // The splitBasicBlock above created `br Tail` at the end of Head.

  ValueToValueMapTy VMap;
  cloneDominatedRegion(Tail, VMap);

  auto *SelClone = cast<SelectInst>(VMap[Sel]);
  BasicBlock *CTail = cast<BasicBlock>(VMap[Tail]);

  SelClone->replaceAllUsesWith(FalseV);
  SelClone->eraseFromParent();
  Sel->replaceAllUsesWith(TrueV);
  Sel->eraseFromParent();

  Head->getTerminator()->eraseFromParent();
  BranchInst::Create(Tail, CTail, Cond, Head);
  return true;
}

// Limit PHI versioning to a two-way branch selected by kernel arguments.
// Every lane takes the same branch, including when the cloned suffix
// contains a barrier. A branch on a lane ID or a memory load is left alone.
bool isUniformKernelExpression(const Value *V, unsigned Depth = 0) {
  if (Depth > 8 || !V->getType()->isIntOrIntVectorTy())
    return false;
  if (isa<ConstantInt>(V) || isa<Argument>(V))
    return true;
  if (const auto *Compare = dyn_cast<ICmpInst>(V))
    return isUniformKernelExpression(Compare->getOperand(0), Depth + 1) &&
           isUniformKernelExpression(Compare->getOperand(1), Depth + 1);
  return false;
}

BranchInst *getUniformDiamondBranch(PHINode &Phi) {
  auto *Join = Phi.getParent();
  auto *A = Phi.getIncomingBlock(0);
  auto *B = Phi.getIncomingBlock(1);
  auto *Branch = dyn_cast<BranchInst>(A->getTerminator());
  auto *Other = dyn_cast<BranchInst>(B->getTerminator());
  if (!Branch || !Other || A == B)
    return nullptr;
  if (!Branch->isConditional())
    std::swap(Branch, Other);
  if (Branch->isConditional() && !Other->isConditional()) {
    // One side of the branch jumps directly to the join.
    if (Other->getSuccessor(0) != Join)
      return nullptr;
    if (!llvm::is_contained(successors(Branch), Join) ||
        !llvm::is_contained(successors(Branch), Other->getParent()))
      return nullptr;
    return Branch;
  }
  if (Branch->isConditional() || Other->isConditional() ||
      Branch->getSuccessor(0) != Join || Other->getSuccessor(0) != Join)
    return nullptr;
  // Both sides consist of one block.
  auto *Entry = A->getSinglePredecessor();
  if (!Entry || Entry != B->getSinglePredecessor())
    return nullptr;
  auto *EntryBranch = dyn_cast<BranchInst>(Entry->getTerminator());
  return EntryBranch && EntryBranch->isConditional() ? EntryBranch : nullptr;
}

bool versionUniformMixedPhi(Function &F) {
  for (auto &BB : F) {
    for (auto &Phi : BB.phis()) {
      if (!Phi.getType()->isPointerTy() || Phi.getNumIncomingValues() != 2)
        continue;
      unsigned A = deduceAS(Phi.getIncomingValue(0));
      unsigned B = deduceAS(Phi.getIncomingValue(1));
      if (A == B || A == UnknownAS || B == UnknownAS || A == WildAS ||
          B == WildAS)
        continue;
      auto *Branch = getUniformDiamondBranch(Phi);
      if (!Branch || !isUniformKernelExpression(Branch->getCondition()))
        continue;

      auto *Join = Phi.getParent();
      auto *First = Phi.getIncomingBlock(0);
      auto *Second = Phi.getIncomingBlock(1);
      DominatorTree DT(F);
      if (DT.dominates(Join, First) || DT.dominates(Join, Second))
        continue;

      ValueToValueMapTy VMap;
      cloneDominatedRegion(Join, VMap);
      auto *Clone = cast<BasicBlock>(VMap[Join]);
      for (auto &OriginalPhi : Join->phis()) {
        auto *ClonedPhi = cast<PHINode>(VMap[&OriginalPhi]);
        OriginalPhi.removeIncomingValue(Second, false);
        ClonedPhi->removeIncomingValue(First, false);
      }
      auto *Terminator = Second->getTerminator();
      for (unsigned I = 0; I < Terminator->getNumSuccessors(); ++I)
        if (Terminator->getSuccessor(I) == Join)
          Terminator->setSuccessor(I, Clone);

      auto *ClonedMixedPhi = cast<PHINode>(VMap[&Phi]);
      ClonedMixedPhi->replaceAllUsesWith(ClonedMixedPhi->getIncomingValue(0));
      ClonedMixedPhi->eraseFromParent();
      Phi.replaceAllUsesWith(Phi.getIncomingValue(0));
      Phi.eraseFromParent();
      return true;
    }
  }
  return false;
}

} // namespace

PreservedAnalyses MixedAddressSpaceSelectPass::run(Function &F, FunctionAnalysisManager &FAM) {
  bool Changed = false;
  const bool IsKernel = llvm::is_contained(KernelNames, F.getName().str());
  // Each transformation duplicates code, so bound the number of iterations.
  for (unsigned Iter = 0; Iter < 8; ++Iter) {
    if (SelectInst *Sel = findMixedSelect(F)) {
      Changed |= versionOnSelect(F, Sel);
    } else if (IsKernel && versionUniformMixedPhi(F)) {
      Changed = true;
    } else {
      break;
    }
  }
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

} // namespace compiler
} // namespace hipsycl
