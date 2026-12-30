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

// This pass re-folds two-level GEP chains produced by LLVM's instcombine pass
// back into a single typed GEP before the IR is handed to clspv.
//
// Background
// ----------
// LLVM O3's instcombine canonicalises `ptr[n - k]` (where k is a positive
// constant) into a byte-granularity two-GEP chain:
//
//   %inner = getelementptr T,  ptr %base, i64 %n        ; past-end pointer
//   %outer = getelementptr i8, ptr %inner, i64 -(k*sizeof(T))
//
// This form is valid LLVM IR (it avoids the `inbounds` UB that would arise
// from a single `getelementptr inbounds T, ptr %base, i64 (%n-k)` when n==0),
// but clspv --physical-storage-buffers miscompiles it (clspv issue #1292):
// seeing an i8 source-element type, clspv infers 'char' as the pointee type
// and emits four separate byte-wide OpLoads instead of one word-wide OpLoad,
// which produces wrong results or a device crash on Vulkan.
//
// The fold is valid when the constant byte offset of the outer GEP is an exact
// multiple of sizeof(T), which instcombine guarantees for this specific pattern.

#include "hipSYCL/compiler/llvm-to-backend/clspv/FoldChainedGEPsPass.hpp"

#include <llvm/ADT/MapVector.h>
#include <llvm/ADT/SmallSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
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

// With the bits, so that what is assumed for few of them does not prove more
using VisitedValues =
    llvm::SmallSet<std::pair<const llvm::Value *, unsigned>, 8>;

/// Whether V is a multiple of 2^Bits, assuming it for the values in Visited.
/// Unlike computeKnownBits(), this follows a phi through selects and adds.
static bool isMultiple(const llvm::Value *V, unsigned Bits,
                       const llvm::DataLayout &DL, VisitedValues &Visited) {
  if (!Visited.insert({V, Bits}).second ||
      llvm::computeKnownBits(V, DL).countMinTrailingZeros() >= Bits)
    return true;
  auto Check = [&](const llvm::Value *Op) {
    return isMultiple(Op, Bits, DL, Visited);
  };
  if (auto *Phi = llvm::dyn_cast<llvm::PHINode>(V))
    return llvm::all_of(Phi->incoming_values(), Check);
  if (auto *Select = llvm::dyn_cast<llvm::SelectInst>(V))
    return Check(Select->getTrueValue()) && Check(Select->getFalseValue());
  if (llvm::isa<llvm::SExtInst, llvm::ZExtInst, llvm::TruncInst>(V))
    return Check(llvm::cast<llvm::CastInst>(V)->getOperand(0));
  auto *Op = llvm::dyn_cast<llvm::BinaryOperator>(V);
  if (Op && Op->getOpcode() == llvm::Instruction::Add)
    return Check(Op->getOperand(0)) && Check(Op->getOperand(1));
  if (Op && Op->getOpcode() == llvm::Instruction::Mul) {
    // A constant scale is on the right, and provides its own trailing zeros
    if (auto *Scale = llvm::dyn_cast<llvm::ConstantInt>(Op->getOperand(1)))
      Bits -= std::min(Bits, Scale->getValue().countr_zero());
    return isMultiple(Op->getOperand(0), Bits, DL, Visited);
  }
  return false;
}

/// Whether Offset, that GEP adds to an aligned pointer, is a multiple of Bytes.
static bool isAligned(llvm::GetElementPtrInst *GEP, const llvm::Value *Offset,
                      uint64_t Bytes, const llvm::DataLayout &DL) {
  VisitedValues Visited;
  if (isMultiple(Offset, llvm::Log2_64(Bytes), DL, Visited))
    return true;
  return !GEP->use_empty() && llvm::all_of(GEP->users(), [&](auto *U) {
    return llvm::getLoadStorePointerOperand(U) == GEP &&
           llvm::getLoadStoreAlignment(U).value() >= Bytes;
  });
}

/// Try to fold a two-level GEP chain:
///   outer = getelementptr i8, ptr inner, i64 C   (C = constant byte offset)
///   inner = getelementptr T,  ptr base,  i64 n
/// into:
///   combined = getelementptr T, ptr base, i64 (n + C/sizeof(T))
///
/// Returns the new GEP on success, nullptr if the pattern does not match or
/// the fold is not safe.
static llvm::GetElementPtrInst *
tryFoldChainedGEP(llvm::GetElementPtrInst *Outer, const llvm::DataLayout &DL) {
  // The outer GEP must be a single-index byte-granularity GEP.
  if (!Outer->getSourceElementType()->isIntegerTy(8))
    return nullptr;
  if (Outer->getNumIndices() != 1)
    return nullptr;

  auto *ByteOffsetCI =
      llvm::dyn_cast<llvm::ConstantInt>(Outer->getOperand(1));
  if (!ByteOffsetCI)
    return nullptr;
  int64_t ByteOffset = ByteOffsetCI->getSExtValue();

  // The pointer operand of the outer GEP must itself be a single-index GEP
  // on a concrete element type (the inner GEP).
  auto *Inner =
      llvm::dyn_cast<llvm::GetElementPtrInst>(Outer->getPointerOperand());
  if (!Inner)
    return nullptr;
  if (Inner->getNumIndices() != 1)
    return nullptr;

  llvm::Type *ElemTy = Inner->getSourceElementType();
  if (ElemTy->isVoidTy() || !ElemTy->isSized())
    return nullptr;

  llvm::TypeSize ElemTSz = DL.getTypeAllocSize(ElemTy);
  if (ElemTSz.isScalable() || ElemTSz.getFixedValue() == 0)
    return nullptr;

  int64_t ElemBytes = static_cast<int64_t>(ElemTSz.getFixedValue());

  // The fold is lossless only when ByteOffset is an exact multiple of the
  // element size. (instcombine guarantees this for its specific transform.)
  if (ByteOffset % ElemBytes != 0)
    return nullptr;

  int64_t IndexDelta = ByteOffset / ElemBytes; // may be negative

  // Build the combined GEP immediately before the outer GEP so that
  // dominance is maintained for the base pointer and original index.
  llvm::IRBuilder<> Builder(Outer);
  llvm::Value *OrigIndex = Inner->getOperand(1);

  llvm::Value *NewIndex;
  if (IndexDelta == 0) {
    NewIndex = OrigIndex;
  } else {
    llvm::Type *IdxTy = OrigIndex->getType();
    NewIndex =
        Builder.CreateAdd(OrigIndex,
                          llvm::ConstantInt::get(IdxTy,
                                                 static_cast<uint64_t>(IndexDelta),
                                                 /*isSigned=*/true),
                          "gep.fold.idx");
  }

  llvm::Value *NewGEPVal = Builder.CreateGEP(ElemTy, Inner->getPointerOperand(),
                                             {NewIndex}, Outer->getName());
  auto *NewGEP = llvm::cast<llvm::GetElementPtrInst>(NewGEPVal);

  // Only mark the combined GEP as inbounds when both source GEPs were inbounds.
  // A negative byte offset means the outer GEP is not inbounds (it accesses
  // memory before the inner pointer), so this is a conservative approach.
  if (Inner->isInBounds() && Outer->isInBounds())
    NewGEP->setIsInBounds(true);

  return NewGEP;
}

/// Rewrite any chain of GEPs into the global array that holds local memory:
///   gep [4 x T], (gep S, (gep i8, ptr addrspace(3) @array, C), i64 n), 0, i64 m
/// as one index in elements of the array:
///   gep i32, ptr addrspace(3) @array, i64 (C/4 + n*sizeof(S)/4 + m*sizeof(T)/4)
///
/// Local accessors are slices of that array. When their element type is not the
/// array's, clspv drops indices from such chains, e.g. for float.
static llvm::Value *tryFlattenLocalMemoryGEP(llvm::GetElementPtrInst *GEP,
                                             const llvm::DataLayout &DL) {
  if (GEP->getPointerAddressSpace() != LocalAddrSpace ||
      GEP->getType()->isVectorTy())
    return nullptr;

#if LLVM_VERSION_MAJOR < 20
  llvm::MapVector<llvm::Value *, llvm::APInt> Scales;
#else
  llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> Scales;
#endif
  llvm::Type *IdxTy = DL.getIndexType(GEP->getType());
  llvm::APInt Offset(IdxTy->getIntegerBitWidth(), 0);
  llvm::Value *Base = GEP;
  while (auto *Op = llvm::dyn_cast<llvm::GEPOperator>(Base)) {
    if (!Op->collectOffset(DL, Offset.getBitWidth(), Scales, Offset))
      return nullptr;
    Base = Op->getPointerOperand();
  }
  auto *Array = llvm::dyn_cast<llvm::GlobalVariable>(Base);
  if (!Array || !Array->getValueType()->isArrayTy())
    return nullptr;
  llvm::Type *ElemTy = Array->getValueType()->getArrayElementType();
  if (!ElemTy->isIntegerTy())
    return nullptr;

  // GEP indices advance by the alloc size, e.g. 4 bytes for <3 x i8>
  int64_t ElemBytes = DL.getTypeAllocSize(ElemTy).getFixedValue();
  // clspv needs the exact type for accesses smaller than the array's elements
  for (auto *U : GEP->users()) {
    if (llvm::getLoadStorePointerOperand(U) != GEP)
      continue;
    llvm::Type *AccessTy = llvm::getLoadStoreType(U);
    llvm::TypeSize AccessSize = DL.getTypeAllocSize(AccessTy);
    if (AccessSize.isScalable() || AccessSize.isZero())
      return nullptr;
    if (static_cast<int64_t>(AccessSize.getFixedValue()) < ElemBytes) {
      ElemTy = AccessTy;
      ElemBytes = AccessSize.getFixedValue();
    }
  }

  llvm::IRBuilder<> Builder(GEP);
  auto Const = [&](int64_t X) {
    return llvm::ConstantInt::getSigned(IdxTy, X);
  };
  llvm::Value *Index = Const(0);
  llvm::Value *Bytes = Const(0); // sum of what is not in whole elements
  auto Add = [&](llvm::Value *V, int64_t Scale) {
    llvm::Value *&Sum = Scale % ElemBytes == 0 ? Index : Bytes;
    if (Scale % ElemBytes == 0)
      Scale /= ElemBytes;
    Sum = Builder.CreateAdd(Sum, Builder.CreateMul(V, Const(Scale)));
  };
  Add(Const(1), Offset.getSExtValue());
  for (auto &[V, Scale] : Scales)
    Add(Builder.CreateSExtOrTrunc(V, IdxTy), Scale.getSExtValue());
  if (Bytes != Const(0)) {
    if (!llvm::isPowerOf2_64(ElemBytes) ||
        !isAligned(GEP, Bytes, ElemBytes, DL)) {
      llvm::RecursivelyDeleteTriviallyDeadInstructions(Index);
      llvm::RecursivelyDeleteTriviallyDeadInstructions(Bytes);
      return nullptr;
    }
    Index = Builder.CreateAdd(
        Index, Builder.CreateAShr(Bytes, llvm::Log2_64(ElemBytes)));
  }
  return Builder.CreateGEP(ElemTy, Array, {Index}, GEP->getName());
}

} // namespace

llvm::PreservedAnalyses
FoldChainedGEPsPass::run(llvm::Function &F,
                         llvm::FunctionAnalysisManager &) {
  const llvm::DataLayout &DL = F.getParent()->getDataLayout();

  // Collect GEPs to fold first to avoid iterator invalidation.
  llvm::SmallVector<llvm::GetElementPtrInst *, 16> OuterGEPs;
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(&I))
        OuterGEPs.push_back(GEP);
    }
  }

  llvm::SmallVector<llvm::GetElementPtrInst *, 16> ToErase;
  bool Changed = false;

  for (auto *Outer : OuterGEPs) {
    // Skip if already erased (e.g. was an inner GEP of a previous fold).
    if (!Outer->getParent())
      continue;

    // Remember the inner GEP before we replace Outer (so we can check if
    // it becomes dead after the replacement).
    auto *InnerGEP =
        llvm::dyn_cast<llvm::GetElementPtrInst>(Outer->getPointerOperand());

    llvm::Value *NewGEP = tryFlattenLocalMemoryGEP(Outer, DL);
    if (!NewGEP)
      NewGEP = tryFoldChainedGEP(Outer, DL);
    if (!NewGEP)
      continue;

    Outer->replaceAllUsesWith(NewGEP);
    ToErase.push_back(Outer);

    // If the inner GEP is now dead (Outer was its only user), schedule removal.
    if (InnerGEP && InnerGEP->use_empty())
      ToErase.push_back(InnerGEP);

    Changed = true;
  }

  // Erase in reverse order so that a use is removed before its def when both
  // Outer (use of Inner) and Inner are in ToErase.
  for (auto It = ToErase.rbegin(); It != ToErase.rend(); ++It) {
    auto *I = *It;
    if (I->getParent() && I->use_empty())
      I->eraseFromParent();
  }

  return Changed ? llvm::PreservedAnalyses::none()
                 : llvm::PreservedAnalyses::all();
}

} // namespace compiler
} // namespace hipsycl
