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
#pragma once

#include <llvm/IR/PassManager.h>

namespace hipsycl {
namespace compiler {

/// Replaces the pointers into the global array that holds local memory which
/// are chosen at run time (phi, select), and what observes their address (icmp,
/// ptrtoint), by computations on byte offsets into the array:
///
///   %p = phi ptr addrspace(3) [ @array, %entry ], [ %p.next, %loop ]
///
/// becomes
///
///   %o = phi i64 [ 0, %entry ], [ %o.next, %loop ]
///   %p = getelementptr i8, ptr addrspace(3) @array, i64 %o
///
/// This is required because clspv generates invalid SPIR-V for such pointers.
class LocalPointersToOffsetsPass
    : public llvm::PassInfoMixin<LocalPointersToOffsetsPass> {
public:
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &FAM);
};

} // namespace compiler
} // namespace hipsycl
