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
#ifndef HIPSYCL_LLVM_TO_BACKEND_UTILS_HPP
#define HIPSYCL_LLVM_TO_BACKEND_UTILS_HPP

#include <atomic>
#include <optional>
#include <sstream>
#include <array>

#include "hipSYCL/compiler/llvm-to-backend/LLVMToBackend.hpp"
#include "hipSYCL/common/debug.hpp"
#include "hipSYCL/common/filesystem.hpp"
#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/Attributes.h>
#include <llvm/ADT/SmallSet.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/Support/Casting.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/User.h>
#include <llvm/IR/Argument.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Passes/PassBuilder.h>

#if LLVM_VERSION_MAJOR < 16
#include <llvm/ADT/Optional.h>
#endif

namespace hipsycl {
namespace compiler {

template<class F>
class AtScopeExit {
public:
  AtScopeExit(F&& f)
  : Handler(f) {}

  ~AtScopeExit() {Handler();}
private:
  std::function<void()> Handler;
};

struct PassHandler {
  llvm::PassBuilder* PassBuilder;
  llvm::ModuleAnalysisManager* ModuleAnalysisManager;
};

inline llvm::Error loadModuleFromString(const std::string &LLVMIR, llvm::LLVMContext &ctx,
                                        std::unique_ptr<llvm::Module> &out) {

  auto buff = llvm::MemoryBuffer::getMemBuffer(LLVMIR, "", false);
  auto BC = llvm::parseBitcodeFile(*buff.get(), ctx);

  if(auto err = BC.takeError()) {
    return err;
  }

  out = std::move(BC.get());

  return llvm::Error::success();
}

template<class F>
inline auto withPassBuilder(F&& handler) {
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

  return handler(PB, LAM, FAM, CGAM, MAM);
}

template<class F>
inline auto withPassBuilderAndMAM(F&& handler) {
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

  return handler(PB, MAM);
}


class KernelFunctionParameterRewriter {
public:
  // Attribute that should be attached to by-value
  // pointer function arguments
  enum class ByValueArgAttribute {
    ByVal, ByRef
  };

  /// \param Attr Whether by-value arguments that are passed as pointers
  /// should have byval or byref attribute. Note: At least one of them
  /// must already be present.
  /// \param DesiredByValueArgAddressSpace Address space that pointers
  /// to by-value arguments should have
  /// \param DesiredPointerAddressSpace Address space that actual pointers
  /// should have
  /// \param WrapPointers If true, wrap pointer arguments in their own byval/byref
  /// struct. This can be used to hide the pointer from the runtime backend, which
  /// may be desirable if it does overzealous pointer validation (e.g. level zero)
  KernelFunctionParameterRewriter(ByValueArgAttribute Attr, unsigned DesiredByValueArgAddressSpace,
                                  unsigned DesiredPointerAddressSpace, bool WrapPointers = false)
      : Attr{Attr}, ByValueArgAddressSpace{DesiredByValueArgAddressSpace},
        PointerAddressSpace{DesiredPointerAddressSpace}, WrapPointers{WrapPointers} {}

  void run(llvm::Module &M, const std::vector<std::string> &KernelNames,
           llvm::ModuleAnalysisManager &MAM) {
    for(auto KernelName : KernelNames) {
      if(auto* F = M.getFunction(KernelName)) {
        run(M, F);
      }
    }
    MAM.invalidate(M, llvm::PreservedAnalyses::none());
  }

  void run(llvm::Module& M, llvm::Function* F) {
    auto* OldFType = F->getFunctionType();
    std::string FunctionName = F->getName().str();
    F->setName(FunctionName+"_PreKernelParameterRewriting");
    F->setLinkage(llvm::GlobalValue::InternalLinkage);

    llvm::SmallVector<llvm::Type*, 8> Params;
    // If pointer wrapping is enabled, maps the parameter index
    // to the generated pointer wrapper type, if available.
    llvm::SmallDenseMap<int, llvm::Type*> WrapperTypes;

    for(int i = 0; i < OldFType->getNumParams(); ++i){
      llvm::Type* CurrentParamType = OldFType->getParamType(i);

      if(llvm::PointerType* PT = llvm::dyn_cast<llvm::PointerType>(CurrentParamType)) {
        bool HasByRefAttr = F->hasParamAttribute(i, llvm::Attribute::ByRef);
        bool HasByValAttr = F->hasParamAttribute(i, llvm::Attribute::ByVal);

        llvm::Type* NewT = nullptr;

        if(!HasByRefAttr && !HasByValAttr) {
          // Regular pointer
          if(shouldWrapPointer(*F, i)) {
            llvm::Type* WrapperType;
            NewT = getWrappedGlobalPointerType(M, PT, WrapperType);
            WrapperTypes[i] = WrapperType;
          } else {
#if LLVM_VERSION_MAJOR < 17
            NewT = llvm::PointerType::getWithSamePointeeType(PT, PointerAddressSpace);
#else
            NewT = llvm::PointerType::get(PT->getContext(), PointerAddressSpace);
#endif
          }
        } else {
          // ByVal or ByRef - this probably means that
          // some struct is passed into the kernel by value.
          // (the attribute will be handled later)
#if LLVM_VERSION_MAJOR < 17
          NewT = llvm::PointerType::getWithSamePointeeType(PT, ByValueArgAddressSpace);
#else
          NewT = llvm::PointerType::get(PT->getContext(), ByValueArgAddressSpace);
#endif
        }
        Params.push_back(NewT);
      
      } else {
        Params.push_back(CurrentParamType);
      }
    }


    llvm::FunctionType *FType = llvm::FunctionType::get(F->getReturnType(), Params, false);
    if (auto *NewF = llvm::dyn_cast<llvm::Function>(
            M.getOrInsertFunction(FunctionName, FType, F->getAttributes()).getCallee())) {

      // Fix ByVal and ByRef attributes (different backends require different
      // attributes for kernel arguments)
      for(int i = 0; i < NewF->getFunctionType()->getNumParams(); ++i) {
        bool HasByRefAttr = NewF->hasParamAttribute(i, llvm::Attribute::ByRef);
        bool HasByValAttr = NewF->hasParamAttribute(i, llvm::Attribute::ByVal);
        // If byval/byref are present, ensure the right one is set
        if(HasByRefAttr || HasByValAttr) {
          llvm::Attribute::AttrKind PresentAttr =
              HasByRefAttr ? llvm::Attribute::ByRef : llvm::Attribute::ByVal;
          if(PresentAttr != getDesiredByValueArgAttribute()) {
            llvm::Type* ValT = F->getParamAttribute(i, PresentAttr).getValueAsType();
            assert(ValT);

            NewF->removeParamAttr(i, PresentAttr);
            addByValueArgAttribute(M, *NewF, i, ValT);          
          }
        // Otherwise we might be dealing with a pointer that needs to be wrapped in
        // a by-value struct
        } else if (WrapperTypes.find(i) != WrapperTypes.end()) {
          llvm::Type* WrapperT = WrapperTypes[i];
          addByValueArgAttribute(M, *NewF, i, WrapperT);
        }
      }

      // Now create function call to old function
      llvm::BasicBlock *BB =
          llvm::BasicBlock::Create(M.getContext(), "", NewF);
      llvm::SmallVector<llvm::Value*, 8> CallArgs;

      for(int i = 0; i < Params.size(); ++i) {
        // By default, just pass in the function argument ...
        llvm::Value* CallArg = NewF->getArg(i);
        // ... but if pointers are involved, we may have to insert additional
        // instructions, such as address space casts.
        if (llvm::PointerType *NewPT =
                llvm::dyn_cast<llvm::PointerType>(NewF->getArg(i)->getType())) {
          assert(llvm::isa<llvm::PointerType>(F->getArg(i)->getType()));
          llvm::PointerType *OldPT = llvm::dyn_cast<llvm::PointerType>(F->getArg(i)->getType());

          // Check if this is a wrapped pointer
          auto it = WrapperTypes.find(i);
          if(it != WrapperTypes.end()) {
            llvm::Type* WrapperType = it->second;
            // Wrapped pointer, so we need an additional getelementptr(ptr,0,0) instruction.
            auto Zero = llvm::ConstantInt::get(llvm::Type::getInt32Ty(M.getContext()), 0);
            llvm::SmallVector<llvm::Value*> GEPIndices{Zero, Zero};
            auto *GEPInst = llvm::GetElementPtrInst::CreateInBounds(
              WrapperType, NewF->getArg(i), llvm::ArrayRef<llvm::Value *>{GEPIndices}, "", BB);
            
            
            auto* WrappedTy = GEPInst->getResultElementType();
            auto* LoadInst = new llvm::LoadInst{WrappedTy, GEPInst, "", BB};

            auto* WrappedPointerTy = llvm::dyn_cast<llvm::PointerType>(WrappedTy);
            if(WrappedPointerTy && (WrappedPointerTy->getAddressSpace() != OldPT->getAddressSpace())) {
              auto *ASCastInst = new llvm::AddrSpaceCastInst{LoadInst, OldPT, "", BB};
              CallArg = ASCastInst;
            } else {
              CallArg = LoadInst;
            }
            
          } else {
            // We are dealing with a USM pointer
            if (NewPT->getAddressSpace() != OldPT->getAddressSpace()) {
              auto *ASCastInst = new llvm::AddrSpaceCastInst{NewF->getArg(i), OldPT, "", BB};
              CallArg = ASCastInst;
            }
            // The else branch is unnecessary, because by default we just
            // pass in the original function argument.
          }
        } 
        
        CallArgs.push_back(CallArg);
      }
  
      assert(CallArgs.size() == F->getFunctionType()->getNumParams());
      for(int i = 0; i < CallArgs.size(); ++i) {
        assert(CallArgs[i]->getType() == F->getFunctionType()->getParamType(i));
      }

      llvm::CallInst::Create(llvm::FunctionCallee(F), CallArgs, "", BB);
      llvm::ReturnInst::Create(M.getContext(), BB);

      if(!F->hasFnAttribute(llvm::Attribute::AlwaysInline))
        F->addFnAttr(llvm::Attribute::AlwaysInline);
    }
  }
private:

  bool shouldWrapPointer(llvm::Function& F, int Param) {
    bool HasByRefAttr = F.hasParamAttribute(Param, llvm::Attribute::ByRef);
    bool HasByValAttr = F.hasParamAttribute(Param, llvm::Attribute::ByVal);
    if(!HasByRefAttr && !HasByValAttr) {
      if(F.getFunctionType()->getParamType(Param)->isPointerTy()) {
        return WrapPointers;
      }
    }
    return false;
  }


  llvm::Attribute::AttrKind getDesiredByValueArgAttribute() const {
    return (Attr == ByValueArgAttribute::ByRef) ? llvm::Attribute::ByRef : llvm::Attribute::ByVal;
  }

  void addByValueArgAttribute(llvm::Module &M, llvm::Function &F, int i, llvm::Type *ValT) const {
    if (getDesiredByValueArgAttribute() == llvm::Attribute::ByRef)
      F.addParamAttr(i, llvm::Attribute::getWithByRefType(M.getContext(), ValT));
    else
      F.addParamAttr(i, llvm::Attribute::getWithByValType(M.getContext(), ValT));
  }

  llvm::Type *getWrappedGlobalPointerType(llvm::Module &M, llvm::PointerType *OriginalPointerType,
                                          llvm::Type *&WrapperType) {
    WrapperType = getWrapperType(M, OriginalPointerType);
#if LLVM_VERSION_MAJOR < 16
    return llvm::PointerType::get(WrapperType, ByValueArgAddressSpace);
#else
    return llvm::PointerType::get(M.getContext(), ByValueArgAddressSpace);
#endif
  }

  llvm::Type *getWrapperType(llvm::Module &M, llvm::PointerType *OriginalPointerType) {
    static std::atomic<std::size_t> WrapperCounter = 0;

    llvm::Type *WrappedType =
#if LLVM_VERSION_MAJOR < 17
        llvm::PointerType::getWithSamePointeeType(OriginalPointerType, PointerAddressSpace);
#else
        llvm::PointerType::get(OriginalPointerType->getContext(), PointerAddressSpace);
#endif
    
    auto it = PointerWrapperTypes.find(WrappedType);
    if(it != PointerWrapperTypes.end())
      return it->second;
    
    std::string Name = "__acpp_sscp_pointer_wrapper." + std::to_string(++WrapperCounter);
    llvm::SmallVector<llvm::Type*> Elements {WrappedType};
    
    llvm::Type* NewType = llvm::StructType::create(M.getContext(), Elements, Name);

    PointerWrapperTypes[WrappedType] = NewType;

    return NewType;
  }

  ByValueArgAttribute Attr;
  unsigned ByValueArgAddressSpace;
  unsigned PointerAddressSpace;
  bool WrapPointers;
  llvm::SmallDenseMap<llvm::Type*, llvm::Type*> PointerWrapperTypes;
};

template<class T>
std::optional<T> getEnvironmentVariable(const std::string& Name) {
  std::string EnvName = Name;
  std::transform(EnvName.begin(), EnvName.end(), EnvName.begin(), ::toupper);

  if(const char* EnvVal = std::getenv(("ACPP_S2_"+EnvName).c_str())) {
    T val;
    std::stringstream sstr{std::string{EnvVal}};
    sstr >> val;
    if (!sstr.fail() && !sstr.bad()) {
      return val;
    }
  }
  return {};
}

template<class T>
T getEnvironmentVariableOrDefault(const std::string& Name,
                                      const T& Default) {
  std::optional<T> v = getEnvironmentVariable<T>(Name);
  if(v.has_value()) {
    return v.value();
  }
  return Default;
}

ACPP_DEFAULT_VISIBILITY std::string getClangPath();
ACPP_DEFAULT_VISIBILITY std::string getLLCPath();
ACPP_DEFAULT_VISIBILITY std::string getLLDPath();
ACPP_DEFAULT_VISIBILITY std::string getOptPath();
ACPP_DEFAULT_VISIBILITY std::string getLibSvmlDir();
ACPP_DEFAULT_VISIBILITY std::string getLibSleefDir();
ACPP_DEFAULT_VISIBILITY std::string getLibAmathDir();
ACPP_DEFAULT_VISIBILITY std::string getLibMvecDir();
ACPP_DEFAULT_VISIBILITY std::string getBitcodePath();
ACPP_DEFAULT_VISIBILITY std::string getRedistPackageBitcodePath(const std::string& backend);
#ifdef _WIN32
std::string getHostCRuntimeImportLibraryPath();
#endif

#if LLVM_VERSION_MAJOR >= 16
ACPP_DEFAULT_VISIBILITY int executeAndWait(
    llvm::StringRef Program,
    llvm::ArrayRef<llvm::StringRef> Args,
    std::optional<llvm::ArrayRef<llvm::StringRef>> Env = std::nullopt,
    llvm::ArrayRef<std::optional<llvm::StringRef>> Redirects = {});
#else
ACPP_DEFAULT_VISIBILITY int executeAndWait(
    llvm::StringRef Program,
    llvm::ArrayRef<llvm::StringRef> Args,
    llvm::Optional<llvm::ArrayRef<llvm::StringRef>> Env = llvm::None,
    llvm::ArrayRef<llvm::Optional<llvm::StringRef>> Redirects = {});
#endif

// Backends expand constant-exponent llvm.powi to fmul chains, but cannot select
// non-constant exponents; remap dynamic-exponent llvm.powi calls to __acpp_sscp_pown_*.
inline void replaceDynamicPowiWithAcppBuiltins(llvm::Module& M) {
  for (auto [Src, Dst] : {std::pair{"llvm.powi.f32.i32", "__acpp_sscp_pown_f32"},
                          std::pair{"llvm.powi.f64.i32", "__acpp_sscp_pown_f64"}}) {
    auto* F = M.getFunction(Src);
    if (!F)
      continue;
    for (llvm::User* U : llvm::make_early_inc_range(F->users())) {
      auto* CI = llvm::dyn_cast<llvm::CallInst>(U);
      if (CI && CI->arg_size() == 2 && !llvm::isa<llvm::ConstantInt>(CI->getArgOperand(1)))
        CI->setCalledFunction(M.getOrInsertFunction(Dst, F->getFunctionType()));
    }
    if (F->use_empty())
      F->eraseFromParent();
  }
}

// Some backends do not correctly lower LLVM intrinsics;
// this function replaces them with acpp builtins.
// This should be done before linking in AdaptiveCpp builtin
// bitcode libraries.
template <int N>
inline void replaceLLVMIntrinsicsWithAcppBuiltins(
    llvm::Module &M, const std::array<std::array<const char *, 2>, N> &IntrinsicReplacementMap) {
  
  for(auto& RM : IntrinsicReplacementMap) {
    if(auto* F = M.getFunction(RM[0])) {
      if(F->use_empty()) {
        F->eraseFromParent();
        continue;
      }
      llvm::Function* Replacement = M.getFunction(RM[1]);

      if(!Replacement) {
        Replacement = llvm::Function::Create(F->getFunctionType(),
                                             llvm::GlobalValue::ExternalLinkage, RM[1], M);
      }
      if(F->getFunctionType() == Replacement->getFunctionType()) {
        F->replaceAllUsesWith(Replacement);
        F->eraseFromParent();
      }
    }
  }
}

inline void replaceLLVMIntrinsicsWithAcppBuiltins(llvm::Module& M) {
  replaceDynamicPowiWithAcppBuiltins(M);

  using IntrinsicMapping = std::array<const char*, 2>;
  static constexpr std::array IntrinsicReplacementMap = {
    IntrinsicMapping{"llvm.pow.f32", "__acpp_sscp_pow_f32"},
    IntrinsicMapping{"llvm.pow.f64", "__acpp_sscp_pow_f64"},
    IntrinsicMapping{"llvm.exp.f32", "__acpp_sscp_exp_f32"},
    IntrinsicMapping{"llvm.exp.f64", "__acpp_sscp_exp_f64"},
    IntrinsicMapping{"llvm.exp2.f32", "__acpp_sscp_exp2_f32"},
    IntrinsicMapping{"llvm.exp2.f64", "__acpp_sscp_exp2_f64"},
    IntrinsicMapping{"llvm.exp10.f32", "__acpp_sscp_exp10_f32"},
    IntrinsicMapping{"llvm.exp10.f64", "__acpp_sscp_exp10_f64"},
    IntrinsicMapping{"llvm.cos.f32", "__acpp_sscp_cos_f32"},
    IntrinsicMapping{"llvm.cos.f64", "__acpp_sscp_cos_f64"},
    IntrinsicMapping{"llvm.sin.f32", "__acpp_sscp_sin_f32"},
    IntrinsicMapping{"llvm.sin.f64", "__acpp_sscp_sin_f64"},
    // tan not fine in LLVM 21
    IntrinsicMapping{"llvm.tan.f32", "__acpp_sscp_tan_f32"},
    IntrinsicMapping{"llvm.tan.f64", "__acpp_sscp_tan_f64"},
    IntrinsicMapping{"llvm.log.f32", "__acpp_sscp_log_f32"},
    IntrinsicMapping{"llvm.log.f64", "__acpp_sscp_log_f64"},
    IntrinsicMapping{"llvm.log2.f32", "__acpp_sscp_log2_f32"},
    IntrinsicMapping{"llvm.log2.f64", "__acpp_sscp_log2_f64"},
    IntrinsicMapping{"llvm.log10.f32", "__acpp_sscp_log10_f32"},
    IntrinsicMapping{"llvm.log10.f64", "__acpp_sscp_log10_f64"},
    // asin and a cos not fine in LLVM 21
    IntrinsicMapping{"llvm.asin.f32", "__acpp_sscp_asin_f32"},
    IntrinsicMapping{"llvm.asin.f64", "__acpp_sscp_asin_f64"},
    IntrinsicMapping{"llvm.acos.f32", "__acpp_sscp_acos_f32"},
    IntrinsicMapping{"llvm.acos.f64", "__acpp_sscp_acos_f64"},
    // atan at least with LLVM 20 needs remapping
    IntrinsicMapping{"llvm.atan.f32", "__acpp_sscp_atan_f32"},
    IntrinsicMapping{"llvm.atan.f64", "__acpp_sscp_atan_f64"},
    // LLVM21 emits sinh, cosh, tanh and atan2 IR directly, remap these
    IntrinsicMapping{"llvm.sinh.f32", "__acpp_sscp_sinh_f32"},
    IntrinsicMapping{"llvm.sinh.f64", "__acpp_sscp_sinh_f64"},
    IntrinsicMapping{"llvm.cosh.f32", "__acpp_sscp_cosh_f32"},
    IntrinsicMapping{"llvm.cosh.f64", "__acpp_sscp_cosh_f64"},
    IntrinsicMapping{"llvm.tanh.f32", "__acpp_sscp_tanh_f32"},
    IntrinsicMapping{"llvm.tanh.f64", "__acpp_sscp_tanh_f64"},
    IntrinsicMapping{"llvm.atan2.f32", "__acpp_sscp_atan2_f32"},
    IntrinsicMapping{"llvm.atan2.f64", "__acpp_sscp_atan2_f64"}
  };

  replaceLLVMIntrinsicsWithAcppBuiltins<IntrinsicReplacementMap.size()>(M, IntrinsicReplacementMap);
}

// llvm.modf returns {fractional part, integral part}, and some backends
// cannot select it. The acpp builtins return the fractional part and
// store the integral part through a pointer.
inline void replaceLLVMModfWithAcppBuiltins(llvm::Module& M) {
  using IntrinsicMapping = std::array<const char*, 2>;
  static constexpr std::array ModfReplacementMap = {
    IntrinsicMapping{"llvm.modf.f32", "__acpp_sscp_modf_f32"},
    IntrinsicMapping{"llvm.modf.f64", "__acpp_sscp_modf_f64"}
  };

  for(auto& RM : ModfReplacementMap) {
    llvm::Function* F = M.getFunction(RM[0]);
    if(!F) {
      continue;
    }
    llvm::Type* FloatTy = F->getFunctionType()->getParamType(0);
    llvm::PointerType* PtrTy = llvm::PointerType::getUnqual(M.getContext());
    llvm::FunctionCallee Replacement = M.getOrInsertFunction(RM[1], FloatTy, FloatTy, PtrTy);

    for(llvm::User* U : llvm::make_early_inc_range(F->users())) {
      auto* CI = llvm::dyn_cast<llvm::CallInst>(U);
      if(!CI) {
        continue;
      }
      llvm::BasicBlock& Entry = CI->getFunction()->getEntryBlock();
      llvm::IRBuilder<> Builder{&Entry, Entry.getFirstInsertionPt()};
      llvm::Value* IntPart = Builder.CreateAlloca(FloatTy);

      Builder.SetInsertPoint(CI);
      llvm::Value* FracPart = Builder.CreateCall(
          Replacement, {CI->getArgOperand(0), Builder.CreateAddrSpaceCast(IntPart, PtrTy)});
      llvm::Value* Result = llvm::PoisonValue::get(CI->getType());
      Result = Builder.CreateInsertValue(Result, FracPart, 0);
      Result = Builder.CreateInsertValue(Result, Builder.CreateLoad(FloatTy, IntPart), 1);

      CI->replaceAllUsesWith(Result);
      CI->eraseFromParent();
    }
  }
}

// Some backends lower frem inexactly (clang emits frem for std::fmod
// with -fno-math-errno). Replace scalar frem with the acpp fmod builtins.
inline void replaceFRemWithAcppBuiltins(llvm::Module& M) {
  llvm::SmallVector<llvm::BinaryOperator*, 8> FRems;
  for(auto& F : M) {
    for(auto& BB : F) {
      for(auto& I : BB) {
        if(auto* BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          if(BO->getOpcode() == llvm::Instruction::FRem &&
             (BO->getType()->isFloatTy() || BO->getType()->isDoubleTy())) {
            FRems.push_back(BO);
          }
        }
      }
    }
  }

  for(auto* BO : FRems) {
    llvm::Type* FloatTy = BO->getType();
    const char* Name = FloatTy->isFloatTy() ? "__acpp_sscp_fmod_f32" : "__acpp_sscp_fmod_f64";
    llvm::FunctionCallee Replacement = M.getOrInsertFunction(Name, FloatTy, FloatTy, FloatTy);

    llvm::IRBuilder<> Builder{BO};
    llvm::Value* Result = Builder.CreateCall(Replacement, {BO->getOperand(0), BO->getOperand(1)});
    BO->replaceAllUsesWith(Result);
    BO->eraseFromParent();
  }
}

}
}

#endif
