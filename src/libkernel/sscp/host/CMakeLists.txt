if(WITH_LLVM_TO_HOST)
  set(HOST_LIBKERNEL_BITCODE_SOURCES
    assert.cpp
    atomic.cpp
    barrier.cpp
    core.cpp
    integer.cpp
    half.cpp
    math.cpp
    native.cpp
    shuffle.cpp
    print.cpp
    relational.cpp
    localmem.cpp
    subgroup.cpp
    reduction.cpp
    broadcast.cpp
    scan_inclusive.cpp
    scan_exclusive.cpp
    collpredicate.cpp)

  set(HOST_BUILTINS_SYSROOT "")
  set(HOST_BUILTINS_TRIPLE "")
  if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    set(HOST_BUILTINS_SYSROOT --sysroot=${CMAKE_ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64/sysroot)
    set(HOST_BUILTINS_TRIPLE ${ANDROID_LLVM_TRIPLE})
  elseif(CMAKE_CROSSCOMPILING)
    # This bitcode is linked into kernels JIT-compiled on the target, so it
    # must be built for the target, not for the machine running the build.
    # CMAKE_CXX_COMPILER_TARGET is only set for clang-style toolchains; fall
    # back to CMAKE_LIBRARY_ARCHITECTURE (e.g. Debian/Ubuntu GCC cross
    # toolchains) before requiring ACPP_HOST_BUILTINS_TRIPLE explicitly.
    set(_default_host_builtins_triple "${CMAKE_CXX_COMPILER_TARGET}")
    if(NOT _default_host_builtins_triple)
      set(_default_host_builtins_triple "${CMAKE_LIBRARY_ARCHITECTURE}")
    endif()
    set(ACPP_HOST_BUILTINS_TRIPLE "${_default_host_builtins_triple}" CACHE STRING
      "Target triple for the SSCP host builtins bitcode when cross-compiling")
    if(NOT ACPP_HOST_BUILTINS_TRIPLE)
      message(WARNING "Cross-compiling without CMAKE_CXX_COMPILER_TARGET, "
        "CMAKE_LIBRARY_ARCHITECTURE, or ACPP_HOST_BUILTINS_TRIPLE: the SSCP "
        "host builtins bitcode is built for the default target of "
        "${ACPP_BITCODE_CLANG}, which is only correct if build and target "
        "machine share the same architecture.")
    endif()
    set(HOST_BUILTINS_TRIPLE ${ACPP_HOST_BUILTINS_TRIPLE})
    # Apple builds already pass -isysroot (see ../CMakeLists.txt).
    if(CMAKE_SYSROOT AND NOT APPLE)
      set(HOST_BUILTINS_SYSROOT --sysroot=${CMAKE_SYSROOT})
    endif()
  endif()

  libkernel_generate_bitcode_target(
      TARGETNAME host
      TRIPLE ${HOST_BUILTINS_TRIPLE}
      SOURCES ${HOST_LIBKERNEL_BITCODE_SOURCES}
      ADDITIONAL_ARGS -fno-math-errno -ffp-contract=fast ${HOST_BUILTINS_SYSROOT})

  libkernel_generate_bitcode_target(
      TARGETNAME host-fast
      TRIPLE ${HOST_BUILTINS_TRIPLE}
      SOURCES ${HOST_LIBKERNEL_BITCODE_SOURCES}
      ADDITIONAL_ARGS -ffast-math ${HOST_BUILTINS_SYSROOT})
endif()
