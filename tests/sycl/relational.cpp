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

#include "sycl_test_suite.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>

BOOST_FIXTURE_TEST_SUITE(rel_tests, reset_device_fixture)

// list of types classified as "genfloat" in the SYCL standard
using rel_test_genfloats = boost::mp11::mp_list<
  float,
  // vec<T,1> is not genfloat according to SYCL 2020. It's unclear
  // if this is an oversight or intentional.
  // sycl::vec<float, 1>
  sycl::vec<float, 2>,
  sycl::vec<float, 3>,
  sycl::vec<float, 4>,
  sycl::vec<float, 8>,
  sycl::vec<float, 16>,
  double,
  // sycl::vec<double, 1>,
  sycl::vec<double, 2>,
  sycl::vec<double, 3>,
  sycl::vec<double, 4>,
  sycl::vec<double, 8>,
  sycl::vec<double, 16>>;

// list of types classified as "genints" in the SYCL standard (excluding deprecated overload 2)
template<typename DT, typename Dim>
using make_rel_genint = std::conditional_t<
  std::is_same_v<DT, bool>,
  sycl::marray<bool, Dim::value>,
  sycl::vec<DT, Dim::value>>;
using rel_test_genints = boost::mp11::mp_product<
  make_rel_genint,
  boost::mp11::mp_list<bool, std::int8_t, std::int16_t, std::int32_t, std::int64_t>,
  boost::mp11::mp_list<
    std::integral_constant<int, 2>,
    std::integral_constant<int, 3>,
    std::integral_constant<int, 4>,
    std::integral_constant<int, 8>,
    std::integral_constant<int, 16>>>;

namespace {

  template<typename DT, int D>
  using vec = sycl::vec<DT, D>;

  template<typename DT, std::size_t D>
  using marray = sycl::marray<DT, D>;

  // utility type traits for generic testing

  template<typename T>
  struct vector_length {
    static constexpr int value = 0;
  };
  template<typename DT, int D>
  struct vector_length<vec<DT, D>> {
    static constexpr int value = D;
  };
  template<typename DT, std::size_t D>
  struct vector_length<marray<DT, D>> {
    static constexpr int value = D;
  };
  template<typename T>
  constexpr int vector_length_v = vector_length<T>::value;

  template<typename T>
  struct vector_elem {
    using type = T;
  };
  template<typename DT, int D>
  struct vector_elem<vec<DT, D>> {
    using type = DT;
  };
  template<typename DT, std::size_t D>
  struct vector_elem<marray<DT, D>> {
    using type = DT;
  };
  template<typename T>
  using vector_elem_t = typename vector_elem<T>::type;

  // utility functions for generic testing

  template<typename DT, int D>
  auto get_subvector(const vec<DT, 16> &v) {
    if constexpr(D==0) {
      return v.template swizzle<0>();
    } else if constexpr(D==1) {
      return vec<DT, 1>{v.template swizzle<0>()};
    } else if constexpr(D==2) {
      return vec<DT, 2>{v.template swizzle<0,1>()};
    } else if constexpr(D==3) {
      return vec<DT, 3>{v.template swizzle<0,1,2>()};
    } else if constexpr(D==4) {
      return vec<DT, 4>{v.template swizzle<0,1,2,3>()};
    } else if constexpr(D==8) {
      return vec<DT, 8>{v.template swizzle<0,1,2,3,4,5,6,7>()};
    } else if constexpr(D==16) {
      return v;
    }
  }

  template<typename TargetT>
  auto get_subdata(const vec<vector_elem_t<TargetT>, 16> &v) {
    constexpr int D = vector_length_v<TargetT>;
    using DT = vector_elem_t<TargetT>;
    if constexpr (sycl::detail::is_marray_v<TargetT>) {
      marray<DT, D> res{};
      for (int i = 0; i < D; ++i) {
        res[i] = v[i];
      }
      return res;
    } else {
      return get_subvector<DT, D>(v);
    }
  }

  template<typename T>
  auto comp(T v, size_t idx) {
    assert(idx == 0);
    return v;
  }
  template<typename DT, int D>
  auto comp(vec<DT, D> v, size_t idx) {
    assert(idx < D);
    return v[idx];
  }
  template<typename DT, std::size_t D>
  auto comp(marray<DT, D> v, size_t idx) {
    assert(idx < D);
    return v[idx];
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(rel_genfloat_unary, T,
                              rel_test_genfloats) {

  constexpr int D = vector_length_v<T>;
  using DT = vector_elem_t<T>;

  namespace s = sycl;

  using OutType = s::detail::builtin_input_boollike_t<T>;
  using BoolType = s::detail::builtin_input_element_t<OutType>;

  constexpr int FUN_COUNT = 5;

  // build inputs and allocate outputs

  s::queue queue;
  SKIP_IF_MOLTENVK(queue.get_device())

  if constexpr(std::is_same_v<DT, double>) {
    if (!queue.get_device().has(sycl::aspect::fp64)) {
      BOOST_TEST_MESSAGE("Skipping test for double since device has no fp64 support");
      return;
    }
  }
  s::buffer<T> in{{1}};
  s::buffer<OutType> out{{FUN_COUNT}};
  {
    auto inputs  = in.get_host_access();
    auto outputs = out.get_host_access();
    s::vec<DT, 16> v{NAN, INFINITY, INFINITY - INFINITY,
		     0.0, 0.0/0.0, 1.0/0.0, sqrt(-1),
		     std::numeric_limits<float>::min(),
		     std::numeric_limits<float>::denorm_min(),
		     std::numeric_limits<double>::min(),
		     std::numeric_limits<double>::denorm_min(),
		     -1.0, 17.0, -4.0, -2.0, 3.0};
    inputs[0] = get_subdata<T>(v);
    for(int i = 0; i < FUN_COUNT; ++i) {
      outputs[i] = OutType{BoolType{0}};
    }
  }

  // run functions

  queue.submit([&](s::handler &cgh) {
    auto inputs  = in.template get_access<s::access::mode::read>(cgh);
    auto outputs = out.template get_access<s::access::mode::write>(cgh);
    cgh.single_task<kernel_name<class rel_unary, D, DT>>([=]() {
      int i = 0;
      outputs[i++] = s::isfinite(inputs[0]);
      outputs[i++] = s::isinf(inputs[0]);
      outputs[i++] = s::isnan(inputs[0]);
#ifndef ACPP_LIBKERNEL_CUDA_NVCXX
      outputs[i++] = s::isnormal(inputs[0]);
#endif
      outputs[i++] = s::signbit(inputs[0]);
    });
  });

  // check results

  {
    auto inputs  = in.get_host_access();
    auto outputs = out.get_host_access();

    for(int c = 0; c < std::max(D,1); ++c) {
      int i = 0;
      BOOST_TEST(comp(outputs[i++], c) == std::isfinite(comp(inputs[0], c)));
      BOOST_TEST(comp(outputs[i++], c) == std::isinf(comp(inputs[0], c)));
      BOOST_TEST(comp(outputs[i++], c) == std::isnan(comp(inputs[0], c)));
#ifndef ACPP_LIBKERNEL_CUDA_NVCXX
      BOOST_TEST(comp(outputs[i++], c) == std::isnormal(comp(inputs[0], c)));
#endif
      BOOST_TEST(comp(outputs[i++], c) == std::signbit(comp(inputs[0], c)));
    }
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(rel_genfloat_binary, T,
                              rel_test_genfloats) {

  constexpr int D = vector_length_v<T>;
  using DT = vector_elem_t<T>;

  namespace s = sycl;

  using OutType = s::detail::builtin_input_boollike_t<T>;
  using BoolType = s::detail::builtin_input_element_t<OutType>;

  constexpr int FUN_COUNT = 9;

  // build inputs and allocate outputs

  s::queue queue;
  SKIP_IF_MOLTENVK(queue.get_device())

  if constexpr(std::is_same_v<DT, double>) {
    if (!queue.get_device().has(sycl::aspect::fp64)) {
      BOOST_TEST_MESSAGE("Skipping test for double since device has no fp64 support");
      return;
    }
  }
  s::buffer<T> in1{{1}};
  s::buffer<T> in2{{1}};
  s::buffer<OutType> out{{FUN_COUNT}};
  {
    auto inputs1  = in1.get_host_access();
	auto inputs2  = in2.get_host_access();
    auto outputs = out.get_host_access();
    s::vec<DT, 16> v1{
      DT(1.0), DT(1.0), DT(2.0), std::numeric_limits<DT>::quiet_NaN(),
      DT(1.0), DT(0.0), std::numeric_limits<DT>::infinity(),
      -std::numeric_limits<DT>::infinity(), DT(0.0), /*std::numeric_limits<DT>::denorm_min()*/ /* metal: denorm == 0 => true, temporary disable input */
      DT(-1.0), DT(17.0), DT(-4.0), DT(-2.0), DT(3.0), DT(5.0), DT(-0.0)
    };
    s::vec<DT, 16> v2{
      DT(1.0), DT(2.0), DT(1.0), DT(1.0),
      std::numeric_limits<DT>::quiet_NaN(), DT(-0.0), std::numeric_limits<DT>::infinity(),
      std::numeric_limits<DT>::infinity(), DT(0.0),
      DT(-4.0), DT(17.0), DT(-1.0), DT(3.0), DT(-2.0), DT(5.0), DT(0.0)
    };
    inputs1[0] = get_subdata<T>(v1);
    inputs2[0] = get_subdata<T>(v2);
    for(int i = 0; i < FUN_COUNT; ++i) {
      outputs[i] = OutType{BoolType{0}};
    }
  }

  // run functions

  queue.submit([&](s::handler &cgh) {
    auto inputs1  = in1.template get_access<s::access::mode::read>(cgh);
	auto inputs2  = in2.template get_access<s::access::mode::read>(cgh);
    auto outputs = out.template get_access<s::access::mode::write>(cgh);
    cgh.single_task<kernel_name<class rel_binary, D, DT>>([=]() {
      int i = 0;
      outputs[i++] = s::isequal(inputs1[0], inputs2[0]);
	  outputs[i++] = s::isnotequal(inputs1[0], inputs2[0]);
      outputs[i++] = s::isgreater(inputs1[0], inputs2[0]);
      outputs[i++] = s::isgreaterequal(inputs1[0], inputs2[0]);
	  outputs[i++] = s::isless(inputs1[0], inputs2[0]);
      outputs[i++] = s::islessequal(inputs1[0], inputs2[0]);
	  outputs[i++] = s::islessgreater(inputs1[0], inputs2[0]);
	  outputs[i++] = s::isordered(inputs1[0], inputs2[0]);
	  outputs[i++] = s::isunordered(inputs1[0], inputs2[0]);
    });
  });

  // check results
  auto host_isequal = [](DT a, DT b) {
    return !std::isnan(a) && !std::isnan(b) && (a == b);
  };
  auto host_isnotequal = [](DT a, DT b) {
    return std::isnan(a) || std::isnan(b) || (a != b);
  };
  auto host_isgreater = [](DT a, DT b) {
    return !std::isnan(a) && !std::isnan(b) && (a > b);
  };
  auto host_isgreaterequal = [](DT a, DT b) {
    return !std::isnan(a) && !std::isnan(b) && (a >= b);
  };
  auto host_isless = [](DT a, DT b) {
    return !std::isnan(a) && !std::isnan(b) && (a < b);
  };
  auto host_islessequal = [](DT a, DT b) {
    return !std::isnan(a) && !std::isnan(b) && (a <= b);
  };
  auto host_islessgreater = [](DT a, DT b) {
    return !std::isnan(a) && !std::isnan(b) && ((a < b) || (a > b));
  };
  auto host_isordered = [](DT a, DT b) {
    return !std::isnan(a) && (a == a) && !std::isnan(b) && (b == b);
  };
  auto host_isunordered = [](DT a, DT b) {
    return std::isnan(a) || std::isnan(b);
  };
  auto postprocess = [](bool a) {
    if constexpr (std::is_scalar_v<T> || s::detail::is_marray_v<T>)
      return a;
    else
      return a ? -1 : 0;
  };
      
  {
    auto inputs1  = in1.get_host_access();
    auto inputs2  = in2.get_host_access();    
    auto outputs = out.get_host_access();

    for(int c = 0; c < std::max(D,1); ++c) {
      int i = 0;
      BOOST_TEST(comp(outputs[i++], c) == postprocess(host_isequal(comp(inputs1[0], c), comp(inputs2[0], c))));
      BOOST_TEST(comp(outputs[i++], c) == postprocess(host_isnotequal(comp(inputs1[0], c), comp(inputs2[0], c))));
      BOOST_TEST(comp(outputs[i++], c) == postprocess(host_isgreater(comp(inputs1[0], c), comp(inputs2[0], c))));
      BOOST_TEST(comp(outputs[i++], c) == postprocess(host_isgreaterequal(comp(inputs1[0], c), comp(inputs2[0], c))));
      BOOST_TEST(comp(outputs[i++], c) == postprocess(host_isless(comp(inputs1[0], c), comp(inputs2[0], c))));
      BOOST_TEST(comp(outputs[i++], c) == postprocess(host_islessequal(comp(inputs1[0], c), comp(inputs2[0], c))));
      BOOST_TEST(comp(outputs[i++], c) == postprocess(host_islessgreater(comp(inputs1[0], c), comp(inputs2[0], c))));
      BOOST_TEST(comp(outputs[i++], c) == postprocess(host_isordered(comp(inputs1[0], c), comp(inputs2[0], c))));
      BOOST_TEST(comp(outputs[i++], c) == postprocess(host_isunordered(comp(inputs1[0], c), comp(inputs2[0], c))));
    }
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(rel_genint_unary_reduction, T, rel_test_genints)
{
    constexpr int D = vector_length_v<T>;
    using DT = vector_elem_t<T>;
    
    namespace s = sycl;
    
    using OutType = std::conditional_t<s::detail::is_marray_v<T>, bool, int>;
    constexpr int FUN_COUNT = 2;
    constexpr int CASE_COUNT = 4;
    
    // build inputs and allocate outputs
    
    s::queue queue;
    
    s::buffer<T> in{{CASE_COUNT}};
    s::buffer<OutType> out{{FUN_COUNT * CASE_COUNT}};
    {
        auto inputs = in.get_host_access();
        auto outputs = out.get_host_access();
        
        s::vec<DT, 16> v1{
            DT(-1), DT(-2), DT(-3), DT(-4),
            DT(-5), DT(-6), DT(-7), DT(-8),
            DT(-9), DT(-10), DT(-11), DT(-12),
            DT(-13), DT(-14), DT(-15), DT(-16)
        };
        s::vec<DT, 16> v2{
            DT(0), DT(1), DT(2), DT(3),
            DT(4), DT(5), DT(6), DT(7),
            DT(8), DT(9), DT(10), DT(11),
            DT(12), DT(13), DT(14), DT(15)
        };
        v2[D - 1] = DT(-1);
        s::vec<DT, 16> v3{
            DT(-1), DT(-2), DT(-3), DT(-4),
            DT(-5), DT(-6), DT(-7), DT(-8),
            DT(-9), DT(-10), DT(-11), DT(-12),
            DT(-13), DT(-14), DT(-15), DT(-16)
        };
        v3[D - 1] = DT(0);
        s::vec<DT, 16> v4{
            DT(0), DT(1), DT(2), DT(3),
            DT(4), DT(5), DT(6), DT(7),
            DT(8), DT(9), DT(10), DT(11),
            DT(12), DT(13), DT(14), DT(15)
        };
        inputs[0] = get_subdata<T>(v1);
        inputs[1] = get_subdata<T>(v2);
        inputs[2] = get_subdata<T>(v3);
        inputs[3] = get_subdata<T>(v4);
        
        for (int i = 0; i < FUN_COUNT * CASE_COUNT; ++i) {
            outputs[i] = OutType{0};
        }
    }
    
    // run functions
    
    queue.submit([&](s::handler &cgh) {
        auto inputs = in.template get_access<s::access::mode::read>(cgh);
        auto outputs = out.template get_access<s::access::mode::write>(cgh);
        cgh.single_task<kernel_name<class rel_unary_reduction, D, DT>>([=]() {
            int i = 0;
            for (int c = 0; c < CASE_COUNT; ++c) {
                outputs[i++] = s::all(inputs[c]);
                outputs[i++] = s::any(inputs[c]);
            }
        });
    });
    
    // check results
    auto to_array = [](const T &x) {
        std::array<DT, D> arr{};
        for (int c = 0; c < D; ++c) {
            arr[c] = comp(x, c);
        }
        return arr;
    };
    auto msb_set = [](DT a) {
        if constexpr (std::is_same_v<DT, bool>) {
            return a;
        } else {
            using UnsignedDT = std::make_unsigned_t<DT>;
            constexpr int num_bits = std::numeric_limits<UnsignedDT>::digits;
            return std::bitset<num_bits>(static_cast<UnsignedDT>(a)).test(num_bits - 1);
        }
    };
    auto host_all = [&](const T &x) {
        auto arr = to_array(x);
        return std::all_of(arr.begin(), arr.end(), msb_set);
    };
    auto host_any = [&](const T &x) {
        auto arr = to_array(x);
        return std::any_of(arr.begin(), arr.end(), msb_set);
    };
    auto postprocess = [](bool a) -> OutType {
        if constexpr (s::detail::is_marray_v<T>)
            return a;
        else
            return a ? 1 : 0;
    };
    
    {
        auto inputs = in.get_host_access();
        auto outputs = out.get_host_access();
        
        int i = 0;
        for (int c = 0; c < CASE_COUNT; ++c) {
            BOOST_TEST(outputs[i++] == postprocess(host_all(inputs[c])));
            BOOST_TEST(outputs[i++] == postprocess(host_any(inputs[c])));
        }
    }
}

BOOST_AUTO_TEST_SUITE_END() // NOTE: Make sure not to add anything below this line
