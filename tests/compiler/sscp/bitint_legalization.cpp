// RUN: %acpp %s -o %t --acpp-targets=generic
// RUN: %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic -O3
// RUN: %t | FileCheck %s

// The Vulkan backend hangs on these kernels
// UNSUPPORTED: vulkan || vk

// Non-power-of-two integers need legalization on some backends (e.g. Metal)
// Compare device and host results for the same code
// On Metal i96 is promoted to i128, which only supports bitwise operations,
// shifts by multiples of 32, lshr by any constant and comparisons, so the i96
// cases stick to those

#include <cstdint>
#include <cstring>
#include <iostream>
#include <sycl/sycl.hpp>
#include "common.hpp"

using i48 = _BitInt(48);
using u48 = unsigned _BitInt(48);
using i96 = _BitInt(96);
using u96 = unsigned _BitInt(96);
using u128 = unsigned __int128;
using i128 = __int128;

struct Inputs {
  u96 u96Large;
  u96 u96Small;
  i96 i96Neg;
  i96 i96Pos;
  int32_t i32Neg;
  i48 i48Neg;
  u48 u48Pos;
  int cond;
  int trip;
};

struct Out {
  uint64_t *o;
  int k = 0;
  void put(u128 v) {
    o[k++] = static_cast<uint64_t>(v);
    o[k++] = static_cast<uint64_t>(v >> 64);
  }
  void put(u96 v) { put(static_cast<u128>(v)); }
  void put(i96 v) { put(static_cast<u128>(static_cast<u96>(v))); }
};

// Device allocations only: not every backend supports shared USM
template <class F>
bool run_case(sycl::queue &q, const Inputs &host_in, F f) {
  constexpr int NumOut = 32;
  constexpr int NumMem = 8;

  Inputs *in = sycl::malloc_device<Inputs>(1, q);
  uint32_t *mem = sycl::malloc_device<uint32_t>(NumMem, q);
  uint64_t *out = sycl::malloc_device<uint64_t>(NumOut, q);

  uint32_t host_mem[NumMem];
  uint32_t ref_mem[NumMem];
  uint64_t host_out[NumOut] = {};
  uint64_t ref_out[NumOut] = {};
  for (int i = 0; i < NumMem; ++i)
    host_mem[i] = ref_mem[i] = 0xA5A5A5A5u + i;

  q.memcpy(in, &host_in, sizeof(Inputs));
  q.memcpy(mem, host_mem, sizeof(host_mem));
  q.memcpy(out, host_out, sizeof(host_out));
  q.wait();

  q.parallel_for(sycl::range<1>{1}, [=](sycl::id<1>) {
    f(in, mem, out);
  }).wait();

  q.memcpy(host_mem, mem, sizeof(host_mem));
  q.memcpy(host_out, out, sizeof(host_out));
  q.wait();

  Inputs ref_in = host_in;
  f(&ref_in, ref_mem, ref_out);

  bool ok = std::memcmp(host_out, ref_out, sizeof(ref_out)) == 0 &&
            std::memcmp(host_mem, ref_mem, sizeof(ref_mem)) == 0;

  sycl::free(in, q);
  sycl::free(mem, q);
  sycl::free(out, q);
  return ok;
}

// Avoid short-circuiting: LLVM can merge the three component comparisons
// into one i96 comparison
inline bool vec3_equals(sycl::vec<uint32_t, 3> a, sycl::vec<uint32_t, 3> b) {
  bool eqx = a.x() == b.x();
  bool eqy = a.y() == b.y();
  bool eqz = a.z() == b.z();
  return eqx && eqy && eqz;
}

bool test_vec3_equals(sycl::queue &q) {
  using u32_3 = sycl::vec<uint32_t, 3>;
  constexpr size_t n = 4;
  u32_3 *a = sycl::malloc_device<u32_3>(n, q);
  u32_3 *b = sycl::malloc_device<u32_3>(n, q);
  uint8_t *r = sycl::malloc_device<uint8_t>(n, q);
  u32_3 host_a[n];
  u32_3 host_b[n];
  uint8_t host_r[n] = {};
  for (size_t i = 0; i < n; ++i) {
    host_a[i] = u32_3{1u, 2u, static_cast<uint32_t>(i)};
    host_b[i] = u32_3{1u, 2u, 3u};
  }
  q.memcpy(a, host_a, sizeof(host_a));
  q.memcpy(b, host_b, sizeof(host_b));
  q.wait();

  q.parallel_for(sycl::range<1>{n}, [=](sycl::item<1> it) {
    size_t i = it.get_linear_id();
    r[i] = vec3_equals(a[i], b[i]);
  }).wait();

  q.memcpy(host_r, r, sizeof(host_r)).wait();
  bool ok = host_r[0] == 0 && host_r[1] == 0 && host_r[2] == 0 && host_r[3] == 1;
  sycl::free(a, q);
  sycl::free(b, q);
  sycl::free(r, q);
  return ok;
}

// LLVM keeps a copy of vec<int8_t, 16> and vec<int16_t, 8> in one i128 and of
// marray<bool, 2> in one i16, and reads each element with lshr + trunc. This
// covers trunc i128 -> i8, trunc i128 -> i16 and trunc i16 -> i1 on Metal
template <class T> bool any_negative(T x) {
  for (size_t i = 0; i < T::size(); ++i) {
    if (x[i] < 0) {
      return true;
    }
  }
  return false;
}

template <class T> bool any_true(T x) {
  for (size_t i = 0; i < T::size(); ++i) {
    if (x[i]) {
      return true;
    }
  }
  return false;
}

bool test_vec_trunc(sycl::queue &q) {
  using i8_16 = sycl::vec<int8_t, 16>;
  using i16_8 = sycl::vec<int16_t, 8>;
  using bool_2 = sycl::marray<bool, 2>;
  i8_16 host_v[2];
  i16_8 host_w[2];
  bool_2 host_b[2] = {bool_2{false, false}, bool_2{false, true}};
  uint8_t host_r[6] = {};
  for (int k = 0; k < 16; ++k)
    host_v[0][k] = host_v[1][k] = k;
  host_v[1][5] = -1;
  for (int k = 0; k < 8; ++k)
    host_w[0][k] = host_w[1][k] = k;
  host_w[1][6] = -1;
  i8_16 *v = sycl::malloc_device<i8_16>(2, q);
  i16_8 *w = sycl::malloc_device<i16_8>(2, q);
  bool_2 *b = sycl::malloc_device<bool_2>(2, q);
  uint8_t *r = sycl::malloc_device<uint8_t>(6, q);
  q.memcpy(v, host_v, sizeof(host_v));
  q.memcpy(w, host_w, sizeof(host_w));
  q.memcpy(b, host_b, sizeof(host_b));
  q.wait();

  q.single_task([=]() {
    for (int c = 0; c < 2; ++c) {
      r[c] = any_negative(v[c]);
      r[2 + c] = any_true(b[c]);
      r[4 + c] = any_negative(w[c]);
    }
  }).wait();

  q.memcpy(host_r, r, sizeof(host_r)).wait();
  bool ok = host_r[0] == 0 && host_r[1] == 1 && host_r[2] == 0 &&
            host_r[3] == 1 && host_r[4] == 0 && host_r[5] == 1;
  sycl::free(v, q);
  sycl::free(w, q);
  sycl::free(b, q);
  sycl::free(r, q);
  return ok;
}

int main() {
  sycl::queue q = get_queue();

  Inputs in{};
  in.u96Large = (static_cast<u96>(0xF1234567u) << 64) | 0x89ABCDEF01234567ull;
  in.u96Small = 7;
  in.i96Neg = -(static_cast<i96>(0x1234567u) << 64) - 12345;
  in.i96Pos = 5;
  in.i32Neg = -42;
  in.i48Neg = -1000000;
  in.u48Pos = static_cast<u48>(0xFEDCBA987654ull);
  in.cond = 1;
  in.trip = 10;

  // CHECK: vec3_equals: 1
  std::cout << "vec3_equals: " << test_vec3_equals(q) << std::endl;

  // CHECK: vec_trunc: 1
  std::cout << "vec_trunc: " << test_vec_trunc(q) << std::endl;

  // CHECK: bitwise: 1
  std::cout << "bitwise: " << run_case(q, in, [](const Inputs *in, uint32_t *, uint64_t *o) {
    Out out{o};
    u96 x = in->u96Large, y = in->u96Small;
    out.put(x & y);
    out.put(x | y);
    out.put(x ^ y);
    out.put(~x);
  }) << std::endl;

  // CHECK: shift: 1
  std::cout << "shift: " << run_case(q, in, [](const Inputs *in, uint32_t *, uint64_t *o) {
    Out out{o};
    u96 x = in->u96Large;
    i96 n = in->i96Neg;
    out.put(x << 32);
    out.put(x << 64);
    out.put(x >> 32);
    out.put(x >> 64);
    out.put(n >> 32);
    out.put(n >> 64);
    out.put(x >> 8);
    out.put(x >> 72);
  }) << std::endl;

  // CHECK: compare: 1
  std::cout << "compare: " << run_case(q, in, [](const Inputs *in, uint32_t *, uint64_t *o) {
    i96 x = in->i96Neg, y = in->i96Pos;
    o[0] = x < y;
    o[1] = x >= y;
    o[2] = x > y;
    o[3] = x <= y;
    o[4] = static_cast<u96>(x) < static_cast<u96>(y);
    o[5] = static_cast<u96>(x) >= static_cast<u96>(y);
    o[6] = in->u96Large > in->u96Small;
    o[7] = in->u96Large <= in->u96Small;
    o[8] = x == y;
    o[9] = x != y;
  }) << std::endl;

  // CHECK: extend: 1
  std::cout << "extend: " << run_case(q, in, [](const Inputs *in, uint32_t *, uint64_t *o) {
    Out out{o};
    out.put(static_cast<i96>(in->i32Neg));                   // sext i32 -> i96
    out.put(static_cast<u128>(static_cast<i128>(in->i96Neg))); // sext i96 -> i128
    out.put(static_cast<u128>(in->u96Large));                    // zext i96 -> i128
    out.put(static_cast<i96>(in->i48Neg));                   // sext i48 -> i96
    out.put(static_cast<u96>(in->u48Pos));                   // zext i48 -> i96
    o[out.k++] = static_cast<uint64_t>(static_cast<int64_t>(in->i48Neg)); // sext i48 -> i64
    o[out.k++] = static_cast<uint64_t>(static_cast<i48>(in->i96Neg));       // trunc i96 -> i48
  }) << std::endl;

  // CHECK: select: 1
  std::cout << "select: " << run_case(q, in, [](const Inputs *in, uint32_t *, uint64_t *o) {
    Out out{o};
    i96 x = in->i96Neg ^ in->i96Pos, y = in->i96Neg | in->i96Pos;
    out.put(in->cond ? x : y);
    out.put(!in->cond ? x : y);
  }) << std::endl;

  // CHECK: loop: 1
  std::cout << "loop: " << run_case(q, in, [](const Inputs *in, uint32_t *, uint64_t *o) {
    Out out{o};
    u96 acc = in->u96Large;
    for (int i = 0; i < in->trip; ++i) {
      acc = (acc << 32) ^ (acc >> 64) ^ static_cast<u96>(i);
    }
    out.put(acc);
  }) << std::endl;

  // An aligned i96 load/store must not touch mem[3].
  // CHECK: load_store_i96: 1
  std::cout << "load_store_i96: " << run_case(q, in, [](const Inputs *in, uint32_t *mem, uint64_t *o) {
    u96 x = 0;
    __builtin_memcpy(&x, mem, 12);
    x = ~x ^ in->u96Small;
    __builtin_memcpy(mem, &x, 12);
    Out{o}.put(x);
  }) << std::endl;

  // An aligned i48 load/store must preserve the upper half of mem[1].
  // CHECK: load_store_i48: 1
  std::cout << "load_store_i48: " << run_case(q, in, [](const Inputs *in, uint32_t *mem, uint64_t *o) {
    u48 x = 0;
    __builtin_memcpy(&x, mem, 6);
    x = x * 3 + in->u48Pos;
    __builtin_memcpy(mem, &x, 6);
    o[0] = static_cast<uint64_t>(x);
  }) << std::endl;
}
