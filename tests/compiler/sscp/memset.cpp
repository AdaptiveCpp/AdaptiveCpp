// RUN: %acpp %s -o %t --acpp-targets=generic
// RUN: %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic -O3
// RUN: %t | FileCheck %s

#include "common.hpp"
#include <cstring>
#include <iostream>

// Test compiler can handle lowering llvm.memset intrinsics with both
// a compile time known length parameter and a runtime length parameter.

void dynamic_size(sycl::queue q) {
  size_t size = 4; // Passed as argument rather than literal constant
  int *device_ptr = sycl::malloc_device<int>(size, q);
  q.submit([&](sycl::handler &cgh) {
     cgh.single_task([=]() {
       for (size_t i = 0; i < size; i++)
         device_ptr[i] = -1;
     });
   }).wait();

  std::vector<int> out_data(size);
  q.memcpy(out_data.data(), device_ptr, size * sizeof(int)).wait();

  // CHECK: -1
  // CHECK: -1
  // CHECK: -1
  // CHECK: -1
  for (int i = 0; i < size; ++i) {
    std::cout << out_data[i] << std::endl;
  }
  sycl::free(device_ptr, q);
}

void static_size(sycl::queue q) {
  const int size = 4; // Folded into device code as literal constant
  int *device_ptr = sycl::malloc_device<int>(size, q);
  q.submit([&](sycl::handler &cgh) {
     cgh.single_task([=]() {
       for (size_t i = 0; i < size; i++)
         device_ptr[i] = -1;
     });
   }).wait();

  std::vector<int> out_data(size);
  q.memcpy(out_data.data(), device_ptr, size * sizeof(int)).wait();

  // CHECK: -1
  // CHECK: -1
  // CHECK: -1
  // CHECK: -1
  for (int i = 0; i < size; ++i) {
    std::cout << out_data[i] << std::endl;
  }
  sycl::free(device_ptr, q);
}

struct zeros {
  float x = 0.f, y = 0.f;
};

struct minus_ones {
  int x = -1, y = -1, z = -1;
};

// The memset destination is an element of the allocation here, rather than the
// pointer passed to the kernel, so its type is the one of the elements.
template <typename T> void dynamic_size_rows(sycl::queue q, const char *name) {
  constexpr size_t rows = 4;
  size_t size = 4; // Passed as argument rather than literal constant
  T *device_ptr = sycl::malloc_device<T>(rows * size, q);
  q.memset(device_ptr, 1, rows * size * sizeof(T)).wait();
  q.submit([&](sycl::handler &cgh) {
     cgh.parallel_for(sycl::range<1>{rows}, [=](sycl::id<1> row) {
       for (size_t i = 0; i < size; i++)
         device_ptr[size * row[0] + i] = T{};
     });
   }).wait();

  std::vector<T> out_data(rows * size);
  q.memcpy(out_data.data(), device_ptr, rows * size * sizeof(T)).wait();

  const T expected{};
  int wrong = 0;
  for (const T &element : out_data)
    wrong += std::memcmp(&element, &expected, sizeof(T)) != 0;
  std::cout << name << ": " << wrong << " wrong" << std::endl;
  sycl::free(device_ptr, q);
}

int main() {
  sycl::queue q = get_queue();
  dynamic_size(q);
  static_size(q);
  // CHECK: float: 0 wrong
  dynamic_size_rows<float>(q, "float");
  // CHECK: zeros: 0 wrong
  dynamic_size_rows<zeros>(q, "zeros");
  // CHECK: minus_ones: 0 wrong
  dynamic_size_rows<minus_ones>(q, "minus_ones");
  return 0;
}
