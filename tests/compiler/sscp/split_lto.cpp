// RUN: %acpp %s -o %t --acpp-targets=generic -flto=thin
// RUN: %t 2>&1 | FileCheck %s
// RUN: %acpp %s -o %t -O3 --acpp-targets=generic -flto=thin
// RUN: %t 2>&1 | FileCheck %s

// Compiling with -flto=thin emits the 'EnableSplitLTOUnit' module flag, which
// conflicts with the value in clspv's builtin libraries and used to cause
// linking errors (and hangs) in clspv on the Vulkan backend.

#include <iostream>
#include <sycl/sycl.hpp>
#include <vector>

int main() {
  sycl::queue q;
  unsigned int N = 16;
  std::vector<int> data(N, 0);
  {
    sycl::buffer<int> buf(data.data(), sycl::range<1>{N});
    q.submit([&](sycl::handler &cgh) {
      sycl::accessor acc(buf, cgh, sycl::write_only, sycl::no_init);
      cgh.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) {
        acc[i] = static_cast<int>(i[0]) * 2;
      });
    });
  }

  bool ok = true;
  for (int i = 0; i < N; ++i) {
    ok &= (data[i] == i * 2);
  }

  // CHECK-NOT: EnableSplitLTOUnit
  // CHECK: Success
  std::cout << (ok ? "Success" : "Failure") << std::endl;
  return ok ? 0 : 1;
}
