// REQUIRES: metal
// RUN: %acpp %s -o %t --acpp-targets=generic -O2
// RUN: %t 0 | FileCheck %s --check-prefix=LOCAL
// RUN: %t 1 | FileCheck %s --check-prefix=GLOBAL

#include <sycl/sycl.hpp>

#include <array>
#include <cstdlib>
#include <iostream>

int main(int argc, char **argv) {
  const int use_global = argc > 1 ? std::atoi(argv[1]) : 0;
  sycl::queue q;
  constexpr std::size_t width = 64;
  auto *global = sycl::malloc_device<float>(width, q);
  auto *out = sycl::malloc_shared<float>(width, q);
  q.fill(global, -1.0f, width).wait_and_throw();

  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> local(width, h);
    h.parallel_for(sycl::nd_range<1>(width, width), [=](sycl::nd_item<1> item) {
      const auto lane = item.get_local_id(0);
      // A kernel argument makes this choice uniform across the work-group.
      float *buffer = use_global ? global : &local[0];
      buffer[lane] = static_cast<float>(lane);
      sycl::group_barrier(item.get_group());
      out[lane] = buffer[width - 1 - lane];
    });
  }).wait_and_throw();

  std::array<float, width> global_contents{};
  q.copy(global, global_contents.data(), width).wait_and_throw();
  std::size_t matches = 0;
  for (std::size_t i = 0; i < width; ++i) {
    const float expected_global = use_global ? static_cast<float>(i) : -1.0f;
    if (out[i] == static_cast<float>(width - 1 - i) &&
        global_contents[i] == expected_global)
      ++matches;
  }

  // LOCAL: local: 64/64
  // GLOBAL: global: 64/64
  std::cout << (use_global ? "global" : "local") << ": " << matches << '/'
            << width << '\n';
  sycl::free(global, q);
  sycl::free(out, q);
  return matches == width ? 0 : 1;
}
