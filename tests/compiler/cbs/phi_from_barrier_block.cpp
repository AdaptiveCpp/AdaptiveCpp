// RUN: %acpp %s -o %t --acpp-targets=omp --acpp-use-accelerated-cpu
// RUN: %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=omp --acpp-use-accelerated-cpu -O
// RUN: %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic -O
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s

// A barrier is the last statement of a (uniform) if. After barrier canonicalization the barrier
// block is "barrier; br merge", so the PHI for `a` in the merge block takes its value from the
// barrier block, which is in no subcfg. The value must still be stored before the barrier.

#include <cstdlib>
#include <iostream>
#include <vector>

#include <sycl/sycl.hpp>

int main(int argc, char **argv) {
  constexpr int local_size = 64;
  constexpr int num_groups = 16;
  constexpr int n = local_size * num_groups;
  // runtime value, the same for all work-items
  const int flag = argc > 1 ? std::atoi(argv[1]) : 1;

  sycl::queue queue;
  std::vector<int> in(n), out(n);
  for (int i = 0; i < n; ++i)
    in[i] = i % 13;

  {
    sycl::buffer<int, 1> in_buf{in.data(), in.size()};
    sycl::buffer<int, 1> out_buf{out.data(), out.size()};
    queue.submit([&](sycl::handler &cgh) {
      using namespace sycl::access;
      auto in_acc = in_buf.get_access<mode::read>(cgh);
      auto out_acc = out_buf.get_access<mode::discard_write>(cgh);
      auto scratch = sycl::local_accessor<int, 1>{local_size, cgh};
      cgh.parallel_for<class phi_from_barrier>(
          sycl::nd_range<1>{n, local_size}, [=](sycl::nd_item<1> item) noexcept {
            const int lid = item.get_local_id(0);
            const int gid = item.get_global_id(0);
            int a;
            if (flag) {
              scratch[lid] = in_acc[gid];
              a = in_acc[gid] * 3 + 1;
              item.barrier();
            } else {
              a = in_acc[gid] - 1;
            }
            out_acc[gid] = a * 1000 + (flag ? scratch[(lid + 1) % local_size] : 0);
          });
    });
  }

  int wrong = 0;
  for (int g = 0; g < num_groups; ++g)
    for (int lid = 0; lid < local_size; ++lid) {
      const int gid = g * local_size + lid;
      const int a = flag ? in[gid] * 3 + 1 : in[gid] - 1;
      const int s = flag ? in[g * local_size + (lid + 1) % local_size] : 0;
      wrong += out[gid] != a * 1000 + s;
    }
  // CHECK: wrong: 0
  std::cout << "wrong: " << wrong << "\n";
}
