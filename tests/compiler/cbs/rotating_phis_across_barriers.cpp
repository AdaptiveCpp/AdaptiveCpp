// RUN: %acpp %s -o %t --acpp-targets=omp --acpp-use-accelerated-cpu
// RUN: %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=omp --acpp-use-accelerated-cpu -O
// RUN: %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic -O
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s

// Three uniform indices rotate in a loop with a barrier (like the plane indices of a 3D stencil).
// They are used only before the barrier, so their sole uses in the subcfg of the loop's backedge
// are the latch values of the header PHIs. Whatever the order of these PHIs in the loop header,
// at least one of them has its user after it; it must still be stored when the loop is entered.

#include <cstdlib>
#include <iostream>
#include <vector>

#include <sycl/sycl.hpp>

int main(int argc, char **argv) {
  constexpr int local_size = 64;
  constexpr int num_groups = 16;
  // runtime trip count, so the loop is not unrolled
  const int iters = argc > 1 ? std::atoi(argv[1]) : 6;

  sycl::queue queue;
  std::vector<int> in(local_size * num_groups * (iters + 1));
  for (std::size_t i = 0; i < in.size(); ++i)
    in[i] = static_cast<int>(i % 7);
  std::vector<int> out(local_size * num_groups);

  {
    sycl::buffer<int, 1> in_buf{in.data(), in.size()};
    sycl::buffer<int, 1> out_buf{out.data(), out.size()};
    queue.submit([&](sycl::handler &cgh) {
      using namespace sycl::access;
      auto in_acc = in_buf.get_access<mode::read>(cgh);
      auto out_acc = out_buf.get_access<mode::discard_write>(cgh);
      auto scratch = sycl::local_accessor<int, 1>{3 * local_size, cgh};

      cgh.parallel_for<class rotating_phis>(
          sycl::nd_range<1>{local_size * num_groups, local_size},
          [=](sycl::nd_item<1> item) noexcept {
            const int lid = item.get_local_id(0);
            const int base = item.get_group(0) * local_size * (iters + 1);
            int p = 0, c = 1, n = 2, t, acc = 0;
            scratch[p * local_size + lid] = in_acc[base + lid];
            scratch[c * local_size + lid] = in_acc[base + local_size + lid];
            item.barrier();
            for (int i = 2; i <= iters; ++i) {
              // plane n is written while planes p and c (written before the last barrier) are read
              scratch[n * local_size + lid] = in_acc[base + i * local_size + lid];
              acc += scratch[p * local_size + lid] * 10 +
                     scratch[c * local_size + (lid + 1) % local_size];
              item.barrier();
              t = p; p = c; c = n; n = t;
            }
            out_acc[item.get_global_id(0)] = acc;
          });
    });
  }

  int wrong = 0;
  for (int g = 0; g < num_groups; ++g)
    for (int lid = 0; lid < local_size; ++lid) {
      const int base = g * local_size * (iters + 1);
      int acc = 0;
      for (int i = 2; i <= iters; ++i)
        acc += in[base + (i - 2) * local_size + lid] * 10 +
               in[base + (i - 1) * local_size + (lid + 1) % local_size];
      wrong += out[g * local_size + lid] != acc;
    }
  // CHECK: wrong: 0
  std::cout << "wrong: " << wrong << "\n";
}
