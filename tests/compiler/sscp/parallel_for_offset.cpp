// RUN: %acpp %s --acpp-targets=generic -O0 -S -emit-llvm -o %t.ll
// RUN: FileCheck %s --input-file %t.ll --check-prefix=PLAIN
// RUN: FileCheck %s --input-file %t.ll --check-prefix=ABSENT
// RUN: %acpp %s --acpp-targets=generic -O0 -S -emit-llvm -DWITH_OFFSET -o %t.ll
// RUN: FileCheck %s --input-file %t.ll --check-prefix=OFFSET

#include <sycl/sycl.hpp>

// Check the entire module for unwanted wrappers, independently of the order
// in which the plain wrappers appear. A runtime branch instantiates both.
// PLAIN-DAG: basic_parallel_for{{[^_]}}
// PLAIN-DAG: ndrange_parallel_for{{[^_]}}
// ABSENT-NOT: basic_parallel_for_offset
// ABSENT-NOT: ndrange_parallel_for_offset

// An explicit offset can be zero at runtime. Keep both paths available.
// OFFSET-DAG: basic_parallel_for{{[^_]}}
// OFFSET-DAG: basic_parallel_for_offset
// OFFSET-DAG: ndrange_parallel_for{{[^_]}}
// OFFSET-DAG: ndrange_parallel_for_offset

void submit(sycl::handler &cgh, int *out, sycl::id<2> offset) {
  auto kernel = [=](sycl::id<2> i) { out[i[0] * 8 + i[1]] = 42; };
#ifdef WITH_OFFSET
  cgh.parallel_for(sycl::range<2>{4, 8}, offset, kernel);
#else
  cgh.parallel_for(sycl::range<2>{4, 8}, kernel);
#endif
}

#ifdef WITH_OFFSET
void submit_nd(sycl::handler &cgh, int *out, sycl::nd_range<1> range) {
  cgh.parallel_for(range, [=](sycl::nd_item<1> i) {
    out[i.get_global_id(0)] = 42;
  });
}
#else
void submit_1d(sycl::handler &cgh, int *out) {
  cgh.parallel_for(sycl::range<1>{32}, [=](sycl::id<1> i) { out[i] = 42; });
}

void fill(sycl::handler &cgh, int *out) {
  cgh.fill(out, 42, 32);
}

// The internal nd_range launches of this reduction have no offset.
void reduce(sycl::handler &cgh, int *sum) {
  cgh.parallel_for(sycl::range<1>{1024}, sycl::reduction(sum, 0, sycl::plus<int>{}),
                   [](sycl::id<1>, auto &s) { s.combine(1); });
}
#endif
