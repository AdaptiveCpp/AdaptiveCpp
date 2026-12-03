// Regression test for the Vulkan backend's command-buffer batching
//
// This tests runtime behaviour rather than device compilation. It lives in
// the lit tree only because lit lets each RUN line set a different
// ACPP_RT_VK_CMD_BATCH_SIZE, which is read once per process.
//
// REQUIRES: vk
// RUN: %acpp %s -o %t --acpp-targets=generic
// RUN: %t | FileCheck %s
// RUN: env ACPP_RT_VK_CMD_BATCH_SIZE=1 %t | FileCheck %s
// RUN: env ACPP_RT_VK_CMD_BATCH_SIZE=2 %t | FileCheck %s
// RUN: env ACPP_RT_VK_CMD_BATCH_SIZE=4 %t | FileCheck %s
// RUN: env ACPP_RT_VK_CMD_BATCH_SIZE=64 %t | FileCheck %s
// RUN: env ACPP_RT_VK_CMD_BATCH_SIZE=0 %t | FileCheck %s

#include <cstdio>
#include <sycl/sycl.hpp>
#include <vector>

// Long chain of dependent kernels with no intermediate wait
static void dependent_kernel_chain(sycl::queue &q) {
  constexpr int N = 1024;
  constexpr int steps = 100;
  int *d = sycl::malloc_device<int>(N, q);

  q.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { d[i] = 0; });
  for (int i = 0; i < steps; ++i) {
    q.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> idx) { d[idx] += 1; });
  }

  std::vector<int> host(N);
  q.memcpy(host.data(), d, N * sizeof(int)).wait();
  sycl::free(d, q);

  bool ok = true;
  for (int v : host) {
    if (v != steps) {
      ok = false;
    }
  }
  std::printf("dependent_chain: %s\n", ok ? "PASS" : "FAIL");
}

// Kernels interleaved with device-resident memcpy/fill, stresses
// batching together with non-kernel operations.
static void mixed_ops_chain(sycl::queue &q) {
  constexpr int N = 2048;
  constexpr int rounds = 20;
  int *a = sycl::malloc_device<int>(N, q);
  int *b = sycl::malloc_device<int>(N, q);

  q.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { a[i] = 1; });
  for (int r = 0; r < rounds; ++r) {
    q.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { a[i] += 1; });
    q.memcpy(b, a, N * sizeof(int));
    q.fill(a, 0, N);
    q.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { a[i] = b[i]; });
  }

  std::vector<int> host(N);
  q.memcpy(host.data(), a, N * sizeof(int)).wait();
  sycl::free(a, q);
  sycl::free(b, q);

  bool ok = true;
  for (int v : host) {
    if (v != rounds + 1) {
      ok = false;
    }
  }
  std::printf("mixed_ops_chain: %s\n", ok ? "PASS" : "FAIL");
}

// A profiled operation forces isolation (its own command buffer, flushed
// immediately)
static void profiled_op_isolated(sycl::queue &q, sycl::queue &profiling_q) {
  constexpr int N = 256;
  int *d = sycl::malloc_device<int>(N, q);

  q.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { d[i] = 1; });
  auto b = q.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { d[i] += 1; });
  auto evt = profiling_q.submit([&](sycl::handler &cgh) {
    cgh.depends_on(b);
    cgh.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { d[i] += 1; });
  });
  q.submit([&](sycl::handler &cgh) {
    cgh.depends_on(evt);
    cgh.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { d[i] += 1; });
  });

  std::vector<int> host(N);
  q.memcpy(host.data(), d, N * sizeof(int)).wait();
  sycl::free(d, q);

  bool ok = true;
  for (int v : host) {
    if (v != 4) {
      ok = false;
    }
  }

  auto start =
      evt.get_profiling_info<sycl::info::event_profiling::command_start>();
  auto end = evt.get_profiling_info<sycl::info::event_profiling::command_end>();

  std::printf("profiled_op_isolated: %s\n",
              (ok && end >= start) ? "PASS" : "FAIL");
}

// event::wait() on an event from the middle of a still-open batch
static void mid_batch_event_wait(sycl::queue &q) {
  constexpr int N = 256;
  int *d = sycl::malloc_device<int>(N, q);

  q.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { d[i] = 0; });
  sycl::event mid_evt;
  constexpr int total_steps = 20;
  constexpr int mid_step = 5;
  for (int i = 0; i < total_steps; ++i) {
    auto e = q.parallel_for(sycl::range<1>{N},
                            [=](sycl::id<1> idx) { d[idx] += 1; });
    if (i == mid_step) {
      mid_evt = e;
    }
  }
  mid_evt.wait();

  std::vector<int> host(N);
  q.memcpy(host.data(), d, N * sizeof(int)).wait();
  sycl::free(d, q);

  bool ok = true;
  for (int v : host) {
    if (v != total_steps) {
      ok = false;
    }
  }
  std::printf("mid_batch_event_wait: %s\n", ok ? "PASS" : "FAIL");
}

// Two in-order queues on the same device with an explicit producer-consumer
// dependency, while the producer queue still has unrelated work pending.
static void cross_queue_dependency(sycl::queue &q_a, sycl::queue &q_b) {
  constexpr int N = 256;
  int *d = sycl::malloc_device<int>(N, q_a);

  auto producer =
      q_a.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { d[i] = 42; });
  for (int i = 0; i < 10; ++i) {
    q_a.parallel_for(sycl::range<1>{1}, [=](sycl::id<1>) {});
  }

  q_b.submit([&](sycl::handler &cgh) {
    cgh.depends_on(producer);
    cgh.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { d[i] += 1; });
  });

  std::vector<int> host(N);
  q_b.memcpy(host.data(), d, N * sizeof(int)).wait();

  q_a.wait();
  sycl::free(d, q_a);

  bool ok = true;
  for (int v : host) {
    if (v != 43) {
      ok = false;
    }
  }
  std::printf("cross_queue_dependency: %s\n", ok ? "PASS" : "FAIL");
}

// A queue going out of scope with an open/unflushed batch must not lose
// work.
static void destructor_flush(int *result_flag) {
  sycl::queue q{sycl::property::queue::in_order{}};
  int *d = sycl::malloc_device<int>(1, q);
  q.single_task([=] { *d = 7; });
  q.memcpy(result_flag, d, sizeof(int)); // intentionally not waited on here
  // q (and its underlying vk_queue) is destroyed now, with the memcpy
  // potentially still sitting in an open batch.
}

int main() {
  sycl::queue q{sycl::property::queue::in_order{}};
  sycl::queue profiling_q{
      sycl::property_list{sycl::property::queue::in_order{},
                          sycl::property::queue::enable_profiling{}}};
  sycl::queue q_b{sycl::property::queue::in_order{}};

  // CHECK: dependent_chain: PASS
  dependent_kernel_chain(q);

  // CHECK: mixed_ops_chain: PASS
  mixed_ops_chain(q);

  // CHECK: profiled_op_isolated: PASS
  profiled_op_isolated(q, profiling_q);

  // CHECK: mid_batch_event_wait: PASS
  mid_batch_event_wait(q);

  // CHECK: cross_queue_dependency: PASS
  cross_queue_dependency(q, q_b);

  // CHECK: destructor_flush: PASS
  int flag = -1;
  destructor_flush(&flag);
  std::printf("destructor_flush: %s\n", flag == 7 ? "PASS" : "FAIL");

  return 0;
}
