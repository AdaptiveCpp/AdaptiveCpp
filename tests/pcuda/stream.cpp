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

#include <chrono>
#include <future>
#include <vector>
#include <pcuda.hpp>
#include <boost/test/unit_test.hpp>


BOOST_AUTO_TEST_SUITE(pcuda_stream);


BOOST_AUTO_TEST_CASE(CreateDestroy) {
  pcudaStream_t s1, s2, s3;
  BOOST_CHECK(pcudaStreamCreate(&s1) == pcudaSuccess);
  BOOST_CHECK(pcudaStreamCreateWithFlags(&s2, pcudaStreamNonBlocking) == pcudaSuccess);
  BOOST_CHECK(pcudaStreamCreateWithPriority(&s3, pcudaStreamNonBlocking, 0) == pcudaSuccess);
  
  int* data;
  BOOST_CHECK(pcudaMallocManaged(&data, sizeof(int)*3) == pcudaSuccess);

  pcudaParallelFor(1,1, 0, s1, [=](){
    data[0] = 1;
  });

  pcudaParallelFor(1,1, 0, s2, [=](){
    data[1] = 2;
  });

  pcudaParallelFor(1,1, 0, s3, [=](){
    data[2] = 3;
  });

  BOOST_CHECK(pcudaDeviceSynchronize() == pcudaSuccess);

  BOOST_CHECK(data[0] == 1);
  BOOST_CHECK(data[1] == 2);
  BOOST_CHECK(data[2] == 3);

  BOOST_CHECK(pcudaFree(data) == pcudaSuccess);

  BOOST_CHECK(pcudaStreamDestroy(s1) == pcudaSuccess);
  BOOST_CHECK(pcudaStreamDestroy(s2) == pcudaSuccess);
  BOOST_CHECK(pcudaStreamDestroy(s3) == pcudaSuccess);
}

BOOST_AUTO_TEST_CASE(Synchronize) {
  pcudaStream_t s1;
  BOOST_CHECK(pcudaStreamCreate(&s1) == pcudaSuccess);
  
  int* data;
  BOOST_CHECK(pcudaMallocManaged(&data, sizeof(int)*2) == pcudaSuccess);

  pcudaParallelFor(1,1, 0, s1, [=](){
    data[0] = 42;
  });

  pcudaParallelFor(1,1, 0, 0, [=](){
    data[1] = 43;
  });

  BOOST_CHECK(pcudaStreamSynchronize(s1) == pcudaSuccess);
  BOOST_CHECK(data[0] == 42);
  BOOST_CHECK(pcudaStreamSynchronize(0) == pcudaSuccess);
  BOOST_CHECK(data[1] == 43);

  BOOST_CHECK(pcudaFree(data) == pcudaSuccess);

  BOOST_CHECK(pcudaStreamDestroy(s1) == pcudaSuccess);
}

BOOST_AUTO_TEST_CASE(ConcurrentSubmitAndSynchronize) {
  pcudaStream_t stream;
  int *data;
  BOOST_REQUIRE(pcudaStreamCreate(&stream) == pcudaSuccess);
  BOOST_REQUIRE(pcudaMalloc(&data, sizeof(int)) == pcudaSuccess);
  BOOST_REQUIRE(pcudaMemsetAsync(data, 0, sizeof(int), stream) == pcudaSuccess);

  auto increment = [=]() {
    return pcudaParallelFor(1, 1, 0, stream, [=]() { *data += 1; });
  };
  // Compile the kernel before racing submissions with stream synchronization.
  BOOST_REQUIRE(increment() == pcudaSuccess);
  BOOST_REQUIRE(pcudaStreamSynchronize(stream) == pcudaSuccess);

  constexpr int iterations = 256;
  auto submissions = std::async(std::launch::async, [=]() {
    for (int i = 0; i < iterations; ++i) {
      auto err = increment();
      if (err != pcudaSuccess)
        return err;
    }
    return pcudaSuccess;
  });
  do {
    BOOST_CHECK(pcudaStreamSynchronize(stream) == pcudaSuccess);
  } while (submissions.wait_for(std::chrono::seconds{0}) !=
           std::future_status::ready);
  BOOST_REQUIRE(submissions.get() == pcudaSuccess);
  BOOST_REQUIRE(pcudaStreamSynchronize(stream) == pcudaSuccess);

  int result = 0;
  BOOST_REQUIRE(pcudaMemcpy(&result, data, sizeof(int), pcudaMemcpyDeviceToHost) ==
                pcudaSuccess);
  BOOST_CHECK(result == iterations + 1);
  BOOST_CHECK(pcudaFree(data) == pcudaSuccess);
  BOOST_CHECK(pcudaStreamDestroy(stream) == pcudaSuccess);
}

BOOST_AUTO_TEST_SUITE_END()
