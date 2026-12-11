// RUN: %acpp %s -o %t --acpp-targets=generic
// RUN: %t | FileCheck %s

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <sycl/sycl.hpp>
#include <vector>

// When a backend fails to load (e.g. because the environment needed to find
// its libraries was not forwarded to the test), the runtime silently falls
// back to the host device. If ACPP_VISIBILITY_MASK is set, check that the
// backend selected for a default queue is one of the backends it names.

static std::optional<sycl::backend> backend_from_name(std::string name) {
  std::transform(name.begin(), name.end(), name.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (name == "cuda")
    return sycl::backend::cuda;
  if (name == "hip")
    return sycl::backend::hip;
  if (name == "ze")
    return sycl::backend::level_zero;
  if (name == "omp")
    return sycl::backend::omp;
  if (name == "ocl" || name == "opencl")
    return sycl::backend::ocl;
  if (name == "metal")
    return sycl::backend::metal;
  if (name == "vk" || name == "vulkan")
    return sycl::backend::vk;
  return std::nullopt;
}

int main() {
  const char *mask = std::getenv("ACPP_VISIBILITY_MASK");
  if (!mask || std::string{mask}.empty()) {
    std::printf("visibility mask backend: PASS (no mask set)\n");
    return 0;
  }

  std::vector<sycl::backend> allowed;
  std::stringstream ss{mask};
  std::string entry;
  while (std::getline(ss, entry, ';')) {
    // Strip any device selection (e.g. "ocl:0,1") from the backend name.
    auto backend = backend_from_name(entry.substr(0, entry.find(':')));
    if (!backend) {
      std::printf("visibility mask backend: FAIL (unknown backend '%s')\n",
                  entry.c_str());
      return 0;
    }
    allowed.push_back(*backend);
  }

  sycl::queue q;
  const sycl::backend actual = q.get_device().get_backend();
  const bool ok =
      std::find(allowed.begin(), allowed.end(), actual) != allowed.end();

  // CHECK: visibility mask backend: PASS
  std::printf("visibility mask backend: %s (mask '%s', backend id %d)\n",
              ok ? "PASS" : "FAIL", mask, static_cast<int>(actual));
  return 0;
}
