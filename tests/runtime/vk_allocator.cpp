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

#include "runtime_test_suite.hpp"

#include <cstdint>
#include <hipSYCL/runtime/vk/vk_allocator.hpp>

namespace {

constexpr vk::DeviceSize gib = vk::DeviceSize{1} << 30;
constexpr vk::DeviceSize mib = vk::DeviceSize{1} << 20;

vk::PhysicalDeviceMemoryProperties issue_2347_memory_properties() {
  vk::PhysicalDeviceMemoryProperties properties{};
  properties.memoryHeapCount = 3;
  properties.memoryHeaps[0] =
      vk::MemoryHeap{8 * gib, vk::MemoryHeapFlagBits::eDeviceLocal};
  properties.memoryHeaps[1] = vk::MemoryHeap{16 * gib, {}};
  properties.memoryHeaps[2] =
      vk::MemoryHeap{246 * mib, vk::MemoryHeapFlagBits::eDeviceLocal};

  // Put the small host-visible device-local type before the full VRAM type.
  properties.memoryTypeCount = 3;
  properties.memoryTypes[0] = vk::MemoryType{
      vk::MemoryPropertyFlagBits::eDeviceLocal |
          vk::MemoryPropertyFlagBits::eHostVisible |
          vk::MemoryPropertyFlagBits::eHostCoherent,
      2};
  properties.memoryTypes[1] = vk::MemoryType{
      vk::MemoryPropertyFlagBits::eHostVisible |
          vk::MemoryPropertyFlagBits::eHostCoherent,
      1};
  properties.memoryTypes[2] =
      vk::MemoryType{vk::MemoryPropertyFlagBits::eDeviceLocal, 0};
  return properties;
}

} // namespace

using hipsycl::rt::detail::find_vk_device_memory_type;

BOOST_FIXTURE_TEST_SUITE(vk_allocator, reset_device_fixture)

BOOST_AUTO_TEST_CASE(largest_device_local_heap) {
  const auto properties = issue_2347_memory_properties();
  BOOST_TEST(find_vk_device_memory_type(properties) == 2u);
}

BOOST_AUTO_TEST_CASE(compatible_type_filter) {
  const auto properties = issue_2347_memory_properties();
  BOOST_TEST(find_vk_device_memory_type(properties,
                                       (std::uint32_t{1} << 0) |
                                           (std::uint32_t{1} << 1)) == 0u);
  BOOST_TEST(find_vk_device_memory_type(properties, std::uint32_t{1} << 2) == 2u);
  BOOST_TEST(find_vk_device_memory_type(properties, std::uint32_t{1} << 1) ==
             UINT32_MAX);
  BOOST_TEST(find_vk_device_memory_type(properties, 0) == UINT32_MAX);
}

BOOST_AUTO_TEST_CASE(type_31_mask) {
  vk::PhysicalDeviceMemoryProperties properties{};
  properties.memoryHeapCount = 2;
  properties.memoryHeaps[0] =
      vk::MemoryHeap{gib, vk::MemoryHeapFlagBits::eDeviceLocal};
  properties.memoryHeaps[1] =
      vk::MemoryHeap{8 * gib, vk::MemoryHeapFlagBits::eDeviceLocal};
  properties.memoryTypeCount = 32;
  properties.memoryTypes[0] =
      vk::MemoryType{vk::MemoryPropertyFlagBits::eDeviceLocal, 0};
  properties.memoryTypes[31] =
      vk::MemoryType{vk::MemoryPropertyFlagBits::eDeviceLocal, 1};

  constexpr std::uint32_t last_type = std::uint32_t{1} << 31;
  BOOST_TEST(find_vk_device_memory_type(properties) == 31u);
  BOOST_TEST(find_vk_device_memory_type(properties, last_type) == 31u);
  BOOST_TEST(find_vk_device_memory_type(properties, ~last_type) == 0u);
}

BOOST_AUTO_TEST_CASE(first_type_on_same_heap) {
  auto properties = issue_2347_memory_properties();
  properties.memoryTypes[0].heapIndex = 0;
  BOOST_TEST(find_vk_device_memory_type(properties) == 0u);
}

BOOST_AUTO_TEST_CASE(first_type_on_equal_heap_sizes) {
  auto properties = issue_2347_memory_properties();
  properties.memoryHeaps[2].size = properties.memoryHeaps[0].size;
  BOOST_TEST(find_vk_device_memory_type(properties) == 0u);
}

BOOST_AUTO_TEST_CASE(no_device_local_type) {
  BOOST_TEST(find_vk_device_memory_type(vk::PhysicalDeviceMemoryProperties{}) ==
             UINT32_MAX);

  auto properties = issue_2347_memory_properties();
  for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
    properties.memoryTypes[i].propertyFlags &=
        ~vk::MemoryPropertyFlagBits::eDeviceLocal;
  }
  BOOST_TEST(find_vk_device_memory_type(properties) == UINT32_MAX);
}

BOOST_AUTO_TEST_SUITE_END()
