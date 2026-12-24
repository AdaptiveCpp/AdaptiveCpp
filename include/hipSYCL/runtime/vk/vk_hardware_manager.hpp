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

#pragma once

#include "../hardware.hpp"
#include "hipSYCL/runtime/vk/vk_native_objects.hpp"
#include <vulkan/vulkan_raii.hpp>

namespace hipsycl {
namespace rt {

class vk_allocator;

namespace vk_device_features {
// Bit for each SPIR-V capability feature we may encounter in kernel code
// and can lazily check against device support.
enum feature_bits : uint32_t {
  shaderInt8 = 1 << 0,
  shaderInt16 = 1 << 1,
  shaderInt64 = 1 << 2,
  shaderFloat16 = 1 << 3,
  storagePushConstant8 = 1 << 4,
  storagePushConstant16 = 1 << 5,
  variablePointers = 1 << 6,
  variablePointersStorageBuffer = 1 << 7,
  groupNonUniform = 1 << 8,
  groupNonUniformShuffle = 1 << 9,
  groupNonUniformVote = 1 << 10,
  shaderFloat64 = 1 << 11,
  uniformAndStorageBuffer16BitAccess = 1 << 12,
  uniformAndStorageBuffer8BitAccess = 1 << 13,
  // VK_EXT_shader_atomic_float
  shaderBufferFloat32AtomicAdd = 1 << 14,
  shaderSharedFloat32AtomicAdd = 1 << 15,
  shaderBufferFloat64AtomicAdd = 1 << 16,
  shaderSharedFloat64AtomicAdd = 1 << 17,
  // VK_EXT_shader_atomic_float2
  shaderBufferFloat32AtomicMinMax = 1 << 18,
  shaderSharedFloat32AtomicMinMax = 1 << 19,
  shaderBufferFloat64AtomicMinMax = 1 << 20,
  shaderSharedFloat64AtomicMinMax = 1 << 21,
};
}; // namespace vk_device_features

// Bit for each extension we can enable when creating a logical device,
// improves extension querying compared to C string comparisons against
// extension names.
namespace vk_device_extensions {
enum extension_bits : uint16_t {
  khr_portability_subset = 1 << 0,
  khr_calibrated_timestamps = 1 << 1,
  ext_calibrated_timestamps = 1 << 2,
  ext_subgroup_size_control = 1 << 3,
  ext_shader_atomic_float = 1 << 4,
  ext_shader_atomic_float2 = 1 << 5,
};
} // namespace vk_device_extensions

class vk_hardware_context : public hardware_context,
                            public vk_native_device_provider {
public:
  vk_hardware_context(const vk::raii::PhysicalDevice &, VkInstance instance,
                      int dev_id, uint32_t features);
  vk_hardware_context(vk_hardware_context const &) = delete;
  vk_hardware_context(vk_hardware_context &&) = default;

  bool is_cpu() const override;
  bool is_gpu() const override;

  std::size_t get_max_kernel_concurrency() const override;
  std::size_t get_max_memcpy_concurrency() const override;

  std::string get_device_name() const override;
  std::string get_vendor_name() const override;
  std::string get_device_arch() const override;

  bool has(device_support_aspect aspect) const override;
  std::size_t get_property(device_uint_property prop) const override;

  std::vector<std::size_t>
  get_property(device_uint_list_property prop) const override;

  std::string get_driver_version() const override;
  std::string get_profile() const override;

  std::size_t get_platform_index() const override;

  vk_allocator *get_allocator();
  void init();

  sycl::ext::acpp::vk_device_native_handle
  get_native_device_handle() const override;

  const vk::raii::Device &get_device() const { return _device; }
  const vk::raii::PhysicalDevice &get_physical_device() const {
    return _physical_device;
  }
  vk::raii::Queue &get_queue() { return _queue; }
  uint32_t get_queue_index() const { return _queue_index; }
  uint32_t get_max_push_constant_size() const {
    return _limits.maxPushConstantsSize;
  }
  uint32_t get_max_uniform_buffer_range() const {
    return _limits.maxUniformBufferRange;
  }
  uint32_t get_min_uniform_buffer_offset_alignment() const {
    return _limits.minUniformBufferOffsetAlignment;
  }
  uint32_t get_subgroup_size() const { return _subgroup_size; }
  uint32_t select_subgroup_size(size_t work_group_size) const;
  float get_timestamp_period() const { return _limits.timestampPeriod; }
  uint32_t get_timestamp_valid_bits() const { return _timestamp_valid_bits; }
  uint32_t get_phys_dev_features() const { return _physical_dev_features; }

  bool are_extensions_enabled(uint16_t bits) const {
    return (bits & _enabled_extensions) == bits;
  }

private:
  size_t global_mem_size() const;

  vk::raii::PhysicalDevice _physical_device = nullptr;
  VkInstance _instance = VK_NULL_HANDLE; // Non-owning
  vk::raii::Device _device = nullptr;
  uint32_t _queue_index = UINT32_MAX;
  vk::raii::Queue _queue = nullptr;
  vk::PhysicalDeviceProperties _properties{};
  vk::PhysicalDeviceLimits _limits{};
  uint32_t _timestamp_valid_bits{};
  size_t _subgroup_size{};
  uint32_t _max_subgroup_size{};
  bool _subgroup_size_selection = false;
  size_t _max_num_subgroups{};
  size_t _max_alloc_size{};

  int _dev_id;
  uint32_t _physical_dev_features;
  uint16_t _enabled_extensions;
  std::unique_ptr<vk_allocator> _allocator;
};

class vk_hardware_manager : public backend_hardware_manager {
public:
  vk_hardware_manager();

  std::size_t get_num_devices() const override;
  hardware_context *get_device(std::size_t index) override;
  device_id get_device_id(std::size_t index) const override;
  std::size_t get_num_platforms() const override;

  ~vk_hardware_manager();

private:
  vk::raii::Context _context;
  std::vector<vk_hardware_context> _devices;

  hardware_platform _hw_platform;
  vk::raii::Instance _instance = nullptr;
  vk::raii::DebugUtilsMessengerEXT _debug_messenger = nullptr;

  static const std::vector<const char *> _validation_layers;
};

} // namespace rt
} // namespace hipsycl
