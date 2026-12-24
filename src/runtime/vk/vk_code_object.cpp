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
#include "hipSYCL/runtime/vk/vk_code_object.hpp"
#include "hipSYCL/runtime/vk/vk_allocator.hpp"
#include "hipSYCL/runtime/vk/vk_hardware_manager.hpp"
#include "hipSYCL/runtime/vk/vk_queue.hpp"

#ifndef _WIN32
#include "spirv/unified1/NonSemanticClspvReflection.h"
#else
#include "spirv-headers/NonSemanticClspvReflection.h"
#endif

namespace hipsycl {
namespace rt {

result vk_sscp_code_object_invoker::submit_kernel(
    const kernel_operation &, hcf_object_id hcf_object,
    const rt::range<3> &num_groups, const rt::range<3> &group_size,
    unsigned int local_mem_size, void **args, std::size_t *arg_sizes,
    std::size_t num_args, std::string_view kernel_name,
    const rt::hcf_kernel_info *kernel_info,
    const kernel_configuration &config) {
  assert(_queue);
  return _queue->submit_sscp_kernel_from_code_object(
      hcf_object, kernel_name, kernel_info, num_groups, group_size,
      local_mem_size, args, arg_sizes, num_args, config);
}

vk_kernel_object::vk_kernel_object()
    : _exe_obj(nullptr), _name(), _desc_pool(nullptr),
      _desc_set_layout(nullptr) {}

vk_kernel_object::vk_kernel_object(std::string name,
                                   vk_executable_object *exe_obj)
    : _exe_obj(exe_obj), _name(name), _desc_pool(nullptr),
      _desc_set_layout(nullptr) {}

void vk_kernel_object::add_spv_arg(spv_kernel_argument arg) {
  _args.push_back(arg);
}

void vk_kernel_object::set_reqd_wg_size(unsigned x, unsigned y, unsigned z) {
  _reqd_wg_size = {x, y, z};
}

bool vk_kernel_object::check_reqd_wg_size(
    const rt::range<3> &group_size) const {
  if (_reqd_wg_size.empty())
    return true;

  return _reqd_wg_size[0] == group_size[0] &&
         _reqd_wg_size[1] == group_size[1] && _reqd_wg_size[2] == group_size[2];
}

const std::vector<spv_kernel_argument> &vk_kernel_object::get_spv_args() const {
  return _args;
}

void vk_kernel_object::create_descriptor_pool() {
  // Find all the uniform buffer arguments which need descriptors
  for (const auto &spv_arg : _args) {
    if (spv_arg.is_uniform()) {
      auto binding = spv_arg._binding;
      bool found = false;
      for (auto &arg : _uniform_args) {
        if (arg.binding == binding) {
          arg.size += spv_arg._size;
          found = true;
        }
      }

      if (!found) {
        _uniform_args.push_back({binding, spv_arg._size});
      }
    }
  }

  // If there are no uniform buffer arguments then all arguments can be passed
  // in push constants and we don't need descriptor pool or sets.
  const unsigned num_uniform_args = _uniform_args.size();
  if (num_uniform_args == 0) {
    return;
  }
  std::vector<vk::DescriptorPoolSize> pool_sizes = {vk::DescriptorPoolSize(
      vk::DescriptorType::eUniformBuffer, num_uniform_args * MAX_INSTANCES)};

  vk::DescriptorPoolCreateInfo pool_info{};
  pool_info.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet;
  pool_info.maxSets = MAX_INSTANCES;
  pool_info.poolSizeCount = pool_sizes.size();
  pool_info.pPoolSizes = pool_sizes.data();

  auto &device = _exe_obj->get_device();
  _desc_pool = vk::raii::DescriptorPool(device, pool_info);
}

void vk_kernel_object::create_descriptor_layout() {
  std::vector<vk::DescriptorSetLayoutBinding> layout_bindings;
  for (const auto &arg : _uniform_args) {
    vk::DescriptorSetLayoutBinding binding(
        arg.binding, vk::DescriptorType::eUniformBuffer, 1,
        vk::ShaderStageFlagBits::eCompute, nullptr);

    layout_bindings.push_back(binding);
  }

  auto &device = _exe_obj->get_device();
  vk::DescriptorSetLayoutCreateInfo layout_info({}, layout_bindings);
  _desc_set_layout = vk::raii::DescriptorSetLayout(device, layout_info);
}

bool spv_kernel_argument::is_push_constant() const {
  return _kind == spv_arg_kind::pointer_pushconstant ||
         _kind == spv_arg_kind::pod_pushconstant;
}

bool spv_kernel_argument::is_uniform() const {
  return _kind == spv_arg_kind::pointer_ubo || _kind == spv_arg_kind::pod_ubo;
}

std::ostream &operator<<(std::ostream &stream, const spv_kernel_argument &arg) {
  stream << "index: " << arg._pos;
  stream << ", desc set: " << arg._descriptor_set;
  stream << ", binding: " << arg._binding;
  stream << ", offset: " << arg._offset;
  stream << ", size: " << arg._size;
  stream << ", type: ";
  switch (arg._kind) {
  case spv_arg_kind::invalid:
    stream << "invalid";
    break;
  case spv_arg_kind::pod_ubo:
    stream << "ubo pod";
    break;
  case spv_arg_kind::pod_pushconstant:
    stream << "pod push constant";
    break;
  case spv_arg_kind::pointer_ubo:
    stream << "ubo pointer";
    break;
  case spv_arg_kind::pointer_pushconstant:
    stream << "pointer push constant";
    break;
  case spv_arg_kind::local:
    stream << "local";
    break;
  }
  return stream;
}

size_t vk_kernel_object::get_push_constants_size() const {
  size_t max_size = 0;
  size_t index = 0;
  for (const auto &spv_arg : _args) {
    if (spv_arg.is_push_constant()) {
      if (spv_arg._pos >= index) {
        max_size = spv_arg._offset + spv_arg._size;
      }
    }
  }

  // VK requirement that push constants be 4-byte aligned
  max_size += max_size % 4;
  return max_size;
}

vk_kernel_uniform_descriptors &vk_kernel_object::create_kernel_descriptors() {
  for (auto &desc : _uniform_descriptors) {
    if (desc.is_available(false)) {
      desc.init(this);
      return desc;
    }
  }

  // If no descriptors are currently free resort to a blocking wait until the
  // first kernel using them completes
  _uniform_descriptors[0].is_available(true);
  // We don't need to reinitialize the descriptor object as if we get here
  // they have already been used before
  return _uniform_descriptors[0];
}

void vk_kernel_uniform_descriptors::init(vk_kernel_object *kern_obj) {
  if (_kern_obj != nullptr) {
    return; // Already initialized
  }
  _kern_obj = kern_obj;
  create_descriptor_set();
  create_uniform_backing_buffers();
}

void vk_kernel_uniform_descriptors::create_descriptor_set() {
  auto pool = _kern_obj->get_descriptor_pool();
  if (pool == nullptr) {
    // The kernel may not use buffer descriptors
    return;
  }

  std::array<vk::DescriptorSetLayout, 1> layouts{
      _kern_obj->get_descriptor_set_layout()};
  vk::DescriptorSetAllocateInfo alloc_info(pool, layouts);
  _desc_set = std::move(_kern_obj->get_exe_obj()
                            ->get_hw_ctx()
                            ->get_device()
                            .allocateDescriptorSets(alloc_info)
                            .front());
}

void vk_kernel_uniform_descriptors::create_uniform_backing_buffers() {
  std::vector<vk::DeviceSize> sizes;
  for (const auto &arg : _kern_obj->get_uniform_args()) {
    sizes.push_back(arg.size);
  }

  if (sizes.empty()) {
    // The kernel may not use buffer descriptors
    return;
  }

  vk_allocator *allocator =
      _kern_obj->get_exe_obj()->get_hw_ctx()->get_allocator();
  auto [uniform_buffers, offsets, dev_mem] =
      allocator->create_uniform_buffers(sizes);
  _uniform_buffers = std::move(uniform_buffers);
  _offsets = std::move(offsets);
  _dev_mem = std::move(dev_mem);
}

bool vk_kernel_uniform_descriptors::is_available(bool stall) {
  if (_completion_val == 0 || _semaphore == nullptr) {
    return true; // No prior in-flight kernel using this descriptor set
  }

  // Kernel may not have any uniform buffer descriptors, in which case this
  // object is always available to be reused
  if (_dev_mem == nullptr) {
    return true;
  }

  // Query semaphore to see if previous execution has completed. Do a blocking
  // wait here if requested
  vk::SemaphoreWaitInfo wait_info({}, 1, &_semaphore, &_completion_val);
  vk::Result wait_ret_code =
      _kern_obj->get_exe_obj()->get_hw_ctx()->get_device().waitSemaphores(
          wait_info, stall ? UINT64_MAX : 0);
  return wait_ret_code == vk::Result::eSuccess;
}

vk_kernel_pipeline_sp
vk_kernel_object::create_pipeline(const rt::range<3> &group_size) {
  auto it = _pipelines.find(group_size);
  if (it != _pipelines.end()) {
    return it->second;
  }

  vk_kernel_pipeline_sp pipeline =
      std::make_shared<vk_kernel_pipeline>(this, group_size);
  _pipelines.insert({group_size, pipeline});
  return pipeline;
}

vk_kernel_pipeline::vk_kernel_pipeline()
    : _kern_obj(nullptr), _group_size(), _compute_pipeline(nullptr),
      _compute_pipeline_layout(nullptr) {}

vk_kernel_pipeline::vk_kernel_pipeline(vk_kernel_object *kern_obj,
                                       const rt::range<3> &group_size)
    : _kern_obj(kern_obj), _group_size(group_size), _compute_pipeline(nullptr),
      _compute_pipeline_layout(nullptr) {
  if (!kern_obj->check_reqd_wg_size(group_size)) {
    print_error(__acpp_here(),
                error_info{"reqd wg size doesn't match enqueued kernel size"});
  }

  auto &device = _kern_obj->get_exe_obj()->get_device();
  auto desc_set_layout = _kern_obj->get_descriptor_set_layout();

  size_t push_constant_bytes = _kern_obj->get_push_constants_size();
  vk::PushConstantRange push_constant_ranges(vk::ShaderStageFlagBits::eCompute,
                                             0, push_constant_bytes);
  HIPSYCL_DEBUG_INFO
      << "vk_kernel_pipeline: Created compute pipeline layout with "
      << push_constant_bytes << " byte push constant range" << std::endl;

  vk::PipelineLayoutCreateInfo pipeline_layout_info =
      push_constant_bytes ? vk::PipelineLayoutCreateInfo({}, desc_set_layout,
                                                         push_constant_ranges)
                          : vk::PipelineLayoutCreateInfo({}, desc_set_layout);

  _compute_pipeline_layout =
      vk::raii::PipelineLayout(device, pipeline_layout_info);

  // Create compute pipeline with a single stage for the compute shader
  vk::PipelineShaderStageCreateInfo stage_info(
      {}, vk::ShaderStageFlagBits::eCompute,
      _kern_obj->get_exe_obj()->get_shader_module(),
      _kern_obj->get_name().c_str());

  std::vector<vk::SpecializationMapEntry> spec_map_entries;
  std::vector<uint32_t> spec_map_data;
  if (uint32_t *spec_const_wg =
          _kern_obj->get_exe_obj()->get_spec_const_wg_size()) {
    // Specialization constant for number of threads/invocations/work-items
    // in compute shader work-group.
    spec_map_entries.emplace_back(spec_const_wg[0], 0, sizeof(uint32_t));
    spec_map_data.push_back(_group_size[0]);
    spec_map_entries.emplace_back(spec_const_wg[1], sizeof(uint32_t),
                                  sizeof(uint32_t));
    spec_map_data.push_back(_group_size[1]);
    spec_map_entries.emplace_back(spec_const_wg[2], 2 * sizeof(uint32_t),
                                  sizeof(uint32_t));
    spec_map_data.push_back(_group_size[2]);

    HIPSYCL_DEBUG_INFO << "vk_kernel_pipeline: Specialization constant set for "
                          "work group size ("
                       << _group_size[0] << "," << _group_size[1] << ","
                       << _group_size[2] << ")" << std::endl;
  }

  // Pick the sub-group size for this kernel and work-group size, and feed
  // the same value to both the device SPIR-V SubgroupMaxSize specialization
  // constant and the host compute pipeline. Kernels without that
  // specialization constant never observe the sub-group size, so leave their
  // pipelines unconstrained and let the driver pick the SIMD width it prefers.
  auto *hw_ctx = _kern_obj->get_exe_obj()->get_hw_ctx();
  uint32_t selected_sg_size = 0;

  if (_kern_obj->get_exe_obj()->has_spec_const_subgroup_max_size()) {
    selected_sg_size = hw_ctx->select_subgroup_size(
        _group_size[0] * _group_size[1] * _group_size[2]);

    size_t offset = spec_map_entries.size() * sizeof(uint32_t);
    auto spec_id = _kern_obj->get_exe_obj()->get_spec_const_subgroup_max_size();
    spec_map_entries.emplace_back(spec_id, offset, sizeof(uint32_t));
    auto subgroup_size =
        selected_sg_size != 0 ? selected_sg_size : hw_ctx->get_subgroup_size();
    spec_map_data.push_back(subgroup_size);

    HIPSYCL_DEBUG_INFO << "vk_kernel_pipeline: Specialization constant id "
                       << spec_id << " set for subgroup group size "
                       << subgroup_size << std::endl;
  }

  vk::SpecializationInfo spec_info(
      spec_map_entries.size(), spec_map_entries.data(),
      spec_map_entries.size() * sizeof(uint32_t), spec_map_data.data());
  stage_info.pSpecializationInfo =
      spec_map_entries.empty() ? nullptr : &spec_info;

  vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo required_sg_size_info{};
  if (selected_sg_size != 0) {
    required_sg_size_info.requiredSubgroupSize = selected_sg_size;
    stage_info.pNext = &required_sg_size_info;

    HIPSYCL_DEBUG_INFO << "vk_kernel_pipeline: Requiring sub-group size "
                       << selected_sg_size << " for work-group ("
                       << _group_size[0] << "," << _group_size[1] << ","
                       << _group_size[2] << ")" << std::endl;
  }

  vk::ComputePipelineCreateInfo pipeline_info({}, stage_info,
                                              _compute_pipeline_layout);
  _compute_pipeline = vk::raii::Pipeline(device, nullptr, pipeline_info);
}

void vk_kernel_pipeline::set_args(vk::CommandBuffer &cmd_buf,
                                  vk_kernel_uniform_descriptors &kernel_desc,
                                  glue::jit::cxx_argument_mapper &arg_mapper) {
  void **kernel_args = arg_mapper.get_mapped_args();

  size_t push_constant_bytes = _kern_obj->get_push_constants_size();
  std::vector<uint8_t> push_constants(push_constant_bytes, 0);

  for (const auto &spv_arg : _kern_obj->get_spv_args()) {
    void *kernel_arg = kernel_args[spv_arg._pos];
    if (spv_arg.is_push_constant()) {
      void *dest = push_constants.data() + spv_arg._offset;
      std::memcpy(dest, kernel_arg, spv_arg._size);
    } else if (spv_arg.is_uniform()) {
      void *vptr = kernel_desc.map_memory(spv_arg._binding, spv_arg._offset,
                                          spv_arg._size);
      std::memcpy(vptr, kernel_arg, spv_arg._size);
      kernel_desc.unmap_memory();
    } else {
      assert(false && "handle unknown arg");
    }
  }

  for (size_t i = 0; i < _kern_obj->get_uniform_args().size(); i++) {
    std::vector<vk::WriteDescriptorSet> descriptor_writes;
    const auto arg = _kern_obj->get_uniform_args()[i];
    vk::DescriptorBufferInfo buffer_info(kernel_desc.get_uniform_buffer(i), 0,
                                         VK_WHOLE_SIZE);

    vk::WriteDescriptorSet write_desc_set(
        kernel_desc.get_descriptor_set(), arg.binding, 0,
        vk::DescriptorType::eUniformBuffer, {}, buffer_info);
    descriptor_writes.push_back(write_desc_set);
    auto &device = _kern_obj->get_exe_obj()->get_device();
    device.updateDescriptorSets(descriptor_writes, {});
  }

  if (push_constant_bytes) {
    cmd_buf.pushConstants<uint8_t>(_compute_pipeline_layout,
                                   vk::ShaderStageFlagBits::eCompute, 0,
                                   push_constants);
  }
}

void vk_kernel_pipeline::bind(vk::CommandBuffer &cmd_buf,
                              vk_kernel_uniform_descriptors &kernel_desc) {
  cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, _compute_pipeline);

  if (auto descriptor_set = kernel_desc.get_descriptor_set()) {
    cmd_buf.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                               _compute_pipeline_layout, 0, {descriptor_set},
                               {});
  }
}

static spv_arg_kind get_spv_arg_kind(uint32_t inst) {
  switch (static_cast<NonSemanticClspvReflectionInstructions>(inst)) {
  case NonSemanticClspvReflectionArgumentPodUniform:
    return spv_arg_kind::pod_ubo;
  case NonSemanticClspvReflectionArgumentPodPushConstant:
    return spv_arg_kind::pod_pushconstant;
  case NonSemanticClspvReflectionArgumentPointerUniform:
    return spv_arg_kind::pointer_ubo;
  case NonSemanticClspvReflectionArgumentPointerPushConstant:
    return spv_arg_kind::pointer_pushconstant;
  case NonSemanticClspvReflectionArgumentWorkgroup:
    return spv_arg_kind::local;
  default:
    print_error(__acpp_here(),
                error_info{"failed to identity reflected instruction"});
    break;
  }
  assert(false && "unknown argument");
  return spv_arg_kind::invalid;
};

// Reads reflection data only to parse names of all the kernels
static spv_result_t parse_kernel_names(void *user_data,
                                       const spv_parsed_instruction_t *inst) {
  auto *parse_data = reinterpret_cast<spv_reflection_data *>(user_data);
  switch (inst->opcode) {
  case spv::OpString:
    parse_data->_strings[inst->result_id] =
        std::string(reinterpret_cast<const char *>(&inst->words[2]));
    break;
  case spv::OpExtInst:
    if (inst->ext_inst_type == SPV_EXT_INST_TYPE_NONSEMANTIC_CLSPVREFLECTION) {
      auto ext_inst = inst->words[4];
      switch (ext_inst) {
      case NonSemanticClspvReflectionKernel: {
        const auto &name = parse_data->_strings[inst->words[6]];
        parse_data->_code_obj->add_kernel_name(name);
        break;
      }
      default:
        break;
      }
    }
    break;
  default:
    break;
  }
  return SPV_SUCCESS;
}

// Reads reflection data to create and initialize internal vk_kernel_object
// instances
static spv_result_t parse_reflection(void *user_data,
                                     const spv_parsed_instruction_t *inst) {
  auto *parse_data = reinterpret_cast<spv_reflection_data *>(user_data);

  switch (inst->opcode) {
  case spv::Op::OpCapability: {
    const uint32_t capability = inst->words[inst->operands[0].offset];
    auto spv_cap = static_cast<spv::Capability>(capability);
    parse_data->_caps.push_back(spv_cap);
    break;
  }
  case spv::OpTypeInt:
    if (inst->words[2] == 32 && inst->words[3] == 0) {
      parse_data->_uint_id = inst->result_id;
    }
    break;
  case spv::OpConstant:
    if (inst->words[1] == parse_data->_uint_id) {
      parse_data->_constants[inst->result_id] = inst->words[3];
    }
    break;
  case spv::OpString:
    parse_data->_strings[inst->result_id] =
        std::string(reinterpret_cast<const char *>(&inst->words[2]));
    break;

  case spv::OpExtInst:
    if (inst->ext_inst_type == SPV_EXT_INST_TYPE_NONSEMANTIC_CLSPVREFLECTION) {
      auto ext_inst = inst->words[4];
      switch (ext_inst) {
      case NonSemanticClspvReflectionKernel: {
        const auto &name = parse_data->_strings[inst->words[6]];
        parse_data->_strings[inst->result_id] = name;
        parse_data->_code_obj->add_kernel_handle(name);
        break;
      }
      case NonSemanticClspvReflectionArgumentInfo:
        break;
      case NonSemanticClspvReflectionPropertyRequiredWorkgroupSize: {
        auto kernel = parse_data->_strings[inst->words[5]];
        auto x = parse_data->_constants[inst->words[6]];
        auto y = parse_data->_constants[inst->words[7]];
        auto z = parse_data->_constants[inst->words[8]];
        parse_data->_code_obj->set_kernel_reqd_wg_size(kernel, x, y, z);
        break;
      }
      case NonSemanticClspvReflectionSpecConstantWorkgroupSize: {
        auto x = parse_data->_constants[inst->words[5]];
        auto y = parse_data->_constants[inst->words[6]];
        auto z = parse_data->_constants[inst->words[7]];
        parse_data->_code_obj->set_spec_const_wg_size(x, y, z);
        break;
      }
      case NonSemanticClspvReflectionArgumentPointerPushConstant:
      case NonSemanticClspvReflectionArgumentPodPushConstant: {
        auto kernel = parse_data->_strings[inst->words[5]];
        auto ordinal = parse_data->_constants[inst->words[6]];
        auto offset = parse_data->_constants[inst->words[7]];
        auto size = parse_data->_constants[inst->words[8]];

        spv_arg_kind kind = get_spv_arg_kind(ext_inst);
        spv_kernel_argument arg = {ordinal, 0, 0, offset, size, kind};
        parse_data->_code_obj->add_kernel_arg(kernel, std::move(arg));
        break;
      }
      case NonSemanticClspvReflectionArgumentPodUniform:
      case NonSemanticClspvReflectionArgumentPointerUniform: {
        auto kernel = parse_data->_strings[inst->words[5]];
        auto ordinal = parse_data->_constants[inst->words[6]];
        auto descriptor_set = parse_data->_constants[inst->words[7]];
        auto binding = parse_data->_constants[inst->words[8]];
        auto offset = parse_data->_constants[inst->words[9]];
        auto size = parse_data->_constants[inst->words[10]];
        auto kind = get_spv_arg_kind(ext_inst);
        spv_kernel_argument arg = {ordinal, descriptor_set, binding,
                                   offset,  size,           kind};
        parse_data->_code_obj->add_kernel_arg(kernel, std::move(arg));
        break;
      }
      case NonSemanticClspvReflectionWorkgroupVariableSize:
        // Contains size of local memory used, ignore
        break;
      case NonSemanticClspvReflectionSpecConstantSubgroupMaxSize: {
        auto size_id = parse_data->_constants[inst->words[5]];
        parse_data->_code_obj->add_subgroup_max_size_spec_constant(size_id);
        break;
      }
      default:
        assert(false && " Unexpected type");
        return SPV_ERROR_INVALID_DATA;
      }
    }
    break;
  default:
    break;
  }

  return SPV_SUCCESS;
}

static result
verify_spv_capabilities(const uint32_t phys_dev_features,
                        const std::vector<spv::Capability> &caps) {
  result res = make_success();
  auto check_support = [phys_dev_features, &res](uint32_t bits,
                                                 const char *err_string) {
    if ((phys_dev_features & bits) == 0 && res.is_success()) {
      res = make_error(__acpp_here(), error_info{err_string});
    }
  };

  for (auto cap : caps) {
    switch (cap) {
    // Always supported
    case spv::CapabilityShader:
    case spv::CapabilityPhysicalStorageBufferAddresses:
      break;
    case spv::CapabilityInt8:
      check_support(vk_device_features::shaderInt8,
                    "SPIR-V Capability Int8 not supported by device");
      break;
    case spv::CapabilityInt16:
      check_support(vk_device_features::shaderInt16,
                    "SPIR-V Capability Int16 not supported by device");
      break;
    case spv::CapabilityInt64:
      check_support(vk_device_features::shaderInt64,
                    "SPIR-V Capability Int64 not supported by device");
      break;
    case spv::CapabilityFloat16:
      check_support(vk_device_features::shaderFloat16,
                    "SPIR-V Capability Float16 not supported by device");
      break;
    case spv::CapabilityStoragePushConstant8:
      check_support(vk_device_features::storagePushConstant8,
                    "SPIR-V Capability PushConstant8 not supported by device");
      break;
    case spv::CapabilityStoragePushConstant16:
      check_support(vk_device_features::storagePushConstant16,
                    "SPIR-V Capability PushConstant16 not supported by device");
      break;
    case spv::CapabilityUniformAndStorageBuffer8BitAccess:
      check_support(vk_device_features::uniformAndStorageBuffer8BitAccess,
                    "SPIR-V Capability UniformAndStorageBuffer8 not supported "
                    "by device");
      break;
    case spv::CapabilityUniformAndStorageBuffer16BitAccess:
      check_support(vk_device_features::uniformAndStorageBuffer16BitAccess,
                    "SPIR-V Capability UniformAndStorageBuffer16 not supported "
                    "by device");
      break;
    case spv::CapabilityVariablePointers:
      check_support(
          vk_device_features::variablePointers,
          "SPIR-V Capability VariablePointers not supported by device");
      break;
    case spv::CapabilityVariablePointersStorageBuffer:
      check_support(vk_device_features::variablePointersStorageBuffer,
                    "SPIR-V Capability VariablePointersStorageBuffer not "
                    "supported by device");
      break;
    case spv::CapabilityGroupNonUniformShuffle:
      check_support(vk_device_features::groupNonUniformShuffle,
                    "SPIR-V Capability GroupNonUniformShuffle not "
                    "supported by device");
      break;
    case spv::CapabilityGroupNonUniform:
      check_support(vk_device_features::groupNonUniform,
                    "SPIR-V Capability GroupNonUniform not "
                    "supported by device");
      break;
    case spv::CapabilityGroupNonUniformVote:
      check_support(vk_device_features::groupNonUniformVote,
                    "SPIR-V Capability GroupNonUniformVote not "
                    "supported by device");
      break;
    case spv::CapabilityFloat64:
      check_support(vk_device_features::shaderFloat64,
                    "SPIR-V Capability Float64 not supported by device");
      break;
    // clspv declares a single capability regardless of the storage class
    // accessed, so require support for at least one of them.
    case spv::CapabilityAtomicFloat32AddEXT:
      check_support(vk_device_features::shaderBufferFloat32AtomicAdd |
                        vk_device_features::shaderSharedFloat32AtomicAdd,
                    "SPIR-V Capability AtomicFloat32AddEXT not supported "
                    "by device");
      break;
    case spv::CapabilityAtomicFloat64AddEXT:
      check_support(vk_device_features::shaderBufferFloat64AtomicAdd |
                        vk_device_features::shaderSharedFloat64AtomicAdd,
                    "SPIR-V Capability AtomicFloat64AddEXT not supported "
                    "by device");
      break;
    case spv::CapabilityAtomicFloat32MinMaxEXT:
      check_support(vk_device_features::shaderBufferFloat32AtomicMinMax |
                        vk_device_features::shaderSharedFloat32AtomicMinMax,
                    "SPIR-V Capability AtomicFloat32MinMaxEXT not supported "
                    "by device");
      break;
    case spv::CapabilityAtomicFloat64MinMaxEXT:
      check_support(vk_device_features::shaderBufferFloat64AtomicMinMax |
                        vk_device_features::shaderSharedFloat64AtomicMinMax,
                    "SPIR-V Capability AtomicFloat64MinMaxEXT not supported "
                    "by device");
      break;

    default: {
      std::string err_str{"vk_executable_object: unexpected SPIRV capability "};
      err_str.append(std::to_string(cap));
      if (res.is_success()) {
        res = make_error(__acpp_here(), error_info{err_str});
      }
    }
    }
  }
  return res;
}

vk_executable_object::vk_executable_object(vk_hardware_context *hw_ctx,
                                           hcf_object_id source,
                                           const std::string &code_image,
                                           const kernel_configuration &config)
    : _source{source}, _hw_ctx(hw_ctx), _id{config.generate_id()},
      _shader_module(nullptr) {
  // SPIR-V version 1.3 is supported from Vulkan 1.1
  _spv_ctx = spvContextCreate(SPV_ENV_VULKAN_1_3);
  if (_spv_ctx == nullptr) {
    print_error(__acpp_here(), error_info{"failed to create spirv context"});
  }

  // Parse reflection data in 2 passes:
  //
  // Do a first pass that of the SPIR-V for parsing kernels in the executable,
  // so we can first create a vector of kernel name strings that won't later be
  // reallocated after we've started using string_views into it.
  //
  // Do a second pass to create and initialize the internal `vk_kernel_object`
  // instances.
  spv_reflection_data pass1;
  pass1._code_obj = this;
  auto result = spvBinaryParse(
      _spv_ctx, &pass1, reinterpret_cast<const uint32_t *>(code_image.c_str()),
      code_image.size() / 4 /* SPIRV word size */, nullptr, parse_kernel_names,
      nullptr);
  if (result != SPV_SUCCESS) {
    print_error(__acpp_here(), error_info{"failed to parse spirv"});
  }

  spv_reflection_data pass2;
  pass2._code_obj = this;
  result = spvBinaryParse(
      _spv_ctx, &pass2, reinterpret_cast<const uint32_t *>(code_image.c_str()),
      code_image.size() / 4 /* SPIRV word size */, nullptr, parse_reflection,
      nullptr);
  if (result != SPV_SUCCESS) {
    print_error(__acpp_here(), error_info{"failed to parse spirv"});
  }

  // Do not create the shader module for SPIR-V the device can't support.
  rt::result caps_result =
      verify_spv_capabilities(_hw_ctx->get_phys_dev_features(), pass2._caps);
  if (!caps_result.is_success()) {
    _build_status = caps_result;
    return;
  }

  vk::ShaderModuleCreateInfo create_info(
      {}, code_image.size() * sizeof(char),
      reinterpret_cast<const uint32_t *>(code_image.c_str()));
  _shader_module = _hw_ctx->get_device().createShaderModule(create_info);

  for (auto &kern : _kernel_handles) {
    kern.second.create_descriptor_pool();
    kern.second.create_descriptor_layout();
  }

  _build_status = make_success();
}

vk_executable_object::~vk_executable_object() { spvContextDestroy(_spv_ctx); }

void vk_executable_object::add_kernel_name(const std::string &kernel) {
  auto it =
      std::find(std::begin(_kernel_names), std::end(_kernel_names), kernel);
  if (it != _kernel_names.end()) {
    std::string err_str{"vk_executable_object: Kernel already exists - "};
    err_str.append(kernel);
    print_error(__acpp_here(), error_info{err_str});
    return;
  }
  _kernel_names.push_back(kernel);
}

void vk_executable_object::add_kernel_handle(const std::string &kernel) {
  auto it =
      std::find(std::begin(_kernel_names), std::end(_kernel_names), kernel);
  if (it == _kernel_names.end()) {
    std::string err_str{"vk_executable_object: Kernel has not been created - "};
    err_str.append(kernel);
    print_error(__acpp_here(), error_info{err_str});
    return;
  }
  std::string &name = *it;

  _kernel_handles.insert({name, vk_kernel_object(name, this)});
}

void vk_executable_object::add_kernel_arg(const std::string &kernel,
                                          spv_kernel_argument arg) {
  auto it = _kernel_handles.find(kernel);
  if (it == _kernel_handles.end()) {
    std::string err_str{"vk_executable_object: Unknown kernel name "};
    err_str.append(kernel);
    print_error(__acpp_here(), error_info{err_str});
    return;
  }
  auto &kernel_handle = it->second;
  kernel_handle.add_spv_arg(arg);

  HIPSYCL_DEBUG_INFO << "vk_executable_object: kernel " << kernel
                     << " added arg - " << arg << std::endl;
}

void vk_executable_object::set_kernel_reqd_wg_size(const std::string &kernel,
                                                   unsigned x, unsigned y,
                                                   unsigned z) {
  auto it = _kernel_handles.find(kernel);
  if (it == _kernel_handles.end()) {
    std::string err_str{"vk_executable_object: Unknown kernel name "};
    err_str.append(kernel);
    print_error(__acpp_here(), error_info{err_str});
    return;
  }
  auto &kernel_handle = it->second;
  kernel_handle.set_reqd_wg_size(x, y, z);

  HIPSYCL_DEBUG_INFO << "vk_executable_object: kernel " << kernel
                     << " required wg size (" << x << "," << y << "," << z
                     << ")" << std::endl;
}

void vk_executable_object::set_spec_const_wg_size(uint32_t x, uint32_t y,
                                                  uint32_t z) {
  _spec_const_wg_size = {x, y, z};
  HIPSYCL_DEBUG_INFO << "vk_executable_object: spec constant wg size ids (" << x
                     << "," << y << "," << z << ")" << std::endl;
}

void vk_executable_object::add_subgroup_max_size_spec_constant(
    uint32_t spec_id) {
  _spec_const_subgroup_max_size = spec_id;
}

uint32_t *vk_executable_object::get_spec_const_wg_size() {
  if (_spec_const_wg_size.empty()) {
    return nullptr;
  }
  return _spec_const_wg_size.data();
}

result vk_executable_object::get_build_result() const { return _build_status; }

code_object_state vk_executable_object::state() const {
  if (_build_status.is_success())
    return code_object_state::executable;
  return code_object_state::invalid;
}

code_format vk_executable_object::format() const { return code_format::spirv; }

backend_id vk_executable_object::managing_backend() const {
  return backend_id::vk;
}

hcf_object_id vk_executable_object::hcf_source() const { return _source; }

std::string vk_executable_object::target_arch() const { return "spirv64"; }

std::vector<std::string>
vk_executable_object::supported_backend_kernel_names() const {
  return _kernel_names;
}

bool vk_executable_object::contains(
    const std::string &backend_kernel_name) const {
  return _kernel_handles.find(backend_kernel_name) != _kernel_handles.end();
}

compilation_flow vk_executable_object::source_compilation_flow() const {
  return compilation_flow::sscp;
}

kernel_configuration::id_type vk_executable_object::configuration_id() const {
  return _id;
}

result vk_executable_object::get_kernel(std::string_view name,
                                        vk_kernel_object *&out) const {
  if (!_build_status.is_success())
    return _build_status;
  const auto &it = _kernel_handles.find(name);
  if (it == _kernel_handles.end()) {
    std::string err_str{"vk_executable_object: Unknown kernel name "};
    err_str.append(name);
    return make_error(__acpp_here(), error_info{err_str});
  }
  out = &it->second;
  return make_success();
}

vk::raii::ShaderModule &vk_executable_object::get_shader_module() {
  return _shader_module;
}

const vk::raii::Device &vk_executable_object::get_device() const {
  return _hw_ctx->get_device();
}

vk_hardware_context *vk_executable_object::get_hw_ctx() { return _hw_ctx; }

} // namespace rt
} // namespace hipsycl
