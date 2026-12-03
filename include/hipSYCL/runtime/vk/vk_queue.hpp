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

#include "../inorder_queue.hpp"
#include "hipSYCL/common/spin_lock.hpp"
#include "hipSYCL/glue/llvm-sscp/jit-reflection/reflection_map.hpp"
#include "hipSYCL/glue/llvm-sscp/jit.hpp"
#include "hipSYCL/runtime/code_object_invoker.hpp"
#include "hipSYCL/runtime/generic/async_worker.hpp"
#include "hipSYCL/runtime/vk/vk_code_object.hpp"
#include "hipSYCL/runtime/vk/vk_native_objects.hpp"
#include "hipSYCL/runtime/vk/vk_profiling.hpp"
#include <mutex>
#include <optional>
#include <utility>
#include <vulkan/vulkan_raii.hpp>

namespace hipsycl {
namespace rt {

class vk_hardware_manager;
class vk_hardware_context;
struct vk_alloc_info;

struct vk_staging_allocation {
  vk_alloc_info *src;
  vk_alloc_info *dst;
};

// Maps command signal value to any temporary memory allocations
// that need freed asynchronously when it completes
struct vk_staging_allocation_map {
public:
  auto insert(uint64_t key, vk_staging_allocation &val);

  vk_staging_allocation get(uint64_t wait_value);

  void erase(uint64_t wait_value);

private:
  std::unordered_map<uint64_t, vk_staging_allocation> _alloc_map;
  mutable std::mutex _mutex;
};

class vk_queue : public inorder_queue {
public:
  vk_queue(vk_hardware_manager *hw_manager, std::size_t device_index);
  ~vk_queue();

  std::shared_ptr<dag_node_event> insert_event() override;
  std::shared_ptr<dag_node_event> create_queue_completion_event() override;

  result submit_memcpy(memcpy_operation &, const dag_node_ptr &) override;
  result submit_kernel(kernel_operation &, const dag_node_ptr &) override;
  result submit_prefetch(prefetch_operation &, const dag_node_ptr &) override;
  result submit_memset(memset_operation &, const dag_node_ptr &) override;

  result submit_queue_wait_for(const dag_node_ptr &evt) override;
  result submit_external_wait_for(const dag_node_ptr &node) override;

  result wait() override;

  device_id get_device() const override;
  void *get_native_type() const override;
  vk_hardware_context *get_dev_ctx() { return _dev_ctx; }
  uint64_t get_semaphore_counter_value() const {
    return _semaphore.getCounterValue();
  }
  vk::Semaphore get_semaphore() { return _semaphore; }

  result query_status(inorder_queue_status &status) override;

  result submit_sscp_kernel_from_code_object(
      hcf_object_id hcf_object, std::string_view kernel_name,
      const rt::hcf_kernel_info *kernel_info, const rt::range<3> &num_groups,
      const rt::range<3> &group_size, unsigned local_mem_size, void **args,
      std::size_t *arg_sizes, std::size_t num_args,
      const kernel_configuration &config) override;

  // Submits the currently open, batched command buffer (if any) to the
  // queue. Safe to call when no batch is open (no-op). Must be called
  // before anything (semaphore wait on the host, or on another queue)
  // observes a signal value that is part of an in-flight batch, otherwise
  // that wait can never be satisfied.
  void flush();

  // Like flush(), but only actually flushes if `signal_val` could still be
  // sitting unsubmitted in the currently open batch (i.e. is strictly
  // greater than the timeline value the open batch started at). Otherwise
  // `signal_val` is guaranteed to already have been submitted by an
  // earlier flush, and this is a no-op.
  void flush_value(uint64_t signal_val);

private:
  // Get a command-buffer ready to append a user command to, opening a new
  // batch if none is open.
  // `isolated` requests a command buffer that is not shared with other
  // operations: any currently open batch is flushed first, and the batch is
  // submitted by the matching end_command() rather than being left open for
  // further operations to join.
  vk::CommandBuffer begin_command(bool isolated = false);

  // Appends any follow-up commands to the command-buffer required after the
  // user command, then submits the batch (see flush()) if it was begun
  // isolated or has reached the configured batch size. Otherwise the batch is
  // left open for the next operation. Must pair with begin_command().
  void end_command();

  // Get an empty command-buffer from the list of command-buffers the queue owns
  vk::CommandBuffer get_command_buffer();

  // Cleanups objects for commands which have already completed.
  void retire_finished_cmd_bufs();

  vk_alloc_info *find_or_create_allocation(vk::DeviceAddress ptr,
                                           std::size_t size);

  void profile_if_enabled(operation &op, const dag_node_ptr &node);

  vk_staging_allocation setup_staging_buffers(vk_alloc_info *src_alloc_info,
                                              vk_alloc_info *dst_alloc_info,
                                              std::size_t size,
                                              vk::DeviceAddress src_ptr);

  void cleanup_staging_buffers(vk_staging_allocation temp_allocs, std::size_t size,
                               vk::DeviceAddress dst_ptr);

  // Members for tracking backend device
  vk_hardware_manager *_hw_manager;
  const std::size_t _device_index;
  vk_hardware_context *_dev_ctx;

  // Members for command submission
  uint32_t _cmd_buf_alloc_size =
      24; // Batch size of command-buffers to allocate
  std::unique_ptr<vk::raii::CommandPool> _cmd_pool;
  vk::raii::CommandBuffers _cmd_bufs; // Owns the RAII lifetime
  std::vector<vk::CommandBuffer> _available_cmd_bufs;
  struct vk_executing_cmd_buf {
    vk::CommandBuffer cmd_buf;
    // Keeps the query pools referenced by the command-buffer alive until
    // it has completed execution
    std::optional<vk_async_profiling> profiling;
  };
  std::map<uint64_t, vk_executing_cmd_buf> _executing_cmd_bufs; // ordered map

  // Members for owned member objects for staging buffers
  vk_staging_allocation_map _staging_allocs;

  // Members for profiling
  std::optional<vk_async_profiling> _profiling;
  bool _dev_has_khr_calibrated_timestamps;

  // Members for command synchronization
  uint64_t _timeline_value = 0;
  vk::raii::Semaphore _semaphore;
  // Timeline values of other queues, or of semaphores imported from the
  // application, that the next submission has to wait on
  std::vector<sycl::ext::acpp::vk_event_native_handle> _wait_deps;
  worker_thread _host_worker;

  // Guards all command-buffer batching state below (and the command
  // buffer pool), across the whole duration of an operation (not just
  // individual bookkeeping updates): with batching, a command buffer may
  // stay open (partially recorded) across multiple calls, and dag_manager
  // can wait on / garbage-collect submitted nodes from a dedicated
  // background thread concurrently with new submissions or an
  // explicit wait() on another  thread.
  //
  // Recursive so that a cross-queue dependency resolved while
  // already holding this queue's own lock (the cyclic-dependency case
  // flush() guards against) does not deadlock against itself.
  mutable std::recursive_mutex _mutex;

  // State of the command-buffer currently being recorded into, if any.
  struct cmd_batch {
    vk::CommandBuffer cmd_buf = nullptr;
    std::size_t op_count = 0;
    // Timeline value the queue was at when the batch was opened.
    uint64_t wait_value = 0;
    // Set by begin_command(isolated), the batch is submitted by end_command().
    bool isolated = false;

    bool is_open() const { return static_cast<bool>(cmd_buf); }
    bool is_full(std::size_t limit) const {
      return limit != 0 && op_count >= limit;
    }
    // Whether `signal_val` could still be unsubmitted in this batch.
    bool may_contain(uint64_t signal_val) const {
      return is_open() && signal_val > wait_value;
    }
    // Marks the batch closed and returns its command buffer.
    vk::CommandBuffer close() {
      op_count = 0;
      isolated = false;
      return std::exchange(cmd_buf, nullptr);
    }
  };

  // Configurable via env var. 0 means unlimited.
  std::size_t _cmd_batch_size_limit = 1;
  cmd_batch _batch;

  // Members for SSCP
  vk_sscp_code_object_invoker _sscp_invoker;
  std::shared_ptr<kernel_cache> _kernel_cache;
  common::spin_lock _sscp_submission_spin_lock;
  glue::jit::cxx_argument_mapper _arg_mapper;
  kernel_configuration _config;
  glue::jit::reflection_map _reflection_map;
};

} // namespace rt
} // namespace hipsycl
