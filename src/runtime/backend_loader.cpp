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
#include "hipSYCL/runtime/backend_loader.hpp"
#include "hipSYCL/common/config.hpp"
#include "hipSYCL/common/debug.hpp"
#include "hipSYCL/common/dylib_loader.hpp"
#include "hipSYCL/common/filesystem.hpp"
#include "hipSYCL/runtime/application.hpp"
#include "hipSYCL/runtime/device_id.hpp"

#include <cassert>

#ifndef _WIN32
#include <dlfcn.h>
#else
#include <windows.h>
#endif

#include HIPSYCL_CXX_FILESYSTEM_HEADER
namespace fs = HIPSYCL_CXX_FILESYSTEM_NAMESPACE;

namespace {

using namespace hipsycl::common;
bool load_plugin(const std::string &filename, void *&handle_out,
                 std::string &backend_name_out) {
  std::string message = "";
  if (void *handle = load_library(filename, message)) {
    if (void *symbol = get_symbol_from_library(
            handle, "hipsycl_backend_plugin_get_name", message)) {
      auto get_name =
          reinterpret_cast<decltype(&hipsycl_backend_plugin_get_name)>(symbol);

      handle_out = handle;
      backend_name_out = get_name();

      return true;
    } else {
      if (!message.empty()) {
        HIPSYCL_DEBUG_WARNING << "[backend_loader] " << message << std::endl;
        message = "";
      }
      close_library(handle, message);
      if (!message.empty()) {
        HIPSYCL_DEBUG_ERROR << "[backend_loader] " << message << std::endl;
      }
      return false;
    }
  } else {
    if (!message.empty()) {
      HIPSYCL_DEBUG_WARNING << "[backend_loader] " << message << std::endl;
    }
    return false;
  }
}

hipsycl::rt::backend *create_backend(void *plugin_handle) {
  assert(plugin_handle);

  std::string message;
  if (void *symbol = get_symbol_from_library(
          plugin_handle, "hipsycl_backend_plugin_create", message)) {
    auto create_backend_func =
        reinterpret_cast<decltype(&hipsycl_backend_plugin_create)>(symbol);

    return create_backend_func();
  } else if (!message.empty()) {
    HIPSYCL_DEBUG_WARNING << "[backend_loader] " << message << std::endl;
  }
  return nullptr;
}

std::vector<fs::path> get_plugin_search_paths()
{
  std::vector<fs::path> paths;

  auto add_unique_dir = [&](fs::path candidate) {
    if (candidate.empty())
      return;

    std::error_code ec;
    if (!fs::is_directory(candidate, ec))
      return;

    for (const auto& existing : paths) {
      if (fs::equivalent(candidate, existing, ec))
        return;
    }

    paths.emplace_back(std::move(candidate));
  };

#ifndef _WIN32
  constexpr const char* backend_lib_folder = "lib";
  constexpr char path_list_sep = ':';
#else
  constexpr const char* backend_lib_folder = "bin";
  constexpr char path_list_sep = ';';
#endif

  // 1. Highest priority: explicit user override via ACPP_RT_PLUGIN_PATH (supports PATH-style lists)
  if (const char* env_p = std::getenv("ACPP_RT_PLUGIN_PATH")) {
    std::string_view env_view{env_p};
    size_t start = 0;
    while (start <= env_view.size()) {
      size_t end = env_view.find(path_list_sep, start);
      std::string_view token = (end == std::string_view::npos)
                                   ? env_view.substr(start)
                                   : env_view.substr(start, end - start);
      if (!token.empty()) {
        fs::path p{token};
#ifdef _WIN32
        std::error_code ec;
        if (fs::is_directory(p, ec))
          AddDllDirectory(p.c_str());
#endif
        add_unique_dir(std::move(p));
      }
      if (end == std::string_view::npos)
        break;
      start = end + 1;
    }
  }

  // 2. Relative to the loaded libacpp-rt shared library (installed layout + CMake build tree)
#ifndef _WIN32
  Dl_info info;
  if (dladdr(reinterpret_cast<void*>(&get_plugin_search_paths), &info) && info.dli_fname) {
    fs::path rt_dir = fs::path{info.dli_fname}.parent_path();
    add_unique_dir(rt_dir / "hipSYCL");
    add_unique_dir(rt_dir); // Allows running directly from CMake build directory without env vars
  }
#else
  if (HMODULE handle = GetModuleHandleA(HIPSYCL_RT_LIBRARY_NAME)) {
    std::vector<char> path_buffer(MAX_PATH);
    while (GetModuleFileNameA(handle, path_buffer.data(), static_cast<DWORD>(path_buffer.size())) == path_buffer.size()) {
      if (path_buffer.size() >= 1024 * 1024)
        break;
      path_buffer.resize(path_buffer.size() * 2);
    }
    fs::path rt_dir = fs::path{path_buffer.data()}.parent_path();
    AddDllDirectory(rt_dir.c_str());
    add_unique_dir(rt_dir / "hipSYCL");
    add_unique_dir(rt_dir);
  }
#endif

  // 3. Relocatable install directory derived from filesystem helper
  if (auto install_dir = hipsycl::common::filesystem::get_install_directory(); !install_dir.empty()) {
    fs::path lib_dir = fs::path{install_dir} / backend_lib_folder;
#ifdef _WIN32
    AddDllDirectory(lib_dir.c_str());
#endif
    add_unique_dir(lib_dir / "hipSYCL");
  }

  // 4. Hardcoded CMake install prefix fallback
  add_unique_dir(fs::path{HIPSYCL_INSTALL_PREFIX} / backend_lib_folder / "hipSYCL");

  return paths;
}

bool is_plugin_active(const std::string& name)
{
  auto backends_active = hipsycl::rt::application::get_settings().get<hipsycl::rt::setting::visibility_mask>();
  if(backends_active.empty())
    return true;
  if(name == "omp") // we always need a cpu backend
    return true;

  hipsycl::rt::backend_id id;
  if(name == "cuda") {
    id = hipsycl::rt::backend_id::cuda;
  } else if(name == "hip") {
    id = hipsycl::rt::backend_id::hip;
  } else if(name == "ze") {
    id = hipsycl::rt::backend_id::level_zero;
  } else if(name == "ocl") {
    id = hipsycl::rt::backend_id::ocl;
  } else if(name == "metal") {
    id = hipsycl::rt::backend_id::metal;
  } else if(name == "vk") {
    id = hipsycl::rt::backend_id::vk;
  }
  return backends_active.find(id) != backends_active.cend();
}

}

namespace hipsycl {
namespace rt {

void backend_loader::query_backends() {
  std::vector<fs::path> backend_lib_paths = get_plugin_search_paths();

#ifdef __APPLE__
  constexpr std::string_view shared_lib_extension = ".dylib";
  constexpr std::string_view plugin_prefix = "librt-backend-";
#elif defined(_WIN32)
  constexpr std::string_view shared_lib_extension = ".dll";
  constexpr std::string_view plugin_prefix = "rt-backend-";
#else
  constexpr std::string_view shared_lib_extension = ".so";
  constexpr std::string_view plugin_prefix = "librt-backend-";
#endif

  for (const fs::path& backend_lib_path : backend_lib_paths) {
    std::error_code ec;
    if (!fs::is_directory(backend_lib_path, ec)) {
      HIPSYCL_DEBUG_INFO << "backend_loader: Backend lib search path candidate does not exist: "
                         << backend_lib_path << std::endl;
      continue;
    }

    HIPSYCL_DEBUG_INFO << "backend_loader: Searching path for backend libs: '"
                       << backend_lib_path << "'" << std::endl;

    for (const fs::directory_entry& entry : fs::directory_iterator(backend_lib_path, ec)) {
      if (!entry.is_regular_file(ec))
        continue;

      const fs::path p = entry.path();
      const std::string filename = p.filename().string();

      if (p.extension() != shared_lib_extension ||
          filename.rfind(plugin_prefix, 0) != 0) {
        continue;
      }

      std::string backend_name;
      void* handle = nullptr;
      if (load_plugin(p.string(), handle, backend_name)) {
        if (!has_backend(backend_name) && is_plugin_active(backend_name)) {
          HIPSYCL_DEBUG_INFO << "backend_loader: Successfully opened plugin: " << p
                             << " for backend '" << backend_name << "'"
                             << std::endl;
          _handles.emplace_back(std::make_pair(backend_name, handle));
        } else {
          std::string message;
          close_library(handle, message);
          if (!message.empty()) {
            HIPSYCL_DEBUG_ERROR << "[backend_loader] " << message << std::endl;
          }
        }
      }
    }
  }
}

backend_loader::~backend_loader() {
  for (auto &handle : _handles) {
    assert(handle.second);

    std::string message;
    close_library(handle.second, message);
    if (!message.empty()) {
      HIPSYCL_DEBUG_ERROR << "[backend_loader] " << message << std::endl;
    }
  }
}

std::size_t backend_loader::get_num_backends() const { return _handles.size(); }

std::string backend_loader::get_backend_name(std::size_t index) const {
  assert(index < _handles.size());
  return _handles[index].first;
}

bool backend_loader::has_backend(const std::string &name) const {
  for (const auto &h : _handles) {
    if (h.first == name)
      return true;
  }

  return false;
}

backend *backend_loader::create(std::size_t index) const {
  assert(index < _handles.size());
  
  return create_backend(_handles[index].second);
}

backend *backend_loader::create(const std::string &name) const {
  
  for (std::size_t i = 0; i < _handles.size(); ++i) {
    if (_handles[i].first == name)
      return create(i);
  }

  return nullptr;
}

} // namespace rt
} // namespace hipsycl
