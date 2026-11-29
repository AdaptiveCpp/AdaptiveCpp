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
#include "hipSYCL/common/filesystem.hpp"
#include "hipSYCL/common/appdb.hpp"
#include "hipSYCL/common/config.hpp"
#include "hipSYCL/common/stable_running_hash.hpp"
#include "hipSYCL/common/debug.hpp"
#include "hipSYCL/common/detail/native_path.hpp"

#include "hipSYCL/common/settings.hpp"

#include <fstream>
#include <memory>
#include <random>
#include <cassert>

#ifndef _WIN32
#include <dlfcn.h>
#include <unistd.h>
#include <sys/types.h>
#include <pwd.h>
#include <limits.h>
#else
#include <windows.h>
#include <climits>
#include <system_error>
#endif

#include HIPSYCL_CXX_FILESYSTEM_HEADER
namespace fs = HIPSYCL_CXX_FILESYSTEM_NAMESPACE;

#ifdef _WIN32
namespace hipsycl::common::native_path {
namespace {

int conversion_length(std::size_t size) {
  if(size > INT_MAX)
    throw std::system_error(std::make_error_code(std::errc::value_too_large),
                            "Path exceeds Win32 conversion limit");
  return static_cast<int>(size);
}

std::wstring widen(const std::string& input, UINT code_page, DWORD flags) {
  if(input.empty())
    return {};
  int length = conversion_length(input.size());
  int size = MultiByteToWideChar(code_page, flags, input.data(), length, nullptr, 0);
  if(!size)
    throw std::system_error(GetLastError(), std::system_category());
  std::wstring result(size, L'\0');
  if(!MultiByteToWideChar(code_page, flags, input.data(), length, result.data(), size))
    throw std::system_error(GetLastError(), std::system_category());
  return result;
}

}

std::wstring from_utf8(const std::string& path) {
  return widen(path, CP_UTF8, MB_ERR_INVALID_CHARS);
}

std::string to_utf8(const std::wstring& path) {
  if(path.empty())
    return {};
  int length = conversion_length(path.size());
  int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, path.data(),
                                 length, nullptr, 0, nullptr, nullptr);
  if(!size)
    throw std::system_error(GetLastError(), std::system_category());
  std::string result(size, '\0');
  if(!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, path.data(), length,
                          result.data(), size, nullptr, nullptr))
    throw std::system_error(GetLastError(), std::system_category());
  return result;
}

std::string ansi_to_utf8(const std::string& path) {
  return to_utf8(widen(path, CP_ACP, 0));
}

std::wstring module_filename(const char* module_name) {
  HMODULE module = nullptr;
  if(module_name) {
    module = GetModuleHandleW(from_utf8(module_name).c_str());
    if(!module)
      return {};
  }
  std::wstring path(MAX_PATH, L'\0');
  for(;;) {
    DWORD length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    if(length < path.size()) {
      path.resize(length);
      return path;
    }
    path.resize(path.size() * 2);
    if (path.size() >= 1024 * 1024) // 1MB paths? sure. I think it's time to give up...
      return path;
  }
}

}
#endif

namespace hipsycl {
namespace common {
namespace filesystem {

namespace {

fs::path make_path(const std::string& path) {
  return fs::path{native_path::from_utf8(path)};
}

std::string path_string(const fs::path& path) {
  return native_path::to_utf8(path.native());
}

template<class T>
inline T random_number() {
  thread_local std::random_device rd;
  thread_local std::mt19937 gen{rd()};
  thread_local std::uniform_int_distribution<T> distribution{0};

  return distribution(gen);
}

}


std::string get_lib_directory() {

  std::vector<fs::path> paths;
#ifndef _WIN32
  Dl_info info;
  if (dladdr(reinterpret_cast<void*>(&get_install_directory), &info)) {
    auto lib_path = fs::path{info.dli_fname}.parent_path();
    paths.emplace_back(lib_path);
  }
  
#else
  auto path = native_path::module_filename(HIPSYCL_COMMON_LIBRARY_NAME);
  if(!path.empty())
    paths.emplace_back(fs::path{path}.parent_path());
  
#endif
  if(paths.empty() || !fs::is_directory(paths.back())) {
    return path_string(fs::path{native_path::from_utf8(HIPSYCL_INSTALL_PREFIX)} / "lib");
  }
  return path_string(paths.back());
}

std::string get_install_directory() {
  auto lib_path = make_path(get_lib_directory());
  if(lib_path.has_parent_path())
    return path_string(lib_path.parent_path());
  return path_string(lib_path);
}


std::string get_this_executable_path(std::string* filename,
                                    std::string* directory) {
  auto get_path = []() -> fs::path {
#ifndef _WIN32
    char result[PATH_MAX];
    ssize_t num_read = readlink("/proc/self/exe", result, PATH_MAX);
    if (num_read >= 0 && num_read <= PATH_MAX - 1) {
      result[num_read] = '\0';
      return fs::path{result};
    }
    return fs::path{};
#else
    return fs::path{native_path::module_filename(nullptr)};
#endif
  };

  fs::path path = get_path();
  if(filename)
    *filename = path_string(path.filename());
  if(directory)
    *directory = path_string(path.parent_path());
  return path_string(path);
}

std::string join_path(const std::string& base, const std::string& extra) {
  return path_string(make_path(base) / make_path(extra));
}

std::string
join_path(const std::string &base,
          const std::vector<std::string> &additional_components) {
  std::string current = base;
  for(const auto& extra : additional_components) {
    current = join_path(current, extra);
  }
  return current;
}

std::vector<std::string> list_regular_files(const std::string& directory, std::error_code &EC) {
  fs::path p = make_path(directory);
  std::vector<std::string> result;
  for(const fs::directory_entry& entry : fs::directory_iterator(p, EC)) {
    if(fs::is_regular_file(entry.status())) {
      result.push_back(path_string(entry.path()));
    }
  }
  return result;
}

std::vector<std::string> list_regular_files(const std::string& directory,
                                            const std::string& extension,
                                            std::error_code &EC) { 
  
  auto all_files = list_regular_files(directory, EC);
  const auto& native_extension = native_path::from_utf8(extension);
  std::vector<std::string> result;
  for(const auto& f : all_files) {
    if(make_path(f).extension().native() == native_extension)
      result.push_back(f);
  }
  return result;
}

ACPP_COMMON_EXPORT std::string filename(const std::string& path) {
  return path_string(make_path(path).filename());
}

bool exists(const std::string& path) {
  return fs::exists(make_path(path));
}

std::string absolute(const std::string& path) {
  return path_string(fs::absolute(make_path(path)));
}

bool atomic_write(const std::string &filename, const std::string &data) {
  fs::path p = make_path(filename);

  std::string temp_file = std::to_string(random_number<std::size_t>())+".tmp";
  fs::path tmp_path = p.parent_path() / temp_file;

  std::ofstream ostr{tmp_path.c_str(), std::ios::binary|std::ios::out|std::ios::trunc};
  
  if(!ostr.is_open())
    return false;
  
  ostr.write(data.data(), data.size());
  ostr.close();

  fs::rename(tmp_path, p);

  return true;
}

bool remove(const std::string &filename) {
  try {
    return fs::remove(make_path(filename));
  } catch (const fs::filesystem_error&) {}
#ifdef _WIN32
  catch (const std::system_error&) {}
#endif
  return false;
}

persistent_storage &persistent_storage::get() {
  static persistent_storage t;
  return t;
}

persistent_storage::persistent_storage() {

  auto get_home = [](std::string &home_out, std::string &subdirectory) -> bool {
#ifndef _WIN32
    if(const char* home = std::getenv("XDG_DATA_HOME")) {
      home_out = home;
      subdirectory = "acpp";
      return true;
    }

    if (const char* home = std::getenv("HOME")) {
      home_out = home;
      subdirectory = ".acpp";
      return true;
    }

    const char* home = getpwuid(getuid())->pw_dir;
    if(home) {
      home_out = home;
      subdirectory = ".acpp";
      return true;
    }
#else
    if (auto lad = settings::detail::get_path_environment_variable("LOCALAPPDATA")) {
      home_out = *lad;
      subdirectory = "acpp";
      return true;
    }
#endif
    return false;
  };

  if(!settings::try_retrieve_path_setting("appdb_dir", _base_dir)) {
    std::string home, subdirectory;
    if (get_home(home, subdirectory)) {
      _base_dir = join_path(home, subdirectory);
    } else {
      _base_dir = path_string(fs::current_path() / ".acpp");
    }
  }

  std::string app_path = get_this_executable_path();
  _this_app_dir = generate_app_dir(app_path);

  _jit_cache_dir = join_path(_this_app_dir, "jit-cache");

  fs::create_directories(make_path(_base_dir));
  fs::create_directories(make_path(_this_app_dir));
  fs::create_directories(make_path(_jit_cache_dir));

  _this_app_db = std::make_unique<db::appdb>(generate_appdb_path(app_path));
}

std::string persistent_storage::generate_app_dir(const std::string& app_path) const {
  std::string app_subdirectory = "global";
  if(!app_path.empty()) {
    std::string app_filename = filename(app_path);

    stable_running_hash h;
    h(app_path.data(), app_path.size());
    app_subdirectory = app_filename + "-" + std::to_string(h.get_current_hash());
  }

  return path_string(make_path(_base_dir) / "apps" / make_path(app_subdirectory));
}

std::string persistent_storage::generate_app_db_filename() const {
  auto version = db::appdb::format_version;
  return "app.v"+std::to_string(version)+".db";
}

std::string persistent_storage::generate_appdb_path(const std::string& app_path) const {
  return join_path(generate_app_dir(app_path), generate_app_db_filename());
}

}
}
}

