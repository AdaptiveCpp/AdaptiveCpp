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
#include "hipSYCL/common/settings.hpp"
#include "hipSYCL/common/detail/native_path.hpp"


#include <string>
#include <fstream>
#ifdef _WIN32
#include <system_error>
#include <windows.h>
#endif

namespace hipsycl {
namespace common::settings {

namespace {

std::unordered_map<std::string, std::string> parse_config_file(const std::string& filename){
  std::ifstream file{native_path::from_utf8(filename).c_str()};
  std::unordered_map<std::string, std::string> result;
  if(file.is_open()) {
    std::string line;
    while (std::getline(file, line)) {
      auto equal_pos = line.find("=");
      if(equal_pos != std::string::npos) {
        std::string key = line.substr(0, equal_pos);
        if(equal_pos+1 < line.length()) {
          result[key] = line.substr(equal_pos+1);
        }
      }
    }
  }

  return result;
}

void trim(std::string& str) {
  str.erase(0, str.find_first_not_of("\t\n\v\f\r "));
  str.erase(str.find_last_not_of("\t\n\v\f\r ") + 1);
}

bool default_allocation_tracking = true;

}

#ifdef _WIN32
std::optional<std::string> detail::get_path_environment_variable(const std::string& name) {
  const auto wide_name = native_path::from_utf8(name);
  std::wstring value(256, L'\0');
  for(;;) {
    SetLastError(ERROR_SUCCESS);
    DWORD length = GetEnvironmentVariableW(wide_name.c_str(), value.data(),
                                           static_cast<DWORD>(value.size()));
    if(length == 0) {
      DWORD error = GetLastError();
      if(error == ERROR_ENVVAR_NOT_FOUND)
        return std::nullopt;
      if(error != ERROR_SUCCESS)
        throw std::system_error(error, std::system_category());
    }
    if(length < value.size()) {
      value.resize(length);
      return native_path::to_utf8(value);
    }
    value.resize(length);
  }
}
#endif

bool try_retrieve_path_setting(const std::string& name, std::string& out) {
#ifdef _WIN32
  const auto key = detail::generate_configuration_identifier(name);
  auto value = detail::get_path_environment_variable(key);
  if(!value) {
    const auto legacy_key = detail::generate_configuration_identifier(name, true);
    value = detail::get_path_environment_variable(legacy_key);
  }
  if(value && !value->empty()) {
    out = *value;
    return true;
  }
  return settings_config_file::get().retrieve_setting(key, out);
#else
  return try_retrieve_settings_variable(name, out);
#endif
}

bool get_default_enable_allocation_tracking() {
  return __atomic_load_n(&default_allocation_tracking, __ATOMIC_RELAXED);
}

void force_default_enable_allocation_tracking(bool v) {
  __atomic_store_n(&default_allocation_tracking, v, __ATOMIC_RELAXED);
}

void settings_config_file::load_file(const std::string& filename) {
  auto kv_map = parse_config_file(filename);
  
  for(const auto& entry : kv_map) {
    std::string key = entry.first;
    std::string value = entry.second;
    trim(key);
    trim(value);
    _values[key] = value;
  }
}

settings_config_file::settings_config_file() {
  std::string app_filename, app_directory;
  common::filesystem::get_this_executable_path(&app_filename, &app_directory);
  if(!app_directory.empty()){
    std::string acpp_config_file =
        common::filesystem::join_path(app_directory, "acpp-config.cfg");
    if(common::filesystem::exists(acpp_config_file)) {
      load_file(acpp_config_file);
    }
    if(!app_filename.empty()) {
      std::string app_config_file = common::filesystem::join_path(
          app_directory, "acpp-config-" + app_filename + ".cfg");
      if(common::filesystem::exists(app_config_file)) {
        load_file(app_config_file);
      }
    }
  }
}

bool settings_config_file::retrieve_setting(const std::string& key, std::string& value) const {
  auto it = _values.find(key);
  if(it != _values.end()) {
    value = it->second;
    return true;
  }
  return false;
}

settings_config_file& settings_config_file::get() {
  static settings_config_file cfg;
  return cfg;
}


}
}
