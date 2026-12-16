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
#ifndef HIPSYCL_COMMON_FILESYSTEM_HPP
#define HIPSYCL_COMMON_FILESYSTEM_HPP

#include <optional>
#include <string>
#include <vector>
#include <memory>
#include <atomic>

#include "appdb.hpp"


namespace hipsycl {
namespace common {

namespace filesystem {

// Path strings use UTF-8 on Windows and native filename bytes on POSIX
ACPP_COMMON_EXPORT std::string get_install_directory();
ACPP_COMMON_EXPORT std::string get_lib_directory();
// returns path to running program.
// if filename/directory are not null, stores the filename and 
// containing directory in them.
ACPP_COMMON_EXPORT std::string
get_this_executable_path(std::string* filename = nullptr,
                         std::string* directory = nullptr);

ACPP_COMMON_EXPORT std::string join_path(const std::string& base, const std::string& extra);

ACPP_COMMON_EXPORT bool exists(const std::string& path);

ACPP_COMMON_EXPORT std::string absolute(const std::string& path);

ACPP_COMMON_EXPORT std::string
join_path(const std::string &base,
          const std::vector<std::string> &additional_components);

ACPP_COMMON_EXPORT std::vector<std::string> list_regular_files(const std::string &directory,
                                            std::error_code &EC);
ACPP_COMMON_EXPORT std::vector<std::string> list_regular_files(const std::string &directory,
                                            const std::string &extension,
                                            std::error_code &EC);
ACPP_COMMON_EXPORT std::string filename(const std::string& path);
/// Writes data atomically to filename
ACPP_COMMON_EXPORT bool atomic_write(const std::string& filename, const std::string& data);

/// Removes a file, returns true if successful.
ACPP_COMMON_EXPORT bool remove(const std::string &filename);

class ACPP_COMMON_EXPORT persistent_storage {
public:
  static persistent_storage& get();

  const std::string& get_base_dir() const {
    return _base_dir;
  }

  std::string generate_app_dir(const std::string& app_path) const;
  std::string generate_appdb_path(const std::string& app_path) const;

  const std::string& get_this_app_dir() const {
    return _this_app_dir;
  }

  const std::string& get_jit_cache_dir() const {
    return _jit_cache_dir;
  }

  db::appdb& get_this_app_db() {
    return *_this_app_db;
  }

  // Generates just the expected name of the file, without directories.
  std::string generate_app_db_filename() const;
private:

  persistent_storage();

  std::string _base_dir;
  std::string _this_app_dir;
  std::string _jit_cache_dir;

  std::unique_ptr<db::appdb> _this_app_db;
};

}

}
}

#endif
