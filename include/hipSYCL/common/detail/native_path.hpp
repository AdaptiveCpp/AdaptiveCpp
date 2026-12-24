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
#ifndef ACPP_COMMON_DETAIL_NATIVE_PATH_HPP
#define ACPP_COMMON_DETAIL_NATIVE_PATH_HPP

#include "hipSYCL/common/export.hpp"
#include <string>

namespace hipsycl::common::native_path {

#ifdef _WIN32
ACPP_COMMON_EXPORT std::wstring from_utf8(const std::string& path);
ACPP_COMMON_EXPORT std::string to_utf8(const std::wstring& path);
ACPP_COMMON_EXPORT std::string ansi_to_utf8(const std::string& path);
/// Returns a path to the module or the current executable if module_name is null
ACPP_COMMON_EXPORT std::wstring module_filename(const char* module_name);
#else
inline const std::string& from_utf8(const std::string& path) { return path; }
inline const std::string& to_utf8(const std::string& path) { return path; }
#endif

}

#endif
