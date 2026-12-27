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

#include "../sycl_test_suite.hpp"
#include "group_functions.hpp"

#ifdef HIPSYCL_ENABLE_GROUP_ALGORITHM_TESTS

BOOST_FIXTURE_TEST_SUITE(group_functions_tests, reset_device_fixture)

BOOST_AUTO_TEST_CASE_TEMPLATE(group_exclusive_scan_mul, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  const size_t elements_per_thread = 1;
  const auto   data_generator      = [](std::vector<T> &v, size_t local_size,
                                 size_t global_size) {
    for (size_t i = 0; i < global_size; ++i)
      v[i] = (i < 1) ? T{static_cast<T>(2)} : T{static_cast<T>(1)};
  };

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::exclusive_scan_over_group(
          g, local_value, detail::initialize_type<T>(10), std::multiplies<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * local_size] = detail::initialize_type<T>(10);
        for (size_t j = 1; j < local_size; ++j)
          expected[i * local_size + j] =
              expected[i * local_size + j - 1] * vOrig[i * local_size + j - 1];

        for (size_t j = i * local_size; j < (i + 1) * local_size; ++j) {
          T computed = vIn[j];
          BOOST_TEST(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j])
                         << " for case: init multiplication in group " << i);
          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_exclusive_scan, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  const size_t elements_per_thread = 1;
  const auto   data_generator      = [](std::vector<T> &v, size_t local_size,
                                 size_t global_size) {
    for (size_t i = 0; i < global_size; ++i)
      v[i] =
          detail::initialize_type<T>(i) + detail::get_offset<T>(global_size, global_size);
  };

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::exclusive_scan_over_group(g, local_value, std::plus<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * local_size] = T{};
        for (size_t j = 1; j < local_size; ++j)
          expected[i * local_size + j] =
              expected[i * local_size + j - 1] + vOrig[i * local_size + j - 1];

        for (size_t j = i * local_size; j < (i + 1) * local_size; ++j) {
          T computed = vIn[j];
          BOOST_TEST(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j])
                         << " for case: no init in group " << i);

          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::exclusive_scan_over_group(
          g, local_value, detail::initialize_type<T>(10), std::plus<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * local_size] = detail::initialize_type<T>(10);
        for (size_t j = 1; j < local_size; ++j)
          expected[i * local_size + j] =
              expected[i * local_size + j - 1] + vOrig[i * local_size + j - 1];

        for (size_t j = i * local_size; j < (i + 1) * local_size; ++j) {
          T computed = vIn[j];
          BOOST_TEST(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j])
                         << " for case: init in group " << i);
          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_exclusive_scan_ptr, T, test_types) {
  if constexpr(sizeof(T) == 1) {
    // Some issues on battlemage for char types. Miscompile by IGC?
    // Temporarily disable.
    sycl::queue q;
    if(q.get_device().get_backend() == sycl::backend::ocl) {
      return;
    }
  }

  if (sycl::device{}.get_backend() == sycl::backend::vk) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  const size_t elements_per_thread = 4;
  const auto   data_generator      = [](std::vector<T> &v, size_t local_size,
                                 size_t global_size) {
    for (size_t i = 0; i < global_size; ++i)
      v[i] = detail::initialize_type<T>(i) +
             detail::get_offset<T>(global_size, local_size * 2);
  };

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      auto local_size = g.get_local_range().size();
      auto start = acc.get_pointer() + (global_linear_id / local_size) * local_size * 2;
      auto end   = start + local_size * 2;
      auto out   = acc.get_pointer() + 2 * 4 * local_size +
                 (global_linear_id / local_size) * local_size * 2;

      sycl::joint_exclusive_scan(g, start.get(), end.get(), out.get(), std::plus<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * 2 * local_size] = T{};
        for (size_t j = 1; j < local_size * 2; ++j)
          expected[i * 2 * local_size + j] =
              expected[i * 2 * local_size + j - 1] + vOrig[i * 2 * local_size + j - 1];

        for (size_t j = i * 2 * local_size; j < (i + 1) * local_size * 2; ++j) {
          T computed = vIn[j + global_size * 2];
          BOOST_TEST(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j])
                         << " for case: no init in group " << i);

          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      auto local_size = g.get_local_range().size();
      auto start = acc.get_pointer() + (global_linear_id / local_size) * local_size * 2;
      auto end   = start + local_size * 2;
      auto out   = acc.get_pointer() + 2 * 4 * local_size +
                 (global_linear_id / local_size) * local_size * 2;

      sycl::joint_exclusive_scan(g, start.get(), end.get(), out.get(),
                                   detail::initialize_type<T>(10), std::plus<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * 2 * local_size] = detail::initialize_type<T>(10);
        for (size_t j = 1; j < local_size * 2; ++j)
          expected[i * 2 * local_size + j] =
              expected[i * 2 * local_size + j - 1] + vOrig[i * 2 * local_size + j - 1];

        for (size_t j = i * 2 * local_size; j < (i + 1) * local_size * 2; ++j) {
          T computed = vIn[j + global_size * 2];
          BOOST_TEST_REQUIRE(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j])
                         << " for case: init in group " << i);
          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(sub_group_exclusive_scan, T, test_types) {
  SKIP_IF_MOLTENVK(sycl::device{})
  if constexpr (!std::is_scalar_v<T>) {
    if (sycl::device{}.get_backend() == sycl::backend::vk) {
      BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
      return;
    }
  }

  if(!sycl::queue{}.get_device().is_host()) {
    const size_t   elements_per_thread = 1;
    const auto     data_generator      = [](std::vector<T> &v, size_t local_size,
                                  size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] =
            detail::initialize_type<T>(i) + detail::get_offset<T>(global_size, global_size);
    };

    {
      const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                      auto g, T local_value) {
        acc[global_linear_id] = sycl::exclusive_scan_over_group(sg, local_value, std::plus<T>());
      };
      const auto validation_function = [](const std::vector<T> &vIn,
                                          const std::vector<T> &vOrig,size_t subgroup_size, size_t local_size,
                                          size_t global_size) {
        std::vector<T> expected(vOrig.size());
        for (size_t i = 0; i < global_size / local_size; ++i) {
          expected[i * local_size] = T{};
          auto actual_warp_size    = local_size < subgroup_size ? local_size : subgroup_size;
          for (size_t j = 1; j < actual_warp_size; ++j)
            expected[i * local_size + j] =
                expected[i * local_size + j - 1] + vOrig[i * local_size + j - 1];

          for (size_t j = i * local_size; j < (i + 1) * actual_warp_size; ++j) {
            T computed = vIn[j];
            BOOST_TEST(detail::compare_type(expected[j], computed),
                      detail::type_to_string(computed)
                          << " at position " << j << " instead of "
                          << detail::type_to_string(expected[j]) << " for local_size "
                          << local_size << " and case: no init in group " << i);

            if (!detail::compare_type(expected[j], computed))
              break;
          }
        }
      };

      test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                            tested_function, validation_function);
    }

    {
      const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                      auto g, T local_value) {
        acc[global_linear_id] = sycl::exclusive_scan_over_group(
            sg, local_value, detail::initialize_type<T>(10), std::plus<T>());
      };
      const auto validation_function = [](const std::vector<T> &vIn,
                                          const std::vector<T> &vOrig,size_t subgroup_size, size_t local_size,
                                          size_t global_size) {
        std::vector<T> expected(vOrig.size());

        for (size_t i = 0; i < global_size / local_size; ++i) {
          expected[i * local_size] = detail::initialize_type<T>(10);
          auto actual_warp_size    = local_size < subgroup_size ? local_size : subgroup_size;
          for (size_t j = 1; j < actual_warp_size; ++j)
            expected[i * local_size + j] =
                expected[i * local_size + j - 1] + vOrig[i * local_size + j - 1];

          for (size_t j = i * local_size; j < (i + 1) * actual_warp_size; ++j) {
            T computed = vIn[j];
            BOOST_TEST(detail::compare_type(expected[j], computed),
                      detail::type_to_string(computed)
                          << " at position " << j << " instead of "
                          << detail::type_to_string(expected[j]) << " for local_size "
                          << local_size << " and case: init in group " << i);
            if (!detail::compare_type(expected[j], computed))
              break;
          }
        }
      };

      test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                            tested_function, validation_function);
    }
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_inclusive_scan_mul, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  const size_t elements_per_thread = 1;
  const auto   data_generator      = [](std::vector<T> &v, size_t local_size,
                                 size_t global_size) {
    for (size_t i = 0; i < global_size; ++i)
      v[i] = (i < 1) ? T{static_cast<T>(2)} : T{static_cast<T>(1)};
  };

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] =
          sycl::inclusive_scan_over_group(g, local_value, std::multiplies<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * local_size] = vOrig[i * local_size];
        for (size_t j = 1; j < local_size; ++j)
          expected[i * local_size + j] =
              expected[i * local_size + j - 1] * vOrig[i * local_size + j];

        for (size_t j = i * local_size; j < (i + 1) * local_size; ++j) {
          T computed = vIn[j];
          BOOST_TEST(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j])
                         << " for case: no init multiplication in group " << i);
          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_inclusive_scan, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  const size_t elements_per_thread = 1;
  const auto   data_generator      = [](std::vector<T> &v, size_t local_size,
                                 size_t global_size) {
    for (size_t i = 0; i < global_size; ++i)
      v[i] =
          detail::initialize_type<T>(i) + detail::get_offset<T>(global_size, global_size);
  };

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::inclusive_scan_over_group(g, local_value, std::plus<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * local_size] = vOrig[i * local_size];
        for (size_t j = 1; j < local_size; ++j)
          expected[i * local_size + j] =
              expected[i * local_size + j - 1] + vOrig[i * local_size + j];

        for (size_t j = i * local_size; j < (i + 1) * local_size; ++j) {
          T computed = vIn[j];
          BOOST_TEST(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j])
                         << " for case: no init in group " << i);
          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::inclusive_scan_over_group(
          g, local_value, std::plus<T>(), detail::initialize_type<T>(10));
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * local_size] = vOrig[i * local_size] + detail::initialize_type<T>(10);
        for (size_t j = 1; j < local_size; ++j)
          expected[i * local_size + j] =
              expected[i * local_size + j - 1] + vOrig[i * local_size + j];

        for (size_t j = i * local_size; j < (i + 1) * local_size; ++j) {
          T computed = vIn[j];
          BOOST_TEST(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j])
                         << " for case: init in group " << i);
          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_inclusive_scan_ptr, T, test_types) {
  if constexpr(sizeof(T) == 1) {
    // Some issues on battlemage for char types. Miscompile by IGC?
    // Temporarily disable.
    sycl::queue q;
    if(q.get_device().get_backend() == sycl::backend::ocl) {
      return;
    }
  }

  if (sycl::device{}.get_backend() == sycl::backend::vk) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  const size_t elements_per_thread = 4;
  const auto   data_generator      = [](std::vector<T> &v, size_t local_size,
                                 size_t global_size) {
    for (size_t i = 0; i < global_size; ++i)
      v[i] = detail::initialize_type<T>(i) +
             detail::get_offset<T>(global_size, local_size * 2);
  };

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      auto local_size = g.get_local_range().size();
      auto start = acc.get_pointer() + (global_linear_id / local_size) * local_size * 2;
      auto end   = start + local_size * 2;
      auto out   = acc.get_pointer() + 2 * 4 * local_size +
                 (global_linear_id / local_size) * local_size * 2;

      sycl::joint_inclusive_scan(g, start.get(), end.get(), out.get(), std::plus<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * 2 * local_size] = vOrig[i * 2 * local_size];
        for (size_t j = 1; j < local_size * 2; ++j)
          expected[i * 2 * local_size + j] =
              expected[i * 2 * local_size + j - 1] + vOrig[i * 2 * local_size + j];

        for (size_t j = i * 2 * local_size; j < (i + 1) * local_size * 2; ++j) {
          T computed = vIn[j + 2 * global_size];
          BOOST_TEST(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j]) << " for local_size "
                         << local_size << " and case: no init in group " << i);
          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }

  {
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      auto local_size = g.get_local_range().size();
      auto start = acc.get_pointer() + (global_linear_id / local_size) * local_size * 2;
      auto end   = start + local_size * 2;
      auto out   = acc.get_pointer() + 2 * 4 * local_size +
                 (global_linear_id / local_size) * local_size * 2;

      sycl::joint_inclusive_scan(g, start.get(), end.get(), out.get(),
                                   std::plus<T>(), detail::initialize_type<T>(10));
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig,size_t, size_t local_size,
                                        size_t global_size) {
      std::vector<T> expected(vOrig.size());

      for (size_t i = 0; i < global_size / local_size; ++i) {
        expected[i * 2 * local_size] =
            vOrig[i * 2 * local_size] + detail::initialize_type<T>(10);
        for (size_t j = 1; j < local_size * 2; ++j)
          expected[i * 2 * local_size + j] =
              expected[i * 2 * local_size + j - 1] + vOrig[i * 2 * local_size + j];

        for (size_t j = i * 2 * local_size; j < (i + 1) * local_size * 2; ++j) {
          T computed = vIn[j + 2 * global_size];
          BOOST_TEST(detail::compare_type(expected[j], computed),
                     detail::type_to_string(computed)
                         << " at position " << j << " instead of "
                         << detail::type_to_string(expected[j]) << " for local_size "
                         << local_size << " and case: init in group " << i);
          if (!detail::compare_type(expected[j], computed))
            break;
        }
      }
    };

    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);

    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  }
}


BOOST_AUTO_TEST_CASE_TEMPLATE(sub_group_inclusive_scan, T, test_types) {
  SKIP_IF_MOLTENVK(sycl::device{})
  if constexpr (!std::is_scalar_v<T>) {
    if (sycl::device{}.get_backend() == sycl::backend::vk) {
      BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
      return;
    }
  }

  if(!sycl::queue{}.get_device().is_host()) {
    if constexpr(std::is_same_v<T, double>) {
      if (!sycl::queue{}.get_device().has(sycl::aspect::fp64)) {
        BOOST_TEST_MESSAGE("Skipping test for double since device has no fp64 support");
        return;
      }
    }

    if constexpr(sizeof(T) == 8) {
      if (!sycl::queue{}.get_device().has(sycl::aspect::atomic64)) {
        BOOST_TEST_MESSAGE("Skipping test for 64-bit subgroup since device has no atomic64 support");
        return;
      }
    }

    const size_t   elements_per_thread = 1;
    const auto     data_generator      = [](std::vector<T> &v, size_t local_size,
                                  size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] =
            detail::initialize_type<T>(i) + detail::get_offset<T>(global_size, global_size);
    };

    {
      const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                      auto g, T local_value) {
        acc[global_linear_id] = sycl::inclusive_scan_over_group(sg, local_value, std::plus<T>());
      };
      const auto validation_function = [](const std::vector<T> &vIn,
                                          const std::vector<T> &vOrig, size_t subgroup_size, size_t local_size,
                                          size_t global_size) {
        std::vector<T> expected(vOrig.size());

        for (size_t i = 0; i < global_size / local_size; ++i) {
          expected[i * local_size] = vOrig[i * local_size];
          auto actual_warp_size    = local_size < subgroup_size ? local_size : subgroup_size;
          for (size_t j = 1; j < actual_warp_size; ++j)
            expected[i * local_size + j] =
                expected[i * local_size + j - 1] + vOrig[i * local_size + j];

          for (size_t j = i * local_size; j < (i + 1) * actual_warp_size; ++j) {
            T computed = vIn[j];
            BOOST_TEST(detail::compare_type(expected[j], computed),
                      detail::type_to_string(computed)
                          << " at position " << j << " instead of "
                          << detail::type_to_string(expected[j]) << " for local_size "
                          << local_size << " and case: no init in group " << i);
            if (!detail::compare_type(expected[j], computed))
              break;
          }
        }
      };

      test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                            tested_function, validation_function);
    }

    {
      const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                      auto g, T local_value) {
        acc[global_linear_id] = sycl::inclusive_scan_over_group(
            sg, local_value, std::plus<T>(), detail::initialize_type<T>(10));
      };
      const auto validation_function = [](const std::vector<T> &vIn,
                                          const std::vector<T> &vOrig, size_t subgroup_size, size_t local_size,
                                          size_t global_size) {
        std::vector<T> expected(vOrig.size());

        for (size_t i = 0; i < global_size / local_size; ++i) {
          expected[i * local_size] = vOrig[i * local_size] + detail::initialize_type<T>(10);
          auto actual_warp_size    = local_size < subgroup_size ? local_size : subgroup_size;
          for (size_t j = 1; j < actual_warp_size; ++j)
            expected[i * local_size + j] =
                expected[i * local_size + j - 1] + vOrig[i * local_size + j];

          for (size_t j = i * local_size; j < (i + 1) * actual_warp_size; ++j) {
            T computed = vIn[j];
            BOOST_TEST(detail::compare_type(expected[j], computed),
                      detail::type_to_string(computed)
                          << " at position " << j << " instead of "
                          << detail::type_to_string(expected[j]) << " for local_size "
                          << local_size << " and case: init in group " << i);
            if (!detail::compare_type(expected[j], computed))
              break;
          }
        }
      };

      test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                            tested_function, validation_function);
    }
  }
}
BOOST_AUTO_TEST_CASE_TEMPLATE(group_inclusive_scan_min, T, test_types) {
  if constexpr (std::is_arithmetic_v<T>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = static_cast<T>(local_size - (i % local_size));
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::inclusive_scan_over_group(g, local_value, sycl::minimum<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = vOrig[i * local_size];
        for (size_t j = 0; j < local_size; ++j) {
          T cur = vOrig[i * local_size + j];
          running = running < cur ? running : cur;
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_inclusive_scan_min for non-arithmetic type");
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_inclusive_scan_max, T, test_types) {
  if constexpr (std::is_arithmetic_v<T>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = static_cast<T>(i % local_size + 1);
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::inclusive_scan_over_group(g, local_value, sycl::maximum<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = vOrig[i * local_size];
        for (size_t j = 0; j < local_size; ++j) {
          T cur = vOrig[i * local_size + j];
          running = running > cur ? running : cur;
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_inclusive_scan_max for non-arithmetic type");
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_inclusive_scan_bit_and, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk &&
      !std::is_scalar_v<T>) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  if constexpr(std::is_integral_v<detail::elementType<T>>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = (i % local_size == 0) ? T{15} : ~T{0};
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::inclusive_scan_over_group(g, local_value, std::bit_and<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = vOrig[i * local_size];
        for (size_t j = 0; j < local_size; ++j) {
          running = running & vOrig[i * local_size + j];
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_inclusive_scan_bit_and for non-integer type");
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_inclusive_scan_bit_or, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk &&
      !std::is_scalar_v<T>) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  if constexpr(std::is_integral_v<detail::elementType<T>>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = (i % local_size == 0) ? T{0x5A} : T{0};
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::inclusive_scan_over_group(g, local_value, std::bit_or<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = vOrig[i * local_size];
        for (size_t j = 0; j < local_size; ++j) {
          running = running | vOrig[i * local_size + j];
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_inclusive_scan_bit_or for non-integer type");
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_inclusive_scan_bit_xor, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  if constexpr(std::is_integral_v<detail::elementType<T>>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = static_cast<T>(i % local_size + 1);
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::inclusive_scan_over_group(g, local_value, std::bit_xor<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = T{0}; // XOR identity is 0
        for (size_t j = 0; j < local_size; ++j) {
          running = running ^ vOrig[i * local_size + j];
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_inclusive_scan_bit_xor for non-integer type");
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_exclusive_scan_min, T, test_types) {
  if constexpr (std::is_arithmetic_v<T>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = static_cast<T>(local_size - (i % local_size));
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::exclusive_scan_over_group(
          g, local_value, std::numeric_limits<T>::max(), sycl::minimum<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = std::numeric_limits<T>::max();
        for (size_t j = 0; j < local_size; ++j) {
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
          T cur = vOrig[i * local_size + j];
          running = running < cur ? running : cur;
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_exclusive_scan_min for non-arithmetic type");
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_exclusive_scan_max, T, test_types) {
  if constexpr (std::is_arithmetic_v<T>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = static_cast<T>(i % local_size + 1);
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::exclusive_scan_over_group(
          g, local_value, std::numeric_limits<T>::lowest(), sycl::maximum<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = std::numeric_limits<T>::lowest();
        for (size_t j = 0; j < local_size; ++j) {
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
          T cur = vOrig[i * local_size + j];
          running = running > cur ? running : cur;
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_exclusive_scan_max for non-arithmetic type");
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_exclusive_scan_bit_and, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk &&
      !std::is_scalar_v<T>) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  if constexpr(std::is_integral_v<detail::elementType<T>>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = (i % local_size == 0) ? T{15} : ~T{0};
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::exclusive_scan_over_group(
          g, local_value, ~T{0}, std::bit_and<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = ~T{0};
        for (size_t j = 0; j < local_size; ++j) {
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
          running = running & vOrig[i * local_size + j];
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_exclusive_scan_bit_and for non-integer type");
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_exclusive_scan_bit_or, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk &&
      !std::is_scalar_v<T>) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  if constexpr(std::is_integral_v<detail::elementType<T>>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = (i % local_size == 0) ? T{0x5A} : T{0};
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::exclusive_scan_over_group(
          g, local_value, T{0}, std::bit_or<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = T{0};
        for (size_t j = 0; j < local_size; ++j) {
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
          running = running | vOrig[i * local_size + j];
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_exclusive_scan_bit_or for non-integer type");
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(group_exclusive_scan_bit_xor, T, test_types) {
  if (sycl::device{}.get_backend() == sycl::backend::vk) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  if constexpr(std::is_integral_v<detail::elementType<T>>) {
    const size_t elements_per_thread = 1;
    const auto data_generator = [](std::vector<T> &v, size_t local_size, size_t global_size) {
      for (size_t i = 0; i < global_size; ++i)
        v[i] = static_cast<T>(i % local_size + 1);
    };
    const auto tested_function = [](auto acc, size_t global_linear_id, sycl::sub_group sg,
                                    auto g, T local_value) {
      acc[global_linear_id] = sycl::exclusive_scan_over_group(
          g, local_value, T{0}, std::bit_xor<T>());
    };
    const auto validation_function = [](const std::vector<T> &vIn,
                                        const std::vector<T> &vOrig, size_t, size_t local_size,
                                        size_t global_size) {
      for (size_t i = 0; i < global_size / local_size; ++i) {
        T running = T{0};
        for (size_t j = 0; j < local_size; ++j) {
          T computed = vIn[i * local_size + j];
          BOOST_TEST(detail::compare_type(running, computed),
                     detail::type_to_string(computed) << " at position " << j
                     << " instead of " << detail::type_to_string(running) << " for group " << i);
          if (!detail::compare_type(running, computed))
            break;
          running = running ^ vOrig[i * local_size + j];
        }
      }
    };
    test_nd_group_function_1d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
    test_nd_group_function_2d<T>(elements_per_thread, data_generator,
                                           tested_function, validation_function);
  } else {
    BOOST_TEST_MESSAGE("Skipping group_exclusive_scan_bit_xor for non-integer type");
  }
}

BOOST_AUTO_TEST_CASE(group_scan_mixed_type_alignment) {
  if (sycl::device{}.get_backend() == sycl::backend::vk) {
    BOOST_TEST_MESSAGE("group functions not yet stable on VK backend");
    return;
  }

  sycl::queue q;
  // local_size * sizeof(int32_t) = 12, which is not a multiple of alignof(int64_t) = 8.
  constexpr size_t local_size = 3;
  constexpr int64_t init = 10;
  std::vector<int32_t> input{1, 2, 3};
  std::vector<int64_t> excl_out(local_size, 0);
  std::vector<int64_t> incl_out(local_size, 0);

  {
    sycl::buffer<int32_t, 1> in_buf(input.data(), sycl::range<1>{local_size});
    sycl::buffer<int64_t, 1> excl_buf(excl_out.data(), sycl::range<1>{local_size});
    sycl::buffer<int64_t, 1> incl_buf(incl_out.data(), sycl::range<1>{local_size});

    q.submit([&](sycl::handler &cgh) {
      auto in_acc = in_buf.get_access<sycl::access::mode::read>(cgh);
      auto excl_acc = excl_buf.get_access<sycl::access::mode::write>(cgh);
      auto incl_acc = incl_buf.get_access<sycl::access::mode::write>(cgh);

      cgh.parallel_for(
          sycl::nd_range<1>{sycl::range<1>{local_size}, sycl::range<1>{local_size}},
          [=](sycl::nd_item<1> it) {
            const size_t gid = it.get_global_linear_id();
            const int32_t v = in_acc[gid];
            auto g = it.get_group();
            excl_acc[gid] = sycl::exclusive_scan_over_group(
                g, v, init, std::plus<int64_t>{});
            incl_acc[gid] = sycl::inclusive_scan_over_group(
                g, v, std::plus<int64_t>{}, init);
          });
    });
    q.wait_and_throw();
  }

  const std::vector<int64_t> expected_excl{10, 11, 13};
  const std::vector<int64_t> expected_incl{11, 13, 16};
  for (size_t i = 0; i < local_size; ++i) {
    BOOST_TEST(excl_out[i] == expected_excl[i]);
    BOOST_TEST(incl_out[i] == expected_incl[i]);
  }
}

BOOST_AUTO_TEST_SUITE_END()

#endif
