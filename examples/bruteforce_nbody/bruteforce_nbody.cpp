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

#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <fstream>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include "bruteforce_nbody.hpp"
#include "model.hpp"


arithmetic_type mirror_position(const arithmetic_type mirror_pos,
                                const arithmetic_type position)
{
  arithmetic_type delta = sycl::fabs(mirror_pos - position);
  return (position <= mirror_pos) ?
        mirror_pos + delta : mirror_pos - delta;
}

int get_num_iterations_per_output_step()
{
  char* val = std::getenv("NBODY_ITERATIONS_PER_OUTPUT");
  if(!val)
    return 10;
  return std::stoi(val);
}


int main()
{
  const int iterations_per_output =
      get_num_iterations_per_output_step();

  std::vector<particle_type> particles;
  std::vector<vector_type> velocities;

  arithmetic_type particle_mass = total_mass / num_particles;

  random_particle_cloud particle_distribution0{
    vector_type{0.0f, 100.0f, 0.0f},
    vector_type{10.0f, 15.0f, 11.0f},
    particle_mass, 0.1f * particle_mass,
    vector_type{0.0f, -26.0f, 5.0f},
    vector_type{5.0f, 20.0f, 12.f}
  };


  random_particle_cloud particle_distribution1{
    vector_type{50.0f, 5.0f, 0.0f},
    vector_type{17.0f, 7.0f, 5.0f},
    particle_mass, 0.1f * particle_mass,
    vector_type{-5.f, 20.0f, 1.0f},
    vector_type{18.0f, 11.f, 8.f}
  };

  random_particle_cloud particle_distribution2{
    vector_type{-50.0f, -100.0f, 0.0f},
    vector_type{10.0f, 10.0f, 14.0f},
    particle_mass, 0.1f * particle_mass,
    vector_type{5.f, 5.0f, -1.0f},
    vector_type{10.0f, 6.f, 5.f}
  };

  particle_distribution0.sample(0.2 * num_particles,
                                particles, velocities);

  std::vector<particle_type> particles_cloud1, particles_cloud2;
  std::vector<vector_type> velocities_cloud1, velocities_cloud2;
  particle_distribution1.sample(0.4 * num_particles,
                                particles_cloud1, velocities_cloud1);

  particle_distribution2.sample(0.4 * num_particles,
                                particles_cloud2, velocities_cloud2);

  particles.insert(particles.end(),
                   particles_cloud1.begin(),
                   particles_cloud1.end());

  particles.insert(particles.end(),
                   particles_cloud2.begin(),
                   particles_cloud2.end());

  velocities.insert(velocities.end(),
                   velocities_cloud1.begin(),
                   velocities_cloud1.end());

  velocities.insert(velocities.end(),
                   velocities_cloud2.begin(),
                   velocities_cloud2.end());

  auto async_err_handler = [](sycl::exception_list exceptions) {
    for (std::exception_ptr const& e : exceptions) {
      try {
        std::rethrow_exception(e);
      } catch (sycl::exception const& ex) {
        std::cerr << "SYCL async exception: " << ex.what() << std::endl;
      }
    }
    std::exit(1);
  };

#ifdef USE_CPU_SELECTOR
  // sycl::queue q{sycl::default_selector_v, async_err_handler, sycl::property::queue::in_order{}};
  sycl::queue q{sycl::cpu_selector_v, async_err_handler, sycl::property::queue::in_order{}};
#else
  sycl::queue q{sycl::gpu_selector_v, async_err_handler, sycl::property::queue::in_order{}};
#endif

  particle_type* particles_buffer = sycl::malloc_device<particle_type>(particles.size(), q);
  vector_type* velocities_buffer = sycl::malloc_device<vector_type>(velocities.size(), q);
  vector_type* forces_buffer = sycl::malloc_device<vector_type>(particles.size(), q);

  q.copy(particles.data(), particles_buffer, particles.size());
  q.copy(velocities.data(), velocities_buffer, particles.size());

  auto execution_range = sycl::nd_range<1>{
      sycl::range<1>{((num_particles + local_size - 1) / local_size) * local_size},
      sycl::range<1>{local_size}
  };


  std::ofstream outputfile{"output.txt"};

  const std::size_t num_particles = particles.size();

  auto start_time = std::chrono::high_resolution_clock::now();
  double total_time = 0.0;
  std::size_t last_measured_iter = 0;

  const auto initial_particles = particles;

  for(std::size_t t = 0; t < num_timesteps; ++t)
  {
    // Submit force calculation
    q.submit([&](sycl::handler& cgh){

      auto scratch = sycl::local_accessor<particle_type, 1>{
        sycl::range<1>{local_size},
        cgh
      };

      cgh.parallel_for(execution_range,
                      [=](sycl::nd_item<1> tid){
        const std::size_t global_id = tid.get_global_id().get(0);
        const std::size_t local_id = tid.get_local_id().get(0);

        vector_type force{0.0f};

        const particle_type my_particle =
            (global_id < num_particles) ? particles_buffer[global_id] : particle_type{0.0f};

        for(size_t offset = 0; offset < num_particles; offset += local_size)
        {
          if(offset + local_id < num_particles)
            scratch[local_id] = particles_buffer[offset + local_id];
          else
            scratch[local_id] = particle_type{0.0f};

          sycl::group_barrier(tid.get_group());

          for(int i = 0; i < local_size; ++i)
          {
            const particle_type p = scratch[i];
            const vector_type p_direction = p.swizzle<0,1,2>();
            // 3 flops
            const vector_type R = p_direction - my_particle.swizzle<0,1,2>();

#if defined(NBODY_MATH_MODE) && NBODY_MATH_MODE == 1
            const arithmetic_type dist_sqr =
                sycl::fma(R.x(), R.x(),
                          sycl::fma(R.y(), R.y(),
                                    sycl::fma(R.z(), R.z(), gravitational_softening)));
            const arithmetic_type r_inv = sycl::rsqrt(dist_sqr);

            if(global_id != offset + i) {
              const arithmetic_type s = static_cast<arithmetic_type>(p.w()) * r_inv * r_inv * r_inv;
              force = sycl::fma(vector_type{s}, R, force);
            }
#elif defined(NBODY_MATH_MODE) && NBODY_MATH_MODE == 2
            const arithmetic_type dist_sqr =
                sycl::mad(R.x(), R.x(),
                          sycl::mad(R.y(), R.y(),
                                    sycl::mad(R.z(), R.z(), gravitational_softening)));
            const arithmetic_type r_inv = sycl::rsqrt(dist_sqr);

            if(global_id != offset + i) {
              const arithmetic_type s = static_cast<arithmetic_type>(p.w()) * r_inv * r_inv * r_inv;
              force = sycl::mad(vector_type{s}, R, force);
            }
#else
            const arithmetic_type r_inv =
                sycl::rsqrt(R.x()*R.x() + R.y()*R.y() + R.z()*R.z()
                                    + gravitational_softening);

            if(global_id != offset + i)
              force += static_cast<arithmetic_type>(p.w()) * r_inv * r_inv * r_inv * R;
#endif
          }

          sycl::group_barrier(tid.get_group());
        }

        if(global_id < num_particles)
          forces_buffer[global_id] = force;
      });
    });

    // Time integration
    q.parallel_for(execution_range,
                   [=](sycl::nd_item<1> tid){
      const size_t global_id = tid.get_global_id().get(0);

      if(global_id < num_particles)
      {
        particle_type p = particles_buffer[global_id];
        vector_type v = velocities_buffer[global_id];
        const vector_type acceleration = forces_buffer[global_id];

        // Bring v to the current state
        v += acceleration * dt;

        // Update position
        p.x() += v.x() * dt;
        p.y() += v.y() * dt;
        p.z() += v.z() * dt;

        // Reflect particle position and invert velocities
        // if particles exit the simulation cube
        if(static_cast<arithmetic_type>(p.x()) <= -half_cube_size)
        {
          v.x() = sycl::fabs(v.x());
          p.x() = mirror_position(-half_cube_size, p.x());
        }
        else if(static_cast<arithmetic_type>(p.x()) >= half_cube_size)
        {
          v.x() = -sycl::fabs(v.x());
          p.x() = mirror_position(half_cube_size, p.x());
        }

        if(static_cast<arithmetic_type>(p.y()) <= -half_cube_size)
        {
          v.y() = sycl::fabs(v.y());
          p.y() = mirror_position(-half_cube_size, p.y());
        }
        else if(static_cast<arithmetic_type>(p.y()) >= half_cube_size)
        {
          v.y() = -sycl::fabs(v.y());
          p.y() = mirror_position(half_cube_size, p.y());
        }

        if(static_cast<arithmetic_type>(p.z()) <= -half_cube_size)
        {
          v.z() = sycl::fabs(v.z());
          p.z() = mirror_position(-half_cube_size, p.z());
        }
        else if(static_cast<arithmetic_type>(p.z()) >= half_cube_size)
        {
          v.z() = -sycl::fabs(v.z());
          p.z() = mirror_position(half_cube_size, p.z());
        }

        particles_buffer[global_id] = p;
        velocities_buffer[global_id] = v;
      }
    });

    if(t % iterations_per_output == 0)
    {
      // This wait is only needed for the performance measurement.
      // We don't need it for the algorithm itself - but we don't want
      // to include the data transfer time in the measurement.
      q.wait();
      auto stop_time = std::chrono::high_resolution_clock::now();
      const double interval_time =
          std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time)
              .count() *
          1.e-9;
      total_time += interval_time;

      const std::size_t total_iters = t + 1;
      const std::size_t interval_iters = total_iters - last_measured_iter;
      last_measured_iter = total_iters;

      const std::size_t flops_per_iter =
          18 * num_particles * num_particles + 12 * num_particles;

      const double current_gflops =
          (interval_time > 0.0) ? (1.e-9 * flops_per_iter * interval_iters / interval_time) : 0.0;
      const double overall_gflops =
          (total_time > 0.0) ? (1.e-9 * flops_per_iter * total_iters / total_time) : 0.0;

      q.copy(particles_buffer, particles.data(), particles.size()).wait();

      if (t == 0) {
        std::vector<vector_type> forces_check(num_particles, vector_type{0.0f});
        q.copy(forces_buffer, forces_check.data(), num_particles).wait();
        bool has_nonzero_force = false;
        for (std::size_t i = 0; i < num_particles; ++i) {
          const float fx = forces_check[i].x();
          const float fy = forces_check[i].y();
          const float fz = forces_check[i].z();
          if (!(fx > -1e12f && fx < 1e12f && fy > -1e12f && fy < 1e12f && fz > -1e12f && fz < 1e12f)) {
            std::cerr << "Error: Out-of-bounds force values detected!" << std::endl;
            std::exit(1);
          }
          if (fx != 0.0f || fy != 0.0f || fz != 0.0f) {
            has_nonzero_force = true;
          }
        }
        if (!has_nonzero_force) {
          std::cerr << "Error: Force calculation kernel produced all zeros (silent backend failure)." << std::endl;
          std::exit(1);
        }
      }

      if (t == 0) {
        bool moved = false;
        for (std::size_t i = 0; i < num_particles; ++i) {
          const float x = particles[i].x();
          const float y = particles[i].y();
          const float z = particles[i].z();
          // if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
          // Boundedness check without triggering -Wnan-infinity-disabled under -ffast-math
          if (!(x > -1e12f && x < 1e12f && y > -1e12f && y < 1e12f && z > -1e12f && z < 1e12f)) {
            std::cerr << "Error: Non-finite particle coordinates detected!" << std::endl;
            std::exit(1);
          }
          if (x != initial_particles[i].x() ||
              y != initial_particles[i].y() ||
              z != initial_particles[i].z()) {
            moved = true;
          }
        }
        if (!moved) {
          std::cerr << "Error: Kernel execution produced no particle movement (silent backend failure)." << std::endl;
          std::exit(1);
        }
      }

      std::cout << std::fixed << std::setprecision(3)
                << "Current (peak) performance: " << current_gflops << " GFlops | "
                << "Overall average performance: " << overall_gflops << " GFlops"
                << std::defaultfloat << std::endl;

      std::cout << "Writing output..." << std::endl;
      for (std::size_t i = 0; i < num_particles; ++i)
      {
        outputfile << particles[i].x() << " "
                   << particles[i].y() << " "
                   << particles[i].z() << " " << i << std::endl;
      }

      // start again for next iteration
      start_time = std::chrono::high_resolution_clock::now();
    }
  }

  q.wait();
  sycl::free(particles_buffer, q);
  sycl::free(velocities_buffer, q);
  sycl::free(forces_buffer, q);
}
