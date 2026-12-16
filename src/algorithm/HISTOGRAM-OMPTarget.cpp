//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "HISTOGRAM.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <iostream>

namespace rajaperf
{
namespace algorithm
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;


void HISTOGRAM::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  HISTOGRAM_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    HISTOGRAM_SETUP_COUNTS;

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
    /* Previous shared-memory capacity check and global fallback.
    // OpenMP has no portable device shared-memory capacity query. Use a
    // conservative 32 KiB budget and the CUDA kernel's global-atomic fallback.
    const bool use_shared = size_t(num_bins) <= (32 * 1024) / sizeof(Data_type);
    const size_t shared_bytes = use_shared ? size_t(num_bins) * sizeof(Data_type)
                                          : sizeof(Data_type);
    */
    const size_t shared_bytes = size_t(num_bins) * sizeof(Data_type);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("HISTOGRAM_1");
      initOpenMPDeviceData(counts, counts_init, num_bins);

      /* Previous implementation using only global atomics.
      //#pragma omp target is_device_ptr(counts, bins)
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(counts, bins)
      #pragma omp parallel
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          HISTOGRAM_BODY(RAJAPERF_ATOMIC_ADD_OMP);
        }
      }
      */

      /* Previous implementation with a global-atomic fallback for large histograms.
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              dyn_groupprivate(fallback(abort): shared_bytes) \
              is_device_ptr(counts, bins)
      #pragma omp parallel
      {
        const Index_type thread = omp_get_thread_num_dim(0);
        const Index_type block = omp_get_team_num_dim(0);
        const Index_type block_size = omp_get_num_threads_dim(0);
        const Index_type grid_stride = omp_get_num_teams_dim(0) * block_size;

        // Match histogram_atomic_runtime with one shared/global replica.
        if (use_shared) {
          Data_ptr shared_counts = static_cast<Data_ptr>(omp_get_dyn_gprivate_nofb_ptr());
          for (Index_type bin = thread; bin < num_bins; bin += block_size) {
            shared_counts[bin] = Data_type(0);
          }
          #pragma omp barrier

          for (Index_type i = ibegin + block * block_size + thread;
               i < iend; i += grid_stride) {
            RAJAPERF_ATOMIC_ADD_OMP(shared_counts[bins[i]], Data_type(1));
          }
          #pragma omp barrier

          for (Index_type bin = thread; bin < num_bins; bin += block_size) {
            const Data_type block_sum = shared_counts[bin];
            if (block_sum != Data_type(0)) {
              RAJAPERF_ATOMIC_ADD_OMP(counts[bin], block_sum);
            }
          }
        } else {
          // As in CUDA, large histograms accumulate directly in global memory.
          for (Index_type i = ibegin + block * block_size + thread;
               i < iend; i += grid_stride) {
            HISTOGRAM_BODY(RAJAPERF_ATOMIC_ADD_OMP);
          }
        }
      }
      */

      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              dyn_groupprivate(fallback(abort): shared_bytes) \
              is_device_ptr(counts, bins) nowait
      #pragma omp parallel
      {
        const Index_type thread = omp_get_thread_num_dim(0);
        const Index_type block = omp_get_team_num_dim(0);
        const Index_type block_size = omp_get_num_threads_dim(0);
        const Index_type grid_stride = omp_get_num_teams_dim(0) * block_size;

        // Match histogram_atomic_runtime with one shared/global replica.
        Data_ptr shared_counts = static_cast<Data_ptr>(omp_get_dyn_gprivate_nofb_ptr());
        for (Index_type bin = thread; bin < num_bins; bin += block_size) {
          shared_counts[bin] = Data_type(0);
        }
        #pragma omp barrier

        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          RAJAPERF_ATOMIC_ADD_OMP(shared_counts[bins[i]], Data_type(1));
        }
        #pragma omp barrier

        for (Index_type bin = thread; bin < num_bins; bin += block_size) {
          const Data_type block_sum = shared_counts[bin];
          if (block_sum != Data_type(0)) {
            RAJAPERF_ATOMIC_ADD_OMP(counts[bin], block_sum);
          }
        }
      }

      getOpenMPDeviceData(counts_final, counts, num_bins);
      target_stream.sync();
      RP_CALI_SUBKERNEL_END("HISTOGRAM_1");

    }
    target_stream.sync();
    stopTimer();

    HISTOGRAM_TEARDOWN_COUNTS;

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    HISTOGRAM_SETUP_COUNTS;

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
    /* Previous shared-memory capacity check and global fallback.
    // OpenMP has no portable device shared-memory capacity query. Use a
    // conservative 32 KiB budget and the CUDA kernel's global-atomic fallback.
    const bool use_shared = size_t(num_bins) <= (32 * 1024) / sizeof(Data_type);
    const size_t shared_bytes = use_shared ? size_t(num_bins) * sizeof(Data_type)
                                          : sizeof(Data_type);
    */
    const size_t shared_bytes = size_t(num_bins) * sizeof(Data_type);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("HISTOGRAM_1");
      initOpenMPDeviceData(counts, counts_init, num_bins);
      /* Previous implementation using only global atomics.
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(counts, bins)
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          HISTOGRAM_BODY(RAJAPERF_ATOMIC_ADD_OMP);
        }
      }
      */

      /* Previous implementation with a global-atomic fallback for large histograms.
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              ompx_dyn_cgroup_mem(shared_bytes) \
              is_device_ptr(counts, bins)
      {
        const Index_type thread = ompx_thread_id_x();
        const Index_type block = ompx_block_id_x();
        const Index_type block_size = ompx_block_dim_x();
        const Index_type grid_stride = ompx_grid_dim_x() * block_size;

        // Match histogram_atomic_runtime with one shared/global replica.
        if (use_shared) {
          Data_ptr shared_counts = static_cast<Data_ptr>(llvm_omp_target_dynamic_shared_alloc());
          for (Index_type bin = thread; bin < num_bins; bin += block_size) {
            shared_counts[bin] = Data_type(0);
          }
          ompx_sync_block_acq_rel();

          for (Index_type i = ibegin + block * block_size + thread;
               i < iend; i += grid_stride) {
            RAJAPERF_ATOMIC_ADD_OMP(shared_counts[bins[i]], Data_type(1));
          }
          ompx_sync_block_acq_rel();

          for (Index_type bin = thread; bin < num_bins; bin += block_size) {
            const Data_type block_sum = shared_counts[bin];
            if (block_sum != Data_type(0)) {
              RAJAPERF_ATOMIC_ADD_OMP(counts[bin], block_sum);
            }
          }
        } else {
          // As in CUDA, large histograms accumulate directly in global memory.
          for (Index_type i = ibegin + block * block_size + thread;
               i < iend; i += grid_stride) {
            HISTOGRAM_BODY(RAJAPERF_ATOMIC_ADD_OMP);
          }
        }
      }
      */

      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              ompx_dyn_cgroup_mem(shared_bytes) \
              is_device_ptr(counts, bins) nowait
      {
        const Index_type thread = ompx_thread_id_x();
        const Index_type block = ompx_block_id_x();
        const Index_type block_size = ompx_block_dim_x();
        const Index_type grid_stride = ompx_grid_dim_x() * block_size;

        // Match histogram_atomic_runtime with one shared/global replica.
        Data_ptr shared_counts = static_cast<Data_ptr>(llvm_omp_target_dynamic_shared_alloc());
        for (Index_type bin = thread; bin < num_bins; bin += block_size) {
          shared_counts[bin] = Data_type(0);
        }
        ompx_sync_block_acq_rel();

        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          RAJAPERF_ATOMIC_ADD_OMP(shared_counts[bins[i]], Data_type(1));
        }
        ompx_sync_block_acq_rel();

        for (Index_type bin = thread; bin < num_bins; bin += block_size) {
          const Data_type block_sum = shared_counts[bin];
          if (block_sum != Data_type(0)) {
            RAJAPERF_ATOMIC_ADD_OMP(counts[bin], block_sum);
          }
        }
      }

      getOpenMPDeviceData(counts_final, counts, num_bins);
      target_stream.sync();
      RP_CALI_SUBKERNEL_END("HISTOGRAM_1");

    }
    target_stream.sync();
    stopTimer();

    HISTOGRAM_TEARDOWN_COUNTS;

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    HISTOGRAM_SETUP_COUNTS;

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("HISTOGRAM_1");
      initOpenMPDeviceData(counts, counts_init, num_bins);

      #pragma omp target is_device_ptr(counts, bins) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        HISTOGRAM_BODY(RAJAPERF_ATOMIC_ADD_OMP);
      }

      getOpenMPDeviceData(counts_final, counts, num_bins);
      target_stream.sync();
      RP_CALI_SUBKERNEL_END("HISTOGRAM_1");

    }
    target_stream.sync();
    stopTimer();

    HISTOGRAM_TEARDOWN_COUNTS;

  } else {
     getCout() << "\n  HISTOGRAM : Unknown OMP Target variant id = " << vid << std::endl;
  }

  HISTOGRAM_DATA_TEARDOWN;

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(HISTOGRAM, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor)

} // end namespace algorithm
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
