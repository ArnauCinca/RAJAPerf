//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) 2017-22, Lawrence Livermore National Security, LLC
// and RAJA Performance Suite project contributors.
// See the RAJAPerf/COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "SCAN.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <algorithm>
#include <iostream>
#include <vector>

namespace rajaperf
{
namespace algorithm
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;


/* Previous implementation: all variants used an OpenMP inscan loop.
void SCAN::runOpenMPTargetVariant(VariantID vid)
{
#if _OPENMP >= 201811 && defined(RAJA_PERFSUITE_ENABLE_OPENMP5_SCAN)

  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  SCAN_DATA_SETUP;

  switch ( vid ) {

    // OpenMP scan requires a worksharing loop, including for the bare variant.
    case Base_OpenMPTarget_Bare :
    case Base_OpenMPTarget_ParallelFor :
    case Base_OpenMPTarget : {

      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("SCAN_1");
        SCAN_PROLOGUE;

        //#pragma omp target is_device_ptr(x,y) device( did )
        //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1) \
        //                                          reduction(inscan, +:scan_var)
        // OpenMP scan requires an associated worksharing loop.
        #pragma omp target teams distribute parallel for num_teams(grid_size) \
                thread_limit(threads_per_team) reduction(inscan, +:scan_var) \
                is_device_ptr(x,y) device( did )
        for (Index_type i = ibegin; i < iend; ++i ) {
          y[i] = scan_var;
          #pragma omp scan exclusive(scan_var)
          scan_var += x[i];
        }
        RP_CALI_SUBKERNEL_END("SCAN_1");

      }
      stopTimer();

      break;
    }

  }

#else
  RAJA_UNUSED_VAR(vid);
#endif
}

#if _OPENMP >= 201811 && defined(RAJA_PERFSUITE_ENABLE_OPENMP5_SCAN)
RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(SCAN, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor)
#else
void SCAN::defineOpenMPTargetVariantTunings() {}
#endif
*/

void SCAN::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  SCAN_DATA_SETUP;

  if (vid == Base_OpenMPTarget || vid == Base_OpenMPTarget_Bare) {

    // Scan blocks in shared memory, recursively scan their totals, then add
    // the block prefixes. Separate launches provide synchronization across
    // teams without CUDA-specific warp intrinsics or inter-block spinning.
    std::vector<Index_type> lengths{ iend - ibegin };
    std::vector<Real_ptr> inputs{ x + ibegin };
    std::vector<Real_ptr> outputs{ y + ibegin };
    std::vector<Real_ptr> block_sums;
    for (;;) {
      const Index_type grid_size = std::max(Index_type(1),
          Index_type(RAJA_DIVIDE_CEILING_INT(lengths.back(), threads_per_team)));
      Real_ptr totals;
      allocData(getDataSpace(vid), totals, grid_size);
      block_sums.push_back(totals);
      if (grid_size == 1) {
        break;
      }
      Real_ptr prefixes;
      allocData(getDataSpace(vid), prefixes, grid_size);
      inputs.push_back(totals);
      outputs.push_back(prefixes);
      lengths.push_back(grid_size);
    }

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("SCAN_1");
      for (size_t level = 0; level < lengths.size(); ++level) {
        const Index_type length = lengths[level];
        const size_t grid_size = std::max(size_t(1),
            RAJA_DIVIDE_CEILING_INT(size_t(length), threads_per_team));
        Real_ptr input = inputs[level];
        Real_ptr output = outputs[level];
        Real_ptr totals = block_sums[level];

        if (vid == Base_OpenMPTarget) {
          #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
                  thread_limit(dims(3): threads_per_team, 1, 1) \
                  dyn_groupprivate(fallback(abort): threads_per_team * sizeof(Real_type)) \
                  is_device_ptr(input, output, totals) device( did ) nowait
          #pragma omp parallel
          {
            Real_ptr values = static_cast<Real_ptr>(omp_get_dyn_gprivate_nofb_ptr());
            const Index_type thread = omp_get_thread_num_dim(0);
            const Index_type block = omp_get_team_num_dim(0);
            const Index_type block_size = omp_get_num_threads_dim(0);
            const Index_type i = block * block_size + thread;

            // Zero-pad the last block so every lane participates in the tree.
            values[thread] = i < length ? input[i] : Real_type(0);
            #pragma omp barrier

            // Blelloch upsweep: build the block sum in shared memory.
            for (Index_type offset = 1; offset < block_size; offset *= 2) {
              const Index_type right = (thread + 1) * 2 * offset - 1;
              if (right < block_size) {
                values[right] += values[right - offset];
              }
              #pragma omp barrier
            }
            if (thread == 0) {
              totals[block] = values[block_size - 1];
              values[block_size - 1] = Real_type(0);
            }
            #pragma omp barrier

            // Downsweep: turn block sums into an exclusive prefix for each lane.
            for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
              const Index_type right = (thread + 1) * 2 * offset - 1;
              if (right < block_size) {
                const Real_type left = values[right - offset];
                values[right - offset] = values[right];
                values[right] += left;
              }
              #pragma omp barrier
            }
            if (i < length) {
              output[i] = values[thread];
            }
          }
        } else {
          #pragma omp target teams ompx_bare num_teams(grid_size) \
                  thread_limit(threads_per_team) \
                  ompx_dyn_cgroup_mem(threads_per_team * sizeof(Real_type)) \
                  is_device_ptr(input, output, totals) device( did ) nowait
          {
            Real_ptr values = static_cast<Real_ptr>(llvm_omp_target_dynamic_shared_alloc());
            const Index_type thread = ompx_thread_id_x();
            const Index_type block = ompx_block_id_x();
            const Index_type block_size = ompx_block_dim_x();
            const Index_type i = block * block_size + thread;

            // Zero-pad the last block so every lane participates in the tree.
            values[thread] = i < length ? input[i] : Real_type(0);
            ompx_sync_block_acq_rel();

            // Blelloch upsweep: build the block sum in shared memory.
            for (Index_type offset = 1; offset < block_size; offset *= 2) {
              const Index_type right = (thread + 1) * 2 * offset - 1;
              if (right < block_size) {
                values[right] += values[right - offset];
              }
              ompx_sync_block_acq_rel();
            }
            if (thread == 0) {
              totals[block] = values[block_size - 1];
              values[block_size - 1] = Real_type(0);
            }
            ompx_sync_block_acq_rel();

            // Downsweep: turn block sums into an exclusive prefix for each lane.
            for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
              const Index_type right = (thread + 1) * 2 * offset - 1;
              if (right < block_size) {
                const Real_type left = values[right - offset];
                values[right - offset] = values[right];
                values[right] += left;
              }
              ompx_sync_block_acq_rel();
            }
            if (i < length) {
              output[i] = values[thread];
            }
          }
        }
      }

      // The highest level is already a complete scan. Propagate its prefixes
      // down to the original output, including when there are >256 blocks.
      for (size_t level = lengths.size() - 1; level > 0; --level) {
        const Index_type length = lengths[level - 1];
        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(length, threads_per_team);
        Real_ptr output = outputs[level - 1];
        Real_ptr offsets = outputs[level];

        if (vid == Base_OpenMPTarget) {
          #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
                  thread_limit(dims(3): threads_per_team, 1, 1) \
                  is_device_ptr(output, offsets) device( did ) nowait
          #pragma omp parallel
          {
            const Index_type block = omp_get_team_num_dim(0);
            const Index_type i = block * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
            if (i < length) {
              output[i] += offsets[block];
            }
          }
        } else {
          #pragma omp target teams ompx_bare num_teams(grid_size) \
                  thread_limit(threads_per_team) \
                  is_device_ptr(output, offsets) device( did ) nowait
          {
            const Index_type block = ompx_block_id_x();
            const Index_type i = block * ompx_block_dim_x() + ompx_thread_id_x();
            if (i < length) {
              output[i] += offsets[block];
            }
          }
        }
      }
      RP_CALI_SUBKERNEL_END("SCAN_1");

    }
    target_stream.sync();
    stopTimer();

    for (Real_ptr totals : block_sums) {
      deallocData(getDataSpace(vid), totals);
    }
    for (size_t level = 1; level < outputs.size(); ++level) {
      deallocData(getDataSpace(vid), outputs[level]);
    }

#if _OPENMP >= 201811 && defined(RAJA_PERFSUITE_ENABLE_OPENMP5_SCAN)
  } else if (vid == Base_OpenMPTarget_ParallelFor) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("SCAN_1");
      SCAN_PROLOGUE;

      //#pragma omp target is_device_ptr(x,y) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1) \
      //                                          reduction(inscan, +:scan_var)
      // OpenMP scan requires an associated worksharing loop.
      #pragma omp target teams distribute parallel for num_teams(grid_size) \
              thread_limit(threads_per_team) reduction(inscan, +:scan_var) \
              is_device_ptr(x,y) device( did ) nowait
      for (Index_type i = ibegin; i < iend; ++i ) {
        y[i] = scan_var;
        #pragma omp scan exclusive(scan_var)
        scan_var += x[i];
      }
      // Complete the reduction mapping before scan_var leaves this scope.
      target_stream.sync();
      RP_CALI_SUBKERNEL_END("SCAN_1");

    }
    target_stream.sync();
    stopTimer();

#endif
  } else {
    getCout() << "\n  SCAN : Unknown OMP Target variant id = " << vid << std::endl;
  }
}

// Manual scans do not require compiler support for OpenMP's inscan reduction.
#if _OPENMP >= 201811 && defined(RAJA_PERFSUITE_ENABLE_OPENMP5_SCAN)
RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(SCAN, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor)
#else
RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(SCAN, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare)
#endif

} // end namespace algorithm
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
