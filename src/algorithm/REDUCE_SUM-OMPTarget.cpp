//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "REDUCE_SUM.hpp"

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


void REDUCE_SUM::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  REDUCE_SUM_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    Real_ptr sum;
    allocData(getReductionDataSpace(vid), sum, 1);
    const Real_type sum_init = m_sum_init;
    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("REDUCE_SUM_1");
      initOpenMPDeviceData(sum, &sum_init, 1);

      /* Previous implementation using OpenMP reductions.
      Real_type sum = m_sum_init;

      //#pragma omp target is_device_ptr(x) device( did ) map(tofrom:sum)
      //#pragma omp teams distribute parallel for reduction(+:sum) \
      //        thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              reduction(+:sum) is_device_ptr(x) device( did ) map(tofrom:sum)
      #pragma omp parallel reduction(+:sum)
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          REDUCE_SUM_BODY;
        }
      }

      m_sum = sum;
      */

      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              dyn_groupprivate(fallback(abort): threads_per_team * sizeof(Real_type)) \
              is_device_ptr(x, sum) device( did ) nowait
      #pragma omp parallel
      {
        Real_ptr psum = static_cast<Real_ptr>(omp_get_dyn_gprivate_nofb_ptr());
        const Index_type thread = omp_get_thread_num_dim(0);
        const Index_type block = omp_get_team_num_dim(0);
        const Index_type block_size = omp_get_num_threads_dim(0);
        const Index_type grid_stride = omp_get_num_teams_dim(0) * block_size;

        // Match reduce_sum's shared-memory tree and one atomic per block.
        // Previous lane initialization:
        // psum[thread] = Real_type(0);
        // Match CUDA's lane initialization (m_sum_init is zero).
        psum[thread] = sum_init;
        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          psum[thread] += x[i];
        }
        #pragma omp barrier

        /* Previous runtime-sized reduction tree.
        for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
          if (thread < offset) {
            psum[thread] += psum[thread + offset];
          }
          #pragma omp barrier
        }
        */
        // ompTargetReduceBlock<false>(
        // thread, block_size, OpenMPTargetSumCombine<Real_type>{psum});

        // CUDA uses the same eight stages for its 256-thread block.
        // Guard the partner if OpenMP supplies fewer than 256 threads.
        #pragma unroll
        for (Index_type offset = threads_per_team / 2; offset > 0; offset /= 2) {
          if (thread < offset && thread + offset < block_size) {
            psum[thread] += psum[thread + offset];
          }
          #pragma omp barrier
        }

        if (thread == 0) {
          RAJAPERF_ATOMIC_ADD_OMP(*sum, psum[0]);
        }
      }

      getOpenMPDeviceData(&m_sum, sum, 1);
      target_stream.sync();
      RP_CALI_SUBKERNEL_END("REDUCE_SUM_1");

    }
    target_stream.sync();
    stopTimer();

    deallocData(getReductionDataSpace(vid), sum);

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    Real_ptr sum;
    allocData(getReductionDataSpace(vid), sum, 1);
    const Real_type sum_init = m_sum_init;
    // Previous grid capped at 1056 teams:
    // const size_t grid_size = getOpenMPTargetReductionGridSize(
    //     iend - ibegin, threads_per_team);
    // Match Base_CUDA's blkatm_direct_256 launch.
    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("REDUCE_SUM_1");
      initOpenMPDeviceData(sum, &sum_init, 1);

      /* Previous implementation using per-element global atomics.
      Real_type sum = m_sum_init;
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(x) device( did ) map(tofrom:sum)
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          RAJAPERF_ATOMIC_ADD_OMP(sum, x[i]);
        }
      }

      m_sum = sum;
      */

      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              ompx_dyn_cgroup_mem(threads_per_team * sizeof(Real_type)) \
              is_device_ptr(x, sum) device( did ) nowait
      {
        Real_ptr psum = static_cast<Real_ptr>(llvm_omp_target_dynamic_shared_alloc());
        const Index_type thread = ompx_thread_id_x();
        const Index_type block = ompx_block_id_x();
        const Index_type block_size = ompx_block_dim_x();
        const Index_type grid_stride = ompx_grid_dim_x() * block_size;

        // Match reduce_sum's shared-memory tree and one atomic per block.
        // Previous lane initialization:
        // psum[thread] = Real_type(0);
        // Match CUDA's lane initialization (m_sum_init is zero).
        psum[thread] = sum_init;
        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          psum[thread] += x[i];
        }
        ompx_sync_block_acq_rel();

        /* Previous runtime-sized reduction tree.
        for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
          if (thread < offset) {
            psum[thread] += psum[thread + offset];
          }
          ompx_sync_block_acq_rel();
        }
        */
        // ompTargetReduceBlock<true>(
        // thread, block_size, OpenMPTargetSumCombine<Real_type>{psum});

        // CUDA uses the same eight stages for its 256-thread block.
        // Guard the partner if OpenMP supplies fewer than 256 threads.
        #pragma unroll
        for (Index_type offset = threads_per_team / 2; offset > 0; offset /= 2) {
          if (thread < offset && thread + offset < block_size) {
            psum[thread] += psum[thread + offset];
          }
          ompx_sync_block_acq_rel();
        }

        if (thread == 0) {
          RAJAPERF_ATOMIC_ADD_OMP(*sum, psum[0]);
        }
      }

      getOpenMPDeviceData(&m_sum, sum, 1);
      target_stream.sync();
      RP_CALI_SUBKERNEL_END("REDUCE_SUM_1");

    }
    target_stream.sync();
    stopTimer();

    deallocData(getReductionDataSpace(vid), sum);

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("REDUCE_SUM_1");
      Real_type sum = m_sum_init;

      #pragma omp target is_device_ptr(x) device( did ) map(tofrom:sum) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) reduction(+:sum) \
              thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        REDUCE_SUM_BODY;
      }

      target_stream.sync();
      m_sum = sum;
      RP_CALI_SUBKERNEL_END("REDUCE_SUM_1");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("REDUCE_SUM_1");
      Real_type tsum = m_sum_init;

      RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
        RAJA::RangeSegment(ibegin, iend),
        RAJA::expt::Reduce<RAJA::operators::plus>(&tsum),
        [=] (Index_type i,
          RAJA::expt::ValOp<Real_type, RAJA::operators::plus>& sum) {
          REDUCE_SUM_BODY;
        }
      );

      m_sum = static_cast<Real_type>(tsum);
      RP_CALI_SUBKERNEL_END("REDUCE_SUM_1");

    }
    stopTimer();

  } else {
    getCout() << "\n  REDUCE_SUM : Unknown OMP Target variant id = " << vid << std::endl;
  }

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(REDUCE_SUM, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace algorithm
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
