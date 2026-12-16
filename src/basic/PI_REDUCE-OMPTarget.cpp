//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "PI_REDUCE.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <iostream>

namespace rajaperf
{
namespace basic
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;


void PI_REDUCE::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  PI_REDUCE_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    Real_ptr pi;
    allocData(getReductionDataSpace(vid), pi, 1);
    const Real_type pi_init = m_pi_init;
    // Previous grid capped at 1056 teams:
    // const size_t grid_size = getOpenMPTargetReductionGridSize(
    //     iend - ibegin, threads_per_team);
    // Match Base_CUDA's blkatm_direct_256 launch.
    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("PI_REDUCE_1");
      initOpenMPDeviceData(pi, &pi_init, 1);

      /* Previous implementation using OpenMP reductions.
      Real_type pi = m_pi_init;

      //#pragma omp target device( did ) map(tofrom:pi)
      //#pragma omp teams distribute parallel for reduction(+:pi) \
      //        thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              reduction(+:pi) device( did ) map(tofrom:pi)
      #pragma omp parallel reduction(+:pi)
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          PI_REDUCE_BODY;
        }
      }

      m_pi = 4.0 * pi;
      */

      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) nowait \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              dyn_groupprivate(fallback(abort): threads_per_team * sizeof(Real_type)) \
              is_device_ptr(pi) device( did )
      #pragma omp parallel
      {
        Real_ptr ppi =
            static_cast<Real_ptr>(omp_get_dyn_gprivate_nofb_ptr());
        const Index_type thread = omp_get_thread_num_dim(0);
        const Index_type block = omp_get_team_num_dim(0);
        const Index_type block_size = omp_get_num_threads_dim(0);
        const Index_type grid_stride = omp_get_num_teams_dim(0) * block_size;

        // Match pi_reduce's per-thread accumulation and shared-memory tree.
        ppi[thread] = pi_init;
        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          Real_type x = (Real_type(i) + 0.5) * dx;
          ppi[thread] += dx / (1.0 + x * x);
        }
        #pragma omp barrier

        /* Previous runtime-sized reduction tree.
        for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
          if (thread < offset) {
            ppi[thread] += ppi[thread + offset];
          }
          #pragma omp barrier
        }
        */
        // ompTargetReduceBlock<false>(
        // thread, block_size, OpenMPTargetSumCombine<Real_type>{ppi});

        // CUDA uses the same eight stages for its 256-thread block.
        // Guard the partner if OpenMP supplies fewer than 256 threads.
        #pragma unroll
        for (Index_type offset = threads_per_team / 2; offset > 0; offset /= 2) {
          if (thread < offset && thread + offset < block_size) {
            ppi[thread] += ppi[thread + offset];
          }
          #pragma omp barrier
        }

        if (thread == 0) {
          RAJAPERF_ATOMIC_ADD_OMP(*pi, ppi[0]);
        }
      }

      Real_type pi_final;
      getOpenMPDeviceData(&pi_final, pi, 1);
      target_stream.sync();
      m_pi = pi_final * static_cast<Real_type>(4);
      RP_CALI_SUBKERNEL_END("PI_REDUCE_1");

    }
    target_stream.sync();
    stopTimer();

    deallocData(getReductionDataSpace(vid), pi);

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    Real_ptr pi;
    allocData(getReductionDataSpace(vid), pi, 1);
    const Real_type pi_init = m_pi_init;
    // Previous grid capped at 1056 teams:
    // const size_t grid_size = getOpenMPTargetReductionGridSize(
    //     iend - ibegin, threads_per_team);
    // Match Base_CUDA's blkatm_direct_256 launch.
    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("PI_REDUCE_1");
      initOpenMPDeviceData(pi, &pi_init, 1);

      #pragma omp target teams ompx_bare num_teams(grid_size) nowait \
              thread_limit(threads_per_team) \
              ompx_dyn_cgroup_mem(threads_per_team * sizeof(Real_type)) \
              is_device_ptr(pi) device( did )
      {
        Real_ptr ppi =
            static_cast<Real_ptr>(llvm_omp_target_dynamic_shared_alloc());
        const Index_type thread = ompx_thread_id_x();
        const Index_type block = ompx_block_id_x();
        const Index_type block_size = ompx_block_dim_x();
        const Index_type grid_stride = ompx_grid_dim_x() * block_size;

        // Match pi_reduce's per-thread accumulation and shared-memory tree.
        ppi[thread] = pi_init;
        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          Real_type x = (Real_type(i) + 0.5) * dx;
          ppi[thread] += dx / (1.0 + x * x);
        }
        ompx_sync_block_acq_rel();

        /* Previous runtime-sized reduction tree.
        for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
          if (thread < offset) {
            ppi[thread] += ppi[thread + offset];
          }
          ompx_sync_block_acq_rel();
        }
        */
        // ompTargetReduceBlock<true>(
        // thread, block_size, OpenMPTargetSumCombine<Real_type>{ppi});

        // CUDA uses the same eight stages for its 256-thread block.
        // Guard the partner if OpenMP supplies fewer than 256 threads.
        #pragma unroll
        for (Index_type offset = threads_per_team / 2; offset > 0; offset /= 2) {
          if (thread < offset && thread + offset < block_size) {
            ppi[thread] += ppi[thread + offset];
          }
          ompx_sync_block_acq_rel();
        }

        if (thread == 0) {
          RAJAPERF_ATOMIC_ADD_OMP(*pi, ppi[0]);
        }
      }

      Real_type pi_final;
      getOpenMPDeviceData(&pi_final, pi, 1);
      target_stream.sync();
      m_pi = pi_final * static_cast<Real_type>(4);
      RP_CALI_SUBKERNEL_END("PI_REDUCE_1");

    }
    target_stream.sync();
    stopTimer();

    deallocData(getReductionDataSpace(vid), pi);

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("PI_REDUCE_1");
      Real_type pi = m_pi_init;

      #pragma omp target device( did ) map(tofrom:pi) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) reduction(+:pi) \
              thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        PI_REDUCE_BODY;
      }

      target_stream.sync();
      m_pi = 4.0 * pi;
      RP_CALI_SUBKERNEL_END("PI_REDUCE_1");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("PI_REDUCE_1");
      Real_type tpi = m_pi_init;

      RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
        RAJA::RangeSegment(ibegin, iend),
        RAJA::expt::Reduce<RAJA::operators::plus>(&tpi),
        [=] (Index_type i,
          RAJA::expt::ValOp<Real_type, RAJA::operators::plus>& pi) {
          PI_REDUCE_BODY;
        }
      );

      m_pi = static_cast<Real_type>(tpi) * 4.0;
      RP_CALI_SUBKERNEL_END("PI_REDUCE_1");

    }
    stopTimer();

  } else {
    getCout() << "\n  PI_REDUCE : Unknown OMP Target variant id = " << vid << std::endl;
  }

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(PI_REDUCE, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace basic
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
