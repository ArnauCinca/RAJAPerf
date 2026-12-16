//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "TRAP_INT.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "TRAP_INT-func.hpp"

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


void TRAP_INT::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  TRAP_INT_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    /* Previous implementation using OpenMP reductions.
    #pragma omp target enter data map(to:x0,xp,y,yp,h)

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("TRAP_INT_1");
      Real_type sumx = m_sumx_init;

      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              map(tofrom: sumx) reduction(+:sumx)
      #pragma omp parallel reduction(+:sumx)
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          TRAP_INT_BODY;
        }
      }

      m_sumx += sumx * h;
      RP_CALI_SUBKERNEL_END("TRAP_INT_1");

    }
    stopTimer();

    #pragma omp target exit data map(delete: x0,xp,y,yp,h)
    */

    Real_ptr sumx;
    allocData(getReductionDataSpace(vid), sumx, 1);
    const Real_type sumx_init = m_sumx_init;
    // Previous grid capped at 1056 teams:
    // const size_t grid_size = getOpenMPTargetReductionGridSize(
    //     iend - ibegin, threads_per_team);
    // Match Base_CUDA's blkatm_direct_256 launch.
    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("TRAP_INT_1");
      initOpenMPDeviceData(sumx, &sumx_init, 1);

      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) nowait \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              dyn_groupprivate(fallback(abort): threads_per_team * sizeof(Real_type)) \
              is_device_ptr(sumx)
      #pragma omp parallel
      {
        Real_ptr psumx =
            static_cast<Real_ptr>(omp_get_dyn_gprivate_nofb_ptr());
        const Index_type thread = omp_get_thread_num_dim(0);
        const Index_type block = omp_get_team_num_dim(0);
        const Index_type block_size = omp_get_num_threads_dim(0);
        const Index_type grid_stride = omp_get_num_teams_dim(0) * block_size;

        // Match trapint's per-thread accumulation and shared-memory tree.
        psumx[thread] = 0.0;
        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          Real_type x = x0 + i*h;
          Real_type val = trap_int_func(x, y, xp, yp);
          psumx[thread] += val;
        }
        #pragma omp barrier

        /* Previous runtime-sized reduction tree.
        for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
          if (thread < offset) {
            psumx[thread] += psumx[thread + offset];
          }
          #pragma omp barrier
        }
        */
        // ompTargetReduceBlock<false>(
        // thread, block_size, OpenMPTargetSumCombine<Real_type>{psumx});

        // CUDA uses the same eight stages for its 256-thread block.
        // Guard the partner if OpenMP supplies fewer than 256 threads.
        #pragma unroll
        for (Index_type offset = threads_per_team / 2; offset > 0; offset /= 2) {
          if (thread < offset && thread + offset < block_size) {
            psumx[thread] += psumx[thread + offset];
          }
          #pragma omp barrier
        }

        if (thread == 0) {
          RAJAPERF_ATOMIC_ADD_OMP(*sumx, psumx[0]);
        }
      }

      Real_type sumx_final;
      getOpenMPDeviceData(&sumx_final, sumx, 1);
      target_stream.sync();
      m_sumx += sumx_final * h;
      RP_CALI_SUBKERNEL_END("TRAP_INT_1");

    }
    target_stream.sync();
    stopTimer();

    deallocData(getReductionDataSpace(vid), sumx);

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    Real_ptr sumx;
    allocData(getReductionDataSpace(vid), sumx, 1);
    const Real_type sumx_init = m_sumx_init;
    // Previous grid capped at 1056 teams:
    // const size_t grid_size = getOpenMPTargetReductionGridSize(
    //     iend - ibegin, threads_per_team);
    // Match Base_CUDA's blkatm_direct_256 launch.
    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("TRAP_INT_1");
      initOpenMPDeviceData(sumx, &sumx_init, 1);

      #pragma omp target teams ompx_bare num_teams(grid_size) nowait \
              thread_limit(threads_per_team) \
              ompx_dyn_cgroup_mem(threads_per_team * sizeof(Real_type)) \
              is_device_ptr(sumx)
      {
        Real_ptr psumx =
            static_cast<Real_ptr>(llvm_omp_target_dynamic_shared_alloc());
        const Index_type thread = ompx_thread_id_x();
        const Index_type block = ompx_block_id_x();
        const Index_type block_size = ompx_block_dim_x();
        const Index_type grid_stride = ompx_grid_dim_x() * block_size;

        // Match trapint's per-thread accumulation and shared-memory tree.
        psumx[thread] = 0.0;
        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          Real_type x = x0 + i*h;
          Real_type val = trap_int_func(x, y, xp, yp);
          psumx[thread] += val;
        }
        ompx_sync_block_acq_rel();

        /* Previous runtime-sized reduction tree.
        for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
          if (thread < offset) {
            psumx[thread] += psumx[thread + offset];
          }
          ompx_sync_block_acq_rel();
        }
        */
        // ompTargetReduceBlock<true>(
        // thread, block_size, OpenMPTargetSumCombine<Real_type>{psumx});

        // CUDA uses the same eight stages for its 256-thread block.
        // Guard the partner if OpenMP supplies fewer than 256 threads.
        #pragma unroll
        for (Index_type offset = threads_per_team / 2; offset > 0; offset /= 2) {
          if (thread < offset && thread + offset < block_size) {
            psumx[thread] += psumx[thread + offset];
          }
          ompx_sync_block_acq_rel();
        }

        if (thread == 0) {
          RAJAPERF_ATOMIC_ADD_OMP(*sumx, psumx[0]);
        }
      }

      Real_type sumx_final;
      getOpenMPDeviceData(&sumx_final, sumx, 1);
      target_stream.sync();
      m_sumx += sumx_final * h;
      RP_CALI_SUBKERNEL_END("TRAP_INT_1");

    }
    target_stream.sync();
    stopTimer();

    deallocData(getReductionDataSpace(vid), sumx);

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    #pragma omp target enter data map(to:x0,xp,y,yp,h)

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("TRAP_INT_1");
      Real_type sumx = m_sumx_init;

      #pragma omp target teams distribute parallel for num_teams(grid_size) nowait \
                         map(tofrom: sumx) reduction(+:sumx) \
                         thread_limit(threads_per_team) schedule(static, 1)

      for (Index_type i = ibegin; i < iend; ++i ) {
        TRAP_INT_BODY;
      }

      target_stream.sync();
      m_sumx += sumx * h;
      RP_CALI_SUBKERNEL_END("TRAP_INT_1");

    }
    target_stream.sync();
    stopTimer();

    #pragma omp target exit data map(delete: x0,xp,y,yp,h)

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("TRAP_INT_1");
      Real_type tsumx = m_sumx_init;

      RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
        RAJA::RangeSegment(ibegin, iend),
        RAJA::expt::Reduce<RAJA::operators::plus>(&tsumx),
        [=] (Index_type i,
          RAJA::expt::ValOp<Real_type, RAJA::operators::plus>& sumx) {
          TRAP_INT_BODY;
        }
      );

      m_sumx += static_cast<Real_type>(tsumx) * h;
      RP_CALI_SUBKERNEL_END("TRAP_INT_1");

    }
    stopTimer();

  } else {
     getCout() << "\n  TRAP_INT : Unknown OMP Target variant id = " << vid << std::endl;
  }
}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(TRAP_INT, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace basic
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
