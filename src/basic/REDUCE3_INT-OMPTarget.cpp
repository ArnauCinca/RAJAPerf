//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "REDUCE3_INT.hpp"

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


void REDUCE3_INT::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  REDUCE3_INT_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    /* Previous implementation using OpenMP reductions.
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("REDUCE3_INT_1");
      Int_type vsum = m_vsum_init;
      Int_type vmin = m_vmin_init;
      Int_type vmax = m_vmax_init;

      //#pragma omp target is_device_ptr(vec) device( did ) map(tofrom:vsum, vmin, vmax)
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static,1) \
      //                         reduction(+:vsum) \
      //                         reduction(min:vmin) \
      //                         reduction(max:vmax)
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              reduction(+:vsum) reduction(min:vmin) reduction(max:vmax) is_device_ptr(vec) device( did ) map(tofrom:vsum, vmin, vmax)
      #pragma omp parallel reduction(+:vsum) reduction(min:vmin) reduction(max:vmax)
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          REDUCE3_INT_BODY;
        }
      }

      m_vsum = vsum;
      m_vmin = vmin;
      m_vmax = vmax;
      RP_CALI_SUBKERNEL_END("REDUCE3_INT_1");

    }
    stopTimer();
    */

    Int_ptr vmem;
    allocData(getReductionDataSpace(vid), vmem, 3);
    const Int_type vsum_init = m_vsum_init;
    const Int_type vmin_init = m_vmin_init;
    const Int_type vmax_init = m_vmax_init;
    // Previous grid capped at 1056 teams:
    // const size_t grid_size = getOpenMPTargetReductionGridSize(
    //     iend - ibegin, threads_per_team);
    // Match Base_CUDA's blkatm_direct_256 launch.
    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("REDUCE3_INT_1");
      Int_type ivmem[3] {vsum_init, vmin_init, vmax_init};
      initOpenMPDeviceData(vmem, ivmem, 3);

      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) nowait \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              dyn_groupprivate(fallback(abort): 3 * threads_per_team * sizeof(Int_type)) \
              is_device_ptr(vec, vmem) device( did )
      #pragma omp parallel
      {
        Int_ptr psum =
            static_cast<Int_ptr>(omp_get_dyn_gprivate_nofb_ptr());
        const Index_type thread = omp_get_thread_num_dim(0);
        const Index_type block = omp_get_team_num_dim(0);
        const Index_type block_size = omp_get_num_threads_dim(0);
        const Index_type grid_stride = omp_get_num_teams_dim(0) * block_size;

        // Match reduce3int's three shared arrays and reduction tree.
        // Int_ptr pmin = psum + block_size;
        Int_ptr pmin = psum + threads_per_team;
        // Int_ptr pmax = psum + 2 * block_size;
        Int_ptr pmax = psum + 2 * threads_per_team;

        psum[thread] = vsum_init;
        pmin[thread] = vmin_init;
        pmax[thread] = vmax_init;

        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          psum[thread] += vec[i];
          pmin[thread] = RAJA_MIN(pmin[thread], vec[i]);
          pmax[thread] = RAJA_MAX(pmax[thread], vec[i]);
        }
        #pragma omp barrier

        /* Previous runtime-sized reduction tree.
        for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
          if (thread < offset) {
            psum[thread] += psum[thread + offset];
            pmin[thread] = RAJA_MIN(pmin[thread], pmin[thread + offset]);
            pmax[thread] = RAJA_MAX(pmax[thread], pmax[thread + offset]);
          }
          #pragma omp barrier
        }
        */
        // ompTargetReduceBlock<false>(
        // thread, block_size, OpenMPTargetIntSumMinMaxCombine{psum, pmin, pmax});

        // CUDA uses the same eight stages for its 256-thread block.
        // Guard the partner if OpenMP supplies fewer than 256 threads.
        #pragma unroll
        for (Index_type offset = threads_per_team / 2; offset > 0; offset /= 2) {
          if (thread < offset && thread + offset < block_size) {
            psum[thread] += psum[thread + offset];
            pmin[thread] = RAJA_MIN(pmin[thread], pmin[thread + offset]);
            pmax[thread] = RAJA_MAX(pmax[thread], pmax[thread + offset]);
          }
          #pragma omp barrier
        }

        if (thread == 0) {
          RAJAPERF_ATOMIC_ADD_OMP(vmem[0], psum[0]);
          RAJAPERF_ATOMIC_MIN_OMP(vmem[1], pmin[0]);
          RAJAPERF_ATOMIC_MAX_OMP(vmem[2], pmax[0]);
        }
      }

      Int_type hvmem[3];
      getOpenMPDeviceData(hvmem, vmem, 3);
      target_stream.sync();
      m_vsum = hvmem[0];
      m_vmin = hvmem[1];
      m_vmax = hvmem[2];
      RP_CALI_SUBKERNEL_END("REDUCE3_INT_1");

    }
    target_stream.sync();
    stopTimer();

    deallocData(getReductionDataSpace(vid), vmem);

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    Int_ptr vmem;
    allocData(getReductionDataSpace(vid), vmem, 3);
    const Int_type vsum_init = m_vsum_init;
    const Int_type vmin_init = m_vmin_init;
    const Int_type vmax_init = m_vmax_init;
    // Previous grid capped at 1056 teams:
    // const size_t grid_size = getOpenMPTargetReductionGridSize(
    //     iend - ibegin, threads_per_team);
    // Match Base_CUDA's blkatm_direct_256 launch.
    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("REDUCE3_INT_1");
      Int_type ivmem[3] {vsum_init, vmin_init, vmax_init};
      initOpenMPDeviceData(vmem, ivmem, 3);

      #pragma omp target teams ompx_bare num_teams(grid_size) nowait \
              thread_limit(threads_per_team) \
              ompx_dyn_cgroup_mem(3 * threads_per_team * sizeof(Int_type)) \
              is_device_ptr(vec, vmem) device( did )
      {
        Int_ptr psum =
            static_cast<Int_ptr>(llvm_omp_target_dynamic_shared_alloc());
        const Index_type thread = ompx_thread_id_x();
        const Index_type block = ompx_block_id_x();
        const Index_type block_size = ompx_block_dim_x();
        const Index_type grid_stride = ompx_grid_dim_x() * block_size;

        // Match reduce3int's three shared arrays and reduction tree.
        // Int_ptr pmin = psum + block_size;
        Int_ptr pmin = psum + threads_per_team;
        // Int_ptr pmax = psum + 2 * block_size;
        Int_ptr pmax = psum + 2 * threads_per_team;

        psum[thread] = vsum_init;
        pmin[thread] = vmin_init;
        pmax[thread] = vmax_init;

        for (Index_type i = ibegin + block * block_size + thread;
             i < iend; i += grid_stride) {
          psum[thread] += vec[i];
          pmin[thread] = RAJA_MIN(pmin[thread], vec[i]);
          pmax[thread] = RAJA_MAX(pmax[thread], vec[i]);
        }
        ompx_sync_block_acq_rel();

        /* Previous runtime-sized reduction tree.
        for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
          if (thread < offset) {
            psum[thread] += psum[thread + offset];
            pmin[thread] = RAJA_MIN(pmin[thread], pmin[thread + offset]);
            pmax[thread] = RAJA_MAX(pmax[thread], pmax[thread + offset]);
          }
          ompx_sync_block_acq_rel();
        }
        */
        // ompTargetReduceBlock<true>(
        // thread, block_size, OpenMPTargetIntSumMinMaxCombine{psum, pmin, pmax});

        // CUDA uses the same eight stages for its 256-thread block.
        // Guard the partner if OpenMP supplies fewer than 256 threads.
        #pragma unroll
        for (Index_type offset = threads_per_team / 2; offset > 0; offset /= 2) {
          if (thread < offset && thread + offset < block_size) {
            psum[thread] += psum[thread + offset];
            pmin[thread] = RAJA_MIN(pmin[thread], pmin[thread + offset]);
            pmax[thread] = RAJA_MAX(pmax[thread], pmax[thread + offset]);
          }
          ompx_sync_block_acq_rel();
        }

        if (thread == 0) {
          RAJAPERF_ATOMIC_ADD_OMP(vmem[0], psum[0]);
          RAJAPERF_ATOMIC_MIN_OMP(vmem[1], pmin[0]);
          RAJAPERF_ATOMIC_MAX_OMP(vmem[2], pmax[0]);
        }
      }

      Int_type hvmem[3];
      getOpenMPDeviceData(hvmem, vmem, 3);
      target_stream.sync();
      m_vsum = hvmem[0];
      m_vmin = hvmem[1];
      m_vmax = hvmem[2];
      RP_CALI_SUBKERNEL_END("REDUCE3_INT_1");

    }
    target_stream.sync();
    stopTimer();

    deallocData(getReductionDataSpace(vid), vmem);

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("REDUCE3_INT_1");
      Int_type vsum = m_vsum_init;
      Int_type vmin = m_vmin_init;
      Int_type vmax = m_vmax_init;

      #pragma omp target is_device_ptr(vec) device( did ) map(tofrom:vsum, vmin, vmax) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static,1) \
                               reduction(+:vsum) \
                               reduction(min:vmin) \
                               reduction(max:vmax)
      for (Index_type i = ibegin; i < iend; ++i ) {
        REDUCE3_INT_BODY;
      }

      target_stream.sync();
      m_vsum = vsum;
      m_vmin = vmin;
      m_vmax = vmax;
      RP_CALI_SUBKERNEL_END("REDUCE3_INT_1");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()}; 

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("REDUCE3_INT_1");
      Int_type tvsum = m_vsum_init;
      Int_type tvmin = m_vmin_init;
      Int_type tvmax = m_vmax_init;

      RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
        RAJA::RangeSegment(ibegin, iend),
        RAJA::expt::Reduce<RAJA::operators::plus>(&tvsum),
        RAJA::expt::Reduce<RAJA::operators::minimum>(&tvmin),
        RAJA::expt::Reduce<RAJA::operators::maximum>(&tvmax),
        [=](Index_type i,
          RAJA::expt::ValOp<Int_type, RAJA::operators::plus>& vsum,
          RAJA::expt::ValOp<Int_type, RAJA::operators::minimum>& vmin,
          RAJA::expt::ValOp<Int_type, RAJA::operators::maximum>& vmax) {
          REDUCE3_INT_BODY_RAJA;
        }
      );

      m_vsum = static_cast<Int_type>(tvsum);
      m_vmin = static_cast<Int_type>(tvmin);
      m_vmax = static_cast<Int_type>(tvmax);
      RP_CALI_SUBKERNEL_END("REDUCE3_INT_1");

    }
    stopTimer();

  } else {
     getCout() << "\n  REDUCE3_INT : Unknown OMP Target variant id = " << vid << std::endl;
  }
}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(REDUCE3_INT, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace basic
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
