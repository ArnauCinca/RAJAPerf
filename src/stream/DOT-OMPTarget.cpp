//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "DOT.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace rajaperf
{
namespace stream
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;

void DOT::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  DOT_DATA_SETUP;

  switch ( vid ) {

    case Base_OpenMPTarget : {

      Real_ptr dprod;
      allocData(getReductionDataSpace(vid), dprod, 1);
      // Reuse pinned host scalars so both copies can be queued without staging.
      Real_ptr dot_host = static_cast<Real_ptr>(
          omp_alloc(2 * sizeof(Real_type), llvm_omp_target_host_mem_alloc));
      if (!dot_host) {
        std::fprintf(stderr, "DOT: failed to allocate pinned host scalars\n");
        std::abort();
      }
      dot_host[0] = m_dot_init;
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

      OpenMPTargetStream target_stream(did);
      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("DOT_1");
        initOpenMPDeviceData(dprod, dot_host, 1);

        /* Previous implementation using OpenMP reductions.
        Real_type dot = m_dot_init;

        //#pragma omp target is_device_ptr(a, b) device( did ) map(tofrom:dot)
        //#pragma omp teams distribute parallel for reduction(+:dot) \
        //        thread_limit(threads_per_team) schedule(static, 1)
        //#pragma omp target teams distribute parallel for reduction(+:dot) \
        //        thread_limit(threads_per_team) is_device_ptr(a, b) device( did ) map(tofrom:dot)
        //for (Index_type i = ibegin; i < iend; ++i ) {
        //  DOT_BODY;
        //}

        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, threads_per_team);
        #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) thread_limit(dims(3): threads_per_team, 1, 1) \
                is_device_ptr(a, b) device( did ) map(tofrom:dot) reduction(+:dot)
        #pragma omp parallel reduction(+:dot)
        {
          Index_type i = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
          if (i < iend)
            DOT_BODY;
        }

        m_dot += dot;
        */

        #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) nowait \
                thread_limit(dims(3): threads_per_team, 1, 1) \
                dyn_groupprivate(fallback(abort): threads_per_team * sizeof(Real_type)) \
                is_device_ptr(a, b, dprod) device( did )
        #pragma omp parallel
        {
          Real_ptr pdot = static_cast<Real_ptr>(omp_get_dyn_gprivate_nofb_ptr());
          const Index_type thread = omp_get_thread_num_dim(0);
          const Index_type block = omp_get_team_num_dim(0);
          const Index_type block_size = omp_get_num_threads_dim(0);
          const Index_type grid_stride = omp_get_num_teams_dim(0) * block_size;

          // Match CUDA's shared-memory tree and one atomic per block.
          // The initial value is already in dprod; each lane starts at zero.
          pdot[thread] = Real_type(0);
          for (Index_type i = ibegin + block * block_size + thread;
               i < iend; i += grid_stride) {
            pdot[thread] += a[i] * b[i];
          }
          #pragma omp barrier

          for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
            if (thread < offset) {
              pdot[thread] += pdot[thread + offset];
            }
            #pragma omp barrier
          }

          if (thread == 0) {
            RAJAPERF_ATOMIC_ADD_OMP(*dprod, pdot[0]);
          }
        }

        getOpenMPDeviceData(dot_host + 1, dprod, 1);
        target_stream.sync();
        m_dot += dot_host[1];
        RP_CALI_SUBKERNEL_END("DOT_1");

      }
      target_stream.sync();
      stopTimer();

      deallocData(getReductionDataSpace(vid), dprod);
      omp_free(dot_host, llvm_omp_target_host_mem_alloc);

      break;
    }

    case Base_OpenMPTarget_Bare : {

      Real_ptr dprod;
      allocData(getReductionDataSpace(vid), dprod, 1);
      // Reuse pinned host scalars so both copies can be queued without staging.
      Real_ptr dot_host = static_cast<Real_ptr>(
          omp_alloc(2 * sizeof(Real_type), llvm_omp_target_host_mem_alloc));
      if (!dot_host) {
        std::fprintf(stderr, "DOT: failed to allocate pinned host scalars\n");
        std::abort();
      }
      dot_host[0] = m_dot_init;
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

      OpenMPTargetStream target_stream(did);
      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("DOT_1");
        initOpenMPDeviceData(dprod, dot_host, 1);

        /* Previous implementation using per-element global atomics.
        Real_type dot = m_dot_init;
        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, threads_per_team);
        #pragma omp target teams ompx_bare num_teams(grid_size) thread_limit(threads_per_team) \
                is_device_ptr(a, b) device( did ) map(tofrom:dot)
        {
          Index_type i = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
          if (i < iend)
            RAJAPERF_ATOMIC_ADD_OMP(dot, a[i] * b[i]);
        }

        m_dot += dot;
        */

        #pragma omp target teams ompx_bare num_teams(grid_size) nowait \
                thread_limit(threads_per_team) \
                ompx_dyn_cgroup_mem(threads_per_team * sizeof(Real_type)) \
                is_device_ptr(a, b, dprod) device( did )
        {
          Real_ptr pdot = static_cast<Real_ptr>(llvm_omp_target_dynamic_shared_alloc());
          const Index_type thread = ompx_thread_id_x();
          const Index_type block = ompx_block_id_x();
          const Index_type block_size = ompx_block_dim_x();
          const Index_type grid_stride = ompx_grid_dim_x() * block_size;

          // Match CUDA's shared-memory tree and one atomic per block.
          // The initial value is already in dprod; each lane starts at zero.
          pdot[thread] = Real_type(0);
          for (Index_type i = ibegin + block * block_size + thread;
               i < iend; i += grid_stride) {
            pdot[thread] += a[i] * b[i];
          }
          ompx_sync_block_acq_rel();

          for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
            if (thread < offset) {
              pdot[thread] += pdot[thread + offset];
            }
            ompx_sync_block_acq_rel();
          }

          if (thread == 0) {
            RAJAPERF_ATOMIC_ADD_OMP(*dprod, pdot[0]);
          }
        }

        getOpenMPDeviceData(dot_host + 1, dprod, 1);
        target_stream.sync();
        m_dot += dot_host[1];
        RP_CALI_SUBKERNEL_END("DOT_1");

      }
      target_stream.sync();
      stopTimer();

      deallocData(getReductionDataSpace(vid), dprod);
      omp_free(dot_host, llvm_omp_target_host_mem_alloc);

      break;
    }

    case Base_OpenMPTarget_ParallelFor : {

      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

      OpenMPTargetStream target_stream(did);
      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("DOT_1");
        Real_type dot = m_dot_init;

        #pragma omp target is_device_ptr(a, b) device( did ) map(tofrom:dot) nowait
        #pragma omp teams distribute parallel for num_teams(grid_size) reduction(+:dot) \
                thread_limit(threads_per_team) schedule(static, 1)
        for (Index_type i = ibegin; i < iend; ++i ) {
          DOT_BODY;
        }

        target_stream.sync();
        m_dot += dot;
        RP_CALI_SUBKERNEL_END("DOT_1");

      }
      target_stream.sync();
      stopTimer();

      break;
    }

    case RAJA_OpenMPTarget : {

      auto res{getOmpTargetResource()};

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("DOT_1");
        Real_type tdot = m_dot_init;

        RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
          RAJA::RangeSegment(ibegin, iend),
          RAJA::expt::Reduce<RAJA::operators::plus>(&tdot),
          [=] (Index_type i,
            RAJA::expt::ValOp<Real_type, RAJA::operators::plus>& dot) {
            DOT_BODY;
          }
        );

        m_dot += static_cast<Real_type>(tdot);
        RP_CALI_SUBKERNEL_END("DOT_1");

      }
      stopTimer();

      break;
    }

    default : {
      getCout() << "\n  DOT : Unknown OMP Target variant id = " << vid << std::endl;
    }

  }

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(DOT, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace stream
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
