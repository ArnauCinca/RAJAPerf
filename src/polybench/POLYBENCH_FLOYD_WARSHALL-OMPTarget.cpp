//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "POLYBENCH_FLOYD_WARSHALL.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <iostream>

namespace rajaperf
{
namespace polybench
{

  const size_t threads_per_team = 256;
  // Match the CUDA block shape, with the innermost index along x.
  const size_t threads_per_team_x = 32;
  const size_t threads_per_team_y = threads_per_team / threads_per_team_x;

void POLYBENCH_FLOYD_WARSHALL::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();

  POLYBENCH_FLOYD_WARSHALL_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      for (Index_type k = 0; k < N; ++k) {

        RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FLOYD_WARSHALL_k");
        //#pragma omp target is_device_ptr(pout,pin) device( did )
        //#pragma omp teams distribute parallel for schedule(static, 1) collapse(2)
        const size_t grid_size_x = RAJA_DIVIDE_CEILING_INT(N, threads_per_team_x);
        const size_t grid_size_y = RAJA_DIVIDE_CEILING_INT(N, threads_per_team_y);
        #pragma omp target teams num_teams(dims(3): grid_size_x, grid_size_y, 1) \
                thread_limit(dims(3): threads_per_team_x, threads_per_team_y, 1) \
                is_device_ptr(pout,pin) device( did ) nowait
        #pragma omp parallel
        {
          Index_type j = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
          Index_type i = omp_get_team_num_dim(1) * omp_get_num_threads_dim(1) + omp_get_thread_num_dim(1);
          if (j < N && i < N) {
            POLYBENCH_FLOYD_WARSHALL_BODY;
          }
        }
        RP_CALI_SUBKERNEL_END("POLYBENCH_FLOYD_WARSHALL_k");

      }

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    // Bare launches use the exact thread_limit dimensions, as CUDA does.

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      for (Index_type k = 0; k < N; ++k) {

        RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FLOYD_WARSHALL_k");
        const size_t grid_size_x = RAJA_DIVIDE_CEILING_INT(N, threads_per_team_x);
        const size_t grid_size_y = RAJA_DIVIDE_CEILING_INT(N, threads_per_team_y);
        /* Previous bare implementation using a flattened launch.
        #pragma omp target teams ompx_bare num_teams(grid_size_x * grid_size_y) \
                thread_limit(threads_per_team_x * threads_per_team_y) \
                is_device_ptr(pout,pin) device( did )
        {
          // Decode the flattened launch using the Base variant's tile shape.
          const Index_type block_x = ompx_block_id_x() % grid_size_x;
          const Index_type block_y = ompx_block_id_x() / grid_size_x;
          const Index_type thread_x = ompx_thread_id_x() % threads_per_team_x;
          const Index_type thread_y = ompx_thread_id_x() / threads_per_team_x;
          Index_type j = block_x * threads_per_team_x + thread_x;
          Index_type i = block_y * threads_per_team_y + thread_y;
          if (j < N && i < N) {
            POLYBENCH_FLOYD_WARSHALL_BODY;
          }
        }
        */

        #pragma omp target teams ompx_bare num_teams(grid_size_x, grid_size_y, 1) \
                thread_limit(threads_per_team_x, threads_per_team_y, 1) \
                is_device_ptr(pout,pin) device( did ) nowait
        {
          // Index_type j = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
          Index_type j = ompx_block_id_x() * static_cast<Index_type>(threads_per_team_x) + ompx_thread_id_x();
          // Index_type i = ompx_block_id_y() * ompx_block_dim_y() + ompx_thread_id_y();
          Index_type i = ompx_block_id_y() * static_cast<Index_type>(threads_per_team_y) + ompx_thread_id_y();
          if (j < N && i < N) {
            POLYBENCH_FLOYD_WARSHALL_BODY;
          }
        }
        RP_CALI_SUBKERNEL_END("POLYBENCH_FLOYD_WARSHALL_k");

      }

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(static_cast<size_t>(N) * N, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      for (Index_type k = 0; k < N; ++k) {

        RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FLOYD_WARSHALL_k");
        #pragma omp target is_device_ptr(pout,pin) device( did ) nowait
        #pragma omp teams distribute parallel for num_teams(grid_size) \
                thread_limit(threads_per_team) schedule(static, 1) collapse(2)
        for (Index_type i = 0; i < N; ++i) {
          for (Index_type j = 0; j < N; ++j) {
            POLYBENCH_FLOYD_WARSHALL_BODY;
          }
        }
        RP_CALI_SUBKERNEL_END("POLYBENCH_FLOYD_WARSHALL_k");

      }

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    POLYBENCH_FLOYD_WARSHALL_VIEWS_RAJA;

    using EXEC_POL =
      RAJA::KernelPolicy<
        RAJA::statement::For<0, RAJA::seq_exec,
          RAJA::statement::Collapse<RAJA::omp_target_parallel_collapse_exec,
                                    RAJA::ArgList<1, 2>,
            RAJA::statement::Lambda<0>
          >
        >
      >;

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FLOYD_WARSHALL_k");
      RAJA::kernel_resource<EXEC_POL>( RAJA::make_tuple(RAJA::RangeSegment{0, N},
                                                        RAJA::RangeSegment{0, N},
                                                        RAJA::RangeSegment{0, N}),
        res,
        [=] (Index_type k, Index_type i, Index_type j) {
          POLYBENCH_FLOYD_WARSHALL_BODY_RAJA;
        }
      );
      RP_CALI_SUBKERNEL_END("POLYBENCH_FLOYD_WARSHALL_k");

    }
    stopTimer();

  } else {
      getCout() << "\n  POLYBENCH_FLOYD_WARSHALL : Unknown OMP Target variant id = " << vid << std::endl;
  }

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(POLYBENCH_FLOYD_WARSHALL, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace polybench
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
