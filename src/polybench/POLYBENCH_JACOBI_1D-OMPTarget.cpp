//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "POLYBENCH_JACOBI_1D.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <iostream>

namespace rajaperf
{
namespace polybench
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;

void POLYBENCH_JACOBI_1D::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();

  POLYBENCH_JACOBI_1D_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_JACOBI_1D_1");
      //#pragma omp target is_device_ptr(A,B) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      /* Previous launch offset the first lane to the interior.
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(N-2, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(A,B) device( did )
      #pragma omp parallel
      {
        Index_type i = 1 + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < N-1) {
          POLYBENCH_JACOBI_1D_BODY1;
        }
      }
      */

      // Match CUDA: launch over N and leave both boundary elements unchanged.
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(N, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(A,B) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i > 0 && i < N-1) {
          POLYBENCH_JACOBI_1D_BODY1;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_JACOBI_1D_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_JACOBI_1D_2");
      //#pragma omp target is_device_ptr(A,B) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      /* Previous launch offset the first lane to the interior.
      const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(N-2, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size2, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(A,B) device( did )
      #pragma omp parallel
      {
        Index_type i = 1 + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < N-1) {
          POLYBENCH_JACOBI_1D_BODY2;
        }
      }
      */

      // Match CUDA: launch over N and leave both boundary elements unchanged.
      const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(N, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size2, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(A,B) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i > 0 && i < N-1) {
          POLYBENCH_JACOBI_1D_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_JACOBI_1D_2");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    // Bare launches use the exact thread_limit dimensions, as CUDA does.

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_JACOBI_1D_1");
      /* Previous launch offset the first lane to the interior.
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(N-2, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(A,B) device( did )
      {
        Index_type i = 1 + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < N-1) {
          POLYBENCH_JACOBI_1D_BODY1;
        }
      }
      */

      // Match CUDA: launch over N and leave both boundary elements unchanged.
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(N, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(A,B) device( did ) nowait
      {
        // Index_type i = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type i = ompx_block_id_x() * static_cast<Index_type>(threads_per_team) + ompx_thread_id_x();
        if (i > 0 && i < N-1) {
          POLYBENCH_JACOBI_1D_BODY1;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_JACOBI_1D_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_JACOBI_1D_2");
      /* Previous launch offset the first lane to the interior.
      const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(N-2, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size2) \
              thread_limit(threads_per_team) \
              is_device_ptr(A,B) device( did )
      {
        Index_type i = 1 + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < N-1) {
          POLYBENCH_JACOBI_1D_BODY2;
        }
      }
      */

      // Match CUDA: launch over N and leave both boundary elements unchanged.
      const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(N, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size2) \
              thread_limit(threads_per_team) \
              is_device_ptr(A,B) device( did ) nowait
      {
        // Index_type i = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type i = ompx_block_id_x() * static_cast<Index_type>(threads_per_team) + ompx_thread_id_x();
        if (i > 0 && i < N-1) {
          POLYBENCH_JACOBI_1D_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_JACOBI_1D_2");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(N - 2, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_JACOBI_1D_1");
      #pragma omp target is_device_ptr(A,B) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = 1; i < N-1; ++i ) {
        POLYBENCH_JACOBI_1D_BODY1;
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_JACOBI_1D_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_JACOBI_1D_2");
      #pragma omp target is_device_ptr(A,B) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = 1; i < N-1; ++i ) {
        POLYBENCH_JACOBI_1D_BODY2;
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_JACOBI_1D_2");

    }
    target_stream.sync();
    stopTimer();

  } else if (vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_JACOBI_1D_1");
      RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>> ( res,
        RAJA::RangeSegment{1, N-1}, [=] (Index_type i) {
          POLYBENCH_JACOBI_1D_BODY1;
      });
      RP_CALI_SUBKERNEL_END("POLYBENCH_JACOBI_1D_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_JACOBI_1D_2");
      RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>> ( res,
        RAJA::RangeSegment{1, N-1}, [=] (Index_type i) {
          POLYBENCH_JACOBI_1D_BODY2;
      });
      RP_CALI_SUBKERNEL_END("POLYBENCH_JACOBI_1D_2");

    }
    stopTimer();

  } else {
      getCout() << "\n  POLYBENCH_JACOBI_1D : Unknown OMP Target variant id = " << vid << std::endl;
  }

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(POLYBENCH_JACOBI_1D, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace polybench
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
