//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "POLYBENCH_MVT.hpp"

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

void POLYBENCH_MVT::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();

  POLYBENCH_MVT_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_MVT_1");
      //#pragma omp target is_device_ptr(x1,A,y1) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(N, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(x1,A,y1) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < N) {
          POLYBENCH_MVT_BODY1;
          for (Index_type j = 0; j < N; ++j ) {
            POLYBENCH_MVT_BODY2;
          }
          POLYBENCH_MVT_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_MVT_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_MVT_2");
      //#pragma omp target is_device_ptr(x2,A,y2) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(N, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size2, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(x2,A,y2) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < N) {
          POLYBENCH_MVT_BODY4;
          for (Index_type j = 0; j < N; ++j ) {
            POLYBENCH_MVT_BODY5;
          }
          POLYBENCH_MVT_BODY6;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_MVT_2");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    // Bare launches use the exact thread_limit dimensions, as CUDA does.

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_MVT_1");
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(N, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(x1,A,y1) device( did ) nowait
      {
        // Index_type i = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type i = ompx_block_id_x() * static_cast<Index_type>(threads_per_team) + ompx_thread_id_x();
        if (i < N) {
          POLYBENCH_MVT_BODY1;
          for (Index_type j = 0; j < N; ++j ) {
            POLYBENCH_MVT_BODY2;
          }
          POLYBENCH_MVT_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_MVT_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_MVT_2");
      const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(N, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size2) \
              thread_limit(threads_per_team) \
              is_device_ptr(x2,A,y2) device( did ) nowait
      {
        // Index_type i = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type i = ompx_block_id_x() * static_cast<Index_type>(threads_per_team) + ompx_thread_id_x();
        if (i < N) {
          POLYBENCH_MVT_BODY4;
          for (Index_type j = 0; j < N; ++j ) {
            POLYBENCH_MVT_BODY5;
          }
          POLYBENCH_MVT_BODY6;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_MVT_2");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(N, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_MVT_1");
      #pragma omp target is_device_ptr(x1,A,y1) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = 0; i < N; ++i ) {
        POLYBENCH_MVT_BODY1;
        for (Index_type j = 0; j < N; ++j ) {
          POLYBENCH_MVT_BODY2;
        }
        POLYBENCH_MVT_BODY3;
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_MVT_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_MVT_2");
      #pragma omp target is_device_ptr(x2,A,y2) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = 0; i < N; ++i ) {
        POLYBENCH_MVT_BODY4;
        for (Index_type j = 0; j < N; ++j ) {
          POLYBENCH_MVT_BODY5;
        }
        POLYBENCH_MVT_BODY6;
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_MVT_2");

    }
    target_stream.sync();
    stopTimer();

  } else if (vid == RAJA_OpenMPTarget) {

    auto res{getOmpTargetResource()};

    POLYBENCH_MVT_VIEWS_RAJA;

    using EXEC_POL =
      RAJA::KernelPolicy<
        RAJA::statement::For<0, RAJA::omp_target_parallel_for_exec<threads_per_team>,   // i
          RAJA::statement::Lambda<0, RAJA::Params<0>>,
          RAJA::statement::For<1, RAJA::seq_exec,   // j
            RAJA::statement::Lambda<1, RAJA::Segs<0,1>, RAJA::Params<0>>
          >,
          RAJA::statement::Lambda<2, RAJA::Segs<0>, RAJA::Params<0>>
        >
      >;

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RAJA::region<RAJA::seq_region>( [=]() {

        RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_MVT_1");
        RAJA::kernel_param_resource<EXEC_POL>(
          RAJA::make_tuple(RAJA::RangeSegment{0, N},
                           RAJA::RangeSegment{0, N}),
          RAJA::tuple<Real_type>{0.0},
          res,

          [=] (Real_type &dot) {
            POLYBENCH_MVT_BODY1_RAJA;
          },
          [=] (Index_type i, Index_type j, Real_type &dot) {
            POLYBENCH_MVT_BODY2_RAJA;
          },
          [=] (Index_type i, Real_type &dot) {
            POLYBENCH_MVT_BODY3_RAJA;
          }

        );
        RP_CALI_SUBKERNEL_END("POLYBENCH_MVT_1");

        RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_MVT_2");
        RAJA::kernel_param_resource<EXEC_POL>(
          RAJA::make_tuple(RAJA::RangeSegment{0, N},
                           RAJA::RangeSegment{0, N}),
          RAJA::tuple<Real_type>{0.0},
          res,

          [=] (Real_type &dot) {
            POLYBENCH_MVT_BODY4_RAJA;
          },
          [=] (Index_type i, Index_type j, Real_type &dot) {
            POLYBENCH_MVT_BODY5_RAJA;
          },
          [=] (Index_type i, Real_type &dot) {
            POLYBENCH_MVT_BODY6_RAJA;
          }

        );
        RP_CALI_SUBKERNEL_END("POLYBENCH_MVT_2");

      }); // end sequential region (for single-source code)

    }
    stopTimer();

  } else {
      getCout() << "\n  POLYBENCH_MVT : Unknown OMP Target variant id = " << vid << std::endl;
  }

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(POLYBENCH_MVT, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace polybench
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
