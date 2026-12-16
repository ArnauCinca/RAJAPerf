//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "ENERGY.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <iostream>

namespace rajaperf
{
namespace apps
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;


void ENERGY::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  ENERGY_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_1");
      //#pragma omp target is_device_ptr(e_new, e_old, delvc, \
      //                                 p_old, q_old, work) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(e_new, e_old, delvc, p_old, q_old, work) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          ENERGY_BODY1;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_1");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_2");
      //#pragma omp target is_device_ptr(delvc, q_new, compHalfStep, \
      //                                 pHalfStep, e_new, bvc, pbvc, \
      //                                 ql_old, qq_old) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size2, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(delvc, q_new, compHalfStep, pHalfStep, e_new, bvc, pbvc, ql_old, qq_old) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          ENERGY_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_2");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_3");
      //#pragma omp target is_device_ptr(e_new, delvc, p_old, \
      //                                 q_old, pHalfStep, q_new) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size3 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size3, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(e_new, delvc, p_old, q_old, pHalfStep, q_new) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          ENERGY_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_3");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_4");
      //#pragma omp target is_device_ptr(e_new, work) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size4 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size4, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(e_new, work) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          ENERGY_BODY4;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_4");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_5");
      //#pragma omp target is_device_ptr(delvc, pbvc, e_new, vnewc, \
      //                                 bvc, p_new, ql_old, qq_old, \
      //                                 p_old, q_old, pHalfStep, q_new) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size5 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size5, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(delvc, pbvc, e_new, vnewc, bvc, p_new, ql_old, qq_old, p_old, q_old, pHalfStep, q_new) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          ENERGY_BODY5;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_5");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_6");
      //#pragma omp target is_device_ptr(delvc, pbvc, e_new, vnewc, \
      //                                 bvc, p_new, q_new, ql_old, qq_old) \
      //                                 device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size6 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size6, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(delvc, pbvc, e_new, vnewc, bvc, p_new, q_new, ql_old, qq_old) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          ENERGY_BODY6;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_6");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_1");
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(e_new, e_old, delvc, p_old, q_old, work) device( did ) nowait
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          ENERGY_BODY1;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_1");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_2");
      const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size2) \
              thread_limit(threads_per_team) \
              is_device_ptr(delvc, q_new, compHalfStep, pHalfStep, e_new, bvc, pbvc, ql_old, qq_old) device( did ) nowait
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          ENERGY_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_2");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_3");
      const size_t grid_size3 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size3) \
              thread_limit(threads_per_team) \
              is_device_ptr(e_new, delvc, p_old, q_old, pHalfStep, q_new) device( did ) nowait
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          ENERGY_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_3");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_4");
      const size_t grid_size4 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size4) \
              thread_limit(threads_per_team) \
              is_device_ptr(e_new, work) device( did ) nowait
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          ENERGY_BODY4;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_4");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_5");
      const size_t grid_size5 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size5) \
              thread_limit(threads_per_team) \
              is_device_ptr(delvc, pbvc, e_new, vnewc, bvc, p_new, ql_old, qq_old, p_old, q_old, pHalfStep, q_new) device( did ) nowait
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          ENERGY_BODY5;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_5");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_6");
      const size_t grid_size6 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size6) \
              thread_limit(threads_per_team) \
              is_device_ptr(delvc, pbvc, e_new, vnewc, bvc, p_new, q_new, ql_old, qq_old) device( did ) nowait
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          ENERGY_BODY6;
        }
      }
      RP_CALI_SUBKERNEL_END("ENERGY_6");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_1");
      #pragma omp target is_device_ptr(e_new, e_old, delvc, \
                                       p_old, q_old, work) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        ENERGY_BODY1;
      }
      RP_CALI_SUBKERNEL_END("ENERGY_1");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_2");
      #pragma omp target is_device_ptr(delvc, q_new, compHalfStep, \
                                       pHalfStep, e_new, bvc, pbvc, \
                                       ql_old, qq_old) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        ENERGY_BODY2;
      }
      RP_CALI_SUBKERNEL_END("ENERGY_2");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_3");
      #pragma omp target is_device_ptr(e_new, delvc, p_old, \
                                       q_old, pHalfStep, q_new) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        ENERGY_BODY3;
      }
      RP_CALI_SUBKERNEL_END("ENERGY_3");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_4");
      #pragma omp target is_device_ptr(e_new, work) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        ENERGY_BODY4;
      }
      RP_CALI_SUBKERNEL_END("ENERGY_4");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_5");
      #pragma omp target is_device_ptr(delvc, pbvc, e_new, vnewc, \
                                       bvc, p_new, ql_old, qq_old, \
                                       p_old, q_old, pHalfStep, q_new) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        ENERGY_BODY5;
      }
      RP_CALI_SUBKERNEL_END("ENERGY_5");

      RP_CALI_SUBKERNEL_BEGIN("ENERGY_6");
      #pragma omp target is_device_ptr(delvc, pbvc, e_new, vnewc, \
                                       bvc, p_new, q_new, ql_old, qq_old) \
                                       device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        ENERGY_BODY6;
      }
      RP_CALI_SUBKERNEL_END("ENERGY_6");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RAJA::region<RAJA::seq_region>( [=]() {

        RP_CALI_SUBKERNEL_BEGIN("ENERGY_1");
        RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
          RAJA::RangeSegment(ibegin, iend), [=](Index_type i) {
          ENERGY_BODY1;
        });
        RP_CALI_SUBKERNEL_END("ENERGY_1");

        RP_CALI_SUBKERNEL_BEGIN("ENERGY_2");
        RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
          RAJA::RangeSegment(ibegin, iend), [=](Index_type i) {
          ENERGY_BODY2;
        });
        RP_CALI_SUBKERNEL_END("ENERGY_2");

        RP_CALI_SUBKERNEL_BEGIN("ENERGY_3");
        RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
          RAJA::RangeSegment(ibegin, iend), [=](Index_type i) {
          ENERGY_BODY3;
        });
        RP_CALI_SUBKERNEL_END("ENERGY_3");

        RP_CALI_SUBKERNEL_BEGIN("ENERGY_4");
        RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
          RAJA::RangeSegment(ibegin, iend), [=](Index_type i) {
          ENERGY_BODY4;
        });
        RP_CALI_SUBKERNEL_END("ENERGY_4");

        RP_CALI_SUBKERNEL_BEGIN("ENERGY_5");
        RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
          RAJA::RangeSegment(ibegin, iend), [=](Index_type i) {
          ENERGY_BODY5;
        });
        RP_CALI_SUBKERNEL_END("ENERGY_5");

        RP_CALI_SUBKERNEL_BEGIN("ENERGY_6");
        RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
          RAJA::RangeSegment(ibegin, iend), [=](Index_type i) {
          ENERGY_BODY6;
        });
        RP_CALI_SUBKERNEL_END("ENERGY_6");

      }); // end sequential region (for single-source code)

    }
    stopTimer();

  } else {
     getCout() << "\n  ENERGY : Unknown OMP Target variant id = " << vid << std::endl;
  }
}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(ENERGY, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace apps
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
