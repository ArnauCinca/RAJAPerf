//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "TRIDIAG_ELIM.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <iostream>

namespace rajaperf
{
namespace lcals
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;


void TRIDIAG_ELIM::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 1;
  const Index_type iend = m_N;

  TRIDIAG_ELIM_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("TRIDIAG_ELIM_1");
      //#pragma omp target is_device_ptr(xout, xin, y, z) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      /* Previous launch offset the first lane to index one.
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(xout, xin, y, z) device( did )
      #pragma omp parallel
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          TRIDIAG_ELIM_BODY;
        }
      }
      */

      // Match CUDA: launch from index zero and guard the lower boundary.
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(xout, xin, y, z) device( did ) nowait
      #pragma omp parallel
      {
        Index_type i = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i > 0 && i < iend) {
          TRIDIAG_ELIM_BODY;
        }
      }
      RP_CALI_SUBKERNEL_END("TRIDIAG_ELIM_1");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("TRIDIAG_ELIM_1");
      /* Previous launch offset the first lane to index one.
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(xout, xin, y, z) device( did )
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          TRIDIAG_ELIM_BODY;
        }
      }
      */

      // Match CUDA: launch from index zero and guard the lower boundary.
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(xout, xin, y, z) device( did ) nowait
      {
        Index_type i = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i > 0 && i < iend) {
          TRIDIAG_ELIM_BODY;
        }
      }
      RP_CALI_SUBKERNEL_END("TRIDIAG_ELIM_1");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("TRIDIAG_ELIM_1");
      #pragma omp target is_device_ptr(xout, xin, y, z) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type i = ibegin; i < iend; ++i ) {
        TRIDIAG_ELIM_BODY;
      }
      RP_CALI_SUBKERNEL_END("TRIDIAG_ELIM_1");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("TRIDIAG_ELIM_1");
      RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
        RAJA::RangeSegment(ibegin, iend), [=](Index_type i) {
        TRIDIAG_ELIM_BODY;
      });
      RP_CALI_SUBKERNEL_END("TRIDIAG_ELIM_1");

    }
    stopTimer();

  } else {
     getCout() << "\n  TRIDIAG_ELIM : Unknown OMP Tagretvariant id = " << vid << std::endl;
  }
}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(TRIDIAG_ELIM, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace lcals
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
