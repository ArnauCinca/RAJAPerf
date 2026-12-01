//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "FIRST_MIN.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"

#include <iostream>

namespace rajaperf
{
namespace lcals
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;


void FIRST_MIN::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  FIRST_MIN_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("FIRST_MIN_1");
      #pragma omp declare reduction(minloc : MyMinLoc : \
                                    omp_out = MinLoc_compare(omp_out, omp_in))\
                                    initializer (omp_priv = omp_orig)

      FIRST_MIN_MINLOC_INIT;

      //#pragma omp target is_device_ptr(x) device( did ) map(tofrom:mymin)
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1) \
      //            reduction(minloc:mymin)
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              reduction(minloc:mymin) is_device_ptr(x) device( did ) map(tofrom:mymin)
      #pragma omp parallel reduction(minloc:mymin)
      {
        Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (i < iend) {
          FIRST_MIN_BODY;
        }
      }

      m_minloc = mymin.loc;
      RP_CALI_SUBKERNEL_END("FIRST_MIN_1");

    }
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("FIRST_MIN_1");
      Real_type xmin = m_xmin_init;

      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) is_device_ptr(x) device(did) map(tofrom:xmin)
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend) {
          #pragma omp atomic compare
          if (x[i] < xmin) { xmin = x[i]; }
        }
      }

      // A second launch keeps the minimum value and its first location consistent.
      Index_type minloc = xmin < m_xmin_init ? iend : m_initloc;
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) is_device_ptr(x) device(did) map(tofrom:minloc)
      {
        Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (i < iend && x[i] == xmin) {
          #pragma omp atomic compare
          if (i < minloc) { minloc = i; }
        }
      }

      m_minloc = minloc;
      RP_CALI_SUBKERNEL_END("FIRST_MIN_1");

    }
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("FIRST_MIN_1");
      #pragma omp declare reduction(minloc : MyMinLoc : \
                                    omp_out = MinLoc_compare(omp_out, omp_in))\
                                    initializer (omp_priv = omp_orig)

      FIRST_MIN_MINLOC_INIT;

      #pragma omp target is_device_ptr(x) device( did ) map(tofrom:mymin)
      #pragma omp teams distribute parallel for num_teams(grid_size) \
              thread_limit(threads_per_team) schedule(static, 1) \
                  reduction(minloc:mymin)
      for (Index_type i = ibegin; i < iend; ++i ) {
        FIRST_MIN_BODY;
      }

      m_minloc = mymin.loc;
      RP_CALI_SUBKERNEL_END("FIRST_MIN_1");

    }
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("FIRST_MIN_1");
      RAJA::expt::ValLoc<Real_type, Index_type> tminloc(m_xmin_init,
                                                        m_initloc);

      RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
        RAJA::RangeSegment(ibegin, iend),
        RAJA::expt::Reduce<RAJA::operators::minimum>(&tminloc),
        [=](Index_type i,
          RAJA::expt::ValLocOp<Real_type, Index_type,
                               RAJA::operators::minimum>& minloc) {
          FIRST_MIN_BODY_RAJA;
        }
      );

      m_minloc = static_cast<Index_type>(tminloc.getLoc());
      RP_CALI_SUBKERNEL_END("FIRST_MIN_1");

    }
    stopTimer();

  } else {
     getCout() << "\n  FIRST_MIN : Unknown OMP Target variant id = " << vid << std::endl;
  }

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(FIRST_MIN, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace lcals
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
