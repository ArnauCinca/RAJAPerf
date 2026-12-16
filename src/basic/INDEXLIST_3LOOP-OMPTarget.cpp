//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) 2017-22, Lawrence Livermore National Security, LLC
// and RAJA Performance Suite project contributors.
// See the RAJAPerf/COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "INDEXLIST_3LOOP.hpp"

#include "RAJA/RAJA.hpp"

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <iostream>

namespace rajaperf
{
namespace basic
{

#if defined(RAJA_ENABLE_OPENMP) && defined(RUN_OPENMP) \
 && _OPENMP >= 201811 && defined(RAJA_PERFSUITE_ENABLE_OPENMP5_SCAN)

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;

#endif


void INDEXLIST_3LOOP::runOpenMPTargetVariant(VariantID vid)
{
#if defined(RAJA_ENABLE_OPENMP) && defined(RUN_OPENMP) \
 && _OPENMP >= 201811 && defined(RAJA_PERFSUITE_ENABLE_OPENMP5_SCAN)

  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  INDEXLIST_3LOOP_DATA_SETUP;

  switch ( vid ) {

    case Base_OpenMPTarget : {

      INDEXLIST_3LOOP_COUNTS_SETUP(DataSpace::OmpTarget);

      OpenMPTargetStream target_stream(did);
      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("INDEXLIST_3LOOP_1");

        //#pragma omp target is_device_ptr(counts, x) device( did )
        //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
        #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) nowait \
                thread_limit(dims(3): threads_per_team, 1, 1) \
                is_device_ptr(counts, x) device( did )
        #pragma omp parallel
        {
          Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
          if (i < iend) {
            counts[i] = (INDEXLIST_3LOOP_CONDITIONAL) ? 1 : 0;
          }
        }
        RP_CALI_SUBKERNEL_END("INDEXLIST_3LOOP_1");

        Index_type count = 0;
        //#pragma omp target is_device_ptr(counts) device( did )
        //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1) \
        //                                          reduction(inscan, +:count)
        // OpenMP scan requires an associated worksharing loop.
        #pragma omp target teams distribute parallel for thread_limit(threads_per_team) nowait \
                                                  reduction(inscan, +:count) \
                                                  is_device_ptr(counts) device( did )
        for (Index_type i = ibegin; i < iend+1; ++i ) {
          Index_type inc = i < iend ? counts[i] : 0;
          counts[i] = count;
          #pragma omp scan exclusive(count)
          count += inc;
        }

        RP_CALI_SUBKERNEL_BEGIN("INDEXLIST_3LOOP_2");
        //#pragma omp target is_device_ptr(counts, list) device( did )
        //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
        const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
        #pragma omp target teams num_teams(dims(3): grid_size2, 1, 1) nowait \
                thread_limit(dims(3): threads_per_team, 1, 1) \
                is_device_ptr(counts, list) device( did )
        #pragma omp parallel
        {
          Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
          if (i < iend) {
            INDEXLIST_3LOOP_MAKE_LIST;
          }
        }
        RP_CALI_SUBKERNEL_END("INDEXLIST_3LOOP_2");

        getOpenMPDeviceData(&m_len, counts + iend, 1);
        target_stream.sync();

      }
      target_stream.sync();
      stopTimer();

      INDEXLIST_3LOOP_COUNTS_TEARDOWN(DataSpace::OmpTarget);

      break;
    }

    case Base_OpenMPTarget_Bare : {

      INDEXLIST_3LOOP_COUNTS_SETUP(DataSpace::OmpTarget);

      OpenMPTargetStream target_stream(did);
      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("INDEXLIST_3LOOP_1");

        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
        #pragma omp target teams ompx_bare num_teams(grid_size) nowait \
                thread_limit(threads_per_team) \
                is_device_ptr(counts, x) device( did )
        {
          Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
          if (i < iend) {
            counts[i] = (INDEXLIST_3LOOP_CONDITIONAL) ? 1 : 0;
          }
        }
        RP_CALI_SUBKERNEL_END("INDEXLIST_3LOOP_1");

        // OpenMP scan requires a worksharing loop, as in Base_OpenMPTarget.
        Index_type count = 0;
        #pragma omp target teams distribute parallel for thread_limit(threads_per_team) nowait \
                                                  reduction(inscan, +:count) \
                                                  is_device_ptr(counts) device( did )
        for (Index_type i = ibegin; i < iend+1; ++i ) {
          Index_type inc = i < iend ? counts[i] : 0;
          counts[i] = count;
          #pragma omp scan exclusive(count)
          count += inc;
        }

        RP_CALI_SUBKERNEL_BEGIN("INDEXLIST_3LOOP_2");
        const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
        #pragma omp target teams ompx_bare num_teams(grid_size2) nowait \
                thread_limit(threads_per_team) \
                is_device_ptr(counts, list) device( did )
        {
          Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
          if (i < iend) {
            INDEXLIST_3LOOP_MAKE_LIST;
          }
        }
        RP_CALI_SUBKERNEL_END("INDEXLIST_3LOOP_2");

        getOpenMPDeviceData(&m_len, counts + iend, 1);
        target_stream.sync();

      }
      target_stream.sync();
      stopTimer();

      INDEXLIST_3LOOP_COUNTS_TEARDOWN(DataSpace::OmpTarget);

      break;
    }

    case Base_OpenMPTarget_ParallelFor : {

      INDEXLIST_3LOOP_COUNTS_SETUP(DataSpace::OmpTarget);

      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(iend - ibegin + 1, threads_per_team);

      OpenMPTargetStream target_stream(did);
      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("INDEXLIST_3LOOP_1");
        #pragma omp target is_device_ptr(counts, x) device( did ) nowait
        #pragma omp teams distribute parallel for num_teams(grid_size) \
                thread_limit(threads_per_team) schedule(static, 1)
        for (Index_type i = ibegin; i < iend; ++i ) {
          counts[i] = (INDEXLIST_3LOOP_CONDITIONAL) ? 1 : 0;
        }
        RP_CALI_SUBKERNEL_END("INDEXLIST_3LOOP_1");

        Index_type count = 0;
        #pragma omp target is_device_ptr(counts) device( did ) nowait
        #pragma omp teams distribute parallel for num_teams(grid_size2) thread_limit(threads_per_team) \
                                                  reduction(inscan, +:count)
        for (Index_type i = ibegin; i < iend+1; ++i ) {
          Index_type inc = i < iend ? counts[i] : 0;
          counts[i] = count;
          #pragma omp scan exclusive(count)
          count += inc;
        }

        RP_CALI_SUBKERNEL_BEGIN("INDEXLIST_3LOOP_2");
        #pragma omp target is_device_ptr(counts, list) device( did ) nowait
        #pragma omp teams distribute parallel for num_teams(grid_size) \
                thread_limit(threads_per_team) schedule(static, 1)
        for (Index_type i = ibegin; i < iend; ++i ) {
          INDEXLIST_3LOOP_MAKE_LIST;
        }
        RP_CALI_SUBKERNEL_END("INDEXLIST_3LOOP_2");

        getOpenMPDeviceData(&m_len, counts + iend, 1);
        target_stream.sync();

      }
      target_stream.sync();
      stopTimer();

      INDEXLIST_3LOOP_COUNTS_TEARDOWN(DataSpace::OmpTarget);

      break;
    }

    default : {
      getCout() << "\n  INDEXLIST_3LOOP : Unknown variant id = " << vid << std::endl;
    }

  }

#else
  RAJA_UNUSED_VAR(vid);
#endif
}

#if defined(RAJA_ENABLE_OPENMP) && defined(RUN_OPENMP) \
 && _OPENMP >= 201811 && defined(RAJA_PERFSUITE_ENABLE_OPENMP5_SCAN)
RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(INDEXLIST_3LOOP, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor)
#else
void INDEXLIST_3LOOP::defineOpenMPTargetVariantTunings() {}
#endif

} // end namespace basic
} // end namespace rajaperf
