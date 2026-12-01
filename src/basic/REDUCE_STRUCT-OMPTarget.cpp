//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "REDUCE_STRUCT.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"

#include <iostream>

namespace rajaperf 
{
namespace basic
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;


void REDUCE_STRUCT::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  REDUCE_STRUCT_DATA_SETUP;

  switch ( vid ) {

    case Base_OpenMPTarget : {

      Real_ptr xa = x;
      Real_ptr ya = y;

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("REDUCE_STRUCT_1");
        Real_type xsum = m_init_sum; Real_type ysum = m_init_sum;
        Real_type xmin = m_init_min; Real_type ymin = m_init_min;
        Real_type xmax = m_init_max; Real_type ymax = m_init_max;

        //#pragma omp target is_device_ptr(xa, ya) device( did ) \
        //                   map(tofrom:xsum, xmin, xmax, ysum, ymin, ymax)
        //#pragma omp teams distribute parallel for \
        //                  thread_limit(threads_per_team) schedule(static,1) \
        //                       reduction(+:xsum) \
        //                       reduction(min:xmin) \
        //                       reduction(max:xmax), \
        //                       reduction(+:ysum), \
        //                       reduction(min:ymin), \
        //                       reduction(max:ymax)
        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
        #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
                thread_limit(dims(3): threads_per_team, 1, 1) \
                reduction(+:xsum) reduction(min:xmin) reduction(max:xmax) reduction(+:ysum) reduction(min:ymin) reduction(max:ymax) is_device_ptr(xa, ya) device( did ) map(tofrom:xsum, xmin, xmax, ysum, ymin, ymax)
        #pragma omp parallel reduction(+:xsum) reduction(min:xmin) reduction(max:xmax) reduction(+:ysum) reduction(min:ymin) reduction(max:ymax)
        {
          Index_type i = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
          if (i < iend) {
            xsum += xa[i] ;
            xmin = RAJA_MIN(xmin, xa[i]) ;
            xmax = RAJA_MAX(xmax, xa[i]) ;
            ysum += ya[i] ;
            ymin = RAJA_MIN(ymin, ya[i]) ;
            ymax = RAJA_MAX(ymax, ya[i]) ;
          }
        }

        points.SetCenter(xsum/points.N, ysum/points.N);
        points.SetXMin(xmin);
        points.SetXMax(xmax);
        points.SetYMin(ymin); 
        points.SetYMax(ymax);
        m_points = points;
        RP_CALI_SUBKERNEL_END("REDUCE_STRUCT_1");

      }
      stopTimer();

      break;
    }

    case Base_OpenMPTarget_Bare : {

      Real_ptr xa = x;
      Real_ptr ya = y;

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("REDUCE_STRUCT_1");
        Real_type xsum = m_init_sum; Real_type ysum = m_init_sum;
        Real_type xmin = m_init_min; Real_type ymin = m_init_min;
        Real_type xmax = m_init_max; Real_type ymax = m_init_max;
        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
        #pragma omp target teams ompx_bare num_teams(grid_size) \
                thread_limit(threads_per_team) \
                is_device_ptr(xa, ya) device( did ) map(tofrom:xsum, xmin, xmax, ysum, ymin, ymax)
        {
          Index_type i = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
          if (i < iend) {
            RAJAPERF_ATOMIC_ADD_OMP(xsum, xa[i]);
            #pragma omp atomic compare
            if (xa[i] < xmin) { xmin = xa[i]; }
            #pragma omp atomic compare
            if (xa[i] > xmax) { xmax = xa[i]; }
            RAJAPERF_ATOMIC_ADD_OMP(ysum, ya[i]);
            #pragma omp atomic compare
            if (ya[i] < ymin) { ymin = ya[i]; }
            #pragma omp atomic compare
            if (ya[i] > ymax) { ymax = ya[i]; }
          }
        }

        points.SetCenter(xsum/points.N, ysum/points.N);
        points.SetXMin(xmin);
        points.SetXMax(xmax);
        points.SetYMin(ymin);
        points.SetYMax(ymax);
        m_points = points;
        RP_CALI_SUBKERNEL_END("REDUCE_STRUCT_1");

      }
      stopTimer();

      break;
    }

    case Base_OpenMPTarget_ParallelFor : {

      Real_ptr xa = x;
      Real_ptr ya = y;

      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("REDUCE_STRUCT_1");
        Real_type xsum = m_init_sum; Real_type ysum = m_init_sum;
        Real_type xmin = m_init_min; Real_type ymin = m_init_min;
        Real_type xmax = m_init_max; Real_type ymax = m_init_max;

        #pragma omp target is_device_ptr(xa, ya) device( did ) \
                           map(tofrom:xsum, xmin, xmax, ysum, ymin, ymax)
        #pragma omp teams distribute parallel for num_teams(grid_size) \
                          thread_limit(threads_per_team) schedule(static,1) \
                               reduction(+:xsum) \
                               reduction(min:xmin) \
                               reduction(max:xmax), \
                               reduction(+:ysum), \
                               reduction(min:ymin), \
                               reduction(max:ymax)
        for (Index_type i = ibegin; i < iend; ++i ) {
          xsum += xa[i] ;
          xmin = RAJA_MIN(xmin, xa[i]) ;
          xmax = RAJA_MAX(xmax, xa[i]) ;
          ysum += ya[i] ;
          ymin = RAJA_MIN(ymin, ya[i]) ;
          ymax = RAJA_MAX(ymax, ya[i]) ;
        }

        points.SetCenter(xsum/points.N, ysum/points.N);
        points.SetXMin(xmin);
        points.SetXMax(xmax);
        points.SetYMin(ymin);
        points.SetYMax(ymax);
        m_points = points;
        RP_CALI_SUBKERNEL_END("REDUCE_STRUCT_1");

      }
      stopTimer();

      break;
    }

    case RAJA_OpenMPTarget : {

      auto res{getOmpTargetResource()}; 

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("REDUCE_STRUCT_1");
        Real_type txsum = m_init_sum;
        Real_type tysum = m_init_sum;
        Real_type txmin = m_init_min;
        Real_type tymin = m_init_min;
        Real_type txmax = m_init_max;
        Real_type tymax = m_init_max;

        RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
          RAJA::RangeSegment(ibegin, iend),
          RAJA::expt::Reduce<RAJA::operators::plus>(&txsum),
          RAJA::expt::Reduce<RAJA::operators::plus>(&tysum),
          RAJA::expt::Reduce<RAJA::operators::minimum>(&txmin),
          RAJA::expt::Reduce<RAJA::operators::minimum>(&tymin),
          RAJA::expt::Reduce<RAJA::operators::maximum>(&txmax),
          RAJA::expt::Reduce<RAJA::operators::maximum>(&tymax),
          [=](Index_type i,
            RAJA::expt::ValOp<Real_type, RAJA::operators::plus>& xsum,
            RAJA::expt::ValOp<Real_type, RAJA::operators::plus>& ysum,
            RAJA::expt::ValOp<Real_type, RAJA::operators::minimum>& xmin,
            RAJA::expt::ValOp<Real_type, RAJA::operators::minimum>& ymin,
            RAJA::expt::ValOp<Real_type, RAJA::operators::maximum>& xmax,
            RAJA::expt::ValOp<Real_type, RAJA::operators::maximum>& ymax ) {
            REDUCE_STRUCT_BODY_RAJA;
          }
        );

        points.SetCenter(static_cast<Real_type>(txsum)/(points.N),
                         static_cast<Real_type>(tysum)/(points.N));
        points.SetXMin(static_cast<Real_type>(txmin));
        points.SetXMax(static_cast<Real_type>(txmax));
        points.SetYMin(static_cast<Real_type>(tymin));
        points.SetYMax(static_cast<Real_type>(tymax));
        m_points = points;
        RP_CALI_SUBKERNEL_END("REDUCE_STRUCT_1");

      }
      stopTimer();

      break;
    }

    default:
     getCout() << "\n  REDUCE_STRUCT : Unknown OMP Target variant id = " << vid << std::endl;
  }

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(REDUCE_STRUCT, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace basic
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
