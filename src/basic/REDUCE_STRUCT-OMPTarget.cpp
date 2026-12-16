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

#pragma omp declare target
template <bool is_min>
inline void reduce_struct_atomic_minmax(Real_ptr acc, Real_type value)
{
#if defined(__NVPTX__)
  // Match CUDA's short-circuiting CAS for this benchmark's finite extrema.
  Real_type observed;
  #pragma omp atomic read relaxed memscope(device)
  observed = *acc;

  while (is_min ? value < observed : value > observed) {
    const Real_type expected = observed;
    #pragma omp atomic compare capture relaxed memscope(device)
    {
      observed = *acc;
      if (*acc == expected) { *acc = value; }
    }
    if (observed == expected) {
      break;
    }
    // A competing update may have made this candidate unnecessary.
  }
#else
  if constexpr (is_min) {
    RAJAPERF_ATOMIC_MIN_OMP(*acc, value);
  } else {
    RAJAPERF_ATOMIC_MAX_OMP(*acc, value);
  }
#endif
}
#pragma omp end declare target


void REDUCE_STRUCT::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  REDUCE_STRUCT_DATA_SETUP;

  switch ( vid ) {

    case Base_OpenMPTarget : {

      /* Previous implementation using OpenMP reductions.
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
      */

      Real_ptr mem;
      allocData(getReductionDataSpace(vid), mem, 6);
      const Real_type init_sum = m_init_sum;
      const Real_type init_min = m_init_min;
      const Real_type init_max = m_init_max;
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

      OpenMPTargetStream target_stream(did);
      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("REDUCE_STRUCT_1");
        Real_type imem[6] {init_sum, init_min, init_max, init_sum, init_min, init_max};
        initOpenMPDeviceData(mem, imem, 6);

        #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) nowait \
                thread_limit(dims(3): threads_per_team, 1, 1) \
                dyn_groupprivate(fallback(abort): 6 * threads_per_team * sizeof(Real_type)) \
                is_device_ptr(x, y, mem) device( did )
        #pragma omp parallel
        {
          Real_ptr shared =
              static_cast<Real_ptr>(omp_get_dyn_gprivate_nofb_ptr());
          const Index_type thread = omp_get_thread_num_dim(0);
          const Index_type block = omp_get_team_num_dim(0);
          const Index_type block_size = omp_get_num_threads_dim(0);
          const Index_type grid_stride = omp_get_num_teams_dim(0) * block_size;

          // Match reduce_struct's six shared arrays and reduction tree.
          Real_ptr pxsum = shared + 0 * block_size;
          Real_ptr pxmin = shared + 1 * block_size;
          Real_ptr pxmax = shared + 2 * block_size;
          Real_ptr pysum = shared + 3 * block_size;
          Real_ptr pymin = shared + 4 * block_size;
          Real_ptr pymax = shared + 5 * block_size;

          pxsum[thread] = init_sum;
          pxmin[thread] = init_min;
          pxmax[thread] = init_max;

          pysum[thread] = init_sum;
          pymin[thread] = init_min;
          pymax[thread] = init_max;

          for (Index_type i = ibegin + block * block_size + thread;
               i < iend; i += grid_stride) {
            pxsum[thread] += x[i];
            pxmin[thread] = RAJA_MIN(pxmin[thread], x[i]);
            pxmax[thread] = RAJA_MAX(pxmax[thread], x[i]);

            pysum[thread] += y[i];
            pymin[thread] = RAJA_MIN(pymin[thread], y[i]);
            pymax[thread] = RAJA_MAX(pymax[thread], y[i]);
          }
          #pragma omp barrier

          for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
            if (thread < offset) {
              pxsum[thread] += pxsum[thread + offset];
              pxmin[thread] = RAJA_MIN(pxmin[thread], pxmin[thread + offset]);
              pxmax[thread] = RAJA_MAX(pxmax[thread], pxmax[thread + offset]);

              pysum[thread] += pysum[thread + offset];
              pymin[thread] = RAJA_MIN(pymin[thread], pymin[thread + offset]);
              pymax[thread] = RAJA_MAX(pymax[thread], pymax[thread + offset]);
            }
            #pragma omp barrier
          }

          if (thread == 0) {
            RAJAPERF_ATOMIC_ADD_OMP(mem[0], pxsum[0]);
            reduce_struct_atomic_minmax<true>(mem + 1, pxmin[0]);
            reduce_struct_atomic_minmax<false>(mem + 2, pxmax[0]);

            RAJAPERF_ATOMIC_ADD_OMP(mem[3], pysum[0]);
            reduce_struct_atomic_minmax<true>(mem + 4, pymin[0]);
            reduce_struct_atomic_minmax<false>(mem + 5, pymax[0]);
          }
        }

        Real_type hmem[6];
        getOpenMPDeviceData(hmem, mem, 6);
        target_stream.sync();
        points.SetCenter(hmem[0]/points.N, hmem[3]/points.N);
        points.SetXMin(hmem[1]);
        points.SetXMax(hmem[2]);
        points.SetYMin(hmem[4]);
        points.SetYMax(hmem[5]);
        m_points = points;
        RP_CALI_SUBKERNEL_END("REDUCE_STRUCT_1");

      }
      target_stream.sync();
      stopTimer();

      deallocData(getReductionDataSpace(vid), mem);

      break;
    }

    case Base_OpenMPTarget_Bare : {

      Real_ptr mem;
      allocData(getReductionDataSpace(vid), mem, 6);
      const Real_type init_sum = m_init_sum;
      const Real_type init_min = m_init_min;
      const Real_type init_max = m_init_max;
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

      OpenMPTargetStream target_stream(did);
      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("REDUCE_STRUCT_1");
        Real_type imem[6] {init_sum, init_min, init_max, init_sum, init_min, init_max};
        initOpenMPDeviceData(mem, imem, 6);

        #pragma omp target teams ompx_bare num_teams(grid_size) nowait \
                thread_limit(threads_per_team) \
                ompx_dyn_cgroup_mem(6 * threads_per_team * sizeof(Real_type)) \
                is_device_ptr(x, y, mem) device( did )
        {
          Real_ptr shared =
              static_cast<Real_ptr>(llvm_omp_target_dynamic_shared_alloc());
          const Index_type thread = ompx_thread_id_x();
          const Index_type block = ompx_block_id_x();
          const Index_type block_size = ompx_block_dim_x();
          const Index_type grid_stride = ompx_grid_dim_x() * block_size;

          // Match reduce_struct's six shared arrays and reduction tree.
          Real_ptr pxsum = shared + 0 * block_size;
          Real_ptr pxmin = shared + 1 * block_size;
          Real_ptr pxmax = shared + 2 * block_size;
          Real_ptr pysum = shared + 3 * block_size;
          Real_ptr pymin = shared + 4 * block_size;
          Real_ptr pymax = shared + 5 * block_size;

          pxsum[thread] = init_sum;
          pxmin[thread] = init_min;
          pxmax[thread] = init_max;

          pysum[thread] = init_sum;
          pymin[thread] = init_min;
          pymax[thread] = init_max;

          for (Index_type i = ibegin + block * block_size + thread;
               i < iend; i += grid_stride) {
            pxsum[thread] += x[i];
            pxmin[thread] = RAJA_MIN(pxmin[thread], x[i]);
            pxmax[thread] = RAJA_MAX(pxmax[thread], x[i]);

            pysum[thread] += y[i];
            pymin[thread] = RAJA_MIN(pymin[thread], y[i]);
            pymax[thread] = RAJA_MAX(pymax[thread], y[i]);
          }
          ompx_sync_block_acq_rel();

          for (Index_type offset = block_size / 2; offset > 0; offset /= 2) {
            if (thread < offset) {
              pxsum[thread] += pxsum[thread + offset];
              pxmin[thread] = RAJA_MIN(pxmin[thread], pxmin[thread + offset]);
              pxmax[thread] = RAJA_MAX(pxmax[thread], pxmax[thread + offset]);

              pysum[thread] += pysum[thread + offset];
              pymin[thread] = RAJA_MIN(pymin[thread], pymin[thread + offset]);
              pymax[thread] = RAJA_MAX(pymax[thread], pymax[thread + offset]);
            }
            ompx_sync_block_acq_rel();
          }

          if (thread == 0) {
            RAJAPERF_ATOMIC_ADD_OMP(mem[0], pxsum[0]);
            reduce_struct_atomic_minmax<true>(mem + 1, pxmin[0]);
            reduce_struct_atomic_minmax<false>(mem + 2, pxmax[0]);

            RAJAPERF_ATOMIC_ADD_OMP(mem[3], pysum[0]);
            reduce_struct_atomic_minmax<true>(mem + 4, pymin[0]);
            reduce_struct_atomic_minmax<false>(mem + 5, pymax[0]);
          }
        }

        Real_type hmem[6];
        getOpenMPDeviceData(hmem, mem, 6);
        target_stream.sync();
        points.SetCenter(hmem[0]/points.N, hmem[3]/points.N);
        points.SetXMin(hmem[1]);
        points.SetXMax(hmem[2]);
        points.SetYMin(hmem[4]);
        points.SetYMax(hmem[5]);
        m_points = points;
        RP_CALI_SUBKERNEL_END("REDUCE_STRUCT_1");

      }
      target_stream.sync();
      stopTimer();

      deallocData(getReductionDataSpace(vid), mem);

      break;
    }

    case Base_OpenMPTarget_ParallelFor : {

      Real_ptr xa = x;
      Real_ptr ya = y;

      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

      OpenMPTargetStream target_stream(did);
      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RP_CALI_SUBKERNEL_BEGIN("REDUCE_STRUCT_1");
        Real_type xsum = m_init_sum; Real_type ysum = m_init_sum;
        Real_type xmin = m_init_min; Real_type ymin = m_init_min;
        Real_type xmax = m_init_max; Real_type ymax = m_init_max;

        #pragma omp target is_device_ptr(xa, ya) device( did ) nowait \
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

        target_stream.sync();
        points.SetCenter(xsum/points.N, ysum/points.N);
        points.SetXMin(xmin);
        points.SetXMax(xmax);
        points.SetYMin(ymin);
        points.SetYMax(ymax);
        m_points = points;
        RP_CALI_SUBKERNEL_END("REDUCE_STRUCT_1");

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
