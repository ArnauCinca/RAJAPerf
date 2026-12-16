//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "HYDRO_2D.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <iostream>

namespace rajaperf
{
namespace lcals
{

  const size_t threads_per_team = 256;
  // Match the CUDA block shape, with the innermost index along x.
  const size_t threads_per_team_x = 32;
  const size_t threads_per_team_y = threads_per_team / threads_per_team_x;

void HYDRO_2D::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type kbeg = 1;
  const Index_type kend = m_kn - 1;
  const Index_type jbeg = 1;
  const Index_type jend = m_jn - 1;

  HYDRO_2D_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      //#pragma omp target is_device_ptr(zadat, zbdat, zpdat, \
      //                                 zqdat, zrdat, zmdat) device( did )
      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_1");
      //#pragma omp teams distribute parallel for schedule(static, 1) collapse(2)
      const size_t grid_size_x = RAJA_DIVIDE_CEILING_INT(jend - jbeg, threads_per_team_x);
      const size_t grid_size_y = RAJA_DIVIDE_CEILING_INT(kend - kbeg, threads_per_team_y);
      #pragma omp target teams num_teams(dims(3): grid_size_x, grid_size_y, 1) \
              thread_limit(dims(3): threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(zadat, zbdat, zpdat, zqdat, zrdat, zmdat) device( did ) nowait
      #pragma omp parallel
      {
        Index_type j = jbeg + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        Index_type k = kbeg + omp_get_team_num_dim(1) * omp_get_num_threads_dim(1) + omp_get_thread_num_dim(1);
        if (j < jend && k < kend) {
          HYDRO_2D_BODY1;
        }
      }
      RP_CALI_SUBKERNEL_END("HYDRO_2D_1");

      //#pragma omp target is_device_ptr(zudat, zvdat, zadat, \
      //                                 zbdat, zzdat, zrdat) device( did )
      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_2");
      //#pragma omp teams distribute parallel for schedule(static, 1) collapse(2)
      const size_t grid_size2_x = RAJA_DIVIDE_CEILING_INT(jend - jbeg, threads_per_team_x);
      const size_t grid_size2_y = RAJA_DIVIDE_CEILING_INT(kend - kbeg, threads_per_team_y);
      #pragma omp target teams num_teams(dims(3): grid_size2_x, grid_size2_y, 1) \
              thread_limit(dims(3): threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(zudat, zvdat, zadat, zbdat, zzdat, zrdat) device( did ) nowait
      #pragma omp parallel
      {
        Index_type j = jbeg + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        Index_type k = kbeg + omp_get_team_num_dim(1) * omp_get_num_threads_dim(1) + omp_get_thread_num_dim(1);
        if (j < jend && k < kend) {
          HYDRO_2D_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("HYDRO_2D_2");

      //#pragma omp target is_device_ptr(zroutdat, zzoutdat, \
      //                                 zrdat, zudat, zzdat, zvdat) device( did )
      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_3");
      //#pragma omp teams distribute parallel for schedule(static, 1) collapse(2)
      const size_t grid_size3_x = RAJA_DIVIDE_CEILING_INT(jend - jbeg, threads_per_team_x);
      const size_t grid_size3_y = RAJA_DIVIDE_CEILING_INT(kend - kbeg, threads_per_team_y);
      #pragma omp target teams num_teams(dims(3): grid_size3_x, grid_size3_y, 1) \
              thread_limit(dims(3): threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(zroutdat, zzoutdat, zrdat, zudat, zzdat, zvdat) device( did ) nowait
      #pragma omp parallel
      {
        Index_type j = jbeg + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        Index_type k = kbeg + omp_get_team_num_dim(1) * omp_get_num_threads_dim(1) + omp_get_thread_num_dim(1);
        if (j < jend && k < kend) {
          HYDRO_2D_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("HYDRO_2D_3");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {


      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_1");

      const size_t grid_size_x = RAJA_DIVIDE_CEILING_INT(jend - jbeg, threads_per_team_x);
      const size_t grid_size_y = RAJA_DIVIDE_CEILING_INT(kend - kbeg, threads_per_team_y);
      /* Previous bare implementation using a flattened launch.
      #pragma omp target teams ompx_bare num_teams(grid_size_x * grid_size_y) \
              thread_limit(threads_per_team_x * threads_per_team_y) \
              is_device_ptr(zadat, zbdat, zpdat, zqdat, zrdat, zmdat) device( did )
      {
        // Decode the flattened launch using the Base variant's tile shape.
        const Index_type block_x = ompx_block_id_x() % grid_size_x;
        const Index_type block_y = ompx_block_id_x() / grid_size_x;
        const Index_type thread_x = ompx_thread_id_x() % threads_per_team_x;
        const Index_type thread_y = ompx_thread_id_x() / threads_per_team_x;
        Index_type j = jbeg + block_x * threads_per_team_x + thread_x;
        Index_type k = kbeg + block_y * threads_per_team_y + thread_y;
        if (j < jend && k < kend) {
          HYDRO_2D_BODY1;
        }
      }
      */

      #pragma omp target teams ompx_bare num_teams(grid_size_x, grid_size_y, 1) \
              thread_limit(threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(zadat, zbdat, zpdat, zqdat, zrdat, zmdat) device( did ) nowait
      {
        Index_type j = jbeg + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type k = kbeg + ompx_block_id_y() * ompx_block_dim_y() + ompx_thread_id_y();
        if (j < jend && k < kend) {
          HYDRO_2D_BODY1;
        }
      }
      RP_CALI_SUBKERNEL_END("HYDRO_2D_1");


      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_2");

      const size_t grid_size2_x = RAJA_DIVIDE_CEILING_INT(jend - jbeg, threads_per_team_x);
      const size_t grid_size2_y = RAJA_DIVIDE_CEILING_INT(kend - kbeg, threads_per_team_y);
      /* Previous bare implementation using a flattened launch.
      #pragma omp target teams ompx_bare num_teams(grid_size2_x * grid_size2_y) \
              thread_limit(threads_per_team_x * threads_per_team_y) \
              is_device_ptr(zudat, zvdat, zadat, zbdat, zzdat, zrdat) device( did )
      {
        // Decode the flattened launch using the Base variant's tile shape.
        const Index_type block_x = ompx_block_id_x() % grid_size2_x;
        const Index_type block_y = ompx_block_id_x() / grid_size2_x;
        const Index_type thread_x = ompx_thread_id_x() % threads_per_team_x;
        const Index_type thread_y = ompx_thread_id_x() / threads_per_team_x;
        Index_type j = jbeg + block_x * threads_per_team_x + thread_x;
        Index_type k = kbeg + block_y * threads_per_team_y + thread_y;
        if (j < jend && k < kend) {
          HYDRO_2D_BODY2;
        }
      }
      */

      #pragma omp target teams ompx_bare num_teams(grid_size2_x, grid_size2_y, 1) \
              thread_limit(threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(zudat, zvdat, zadat, zbdat, zzdat, zrdat) device( did ) nowait
      {
        Index_type j = jbeg + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type k = kbeg + ompx_block_id_y() * ompx_block_dim_y() + ompx_thread_id_y();
        if (j < jend && k < kend) {
          HYDRO_2D_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("HYDRO_2D_2");


      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_3");

      const size_t grid_size3_x = RAJA_DIVIDE_CEILING_INT(jend - jbeg, threads_per_team_x);
      const size_t grid_size3_y = RAJA_DIVIDE_CEILING_INT(kend - kbeg, threads_per_team_y);
      /* Previous bare implementation using a flattened launch.
      #pragma omp target teams ompx_bare num_teams(grid_size3_x * grid_size3_y) \
              thread_limit(threads_per_team_x * threads_per_team_y) \
              is_device_ptr(zroutdat, zzoutdat, zrdat, zudat, zzdat, zvdat) device( did )
      {
        // Decode the flattened launch using the Base variant's tile shape.
        const Index_type block_x = ompx_block_id_x() % grid_size3_x;
        const Index_type block_y = ompx_block_id_x() / grid_size3_x;
        const Index_type thread_x = ompx_thread_id_x() % threads_per_team_x;
        const Index_type thread_y = ompx_thread_id_x() / threads_per_team_x;
        Index_type j = jbeg + block_x * threads_per_team_x + thread_x;
        Index_type k = kbeg + block_y * threads_per_team_y + thread_y;
        if (j < jend && k < kend) {
          HYDRO_2D_BODY3;
        }
      }
      */

      #pragma omp target teams ompx_bare num_teams(grid_size3_x, grid_size3_y, 1) \
              thread_limit(threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(zroutdat, zzoutdat, zrdat, zudat, zzdat, zvdat) device( did ) nowait
      {
        Index_type j = jbeg + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type k = kbeg + ompx_block_id_y() * ompx_block_dim_y() + ompx_thread_id_y();
        if (j < jend && k < kend) {
          HYDRO_2D_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("HYDRO_2D_3");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size =
        RAJA_DIVIDE_CEILING_INT(static_cast<size_t>(kend - kbeg) * (jend - jbeg), threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      #pragma omp target is_device_ptr(zadat, zbdat, zpdat, \
                                       zqdat, zrdat, zmdat) device( did ) nowait
      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_1");
      #pragma omp teams distribute parallel for num_teams(grid_size) \
              thread_limit(threads_per_team) schedule(static, 1) collapse(2)
      for (Index_type k = kbeg; k < kend; ++k ) {
        for (Index_type j = jbeg; j < jend; ++j ) {
          HYDRO_2D_BODY1;
        }
      }
      RP_CALI_SUBKERNEL_END("HYDRO_2D_1");

      #pragma omp target is_device_ptr(zudat, zvdat, zadat, \
                                       zbdat, zzdat, zrdat) device( did ) nowait
      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_2");
      #pragma omp teams distribute parallel for num_teams(grid_size) \
              thread_limit(threads_per_team) schedule(static, 1) collapse(2)
      for (Index_type k = kbeg; k < kend; ++k ) {
        for (Index_type j = jbeg; j < jend; ++j ) {
          HYDRO_2D_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("HYDRO_2D_2");

      #pragma omp target is_device_ptr(zroutdat, zzoutdat, \
                                       zrdat, zudat, zzdat, zvdat) device( did ) nowait
      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_3");
      #pragma omp teams distribute parallel for num_teams(grid_size) \
              thread_limit(threads_per_team) schedule(static, 1) collapse(2)
      for (Index_type k = kbeg; k < kend; ++k ) {
        for (Index_type j = jbeg; j < jend; ++j ) {
          HYDRO_2D_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("HYDRO_2D_3");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    HYDRO_2D_VIEWS_RAJA;

    using EXECPOL =
      RAJA::KernelPolicy<
        RAJA::statement::Collapse<RAJA::omp_target_parallel_collapse_exec,
                                  RAJA::ArgList<0, 1>,
          RAJA::statement::Lambda<0>
        >
      >;

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_1");
      RAJA::kernel_resource<EXECPOL>(
        RAJA::make_tuple( RAJA::RangeSegment(kbeg, kend),
                          RAJA::RangeSegment(jbeg, jend)),
        res,
        [=] (Index_type k, Index_type j) {
        HYDRO_2D_BODY1_RAJA;
      });
      RP_CALI_SUBKERNEL_END("HYDRO_2D_1");

      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_2");
      RAJA::kernel_resource<EXECPOL>(
        RAJA::make_tuple( RAJA::RangeSegment(kbeg, kend),
                          RAJA::RangeSegment(jbeg, jend)),
        res,
        [=] (Index_type k, Index_type j) {
        HYDRO_2D_BODY2_RAJA;
      });
      RP_CALI_SUBKERNEL_END("HYDRO_2D_2");

      RP_CALI_SUBKERNEL_BEGIN("HYDRO_2D_3");
      RAJA::kernel_resource<EXECPOL>(
        RAJA::make_tuple( RAJA::RangeSegment(kbeg, kend),
                          RAJA::RangeSegment(jbeg, jend)),
        res,
        [=] (Index_type k, Index_type j) {
        HYDRO_2D_BODY3_RAJA;
      });
      RP_CALI_SUBKERNEL_END("HYDRO_2D_3");

    }
    stopTimer();

  } else {
     getCout() << "\n  HYDRO_2D : Unknown OMP Target variant id = " << vid << std::endl;
  }
}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(HYDRO_2D, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace lcals
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
