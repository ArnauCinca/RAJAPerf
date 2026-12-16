//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "POLYBENCH_FDTD_2D.hpp"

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

  // Match the CUDA block shape, with the innermost index along x.
  const size_t threads_per_team_x = 32;
  const size_t threads_per_team_y = threads_per_team / threads_per_team_x;

void POLYBENCH_FDTD_2D::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();

  POLYBENCH_FDTD_2D_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_1");
      //#pragma omp target is_device_ptr(ey,fict) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(ny, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(ey,fict) device( did ) nowait
      #pragma omp parallel
      {
        Index_type j = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (j < ny) {
          POLYBENCH_FDTD_2D_BODY1;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_2");
      //#pragma omp target is_device_ptr(ey,hz) device( did )
      //#pragma omp teams distribute parallel for schedule(static, 1) collapse(2)
      const size_t grid_size2_x = RAJA_DIVIDE_CEILING_INT(ny, threads_per_team_x);
      const size_t grid_size2_y = RAJA_DIVIDE_CEILING_INT(nx, threads_per_team_y);
      #pragma omp target teams num_teams(dims(3): grid_size2_x, grid_size2_y, 1) \
              thread_limit(dims(3): threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(ey,hz) device( did ) nowait
      #pragma omp parallel
      {
        Index_type j = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        Index_type i = omp_get_team_num_dim(1) * omp_get_num_threads_dim(1) + omp_get_thread_num_dim(1);
        if (j < ny && i >= 1 && i < nx) {
          POLYBENCH_FDTD_2D_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_2");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_3");
      //#pragma omp target is_device_ptr(ex,hz) device( did )
      //#pragma omp teams distribute parallel for schedule(static, 1) collapse(2)
      const size_t grid_size3_x = RAJA_DIVIDE_CEILING_INT(ny, threads_per_team_x);
      const size_t grid_size3_y = RAJA_DIVIDE_CEILING_INT(nx, threads_per_team_y);
      #pragma omp target teams num_teams(dims(3): grid_size3_x, grid_size3_y, 1) \
              thread_limit(dims(3): threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(ex,hz) device( did ) nowait
      #pragma omp parallel
      {
        Index_type j = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        Index_type i = omp_get_team_num_dim(1) * omp_get_num_threads_dim(1) + omp_get_thread_num_dim(1);
        if (j >= 1 && j < ny && i < nx) {
          POLYBENCH_FDTD_2D_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_3");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_4");
      //#pragma omp target is_device_ptr(ex,ey,hz) device( did )
      //#pragma omp teams distribute parallel for schedule(static, 1) collapse(2)
      const size_t grid_size4_x = RAJA_DIVIDE_CEILING_INT(ny, threads_per_team_x);
      const size_t grid_size4_y = RAJA_DIVIDE_CEILING_INT(nx, threads_per_team_y);
      #pragma omp target teams num_teams(dims(3): grid_size4_x, grid_size4_y, 1) \
              thread_limit(dims(3): threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(ex,ey,hz) device( did ) nowait
      #pragma omp parallel
      {
        Index_type j = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        Index_type i = omp_get_team_num_dim(1) * omp_get_num_threads_dim(1) + omp_get_thread_num_dim(1);
        if (j < ny - 1 && i < nx - 1) {
          POLYBENCH_FDTD_2D_BODY4;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_4");

      t = (t+1) % m_tsteps;
    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    // Bare launches use the exact thread_limit dimensions, as CUDA does.

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_1");
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(ny, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(ey,fict) device( did ) nowait
      {
        // Index_type j = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type j = ompx_block_id_x() * static_cast<Index_type>(threads_per_team) + ompx_thread_id_x();
        if (j < ny) {
          POLYBENCH_FDTD_2D_BODY1;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_2");
      const size_t grid_size2_x = RAJA_DIVIDE_CEILING_INT(ny, threads_per_team_x);
      const size_t grid_size2_y = RAJA_DIVIDE_CEILING_INT(nx, threads_per_team_y);
      /* Previous bare implementation using a flattened launch.
      #pragma omp target teams ompx_bare num_teams(grid_size2_x * grid_size2_y) \
              thread_limit(threads_per_team_x * threads_per_team_y) \
              is_device_ptr(ey,hz) device( did )
      {
        // Decode the flattened launch using the Base variant's tile shape.
        const Index_type block_x = ompx_block_id_x() % grid_size2_x;
        const Index_type block_y = ompx_block_id_x() / grid_size2_x;
        const Index_type thread_x = ompx_thread_id_x() % threads_per_team_x;
        const Index_type thread_y = ompx_thread_id_x() / threads_per_team_x;
        Index_type j = block_x * threads_per_team_x + thread_x;
        Index_type i = block_y * threads_per_team_y + thread_y;
        if (j < ny && i >= 1 && i < nx) {
          POLYBENCH_FDTD_2D_BODY2;
        }
      }
      */

      #pragma omp target teams ompx_bare num_teams(grid_size2_x, grid_size2_y, 1) \
              thread_limit(threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(ey,hz) device( did ) nowait
      {
        // Index_type j = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type j = ompx_block_id_x() * static_cast<Index_type>(threads_per_team_x) + ompx_thread_id_x();
        // Index_type i = ompx_block_id_y() * ompx_block_dim_y() + ompx_thread_id_y();
        Index_type i = ompx_block_id_y() * static_cast<Index_type>(threads_per_team_y) + ompx_thread_id_y();
        if (j < ny && i >= 1 && i < nx) {
          POLYBENCH_FDTD_2D_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_2");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_3");
      const size_t grid_size3_x = RAJA_DIVIDE_CEILING_INT(ny, threads_per_team_x);
      const size_t grid_size3_y = RAJA_DIVIDE_CEILING_INT(nx, threads_per_team_y);
      /* Previous bare implementation using a flattened launch.
      #pragma omp target teams ompx_bare num_teams(grid_size3_x * grid_size3_y) \
              thread_limit(threads_per_team_x * threads_per_team_y) \
              is_device_ptr(ex,hz) device( did )
      {
        // Decode the flattened launch using the Base variant's tile shape.
        const Index_type block_x = ompx_block_id_x() % grid_size3_x;
        const Index_type block_y = ompx_block_id_x() / grid_size3_x;
        const Index_type thread_x = ompx_thread_id_x() % threads_per_team_x;
        const Index_type thread_y = ompx_thread_id_x() / threads_per_team_x;
        Index_type j = block_x * threads_per_team_x + thread_x;
        Index_type i = block_y * threads_per_team_y + thread_y;
        if (j >= 1 && j < ny && i < nx) {
          POLYBENCH_FDTD_2D_BODY3;
        }
      }
      */

      #pragma omp target teams ompx_bare num_teams(grid_size3_x, grid_size3_y, 1) \
              thread_limit(threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(ex,hz) device( did ) nowait
      {
        // Index_type j = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type j = ompx_block_id_x() * static_cast<Index_type>(threads_per_team_x) + ompx_thread_id_x();
        // Index_type i = ompx_block_id_y() * ompx_block_dim_y() + ompx_thread_id_y();
        Index_type i = ompx_block_id_y() * static_cast<Index_type>(threads_per_team_y) + ompx_thread_id_y();
        if (j >= 1 && j < ny && i < nx) {
          POLYBENCH_FDTD_2D_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_3");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_4");
      const size_t grid_size4_x = RAJA_DIVIDE_CEILING_INT(ny, threads_per_team_x);
      const size_t grid_size4_y = RAJA_DIVIDE_CEILING_INT(nx, threads_per_team_y);
      /* Previous bare implementation using a flattened launch.
      #pragma omp target teams ompx_bare num_teams(grid_size4_x * grid_size4_y) \
              thread_limit(threads_per_team_x * threads_per_team_y) \
              is_device_ptr(ex,ey,hz) device( did )
      {
        // Decode the flattened launch using the Base variant's tile shape.
        const Index_type block_x = ompx_block_id_x() % grid_size4_x;
        const Index_type block_y = ompx_block_id_x() / grid_size4_x;
        const Index_type thread_x = ompx_thread_id_x() % threads_per_team_x;
        const Index_type thread_y = ompx_thread_id_x() / threads_per_team_x;
        Index_type j = block_x * threads_per_team_x + thread_x;
        Index_type i = block_y * threads_per_team_y + thread_y;
        if (j < ny - 1 && i < nx - 1) {
          POLYBENCH_FDTD_2D_BODY4;
        }
      }
      */

      #pragma omp target teams ompx_bare num_teams(grid_size4_x, grid_size4_y, 1) \
              thread_limit(threads_per_team_x, threads_per_team_y, 1) \
              is_device_ptr(ex,ey,hz) device( did ) nowait
      {
        // Index_type j = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        Index_type j = ompx_block_id_x() * static_cast<Index_type>(threads_per_team_x) + ompx_thread_id_x();
        // Index_type i = ompx_block_id_y() * ompx_block_dim_y() + ompx_thread_id_y();
        Index_type i = ompx_block_id_y() * static_cast<Index_type>(threads_per_team_y) + ompx_thread_id_y();
        if (j < ny - 1 && i < nx - 1) {
          POLYBENCH_FDTD_2D_BODY4;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_4");

      t = (t+1) % m_tsteps;
    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(ny, threads_per_team);
    const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(static_cast<size_t>(nx - 1) * ny, threads_per_team);
    const size_t grid_size3 = RAJA_DIVIDE_CEILING_INT(static_cast<size_t>(nx) * (ny - 1), threads_per_team);
    const size_t grid_size4 =
        RAJA_DIVIDE_CEILING_INT(static_cast<size_t>(nx - 1) * (ny - 1), threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_1");
      #pragma omp target is_device_ptr(ey,fict) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type j = 0; j < ny; j++) {
        POLYBENCH_FDTD_2D_BODY1;
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_2");
      #pragma omp target is_device_ptr(ey,hz) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size2) \
              thread_limit(threads_per_team) schedule(static, 1) collapse(2)
      for (Index_type i = 1; i < nx; i++) {
        for (Index_type j = 0; j < ny; j++) {
          POLYBENCH_FDTD_2D_BODY2;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_2");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_3");
      #pragma omp target is_device_ptr(ex,hz) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size3) \
              thread_limit(threads_per_team) schedule(static, 1) collapse(2)
      for (Index_type i = 0; i < nx; i++) {
        for (Index_type j = 1; j < ny; j++) {
          POLYBENCH_FDTD_2D_BODY3;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_3");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_4");
      #pragma omp target is_device_ptr(ex,ey,hz) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size4) \
              thread_limit(threads_per_team) schedule(static, 1) collapse(2)
      for (Index_type i = 0; i < nx - 1; i++) {
        for (Index_type j = 0; j < ny - 1; j++) {
          POLYBENCH_FDTD_2D_BODY4;
        }
      }
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_4");

      t = (t+1) % m_tsteps;
    }
    target_stream.sync();
    stopTimer();

  } else if (vid == RAJA_OpenMPTarget) {

    auto res{getOmpTargetResource()};

    POLYBENCH_FDTD_2D_VIEWS_RAJA;

    using EXEC_POL1 = RAJA::omp_target_parallel_for_exec<threads_per_team>;

    using EXEC_POL234 =
      RAJA::KernelPolicy<
        RAJA::statement::Collapse<RAJA::omp_target_parallel_collapse_exec,
                                  RAJA::ArgList<0, 1>,
          RAJA::statement::Lambda<0>
        >
      >;

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_1");
      RAJA::forall<EXEC_POL1>( res, RAJA::RangeSegment(0, ny),
       [=] (Index_type j) {
         POLYBENCH_FDTD_2D_BODY1_RAJA;
      });
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_1");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_2");
      RAJA::kernel_resource<EXEC_POL234>(
        RAJA::make_tuple(RAJA::RangeSegment{1, nx},
                         RAJA::RangeSegment{0, ny}),
        res,
        [=] (Index_type i, Index_type j) {
          POLYBENCH_FDTD_2D_BODY2_RAJA;
        }
      );
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_2");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_3");
      RAJA::kernel_resource<EXEC_POL234>(
        RAJA::make_tuple(RAJA::RangeSegment{0, nx},
                         RAJA::RangeSegment{1, ny}),
        res,
        [=] (Index_type i, Index_type j) {
          POLYBENCH_FDTD_2D_BODY3_RAJA;
        }
      );
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_3");

      RP_CALI_SUBKERNEL_BEGIN("POLYBENCH_FDTD_2D_4");
      RAJA::kernel_resource<EXEC_POL234>(
        RAJA::make_tuple(RAJA::RangeSegment{0, nx-1},
                         RAJA::RangeSegment{0, ny-1}),
        res,
        [=] (Index_type i, Index_type j) {
          POLYBENCH_FDTD_2D_BODY4_RAJA;
        }
      );
      RP_CALI_SUBKERNEL_END("POLYBENCH_FDTD_2D_4");

      t = (t+1) % m_tsteps;
    } // run_reps
    stopTimer();

  } else {
      getCout() << "\n  POLYBENCH_FDTD_2D : Unknown OMP Target variant id = " << vid << std::endl;
  }

}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(POLYBENCH_FDTD_2D, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace polybench
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
