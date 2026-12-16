//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "MATVEC_3D_STENCIL.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include "AppsData.hpp"

#include <iostream>

namespace rajaperf
{
namespace apps
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;


void MATVEC_3D_STENCIL::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = m_domain->n_real_zones;

  MATVEC_3D_STENCIL_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("MATVEC_3D_STENCIL_1");
      //#pragma omp target is_device_ptr(b, \
      //                                 dbl, dbc, dbr, dcl, dcc, dcr, dfl, dfc, dfr, \
      //                                 xdbl, xdbc, xdbr, xdcl, xdcc, xdcr, xdfl, xdfc, xdfr, \
      //                                 cbl, cbc, cbr, ccl, ccc, ccr, cfl, cfc, cfr, \
      //                                 xcbl, xcbc, xcbr, xccl, xccc, xccr, xcfl, xcfc, xcfr, \
      //                                 ubl, ubc, ubr, ucl, ucc, ucr, ufl, ufc, ufr, \
      //                                 xubl, xubc, xubr, xucl, xucc, xucr, xufl, xufc, xufr, \
      //                                 real_zones) device( did )
      //#pragma omp teams distribute parallel for thread_limit(threads_per_team) schedule(static, 1)
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
              thread_limit(dims(3): threads_per_team, 1, 1) \
              is_device_ptr(b, dbl, dbc, dbr, dcl, dcc, dcr, dfl, dfc, dfr, xdbl, xdbc, xdbr, xdcl, xdcc, xdcr, xdfl, xdfc, xdfr, cbl, cbc, cbr, ccl, ccc, ccr, cfl, cfc, cfr, xcbl, xcbc, xcbr, xccl, xccc, xccr, xcfl, xcfc, xcfr, ubl, ubc, ubr, ucl, ucc, ucr, ufl, ufc, ufr, xubl, xubc, xubr, xucl, xucc, xucr, xufl, xufc, xufr, real_zones) device( did ) nowait
      #pragma omp parallel
      {
        Index_type ii = ibegin + omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
        if (ii < iend) {
          MATVEC_3D_STENCIL_BODY_INDEX;
          MATVEC_3D_STENCIL_BODY;
        }
      }
      RP_CALI_SUBKERNEL_END("MATVEC_3D_STENCIL_1");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("MATVEC_3D_STENCIL_1");
      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);
      #pragma omp target teams ompx_bare num_teams(grid_size) \
              thread_limit(threads_per_team) \
              is_device_ptr(b, dbl, dbc, dbr, dcl, dcc, dcr, dfl, dfc, dfr, xdbl, xdbc, xdbr, xdcl, xdcc, xdcr, xdfl, xdfc, xdfr, cbl, cbc, cbr, ccl, ccc, ccr, cfl, cfc, cfr, xcbl, xcbc, xcbr, xccl, xccc, xccr, xcfl, xcfc, xcfr, ubl, ubc, ubr, ucl, ucc, ucr, ufl, ufc, ufr, xubl, xubc, xubr, xucl, xucc, xucr, xufl, xufc, xufr, real_zones) device( did ) nowait
      {
        Index_type ii = ibegin + ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
        if (ii < iend) {
          MATVEC_3D_STENCIL_BODY_INDEX;
          MATVEC_3D_STENCIL_BODY;
        }
      }
      RP_CALI_SUBKERNEL_END("MATVEC_3D_STENCIL_1");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend - ibegin, threads_per_team);

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("MATVEC_3D_STENCIL_1");
      #pragma omp target is_device_ptr(b, \
                                       dbl, dbc, dbr, dcl, dcc, dcr, dfl, dfc, dfr, \
                                       xdbl, xdbc, xdbr, xdcl, xdcc, xdcr, xdfl, xdfc, xdfr, \
                                       cbl, cbc, cbr, ccl, ccc, ccr, cfl, cfc, cfr, \
                                       xcbl, xcbc, xcbr, xccl, xccc, xccr, xcfl, xcfc, xcfr, \
                                       ubl, ubc, ubr, ucl, ucc, ucr, ufl, ufc, ufr, \
                                       xubl, xubc, xubr, xucl, xucc, xucr, xufl, xufc, xufr, \
                                       real_zones) device( did ) nowait
      #pragma omp teams distribute parallel for num_teams(grid_size) thread_limit(threads_per_team) schedule(static, 1)
      for (Index_type ii = ibegin ; ii < iend ; ++ii ) {
        MATVEC_3D_STENCIL_BODY_INDEX;
        MATVEC_3D_STENCIL_BODY;
      }
      RP_CALI_SUBKERNEL_END("MATVEC_3D_STENCIL_1");

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()};

    RAJA::TypedListSegment<Index_type> zones(real_zones, iend,
                                             res, RAJA::Unowned);

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RP_CALI_SUBKERNEL_BEGIN("MATVEC_3D_STENCIL_1");
      RAJA::forall<RAJA::omp_target_parallel_for_exec<threads_per_team>>( res,
        zones, [=](Index_type i) {
        MATVEC_3D_STENCIL_BODY;
      });
      RP_CALI_SUBKERNEL_END("MATVEC_3D_STENCIL_1");

    }
    stopTimer();

  } else {
    getCout() << "\n  MATVEC_3D_STENCIL : Unknown OMP Target variant id = " << vid << std::endl;
  }
}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(MATVEC_3D_STENCIL, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace apps
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
