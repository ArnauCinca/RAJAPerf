//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "HALO_PACKING.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_TARGET_OPENMP)

#include "common/OpenMPTargetDataUtils.hpp"
#include "common/OpenMPTargetStream.hpp"

#include <iostream>

namespace rajaperf
{
namespace comm
{

  //
  // Define threads per team for target execution
  //
  const size_t threads_per_team = 256;


void HALO_PACKING::runOpenMPTargetVariant(VariantID vid)
{
  const Index_type run_reps = getRunReps();

  HALO_PACKING_DATA_SETUP;

  if ( vid == Base_OpenMPTarget ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      for (Index_type l = 0; l < num_neighbors; ++l) {
        Real_ptr buffer = pack_buffers[l];
        Int_ptr list = pack_index_lists[l];
        Index_type len = pack_index_list_lengths[l];
        for (Index_type v = 0; v < num_vars; ++v) {
          Real_ptr var = vars[v];
          RP_CALI_SUBKERNEL_BEGIN("HALO_PACKING_pack_k");
          //#pragma omp target is_device_ptr(buffer, list, var) device( did )
          //#pragma omp teams distribute parallel for schedule(static, 1)
          const size_t grid_size = RAJA_DIVIDE_CEILING_INT(len, threads_per_team);
          #pragma omp target teams num_teams(dims(3): grid_size, 1, 1) \
                  thread_limit(dims(3): threads_per_team, 1, 1) \
                  is_device_ptr(buffer, list, var) device( did ) nowait
          #pragma omp parallel
          {
            Index_type i = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
            if (i < len) {
              HALO_PACK_BODY;
            }
          }
          RP_CALI_SUBKERNEL_END("HALO_PACKING_pack_k");
          buffer += len;
        }

        if (separate_buffers) {
          target_stream.sync();
          omp_target_memcpy(send_buffers[l], pack_buffers[l],
                            len*num_vars*sizeof(Real_type),
                            0, 0, did, hid);
        }
      }

      for (Index_type l = 0; l < num_neighbors; ++l) {
        Real_ptr buffer = unpack_buffers[l];
        Int_ptr list = unpack_index_lists[l];
        Index_type len = unpack_index_list_lengths[l];
        if (separate_buffers) {
          omp_target_memcpy(unpack_buffers[l], recv_buffers[l],
                            len*num_vars*sizeof(Real_type),
                            0, 0, hid, did);
        }

        for (Index_type v = 0; v < num_vars; ++v) {
          Real_ptr var = vars[v];
          RP_CALI_SUBKERNEL_BEGIN("HALO_PACKING_unpack_k");
          //#pragma omp target is_device_ptr(buffer, list, var) device( did )
          //#pragma omp teams distribute parallel for schedule(static, 1)
          const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(len, threads_per_team);
          #pragma omp target teams num_teams(dims(3): grid_size2, 1, 1) \
                  thread_limit(dims(3): threads_per_team, 1, 1) \
                  is_device_ptr(buffer, list, var) device( did ) nowait
          #pragma omp parallel
          {
            Index_type i = omp_get_team_num_dim(0) * omp_get_num_threads_dim(0) + omp_get_thread_num_dim(0);
            if (i < len) {
              HALO_UNPACK_BODY;
            }
          }
          RP_CALI_SUBKERNEL_END("HALO_PACKING_unpack_k");
          buffer += len;
        }
      }

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_Bare ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      for (Index_type l = 0; l < num_neighbors; ++l) {
        Real_ptr buffer = pack_buffers[l];
        Int_ptr list = pack_index_lists[l];
        Index_type len = pack_index_list_lengths[l];
        for (Index_type v = 0; v < num_vars; ++v) {
          Real_ptr var = vars[v];
          RP_CALI_SUBKERNEL_BEGIN("HALO_PACKING_pack_k");
          const size_t grid_size = RAJA_DIVIDE_CEILING_INT(len, threads_per_team);
          #pragma omp target teams ompx_bare num_teams(grid_size) \
                  thread_limit(threads_per_team) \
                  is_device_ptr(buffer, list, var) device( did ) nowait
          {
            Index_type i = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
            if (i < len) {
              HALO_PACK_BODY;
            }
          }
          RP_CALI_SUBKERNEL_END("HALO_PACKING_pack_k");
          buffer += len;
        }

        if (separate_buffers) {
          target_stream.sync();
          omp_target_memcpy(send_buffers[l], pack_buffers[l],
                            len*num_vars*sizeof(Real_type),
                            0, 0, did, hid);
        }
      }

      for (Index_type l = 0; l < num_neighbors; ++l) {
        Real_ptr buffer = unpack_buffers[l];
        Int_ptr list = unpack_index_lists[l];
        Index_type len = unpack_index_list_lengths[l];
        if (separate_buffers) {
          omp_target_memcpy(unpack_buffers[l], recv_buffers[l],
                            len*num_vars*sizeof(Real_type),
                            0, 0, hid, did);
        }

        for (Index_type v = 0; v < num_vars; ++v) {
          Real_ptr var = vars[v];
          RP_CALI_SUBKERNEL_BEGIN("HALO_PACKING_unpack_k");
          const size_t grid_size2 = RAJA_DIVIDE_CEILING_INT(len, threads_per_team);
          #pragma omp target teams ompx_bare num_teams(grid_size2) \
                  thread_limit(threads_per_team) \
                  is_device_ptr(buffer, list, var) device( did ) nowait
          {
            Index_type i = ompx_block_id_x() * ompx_block_dim_x() + ompx_thread_id_x();
            if (i < len) {
              HALO_UNPACK_BODY;
            }
          }
          RP_CALI_SUBKERNEL_END("HALO_PACKING_unpack_k");
          buffer += len;
        }
      }

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == Base_OpenMPTarget_ParallelFor ) {

    OpenMPTargetStream target_stream(did);
    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      for (Index_type l = 0; l < num_neighbors; ++l) {
        Real_ptr buffer = pack_buffers[l];
        Int_ptr list = pack_index_lists[l];
        Index_type len = pack_index_list_lengths[l];
        for (Index_type v = 0; v < num_vars; ++v) {
          Real_ptr var = vars[v];
          RP_CALI_SUBKERNEL_BEGIN("HALO_PACKING_pack_k");
          const size_t grid_size = RAJA_DIVIDE_CEILING_INT(len, threads_per_team);
          #pragma omp target is_device_ptr(buffer, list, var) device( did ) nowait
          #pragma omp teams distribute parallel for num_teams(grid_size) \
                  thread_limit(threads_per_team) schedule(static, 1)
          for (Index_type i = 0; i < len; i++) {
            HALO_PACK_BODY;
          }
          RP_CALI_SUBKERNEL_END("HALO_PACKING_pack_k");
          buffer += len;
        }

        if (separate_buffers) {
          target_stream.sync();
          omp_target_memcpy(send_buffers[l], pack_buffers[l],
                            len*num_vars*sizeof(Real_type),
                            0, 0, did, hid);
        }
      }

      for (Index_type l = 0; l < num_neighbors; ++l) {
        Real_ptr buffer = unpack_buffers[l];
        Int_ptr list = unpack_index_lists[l];
        Index_type len = unpack_index_list_lengths[l];
        if (separate_buffers) {
          omp_target_memcpy(unpack_buffers[l], recv_buffers[l],
                            len*num_vars*sizeof(Real_type),
                            0, 0, hid, did);
        }

        for (Index_type v = 0; v < num_vars; ++v) {
          Real_ptr var = vars[v];
          RP_CALI_SUBKERNEL_BEGIN("HALO_PACKING_unpack_k");
          const size_t grid_size = RAJA_DIVIDE_CEILING_INT(len, threads_per_team);
          #pragma omp target is_device_ptr(buffer, list, var) device( did ) nowait
          #pragma omp teams distribute parallel for num_teams(grid_size) \
                  thread_limit(threads_per_team) schedule(static, 1)
          for (Index_type i = 0; i < len; i++) {
            HALO_UNPACK_BODY;
          }
          RP_CALI_SUBKERNEL_END("HALO_PACKING_unpack_k");
          buffer += len;
        }
      }

    }
    target_stream.sync();
    stopTimer();

  } else if ( vid == RAJA_OpenMPTarget ) {

    auto res{getOmpTargetResource()}; 

    using EXEC_POL = RAJA::omp_target_parallel_for_exec<threads_per_team>;

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      for (Index_type l = 0; l < num_neighbors; ++l) {
        Real_ptr buffer = pack_buffers[l];
        Int_ptr list = pack_index_lists[l];
        Index_type len = pack_index_list_lengths[l];
        for (Index_type v = 0; v < num_vars; ++v) {
          Real_ptr var = vars[v];
          auto halo_packing_pack_base_lam = [=](Index_type i) {
                HALO_PACK_BODY;
              };
          RP_CALI_SUBKERNEL_BEGIN("HALO_PACKING_pack_k");
          RAJA::forall<EXEC_POL>( res,
              RAJA::TypedRangeSegment<Index_type>(0, len),
              halo_packing_pack_base_lam );
          RP_CALI_SUBKERNEL_END("HALO_PACKING_pack_k");
          buffer += len;
        }

        if (separate_buffers) {
          res.memcpy(send_buffers[l], pack_buffers[l], len*num_vars*sizeof(Real_type));
        }
      }

      for (Index_type l = 0; l < num_neighbors; ++l) {
        Real_ptr buffer = unpack_buffers[l];
        Int_ptr list = unpack_index_lists[l];
        Index_type len = unpack_index_list_lengths[l];
        if (separate_buffers) {
          res.memcpy(unpack_buffers[l], recv_buffers[l], len*num_vars*sizeof(Real_type));
        }

        for (Index_type v = 0; v < num_vars; ++v) {
          Real_ptr var = vars[v];
          auto halo_packing_unpack_base_lam = [=](Index_type i) {
                HALO_UNPACK_BODY;
              };
          RP_CALI_SUBKERNEL_BEGIN("HALO_PACKING_unpack_k");
          RAJA::forall<EXEC_POL>( res,
              RAJA::TypedRangeSegment<Index_type>(0, len),
              halo_packing_unpack_base_lam );
          RP_CALI_SUBKERNEL_END("HALO_PACKING_unpack_k");
          buffer += len;
        }
      }

    }
    stopTimer();

  } else {
     getCout() << "\n HALO_PACKING : Unknown OMP Target variant id = " << vid << std::endl;
  }
}

RAJAPERF_DEFAULT_TUNING_DEFINE_BOILERPLATE(HALO_PACKING, OpenMPTarget, Base_OpenMPTarget, Base_OpenMPTarget_Bare, Base_OpenMPTarget_ParallelFor, RAJA_OpenMPTarget)

} // end namespace comm
} // end namespace rajaperf

#endif  // RAJA_ENABLE_TARGET_OPENMP
