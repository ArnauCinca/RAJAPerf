//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#ifndef RAJAPerf_OpenMPTargetStream_HPP
#define RAJAPerf_OpenMPTargetStream_HPP

#if defined(RAJA_ENABLE_TARGET_OPENMP)
#include <omp.h>
#include "ompx_stream.h"
#include <cstdio>
#include <cstdlib>

namespace rajaperf
{

// Keep this object, its target launches, and all API calls on the same thread.
// Construct before startTimer(), sync before host reads and stopTimer(), and
// release after timing. taskwait does not complete work on an explicit stream.
class OpenMPTargetStream
{
public:
  explicit OpenMPTargetStream(int device)
  {
    check(ompx_stream_create(device, &m_stream), "ompx_stream_create");
    check(ompx_set_target_stream(device, m_stream), "ompx_set_target_stream");
  }

  ~OpenMPTargetStream()
  {
    check(ompx_stream_release(m_stream), "ompx_stream_release");
  }

  OpenMPTargetStream(const OpenMPTargetStream&) = delete;
  OpenMPTargetStream& operator=(const OpenMPTargetStream&) = delete;

  void sync() const
  {
    // Also finish OpenMP mapping cleanup, unlike cudaStreamSynchronize().
    check(ompx_stream_sync(m_stream), "ompx_stream_sync");
  }

private:
  // Evaluate and check API calls even when Release builds define NDEBUG.
  static void check(int status, const char* operation)
  {
    if (status != 0) {
      std::fprintf(stderr, "RAJAPerf: %s failed (%d)\n", operation, status);
      std::abort();
    }
  }

  ompx_stream_t m_stream{};
};

} // namespace rajaperf

#endif // RAJA_ENABLE_TARGET_OPENMP

#endif
