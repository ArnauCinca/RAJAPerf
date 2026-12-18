//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "gtest/gtest.h"

#if defined(RUN_KOKKOS)
#include <Kokkos_Core.hpp>
#endif

#include "common/Executor.hpp"
#include "common/KernelBase.hpp"

#include <vector>
#include <string>
#include <utility>
#include <iostream>
#include <cmath>

#if defined(RAJA_PERFSUITE_ENABLE_MPI)
#include <mpi.h>
#endif

int main( int argc, char** argv )
{
  testing::InitGoogleTest(&argc, argv);

#if defined(RAJA_PERFSUITE_ENABLE_MPI)
  MPI_Init(&argc, &argv);
#endif
#if defined(RUN_KOKKOS)
  Kokkos::initialize(argc, argv);
#endif

  int res = RUN_ALL_TESTS();

#if defined(RUN_KOKKOS)
  Kokkos::finalize();
#endif
#if defined(RAJA_PERFSUITE_ENABLE_MPI)
  MPI_Finalize();
#endif

  return res;
}

TEST(ShortSuiteTest, Basic)
{

// Assemble command line args for basic test

  std::vector< std::string > sargv{};
  sargv.emplace_back(std::string("dummy "));  // for executable name
  sargv.emplace_back(std::string("--checkrun"));
#if defined(RUN_RAJAPERF_SHORT_TEST)
  sargv.emplace_back(std::string("1"));
#else
  sargv.emplace_back(std::string("3"));
#endif
  sargv.emplace_back(std::string("--show-progress"));
  sargv.emplace_back(std::string("--warmup-disable"));

#if defined(RAJA_ENABLE_HIP) && \
     (HIP_VERSION_MAJOR < 5 || \
     (HIP_VERSION_MAJOR == 5 && HIP_VERSION_MINOR < 1))
  sargv.emplace_back(std::string("--exclude-kernels"));
  sargv.emplace_back(std::string("HALO_PACKING_FUSED"));
#endif

#if !defined(_WIN32)

#if defined(RAJA_ENABLE_TARGET_OPENMP)
  sargv.emplace_back(std::string("--exclude-kernels"));
  sargv.emplace_back(std::string("Comm"));
  sargv.emplace_back(std::string("EDGE3D"));
  sargv.emplace_back(std::string("MATVEC_3D_STENCIL"));
#else

#if ( (defined(RAJA_COMPILER_CLANG) && __clang_major__ == 11) || \
      defined(RUN_RAJAPERF_SHORT_TEST) )
  sargv.emplace_back(std::string("--exclude-kernels"));
#if (defined(RAJA_COMPILER_CLANG) && __clang_major__ == 11)  
  sargv.emplace_back(std::string("FIRST_MIN"));
#endif
#if defined(RUN_RAJAPERF_SHORT_TEST)
  sargv.emplace_back(std::string("Polybench"));
#endif
#endif

#endif // else

#endif // !defined(_WIN32)


  char *unit_test = getenv("RAJA_PERFSUITE_UNIT_TEST");
  if (unit_test != NULL) {
    sargv.emplace_back(std::string("-k"));
    sargv.emplace_back(std::string(unit_test));
  }

  char** argv = new char* [sargv.size()];
  for (size_t is = 0; is < sargv.size(); ++is) {
    argv[is] = const_cast<char*>(sargv[is].c_str());
  }

  // STEP 1: Create suite executor object with input args defined above
  rajaperf::Executor executor(sargv.size(), argv);

  // STEP 2: Assemble kernels and variants to run
  executor.setupSuite();

  // STEP 3: Report suite run summary
  executor.reportRunSummary(std::cout);

  // check that our arguments were valid
  ASSERT_EQ(executor.getInputState(), rajaperf::RunParams::CheckRun);

  // STEP 4: Execute suite
  executor.runSuite();

  std::cout << std::endl;

  // STEP 5: Access suite run data and run through checks
  std::vector<rajaperf::KernelBase*> kernels = executor.getKernels();
  std::vector<rajaperf::VariantID> variant_ids = executor.getVariantIDs();


  for (size_t ik = 0; ik < kernels.size(); ++ik) {

    rajaperf::KernelBase* kernel = kernels[ik];

    rajaperf::Checksum_type cksum_tol = kernel->getChecksumTolerance();

    //
    // Check execution time is greater than zero and checksum diff is 
    // within tolerance for each variant run.
    // 
    for (size_t iv = 0; iv < variant_ids.size(); ++iv) {

      rajaperf::VariantID vid = variant_ids[iv];

      size_t num_tunings = kernel->getNumVariantTunings(variant_ids[iv]);
      for (size_t tune_idx = 0; tune_idx < num_tunings; ++tune_idx) {
        if ( kernel->wasVariantTuningRun(vid, tune_idx) ) {

          double rtime = kernel->getTotTime(vid, tune_idx);

          rajaperf::Checksum_type cksum_rel_diff =
              kernel->getChecksumMaxRelativeAbsoluteDifference(vid, tune_idx);

          bool test_passed = (rtime > 0.0) && (cksum_rel_diff <= cksum_tol);
          if (!test_passed) {
            // Print kernel information for failing tests
            std::cout << "Check kernel, variant, tuning : "
                      << kernel->getName() << " , "
                      << rajaperf::getVariantName(vid) << " , "
                      << kernel->getVariantTuningName(vid, tune_idx)
                      << std::endl;
          }
          EXPECT_GT(rtime, 0.0);
          EXPECT_LE(cksum_rel_diff, cksum_tol);
          
        }
      } 

    }  // loop over variants

  } // loop over kernels

  // clean up 
  delete [] argv; 
}

#if defined(RAJA_ENABLE_TARGET_OPENMP)
TEST(ShortSuiteTest, OpenMPTargetBare)
{
  for (auto kid : {rajaperf::Basic_DAXPY, rajaperf::Basic_NESTED_INIT,
                   rajaperf::Stream_DOT, rajaperf::Basic_PI_REDUCE,
                   rajaperf::Basic_REDUCE3_INT, rajaperf::Basic_REDUCE_STRUCT,
                   rajaperf::Basic_TRAP_INT, rajaperf::Algorithm_REDUCE_SUM,
                   rajaperf::Lcals_FIRST_MIN, rajaperf::Polybench_GEMM,
                   rajaperf::Apps_LTIMES}) {
    if (!rajaperf::isKernelEnabled(kid)) GTEST_SKIP() << "Required kernel not compiled";
  }
  // Exercise partial blocks, reductions, and flattened 2D/3D tile boundaries.
  for (int size : {255, 256, 257, 1000}) {
    std::vector<std::string> sargv{
      "test-bare", "--checkrun", "2", "--warmup-disable",
      "--size", std::to_string(size),
      "--variants", "Base_Seq", "Base_OpenMPTarget", "Base_OpenMPTarget_Bare",
      "--kernels", "Basic_DAXPY", "Basic_NESTED_INIT", "Stream_DOT",
      "Basic_PI_REDUCE", "Basic_REDUCE3_INT", "Basic_REDUCE_STRUCT",
      "Basic_TRAP_INT", "Algorithm_REDUCE_SUM", "Lcals_FIRST_MIN",
      "Polybench_GEMM", "Apps_LTIMES"
    };
    std::vector<char*> argv;
    for (auto& arg : sargv) {
      argv.push_back(arg.data());
    }

    rajaperf::Executor executor(argv.size(), argv.data());
    executor.setupSuite();
    ASSERT_EQ(executor.getInputState(), rajaperf::RunParams::CheckRun);
    ASSERT_EQ(executor.getKernels().size(), 11u);
    executor.runSuite();

    for (auto* kernel : executor.getKernels()) {
      SCOPED_TRACE(kernel->getName() + " size=" + std::to_string(size));
      ASSERT_TRUE(kernel->wasVariantTuningRun(rajaperf::Base_Seq, 0));
      for (auto vid : {rajaperf::Base_OpenMPTarget, rajaperf::Base_OpenMPTarget_Bare}) {
        SCOPED_TRACE(rajaperf::getVariantName(vid));
        ASSERT_GT(kernel->getNumVariantTunings(vid), 0u);
        for (size_t tuning = 0; tuning < kernel->getNumVariantTunings(vid); ++tuning) {
          ASSERT_TRUE(kernel->wasVariantTuningRun(vid, tuning));
          EXPECT_LE(kernel->getChecksumMaxRelativeAbsoluteDifference(vid, tuning),
                    kernel->getChecksumTolerance());
        }
      }
    }
  }
}

TEST(ShortSuiteTest, Reduce3IntOpenMPTargetBare)
{
  if (!rajaperf::isKernelEnabled(rajaperf::Basic_REDUCE3_INT)) {
    GTEST_SKIP() << "Required kernel not compiled";
  }
  // Cover inactive lanes and the final block reducing more than 256 partials.
  for (int size : {1, 257, 65536, 65537, 1000000}) {
    SCOPED_TRACE("size=" + std::to_string(size));
    std::vector<std::string> sargv{
      "test-reduce3-bare", "--checkrun", "2", "--npasses", "1",
      "--warmup-disable", "--size", std::to_string(size),
      "--variants", "Base_Seq", "Base_OpenMPTarget_Bare",
      "--kernels", "Basic_REDUCE3_INT"
    };
    std::vector<char*> argv;
    for (auto& arg : sargv) {
      argv.push_back(arg.data());
    }

    rajaperf::Executor executor(argv.size(), argv.data());
    executor.setupSuite();
    ASSERT_EQ(executor.getInputState(), rajaperf::RunParams::CheckRun);
    ASSERT_EQ(executor.getKernels().size(), 1u);
    executor.runSuite();

    auto* kernel = executor.getKernels().front();
    ASSERT_TRUE(kernel->wasVariantTuningRun(rajaperf::Base_Seq, 0));
    ASSERT_TRUE(kernel->wasVariantTuningRun(rajaperf::Base_OpenMPTarget_Bare, 0));
    EXPECT_LE(kernel->getChecksumMaxRelativeAbsoluteDifference(
                  rajaperf::Base_OpenMPTarget_Bare, 0),
              kernel->getChecksumTolerance());
  }
}

TEST(ShortSuiteTest, LcalsOpenMPTargetCudaStyle)
{
  for (auto kid : {rajaperf::Lcals_DIFF_PREDICT, rajaperf::Lcals_EOS,
                   rajaperf::Lcals_FIRST_DIFF, rajaperf::Lcals_FIRST_MIN,
                   rajaperf::Lcals_FIRST_SUM, rajaperf::Lcals_GEN_LIN_RECUR,
                   rajaperf::Lcals_HYDRO_1D, rajaperf::Lcals_HYDRO_2D,
                   rajaperf::Lcals_INT_PREDICT, rajaperf::Lcals_PLANCKIAN,
                   rajaperf::Lcals_TRIDIAG_ELIM}) {
    if (!rajaperf::isKernelEnabled(kid)) GTEST_SKIP() << "Required kernel not compiled";
  }

  auto check = [](int size, const std::vector<std::string>& kernels) {
    SCOPED_TRACE("size=" + std::to_string(size));
    std::vector<std::string> sargv{
      "test-lcals-target", "--checkrun", "3", "--npasses", "1",
      "--warmup-disable", "--size", std::to_string(size),
      "--variants", "Base_Seq", "Base_OpenMPTarget", "Base_OpenMPTarget_Bare",
      "--kernels"
    };
    sargv.insert(sargv.end(), kernels.begin(), kernels.end());
    std::vector<char*> argv;
    for (auto& arg : sargv) {
      argv.push_back(arg.data());
    }

    rajaperf::Executor executor(argv.size(), argv.data());
    executor.setupSuite();
    ASSERT_EQ(executor.getInputState(), rajaperf::RunParams::CheckRun);
    ASSERT_EQ(executor.getKernels().size(), kernels.size());
    executor.runSuite();

    for (auto* kernel : executor.getKernels()) {
      SCOPED_TRACE(kernel->getName());
      ASSERT_TRUE(kernel->wasVariantTuningRun(rajaperf::Base_Seq, 0));
      for (auto vid : {rajaperf::Base_OpenMPTarget, rajaperf::Base_OpenMPTarget_Bare}) {
        SCOPED_TRACE(rajaperf::getVariantName(vid));
        ASSERT_GT(kernel->getNumVariantTunings(vid), 0u);
        for (size_t tuning = 0; tuning < kernel->getNumVariantTunings(vid); ++tuning) {
          ASSERT_TRUE(kernel->wasVariantTuningRun(vid, tuning));
          EXPECT_LE(kernel->getChecksumMaxRelativeAbsoluteDifference(vid, tuning),
                    kernel->getChecksumTolerance());
        }
      }
    }
  };

  for (int size : {9, 255, 256, 257, 511, 512, 513}) {
    check(size, {"Lcals_DIFF_PREDICT", "Lcals_EOS", "Lcals_FIRST_DIFF",
                 "Lcals_FIRST_MIN", "Lcals_FIRST_SUM", "Lcals_GEN_LIN_RECUR",
                 "Lcals_HYDRO_1D", "Lcals_HYDRO_2D", "Lcals_INT_PREDICT",
                 "Lcals_PLANCKIAN", "Lcals_TRIDIAG_ELIM"});
  }
  // Inactive lanes, a minimum at index zero, and more than 256 block results.
  for (int size : {1, 2, 3, 65535, 65536, 65537}) {
    check(size, {"Lcals_FIRST_MIN", "Lcals_FIRST_SUM",
                 "Lcals_GEN_LIN_RECUR", "Lcals_TRIDIAG_ELIM"});
  }
  // HYDRO_2D dimensions include two boundary cells around each interior.
  for (int interior : {7, 8, 9, 31, 32, 33}) {
    check((interior + 2) * (interior + 2), {"Lcals_HYDRO_2D"});
  }
}

TEST(ShortSuiteTest, PolybenchOpenMPTargetCudaStyle)
{
  for (auto kid : {rajaperf::Polybench_2MM, rajaperf::Polybench_3MM,
                   rajaperf::Polybench_ADI, rajaperf::Polybench_ATAX,
                   rajaperf::Polybench_FDTD_2D, rajaperf::Polybench_FLOYD_WARSHALL,
                   rajaperf::Polybench_GEMM, rajaperf::Polybench_GEMVER,
                   rajaperf::Polybench_GESUMMV, rajaperf::Polybench_HEAT_3D,
                   rajaperf::Polybench_JACOBI_1D, rajaperf::Polybench_JACOBI_2D,
                   rajaperf::Polybench_MVT}) {
    if (!rajaperf::isKernelEnabled(kid)) GTEST_SKIP() << "Required kernel not compiled";
  }

  auto check = [](int size, const std::vector<std::string>& kernels) {
    SCOPED_TRACE("size=" + std::to_string(size));
    std::vector<std::string> sargv{
      "test-polybench-target", "--checkrun", "3", "--npasses", "1",
      "--warmup-disable", "--size", std::to_string(size),
      "--variants", "Base_Seq", "Base_OpenMPTarget", "Base_OpenMPTarget_Bare",
      "--kernels"
    };
    sargv.insert(sargv.end(), kernels.begin(), kernels.end());
    std::vector<char*> argv;
    for (auto& arg : sargv) {
      argv.push_back(arg.data());
    }

    rajaperf::Executor executor(argv.size(), argv.data());
    executor.setupSuite();
    ASSERT_EQ(executor.getInputState(), rajaperf::RunParams::CheckRun);
    ASSERT_EQ(executor.getKernels().size(), kernels.size());
    executor.runSuite();

    for (auto* kernel : executor.getKernels()) {
      SCOPED_TRACE(kernel->getName());
      ASSERT_TRUE(kernel->wasVariantTuningRun(rajaperf::Base_Seq, 0));
      for (auto vid : {rajaperf::Base_OpenMPTarget, rajaperf::Base_OpenMPTarget_Bare}) {
        SCOPED_TRACE(rajaperf::getVariantName(vid));
        ASSERT_GT(kernel->getNumVariantTunings(vid), 0u);
        for (size_t tuning = 0; tuning < kernel->getNumVariantTunings(vid); ++tuning) {
          ASSERT_TRUE(kernel->wasVariantTuningRun(vid, tuning));
          EXPECT_LE(kernel->getChecksumMaxRelativeAbsoluteDifference(vid, tuning),
                    kernel->getChecksumTolerance());
        }
      }
    }
  };

  // Matrix dimensions on either side of the 32-by-8 CUDA tile boundaries.
  for (int size : {1, 49, 64, 81, 961, 1024, 1089}) {
    check(size, {"Polybench_2MM", "Polybench_3MM", "Polybench_ADI", "Polybench_ATAX",
                 "Polybench_FDTD_2D", "Polybench_FLOYD_WARSHALL", "Polybench_GEMM",
                 "Polybench_GEMVER", "Polybench_GESUMMV", "Polybench_HEAT_3D",
                 "Polybench_JACOBI_1D", "Polybench_JACOBI_2D", "Polybench_MVT"});
  }
  for (int interior : {7, 8, 9, 31, 32, 33}) {
    check(interior * interior * interior, {"Polybench_HEAT_3D"});
  }
  // N includes two fixed boundary values in the CUDA JACOBI_1D launch.
  for (int interior : {253, 254, 255, 256, 257}) {
    check(interior, {"Polybench_JACOBI_1D"});
  }
}

TEST(ShortSuiteTest, AppsOpenMPTargetCudaStyle)
{
  for (auto kid : {rajaperf::Apps_DEL_DOT_VEC_2D, rajaperf::Apps_EDGE3D,
                   rajaperf::Apps_ENERGY, rajaperf::Apps_FIR, rajaperf::Apps_LTIMES,
                   rajaperf::Apps_LTIMES_NOVIEW, rajaperf::Apps_MATVEC_3D_STENCIL,
                   rajaperf::Apps_NODAL_ACCUMULATION_3D, rajaperf::Apps_PRESSURE,
                   rajaperf::Apps_VOL3D, rajaperf::Apps_ZONAL_ACCUMULATION_3D}) {
    if (!rajaperf::isKernelEnabled(kid)) GTEST_SKIP() << "Required kernel not compiled";
  }

  auto check = [](int size, int moments, int groups, int directions) {
    SCOPED_TRACE("size=" + std::to_string(size) + " moments=" + std::to_string(moments)
                 + " groups=" + std::to_string(groups));
    std::vector<std::string> sargv{
      "test-apps-target", "--checkrun", "3", "--npasses", "1",
      "--warmup-disable", "--size", std::to_string(size),
      "--ltimes_num_m", std::to_string(moments),
      "--ltimes_num_g", std::to_string(groups),
      "--ltimes_num_d", std::to_string(directions),
      "--variants", "Base_Seq", "Base_OpenMPTarget", "Base_OpenMPTarget_Bare",
      "--kernels", "Apps_DEL_DOT_VEC_2D", "Apps_EDGE3D", "Apps_ENERGY", "Apps_FIR",
      "Apps_LTIMES", "Apps_LTIMES_NOVIEW", "Apps_MATVEC_3D_STENCIL",
      "Apps_NODAL_ACCUMULATION_3D", "Apps_PRESSURE", "Apps_VOL3D",
      "Apps_ZONAL_ACCUMULATION_3D"
    };
    std::vector<char*> argv;
    for (auto& arg : sargv) {
      argv.push_back(arg.data());
    }

    rajaperf::Executor executor(argv.size(), argv.data());
    executor.setupSuite();
    ASSERT_EQ(executor.getInputState(), rajaperf::RunParams::CheckRun);
    ASSERT_EQ(executor.getKernels().size(), 11u);
    executor.runSuite();

    for (auto* kernel : executor.getKernels()) {
      SCOPED_TRACE(kernel->getName());
      ASSERT_TRUE(kernel->wasVariantTuningRun(rajaperf::Base_Seq, 0));
      for (auto vid : {rajaperf::Base_OpenMPTarget, rajaperf::Base_OpenMPTarget_Bare}) {
        SCOPED_TRACE(rajaperf::getVariantName(vid));
        ASSERT_GT(kernel->getNumVariantTunings(vid), 0u);
        for (size_t tuning = 0; tuning < kernel->getNumVariantTunings(vid); ++tuning) {
          ASSERT_TRUE(kernel->wasVariantTuningRun(vid, tuning));
          EXPECT_LE(kernel->getChecksumMaxRelativeAbsoluteDifference(vid, tuning),
                    kernel->getChecksumTolerance());
        }
      }
    }
  };

  // FIR's input halo and partial blocks, plus the existing Apps launch paths.
  for (int size : {1, 255, 256, 257, 1000}) {
    check(size, 25, 32, 6);
  }
  // LTIMES tiles span 32 moments, 4 groups, and 2 zones. Exercise all tails.
  for (int offset : {-1, 0, 1}) {
    const int moments = 32 + offset;
    const int groups = 4 + offset;
    const int zones = 2 + offset;
    check(7 * groups * zones, moments, groups, 7);
  }
}

TEST(ShortSuiteTest, StreamOpenMPTargetCudaStyle)
{
  for (auto kid : {rajaperf::Stream_ADD, rajaperf::Stream_COPY, rajaperf::Stream_DOT,
                   rajaperf::Stream_MUL, rajaperf::Stream_TRIAD}) {
    if (!rajaperf::isKernelEnabled(kid)) GTEST_SKIP() << "Required kernel not compiled";
  }

  // Exercise inactive lanes, full/partial blocks, and DOT accumulation over reps.
  for (int size : {1, 255, 256, 257, 65536, 65537, 1000000}) {
    SCOPED_TRACE("size=" + std::to_string(size));
    std::vector<std::string> sargv{
      "test-stream-target", "--checkrun", "3", "--npasses", "1",
      "--warmup-disable", "--size", std::to_string(size),
      "--variants", "Base_Seq", "Base_OpenMPTarget", "Base_OpenMPTarget_Bare",
      "--kernels", "Stream_ADD", "Stream_COPY", "Stream_DOT", "Stream_MUL", "Stream_TRIAD"
    };
    std::vector<char*> argv;
    for (auto& arg : sargv) {
      argv.push_back(arg.data());
    }

    rajaperf::Executor executor(argv.size(), argv.data());
    executor.setupSuite();
    ASSERT_EQ(executor.getInputState(), rajaperf::RunParams::CheckRun);
    ASSERT_EQ(executor.getKernels().size(), 5u);
    executor.runSuite();

    for (auto* kernel : executor.getKernels()) {
      SCOPED_TRACE(kernel->getName());
      ASSERT_TRUE(kernel->wasVariantTuningRun(rajaperf::Base_Seq, 0));
      for (auto vid : {rajaperf::Base_OpenMPTarget, rajaperf::Base_OpenMPTarget_Bare}) {
        SCOPED_TRACE(rajaperf::getVariantName(vid));
        ASSERT_GT(kernel->getNumVariantTunings(vid), 0u);
        for (size_t tuning = 0; tuning < kernel->getNumVariantTunings(vid); ++tuning) {
          ASSERT_TRUE(kernel->wasVariantTuningRun(vid, tuning));
          EXPECT_LE(kernel->getChecksumMaxRelativeAbsoluteDifference(vid, tuning),
                    kernel->getChecksumTolerance());
        }
      }
    }
  }
}

TEST(ShortSuiteTest, AlgorithmOpenMPTargetCudaStyle)
{
  for (auto kid : {rajaperf::Algorithm_REDUCE_SUM, rajaperf::Algorithm_HISTOGRAM,
                   rajaperf::Algorithm_SCAN}) {
    if (!rajaperf::isKernelEnabled(kid)) GTEST_SKIP() << "Required kernel not compiled";
  }

  auto check = [](int size, int bins, const std::string& assignment) {
    SCOPED_TRACE("size=" + std::to_string(size) + " bins=" + std::to_string(bins)
                 + " assignment=" + assignment);
    std::vector<std::string> sargv{
      "test-algorithm-target", "--checkrun", "2", "--npasses", "1",
      "--warmup-disable", "--size", std::to_string(size),
      "--multi_reduce_num_bins", std::to_string(bins),
      "--multi_reduce_bin_assignment_algorithm", assignment,
      "--variants", "Base_Seq", "Base_OpenMPTarget", "Base_OpenMPTarget_Bare",
      "--kernels", "Algorithm_REDUCE_SUM", "Algorithm_HISTOGRAM", "Algorithm_SCAN"
    };
    std::vector<char*> argv;
    for (auto& arg : sargv) {
      argv.push_back(arg.data());
    }

    rajaperf::Executor executor(argv.size(), argv.data());
    executor.setupSuite();
    ASSERT_EQ(executor.getInputState(), rajaperf::RunParams::CheckRun);
    ASSERT_EQ(executor.getKernels().size(), 3u);
    executor.runSuite();

    for (auto* kernel : executor.getKernels()) {
      SCOPED_TRACE(kernel->getName());
      ASSERT_TRUE(kernel->wasVariantTuningRun(rajaperf::Base_Seq, 0));
      for (auto vid : {rajaperf::Base_OpenMPTarget, rajaperf::Base_OpenMPTarget_Bare}) {
        SCOPED_TRACE(rajaperf::getVariantName(vid));
        ASSERT_GT(kernel->getNumVariantTunings(vid), 0u);
        for (size_t tuning = 0; tuning < kernel->getNumVariantTunings(vid); ++tuning) {
          ASSERT_TRUE(kernel->wasVariantTuningRun(vid, tuning));
          EXPECT_LE(kernel->getChecksumMaxRelativeAbsoluteDifference(vid, tuning),
                    kernel->getChecksumTolerance());
        }
      }
    }
  };

  // Inactive lanes, block boundaries, and scans with more than 256 block totals.
  for (int size : {1, 255, 256, 257, 65536, 65537, 1000000}) {
    check(size, 10, "Random");
  }
  // Cooperative bin initialization/merging and contention in a single shared histogram.
  // Previous capacity/fallback cases: {1, 257, 4096, 4097, 10000}.
  for (int bins : {1, 257, 4096}) {
    check(1000, bins, "Random");
    check(1000, bins, "Single");
  }
}
#endif

#if defined(RAJA_ENABLE_CUDA) || defined(RAJA_ENABLE_TARGET_OPENMP)
TEST(ShortSuiteTest, HistogramShared)
{
  if (!rajaperf::isKernelEnabled(rajaperf::Algorithm_HISTOGRAM)) {
    GTEST_SKIP() << "Required kernel not compiled";
  }
  std::vector<rajaperf::VariantID> variants{rajaperf::Base_Seq};
#if defined(RAJA_ENABLE_CUDA)
  variants.push_back(rajaperf::Base_CUDA);
  variants.push_back(rajaperf::RAJA_CUDA);
#endif
#if defined(RAJA_ENABLE_TARGET_OPENMP)
  variants.push_back(rajaperf::Base_OpenMPTarget);
  variants.push_back(rajaperf::Base_OpenMPTarget_Bare);
#endif

  // Partial blocks and a single shared histogram with more bins than lanes.
  for (auto shape : {std::pair<int, int>{1, 1}, {255, 10}, {256, 257}, {257, 1},
                     {1000, 4095}, {1000, 4096}, {65537, 4096}}) {
    for (const std::string assignment : {"Random", "Single", "RunsEvenSizes"}) {
      SCOPED_TRACE("size=" + std::to_string(shape.first) +
                   " bins=" + std::to_string(shape.second) +
                   " assignment=" + assignment);
      std::vector<std::string> sargv{
        "test-histogram-shared", "--checkrun", "3", "--npasses", "1",
        "--warmup-disable", "--size", std::to_string(shape.first),
        "--multi_reduce_num_bins", std::to_string(shape.second),
        "--multi_reduce_bin_assignment_algorithm", assignment,
        "--kernels", "Algorithm_HISTOGRAM", "--variants"
      };
      for (auto vid : variants) {
        sargv.push_back(rajaperf::getVariantName(vid));
      }
      std::vector<char*> argv;
      for (auto& arg : sargv) {
        argv.push_back(arg.data());
      }

      rajaperf::Executor executor(argv.size(), argv.data());
      executor.setupSuite();
      ASSERT_EQ(executor.getInputState(), rajaperf::RunParams::CheckRun);
      ASSERT_EQ(executor.getKernels().size(), 1u);
      executor.runSuite();

      auto* kernel = executor.getKernels().front();
      for (auto vid : variants) {
        SCOPED_TRACE(rajaperf::getVariantName(vid));
        ASSERT_GT(kernel->getNumVariantTunings(vid), 0u);
        for (size_t tuning = 0; tuning < kernel->getNumVariantTunings(vid); ++tuning) {
          SCOPED_TRACE(kernel->getVariantTuningName(vid, tuning));
          ASSERT_TRUE(kernel->wasVariantTuningRun(vid, tuning));
          EXPECT_EQ(kernel->getChecksumMaxRelativeAbsoluteDifference(vid, tuning), 0);
        }
      }
    }
  }
}
#endif
