###############################################################################
# Copyright (c) Lawrence Livermore National Security, LLC and other
# RAJA Project Developers. See top-level LICENSE and COPYRIGHT
# files for dates and other details. No copyright assignment is required
# to contribute to RAJA Performance Suite.
#
# SPDX-License-Identifier: (BSD-3-Clause)
###############################################################################

# Select benchmarks using the existing source lists and naming convention.
set(RAJA_PERFSUITE_KERNELS "ALL" CACHE STRING
    "Semicolon-separated benchmark names or groups to compile (default: ALL)")

function(rajaperf_filter_sources output)
  set(selected)
  foreach(source IN LISTS ARGN)
    get_filename_component(path "${source}" ABSOLUTE)
    get_filename_component(directory "${path}" DIRECTORY)
    get_filename_component(group "${directory}" NAME)
    string(REGEX REPLACE "-kokkos$" "" group "${group}")
    get_filename_component(kernel "${source}" NAME_WE)
    string(REGEX REPLACE "-.*$" "" kernel "${kernel}")

    # Keep common code and shared helpers, even when their group is not selected.
    if(NOT group MATCHES "^(basic|lcals|polybench|stream|apps|algorithm|comm)$"
       OR kernel MATCHES "^(AppsData|FEMSWEEPMeshGen|HALO_base)$")
      list(APPEND selected "${source}")
      continue()
    endif()

    string(SUBSTRING "${group}" 0 1 first)
    string(TOUPPER "${first}" first)
    string(SUBSTRING "${group}" 1 -1 rest)
    set(group "${first}${rest}")
    string(REGEX REPLACE "^POLYBENCH_" "" kernel "${kernel}")
    set(kernel "${group}_${kernel}")

    # These IDs only exist when MPI is enabled.
    if(NOT RAJA_PERFSUITE_ENABLE_MPI AND
       kernel MATCHES "^Comm_HALO_(SENDRECV|EXCHANGE|EXCHANGE_FUSED)$")
      continue()
    endif()

    # Unknown selection names simply match no sources.
    if("ALL" IN_LIST RAJA_PERFSUITE_KERNELS OR
       group IN_LIST RAJA_PERFSUITE_KERNELS OR
       kernel IN_LIST RAJA_PERFSUITE_KERNELS)
      list(APPEND selected "${source}")
      set_property(GLOBAL APPEND PROPERTY RAJAPERF_ENABLED_KERNELS "${kernel}")
    endif()
  endforeach()
  set(${output} "${selected}" PARENT_SCOPE)
endfunction()

function(rajaperf_add_library)
  cmake_parse_arguments(lib "" "NAME" "SOURCES;INCLUDES;DEPENDS_ON" ${ARGN})
  rajaperf_filter_sources(sources ${lib_SOURCES})
  if(sources)
    blt_add_library(NAME ${lib_NAME}
                   SOURCES ${sources}
                   INCLUDES ${lib_INCLUDES}
                   DEPENDS_ON ${lib_DEPENDS_ON})
  else()
    # Keep empty group targets so existing executable/test dependencies still work.
    add_library(${lib_NAME} INTERFACE)
  endif()
endfunction()
