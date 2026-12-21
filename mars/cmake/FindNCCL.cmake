# FindNCCL.cmake — locate NCCL, or a cu-bridge NCCL->HCCL adaptor shim.
#
# On the Mars HTHPCC platform the cu-bridge toolkit ships an NCCL API shim
# (include/nccl.h mapping the full NCCL surface onto HCCL: comm init/destroy,
# AllReduce/ReduceScatter/AllGather/Send/Recv, group calls, error strings,
# data types and reduction ops) together with a libnccl.so symlink to
# libhccl.so. This module lets find_package(NCCL) resolve that shim so
# GGML_USE_NCCL is enabled and the multi-GPU AllReduce path runs on HCCL.
# On NVIDIA hosts it behaves like a standard NCCL finder.
#
# Result variables:
#   NCCL_FOUND        - True if NCCL (or the shim) was found
#   NCCL_INCLUDE_DIR  - Include directory containing nccl.h
#   NCCL_LIBRARY      - Path to libnccl (or the shim library)
# Imported target:
#   NCCL::NCCL

if(NCCL_FOUND)
  return()
endif()

find_path(NCCL_INCLUDE_DIR
  NAMES nccl.h
  HINTS
    ${NCCL_ROOT}/include
    ENV NCCL_HOME
    ${CUDAToolkit_ROOT}/include
  PATHS
    /opt/hpcc/tools/cu-bridge/include
    /usr/include
    /usr/local/include
)

find_library(NCCL_LIBRARY
  NAMES nccl
  HINTS
    ${NCCL_ROOT}/lib
    ${NCCL_ROOT}/lib64
    ENV NCCL_HOME
    ${CUDAToolkit_ROOT}/lib64
    ${CUDAToolkit_ROOT}/lib
  PATHS
    /opt/hpcc/lib
    /opt/hpcc/tools/cu-bridge/lib64
    /opt/hpcc/tools/cu-bridge/lib
    /usr/lib
    /usr/local/lib
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(NCCL
  REQUIRED_VARS NCCL_INCLUDE_DIR NCCL_LIBRARY
)

if(NCCL_FOUND AND NOT TARGET NCCL::NCCL)
  add_library(NCCL::NCCL UNKNOWN IMPORTED)
  set_target_properties(NCCL::NCCL PROPERTIES
    IMPORTED_LOCATION "${NCCL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}"
  )
endif()

mark_as_advanced(NCCL_INCLUDE_DIR NCCL_LIBRARY)
