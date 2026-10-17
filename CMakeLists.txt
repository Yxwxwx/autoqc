cmake_minimum_required(VERSION 3.28)
project(autoqc VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(GNUInstallDirs)

set(AUTOQC_THREAD_BACKEND "Serial" CACHE STRING "Thread backend: Serial or OpenMP")
set_property(CACHE AUTOQC_THREAD_BACKEND PROPERTY STRINGS Serial OpenMP)
if(NOT AUTOQC_THREAD_BACKEND MATCHES "^(Serial|OpenMP)$")
  message(FATAL_ERROR "AUTOQC_THREAD_BACKEND must be Serial or OpenMP")
endif()
option(AUTOQC_ENABLE_MPI "Enable the MPI C API in the native component" OFF)
option(AUTOQC_ENABLE_STORAGE "Enable HDF5 C storage in the native component" OFF)
option(AUTOQC_REQUIRE_PARALLEL_HDF5 "Require MPI-enabled Parallel HDF5" OFF)
if(AUTOQC_REQUIRE_PARALLEL_HDF5 AND
   (NOT AUTOQC_ENABLE_MPI OR NOT AUTOQC_ENABLE_STORAGE))
  message(FATAL_ERROR "Parallel HDF5 requires AUTOQC_ENABLE_MPI and AUTOQC_ENABLE_STORAGE")
endif()
option(AUTOQC_ENABLE_NUMERICS "Enable BLAS/LAPACK LP64 in the native component" OFF)
set(AUTOQC_NUMERICS_BACKEND "MKL" CACHE STRING "Numerical backend: MKL or OpenBLAS")
set_property(CACHE AUTOQC_NUMERICS_BACKEND PROPERTY STRINGS MKL OpenBLAS)
if(NOT AUTOQC_NUMERICS_BACKEND MATCHES "^(MKL|OpenBLAS)$")
  message(FATAL_ERROR "AUTOQC_NUMERICS_BACKEND must be MKL or OpenBLAS")
endif()
set(AUTOQC_ALLOCATOR "System" CACHE STRING "Allocation backend (System only)")
if(NOT AUTOQC_ALLOCATOR STREQUAL "System")
  message(FATAL_ERROR "Only the explicit System allocator is implemented")
endif()

add_library(autoqc_core INTERFACE)
add_library(autoqc::core ALIAS autoqc_core)
target_compile_features(autoqc_core INTERFACE cxx_std_20)
set_target_properties(autoqc_core PROPERTIES EXPORT_NAME core)
target_include_directories(autoqc_core INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/autoqc>)

set(autoqc_WITH_MPI ${AUTOQC_ENABLE_MPI})
set(autoqc_WITH_STORAGE ${AUTOQC_ENABLE_STORAGE})
set(autoqc_REQUIRE_PARALLEL_HDF5 ${AUTOQC_REQUIRE_PARALLEL_HDF5})
set(autoqc_WITH_NUMERICS ${AUTOQC_ENABLE_NUMERICS})
set(autoqc_NUMERICS_BACKEND ${AUTOQC_NUMERICS_BACKEND})
set(autoqc_THREAD_BACKEND ${AUTOQC_THREAD_BACKEND})
set(CMAKE_FIND_PACKAGE_NAME autoqc)
set(autoqc_FIND_REQUIRED TRUE)
include(cmake/AutoqcNative.cmake)
unset(CMAKE_FIND_PACKAGE_NAME)
unset(autoqc_FIND_REQUIRED)
add_library(autoqc_native INTERFACE)
add_library(autoqc::native ALIAS autoqc_native)
set_target_properties(autoqc_native PROPERTIES EXPORT_NAME native)
target_link_libraries(autoqc_native INTERFACE ${autoqc_native_libraries})
if(AUTOQC_ENABLE_MPI)
  target_compile_definitions(autoqc_native INTERFACE AUTOQC_USE_MPI=1)
endif()
if(AUTOQC_ENABLE_STORAGE)
  target_compile_definitions(autoqc_native INTERFACE AUTOQC_USE_HDF5=1)
  if(HDF5_IS_PARALLEL)
    target_compile_definitions(autoqc_native INTERFACE AUTOQC_HDF5_PARALLEL=1)
  endif()
endif()
if(AUTOQC_ENABLE_NUMERICS)
  if(AUTOQC_NUMERICS_BACKEND STREQUAL "MKL")
    target_compile_definitions(autoqc_native INTERFACE AUTOQC_USE_MKL=1)
    if(AUTOQC_THREAD_BACKEND STREQUAL "OpenMP")
      target_compile_definitions(autoqc_native INTERFACE AUTOQC_BLAS_THREADED=1)
    endif()
    set(autoqc_numerics_headers "#include <mkl_cblas.h>
#include <mkl_lapacke.h>")
    set(autoqc_blas_integer MKL_INT)
  else()
    target_compile_definitions(autoqc_native INTERFACE AUTOQC_USE_CBLAS=1 AUTOQC_USE_OPENBLAS=1 AUTOQC_OPENBLAS_SERIAL=1)
    set(autoqc_numerics_headers "#include <cblas.h>
#include <lapacke.h>")
    set(autoqc_blas_integer blasint)
  endif()
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_LIBRARIES ${autoqc_numerics_target})
  set(CMAKE_REQUIRED_INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/src)
  if(AUTOQC_NUMERICS_BACKEND STREQUAL "MKL")
    set(CMAKE_REQUIRED_DEFINITIONS -DAUTOQC_USE_MKL=1)
  else()
    set(CMAKE_REQUIRED_DEFINITIONS -DAUTOQC_USE_CBLAS=1)
  endif()
  check_cxx_source_compiles("
    ${autoqc_numerics_headers}
    #include <utils/lapack.hpp>
    static_assert(sizeof(${autoqc_blas_integer}) == 4 && sizeof(lapack_int) == 4);
    int main() {
      double a=1, w=0, work[8]{};
      cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,1,1,1,1,&a,1,&a,1,0,&w,1);
      cblas_zgemm(CblasColMajor,CblasNoTrans,CblasConjTrans,0,0,0,&a,&a,1,&a,1,&a,&w,1);
      std::complex<double> z(1,0), zb{};
      int pivot=0;
      autoqc::LapackEighWorkspace<double>(1);
      autoqc::LapackEighWorkspace<std::complex<double>>(1);
      autoqc::LapackSvdWorkspace<double>(1,1);
      autoqc::LapackSvdWorkspace<std::complex<double>>(1,1);
      autoqc::LapackSolve(1,1,&a,&w,&pivot);
      autoqc::LapackSolve(1,1,&z,&zb,&pivot);
      return LAPACKE_dsyev_work(LAPACK_COL_MAJOR,'V','U',1,&a,1,&w,work,8);
    }" AUTOQC_${AUTOQC_NUMERICS_BACKEND}_HAS_LP64_LINALG)
  if(AUTOQC_NUMERICS_BACKEND STREQUAL "OpenBLAS" AND NOT CMAKE_CROSSCOMPILING)
    include(CheckCXXSourceRuns)
    # Runtime query is serialized here, never in numerical workers. Recheck
    # when configuring another installation rather than reuse stale capability.
    unset(AUTOQC_OPENBLAS_HAS_CONCURRENT_CALLS CACHE)
    check_cxx_source_runs("
      #include <cblas.h>
      #include <cstring>
      int main() {
        const char* config = openblas_get_config();
        return !(openblas_get_parallel() == 0 && config &&
                 std::strstr(config, \"USE_LOCKING\"));
      }" AUTOQC_OPENBLAS_HAS_CONCURRENT_CALLS)
    if(AUTOQC_OPENBLAS_HAS_CONCURRENT_CALLS)
      target_compile_definitions(autoqc_native INTERFACE AUTOQC_OPENBLAS_CONCURRENT=1)
    endif()
  endif()
  unset(CMAKE_REQUIRED_LIBRARIES)
  unset(CMAKE_REQUIRED_INCLUDES)
  unset(CMAKE_REQUIRED_DEFINITIONS)
  if(NOT AUTOQC_${AUTOQC_NUMERICS_BACKEND}_HAS_LP64_LINALG)
    message(FATAL_ERROR "${AUTOQC_NUMERICS_BACKEND} requires matching LP64 CBLAS and LAPACKE C interfaces")
  endif()
endif()

include(CMakePackageConfigHelpers)
configure_package_config_file(cmake/autoqcConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/autoqcConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/autoqcConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
set(autoqc_utils_headers
  src/utils/allocator.hpp src/utils/ndarray.hpp src/utils/blas.hpp
  src/utils/lapack.hpp src/utils/memory_plan.hpp src/utils/parallel.hpp
  src/utils/storage.hpp src/utils/scratch.hpp src/utils/checkpoint.hpp)
install(FILES ${autoqc_utils_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/utils)
install(FILES docs/wick_qc.LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/licenses)
install(TARGETS autoqc_core EXPORT autoqcCoreTargets)
install(TARGETS autoqc_native EXPORT autoqcNativeTargets)
install(EXPORT autoqcCoreTargets NAMESPACE autoqc:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
install(EXPORT autoqcNativeTargets NAMESPACE autoqc:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/autoqcConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/autoqcConfigVersion.cmake cmake/AutoqcNative.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)

# Identifies this header/configuration combination; not an ABI compatibility claim.
set(autoqc_header_hashes)
foreach(header IN LISTS autoqc_utils_headers)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${header})
  file(SHA256 ${CMAKE_CURRENT_SOURCE_DIR}/${header} autoqc_header_sha256)
  list(APPEND autoqc_header_hashes ${autoqc_header_sha256})
endforeach()
string(SHA256 autoqc_sdk_fingerprint
  "${PROJECT_VERSION};${autoqc_header_hashes};${CMAKE_CXX_COMPILER};${CMAKE_CXX_COMPILER_VERSION};${CMAKE_BUILD_TYPE};${AUTOQC_THREAD_BACKEND};${AUTOQC_ENABLE_MPI};${AUTOQC_ENABLE_STORAGE};${AUTOQC_REQUIRE_PARALLEL_HDF5};${HDF5_IS_PARALLEL};${AUTOQC_ENABLE_NUMERICS};${AUTOQC_NUMERICS_BACKEND};${autoqc_numerics_version};${AUTOQC_OPENBLAS_HAS_CONCURRENT_CALLS};${HDF5_VERSION};${MPI_CXX_VERSION}")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/autoqc-build-info.txt
  "autoqc=${PROJECT_VERSION}\nfingerprint=${autoqc_sdk_fingerprint}\nallocator=System, explicit Allocator value API\ncompiler=${CMAKE_CXX_COMPILER}\ncompiler_version=${CMAKE_CXX_COMPILER_VERSION}\nbuild_type=${CMAKE_BUILD_TYPE}\nthread_backend=${AUTOQC_THREAD_BACKEND}\nmpi=${AUTOQC_ENABLE_MPI}\nhdf5=${AUTOQC_ENABLE_STORAGE}\nnumerics=${AUTOQC_ENABLE_NUMERICS}\nnumerics_backend=${AUTOQC_NUMERICS_BACKEND}\nnumerics_version=${autoqc_numerics_version}\nopenblas_concurrent_query=${AUTOQC_OPENBLAS_HAS_CONCURRENT_CALLS}\nhdf5_version=${HDF5_VERSION}\nhdf5_parallel=${HDF5_IS_PARALLEL}\nrequire_parallel_hdf5=${AUTOQC_REQUIRE_PARALLEL_HDF5}\nmpi_standard_version=${MPI_CXX_VERSION}\n")
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/autoqc-build-info.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(unit_test)
endif()
