cmake_minimum_required(VERSION 3.28)
project(autoqc VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(GNUInstallDirs)
find_package(xsimd 14.3.0 EXACT CONFIG REQUIRED)
message(STATUS "autoqc explicit SIMD backend: xsimd ${xsimd_VERSION}")
get_target_property(autoqc_xsimd_include_dirs xsimd INTERFACE_INCLUDE_DIRECTORIES)
find_path(autoqc_xsimd_include_dir xsimd/xsimd.hpp
  HINTS ${autoqc_xsimd_include_dirs} NO_DEFAULT_PATH REQUIRED)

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
option(AUTOQC_ENABLE_ZQUATEV "Enable KR support: fetch and build zquatev" ON)
option(AUTOQC_ENABLE_NUMERICS "Enable BLAS/LAPACK LP64 in the native component" ${AUTOQC_ENABLE_ZQUATEV})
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
target_compile_features(autoqc_core INTERFACE cxx_std_23)
target_link_libraries(autoqc_core INTERFACE xsimd)
set_target_properties(autoqc_core PROPERTIES EXPORT_NAME core)
target_include_directories(autoqc_core INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/autoqc>)

option(AUTOQC_ENABLE_OPENORBITALOPTIMIZER "Enable optional physical OOO fixed-point/DIIS adapter" OFF)
option(AUTOQC_ENABLE_OPENTRUSTREGION "Enable explicit optional OTR stability adapter" OFF)
option(AUTOQC_ENABLE_MIXING_LBFGS "Enable optional Lite/++ history-weight adapters" OFF)
if(AUTOQC_ENABLE_MIXING_LBFGS)
  include(cmake/AutoqcMixingLBFGS.cmake)
  autoqc_enable_mixing_lbfgs()
  if(NOT autoqc_mixing_lbfgs_FOUND)
    message(FATAL_ERROR "${autoqc_NOT_FOUND_MESSAGE}")
  endif()
endif()

set(autoqc_runtime_simd_default OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND
   CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  set(autoqc_runtime_simd_default ON)
endif()
option(AUTOQC_RUNTIME_SIMD "Select isolated baseline/AVX2/AVX512 kernels at runtime" ${autoqc_runtime_simd_default})
if(AUTOQC_RUNTIME_SIMD)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
     NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" OR
     NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "Runtime SIMD currently requires Clang on x86-64 Linux")
  endif()
  get_filename_component(autoqc_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
  foreach(tool NM READELF OBJCOPY OBJDUMP)
    string(TOLOWER "${tool}" tool_name)
    find_program(AUTOQC_LLVM_${tool} NAMES llvm-${tool_name}
      HINTS "${autoqc_compiler_dir}" NO_DEFAULT_PATH REQUIRED)
  endforeach()
  set_source_files_properties(src/utils/blas.hpp PROPERTIES
    LANGUAGE CXX HEADER_FILE_ONLY FALSE)
  set(autoqc_simd_objects)
  foreach(isa Baseline Avx2 Avx512)
    add_library(autoqc_simd_${isa} OBJECT src/utils/blas.hpp)
    set_target_properties(autoqc_simd_${isa} PROPERTIES
      POSITION_INDEPENDENT_CODE ON INTERPROCEDURAL_OPTIMIZATION FALSE
      CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
    target_compile_features(autoqc_simd_${isa} PRIVATE cxx_std_23)
    target_include_directories(autoqc_simd_${isa} PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_link_libraries(autoqc_simd_${isa} PRIVATE xsimd)
    target_compile_definitions(autoqc_simd_${isa} PRIVATE AUTOQC_SIMD_ENTRY=AutoqcBlas${isa})
    target_compile_options(autoqc_simd_${isa} PRIVATE
      -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-avx512f
      -ffp-contract=off -Wall -Wextra -Wpedantic -Werror)
    if(NOT isa STREQUAL "Baseline")
      target_compile_options(autoqc_simd_${isa} PRIVATE -mavx2 -mfma)
      if(isa STREQUAL "Avx512")
        target_compile_options(autoqc_simd_${isa} PRIVATE
          -mavx512f -mavx512cd -mavx512dq -mavx512vl)
      endif()
    endif()
    set(object "${PROJECT_BINARY_DIR}/simd-${isa}.o")
    add_custom_command(OUTPUT "${object}"
      COMMAND ${CMAKE_COMMAND}
        -DNM=${AUTOQC_LLVM_NM} -DREADELF=${AUTOQC_LLVM_READELF}
        -DOBJCOPY=${AUTOQC_LLVM_OBJCOPY} -DOBJDUMP=${AUTOQC_LLVM_OBJDUMP}
        -DINPUT=$<TARGET_OBJECTS:autoqc_simd_${isa}> -DOUTPUT=${object}
        -DPREFIX=autoqc_${isa} -DENTRY=AutoqcBlas${isa}
        -P "${PROJECT_SOURCE_DIR}/cmake/IsolateSimd.cmake"
      DEPENDS autoqc_simd_${isa} $<TARGET_OBJECTS:autoqc_simd_${isa}>
        "${PROJECT_SOURCE_DIR}/cmake/IsolateSimd.cmake"
      VERBATIM)
    set_source_files_properties("${object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    list(APPEND autoqc_simd_objects "${object}")
  endforeach()
  set_source_files_properties(src/utils/simd.hpp PROPERTIES LANGUAGE CXX HEADER_FILE_ONLY FALSE)
  add_library(autoqc_simd STATIC src/utils/simd.hpp ${autoqc_simd_objects})
  add_library(autoqc::simd ALIAS autoqc_simd)
  # Export native objects so consumers do not need the SDK's LTO linker/plugin.
  set_target_properties(autoqc_simd PROPERTIES EXPORT_NAME simd
    POSITION_INDEPENDENT_CODE ON INTERPROCEDURAL_OPTIMIZATION FALSE)
  target_compile_features(autoqc_simd PRIVATE cxx_std_23)
  target_compile_definitions(autoqc_simd PRIVATE AUTOQC_RUNTIME_SIMD=1 AUTOQC_SIMD_COMPILE=1)
  target_include_directories(autoqc_simd PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(autoqc_simd PRIVATE xsimd)
  target_compile_options(autoqc_simd PRIVATE
    -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-avx512f
    -ffp-contract=off -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(autoqc_core INTERFACE autoqc_simd)
  target_compile_definitions(autoqc_core INTERFACE AUTOQC_RUNTIME_SIMD=1)
  install(TARGETS autoqc_simd EXPORT autoqcCoreTargets)
endif()

option(AUTOQC_ENABLE_AUTODIFF "Build precompiled Enzyme numerical derivatives" OFF)
set(AUTOQC_ENZYME_PLUGIN "" CACHE FILEPATH "ClangEnzyme plugin for the configured compiler")
set(autoqc_enzyme_hash "")
if(AUTOQC_ENABLE_AUTODIFF)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR
     NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.1.8")
    message(FATAL_ERROR "The validated autodiff build requires Clang 21.1.8")
  endif()
  if(NOT EXISTS "${AUTOQC_ENZYME_PLUGIN}")
    message(FATAL_ERROR "Set AUTOQC_ENZYME_PLUGIN to the matching ClangEnzyme plugin")
  endif()
  file(SHA256 "${AUTOQC_ENZYME_PLUGIN}" autoqc_enzyme_hash)
  set_source_files_properties(src/utils/autodiff.hpp PROPERTIES LANGUAGE CXX HEADER_FILE_ONLY FALSE)
  add_library(autoqc_autodiff STATIC src/utils/autodiff.hpp)
  target_compile_definitions(autoqc_autodiff PRIVATE AUTOQC_AUTODIFF_COMPILE=1)
  add_library(autoqc::autodiff ALIAS autoqc_autodiff)
  set_target_properties(autoqc_autodiff PROPERTIES
    EXPORT_NAME autodiff POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(autoqc_autodiff PUBLIC autoqc::core)
  target_compile_options(autoqc_autodiff PRIVATE
    "-fpass-plugin=${AUTOQC_ENZYME_PLUGIN}" -Xclang=-load
    "-Xclang=${AUTOQC_ENZYME_PLUGIN}" -ffp-contract=off
    -Wall -Wextra -Wpedantic -Werror)
  install(TARGETS autoqc_autodiff EXPORT autoqcCoreTargets)
endif()

# Basis parsing/code generation stays independent of native runtime dependencies.
add_library(autoqc_basis INTERFACE)
add_library(autoqc::basis ALIAS autoqc_basis)
set_target_properties(autoqc_basis PROPERTIES EXPORT_NAME basis)
target_link_libraries(autoqc_basis INTERFACE autoqc::core)
if(NOT CMAKE_CROSSCOMPILING)
  add_executable(autoqc_basis_codegen tools/basis_codegen.cpp)
  add_executable(autoqc::basis_codegen ALIAS autoqc_basis_codegen)
  set_target_properties(autoqc_basis_codegen PROPERTIES EXPORT_NAME basis_codegen)
  target_link_libraries(autoqc_basis_codegen PRIVATE autoqc::basis)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(autoqc_basis_codegen PRIVATE -Wall -Wextra -Wpedantic -Werror)
  endif()
  install(TARGETS autoqc_basis_codegen EXPORT autoqcCoreTargets)
endif()
include(cmake/AutoqcBasis.cmake)
add_library(autoqc_mole INTERFACE)
add_library(autoqc::mole ALIAS autoqc_mole)
set_target_properties(autoqc_mole PROPERTIES EXPORT_NAME mole)
target_link_libraries(autoqc_mole INTERFACE autoqc::basis)
option(AUTOQC_BUILD_SDK "Build the fluent facade, offline basis catalog and CLI" ON)
if(AUTOQC_BUILD_SDK)
  find_package(Threads REQUIRED)
  if(AUTOQC_BASIS_CODEGEN)
    set(autoqc_catalog_generator "${AUTOQC_BASIS_CODEGEN}")
    set(autoqc_catalog_command "${AUTOQC_BASIS_CODEGEN}")
  elseif(CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "SDK catalog generation requires AUTOQC_BASIS_CODEGEN built for the host")
  else()
    set(autoqc_catalog_generator autoqc::basis_codegen)
    set(autoqc_catalog_command $<TARGET_FILE:autoqc::basis_codegen>)
  endif()
  file(GLOB autoqc_catalog_inputs CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/basis/*.nw")
  set(autoqc_catalog_header "${PROJECT_BINARY_DIR}/generated/mol/basis_catalog_data.hpp")
  set(autoqc_catalog_manifest "${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/autoqc/basis/catalog.json")
  set(autoqc_catalog_names)
  foreach(input IN LISTS autoqc_catalog_inputs)
    get_filename_component(name "${input}" NAME)
    string(APPEND autoqc_catalog_names "${name}\n")
  endforeach()
  file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/catalog-inputs.txt" CONTENT "${autoqc_catalog_names}")
  add_custom_command(OUTPUT "${autoqc_catalog_header}" "${autoqc_catalog_manifest}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${PROJECT_SOURCE_DIR}/basis"
      "${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/autoqc/basis"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/mol"
    COMMAND ${autoqc_catalog_command} --catalog "${PROJECT_BINARY_DIR}/catalog-inputs.txt"
      "${PROJECT_SOURCE_DIR}/basis" "${autoqc_catalog_header}" "${autoqc_catalog_manifest}"
    DEPENDS ${autoqc_catalog_generator} ${autoqc_catalog_inputs} "${PROJECT_BINARY_DIR}/catalog-inputs.txt"
    VERBATIM)
  add_custom_target(autoqc_catalog DEPENDS "${autoqc_catalog_header}" "${autoqc_catalog_manifest}")
  add_library(autoqc_sdk INTERFACE)
  add_library(autoqc::sdk ALIAS autoqc_sdk)
  set_target_properties(autoqc_sdk PROPERTIES EXPORT_NAME sdk)
  add_dependencies(autoqc_sdk autoqc_catalog)
  target_link_libraries(autoqc_sdk INTERFACE autoqc::mole Threads::Threads)
  if(AUTOQC_ENABLE_AUTODIFF)
    target_link_libraries(autoqc_sdk INTERFACE autoqc::autodiff)
  endif()
  target_include_directories(autoqc_sdk INTERFACE $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/generated>)
  file(RELATIVE_PATH autoqc_basis_from_header "/${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mol"
    "/${CMAKE_INSTALL_DATADIR}/autoqc/basis/")
  target_compile_definitions(autoqc_sdk INTERFACE
    $<BUILD_INTERFACE:AUTOQC_BASIS_FROM_HEADER="../../basis/">
    $<INSTALL_INTERFACE:AUTOQC_BASIS_FROM_HEADER="${autoqc_basis_from_header}/">)
  install(TARGETS autoqc_sdk EXPORT autoqcCoreTargets)
  install(FILES src/mol/mole_builder.hpp src/mol/atomic.hpp src/mol/basis_catalog.hpp "${autoqc_catalog_header}"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mol)
  install(DIRECTORY basis/ DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/basis)
  install(FILES "${autoqc_catalog_manifest}" DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/basis)
  file(RELATIVE_PATH autoqc_driver_package "/${CMAKE_INSTALL_BINDIR}"
    "/${CMAKE_INSTALL_LIBDIR}/cmake/autoqc")
  file(RELATIVE_PATH autoqc_driver_data "/${CMAKE_INSTALL_BINDIR}"
    "/${CMAKE_INSTALL_DATADIR}/autoqc")
  string(REPLACE "\\" "/" autoqc_driver_compiler "${CMAKE_CXX_COMPILER}")
  set(autoqc_driver_cxx_flags "${CMAKE_CXX_FLAGS}")
  configure_file(cmake/autoqc-driver.conf.in autoqc-driver.conf @ONLY)
  option(AUTOQC_BUILD_CLI "Build the native POSIX single-file compiler command" ${UNIX})
  if(AUTOQC_BUILD_CLI)
    if(NOT UNIX)
      message(FATAL_ERROR "The native CLI process backend currently requires POSIX")
    endif()
    add_executable(autoqc_cli src/main.cpp)
    set_target_properties(autoqc_cli PROPERTIES OUTPUT_NAME autoqc)
    target_link_libraries(autoqc_cli PRIVATE autoqc::basis)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
      target_compile_options(autoqc_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    install(TARGETS autoqc_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES "${PROJECT_BINARY_DIR}/autoqc-driver.conf" DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()
endif()
option(AUTOQC_BUILD_MOLE_EXAMPLE "Build the static/dynamic Mole input example" OFF)
if(AUTOQC_BUILD_MOLE_EXAMPLE)
  if(NOT AUTOQC_BUILD_SDK)
    message(FATAL_ERROR "AUTOQC_BUILD_MOLE_EXAMPLE requires AUTOQC_BUILD_SDK")
  endif()
  add_executable(autoqc_mole_example examples/mole.cpp)
  target_link_libraries(autoqc_mole_example PRIVATE autoqc::sdk)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(autoqc_mole_example PRIVATE -Wall -Wextra -Wpedantic -Werror)
  endif()
endif()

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

if(AUTOQC_ENABLE_OPENORBITALOPTIMIZER)
  if(NOT AUTOQC_ENABLE_NUMERICS)
    message(FATAL_ERROR "OpenOrbitalOptimizer requires native numerics")
  endif()
  include(cmake/AutoqcOpenOrbitalOptimizer.cmake)
  autoqc_enable_openorbitaloptimizer()
  if(NOT autoqc_openorbitaloptimizer_FOUND)
    message(FATAL_ERROR "${autoqc_NOT_FOUND_MESSAGE}")
  endif()
endif()

if(AUTOQC_ENABLE_OPENTRUSTREGION)
  if(NOT AUTOQC_ENABLE_NUMERICS)
    message(FATAL_ERROR "OpenTrustRegion requires the LP64 native numerical component")
  endif()
  include(cmake/AutoqcOpenTrustRegion.cmake)
  autoqc_enable_opentrustregion()
  if(NOT autoqc_opentrustregion_FOUND)
    message(FATAL_ERROR "${autoqc_NOT_FOUND_MESSAGE}")
  endif()
endif()

add_library(autoqc_gto INTERFACE)
add_library(autoqc::gto ALIAS autoqc_gto)
set_target_properties(autoqc_gto PROPERTIES EXPORT_NAME gto)
target_link_libraries(autoqc_gto INTERFACE autoqc::mole)
find_package(Threads REQUIRED)
target_link_libraries(autoqc_gto INTERFACE Threads::Threads)
set(AUTOQC_GTO_BACKEND "None" CACHE STRING "Compile-time default GTO provider: None, Libcint, Libint2, Libintx, Md")
set_property(CACHE AUTOQC_GTO_BACKEND PROPERTY STRINGS None Libcint Libint2 Libintx Md)
if(NOT AUTOQC_GTO_BACKEND MATCHES "^(None|Libcint|Libint2|Libintx|Md)$")
  message(FATAL_ERROR "Unknown AUTOQC_GTO_BACKEND=${AUTOQC_GTO_BACKEND}")
endif()
if(NOT AUTOQC_GTO_BACKEND STREQUAL "None")
  string(TOUPPER "${AUTOQC_GTO_BACKEND}" autoqc_selected_gto)
  set(AUTOQC_ENABLE_${autoqc_selected_gto} ON)
  if(AUTOQC_GTO_BACKEND STREQUAL "Libcint")
    set(autoqc_gto_id 0)
  elseif(AUTOQC_GTO_BACKEND STREQUAL "Libintx")
    set(autoqc_gto_id 2)
  elseif(AUTOQC_GTO_BACKEND STREQUAL "Md")
    set(autoqc_gto_id 1)
  else()
    set(autoqc_gto_id 3)
  endif()
  target_compile_definitions(autoqc_gto INTERFACE AUTOQC_GTO_BACKEND=${autoqc_gto_id})
endif()
option(AUTOQC_ENABLE_LIBINT2 "Enable the Libint2 GTO adapter" OFF)
if(AUTOQC_ENABLE_LIBINT2)
  find_package(Libint2 CONFIG REQUIRED)
  target_link_libraries(autoqc_gto INTERFACE Libint2::int-cxx-shared)
  get_target_property(autoqc_libint2_file Libint2::int-shared IMPORTED_LOCATION_RELEASE)
  get_target_property(autoqc_libint2_cxx_file Libint2::int-cxx-shared IMPORTED_LOCATION_RELEASE)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${autoqc_libint2_file}" "${autoqc_libint2_cxx_file}")
  file(SHA256 "${autoqc_libint2_file}" autoqc_libint2_native_hash)
  file(SHA256 "${autoqc_libint2_cxx_file}" autoqc_libint2_cxx_hash)
  string(SHA256 autoqc_libint2_hash "${autoqc_libint2_native_hash};${autoqc_libint2_cxx_hash}")
  target_compile_definitions(autoqc_gto INTERFACE AUTOQC_USE_LIBINT2=1
    AUTOQC_LIBINT2_BUILD="libint2-${Libint2_VERSION}-${autoqc_libint2_hash}")
endif()
option(AUTOQC_ENABLE_LIBCINT "Fetch and build libcint for the GTO adapter" OFF)
set(AUTOQC_LIBCINT_ISA "Portable" CACHE STRING "ISA used to compile libcint")
set_property(CACHE AUTOQC_LIBCINT_ISA PROPERTY STRINGS Portable SSE3)
if(NOT AUTOQC_LIBCINT_ISA MATCHES "^(Portable|SSE3)$")
  message(FATAL_ERROR "Select AUTOQC_LIBCINT_ISA=Portable or SSE3")
endif()
if(AUTOQC_ENABLE_LIBCINT)
  include(cmake/AutoqcLibcint.cmake)
  target_link_libraries(autoqc_gto INTERFACE cint::cint)
  target_compile_definitions(autoqc_gto INTERFACE AUTOQC_USE_LIBCINT=1
    AUTOQC_LIBCINT_BUILD="libcint-6.2.0-source-${autoqc_libcint_hash}")
  if(AUTOQC_LIBCINT_ISA STREQUAL "SSE3")
    target_compile_definitions(autoqc_gto INTERFACE AUTOQC_LIBCINT_SSE3=1)
  endif()
endif()
set(autoqc_md_prebuilt OFF)
option(AUTOQC_ENABLE_MD "Build the in-repository mdgint backend" OFF)
set(autoqc_md_default_isa Portable)
if(autoqc_runtime_simd_default)
  set(autoqc_md_default_isa Runtime)
endif()
set(AUTOQC_MD_ISA "${autoqc_md_default_isa}" CACHE STRING "ISA for mdgint: Portable, AVX2, AVX512 or Runtime")
set_property(CACHE AUTOQC_MD_ISA PROPERTY STRINGS Portable AVX2 AVX512 Runtime)
if(AUTOQC_ENABLE_MD)
  set(autoqc_md_default_backend MKL)
  if(AUTOQC_ENABLE_NUMERICS)
    set(autoqc_md_default_backend "${AUTOQC_NUMERICS_BACKEND}")
  endif()
  set(MDGINT_BLAS_BACKEND "${autoqc_md_default_backend}" CACHE STRING
    "mdgint matrix backend: MKL, OpenBLAS or Native")
  if(AUTOQC_ENABLE_NUMERICS AND NOT MDGINT_BLAS_BACKEND STREQUAL "Native" AND
     NOT MDGINT_BLAS_BACKEND STREQUAL AUTOQC_NUMERICS_BACKEND)
    message(FATAL_ERROR "Select matching AutoQC/mdgint BLAS vendors or Native mdgint")
  endif()
  set(autoqc_md_blas_target)
  set(autoqc_md_blas_version Native)
  if(MDGINT_BLAS_BACKEND STREQUAL "MKL")
    if(NOT TARGET MKL::MKL)
      set(MKL_INTERFACE lp64)
      set(MKL_THREADING sequential)
      set(MKL_LINK dynamic)
      find_package(MKL CONFIG REQUIRED)
    endif()
    set(autoqc_md_blas_target MKL::MKL)
    set(autoqc_md_blas_version "${MKL_VERSION}")
  elseif(MDGINT_BLAS_BACKEND STREQUAL "OpenBLAS")
    find_package(OpenBLAS CONFIG REQUIRED COMPONENTS serial)
    set(autoqc_md_blas_target OpenBLAS::OpenBLAS)
    set(autoqc_md_blas_version "${OpenBLAS_VERSION}")
  elseif(NOT MDGINT_BLAS_BACKEND STREQUAL "Native")
    message(FATAL_ERROR "Select MDGINT_BLAS_BACKEND=MKL, OpenBLAS or Native")
  endif()
  if(AUTOQC_MD_ISA STREQUAL "")
    set(AUTOQC_MD_ISA "${autoqc_md_default_isa}" CACHE STRING
      "ISA for mdgint: Portable, AVX2, AVX512 or Runtime" FORCE)
  endif()
  if(NOT AUTOQC_MD_ISA MATCHES "^(Portable|AVX2|AVX512|Runtime)$")
    message(FATAL_ERROR "Select AUTOQC_MD_ISA=Portable, AVX2, AVX512 or Runtime")
  endif()
  if(AUTOQC_MD_ISA STREQUAL "Portable")
    set(MDGINT_SIMD NONE)
  else()
    string(TOUPPER "${AUTOQC_MD_ISA}" MDGINT_SIMD)
  endif()
  set(AUTOQC_MD_LIBRARY "" CACHE FILEPATH "Reuse an mdgint archive built with this toolchain and AUTOQC_MD_ISA")
  if(AUTOQC_MD_LIBRARY)
    if(NOT EXISTS "${AUTOQC_MD_LIBRARY}")
      message(FATAL_ERROR "AUTOQC_MD_LIBRARY must name an existing matching mdgint archive")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${AUTOQC_MD_LIBRARY}")
    set(autoqc_md_prebuilt ON)
    add_library(mdgint::mdgint STATIC IMPORTED GLOBAL)
    set_target_properties(mdgint::mdgint PROPERTIES IMPORTED_LOCATION "${AUTOQC_MD_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/src/mdgint"
      INTERFACE_LINK_LIBRARIES "Threads::Threads")
    if(NOT MDGINT_BLAS_BACKEND STREQUAL "Native")
      set_property(TARGET mdgint::mdgint APPEND PROPERTY
        INTERFACE_LINK_LIBRARIES ${autoqc_md_blas_target})
    endif()
    install(FILES "${AUTOQC_MD_LIBRARY}" DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RENAME "${CMAKE_STATIC_LIBRARY_PREFIX}mdgint${CMAKE_STATIC_LIBRARY_SUFFIX}")
    install(FILES src/mdgint/mdgint.hpp src/mdgint/runtime.hpp
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mdgint)
  else()
    set(autoqc_md_prebuilt OFF)
    add_subdirectory(src/mdgint)
  endif()
  file(GLOB autoqc_md_sources CONFIGURE_DEPENDS src/mdgint/*.cpp src/mdgint/*.hpp
    src/mdgint/CMakeLists.txt src/mdgint/cmake/*.cmake src/mdgint/cmake/*.in)
  set(autoqc_md_hashes)
  foreach(source IN LISTS autoqc_md_sources)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    file(SHA256 "${source}" source_hash)
    list(APPEND autoqc_md_hashes "${source_hash}")
  endforeach()
  string(SHA256 autoqc_md_hash "${autoqc_md_hashes}")
  if(AUTOQC_MD_LIBRARY)
    file(SHA256 "${AUTOQC_MD_LIBRARY}" autoqc_md_archive_hash)
    set(autoqc_md_hash "archive-${autoqc_md_archive_hash}")
  endif()
  target_link_libraries(autoqc_gto INTERFACE mdgint::mdgint)
  target_compile_definitions(autoqc_gto INTERFACE AUTOQC_USE_MD=1
    AUTOQC_MD_BUILD="md-${MDGINT_BLAS_BACKEND}-${AUTOQC_MD_ISA}-${autoqc_md_hash}-${autoqc_md_blas_version}")
  if(AUTOQC_MD_ISA STREQUAL "Runtime")
    target_compile_definitions(autoqc_gto INTERFACE AUTOQC_MD_RUNTIME=1)
  elseif(NOT AUTOQC_MD_ISA STREQUAL "Portable")
    target_compile_definitions(autoqc_gto INTERFACE AUTOQC_MD_${AUTOQC_MD_ISA}=1)
  endif()
endif()
option(AUTOQC_ENABLE_LIBINTX "Enable the actual LibintX CPU Coulomb backend" OFF)
set(AUTOQC_LIBINTX_ISA "" CACHE STRING "Required LibintX ISA: Portable, AVX2 or AVX512")
set_property(CACHE AUTOQC_LIBINTX_ISA PROPERTY STRINGS Portable AVX2 AVX512)
if(AUTOQC_ENABLE_LIBINTX)
  if(NOT AUTOQC_ENABLE_NUMERICS)
    message(FATAL_ERROR "LibintX requires the shared LP64 numerical backend")
  endif()
  if(NOT AUTOQC_LIBINTX_ISA MATCHES "^(Portable|AVX2|AVX512)$")
    message(FATAL_ERROR "Declare the selected LibintX archive ISA with AUTOQC_LIBINTX_ISA")
  endif()
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
  find_package(Libintx REQUIRED)
  find_package(OpenMP 3.0 REQUIRED COMPONENTS CXX)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${Libintx_ARTIFACTS})
  target_link_libraries(autoqc_gto INTERFACE Libintx::Libintx OpenMP::OpenMP_CXX)
  target_compile_definitions(autoqc_gto INTERFACE AUTOQC_USE_LIBINTX=1
    AUTOQC_LIBINTX_BUILD="libintx-${AUTOQC_LIBINTX_ISA}-${Libintx_FINGERPRINT}-${autoqc_numerics_version}")
  if(NOT AUTOQC_LIBINTX_ISA STREQUAL "Portable")
    target_compile_definitions(autoqc_gto INTERFACE AUTOQC_LIBINTX_${AUTOQC_LIBINTX_ISA}=1)
  endif()
endif()
if(AUTOQC_THREAD_BACKEND STREQUAL "OpenMP")
  target_link_libraries(autoqc_gto INTERFACE OpenMP::OpenMP_CXX)
endif()
if(AUTOQC_ENABLE_NUMERICS)
  target_link_libraries(autoqc_gto INTERFACE ${autoqc_numerics_target})
  if(AUTOQC_NUMERICS_BACKEND STREQUAL "MKL")
    target_compile_definitions(autoqc_gto INTERFACE AUTOQC_USE_MKL=1)
    if(AUTOQC_THREAD_BACKEND STREQUAL "OpenMP")
      target_compile_definitions(autoqc_gto INTERFACE AUTOQC_BLAS_THREADED=1)
    endif()
  else()
    target_compile_definitions(autoqc_gto INTERFACE AUTOQC_USE_CBLAS=1 AUTOQC_USE_OPENBLAS=1 AUTOQC_OPENBLAS_SERIAL=1)
  endif()
endif()

add_library(autoqc_mole_io INTERFACE)
add_library(autoqc::mole_io ALIAS autoqc_mole_io)
set_target_properties(autoqc_mole_io PROPERTIES EXPORT_NAME mole_io)
target_link_libraries(autoqc_mole_io INTERFACE autoqc::mole autoqc::native)

include(cmake/AutoqcKramers.cmake)
if(AUTOQC_ENABLE_ZQUATEV)
  target_link_libraries(autoqc_native INTERFACE autoqc::kramers)
endif()
# Compile common runtime template instances once without changing constexpr APIs.
set(autoqc_precompile_default OFF)
if(AUTOQC_BUILD_SDK AND AUTOQC_ENABLE_NUMERICS)
  set(autoqc_precompile_default ON)
endif()
option(AUTOQC_BUILD_PRECOMPILED_SCF "Precompile default RHF/UHF runtime entry points" ${autoqc_precompile_default})
set(autoqc_pch_default OFF)
if(autoqc_precompile_default AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND
   NOT CMAKE_CROSSCOMPILING AND CMAKE_BUILD_TYPE AND UNIX)
  set(autoqc_pch_default ON)
endif()
option(AUTOQC_BUILD_PCH "Prepare compatible SDK headers during installation" ${autoqc_pch_default})
if(AUTOQC_BUILD_PRECOMPILED_SCF)
  if(NOT AUTOQC_BUILD_SDK OR NOT AUTOQC_ENABLE_NUMERICS)
    message(FATAL_ERROR "Precompiled SCF requires SDK and numerics")
  endif()
  set_source_files_properties(src/scf/precompiled.hpp PROPERTIES LANGUAGE CXX HEADER_FILE_ONLY FALSE)
  add_library(autoqc_precompiled STATIC src/scf/precompiled.hpp)
  add_library(autoqc::precompiled ALIAS autoqc_precompiled)
  set_target_properties(autoqc_precompiled PROPERTIES EXPORT_NAME precompiled)
  target_link_libraries(autoqc_precompiled PUBLIC autoqc::sdk autoqc::native autoqc::gto)
  target_compile_definitions(autoqc_precompiled INTERFACE AUTOQC_PRECOMPILED_SCF=1)
  install(TARGETS autoqc_precompiled EXPORT autoqcPrecompiledTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(EXPORT autoqcPrecompiledTargets NAMESPACE autoqc::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
endif()
if(AUTOQC_BUILD_PCH AND (NOT AUTOQC_BUILD_SDK OR NOT AUTOQC_ENABLE_NUMERICS OR
   NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CROSSCOMPILING OR
   NOT CMAKE_BUILD_TYPE OR NOT UNIX))
  message(FATAL_ERROR "SDK PCH requires a native Clang single-config numerical SDK")
endif()
file(RELATIVE_PATH autoqc_precompile_from_module "/${CMAKE_INSTALL_LIBDIR}/cmake/autoqc" "/")
get_filename_component(autoqc_precompile_compiler "${CMAKE_CXX_COMPILER}" REALPATH)
file(SIZE "${autoqc_precompile_compiler}" autoqc_precompile_compiler_size)
file(TIMESTAMP "${autoqc_precompile_compiler}" autoqc_precompile_compiler_time UTC)
string(TOUPPER "${CMAKE_BUILD_TYPE}" autoqc_precompile_config)
set(autoqc_precompile_config_flags "${CMAKE_CXX_FLAGS_${autoqc_precompile_config}}")
install(FILES "${PROJECT_BINARY_DIR}/AutoqcPrecompile.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)

include(CMakePackageConfigHelpers)
configure_package_config_file(cmake/autoqcConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/autoqcConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/autoqcConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
set(autoqc_utils_headers
  src/utils/allocator.hpp src/utils/ndarray.hpp src/utils/einsum.hpp
  src/utils/symmetry.hpp src/utils/point_group.hpp src/utils/double_group.hpp src/utils/group_action.hpp src/utils/symmetry_basis.hpp src/utils/ga.hpp src/utils/blas.hpp src/utils/simd.hpp
  src/utils/timer.hpp src/utils/resources.hpp src/utils/solver.hpp
  src/utils/orthogonalization.hpp src/utils/linear_solver.hpp
  src/utils/eigensolver.hpp src/utils/kramers.hpp src/utils/mixing.hpp src/utils/mixing_lbfgs.hpp src/utils/newton.hpp
  src/utils/msg.hpp
  src/utils/autodiff.hpp
  src/utils/lapack.hpp src/utils/memory_plan.hpp src/utils/threading.hpp src/utils/parallel.hpp src/utils/affinity.hpp
  src/utils/storage.hpp src/utils/scratch.hpp src/utils/checkpoint.hpp)
set(autoqc_mol_headers
  src/mol/df.hpp src/mol/basis.hpp src/mol/mole.hpp src/mol/system.hpp src/mol/symmetry.hpp src/mol/mole_io.hpp src/mol/potential.hpp src/mol/sap.hpp src/mol/gto.hpp src/mol/gto_types.hpp src/mol/gto_backend.hpp)
if(AUTOQC_BUILD_SDK)
  list(APPEND autoqc_mol_headers src/mol/selection.hpp)
endif()
install(FILES ${autoqc_utils_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/utils)
install(FILES src/hamiltonian.hpp src/wavefunction.hpp src/spaces.hpp src/method.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc)
install(FILES examples/scf_composition.cpp examples/custom_one_body.cpp
  examples/x2c_composition.cpp
  examples/dirac_composition.cpp
  examples/frozen_x2c_composition.cpp
  DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/examples)
install(FILES ${autoqc_mol_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mol)
set(autoqc_ao2mo_headers src/ao2mo/factors.hpp src/ao2mo/plan.hpp src/ao2mo/kernels.hpp src/ao2mo/distributed.hpp src/ao2mo/relativistic.hpp src/ao2mo/gto.hpp src/ao2mo/storage.hpp)
install(FILES src/ao2mo.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc)
install(FILES ${autoqc_ao2mo_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/ao2mo)
set(autoqc_scf_headers src/scf/openorbitaloptimizer.hpp src/scf/opentrustregion.hpp src/scf/x2csap.hpp src/scf/x2csnso.hpp src/scf/kdiis.hpp src/scf/qed_integrals.hpp src/scf/qed.hpp src/scf/x2cmp.hpp src/scf/x2ccorr.hpp src/scf/x2cmmf.hpp src/scf/x2chf.hpp src/scf/x2camf.hpp src/scf/atomic.hpp src/scf/rkb.hpp src/scf/krhf.hpp src/scf/iteration.hpp src/scf/guess.hpp src/scf/newton.hpp src/scf/response.hpp src/scf/soscf.hpp src/scf/x2c.hpp src/scf/jk.hpp src/scf/dirac.hpp src/scf/dhf.hpp src/scf/driver.hpp src/scf/rhf.hpp src/scf/uhf.hpp src/scf/rohf.hpp src/scf/ghf.hpp src/scf/checkpoint.hpp)
list(APPEND autoqc_scf_headers src/scf/product.hpp src/scf/functional.hpp src/scf/smh.hpp src/scf/reference.hpp src/scf/mean_field.hpp src/scf/composition.hpp src/scf/dirac_composition.hpp src/scf/symmetry.hpp src/scf/symmetry_state.hpp src/scf/symmetry_orbitals.hpp src/scf/collective.hpp)
list(APPEND autoqc_scf_headers src/scf/precompiled.hpp)
install(FILES ${autoqc_scf_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/scf)
set(autoqc_orbitals_headers src/orbitals/uno.hpp src/orbitals/projection.hpp)
if(AUTOQC_BUILD_SDK)
  list(APPEND autoqc_orbitals_headers src/orbitals/atomic.hpp)
endif()
install(FILES ${autoqc_orbitals_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/orbitals)
install(FILES docs/wick_qc.LICENSE docs/xsimd.LICENSE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/licenses)
# Keep the header-only dependency with the relocatable, offline SDK.
install(DIRECTORY "${autoqc_xsimd_include_dir}/xsimd"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES "${xsimd_DIR}/xsimdConfig.cmake"
  "${xsimd_DIR}/xsimdConfigVersion.cmake" "${xsimd_DIR}/xsimdTargets.cmake"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/cmake/xsimd)
install(TARGETS autoqc_core EXPORT autoqcCoreTargets)
install(TARGETS autoqc_basis EXPORT autoqcCoreTargets)
install(TARGETS autoqc_mole EXPORT autoqcCoreTargets)
install(TARGETS autoqc_native EXPORT autoqcNativeTargets)
install(TARGETS autoqc_mole_io EXPORT autoqcNativeTargets)
install(TARGETS autoqc_gto EXPORT autoqcGtoTargets)
if(AUTOQC_ENABLE_MD AND NOT AUTOQC_MD_LIBRARY)
  install(TARGETS mdgint EXPORT autoqcGtoTargets)
endif()
install(EXPORT autoqcGtoTargets NAMESPACE autoqc:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
install(EXPORT autoqcCoreTargets NAMESPACE autoqc:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
install(EXPORT autoqcNativeTargets NAMESPACE autoqc:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/autoqcConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/autoqcConfigVersion.cmake cmake/AutoqcNative.cmake
  cmake/AutoqcBasis.cmake cmake/FindLibintx.cmake cmake/AutoqcNumerics.cmake
  cmake/AutoqcMixingLBFGS.cmake cmake/AutoqcOpenTrustRegion.cmake cmake/AutoqcOpenOrbitalOptimizer.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)

# Identifies source/configuration content; not an ABI compatibility claim.
set(autoqc_header_hashes)
set(autoqc_sdk_sources ${autoqc_utils_headers} ${autoqc_mol_headers} ${autoqc_scf_headers} ${autoqc_orbitals_headers} ${autoqc_ao2mo_headers} src/ao2mo.hpp
  src/hamiltonian.hpp src/wavefunction.hpp src/spaces.hpp src/method.hpp
  cmake/AutoqcPrecompile.cmake.in
  tools/basis_codegen.cpp cmake/AutoqcBasis.cmake cmake/AutoqcLibcint.cmake
  cmake/FindLibintx.cmake cmake/AutoqcNumerics.cmake cmake/AutoqcMixingLBFGS.cmake cmake/AutoqcOpenTrustRegion.cmake cmake/AutoqcOpenOrbitalOptimizer.cmake cmake/AutoqcKramers.cmake)
if(AUTOQC_RUNTIME_SIMD)
  list(APPEND autoqc_sdk_sources cmake/IsolateSimd.cmake)
endif()
if(AUTOQC_BUILD_SDK)
  list(APPEND autoqc_sdk_sources src/mol/mole_builder.hpp src/mol/atomic.hpp
    src/mol/basis_catalog.hpp src/main.cpp cmake/autoqc-driver.conf.in)
endif()
foreach(header IN LISTS autoqc_sdk_sources)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${header})
  file(SHA256 ${CMAKE_CURRENT_SOURCE_DIR}/${header} autoqc_header_sha256)
  list(APPEND autoqc_header_hashes ${autoqc_header_sha256})
endforeach()
string(SHA256 autoqc_sdk_fingerprint
  "${PROJECT_VERSION};precompiled-scf-${AUTOQC_BUILD_PRECOMPILED_SCF};pch-${AUTOQC_BUILD_PCH};xsimd-${xsimd_VERSION};runtime-simd-${AUTOQC_RUNTIME_SIMD};zquatev-${AUTOQC_ENABLE_ZQUATEV}-1c9249f554fc749e27ed510bf54e168db6d0277b;autodiff-${AUTOQC_ENABLE_AUTODIFF}-${autoqc_enzyme_hash};${autoqc_header_hashes};${CMAKE_CXX_COMPILER};${CMAKE_CXX_COMPILER_VERSION};${CMAKE_CXX_COMPILER_TARGET};${CMAKE_CXX_STANDARD};${CMAKE_CXX_FLAGS};${CMAKE_CXX_FLAGS_DEBUG};${CMAKE_CXX_FLAGS_RELEASE};${CMAKE_CXX_FLAGS_RELWITHDEBINFO};${CMAKE_SHARED_LINKER_FLAGS};${CMAKE_EXE_LINKER_FLAGS};${CMAKE_SYSTEM_NAME};${CMAKE_SYSTEM_PROCESSOR};${AUTOQC_BUILD_SDK};${AUTOQC_BUILD_CLI};${CMAKE_BUILD_TYPE};${AUTOQC_THREAD_BACKEND};${AUTOQC_ENABLE_MPI};${AUTOQC_ENABLE_STORAGE};${AUTOQC_REQUIRE_PARALLEL_HDF5};${HDF5_IS_PARALLEL};${AUTOQC_ENABLE_NUMERICS};${AUTOQC_NUMERICS_BACKEND};${autoqc_numerics_version};${AUTOQC_ENABLE_LIBCINT};${autoqc_libcint_hash};${AUTOQC_LIBCINT_ISA};${AUTOQC_ENABLE_MD};${autoqc_md_hash};${AUTOQC_MD_ISA};${MDGINT_BLAS_BACKEND};${autoqc_md_blas_version};${AUTOQC_ENABLE_LIBINTX};${Libintx_FINGERPRINT};${AUTOQC_LIBINTX_ISA};${AUTOQC_GTO_BACKEND};${AUTOQC_ENABLE_LIBINT2};${autoqc_libint2_hash};${AUTOQC_OPENBLAS_HAS_CONCURRENT_CALLS};${HDF5_VERSION};${MPI_CXX_VERSION}")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/autoqc-build-info.txt
  "autoqc=${PROJECT_VERSION}\nfingerprint=${autoqc_sdk_fingerprint}\nsimd=xsimd\nxsimd_version=${xsimd_VERSION}\nruntime_simd=${AUTOQC_RUNTIME_SIMD}\nzquatev=${AUTOQC_ENABLE_ZQUATEV}\nzquatev_revision=1c9249f554fc749e27ed510bf54e168db6d0277b\nautodiff=${AUTOQC_ENABLE_AUTODIFF}\nenzyme_plugin_sha256=${autoqc_enzyme_hash}\nallocator=System, explicit Allocator value API\ncompiler=${CMAKE_CXX_COMPILER}\ncompiler_version=${CMAKE_CXX_COMPILER_VERSION}\nbuild_type=${CMAKE_BUILD_TYPE}\nthread_backend=${AUTOQC_THREAD_BACKEND}\nmpi=${AUTOQC_ENABLE_MPI}\nhdf5=${AUTOQC_ENABLE_STORAGE}\nnumerics=${AUTOQC_ENABLE_NUMERICS}\nnumerics_backend=${AUTOQC_NUMERICS_BACKEND}\nnumerics_version=${autoqc_numerics_version}\nopenblas_concurrent_query=${AUTOQC_OPENBLAS_HAS_CONCURRENT_CALLS}\nhdf5_version=${HDF5_VERSION}\nhdf5_parallel=${HDF5_IS_PARALLEL}\nrequire_parallel_hdf5=${AUTOQC_REQUIRE_PARALLEL_HDF5}\nlibcint=${AUTOQC_ENABLE_LIBCINT}\nlibcint_revision=${autoqc_libcint_revision}\nlibcint_source_config_sha256=${autoqc_libcint_hash}\nlibcint_isa=${AUTOQC_LIBCINT_ISA}\nmpi_standard_version=${MPI_CXX_VERSION}\n")
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/autoqc-build-info.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc)

configure_file(cmake/AutoqcPrecompile.cmake.in AutoqcPrecompile.cmake @ONLY)
if(AUTOQC_BUILD_PCH OR AUTOQC_BUILD_PRECOMPILED_SCF)
  install(CODE "include(\"${PROJECT_BINARY_DIR}/AutoqcPrecompile.cmake\")
autoqc_install_precompile(\"\${CMAKE_INSTALL_PREFIX}\")")
endif()

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(unit_test)
endif()
