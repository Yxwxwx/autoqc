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
option(AUTOQC_ENABLE_BLOCK2 "Enable the optional native block2 DMRG component" OFF)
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
set(autoqc_mp_autodiff_available OFF)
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
  target_compile_definitions(autoqc_autodiff PRIVATE AUTOQC_AUTODIFF_COMPILE=1 AUTOQC_ENZYME_COMPILE=1)
  add_library(autoqc::autodiff ALIAS autoqc_autodiff)
  set_target_properties(autoqc_autodiff PROPERTIES
    EXPORT_NAME autodiff POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(autoqc_autodiff PUBLIC autoqc::core)
  target_compile_options(autoqc_autodiff PRIVATE
    "-fpass-plugin=${AUTOQC_ENZYME_PLUGIN}" -Xclang=-load
    "-Xclang=${AUTOQC_ENZYME_PLUGIN}" -mllvm=-enzyme-fast-math=false -ffp-contract=off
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
if(NOT CMAKE_CROSSCOMPILING)
  add_executable(autoqc_wick_codegen tools/wick_codegen.cpp)
  add_executable(autoqc::wick_codegen ALIAS autoqc_wick_codegen)
  set_target_properties(autoqc_wick_codegen PROPERTIES EXPORT_NAME wick_codegen)
  target_link_libraries(autoqc_wick_codegen PRIVATE autoqc::core)
  install(TARGETS autoqc_wick_codegen EXPORT autoqcCoreTargets)
elseif(AUTOQC_WICK_CODEGEN)
  add_executable(autoqc_wick_codegen IMPORTED)
  set_target_properties(autoqc_wick_codegen PROPERTIES IMPORTED_LOCATION "${AUTOQC_WICK_CODEGEN}")
elseif(AUTOQC_BUILD_SDK)
  message(FATAL_ERROR "SDK factor generation requires AUTOQC_WICK_CODEGEN built for the host")
endif()
if(TARGET autoqc_wick_codegen)
  set(autoqc_factors_generated "${PROJECT_BINARY_DIR}/generated/autoqc/wick_factors.hpp")
  add_custom_command(OUTPUT "${autoqc_factors_generated}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/autoqc"
    COMMAND $<TARGET_FILE:autoqc_wick_codegen> --factors "${autoqc_factors_generated}.pending"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${autoqc_factors_generated}.pending" "${autoqc_factors_generated}"
    BYPRODUCTS "${autoqc_factors_generated}.pending"
    DEPENDS autoqc_wick_codegen src/wick/graph.hpp src/wick/codegen.hpp
    VERBATIM)
  add_custom_target(autoqc_factor_kernels ALL DEPENDS "${autoqc_factors_generated}")
  install(FILES "${autoqc_factors_generated}" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/autoqc)
  set(autoqc_mp2_generated "${PROJECT_BINARY_DIR}/generated/mp/kernels.hpp")
  set(autoqc_cc_generated "${PROJECT_BINARY_DIR}/generated/cc/kernels.hpp")
  set(autoqc_orbital_generated "${PROJECT_BINARY_DIR}/generated/wick/orbital_kernels.hpp")
  add_custom_command(OUTPUT "${autoqc_mp2_generated}" "${autoqc_cc_generated}" "${autoqc_orbital_generated}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/mp"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/cc"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/wick"
    COMMAND $<TARGET_FILE:autoqc_wick_codegen> "${autoqc_mp2_generated}.pending" "${autoqc_cc_generated}.pending" "${autoqc_orbital_generated}.pending"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${autoqc_mp2_generated}.pending" "${autoqc_mp2_generated}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${autoqc_cc_generated}.pending" "${autoqc_cc_generated}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${autoqc_orbital_generated}.pending" "${autoqc_orbital_generated}"
    BYPRODUCTS "${autoqc_mp2_generated}.pending" "${autoqc_cc_generated}.pending" "${autoqc_orbital_generated}.pending"
    DEPENDS autoqc_wick_codegen src/cc/equations.hpp src/mp/equations.hpp src/wick/wick.hpp
      src/wick/graph.hpp src/wick/scalar.hpp src/wick/codegen.hpp src/wick/orbital_equations.hpp
    VERBATIM)
  add_custom_target(autoqc_mp2_kernels DEPENDS "${autoqc_mp2_generated}" "${autoqc_cc_generated}" "${autoqc_orbital_generated}")
  set(autoqc_mp_series_generated "${PROJECT_BINARY_DIR}/generated/mp/series_kernels.hpp")
  set(autoqc_mp_fitted_generated "${PROJECT_BINARY_DIR}/generated/mp/fitted_kernels.hpp")
  set(autoqc_mp_series_order 6)
  add_custom_command(OUTPUT "${autoqc_mp_series_generated}" "${autoqc_mp_fitted_generated}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/mp"
    COMMAND $<TARGET_FILE:autoqc_wick_codegen> --mp-order ${autoqc_mp_series_order} MPGenerated "${autoqc_mp_series_generated}"
    COMMAND $<TARGET_FILE:autoqc_wick_codegen> --mp-factor-order ${autoqc_mp_series_order} MPFitted "${autoqc_mp_fitted_generated}"
    DEPENDS autoqc_wick_codegen src/mp/equations.hpp src/cc/equations.hpp src/wick/codegen.hpp
    VERBATIM)
  add_custom_target(autoqc_mp_series_kernels DEPENDS "${autoqc_mp_series_generated}" "${autoqc_mp_fitted_generated}")
  set(autoqc_cc_hierarchy_generated "${PROJECT_BINARY_DIR}/generated/cc/ccsdt.hpp")
  add_custom_command(OUTPUT "${autoqc_cc_hierarchy_generated}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/cc"
    COMMAND $<TARGET_FILE:autoqc_wick_codegen> --cc-ranks 1,2,3 CanonicalCCSDT "${autoqc_cc_hierarchy_generated}"
    DEPENDS autoqc_wick_codegen src/cc/equations.hpp src/wick/codegen.hpp
    VERBATIM)
  set(autoqc_psa_generated)
  set(autoqc_cc_quadruples_generated "${PROJECT_BINARY_DIR}/generated/cc/ccsdtq.hpp")
  add_custom_command(OUTPUT "${autoqc_cc_quadruples_generated}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/cc"
    COMMAND $<TARGET_FILE:autoqc_wick_codegen> --cc-tile-ranks 1,2,3,4 CanonicalCCSDTQ "${autoqc_cc_quadruples_generated}"
    DEPENDS autoqc_wick_codegen src/cc/equations.hpp src/wick/codegen.hpp
    VERBATIM)
  foreach(rank RANGE 1 4)
    set(header "${PROJECT_BINARY_DIR}/generated/cc/psa${rank}.hpp")
    add_custom_command(OUTPUT "${header}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/cc"
      COMMAND $<TARGET_FILE:autoqc_wick_codegen> --psa-rank ${rank} PSARank${rank} "${header}"
      DEPENDS autoqc_wick_codegen src/cc/coupling.hpp src/cc/equations.hpp
      VERBATIM)
    list(APPEND autoqc_psa_generated "${header}")
  endforeach()
  add_custom_target(autoqc_cc_hierarchy_kernels
    DEPENDS "${autoqc_cc_hierarchy_generated}" "${autoqc_cc_quadruples_generated}" ${autoqc_psa_generated})
  set(autoqc_icmr_generated)
  set(autoqc_icmr_manifests)
  foreach(suite nevpt2 caspt2 mrcisd)
    set(icmr_header "${PROJECT_BINARY_DIR}/generated/ic/${suite}_kernels.hpp")
    set(icmr_manifest "${PROJECT_BINARY_DIR}/generated/ic/${suite}_manifest.txt")
    add_custom_command(OUTPUT "${icmr_header}" "${icmr_manifest}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/ic"
      COMMAND $<TARGET_FILE:autoqc_wick_codegen> --icmr ${suite} "${icmr_header}" "${icmr_manifest}"
      DEPENDS autoqc_wick_codegen src/wick/multireference.hpp src/ic/spaces.hpp
        src/ic/equations.hpp src/wick/codegen.hpp src/wick/optimize.hpp src/wick/graph.hpp
      VERBATIM)
    list(APPEND autoqc_icmr_generated "${icmr_header}")
    list(APPEND autoqc_icmr_manifests "${icmr_manifest}")
  endforeach()
  set(autoqc_icmr_combined_manifest "${PROJECT_BINARY_DIR}/generated/ic/icmr_manifest.txt")
  add_custom_command(OUTPUT "${autoqc_icmr_combined_manifest}"
    COMMAND ${CMAKE_COMMAND} -E cat ${autoqc_icmr_manifests} > "${autoqc_icmr_combined_manifest}"
    DEPENDS ${autoqc_icmr_manifests}
    VERBATIM)
  add_custom_target(autoqc_icmr_kernels
    DEPENDS ${autoqc_icmr_generated} "${autoqc_icmr_combined_manifest}")
  if(AUTOQC_ENABLE_AUTODIFF)
    set_source_files_properties(src/mp/response.hpp PROPERTIES LANGUAGE CXX HEADER_FILE_ONLY FALSE)
    add_library(autoqc_mp_autodiff STATIC src/mp/response.hpp)
    add_library(autoqc::mp_autodiff ALIAS autoqc_mp_autodiff)
    set_target_properties(autoqc_mp_autodiff PROPERTIES
      EXPORT_NAME mp_autodiff POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(autoqc_mp_autodiff PRIVATE AUTOQC_MP_AUTODIFF_COMPILE=1
      AUTOQC_FINITE_KERNELS_COMPILE=1 AUTOQC_ENZYME_COMPILE=1)
    target_compile_options(autoqc_mp_autodiff PRIVATE
      "-fpass-plugin=${AUTOQC_ENZYME_PLUGIN}" -Xclang=-load
      "-Xclang=${AUTOQC_ENZYME_PLUGIN}" -mllvm=-enzyme-fast-math=false -ffp-contract=off
      -Wall -Wextra -Wpedantic -Werror)
    target_link_libraries(autoqc_mp_autodiff PUBLIC autoqc::autodiff)
    target_include_directories(autoqc_mp_autodiff PRIVATE "${PROJECT_BINARY_DIR}/generated")
    add_dependencies(autoqc_mp_autodiff autoqc_mp2_kernels autoqc_factor_kernels)
    install(TARGETS autoqc_mp_autodiff EXPORT autoqcCoreTargets)
    set(autoqc_mp_autodiff_available ON)
  endif()
endif()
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
  set(autoqc_autoaux_header "${PROJECT_BINARY_DIR}/generated/mol/autoaux_data.hpp")
  set(autoqc_catalog_manifest "${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/autoqc/basis/catalog.json")
  set(autoqc_catalog_names)
  set(autoqc_payload_dir "${PROJECT_BINARY_DIR}/generated/mol/payloads")
  set(autoqc_basis_objects)
  foreach(input IN LISTS autoqc_catalog_inputs)
    get_filename_component(name "${input}" NAME)
    string(APPEND autoqc_catalog_names "${name}\n")
    list(LENGTH autoqc_basis_objects index)
    list(APPEND autoqc_basis_objects "${autoqc_payload_dir}/${index}.cpp")
  endforeach()
  list(APPEND autoqc_basis_objects "${autoqc_payload_dir}/spinor.cpp" "${autoqc_payload_dir}/atomic.cpp")
  file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/catalog-inputs.txt" CONTENT "${autoqc_catalog_names}")
  add_custom_command(OUTPUT "${autoqc_catalog_header}" "${autoqc_catalog_manifest}" "${autoqc_autoaux_header}"
    BYPRODUCTS ${autoqc_basis_objects}
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${PROJECT_SOURCE_DIR}/basis"
      "${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/autoqc/basis"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${autoqc_payload_dir}"
    COMMAND ${autoqc_catalog_command} --catalog "${PROJECT_BINARY_DIR}/catalog-inputs.txt"
      "${PROJECT_SOURCE_DIR}/basis" "${autoqc_catalog_header}" "${autoqc_catalog_manifest}" "${autoqc_autoaux_header}" "${autoqc_payload_dir}"
    DEPENDS ${autoqc_catalog_generator} ${autoqc_catalog_inputs} "${PROJECT_BINARY_DIR}/catalog-inputs.txt"
    VERBATIM)
  add_custom_target(autoqc_catalog DEPENDS "${autoqc_catalog_header}" "${autoqc_catalog_manifest}" "${autoqc_autoaux_header}")
  # One archive member per version, so a literal links only the selected data.
  add_library(autoqc_basis_payloads STATIC ${autoqc_basis_objects})
  add_dependencies(autoqc_basis_payloads autoqc_catalog)
  set_target_properties(autoqc_basis_payloads PROPERTIES EXPORT_NAME basis_payloads POSITION_INDEPENDENT_CODE ON UNITY_BUILD OFF)
  target_precompile_headers(autoqc_basis_payloads PRIVATE <mol/basis.hpp>)
  target_link_libraries(autoqc_basis_payloads PRIVATE autoqc::basis)
  target_compile_definitions(autoqc_basis_payloads PUBLIC AUTOQC_SDK_ANGULAR=1)
  install(TARGETS autoqc_basis_payloads EXPORT autoqcCoreTargets)
  add_library(autoqc_sdk INTERFACE)
  add_library(autoqc::sdk ALIAS autoqc_sdk)
  set_target_properties(autoqc_sdk PROPERTIES EXPORT_NAME sdk)
  add_dependencies(autoqc_sdk autoqc_catalog)
  if(TARGET autoqc_mp2_kernels)
    add_dependencies(autoqc_sdk autoqc_mp2_kernels autoqc_factor_kernels)

    add_dependencies(autoqc_sdk autoqc_mp_series_kernels)
    set(mp_distributed_recipes "${PROJECT_BINARY_DIR}/generated/mp/distributed_kernels.hpp")
    add_custom_command(OUTPUT "${mp_distributed_recipes}" "${mp_distributed_recipes}.cpp"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/mp"
      COMMAND $<TARGET_FILE:autoqc_wick_codegen> --mp-compact-order
        ${autoqc_mp_series_order} MPDistributed "${mp_distributed_recipes}" --split
      DEPENDS autoqc_wick_codegen src/mp/equations.hpp src/cc/equations.hpp src/wick/codegen.hpp
      VERBATIM)
    add_library(autoqc_mp_distributed_recipes STATIC "${mp_distributed_recipes}.cpp")
    set_target_properties(autoqc_mp_distributed_recipes PROPERTIES
      EXPORT_NAME mp_distributed_recipes POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(autoqc_mp_distributed_recipes PRIVATE autoqc::core)
    add_dependencies(autoqc_sdk autoqc_mp_distributed_recipes)
    target_link_libraries(autoqc_sdk INTERFACE autoqc_mp_distributed_recipes)
    install(TARGETS autoqc_mp_distributed_recipes EXPORT autoqcCoreTargets)
    install(FILES "${mp_distributed_recipes}" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mp)
    function(autoqc_cc_distributed_recipe output ranks symbol)
      add_custom_command(OUTPUT "${output}" "${output}.cpp"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/cc"
        COMMAND $<TARGET_FILE:autoqc_wick_codegen> --cc-compact-tile-ranks
          "${ranks}" "${symbol}" "${output}" --split
        DEPENDS autoqc_wick_codegen src/cc/equations.hpp src/wick/codegen.hpp
        VERBATIM)
    endfunction()
    set(cc_distributed_recipes "${PROJECT_BINARY_DIR}/generated/cc/distributed_kernels.hpp")
    set(cc_distributed_quadruples "${PROJECT_BINARY_DIR}/generated/cc/distributed_quadruples.hpp")
    autoqc_cc_distributed_recipe("${cc_distributed_recipes}" "1,2,3" CCDistributed)
    autoqc_cc_distributed_recipe("${cc_distributed_quadruples}" "1,2,3,4" CCDistributedQuadruples)
    add_library(autoqc_cc_distributed_recipes STATIC "${cc_distributed_recipes}.cpp"
      "${cc_distributed_quadruples}.cpp")
    set_target_properties(autoqc_cc_distributed_recipes PROPERTIES
      EXPORT_NAME cc_distributed_recipes POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(autoqc_cc_distributed_recipes PRIVATE autoqc::core)
    add_dependencies(autoqc_sdk autoqc_cc_distributed_recipes)
    target_link_libraries(autoqc_sdk INTERFACE autoqc_cc_distributed_recipes)
    install(TARGETS autoqc_cc_distributed_recipes EXPORT autoqcCoreTargets)
    install(FILES "${cc_distributed_recipes}" "${cc_distributed_quadruples}"
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/cc)
    add_dependencies(autoqc_sdk autoqc_cc_hierarchy_kernels)
    add_dependencies(autoqc_sdk autoqc_icmr_kernels)
    install(FILES ${autoqc_icmr_generated} "${autoqc_icmr_combined_manifest}"
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/ic)
    install(FILES "${autoqc_cc_hierarchy_generated}" "${autoqc_cc_quadruples_generated}" ${autoqc_psa_generated}
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/cc)
    install(FILES "${autoqc_mp2_generated}" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mp)
    install(FILES "${autoqc_mp_series_generated}" "${autoqc_mp_fitted_generated}" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mp)
    install(FILES "${autoqc_cc_generated}" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/cc)
    install(FILES "${autoqc_orbital_generated}" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/wick)
  endif()
  target_link_libraries(autoqc_sdk INTERFACE autoqc::mole autoqc_basis_payloads Threads::Threads)
  if(TARGET autoqc_mp_autodiff)
    target_link_libraries(autoqc_sdk INTERFACE autoqc::mp_autodiff)
  elseif(AUTOQC_ENABLE_AUTODIFF)
    target_link_libraries(autoqc_sdk INTERFACE autoqc::autodiff)
  endif()
  target_include_directories(autoqc_sdk INTERFACE $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/generated>)
  file(RELATIVE_PATH autoqc_basis_from_header "/${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mol"
    "/${CMAKE_INSTALL_DATADIR}/autoqc/basis/")
  target_compile_definitions(autoqc_sdk INTERFACE
    $<BUILD_INTERFACE:AUTOQC_BASIS_FROM_HEADER="../../basis/">
    $<INSTALL_INTERFACE:AUTOQC_BASIS_FROM_HEADER="${autoqc_basis_from_header}/">)
  install(TARGETS autoqc_sdk EXPORT autoqcCoreTargets)
  install(FILES src/mol/mole_builder.hpp src/mol/atomic.hpp src/mol/auxiliary.hpp src/mol/autoaux.hpp src/mol/basis_catalog.hpp "${autoqc_catalog_header}" "${autoqc_autoaux_header}"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mol)
  install(FILES src/df.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc)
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
  add_executable(autoqc_mole_example examples/01_mole_constexpr.cpp)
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
if(AUTOQC_ENABLE_BLOCK2)
  if(NOT AUTOQC_ENABLE_NUMERICS)
    message(FATAL_ERROR "The block2 DMRG component requires native numerics")
  endif()
  find_package(block2 CONFIG REQUIRED)
  get_target_property(autoqc_block2_flags block2::block2 INTERFACE_COMPILE_OPTIONS)
  foreach(flag _USE_DMRG _USE_SU2SZ _USE_SG _USE_COMPLEX)
    if(NOT "-D${flag}" IN_LIST autoqc_block2_flags)
      message(FATAL_ERROR "block2::block2 is missing ${flag}")
    endif()
  endforeach()
  if((AUTOQC_ENABLE_MPI AND NOT "-D_HAS_MPI" IN_LIST autoqc_block2_flags) OR
     (NOT AUTOQC_ENABLE_MPI AND "-D_HAS_MPI" IN_LIST autoqc_block2_flags))
    message(FATAL_ERROR "The block2 and AutoQC MPI build options must agree")
  endif()
  add_library(autoqc_dmrg INTERFACE)
  add_library(autoqc::dmrg ALIAS autoqc_dmrg)
  set_target_properties(autoqc_dmrg PROPERTIES EXPORT_NAME dmrg)
  target_include_directories(autoqc_dmrg SYSTEM INTERFACE
    $<BUILD_INTERFACE:${block2_INCLUDE_DIR}>)
  target_compile_definitions(autoqc_dmrg INTERFACE AUTOQC_USE_BLOCK2=1 _USE_GLOBAL_VARIABLE)
  target_link_libraries(autoqc_dmrg INTERFACE autoqc::core autoqc::native block2::block2)
  install(TARGETS autoqc_dmrg EXPORT autoqcDMRGTargets)
  install(EXPORT autoqcDMRGTargets NAMESPACE autoqc::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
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
if(TARGET autoqc_factor_kernels)
  add_dependencies(autoqc_gto autoqc_factor_kernels)
  target_include_directories(autoqc_gto INTERFACE $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/generated>)
endif()
find_package(Threads REQUIRED)
target_link_libraries(autoqc_gto INTERFACE Threads::Threads)
set(AUTOQC_GTO_BACKEND "Md" CACHE STRING "Compile-time default GTO provider: None, Libcint, Libint2, Libintx, Md")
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
if(AUTOQC_BUILD_PCH OR (TARGET autoqc_basis_payloads AND CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
  # Cluster nodes may package identical headers with different timestamps.
  include(CheckCXXCompilerFlag)
  set(autoqc_pch_validation -fpch-validate-input-files-content)
  check_cxx_compiler_flag("${autoqc_pch_validation}" AUTOQC_HAS_PCH_CONTENT_VALIDATION)
  if(NOT AUTOQC_HAS_PCH_CONTENT_VALIDATION)
    unset(autoqc_pch_validation)
  elseif(TARGET autoqc_basis_payloads)
    target_compile_options(autoqc_basis_payloads PRIVATE "${autoqc_pch_validation}")
  endif()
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
  src/utils/allocator.hpp src/utils/cast.hpp src/utils/ndarray.hpp src/utils/einsum.hpp
  src/utils/combinatorics.hpp src/utils/symmetry.hpp src/utils/point_group.hpp src/utils/double_group.hpp src/utils/group_action.hpp src/utils/symmetry_basis.hpp src/utils/ga.hpp src/utils/blas.hpp src/utils/simd.hpp
  src/utils/timer.hpp src/utils/resources.hpp src/utils/solver.hpp
  src/utils/orthogonalization.hpp src/utils/linear_solver.hpp src/utils/ga_solver.hpp src/utils/linear_solver_storage.hpp
  src/utils/eigensolver.hpp src/utils/eigensolver_storage.hpp src/utils/ga_space.hpp src/utils/kramers.hpp src/utils/mixing.hpp src/utils/mixing_storage.hpp src/utils/mixing_lbfgs.hpp src/utils/newton.hpp
  src/utils/msg.hpp
  src/utils/autodiff.hpp
  src/utils/einsum_response.hpp
  src/utils/lapack.hpp src/utils/memory_plan.hpp src/utils/threading.hpp src/utils/parallel.hpp src/utils/affinity.hpp
  src/utils/storage.hpp src/utils/scratch.hpp src/utils/checkpoint.hpp)
set(autoqc_mol_headers
  src/mol/df.hpp src/mol/md_df.hpp src/mol/cholesky.hpp src/mol/basis.hpp src/mol/mole.hpp src/mol/system.hpp src/mol/symmetry.hpp src/mol/mole_io.hpp src/mol/potential.hpp src/mol/sap.hpp src/mol/gto.hpp src/mol/gto_types.hpp src/mol/gto_backend.hpp)
if(AUTOQC_BUILD_SDK)
  list(APPEND autoqc_mol_headers src/mol/selection.hpp)
endif()
install(FILES ${autoqc_utils_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/utils)
set(autoqc_wick_headers src/wick/optimize.hpp src/wick/program.hpp src/wick/distributed.hpp src/wick/distributed_program.hpp src/wick/packed.hpp src/wick/contraction.hpp src/wick/scalar.hpp src/wick/wick.hpp src/wick/graph.hpp src/wick/codegen.hpp src/wick/reference.hpp src/wick/integrals.hpp src/wick/orbital.hpp src/wick/orbital_equations.hpp src/wick/oo.hpp src/wick/multireference.hpp)
install(FILES ${autoqc_wick_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/wick)
set(autoqc_ic_headers src/ic/active_space.hpp src/ic/iteration.hpp src/ic/driver.hpp src/ic/effective.hpp src/ic/equations.hpp
  src/ic/dmrg_reference.hpp src/ic/integrals.hpp src/ic/metric.hpp src/ic/mps_integrals.hpp src/ic/reference.hpp src/ic/spaces.hpp)
if(TARGET autoqc_icmr_kernels)
  install(FILES ${autoqc_ic_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/ic)
  install(FILES src/mrci/external_integrals.hpp src/mrci/mps.hpp src/mrci/mps_checkpoint.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mrci)
  list(APPEND autoqc_ic_headers src/mrci/external_integrals.hpp src/mrci/mps.hpp src/mrci/mps_checkpoint.hpp)
  foreach(method caspt2 mrci nevpt2)
    install(FILES src/${method}/${method}.hpp
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/${method})
    list(APPEND autoqc_ic_headers src/${method}/${method}.hpp)
  endforeach()
  install(FILES src/nevpt2/plan.hpp src/nevpt2/mps_response.hpp src/nevpt2/uncontracted.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/nevpt2)
  list(APPEND autoqc_ic_headers src/nevpt2/plan.hpp src/nevpt2/mps_response.hpp src/nevpt2/uncontracted.hpp)
endif()
set(autoqc_cc_headers src/cc/quadruples.hpp src/cc/hierarchy_orbital.hpp src/cc/hierarchy.hpp src/cc/coupling.hpp src/cc/equations.hpp src/cc/cc.hpp src/cc/rocc.hpp src/cc/response.hpp src/cc/distributed_rocc.hpp src/cc/orbital.hpp src/cc/storage.hpp src/cc/checkpoint.hpp src/cc/distributed.hpp src/cc/distributed_ccsd.hpp src/cc/distributed_uccsd.hpp src/cc/distributed_hierarchy.hpp src/cc/distributed_coupling.hpp src/cc/distributed_psa.hpp src/cc/distributed_psa_response.hpp src/cc/uccsd_storage.hpp src/cc/molecular_distributed.hpp src/cc/distributed_orbital.hpp src/cc/iteration.hpp)
list(APPEND autoqc_cc_headers src/cc/iteration_storage.hpp)
install(FILES ${autoqc_cc_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/cc)
set(autoqc_mp_headers src/mp/equations.hpp src/mp/mp.hpp src/mp/distributed.hpp src/mp/distributed_response.hpp src/mp/distributed_series.hpp src/mp/molecular_distributed.hpp src/mp/series.hpp src/mp/response.hpp src/mp/orbital.hpp src/mp/series_orbital.hpp src/mp/checkpoint.hpp)
install(FILES ${autoqc_mp_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mp)
install(FILES src/hamiltonian.hpp src/wavefunction.hpp src/spaces.hpp src/method.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc)
set(autoqc_ci_headers src/ci/fcisolver.hpp src/ci/integrals.hpp src/ci/sigma.hpp src/ci/rdm.hpp
  src/ci/dmrg.hpp src/ci/dmrg_rdm.hpp src/ci/rdm_layout.hpp src/ci/casci.hpp src/ci/orbital_frame.hpp
  src/ci/dmrg_partner.hpp src/ci/dmrg_response.hpp src/ci/dmrg_mps_norm.hpp src/ci/dmrg_big_site.hpp src/ci/dmrg_occupation.hpp
  src/ci/space.hpp src/ci/abelian_space.hpp src/ci/relativistic.hpp src/ci/stp_space.hpp
  src/ci/stp_sigma.hpp src/ci/binsim.hpp src/ci/spinor_binsim.hpp src/ci/spatial_space.hpp src/ci/double_group_space.hpp
  src/ci/csf_space.hpp src/ci/csf_sigma.hpp src/ci/pair_storage.hpp
  src/ci/checkpoint.hpp src/ci/relativistic_eri.hpp)
install(FILES ${autoqc_ci_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/ci)
set(autoqc_mcscf_headers src/mcscf/active.hpp src/mcscf/checkpoint.hpp src/mcscf/integrals.hpp
  src/mcscf/mcscf.hpp src/mcscf/orbital.hpp src/mcscf/reference.hpp src/mcscf/root_overlap.hpp
  src/mcscf/states.hpp src/mcscf/superci.hpp src/mcscf/wmk.hpp src/mcscf/wmk_model.hpp)
install(FILES ${autoqc_mcscf_headers}
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mcscf)
install(FILES examples/README.md
  examples/01_mole_constexpr.cpp
  examples/02_scf_rhf_uhf_rohf_ghf.cpp
  examples/03_scf_symmetry.cpp
  examples/04_scf_relativistic.cpp
  examples/05_scf_custom_term.cpp
  examples/06_mp2_ccsd.cpp
  examples/07_casci_symmetry.cpp
  examples/08_casci_relativistic.cpp
  examples/09_casci_dmrg.cpp
  examples/10_mcscf_symmetry.cpp
  examples/11_mcscf_relativistic.cpp
  examples/22_orbital_preparation.cpp
  examples/23_orbital_preparation_rkb.cpp
  examples/24_prepared_mcscf.cpp
  DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/examples)
if(TARGET autoqc_icmr_kernels AND AUTOQC_GTO_BACKEND MATCHES "^(Md|Libcint)$")
  install(FILES examples/25_hbr_4c_nevpt2.cpp
    DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/examples)
endif()
if(TARGET autoqc_icmr_kernels AND AUTOQC_ENABLE_LIBCINT)
  install(FILES examples/12_mr_single_state.cpp
    examples/13_mr_multistate.cpp
    examples/14_mr_relativistic_nevpt2.cpp
    examples/15_mpi_hybrid.cpp
    DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/examples)
  if(AUTOQC_ENABLE_BLOCK2)
    install(FILES examples/16_mr_dmrg.cpp examples/17_mr_spinor_dmrg.cpp
      examples/18_mps_nevpt2.cpp examples/19_mps_spinor_nevpt2.cpp
      examples/20_bigsite_nevpt2.cpp examples/21_bigsite_spinor_nevpt2.cpp
      DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/examples)
  endif()
endif()
install(FILES ${autoqc_mol_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/mol)
set(autoqc_ao2mo_headers src/ao2mo/fitting.hpp src/ao2mo/factors.hpp src/ao2mo/plan.hpp src/ao2mo/kernels.hpp src/ao2mo/response.hpp src/ao2mo/distributed.hpp src/ao2mo/relativistic.hpp src/ao2mo/gto.hpp src/ao2mo/storage.hpp)
install(FILES src/ao2mo.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc)
install(FILES ${autoqc_ao2mo_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/ao2mo)
set(autoqc_scf_headers src/scf/openorbitaloptimizer.hpp src/scf/opentrustregion.hpp src/scf/x2csap.hpp src/scf/x2csnso.hpp src/scf/kdiis.hpp src/scf/qed_integrals.hpp src/scf/qed.hpp src/scf/x2cmp.hpp src/scf/x2ccorr.hpp src/scf/x2cmmf.hpp src/scf/x2chf.hpp src/scf/x2camf.hpp src/scf/atomic.hpp src/scf/rkb.hpp src/scf/krhf.hpp src/scf/iteration.hpp src/scf/guess.hpp src/scf/newton.hpp src/scf/response.hpp src/scf/soscf.hpp src/scf/x2c.hpp src/scf/jk.hpp src/scf/dirac.hpp src/scf/dhf.hpp src/scf/driver.hpp src/scf/rhf.hpp src/scf/uhf.hpp src/scf/rohf.hpp src/scf/ghf.hpp src/scf/checkpoint.hpp)
list(APPEND autoqc_scf_headers src/scf/product.hpp src/scf/functional.hpp src/scf/smh.hpp src/scf/reference.hpp src/scf/mean_field.hpp src/scf/composition.hpp src/scf/dirac_composition.hpp src/scf/symmetry.hpp src/scf/symmetry_state.hpp src/scf/symmetry_orbitals.hpp src/scf/collective.hpp)
list(APPEND autoqc_scf_headers src/scf/atomic_fock.hpp src/scf/atomic_radial.hpp
  src/scf/precompiled.hpp)
install(FILES ${autoqc_scf_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/scf)
set(autoqc_orbitals_headers src/orbitals/uno.hpp src/orbitals/projection.hpp
  src/orbitals/avas.hpp src/orbitals/pm.hpp)
if(AUTOQC_BUILD_SDK)
  list(APPEND autoqc_orbitals_headers src/orbitals/atomic.hpp src/orbitals/prepared.hpp)
endif()
install(FILES ${autoqc_orbitals_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/autoqc/orbitals)
install(FILES LICENSE docs/wick_qc.LICENSE docs/xsimd.LICENSE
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
  cmake/AutoqcBasis.cmake cmake/AutoqcWick.cmake cmake/FindLibintx.cmake cmake/AutoqcNumerics.cmake
  cmake/AutoqcMixingLBFGS.cmake cmake/AutoqcOpenTrustRegion.cmake cmake/AutoqcOpenOrbitalOptimizer.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)

# Identifies source/configuration content; not an ABI compatibility claim.
set(autoqc_header_hashes)
set(autoqc_sdk_sources ${autoqc_utils_headers} ${autoqc_mol_headers} ${autoqc_scf_headers} ${autoqc_orbitals_headers} ${autoqc_ao2mo_headers} ${autoqc_wick_headers} ${autoqc_ic_headers} ${autoqc_mp_headers} ${autoqc_cc_headers} src/ao2mo.hpp
  ${autoqc_ci_headers} ${autoqc_mcscf_headers}
  src/hamiltonian.hpp src/wavefunction.hpp src/spaces.hpp src/method.hpp
  cmake/AutoqcPrecompile.cmake.in cmake/autoqcConfig.cmake.in
  tools/basis_codegen.cpp tools/wick_codegen.cpp cmake/AutoqcBasis.cmake cmake/AutoqcWick.cmake cmake/AutoqcLibcint.cmake
  cmake/FindLibintx.cmake cmake/AutoqcNumerics.cmake cmake/AutoqcMixingLBFGS.cmake cmake/AutoqcOpenTrustRegion.cmake cmake/AutoqcOpenOrbitalOptimizer.cmake cmake/AutoqcKramers.cmake)
if(AUTOQC_RUNTIME_SIMD)
  list(APPEND autoqc_sdk_sources cmake/IsolateSimd.cmake)
endif()
if(AUTOQC_BUILD_SDK)
  list(APPEND autoqc_sdk_sources src/mol/mole_builder.hpp src/mol/atomic.hpp src/mol/auxiliary.hpp src/mol/autoaux.hpp src/df.hpp
    src/mol/basis_catalog.hpp src/main.cpp cmake/autoqc-driver.conf.in)
endif()
foreach(header IN LISTS autoqc_sdk_sources)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${header})
  file(SHA256 ${CMAKE_CURRENT_SOURCE_DIR}/${header} autoqc_header_sha256)
  list(APPEND autoqc_header_hashes ${autoqc_header_sha256})
endforeach()
string(SHA256 autoqc_sdk_fingerprint
  "${PROJECT_VERSION};mp-series-${autoqc_mp_series_order};precompiled-scf-${AUTOQC_BUILD_PRECOMPILED_SCF};pch-${AUTOQC_BUILD_PCH};xsimd-${xsimd_VERSION};runtime-simd-${AUTOQC_RUNTIME_SIMD};zquatev-${AUTOQC_ENABLE_ZQUATEV}-1c9249f554fc749e27ed510bf54e168db6d0277b;autodiff-${AUTOQC_ENABLE_AUTODIFF}-${autoqc_enzyme_hash}-strict-fp;mp2-autodiff-${autoqc_mp_autodiff_available};${autoqc_header_hashes};${CMAKE_CXX_COMPILER};${CMAKE_CXX_COMPILER_VERSION};${CMAKE_CXX_COMPILER_TARGET};${CMAKE_CXX_STANDARD};${CMAKE_CXX_FLAGS};${CMAKE_CXX_FLAGS_DEBUG};${CMAKE_CXX_FLAGS_RELEASE};${CMAKE_CXX_FLAGS_RELWITHDEBINFO};${CMAKE_SHARED_LINKER_FLAGS};${CMAKE_EXE_LINKER_FLAGS};${CMAKE_SYSTEM_NAME};${CMAKE_SYSTEM_PROCESSOR};${AUTOQC_BUILD_SDK};${AUTOQC_BUILD_CLI};${CMAKE_BUILD_TYPE};${AUTOQC_THREAD_BACKEND};${AUTOQC_ENABLE_MPI};${AUTOQC_ENABLE_STORAGE};${AUTOQC_REQUIRE_PARALLEL_HDF5};${HDF5_IS_PARALLEL};${AUTOQC_ENABLE_NUMERICS};${AUTOQC_NUMERICS_BACKEND};${autoqc_numerics_version};${AUTOQC_ENABLE_LIBCINT};${autoqc_libcint_hash};${AUTOQC_LIBCINT_ISA};${AUTOQC_ENABLE_MD};${autoqc_md_hash};${AUTOQC_MD_ISA};${MDGINT_BLAS_BACKEND};${autoqc_md_blas_version};${AUTOQC_ENABLE_LIBINTX};${Libintx_FINGERPRINT};${AUTOQC_LIBINTX_ISA};${AUTOQC_GTO_BACKEND};${AUTOQC_ENABLE_LIBINT2};${autoqc_libint2_hash};${AUTOQC_OPENBLAS_HAS_CONCURRENT_CALLS};${HDF5_VERSION};${MPI_CXX_VERSION}")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/autoqc-build-info.txt
  "autoqc=${PROJECT_VERSION}\nfingerprint=${autoqc_sdk_fingerprint}\nsimd=xsimd\nxsimd_version=${xsimd_VERSION}\nruntime_simd=${AUTOQC_RUNTIME_SIMD}\nzquatev=${AUTOQC_ENABLE_ZQUATEV}\nzquatev_revision=1c9249f554fc749e27ed510bf54e168db6d0277b\nautodiff=${AUTOQC_ENABLE_AUTODIFF}\nmp2_autodiff=${autoqc_mp_autodiff_available}\nenzyme_plugin_sha256=${autoqc_enzyme_hash}\nenzyme_fast_math=OFF\nallocator=System, explicit Allocator value API\ncompiler=${CMAKE_CXX_COMPILER}\ncompiler_version=${CMAKE_CXX_COMPILER_VERSION}\nbuild_type=${CMAKE_BUILD_TYPE}\nthread_backend=${AUTOQC_THREAD_BACKEND}\nmpi=${AUTOQC_ENABLE_MPI}\nhdf5=${AUTOQC_ENABLE_STORAGE}\nnumerics=${AUTOQC_ENABLE_NUMERICS}\nnumerics_backend=${AUTOQC_NUMERICS_BACKEND}\nnumerics_version=${autoqc_numerics_version}\nopenblas_concurrent_query=${AUTOQC_OPENBLAS_HAS_CONCURRENT_CALLS}\nhdf5_version=${HDF5_VERSION}\nhdf5_parallel=${HDF5_IS_PARALLEL}\nrequire_parallel_hdf5=${AUTOQC_REQUIRE_PARALLEL_HDF5}\nlibcint=${AUTOQC_ENABLE_LIBCINT}\nlibcint_revision=${autoqc_libcint_revision}\nlibcint_source_config_sha256=${autoqc_libcint_hash}\nlibcint_isa=${AUTOQC_LIBCINT_ISA}\nmpi_standard_version=${MPI_CXX_VERSION}\n")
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
