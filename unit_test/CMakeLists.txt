if(AUTOQC_ENABLE_MPI)
  set(autoqc_build_name build-mpi)
else()
  set(autoqc_build_name build)
endif()
if(NOT CMAKE_BINARY_DIR STREQUAL "${PROJECT_SOURCE_DIR}/${autoqc_build_name}")
  message(FATAL_ERROR "Configure this test build in ${PROJECT_SOURCE_DIR}/${autoqc_build_name}")
endif()
set(autoqc_test_tmp "${PROJECT_SOURCE_DIR}/tmp/test-${autoqc_build_name}")
file(MAKE_DIRECTORY "${autoqc_test_tmp}")
find_package(GTest CONFIG REQUIRED)
find_package(Threads REQUIRED)

# A module runs its retained GoogleTest cases once, in one process.
function(autoqc_core_test target labels timeout)
  set(binding false)
  if(target STREQUAL "parallel_test")
    # Its fresh-process probe verifies startup OpenMP binding.
    set(binding close)
  endif()
  add_test(NAME ${target} COMMAND $<TARGET_FILE:${target}>)
  set_tests_properties(${target} PROPERTIES TIMEOUT ${timeout} PROCESSORS 4
    LABELS "${labels}"
    ENVIRONMENT "OMP_NUM_THREADS=2;MKL_NUM_THREADS=1;OMP_PROC_BIND=${binding};OMP_WAIT_POLICY=PASSIVE;KMP_BLOCKTIME=0")
endfunction()

add_executable(wick_test wick/wick_test.cpp)
target_link_libraries(wick_test PRIVATE autoqc::core GTest::gtest_main)
if(AUTOQC_ENABLE_AUTODIFF)
  target_link_libraries(wick_test PRIVATE autoqc::autodiff)
  target_compile_definitions(wick_test PRIVATE AUTOQC_TEST_HAS_AUTODIFF=1)
endif()
autoqc_core_test(wick_test "wick" 60)

if(AUTOQC_BUILD_SDK AND AUTOQC_ENABLE_NUMERICS AND NOT CMAKE_CROSSCOMPILING AND
   (AUTOQC_ENABLE_MD OR AUTOQC_ENABLE_LIBCINT))
  add_executable(df_test mol/auxiliary_test.cpp mol/cholesky_test.cpp mol/df_test.cpp)
  target_link_libraries(df_test PRIVATE autoqc::sdk autoqc::native autoqc::gto GTest::gtest_main)
  autoqc_core_test(df_test "mol;df" 90)
  add_executable(mp_test mp/mp_test.cpp)
  target_link_libraries(mp_test PRIVATE autoqc::sdk autoqc::native autoqc::gto GTest::gtest_main)
  autoqc_core_test(mp_test "mp" 60)
  add_executable(cc_test cc/cc_test.cpp)
  target_link_libraries(cc_test PRIVATE autoqc::sdk autoqc::native autoqc::gto GTest::gtest_main)
  autoqc_core_test(cc_test "cc" 60)
  if(AUTOQC_ENABLE_AUTODIFF)
    target_compile_definitions(mp_test PRIVATE AUTOQC_FINITE_KERNELS_COMPILE=1)
    target_compile_definitions(cc_test PRIVATE AUTOQC_FINITE_KERNELS_COMPILE=1)
  endif()
endif()

autoqc_add_basis(test_ccpvdz FILE ../basis/cc-pvdz.1.nw SYMBOL CcPvdz)
autoqc_add_basis(test_sto3g FILE ../basis/sto-3g.1.nw SYMBOL Sto3g)
autoqc_add_basis(test_primitive FILE ../basis/cc-pvdz.1.nw SYMBOL Primitive UNCONTRACT)

# One molecular source serves local tests and explicit MPI consumers.
function(autoqc_mol_test target)
  add_executable(${target} mol/mole_test.cpp)
  target_link_libraries(${target} PRIVATE autoqc::gto autoqc::mole_io
    GTest::gtest_main Threads::Threads test_ccpvdz test_sto3g test_primitive)
  target_compile_definitions(${target} PRIVATE
    AUTOQC_BASIS_CATALOG_DIR="${PROJECT_SOURCE_DIR}/basis")
  if(AUTOQC_BUILD_SDK)
    target_link_libraries(${target} PRIVATE autoqc::sdk)
    target_compile_definitions(${target} PRIVATE AUTOQC_TEST_SDK=1
      AUTOQC_TEST_BASIS_DIR="${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/autoqc/basis")
    set(header_odr "${CMAKE_CURRENT_BINARY_DIR}/header_odr_${target}.cpp")
    file(GENERATE OUTPUT "${header_odr}" CONTENT
      "#include \"mol/gto.hpp\"\n#include \"mol/mole_builder.hpp\"\nnamespace autoqc {\nDefaultResourceLease HeaderResourceLeaseFromOtherTu() { return AcquireDefaultResources(); }\n}\n")
    target_sources(${target} PRIVATE "${header_odr}")
  endif()
  if(NOT AUTOQC_GTO_BACKEND STREQUAL "None")
    target_compile_definitions(${target} PRIVATE AUTOQC_TEST_DEFAULT_GTO=1)
  endif()
  foreach(backend LIBCINT MD LIBINTX LIBINT2)
    if(AUTOQC_ENABLE_${backend})
      target_compile_definitions(${target} PRIVATE AUTOQC_TEST_GTO=1 AUTOQC_TEST_${backend}=1)
      if(NOT backend STREQUAL "LIBINT2")
        target_compile_definitions(${target} PRIVATE AUTOQC_TEST_CONSUMER=1)
      endif()
    endif()
  endforeach()
  if(AUTOQC_THREAD_BACKEND STREQUAL "OpenMP")
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(AUTOQC_ENABLE_LIBINTX)
    target_include_directories(${target} SYSTEM PRIVATE ${Libintx_CONFIG_INCLUDE_DIR})
  endif()
  if(AUTOQC_ENABLE_MD)
    if(MDGINT_SIMD MATCHES "^AVX(2|512)$" AND TARGET mdgint)
      target_compile_definitions(${target} PRIVATE $<TARGET_PROPERTY:mdgint,COMPILE_DEFINITIONS>)
      target_compile_options(${target} PRIVATE $<TARGET_PROPERTY:mdgint,COMPILE_OPTIONS>)
    elseif(MDGINT_SIMD STREQUAL "RUNTIME")
      target_compile_definitions(${target} PRIVATE MDGINT_RUNTIME_SIMD=1 MDGINT_SIMD_WIDTH=0)
    endif()
  endif()
endfunction()
autoqc_mol_test(mole_test)
autoqc_core_test(mole_test "mol;mole" 60)

add_executable(molecular_symmetry_test mol/symmetry_test.cpp)
target_link_libraries(molecular_symmetry_test PRIVATE autoqc::core GTest::gtest_main)
autoqc_core_test(molecular_symmetry_test "mol;symmetry" 60)

add_executable(utils_core_test
  utils/allocator_test.cpp
  utils/cast_test.cpp
  utils/msg_test.cpp
  utils/timer_test.cpp
  utils/simd_test.cpp
  utils/memory_plan_test.cpp)
target_link_libraries(utils_core_test PRIVATE autoqc::core GTest::gtest_main Threads::Threads)
autoqc_core_test(utils_core_test "utils;core" 90)

set(utils_linalg_sources
  utils/blas_test.cpp
  utils/lapack_test.cpp
  utils/orthogonalization_test.cpp
  utils/linear_solver_test.cpp
  utils/newton_test.cpp)
if(AUTOQC_ENABLE_NUMERICS)
  list(APPEND utils_linalg_sources utils/eigensolver_test.cpp)
  set(utils_linalg_component autoqc::native)
else()
  set(utils_linalg_component autoqc::core)
endif()
add_executable(utils_linalg_test ${utils_linalg_sources})
target_link_libraries(utils_linalg_test PRIVATE ${utils_linalg_component} GTest::gtest_main Threads::Threads)
autoqc_core_test(utils_linalg_test "utils;linalg" 120)

set(utils_tests point_group ndarray parallel storage scratch checkpoint ga)
if(AUTOQC_ENABLE_AUTODIFF)
  list(APPEND utils_tests autodiff)
endif()
if(AUTOQC_ENABLE_STORAGE)
  list(APPEND utils_tests storage_integration)
endif()
if(AUTOQC_ENABLE_MPI)
  list(APPEND utils_tests parallel_mpi ndarray_mpi)
endif()
if(AUTOQC_ENABLE_NUMERICS)
  list(APPEND utils_tests mixing)
endif()
set(custom_main_tests scratch checkpoint ga storage_integration
  parallel_mpi ndarray_mpi)
foreach(name IN LISTS utils_tests)
  string(REGEX REPLACE "_(mpi|distributed|integration)$" "" module "${name}")
  add_executable(${name}_test utils/${module}_test.cpp)
  if(name MATCHES "_mpi$")
    target_compile_definitions(${name}_test PRIVATE AUTOQC_TEST_MPI=1)
  elseif(name MATCHES "_(distributed|integration)$")
    target_compile_definitions(${name}_test PRIVATE AUTOQC_TEST_DISTRIBUTED=1)
  endif()
  if(name IN_LIST custom_main_tests)
    set(test_main GTest::gtest)
  else()
    set(test_main GTest::gtest_main)
  endif()
  if(name STREQUAL "autodiff")
    set(test_component autoqc::autodiff)
  elseif(name STREQUAL "point_group" OR
     (NOT AUTOQC_ENABLE_NUMERICS AND name STREQUAL "ndarray"))
    set(test_component autoqc::core)
  else()
    set(test_component autoqc::native)
  endif()
  target_link_libraries(${name}_test PRIVATE ${test_component} ${test_main} Threads::Threads)
  if(name STREQUAL "ga" AND AUTOQC_ENABLE_AUTODIFF)
    target_link_libraries(ga_test PRIVATE autoqc::autodiff)
    target_compile_definitions(ga_test PRIVATE AUTOQC_TEST_HAS_AUTODIFF=1)
  endif()
  if(name STREQUAL "mixing")
    target_compile_definitions(mixing_test PRIVATE AUTOQC_TEST_TMP_DIR="${autoqc_test_tmp}")
    if(AUTOQC_ENABLE_MIXING_LBFGS)
      target_link_libraries(mixing_test PRIVATE autoqc::mixing_lbfgs)
      target_compile_definitions(mixing_test PRIVATE AUTOQC_TEST_WEIGHT_LBFGS=1)
    endif()
  endif()
  if(name STREQUAL "autodiff" AND AUTOQC_THREAD_BACKEND STREQUAL "OpenMP")
    target_link_libraries(${name}_test PRIVATE autoqc::native)
  endif()
  if(NOT name IN_LIST custom_main_tests)
    autoqc_core_test(${name}_test "utils;${module}" 60)
  endif()
endforeach()

# The caller supplies an allocation and launcher; each test selects its topology.
function(autoqc_mpi_test suite target ranks timeout label)
  add_test(NAME ${suite}.${ranks}Ranks
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS} ${ARGN})
  math(EXPR cpus "2 * ${ranks}")
  set_tests_properties(${suite}.${ranks}Ranks PROPERTIES TIMEOUT ${timeout}
    PROCESSORS ${cpus} LABELS "${label};mpi"
    ENVIRONMENT "OMP_NUM_THREADS=2;MKL_NUM_THREADS=1;OMP_PROC_BIND=false;OMP_WAIT_POLICY=PASSIVE;KMP_BLOCKTIME=0")
endfunction()

if(TARGET cc_test AND AUTOQC_ENABLE_MPI)
  autoqc_mpi_test(RCCSDT cc_test 2 60 "cc" --gtest_filter=CCSDT.Restricted)
  set_property(TEST RCCSDT.2Ranks APPEND PROPERTY ENVIRONMENT
    "AUTOQC_CC_TEST_MPI=1")
endif()

if(TARGET mp_test AND AUTOQC_ENABLE_MPI)
  autoqc_mpi_test(UMP4 mp_test 2 60 "mp" --gtest_filter=MP4.Unrestricted)
  set_property(TEST UMP4.2Ranks APPEND PROPERTY ENVIRONMENT
    "AUTOQC_MP_TEST_MPI=1")
endif()

if(AUTOQC_ENABLE_NUMERICS)
  add_executable(ga_eigensolver_test utils/ga_eigensolver_test.cpp)
  target_link_libraries(ga_eigensolver_test PRIVATE autoqc::native GTest::gtest Threads::Threads)
  autoqc_core_test(ga_eigensolver_test "utils;eigensolver" 90)
  if(AUTOQC_ENABLE_MPI)
    autoqc_mpi_test(GlobalArrayEigen ga_eigensolver_test 2 90 "utils;eigensolver")
    set_property(TEST GlobalArrayEigen.2Ranks APPEND PROPERTY
      ENVIRONMENT "AUTOQC_GA_EIGEN_MPI=1")
  endif()
endif()

foreach(name scratch checkpoint ga)
  if(name STREQUAL "scratch")
    set(suite Scratch)
  elseif(name STREQUAL "checkpoint")
    set(suite Checkpoint)
  else()
    set(suite GlobalArray)
  endif()
  if(AUTOQC_ENABLE_MPI)
    foreach(ranks 1 2)
      autoqc_mpi_test(${suite} ${name}_test ${ranks} 120 "utils;${name}")
    endforeach()
  else()
    add_test(NAME ${suite}.Local COMMAND ${name}_test)
    set_tests_properties(${suite}.Local PROPERTIES TIMEOUT 90 PROCESSORS 2
      LABELS "utils;${name}" ENVIRONMENT "OMP_NUM_THREADS=2;MKL_NUM_THREADS=1")
  endif()
endforeach()

# Exercise each CI suite locally and once on two ranks.
function(autoqc_ci_test target labels mpi_environment)
  autoqc_core_test(${target} "${labels}" 180)
  if(AUTOQC_ENABLE_MPI)
    autoqc_mpi_test(${target} ${target} 2 180 "${labels}")
    set_property(TEST ${target}.2Ranks APPEND PROPERTY
      ENVIRONMENT "${mpi_environment}=1")
  endif()
endfunction()

if(AUTOQC_ENABLE_BLOCK2)
  add_executable(dmrg_test ci/dmrg_test.cpp)
  target_include_directories(dmrg_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(dmrg_test PRIVATE autoqc::dmrg GTest::gtest_main)
  target_compile_definitions(dmrg_test PRIVATE AUTOQC_TEST_TMP_DIR="${autoqc_test_tmp}")
  autoqc_ci_test(dmrg_test "ci;dmrg" AUTOQC_DMRG_MPI)
endif()

if(AUTOQC_BUILD_SDK AND AUTOQC_ENABLE_NUMERICS)
  add_executable(fcisolver_test ci/fcisolver_test.cpp ci/binsim_test.cpp ci/double_group_fci_test.cpp
                              ci/spin_csf_fci_test.cpp ci/stp_rdm_test.cpp
                              ci/mr_rdm_test.cpp)
  target_include_directories(fcisolver_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(fcisolver_test PRIVATE autoqc::sdk autoqc::native GTest::gtest)
  if(AUTOQC_ENABLE_STORAGE AND UNIX)
    target_compile_definitions(fcisolver_test PRIVATE AUTOQC_TEST_TMP_DIR="${autoqc_test_tmp}")
  endif()
  autoqc_ci_test(fcisolver_test ci AUTOQC_FCI_STP_MPI)
  add_executable(icmr_test icmr/icmr_test.cpp)
  target_include_directories(icmr_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(icmr_test PRIVATE autoqc::sdk autoqc::native autoqc::gto GTest::gtest_main)
  autoqc_core_test(icmr_test "icmr" 180)
  add_executable(icmr_methods_test icmr/icmr_methods_test.cpp)
  target_include_directories(icmr_methods_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(icmr_methods_test PRIVATE autoqc::sdk autoqc::native autoqc::gto GTest::gtest)
  autoqc_ci_test(icmr_methods_test "icmr" AUTOQC_ICMR_TEST_MPI)
  add_executable(nevpt2_test icmr/nevpt2_test.cpp)
  target_include_directories(nevpt2_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(nevpt2_test PRIVATE autoqc::sdk autoqc::native autoqc::gto GTest::gtest)
  if(AUTOQC_ENABLE_BLOCK2)
    target_sources(nevpt2_test PRIVATE icmr/uc_nevpt2_test.cpp icmr/uc_mrci_test.cpp)
    target_link_libraries(nevpt2_test PRIVATE autoqc::dmrg)
    target_compile_definitions(nevpt2_test PRIVATE AUTOQC_TEST_TMP_DIR="${autoqc_test_tmp}")
  endif()
  autoqc_ci_test(nevpt2_test "icmr;nevpt2" AUTOQC_ICMR_TEST_MPI)
  if(AUTOQC_GTO_BACKEND MATCHES "^(Md|Libcint)$")
    add_executable(example_25_hbr_4c_nevpt2 ../examples/25_hbr_4c_nevpt2.cpp)
    target_link_libraries(example_25_hbr_4c_nevpt2 PRIVATE autoqc::sdk autoqc::native autoqc::gto)
  endif()
  if(AUTOQC_ENABLE_LIBCINT)
    add_executable(casci_test ci/casci_test.cpp)
    target_link_libraries(casci_test PRIVATE autoqc::sdk autoqc::native autoqc::gto GTest::gtest_main)
    if(AUTOQC_ENABLE_BLOCK2)
      target_link_libraries(casci_test PRIVATE autoqc::dmrg)
    endif()
    if(AUTOQC_ENABLE_BLOCK2 OR (AUTOQC_ENABLE_STORAGE AND UNIX))
      target_compile_definitions(casci_test PRIVATE AUTOQC_TEST_TMP_DIR="${autoqc_test_tmp}")
    endif()
    autoqc_ci_test(casci_test "ci;sdk" AUTOQC_CASCI_MPI)
    add_executable(example_01_mole_constexpr ../examples/01_mole_constexpr.cpp)
    target_link_libraries(example_01_mole_constexpr PRIVATE autoqc::sdk)
    foreach(example
        02_scf_rhf_uhf_rohf_ghf
        03_scf_symmetry
        04_scf_relativistic
        05_scf_custom_term
        06_mp2_ccsd
        07_casci_symmetry
        08_casci_relativistic
        09_casci_dmrg
        10_mcscf_symmetry
        11_mcscf_relativistic
        12_mr_single_state
        13_mr_multistate
        14_mr_relativistic_nevpt2
        15_mpi_hybrid)
      set(target example_${example})
      add_executable(${target} ../examples/${example}.cpp)
      target_link_libraries(${target} PRIVATE autoqc::sdk autoqc::native autoqc::gto)
      if(example STREQUAL "09_casci_dmrg" AND AUTOQC_ENABLE_BLOCK2)
        target_link_libraries(${target} PRIVATE autoqc::dmrg)
      endif()
    endforeach()
    if(AUTOQC_ENABLE_BLOCK2)
      foreach(example 16_mr_dmrg 17_mr_spinor_dmrg
                      18_mps_nevpt2 19_mps_spinor_nevpt2
                      20_bigsite_nevpt2 21_bigsite_spinor_nevpt2)
        add_executable(example_${example} ../examples/${example}.cpp)
        target_link_libraries(example_${example} PRIVATE autoqc::sdk autoqc::native
                              autoqc::gto autoqc::dmrg)
      endforeach()
    endif()
  endif()

  add_executable(ao2mo_test ao2mo/ao2mo_test.cpp)
  target_compile_definitions(ao2mo_test PRIVATE AUTOQC_TEST_TMP_DIR="${autoqc_test_tmp}")
  target_link_libraries(ao2mo_test PRIVATE autoqc::sdk autoqc::native autoqc::gto GTest::gtest)
  if(AUTOQC_ENABLE_AUTODIFF)
    target_compile_definitions(ao2mo_test PRIVATE AUTOQC_TEST_HAS_AUTODIFF=1)
  endif()
  add_test(NAME AO2MO.Local COMMAND ao2mo_test)
  set_tests_properties(AO2MO.Local PROPERTIES TIMEOUT 60 LABELS "ao2mo"
    ENVIRONMENT "AUTOQC_AO2MO_TEST_LOCAL=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
  if(AUTOQC_ENABLE_MPI)
    autoqc_mpi_test(AO2MO ao2mo_test 2 60 "ao2mo")
  endif()
endif()

if(AUTOQC_ENABLE_STORAGE)
  if(AUTOQC_ENABLE_MPI)
    foreach(ranks 2)
      autoqc_mpi_test(StorageMpi storage_integration_test ${ranks} 90 "utils;storage")
    endforeach()
  else()
    add_test(NAME StorageIntegration.Local COMMAND storage_integration_test)
    set_tests_properties(StorageIntegration.Local PROPERTIES TIMEOUT 90
      PROCESSORS 2 LABELS "utils;storage"
      ENVIRONMENT "OMP_NUM_THREADS=2;MKL_NUM_THREADS=1")
  endif()
endif()

if(AUTOQC_ENABLE_MPI)
  autoqc_mpi_test(ParallelMpi parallel_mpi_test 2 60 "utils;parallel")
  foreach(ranks 2)
    autoqc_mpi_test(NDArrayMpi ndarray_mpi_test ${ranks} 60 "utils;ndarray")
  endforeach()
  autoqc_mpi_test(ParallelMpiStrict parallel_mpi_test 2 30 "utils;parallel"
    --reject-intranode)
  # This rejection specifically requires two ranks sharing a host.
  set_tests_properties(ParallelMpiStrict.2Ranks PROPERTIES
    LABELS "utils;parallel;mpi;intranode" SKIP_RETURN_CODE 77)
  add_test(NAME ParallelMpi.HostSingle
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:parallel_mpi_test> ${MPIEXEC_POSTFLAGS} --host-single)
  set_tests_properties(ParallelMpi.HostSingle PROPERTIES
    TIMEOUT 30 LABELS "utils;parallel;mpi")
  if(AUTOQC_ENABLE_LIBCINT OR AUTOQC_ENABLE_MD OR AUTOQC_ENABLE_LIBINTX)
    autoqc_mol_test(mole_mpi_test)
    target_compile_definitions(mole_mpi_test PRIVATE AUTOQC_TEST_MPI=1)
    autoqc_mpi_test(GtoConsumer mole_mpi_test 2 180 "mol;mole;gto")
  endif()
endif()

if(AUTOQC_BUILD_PRECOMPILED_SCF AND AUTOQC_ENABLE_LIBCINT)
  add_executable(precompiled_test scf/precompiled_test.cpp)
  target_link_libraries(precompiled_test PRIVATE autoqc::precompiled GTest::gtest)
  add_test(NAME PrecompiledSCF.Local COMMAND precompiled_test)
  set_tests_properties(PrecompiledSCF.Local PROPERTIES TIMEOUT 60 LABELS "sdk;scf"
    ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
  if(AUTOQC_ENABLE_MPI)
    autoqc_mpi_test(PrecompiledSCF precompiled_test 2 60 "sdk;scf")
    set_tests_properties(PrecompiledSCF.2Ranks PROPERTIES
      PROCESSORS 2 ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
endif()

add_executable(soscf_test scf/soscf_test.cpp)
target_link_libraries(soscf_test PRIVATE autoqc::core GTest::gtest_main)
if(AUTOQC_ENABLE_NUMERICS)
  target_link_libraries(soscf_test PRIVATE autoqc::native)
endif()
autoqc_core_test(soscf_test "scf;SOSCF" 60)

add_executable(mean_field_test scf/mean_field_test.cpp)
target_link_libraries(mean_field_test PRIVATE autoqc::core GTest::gtest_main)
if(AUTOQC_ENABLE_LIBCINT AND AUTOQC_ENABLE_NUMERICS AND AUTOQC_BUILD_SDK)
  target_link_libraries(mean_field_test PRIVATE autoqc::sdk autoqc::gto autoqc::native)
  target_compile_definitions(mean_field_test PRIVATE AUTOQC_TEST_PRODUCT_GTO=1)
endif()
autoqc_core_test(mean_field_test "scf;mean_field" 60)

if(AUTOQC_ENABLE_LIBCINT AND AUTOQC_ENABLE_NUMERICS)
  if(AUTOQC_BUILD_SDK)
    add_executable(jk_test scf/jk_test.cpp)
    target_link_libraries(jk_test PRIVATE autoqc::sdk autoqc::gto autoqc::native GTest::gtest_main)
    autoqc_core_test(jk_test "scf;JK" 60)
    add_executable(scf_collective_test scf/collective_test.cpp)
    target_link_libraries(scf_collective_test PRIVATE autoqc::sdk autoqc::gto autoqc::native GTest::gtest)
    target_compile_definitions(scf_collective_test PRIVATE AUTOQC_TEST_TMP_DIR="${autoqc_test_tmp}")
    if(AUTOQC_ENABLE_MPI)
      foreach(ranks 1 2)
        autoqc_mpi_test(CollectiveSCF scf_collective_test ${ranks} 60 "scf;JK")
      endforeach()
    else()
      add_test(NAME CollectiveSCF.Local COMMAND scf_collective_test)
      set_tests_properties(CollectiveSCF.Local PROPERTIES TIMEOUT 60 LABELS "scf;JK")
    endif()
    add_executable(composition_test scf/composition_test.cpp)
    target_link_libraries(composition_test PRIVATE autoqc::sdk autoqc::gto autoqc::native GTest::gtest_main)
    if(AUTOQC_ENABLE_MIXING_LBFGS)
      target_link_libraries(composition_test PRIVATE autoqc::mixing_lbfgs)
      target_compile_definitions(composition_test PRIVATE AUTOQC_TEST_WEIGHT_LBFGS=1)
    endif()
    target_compile_definitions(composition_test PRIVATE
      AUTOQC_TEST_BASIS_DIR="${PROJECT_SOURCE_DIR}/basis"
      AUTOQC_TEST_TMP_DIR="${autoqc_test_tmp}")
    autoqc_core_test(composition_test "scf;composition" 60)
    add_executable(scf_symmetry_test scf/symmetry_test.cpp)
    target_link_libraries(scf_symmetry_test PRIVATE autoqc::sdk autoqc::gto autoqc::native GTest::gtest_main)
    target_compile_definitions(scf_symmetry_test PRIVATE
      AUTOQC_TEST_TMP_DIR="${autoqc_test_tmp}")
    autoqc_core_test(scf_symmetry_test "scf;symmetry" 60)
    add_executable(hf_test scf/hf_test.cpp)
    target_link_libraries(hf_test PRIVATE autoqc::sdk autoqc::gto autoqc::native GTest::gtest_main)
    autoqc_core_test(hf_test "scf;HF" 60)
    if(AUTOQC_ENABLE_OPENORBITALOPTIMIZER)
      add_executable(openorbitaloptimizer_test scf/openorbitaloptimizer_test.cpp)
      target_link_libraries(openorbitaloptimizer_test PRIVATE autoqc::sdk autoqc::gto autoqc::openorbitaloptimizer GTest::gtest_main)
      autoqc_core_test(openorbitaloptimizer_test "scf;OpenOrbitalOptimizer" 60)
    endif()
    if(AUTOQC_ENABLE_OPENTRUSTREGION)
      add_executable(opentrustregion_test scf/opentrustregion_test.cpp)
      target_link_libraries(opentrustregion_test PRIVATE autoqc::sdk autoqc::gto autoqc::opentrustregion GTest::gtest_main)
      autoqc_core_test(opentrustregion_test "scf;OpenTrustRegion" 60)
    endif()
  endif()
endif()

if(AUTOQC_ENABLE_NUMERICS)
  add_executable(orbital_preparation_test orbitals/preparation_test.cpp)
  target_link_libraries(orbital_preparation_test PRIVATE autoqc::native GTest::gtest_main)
  autoqc_core_test(orbital_preparation_test "orbitals" 60)
  add_executable(uno_test orbitals/uno_test.cpp)
  target_link_libraries(uno_test PRIVATE autoqc::native GTest::gtest_main)
  if(AUTOQC_BUILD_SDK AND AUTOQC_ENABLE_LIBCINT)
    target_link_libraries(orbital_preparation_test PRIVATE autoqc::sdk autoqc::gto)
    target_compile_definitions(orbital_preparation_test PRIVATE AUTOQC_TEST_SDK=1)
    if(AUTOQC_ENABLE_BLOCK2)
      target_link_libraries(orbital_preparation_test PRIVATE autoqc::dmrg)
    endif()
    if(AUTOQC_ENABLE_BLOCK2 OR AUTOQC_ENABLE_STORAGE)
      target_compile_definitions(orbital_preparation_test PRIVATE
        AUTOQC_ORBITAL_TEST_SCRATCH="${autoqc_test_tmp}")
    endif()
    if(AUTOQC_ENABLE_MPI)
      autoqc_mpi_test(orbital_preparation_test orbital_preparation_test 2 60
        "orbitals" --gtest_filter=AVAS.NativeSpinorTargetKeepsKramersPairsInTheSamePartition)
      autoqc_mpi_test(orbital_preparation_test.PreparedCI orbital_preparation_test 2 60
        "orbitals" --gtest_filter=AVAS.MolecularSpatialTargetsPrepareAnIndependentFrame)
      set_property(TEST orbital_preparation_test.2Ranks
        orbital_preparation_test.PreparedCI.2Ranks APPEND PROPERTY
        ENVIRONMENT "AUTOQC_ORBITALS_TEST_MPI=1")
    endif()
    target_link_libraries(uno_test PRIVATE autoqc::sdk autoqc::gto)
    target_compile_definitions(uno_test PRIVATE AUTOQC_TEST_SDK=1)
  endif()
  autoqc_core_test(uno_test "orbitals;UNO" 60)
endif()

# These tests can include the fitted JK recipes without linking the full SDK.
if(TARGET autoqc_factor_kernels)
  foreach(target wick_test mean_field_test orbital_preparation_test uno_test)
    if(TARGET ${target})
      add_dependencies(${target} autoqc_factor_kernels)
      target_include_directories(${target} PRIVATE "${PROJECT_BINARY_DIR}/generated")
    endif()
  endforeach()
endif()

# Every maintained test uses GoogleTest and the project's strict diagnostics.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  get_property(test_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS test_targets)
    get_target_property(target_type ${target} TYPE)
    if(target_type STREQUAL "EXECUTABLE")
      target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
  endforeach()
endif()
