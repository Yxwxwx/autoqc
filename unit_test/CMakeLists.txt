string(FIND "${CMAKE_BINARY_DIR}/" "${PROJECT_SOURCE_DIR}/tmp/" test_build)
if(NOT test_build EQUAL 0)
  message(FATAL_ERROR "Configure test builds inside the repository's tmp/ directory")
endif()
find_package(GTest CONFIG REQUIRED)
find_package(Threads REQUIRED)
include(GoogleTest)

set(utils_tests allocator ndarray memory_plan blas einsum lapack parallel storage
  scratch checkpoint ndarray_distributed)
if(AUTOQC_ENABLE_STORAGE)
  list(APPEND utils_tests storage_integration)
endif()
if(AUTOQC_ENABLE_MPI)
  list(APPEND utils_tests parallel_mpi ndarray_mpi)
endif()
set(custom_main_tests scratch checkpoint ndarray_distributed storage_integration
  parallel_mpi ndarray_mpi)
foreach(name IN LISTS utils_tests)
  add_executable(${name}_test utils/${name}_test.cpp)
  if(name IN_LIST custom_main_tests)
    set(test_main GTest::gtest)
  else()
    set(test_main GTest::gtest_main)
  endif()
  if(name MATCHES "^(allocator|memory_plan)$" OR
     (NOT AUTOQC_ENABLE_NUMERICS AND name MATCHES "^(ndarray|blas|einsum|lapack)$"))
    set(test_component autoqc::core)
  else()
    set(test_component autoqc::native)
  endif()
  target_link_libraries(${name}_test PRIVATE ${test_component} ${test_main} Threads::Threads)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(${name}_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  endif()
  if(NOT name IN_LIST custom_main_tests)
    set(test_filter "*")
    if(name STREQUAL "storage")
      set(test_filter "-Storage.H5pyInteroperability")
    endif()
    gtest_discover_tests(${name}_test TEST_FILTER "${test_filter}"
      PROPERTIES TIMEOUT 30 PROCESSORS 4 LABELS "utils;${name}")
  endif()
endforeach()

# MPI tests require distinct nodes; the caller supplies the launcher/allocation.
function(autoqc_mpi_test suite target ranks timeout label)
  add_test(NAME ${suite}.${ranks}Ranks
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS} ${ARGN})
  math(EXPR cpus "2 * ${ranks}")
  set_tests_properties(${suite}.${ranks}Ranks PROPERTIES TIMEOUT ${timeout}
    PROCESSORS ${cpus} LABELS "utils;${label};mpi"
    ENVIRONMENT "OMP_NUM_THREADS=2;MKL_NUM_THREADS=1")
endfunction()

foreach(name scratch checkpoint ndarray_distributed)
  if(name STREQUAL "scratch")
    set(suite Scratch)
  elseif(name STREQUAL "checkpoint")
    set(suite Checkpoint)
  else()
    set(suite NDArrayDistributed)
  endif()
  if(AUTOQC_ENABLE_MPI)
    foreach(ranks 2 3 4)
      autoqc_mpi_test(${suite} ${name}_test ${ranks} 120 ${name})
    endforeach()
  else()
    add_test(NAME ${suite}.Local COMMAND ${name}_test)
    set_tests_properties(${suite}.Local PROPERTIES TIMEOUT 90 PROCESSORS 2
      LABELS "utils;${name}" ENVIRONMENT "OMP_NUM_THREADS=2;MKL_NUM_THREADS=1")
  endif()
endforeach()

if(AUTOQC_ENABLE_STORAGE)
  if(AUTOQC_ENABLE_MPI)
    foreach(ranks 2 3 4)
      autoqc_mpi_test(StorageMpi storage_integration_test ${ranks} 90 storage
        --gtest_filter=-StorageMpi.SharedFileDifferentRanksAndTiling)
    endforeach()
  else()
    add_test(NAME StorageIntegration.Local COMMAND storage_integration_test
      --gtest_filter=StorageMpi.RemoteGemmAndRetiledSharedRoundTripAllFourScalars:StorageMpi.NonuniformFourDimensionalComplexDataAndEmptyRanks:StorageMpi.SharedNegativeStridePermutationConjugationAndSpecialValues:StorageMpi.SharedFixedWidthIntegersAndBytesKeepExactValues:StorageMpi.BoundedRowGroupsPreserveHigherRankPrefixesAndStridedViews:StorageMpi.LocalTileBatchesKeepReplicatedWritesCanonicalAndReadsReplicated:StorageMpi.ExternalIOBuffersReuseModulePhasesWithoutExecutionAllocations)
    set_tests_properties(StorageIntegration.Local PROPERTIES TIMEOUT 90
      PROCESSORS 2 LABELS "utils;storage"
      ENVIRONMENT "OMP_NUM_THREADS=2;MKL_NUM_THREADS=1")
  endif()
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import h5py, numpy"
      RESULT_VARIABLE autoqc_h5py_available OUTPUT_QUIET ERROR_QUIET)
    if(autoqc_h5py_available EQUAL 0)
      add_test(NAME Storage.H5pyInterop
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/utils/storage-interop.py
          $<TARGET_FILE:storage_test> ${CMAKE_CURRENT_BINARY_DIR}/h5py-data)
      set_tests_properties(Storage.H5pyInterop PROPERTIES TIMEOUT 90 LABELS "utils;storage")
      if(AUTOQC_ENABLE_MPI)
        add_test(NAME StorageMpi.CrossRankRead
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/utils/storage-cross-ranks.py
            $<TARGET_FILE:storage_integration_test> ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
            ${CMAKE_CURRENT_BINARY_DIR}/cross-rank-data
            --pre ${MPIEXEC_PREFLAGS} --post ${MPIEXEC_POSTFLAGS})
        set_tests_properties(StorageMpi.CrossRankRead PROPERTIES TIMEOUT 180
          PROCESSORS 8 LABELS "utils;storage;mpi"
          ENVIRONMENT "OMP_NUM_THREADS=2;MKL_NUM_THREADS=1")
      endif()
    endif()
  endif()
endif()

if(AUTOQC_ENABLE_MPI)
  foreach(ranks 2 4)
    autoqc_mpi_test(ParallelMpi parallel_mpi_test ${ranks} 60 parallel)
    autoqc_mpi_test(NDArrayMpi ndarray_mpi_test ${ranks} 60 ndarray)
  endforeach()
  add_test(NAME ParallelMpi.HostSingle
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:parallel_mpi_test> ${MPIEXEC_POSTFLAGS} --host-single)
  set_tests_properties(ParallelMpi.HostSingle PROPERTIES
    TIMEOUT 30 LABELS "utils;parallel;mpi")
endif()
