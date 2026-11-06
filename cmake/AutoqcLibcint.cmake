# Scope upstream options to this dependency; use AutoQC's compiler and flags.
function(autoqc_build_libcint)
  include(FetchContent)
  set(revision 42ec76d6b57d8f0de8e515109c809f67e52040eb)
  FetchContent_Declare(libcint
    GIT_REPOSITORY https://github.com/sunqm/libcint.git
    GIT_TAG ${revision}
    GIT_SUBMODULES ""
    SYSTEM)
  set(BUILD_MARCH_NATIVE OFF)
  set(ENABLE_STATIC ON)
  set(ENABLE_TEST OFF)
  set(ENABLE_EXAMPLE OFF)
  set(WITH_FORTRAN OFF)
  set(WITH_CINT2_INTERFACE OFF)
  set(PYPZPX OFF)
  FetchContent_MakeAvailable(libcint)
  set_target_properties(cint PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(AUTOQC_LIBCINT_ISA STREQUAL "SSE3")
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i.86)$" OR
       NOT CMAKE_C_COMPILER_ID MATCHES "^(Clang|GNU)$")
      message(FATAL_ERROR "libcint SSE3 requires an x86 Clang/GCC target")
    endif()
    target_compile_options(cint PRIVATE -msse3)
  endif()
  install(FILES "${libcint_SOURCE_DIR}/LICENSE"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/licenses RENAME libcint.LICENSE)
  # Source/configuration identity; the SDK ships this exact target, not a system library.
  string(SHA256 identity
    "${revision};${CMAKE_C_COMPILER};${CMAKE_C_COMPILER_VERSION};${CMAKE_C_COMPILER_TARGET};${CMAKE_C_FLAGS};${CMAKE_C_FLAGS_DEBUG};${CMAKE_C_FLAGS_RELEASE};${CMAKE_C_FLAGS_RELWITHDEBINFO};${CMAKE_BUILD_TYPE};${AUTOQC_LIBCINT_ISA};static;pxpypz;${QUADMATH_FOUND};${HAVE_EXPL};${HAVE_SQRTL}")
  set(autoqc_libcint_hash ${identity} PARENT_SCOPE)
  set(autoqc_libcint_revision ${revision} PARENT_SCOPE)
endfunction()
autoqc_build_libcint()
