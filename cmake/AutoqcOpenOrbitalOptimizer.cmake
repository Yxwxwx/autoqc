# Header-only dependency: compiled by the consumer's configured toolchain.
# Explicit roots only; no system fallback, downloads or source modifications.
function(autoqc_enable_openorbitaloptimizer)
  set(autoqc_openorbitaloptimizer_FOUND FALSE PARENT_SCOPE)
  set(AUTOQC_OPENORBITALOPTIMIZER_ROOT "" CACHE PATH "Explicit OpenOrbitalOptimizer 0.4.0 root")
  set(AUTOQC_EIGEN_ROOT "" CACHE PATH "Explicit Eigen 3.4.0 source/install root")
  set(OPENORBITALOPTIMIZER_header openorbitaloptimizer/scfsolver.hpp)
  set(EIGEN_header Eigen/Core)
  set(include_dirs)
  foreach(library IN ITEMS OPENORBITALOPTIMIZER EIGEN)
    if(NOT AUTOQC_${library}_ROOT)
      set(autoqc_NOT_FOUND_MESSAGE "openorbitaloptimizer requires AUTOQC_${library}_ROOT" PARENT_SCOPE)
      return()
    endif()
    # Shadow stale cache entries before the explicit-root-only lookup.
    set(${library}_include "${library}_include-NOTFOUND")
    find_path(${library}_include NAMES ${${library}_header}
      PATHS "${AUTOQC_${library}_ROOT}" PATH_SUFFIXES include include/eigen3 eigen3
      NO_DEFAULT_PATH NO_CACHE)
    if(NOT ${library}_include)
      set(autoqc_NOT_FOUND_MESSAGE "Missing ${${library}_header} in AUTOQC_${library}_ROOT" PARENT_SCOPE)
      return()
    endif()
    list(APPEND include_dirs "${${library}_include}")
  endforeach()
  if(TARGET autoqc::openorbitaloptimizer)
    get_target_property(existing autoqc::openorbitaloptimizer INTERFACE_INCLUDE_DIRECTORIES)
    if(NOT "${existing}" STREQUAL "${include_dirs}")
      set(autoqc_NOT_FOUND_MESSAGE "Existing openorbitaloptimizer target uses different explicit roots" PARENT_SCOPE)
      return()
    endif()
  else()
    add_library(autoqc::openorbitaloptimizer INTERFACE IMPORTED)
    set_target_properties(autoqc::openorbitaloptimizer PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${include_dirs}"
      INTERFACE_COMPILE_DEFINITIONS "EIGEN_DONT_PARALLELIZE"
      INTERFACE_LINK_LIBRARIES autoqc::native)
  endif()
  set(autoqc_openorbitaloptimizer_FOUND TRUE PARENT_SCOPE)
endfunction()
