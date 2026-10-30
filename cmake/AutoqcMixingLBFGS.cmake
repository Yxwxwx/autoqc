# Header-only adapters are compiled by the consuming target's toolchain.
# Require explicit sources; never select a system copy or download a dependency.
function(autoqc_enable_mixing_lbfgs)
  set(autoqc_mixing_lbfgs_FOUND FALSE PARENT_SCOPE)
  if(TARGET autoqc::mixing_lbfgs)
    set(autoqc_mixing_lbfgs_FOUND TRUE PARENT_SCOPE)
    return()
  endif()
  set(EIGEN_header Eigen/Core)
  set(LBFGS_LITE_header lbfgs.hpp)
  set(LBFGSPP_header LBFGS.h)
  set(include_dirs)
  foreach(library IN ITEMS EIGEN LBFGS_LITE LBFGSPP)
    set(AUTOQC_${library}_ROOT "" CACHE PATH "Explicit ${library} source or install root for weight adapters")
    if(NOT AUTOQC_${library}_ROOT)
      set(autoqc_NOT_FOUND_MESSAGE "mixing_lbfgs requires AUTOQC_${library}_ROOT" PARENT_SCOPE)
      return()
    endif()
    find_path(${library}_include NAMES ${${library}_header}
      PATHS "${AUTOQC_${library}_ROOT}" PATH_SUFFIXES include include/eigen3 eigen3
      NO_DEFAULT_PATH NO_CACHE)
    if(NOT ${library}_include)
      set(autoqc_NOT_FOUND_MESSAGE "Missing ${${library}_header} in AUTOQC_${library}_ROOT" PARENT_SCOPE)
      return()
    endif()
    list(APPEND include_dirs "${${library}_include}")
  endforeach()
  add_library(autoqc::mixing_lbfgs INTERFACE IMPORTED)
  set_target_properties(autoqc::mixing_lbfgs PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${include_dirs}"
    INTERFACE_LINK_LIBRARIES autoqc::core)
  set(autoqc_mixing_lbfgs_FOUND TRUE PARENT_SCOPE)
endfunction()
