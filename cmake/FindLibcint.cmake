# Resolve one explicit installation; configuration never downloads libcint.
find_path(Libcint_INCLUDE_DIR NAMES cint.h)
find_library(Libcint_LIBRARY NAMES cint)
if(Libcint_INCLUDE_DIR)
  file(STRINGS "${Libcint_INCLUDE_DIR}/cint.h" _libcint_version
    REGEX "^#define CINT_VERSION +\"")
  string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" Libcint_VERSION "${_libcint_version}")
endif()
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Libcint REQUIRED_VARS Libcint_INCLUDE_DIR
  Libcint_LIBRARY VERSION_VAR Libcint_VERSION)
if(Libcint_FOUND AND NOT TARGET Libcint::Libcint)
  add_library(Libcint::Libcint UNKNOWN IMPORTED)
  set_target_properties(Libcint::Libcint PROPERTIES
    IMPORTED_LOCATION "${Libcint_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${Libcint_INCLUDE_DIR}")
endif()
mark_as_advanced(Libcint_INCLUDE_DIR Libcint_LIBRARY)
