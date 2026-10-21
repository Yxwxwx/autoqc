# Actual CPU md4 API, not Libint2. Build-tree libraries may use a separate
# generated config include directory; callers must select matching artifacts.
find_path(Libintx_INCLUDE_DIR NAMES libintx/ao/md/engine.h PATH_SUFFIXES include src)
find_path(Libintx_CONFIG_INCLUDE_DIR NAMES libintx/config.h PATH_SUFFIXES include)
find_library(Libintx_MD4_LIBRARY NAMES intx.md4 PATH_SUFFIXES lib src/libintx/ao/md)
find_library(Libintx_MD2_LIBRARY NAMES intx.md2 PATH_SUFFIXES lib src/libintx/ao/md)
find_library(Libintx_BASIS_LIBRARY NAMES intx.md.basis PATH_SUFFIXES lib src/libintx/ao/md)
find_library(Libintx_BOYS_LIBRARY NAMES intx.boys PATH_SUFFIXES lib src/libintx/boys)
find_library(Libintx_BLAS_LIBRARY NAMES libintx.blas intx.blas PATH_SUFFIXES lib src/libintx)
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Libintx REQUIRED_VARS Libintx_INCLUDE_DIR
  Libintx_CONFIG_INCLUDE_DIR Libintx_MD4_LIBRARY Libintx_MD2_LIBRARY Libintx_BASIS_LIBRARY
  Libintx_BOYS_LIBRARY Libintx_BLAS_LIBRARY)
if(Libintx_FOUND)
  set(Libintx_ARTIFACTS "${Libintx_INCLUDE_DIR}/libintx/ao/md/engine.h"
    "${Libintx_INCLUDE_DIR}/libintx/shell.h" "${Libintx_CONFIG_INCLUDE_DIR}/libintx/config.h"
    "${Libintx_MD4_LIBRARY}" "${Libintx_MD2_LIBRARY}" "${Libintx_BASIS_LIBRARY}"
    "${Libintx_BOYS_LIBRARY}" "${Libintx_BLAS_LIBRARY}")
  set(Libintx_hashes)
  foreach(artifact IN LISTS Libintx_ARTIFACTS)
    file(SHA256 "${artifact}" artifact_hash)
    list(APPEND Libintx_hashes "${artifact_hash}")
  endforeach()
  string(SHA256 Libintx_FINGERPRINT "${Libintx_hashes}")
  if(NOT TARGET Libintx::Libintx)
    add_library(Libintx::Libintx INTERFACE IMPORTED)
    set_target_properties(Libintx::Libintx PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${Libintx_INCLUDE_DIR};${Libintx_CONFIG_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES "${Libintx_MD4_LIBRARY};${Libintx_MD2_LIBRARY};${Libintx_BASIS_LIBRARY};${Libintx_BOYS_LIBRARY};${Libintx_BLAS_LIBRARY}")
  endif()
endif()
mark_as_advanced(Libintx_INCLUDE_DIR Libintx_CONFIG_INCLUDE_DIR Libintx_MD4_LIBRARY Libintx_MD2_LIBRARY
  Libintx_BASIS_LIBRARY Libintx_BOYS_LIBRARY Libintx_BLAS_LIBRARY)
