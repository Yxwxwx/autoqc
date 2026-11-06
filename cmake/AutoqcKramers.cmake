# Pinned upstream sources; build with the same compiler and MKL ABI as AutoQC.
if(NOT AUTOQC_ENABLE_ZQUATEV)
  return()
endif()
if(NOT AUTOQC_ENABLE_NUMERICS OR NOT AUTOQC_NUMERICS_BACKEND STREQUAL "MKL")
  message(FATAL_ERROR "zquatev currently requires the verified MKL LP64 backend")
endif()
if(CMAKE_CROSSCOMPILING)
  message(FATAL_ERROR "zquatev requires a native BLAS ABI probe")
endif()
include(FetchContent)
FetchContent_Declare(zquatev
  GIT_REPOSITORY https://github.com/qsimulate-open/zquatev.git
  GIT_TAG 1c9249f554fc749e27ed510bf54e168db6d0277b
  GIT_SUBMODULES "")
FetchContent_MakeAvailable(zquatev)
set(zquatev_files
  "zquatev.cc=a59f0b95c32088dd391a2476b6a9df2e401e87b733378da14e1a6cdfc3f64030"
  "blocked.cc=b511871243624618e6f12c43b0e533702ee9c53c5b54f5a1a0ac2bedd5b4a29f"
  "unblocked.cc=be509aa125484fc9628d065c70b3098db3e133911f036b03e9a70cb5c23c12ce"
  "transpose.cc=ea4d526651301491db9b627077d5dc8ce1feb1356b4554affe237b804cdd71cd"
  "zquatev.h=42b05988646dcbd2d3295a5583810d2f820dad02ebd14158de2506f17f532658"
  "f77.h=24890ac54aa22e1ae0a8fef3492c57b8bca08812de770d436997dc9dc9a732b8"
  "supermat.h=0ff6eb3aca900a31726d9fe0193f15a5225ba6bb6c2fca8d8875db2da8fb146a"
)
foreach(entry IN LISTS zquatev_files)
  string(REPLACE "=" ";" parts "${entry}")
  list(GET parts 0 name)
  list(GET parts 1 expected)
  if(NOT EXISTS "${zquatev_SOURCE_DIR}/${name}")
    message(FATAL_ERROR "Missing pinned zquatev source: ${name}")
  endif()
  file(SHA256 "${zquatev_SOURCE_DIR}/${name}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "zquatev ${name} differs from pinned upstream 1c9249f")
  endif()
endforeach()
include(CheckCXXSourceRuns)
set(CMAKE_REQUIRED_INCLUDES "${zquatev_SOURCE_DIR}")
set(CMAKE_REQUIRED_LIBRARIES ${autoqc_numerics_target})
unset(AUTOQC_ZQUATEV_DOT_ABI CACHE)
check_cxx_source_runs("#include <f77.h>
#if defined(ZDOT_RETURN) || defined(HAVE_ZGEMM3M)
#error zquatev ABI macros must not be set globally
#endif
int main() {
  const std::complex<double> x(1,2), y(3,-4);
  return std::abs(zdotc_(1,&x,1,&y,1) - std::conj(x)*y) > 1e-13;
}" AUTOQC_ZQUATEV_DOT_ABI)
unset(CMAKE_REQUIRED_INCLUDES)
unset(CMAKE_REQUIRED_LIBRARIES)
if(NOT AUTOQC_ZQUATEV_DOT_ABI)
  message(FATAL_ERROR "zquatev/MKL complex dot ABI check failed")
endif()
set(zquatev_bridge "${CMAKE_CURRENT_BINARY_DIR}/zquatev_bridge.cpp")
file(GENERATE OUTPUT "${zquatev_bridge}" CONTENT [=[
#include <zquatev.h>
extern "C" int AutoqcZquatev(int n, std::complex<double>* a, double* e) {
  return ts::zquatev(n, a, n, e);
}
]=])
add_library(autoqc_zquatev STATIC "${zquatev_bridge}")
foreach(source IN ITEMS zquatev blocked unblocked transpose)
  target_sources(autoqc_zquatev PRIVATE "${zquatev_SOURCE_DIR}/${source}.cc")
endforeach()
target_include_directories(autoqc_zquatev SYSTEM PRIVATE "${zquatev_SOURCE_DIR}")
target_link_libraries(autoqc_zquatev PUBLIC autoqc::core ${autoqc_numerics_target})
target_compile_definitions(autoqc_zquatev INTERFACE AUTOQC_USE_ZQUATEV=1 AUTOQC_USE_MKL=1)
if(AUTOQC_THREAD_BACKEND STREQUAL "OpenMP")
  target_compile_definitions(autoqc_zquatev INTERFACE AUTOQC_BLAS_THREADED=1)
endif()
set_target_properties(autoqc_zquatev PROPERTIES EXPORT_NAME kramers POSITION_INDEPENDENT_CODE ON)
add_library(autoqc::kramers ALIAS autoqc_zquatev)
install(TARGETS autoqc_zquatev EXPORT autoqcKramersTargets)
install(EXPORT autoqcKramersTargets NAMESPACE autoqc:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autoqc)
# Preserve the complete upstream notice with the binary distribution.
install(FILES "${zquatev_SOURCE_DIR}/zquatev.h"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/autoqc/licenses RENAME zquatev.LICENSE)
