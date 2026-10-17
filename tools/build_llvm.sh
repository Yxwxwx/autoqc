#!/usr/bin/env bash
# Run in an allocated Slurm job; source archive verification precedes this step.
set -euo pipefail
if [[ $# != 3 || -z ${SLURM_JOB_ID:-} ]]; then
  echo "Usage (inside Slurm): build_llvm.sh SOURCE BUILD INSTALL" >&2
  exit 2
fi
llvm_source=$(realpath "$1")
llvm_build=$(realpath -m "$2")
llvm_prefix=$(realpath -m "$3")
llvm_jobs=${SLURM_CPUS_PER_TASK:?SLURM_CPUS_PER_TASK is required}
[[ $llvm_jobs =~ ^[1-9][0-9]*$ && $llvm_jobs -le 8 ]]
[[ $(uname -m) == x86_64 ]]
[[ -f "$llvm_source/llvm/CMakeLists.txt" ]]
[[ ! -e "$llvm_build/CMakeCache.txt" || -f "$llvm_build/autoqc-source.txt" ]]
if [[ -e "$llvm_build/autoqc-source.txt" ]]; then
  [[ $(cat "$llvm_build/autoqc-source.txt") == "$llvm_source" ]]
fi
if [[ -e "$llvm_prefix" ]]; then
  [[ -f "$llvm_prefix/autoqc-source.txt" ]]
  [[ $(cat "$llvm_prefix/autoqc-source.txt") == "$llvm_source" ]]
fi
mkdir -p "$llvm_build" "$llvm_prefix"
printf '%s\n' "$llvm_source" > "$llvm_build/autoqc-source.txt"
printf '%s\n' "$llvm_source" > "$llvm_prefix/autoqc-source.txt"

# LLVM 21 adds UBSan/LSan support automatically; listing "ubsan" duplicates it.
cmake -S "$llvm_source/llvm" -B "$llvm_build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$llvm_prefix" \
  -DCMAKE_C_COMPILER="${CC:?}" -DCMAKE_CXX_COMPILER="${CXX:?}" \
  -DCMAKE_INSTALL_RPATH="$llvm_prefix/lib;${AUTOQC_BOOTSTRAP_LIB:?}" \
  -DCMAKE_BUILD_RPATH="$AUTOQC_BOOTSTRAP_LIB" \
  -DCMAKE_DISABLE_FIND_PACKAGE_Git=TRUE \
  -DLLVM_ENABLE_PROJECTS='clang;lld' \
  -DLLVM_ENABLE_RUNTIMES='compiler-rt;openmp' \
  -DOPENMP_ENABLE_LIBOMPTARGET=OFF -DOPENMP_ENABLE_OMPT_TOOLS=OFF \
  -DLLVM_TARGETS_TO_BUILD=X86 \
  -DLLVM_ENABLE_ASSERTIONS=OFF -DLLVM_ENABLE_EXPENSIVE_CHECKS=OFF \
  -DLLVM_ENABLE_PLUGINS=ON -DLLVM_APPEND_VC_REV=OFF \
  -DLLVM_BUILD_LLVM_DYLIB=ON -DLLVM_LINK_LLVM_DYLIB=ON \
  -DLLVM_USE_LINKER=lld -DLLVM_PARALLEL_LINK_JOBS=1 \
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INSTALL_UTILS=ON \
  -DCLANG_INCLUDE_TESTS=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
  -DCLANG_ENABLE_ARCMT=OFF \
  -DCOMPILER_RT_BUILD_XRAY=OFF -DCOMPILER_RT_BUILD_LIBFUZZER=OFF \
  -DCOMPILER_RT_BUILD_PROFILE=OFF -DCOMPILER_RT_DEFAULT_TARGET_ONLY=ON \
  -DCOMPILER_RT_SANITIZERS_TO_BUILD='asan;tsan' \
  2>&1 | tee "$llvm_build/configure.log"
cmake --build "$llvm_build" --parallel "$llvm_jobs" \
  2>&1 | tee "$llvm_build/build.log"
cmake --install "$llvm_build" 2>&1 | tee "$llvm_build/install.log"

[[ $("$llvm_prefix/bin/llvm-config" --version) == 21.1.8 ]]
[[ $("$llvm_prefix/bin/llvm-config" --build-mode) == Release ]]
[[ $("$llvm_prefix/bin/llvm-config" --assertion-mode) == OFF ]]
[[ -f "$llvm_prefix/lib/cmake/llvm/LLVMConfig.cmake" ]]
[[ -n $(find "$llvm_prefix" -name libomp.so -print -quit) ]]
{
  date -u +%FT%TZ
  "$llvm_prefix/bin/clang" --version
  "$llvm_prefix/bin/clang++" --version
  "$llvm_prefix/bin/clang-format" --version
  "$llvm_prefix/bin/llvm-config" --version --build-mode --assertion-mode
} > "$llvm_build/installation.complete"
