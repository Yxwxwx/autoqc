#!/usr/bin/env bash
# Site profile. Runs in a child shell; the caller's modules and environment survive.
# The site's completion initialization is not safe under errexit/nounset.
set +eu
source /software/Applications/modules/5.5.0/init/bash
set -euo pipefail
module purge
module load gcc-13.3.0 cmake-3.31.0

export AUTOQC_LLVM_ROOT=/home/Yxwxwx/Applications/llvm-21.1.8-release
export MKLROOT=/software/Applications/intel/mkl/2025.0
unset OpenBLAS_ROOT
export AUTOQC_DEPS_ROOT=${AUTOQC_DEPS_ROOT:-/home/Yxwxwx/Applications/autoqc-clang-21.1.8-deps}
for autoqc_required in bin/mpicc bin/mpicxx bin/mpirun lib/libmpi.so lib/libhdf5.so lib/libcint.so lib/libgtest.a include/xsimd/xsimd.hpp; do
  if [[ ! -f "$AUTOQC_DEPS_ROOT/$autoqc_required" ]]; then
    printf 'Incomplete autoqc dependency prefix: %s (missing %s)\n' "$AUTOQC_DEPS_ROOT" "$autoqc_required" >&2
    exit 1
  fi
done
export MPI_HOME=$AUTOQC_DEPS_ROOT HDF5_ROOT=$AUTOQC_DEPS_ROOT GTest_ROOT=$AUTOQC_DEPS_ROOT
export OPAL_PREFIX=$AUTOQC_DEPS_ROOT
# Use the validated compute network for Slurm ranks; preserve caller overrides.
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  export OMPI_MCA_btl_tcp_if_include=${OMPI_MCA_btl_tcp_if_include-10.10.10.0/24}
fi
autoqc_gcc=/software/Applications/gcc/13.3.0
unset LD_PRELOAD LD_RUN_PATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH
unset CFLAGS CXXFLAGS LDFLAGS FFLAGS FCFLAGS PYTHONPATH PYTHONHOME
unset CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV KMP_DUPLICATE_LIB_OK
export PATH=$AUTOQC_LLVM_ROOT/bin:/software/Applications/cmake/3.31.0/bin:/home/Yxwxwx/Applications:$AUTOQC_DEPS_ROOT/bin:$autoqc_gcc/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=$AUTOQC_LLVM_ROOT/lib:$AUTOQC_LLVM_ROOT/lib/x86_64-unknown-linux-gnu:$MKLROOT/lib:$AUTOQC_DEPS_ROOT/lib:$autoqc_gcc/lib64
export CMAKE_PREFIX_PATH=$AUTOQC_DEPS_ROOT:$MKLROOT:$AUTOQC_LLVM_ROOT
export PKG_CONFIG_PATH=$AUTOQC_DEPS_ROOT/lib/pkgconfig
export CC=$AUTOQC_LLVM_ROOT/bin/clang
export CXX=$AUTOQC_LLVM_ROOT/bin/clang++
export FC=$autoqc_gcc/bin/gfortran
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OMP_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=1 OMP_PROC_BIND=close OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=$OMP_NUM_THREADS MKL_DYNAMIC=FALSE
export MKL_THREADING_LAYER=INTEL MKL_INTERFACE_LAYER=LP64
ulimit -s 8192
if [[ $# == 0 ]]; then
  exec bash --noprofile --norc
fi
exec "$@"
