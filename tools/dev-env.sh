#!/usr/bin/env bash
# Site profile. Runs in a child shell; the caller's modules and environment survive.
# The site's completion initialization is not safe under errexit/nounset.
set +eu
source /software/Applications/modules/5.5.0/init/bash
set -euo pipefail
module purge
module load gcc-13.3.0 cmake-3.31.0 openmpi-5.0.6/gcc-13.3.0 hdf5/1.14.5-gcc googletest/1.15.0

export AUTOQC_LLVM_ROOT=/home/Yxwxwx/Applications/llvm-21.1.8-release
export MKLROOT=/software/Applications/intel/mkl/2025.0
export OpenBLAS_ROOT=/home/Yxwxwx/Applications/openblas-0.3.34-serial
export MPI_HOME=/software/Applications/openmpi/5.0.6-gcc-13.3.0
export HDF5_ROOT=/software/Applications/cpplib/hdf5/1.14.5-gcc
export GTest_ROOT=/software/Applications/googletest/1.15.0
autoqc_gcc=/software/Applications/gcc/13.3.0
unset LD_PRELOAD LD_RUN_PATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH
unset CFLAGS CXXFLAGS LDFLAGS FFLAGS FCFLAGS PYTHONPATH PYTHONHOME
unset CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV KMP_DUPLICATE_LIB_OK
export PATH=$AUTOQC_LLVM_ROOT/bin:/software/Applications/cmake/3.31.0/bin:/home/Yxwxwx/Applications:$MPI_HOME/bin:$HDF5_ROOT/bin:$autoqc_gcc/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=$AUTOQC_LLVM_ROOT/lib:$AUTOQC_LLVM_ROOT/lib/x86_64-unknown-linux-gnu:$MKLROOT/lib:$OpenBLAS_ROOT/lib:$MPI_HOME/lib:$HDF5_ROOT/lib:$autoqc_gcc/lib64
export CMAKE_PREFIX_PATH=$MKLROOT:$OpenBLAS_ROOT:$HDF5_ROOT:$GTest_ROOT:$AUTOQC_LLVM_ROOT
export PKG_CONFIG_PATH=$OpenBLAS_ROOT/lib/pkgconfig:$HDF5_ROOT/lib/pkgconfig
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
