#!/usr/bin/env bash
# Portable installer for the AutoQC C++23 SDK and CLI.
# Run `tools/install.sh --help` for options.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir=$(cd -- "${script_dir}/.." && pwd)

prefix="${HOME}/.local"
build_dir=""
build_type="Release"
numerics="MKL"
gto_backend="Md"
enable_mpi="OFF"
enable_storage="OFF"
enable_zquatev="ON"
enable_libcint="OFF"
enable_block2="OFF"
block2_dir=""
thread_backend="OpenMP"
build_testing="OFF"
jobs=""
extra_cmake_args=()

usage() {
  cat <<'EOF'
Usage: tools/install.sh [options] [-- <extra CMake args>]

Build and install the AutoQC C++23 SDK and `autoqc` CLI.

Options:
  --prefix PATH          Install prefix (default: $HOME/.local)
  --build-dir PATH       Build directory (default: <repo>/build or build-mpi)
  --build-type TYPE      Release | RelWithDebInfo | Debug (default: Release)
  --blas BACKEND         MKL | OpenBLAS | None (default: MKL)
  --gto BACKEND          Md | Libcint | None (default: Md)
  --threads BACKEND      OpenMP | Serial (default: OpenMP)
  --mpi                  Enable MPI + OpenMP hybrid support
  --hdf5                 Enable HDF5 scratch/checkpoint storage
  --libcint              Also fetch and build optional libcint backend
  --no-kramers           Disable zquatev Kramers solver (auto-disabled if --blas None)
  --block2-dir PATH      Enable optional native block2 DMRG component
  --with-tests           Configure with BUILD_TESTING=ON (requires GoogleTest)
  -j, --jobs N           Parallel build jobs (default: auto-detected, capped at 8)
  -h, --help             Show this help message

Environment:
  CC, CXX                C/C++23 compilers (defaults to clang/clang++ if found)
  CMAKE_PREFIX_PATH      Search paths for xsimd, MKL/OpenBLAS, MPI, HDF5, etc.
  MKLROOT                Intel oneMKL root directory (when --blas MKL)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) prefix="$2"; shift 2 ;;
    --build-dir) build_dir="$2"; shift 2 ;;
    --build-type) build_type="$2"; shift 2 ;;
    --blas) numerics="$2"; shift 2 ;;
    --gto) gto_backend="$2"; shift 2 ;;
    --threads) thread_backend="$2"; shift 2 ;;
    --mpi) enable_mpi="ON"; shift ;;
    --hdf5) enable_storage="ON"; shift ;;
    --libcint) enable_libcint="ON"; shift ;;
    --no-kramers) enable_zquatev="OFF"; shift ;;
    --block2-dir) enable_block2="ON"; block2_dir="$2"; shift 2 ;;
    --with-tests) build_testing="ON"; shift ;;
    -j|--jobs) jobs="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; extra_cmake_args=("$@"); break ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$build_dir" ]]; then
  if [[ "$enable_mpi" == "ON" ]]; then
    build_dir="${source_dir}/build-mpi"
  else
    build_dir="${source_dir}/build"
  fi
fi

if [[ -z "$jobs" ]]; then
  if command -v nproc >/dev/null 2>&1; then
    jobs=$(nproc)
  elif command -v sysctl >/dev/null 2>&1; then
    jobs=$(sysctl -n hw.ncpu)
  else
    jobs=4
  fi
  if [[ "$jobs" -gt 8 ]]; then
    jobs=8
  fi
fi

if [[ -z "${CC:-}" && -z "${CXX:-}" ]]; then
  if command -v clang >/dev/null 2>&1 && command -v clang++ >/dev/null 2>&1; then
    export CC=clang
    export CXX=clang++
  fi
fi

generator_args=()
if command -v ninja >/dev/null 2>&1; then
  generator_args=(-G Ninja)
fi

cmake_args=(
  -S "$source_dir"
  -B "$build_dir"
  "${generator_args[@]}"
  "-DCMAKE_BUILD_TYPE=${build_type}"
  "-DCMAKE_INSTALL_PREFIX=${prefix}"
  "-DBUILD_TESTING=${build_testing}"
  "-DAUTOQC_THREAD_BACKEND=${thread_backend}"
  "-DAUTOQC_ENABLE_MPI=${enable_mpi}"
  "-DAUTOQC_ENABLE_STORAGE=${enable_storage}"
  "-DAUTOQC_GTO_BACKEND=${gto_backend}"
  "-DAUTOQC_ENABLE_LIBCINT=${enable_libcint}"
  "-DAUTOQC_ENABLE_BLOCK2=${enable_block2}"
)

if [[ "$numerics" == "None" ]]; then
  cmake_args+=(
    -DAUTOQC_ENABLE_NUMERICS=OFF
    -DAUTOQC_ENABLE_ZQUATEV=OFF
  )
else
  cmake_args+=(
    -DAUTOQC_ENABLE_NUMERICS=ON
    "-DAUTOQC_NUMERICS_BACKEND=${numerics}"
    "-DAUTOQC_ENABLE_ZQUATEV=${enable_zquatev}"
  )
fi

if [[ "$gto_backend" == "Md" ]]; then
  cmake_args+=(-DAUTOQC_ENABLE_MD=ON)
else
  cmake_args+=(-DAUTOQC_ENABLE_MD=OFF)
fi

if [[ -n "$block2_dir" ]]; then
  cmake_args+=("-Dblock2_DIR=${block2_dir}")
fi

if [[ ${#extra_cmake_args[@]} -gt 0 ]]; then
  cmake_args+=("${extra_cmake_args[@]}")
fi

echo "==> Configuring AutoQC in ${build_dir}"
cmake "${cmake_args[@]}"

echo "==> Building AutoQC (${jobs} jobs)"
cmake --build "$build_dir" --parallel "$jobs"

echo "==> Installing AutoQC to ${prefix}"
cmake --install "$build_dir"

cat <<EOF

AutoQC installed to: ${prefix}

Add the CLI to your PATH:
  export PATH="${prefix}/bin:\$PATH"

Quick verification:
  autoqc run "${source_dir}/examples/01_mole_constexpr.cpp"
EOF
