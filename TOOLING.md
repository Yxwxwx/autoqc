# AutoQC C++ tooling

Tooling for C++23 code under `src/` and maintained tests under `unit_test/`.
Scratch programs and test runs belong under `tmp/` and are not part of the
standard lint target. The repository uses a single top-level `autoqc` namespace.

## Conventions

- Formatting: Google C++, 2-space indentation, 80-column soft limit, LF.
- Types and ordinary functions: `NDArray`, `BuildFock()`.
- Variables and parameters: `nao`, `fock_matrix`, `n_spinors`.
- Class data: `data_`; struct data: `data`.
- Nonlocal constants: `kDefaultTolerance`; enum values: `kConverged`.
- Project-specific macros: `AUTOQC_*` (prefer C++23 facilities over macros).
- STL-like APIs, accessors and interop interfaces can use their established names.
- Required external C ABI symbols keep vendor spelling. The four libcint Breit
  declarations missing from its public header have a local naming-only exception.
- Mathematical one-letter symbols are permitted selectively; do not rename
  physical quantities solely to satisfy naming rules.

## Compilation database: essential for clangd and clang-tidy

Prefer CMake's actual build commands; never hard-code GCC include paths or
site-specific compilers in `.clangd`.

```bash
tools/dev-env.sh cmake --preset native-release
# Let clangd discover the MPI-disabled build from src/ and unit_test/.
ln -sfn build/compile_commands.json compile_commands.json
```

Keep both `build/` (MPI disabled) and `build-mpi/` (MPI enabled) as required
by `AGENTS.md`. To inspect MPI-specific code in the editor, point this link
at `build-mpi/compile_commands.json`. Run maintained tests through CTest;
run temporary probes from `tmp/` so relative scratch files stay out of the
repository root.

When the compiler and clang tools come from different installations, record
the compiler's builtin headers in the real build commands. This prevents
editor-only errors such as a missing `omp.h`, without suppressing diagnostics:

```bash
tools/dev-env.sh bash -c '
  resource_dir=$("$CXX" -print-resource-dir)
  cmake --preset native-release "-DCMAKE_CXX_FLAGS=-resource-dir=$resource_dir"
'
```

This site profile uses Clang. Preserve any additional locally configured
`CMAKE_CXX_FLAGS` when applying the command to a different build.

If your AutoQC workflow compiles a standalone calculation input with GCC or
Clang, generate the database from that **real** invocation, e.g.:

```bash
bear -- g++ -std=c++23 -O3 -I./src input.cpp -o input
# Bear generates ./compile_commands.json for clangd/clang-tidy.
```

The added `-std=c++23` in `.clangd` covers C++ files that have no database
entry, but cannot supply the *actual* include paths, feature flags, and macro
definitions. For custom GCC installations, pass `--query-driver` in your local
editor's clangd arguments, listing **trusted local** compiler executable paths.
Keep those machine-specific settings outside Git.

## Commands

```bash
clang-format --version
clang-tidy --version
clangd --version

# Format a touched source file (do not mass-rewrite old sources casually).
clang-format -i src/utils/your_module.hpp
clang-format --dry-run --Werror src/utils/your_module.hpp

# Analyze a real compilation unit; use -p . for root compile_commands.json.
# Every enabled check is an error; a nonzero exit status must fail the check.
clang-tidy -p . unit_test/utils/your_test.cpp
```

Use a reasonably consistent LLVM/Clang tooling version across developers and
CI (LLVM 17 or later; newer versions introduce additional lint checks).
`HeaderFilterRegex` limits diagnostics in *included headers*, not the main file;
limit your lint file list to `src/` and `unit_test/` to avoid sweeping `tmp/`.

Every enabled project check must pass. Keep `WarningsAsErrors: '*'`; fix the
source instead of downgrading errors, excluding project paths, or adding
`NOLINT` to avoid a repair. Existing narrow interoperability exceptions do not
authorize new suppressions. clangd uses `FastCheckFilter: None` so its speed
filter does not silently skip enabled checks; editor diagnostics do not replace
the clang-tidy gate. Always validate optimized kernels with correctness tests,
profiling and benchmarks rather than treating clang-tidy as a performance proof.

## References

- Google C++ Style Guide: https://google.github.io/styleguide/cppguide.html
- clangd configuration: https://clangd.llvm.org/config
- clang-format options: https://clang.llvm.org/docs/ClangFormatStyleOptions.html
- clang-tidy checks: https://clang.llvm.org/extra/clang-tidy/checks/list.html
