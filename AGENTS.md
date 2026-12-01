# AGENTS.md — autoqc Development Instructions

This file defines the repository-wide instructions for coding agents working on **autoqc**, a high-performance, extensible C++23 quantum-chemistry platform with a focus on CPU and relativistic calculations. Follow these rules when adding, changing, reviewing, or optimizing code. Apply the project's existing public contracts and tests before proposing new abstractions.

**Authority:** Explicit user instructions take precedence. Otherwise follow this file, then established repository conventions, then the Google C++ Style Guide. The frozen autoqc project proposal is architectural context, not permission to implement features beyond the requested task. If an instruction conflicts with existing code or makes the task impossible, explain the conflict rather than silently changing the architecture.

## 1. Engineering priorities

1. **Correctness first:** preserve defined behavior, scientific meaning, numerical accuracy, and explicit resource ownership.
2. **Performance is the highest optimization priority:** minimize total runtime, memory footprint, communication, and I/O for representative workloads. Measure before claiming improvement.
3. **Flexibility without hidden costs:** ordinary C++ user algorithms should compose with built-in methods and reuse the same numerical and runtime facilities.
4. **Small, coherent design:** prefer the simplest reusable implementation; avoid speculative frameworks, duplicate utilities, and unnecessary dependencies or files.
5. **Portability by construction:** Linux is the primary HPC target; keep macOS, native Windows, and a reduced WASM target feasible through isolated platform backends.

Do not add unrelated methods, algorithms, abstractions, or compatibility layers just because they may be useful later. Implement the requested behavior and its necessary contracts and tests.

## 2. C++23, naming, and source layout

- **Strict C++23.** No C++26-only facilities (including standardized `std::simd`) and no C++ Modules or `import` as a requirement. Use normal headers. Check standard-library feature availability independently of the compiler version.
- **One project namespace: `autoqc`.** Do not introduce project sub-namespaces such as `autoqc::detail` or `autoqc::internal`. Keep implementation-only helpers translation-unit-local, e.g. `static` functions in a `.cpp` within `autoqc`. Language-mandated entry points (`main`) and required external C-linkage symbols are exceptions.
- **The AutoQC library is implemented in `.hpp` files under `src/`.** Mathematical tools and programming infrastructure live in `src/utils/`, with matching tests in `unit_test/utils/`. Mole/Basis/GTO and molecule input I/O live in `src/mol/`, with tests in `unit_test/mol/`. Use `utils/xxx.hpp` or `mol/xxx.hpp` includes and retain the single `autoqc` namespace. Non-template header definitions must be inline and share process state correctly across translation units. `src/main.cpp`, executable tools under `tools/`, tests and generated build payloads remain ordinary translation units. Isolated SIMD and optional Enzyme providers may compile their `.hpp` directly.
- **Treat `src/mdgint/` as an independently compiled dependency.** Preserve its namespace, public naming and numerical implementation. Reuse an archive built with the configured toolchain, ABI and ISA when supplied; ordinary AutoQC header changes should not require rebuilding its expensive kernels. Do not apply whole-project formatting or lint fixes to that module. Its source/build/install tools must not depend on AutoQC headers, symbols or CMake helpers. It uses its own `mdgint` namespace, allocation and standard I/O; AutoQC's namespace/logger/resource rules apply to the AutoQC adapter, not this third-party module. The default matrix backend is MKL; OpenBLAS and Native are selectable, with only xsimd required by Native. AutoQC and mdgint both default to their independent runtime SIMD dispatch on the supported Clang/x86-64 Linux toolchain; retain explicit opt-outs and portable fallbacks.
- Keep reusable DIIS algorithms (CDIIS, EDIIS, ADIIS, KDIIS) in `src/utils/mixing.hpp`; spell `DIIS` in uppercase in public identifiers, e.g. `DIISInto` and `WithDIISWorkspace`. They must accept method-supplied data/callbacks and remain usable by SCF and MCSCF. Put reusable second-order convergence algorithms in `src/utils/newton.hpp`; keep SCF-specific SOSCF and physical orbital/gradient/response definitions in `src/scf/`. These placement rules do not imply that an algorithm is already implemented.
- Keep `ndarray.hpp` focused on the NDArray descriptor and local operations. Include `einsum.hpp` and `symmetry.hpp` explicitly for their local planners. Include `ga.hpp` for `GlobalArray` layout, ownership, communication and distributed plans; local tiles use NDArray.
- Keep maintained tests in `unit_test/` and documentation in `docs/`. All AutoQC builds use the paired repository-root directories `build/` (MPI disabled) and `build-mpi/` (MPI enabled), as required in section 12. Benchmarks, temporary probes, logs and reports remain in the ignored `tmp/` directory. Do not invent extensive directory hierarchies.
- Prefer few cohesive files. Add a new file for a real API boundary, independent compilation unit, or demonstrable compilation/performance benefit—not one file per tiny type.
- Google C++ Style Guide is the default style reference. Preserve established public naming. For new code, use `PascalCase` for types and functions, `snake_case` for variables/parameters, `snake_case_` for non-static members, and `kPascalCase` for named constants/enumerators, unless the surrounding API has a different established convention.
- Use header guards, self-contained includes, and include-what-you-use. Avoid circular or expensive transitive headers, `using namespace std;`, global mutable state, and unnecessary macros.
- Prefer `as<T>(value)` from `utils/cast.hpp` for ordinary explicit numeric, index, and scalar conversions in maintained and generated AutoQC code. This `constexpr` forwarding wrapper around `static_cast` is intended to have zero runtime overhead in optimized builds. Preserve native `static_cast` where language semantics, access control, bit-fields, object lifetime, template metaprogramming, or checked narrowing require it. Review each conversion before replacing it. The lowercase `as` is an intentional public naming exception.
- Prefer RAII, `const`, `constexpr`, `enum class`, `std::span`, `std::array`, `std::string_view`, and constrained templates where they improve the contract. Avoid template metaprogramming, virtual dispatch, or type erasure without a clear benefit.
- Group discrete modes, states, adapter error codes and protocol field identifiers in `enum class`, rather than separate `constexpr auto k...` values. Keep numerical constants, sizes, lookup tables and genuine template traits as typed `constexpr` values. Preserve persisted/wire numeric values and convert explicitly at integer/C-library boundaries. Prefer compile-time type aliases over helper classes whose sole job is selecting a type; preserve documented specialization points and ownership/validation types.
- Comments explain invariants, numerical conventions, ownership, and why an optimization is safe. Do not narrate obvious lines of code.

### Unified output and compile-time verbosity

- **All maintained C++ text output must go through `utils/msg.hpp`.** This includes production code, host code generators, tests, examples, and documentation examples. Only `msg.hpp` may directly call standard output/formatting backends such as `std::cout`, `std::cerr`, `std::printf`/`fprintf`/`snprintf`, `std::print`/`println`, or `std::format_to`. Do not add a second logger, runtime verbosity state, or direct-output fallback elsewhere.
- The default interface is `autoqc::msg::print(...)` / `println(...)`; `msg` aliases `Msg<3>`. Algorithms parameterized by compile-time verbosity use `Msg<verbose>::print<level>(...)` / `println<level>(...)`. The established lowercase `msg`, `print`, `println`, `format_to`, `format_to_n`, and `write` names are intentional public naming exceptions.
- Levels are 1 error, 2 warning, 3 note, 4 info, and 5–9 debug. A message is enabled when `level <= verbose`; `verbose=0` suppresses ordinary messages. Use explicit level 0 only for required diagnostics or protocol/generated-file output that must not disappear. Preserve existing error destinations and visibility when migrating calls.
- Filtering must use `if constexpr`; disabled output must not perform formatting or I/O. C++ still evaluates call arguments: protect expensive arguments at the call site with `if constexpr (Msg<verbose>::template Enabled<level>())`. Dependent member-template calls need the `template` disambiguator.

```cpp
#include "utils/msg.hpp"

autoqc::msg::println("energy = {:.12f} Eh", energy);
autoqc::msg::println<0>(stderr, "error: {}", reason);

template <int verbose, class Details>
void ReportDetails(Details&& details) {
  if constexpr (autoqc::Msg<verbose>::template Enabled<4>()) {
    autoqc::Msg<verbose>::template println<4>("details: {}", details());
  }
}
```

- `AUTOQC_USE_STD_PRINT` is selected centrally in `msg.hpp`: use `std::print/println` when available, otherwise `std::cout` plus `std::format_to`. Set it consistently across translation units; 0 forces the stream backend, and 1 requires standard-library support. Do not duplicate feature detection in callers or change the toolchain/ABI merely for output.
- Explicit `ostream&` / `FILE*` destinations use the same interface. Metadata formatting uses `msg::format_to` / `format_to_n`; preserve bounds checks and caller-owned NUL termination. A `noexcept`, allocation-free diagnostic may assemble its fixed buffer with copying and `std::to_chars` rather than introduce potentially throwing formatting.
- `msg::write(FILE*, string_view)` writes raw bytes without verbosity filtering; check its returned byte count. Generated files and binary payloads must never be suppressed as log messages. File ownership, input, and scientific HDF5/storage operations retain their existing explicit interfaces.
- Standard-library formatting, I/O buffering and exception allocations are external memory, not allocator-controlled numerical workspace. See `docs/msg.md` and `docs/timer.md` for examples and timing semantics.

## 3. Architecture and dependency direction

Keep these conceptual boundaries even if the initial implementation contains only a few source files:

| Layer | Responsibility | Must not implicitly depend on |
| --- | --- | --- |
| Local core (`allocator.hpp`, `ndarray.hpp`) | Explicit resources, buffers, non-owning views, local kernels, workspaces | MPI, HDF5, workflow engine |
| Distributed runtime | Logical tensors, tiles, dependencies, scheduling, MPI+OpenMP | Specific quantum-chemistry methods |
| Storage | HDF5-backed tiles, bounded spill/prefetch, scratch and checkpoint | Hidden I/O inside local kernels/allocators |
| Molecular model | Immutable molecule/basis/AO definitions, selections, mappings | Live MPI state, mutable integral scratch, giant ERI data |
| Scientific implementations | Integral providers, transformations, solvers and methods | Ad hoc allocation, bare MPI calls in numerical kernels, raw HDF5 operations |
| Symbolic and differentiation tools | Wick expressions, optional Enzyme and STC adapters | Mandatory AD/STC dependency for ordinary core operations |
| Public SDK and workflows | Direct user calls, typed task plans, validation and execution | A second implementation of each numerical method |

Reuse existing code (`ndarray`, Wick, AO2MO, and integral implementations) after inspecting its actual contracts. Do not rewrite a working component solely to match a proposed class diagram. Dependencies must flow from high-level methods toward general facilities, not the other way around.

## 4. Explicit memory allocation is mandatory

**All autoqc-owned dynamic allocations must have an explicit resource origin.** The caller supplies an allocator/resource/workspace, or the owning object was explicitly constructed with one. This includes numerical data **and** metadata, strings, task descriptions, control blocks, caches, and generated AD data.

- Base resource interfaces on C++23 `std::pmr::memory_resource` / `std::pmr::polymorphic_allocator` when suitable; adapt the configured System, TCMalloc, or oneTBB backend behind a controlled boundary.
- Do **not** use bare `new`/`delete`, `malloc`/`free`, implicit default-allocator containers, or unbound default PMR resources in ordinary autoqc implementation code. Low-level backend adapters are the explicit exception and must pair allocation/deallocation correctly.
- `std::vector`, `std::string`, `std::function`, `std::make_shared`, futures, and nested container elements may allocate implicitly. Prefer fixed-size values or explicitly resource-bound PMR equivalents; audit nested resources and copy/move behavior. Do not presume small-object optimization makes an allocation impossible.
- Distinguish **long-lived results**, **task/phase scratch**, **communication**, **I/O staging**, and **control metadata**. Returned objects must never reference a released scratch arena.
- Owning buffers should express ownership and release through RAII. Non-owning views must not free data. Prefer explicit `clone(resource)` to a surprising deep-copy constructor.
- Arena/frame reset is legal only after all users, tasks, MPI operations, I/O requests, and borrowed views have completed. Asynchronous operations must retain an owner/lease, not just a raw pointer.
- Avoid a mutable global “current allocator,” global memory pool with unknown ownership, or implicit allocator switching. Memory budgets are enforced at the context/plan level; an allocator does **not** invoke MPI, spill to disk, or evict scientific data during allocation.
- Preflight workspace needs, alignment, overflow, and budget checks. Once a hot numerical kernel has received output and workspace, it must not request additional upstream heap memory.
- Track live logical bytes, backing arena/pool capacity, relevant third-party allocations, and measured process memory separately. Do not double-count suballocations as independent backing capacity.
- Third-party allocations that cannot use our allocator are **explicitly documented and budgeted**, not mislabeled as controlled. Audit error/diagnostic paths and document unavoidable allocations.
- BLAS, LAPACK, libcint and other third-party libraries may manage their own internal workspace; they are not required to use AutoQC's allocator. Known external-capacity reservations are budget estimates only, not control over those allocations. Caller-owned buffers allocated by AutoQC retain the explicit-resource contract.

## 5. `ndarray.hpp` and numerical kernels

`utils/ndarray.hpp` prioritizes **local, lightweight, non-owning** views and node-local OpenMP kernels. `NDArray` is purely local; `GlobalArray<T, Rank>` in `ga.hpp` owns global layout, distributed storage and communication. Do not introduce Tensor/Vector containers or a second distributed engine. MPI support must not regress local performance, including local execution in MPI-enabled builds. Scientific adapters select distribution, task ownership and explicit communication stages. It is not a file-backed array or a general resource owner.

- Specify shape, stride, rank, alignment requirements, layout, constness, and aliasing. Do not assume contiguous or column-major storage unless the interface explicitly requires it.
- Copying a view copies only the descriptor. A view must not outlive its data or the owner/lease protecting the data. Shape/stride metadata must also remain valid.
- Keep `transpose`, `conjugate`, and `adjoint` semantically distinct; this is essential for complex spinor operations.
- Prefer allocation-free `*_into` functions with caller-owned output and explicit workspace. Separate planning/workspace queries from execution; account for packing and temporary permutations.
- State whether each operation overwrites, scales, or accumulates into its output, and which in-place aliases are supported. Reject unsupported aliases rather than silently corrupting data.
- Check shape products, byte-size and stride arithmetic for overflow; validate external BLAS/LAPACK integer limits before calling them.
- Local kernels must not communicate, perform HDF5 I/O, change process-global BLAS threading, or create hidden large temporaries.
- Use mature BLAS/LAPACK and tensor backends through thin adapters when beneficial; do not rebuild general linear algebra primitives unnecessarily.

## 6. Distributed tensors and MPI+OpenMP

Follow the **TiledArray/TAMM design principles**, not their APIs or task runtimes verbatim: mathematical index spaces, tiling, distribution, local tile layout, and scheduling are separate concerns.

- User-defined `GetJK` contractions (for example SOMF) are local/OpenMP-only interfaces, not MPI collective operations or MPI acceptance requirements. This does not exempt built-in SCF J/K from MPI support; do not infer OpenMP acceleration for a contraction that is currently serial.
- `GlobalArray` owns stable distributed descriptors; `GlobalArrayView` borrows them and copying a view is **not** a global data copy. Deep copy, redistribution, global reduction and gather are explicit operations. Target one rank per physical socket with OpenMP within that socket, respecting scheduler CPU restrictions. Binding is configured before runtime initialization. Runtime defaults to one rank per node; multiple ranks per node require an explicit topology policy with total node thread and memory budgets.
- Local tile access uses ready views protected by a `TileLease` (or an equivalent existing ownership mechanism). Never expose an implicit global `.data()` that performs communication or materializes the whole tensor.
- Scheduling manages dependencies, tile ownership, communication, memory admission, thread budgets, and completion. Numerical kernels express local tensor operations. Distributed method adapters may explicitly declare rank ownership, collective boundaries and partial reductions through ExecutionContext; they do not duplicate MPI/runtime machinery.
- An ordinary molecule/basis/shape query must be local, allocation-free where possible, and **must never silently enter an MPI collective**.
- Use the communicator owned by the execution context, not hard-coded `MPI_COMM_WORLD`. Collective boundaries and ordering must be explicit; all participating ranks must handle failures coherently.
- Respect the negotiated MPI threading level. With `MPI_THREAD_FUNNELED`, only the MPI-initializing main thread may call MPI, including MPI calls reached through Parallel HDF5.
- OpenMP workers execute ready local tasks. Do not oversubscribe the CPU with nested OpenMP, multithreaded BLAS, and a separate task pool. Avoid arbitrary OpenMP threads performing MPI calls.
- Treat reductions, writes to shared output tiles, non-deterministic task order, and floating-point summation order explicitly. Do not claim bitwise reproducibility across process counts without a dedicated mode and tests.
- Keep computational tasks coarse enough to amortize scheduling; integral batches, distributed tiles, and microkernel blocks may have different granularities.

## 7. HDF5 storage and out-of-core execution

- **HDF5 is the standard scientific storage format** for scratch, persisted intermediates, and checkpoint data in the full runtime. `allocator.hpp`, `ndarray.hpp`, and standalone integral kernels must remain usable without HDF5.
- Numerical methods request logical data/tile operations; only the storage adapter owns HDF5 handles, filenames, I/O queues, chunk settings, and transfer details.
- Prefer bounded, caller-buffer `read_into`/`write_from` operations, block/hyperslab I/O, and a planned sequence of compute, spill, prefetch, and consume. Never implicitly materialize a full large tensor to serialize or read a small part.
- Track HDF5 cache, staging, conversion and other external memory in the process budget. Keep in-flight I/O and prefetch queues bounded; asynchronous requests retain their buffer leases.
- Distinguish disposable scratch from recoverable checkpoints. Checkpoints require schema, logical data identity, versions, scientific metadata, and an explicit complete-generation commit. Never serialize raw C++ pointers, PMR containers, MPI handles, or allocator internals.
- MPI-rank-sharded HDF5 and collective Parallel HDF5 are different modes; use collective calls only under a proven compatible MPI threading and file-access protocol.
- On WASM, an in-memory filesystem is **not** a memory-reducing out-of-core backend. Do not claim scratch spill lowers memory unless the actual storage medium is verified.

## 8. Molecule, basis, AO spaces, and scientific contracts

- `MoleSpec::MaxMemory(MB)` is the constexpr-capable molecular memory policy (decimal MB). Mole-derived method plans inherit `Mole::MaxMemoryBytes()` and allocate through `Mole::GetAllocator()`; retain `ResourceOwner()` for owning results that outlive the Mole. Include all live results, metadata and worker scratch in admission, report external library memory separately, and respect the existing process resource ceiling. Resource policy is not part of scientific identity.
- A built `Molecule` represents an **immutable scientific definition**; edits create new versions. It may share read-only metadata, but does not own mutable integral scratch, a communicator, or giant integral tensors.
- Distinguish atoms, GTO centers, nuclear/external potential sources, and electronic-state specifications. Choosing the basis on an atom is not the same as selecting only that atom's nuclear potential or defining an isolated-atom calculation.
- Treat `GtoBasis` / `AOSpace` identity, AO order, normalization, Cartesian/spherical/spinor representation, and index mappings as part of correctness. Do not identify spaces by shape alone.
- Basis subsetting/decontraction returns a mapping or transformation and preserves parent-space identity; allow noncontiguous AO selections. Do not confuse a basis-selection map with an orthogonal projector.
- Integral operators must explicitly describe origin, potential source, derivative, representation, and relevant approximation. Do not mutate a shared molecule to set a temporary operator environment.
- In relativistic code, make Hamiltonian, nuclear model, picture-change approximations, and complex/conjugation conventions explicit. Do not assume real-valued ERI symmetries or Kramers conditions in a general spinor path.
- Cache invalidation follows geometry, basis, operator, representation, and numerical-data versions. Changes to rank count or tiling affect execution plans, not the scientific definition.
- Keep scientific data and numerical backends independent: backends consume the minimal immutable views and explicit resources required by their operations.

## 9. Public API, workflows, and user extensibility

- autoqc is first a usable **C++ SDK**. The workflow layer is optional. Built-in and user-defined algorithms should work through the same published scientific objects and numerical APIs.
- The user input is normal **C++23 source**, compiled and linked against prebuilt autoqc components; do not require Python, a proprietary input DSL, or C++ Modules.
- Direct mode evaluates an algorithm. Planned mode creates typed tasks, validates what can be known before numerical execution, and runs a frozen plan. Do not duplicate the method implementation for these modes.
- Ordinary user extensions may be regular functions with public inputs, outputs, and explicit resources. Do not force inheritance, modification of private registries, or integration into a monolithic base class.
- Preflight checks distinguish compile/link errors, metadata/algorithm compatibility, resource feasibility, and conditions only knowable after a numerical result. Never describe runtime convergence or dependent dynamic decisions as compile-time guarantees. Compiled user C++ is executable code; checking it is not a security sandbox.
- Avoid accidental evaluation when inspecting a task handle; avoid hidden file I/O, global gathers, or scientific-state mutation in convenient getters.

## 10. Toolchain, external dependencies, and portability

- Use CMake as the build system and prefer Ninja for local builds. Preserve exported/installable CMake targets. Avoid a custom build framework or surprising network fetches during configuration.
- **Clang/LLVM is the primary compiler family**; the main native threaded configuration uses LLVM `libomp`. Enzyme is optional and requires a tested matching LLVM toolchain. Do not make ordinary kernels depend on Enzyme at runtime.
- Model MPI, HDF5, BLAS/LAPACK, Enzyme, and optional allocator/tensor providers as clearly scoped dependencies. Never add an unrelated package when the standard library or an existing dependency suffices.
- Respect the configured standard library/ABI, BLAS integer width, MPI implementation, and OpenMP runtime. Do not silently mix `libomp`, `libgomp`, and `libiomp5`, or assume a high-level LAPACK wrapper avoids hidden allocations.
- Linux is the primary performance/production platform. Keep macOS and native Windows supported through guarded platform implementations. WASM starts as a reduced serial core; do not require native MPI, HDF5 out-of-core, or Enzyme on WASM.
- Isolate architecture-specific intrinsics. Start with portable/vectorizable C++23 and add measured AVX/NEON/SIMD specializations with a correct fallback and appropriate build-time or runtime dispatch.
- Respect third-party licenses and attribution. Borrow architectural ideas freely, but do not copy source from external repositories (particularly copyleft code) without an explicit license-compatibility review and user authorization.
- Do not globally enable `-ffast-math`, unsafe reassociation, unguarded `-march=native`, or other semantic changes just to increase a benchmark score.
- Build-time Wick/code generators run on the **host**; their generated numerical code compiles for the target platform. Do not attempt to execute a cross-compiled WASM generator during native builds.

## 11. Numerical correctness and performance

- Preserve index ordering, tensor symmetry, conjugation, AO/MO frame identity, units, and normalization. Document assumptions at the interface where they matter; do not bury them in a call site's comments.
- Prefer reference comparisons and mathematical identities with justified absolute/relative tolerances, especially for near-zero results. Check real and complex paths separately where relevant.
- Optimize in this order: algorithm and asymptotic cost; total allocations, memory traffic, and data reuse; communication and I/O; layout and SIMD; then micro-optimizations.
- Avoid allocations, superfluous copies, repeated work, virtual dispatch, and synchronization in hot loops. Prefer prepared workspaces, contiguous buffers and fused operations where measurements justify them.
- Measure in optimized builds with representative workloads, fixed numerical accuracy, recorded CPU/toolchain, memory use, and thread/rank counts. Report an actual baseline before describing any speedup.
- Preserve portable fallbacks and defined behavior. Do not use approximate mathematical identities, unsafe aliasing or floating-point shortcuts without explicit validation and authorization.

## 12. Required agent workflow and tool restrictions

1. **Inspect first.** Read the relevant source files, nearby tests, build settings, and existing interfaces. Locate existing utilities before adding a new one. Do not assume a proposed API in the project plan already exists.
2. **Stay on task.** Make targeted, cohesive edits. Avoid unrelated refactors, new dependencies, restructuring, generated artifacts, or implementation of unrequested quantum-chemistry methods. Never overwrite unrelated user work.
3. **Do not run Git commands proactively.** In particular, do not use `git status`, `git diff`, `git add`, `git commit`, `git push`, `git checkout`, `git reset`, or branch-changing commands unless the user explicitly asks. Never commit or push on the user's behalf without an explicit request.
4. **Do not run `clangd` or `clang-tidy` proactively.** Only invoke them when the user explicitly asks. Do not substitute them for compiling and testing.
   **Run computational checks through Slurm.** Submit all configuration, compilation, tests, benchmarks, profiling and other validation tools to compute nodes; login nodes are only for editing, read-only inspection, submission and monitoring. Prefer the `cpu` partition; use `gpu` only when CPU resources are unavailable, and `mem` only when neither CPU nor GPU resources are available. Queueing alone is not a reason to bypass this order. Use at most 16 CPU cores per job, retain paired MPI/non-MPI validation, and serialize jobs that write the same build directories. This does not authorize otherwise restricted tools.
   For MPI tests, request at least as many Slurm tasks as the largest launcher rank count. `--cpus-per-task` supplies threads, not additional MPI launch slots. Keep the total task/thread CPU budget within the allocation; do not use oversubscription to hide a mismatched allocation.
5. **Every AutoQC build requires both configurations.** Use the supported toolchain and CMake/CTest with repository-root `build/` configured with `AUTOQC_ENABLE_MPI=OFF` and `build-mpi/` with `AUTOQC_ENABLE_MPI=ON`. Build the same affected targets in both configurations and run the relevant tests in both; neither configuration may be omitted, and both builds and tests must pass before the change is accepted. The MPI-enabled configuration must test both local execution and the affected actual multi-rank paths; a test preset excluding the `mpi` label is not sufficient. Keep the compiler, standard library, optimization, ISA, numerical backend and other applicable features identical so the comparison isolates MPI. Treat these as one required validation pair; they may run sequentially under resource limits, retaining single-job builds rather than oversubscribing. Prefer focused tests over full expensive suites. Do not launch costly cluster jobs, large MPI runs, or download/build third-party toolchains without an explicit request. Report environmental blockers and the incomplete pair rather than claiming validation.
   **MPI performance is a release gate.** MPI support must not cause a material performance regression; only measured communication costs are permissible overhead. Compare the no-MPI local path with the MPI-enabled local/one-rank path, and compare hybrid layouts at the same total CPU budget, numerical accuracy and workload with verified affinity. Do not excuse extra computation, allocations, copying, serialization, synchronization or load imbalance as communication cost. Separate measured communication time from local work and report measurement noise; investigate and fix repeatable material non-communication regressions before accepting the change. Functional test success alone does not establish this performance gate; if performance was not measured, state that it remains unverified.
6. **Format after C++ edits.** At the end of the implementation, run `clang-format` on **only the C++ headers/sources you changed**, using the repository `.clang-format` (or Google fallback if absent). Do not reformat untouched files or generated sources. If `clang-format` is unavailable, say so explicitly. For CMake/documentation-only work, formatting C++ files is unnecessary.
7. **Validate changes.** Rebuild/retest relevant targets after formatting when practical. New public behavior needs focused tests, including failure and resource-lifetime cases. Performance changes should include an appropriate before/after benchmark; do not run massive benchmarks by default.
8. **Report precisely.** State changed files, behavior, checks actually run, any unrun tests or formatting, measurements (if any), and unresolved risks. Never imply a build, test, benchmark, tool run, or Git action occurred when it did not.
9. **Isolate DMRG implementation failures.** This rule covers code errors, backend diagnostics, hangs, and similar failures. Handle theoretical questions in the corresponding method validation. First inspect AutoQC's Block2 calls, inputs, and runtime configuration. Then bypass AutoQC and reproduce the case with a standalone Python script that invokes Block2 directly or through PySCF, using equivalent inputs and the relevant MPI/OpenMP layout. If the same failure reproduces with valid inputs, classify it as an upstream Block2 bug and save the complete report in `tmp/b2_bug/`. Include the standalone reproducer and inputs, dependency versions, launch command and layout, expected and observed behavior, and raw logs. Defer the upstream fix and continue independent AutoQC work.
   If the independent Python check cannot reproduce the failure or cannot run the equivalent configuration, record that outcome and leave the upstream classification unconfirmed.

## 13. Performance optimization workflow

Apply this workflow to requested performance work and nontrivial changes to numerical hot paths. Ordinary edits require only relevant existing checks. The goal is measurable improvement in time-to-solution, memory use, or scalability while preserving scientific correctness, output contracts, portability, and explicit resource ownership.

### 1. Establish the experiment

- Inspect the current source, build configuration, tests, and benchmark entry points. Reuse existing utilities and harnesses; do not invent targets or build a new profiling framework.
- Freeze representative cases before editing. Record input identity, numerical parameters, precision, screening, convergence criteria, output representation, workspace budget, timing boundaries, and cache/prepared-object reuse.
- Distinguish complete public-API/end-to-end time, phase time, and prepared/kernel time. For integrals, preserve s1/s4/s8 scope and count candidate, screened, and executed quartets. For iterative solvers, record iterations, residuals, and total convergence time.
- Record baseline/candidate identities, compiler and effective flags, ISA, actual loaded libraries, CPU/NUMA topology, affinity, MPI ranks, OpenMP threads, and BLAS threads. Obtain version identity from available metadata or hashes without violating existing Git restrictions.
- Set a bounded runtime, memory, repetition, and profiling budget. AutoQC builds, including performance/profiling configurations, follow the paired `build/` and `build-mpi/` requirement in section 12. Keep experimental drivers, standalone probes, saved artifacts, logs and reports under `./tmp/perf/<experiment-id>/` or an existing equivalent location under `./tmp/`.
- Do not change precision, screening, convergence, output scope, or timing boundaries to meet a speed target. Explicitly requested algorithm/accuracy changes require a separate comparison at the agreed scientific accuracy.

### 2. Prepare tools and measurement builds

- Use existing optimized builds for baselines. For profiling, retain production optimization and add the symbols/unwinding support the collector needs. Inspect actual flags rather than assuming `RelWithDebInfo` equals Release.
- Keep acceptance measurements free of profiler, sanitizer, coverage, and PGO-training instrumentation. Keep compiler, runtime, ISA, and threading changes separate from source-code experiments.
- Treat profilers as development tools or optional instrumentation backends, not mandatory dependencies of the public SDK.
- In a supported Intel performance environment, provision VTune with its official MCP server during environment setup. At task start, verify the installed version, installation README, advertised MCP tools, supported analyses, and permissions.
- Prefer VTune MCP for supported collection and reporting. Use the official CLI when MCP is unavailable or lacks the required operation. Do not invent MCP tool names, schemas, endpoints, or installation commands.
- Keep Intel Advisor as a primary tool for CPU loop/vectorization and Roofline work, and for relevant threading/offload design decisions. Do not omit it merely because VTune is available.
- Reuse existing installations. Missing tools or permissions must be reported explicitly; continue with useful available measurements. Tool setup does not override existing restrictions on downloads, toolchains, system configuration, or cluster jobs.

### 3. Measure the baseline

- Pass the relevant numerical and resource checks first, then measure the frozen cases with the existing harness.
- Use hyperfine when command-level repetition is useful. Use Google Benchmark for independent C++ kernels when already available or technically justified as a development dependency.
- Measure internally threaded kernels with wall time; for Google Benchmark latency measurements, use `UseRealTime()`. Use runtime inputs and consume/verify outputs to prevent dead-code elimination or constant folding.
- Separate cold-start, warmed-data, and prepared-execution cases. Program-level warmup does not preserve workspace from a terminated process.
- On Slurm, use an allocated compute node and verified placement. Keep A/B within the same allocation and comparable cpusets where practical. Record NUMA policy and actual runtime configuration.
- Avoid OpenMP/BLAS oversubscription. Use single-thread BLAS as the initial comparison when the outer task/tile layer already uses OpenMP; evaluate other layouts explicitly.
- Remeasure external references such as PySCF in the current comparable environment. Do not compute new speedups using historical reference timings.
- Save raw samples, work counts, correctness results, and environment information before optimizing.

### 4. Locate the bottleneck with the appropriate tools

Start with phase timing and a representative execution profile. Use VTune through MCP on supported Intel systems, Linux perf for general Linux sampling/counters, or AMD uProf on suitable AMD systems.

Read self versus inclusive costs, calling context, worker/rank distribution, and the critical path. Do not equate accumulated CPU-sample percentages with end-to-end wall-time fractions.

Select additional analyses from evidence; running every tool is not a requirement:

| Question | Tools | Required evidence |
|---|---|---|
| Where is execution time spent? | VTune MCP/CLI, perf, AMD uProf | Hotspots, call stacks, phase significance, collection scope |
| Which CPU loops need SIMD or locality work? | Intel Advisor + Clang optimization remarks | Hot-loop locations, vectorization blockers, trip counts, relevant Roofline/access results |
| Why do threads wait or scale poorly? | VTune, HPCToolkit/OMPT; Advisor for design modeling | Work distribution, waits, affinity, task granularity, runtime support |
| Are allocations or temporary buffers expensive? | heaptrack + autoqc allocator/workspace counters | Allocation count/stacks, logical peak, backing capacity, process memory |
| Is performance limited by memory traffic or NUMA? | VTune/uProf, LIKWID, Advisor memory analysis | Memory level, access pattern, traffic definition, placement, bandwidth evidence |
| Is MPI scaling limited by communication or imbalance? | mpiP or HPCToolkit; Score-P/Scalasca when needed | Per-rank work/time, communication calls, wait causes, critical path |
| Is HDF5/out-of-core I/O limiting performance? | Darshan | Access sizes/counts, I/O layers, rank distribution; compatible instrumentation |
| Is a GPU path inefficient? | Nsight Systems, then Nsight Compute | Transfer/launch/synchronization timeline, followed by selected kernel metrics |
| Does a proven hotspot need instruction/code-layout analysis? | llvm-mca, assembly inspection; PGO/ThinLTO/BOLT experiments | Relevant instruction or frontend evidence, then actual runtime validation |

Use Massif/Callgrind for suitably small diagnostic cases when useful. Static models, simulated caches, and profiler runtimes do not replace acceptance measurements.

#### Intel Advisor procedure

- For substantial CPU integral/tensor-kernel work, use Survey to identify hot loops. Collect Trip Counts/FLOP data when assessing execution counts or Roofline limits. Keep the binary, input, and execution configuration consistent across collections.
- Investigate selected loops with Memory Access Patterns or Dependencies only when needed; both are expensive refinements. Use loop selections from actual reports or source locations.
- Distinguish basic Cache-Aware Roofline from memory-level results. State the traffic/operation definitions, memory level, and measured versus simulated quantities.
- Use Threading/Suitability or Offload Modeling for relevant design decisions. Record target assumptions, overheads, and transfer costs; validate predictions after implementation.
- Use the installed MPI-aware procedure for distributed cases. Do not assume the Roofline shortcut or profiling the launcher captures all ranks.

Combine Advisor evidence with Clang `-Rpass`, `-Rpass-missed`, `-Rpass-analysis`, and saved optimization records for the relevant passes. Inspect assembly only where it resolves a concrete uncertainty.

Observed absence of dependence is not proof for all inputs. Establish aliasing, alignment, lifetime, and numerical legality before forcing vectorization or parallelism.

#### Collection discipline

- Start with bounded representative inputs and regions. Add an expensive analysis only to resolve a specific uncertainty; avoid overlapping profilers unless explicitly supported.
- Verify symbols, stack quality, event support, runtime support, and rank/thread coverage before trusting a report.
- For each claim, distinguish measured evidence, modeled estimates, and inference. Low IPC or generic cache misses alone do not establish a specific root cause.
- Preserve raw tool results and readable exports. Missing counters, denied permissions, and parser failures are unavailable evidence, not zero values.
- If Advisor or a platform analysis is unavailable, record the gap and use the best supported alternative; do not present different analyses as equivalent.

### 5. Form one hypothesis and make a focused change

- State the measured bottleneck, proposed mechanism, expected metric change, likely end-to-end significance, and possible regressions before editing.
- Change one primary mechanism per experiment. Prefer eliminating redundant work, allocations, temporary traffic, communication, and I/O before adding SIMD specialization or instruction-level complexity.
- Preserve explicit allocator/workspace ownership, budget enforcement, asynchronous lifetimes, portable fallbacks, and defined behavior. A prepared hot kernel must not acquire new upstream heap memory.
- Do not introduce unvalidated fast-math, reduced precision, aliasing/alignment assumptions, unguarded native-ISA requirements, or unrelated refactors.
- Run focused correctness checks and a small representative benchmark during iteration. Use another profile only when needed to confirm the mechanism or explain the result.
- Reject ineffective experiments promptly. Stop expanding tests or analyses when the relevant risks and acceptance conditions have been resolved.

### 6. Validate correctness and independent performance

- Reuse established numerical tolerances and independent references. Check the affected real/complex, symmetry/conjugation, indexing, tail, screening, lifecycle, and parallel-ownership cases.
- Report logical live/peak bytes, allocator backing capacity, and process/node memory separately. Pool suballocations are not additional backing capacity; summed rank RSS peaks are not automatically simultaneous node usage.
- For MPI, consider the slowest rank and critical path. Distinguish compute imbalance from communication cost. Do not double-count nested or overlapping phases/I/O layers.
- Use comparable uninstrumented Release binaries for final A/B measurements. Profiler, sanitizer, PGO-training, and GPU-replay timings must not enter the final speedup.
- Calibrate noise with A/A when needed, then use randomized pairs or balanced ABBA blocks. Preserve raw samples, run order, and cache/reuse policy.
- Use the existing case-specific repetition policy. For short mdgint cases, retain at least seven paired groups as the initial protocol; add bounded repetitions only if needed to resolve uncertainty.
- Define the statistical unit as process repetitions or predetermined pairs/blocks. Repeated prepared calls within one process require state and correlation analysis; inner-loop iterations are not independent samples.
- Report per-case timings, sample counts, dispersion, speedup, and worst regression. Use paired uncertainty estimates for small effects or disputed gates. Mark unresolved results inconclusive.
- Report kernel and relevant end-to-end results separately. Include work counts and solver iterations so reduced work is distinguishable from faster execution.
- Accept a change only when correctness and resource contracts pass and measured benefit justifies its complexity. Do not accept a repeatable runtime regression greater than 5% on mdgint default paths; use existing calibrated policies elsewhere.
- Keep the simpler implementation when improvement is unproven. Aggregate gains must not hide important individual regressions.

### 7. Preserve evidence and write the performance report

Keep the following artifacts in the experiment directory. Reuse equivalent existing formats; no new framework is required.

| Artifact | Minimum contents |
|---|---|
| Experiment/environment record | Cases, input/version identities, effective build/runtime configuration, timing and scientific contracts, execution budget |
| Raw measurements | Baseline/candidate/external-reference samples, run order, work counts, phase times, iteration counts |
| Tool results | Versions, commands or MCP arguments, collection scope, native result files, CSV/JSON/text exports, useful Roofline HTML |
| Correctness/resource results | Checks actually run, references/tolerances, errors/residuals, memory and lifecycle results |
| Performance report | Evidence, hypothesis, changes, per-case comparison, uncertainty, worst regression, decision, unresolved gaps |

Before editing, record the baseline and hypothesis; during experiments, append observations; at completion, finalize the report. Do not overwrite earlier raw results or silently redefine the baseline.

The report must contain:

1. **Objective and contract:** cases, scope, numerical requirements, and budgets.
2. **Environment and baseline:** executable/source identities, effective configuration, raw measurements.
3. **Tool evidence:** tool/analysis, target region, artifact path, finding, and collection limitations.
4. **Hypothesis and changes:** expected mechanism, actual edits, and any environment changes.
5. **Correctness and resources:** executed checks, errors/residuals, ownership and memory results.
6. **Performance:** per-case baseline/candidate times, speedup, dispersion/uncertainty, end-to-end impact, and worst regression.
7. **Decision:** accept, reject, or inconclusive; remaining bottleneck and any unrun checks.

Use `speedup = baseline_time / candidate_time` and `runtime reduction = 1 - candidate_time / baseline_time`; label them correctly.

The final user-facing summary must state what changed, why, what actually ran, the measured outcome, and where the evidence is saved. Never claim a speedup, successful check, installation, or MCP connection that was not verified.

### Official tool references

- [Intel Advisor CPU/Memory Roofline workflow](https://www.intel.com/content/www/us/en/docs/advisor/user-guide/2025-1/run-cpu-roofline-perspective-from-command-line.html)
- [Intel Advisor capabilities](https://www.intel.com/content/www/us/en/developer/tools/oneapi/advisor.html)
- [VTune release notes and MCP availability](https://www.intel.com/content/www/us/en/developer/articles/release-notes/vtune-profiler/current.html)
- [Google Benchmark guide](https://google.github.io/benchmark/user_guide.html)
- [Clang optimization reports](https://clang.llvm.org/docs/UsersManual.html)
- [Linux perf access controls](https://docs.kernel.org/admin-guide/perf-security.html)

Use installed-version documentation and actual tool schemas for commands and supported features.

### Final decision rule

Choose the **smallest correct implementation that preserves autoqc's explicit memory, local/distributed-data, and scientific contracts, and delivers the best measured performance**. Keep user-facing APIs flexible; do not hide allocation, communication, I/O, or changes in scientific meaning for convenience.
