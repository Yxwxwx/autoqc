#ifndef AUTOQC_CI_DMRG_HPP
#define AUTOQC_CI_DMRG_HPP

#include "utils/cast.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <block2.hpp>  // IWYU pragma: keep
#include <charconv>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <ios>
#include <istream>
#include <iterator>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <core/allocator.hpp>
#include <core/expr.hpp>
#include <core/integral.hpp>
#include <core/integral_general.hpp>  // IWYU pragma: export
#include <core/matrix.hpp>
#include <core/operator_functions.hpp>
#include <core/rule.hpp>
#include <core/sparse_matrix.hpp>
#include <core/spin_permutation.hpp>
#include <core/state_info.hpp>  // IWYU pragma: export
#include <core/symbolic.hpp>
#include <core/symmetry.hpp>
#include <core/tensor_functions.hpp>
#include <core/utils.hpp>
#include <dmrg/determinant.hpp>
#include <dmrg/dmrg_driver.hpp>
#include <dmrg/effective_hamiltonian.hpp>
#include <dmrg/general_mpo.hpp>
#include <dmrg/general_npdm.hpp>
#include <dmrg/moving_environment.hpp>
#include <dmrg/mpo.hpp>
#include <dmrg/mpo_simplification.hpp>
#include <dmrg/mps.hpp>
#include <dmrg/mps_unfused.hpp>
#include <dmrg/parallel_mpo.hpp>
#include <dmrg/parallel_simple.hpp>
#include <dmrg/qc_mpo.hpp>
#include <dmrg/state_averaged.hpp>
#include <dmrg/sweep_algorithm.hpp>

#if defined(AUTOQC_USE_MPI) && defined(_HAS_MPI)
#include <mpi.h>

#include <core/parallel_mpi.hpp>
#endif

#include "ci/dmrg_partner.hpp"
#include "ci/integrals.hpp"
#include "ci/space.hpp"
#include "mol/basis.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/group_action.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/timer.hpp"

namespace autoqc {

struct DMRGOptions {
  std::size_t stack_bytes = 256UZ * 1024 * 1024;
  std::size_t bond_dimension = 500;
  int sweeps = 30;
  int threads = 1;
  int twice_spin = 0;  // 2S in SU2, 2M_S in SZ.
  double energy_tolerance = 1e-5;
  double davidson_tolerance = 0.;  // Zero uses the sweep schedule.
  std::uint32_t seed = 1234;
  // Preserve partial aggregate initialization under
  // -Wmissing-field-initializers.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const block2::ubond_t> bond_dimensions{};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const double> noises{};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const double> davidson_thresholds{};
  std::size_t initial_bond_dimension = 0;
  double cutoff = 1e-14;
  int davidson_max_iterations = 5000;
  int davidson_soft_max_iterations = 4000;
  bool two_site_only = false;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view mps_directory{};
};

// Site charges compose by XOR. In SGF they are relative to the fixed
// particle-number character used by the caller's parent representation.
// Root weights share one truncation basis within the selected sector.
struct DMRGSector {
  // Preserve partial aggregate initialization under
  // -Wmissing-field-initializers.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::uint16_t> site_irreps{};
  std::uint16_t irrep = 0;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const double> root_weights{};
  std::optional<int> twice_spin = std::nullopt;
  double final_davidson_threshold = 0.;  // Block2 uses a squared residual.
  int row_swap_sign = 0;  // Even SGF, adjacent spinor rows of -i sigma_x.
  double model_sweep_energy_tolerance =
      0.;  // One extra sweep for a single root.
};

struct DMRGSweepReport {
  std::size_t sweeps = 0;
  double discarded_weight = 0.;
  std::optional<double> energy_change = std::nullopt;
  double davidson_threshold = 0.;
  std::size_t bond_dimension = 0;
};

struct DMRGStateRoot {
  std::size_t sector = 0, root = 0, partner = 0;
};

struct DMRGNPDMProfile {
  std::size_t sweeps = 0, fragment_peak_bytes = 0, fragment_total_bytes = 0;
  std::size_t environment_stack_bytes = 0;
  std::size_t fragment_read_bytes = 0, fragments_read = 0;
  double sweep_seconds = 0., sort_seconds = 0., fragment_reduce_seconds = 0.;
};

enum class DMRGSolveMode : std::uint8_t { kInitial, kTrial, kModel };

template <class T>
class DMRGResponseSession;

inline std::uint64_t NextDMRGAcceptedMPSVersion() noexcept {
  static std::atomic<std::uint64_t> next{1};
  auto version = next.load(std::memory_order_relaxed);
  while (version != 0 && !next.compare_exchange_weak(
                             version, version + 1, std::memory_order_relaxed)) {
  }
  return version;
}

// Owns one block2 frame and its MPS. A separate shared MPS directory lets
// distributed participants keep their operator scratch local.
template <block2::ElemOpTypes mode = block2::ElemOpTypes::SU2, class T = double>
class DMRGSolver {
  friend class DMRGResponseSession<T>;
  static constexpr bool kRestricted = mode == block2::ElemOpTypes::SU2;
  static constexpr bool kCollinear = mode == block2::ElemOpTypes::SZ;
  static_assert(kRestricted || kCollinear || mode == block2::ElemOpTypes::SGF);
  static_assert(std::same_as<T, double> ||
                (mode == block2::ElemOpTypes::SGF &&
                 std::same_as<T, std::complex<double>>));
  using Symmetry = std::conditional_t<
      kRestricted, block2::SU2,
      std::conditional_t<kCollinear, block2::SZ, block2::SGF>>;
  using MPS = block2::MPS<Symmetry, T>;
  struct Partner {
    DMRGStateRoot source;
    BasisDigest action;
    std::shared_ptr<MPS> mps;
  };
  struct State {
    std::shared_ptr<MPS> accepted, model, trial;
    DMRGSweepReport accepted_report{}, trial_report{};
    BasisDigest identity{};
    std::optional<BasisDigest> accepted_frame, trial_frame;
    std::size_t sites = 0, electrons = 0, roots = 0;
    bool model_trial = false;
  };

 public:
  using Scalar = T;
  static constexpr bool kSpinAdapted = kRestricted;

  DMRGSolver(std::string_view scratch, Allocator allocator,
             std::size_t byte_limit, DMRGOptions options = {},
             ExecutionContext* context = nullptr)
      : resource_(allocator), context_(context), options_(options) {
    Phase([&] {
      byte_limit_ =
          context ? std::min(byte_limit, context->MemoryLimit()) : byte_limit;
      ArrayRequire(
          !scratch.empty() && scratch.find('\0') == scratch.npos &&
              options.mps_directory.find('\0') == options.mps_directory.npos &&
              !block2::frame_<double>(),
          ArrayErrorCode::kLayout);
      ArrayRequire(
          options.stack_bytes > 0 && options.stack_bytes <= byte_limit_,
          ArrayErrorCode::kWorkspace);
      ArrayRequire(options.threads > 0 &&
                       (!context || options.threads <= context->ThreadLimit()),
                   ArrayErrorCode::kThread);
#if defined(_OPENMP)
      ArrayRequire(options.threads <= omp_get_num_procs(),
                   ArrayErrorCode::kThread);
#endif
      ArrayRequire(options.sweeps > 0 && options.bond_dimension > 0 &&
                       options.bond_dimension <=
                           std::numeric_limits<block2::ubond_t>::max() &&
                       options.initial_bond_dimension <=
                           std::numeric_limits<block2::ubond_t>::max() &&
                       std::isfinite(options.cutoff) && options.cutoff >= 0. &&
                       options.davidson_soft_max_iterations > 0 &&
                       options.davidson_max_iterations >=
                           options.davidson_soft_max_iterations &&
                       std::isfinite(options.energy_tolerance) &&
                       options.energy_tolerance >= 0 &&
                       std::isfinite(options.davidson_tolerance) &&
                       options.davidson_tolerance >= 0,
                   ArrayErrorCode::kNumeric);
      const auto sweeps = as<std::size_t>(options.sweeps);
      ArrayRequire(options.bond_dimensions.size() <= sweeps &&
                       options.noises.size() <= sweeps &&
                       options.davidson_thresholds.size() <= sweeps,
                   ArrayErrorCode::kShape);
      ArrayRequire(std::ranges::all_of(options.bond_dimensions,
                                       [](auto m) { return m > 0; }) &&
                       std::ranges::all_of(options.noises,
                                           [](double x) {
                                             return std::isfinite(x) && x >= 0.;
                                           }) &&
                       std::ranges::all_of(
                           options.davidson_thresholds,
                           [](double x) { return std::isfinite(x) && x > 0.; }),
                   ArrayErrorCode::kNumeric);
      bond_dimensions_.assign(options.bond_dimensions.begin(),
                              options.bond_dimensions.end());
      noises_.assign(options.noises.begin(), options.noises.end());
      davidson_thresholds_.assign(options.davidson_thresholds.begin(),
                                  options.davidson_thresholds.end());
      states_.resize(1);
      options_.bond_dimensions = {};
      options_.noises = {};
      options_.davidson_thresholds = {};
      options_.mps_directory = {};
    });
    if (context_) {
      context_->MatchWords(std::array<std::uint64_t, 15>{
          as<std::uint64_t>(mode), sizeof(Scalar), options.stack_bytes,
          options.bond_dimension, as<std::uint64_t>(options.sweeps),
          as<std::uint64_t>(options.threads),
          std::bit_cast<std::uint64_t>(options.energy_tolerance),
          std::bit_cast<std::uint64_t>(options.davidson_tolerance),
          as<std::uint64_t>(as<std::int64_t>(options.twice_spin)), options.seed,
          options.initial_bond_dimension,
          std::bit_cast<std::uint64_t>(options.cutoff),
          as<std::uint64_t>(options.davidson_max_iterations),
          as<std::uint64_t>(options.davidson_soft_max_iterations),
          options.two_site_only});
      BasisHash schedule;
      schedule.Word(bond_dimensions_.size());
      for (auto bond : bond_dimensions_) {
        schedule.Word(bond);
      }
      for (const auto values :
           {std::span<const double>(noises_),
            std::span<const double>(davidson_thresholds_)}) {
        schedule.Word(values.size());
        for (auto value : values) {
          schedule.Word(std::bit_cast<std::uint64_t>(value));
        }
      }
      std::array<std::uint64_t, sizeof(BasisDigest)> words{};
      std::ranges::copy(schedule.Finish(), words.begin());
      context_->MatchWords(words);
    }
    try {
      Phase([&] {
        driver_.emplace(options.stack_bytes, std::string(scratch), "",
                        options.threads);
        if (!options.mps_directory.empty()) {
          auto& directory = block2::frame_<double>()->mps_dir;
          directory.assign(options.mps_directory);
          ArrayRequire(block2::Parsing::path_exists(directory),
                       ArrayErrorCode::kLayout);
        }
#if defined(AUTOQC_USE_MPI) && defined(_HAS_MPI)
        if (context_ && context_->Size() > 1) {
          auto communicator = std::allocate_shared<BorrowedCommunicator>(
              std::pmr::polymorphic_allocator<BorrowedCommunicator>(&resource_),
              *context_);
          driver_->prule = std::allocate_shared<Rule>(
              std::pmr::polymorphic_allocator<Rule>(&resource_),
              block2::ParallelSimpleTypes::IJ, communicator);
        }
#else
        ArrayRequire(!context_ || context_->Size() == 1,
                     ArrayErrorCode::kCommunication);
#endif
      });
    } catch (...) {
      driver_.reset();
      throw;
    }
    if (context_) {
      context_->RetainResource();
    }
  }

  ~DMRGSolver() {
    ClearPartners();
    ClearDensityScratch();
    states_.clear();
    driver_.reset();
    if (context_) {
      context_->ReleaseResource();
    }
  }

  DMRGSolver(const DMRGSolver&) = delete;
  DMRGSolver& operator=(const DMRGSolver&) = delete;

  void PrepareSectors(std::size_t slots, const ExecutionContext& context) {
    context.Require(
        (context_ == &context || (!context_ && context.Size() == 1)) &&
            options_.threads <= context.ThreadLimit(),
        ArrayErrorCode::kLayout);
    context.MatchWords(std::array<std::uint64_t, 1>{slots});
    context.Validate([&] {
      ArrayRequire(
          slots && std::ranges::none_of(states_,
                                        [](const auto& state) {
                                          return as<bool>(state.accepted);
                                        }),
          ArrayErrorCode::kLayout);
      states_.resize(slots);
      selected_ = 0;
    });
  }

  void SelectSector(std::size_t slot) {
    if (context_) {
      context_->MatchWords(std::array<std::uint64_t, 1>{slot});
    }
    ArrayRequire(slot < states_.size(), ArrayErrorCode::kBounds);
    selected_ = slot;
  }

  std::size_t StackBytes() const {
    return options_.stack_bytes;
  }

  std::string_view MPSScratch() const {
    return block2::frame_<double>()->mps_dir;
  }

  bool HasTrial() const {
    return as<bool>(Current().trial);
  }

  void ClearModel() {
    ArrayRequire(!HasTrial(), ArrayErrorCode::kLayout);
    Current().model.reset();
  }

  void ClearSectors() {
    ClearPartners();
    accepted_mps_version_ = 0;
    for (auto& state : states_) {
      state = {};
    }
    states_.resize(1);
    selected_ = 0;
    driver_slot_ = kMaxAllocation;
  }

  // A process-local identity for the accepted state files of this solver.
  std::uint64_t CaptureAcceptedMPSVersion() noexcept {
    if (accepted_mps_version_ == 0) {
      accepted_mps_version_ = NextDMRGAcceptedMPSVersion();
    }
    return accepted_mps_version_;
  }

  // The token's allocator remains valid after the last borrowed reference.
  template <class Owner>
  std::weak_ptr<const void> BorrowLifetime(Allocator allocator, Owner owner) {
    if (!lifetime_) {
      lifetime_ = std::allocate_shared<char>(
          ResourceAllocator<char, Owner>(allocator, std::move(owner)), 0);
    }
    return lifetime_;
  }
  ExecutionContext* BoundContext() const noexcept {
    return context_;
  }

  bool MatchesAcceptedMPSVersion(const ExecutionContext& context,
                                 std::uint64_t version) const {
    return (context_ == &context || (!context_ && context.Size() == 1)) &&
           version != 0 && version == accepted_mps_version_ &&
           std::ranges::all_of(states_, [](const State& state) {
             return state.accepted && !state.trial;
           });
  }

  // Opaque block2 payload for an atomic checkpoint writer. The archive is
  // consumed on rank zero and copied through caller-owned bounded scratch.
  void SaveAcceptedMPS(std::ostream& archive, std::span<char> buffer) const {
    Phase([&] {
      ArrayRequire(!buffer.empty() && !states_.empty() &&
                       std::ranges::all_of(states_,
                                           [](const State& state) {
                                             return state.accepted &&
                                                    !state.trial;
                                           }),
                   ArrayErrorCode::kLayout);
      if (context_ && context_->Rank() != 0) {
        return;
      }
      WriteArchiveWords(archive, MPSArchiveHeader());
      for (const auto& state : states_) {
        const auto& report = state.accepted_report;
        WriteArchiveWords(
            archive,
            std::array<std::uint64_t, 8>{
                state.sites, state.electrons, state.roots, report.sweeps,
                std::bit_cast<std::uint64_t>(report.discarded_weight),
                std::bit_cast<std::uint64_t>(
                    report.energy_change.value_or(-1.)),
                std::bit_cast<std::uint64_t>(report.davidson_threshold),
                report.bond_dimension});
        WriteArchiveWords(archive, state.identity);
        state.accepted->info->save_data(archive);
        VisitMPSFiles<true>(
            *state.accepted, state.sites, state.roots,
            [&](const std::string& path, bool present) {
              if (!present) {
                WriteArchiveWords(archive, std::array<std::uint64_t, 1>{0});
                return;
              }
              std::ifstream input(path, std::ios::binary | std::ios::ate);
              const auto length = as<std::streamoff>(input.tellg());
              ArrayRequire(length > 0, ArrayErrorCode::kBackend);
              WriteArchiveWords(archive, std::array{as<std::uint64_t>(length)});
              input.seekg(0);
              CopyArchiveBytes(input, archive, buffer, length);
            });
      }
    });
  }

  // Each rank opens the same immutable archive. The native tensors are
  // materialized once in the configured shared MPS scratch directory.
  void RestoreAcceptedMPS(std::istream& archive, std::span<char> buffer) {
    const bool root = !context_ || context_->Rank() == 0;
    std::pmr::vector<State> loaded(&resource_);
    Phase([&] {
      ArrayRequire(
          !buffer.empty() &&
              std::ranges::none_of(
                  states_, [](auto& s) { return s.accepted || s.trial; }),
          ArrayErrorCode::kLayout);
      const auto expected = MPSArchiveHeader();
      decltype(MPSArchiveHeader()) header{};
      ReadArchiveWords(archive, header);
      ArrayRequire(header == expected, ArrayErrorCode::kLayout);
      loaded.resize(states_.size());
      for (auto slot = 0UZ; slot < loaded.size(); ++slot) {
        auto& state = loaded[slot];
        std::array<std::uint64_t, 8> record{};
        ReadArchiveWords(archive, record);
        const auto [sites, electrons, roots, sweeps, discarded, change,
                    threshold, bond] = record;
        ArrayRequire(sites >= 2 &&
                         sites < std::numeric_limits<std::uint16_t>::max() &&
                         electrons <= 2 * sites && roots > 0 &&
                         std::in_range<int>(roots) &&
                         std::in_range<std::size_t>(sweeps) && bond > 0 &&
                         std::in_range<block2::ubond_t>(bond),
                     ArrayErrorCode::kLayout);
        state.sites = sites;
        state.electrons = electrons;
        state.roots = roots;
        auto& report = state.accepted_report;
        report = {static_cast<std::size_t>(sweeps),
                  std::bit_cast<double>(discarded),
                  {},
                  std::bit_cast<double>(threshold),
                  static_cast<std::size_t>(bond)};
        const auto delta = std::bit_cast<double>(change);
        ArrayRequire(
            std::isfinite(report.discarded_weight) &&
                std::isfinite(report.davidson_threshold) &&
                report.davidson_threshold > 0. &&
                (delta == -1. || (std::isfinite(delta) && delta >= 0.)),
            ArrayErrorCode::kNumeric);
        if (delta != -1.) {
          report.energy_change = delta;
        }
        ReadArchiveWords(archive, state.identity);
        using Info = block2::MPSInfo<Symmetry>;
        using MultiInfo = block2::MultiMPSInfo<Symmetry>;
        using Multi = block2::MultiMPS<Symmetry, T>;
        const auto info_pos = archive.tellg();
        std::array<int, 1> info_sites{};
        ReadArchiveWords(archive, info_sites);
        ArrayRequire(info_sites[0] == static_cast<int>(sites),
                     ArrayErrorCode::kLayout);
        archive.seekg(info_pos);
        const auto restore_info = [&](auto info) {
          using InfoType = typename decltype(info)::element_type;
          using StateType =
              std::conditional_t<std::same_as<InfoType, Info>, MPS, Multi>;
          info->load_data(archive);
          ArrayRequire(as<bool>(archive), ArrayErrorCode::kBackend);
          info->tag = "AUTOQC-MPS-RESTORE-" + std::to_string(slot);
          state.accepted = std::allocate_shared<StateType>(
              std::pmr::polymorphic_allocator<StateType>(&resource_), info);
        };
        if (roots == 1) {
          restore_info(std::allocate_shared<Info>(
              std::pmr::polymorphic_allocator<Info>(&resource_), 0));
        } else {
          restore_info(std::allocate_shared<MultiInfo>(
              std::pmr::polymorphic_allocator<MultiInfo>(&resource_), 0));
        }
        VisitMPSFiles<false>(
            *state.accepted, sites, roots,
            [&](const std::string& path, bool required) {
              std::array<std::uint64_t, 1> length{};
              ReadArchiveWords(archive, length);
              ArrayRequire(std::in_range<std::streamoff>(length[0]) &&
                               (!required || length[0] > 0),
                           ArrayErrorCode::kLayout);
              if (root) {
                std::ofstream output(path, std::ios::binary | std::ios::trunc);
                CopyArchiveBytes(archive, output, buffer, length[0]);
                output.close();
                ArrayRequire(as<bool>(output), ArrayErrorCode::kBackend);
              } else {
                archive.seekg(static_cast<std::streamoff>(length[0]),
                              std::ios::cur);
                ArrayRequire(as<bool>(archive), ArrayErrorCode::kBackend);
              }
            });
      }
      ArrayRequire(
          archive.peek() == std::char_traits<char>::eof() && !archive.bad(),
          ArrayErrorCode::kLayout);
    });
    Phase([&] {
      for (auto& state : loaded) {
        auto& mps = *state.accepted;
        mps.load_data();
        ArrayRequire(mps.n_sites == static_cast<int>(state.sites) &&
                         mps.center >= 0 && mps.center < mps.n_sites &&
                         (mps.dot == 1 || mps.dot == 2),
                     ArrayErrorCode::kLayout);
        if (state.roots > 1) {
          const auto& weights =
              static_cast<block2::MultiMPS<Symmetry, T>&>(mps).weights;
          double sum = 0.;
          for (auto weight : weights) {
            ArrayRequire(std::isfinite(weight) && weight >= 0.,
                         ArrayErrorCode::kNumeric);
            sum += weight;
          }
          ArrayRequire(
              weights.size() == state.roots && std::abs(sum - 1.) < 1e-12,
              ArrayErrorCode::kLayout);
        }
      }
    });
    ClearPartners();
    accepted_mps_version_ = 0;
    states_.swap(loaded);
    selected_ = 0;
    driver_slot_ = kMaxAllocation;
  }

  // The incoming complete chemists' tensor is used in the supplied orbital
  // order. A trial warms from the accepted MPS and keeps its backing files.
  void SolveInto(CIHamiltonianView<Scalar> input, std::span<double> energies,
                 DMRGSector sector = {},
                 DMRGSolveMode update = DMRGSolveMode::kInitial) {
    if constexpr (kCollinear) {
      SolveInto(CISpatialHamiltonianView<Scalar>::Restricted(input), energies,
                sector, update);
    } else {
      Phase([&] {
        input.Validate();
        ArrayRequire(!input.HasCanonicalPairs() &&
                         input.layout ==
                             (kRestricted ? CIOrbitalLayout::kInterleavedSpatial
                                          : CIOrbitalLayout::kSpinOrbital),
                     ArrayErrorCode::kLayout);
      });
      Run({{input.identity},
           {input.one_body},
           {input.chemists},
           {},
           input.electrons,
           input.core_energy},
          energies, sector, update);
    }
  }

  void SolveInto(CISpatialHamiltonianView<Scalar> input,
                 std::span<double> energies, DMRGSector sector = {},
                 DMRGSolveMode update = DMRGSolveMode::kInitial)
    requires kCollinear
  {
    Phase([&] {
      input.Validate();
      ArrayRequire(input.Modes() == 2 * input.AlphaModes(),
                   ArrayErrorCode::kShape);
    });
    Run(input, energies, sector, update);
  }

  void AcceptTrial() {
    FinishTrial(true);
  }
  void RejectTrial() {
    FinishTrial(false);
  }

  DMRGSweepReport SweepReport() const {
    const auto& state = Current();
    ArrayRequire(as<bool>(state.accepted), ArrayErrorCode::kLayout);
    return state.trial ? state.trial_report : state.accepted_report;
  }

  static constexpr std::size_t kDeterminantExpansionSites = 16;

  // Additional native memory for one extracted root at a time. The trie
  // visits only prefixes of fixed-particle strings. Include both traversal
  // stacks, vector growth, and the single-root split and unfused tensors.
  std::size_t DeterminantExpansionBytes() const
    requires(!kCollinear && !kRestricted)
  {
    const auto& state = Current();
    ArrayRequire(state.sites <= kDeterminantExpansionSites && state.trial &&
                     state.accepted,
                 ArrayErrorCode::kLayout);
    const auto bond = std::max<std::size_t>(
        {state.trial->info->get_max_bond_dimension(),
         state.accepted->info->get_max_bond_dimension(),
         state.trial->info->bond_dim, state.accepted->info->bond_dim});
    const auto prefixes =
        CIDeterminantSpace::Dimension(state.sites + 2, state.electrons + 1);
    const auto stack = ArrayMultiply(
        2 * prefixes, ArraySizeAdd(ArrayMultiply(bond, sizeof(T)), 512));
    const auto tensors = ArrayMultiply(
        ArrayMultiply(8 * state.sites, sizeof(T)), ArrayMultiply(bond, bond));
    return ArraySizeAdd(stack, tensors);
  }

  // Collective root selection; the determinant order and output are used
  // only on rank zero. The caller reserves DeterminantExpansionBytes().
  void RootDeterminantsInto(bool trial, std::size_t root,
                            const CIDeterminantSpace* space,
                            std::span<T> output)
    requires(!kCollinear && !kRestricted)
  {
    if (context_) {
      context_->MatchWords(std::array<std::uint64_t, 2>{trial, root});
    }
    const auto& state = Current();
    const auto source = trial ? state.trial : state.accepted;
    std::shared_ptr<MPS> mps;
    Phase([&] {
      ArrayRequire(state.sites <= kDeterminantExpansionSites && source &&
                       root < state.roots && driver_slot_ == selected_,
                   ArrayErrorCode::kLayout);
      if (OwnsDensity(0)) {
        ArrayRequire(space && space->Modes() == state.sites &&
                         space->Electrons() == state.electrons &&
                         output.size() == space->Dimension(),
                     ArrayErrorCode::kShape);
      } else {
        ArrayRequire(output.empty(), ArrayErrorCode::kShape);
      }
    });
    Phase([&] {
      mps = state.roots == 1 ? source->deep_copy("ROOT-DET")
                             : RootMPS(source, root, "ROOT-DET");
    });
    Phase([&] {
      if (!OwnsDensity(0)) {
        return;
      }
      UseBoundarySite(mps);
      for (const auto& basis : mps->info->basis) {
        ArrayRequire(basis->n == 2 && basis->quanta[0].n() == 0 &&
                         basis->quanta[1].n() == 1,
                     ArrayErrorCode::kLayout);
      }
      mps->info->load_mutable();
      using Unfused = block2::UnfusedMPS<Symmetry, T>;
      const auto wave = std::allocate_shared<Unfused>(
          std::pmr::polymorphic_allocator<Unfused>(&resource_), mps);
      block2::DeterminantTRIE<Symmetry, T> tree(mps->n_sites);
      // Block2 requires a vector for its site-order key. Its capacity is
      // charged to the native extraction allowance.
      std::vector<std::uint8_t> key(state.sites);
      const auto visit = [&](auto&& take) {
        for (auto mask = 0UZ; mask < (1UZ << state.sites); ++mask) {
          if (as<std::size_t>(std::popcount(mask)) != state.electrons) {
            continue;
          }
          take(mask);
        }
      };
      visit([&](std::size_t mask) {
        for (auto site = 0UZ; site < state.sites; ++site) {
          key[site] = (mask >> (state.sites - 1 - site)) & 1UZ;
        }
        tree.push_back(key);
      });
      tree.evaluate(wave);
      ArrayRequire(tree.vals.size() == output.size(), ArrayErrorCode::kLayout);
      double norm = 0.;
      auto index = 0UZ;
      visit([&](std::size_t mask) {
        std::array<CIDeterminantSpace::Word, 1> bits{};
        for (auto site = 0UZ; site < state.sites; ++site) {
          if ((mask >> (state.sites - 1 - site)) & 1UZ) {
            CIDeterminantSpace::Toggle(bits, site);
          }
        }
        const auto value = tree.vals[index++];
        output[space->Rank(bits)] = value;
        norm += std::norm(value);
      });
      ArrayRequire(std::abs(norm - 1.) < 1e-8, ArrayErrorCode::kNumeric);
    });
  }

  // Overlap with the last accepted physical MPS in the same labeled site
  // basis. A caller comparing different orbital frames must account for
  // the orbital rotation independently.
  double TrialSiteOverlap(std::size_t prior, std::size_t candidate) {
    MatchDensity(5, prior, candidate, 0);
    Phase([&] {
      ArrayRequire(HasTrial() && driver_slot_ == selected_,
                   ArrayErrorCode::kLayout);
    });
    const auto& state = Current();
    std::shared_ptr<MPS> bra, ket;
    Phase([&] {
      bra =
          RootMPS(state.accepted, prior, "OVERLAP-BRA")->deep_copy("OVERLAP-L");
      ket = RootMPS(state.trial, candidate, "OVERLAP-KET")
                ->deep_copy("OVERLAP-R");
    });
    const double value = std::abs(SiteOverlap(bra, ket));
    ArrayRequire(std::isfinite(value) && value <= 1. + 1e-8,
                 ArrayErrorCode::kNumeric);
    return std::min(value, 1.);
  }

  // Contract <bra|Theta|ket> on the original site chain. Each adjacent
  // Kramers pair is a two-site monomial action with its fermion sign.
  double KramersSiteOverlap(std::size_t bra_root, std::size_t ket_root,
                            const MonomialAntiunitaryAction& reversal,
                            Allocator allocator, std::size_t limit,
                            double* ordinary_overlap = nullptr)
    requires std::same_as<Scalar, std::complex<double>>
  {
    MatchDensity(ordinary_overlap ? 8 : 6, bra_root, ket_root, 0);
    Phase([&] {
      ArrayRequire(Current().roots >= 2 &&
                       Current().sites == reversal.Dimension() &&
                       Current().sites % 2 == 0 && reversal.SquareSign() == -1,
                   ArrayErrorCode::kLayout);
      for (auto p = 0UZ; p < reversal.Dimension(); ++p) {
        ArrayRequire(reversal.Destinations()[p] == (p ^ 1UZ),
                     ArrayErrorCode::kLayout);
      }
    });
    return std::min(1., std::abs(SitePairOverlap<true>(
                            bra_root, ket_root, reversal.Phases(), allocator,
                            limit, ordinary_overlap)));
  }

  DMRGStateRoot KramersPartner(DMRGStateRoot representative,
                               const MonomialAntiunitaryAction& action,
                               Allocator allocator, std::size_t limit)
    requires std::same_as<T, std::complex<double>>
  {
    MatchAcceptedDensity(12, representative, representative, 0);
    BasisHash hash;
    Phase([&] {
      ArrayRequire(
          representative.partner == 0 && accepted_mps_version_ &&
              action.Dimension() == states_[representative.sector].sites &&
              action.SquareSign() == -1,
          ArrayErrorCode::kLayout);
      for (std::size_t p = 0; p < action.Dimension(); ++p) {
        ArrayRequire(action.Destinations()[p] == (p ^ 1UZ),
                     ArrayErrorCode::kLayout);
        hash.Byte(action.Phases()[p]);
      }
    });
    const auto digest = hash.Finish();
    if (context_) {
      context_->MatchWords(std::bit_cast<std::array<std::uint64_t, 4>>(digest));
    }
    const auto old = std::ranges::find_if(partners_, [&](const auto& p) {
      return p.source.sector == representative.sector &&
             p.source.root == representative.root && p.action == digest;
    });
    if (old != partners_.end()) {
      representative.partner = as<std::size_t>(old - partners_.begin()) + 1;
      return representative;
    }
    const auto accepted =
        AcceptedDensityStates(representative, representative).first;
    const auto tag = "AQ-PARTNER-" + std::to_string(partners_.size());
    const auto data_path = [&](std::string_view suffix) {
      const auto directory =
          std::filesystem::path(block2::frame_<double>()->mps_dir);
      return (directory / (tag + std::string(suffix))).string();
    };
    std::shared_ptr<MPS> mps;
    Phase([&] {
      if (OwnsDensity(0)) {
        auto chain = accepted->deep_copy("AQ-PARTNER-SOURCE");
        struct SourceFiles {
          const MPS& mps;
          explicit SourceFiles(const MPS& source) : mps(source) {}
          SourceFiles(const SourceFiles&) = delete;
          SourceFiles& operator=(const SourceFiles&) = delete;
          ~SourceFiles() {
            RemovePartnerFiles(mps);
          }
        } copied_source{*chain};
        UseBoundarySite(chain);
        chain->info->load_mutable();
        while (chain->center != 0) {
          chain->move_left(driver_->ghamil->opf->cg, nullptr);
        }
        mps = DMRGTransformAdjacentPairs(chain, action.Phases(), tag, allocator,
                                         resource_, limit);
        mps->info->save_data(data_path("-info.bin"));
      }
    });
    Phase([&] {
      if (!OwnsDensity(0)) {
        using Info = block2::MPSInfo<Symmetry>;
        auto info = std::allocate_shared<Info>(
            std::pmr::polymorphic_allocator<Info>(&resource_), 0);
        info->load_data(data_path("-info.bin"));
        mps = std::allocate_shared<MPS>(
            std::pmr::polymorphic_allocator<MPS>(&resource_), info);
        mps->load_data();
      }
      partners_.push_back({representative, digest, std::move(mps)});
    });
    representative.partner = partners_.size();
    return representative;
  }

  Scalar AcceptedKramersSewing(DMRGStateRoot bra, DMRGStateRoot ket,
                               const MonomialAntiunitaryAction& reversal,
                               Allocator allocator, std::size_t limit)
    requires std::same_as<Scalar, std::complex<double>>
  {
    MatchAcceptedDensity(11, bra, ket, 0);
    Phase([&] {
      ArrayRequire(!states_[bra.sector].trial && !states_[ket.sector].trial &&
                       states_[bra.sector].sites == reversal.Dimension() &&
                       reversal.Dimension() % 2 == 0 &&
                       reversal.SquareSign() == -1,
                   ArrayErrorCode::kLayout);
      for (std::size_t p = 0; p < reversal.Dimension(); ++p) {
        ArrayRequire(reversal.Destinations()[p] == (p ^ 1UZ),
                     ArrayErrorCode::kLayout);
      }
    });
    auto [b, k] = AcceptedDensityStates(bra, ket);
    std::shared_ptr<MPS> left, right;
    Phase([&] {
      left = b->deep_copy("SEWING-BRA");
      right = k->deep_copy("SEWING-KET");
    });
    Scalar value{};
    Phase([&] {
      if (OwnsDensity(0)) {
        UseBoundarySite(left);
        UseBoundarySite(right);
        value = ContractPairSites<true>(left, right, reversal.Phases(),
                                        allocator, limit);
        ArrayRequire(SolverFinite(value) && std::abs(value) <= 1. + 1e-8,
                     ArrayErrorCode::kNumeric);
      }
    });
    if (context_) {
      context_->Broadcast(std::span(&value, 1), 0);
    }
    return value;
  }

  // Signed expectation of the lifted parent-group row exchange.
  double RowSwapExpectation(std::size_t root, Allocator allocator,
                            std::size_t limit)
    requires std::same_as<Scalar, std::complex<double>>
  {
    MatchDensity(7, root, root, 0);
    Phase([&] {
      ArrayRequire(Current().sites % 2 == 0 && Current().electrons % 2 == 0,
                   ArrayErrorCode::kLayout);
    });
    const auto value = SitePairOverlap<false>(root, root, {}, allocator, limit);
    ArrayRequire(std::abs(value.imag()) <= 1e-8, ArrayErrorCode::kNumeric);
    return std::clamp(value.real(), -1., 1.);
  }

  // Raw SGF axes follow the written C...C D...D operator string.
  // Only root supplies writable output, even when each rank has a Block2
  // temporary density.
  template <std::size_t degree>
  void RawRDMInto(std::size_t bra_root, std::size_t ket_root,
                  NDArray<Scalar, 2 * degree> output, int root = 0)
    requires(!kCollinear && !kRestricted)
  {
    static_assert(degree >= 1 && degree <= 4);
    MatchDensity(degree, bra_root, ket_root, root);
    ReadRawRDM<degree>(output, root, Current(),
                       [&] { return DensityStates(bra_root, ket_root); });
  }

  // Uses accepted native rows with the same raw axes and owner as above.
  template <std::size_t degree>
  void RawRDMInto(DMRGStateRoot bra, DMRGStateRoot ket,
                  NDArray<Scalar, 2 * degree> output, int root = 0)
    requires(!kCollinear && !kRestricted)
  {
    static_assert(degree >= 1 && degree <= 4);
    MatchAcceptedDensity(degree, bra, ket, root);
    ReadRawRDM<degree>(output, root, states_[bra.sector],
                       [&] { return AcceptedDensityStates(bra, ket); });
  }

  // D[p,q] = sum_s <q_s^+ p_s>; G[p,q,r,s] = sum_{u,v} <r_u^+ s_v^+ q_v p_u>.
  // Only the designated rank supplies destinations.
  void SpinFreeRDMInto(std::size_t bra_root, std::size_t ket_root,
                       NDArray<Scalar, 2> one, NDArray<Scalar, 4> two,
                       int root = 0)
    requires(kRestricted || kCollinear)
  {
    MatchDensity(0, bra_root, ket_root, root);
    ReadSpinFreeRDM(one, two, root, Current(), true,
                    [&] { return DensityStates(bra_root, ket_root); });
  }

  // Uses the accepted MPS of each sector in one orbital frame. The selected
  // sector is unchanged. A spin-summed operator conserves S (SU2) or M_S (SZ).
  void SpinFreeRDMInto(DMRGStateRoot bra, DMRGStateRoot ket,
                       NDArray<Scalar, 2> one, NDArray<Scalar, 4> two,
                       int root = 0)
    requires(kRestricted || kCollinear)
  {
    MatchAcceptedDensity(0, bra, ket, root);
    const auto& left = states_[bra.sector];
    const auto allowed =
        AcceptedTarget(bra).twos() == AcceptedTarget(ket).twos();
    ReadSpinFreeRDM(one, two, root, left, allowed,
                    [&] { return AcceptedDensityStates(bra, ket); });
  }

  // Every rank participates in the native sweep and fragment reductions.
  // The sink validates the requested layout, then selects raw offsets locally.
  template <class Sink>
  DMRGNPDMProfile CollectAcceptedNPDM(DMRGStateRoot bra, DMRGStateRoot ket,
                                      std::size_t degree, Sink& sink,
                                      int root = 0)
    requires(kRestricted || (!kCollinear && !std::same_as<T, double>))
  {
    MatchAcceptedDensity(16 + degree, bra, ket, root);
    if (context_) {
      context_->MatchWords(
          std::array<std::uint64_t, 1>{as<std::uint64_t>(sink.layout)});
      context_->MatchWords(sink.site_to_active);
    }
    const auto& state = states_[bra.sector];
    const auto& right = states_[ket.sector];
    const bool owns = OwnsDensity(root);
    const auto limit = byte_limit_ - options_.stack_bytes;
    Phase([&] {
      ArrayRequire(degree <= 4 && state.sites == right.sites &&
                       state.electrons == right.electrons,
                   ArrayErrorCode::kShape);
      sink.Validate(state.sites, degree, owns);
      ArrayRequire(sink.output.size_bytes() <= limit,
                   ArrayErrorCode::kWorkspace);
    });
    DMRGNPDMProfile profile;
    const auto lq = AcceptedTarget(bra), rq = AcceptedTarget(ket);
    if (degree > state.electrons || (kRestricted && lq.twos() != rq.twos()) ||
        (degree == 0 && lq != rq)) {
      std::ranges::fill(sink.output, T{});
      return profile;
    }
    // The native unmasked sorter forms uint64 row-major strides even when
    // the destination stores only a canonical subset.
    auto raw_extent = 1UZ;
    for (std::size_t axis = 0; axis < 2 * degree; ++axis) {
      raw_extent = ArrayMultiply(raw_extent, state.sites);
    }
    auto [left, rket] = AcceptedDensityStates(bra, ket);
    if (degree == 0) {
      std::shared_ptr<MPS> b, k;
      Phase([&] {
        b = left->deep_copy("OVERLAP-L");
        k = rket->deep_copy("OVERLAP-R");
      });
      const auto overlap = SiteOverlap(b, k);
      if (owns) {
        sink.output[0] = overlap;
      }
      return profile;
    }
    constexpr std::array expressions = [] {
      if constexpr (kRestricted) {
        return std::array{"(C+D)0", "((C+(C+D)0)1+D)0",
                          "((C+((C+(C+D)0)1+D)0)1+D)0",
                          "((C+((C+((C+(C+D)0)1+D)0)1+D)0)1+D)0"};
      } else {
        return std::array{"CD", "CCDD", "CCCDDD", "CCCCDDDD"};
      }
    }();
    const auto prepare = [&](const auto& scheme) {
      Phase([&] {
        const auto n = as<int>(state.sites);
        block2::TensorFunctions<Symmetry, T> tf(driver_->ghamil->opf);
        auto counter = std::allocate_shared<block2::NPDMCounter>(
            std::pmr::polymorphic_allocator<block2::NPDMCounter>(&resource_),
            scheme->n_max_ops, n);
        for (int site = 0; site < n - 1; ++site) {
          std::uint64_t elements = 0;
          std::vector<std::vector<std::vector<std::uint64_t>>> offsets;
          tf.npdm_middle_intermediates(scheme, counter, n, site, elements,
                                       offsets);
          const auto bytes = ArrayMultiply(elements, sizeof(T));
          profile.fragment_peak_bytes =
              std::max(profile.fragment_peak_bytes, bytes);
          profile.fragment_total_bytes =
              ArraySizeAdd(profile.fragment_total_bytes, bytes);
        }
        ArrayRequire(
            profile.fragment_peak_bytes <= limit - sink.output.size_bytes(),
            ArrayErrorCode::kWorkspace);
      });
    };
    const auto collect = [&](auto& expect) {
      const auto& env = expect.me;
      struct Target {
        Sink* data;
      };
      using NativeSort = block2::TensorFunctions<Symmetry, T>;
      struct Sort final : NativeSort {
        explicit Sort(const NativeSort& native, ExecutionContext* execution,
                      DMRGNPDMProfile& counters)
            : NativeSort(native.opf), context(execution), profile(counters) {}
        std::shared_ptr<block2::GTensor<T, std::uint64_t>> npdm_sort_load_file(
            const std::string& filename, bool compressed) const override {
          std::shared_ptr<block2::GTensor<T, std::uint64_t>> fragment;
          const auto load = [&] {
            fragment = NativeSort::npdm_sort_load_file(filename, compressed);
            profile.fragment_read_bytes =
                ArraySizeAdd(profile.fragment_read_bytes,
                             std::span(*fragment->data).size_bytes());
            ++profile.fragments_read;
          };
          if (!context || context->Size() == 1) {
            load();
            return fragment;
          }
          context->Validate(load);
          // This is the same fragment reduction as ParallelTensorFunctions,
          // with collective error handling before any rank sends a payload.
          const Timer<> timer;
          context->Sum(std::span<T>(*fragment->data));
          profile.fragment_reduce_seconds += timer.Elapsed().wall;
          return fragment;
        }
        ExecutionContext* context;
        DMRGNPDMProfile& profile;
      };
      const Sort sorter(*env->mpo->tf, context_, profile);
      Target target{&sink};
      const std::vector<Target*> targets{&target};
      std::ranges::fill(sink.output, T{});
      const Timer<> timer;
      for (int site = 0; site < env->n_sites - 1; ++site) {
        const auto filename = env->get_npdm_fragment_filename(site);
        sorter.template npdm_sort<T>(env->mpo->npdm_scheme, targets, filename,
                                     env->n_sites, env->n_sites, site, false, 1,
                                     0);
      }
      profile.sort_seconds = timer.Elapsed().wall;
    };
    const Timer<> timer;
    SweepDensity(as<int>(2 * degree), expressions[degree - 1], rket, left,
                 prepare, collect, true, &profile.environment_stack_bytes);
    profile.sweeps = 1;
    profile.sweep_seconds = timer.Elapsed().wall - profile.sort_seconds;
    return profile;
  }

 private:
  using DensityEnvironment = block2::MovingEnvironment<Symmetry, T, T>;

  struct DensityFiles {
    const DensityEnvironment& environment;
    bool fragments;

    DensityFiles(const DensityEnvironment& env, bool has_fragments)
        : environment(env), fragments(has_fragments) {}
    DensityFiles(const DensityFiles&) = delete;
    DensityFiles& operator=(const DensityFiles&) = delete;
    ~DensityFiles() {
      try {
        environment.remove_partition_files();
        if (fragments) {
          for (int site = 0; site < environment.n_sites - 1; ++site) {
            std::error_code error;
            std::filesystem::remove(
                environment.get_npdm_fragment_filename(site) + ".npy", error);
          }
        }
      } catch (...) {
        msg::ReportError("Failed to remove DMRG density files");
      }
    }
  };

  Scalar SiteOverlap(const std::shared_ptr<MPS>& bra,
                     const std::shared_ptr<MPS>& ket) {
    Scalar value{};
    Phase([&] {
      if (!OwnsDensity(0)) {
        return;
      }
      driver_->align_mps_center(bra, ket);
      // The identity has one owner. The native distributed Expect would
      // otherwise visit an empty identity block on non-owning ranks.
      using Identity = block2::IdentityMPO<Symmetry, Scalar>;
      auto identity = std::allocate_shared<Identity>(
          std::pmr::polymorphic_allocator<Identity>(&resource_),
          bra->info->basis, ket->info->basis, driver_->ghamil->vacuum,
          driver_->ghamil->opf);
      identity->basis = driver_->ghamil->basis;
      auto environment = std::allocate_shared<DensityEnvironment>(
          std::pmr::polymorphic_allocator<DensityEnvironment>(&resource_),
          identity, bra, ket, "MPS-OVERLAP");
      const DensityFiles files{*environment, false};
      environment->init_environments(false);
      const auto bond = std::max(bra->info->bond_dim, ket->info->bond_dim);
      block2::Expect<Symmetry, Scalar, Scalar, Scalar> overlap(environment,
                                                               bond, bond);
      overlap.iprint = 0;
      value = overlap.solve(false, ket->center != 0);
    });
    if (context_) {
      context_->Broadcast(std::span(&value, 1), 0);
    }
    return value;
  }

  void MatchAcceptedDensity(std::size_t kind, DMRGStateRoot bra,
                            DMRGStateRoot ket, int root) const {
    if (context_) {
      context_->MatchWords(std::array<std::uint64_t, 8>{
          kind, bra.sector, bra.root, bra.partner, ket.sector, ket.root,
          ket.partner, as<std::uint64_t>(root)});
    }
    Phase([&] {
      ArrayRequire(
          bra.sector < states_.size() && ket.sector < states_.size() &&
              (!context_ ? root == 0 : root >= 0 && root < context_->Size()),
          ArrayErrorCode::kBounds);
      const auto& left = states_[bra.sector];
      const auto& right = states_[ket.sector];
      ArrayRequire(bra.root < left.roots && ket.root < right.roots,
                   ArrayErrorCode::kBounds);
      for (const auto state : {bra, ket}) {
        if (state.partner) {
          ArrayRequire(state.partner <= partners_.size(),
                       ArrayErrorCode::kBounds);
          const auto& row = partners_[state.partner - 1].source;
          ArrayRequire(row.sector == state.sector && row.root == state.root,
                       ArrayErrorCode::kLayout);
        }
      }
      ArrayRequire(left.accepted && right.accepted && left.accepted_frame &&
                       left.accepted_frame == right.accepted_frame &&
                       driver_slot_ != kMaxAllocation,
                   ArrayErrorCode::kLayout);
    });
  }

  Symmetry AcceptedTarget(DMRGStateRoot state) const {
    if (state.partner) {
      return partners_[state.partner - 1].mps->info->target;
    }
    const auto& data = states_[state.sector];
    const auto& info = data.accepted->info;
    if (data.roots > 1) {
      const auto& targets =
          static_cast<const block2::MultiMPSInfo<Symmetry>&>(*info).targets;
      ArrayRequire(targets.size() == 1, ArrayErrorCode::kBackend);
      return targets.front();
    }
    return info->target;
  }

  auto AcceptedDensityStates(DMRGStateRoot bra, DMRGStateRoot ket) {
    density_scratch_ = true;
    const auto root = [&](DMRGStateRoot state, const char* tag) {
      const auto& sector = states_[state.sector];
      return state.partner
                 ? partners_[state.partner - 1].mps
                 : RootMPS(sector.accepted, state.root, tag, sector.roots);
    };
    auto first = root(bra, "RDM-BRA");
    const bool same = bra.sector == ket.sector && bra.root == ket.root &&
                      bra.partner == ket.partner;
    auto second = same ? first : root(ket, "RDM-KET");
    return std::pair{std::move(first), std::move(second)};
  }

  static void RemovePartnerFiles(const MPS& mps) noexcept {
    try {
      const auto remove = [](const std::string& path) {
        std::error_code error;
        std::filesystem::remove(path, error);
      };
      for (int i = -1; i < mps.n_sites; ++i) {
        remove(mps.get_filename(i));
      }
      for (int i = 0; i <= mps.n_sites; ++i) {
        remove(mps.info->get_filename(false, i));
        remove(mps.info->get_filename(true, i));
      }
      const auto directory =
          std::filesystem::path(block2::frame_<double>()->mps_dir);
      remove((directory / (mps.info->tag + "-info.bin")).string());
    } catch (...) {
      msg::ReportError("Failed to remove DMRG partner files");
    }
  }

  void ClearPartners() noexcept {
    if (OwnsDensity(0) && driver_) {
      for (const auto& partner : partners_) {
        RemovePartnerFiles(*partner.mps);
      }
    }
    partners_.clear();
  }

  void ClearDensityScratch() noexcept {
    if (!density_scratch_ || !driver_) {
      return;
    }
    const auto& frame = *block2::frame_<double>();
    constexpr std::array<std::string_view, 11> tags{
        "RDM-BRA",     "RDM-KET",     "RDM-BRA@TMP",      "RDM-KET@TMP",
        "PDM-BRA@TMP", "PDM-KET@TMP", "OVERLAP-L",        "OVERLAP-R",
        "SEWING-BRA",  "SEWING-KET",  "AQ-PARTNER-SOURCE"};
    const auto native_file = [&](std::string_view name) {
      if (!name.starts_with(frame.prefix)) {
        return false;
      }
      name.remove_prefix(frame.prefix.size());
      for (std::string_view kind :
           {".MPS.INFO.", ".MPS.", ".MMPS.", ".MMPS-WFN."}) {
        if (!name.starts_with(kind)) {
          continue;
        }
        auto tail = name.substr(kind.size());
        const auto dot = tail.find('.');
        if (dot == tail.npos ||
            std::ranges::find(tags, tail.substr(0, dot)) == tags.end()) {
          return false;
        }
        tail.remove_prefix(dot + 1);
        if (kind == ".MPS.INFO.") {
          if (tail.starts_with("LEFT.")) {
            tail.remove_prefix(5);
          } else if (tail.starts_with("RIGHT.")) {
            tail.remove_prefix(6);
          } else {
            return false;
          }
        }
        int index = 0;
        const auto* first = tail.data();
        const auto* last = first + tail.size();
        const auto [end, status] = std::from_chars(first, last, index);
        return status == std::errc{} && end == last;
      }
      return false;
    };
    const auto remove_file = [](const std::filesystem::path& path) {
      std::error_code error;
      const auto status = std::filesystem::symlink_status(path, error);
      if (std::filesystem::is_regular_file(status) ||
          std::filesystem::is_symlink(status)) {
        std::filesystem::remove(path, error);
      }
    };
    try {
      if (OwnsDensity(0)) {
        std::error_code error;
        for (auto it =
                 std::filesystem::directory_iterator(frame.mps_dir, error);
             !error && it != std::filesystem::directory_iterator{};
             it.increment(error)) {
          if (native_file(it->path().filename().string())) {
            remove_file(it->path());
          }
        }
      }
      for (const auto* name :
           {"RDM-BRA-mps_info.bin", "RDM-KET-mps_info.bin"}) {
        remove_file(std::filesystem::path(frame.save_dir) / name);
      }
    } catch (...) {
      msg::ReportError("Failed to remove DMRG scratch files");
    }
  }

  template <std::size_t degree, class GetStates>
  void ReadRawRDM(NDArray<Scalar, 2 * degree> output, int root,
                  const State& state, GetStates&& states) {
    const auto count = CheckDensity(output, root, state);
    const auto owns = OwnsDensity(root);
    if (degree > state.electrons) {
      if (owns) {
        FillInto(output, Scalar{});
      }
      return;
    }
    std::array<char, 2 * degree + 1> expression{};
    std::fill_n(expression.begin(), degree, 'C');
    std::fill_n(expression.begin() + degree, degree, 'D');
    const auto [bra, ket] = states();
    ReadDensity(expression.data(), ket, bra, output, count, owns);
  }

  template <class GetStates>
  void ReadSpinFreeRDM(NDArray<Scalar, 2> one, NDArray<Scalar, 4> two, int root,
                       const State& state, bool allowed, GetStates&& states) {
    const auto n1 = CheckDensity(one, root, state);
    const auto n2 = CheckDensity(two, root, state);
    const auto owns = OwnsDensity(root);
    Phase([&] {
      if (owns) {
        ArrayCheckOutput(one, two);
        FillInto(one, Scalar{});
        FillInto(two, Scalar{});
      }
    });
    if (!allowed || !state.electrons) {
      return;
    }
    const auto [bra, ket] = states();
    const auto d = one.TransposeView({1, 0});
    const auto g = two.TransposeView({2, 3, 1, 0});
    if constexpr (kRestricted) {
      // The native driver applies the SU(2) factors on the two-site route.
      const bool scaled = UsesNativeDensity(*bra, *ket);
      ReadDensity("(C+D)0", ket, bra, d, n1, owns, scaled ? 1. : std::sqrt(2.));
      if (state.electrons >= 2) {
        ReadDensity("((C+(C+D)0)1+D)0", ket, bra, g, n2, owns,
                    scaled ? 1. : 2.);
      }
    } else {
      ReadDensity("CD", ket, bra, d, n1, owns);
      ReadDensity("cd", ket, bra, d, n1, owns, 1., true);
      if (state.electrons >= 2) {
        ReadDensity("CCDD", ket, bra, g, n2, owns);
        ReadDensity("ccdd", ket, bra, g, n2, owns, 1., true);
        ReadDensity("CcdD", ket, bra, g, n2, owns, 1., true,
                    two.TransposeView({3, 2, 0, 1}));
      }
    }
  }

  using Driver = block2::DMRGDriver<Symmetry, Scalar>;
  using Expression = block2::GeneralFCIDUMP<Scalar>;

#if defined(AUTOQC_USE_MPI) && defined(_HAS_MPI)
  using Rule = block2::ParallelRuleSimple<Symmetry, Scalar>;

  struct BorrowedCommunicator : block2::MPICommunicator<Symmetry> {
    explicit BorrowedCommunicator(ExecutionContext& context)
        : block2::MPICommunicator<Symmetry>(context.Communicator(),
                                            context.Size(), context.Rank()) {}
    BorrowedCommunicator(const BorrowedCommunicator&) = delete;
    BorrowedCommunicator& operator=(const BorrowedCommunicator&) = delete;
    ~BorrowedCommunicator() override {
      // The execution context retains ownership of this communicator.
      this->comm = MPI_COMM_NULL;
    }
  };
#endif

  template <class Work>
  void Phase(Work&& work) const {
    if (context_ && context_->Size() > 1) {
      context_->Validate(work);
    } else {
      work();
    }
  }

  struct IntegralView : block2::FCIDUMP<Scalar> {
    IntegralView(CISpatialHamiltonianView<Scalar> view, double core,
                 std::span<const std::uint16_t> site_charges)
        : input(view), charges(site_charges) {
      this->params.emplace("norb", std::to_string(input.AlphaModes()));
      this->const_e = core;
    }

    Scalar t(std::uint16_t p, std::uint16_t q) const override {
      return t(0, p, q);
    }
    Scalar t(std::uint8_t spin, std::uint16_t p,
             std::uint16_t q) const override {
      if constexpr (!kRestricted && !kCollinear) {
        if (!charges.empty() && charges[p] != charges[q]) {
          return {};
        }
      }
      return input.one_body[spin].At({p, q});
    }
    Scalar v(std::uint16_t p, std::uint16_t q, std::uint16_t r,
             std::uint16_t s) const override {
      return v(0, 0, p, q, r, s);
    }
    Scalar v(std::uint8_t first, std::uint8_t second, std::uint16_t p,
             std::uint16_t q, std::uint16_t r, std::uint16_t s) const override {
      if constexpr (!kRestricted && !kCollinear) {
        if (!charges.empty() &&
            (charges[p] ^ charges[q] ^ charges[r] ^ charges[s])) {
          return {};
        }
      }
      if (first == second) {
        return input.same_spin[first].At({p, q, r, s});
      }
      return first == 0 ? input.mixed_spin.At({p, q, r, s})
                        : input.mixed_spin.At({r, s, p, q});
    }

    CISpatialHamiltonianView<Scalar> input;
    std::span<const std::uint16_t> charges;
  };

  using MPO = block2::MPO<Symmetry, Scalar>;

  std::shared_ptr<MPO> RowSwapMPO(const std::shared_ptr<Expression>& terms,
                                  std::span<const std::uint16_t> labels,
                                  double shift, int sign)
    requires std::same_as<Scalar, std::complex<double>>
  {
    using Symbol = block2::Symbolic<Symmetry>;
    using Row = block2::SymbolicRowVector<Symmetry>;
    using Column = block2::SymbolicColumnVector<Symmetry>;
    using Matrix = block2::SymbolicMatrix<Symmetry>;
    using Element = block2::OpElement<Symmetry, Scalar>;
    const auto native = [this]<class Object, class... Args>(
                            std::type_identity<Object>, Args&&... args) {
      return std::allocate_shared<Object>(
          std::pmr::polymorphic_allocator<Object>(&resource_),
          std::forward<Args>(args)...);
    };
    const auto& h = driver_->ghamil;
    auto mpo =
        native(std::type_identity<block2::GeneralMPO<Symmetry, Scalar>>{}, h,
               terms, block2::MPOAlgorithmTypes::FastBipartite, 0., -1, 0);
    mpo->build();
    const auto count = mpo->n_sites;
    const auto toggle = labels[0] ^ labels[1];
    const std::array residual{
        h->vacuum, Symmetry(0, 0, static_cast<std::uint16_t>(toggle))};
    const auto extend = [&](int site, std::span<const Symmetry> left,
                            std::span<const Symmetry> right, auto entries) {
      mpo->load_tensor(site);
      mpo->load_left_operators(site);
      mpo->load_right_operators(site);
      auto& tensor = *mpo->tensors[site];
      const auto old = tensor.lmat;
      const auto lx = old->m, rx = old->n;
      const auto rows = lx + static_cast<int>(left.size());
      const auto columns = rx + static_cast<int>(right.size());
      std::shared_ptr<Symbol> matrix;
      if (site == 0) {
        matrix = native(std::type_identity<Row>{}, columns);
      } else if (site == count - 1) {
        matrix = native(std::type_identity<Column>{}, rows);
      } else {
        matrix = native(std::type_identity<Matrix>{}, rows, columns);
      }
      if (old->get_type() == block2::SymTypes::Mat) {
        auto& sparse = static_cast<Matrix&>(*matrix);
        sparse.data = old->data;
        sparse.indices = static_cast<const Matrix&>(*old).indices;
      } else {
        std::ranges::copy(old->data, matrix->data.begin());
      }
      const auto names = [&]<class Vector>(std::shared_ptr<Symbol>& old_names,
                                           std::type_identity<Vector> type,
                                           std::span<const Symmetry> added,
                                           block2::OpNames side) {
        if (added.empty()) {
          return;
        }
        const auto offset = old_names->data.size();
        auto fresh = native(type, static_cast<int>(offset + added.size()));
        std::ranges::copy(old_names->data, fresh->data.begin());
        for (auto i = 0UZ; i < added.size(); ++i) {
          const auto q = side == block2::OpNames::XL ? added[i] : -added[i];
          fresh->data[offset + i] = native(
              std::type_identity<Element>{}, side,
              block2::SiteIndex({static_cast<std::uint16_t>(i)}, {0}), q);
        }
        old_names = std::move(fresh);
      };
      names(mpo->left_operator_names[site], std::type_identity<Row>{}, right,
            block2::OpNames::XL);
      names(mpo->right_operator_names[site], std::type_identity<Column>{}, left,
            block2::OpNames::XR);
      entries([&](int l, int r, int kind, Scalar factor) {
        auto op = h->get_site_string_op(static_cast<std::uint16_t>(site),
                                        std::array{"DC", "CD", "C", "D"}[kind]);
        if (site == 0 || site == count - 1) {
          const auto& name =
              site == 0 ? mpo->left_operator_names[site]->data[rx + r]
                        : mpo->right_operator_names[site]->data[lx + l];
          auto scaled = native(
              std::type_identity<block2::SparseMatrix<Symmetry, Scalar>>{},
              nullptr);
          scaled->allocate(op->info, op->data);
          scaled->factor = op->factor * factor;
          tensor.ops.emplace(name, std::move(scaled));
          (*matrix)[{site == 0 ? 0 : lx + l, site == count - 1 ? 0 : rx + r}] =
              name;
          return;
        }
        auto key =
            native(std::type_identity<Element>{}, block2::OpNames::X,
                   block2::SiteIndex({static_cast<std::uint16_t>(kind)}, {1}),
                   op->info->delta_quantum);
        tensor.ops.emplace(key, op);
        (*matrix)[{lx + l, rx + r}] = key->scalar_multiply(factor);
      });
      tensor.lmat = tensor.rmat = std::move(matrix);
      mpo->save_tensor(site);
      mpo->save_left_operators(site);
      mpo->save_right_operators(site);
      mpo->unload_tensor(site);
      mpo->unload_left_operators(site);
      mpo->unload_right_operators(site);
    };
    for (auto site = 0; site < count; site += 2) {
      const bool first = site == 0, last = site + 2 == count;
      struct Path {
        int before, after, kind;
      };
      std::array<Path, 8> paths{};
      std::array<Symmetry, 8> inside{};
      auto width = 0UZ;
      for (auto carry = 0; carry < (first ? 1 : 2); ++carry) {
        for (auto kind = 0; kind < 4; ++kind) {
          const auto after = carry ^ (kind >= 2);
          if (last && after != 0) {
            continue;
          }
          const auto change = kind < 2 ? 0 : (kind == 2 ? 1 : -1);
          inside[width] =
              residual[carry] + Symmetry(change, 0, change ? labels[site] : 0);
          paths[width++] = {carry, after, kind};
        }
      }
      const auto middle = std::span(inside).first(width);
      extend(site, std::span(residual).first(first ? 0 : 2), middle,
             [&](auto add) {
               for (auto j = 0UZ; j < width; ++j) {
                 add(paths[j].before, static_cast<int>(j), paths[j].kind,
                     first ? -shift * sign : 1.);
               }
             });
      extend(site + 1, middle, std::span(residual).first(last ? 0 : 2),
             [&](auto add) {
               for (auto j = 0UZ; j < width; ++j) {
                 const auto [before, after, kind] = paths[j];
                 const auto right = kind < 2 ? kind : (kind ^ 1);
                 const Scalar factor =
                     kind < 2 ? Scalar{1.} : Scalar(0., kind == 2 ? -1. : 1.);
                 add(static_cast<int>(j), after, right, factor);
               }
             });
    }
    std::shared_ptr<MPO> result = native(
        std::type_identity<block2::SimplifiedMPO<Symmetry, Scalar>>{}, mpo,
        native(std::type_identity<block2::Rule<Symmetry, Scalar>>{}), false,
        false);
    result =
        native(std::type_identity<block2::IdentityAddedMPO<Symmetry, Scalar>>{},
               result);
    if (driver_->prule) {
      result =
          native(std::type_identity<block2::ParallelMPO<Symmetry, Scalar>>{},
                 result, driver_->prule);
    }
    return result;
  }

  static void UseBoundarySite(const std::shared_ptr<MPS>& mps) {
    if (mps->dot != 2) {
      return;
    }
    ArrayRequire(mps->center == 0 || mps->center == mps->n_sites - 2,
                 ArrayErrorCode::kLayout);
    if (mps->center == 0) {
      mps->canonical_form.front() = 'K';
    } else {
      ++mps->center;
      mps->canonical_form.back() = 'S';
    }
    mps->dot = 1;
  }

  template <bool antiunitary>
  Scalar SitePairOverlap(std::size_t bra_root, std::size_t ket_root,
                         std::span<const std::uint8_t> phases,
                         Allocator allocator, std::size_t limit,
                         double* ordinary_overlap = nullptr)
    requires std::same_as<Scalar, std::complex<double>>
  {
    const auto& state = Current();
    const auto& source = state.trial ? state.trial : state.accepted;
    std::shared_ptr<MPS> bra, ket;
    Phase([&] {
      bra = state.roots == 1 ? source->deep_copy("PAIR-BRA")
                             : RootMPS(source, bra_root, "PAIR-BRA");
      ket = bra_root == ket_root ? bra : RootMPS(source, ket_root, "PAIR-KET");
    });
    Scalar value{};
    double ordinary = 0.;
    Phase([&] {
      if (!OwnsDensity(0)) {
        return;
      }
      UseBoundarySite(bra);
      UseBoundarySite(ket);
      if (ordinary_overlap) {
        ordinary = std::abs(
            ContractPairSites<false>(bra, ket, {}, allocator, limit, false));
        ArrayRequire(std::isfinite(ordinary), ArrayErrorCode::kNumeric);
      }
      value =
          ContractPairSites<antiunitary>(bra, ket, phases, allocator, limit);
      const auto magnitude = std::abs(value);
      ArrayRequire(std::isfinite(magnitude) && magnitude <= 1. + 1e-8,
                   ArrayErrorCode::kNumeric);
    });
    if (context_) {
      context_->Broadcast(std::span(&value, 1), 0);
      if (ordinary_overlap) {
        context_->Broadcast(std::span(&ordinary, 1), 0);
      }
    }
    if (ordinary_overlap) {
      *ordinary_overlap = ordinary;
    }
    return value;
  }

  template <bool antiunitary>
  static Scalar ContractPairSites(const std::shared_ptr<MPS>& bra,
                                  const std::shared_ptr<MPS>& ket,
                                  std::span<const std::uint8_t> phases,
                                  Allocator allocator, std::size_t limit,
                                  bool swap_sites = true)
    requires std::same_as<Scalar, std::complex<double>>
  {
    using Unfused = block2::UnfusedMPS<Symmetry, Scalar>;
    using Key = std::pair<Symmetry, Symmetry>;
    struct Block {
      Key key;
      std::size_t rows, columns;
      Buffer<Scalar> data;
    };
    BudgetAllocator budget(allocator, limit);
    const auto origin = budget.GetAllocator();
    PmrResource resource(origin);
    std::pmr::vector<Block> prefix(&resource), branch(&resource),
        next(&resource);
    const auto bond = std::max(bra->info->get_max_bond_dimension(),
                               ket->info->get_max_bond_dimension());
    // Four unfused two-state site tensors live at once outside our allocator.
    auto native = budget.ReserveBytes(
        ArrayMultiply(8 * sizeof(Scalar), ArrayMultiply(bond, bond)));
    ArrayRequire(as<bool>(native), ArrayErrorCode::kWorkspace);
    const BlasThreadScope threads(1);
    auto start = AllocateSolverBuffer<Scalar>(origin, 1);
    start.Span()[0] = 1.;
    prefix.push_back(
        {{bra->info->vacuum, ket->info->vacuum}, 1, 1, std::move(start)});
    const auto advance = [&](const auto& input, auto& output, const auto& left,
                             const auto& right, Scalar factor) {
      for (const auto& prior : input) {
        const NDArray<const Scalar, 2> e(prior.data.Span(),
                                         {prior.rows, prior.columns});
        for (const auto& [bq, bt] : left) {
          if (bq.first != prior.key.first) {
            continue;
          }
          for (const auto& [kq, kt] : right) {
            if (kq.first != prior.key.second) {
              continue;
            }
            const auto rows = static_cast<std::size_t>(bt->shape[2]);
            const auto columns = static_cast<std::size_t>(kt->shape[2]);
            const Key key{bq.second, kq.second};
            auto found = std::ranges::find(output, key, &Block::key);
            if (found == output.end()) {
              auto data = AllocateSolverBuffer<Scalar>(
                  origin, ArrayMultiply(rows, columns));
              std::ranges::fill(data.Span(), Scalar{});
              output.push_back({key, rows, columns, std::move(data)});
              found = std::prev(output.end());
            }
            ArrayRequire(
                bt->shape[1] == 1 && kt->shape[1] == 1 &&
                    static_cast<std::size_t>(bt->shape[0]) == prior.rows &&
                    static_cast<std::size_t>(kt->shape[0]) == prior.columns &&
                    found->rows == rows && found->columns == columns,
                ArrayErrorCode::kLayout);
            const NDArray<const Scalar, 2> b(*bt->data, {prior.rows, rows});
            const NDArray<const Scalar, 2> k(*kt->data,
                                             {prior.columns, columns});
            auto temporary = AllocateSolverBuffer<Scalar>(
                origin, ArrayMultiply(rows, prior.columns));
            const NDArray<Scalar, 2> y(temporary.Span(), {rows, prior.columns});
            if constexpr (antiunitary) {
              MatmulInto(b.TransposeView({1, 0}), e, y);
            } else {
              MatmulInto(b.Adjoint(), e, y);
            }
            MatmulInto(y.AsConst(), k,
                       NDArray<Scalar, 2>(found->data.Span(), {rows, columns}),
                       {}, factor, Scalar{1});
          }
        }
      }
    };
    const auto site = [](const auto& mps, int i) {
      const auto& basis = mps->info->basis[i];
      ArrayRequire(basis->n == 2 && basis->quanta[0].n() == 0 &&
                       basis->quanta[1].n() == 1,
                   ArrayErrorCode::kLayout);
      return Unfused::forward_mps_tensor(i, mps);
    };
    const auto n = static_cast<std::size_t>(bra->n_sites);
    for (auto i = 0UZ; i < n; i += 2) {
      const auto b0 = site(bra, static_cast<int>(i));
      const auto b1 = site(bra, static_cast<int>(i + 1));
      const auto k0 = ket == bra ? b0 : site(ket, static_cast<int>(i));
      const auto k1 = ket == bra ? b1 : site(ket, static_cast<int>(i + 1));
      next.clear();
      for (auto p = 0UZ; p < 2; ++p) {
        for (auto q = 0UZ; q < 2; ++q) {
          branch.clear();
          const auto phase =
              swap_sites ? as<unsigned>((p * (antiunitary ? phases[i] : 3) +
                                         q * (antiunitary ? phases[i + 1] : 3) +
                                         2 * p * q) &
                                        3)
                         : 0U;
          advance(prefix, branch, b0->data[swap_sites ? q : p], k0->data[p],
                  Scalar{1});
          advance(branch, next, b1->data[swap_sites ? p : q], k1->data[q],
                  MonomialQuarterTurn(antiunitary ? (4 - phase) & 3 : phase,
                                      Scalar{1}));
        }
      }
      prefix.swap(next);
    }
    if (prefix.empty()) {
      return 0.;
    }
    ArrayRequire(prefix.size() == 1 && prefix.front().data.Size() == 1,
                 ArrayErrorCode::kLayout);
    const auto value = prefix.front().data.Span()[0];
    return antiunitary ? std::conj(value) : value;
  }

  bool OwnsDensity(int root) const {
    return !context_ || context_->Rank() == root;
  }

  void MatchDensity(std::size_t kind, std::size_t bra, std::size_t ket,
                    int root) const {
    if (context_) {
      context_->MatchWords(std::array<std::uint64_t, 4>{
          kind, bra, ket, as<std::uint64_t>(root)});
    }
    Phase([&] {
      ArrayRequire(Current().accepted && bra < Current().roots &&
                       ket < Current().roots &&
                       (!context_ || (root >= 0 && root < context_->Size())),
                   ArrayErrorCode::kBounds);
    });
  }

  template <std::size_t rank>
  std::size_t CheckDensity(NDArray<Scalar, rank> output, int root,
                           const State& state) const {
    auto count = 1UZ;
    Phase([&] {
      const auto sites = state.sites;
      if (OwnsDensity(root)) {
        ArrayRequire(std::ranges::all_of(output.shape(),
                                         [&](auto n) { return n == sites; }),
                     ArrayErrorCode::kShape);
        ArrayCheckOutput(output);
      } else {
        ArrayRequire(!output.Size(), ArrayErrorCode::kShape);
      }
      for (auto i = 0UZ; i < rank; ++i) {
        count = ArrayMultiply(count, sites);
      }
      ArrayRequire(
          rank / 2 > state.electrons || ArrayMultiply(count, sizeof(Scalar)) <=
                                            byte_limit_ - options_.stack_bytes,
          ArrayErrorCode::kWorkspace);
    });
    return count;
  }

  auto DensityStates(std::size_t bra_root, std::size_t ket_root) {
    const auto& state = Current();
    const auto& mps = state.trial ? state.trial : state.accepted;
    const auto bra = RootMPS(mps, bra_root, "RDM-BRA");
    const auto ket =
        bra_root == ket_root ? bra : RootMPS(mps, ket_root, "RDM-KET");
    return std::pair{bra, ket};
  }

  template <std::size_t rank>
  void ReadDensity(const char* expression, const std::shared_ptr<MPS>& ket,
                   const std::shared_ptr<MPS>& bra,
                   NDArray<Scalar, rank> output, std::size_t count, bool owns,
                   double scale = 1., bool accumulate = false,
                   NDArray<Scalar, rank> reflected = {}) {
    const auto density = Density(rank, expression, ket, bra);
    Phase([&] {
      if (!owns) {
        return;
      }
      ArrayRequire(density.size() == 1 && density[0]->size() == count,
                   ArrayErrorCode::kShape);
      const auto& values = *density[0]->data;
      for (auto i = 0UZ; i < count; ++i) {
        auto& dst = output.data()[output.LinearOffset(i)];
        const auto value = scale * values[i];
        if (accumulate) {
          dst += value;
        } else {
          dst = value;
        }
        if (reflected.Size()) {
          reflected.data()[reflected.LinearOffset(i)] += value;
        }
      }
    });
  }

  auto Density(int operators, const char* expression,
               const std::shared_ptr<MPS>& ket,
               const std::shared_ptr<MPS>& bra) {
    constexpr auto algorithm = block2::ExpectationAlgorithmTypes::SymbolFree;
    if constexpr (std::same_as<Scalar, double>) {
      if (UsesNativeDensity(*bra, *ket)) {
        return driver_->get_npdm({expression}, ket, bra, 0, algorithm, 0, 0.);
      }
    }
    return SweepDensity(
        operators, expression, ket, bra, [](const auto&) {},
        [](auto& expect) { return expect.get_npdm(); }, false);
  }

  // Bound renormalized operator storage before Block2 enters its aborting
  // secondary stack allocator. Repeated operator names only overcount here.
  static std::size_t DensityEnvironmentStack(const MPO& mpo, const MPS& bra,
                                             const MPS& ket) {
    std::size_t peak = 0;
    const auto cut_bytes = [&](const auto& names, bool left, int cut) {
      block2::StateInfo<Symmetry> a, b;
      a.load_data(bra.info->get_filename(left, cut));
      b.load_data(ket.info->get_filename(left, cut));
      std::size_t bytes = 0;
      for (const auto& name : names->data) {
        if (name->get_type() == block2::OpTypes::Zero) {
          continue;
        }
        ArrayRequire(name->get_type() == block2::OpTypes::Elem,
                     ArrayErrorCode::kBackend);
        const auto delta =
            static_cast<const block2::OpElement<Symmetry, T>&>(*name).q_label;
        for (int k = 0; k < b.n; ++k) {
          const auto labels = delta + b.quanta[k];
          for (int j = 0; j < labels.count(); ++j) {
            const auto i = a.find_state(labels[j]);
            if (i != -1) {
              const auto block = ArrayMultiply(
                  ArrayMultiply(a.n_states[i], b.n_states[k]), sizeof(T));
              bytes = ArraySizeAdd(bytes, ArraySizeAdd(block, 63) / 64 * 64);
            }
          }
        }
      }
      return bytes;
    };
    for (int cut = 1; cut < mpo.n_sites; ++cut) {
      peak = std::max({peak,
                       cut_bytes(mpo.left_operator_names[cut - 1], true, cut),
                       cut_bytes(mpo.right_operator_names[cut], false, cut)});
    }
    return peak;
  }

  template <class Prepare, class Collect>
  auto SweepDensity(int operators, const char* expression,
                    const std::shared_ptr<MPS>& ket,
                    const std::shared_ptr<MPS>& bra, Prepare&& prepare,
                    Collect&& collect, bool canonical,
                    std::size_t* environment_stack_bytes = nullptr) {
    constexpr auto algorithm = block2::ExpectationAlgorithmTypes::SymbolFree;
    // The native two-site driver reads the private density copies without
    // synchronizing their publication. Separate those two phases.
    std::shared_ptr<MPS> right, left;
    Phase([&] {
      right = ket->deep_copy("PDM-KET@TMP");
      left = bra == ket ? right : bra->deep_copy("PDM-BRA@TMP");
    });
    Phase([&] {
      const auto load = [](const auto& state) {
        state->load_mutable();
        state->info->bond_dim = std::max(state->info->bond_dim,
                                         state->info->get_max_bond_dimension());
      };
      load(right);
      if (left != right) {
        load(left);
      }
    });
    if (left->dot != right->dot) {
      Phase([&] {
        // Both sides of a moving environment use the same active-site count.
        UseBoundarySite(left);
        UseBoundarySite(right);
      });
    }
    driver_->align_mps_center(left, right);
    const auto make = [this]<class Native>(auto&&... args) {
      return std::allocate_shared<Native>(
          std::pmr::polymorphic_allocator<Native>(&resource_),
          std::forward<decltype(args)>(args)...);
    };
    const int pattern_sites = canonical ? left->n_sites : 0;
    const auto permutations =
        make.template operator()<block2::SpinPermScheme>([&] {
          if constexpr (kRestricted) {
            return block2::SpinPermScheme::initialize_su2(
                operators, expression, true, false, {}, pattern_sites);
          } else {
            return block2::SpinPermScheme::initialize_sz(
                operators, expression, true, {}, pattern_sites);
          }
        }());
    const auto scheme =
        make.template operator()<block2::NPDMScheme>(permutations);
    prepare(scheme);
    using DensityMPO = block2::GeneralNPDMMPO<Symmetry, Scalar>;
    auto source =
        make.template operator()<DensityMPO>(driver_->ghamil, scheme, true);
    source->iprint = 0;
    source->delta_quantum = (left->info->target - right->info->target)[0];
    if constexpr (kRestricted) {
      // A spin-summed transition is a rank-zero SU(2) operator.
      if (canonical) {
        const auto q = source->delta_quantum;
        source->delta_quantum = Symmetry(q.n(), 0, q.pg());
      }
    }
    source->parallel_rule = driver_->prule;
    source->build();
    if (environment_stack_bytes) {
      Phase([&] {
        *environment_stack_bytes =
            DensityEnvironmentStack(*source, *left, *right);
        const auto& stack = block2::frame_<double>()->dallocs[1];
        const auto capacity = ArrayMultiply(stack->size, sizeof(double));
        if (*environment_stack_bytes > capacity) {
          msg::println<0>(stderr,
                          "DMRG rank-{} NPDM operator stack requires up to {} "
                          "bytes on rank {}; available {} bytes",
                          operators / 2, *environment_stack_bytes,
                          context_ ? context_->Rank() : 0, capacity);
          throw ArrayError(ArrayErrorCode::kWorkspace);
        }
      });
    }
    const auto rule =
        make.template operator()<block2::Rule<Symmetry, Scalar>>();
    std::shared_ptr<MPO> mpo =
        make.template operator()<block2::SimplifiedMPO<Symmetry, Scalar>>(
            source, rule, false, false);
    if (driver_->prule) {
      mpo = make.template operator()<block2::ParallelMPO<Symmetry, Scalar>>(
          mpo, driver_->prule);
    }
    const auto environment =
        make.template operator()<DensityEnvironment>(mpo, left, right, "NPDM");
    // The caller owns the rank-local directory. Remove only this sweep's
    // lossless fragments, including when the collector rejects its input.
    const DensityFiles files{*environment, canonical};
    environment->cached_contraction = false;
    environment->fused_contraction_rotation = true;
    environment->init_environments(false);
    block2::Expect<Symmetry, Scalar, Scalar, Scalar> expect(
        environment, left->info->bond_dim, right->info->bond_dim);
    expect.algo_type = algorithm;
    expect.zero_dot_algo = std::same_as<Scalar, double> && right->dot == 1;
    expect.cutoff = 0.;
    expect.iprint = 0;
    expect.solve(true, right->center == 0);
    return collect(expect);
  }

  static bool UsesNativeDensity(const MPS& bra, const MPS& ket) {
    // The zero-dot wrapper converts a boundary two-site center to one site.
    // With only two sites both boundary centers coincide.
    return bra.dot == 2 && ket.dot == 2 && ket.n_sites > 2;
  }

  int PrepareSweeps(std::vector<block2::ubond_t>& bonds,
                    std::vector<double>& noises,
                    std::vector<double>& thresholds) const {
    const auto last_threshold = options_.energy_tolerance == 0.
                                    ? 1e-9
                                    : options_.energy_tolerance / 10.;
    const auto sweeps = as<std::size_t>(options_.sweeps);
    if (HasSweepSchedule()) {
      bonds.assign(bond_dimensions_.begin(), bond_dimensions_.end());
      noises.assign(noises_.begin(), noises_.end());
      thresholds.assign(davidson_thresholds_.begin(),
                        davidson_thresholds_.end());
      bonds.resize(sweeps, bonds.empty() ? static_cast<block2::ubond_t>(
                                               options_.bond_dimension)
                                         : bonds.back());
      noises.resize(sweeps, noises.empty() ? 0. : noises.back());
      thresholds.resize(sweeps, thresholds.empty()
                                    ? (options_.davidson_tolerance > 0.
                                           ? options_.davidson_tolerance
                                           : last_threshold)
                                    : thresholds.back());
      return options_.sweeps;
    }

    const auto limit = options_.bond_dimension;
    const auto start = options_.initial_bond_dimension == 0
                           ? std::min(250UZ, limit)
                           : options_.initial_bond_dimension;
    ArrayRequire(start <= limit, ArrayErrorCode::kNumeric);
    const auto append = [&](std::size_t bond, std::size_t count, double noise,
                            double threshold) {
      const auto end = ArraySizeAdd(bonds.size(), count);
      ArrayRequire(end <= as<std::size_t>(std::numeric_limits<int>::max()) &&
                       ArrayMultiply(
                           end, sizeof(block2::ubond_t) + 2 * sizeof(double)) <=
                           byte_limit_ - options_.stack_bytes,
                   ArrayErrorCode::kWorkspace);
      bonds.resize(end, static_cast<block2::ubond_t>(bond));
      noises.resize(end, noise);
      thresholds.resize(end, options_.davidson_tolerance > 0.
                                 ? options_.davidson_tolerance
                                 : threshold);
    };
    constexpr std::array increases{50UZ, 100UZ, 250UZ, 500UZ, 1000UZ};
    const auto advance = [&](std::size_t bond) {
      const auto next = std::ranges::upper_bound(increases, bond);
      return next != increases.end() ? *next
                                     : ArraySizeAdd(bond - bond % 1000, 1000);
    };
    const auto stage = [&](std::size_t bond, std::size_t tier,
                           std::size_t length) {
      const auto noise = tier <= 250 ? 1e-3 : tier <= 1000 ? 1e-4 : 5e-5;
      append(bond, length, noise, noise / 10.);
    };
    if (start == limit) {
      append(limit, 8, 1e-4, 1e-5);
      append(limit, 8, 5e-5, 5e-6);
    } else {
      for (auto first = start; first < limit; first = advance(first)) {
        const auto tier = first < 500    ? (first < 250 ? 50UZ : 250UZ)
                          : first < 1000 ? 500UZ
                                         : first - first % 1000;
        stage(first, tier, tier <= 1000 ? 8 : 4);
      }
      stage(limit, advance(limit - 1), 8);
    }
    const auto final = bonds.size();
    append(limit, sweeps > final ? sweeps - final : 4, 0., last_threshold);
    return static_cast<int>(std::min(bonds.size(), final + 2));
  }

  bool HasSweepSchedule() const {
    return !bond_dimensions_.empty() || !noises_.empty() ||
           !davidson_thresholds_.empty();
  }

  auto RunSweeps(const std::shared_ptr<MPO>& mpo,
                 const std::shared_ptr<MPS>& mps, int two_site_sweeps,
                 const std::vector<block2::ubond_t>& bonds,
                 const std::vector<double>& noises,
                 std::vector<double> thresholds, DMRGSweepReport& report,
                 double tolerance) {
    using Environment = block2::MovingEnvironment<Symmetry, Scalar, Scalar>;
    auto environment = std::allocate_shared<Environment>(
        std::pmr::polymorphic_allocator<Environment>(&resource_), mpo, mps,
        mps);
    environment->delayed_contraction = block2::OpNamesSet::normal_ops();
    environment->cached_contraction = true;
    environment->init_environments(false);
    block2::DMRG<Symmetry, Scalar, Scalar> sweep(environment, bonds, noises);
    sweep.noise_type = block2::NoiseTypes::ReducedPerturbativeCollected;
    sweep.davidson_conv_thrds = std::move(thresholds);
    sweep.davidson_max_iter = options_.davidson_max_iterations;
    sweep.davidson_soft_max_iter = options_.davidson_soft_max_iterations;
    sweep.iprint = 0;
    sweep.cutoff = options_.cutoff;
    auto sweeps = static_cast<int>(bonds.size());
    // Complex NPDMs use the native two-site MPS layout. A two-orbital
    // chain is already optimized as one block in a two-site sweep.
    const bool switch_sites = std::same_as<Scalar, double> && mps->dot == 2 &&
                              mps->n_sites > 2 && !options_.two_site_only &&
                              two_site_sweeps < sweeps;
    auto completed = 0UZ;
    if (switch_sites) {
      sweep.solve(two_site_sweeps, mps->center == 0, 0.);
      completed = sweep.energies.size();
      sweep.bond_dims.erase(sweep.bond_dims.begin(),
                            sweep.bond_dims.begin() + two_site_sweeps);
      sweep.noises.erase(sweep.noises.begin(),
                         sweep.noises.begin() + two_site_sweeps);
      sweep.davidson_conv_thrds.erase(
          sweep.davidson_conv_thrds.begin(),
          sweep.davidson_conv_thrds.begin() + two_site_sweeps);
      environment->dot = 1;
      sweeps -= two_site_sweeps;
    }
    sweep.solve(sweeps, mps->center == 0, tolerance);
    const auto count = sweep.energies.size();
    report = {completed + count,
              sweep.discarded_weights.back(),
              {},
              sweep.davidson_conv_thrds.back(),
              bonds.back()};
    if (count > 1 &&
        sweep.energies[count - 2].size() == sweep.energies.back().size()) {
      auto maximum = 0.;
      for (auto i = 0UZ; i < sweep.energies.back().size(); ++i) {
        const auto delta =
            sweep.energies.back()[i] - sweep.energies[count - 2][i];
        maximum = std::max(maximum, as<double>(std::abs(delta)));
      }
      report.energy_change = maximum;
    }
    if (switch_sites) {
      mps->dot = 1;
      Phase([&] { mps->save_data(); });
    }
    environment->remove_partition_files();
    mps->info->bond_dim = std::max(mps->info->bond_dim, bonds.back());
    return std::move(sweep.energies.back());
  }

  double ValidateSector(CISpatialHamiltonianView<Scalar> input,
                        std::size_t roots, DMRGSector sector) const {
    const auto labels = sector.site_irreps;
    ArrayRequire((labels.empty() && sector.irrep == 0) ||
                     (labels.size() == input.AlphaModes() && sector.irrep < 8 &&
                      std::ranges::all_of(
                          labels, [](auto g) { return g < 8; })),
                 ArrayErrorCode::kLayout);
    if (!labels.empty()) {
      const auto check_zero = [](Scalar value) {
        if constexpr (!kRestricted && !kCollinear) {
          ArrayRequire(CINativeWithinRoundoff(value, Scalar{}),
                       ArrayErrorCode::kLayout);
        } else {
          ArrayRequire(value == Scalar{}, ArrayErrorCode::kLayout);
        }
      };
      const auto n = labels.size();
      for (auto p = 0UZ; p < n; ++p) {
        for (auto q = 0UZ; q < n; ++q) {
          if (labels[p] != labels[q]) {
            for (auto h : input.one_body) {
              if (h.Size()) {
                check_zero(h.At({p, q}));
              }
            }
          }
          for (auto r = 0UZ; r < n; ++r) {
            for (auto s = 0UZ; s < n; ++s) {
              if ((labels[p] ^ labels[q] ^ labels[r] ^ labels[s]) != 0) {
                for (auto g : {input.same_spin[0], input.same_spin[1],
                               input.mixed_spin}) {
                  if (g.Size()) {
                    check_zero(g.At({p, q, r, s}));
                  }
                }
              }
            }
          }
        }
      }
    }
    const auto weights = sector.root_weights;
    if (weights.empty()) {
      return 1.;
    }
    ArrayRequire(
        weights.size() == roots &&
            std::ranges::all_of(
                weights, [](double w) { return std::isfinite(w) && w >= 0.; }),
        ArrayErrorCode::kNumeric);
    const auto maximum = *std::ranges::max_element(weights);
    ArrayRequire(maximum > 0., ArrayErrorCode::kNumeric);
    return maximum;
  }

  State& Current() {
    return states_[selected_];
  }

  auto MPSArchiveHeader() const {
    return std::array<std::uint64_t, 8>{0x4151434d50534152,
                                        1,
                                        as<std::uint64_t>(mode),
                                        sizeof(T),
                                        sizeof(Symmetry),
                                        sizeof(block2::ubond_t),
                                        as<std::uint64_t>(std::endian::native),
                                        states_.size()};
  }

  template <class Word, std::size_t n>
  static void WriteArchiveWords(std::ostream& output,
                                const std::array<Word, n>& words) {
    output.write(reinterpret_cast<const char*>(words.data()), sizeof(Word) * n);
    ArrayRequire(as<bool>(output), ArrayErrorCode::kBackend);
  }

  template <class Word, std::size_t n>
  static void ReadArchiveWords(std::istream& input,
                               std::array<Word, n>& words) {
    input.read(reinterpret_cast<char*>(words.data()), sizeof(Word) * n);
    ArrayRequire(as<bool>(input), ArrayErrorCode::kBackend);
  }

  static void CopyArchiveBytes(std::istream& input, std::ostream& output,
                               std::span<char> buffer, std::uint64_t bytes) {
    while (bytes) {
      const auto count = std::min<std::uint64_t>(bytes, buffer.size());
      ArrayRequire(std::in_range<std::streamsize>(count),
                   ArrayErrorCode::kOverflow);
      input.read(buffer.data(), static_cast<std::streamsize>(count));
      output.write(buffer.data(), static_cast<std::streamsize>(count));
      ArrayRequire(as<bool>(input) && as<bool>(output),
                   ArrayErrorCode::kBackend);
      bytes -= count;
    }
  }

  template <bool saving, class Visit>
  static void VisitMPSFiles(const MPS& mps, std::size_t sites,
                            std::size_t roots, Visit&& visit) {
    visit(mps.get_filename(-1), true);
    for (auto i = 0; i <= static_cast<int>(sites); ++i) {
      visit(mps.info->get_filename(true, i), true);
      visit(mps.info->get_filename(false, i), true);
    }
    for (auto i = 0; i < static_cast<int>(sites); ++i) {
      const bool present = saving && as<bool>(mps.tensors[i]);
      visit(mps.get_filename(i), present);
    }
    if (roots > 1) {
      const auto& multi =
          static_cast<const block2::MultiMPS<Symmetry, T>&>(mps);
      for (auto i = 0; i < static_cast<int>(roots); ++i) {
        visit(multi.get_wfn_filename(i), true);
      }
    }
  }
  const State& Current() const {
    return states_[selected_];
  }

  auto RootMPS(const std::shared_ptr<MPS>& mps, std::size_t root,
               const char* tag) {
    return RootMPS(mps, root, tag, Current().roots);
  }

  auto RootMPS(const std::shared_ptr<MPS>& mps, std::size_t root,
               const char* tag, std::size_t roots) {
    return roots == 1 ? mps
                      : driver_->split_mps(mps, static_cast<int>(root), tag);
  }

  void FinishTrial(bool accept) {
    if (context_) {
      context_->MatchWords(std::array<std::uint64_t, 1>{accept});
    }
    auto& state = Current();
    Phase(
        [&] { ArrayRequire(as<bool>(state.trial), ArrayErrorCode::kLayout); });
    if (!accept) {
      state.trial.reset();
    } else if (state.model_trial) {
      state.model = std::move(state.trial);
    } else {
      ClearPartners();
      accepted_mps_version_ = 0;
      state.accepted = std::move(state.trial);
      state.accepted_report = state.trial_report;
      state.accepted_frame = state.trial_frame;
    }
  }

  auto TrialTag(const State& state) const {
    // Three generations keep the accepted physical MPS and the accepted
    // WMK model MPS alive while a candidate is written.
    for (const char* stem : {"CASCI", "CASCI-TRIAL", "CASCI-MODEL"}) {
      std::array<char, 24> number{};
      const auto [end, error] = std::to_chars(
          number.data(), number.data() + number.size(), selected_);
      ArrayRequire(error == std::errc{}, ArrayErrorCode::kOverflow);
      // Native block2 takes ownership of this tag.
      auto name = std::string(stem);
      if (selected_ != 0) {
        name.push_back('-');
        name.append(number.data(), end);
      }
      if ((!state.accepted || state.accepted->info->tag != name) &&
          (!state.model || state.model->info->tag != name)) {
        return name;
      }
    }
    throw ArrayError(ArrayErrorCode::kLayout);
  }

  void Run(CISpatialHamiltonianView<Scalar> input, std::span<double> energies,
           DMRGSector sector, DMRGSolveMode update) {
    const auto sites = input.AlphaModes();
    const auto electrons = input.electrons;
    const auto core = input.core_energy;
    const auto spin =
        as<std::int64_t>(sector.twice_spin.value_or(options_.twice_spin));
    const bool warm =
        update == DMRGSolveMode::kTrial || update == DMRGSolveMode::kModel;
    auto& state = Current();
    BasisHash site_hash;
    site_hash.Word(sites);
    site_hash.Word(sector.site_irreps.size());
    for (auto label : sector.site_irreps) {
      site_hash.Word(label);
    }
    const auto site_identity = site_hash.Finish();
    BasisHash hash;
    hash.Word(as<std::uint64_t>(spin));
    hash.Word(sector.irrep);
    hash.Word(as<std::uint64_t>(sector.row_swap_sign));
    hash.Word(sector.site_irreps.size());
    for (auto label : sector.site_irreps) {
      hash.Word(label);
    }
    hash.Word(sector.root_weights.size());
    for (auto weight : sector.root_weights) {
      hash.Word(std::bit_cast<std::uint64_t>(weight));
    }
    for (const auto& orbitals : input.orbitals) {
      for (auto byte : orbitals.frame.identity) {
        hash.Byte(byte);
      }
      for (auto byte : orbitals.molecule_state) {
        hash.Byte(byte);
      }
      hash.Word(as<std::uint64_t>(orbitals.projection));
      hash.Word(orbitals.channel);
      for (auto list : {orbitals.columns, orbitals.frozen_columns}) {
        hash.Word(list.size());
        for (auto p : list) {
          hash.Word(p);
        }
      }
    }
    const auto digest = hash.Finish();
    std::optional<BasisDigest> density_frame;
    if (update != DMRGSolveMode::kModel) {
      BasisHash frame;
      frame.Word(electrons);
      for (auto byte : site_identity) {
        frame.Byte(byte);
      }
      for (const auto& orbitals : input.orbitals) {
        for (const auto& identity :
             {orbitals.frame.identity, orbitals.molecule_state,
              orbitals.orbitals.identity}) {
          for (auto byte : identity) {
            frame.Byte(byte);
          }
        }
        frame.Word(orbitals.orbitals.revision);
        frame.Word(as<std::uint64_t>(orbitals.frame.representation));
        frame.Word(orbitals.frame.dimension);
        frame.Word(as<std::uint64_t>(orbitals.frame.layout));
        frame.Word(
            std::bit_cast<std::uint64_t>(orbitals.frame.small_component_scale));
        frame.Word(as<std::uint64_t>(orbitals.projection));
        frame.Word(orbitals.channel);
        for (auto list : {orbitals.columns, orbitals.frozen_columns}) {
          frame.Word(list.size());
          for (auto p : list) {
            frame.Word(p);
          }
        }
        if (!orbitals.frozen_columns.empty()) {
          for (auto byte : orbitals.hamiltonian.identity) {
            frame.Byte(byte);
          }
          frame.Word(orbitals.hamiltonian.revision);
        }
      }
      density_frame = frame.Finish();
    }
    if (context_) {
      context_->MatchWords(std::array<std::uint64_t, 7>{
          sites, electrons, energies.size(), std::bit_cast<std::uint64_t>(core),
          as<std::uint64_t>(update),
          std::bit_cast<std::uint64_t>(sector.final_davidson_threshold),
          std::bit_cast<std::uint64_t>(sector.model_sweep_energy_tolerance)});
      std::array<std::uint64_t, digest.size()> words{};
      std::ranges::copy(digest, words.begin());
      context_->MatchWords(words);
    }
    std::shared_ptr<Expression> expression;
    std::shared_ptr<block2::FCIDUMP<Scalar>> complete_integrals;
    const auto rank = context_ ? context_->Rank() : 0;
    const auto ranks = context_ ? context_->Size() : 1;
    double weight_scale = 1.;
    double row_shift = 0.;
    Phase([&] {
      const auto magnitude = as<std::uint64_t>(std::abs(spin));
      ArrayRequire(
          (warm ? as<bool>(state.accepted) && !state.trial &&
                      state.sites == sites && state.electrons == electrons &&
                      state.roots == energies.size() && state.identity == digest
                : update == DMRGSolveMode::kInitial && !state.accepted) &&
              sites >= 2 && sites < std::numeric_limits<std::uint16_t>::max() &&
              !energies.empty() &&
              energies.size() <= std::numeric_limits<int>::max(),
          ArrayErrorCode::kLayout);
      if constexpr (kRestricted || kCollinear) {
        ArrayRequire(magnitude <= std::min(electrons, 2 * sites - electrons) &&
                         (magnitude & 1) == (electrons & 1) &&
                         (!kRestricted || spin >= 0),
                     ArrayErrorCode::kLayout);
      } else {
        ArrayRequire(spin == 0, ArrayErrorCode::kLayout);
      }
      weight_scale = ValidateSector(input, energies.size(), sector);
      if (sector.row_swap_sign != 0) {
        const auto labels = sector.site_irreps;
        ArrayRequire(
            std::same_as<Scalar, std::complex<double>> &&
                (sector.row_swap_sign == 1 || sector.row_swap_sign == -1) &&
                electrons % 2 == 0 && sites % 2 == 0 &&
                labels.size() == sites && labels[0] != labels[1],
            ArrayErrorCode::kLayout);
        for (auto i = 2UZ; i < sites; i += 2) {
          ArrayRequire((labels[i] ^ labels[i + 1]) == (labels[0] ^ labels[1]),
                       ArrayErrorCode::kLayout);
        }
        // Operator norm bound since every fermion string has norm at most one.
        row_shift = 1.;
        const auto& h = input.one_body[0];
        const auto& g = input.same_spin[0];
        for (auto p = 0UZ; p < sites; ++p) {
          for (auto q = 0UZ; q < sites; ++q) {
            const auto value = h.At({p, q});
            ArrayRequire(CINativeWithinRoundoff(value, h.At({p ^ 1, q ^ 1})),
                         ArrayErrorCode::kLayout);
            row_shift += std::abs(value);
            for (auto r = 0UZ; r < sites; ++r) {
              for (auto s = 0UZ; s < sites; ++s) {
                const auto integral = g.At({p, q, r, s});
                ArrayRequire(CINativeWithinRoundoff(
                                 integral, g.At({p ^ 1, q ^ 1, r ^ 1, s ^ 1})),
                             ArrayErrorCode::kLayout);
                row_shift += .5 * std::abs(integral);
              }
            }
          }
        }
        ArrayRequire(std::isfinite(row_shift), ArrayErrorCode::kNumeric);
      }
      ArrayRequire(std::isfinite(sector.final_davidson_threshold) &&
                       sector.final_davidson_threshold >= 0. &&
                       std::isfinite(sector.model_sweep_energy_tolerance) &&
                       sector.model_sweep_energy_tolerance >= 0.,
                   ArrayErrorCode::kNumeric);
      ArrayRequire(
          sector.model_sweep_energy_tolerance == 0. ||
              (update == DMRGSolveMode::kModel && energies.size() == 1),
          ArrayErrorCode::kLayout);
      if (!warm) {
        // A zero seed makes block2 choose the process-local clock.
        block2::Random::rand_seed(options_.seed == 0 ? 1234 : options_.seed);
      }
      if (driver_slot_ == kMaxAllocation) {
        const std::vector<typename Symmetry::pg_t> labels(
            sector.site_irreps.begin(), sector.site_irreps.end());
        driver_->initialize_system(as<int>(sites), as<int>(electrons),
                                   as<int>(spin), sector.irrep, labels, -1, 0,
                                   false);
        site_identity_ = site_identity;
      } else {
        // Different sectors share the same labeled local Hilbert spaces.
        // Only the target quantum number changes between their MPS solves.
        ArrayRequire(site_identity_ == site_identity, ArrayErrorCode::kLayout);
        driver_->target =
            Symmetry(as<int>(electrons), as<int>(spin), sector.irrep);
      }
      driver_slot_ = selected_;
      complete_integrals = std::allocate_shared<IntegralView>(
          std::pmr::polymorphic_allocator<IntegralView>(&resource_), input,
          rank == 0 ? core : 0., sector.site_irreps);
      auto integrals = complete_integrals;
#if defined(AUTOQC_USE_MPI) && defined(_HAS_MPI)
      if (driver_->prule) {
        using ParallelIntegrals = block2::ParallelFCIDUMP<Symmetry, Scalar>;
        integrals = std::allocate_shared<ParallelIntegrals>(
            std::pmr::polymorphic_allocator<ParallelIntegrals>(&resource_),
            integrals, std::static_pointer_cast<Rule>(driver_->prule));
      }
#endif
      expression =
          Expression::initialize_from_qc(integrals, mode)->adjust_order();
    });
    const auto empty = [&] {
      return std::ranges::all_of(
          expression->data, [](const auto& terms) { return terms.empty(); });
    };
    const auto empty_ranks = empty() ? 1UZ : 0UZ;
    if ((ranks > 1 ? context_->MaxCount(empty_ranks) : empty_ranks) != 0) {
      Phase([&] {
        // A parallel MPO needs an operator on each rank. Share the complete
        // expression when a sparse Hamiltonian leaves a partition empty.
        expression.reset();
        expression = Expression::initialize_from_qc(complete_integrals, mode)
                         ->adjust_order();
        if (empty()) {
          expression->exprs.emplace_back();
          expression->indices.emplace_back();
          expression->data.push_back({Scalar{1}});
          if (rank == 0) {
            expression->const_e -= 1.;
          }
        }
        for (auto& terms : expression->data) {
          for (auto& value : terms) {
            value /= as<double>(ranks);
          }
        }
      });
    }
    complete_integrals.reset();
    std::shared_ptr<MPO> mpo;
    Phase([&] {
      if constexpr (std::same_as<Scalar, std::complex<double>>) {
        if (row_shift > 0.) {
          mpo = RowSwapMPO(expression, sector.site_irreps,
                           row_shift / as<double>(ranks), sector.row_swap_sign);
          return;
        }
      }
      mpo = driver_->get_mpo(expression, 0, 0.,
                             block2::MPOAlgorithmTypes::FastBipartite);
    });
    expression.reset();
    std::vector<block2::ubond_t> bonds;
    std::vector<double> noises, thresholds;
    std::shared_ptr<MPS> mps;
    int two_site_sweeps = 0;
    Phase([&] {
      two_site_sweeps = PrepareSweeps(bonds, noises, thresholds);
      const auto cap = sector.final_davidson_threshold;
      const auto tight =
          cap > 0. ? std::min(cap, thresholds.back()) : thresholds.back();
      if (cap > 0. && !warm) {
        const auto bond = bonds.back();
        for (auto& threshold : thresholds) {
          threshold = std::min(threshold, 1e-8);
        }
        auto last = thresholds.back();
        while (last > tight) {
          last = std::max(tight, .1 * last);
          bonds.push_back(bond);
          noises.push_back(0.);
          thresholds.push_back(last);
        }
        bonds.insert(bonds.end(), 2, bond);
        noises.insert(noises.end(), 2, 0.);
        thresholds.insert(thresholds.end(), 2, tight);
      }
      if (warm) {
        const auto& guess = state.model ? state.model : state.accepted;
        mps = guess->deep_copy(TrialTag(state));
        if (update == DMRGSolveMode::kModel || cap > 0.) {
          const auto bond = std::max(bonds.back(), mps->info->bond_dim);
          const auto sweeps =
              update == DMRGSolveMode::kModel
                  ? 2 + (sector.model_sweep_energy_tolerance > 0.)
                  : 8;
          bonds.assign(sweeps, bond);
          noises.assign(sweeps, 0.);
          thresholds.assign(sweeps, tight);
          two_site_sweeps = sweeps;
        }
        return;
      }
      const auto initial =
          options_.initial_bond_dimension == 0
              ? bonds.front()
              : static_cast<block2::ubond_t>(options_.initial_bond_dimension);
      mps = driver_->get_random_mps(TrialTag(state), initial, 0, 2,
                                    driver_->target,
                                    static_cast<int>(energies.size()));
      if (energies.size() > 1 && !sector.root_weights.empty()) {
        auto& weights =
            std::static_pointer_cast<block2::MultiMPS<Symmetry, Scalar>>(mps)
                ->weights;
        auto sum = 0.;
        for (auto i = 0UZ; i < weights.size(); ++i) {
          weights[i] = sector.root_weights[i] / weight_scale;
          sum += weights[i];
        }
        for (auto& weight : weights) {
          weight /= sum;
        }
        mps->save_data();
      }
    });
    // All ranks need the root's MPS files before initializing environments.
    DMRGSweepReport report;
    const auto tolerance =
        sector.model_sweep_energy_tolerance > 0.
            ? sector.model_sweep_energy_tolerance
        : sector.final_davidson_threshold > 0. || HasSweepSchedule()
            ? 0.
            : options_.energy_tolerance;
    const auto roots = RunSweeps(mpo, mps, two_site_sweeps, bonds, noises,
                                 std::move(thresholds), report, tolerance);
    Phase([&] {
      auto target = mps->info->target;
      if (energies.size() > 1) {
        const auto& targets =
            std::static_pointer_cast<block2::MultiMPSInfo<Symmetry>>(mps->info)
                ->targets;
        ArrayRequire(targets.size() == 1, ArrayErrorCode::kBackend);
        target = targets.front();
      }
      ArrayRequire(roots.size() == energies.size() && target == driver_->target,
                   ArrayErrorCode::kBackend);
      for (auto i = 0UZ; i < roots.size(); ++i) {
        const auto energy = as<double>(roots[i]) + row_shift;
        ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
        energies[i] = energy;
      }
    });
    if (warm) {
      state.trial = std::move(mps);
      state.trial_report = report;
      state.model_trial = update == DMRGSolveMode::kModel;
      state.trial_frame = density_frame;
    } else {
      ClearPartners();
      accepted_mps_version_ = 0;
      state.accepted = std::move(mps);
      state.sites = sites;
      state.electrons = electrons;
      state.roots = roots.size();
      state.accepted_report = report;
      state.identity = digest;
      state.accepted_frame = density_frame;
    }
  }

  std::shared_ptr<const void> lifetime_;
  PmrResource resource_;
  ExecutionContext* context_;
  DMRGOptions options_;
  std::pmr::vector<block2::ubond_t> bond_dimensions_{&resource_};
  std::pmr::vector<double> noises_{&resource_},
      davidson_thresholds_{&resource_};
  std::size_t byte_limit_ = 0, selected_ = 0, driver_slot_ = kMaxAllocation;
  std::uint64_t accepted_mps_version_ = 0;
  bool density_scratch_ = false;
  BasisDigest site_identity_{};
  std::pmr::vector<State> states_{&resource_};
  std::pmr::vector<Partner> partners_{&resource_};
  std::optional<Driver> driver_;
};

}  // namespace autoqc
#endif  // AUTOQC_USE_BLOCK2
#endif  // AUTOQC_CI_DMRG_HPP
