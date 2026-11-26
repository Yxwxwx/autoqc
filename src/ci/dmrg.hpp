#ifndef AUTOQC_CI_DMRG_HPP
#define AUTOQC_CI_DMRG_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <array>
#include <bit>
#include <block2.hpp>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "ci/integrals.hpp"
#include "utils/allocator.hpp"
#include "utils/parallel.hpp"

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
  std::span<const block2::ubond_t> bond_dimensions{};
  std::span<const double> noises{};
  std::span<const double> davidson_thresholds{};
  std::size_t initial_bond_dimension = 0;
  double cutoff = 1e-14;
  int davidson_max_iterations = 5000;
  int davidson_soft_max_iterations = 4000;
  bool two_site_only = false;
  std::string_view mps_directory{};
};

// Owns one block2 frame and its MPS. A separate shared MPS directory lets
// distributed participants keep their operator scratch local.
template <block2::ElemOpTypes mode = block2::ElemOpTypes::SU2, class T = double>
class DMRGSolver {
  static constexpr bool kRestricted = mode == block2::ElemOpTypes::SU2;
  static constexpr bool kCollinear = mode == block2::ElemOpTypes::SZ;
  static_assert(kRestricted || kCollinear || mode == block2::ElemOpTypes::SGF);
  static_assert(std::same_as<T, double> ||
                (mode == block2::ElemOpTypes::SGF &&
                 std::same_as<T, std::complex<double>>));
  using Symmetry = std::conditional_t<
      kRestricted, block2::SU2,
      std::conditional_t<kCollinear, block2::SZ, block2::SGF>>;

 public:
  using Scalar = T;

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
      ArrayRequire(
          options.sweeps > 0 && options.threads > 0 &&
              (!context || options.threads <= context->ThreadLimit()) &&
              options.bond_dimension > 0 &&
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
      const auto sweeps = static_cast<std::size_t>(options.sweeps);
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
      options_.bond_dimensions = {};
      options_.noises = {};
      options_.davidson_thresholds = {};
      options_.mps_directory = {};
    });
    if (context_) {
      context_->MatchWords(std::array<std::uint64_t, 15>{
          static_cast<std::uint64_t>(mode), sizeof(Scalar), options.stack_bytes,
          options.bond_dimension, std::uint64_t(options.sweeps),
          std::uint64_t(options.threads),
          std::bit_cast<std::uint64_t>(options.energy_tolerance),
          std::bit_cast<std::uint64_t>(options.davidson_tolerance),
          std::uint64_t(std::int64_t(options.twice_spin)), options.seed,
          options.initial_bond_dimension,
          std::bit_cast<std::uint64_t>(options.cutoff),
          std::uint64_t(options.davidson_max_iterations),
          std::uint64_t(options.davidson_soft_max_iterations),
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
    mps_.reset();
    driver_.reset();
    if (context_) {
      context_->ReleaseResource();
    }
  }

  DMRGSolver(const DMRGSolver&) = delete;
  DMRGSolver& operator=(const DMRGSolver&) = delete;

  // The incoming complete chemists' tensor is used in the supplied orbital
  // order. SGF uses all particle-number-allowed occupations.
  void SolveInto(CIHamiltonianView<Scalar> input, std::span<double> energies) {
    if constexpr (kCollinear) {
      SolveInto(CISpatialHamiltonianView<Scalar>::Restricted(input), energies);
    } else {
      Phase([&] {
        input.Validate();
        ArrayRequire(!input.HasCanonicalPairs() &&
                         input.layout ==
                             (kRestricted ? CIOrbitalLayout::kInterleavedSpatial
                                          : CIOrbitalLayout::kSpinOrbital),
                     ArrayErrorCode::kLayout);
      });
      Run({{},
           {input.one_body},
           {input.chemists},
           {},
           input.electrons,
           input.core_energy},
          energies);
    }
  }

  void SolveInto(CISpatialHamiltonianView<Scalar> input,
                 std::span<double> energies)
    requires kCollinear
  {
    Phase([&] {
      input.Validate();
      ArrayRequire(input.Modes() == 2 * input.AlphaModes(),
                   ArrayErrorCode::kShape);
    });
    Run(input, energies);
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
    const bool owns = !context_ || context_->Rank() == root;
    if (context_) {
      context_->MatchWords(std::array<std::uint64_t, 4>{
          degree, bra_root, ket_root, static_cast<std::uint64_t>(root)});
    }
    auto count = 1UZ;
    Phase([&] {
      ArrayRequire(mps_ && bra_root < roots_ && ket_root < roots_ &&
                       (!context_ || (root >= 0 && root < context_->Size())),
                   ArrayErrorCode::kBounds);
      if (owns) {
        ArrayRequire(std::ranges::all_of(output.shape(),
                                         [&](auto n) { return n == sites_; }),
                     ArrayErrorCode::kShape);
        ArrayCheckOutput(output);
      } else {
        ArrayRequire(!output.Size(), ArrayErrorCode::kShape);
      }
      for (auto i = 0UZ; i < 2 * degree; ++i) {
        count = ArrayMultiply(count, sites_);
      }
      ArrayRequire(
          degree > electrons_ || ArrayMultiply(count, sizeof(Scalar)) <=
                                     byte_limit_ - options_.stack_bytes,
          ArrayErrorCode::kWorkspace);
    });
    if (degree > electrons_) {
      if (owns) {
        FillInto(output, Scalar{});
      }
      return;
    }
    std::array<char, 2 * degree + 1> expression{};
    std::fill_n(expression.begin(), degree, 'C');
    std::fill_n(expression.begin() + degree, degree, 'D');
    const auto bra =
        roots_ == 1 ? mps_ : driver_->split_mps(mps_, int(bra_root), "RDM-BRA");
    const auto ket = bra_root == ket_root
                         ? bra
                         : driver_->split_mps(mps_, int(ket_root), "RDM-KET");
    const auto density = Density(2 * degree, expression.data(), ket, bra);
    Phase([&] {
      if (owns) {
        ArrayRequire(density.size() == 1 && density[0]->size() == count,
                     ArrayErrorCode::kShape);
        const auto& values = *density[0]->data;
        for (auto i = 0UZ; i < count; ++i) {
          output.data()[output.LinearOffset(i)] = values[i];
        }
      }
    });
  }

 private:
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
    IntegralView(CISpatialHamiltonianView<Scalar> view, double core)
        : input(view) {
      this->params.emplace("norb", std::to_string(input.AlphaModes()));
      this->const_e = core;
    }

    Scalar t(std::uint16_t p, std::uint16_t q) const override {
      return t(0, p, q);
    }
    Scalar t(std::uint8_t spin, std::uint16_t p,
             std::uint16_t q) const override {
      return input.one_body[spin].At({p, q});
    }
    Scalar v(std::uint16_t p, std::uint16_t q, std::uint16_t r,
             std::uint16_t s) const override {
      return v(0, 0, p, q, r, s);
    }
    Scalar v(std::uint8_t first, std::uint8_t second, std::uint16_t p,
             std::uint16_t q, std::uint16_t r, std::uint16_t s) const override {
      if (first == second) {
        return input.same_spin[first].At({p, q, r, s});
      }
      return first == 0 ? input.mixed_spin.At({p, q, r, s})
                        : input.mixed_spin.At({r, s, p, q});
    }

    CISpatialHamiltonianView<Scalar> input;
  };

  using MPO = block2::MPO<Symmetry, Scalar>;
  using MPS = block2::MPS<Symmetry, Scalar>;

  auto Density(int operators, const char* expression,
               const std::shared_ptr<MPS>& ket,
               const std::shared_ptr<MPS>& bra) {
    constexpr auto algorithm = block2::ExpectationAlgorithmTypes::SymbolFree;
    if constexpr (std::same_as<Scalar, double>) {
      if (ket->dot == 2 && bra->dot == 2) {
        return driver_->get_npdm({expression}, ket, bra, 0, algorithm, 0, 0.);
      }
    }
    {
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
          state->info->bond_dim = std::max(
              state->info->bond_dim, state->info->get_max_bond_dimension());
        };
        load(right);
        if (left != right) {
          load(left);
        }
      });
      driver_->align_mps_center(left, right);
      const auto make = [this]<class Native>(auto&&... args) {
        return std::allocate_shared<Native>(
            std::pmr::polymorphic_allocator<Native>(&resource_),
            std::forward<decltype(args)>(args)...);
      };
      const auto permutations =
          make.template operator()<block2::SpinPermScheme>(
              block2::SpinPermScheme::initialize_sz(operators, expression));
      const auto scheme =
          make.template operator()<block2::NPDMScheme>(permutations);
      using DensityMPO = block2::GeneralNPDMMPO<Symmetry, Scalar>;
      auto source =
          make.template operator()<DensityMPO>(driver_->ghamil, scheme, true);
      source->delta_quantum = (left->info->target - right->info->target)[0];
      source->parallel_rule = driver_->prule;
      source->build();
      const auto rule =
          make.template operator()<block2::Rule<Symmetry, Scalar>>();
      std::shared_ptr<MPO> mpo =
          make.template operator()<block2::SimplifiedMPO<Symmetry, Scalar>>(
              source, rule, false, false);
      if (driver_->prule) {
        mpo = make.template operator()<block2::ParallelMPO<Symmetry, Scalar>>(
            mpo, driver_->prule);
      }
      using Environment = block2::MovingEnvironment<Symmetry, Scalar, Scalar>;
      const auto environment =
          make.template operator()<Environment>(mpo, left, right, "NPDM");
      environment->cached_contraction = false;
      environment->fused_contraction_rotation = true;
      environment->init_environments(false);
      block2::Expect<Symmetry, Scalar, Scalar, Scalar> expect(
          environment, left->info->bond_dim, right->info->bond_dim);
      expect.algo_type = algorithm;
      expect.zero_dot_algo = std::same_as<Scalar, double>;
      expect.cutoff = 0.;
      expect.iprint = 0;
      expect.solve(true, right->center == 0);
      environment->remove_partition_files();
      return expect.get_npdm();
    }
  }

  int PrepareSweeps(std::vector<block2::ubond_t>& bonds,
                    std::vector<double>& noises,
                    std::vector<double>& thresholds) const {
    const auto last_threshold = options_.energy_tolerance == 0.
                                    ? 1e-9
                                    : options_.energy_tolerance / 10.;
    const auto sweeps = static_cast<std::size_t>(options_.sweeps);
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
      ArrayRequire(end <= std::size_t(std::numeric_limits<int>::max()) &&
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
                 std::vector<double> thresholds) {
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
    const auto tolerance = HasSweepSchedule() ? 0. : options_.energy_tolerance;
    // Complex NPDMs use the native two-site MPS layout.
    const bool switch_sites = std::same_as<Scalar, double> &&
                              !options_.two_site_only &&
                              two_site_sweeps < sweeps;
    if (switch_sites) {
      sweep.solve(two_site_sweeps, mps->center == 0, 0.);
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
    if (switch_sites) {
      mps->dot = 1;
      Phase([&] { mps->save_data(); });
    }
    environment->remove_partition_files();
    mps->info->bond_dim = std::max(mps->info->bond_dim, bonds.back());
    return std::move(sweep.energies.back());
  }

  void Run(CISpatialHamiltonianView<Scalar> input, std::span<double> energies) {
    const auto sites = input.AlphaModes();
    const auto electrons = input.electrons;
    const auto core = input.core_energy;
    if (context_) {
      context_->MatchWords(
          std::array<std::uint64_t, 4>{sites, electrons, energies.size(),
                                       std::bit_cast<std::uint64_t>(core)});
    }
    std::shared_ptr<Expression> expression;
    std::shared_ptr<block2::FCIDUMP<Scalar>> complete_integrals;
    const auto rank = context_ ? context_->Rank() : 0;
    const auto ranks = context_ ? context_->Size() : 1;
    Phase([&] {
      const auto spin = std::int64_t(options_.twice_spin);
      const auto magnitude = std::uint64_t(std::abs(spin));
      ArrayRequire(!mps_ && sites >= 2 &&
                       sites < std::numeric_limits<std::uint16_t>::max() &&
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
      // A zero seed makes block2 choose the process-local clock.
      block2::Random::rand_seed(options_.seed == 0 ? 1234 : options_.seed);
      driver_->initialize_system(int(sites), int(electrons), int(spin), -1, {},
                                 -1, 0, false);
      complete_integrals = std::allocate_shared<IntegralView>(
          std::pmr::polymorphic_allocator<IntegralView>(&resource_), input,
          rank == 0 ? core : 0.);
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
            value /= static_cast<double>(ranks);
          }
        }
      });
    }
    complete_integrals.reset();
    std::shared_ptr<MPO> mpo;
    Phase([&] {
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
      const auto initial =
          options_.initial_bond_dimension == 0
              ? bonds.front()
              : static_cast<block2::ubond_t>(options_.initial_bond_dimension);
      mps = driver_->get_random_mps("CASCI", initial, 0, 2, driver_->target,
                                    static_cast<int>(energies.size()));
    });
    // All ranks need the root's MPS files before initializing environments.
    const auto roots = RunSweeps(mpo, mps, two_site_sweeps, bonds, noises,
                                 std::move(thresholds));
    Phase([&] {
      ArrayRequire(roots.size() == energies.size(), ArrayErrorCode::kBackend);
      for (auto i = 0UZ; i < roots.size(); ++i) {
        const auto energy = static_cast<double>(roots[i]);
        ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
        energies[i] = energy;
      }
    });
    mps_ = std::move(mps);
    sites_ = sites;
    electrons_ = electrons;
    roots_ = roots.size();
  }

  PmrResource resource_;
  ExecutionContext* context_;
  DMRGOptions options_;
  std::pmr::vector<block2::ubond_t> bond_dimensions_{&resource_};
  std::pmr::vector<double> noises_{&resource_},
      davidson_thresholds_{&resource_};
  std::size_t byte_limit_ = 0, sites_ = 0, electrons_ = 0, roots_ = 0;
  std::optional<Driver> driver_;
  std::shared_ptr<MPS> mps_;
};

}  // namespace autoqc
#endif  // AUTOQC_USE_BLOCK2
#endif  // AUTOQC_CI_DMRG_HPP
