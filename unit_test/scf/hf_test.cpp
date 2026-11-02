#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <new>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "mol/atomic.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_io.hpp"
#include "mol/potential.hpp"
#include "mol/sap.hpp"
#include "orbitals/projection.hpp"
#include "scf/atomic.hpp"
#include "scf/checkpoint.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/driver.hpp"
#include "scf/ghf.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/kdiis.hpp"
#include "scf/krhf.hpp"
#include "scf/mean_field.hpp"
#include "scf/newton.hpp"
#include "scf/qed.hpp"
#include "scf/qed_integrals.hpp"
#include "scf/response.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "scf/rohf.hpp"
#include "scf/smh.hpp"
#include "scf/soscf.hpp"
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2camf.hpp"
#include "scf/x2chf.hpp"
#include "scf/x2cmmf.hpp"
#include "scf/x2cmp.hpp"
#include "scf/x2csap.hpp"
#include "scf/x2csnso.hpp"
#include "utils/allocator.hpp"
#include "utils/checkpoint.hpp"
#include "utils/eigensolver.hpp"
#include "utils/kramers.hpp"
#include "utils/lapack.hpp"
#include "utils/mixing.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/newton.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"

namespace autoqc {

TEST(HF, SMHParametersFollowPublishedSIAndStableInteractionLimits) {
  constexpr double kEv = 27.211386245981;
  for (const auto [element, hardness] :
       std::array<std::pair<unsigned, double>, 8>{{{1, 6.4299},
                                                   {2, 12.5449},
                                                   {24, 3.3017},
                                                   {56, .9201},
                                                   {57, 1.1571},
                                                   {71, 4.4766},
                                                   {72, 4.7065},
                                                   {86, 2.8899}}}) {
    EXPECT_NEAR(SMHChemicalHardness(element) * kEv, hardness, 2e-15);
  }
  EXPECT_THROW(SMHChemicalHardness(0), ArrayError);
  EXPECT_THROW(SMHChemicalHardness(87), ArrayError);
  SMHParameters parameters;
  EXPECT_EQ(parameters.coulomb_exponent, 1.92);
  EXPECT_EQ(parameters.exchange_exponent, 2.27);
  for (double power : {1.92, 2.27}) {
    EXPECT_EQ(SMHInteraction(0, .2, .4, power), std::midpoint(.2, .4));
    EXPECT_NEAR(1e12 * SMHInteraction(1e12, .2, .4, power), 1, 1e-13);
    EXPECT_NEAR(
        SMHInteraction(2, .2, .4, power),
        std::pow(std::pow(2., power) + std::pow(.3, -power), -1 / power),
        1e-15);
    EXPECT_DOUBLE_EQ(SMHInteraction(0, 1e-300, 1e-300, power), 1e-300);
    EXPECT_TRUE(std::isfinite(SMHInteraction(1e300, 1e300, 1e300, power)));
  }
  for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    parameters.coulomb_exponent = bad;
    EXPECT_THROW(parameters.Validate(), ArrayError);
    EXPECT_THROW(SMHInteraction(1, bad, .2, 1.92), ArrayError);
  }
  EXPECT_THROW(SMHInteraction(-1, .2, .3, 1.92), ArrayError);
}

TEST(HF, SMHOAOContractionMatchesIndependentFourIndexOracleWithoutAllocation) {
  const auto mol = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .Atom("H", 0, 0, 2.3)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(8)
                       .Build();
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpherical), 6U);
  BudgetAllocator tracked(mol.GetAllocator());
  const SMHSpatialModel model(mol.View(), tracked.GetAllocator());
  EXPECT_EQ(model.WorkspaceElements(), 40U);
  EXPECT_THROW((SMHSpatialModel(mol.View(), tracked.GetAllocator(), {}, {},
                                model.Bytes() - 1)),
               ArrayError);
  auto oversized = mol.View();
  oversized.layout.counts.nao[1] = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW((SMHSpatialModel(oversized, tracked.GetAllocator())),
               ArrayError);
  const std::array invalid_hardness{.2, 0.};
  EXPECT_THROW((SMHSpatialModel(mol.View(), tracked.GetAllocator(), {},
                                invalid_hardness)),
               ArrayError);
  const auto check = [&]<class T>() {
    std::array<T, 36> data{}, j{}, k{}, ref_j{}, ref_k{};
    std::array<T, 40> scratch{};
    const NDArray<T, 2> original(data, {6, 6}), jout(j, {6, 6}),
        kout(k, {6, 6}, {1, 6});
    for (std::size_t i = 0; i < 36; ++i) {
      if constexpr (std::is_same_v<T, double>) {
        data[i] = .03 * static_cast<double>(i) - .2;
      } else {
        data[i] = T(.03 * static_cast<double>(i) - .2,
                    .01 * static_cast<double>(i % 7));
      }
    }
    const NDArray<const T, 2> reversed(data, {6, 6}, {-6, 1}, 30);
    const auto density = reversed.TransposeView({1, 0}).Conjugate();
    // Independent Eq19 delta-ERI enumeration. Li has5 AOs, H has1.
    const auto gamma = [](std::size_t i, std::size_t k, double power) {
      const double first = (i < 5 ? 2.3746 : 6.4299) / 27.211386245981;
      const double second = (k < 5 ? 2.3746 : 6.4299) / 27.211386245981;
      const double distance = (i < 5) == (k < 5) ? 0 : 2.3;
      return std::pow(
          std::pow(distance, power) + std::pow((first + second) / 2, -power),
          -1 / power);
    };
    for (std::size_t i = 0; i < 6; ++i) {
      for (std::size_t j = 0; j < 6; ++j) {
        for (std::size_t p = 0; p < 6; ++p) {
          for (std::size_t q = 0; q < 6; ++q) {
            if (i == j && p == q) {
              ref_j[i * 6 + j] += gamma(i, p, 1.92) * density.At({p, q});
            }
            if (i == p && j == q) {
              ref_k[i * 6 + j] += gamma(i, j, 2.27) * density.At({p, q});
            }
          }
        }
      }
    }
    const auto allocations = tracked.Stats().allocations;
    double maximum_error = 0, error_norm = 0, reference_norm = 0;
    const auto compare = [&](T actual, T expected) {
      const double error = std::abs(actual - expected);
      maximum_error = std::max(maximum_error, error);
      error_norm = std::hypot(error_norm, error);
      reference_norm = std::hypot(reference_norm, std::abs(expected));
      EXPECT_LE(error, 2e-14);
    };
    for (const auto flags :
         {std::array{true, true}, std::array{true, false},
          std::array{false, true}, std::array{false, false}}) {
      std::ranges::fill(j, T(std::numeric_limits<double>::quiet_NaN()));
      std::ranges::fill(k, T(std::numeric_limits<double>::quiet_NaN()));
      model.ComputeOAOInto(model.SourceFrame(), density, {jout, kout},
                           std::span<T>(scratch), flags[0], flags[1]);
      for (auto write : {GtoWrite::kAssign, GtoWrite::kAccumulate}) {
        model.ComputeOAOInto(model.SourceFrame(), density, {jout, kout},
                             std::span<T>(scratch), flags[0], flags[1], write);
        const double factor = write == GtoWrite::kAssign ? 1 : 2;
        for (std::size_t i = 0; i < 6; ++i) {
          for (std::size_t col = 0; col < 6; ++col) {
            if (flags[0]) {
              compare(jout.At({i, col}), factor * ref_j[i * 6 + col]);
            }
            if (flags[1]) {
              compare(kout.At({i, col}), factor * ref_k[i * 6 + col]);
            }
          }
        }
      }
    }
    std::ranges::fill(j, T(3));
    std::ranges::fill(k, T(4));
    const auto saved_j = j, saved_k = k;
    EXPECT_THROW(
        model.ComputeOAOInto(model.SourceFrame(), density, {jout, kout},
                             std::span<T>(scratch).first(39)),
        ArrayError);
    auto wrong = model.SourceFrame();
    wrong.identity[0] ^= 1;
    EXPECT_THROW(model.ComputeOAOInto(wrong, density, {jout, kout},
                                      std::span<T>(scratch)),
                 ArrayError);
    EXPECT_THROW(model.ComputeOAOInto(model.SourceFrame(), density,
                                      {original, kout}, std::span<T>(scratch)),
                 ArrayError);
    data[0] = T(std::numeric_limits<double>::infinity());
    EXPECT_THROW(model.ComputeOAOInto(model.SourceFrame(), density,
                                      {jout, kout}, std::span<T>(scratch)),
                 ArrayError);
    std::ranges::fill(data, T(std::numeric_limits<double>::max()));
    EXPECT_THROW(model.ComputeOAOInto(model.SourceFrame(), density,
                                      {jout, kout}, std::span<T>(scratch)),
                 ArrayError);
    EXPECT_EQ(j, saved_j);
    EXPECT_EQ(k, saved_k);
    std::ranges::fill(k, T(std::numeric_limits<double>::max()));
    const auto overflow_k = k;
    EXPECT_THROW(model.ComputeOAOInto(model.SourceFrame(), density,
                                      {jout, kout}, std::span<T>(scratch),
                                      false, true, GtoWrite::kAccumulate),
                 ArrayError);
    EXPECT_EQ(j, saved_j);
    EXPECT_EQ(k, overflow_k);
    EXPECT_EQ(tracked.Stats().allocations, allocations);
    msg::println("SMH OAO {} max_abs={:.9e} normalized_norm={:.9e}",
                 std::is_same_v<T, double> ? "real" : "complex", maximum_error,
                 error_norm / std::max(1., reference_norm));
  };
  check.template operator()<double>();
  check.template operator()<std::complex<double>>();
}

template <class T>
struct SMHMicroExampleForTest {
  std::size_t channels;
  std::array<T, 4> overlap{T(2), T(1), T(1), T(2)}, x{}, y{};
  std::array<T, 8> anchor_d{}, anchor_f{}, d{}, f{}, c{};
  std::array<double, 4> eps{-1, .5, -.9, .7}, occ{};
  std::array<SCFOccupation, 2> filling{};
  explicit SMHMicroExampleForTest(std::size_t count) : channels(count) {
    const double root = std::sqrt(3.);
    x = {T((1 + 1 / root) / 2), T((1 / root - 1) / 2), T((1 / root - 1) / 2),
         T((1 + 1 / root) / 2)};
    y = {T((1 + root) / 2), T((root - 1) / 2), T((root - 1) / 2),
         T((1 + root) / 2)};
    for (std::size_t h = 0; h < count; ++h) {
      filling[h] = {1, 0, count == 1 ? 2. : 1.};
      occ[2 * h] = filling[h].weight;
      T b = h == 0 ? T(.2) : T(-.1);
      if constexpr (!std::same_as<T, double>) {
        b += T(0, h == 0 ? .1 : .15);
      }
      const std::array a{T(-1 + .1 * static_cast<double>(h)), b,
                         ArrayConjugate(b),
                         T(.5 + .2 * static_cast<double>(h))};
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          c[4 * h + 2 * i + j] = x[2 * i + j];
          anchor_d[4 * h + 2 * i + j] =
              T(filling[h].weight) * x[2 * i] * x[2 * j];
          for (std::size_t p = 0; p < 2; ++p) {
            for (std::size_t q = 0; q < 2; ++q) {
              anchor_f[4 * h + 2 * i + j] +=
                  y[2 * i + p] * a[2 * p + q] * y[2 * q + j];
            }
          }
        }
      }
    }
    std::ranges::fill(d, T(std::numeric_limits<double>::quiet_NaN()));
    std::ranges::fill(f, T(3));
  }
  SCFStateView<T> State(AOFrame frame) {
    return {frame,
            channels,
            std::span<T>(d).first(4 * channels),
            std::span<T>(f).first(4 * channels),
            std::span<T>(c).first(4 * channels),
            std::span<double>(eps).first(2 * channels),
            std::span<double>(occ).first(2 * channels)};
  }
  static void Combine(SCFStateView<T> state, NDArray<const T, 2> zero,
                      std::span<const JKOutput<T>> jk, std::span<T> output) {
    if (state.channels == 1) {
      if constexpr (std::same_as<T, double>) {
        RHF::FockInto(state, zero, jk, output);
      } else {
        ComplexRHF::FockInto(state, zero, jk, output);
      }
    } else {
      if constexpr (std::same_as<T, double>) {
        UHF::FockInto(state, zero, jk, output);
      } else {
        // General complex two-channel algebra; no ComplexUHF method is implied.
        for (std::size_t h = 0; h < 2; ++h) {
          CopyInto(jk[0].j, state.Fock(h));
          CopyInto(jk[1].j, state.Fock(h), T{1}, T{1});
          CopyInto(jk[h].k, state.Fock(h), T{-1}, T{1});
        }
      }
    }
  }
};

TEST(HF, SMHMicroLowdinJacobiMatchesAnalyticAndIndependentDenseReferences) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.3)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(8)
                       .Build();
  BudgetAllocator tracked(mol.GetAllocator());
  const SMHSpatialModel model(mol.View(), tracked.GetAllocator());
  // NumPy dense delta-ERI/eigh,3microsteps,.4Eh shift; no production kernel
  // used.
  const std::array<std::array<double, 8>, 4> reference_real{
      {{1.3155501228508797, -.5253136385463382, -.5253136385463382,
        .20976351569545848},
       {.6577866016496635, -.26270500244459255, -.26270500244459255,
        .1049184007949285, .596097352784058, -.12042650464844426,
        -.12042650464844426, .0243291518643859},
       {1.3089299380882942, -.5233726329472221, -.5233726329472221,
        .2144426948589279},
       {.6544703392618824, -.2617171127034103, -.2617171127034103,
        .107246773441528, .590573894289343, -.12138137072576247,
        -.1213813707257625, .030807476436419175}}};
  const std::array<std::array<double, 8>, 4> reference_imag{
      {{},
       {},
       {-3.469446951953614e-18, -.08228943059151501, .08228943059151501,
        3.469446951953614e-18},
       {0, -.04115805045443096, .04115805045443096, 0, 3.469446951953614e-18,
        -.058827325054078894, .058827325054078894, -3.469446951953614e-18}}};
  const std::array rms{.01421068572230913, .0055439429954661406,
                       .015548502129622785, .006791766357000255};
  const auto check = [&]<class T>(std::size_t channels) {
    SMHMicroExampleForTest<T> sample(channels);
    const auto original = sample;
    const auto filling = std::span(sample.filling).first(channels);
    const NDArray<const T, 2> s(sample.overlap, {2, 2});
    SMHMicroOptions one;
    one.max_iterations = one.max_sweeps = 1;
    one.level_shift = 0;
    one.density_tolerance = 1e-14;
    SMHMicroWorkspace<T> analytic(model, s, filling, tracked.GetAllocator(),
                                  one);
    auto many = one;
    many.max_iterations = 3;
    many.level_shift = .4;
    SMHMicroWorkspace<T> work(model, s, filling, tracked.GetAllocator(), many);
    const auto allocations = tracked.Stats().allocations;
    const auto call = [&](auto& engine) {
      return engine.RefineInto(
          sample.State(model.SourceFrame()),
          std::span<const T>(sample.anchor_d).first(4 * channels),
          std::span<const T>(sample.anchor_f).first(4 * channels),
          SMHMicroExampleForTest<T>::Combine);
    };
    const auto step = call(analytic);
    EXPECT_EQ(step.iterations, 1U);
    EXPECT_EQ(step.model_builds, 2U);
    EXPECT_EQ(step.rotations, channels);
    EXPECT_LT(step.block_residual, 2e-14);
    EXPECT_FALSE(step.model_converged);
    for (std::size_t h = 0; h < channels; ++h) {
      T b = h == 0 ? T(.2) : T(-.1);
      if constexpr (!std::same_as<T, double>) {
        b += T(0, h == 0 ? .1 : .15);
      }
      const double angle =
          .5 * std::atan2(2 * std::abs(b), 1.5 + .1 * static_cast<double>(h));
      const T sine = -ArrayConjugate(b) / T(std::abs(b)) * T(std::sin(angle));
      for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_NEAR(std::abs(sample.c[4 * h + 2 * i] -
                             (T(std::cos(angle)) * sample.x[2 * i] +
                              sine * sample.x[2 * i + 1])),
                    0, 2e-13);
        EXPECT_NEAR(std::abs(sample.c[4 * h + 2 * i + 1] -
                             (-ArrayConjugate(sine) * sample.x[2 * i] +
                              T(std::cos(angle)) * sample.x[2 * i + 1])),
                    0, 2e-13);
      }
    }
    sample = original;
    // Prepared coordinate maps own their numerical values, not this raw S.
    std::ranges::fill(sample.overlap,
                      T(std::numeric_limits<double>::quiet_NaN()));
    const auto result = call(work);
    EXPECT_EQ(result.iterations, 3U);
    EXPECT_EQ(result.model_builds, 4U);
    EXPECT_FALSE(result.model_converged);
    const auto index = (std::same_as<T, double> ? 0 : 2) + channels - 1;
    double maximum = 0, error_norm = 0, reference_norm = 0;
    for (std::size_t i = 0; i < channels * 4; ++i) {
      T expected = T(reference_real[index][i]);
      if constexpr (!std::same_as<T, double>) {
        expected += T(0, reference_imag[index][i]);
      }
      const double error = std::abs(sample.d[i] - expected);
      maximum = std::max(maximum, error);
      error_norm = std::hypot(error_norm, error);
      reference_norm = std::hypot(reference_norm, std::abs(expected));
      EXPECT_LE(error, 2e-12);
    }
    EXPECT_NEAR(result.density_rms, rms[index], 2e-12);
    for (std::size_t h = 0; h < channels; ++h) {
      T charge{};
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          T metric{};
          for (std::size_t p = 0; p < 2; ++p) {
            for (std::size_t q = 0; q < 2; ++q) {
              metric += ArrayConjugate(sample.c[4 * h + 2 * p + i]) *
                        original.overlap[2 * p + q] *
                        sample.c[4 * h + 2 * q + j];
            }
          }
          EXPECT_NEAR(std::abs(metric - T(i == j)), 0, 2e-12);
          charge += sample.d[4 * h + 2 * i + j] * original.overlap[2 * j + i];
        }
      }
      EXPECT_NEAR(std::abs(charge - T(channels == 1 ? 2 : 1)), 0, 2e-12);
    }
    EXPECT_EQ(sample.f, original.f);
    EXPECT_EQ(sample.eps, original.eps);
    EXPECT_EQ(sample.occ, original.occ);
    EXPECT_EQ(tracked.Stats().allocations, allocations);
    msg::println(
        "SMH micro {} channels={} max_abs={:.9e} normalized_norm={:.9e} "
        "owned_bytes={} preparation_bytes={}",
        std::same_as<T, double> ? "real" : "complex", channels, maximum,
        error_norm / std::max(1., reference_norm), work.Bytes(),
        work.PreparationBytes());
  };
  for (std::size_t channels : {1U, 2U}) {
    check.template operator()<double>(channels);
    check.template operator()<std::complex<double>>(channels);
  }
}

TEST(HF, SMHMicroFailuresPreserveOutputsAndPreparedWorkspaceCanBeReused) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.3)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(8)
                       .Build();
  BudgetAllocator tracked(mol.GetAllocator());
  const SMHSpatialModel model(mol.View(), tracked.GetAllocator());
  const auto check = [&]<class T>() {
    SMHMicroExampleForTest<T> sample(1);
    std::ranges::fill(sample.d, T(9));
    const auto original = sample;
    const auto filling = std::span(sample.filling).first(1);
    const NDArray<const T, 2> s(sample.overlap, {2, 2});
    SMHMicroOptions options;
    options.max_iterations = 3;
    options.density_tolerance = 1e-14;
    SMHMicroWorkspace<T> work(model, s, filling, tracked.GetAllocator(),
                              options);
    EXPECT_THROW(
        (SMHMicroWorkspace<T>(model, s, filling, tracked.GetAllocator(),
                              options, work.PreparationBytes() - 1)),
        ArrayError);
    const std::array<T, 4> singular{T(1), T(1), T(1), T(1)};
    EXPECT_THROW(
        (SMHMicroWorkspace<T>(model, NDArray<const T, 2>(singular, {2, 2}),
                              filling, tracked.GetAllocator(), options)),
        ArrayError);
    const auto allocations = tracked.Stats().allocations;
    const auto d = std::span<const T>(sample.anchor_d).first(4);
    const auto f = std::span<const T>(sample.anchor_f).first(4);
    auto state = sample.State(model.SourceFrame());
    auto bad = state;
    bad.frame.identity[0] ^= 1;
    EXPECT_THROW(work.RefineInto(bad, d, f, SMHMicroExampleForTest<T>::Combine),
                 ArrayError);
    EXPECT_THROW(work.RefineInto(state, d.first(3), f,
                                 SMHMicroExampleForTest<T>::Combine),
                 ArrayError);
    bad = state;
    bad.density = bad.coefficients;
    EXPECT_THROW(work.RefineInto(bad, d, f, SMHMicroExampleForTest<T>::Combine),
                 ArrayError);
    sample.occ[0] = .5;
    EXPECT_THROW(
        work.RefineInto(state, d, f, SMHMicroExampleForTest<T>::Combine),
        ArrayError);
    sample.occ = original.occ;
    sample.c[0] *= T(2);
    EXPECT_THROW(
        work.RefineInto(state, d, f, SMHMicroExampleForTest<T>::Combine),
        ArrayError);
    sample.c = original.c;
    sample.anchor_f[0] = T(std::numeric_limits<double>::infinity());
    EXPECT_THROW(
        work.RefineInto(state, d, f, SMHMicroExampleForTest<T>::Combine),
        ArrayError);
    sample.anchor_f = original.anchor_f;
    EXPECT_THROW(
        work.RefineInto(state, d, f,
                        [](auto proposed, auto, auto, auto) {
                          proposed.fock[0] =
                              T{};  // Missing writes must not reuse an older F.
                        }),
        ArrayError);
    std::size_t calls = 0;
    const auto interrupted = [&](auto proposed, auto zero, auto jk,
                                 auto output) {
      if (++calls == 3) {
        throw ArrayError(ArrayErrorCode::kBackend);
      }
      SMHMicroExampleForTest<T>::Combine(proposed, zero, jk, output);
    };
    EXPECT_THROW(work.RefineInto(state, d, f, interrupted), ArrayError);
    EXPECT_EQ(calls, 3U);
    EXPECT_EQ(sample.c, original.c);
    EXPECT_EQ(sample.d, original.d);
    EXPECT_EQ(sample.f, original.f);
    EXPECT_EQ(sample.eps, original.eps);
    EXPECT_EQ(sample.occ, original.occ);
    const auto recovered =
        work.RefineInto(state, d, f, SMHMicroExampleForTest<T>::Combine);
    EXPECT_EQ(recovered.iterations, 3U);
    EXPECT_EQ(recovered.model_builds, 4U);
    EXPECT_EQ(tracked.Stats().allocations, allocations);
  };
  check.template operator()<double>();
  check.template operator()<std::complex<double>>();
}

TEST(HF, SMHMicroFullAndEmptyChannelsPreserveTheirSubspaces) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.3)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(8)
                       .Build();
  BudgetAllocator tracked(mol.GetAllocator());
  const SMHSpatialModel model(mol.View(), tracked.GetAllocator());
  const auto check = [&]<class T>() {
    SMHMicroExampleForTest<T> sample(2);
    sample.filling[0].count = 2;
    sample.filling[1].count = 0;
    sample.occ = {1, 1, 0, 0};
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        sample.anchor_d[2 * i + j] = sample.x[2 * i] * sample.x[2 * j] +
                                     sample.x[2 * i + 1] * sample.x[2 * j + 1];
        sample.anchor_d[4 + 2 * i + j] = T{};
      }
    }
    const auto original = sample;
    SMHMicroWorkspace<T> work(model,
                              NDArray<const T, 2>(sample.overlap, {2, 2}),
                              sample.filling, tracked.GetAllocator());
    const auto allocations = tracked.Stats().allocations;
    const auto report =
        work.RefineInto(sample.State(model.SourceFrame()), sample.anchor_d,
                        sample.anchor_f, SMHMicroExampleForTest<T>::Combine);
    EXPECT_TRUE(report.model_converged);
    EXPECT_EQ(report.iterations, 1U);
    EXPECT_EQ(report.model_builds, 2U);
    EXPECT_EQ(report.rotations, 0U);
    EXPECT_EQ(report.sweeps, 0U);
    EXPECT_EQ(report.block_residual, 0);
    for (std::size_t i = 0; i < sample.c.size(); ++i) {
      EXPECT_NEAR(std::abs(sample.c[i] - original.c[i]), 0, 2e-13);
      EXPECT_NEAR(std::abs(sample.d[i] - sample.anchor_d[i]), 0, 2e-13);
    }
    EXPECT_EQ(sample.f, original.f);
    EXPECT_EQ(sample.eps, original.eps);
    EXPECT_EQ(sample.occ, original.occ);
    EXPECT_EQ(tracked.Stats().allocations, allocations);
  };
  check.template operator()<double>();
  check.template operator()<std::complex<double>>();
}

TEST(HF, SMHPairedMixingPreservesAffineFockDensityAnchorsAndOrdinaryUpdates) {
  const auto check = [&]<class T>(DIISKind kind) {
    const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
    const std::array<T, 4> s{T(1), T{}, T{}, T(1)};
    T off = T(.2);
    if constexpr (!std::same_as<T, double>) {
      off += T(0, .1);
    }
    const std::array<T, 4> h{T(-1), off, ArrayConjugate(off), T(.4)};
    const SCFProblemView<T> problem{frame, {s, {2, 2}}, {h, {2, 2}}, .3};
    const std::array filling{SCFOccupation{1, 0, 2}};
    BudgetAllocator allocator(SystemAllocator());
    SCFOptions options;
    options.max_cycles = 6;
    options.energy_tolerance = options.gradient_tolerance =
        options.density_tolerance = 1e-16;
    options.diis = kind;
    options.mixing.history = 2;
    options.mixing.damping = .61;
    options.fock_damping = .23;
    options.level_shift = .4;
    SCFWorkspace<T> ordinary(2, 1, allocator.GetAllocator(), options);
    SCFWorkspace<T, true> paired(2, 1, allocator.GetAllocator(), options);
    const auto allocations = allocator.Stats().allocations;
    const auto affine = [&](std::span<const T> d) {
      return std::array<T, 4>{h[0] + T(.7) * d[3], h[1] + T(.2) * d[1],
                              h[2] + T(.2) * d[2], h[3] + T(.3) * d[0]};
    };
    std::array<T, 4> d{}, f{}, c{};
    std::array<double, 2> eps{}, occ{};
    const SCFStateView<T> state{frame, 1, d, f, c, eps, occ};
    std::size_t focks = 0, anchors = 0;
    const auto build = [&](auto current, std::span<T> effective) {
      ++focks;
      const auto values = affine(current.density);
      std::ranges::copy(values, current.fock.begin());
      std::ranges::copy(values, effective.begin());
    };
    const auto baseline = ordinary.Run(problem, filling, state, build);
    const auto reference_d = d, reference_f = f;
    focks = 0;
    const auto report = paired.Run(
        problem, filling, state, build, false, SCFIndependentOrbitals{},
        static_cast<SCFSOSCFWorkspace<T>*>(nullptr), nullptr, nullptr, false,
        nullptr,
        [&](std::size_t, auto, std::span<const T> anchor_d,
            std::span<const T> anchor_f, SCFReport&) {
          ++anchors;
          const auto expected = affine(anchor_d);
          for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(std::abs(expected[i] - anchor_f[i]), 0, 3e-13);
          }
        });
    EXPECT_GT(anchors, 2U);  // Includes minimum-history fallback and ring wrap.
    EXPECT_EQ(report.exact_fock_calls, focks);
    EXPECT_EQ(report.exact_fock_calls, baseline.exact_fock_calls);
    EXPECT_EQ(report.orbital_diagonalizations,
              baseline.orbital_diagonalizations);
    for (std::size_t i = 0; i < d.size(); ++i) {
      EXPECT_NEAR(std::abs(d[i] - reference_d[i]), 0, 3e-13);
      EXPECT_NEAR(std::abs(f[i] - reference_f[i]), 0, 3e-13);
    }
    EXPECT_EQ(allocator.Stats().allocations, allocations);
    EXPECT_GT(paired.Bytes(), ordinary.Bytes());
    EXPECT_THROW((SCFWorkspace<T, true>(2, 1, allocator.GetAllocator(), options,
                                        paired.Bytes() - 1)),
                 ArrayError);
    auto singular = s;
    singular[3] = T(1e-14);
    auto invalid = problem;
    invalid.overlap = NDArray<const T, 2>(singular, {2, 2});
    const auto unchanged_d = d, unchanged_c = c, unchanged_f = f;
    EXPECT_THROW(
        paired.Run(invalid, filling, state, build, false,
                   SCFIndependentOrbitals{},
                   static_cast<SCFSOSCFWorkspace<T>*>(nullptr), nullptr,
                   nullptr, false, nullptr, [](auto&&...) { ADD_FAILURE(); }),
        ArrayError);
    EXPECT_EQ(d, unchanged_d);
    EXPECT_EQ(c, unchanged_c);
    EXPECT_EQ(f, unchanged_f);
  };
  for (auto kind : {DIISKind::kCDIIS, DIISKind::kEDIIS, DIISKind::kADIIS}) {
    check.template operator()<double>(kind);
    check.template operator()<std::complex<double>>(kind);
  }
}

TEST(HF, SMHMacroRunUsesModelMicroStepsAndFinishesWithTrueFock) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.8)
                       .Bohr()
                       .Basis("6-31g", 0)
                       .MaxMemory(32)
                       .Build();
  SMHMicroOptions micro;
  micro.max_iterations = 3;
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpherical), 4U);
  std::array<double, 256> eri{};
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    const GtoPlan integrals(
        GtoRequest(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                   AoRepresentation::kSpherical),
        mol.View(), GtoSymmetry::kS1, mol.GetAllocator());
    const NDArray<double, 4> output(eri, {4, 4, 4, 4});
    integrals.Into(mol.View(), output.AsDynamic(), mol.GetAllocator(), context);
  }
  context.Close();
  runtime.Shutdown();
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const auto check = [&](auto method) {
      method.WithBackend(GtoBackend::kLibcint)
          .WithJK(algorithm)
          .WithInitialGuess(InitialGuessKind::kCore);
      const auto reference = method.Run();
      const auto result = method.RunWithSMH(micro, NonrelativisticOneBody{}, 0);
      ASSERT_TRUE(reference.Report().converged);
      ASSERT_TRUE(result.Report().converged);
      EXPECT_GT(result.Report().smh_calls, 0U);
      EXPECT_GT(result.Report().smh_model_builds, result.Report().smh_calls);
      EXPECT_GT(result.Report().smh_iterations, 0U);
      EXPECT_EQ(result.Report().smh_fallbacks, 0U);
      EXPECT_EQ(result.Report().exact_fock_calls,
                result.Report().iterations + 1);
      EXPECT_LE(result.Report().smh_model_builds,
                result.Report().smh_calls * (micro.max_iterations + 1));
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 2e-10);
      EXPECT_LE(result.Report().gradient_norm, 1e-7);
      EXPECT_LE(result.Report().orthogonality_error, 1e-9);
      EXPECT_NEAR(result.Report().electrons, 2, 1e-9);
      // Independent full-domain J/K sums, without the production JK/Fock
      // helper.
      double energy = NuclearRepulsion(mol.View()), maximum = 0, error_norm = 0,
             reference_norm = 0;
      for (std::size_t channel = 0; channel < result.Channels(); ++channel) {
        for (std::size_t p = 0; p < 4; ++p) {
          for (std::size_t q = 0; q < 4; ++q) {
            auto exact = result.Hcore().At({p, q});
            for (std::size_t r = 0; r < 4; ++r) {
              for (std::size_t s = 0; s < 4; ++s) {
                for (std::size_t spin = 0; spin < result.Channels(); ++spin) {
                  exact += eri[((p * 4 + q) * 4 + r) * 4 + s] *
                           result.Density(spin).At({r, s});
                }
                exact -= (result.Channels() == 1 ? .5 : 1) *
                         eri[((p * 4 + r) * 4 + s) * 4 + q] *
                         result.Density(channel).At({r, s});
              }
            }
            const auto error =
                std::abs(exact - result.Fock(channel).At({p, q}));
            maximum = std::max(maximum, error);
            error_norm = std::hypot(error_norm, error);
            reference_norm = std::hypot(reference_norm, std::abs(exact));
            EXPECT_LE(error, 1e-11);
            energy += .5 * std::real(result.Density(channel).At({q, p}) *
                                     (result.Hcore().At({p, q}) + exact));
          }
        }
      }
      EXPECT_NEAR(result.Report().energy, energy, 2e-11);
      msg::println(
          "SMH macro channels={} algorithm={} exact={} model={} energy={:.12f} "
          "fock_max_abs={:.9e} normalized_norm={:.9e}",
          result.Channels(), static_cast<int>(algorithm),
          result.Report().exact_fock_calls, result.Report().smh_model_builds,
          result.Report().energy, maximum,
          error_norm / std::max(1., reference_norm));
    };
    check(RHF(mol));
    check(UHF(mol));
    check(ComplexRHF(mol));
  }
  const auto default_guess =
      RHF(mol).WithBackend(GtoBackend::kLibcint).RunWithSMH();
  EXPECT_TRUE(default_guess.Report().converged);
  EXPECT_NEAR(default_guess.Report().energy, -1.103225896869, 2e-10);
  SCFOptions short_run;
  short_run.max_cycles = 2;
  auto loose_model = micro;
  loose_model.density_tolerance = 1e100;
  const auto unfinished =
      RHF(mol)
          .WithBackend(GtoBackend::kLibcint)
          .WithInitialGuess(InitialGuessKind::kCore)
          .WithOptions(short_run)
          .RunWithSMH(loose_model, NonrelativisticOneBody{}, 0);
  EXPECT_FALSE(unfinished.Report().converged);
  EXPECT_GT(unfinished.Report().smh_calls, 0U);
  EXPECT_EQ(unfinished.Report().exact_fock_calls, 2U);
  EXPECT_THROW(RHF(mol).WithSOSCF().RunWithSMH(), ArrayError);
}

TEST(HF, SMHGHFMicroPreservesCoherenceAndSpinCovarianceWithoutAllocation) {
  using C = std::complex<double>;
  using Matrix = std::array<C, 16>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.3)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(8)
                       .Build();
  BudgetAllocator tracked(mol.GetAllocator());
  const SMHSpatialModel model(mol.View(), tracked.GetAllocator());
  EXPECT_EQ(model.SpinFrame(),
            MakeAOFrame(mol.View(), AoRepresentation::kSpherical,
                        AOFrameLayout::kSpinStacked));
  const auto multiply = [](const Matrix& a, const Matrix& b) {
    Matrix result{};
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        for (std::size_t k = 0; k < 4; ++k) {
          result[4 * i + j] += a[4 * i + k] * b[4 * k + j];
        }
      }
    }
    return result;
  };
  const auto adjoint = [](const Matrix& a) {
    Matrix result{};
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        result[4 * i + j] = std::conj(a[4 * j + i]);
      }
    }
    return result;
  };
  const auto transform = [&](const Matrix& u, const Matrix& a) {
    return multiply(multiply(u, a), adjoint(u));
  };
  Matrix s{}, x{}, y{}, initial{}, a{};
  const double root = std::sqrt(3.);
  for (std::size_t spin = 0; spin < 2; ++spin) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        const auto index = 4 * (2 * spin + i) + 2 * spin + j;
        s[index] = i == j ? 2 : 1;
        x[index] = i == j ? (1 + 1 / root) / 2 : (1 / root - 1) / 2;
        y[index] = i == j ? (1 + root) / 2 : (root - 1) / 2;
      }
    }
  }
  for (std::size_t i = 0; i < 2; ++i) {
    const double angle = i == 0 ? .3 : -.4;
    const C sine = std::sin(angle) * (i == 0 ? C(.8, .6) : C(.6, -.8));
    initial[4 * i + i] = initial[4 * (i + 2) + i + 2] = std::cos(angle);
    initial[4 * (i + 2) + i] = sine;
    initial[4 * i + i + 2] = -std::conj(sine);
  }
  const std::array diagonal{-1.2, -.8, .7, 1.3};
  for (std::size_t i = 0; i < 4; ++i) {
    a[5 * i] = diagonal[i];
  }
  struct Entry {
    std::size_t row, col;
    C value;
  };
  for (auto [i, j, value] : std::array<Entry, 6>{{{0, 2, {.12, .08}},
                                                  {0, 3, {-.07, .04}},
                                                  {1, 2, {.05, -.06}},
                                                  {1, 3, {.09, .03}},
                                                  {0, 1, {.04, .02}},
                                                  {2, 3, {-.03, .01}}}}) {
    a[4 * i + j] = value;
    a[4 * j + i] = std::conj(value);
  }
  const std::array weights{1.1, .8, .05, .05};
  auto weighted = initial;
  for (std::size_t i = 0; i < 16; ++i) {
    weighted[i] *= weights[i % 4];
  }
  const Matrix original_d = multiply(weighted, adjoint(initial)),
               original_f = transform(initial, a);
  Matrix anchor_oao = original_d, anchor_d = transform(x, original_d),
         anchor_f = transform(y, original_f), c = multiply(x, initial), d{},
         f{};
  std::ranges::fill(d, C(9));
  std::ranges::fill(f, C(7));
  std::array<double, 4> eps{-1, -.5, 1, 2}, occ{1, 1, 0, 0};
  const SCFStateView<C> state{model.SpinFrame(), 1, d, f, c, eps, occ};
  const std::array filling{SCFOccupation{2, 0, 1}};
  SMHMicroOptions options;
  options.max_iterations = 3;
  options.max_sweeps = 100;
  options.block_reduction = 1e-14;
  options.density_tolerance = 1e-14;
  const NDArray<const C, 2> metric(s, {4, 4});
  SMHMicroWorkspace<C, true> work(model, metric, filling,
                                  tracked.GetAllocator(), options);
  EXPECT_THROW((SMHMicroWorkspace<C, true>(model, metric, filling,
                                           tracked.GetAllocator(), options,
                                           work.PreparationBytes() - 1)),
               ArrayError);
  for (bool off_spin : {false, true}) {
    auto wrong = s;
    if (off_spin) {
      wrong[2] = wrong[8] = .01;
    } else {
      wrong[10] += .01;
    }
    EXPECT_THROW(
        (SMHMicroWorkspace<C, true>(model, NDArray<const C, 2>(wrong, {4, 4}),
                                    filling, tracked.GetAllocator(), options)),
        ArrayError);
  }
  const std::array wrong_weight{SCFOccupation{2, 0, 2}};
  EXPECT_THROW((SMHMicroWorkspace<C, true>(model, metric, wrong_weight,
                                           tracked.GetAllocator(), options)),
               ArrayError);
  const std::array two_channels{filling[0], filling[0]};
  EXPECT_THROW((SMHMicroWorkspace<C, true>(model, metric, two_channels,
                                           tracked.GetAllocator(), options)),
               ArrayError);
  const auto allocations = tracked.Stats().allocations;
  const auto unchanged_c = c;
  auto wrong_frame = state;
  wrong_frame.frame.identity[0] ^= 1;
  EXPECT_THROW(work.RefineInto(wrong_frame, anchor_d, anchor_f, GHF::FockInto),
               ArrayError);
  for (auto value : d) {
    EXPECT_EQ(value, C(9));
  }
  EXPECT_EQ(c, unchanged_c);
  const auto potential = [](const Matrix& input) {
    constexpr double kEta = 6.4299 / 27.211386245981;
    Matrix result{};
    const auto kernel = [&](std::size_t p, std::size_t q, double power) {
      return std::pow(
          std::pow(p == q ? 0. : 2.3, power) + std::pow(kEta, -power),
          -1 / power);
    };
    for (std::size_t p = 0; p < 4; ++p) {
      for (std::size_t q = 0; q < 4; ++q) {
        for (std::size_t r = 0; r < 4; ++r) {
          for (std::size_t t = 0; t < 4; ++t) {
            if (p / 2 == q / 2 && r / 2 == t / 2 && p % 2 == q % 2 &&
                r % 2 == t % 2) {
              result[4 * p + q] +=
                  kernel(p % 2, r % 2, 1.92) * input[4 * r + t];
            }
            if (p == r && t == q) {
              result[4 * p + q] -=
                  kernel(p % 2, q % 2, 2.27) * input[4 * r + t];
            }
          }
        }
      }
    }
    return result;
  };
  std::size_t builds = 0;
  const auto combine = [&](auto proposed, auto zero, auto jk, auto output) {
    GHF::FockInto(proposed, zero, jk, output);
    if (builds++ == 0) {
      const auto exact = potential(anchor_oao);
      for (std::size_t i = 0; i < 16; ++i) {
        EXPECT_NEAR(std::abs(proposed.fock[i] - exact[i]), 0, 3e-13);
      }
    }
  };
  const auto report = work.RefineInto(state, anchor_d, anchor_f, combine);
  EXPECT_EQ(report.iterations, 3U);
  EXPECT_EQ(report.model_builds, 4U);
  EXPECT_EQ(builds, 4U);
  // Independent NumPy full-spin delta-ERI/eigh oracle, not production Jacobi.
  const std::array reference_real{
      .6048669329223003,     -.2792488589253801,  .08711282328372155,
      .02658533441726633,    -.2792488589253801,  .5436159927393817,
      -.0012090204178946933, -.14787177800204512, .08711282328372154,
      -.0012090204178946927, .056209672161536973, -.040450921709539296,
      .02658533441726634,    -.14787177800204512, -.040450921709539296,
      .11500718281169953};
  const std::array reference_imag{
      -3.335867023958478e-19, -.008596152067662293,    -.14970312898547125,
      .0727482218032251,      .00859615206766229,      -1.0539518945386469e-18,
      .1075157019477925,      -.19276846693376917,     .14970312898547122,
      -.10751570194779249,    -1.5513868461172613e-18, .014925290332193416,
      -.0727482218032251,     .19276846693376917,      -.014925290332193414,
      -2.3881694121360125e-18};
  double maximum = 0, norm = 0, reference_norm = 0;
  for (std::size_t i = 0; i < 16; ++i) {
    const C exact(reference_real[i], reference_imag[i]);
    const auto error = std::abs(d[i] - exact);
    maximum = std::max(maximum, error);
    norm = std::hypot(norm, error);
    reference_norm = std::hypot(reference_norm, std::abs(exact));
    EXPECT_LE(error, 2e-11);
  }
  EXPECT_NEAR(report.density_rms, .002347955884216308, 2e-12);
  const auto metric_error = multiply(multiply(adjoint(c), s), c);
  C charge{};
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_NEAR(std::abs(metric_error[i] - C(i / 4 == i % 4)), 0, 2e-12);
    charge += d[i] * s[4 * (i % 4) + i / 4];
  }
  EXPECT_NEAR(std::abs(charge - C(2)), 0, 2e-12);
  const auto base_d = d;
  Matrix rotation{};
  const C z = std::polar(std::sin(.37), .43);
  for (std::size_t i = 0; i < 2; ++i) {
    rotation[4 * i + i] = rotation[4 * (i + 2) + i + 2] = std::cos(.37);
    rotation[4 * (i + 2) + i] = z;
    rotation[4 * i + i + 2] = -std::conj(z);
  }
  c = multiply(x, multiply(rotation, initial));
  anchor_oao = transform(rotation, original_d);
  anchor_d = transform(x, anchor_oao);
  anchor_f = transform(y, transform(rotation, original_f));
  builds = 0;
  const auto rotated = work.RefineInto(state, anchor_d, anchor_f, combine);
  EXPECT_EQ(rotated.iterations, 3U);
  const auto expected = transform(rotation, base_d);
  double covariance = 0;
  for (std::size_t i = 0; i < 16; ++i) {
    covariance = std::max(covariance, std::abs(d[i] - expected[i]));
    EXPECT_LE(std::abs(d[i] - expected[i]), 2e-11);
    EXPECT_EQ(f[i], C(7));
  }
  EXPECT_EQ((std::array<double, 4>{-1, -.5, 1, 2}), eps);
  EXPECT_EQ((std::array<double, 4>{1, 1, 0, 0}), occ);
  EXPECT_EQ(tracked.Stats().allocations, allocations);
  msg::println(
      "SMH GHF micro max_abs={:.9e} normalized_norm={:.9e} "
      "spin_covariance={:.9e}",
      maximum, norm / std::max(1., reference_norm), covariance);
}

TEST(HF, SMHGHFMacroMatchesIndependentSpinBlockCoulombAndExchange) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(16)
                       .Build();
  std::array<double, 16> eri{};
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    const GtoPlan plan(GtoRequest(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                                  AoRepresentation::kSpherical),
                       mol.View(), GtoSymmetry::kS1, mol.GetAllocator());
    const NDArray<double, 4> output(eri, {2, 2, 2, 2});
    plan.Into(mol.View(), output.AsDynamic(), mol.GetAllocator(), context);
  }
  context.Close();
  runtime.Shutdown();
  SMHMicroOptions micro;
  micro.max_iterations = 3;
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    auto method = GHF(mol);
    method.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
    const auto ordinary = method.Run();
    const auto result = method.RunWithSMH(micro, NonrelativisticOneBody{}, 0);
    ASSERT_TRUE(ordinary.Report().converged);
    ASSERT_TRUE(result.Report().converged);
    EXPECT_EQ(result.Frame().layout, AOFrameLayout::kSpinStacked);
    EXPECT_EQ(result.Frame().dimension, 4U);
    EXPECT_GT(result.Report().smh_calls, 0U);
    EXPECT_GT(result.Report().smh_model_builds, result.Report().smh_calls);
    EXPECT_EQ(result.Report().smh_fallbacks, 0U);
    EXPECT_NEAR(result.Report().energy, ordinary.Report().energy, 2e-10);
    EXPECT_LE(result.Report().gradient_norm, 1e-7);
    EXPECT_LE(result.Report().orthogonality_error, 1e-9);
    EXPECT_NEAR(result.Report().electrons, 2, 1e-9);
    double energy = NuclearRepulsion(mol.View()), maximum = 0, norm = 0,
           reference_norm = 0;
    for (std::size_t p = 0; p < 4; ++p) {
      for (std::size_t q = 0; q < 4; ++q) {
        C exact = result.Hcore().At({p, q});
        for (std::size_t r = 0; r < 2; ++r) {
          for (std::size_t t = 0; t < 2; ++t) {
            if (p / 2 == q / 2) {
              exact += eri[((p % 2 * 2 + q % 2) * 2 + r) * 2 + t] *
                       (result.Density().At({r, t}) +
                        result.Density().At({r + 2, t + 2}));
            }
            exact -= eri[((p % 2 * 2 + r) * 2 + t) * 2 + q % 2] *
                     result.Density().At({p / 2 * 2 + r, q / 2 * 2 + t});
          }
        }
        const auto error = std::abs(exact - result.Fock().At({p, q}));
        maximum = std::max(maximum, error);
        norm = std::hypot(norm, error);
        reference_norm = std::hypot(reference_norm, std::abs(exact));
        EXPECT_LE(error, 1e-11);
        energy += .5 * std::real(result.Density().At({q, p}) *
                                 (result.Hcore().At({p, q}) + exact));
      }
    }
    EXPECT_NEAR(result.Report().energy, energy, 2e-11);
    msg::println(
        "SMH GHF macro algorithm={} exact={} model={} energy={:.12f} "
        "max_abs={:.9e} normalized_norm={:.9e}",
        static_cast<int>(algorithm), result.Report().exact_fock_calls,
        result.Report().smh_model_builds, result.Report().energy, maximum,
        norm / std::max(1., reference_norm));
  }
}

TEST(HF, SMHROHFSharedMicroMatchesIndependentOracleAndPhysicalGradient) {
  const auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nLi S\n1 1\nLi S\n.4 1\nLi S\n.1 1\nEND", "SMH ROHF",
      SystemAllocator());
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  constexpr std::array assignments{CenterBasis{3, 0}};
  constexpr std::array centers{
      NuclearCenter{{0, 0, 0}, 3, NuclearModel::kPoint, 0}};
  const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr,
                 SystemAllocator(), 8);
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpherical), 3U);
  BudgetAllocator tracked(SystemAllocator());
  const SMHSpatialModel model(mol.View(), tracked.GetAllocator());
  using Matrix = std::array<double, 9>;
  const auto multiply = [](const Matrix& a, const Matrix& b) {
    Matrix result{};
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        for (std::size_t k = 0; k < 3; ++k) {
          result[3 * i + j] += a[3 * i + k] * b[3 * k + j];
        }
      }
    }
    return result;
  };
  const auto transpose = [](const Matrix& a) {
    Matrix result{};
    for (std::size_t i = 0; i < 9; ++i) {
      result[i] = a[3 * (i % 3) + i / 3];
    }
    return result;
  };
  Matrix initial{1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (std::size_t i = 0; i < 2; ++i) {
    const double angle = i == 0 ? .21 : .17;
    Matrix rotation{1, 0, 0, 0, 1, 0, 0, 0, 1};
    rotation[3 * i + i] = rotation[8] = std::cos(angle);
    rotation[6 + i] = std::sin(angle);
    rotation[3 * i + 2] = -std::sin(angle);
    initial = multiply(initial, rotation);
  }
  const std::array<Matrix, 2> a{
      {{-1.3, .07, .04, .07, 1.1, -.08, .04, -.08, -.2},
       {-1.1, .02, .11, .02, .9, -.03, .11, -.03, .15}}};
  const std::array<double, 6> weights{1.1, .05, .75, .9, .03, .17};
  std::array<double, 18> anchor_d{}, anchor_f{}, anchor_oao{}, h0{}, c{}, d{},
      f{};
  const Matrix overlap{1, 0, 0, 0, 2, 0, 0, 0, 3};
  for (std::size_t h = 0; h < 2; ++h) {
    auto weighted = initial;
    for (std::size_t i = 0; i < 9; ++i) {
      weighted[i] *= weights[3 * h + i % 3];
    }
    const auto da = multiply(weighted, transpose(initial));
    const auto fa = multiply(multiply(initial, a[h]), transpose(initial));
    for (std::size_t i = 0; i < 9; ++i) {
      const auto p = i / 3, q = i % 3;
      const double scale = std::sqrt(static_cast<double>((p + 1) * (q + 1)));
      anchor_oao[9 * h + i] = da[i];
      anchor_d[9 * h + i] = da[i] / scale;
      anchor_f[9 * h + i] = fa[i] * scale;
      h0[9 * h + i] = fa[i];
      c[9 * h + i] = initial[i] / std::sqrt(static_cast<double>(p + 1));
    }
  }
  constexpr double kEta = 2.3746 / 27.211386245981;
  const auto potential = [](std::span<const double> density) {
    std::array<double, 18> result{};
    double total = 0;
    for (std::size_t h = 0; h < 2; ++h) {
      for (std::size_t i = 0; i < 3; ++i) {
        total += density[9 * h + 4 * i];
      }
    }
    for (std::size_t i = 0; i < 18; ++i) {
      result[i] = kEta * ((i % 9 / 3 == i % 3 ? total : 0) - density[i]);
    }
    return result;
  };
  const auto va = potential(anchor_oao);
  for (std::size_t i = 0; i < 18; ++i) {
    h0[i] -= va[i];
  }
  std::ranges::fill(d, 9.);
  std::ranges::fill(f, 7.);
  std::array<double, 6> eps{-1, -.4, .7, -1, -.4, .7}, occ{1, 0, 1, 1, 0, 0};
  const auto original_occ = occ;
  const auto original_c = c;
  const SCFStateView<double> state{model.SourceFrame(), 2, d, f, c, eps, occ};
  const std::array filling{SCFOccupation{2, 0, 1}, SCFOccupation{1, 0, 1}};
  const std::array swapped{filling[1], filling[0]};
  std::span<const SCFOccupation> active = filling;
  SMHMicroOptions options;
  options.max_iterations = 3;
  options.max_sweeps = 100;
  options.block_reduction = options.density_tolerance = 1e-14;
  const NDArray<const double, 2> s(overlap, {3, 3});
  SMHMicroWorkspace<double, false, true> work(model, s, filling,
                                              tracked.GetAllocator(), options);
  SMHMicroWorkspace<double, false, true> reverse(
      model, s, swapped, tracked.GetAllocator(), options);
  EXPECT_THROW((SMHMicroWorkspace<double, false, true>(
                   model, s, filling, tracked.GetAllocator(), options,
                   work.PreparationBytes() - 1)),
               ArrayError);
  const auto allocations = tracked.Stats().allocations;
  std::size_t operator_calls = 0;
  double gradient_error = 0;
  const auto orbital_operator = [&](auto proposed, auto metric, auto scratch,
                                    auto effective) {
    ROHF::EffectiveFockInto(
        SCFProblemView<double>{proposed.frame, metric, {}, 0}, proposed, active,
        scratch, effective);
    if (operator_calls++ != 0) {
      return;
    }
    const auto cc = proposed.Coefficients(0);
    const auto energy = [&](double angle, std::size_t i, std::size_t j) {
      Matrix rotated{};
      for (std::size_t p = 0; p < 3; ++p) {
        for (std::size_t q = 0; q < 3; ++q) {
          rotated[3 * p + q] = cc.At({p, q});
        }
        rotated[3 * p + i] =
            std::cos(angle) * cc.At({p, i}) + std::sin(angle) * cc.At({p, j});
        rotated[3 * p + j] =
            -std::sin(angle) * cc.At({p, i}) + std::cos(angle) * cc.At({p, j});
      }
      std::array<double, 18> density{};
      for (std::size_t h = 0; h < 2; ++h) {
        for (std::size_t p = 0; p < 3; ++p) {
          for (std::size_t q = 0; q < 3; ++q) {
            for (std::size_t k = 0; k < 3; ++k) {
              density[9 * h + 3 * p + q] += rotated[3 * p + k] *
                                            proposed.occupations[3 * h + k] *
                                            rotated[3 * q + k];
            }
          }
        }
      }
      const auto v = potential(density);
      double result = 0;
      for (std::size_t h = 0; h < 2; ++h) {
        for (std::size_t p = 0; p < 3; ++p) {
          for (std::size_t q = 0; q < 3; ++q) {
            result += density[9 * h + 3 * q + p] *
                      (h0[9 * h + 3 * p + q] + .5 * v[9 * h + 3 * p + q]);
          }
        }
      }
      return result;
    };
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = i + 1; j < 3; ++j) {
        double gradient = 0, effective_mo = 0;
        for (std::size_t p = 0; p < 3; ++p) {
          for (std::size_t q = 0; q < 3; ++q) {
            effective_mo +=
                cc.At({p, i}) * effective[3 * p + q] * cc.At({q, j});
            for (std::size_t h = 0; h < 2; ++h) {
              gradient += 2 *
                          (proposed.occupations[3 * h + i] -
                           proposed.occupations[3 * h + j]) *
                          cc.At({p, i}) * proposed.Fock(h).At({p, q}) *
                          cc.At({q, j});
            }
          }
        }
        const double delta =
            proposed.occupations[i] + proposed.occupations[3 + i] -
            proposed.occupations[j] - proposed.occupations[3 + j];
        EXPECT_NEAR(gradient, 2 * delta * effective_mo, 1e-12);
        const double finite_difference =
            (energy(1e-5, i, j) - energy(-1e-5, i, j)) / 2e-5;
        gradient_error =
            std::max(gradient_error, std::abs(gradient - finite_difference));
        EXPECT_NEAR(gradient, finite_difference, 1e-8);
      }
    }
  };
  c[9] += .1;
  EXPECT_THROW(work.RefineInto(state, anchor_d, anchor_f, ROHF::FockInto,
                               orbital_operator),
               ArrayError);
  c = original_c;
  occ[1] = .5;
  EXPECT_THROW(work.RefineInto(state, anchor_d, anchor_f, ROHF::FockInto,
                               orbital_operator),
               ArrayError);
  occ = original_occ;
  occ[3] = 0;
  occ[4] = 1;
  EXPECT_THROW(work.RefineInto(state, anchor_d, anchor_f, ROHF::FockInto,
                               orbital_operator),
               ArrayError);
  occ = original_occ;
  EXPECT_THROW(work.RefineInto(state, anchor_d, anchor_f, ROHF::FockInto,
                               [](auto&&...) {
                                 throw ArrayError(ArrayErrorCode::kBackend);
                               }),
               ArrayError);
  EXPECT_EQ(c, original_c);
  for (double value : d) {
    EXPECT_EQ(value, 9);
  }
  const auto report = work.RefineInto(state, anchor_d, anchor_f, ROHF::FockInto,
                                      orbital_operator);
  EXPECT_EQ(report.iterations, 3U);
  EXPECT_EQ(report.model_builds, 4U);
  EXPECT_EQ(operator_calls, 3U);
  EXPECT_NEAR(report.density_rms, .000474383120681722, 2e-12);
  const std::array reference{
      .9999807360301624,    .003084846826161191,    .0002775120750340687,
      .003084846826161191,  .006006289405900525,    -.04443955483239673,
      .0002775120750340687, -.04443955483239672,    .3293355617193457,
      .9864540105216733,    -.005902240261434185,   .06656531320733661,
      -.005902240261434185, 3.5314814205349404e-05, -.00039827956238887107,
      .06656531320733661,   -.00039827956238887107, .004491786616638698};
  double maximum = 0, norm = 0, reference_norm = 0;
  for (std::size_t i = 0; i < 18; ++i) {
    const double error = std::abs(d[i] - reference[i]);
    maximum = std::max(maximum, error);
    norm = std::hypot(norm, error);
    reference_norm = std::hypot(reference_norm, reference[i]);
    EXPECT_LE(error, 2e-11);
  }
  const auto forward = d;
  c = original_c;
  active = swapped;
  for (std::size_t i = 0; i < 9; ++i) {
    std::swap(anchor_d[i], anchor_d[9 + i]);
    std::swap(anchor_f[i], anchor_f[9 + i]);
    std::swap(h0[i], h0[9 + i]);
  }
  for (std::size_t i = 0; i < 3; ++i) {
    std::swap(occ[i], occ[3 + i]);
  }
  const auto reversed_occ = occ;
  operator_calls = 0;
  const auto reversed = reverse.RefineInto(state, anchor_d, anchor_f,
                                           ROHF::FockInto, orbital_operator);
  EXPECT_EQ(reversed.iterations, 3U);
  for (std::size_t h = 0; h < 2; ++h) {
    double charge = 0;
    for (std::size_t p = 0; p < 3; ++p) {
      charge += d[9 * h + 4 * p] * static_cast<double>(p + 1);
      for (std::size_t q = 0; q < 3; ++q) {
        EXPECT_NEAR(d[9 * h + 3 * p + q], forward[9 * (1 - h) + 3 * p + q],
                    2e-11);
        double metric = 0;
        for (std::size_t r = 0; r < 3; ++r) {
          metric += c[3 * r + p] * static_cast<double>(r + 1) * c[3 * r + q];
        }
        EXPECT_NEAR(metric, double(p == q), 2e-12);
        EXPECT_EQ(c[3 * p + q], c[9 + 3 * p + q]);
      }
    }
    EXPECT_NEAR(charge, double(active[h].count), 2e-12);
  }
  EXPECT_EQ(occ, reversed_occ);
  for (double value : f) {
    EXPECT_EQ(value, 7);
  }
  EXPECT_EQ(tracked.Stats().allocations, allocations);
  msg::println(
      "SMH ROHF micro max_abs={:.9e} normalized_norm={:.9e} gradient_fd={:.9e}",
      maximum, norm / std::max(1., reference_norm), gradient_error);
}

TEST(HF, SMHROHFMacroReturnsPhysicalSpinFocksWithSharedOrbitals) {
  const auto mol = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(16)
                       .Build();
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpherical), 5U);
  std::array<double, 625> eri{};
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    const GtoPlan plan(GtoRequest(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                                  AoRepresentation::kSpherical),
                       mol.View(), GtoSymmetry::kS1, mol.GetAllocator());
    const NDArray<double, 4> output(eri, {5, 5, 5, 5});
    plan.Into(mol.View(), output.AsDynamic(), mol.GetAllocator(), context);
  }
  context.Close();
  runtime.Shutdown();
  SMHMicroOptions micro;
  micro.max_iterations = 3;
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    ROHF method(mol);
    method.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
    const auto ordinary = method.Run();
    const auto result = method.RunWithSMH(micro, NonrelativisticOneBody{}, 0);
    ASSERT_TRUE(ordinary.Report().converged);
    ASSERT_TRUE(result.Report().converged);
    EXPECT_GT(result.Report().smh_calls, 0U);
    EXPECT_GT(result.Report().smh_model_builds, result.Report().smh_calls);
    EXPECT_EQ(result.Report().smh_fallbacks, 0U);
    EXPECT_NEAR(result.Report().energy, ordinary.Report().energy, 2e-10);
    EXPECT_LE(result.Report().gradient_norm, 1e-7);
    EXPECT_LE(result.Report().orthogonality_error, 1e-9);
    EXPECT_NEAR(result.Report().electrons, 3, 1e-9);
    double energy = 0, maximum = 0, norm = 0, reference_norm = 0;
    for (std::size_t h = 0; h < 2; ++h) {
      for (std::size_t p = 0; p < 5; ++p) {
        for (std::size_t q = 0; q < 5; ++q) {
          double exact = result.Hcore().At({p, q});
          for (std::size_t r = 0; r < 5; ++r) {
            for (std::size_t s = 0; s < 5; ++s) {
              exact +=
                  eri[((p * 5 + q) * 5 + r) * 5 + s] *
                  (result.Density(0).At({r, s}) + result.Density(1).At({r, s}));
              exact -= eri[((p * 5 + r) * 5 + s) * 5 + q] *
                       result.Density(h).At({r, s});
            }
          }
          const double error = std::abs(exact - result.Fock(h).At({p, q}));
          maximum = std::max(maximum, error);
          norm = std::hypot(norm, error);
          reference_norm = std::hypot(reference_norm, exact);
          EXPECT_LE(error, 1e-11);
          energy += .5 * result.Density(h).At({q, p}) *
                    (result.Hcore().At({p, q}) + exact);
          EXPECT_EQ(result.Coefficients(0).At({p, q}),
                    result.Coefficients(1).At({p, q}));
        }
      }
    }
    EXPECT_NEAR(result.Report().energy, energy, 2e-11);
    msg::println(
        "SMH ROHF macro algorithm={} exact={} model={} energy={:.12f} "
        "max_abs={:.9e} normalized_norm={:.9e}",
        static_cast<int>(algorithm), result.Report().exact_fock_calls,
        result.Report().smh_model_builds, result.Report().energy, maximum,
        norm / std::max(1., reference_norm));
  }
}

TEST(HF, SMHROHFPairedAnchorsMixPhysicalFocksBeforeProjectorOperator) {
  const auto mol =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g", 0).Build();
  const ROHF orbitals(mol);
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  const std::array<double, 9> s{1, 0, 0, 0, 1, 0, 0, 0, 1},
      h{-1.2, .14, -.05, .14, .5, .08, -.05, .08, 1.1};
  const SCFProblemView<double> problem{frame, {s, {3, 3}}, {h, {3, 3}}, 0};
  const auto filling = ROHF::Filling(3, 1);
  const auto affine = [&](std::span<const double> density) {
    std::array<double, 18> result{};
    double trace = 0;
    for (std::size_t spin = 0; spin < 2; ++spin) {
      for (std::size_t i = 0; i < 3; ++i) {
        trace += density[9 * spin + 4 * i];
      }
    }
    for (std::size_t spin = 0; spin < 2; ++spin) {
      for (std::size_t i = 0; i < 9; ++i) {
        result[9 * spin + i] = h[i] +
                               (spin == 0 ? .13 : .21) * density[9 * spin + i] +
                               .1 * density[9 * (1 - spin) + i] +
                               (i / 3 == i % 3 ? .05 * trace : 0);
      }
    }
    return result;
  };
  for (auto kind : {DIISKind::kCDIIS, DIISKind::kEDIIS, DIISKind::kADIIS}) {
    SCFOptions options;
    options.max_cycles = 6;
    options.energy_tolerance = options.gradient_tolerance =
        options.density_tolerance = 1e-16;
    options.diis = kind;
    options.mixing.history = 2;
    options.mixing.damping = .61;
    options.fock_damping = .23;
    options.level_shift = .4;
    BudgetAllocator tracked(SystemAllocator());
    SCFWorkspace<double, true, true> workspace(3, 2, tracked.GetAllocator(),
                                               options);
    const auto allocations = tracked.Stats().allocations;
    std::array<double, 18> d{}, f{}, c{};
    std::array<double, 6> eps{}, occ{};
    std::array<double, 36> scratch{};
    const SCFStateView<double> state{frame, 2, d, f, c, eps, occ};
    std::size_t fock_calls = 0, anchors = 0;
    const auto build = [&](auto current, auto effective) {
      ++fock_calls;
      const auto physical = affine(current.density);
      std::ranges::copy(physical, current.fock.begin());
      ROHF::EffectiveFockInto(problem, current, filling, scratch, effective);
    };
    const auto report = workspace.Run(
        problem, filling, state, build, false, orbitals,
        static_cast<SCFSOSCFWorkspace<double>*>(nullptr), nullptr, nullptr,
        false, nullptr,
        [&](std::size_t, auto current, std::span<const double> anchor_d,
            std::span<const double> anchor_f, SCFReport&) {
          ++anchors;
          const auto physical = affine(anchor_d);
          for (std::size_t i = 0; i < physical.size(); ++i) {
            EXPECT_NEAR(physical[i], anchor_f[i], 3e-13);
          }
          for (std::size_t i = 0; i < 9; ++i) {
            EXPECT_EQ(current.coefficients[i], current.coefficients[9 + i]);
          }
        });
    EXPECT_GT(anchors, 2U);
    EXPECT_EQ(report.exact_fock_calls, fock_calls);
    EXPECT_EQ(tracked.Stats().allocations, allocations);
    EXPECT_THROW(
        (SCFWorkspace<double, true, true>(3, 2, tracked.GetAllocator(), options,
                                          workspace.Bytes() - 1)),
        ArrayError);
  }
}

TEST(HF, SMHNativeSpinorCenterModelAndMicroAreUnitaryCovariant) {
  using C = std::complex<double>;
  constexpr std::size_t kN = 12, kM = 6;
  using Matrix = std::array<C, kN * kN>;
  const auto mol = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .Atom("H", 0, 0, 2.3)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(16)
                       .Build();
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpherical), kM);
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpinor), kN);
  BudgetAllocator tracked(mol.GetAllocator());
  const SMHSpatialModel spatial(mol.View(), tracked.GetAllocator());
  const SMHSpatialModel native(mol.View(), tracked.GetAllocator(), {}, {},
                               kMaxAllocation, AoRepresentation::kSpinor);
  EXPECT_EQ(native.SourceFrame(),
            MakeAOFrame(mol.View(), AoRepresentation::kSpinor));
  EXPECT_THROW(native.SpinFrame(), ArrayError);
  EXPECT_THROW((SMHSpatialModel(mol.View(), tracked.GetAllocator(), {}, {},
                                kMaxAllocation, AoRepresentation::kCartesian)),
               ArrayError);
  const auto multiply = [](const Matrix& a, const Matrix& b) {
    Matrix result{};
    for (std::size_t i = 0; i < kN; ++i) {
      for (std::size_t j = 0; j < kN; ++j) {
        for (std::size_t k = 0; k < kN; ++k) {
          result[kN * i + j] += a[kN * i + k] * b[kN * k + j];
        }
      }
    }
    return result;
  };
  const auto adjoint = [](const Matrix& a) {
    Matrix result{};
    for (std::size_t i = 0; i < kN; ++i) {
      for (std::size_t j = 0; j < kN; ++j) {
        result[kN * i + j] = std::conj(a[kN * j + i]);
      }
    }
    return result;
  };
  const auto transform = [&](const Matrix& map, const Matrix& a) {
    return multiply(multiply(map, a), adjoint(map));
  };
  Matrix u{};
  const auto molecule = mol.View();
  for (std::size_t shell = 0; shell < molecule.layout.shells.size(); ++shell) {
    const auto instance = molecule.layout.shells[shell];
    const auto radial =
        molecule.bases[instance.basis_slot].shells[instance.radial_shell];
    const auto angular = AngularSize(radial.l, AoRepresentation::kSpherical),
               count = 2 * angular;
    ASSERT_LE(count, 6U);
    std::array<C, 36> local{};
    const NDArray<C, 2> cg(std::span(local).first(count * count),
                           {count, count});
    SphericalToSpinorInto(radial.l, cg);
    for (std::size_t contraction = 0; contraction < radial.nctr;
         ++contraction) {
      for (std::size_t spin = 0; spin < 2; ++spin) {
        for (std::size_t i = 0; i < angular; ++i) {
          for (std::size_t j = 0; j < count; ++j) {
            u[kN * (spin * kM + molecule.layout.ao_loc[1][shell] +
                    contraction * angular + i) +
              molecule.layout.ao_loc[2][shell] + contraction * count + j] =
                cg.At({spin * angular + i, j});
          }
        }
      }
    }
  }
  const auto uh = adjoint(u), unit = multiply(uh, u);
  for (std::size_t i = 0; i < kN; ++i) {
    for (std::size_t j = 0; j < kN; ++j) {
      EXPECT_NEAR(std::abs(unit[kN * i + j] - C(i == j)), 0, 2e-14);
      // Independently known Li(5spherical/10spinor), H(1/2) center blocks.
      if ((i % kM < 5) != (j < 10)) {
        EXPECT_EQ(u[kN * i + j], C{});
      }
    }
  }
  Matrix s{}, x{}, y{}, initial{}, a{};
  for (std::size_t i = 0; i < kN; ++i) {
    s[kN * i + i] = x[kN * i + i] = y[kN * i + i] = initial[kN * i + i] = 1;
    a[kN * i + i] = i < 4 ? -1.5 + .1 * static_cast<double>(i)
                          : .3 + .13 * static_cast<double>(i - 4);
    for (std::size_t j = i + 1; j < kN; ++j) {
      a[kN * i + j] = C(.015 * std::sin(static_cast<double>(i + j + 1)),
                        .012 * std::cos(static_cast<double>(i + 2 * j)));
      a[kN * j + i] = std::conj(a[kN * i + j]);
    }
  }
  const double root = std::sqrt(3.);
  for (std::size_t spin = 0; spin < 2; ++spin) {
    const auto p = spin * kM + 3, q = spin * kM + 5;
    s[kN * p + p] = s[kN * q + q] = 2;
    s[kN * p + q] = s[kN * q + p] = 1;
    x[kN * p + p] = x[kN * q + q] = (1 + 1 / root) / 2;
    x[kN * p + q] = x[kN * q + p] = (1 / root - 1) / 2;
    y[kN * p + p] = y[kN * q + q] = (1 + root) / 2;
    y[kN * p + q] = y[kN * q + p] = (root - 1) / 2;
  }
  struct Rotation {
    std::size_t p, q;
    double angle;
    C phase;
  };
  for (const auto [p, q, angle, phase] :
       std::array<Rotation, 4>{{{0, 7, .21, {.8, .6}},
                                {2, 10, -.18, {.6, -.8}},
                                {1, 4, .14, {1, 0}},
                                {3, 11, .19, {0, 1}}}}) {
    const C sine = std::sin(angle) * phase;
    for (std::size_t i = 0; i < kN; ++i) {
      const C left = initial[kN * i + p], right = initial[kN * i + q];
      initial[kN * i + p] = std::cos(angle) * left + sine * right;
      initial[kN * i + q] = -std::conj(sine) * left + std::cos(angle) * right;
    }
  }
  auto weighted = initial;
  for (std::size_t i = 0; i < kN * kN; ++i) {
    const auto j = i % kN;
    const double weight = j < 4 ? std::array{1.05, .9, 1., .85}[j] : .025;
    weighted[i] *= weight;
  }
  const auto da_o = multiply(weighted, adjoint(initial)),
             fa_o = transform(initial, a);
  const auto dn_o = transform(uh, da_o), sn = transform(uh, s);
  double imaginary_metric = 0;
  for (auto value : sn) {
    imaginary_metric = std::max(imaginary_metric, std::abs(value.imag()));
  }
  EXPECT_GT(imaginary_metric, .1);
  Matrix j{}, k{};
  std::array<C, kN * kN + 4> scratch{};
  double kernel_error = 0;
  for (bool conjugate : {false, true}) {
    auto input = NDArray<const C, 2>(dn_o, {kN, kN});
    if (conjugate) {
      input = input.Conjugate();
    }
    native.ComputeOAOInto(
        native.SourceFrame(), input,
        {NDArray<C, 2>(j, {kN, kN}), NDArray<C, 2>(k, {kN, kN})},
        std::span<C>(scratch));
    for (std::size_t p = 0; p < kN; ++p) {
      for (std::size_t q = 0; q < kN; ++q) {
        const auto kernel = [&](std::size_t r, double power) {
          const double ep = (p < 10 ? 2.3746 : 6.4299) / 27.211386245981,
                       er = (r < 10 ? 2.3746 : 6.4299) / 27.211386245981;
          return std::pow(std::pow((p < 10) == (r < 10) ? 0. : 2.3, power) +
                              std::pow((ep + er) / 2, -power),
                          -1 / power);
        };
        C exact_j{};
        if (p == q) {
          for (std::size_t r = 0; r < kN; ++r) {
            exact_j += kernel(r, 1.92) * input.At({r, r});
          }
        }
        const C exact_k = kernel(q, 2.27) * input.At({p, q});
        kernel_error =
            std::max({kernel_error, std::abs(j[kN * p + q] - exact_j),
                      std::abs(k[kN * p + q] - exact_k)});
        EXPECT_NEAR(std::abs(j[kN * p + q] - exact_j), 0, 3e-13);
        EXPECT_NEAR(std::abs(k[kN * p + q] - exact_k), 0, 3e-13);
      }
    }
  }
  const auto ds = transform(x, da_o), fs = transform(y, fa_o),
             dn = transform(uh, ds), fn = transform(uh, fs);
  Matrix cs = multiply(x, initial), cn = multiply(uh, cs), out_s{}, out_n{},
         f_s{}, f_n{};
  std::ranges::fill(out_n, C(9));
  std::ranges::fill(f_s, C(7));
  std::ranges::fill(f_n, C(7));
  std::array<double, kN> eps_s{}, eps_n{}, occ_s{}, occ_n{};
  std::fill_n(occ_s.begin(), 4, 1.);
  occ_n = occ_s;
  const SCFStateView<C> state_s{
      spatial.SpinFrame(), 1, out_s, f_s, cs, eps_s, occ_s},
      state_n{native.SourceFrame(), 1, out_n, f_n, cn, eps_n, occ_n};
  const std::array filling{SCFOccupation{4, 0, 1}};
  SMHMicroOptions options;
  options.max_iterations = 3;
  options.density_tolerance = 1e-14;
  SMHMicroWorkspace<C, true> spin_work(spatial, {s, {kN, kN}}, filling,
                                       tracked.GetAllocator(), options);
  SMHMicroWorkspace<C> native_work(native, {sn, {kN, kN}}, filling,
                                   tracked.GetAllocator(), options);
  EXPECT_THROW((SMHMicroWorkspace<C>(native, {sn, {kN, kN}}, filling,
                                     tracked.GetAllocator(), options,
                                     native_work.PreparationBytes() - 1)),
               ArrayError);
  const auto allocations = tracked.Stats().allocations;
  std::array<double, kN * kN> real{};
  std::array<double, kN * kN + 4> real_scratch{};
  EXPECT_THROW(
      native.ComputeOAOInto(
          native.SourceFrame(), NDArray<const double, 2>(real, {kN, kN}),
          JKOutput<double>{}, std::span<double>(real_scratch), false, false),
      ArrayError);
  auto wrong = state_n;
  wrong.frame = spatial.SpinFrame();
  EXPECT_THROW(native_work.RefineInto(wrong, dn, fn, X2CHF::FockInto),
               ArrayError);
  for (auto value : out_n) {
    EXPECT_EQ(value, C(9));
  }
  const auto spin_report = spin_work.RefineInto(state_s, ds, fs, GHF::FockInto);
  const auto native_report =
      native_work.RefineInto(state_n, dn, fn, X2CHF::FockInto);
  EXPECT_EQ(native_report.iterations, spin_report.iterations);
  EXPECT_EQ(native_report.model_builds, spin_report.model_builds);
  EXPECT_NEAR(native_report.density_rms, spin_report.density_rms, 2e-12);
  const auto expected = transform(uh, out_s);
  double maximum = 0, norm = 0, reference_norm = 0;
  for (std::size_t i = 0; i < kN * kN; ++i) {
    const auto error = std::abs(out_n[i] - expected[i]);
    maximum = std::max(maximum, error);
    norm = std::hypot(norm, error);
    reference_norm = std::hypot(reference_norm, std::abs(expected[i]));
    EXPECT_LE(error, 2e-10);
    EXPECT_EQ(f_n[i], C(7));
    EXPECT_EQ(f_s[i], C(7));
  }
  const auto metric = multiply(multiply(adjoint(cn), sn), cn);
  C charge{};
  for (std::size_t p = 0; p < kN; ++p) {
    for (std::size_t q = 0; q < kN; ++q) {
      EXPECT_NEAR(std::abs(metric[kN * p + q] - C(p == q)), 0, 2e-12);
      charge += out_n[kN * p + q] * sn[kN * q + p];
    }
  }
  EXPECT_NEAR(std::abs(charge - C(4)), 0, 2e-12);
  EXPECT_EQ(occ_n, occ_s);
  EXPECT_EQ(eps_n, eps_s);
  EXPECT_EQ(tracked.Stats().allocations, allocations);
  msg::println(
      "SMH native2C kernel_max_abs={:.9e} micro_covariance={:.9e} "
      "normalized_norm={:.9e}",
      kernel_error, maximum, norm / std::max(1., reference_norm));
}

TEST(HF, SMHNativeX2CMacroUsesComplexERIAndDefaultAMF) {
  using C = std::complex<double>;
  const auto lih = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .Atom("H", .2, -.3, 3)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g", 0)
                      .MaxMemory(32)
                      .Build();
  SMHMicroOptions options;
  options.max_iterations = 3;
  const auto check = [&]<bool kr = false>(const Mole& mol, auto hamiltonian,
                                          JKAlgorithm algorithm) {
    constexpr bool default_amf = std::same_as<decltype(hamiltonian), X2CAMF<>>;
    const auto n = mol.NumAOs(AoRepresentation::kSpinor);
    auto eri =
        GtoAllocate<C>(mol.GetAllocator(),
                       ArrayMultiply(ArrayMultiply(n, n), ArrayMultiply(n, n)));
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      const GtoPlan plan(GtoRequest(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                                    AoRepresentation::kSpinor),
                         mol.View(), GtoSymmetry::kS1, mol.GetAllocator());
      const NDArray<C, 4> output(eri.Span(), {n, n, n, n});
      plan.Into(mol.View(), output.AsDynamic(), mol.GetAllocator(), context);
    }
    context.Close();
    runtime.Shutdown();
    auto method = [&] {
      if constexpr (kr) {
        return KRHF(mol);
      } else {
        return X2CHF(mol);
      }
    }();
    method.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
    const auto ordinary = method.Run(hamiltonian);
    const auto result = [&] {
      if constexpr (default_amf && !kr) {
        return method.RunWithSMH();  // Verify the native public default too.
      } else {
        return method.RunWithSMH(options, hamiltonian, 0);
      }
    }();
    ASSERT_TRUE(ordinary.Report().converged);
    ASSERT_TRUE(result.Report().converged);
    EXPECT_EQ(result.Frame().representation, AoRepresentation::kSpinor);
    EXPECT_EQ(result.Frame().layout, AOFrameLayout::kNative);
    if constexpr (!default_amf) {
      EXPECT_GT(result.Report().smh_calls, 0U);
    }
    EXPECT_EQ(result.Report().smh_fallbacks, 0U);
    EXPECT_NEAR(result.Report().energy, ordinary.Report().energy, 1e-9);
    EXPECT_LE(result.Report().gradient_norm, 1e-7);
    EXPECT_LE(result.Report().orthogonality_error, 1e-9);
    EXPECT_NEAR(result.Report().electrons, double(mol.View().electrons), 1e-9);
    if constexpr (kr) {
      std::array<std::size_t, 12> order{};
      ASSERT_EQ(n, order.size());
      SpinorKramersOrderInto(mol.View(), order);
      SCFKramersOrbitalChart chart(
          NDArray<const double, 2>(result.Occupations(), {1, n}), order,
          mol.GetAllocator());
      EXPECT_NO_THROW(chart.ValidateBase(result.Coefficients()));
      EXPECT_GT(result.Report().smh_rotations, 0U);
    }
    double eri_imaginary = 0, density_imaginary = 0;
    for (const auto value : eri.Span()) {
      eri_imaginary = std::max(eri_imaginary, std::abs(value.imag()));
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        density_imaginary = std::max(
            density_imaginary, std::abs(result.Density().At({p, q}).imag()));
      }
    }
    if constexpr (!default_amf) {
      EXPECT_GT(eri_imaginary, 1e-8);
      EXPECT_GT(density_imaginary, 1e-8);
    }
    double energy = NuclearRepulsion(mol.View()), maximum = 0, norm = 0,
           reference_norm = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        C exact = result.Hcore().At({p, q});
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            exact += eri.Span()[((p * n + q) * n + r) * n + s] *
                     result.Density().At({s, r});
            exact -= eri.Span()[((p * n + r) * n + s) * n + q] *
                     result.Density().At({r, s});
          }
        }
        const auto error = std::abs(exact - result.Fock().At({p, q}));
        maximum = std::max(maximum, error);
        norm = std::hypot(norm, error);
        reference_norm = std::hypot(reference_norm, std::abs(exact));
        EXPECT_LE(error, 1e-10);
        energy += .5 * std::real(result.Density().At({q, p}) *
                                 (result.Hcore().At({p, q}) + exact));
      }
    }
    EXPECT_NEAR(result.Report().energy, energy, 1e-10);
    msg::println(
        "SMH native2C macro nao={} algorithm={} default_amf={} kr={} exact={} "
        "model={} energy={:.12f} max_abs={:.9e} normalized_norm={:.9e} "
        "eri_imag={:.9e} density_imag={:.9e}",
        n, static_cast<int>(algorithm), default_amf, kr,
        result.Report().exact_fock_calls, result.Report().smh_model_builds,
        result.Report().energy, maximum, norm / std::max(1., reference_norm),
        eri_imaginary, density_imaginary);
  };
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    check(lih, X2C1e<X2COneBodyOptions{137.03599967994, false}>{}, algorithm);
    check.template operator()<true>(
        lih, X2C1e<X2COneBodyOptions{137.03599967994, false}>{}, algorithm);
  }
  check(h2, X2CAMF<>{}, JKAlgorithm::kInCore);
  struct WrongFrame : X2C1e<> {
    AOFrame MakeFrame(MoleView molecule) const {
      return MakeAOFrame(molecule, AoRepresentation::kSpherical,
                         AOFrameLayout::kSpinStacked);
    }
  };
  EXPECT_THROW(X2CHF(h2).RunWithSMH(options, WrongFrame{}), ArrayError);
  EXPECT_THROW(KRHF(h2).RunWithSMH(options, WrongFrame{}), ArrayError);
}

TEST(HF, SMHKramersMicroMatchesIndependentDenseOracleAndPreservesPairing) {
  using C = std::complex<double>;
  constexpr std::size_t kN = 8;
  using Matrix = std::array<C, kN * kN>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.2)
                       .Atom("H", .3, .1, 2.5)
                       .Atom("H", -.2, .4, 3.8)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(32)
                       .Build();
  BudgetAllocator tracked(SystemAllocator());
  const SMHSpatialModel model(mol.View(), tracked.GetAllocator(), {}, {},
                              kMaxAllocation, AoRepresentation::kSpinor);
  const auto multiply = [](const Matrix& a, const Matrix& b) {
    Matrix out{};
    for (std::size_t p = 0; p < kN; ++p) {
      for (std::size_t q = 0; q < kN; ++q) {
        for (std::size_t r = 0; r < kN; ++r) {
          out[kN * p + q] += a[kN * p + r] * b[kN * r + q];
        }
      }
    }
    return out;
  };
  const auto adjoint = [](const Matrix& a) {
    Matrix out{};
    for (std::size_t p = 0; p < kN; ++p) {
      for (std::size_t q = 0; q < kN; ++q) {
        out[kN * p + q] = std::conj(a[kN * q + p]);
      }
    }
    return out;
  };
  Matrix identity{}, b{}, f_mo{}, diagonal{}, inverse{};
  for (std::size_t p = 0; p < kN; ++p) {
    identity[kN * p + p] = 1.;
    b[kN * (p ^ 1U) + p] = 1.;  // H s spinors: [Theta u,u] in native order.
    const auto pair = p / 2;
    const auto spatial_index = static_cast<double>(pair);
    diagonal[kN * p + p] = 1.1 + .2 * spatial_index;
    inverse[kN * p + p] = 1. / (1.1 + .2 * spatial_index);
    f_mo[kN * p + p] = -1 + .7 * spatial_index;
  }
  const auto rotation = [&](std::size_t i, std::size_t a, C z) {
    auto u = identity;
    const double r = std::abs(z), cosine = std::cos(r);
    const C sine = z * (std::sin(r) / r);
    for (std::size_t member = 0; member < 2; ++member) {
      const auto p = i + member, q = a ^ member;
      const C s = member ? (a % 2 == 0 ? 1. : -1.) * std::conj(sine) : sine;
      u[kN * p + p] = u[kN * q + q] = cosine;
      u[kN * q + p] = s;
      u[kN * p + q] = -std::conj(s);
    }
    return u;
  };
  for (std::size_t p = 0; p < 4; ++p) {
    for (std::size_t q = p + 1; q < 4; ++q) {
      const C z{.025 * static_cast<double>(p + q + 1),
                .03 * static_cast<double>(q - p)},
          w{.02 * static_cast<double>(q + 1),
            .015 * static_cast<double>(p + 1)};
      f_mo[kN * (2 * p) + 2 * q] = z;
      f_mo[kN * (2 * p) + 2 * q + 1] = w;
      f_mo[kN * (2 * p + 1) + 2 * q] = -std::conj(w);
      f_mo[kN * (2 * p + 1) + 2 * q + 1] = std::conj(z);
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          f_mo[kN * (2 * q + j) + 2 * p + i] =
              std::conj(f_mo[kN * (2 * p + i) + 2 * q + j]);
        }
      }
    }
  }
  const auto r =
      multiply(rotation(0, 2, {.19, .13}), rotation(2, 5, {-.11, .17}));
  const auto br = multiply(b, r);
  const auto y = multiply(multiply(br, diagonal), adjoint(br));
  const auto x = multiply(multiply(br, inverse), adjoint(br));
  const auto s = multiply(y, y);
  const auto initial = multiply(multiply(b, rotation(0, 4, {.12, .08})),
                                rotation(2, 7, {.09, -.14}));
  auto weighted = initial;
  constexpr std::array weights{.95, .95, .85, .85, .1, .1, .1, .1};
  for (std::size_t i = 0; i < kN * kN; ++i) {
    weighted[i] *= weights[i % kN];
  }
  const auto da_o = multiply(weighted, adjoint(initial));
  const auto fa_o = multiply(multiply(b, f_mo), adjoint(b));
  const auto da = multiply(multiply(x, da_o), x);
  const auto fa = multiply(multiply(y, fa_o), y);
  Matrix c = multiply(x, initial), d{}, f{}, j{}, k{};
  std::ranges::fill(d, C(9));
  std::ranges::fill(f, C(7));
  const auto before_c = c, before_d = d;
  std::array<double, kN> eps{}, occ{1, 1, 1, 1, 0, 0, 0, 0};
  const SCFStateView<C> state{model.SourceFrame(), 1, d, f, c, eps, occ};
  const std::array filling{SCFOccupation{4, 0, 1}};
  std::array<std::size_t, kN> order{};
  SpinorKramersOrderInto(mol.View(), order);
  EXPECT_EQ(order, (std::array<std::size_t, kN>{1, 3, 5, 7, 0, 2, 4, 6}));
  SMHMicroOptions options;
  options.max_iterations = 3;
  options.density_tolerance = 1e-14;
  using Workspace = SMHMicroWorkspace<C, false, false, true>;
  Workspace work(model, {s, {kN, kN}}, filling, tracked.GetAllocator(), options,
                 kMaxAllocation, order);
  EXPECT_THROW((Workspace(model, {s, {kN, kN}}, filling, tracked.GetAllocator(),
                          options, work.PreparationBytes() - 1, order)),
               ArrayError);
  auto malformed = order;
  malformed[1] = malformed[0];
  EXPECT_THROW((Workspace(model, {s, {kN, kN}}, filling, tracked.GetAllocator(),
                          options, kMaxAllocation, malformed)),
               ArrayError);
  const std::array odd{SCFOccupation{3, 0, 1}};
  EXPECT_THROW((Workspace(model, {s, {kN, kN}}, odd, tracked.GetAllocator(),
                          options, kMaxAllocation, order)),
               ArrayError);
  auto time_odd = s;
  time_odd[0] += .1;
  EXPECT_THROW(
      (Workspace(model, {time_odd, {kN, kN}}, filling, tracked.GetAllocator(),
                 options, kMaxAllocation, order)),
      ArrayError);
  const auto allocations = tracked.Stats().allocations;
  time_odd = fa;
  time_odd[0] += .1;
  EXPECT_THROW(work.RefineInto(state, da, time_odd, X2CHF::FockInto),
               ArrayError);
  time_odd = da;
  time_odd[0] += .1;
  EXPECT_THROW(work.RefineInto(state, time_odd, fa, X2CHF::FockInto),
               ArrayError);
  order.fill(0);  // The prepared micro owns its order, not this input span.
  auto invalid_c = c;
  invalid_c[0] += .1;
  auto wrong = state;
  wrong.coefficients = invalid_c;
  EXPECT_THROW(work.RefineInto(wrong, da, fa, X2CHF::FockInto), ArrayError);
  std::size_t calls = 0;
  auto fail = [&](auto proposed, auto zero, auto jk, auto output) {
    if (++calls == 2) {
      throw ArrayError(ArrayErrorCode::kBackend);
    }
    X2CHF::FockInto(proposed, zero, jk, output);
  };
  EXPECT_THROW(work.RefineInto(state, da, fa, fail), ArrayError);
  const auto time_odd_model = [](auto proposed, auto zero, auto jk,
                                 auto output) {
    X2CHF::FockInto(proposed, zero, jk, output);
    proposed.Fock(0).At({0, 0}) += .1;
  };
  EXPECT_THROW(work.RefineInto(state, da, fa, time_odd_model), ArrayError);
  EXPECT_EQ(c, before_c);
  EXPECT_EQ(d, before_d);
  const auto report = work.RefineInto(state, da, fa, X2CHF::FockInto);
  EXPECT_EQ(report.iterations, 3U);
  EXPECT_EQ(report.model_builds, 4U);
  EXPECT_EQ(report.sweeps, 3U);
  EXPECT_EQ(report.rotations, 24U);
  EXPECT_NEAR(report.density_rms, .005606504607982629, 2e-12);
  const Matrix expected{
      C{0.80182702366985004, -4.0115480381963664e-18},
      C{-5.9292306307801024e-20, 4.87890977618477e-19},
      C{0.027448169900809987, 0.031903709123007398},
      C{0.0034447491504497611, 0.00095622471207408534},
      C{-0.037851299029574056, 0.021997998543493387},
      C{0.026570892481597757, -0.0083227802067565009},
      C{-0.026535413925522049, 0.021064202502350981},
      C{0.019756816778005878, -0.0021543970418355643},
      C{5.9292306307801024e-20, 4.87890977618477e-19},
      C{0.80182702366985004, 4.0115480381963664e-18},
      C{-0.0034447491504497611, 0.00095622471207408534},
      C{0.027448169900809987, -0.031903709123007398},
      C{-0.026570892481597757, -0.0083227802067565009},
      C{-0.037851299029574056, -0.021997998543493387},
      C{-0.019756816778005878, -0.0021543970418355643},
      C{-0.026535413925522049, -0.021064202502350981},
      C{0.027448169900810036, -0.031903709123007405},
      C{-0.003444749150449762, -0.00095622471207408761},
      C{0.57360137512565057, 4.9873299934333204e-18},
      C{2.1684043449710089e-19, -3.6862873864507151e-18},
      C{-0.070141868324730822, 0.023819156755607855},
      C{0.054342621807654271, -0.042561073594057482},
      C{-0.038785061241316032, 0.017252115315213291},
      C{0.02136646089316499, -0.010013517471085857},
      C{0.003444749150449762, -0.00095622471207408761},
      C{0.027448169900810036, 0.031903709123007405},
      C{-2.1684043449710089e-19, -3.6862873864507151e-18},
      C{0.57360137512565057, -4.9873299934333204e-18},
      C{-0.054342621807654271, -0.042561073594057482},
      C{-0.070141868324730822, -0.023819156755607855},
      C{-0.02136646089316499, -0.010013517471085857},
      C{-0.038785061241316032, -0.017252115315213291},
      C{-0.037851299029574056, -0.02199799854349339},
      C{-0.026570892481597753, 0.0083227802067565009},
      C{-0.070141868324730836, -0.023819156755607852},
      C{-0.054342621807654271, 0.042561073594057509},
      C{0.020725860866114675, -1.3010426069826053e-18},
      C{1.8431436932253575e-18, -2.8189256484623115e-18},
      C{0.010442756754184903, -0.0014546375579975854},
      C{0.0019884073389178766, -0.0010212373672549037},
      C{0.026570892481597753, 0.0083227802067565009},
      C{-0.037851299029574056, 0.02199799854349339},
      C{0.054342621807654271, 0.042561073594057509},
      C{-0.070141868324730836, 0.023819156755607852},
      C{-1.8431436932253575e-18, -2.8189256484623115e-18},
      C{0.020725860866114675, 1.3010426069826053e-18},
      C{-0.0019884073389178766, -0.0010212373672549037},
      C{0.010442756754184903, 0.0014546375579975854},
      C{-0.026535413925522049, -0.021064202502350981},
      C{-0.019756816778005878, 0.0021543970418355643},
      C{-0.038785061241316018, -0.017252115315213291},
      C{-0.021366460893164987, 0.010013517471085857},
      C{0.010442756754184905, 0.0014546375579975849},
      C{-0.0019884073389178753, 0.0010212373672549022},
      C{0.005875404292928944, -8.9065350411631998e-20},
      C{0, 0},
      C{0.019756816778005878, 0.0021543970418355643},
      C{-0.026535413925522049, 0.021064202502350981},
      C{0.021366460893164987, 0.010013517471085857},
      C{-0.038785061241316018, 0.017252115315213291},
      C{0.0019884073389178753, 0.0010212373672549022},
      C{0.010442756754184905, -0.0014546375579975849},
      C{0, 0},
      C{0.005875404292928944, 8.9065350411631998e-20},
  };
  double maximum = 0, norm = 0, reference_norm = 0, pairing = 0;
  for (std::size_t p = 0; p < kN; ++p) {
    for (std::size_t q = 0; q < kN; ++q) {
      const auto error = std::abs(d[kN * p + q] - expected[kN * p + q]);
      maximum = std::max(maximum, error);
      norm = std::hypot(norm, error);
      reference_norm =
          std::hypot(reference_norm, std::abs(expected[kN * p + q]));
      EXPECT_LE(error, 2e-10);
      EXPECT_EQ(f[kN * p + q], C(7));
    }
  }
  const auto metric = multiply(multiply(adjoint(c), s), c);
  C charge{};
  for (std::size_t p = 0; p < kN; ++p) {
    for (std::size_t q = 0; q < kN; ++q) {
      EXPECT_NEAR(std::abs(metric[kN * p + q] - C(p == q)), 0, 2e-12);
      charge += d[kN * p + q] * s[kN * q + p];
    }
    for (std::size_t q = 0; q < kN; q += 2) {
      const C theta = (p % 2 == 0 ? 1. : -1.) * std::conj(c[kN * (p ^ 1U) + q]);
      pairing = std::max(pairing, std::abs(c[kN * p + q + 1] - theta));
    }
  }
  EXPECT_NEAR(std::abs(charge - C(4)), 0, 2e-12);
  EXPECT_LE(pairing, 2e-12);
  std::array<C, kN * kN + 8> scratch{};
  model.ComputeOAOInto(model.SourceFrame(), NDArray<const C, 2>(da_o, {kN, kN}),
                       {NDArray<C, 2>(j, {kN, kN}), NDArray<C, 2>(k, {kN, kN})},
                       std::span<C>(scratch));
  for (const auto& kernel : {j, k}) {
    for (std::size_t p = 0; p < kN; ++p) {
      for (std::size_t q = 0; q < kN; ++q) {
        const C theta = ((p % 2) == (q % 2) ? 1. : -1.) *
                        std::conj(kernel[kN * (p ^ 1U) + (q ^ 1U)]);
        EXPECT_NEAR(std::abs(kernel[kN * p + q] - theta), 0, 2e-12);
      }
    }
  }
  EXPECT_EQ(tracked.Stats().allocations, allocations);
  msg::println(
      "SMH KR oracle max_abs={:.9e} normalized_norm={:.9e} pairing={:.9e}",
      maximum, norm / std::max(1., reference_norm), pairing);
}

TEST(HF, SMHRkbMicroFreezesSeaAndMatchesIndependentNormalizedMetricOracle) {
  using C = std::complex<double>;
  constexpr std::size_t kN = 8;
  constexpr double kScale = .5 / 137.03599967994;
  using Matrix = std::array<C, kN * kN>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(32)
                       .Build();
  BudgetAllocator tracked(SystemAllocator());
  const SMHSpatialModel model(mol.View(), tracked.GetAllocator(), {}, {},
                              kMaxAllocation, AoRepresentation::kSpinor,
                              AOFrameLayout::kRkb, kScale);
  const auto multiply = [](const Matrix& a, const Matrix& b) {
    Matrix out{};
    for (std::size_t i = 0; i < kN; ++i) {
      for (std::size_t j = 0; j < kN; ++j) {
        for (std::size_t p = 0; p < kN; ++p) {
          out[kN * i + j] += a[kN * i + p] * b[kN * p + j];
        }
      }
    }
    return out;
  };
  const auto adjoint = [](const Matrix& a) {
    Matrix out{};
    for (std::size_t i = 0; i < kN; ++i) {
      for (std::size_t j = 0; j < kN; ++j) {
        out[kN * i + j] = std::conj(a[kN * j + i]);
      }
    }
    return out;
  };
  Matrix identity{}, b{}, s{}, x{}, f_mo{};
  constexpr std::array<std::size_t, kN> columns{5, 4, 7, 6, 1, 0, 3, 2};
  constexpr std::array energies{-40002., -40002., -40000., -40000.,
                                -1.,     -1.,     .7,      .7};
  for (std::size_t i = 0; i < kN; ++i) {
    identity[kN * i + i] = 1.;
    b[kN * columns[i] + i] = 1.;
    f_mo[kN * i + i] = energies[i];
  }
  for (std::size_t component = 0; component < 2; ++component) {
    const auto offset = 4 * component;
    const double factor = component ? kScale * kScale : 1.;
    const double a = component ? 1.3 : 1.5, d = component ? 1.9 : 1.7;
    const C z = component ? C(-.09, .07) : C(.12, .08),
            w = component ? C(.05, .03) : C(.06, -.04);
    const std::array<C, 4> block{z, w, -std::conj(w), std::conj(z)};
    const double radius = std::sqrt((std::norm(z) + std::norm(w)) / (a * d));
    const double plus = 1 / std::sqrt(1 + radius),
                 minus = 1 / std::sqrt(1 - radius);
    const double diagonal = (plus + minus) / 2,
                 off = (plus - minus) / (2 * radius);
    // Analytic inverse square root of I+Q, Q^2=radius^2 I.
    for (std::size_t i = 0; i < 4; ++i) {
      s[kN * (offset + i) + offset + i] = factor * (i < 2 ? a : d);
      x[kN * (offset + i) + offset + i] =
          diagonal / std::sqrt(factor * (i < 2 ? a : d));
    }
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        s[kN * (offset + i) + offset + 2 + j] = factor * block[2 * i + j];
        s[kN * (offset + 2 + j) + offset + i] =
            factor * std::conj(block[2 * i + j]);
        x[kN * (offset + i) + offset + 2 + j] =
            off * block[2 * i + j] / std::sqrt(a * d) / std::sqrt(factor * a);
        x[kN * (offset + 2 + j) + offset + i] =
            off * std::conj(block[2 * i + j]) / std::sqrt(a * d) /
            std::sqrt(factor * d);
      }
    }
  }
  const auto y = multiply(adjoint(x), s);
  const auto rotation = [&](std::size_t i, std::size_t a, C z,
                            bool paired = true) {
    auto u = identity;
    const double r = std::abs(z), cosine = std::cos(r);
    const C sine = z * (std::sin(r) / r);
    for (std::size_t member = 0; member < (paired ? 2U : 1U); ++member) {
      const auto p = i + member, q = a ^ member;
      const C sn = member ? (a % 2 == 0 ? 1. : -1.) * std::conj(sine) : sine;
      u[kN * p + p] = u[kN * q + q] = cosine;
      u[kN * q + p] = sn;
      u[kN * p + q] = -std::conj(sn);
    }
    return u;
  };
  for (const auto& term :
       std::array{std::tuple{0U, 6U, C(4, 3), C(.7, -.4)},
                  std::tuple{4U, 6U, C(.25, .12), C(-.08, .07)}}) {
    const auto [i, a, z, w] = term;
    const std::array<C, 4> block{z, w, -std::conj(w), std::conj(z)};
    for (std::size_t p = 0; p < 2; ++p) {
      for (std::size_t q = 0; q < 2; ++q) {
        f_mo[kN * (i + p) + a + q] = block[2 * p + q];
        f_mo[kN * (a + q) + i + p] = std::conj(block[2 * p + q]);
      }
    }
  }
  const Matrix expected_odd{
      C{0.00042412582661703157, -6.7762635780344027e-21},
      C{-0.010497617950092429, -0.012687746910207789},
      C{-0.00117292845378694, -0.0017995162737429978},
      C{-0.0008167345459392187, 0.0027753517215094981},
      C{0.0082952156727481765, 0.0022588781689045355},
      C{0.012829285279581926, -0.005494523024450834},
      C{0.00036411052046992037, -0.00027334152558857198},
      C{0.00031427460455664901, 1.1003168139894223e-05},
      C{-0.010497617950092427, 0.012687746910207791},
      C{0.63938314355106152, -2.1684043449710089e-19},
      C{0.082863998434204278, 0.0094519473225045531},
      C{-0.062809645929588681, -0.093125909299795126},
      C{-0.27289090215836403, 0.19224190532984528},
      C{-0.1531710964866892, 0.51978472981302837},
      C{-0.00083514140511060453, 0.017657913210159321},
      C{-0.0081078300985583732, 0.0091292002150186319},
      C{-0.0011729284537869403, 0.001799516273742998},
      C{0.082863998434204278, -0.0094519473225045513},
      C{0.010878894157358588, 2.1684043449710089e-19},
      C{-0.0095167970134927733, -0.011140599825903263},
      C{-0.03252474066067227, 0.028948657093826227},
      C{-0.012167026442075875, 0.069628370127835876},
      C{0.00015280119657167136, 0.0023008098039550865},
      C{-0.0009158178581478647, 0.0013030009059782144},
      C{-0.0008167345459392187, -0.0027753517215094977},
      C{-0.062809645929588695, 0.093125909299795112},
      C{-0.0095167970134927699, 0.011140599825903263},
      C{0.019733843051660503, -3.5914196963582334e-19},
      C{-0.0011925889900054898, -0.058631291406171349},
      C{-0.06065972126134634, -0.073370236533591746},
      C{-0.0024898283668150548, -0.0018562587883356738},
      C{-0.00053319380858615967, -0.0020777070789262221},
      C{0.0082952156727481765, -0.0022588781689045355},
      C{-0.27289090215836409, -0.19224190532984528},
      C{-0.03252474066067227, -0.028948657093826224},
      C{-0.0011925889900054911, 0.058631291406171342},
      C{0.17427171136668615, 0},
      C{0.22165646209929485, -0.17579227971589451},
      C{0.0056656066205023684, -0.0072853573607608944},
      C{0.0062053057757821464, -0.0014586105151969159},
      C{0.012829285279581926, 0.005494523024450834},
      C{-0.1531710964866892, -0.51978472981302848},
      C{-0.012167026442075875, -0.069628370127835876},
      C{-0.060659721261346333, 0.073370236533591732},
      C{0.22165646209929485, 0.17579227971589451},
      C{0.45925131606521247, -3.0200282162629037e-34},
      C{0.014555018013238559, -0.0035512168272770223},
      C{0.0093638754069191917, 0.004404239771678144},
      C{0.00036411052046992037, 0.00027334152558857193},
      C{-0.00083514140511060388, -0.017657913210159321},
      C{0.00015280119657167145, -0.002300809803955087},
      C{-0.0024898283668150544, 0.0018562587883356738},
      C{0.0056656066205023675, 0.0072853573607608944},
      C{0.014555018013238559, 0.0035512168272770223},
      C{0.00048875132736290669, 0},
      C{0.00026271228979069954, 0.00021199055445090886},
      C{0.00031427460455664901, -1.1003168139894223e-05},
      C{-0.0081078300985583714, -0.0091292002150186319},
      C{-0.00091581785814786492, -0.0013030009059782147},
      C{-0.00053319380858615989, 0.0020777070789262221},
      C{0.0062053057757821464, 0.0014586105151969157},
      C{0.0093638754069191935, -0.004404239771678144},
      C{0.00026271228979069959, -0.0002119905544509088},
      C{0.00023316098801888388, 0},
  };
  const Matrix expected_kr{
      C{0.64303463705852903, -1.4094628242311558e-18},
      C{-1.6881027825599304e-16, 1.0018028073766061e-16},
      C{-0.063111119646126576, 0.093668334461039462},
      C{-0.041481692516424508, -0.018032617354751618},
      C{-0.15541723093786158, -0.52384805679416757},
      C{0.041017864165964639, 0.18149735292691244},
      C{-0.011377100982775345, -0.0074921379029490483},
      C{-0.0044700077575227318, 0.013195870035675367},
      C{-1.6902711869049014e-16, -1.0061396160665481e-16},
      C{0.6430346370585297, 6.5052130349130266e-19},
      C{0.041481692516424779, -0.018032617354751576},
      C{-0.063111119646126632, -0.093668334461039435},
      C{-0.041017864165964701, 0.18149735292691266},
      C{-0.15541723093786167, 0.5238480567941679},
      C{0.0044700077575228351, 0.013195870035675447},
      C{-0.011377100982775416, 0.0074921379029490856},
      C{-0.063111119646126576, -0.093668334461039449},
      C{0.041481692516424779, 0.01803261735475158},
      C{0.023020029642719861, -8.6736173798840355e-19},
      C{-3.2092384305570931e-17, -2.3310346708438345e-17},
      C{-0.068789112949433184, 0.08461047875048891},
      C{-0.0023038415593754449, 0.0056465829001580911},
      C{-5.6430996330812043e-05, 0.0033691875204904312},
      C{0.0014168725123566508, -0.00047972578932953871},
      C{-0.041481692516424508, 0.018032617354751611},
      C{-0.063111119646126645, 0.093668334461039435},
      C{-3.1658703436576729e-17, 2.2551405187698492e-17},
      C{0.023020029642719837, 1.0842021724855044e-19},
      C{0.0023038415593754527, 0.0056465829001578986},
      C{-0.068789112949433184, -0.084610478750488896},
      C{-0.0014168725123566784, -0.00047972578932953583},
      C{-5.6430996330816413e-05, -0.0033691875204904338},
      C{-0.15541723093786156, 0.52384805679416746},
      C{-0.041017864165964701, -0.18149735292691263},
      C{-0.068789112949433198, -0.08461047875048891},
      C{0.0023038415593754531, -0.0056465829001579003},
      C{0.51816035618825362, -4.5994367010876325e-19},
      C{-2.1142615806876375e-35, -3.0742331375265688e-18},
      C{0.012292657762137709, -0.0095609560372181979},
      C{-0.0068292543122987015, -0.0040975525873792207},
      C{0.041017864165964632, -0.18149735292691241},
      C{-0.15541723093786169, -0.52384805679416802},
      C{-0.002303841559375444, -0.0056465829001580885},
      C{-0.06878911294943317, 0.084610478750488896},
      C{2.1142615806876375e-35, -3.0742331375265688e-18},
      C{0.51816035618825385, 4.5994367010876373e-19},
      C{0.0068292543122987492, -0.0040975525873793361},
      C{0.012292657762137742, 0.0095609560372182153},
      C{-0.011377100982775343, 0.0074921379029490509},
      C{0.0044700077575228359, -0.013195870035675449},
      C{-5.6430996330812287e-05, -0.0033691875204904316},
      C{-0.0014168725123566781, 0.00047972578932953578},
      C{0.012292657762137709, 0.0095609560372181962},
      C{0.0068292543122987492, 0.0040975525873793361},
      C{0.00059045421599158109, -1.5672522864874332e-20},
      C{-7.453889935837843e-19, 4.0115480381963664e-18},
      C{-0.0044700077575227318, -0.013195870035675367},
      C{-0.011377100982775416, -0.0074921379029490864},
      C{0.0014168725123566513, 0.00047972578932953882},
      C{-5.6430996330816352e-05, 0.0033691875204904338},
      C{-0.0068292543122987007, 0.0040975525873792207},
      C{0.01229265776213774, -0.0095609560372182135},
      C{-7.3183646642771549e-19, -3.9844429838842288e-18},
      C{0.00059045421599158, -9.1082203519717453e-21},
  };
  const auto check = [&]<bool kr>() {
    constexpr std::size_t kCount = kr ? 2 : 1;
    auto initial = multiply(multiply(b, rotation(0, 6, {.012, .009})),
                            rotation(4, 6, {.09, .11}));
    if constexpr (!kr) {
      initial = multiply(initial, rotation(4, 7, {.07, -.05}, false));
    }
    auto weighted = initial;
    constexpr auto weights = kr ? std::array{0., 0., 0., 0., .8, .8, .2, .2}
                                : std::array{0., 0., 0., 0., .7, .1, .1, .1};
    for (std::size_t i = 0; i < kN * kN; ++i) {
      weighted[i] *= weights[i % kN];
    }
    const auto da_o = multiply(weighted, adjoint(initial));
    const auto fa_o = multiply(multiply(initial, f_mo), adjoint(initial));
    const auto da = multiply(multiply(x, da_o), adjoint(x));
    const auto fa = multiply(multiply(adjoint(y), fa_o), y);
    Matrix c = multiply(x, initial), d{}, f{};
    std::ranges::fill(d, C(9));
    const auto before_c = c, before_d = d;
    auto eps = energies;
    std::array<double, kN> occ{};
    std::fill_n(occ.begin() + 4, kCount, 1.);
    const SCFStateView<C> state{model.SourceFrame(), 1, d, f, c, eps, occ};
    const std::array filling{SCFOccupation{kCount, 4, 1}};
    std::array<std::size_t, kN> order{};
    if constexpr (kr) {
      SpinorKramersOrderInto(mol.View(), order, AOFrameLayout::kRkb);
    }
    const auto order_view = kr ? std::span<const std::size_t>(order)
                               : std::span<const std::size_t>{};
    SMHMicroOptions options;
    options.max_iterations = 3;
    options.density_tolerance = 1e-14;
    using Workspace = SMHMicroWorkspace<C, false, false, kr, true>;
    Workspace work(model, {s, {kN, kN}}, filling, tracked.GetAllocator(),
                   options, kMaxAllocation, order_view);
    EXPECT_THROW(
        (Workspace(model, {s, {kN, kN}}, filling, tracked.GetAllocator(),
                   options, work.PreparationBytes() - 1, order_view)),
        ArrayError);
    EXPECT_THROW((SMHMicroWorkspace<C>(model, {s, {kN, kN}}, filling,
                                       tracked.GetAllocator())),
                 ArrayError);
    const std::array sea_filling{SCFOccupation{kCount, 0, 1}};
    EXPECT_THROW(
        (Workspace(model, {s, {kN, kN}}, sea_filling, tracked.GetAllocator(),
                   options, kMaxAllocation, order_view)),
        ArrayError);
    auto bad_metric = s;
    bad_metric[4] = bad_metric[32] = .01;
    EXPECT_THROW((Workspace(model, {bad_metric, {kN, kN}}, filling,
                            tracked.GetAllocator(), options, kMaxAllocation,
                            order_view)),
                 ArrayError);
    const auto allocations = tracked.Stats().allocations;
    eps[3] = -2.;
    EXPECT_THROW(work.RefineInto(state, da, fa, X2CHF::FockInto), ArrayError);
    eps = energies;
    occ[0] = 1.;
    EXPECT_THROW(work.RefineInto(state, da, fa, X2CHF::FockInto), ArrayError);
    occ[0] = 0.;
    std::size_t calls = 0;
    const auto fail = [&](auto proposed, auto zero, auto jk, auto output) {
      if (++calls == 2) {
        throw ArrayError(ArrayErrorCode::kBackend);
      }
      X2CHF::FockInto(proposed, zero, jk, output);
    };
    EXPECT_THROW(work.RefineInto(state, da, fa, fail), ArrayError);
    EXPECT_EQ(c, before_c);
    EXPECT_EQ(d, before_d);
    const auto report = work.RefineInto(state, da, fa, X2CHF::FockInto);
    EXPECT_EQ(report.iterations, 3U);
    EXPECT_EQ(report.model_builds, 4U);
    EXPECT_EQ(report.sweeps, 3U);
    EXPECT_EQ(report.rotations, kr ? 6U : 9U);
    const auto& expected = kr ? expected_kr : expected_odd;
    double maximum = 0, norm = 0, reference_norm = 0, projector = 0;
    for (std::size_t i = 0; i < kN * kN; ++i) {
      const double error = std::abs(d[i] - expected[i]);
      maximum = std::max(maximum, error);
      norm = std::hypot(norm, error);
      reference_norm = std::hypot(reference_norm, std::abs(expected[i]));
      EXPECT_LE(error, 2e-10);
    }
    const auto metric = multiply(multiply(adjoint(c), s), c),
               co = multiply(y, c);
    C charge{};
    for (std::size_t i = 0; i < kN; ++i) {
      for (std::size_t j = 0; j < kN; ++j) {
        EXPECT_NEAR(std::abs(metric[kN * i + j] - C(i == j)), 0, 2e-12);
        charge += d[kN * i + j] * s[kN * j + i];
        C before{}, after{};
        for (std::size_t p = 4; p < kN; ++p) {
          before += initial[kN * i + p] * std::conj(initial[kN * j + p]);
          after += co[kN * i + p] * std::conj(co[kN * j + p]);
        }
        projector = std::max(projector, std::abs(before - after));
        if (j < 4) {
          EXPECT_EQ(c[kN * i + j], before_c[kN * i + j]);
        }
      }
    }
    EXPECT_LE(projector, 2e-12);
    EXPECT_NEAR(std::abs(charge - C(kCount)), 0, 2e-12);
    EXPECT_EQ(tracked.Stats().allocations, allocations);
    msg::println(
        "SMH RKB micro kr={} max_abs={:.9e} normalized_norm={:.9e} "
        "projector={:.9e} bytes={} prep_bytes={}",
        kr, maximum, norm / std::max(1., reference_norm), projector,
        work.Bytes(), work.PreparationBytes());
  };
  check.template operator()<false>();
  check.template operator()<true>();
}

TEST(HF, SMHDhfAndKrFourComponentMacroUseTrueCoulombFockAndPreserveStaging) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .Atom("H", .2, -.3, 3)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(128)
                       .Build();
  const auto m = mol.NumAOs(AoRepresentation::kSpinor), n = 2 * m;
  const double scale = .5 / 137.03599967994, square = scale * scale;
  std::array<Buffer<C>, 3> eri;
  Runtime runtime;
  ExecutionContext context(runtime);
  constexpr std::array operators{GtoOperator::kCoulomb,
                                 GtoOperator::kCoulombSSLL,
                                 GtoOperator::kCoulombSSSS};
  for (std::size_t kernel = 0; kernel < 3; ++kernel) {
    eri[kernel] =
        GtoAllocate<C>(mol.GetAllocator(),
                       ArrayMultiply(ArrayMultiply(m, m), ArrayMultiply(m, m)));
    GtoRequest request(GtoBackend::kLibcint, operators[kernel],
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan plan(request, mol.View(), GtoSymmetry::kS1,
                       mol.GetAllocator());
    const NDArray<C, 4> output(eri[kernel].Span(), {m, m, m, m});
    plan.Into(mol.View(), output.AsDynamic(), mol.GetAllocator(), context);
  }
  context.Close();
  runtime.Shutdown();
  const auto integral = [&](std::size_t p, std::size_t q, std::size_t r,
                            std::size_t s) {
    if ((p < m) != (q < m) || (r < m) != (s < m)) {
      return C{};
    }
    const auto read = [&](std::size_t kernel, std::size_t i, std::size_t j,
                          std::size_t k, std::size_t l) {
      return eri[kernel].Span()[((i * m + j) * m + k) * m + l];
    };
    if (p < m && r < m) {
      return read(0, p, q, r, s);
    }
    if (p >= m && r < m) {
      return square * read(1, p - m, q - m, r, s);
    }
    if (p < m && r >= m) {
      return square * read(1, r - m, s - m, p, q);
    }
    return square * square * read(2, p - m, q - m, r - m, s - m);
  };
  SMHMicroOptions options;
  options.max_iterations = 3;
  const auto check = [&]<bool kr>(JKAlgorithm algorithm) {
    auto method = [&] {
      if constexpr (kr) {
        return KRHF(mol);
      } else {
        return DHF<>(mol);
      }
    }();
    method.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
    if constexpr (!kr) {
      method.WithCoulombStaging(2);
    }
    const auto ordinary = [&] {
      if constexpr (kr) {
        return method.Run(DiracHamiltonian<>{});
      } else {
        return method.Run();
      }
    }();
    const auto result = [&] {
      if constexpr (kr) {
        return method.RunWithSMH(options, DiracHamiltonian<>{}, 0);
      } else {
        return method.RunWithSMH(options, 0);
      }
    }();
    ASSERT_TRUE(ordinary.Report().converged);
    ASSERT_TRUE(result.Report().converged);
    EXPECT_EQ(result.Frame().layout, AOFrameLayout::kRkb);
    EXPECT_EQ(result.Frame().dimension, n);
    EXPECT_GT(result.Report().smh_calls, 0U);
    EXPECT_GT(result.Report().smh_rotations, 0U);
    EXPECT_EQ(result.Report().smh_fallbacks, 0U);
    EXPECT_NEAR(result.Report().energy, ordinary.Report().energy, 1e-8);
    EXPECT_LE(result.Report().gradient_norm, 1e-7);
    EXPECT_LE(result.Report().orthogonality_error, 1e-9);
    EXPECT_NEAR(result.Report().electrons, 4., 1e-9);
    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_EQ(result.Occupations()[i], i >= m && i < m + 4 ? 1. : 0.);
    }
    EXPECT_EQ(
        RkbSCFOrbitals::ElectronicFirst(result.Energies(), 137.03599967994), m);
    if constexpr (!kr) {
      EXPECT_EQ(result.Report().dirac_preliminary_stages, 2U);
      EXPECT_GT(result.Report().dirac_preliminary_fock_calls, 0U);
    } else {
      auto order = GtoAllocate<std::size_t>(mol.GetAllocator(), n);
      SpinorKramersOrderInto(mol.View(), order.Span(), AOFrameLayout::kRkb);
      SCFKramersOrbitalChart chart({result.Occupations(), {1, n}}, order.Span(),
                                   mol.GetAllocator());
      EXPECT_NO_THROW(chart.ValidateBase(result.Coefficients()));
    }
    double maximum = 0, norm = 0, reference_norm = 0,
           energy = NuclearRepulsion(mol.View());
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        C exact = result.Hcore().At({p, q});
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            exact += integral(p, q, r, s) * result.Density().At({s, r});
            exact -= integral(p, r, s, q) * result.Density().At({r, s});
          }
        }
        const double error = std::abs(exact - result.Fock().At({p, q}));
        maximum = std::max(maximum, error);
        norm = std::hypot(norm, error);
        reference_norm = std::hypot(reference_norm, std::abs(exact));
        EXPECT_LE(error, 1e-10);
        energy += .5 * std::real(result.Density().At({q, p}) *
                                 (result.Hcore().At({p, q}) + exact));
      }
    }
    EXPECT_NEAR(result.Report().energy, energy, 1e-10);
    msg::println(
        "SMH 4C kr={} algorithm={} exact={} model={} stages={} energy={:.12f} "
        "max_abs={:.9e} normalized_norm={:.9e}",
        kr, static_cast<int>(algorithm), result.Report().exact_fock_calls,
        result.Report().smh_model_builds,
        result.Report().dirac_preliminary_stages, result.Report().energy,
        maximum, norm / std::max(1., reference_norm));
  };
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    check.template operator()<false>(algorithm);
    check.template operator()<true>(algorithm);
  }
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g", 0)
                      .MaxMemory(32)
                      .Build();
  DHF<DiracOptions{.with_ssss = false}> corrected(h2);
  corrected.WithBackend(GtoBackend::kLibcint);
  corrected.WithVisscherCorrection().WithCoulombStaging(2);
  const auto result = corrected.RunWithSMH(options, 0);
  ASSERT_TRUE(result.Report().converged);
  EXPECT_TRUE(result.Report().energy_corrected);
  EXPECT_EQ(result.Report().dirac_preliminary_stages, 1U);
  EXPECT_NEAR(result.Report().energy - result.Report().VariationalEnergy(),
              corrected.VisscherCorrection(result), 1e-14);
}

TEST(HF, AtomicGuessDiagnosticsCountUniqueSolvesAndPreserveNumericalOutput) {
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .GhostAtom("H", 0, 2, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g", 0)
                      .MaxMemory(32)
                      .Build();
  const auto atom = MakeAtomicReference(BuildAtomicProblem(h2, 0), request);
  const auto expected = atom.Report().exact_fock_calls;
  ASSERT_GT(expected, 0U);
  std::array<std::size_t, 3> visited{};
  const auto unique = WithAtomicReferences(
      h2, request, [&](std::size_t center, const auto& reference) {
        ++visited[center];
        EXPECT_EQ(reference.Report().exact_fock_calls, expected);
      });
  EXPECT_EQ(visited, (std::array<std::size_t, 3>{1, 0, 1}));
  EXPECT_EQ(unique.atomic_calculations, 1U);
  EXPECT_EQ(unique.exact_fock_calls, expected);
  const auto frame = RHF::MakeFrame(h2.View());
  for (auto kind : {InitialGuessKind::kAtom, InitialGuessKind::kHuckel,
                    InitialGuessKind::kModifiedHuckel, InitialGuessKind::kMinao,
                    InitialGuessKind::kSAP}) {
    InitialGuessReport report{99, 88};
    const auto density = MakeInitialGuess<double>(h2, frame, 1, request, kind,
                                                  1e-10, {}, &report);
    const auto plain = MakeInitialGuess<double>(h2, frame, 1, request, kind);
    EXPECT_TRUE(std::ranges::equal(density.Span(), plain.Span()));
    const bool atomic = kind == InitialGuessKind::kAtom ||
                        kind == InitialGuessKind::kHuckel ||
                        kind == InitialGuessKind::kModifiedHuckel;
    EXPECT_EQ(report.atomic_calculations, atomic ? 1U : 0U);
    EXPECT_EQ(report.exact_fock_calls, atomic ? expected : 0U);
  }
  InitialGuessReport preserved{99, 88};
  EXPECT_THROW(
      MakeInitialGuess<double>(h2, frame, 1, request, InitialGuessKind::kCore,
                               1e-10, {}, &preserved),
      ArrayError);
  EXPECT_EQ(preserved.atomic_calculations, 99U);
  EXPECT_EQ(preserved.exact_fock_calls, 88U);
  const auto mixed = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .Basis("sto-3g", 0)
                         .BasisForAtom(1, "6-31g")
                         .MaxMemory(32)
                         .Build();
  const auto split = [&](const Mole& molecule) {
    const auto first =
        MakeAtomicReference(BuildAtomicProblem(molecule, 0), request);
    const auto second =
        MakeAtomicReference(BuildAtomicProblem(molecule, 1), request);
    InitialGuessReport report;
    const auto density = MakeAtomicDensity(molecule, request, &report);
    const auto n = molecule.NumAOs(AoRepresentation::kSpherical);
    EXPECT_EQ(density.Size(), n * n);
    EXPECT_EQ(report.atomic_calculations, 2U);
    EXPECT_EQ(report.exact_fock_calls, first.Report().exact_fock_calls +
                                           second.Report().exact_fock_calls);
    return report;
  };
  const auto report = split(mixed);
  const auto finite = Mole::Create()
                          .Atom("H", 0, 0, 0)
                          .Atom("H", 0, 0, 1.4)
                          .Bohr()
                          .Basis("sto-3g", 0)
                          .Nucleus(1, NuclearModel::kGaussian, 12.)
                          .MaxMemory(32)
                          .Build();
  EXPECT_EQ(split(finite).atomic_calculations, 2U);
  const auto lih = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .Atom("H", 0, 0, 3)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(32)
                       .Build();
  const auto interacting = split(lih);
  EXPECT_GT(interacting.exact_fock_calls, expected);
  msg::println(
      "InitialGuess unique_H_atoms={} atomic_focks={} mixed_atoms={} "
      "mixed_focks={} LiH_atom_focks={}",
      unique.atomic_calculations, unique.exact_fock_calls,
      report.atomic_calculations, report.exact_fock_calls,
      interacting.exact_fock_calls);
}

TEST(HF, MolecularReportsKeepAtomicGuessCostsSeparateAcrossDriversAndRestart) {
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g", 0)
                      .MaxMemory(32)
                      .Build();
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  const auto atom = MakeAtomicReference(BuildAtomicProblem(h2, 0), request);
  const auto expected = atom.Report().exact_fock_calls;
  RHF method(h2);
  method.WithBackend(GtoBackend::kLibcint);
  const auto result = method.Run();
  ASSERT_TRUE(result.Report().converged);
  EXPECT_EQ(result.Report().initial_guess.atomic_calculations, 1U);
  EXPECT_EQ(result.Report().initial_guess.exact_fock_calls, expected);
  const auto previous_focks = result.Report().exact_fock_calls;
  ASSERT_GT(previous_focks, 0U);
  const std::array supplied{DensityView<double>{
      result.Frame(), result.Density(), DensitySymmetry::kHermitian}};
  method.WithInitialDensity(supplied);
  const auto resumed = method.Run();
  ASSERT_TRUE(resumed.Report().converged);
  EXPECT_EQ(resumed.Report().initial_guess.atomic_calculations, 0U);
  EXPECT_EQ(resumed.Report().initial_guess.exact_fock_calls, 0U);
  EXPECT_EQ(result.Report().initial_guess.exact_fock_calls, expected);
  EXPECT_EQ(result.Report().exact_fock_calls, previous_focks);
  const auto core = RHF(h2)
                        .WithBackend(GtoBackend::kLibcint)
                        .WithInitialGuess(InitialGuessKind::kCore)
                        .Run();
  ASSERT_TRUE(core.Report().converged);
  EXPECT_EQ(core.Report().initial_guess.atomic_calculations, 0U);
  EXPECT_EQ(core.Report().initial_guess.exact_fock_calls, 0U);
  const auto projected =
      RHF(h2).WithBackend(GtoBackend::kLibcint).WithInitialGuess(result).Run();
  ASSERT_TRUE(projected.Report().converged);
  EXPECT_EQ(projected.Report().initial_guess.exact_fock_calls, 0U);
  SMHMicroOptions options;
  options.max_iterations = 2;
  DHF<> four(h2);
  four.WithBackend(GtoBackend::kLibcint);
  four.WithCoulombStaging(2);
  const auto rkb = four.RunWithSMH(options, 0);
  ASSERT_TRUE(rkb.Report().converged);
  EXPECT_EQ(rkb.Report().initial_guess.atomic_calculations, 1U);
  EXPECT_EQ(rkb.Report().initial_guess.exact_fock_calls, expected);
  EXPECT_EQ(rkb.Report().dirac_preliminary_stages, 2U);
  EXPECT_GT(rkb.Report().dirac_preliminary_fock_calls, 0U);
  const auto two = KRHF(h2).WithBackend(GtoBackend::kLibcint).Run(X2C1e<>{});
  ASSERT_TRUE(two.Report().converged);
  EXPECT_EQ(two.Report().initial_guess.atomic_calculations, 1U);
  EXPECT_EQ(two.Report().initial_guess.exact_fock_calls, expected);
  msg::println(
      "InitialGuess reports atom_focks={} molecular_focks={} four_main={} "
      "four_preliminary={} four_guess={}",
      expected, previous_focks, rkb.Report().exact_fock_calls,
      rkb.Report().dirac_preliminary_fock_calls,
      rkb.Report().initial_guess.exact_fock_calls);
}

TEST(HF, HamiltonianPreparationReportsStayIndependentOfAtomicInitialGuess) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(32)
                       .Build();
  X2CAMF<> amf;
  auto atom = BuildAtomicProblem(mol, 0);
  auto basis = BasisData::Uncontract(atom.View().bases[0], mol.GetAllocator());
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  const auto input = atom.View();
  const Mole primitive(input.assignments, bases, input.centers, input.charge,
                       LengthUnit::kBohr, mol.GetAllocator(), input.max_memory);
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const auto reference =
      MakeAtomicDiracReference(primitive, AtomicDiracPopulations(1), request,
                               RkbHamiltonian<decltype(amf)::kOptions>{},
                               amf.atomic_options, amf.atomic_algorithm);
  ASSERT_TRUE(reference.Report().converged);
  std::array<C, 16> s{}, h{}, scratch{}, saved{};
  Runtime runtime;
  ExecutionContext context(runtime);
  const auto prepared =
      amf.Into(mol.View(), request, {s, {4, 4}}, {h, {4, 4}}, {scratch, {4, 4}},
               mol.GetAllocator(), context, mol.MaxMemoryBytes());
  EXPECT_EQ(prepared.atomic_calculations, 1U);
  EXPECT_EQ(prepared.exact_fock_calls, reference.Report().exact_fock_calls);
  saved = h;
  const auto repeated =
      amf.Into(mol.View(), request, {s, {4, 4}}, {h, {4, 4}}, {scratch, {4, 4}},
               mol.GetAllocator(), context, mol.MaxMemoryBytes());
  EXPECT_EQ(h, saved);
  EXPECT_EQ(repeated.exact_fock_calls, prepared.exact_fock_calls);
  context.Close();
  runtime.Shutdown();
  SMHMicroOptions options;
  options.max_iterations = 2;
  const auto result =
      X2CHF(mol).WithBackend(GtoBackend::kLibcint).RunWithSMH(options, amf, 0);
  ASSERT_TRUE(result.Report().converged);
  EXPECT_EQ(result.Report().hamiltonian_preparation.atomic_calculations, 1U);
  EXPECT_EQ(result.Report().hamiltonian_preparation.exact_fock_calls,
            prepared.exact_fock_calls);
  EXPECT_EQ(result.Report().initial_guess.atomic_calculations, 1U);
  EXPECT_GT(result.Report().initial_guess.exact_fock_calls, 0U);
  EXPECT_GT(result.Report().smh_model_builds, 0U);
  const auto kr = KRHF(mol).WithBackend(GtoBackend::kLibcint).Run(amf);
  ASSERT_TRUE(kr.Report().converged);
  EXPECT_EQ(kr.Report().hamiltonian_preparation.exact_fock_calls,
            prepared.exact_fock_calls);
  EXPECT_NEAR(kr.Report().energy, result.Report().energy, 1e-9);
  struct ReportedNR : NonrelativisticOneBody {
    AtomicPreparationReport Into(MoleView mol, GtoRequest request,
                                 NDArray<double, 2> s, NDArray<double, 2> h,
                                 NDArray<double, 2> scratch,
                                 Allocator allocator, ExecutionContext& context,
                                 std::size_t limit) const {
      NonrelativisticOneBody::Into(mol, request, s, h, scratch, allocator,
                                   context, limit);
      return {2,
              7};  // Marker checks report transport, not measured atomic work.
    }
  };
  struct LegacyNR : NonrelativisticOneBody {
    int Into(MoleView mol, GtoRequest request, NDArray<double, 2> s,
             NDArray<double, 2> h, NDArray<double, 2> scratch,
             Allocator allocator, ExecutionContext& context,
             std::size_t limit) const {
      NonrelativisticOneBody::Into(mol, request, s, h, scratch, allocator,
                                   context, limit);
      return 17;
    }
  };
  const auto spatial =
      RHF(mol).WithBackend(GtoBackend::kLibcint).Run(ReportedNR{});
  const auto stacked =
      GHF(mol).WithBackend(GtoBackend::kLibcint).Run(ReportedNR{});
  const auto legacy =
      RHF(mol).WithBackend(GtoBackend::kLibcint).Run(LegacyNR{});
  EXPECT_TRUE(spatial.Report().converged);
  EXPECT_TRUE(stacked.Report().converged);
  EXPECT_EQ(spatial.Report().hamiltonian_preparation.exact_fock_calls, 7U);
  EXPECT_EQ(stacked.Report().hamiltonian_preparation.exact_fock_calls, 7U);
  EXPECT_EQ(legacy.Report().hamiltonian_preparation.exact_fock_calls, 0U);
  AtomicPreparationReport overflow{2, 7};
  EXPECT_THROW(overflow.Add({1, std::numeric_limits<std::size_t>::max()}),
               ArrayError);
  EXPECT_EQ(overflow.atomic_calculations, 2U);
  EXPECT_EQ(overflow.exact_fock_calls, 7U);
  msg::println(
      "Hamiltonian atomic_focks={} initial_guess_focks={} main={} model={}",
      prepared.exact_fock_calls, result.Report().initial_guess.exact_fock_calls,
      result.Report().exact_fock_calls, result.Report().smh_model_builds);
}

template <class Model>
concept AtomicDiracModelForTest =
    requires(const Mole& atom, GtoRequest request, Model model) {
      MakeAtomicDiracReference(atom, request, model);
    };
static_assert(AtomicDiracModelForTest<RkbHamiltonian<>>);
static_assert(!AtomicDiracModelForTest<DiracOptions>);

static_assert(std::is_base_of_v<SFX2C1ePolicy, SFX2CSAP<>>);
static_assert(!std::is_convertible_v<X2CSAP<>*, SFX2C1ePolicy*>);

TEST(HF, SAPGaussianPotentialMatchesIndependentRadialIntegralsAndPreflights) {
  using C = std::complex<double>;
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "SAP radial", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  constexpr std::array assignments{CenterBasis{2, 0}};
  constexpr std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      SystemAllocator());
  const auto input = molecule.View();
  constexpr std::array terms{GaussianPotentialTerm{{0, 0, 0}, 1.2, 2},
                             GaussianPotentialTerm{{0, 0, 0}, -.3, .2}};
  double expected_v = 0, expected_w = 0;
  for (auto term : terms) {
    const double v = term.weight * 2 / std::sqrt(std::acos(-1.)) *
                     std::sqrt(term.zeta / (1 + term.zeta));
    expected_v += v;
    expected_w += v * (1 + .5 / (1 + term.zeta));
  }
  BudgetAllocator allocator(SystemAllocator());
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kNuclear,
                     AoRepresentation::kSpherical);
  std::array<double, 2> scalar{};
  NDArray<double, 2> v(std::span(scalar).first(1), {1, 1}),
      w(std::span(scalar).last(1), {1, 1});
  GaussianPotentialInto(input, request, terms, v, w, allocator.GetAllocator());
  EXPECT_NEAR(scalar[0], expected_v, 2e-13);
  EXPECT_NEAR(scalar[1], expected_w, 2e-13);
  EXPECT_EQ(allocator.Stats().live_bytes, 0U);
  FillInto(w, 19.);
  GaussianPotentialInto(input, request, terms, v, allocator.GetAllocator());
  EXPECT_NEAR(scalar[0], expected_v, 2e-13);
  EXPECT_EQ(scalar[1], 19.);
  std::array<C, 12> spinor{};
  const std::array<std::ptrdiff_t, 2> stride{3, 1};
  NDArray<C, 2> sv(std::span(spinor).first(6), {2, 2}, stride),
      sw(std::span(spinor).last(6), {2, 2}, stride);
  request.representation = AoRepresentation::kSpinor;
  GaussianPotentialInto(input, request, terms, sv, sw,
                        allocator.GetAllocator());
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_NEAR(std::abs(sv.At({i, j}) - (i == j ? expected_v : 0)), 0,
                  2e-13);
      EXPECT_NEAR(std::abs(sw.At({i, j}) - (i == j ? expected_w : 0)), 0,
                  2e-13);
    }
  }
  for (const auto which : {0, 1, 2, 3, 4}) {
    FillInto(sv, C{17});
    FillInto(sw, C{19});
    auto invalid = terms;
    auto unsupported = request;
    if (which == 0) {
      invalid[0].zeta = 0;
    }
    if (which == 1) {
      invalid[0].weight = std::numeric_limits<double>::quiet_NaN();
    }
    if (which == 2) {
      unsupported.backend = GtoBackend::kMd;
    }
    EXPECT_ANY_THROW(GaussianPotentialInto(
        input, unsupported, invalid, sv, which == 3 ? sv : sw,
        allocator.GetAllocator(), which == 4 ? 1 : 1000000));
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_EQ(sv.At({i, j}), C{17});
        EXPECT_EQ(sw.At({i, j}), C{19});
      }
    }
    EXPECT_EQ(allocator.Stats().live_bytes, 0U);
  }
  GaussianPotentialInto(input, request, {}, sv, sw, allocator.GetAllocator());
  EXPECT_EQ(sv.At({0, 0}), C{});
  EXPECT_EQ(sw.At({1, 1}), C{});
}

TEST(HF, SAPX2CScalarAndSpinorAgreeForAllSAndPreserveOutputOnBudgetFailure) {
  using C = std::complex<double>;
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.8 1\nEND",
                                       "SAP all s", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  constexpr std::array assignments{CenterBasis{2, 0}};
  constexpr std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      SystemAllocator());
  constexpr X2COneBodyOptions options{.uncontract = false};
  const SFX2CSAP<options> sf;
  const X2CSAP<options> so;
  EXPECT_NE(sf.Identity({}), (SFX2C1e<options>{}.Identity({})));
  EXPECT_NE(so.Identity({}), sf.Identity({}));
  std::array<double, 3> scalar{};
  NDArray<double, 2> s(std::span(scalar).first(1), {1, 1}),
      h(std::span(scalar).subspan(1, 1), {1, 1}),
      bare(std::span(scalar).last(1), {1, 1});
  std::array<C, 8> spinor{};
  NDArray<C, 2> ss(std::span(spinor).first(4), {2, 2}),
      hs(std::span(spinor).last(4), {2, 2});
  Runtime runtime;
  ExecutionContext context(runtime);
  BudgetAllocator allocator(SystemAllocator());
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpherical);
  sf.Into(molecule.View(), request, s, h, s, allocator.GetAllocator(), context,
          4000000);
  SFX2C1e<options>{}.Into(molecule.View(), request, s, bare, s,
                          allocator.GetAllocator(), context, 4000000);
  EXPECT_GT(std::abs(scalar[1] - scalar[2]), 1e-9);
  request.representation = AoRepresentation::kSpinor;
  so.Into(molecule.View(), request, ss, hs, ss, allocator.GetAllocator(),
          context, 4000000);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_NEAR(std::abs(ss.At({i, j}) - (i == j ? scalar[0] : 0)), 0, 1e-12);
      EXPECT_NEAR(std::abs(hs.At({i, j}) - (i == j ? scalar[1] : 0)), 0, 2e-10);
    }
  }
  FillInto(ss, C{17});
  FillInto(hs, C{19});
  EXPECT_ANY_THROW(so.Into(molecule.View(), request, ss, hs, ss,
                           allocator.GetAllocator(), context, 3000));
  for (auto x : ss.Storage()) {
    EXPECT_EQ(x, C{17});
  }
  for (auto x : hs.Storage()) {
    EXPECT_EQ(x, C{19});
  }
  EXPECT_EQ(allocator.Stats().live_bytes, 0U);
  context.Close();
  runtime.Shutdown();
}

TEST(HF, SAPGuessMatchesIndependentWaterDensityAndExistingSpinLifting) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, -1.43, 1.1)
                       .Atom("H", 0, 1.43, 1.1)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .Build();
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  // PySCF 2.14 direct SAP API, exact repo orbital/SAP basis version 1.
  const std::array<double, 49> expected{2.1075878031234807,
                                        -0.45164932158950105,
                                        -5.9568368742398189e-17,
                                        -1.0057209892103237e-16,
                                        0.077322455108954427,
                                        -0.03369481490306446,
                                        -0.033694814903064495,
                                        -0.45164932158950105,
                                        1.9837873624286648,
                                        4.5778659830646366e-16,
                                        6.0477124617338636e-16,
                                        -0.42568196107915152,
                                        0.021382070206241256,
                                        0.021382070206241451,
                                        -5.9568368742398189e-17,
                                        4.5778659830646366e-16,
                                        2,
                                        -3.012494364590594e-17,
                                        2.4534024306086878e-16,
                                        -8.9203727664755246e-16,
                                        -1.0126842865447473e-16,
                                        -1.0057209892103237e-16,
                                        6.0477124617338636e-16,
                                        -3.012494364590594e-17,
                                        1.0939669989262315,
                                        1.1753751767998691e-16,
                                        -0.47641309466774279,
                                        0.47641309466774184,
                                        0.077322455108954427,
                                        -0.42568196107915152,
                                        2.4534024306086878e-16,
                                        1.1753751767998691e-16,
                                        1.5328638165706567,
                                        0.34994340570221877,
                                        0.34994340570221916,
                                        -0.03369481490306446,
                                        0.021382070206241256,
                                        -8.9203727664755246e-16,
                                        -0.47641309466774279,
                                        0.34994340570221877,
                                        0.2951862330687578,
                                        -0.11976126899240884,
                                        -0.033694814903064495,
                                        0.021382070206241451,
                                        -1.0126842865447473e-16,
                                        0.47641309466774184,
                                        0.34994340570221916,
                                        -0.11976126899240884,
                                        0.29518623306875713};
  const auto spatial = MakeSAPDensity(mol, request);
  ASSERT_EQ(spatial.Size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(spatial.Span()[i], expected[i], 3e-11);
  }
  const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
  const auto unrestricted =
      MakeInitialGuess<double>(mol, frame, 2, request, InitialGuessKind::kSAP);
  const auto stacked = MakeInitialGuess<C>(mol, GHF::MakeFrame(mol.View()), 1,
                                           request, InitialGuessKind::kSAP);
  const auto n = frame.dimension;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t spin = 0; spin < 2; ++spin) {
        EXPECT_NEAR(unrestricted.Span()[spin * n * n + i * n + j],
                    .5 * expected[i * n + j], 3e-11);
        EXPECT_NEAR(
            std::abs(stacked.Span()[(spin * n + i) * (2 * n) + spin * n + j] -
                     .5 * expected[i * n + j]),
            0, 3e-11);
        EXPECT_EQ(stacked.Span()[(spin * n + i) * (2 * n) + (1 - spin) * n + j],
                  C{});
      }
    }
  }
  EXPECT_THROW(MakeSAPDensity(mol, request, -1), ArrayError);
  EXPECT_THROW(MakeSAPDensity(mol, request, 1e-10, 1), ArrayError);
  auto unsupported = request;
  unsupported.backend = GtoBackend::kMd;
  EXPECT_THROW(MakeSAPDensity(mol, unsupported), ArrayError);
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g", 1)
                      .Build();
  const auto check = [&](auto method) {
    const auto result = method.WithBackend(GtoBackend::kLibcint)
                            .WithInitialGuess(InitialGuessKind::kSAP)
                            .Run();
    EXPECT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().electrons, 2, 1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    return result.Report().energy;
  };
  const auto energy = check(RHF(h2));
  EXPECT_NEAR(check(UHF(h2)), energy, 1e-10);
  EXPECT_NEAR(check(ROHF(h2)), energy, 1e-10);
  EXPECT_NEAR(check(GHF(h2)), energy, 1e-10);
  EXPECT_NEAR(check(DHF(h2)), -1.1167276301590605, 1e-8);
}

TEST(HF, SAPFitAndGuessRetainOwnershipBudgetOddElectronsAndMetricRank) {
  BudgetAllocator allocator(SystemAllocator());
  {
    const auto terms = [&] {
      const auto mol = Mole::Create()
                           .Atom("He", .1, -.2, .3)
                           .Bohr()
                           .Basis("sto-3g", 1)
                           .Build();
      return LoadSAPScreeningTerms(mol.View(), allocator.GetAllocator(),
                                   4000000);
    }();
    ASSERT_EQ(terms.Size(), 7U);
    EXPECT_EQ(terms.Span()[0].center, (std::array{.1, -.2, .3}));
    EXPECT_NEAR(terms.Span()[0].weight, 1.542051848253664, 1e-15);
    EXPECT_NEAR(terms.Span()[0].zeta, 1.234766956912478, 1e-15);
    EXPECT_EQ(allocator.Stats().live_bytes, terms.Bytes());
  }
  EXPECT_EQ(allocator.Stats().live_bytes, 0U);
  auto parsed =
      BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n1 1 1\nBe S\n1 1 1\nEND",
                             "SAP rank", allocator.GetAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole duplicate(assignments, bases, centers, 0, LengthUnit::kBohr,
                       allocator.GetAllocator());
  const auto live = allocator.Stats().live_bytes;
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  EXPECT_ANY_THROW(MakeSAPDensity(duplicate, request, 1e-10, 3000));
  EXPECT_EQ(allocator.Stats().live_bytes, live);
  {
    const auto density = MakeSAPDensity(duplicate, request);
    for (auto value : density.Span()) {
      EXPECT_NEAR(value, .5, 1e-12);
    }
  }
  EXPECT_EQ(allocator.Stats().live_bytes, live);
  const std::array be_assignments{CenterBasis{4, 0}};
  const std::array be_centers{
      NuclearCenter{{0, 0, 0}, 4, NuclearModel::kPoint, 0}};
  const Mole insufficient(be_assignments, bases, be_centers, 0,
                          LengthUnit::kBohr, allocator.GetAllocator());
  EXPECT_THROW(MakeSAPDensity(insufficient, request), ArrayError);
  const auto odd = Mole::Create().Atom("H", 0, 0, 0).Basis("sto-3g", 1).Build();
  const auto one = MakeSAPDensity(odd, request);
  EXPECT_NEAR(one.Span()[0], 1, 1e-12);
  const auto ghost =
      Mole::Create().GhostAtom("H", 0, 0, 0).Basis("sto-3g", 1).Build();
  EXPECT_EQ(MakeSAPDensity(ghost, request).Span()[0], 0);
}

static_assert(SNSOParameter<SNSOScheme::kBoettger>(7, 1) == 280);
static_assert(SNSOParameter<SNSOScheme::kDC>(8, 118) == 408);
static_assert(SNSOParameter<SNSOScheme::kDCB>(8, 118) == 416);
static_assert(SNSOParameter<SNSOScheme::kRowDependent>(1, 18) == 2.95);
static_assert(SNSOParameter<SNSOScheme::kRowDependent>(1, 19) == 3.09);
static_assert(SNSOParameter<SNSOScheme::kRowDependent>(3, 87) == 30.61);

TEST(HF, SNSOMultipletsPreserveScalarAndUseBoundedExplicitScratch) {
  using C = std::complex<double>;
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nNe S\n.9 1\nNe P\n1.2 .8 .2\n.3 -.1 .7\n"
      "Ne D\n.7 1\nKr S\n.9 1\nKr P\n1.2 .8 .2\n.3 -.1 .7\n"
      "Kr D\n.7 1\nEND",
      "SNSO multiplets", SystemAllocator());
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  constexpr std::array assignments{CenterBasis{10, 0}, CenterBasis{36, 0}};
  constexpr std::array centers{
      NuclearCenter{{0, 0, 0}, 10, NuclearModel::kPoint, 0},
      NuclearCenter{{0, 0, 2}, 36, NuclearModel::kGaussian, 2e8}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      SystemAllocator());
  const auto frame = MakeAOFrame(molecule.View(), AoRepresentation::kSpinor);
  ASSERT_EQ(frame.dimension, 48U);
  constexpr std::size_t kN = 48, kSquare = kN * kN;
  BudgetAllocator budget(SystemAllocator());
  auto values = GtoAllocate<C>(budget.GetAllocator(), 3 * kSquare);
  const auto original = values.Span().first(kSquare);
  const auto expected = values.Span().subspan(kSquare, kSquare);
  const NDArray<C, 2> actual(values.Span().last(kSquare), {kN, kN});
  std::fill(original.begin(), original.end(), C{});
  // All s couplings must survive, including complex spin blocks.
  for (std::size_t i = 0; i < kN; ++i) {
    for (std::size_t j = 0; j < kN; ++j) {
      if (i < 2 || j < 2 || (i >= 24 && i < 26) || (j >= 24 && j < 26)) {
        original[i * kN + j] =
            C{.01 * static_cast<double>(i + j),
              .02 * (static_cast<int>(i) - static_cast<int>(j))};
      }
    }
  }
  // Independent j multiplets: L.sigma = -(l+1) for j=l-1/2, +l otherwise.
  // Explicit fixture offsets avoid sharing the production angular/index map.
  struct Multiplet {
    std::size_t first;
    int l, z;
  };
  constexpr std::array groups{Multiplet{2, 1, 10},  Multiplet{8, 1, 10},
                              Multiplet{14, 2, 10}, Multiplet{26, 1, 36},
                              Multiplet{32, 1, 36}, Multiplet{38, 2, 36}};
  const auto check = [&]<SNSOScheme scheme>(std::array<double, 4> parameters) {
    std::copy(original.begin(), original.end(), expected.begin());
    for (std::size_t a = 0; a < groups.size(); ++a) {
      for (std::size_t b = 0; b < groups.size(); ++b) {
        const auto ga = groups[a], gb = groups[b];
        if (ga.l != gb.l) {
          continue;
        }
        const auto qa = parameters[(ga.z == 10 ? 0 : 2) + ga.l - 1];
        const auto qb = parameters[(gb.z == 10 ? 0 : 2) + gb.l - 1];
        const auto factor = 1 - std::sqrt(qa * qb / (ga.z * gb.z));
        const C scalar{.2 * static_cast<double>(a + b + 1),
                       .01 * (static_cast<int>(a) - static_cast<int>(b))};
        const C vector{.03 * static_cast<double>(a + b + 1),
                       .02 * (static_cast<int>(a) - static_cast<int>(b))};
        for (int k = 0; k < 4 * ga.l + 2; ++k) {
          const double ls = k < 2 * ga.l ? -(ga.l + 1) : ga.l;
          const auto index = (ga.first + k) * kN + gb.first + k;
          original[index] = scalar + vector * ls;
          expected[index] = scalar + factor * vector * ls;
        }
      }
    }
    const auto required = SNSOWorkspace(molecule.View());
    EXPECT_EQ(required, 400U);
    auto scratch = GtoAllocate<C>(budget.GetAllocator(), required);
    const auto allocated = budget.Stats().allocations;
    for (int repeat = 0; repeat < 2; ++repeat) {
      std::copy(original.begin(), original.end(), actual.Storage().begin());
      SNSOInto<scheme>(molecule.View(), frame, actual, scratch.Span());
      for (std::size_t i = 0; i < kSquare; ++i) {
        EXPECT_NEAR(std::abs(actual.Storage()[i] - expected[i]), 0, 2e-11);
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocated);
    std::copy(actual.Storage().begin(), actual.Storage().end(),
              expected.begin());
    EXPECT_THROW(SNSOInto<scheme>(molecule.View(), frame, actual,
                                  scratch.Span().first(required - 1)),
                 ArrayError);
    EXPECT_TRUE(std::ranges::equal(actual.Storage(), expected));
    EXPECT_THROW(SNSOInto<scheme>(molecule.View(), frame, actual,
                                  actual.Storage().first(required)),
                 ArrayError);
    auto wrong_frame = frame;
    wrong_frame.identity[0] ^= 1;
    EXPECT_THROW(
        SNSOInto<scheme>(molecule.View(), wrong_frame, actual, scratch.Span()),
        ArrayError);
    const NDArray<C, 2> transposed(actual.Storage(), {kN, kN}, {1, kN});
    EXPECT_THROW(
        SNSOInto<scheme>(molecule.View(), frame, transposed, scratch.Span()),
        ArrayError);
    EXPECT_TRUE(std::ranges::equal(actual.Storage(), expected));
  };
  check.template operator()<SNSOScheme::kBoettger>({2, 10, 2, 10});
  check.template operator()<SNSOScheme::kDC>({2.32, 10.64, 2.32, 10.64});
  check.template operator()<SNSOScheme::kDCB>({2.97, 11.93, 2.97, 11.93});
  check.template operator()<SNSOScheme::kRowDependent>(
      {2.80, 11.93, 3.09, 11.49});
  auto ghost_centers = centers;
  ghost_centers[0].charge = 0;
  const Mole ghost(assignments, bases, ghost_centers, 0, LengthUnit::kBohr,
                   SystemAllocator());
  EXPECT_THROW(SNSOWorkspace(ghost.View()), ArrayError);
  EXPECT_NE((X2CSNSO<SNSOScheme::kDC>{}.Identity({})),
            (X2CSNSO<SNSOScheme::kDCB>{}.Identity({})));
  EXPECT_NE((X2CSNSO<>{}.Identity({})), (X2C1e<>{}.Identity({})));
  auto scratch =
      GtoAllocate<C>(budget.GetAllocator(), SNSOWorkspace(molecule.View()));
  actual.At({0, 0}) = std::numeric_limits<double>::infinity();
  EXPECT_THROW(
      SNSOInto<SNSOScheme::kDC>(molecule.View(), frame, actual, scratch.Span()),
      ArrayError);
  EXPECT_TRUE(std::isinf(actual.At({0, 0}).real()));
  actual.At({0, 0}) = expected[0];
  EXPECT_TRUE(std::ranges::equal(actual.Storage(), expected));
  std::array<std::size_t, 7> forged{};
  std::copy(molecule.View().layout.ao_loc[2].begin(),
            molecule.View().layout.ao_loc[2].end(), forged.begin());
  ++forged.back();
  auto invalid = molecule.View();
  invalid.layout.ao_loc[2] = forged;
  EXPECT_THROW(SNSOWorkspace(invalid), ArrayError);
  EXPECT_THROW(SNSOWorkspace(MoleView{}), ArrayError);
}

#ifdef AUTOQC_USE_LIBCINT
TEST(HF, SNSOAllSMatchesOneElectronAndNeedsNoAngularScratch) {
  using C = std::complex<double>;
  const auto mol =
      Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g", 0).Build();
  ASSERT_EQ(SNSOWorkspace(mol.View()), 0U);
  std::array<C, 16> data{};
  const NDArray<C, 2> s(std::span(data).first(4), {2, 2}),
      h(std::span(data).subspan(4, 4), {2, 2}),
      expected_s(std::span(data).subspan(8, 4), {2, 2}),
      expected_h(std::span(data).last(4), {2, 2});
  constexpr X2COneBodyOptions options{.uncontract = false};
  const X2C1e<options> base;
  const X2CSNSO<SNSOScheme::kRowDependent, options> screened;
  Runtime runtime;
  ExecutionContext context(runtime);
  const GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpinor};
  base.Into(mol.View(), request, expected_s, expected_h, s, mol.GetAllocator(),
            context, mol.MaxMemoryBytes());
  screened.Into(mol.View(), request, s, h, s, mol.GetAllocator(), context,
                mol.MaxMemoryBytes());
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(std::abs(s.Storage()[i] - expected_s.Storage()[i]), 0, 2e-12);
    EXPECT_NEAR(std::abs(h.Storage()[i] - expected_h.Storage()[i]), 0, 2e-12);
  }
  context.Close();
  runtime.Shutdown();
}
#endif

TEST(HF, KDIISROHFUsesOccupationWeightedCurvatureAndAnExponentialRotation) {
  struct CommonOrbitals : SCFIndependentOrbitals {
    static std::size_t OrbitalGroup(std::size_t) {
      return 0;
    }
  } orbitals;
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 9> overlap{1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<double, 18> coefficients{1, 0, 0, 0, 1, 0, 0, 0, 1,
                                      1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<double, 18> fock{-3, .1,  .2,  .1,  -1, .3,  .2,  .3,  2,
                              -2, .12, .22, .12, .5, .32, .22, .32, 4};
  std::array<double, 18> density{}, effective{};
  std::array<double, 6> energies{}, occupations{1, 1, 0, 1, 0, 0};
  const SCFStateView<double> state{frame,        2,        density,    fock,
                                   coefficients, energies, occupations};
  const SCFProblemView<double> problem{
      frame, {overlap, {3, 3}}, {overlap, {3, 3}}, 0};
  BudgetAllocator budget(SystemAllocator());
  SCFKDIISWorkspace<double> work(state, 3, orbitals, budget.GetAllocator());
  EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
  const auto live = budget.Stats().live_bytes;
  EXPECT_THROW(
      (SCFKDIISWorkspace<double>(state, 3, orbitals, budget.GetAllocator(), {},
                                 work.Bytes() - 1)),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);
  SCFOptions controls;
  work.Validate(problem, state, orbitals, controls);
  auto bad = controls;
  bad.level_shift = .1;
  EXPECT_THROW(work.Validate(problem, state, orbitals, bad), ArrayError);
  const auto allocations = budget.Stats().allocations;
  std::size_t builds = 0, densities = 0;
  SCFReport report;
  EXPECT_TRUE(work.TryStep(
      state, std::span(effective), 3, orbitals, [&](auto, auto) { ++builds; },
      [&](auto) { ++densities; }, [] { return 0.; }, report, 1e-7, nullptr));
  EXPECT_EQ(builds, 1U);
  EXPECT_EQ(densities, 2U);
  EXPECT_EQ(report.exact_fock_calls, 1U);
  EXPECT_EQ(report.kdiis_steps, 1U);
  EXPECT_EQ(report.kdiis_limited_steps, 0U);
  EXPECT_EQ(report.orbital_diagonalizations, 0U);
  // Independent 3D Rodrigues formula, including closed/open and open/virtual
  // denominators. Averaging alpha/beta orbital energies would be incorrect.
  const double a = -.12 / 2.5, b = -(.2 + .22) / 11., c = -.3 / 3.;
  const std::array<double, 9> q{0, -a, -b, a, 0, -c, b, c, 0};
  const double radius = std::sqrt(a * a + b * b + c * c);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      double square = 0;
      for (std::size_t k = 0; k < 3; ++k) {
        square += q[3 * i + k] * q[3 * k + j];
      }
      const auto expected = static_cast<double>(i == j) +
                            std::sin(radius) / radius * q[3 * i + j] +
                            (1 - std::cos(radius)) / (radius * radius) * square;
      EXPECT_NEAR(coefficients[3 * i + j], expected, 3e-15);
      EXPECT_EQ(coefficients[3 * i + j], coefficients[9 + 3 * i + j]);
    }
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  occupations[0] = 0;
  const auto saved = coefficients;
  EXPECT_THROW(work.TryStep(
                   state, std::span(effective), 3, orbitals, [](auto, auto) {},
                   [](auto) {}, [] { return 0.; }, report, 1e-7, nullptr),
               ArrayError);
  EXPECT_EQ(coefficients, saved);
}

TEST(HF, KDIISComplexRotationPreservesConjugationAndGuardsNegativeCurvature) {
  using C = std::complex<double>;
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const SCFIndependentOrbitals orbitals;
  std::array<C, 4> coefficients{1, 0, 0, 1}, density{}, effective{},
      fock{1, C{.1, -.2}, C{.1, .2}, -1};
  std::array<double, 2> energies{}, occupations{2, 0};
  const SCFStateView<C> state{frame,        1,        density,    fock,
                              coefficients, energies, occupations};
  BudgetAllocator budget(SystemAllocator());
  SCFKDIISOptions options;
  options.minimum_denominator = 4;
  options.max_step = .5;
  options.max_steps = 1;
  SCFKDIISWorkspace<C> work(state, 2, orbitals, budget.GetAllocator(), options);
  const auto allocations = budget.Stats().allocations;
  SCFReport report;
  EXPECT_TRUE(work.TryStep(
      state, std::span(effective), 2, orbitals, [](auto, auto) {}, [](auto) {},
      [] { return 0.; }, report, 1e-7, nullptr));
  const auto q = -C{.1, .2};
  const auto radius = std::abs(q);
  EXPECT_NEAR(std::abs(coefficients[0] - std::cos(radius)), 0, 2e-15);
  EXPECT_NEAR(std::abs(coefficients[2] - std::sin(radius) / radius * q), 0,
              2e-15);
  EXPECT_NEAR(std::abs(coefficients[1] + std::conj(coefficients[2])), 0, 2e-15);
  EXPECT_NEAR(std::norm(coefficients[0]) + std::norm(coefficients[2]), 1,
              3e-15);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_EQ(report.kdiis_denominator_corrections, 1U);
  const auto saved = coefficients;
  EXPECT_THROW(
      work.TryStep(
          state, std::span(coefficients), 2, orbitals, [](auto, auto) {},
          [](auto) {}, [] { return 0.; }, report, 1e-7, nullptr),
      ArrayError);
  EXPECT_EQ(coefficients, saved);
  EXPECT_FALSE(work.TryStep(
      state, std::span(effective), 2, orbitals, [](auto, auto) {}, [](auto) {},
      [] { return 0.; }, report, 1e-7, nullptr));
  EXPECT_EQ(coefficients, saved);
  EXPECT_EQ(report.kdiis_fallbacks, 1U);
  EXPECT_EQ(report.exact_fock_calls, 1U);
  work.Reset();
  EXPECT_TRUE(work.TryStep(
      state, std::span(effective), 2, orbitals, [](auto, auto) {}, [](auto) {},
      [] { return 0.; }, report, 1e-7, nullptr));
  EXPECT_EQ(budget.Stats().allocations, allocations);
  coefficients = {1, 0, 0, 1};
  options.max_step = .02;
  SCFKDIISWorkspace<C> limited(state, 2, orbitals, budget.GetAllocator(),
                               options);
  report = {};
  EXPECT_TRUE(limited.TryStep(
      state, std::span(effective), 2, orbitals, [](auto, auto) {}, [](auto) {},
      [] { return 0.; }, report, 1e-7, nullptr));
  EXPECT_EQ(report.kdiis_limited_steps, 1U);
  EXPECT_NEAR(std::abs(coefficients[0] - std::cos(.02)), 0, 2e-15);
  EXPECT_NEAR(std::abs(coefficients[2] - std::sin(.02) * q / radius), 0, 2e-15);
}

static_assert(std::is_base_of_v<HartreeFock<RHF, double>, RHF>);
static_assert(std::is_base_of_v<HartreeFock<UHF, double>, UHF>);
static_assert(std::is_base_of_v<HartreeFock<ROHF, double>, ROHF>);
static_assert(std::is_base_of_v<HartreeFock<GHF, std::complex<double>>, GHF>);
static_assert(
    std::is_base_of_v<HartreeFock<DHF<>, std::complex<double>>, DHF<>>);
static_assert(!std::is_polymorphic_v<DHF<>>);
static_assert(!std::is_polymorphic_v<RHF> && !std::is_polymorphic_v<GHF>);
static_assert(
    std::is_same_v<decltype(std::declval<UHF&>().WithOptions({}).WithSpin(1)),
                   UHF&>);
static_assert(
    std::is_same_v<decltype(std::declval<GHF&>().WithJK(JKAlgorithm::kDirect)),
                   GHF&>);

template <class T>
void CheckInternalStabilitySpectrum(
    const SCFStabilityWorkspace<T>& workspace, const SCFStabilityReport& report,
    double gap, double coupling, const SCFStabilityOptions& options,
    NDArray<T, 1> mode, const std::array<T, 4>& storage, std::size_t calls) {
  const bool imaginary_only = IsImaginaryStabilityChannel(options.channel);
  EXPECT_EQ(report.eigen.solve.work.a_calls, calls);
  const auto dimension = options.eigen.max_subspace;
  ASSERT_TRUE(report.mode_valid);
  EXPECT_EQ(report.status, gap < 0 ? SCFStabilityStatus::kUnstable
                                   : SCFStabilityStatus::kNoInstabilityFound);
  EXPECT_EQ(report.eigen.solve.status, SolverStatus::kConverged);
  EXPECT_EQ(report.gradient_norm, 0);
  const double expected =
      2 * gap + (std::same_as<T, double> ? 2 : -2) * coupling;
  EXPECT_NEAR(report.root.value, expected, 1e-12);
  EXPECT_LE(report.root.residual, report.root.threshold);
  EXPECT_EQ(report.eigen.converged_roots, options.eigen.nroots);
  std::array<double, 4> spectrum{2 * gap + 2 * coupling, 4 + 2 * coupling,
                                 2UZ * gap - 2 * coupling, 4 - 2 * coupling};
  if (imaginary_only) {
    spectrum[0] = 2 * gap - 2 * coupling;
    spectrum[1] = 4 - 2 * coupling;
    for (std::size_t i = 0; i < mode.Size(); ++i) {
      EXPECT_EQ(std::real(mode.At({i})), 0);
    }
  }
  std::sort(spectrum.data(), spectrum.data() + dimension);
  ASSERT_EQ(workspace.Roots().size(), options.eigen.nroots);
  for (std::size_t k = 0; k < options.eigen.nroots; ++k) {
    EXPECT_NEAR(workspace.Roots()[k].value, spectrum[k], 1e-12);
    EXPECT_TRUE(workspace.Roots()[k].verified);
    EXPECT_LE(workspace.Roots()[k].residual, workspace.Roots()[k].threshold);
  }
  EXPECT_NEAR(SCFStabilitySpace<T>(mode.Size(), options.channel).Norm(mode), 1,
              1e-12);
  EXPECT_EQ(storage[1], T(17));
  EXPECT_EQ(storage[3], T(17));
  // Independent density/energy formula along the lowest 0<->1 rotation.
  const auto energy = [&](double angle) {
    const double co = std::cos(angle), si = std::sin(angle);
    const double interaction =
        std::same_as<T, double> ? 1 : 1 - 4 * co * co * si * si;
    return -coupling * co * co + gap * si * si + .5 * coupling * interaction;
  };
  constexpr double kStep = 1e-4;
  const double curvature =
      (energy(kStep) - 2 * energy(0) + energy(-kStep)) / (kStep * kStep);
  EXPECT_NEAR(report.root.value, curvature, 1e-7);
}

template <class T>
void CheckInternalStabilityResources(const SCFStabilityWorkspace<T>& workspace,
                                     Allocator allocator,
                                     std::size_t payload_bytes,
                                     const SCFStabilityOptions& options) {
  for (const auto& root : workspace.Roots()) {
    EXPECT_FALSE(root.verified);
    EXPECT_TRUE(std::isnan(root.value));
  }
  EXPECT_EQ(workspace.Bytes(), sizeof(workspace) + payload_bytes);
  EXPECT_THROW(
      (SCFStabilityWorkspace<T>(2, allocator, options, workspace.Bytes() - 1)),
      ArrayError);
  if (options.eigen.nroots > 1) {
    auto invalid = options;
    invalid.eigen.nroots = 0;
    EXPECT_THROW((SCFStabilityWorkspace<T>(2, allocator, invalid)), ArrayError);
  }
}

template <class T>
void CheckInternalStability(bool multiple_roots = false,
                            bool imaginary_only = false) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  const std::array<double, 3> occupations{1, 0, 0};
  std::array<T, 9> c{1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<T, 9> d{1, 0, 0, 0, 0, 0, 0, 0, 0}, f{};
  const SCFIndependentOrbitals orbitals;
  BudgetAllocator budget(SystemAllocator());
  SCFResponseWorkspace<T> physical(
      frame, BasisDigest{}, 3, 1,
      [&](std::size_t, std::size_t i) { return occupations[i]; }, orbitals,
      budget.GetAllocator());
  const auto rebase = [&] {
    physical.Rebase(
        frame, BasisDigest{}, 3,
        [&](std::size_t) { return NDArray<const T, 2>(c, {3, 3}); },
        [&](std::size_t) { return NDArray<const T, 2>(d, {3, 3}); },
        [&](std::size_t) { return NDArray<const T, 2>(f, {3, 3}); },
        [&](std::size_t, std::size_t i) { return occupations[i]; });
  };
  const auto channel = imaginary_only ? SCFStabilityChannel::kUHFRealToComplex
                                      : SCFStabilityChannel::kInternal;
  SCFStabilitySpace<T> space(2, channel);
  const auto dimension = space.Dimension();
  std::array<T, 8> seed_data{};
  auto initial = space.Bind(seed_data, dimension);
  for (std::size_t k = 0; k < dimension; ++k) {
    initial.At({k % 2, k}) = T(1);
    if constexpr (!std::same_as<T, double>) {
      if (imaginary_only || k >= 2) {
        initial.At({k % 2, k}) = T(0, 1);
      }
    }
  }
  std::array<T, 4> output{T(17), T(17), T(17), T(17)};
  const NDArray<T, 1> mode(output, {2}, {-2}, 2);
  SCFStabilityOptions options;
  options.channel = channel;
  options.eigen.max_subspace = dimension;
  options.eigen.nroots = multiple_roots ? dimension : 1;
  options.eigen.restart_keep = dimension;
  options.eigen.tolerance = {1e-12, 1e-12};
  const auto before = budget.Stats().live_bytes;
  SCFStabilityWorkspace<T> workspace(2, budget.GetAllocator(), options);
  const auto allocations = budget.Stats().allocations;
  ASSERT_NO_FATAL_FAILURE(CheckInternalStabilityResources(
      workspace, budget.GetAllocator(), budget.Stats().live_bytes - before,
      options));
  std::size_t calls = 0;
  double coupling = .25;
  const auto response = [&](const AOFrame& actual, auto density, auto out) {
    EXPECT_EQ(actual, frame);
    ++calls;
    CopyInto(density.Conjugate(), out, T(coupling));
  };
  for (const double gap : {-1., 1., 0.}) {
    coupling = gap == 0 ? 0 : .25;
    f = {T(0), T(0), T(0), T(0), T(gap), T(0), T(0), T(0), T(2)};
    rebase();
    calls = 0;
    const auto report =
        workspace.AnalyzeInto(physical, response, initial.AsConst(), mode);
    ASSERT_NO_FATAL_FAILURE(CheckInternalStabilitySpectrum(
        workspace, report, gap, coupling, options, mode, output, calls));
  }
  if (multiple_roots) {
    EXPECT_EQ(budget.Stats().allocations, allocations);
    if (imaginary_only) {
      initial.At({0, 0}) = T(1);
      EXPECT_THROW(
          workspace.AnalyzeInto(physical, response, initial.AsConst(), mode),
          ArrayError);
    }
    return;
  }
  // A restricted seed can miss a disconnected negative mode. Never call this
  // a global stability certificate, even though the positive root converges.
  f[4] = -1;
  coupling = 0;
  rebase();
  std::array<T, 9> displaced{};
  const NDArray<T, 3> trial(displaced, {1, 3, 3});
  const auto true_energy = [&](auto coefficients) {
    return -std::norm(coefficients.At({0, 1, 0})) +
           2 * std::norm(coefficients.At({0, 2, 0}));
  };
  const auto descent = workspace.DescendInto(
      physical, response, initial.AsConst(), mode, trial, 0, true_energy);
  EXPECT_TRUE(descent.accepted);
  EXPECT_EQ(descent.evaluations, 1U);
  EXPECT_LT(descent.energy, -.03);
  EXPECT_NEAR(descent.energy, true_energy(trial), 1e-14);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  SCFStabilityStepOptions step_options;
  step_options.max_trials = 3;
  const auto rejected = workspace.DescendInto(
      physical, response, initial.AsConst(), mode, trial, 0,
      [](auto) { return std::numeric_limits<double>::quiet_NaN(); },
      step_options);
  EXPECT_FALSE(rejected.accepted);
  EXPECT_EQ(rejected.evaluations, 3U);
  EXPECT_EQ(displaced, c);
  EXPECT_THROW(workspace.DescendInto(
                   physical, response, initial.AsConst(), mode, trial, 0,
                   [](auto) -> double { throw std::runtime_error("energy"); }),
               std::runtime_error);
  EXPECT_EQ(displaced, c);
  const auto no_negative_mode = workspace.DescendInto(
      physical, response, space.Slice(initial, 1, 1).AsConst(), mode, trial, 0,
      [](auto) -> double {
        ADD_FAILURE();
        return 0;
      });
  EXPECT_FALSE(no_negative_mode.accepted);
  EXPECT_EQ(no_negative_mode.evaluations, 0U);
  EXPECT_EQ(displaced, c);
  step_options.max_step = -1;
  EXPECT_THROW(workspace.DescendInto(physical, response, initial.AsConst(),
                                     mode, trial, 0, true_energy, step_options),
               ArrayError);
  EXPECT_EQ(displaced, c);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  const auto restricted = workspace.AnalyzeInto(
      physical, response, space.Slice(initial, 1, 1).AsConst(), mode);
  EXPECT_EQ(restricted.status, SCFStabilityStatus::kNoInstabilityFound);
  EXPECT_NEAR(restricted.root.value, 4, 1e-12);
  const auto saved = output;
  f[1] = f[3] = .2;
  rebase();
  calls = 0;
  const auto not_stationary =
      workspace.AnalyzeInto(physical, response, initial.AsConst(), mode);
  EXPECT_EQ(not_stationary.status, SCFStabilityStatus::kNotStationary);
  for (const auto& root : workspace.Roots()) {
    EXPECT_FALSE(root.verified);
    EXPECT_TRUE(std::isnan(root.value));
  }
  EXPECT_FALSE(not_stationary.mode_valid);
  EXPECT_GT(not_stationary.gradient_norm, options.gradient_tolerance);
  EXPECT_EQ(calls, 0U);
  EXPECT_EQ(output, saved);
  // Releasing a constraint can expose a gradient before any Hessian test.
  const auto released_energy = [&](auto coefficients) {
    return true_energy(coefficients) +
           .4 * std::real(std::conj(coefficients.At({0, 0, 0})) *
                          coefficients.At({0, 1, 0}));
  };
  SCFStabilityStepOptions release_options;
  release_options.allow_gradient_descent = true;
  if (imaginary_only) {
    EXPECT_THROW(
        workspace.DescendInto(physical, response, initial.AsConst(), mode,
                              trial, 0, released_energy, release_options),
        ArrayError);
    EXPECT_EQ(output, saved);
    EXPECT_EQ(displaced, c);
  } else {
    const auto released =
        workspace.DescendInto(physical, response, initial.AsConst(), mode,
                              trial, 0, released_energy, release_options);
    EXPECT_TRUE(released.accepted);
    EXPECT_EQ(released.stability.status, SCFStabilityStatus::kNotStationary);
    EXPECT_FALSE(released.stability.mode_valid);
    EXPECT_TRUE(std::isnan(released.stability.root.value));
    EXPECT_NEAR(released.directional_derivative, -.4, 1e-12);
    EXPECT_LT(released.energy, 0);
    EXPECT_EQ(calls, 0U);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    release_options.max_trials = 2;
    const auto release_rejected = workspace.DescendInto(
        physical, response, initial.AsConst(), mode, trial, 0,
        [](auto) { return 1.; }, release_options);
    EXPECT_FALSE(release_rejected.accepted);
    EXPECT_EQ(release_rejected.evaluations, 2U);
    EXPECT_EQ(displaced, c);
    EXPECT_THROW(workspace.DescendInto(
                     physical, response, initial.AsConst(), mode, trial, 0,
                     [](auto) -> double { throw std::runtime_error("energy"); },
                     release_options),
                 std::runtime_error);
    EXPECT_EQ(displaced, c);
    output = saved;
  }
  f[1] = f[3] = 0;
  rebase();
  const auto failed = workspace.AnalyzeInto(
      physical, [](const auto&, auto, auto) { ArrayRequire(false); },
      initial.AsConst(), mode);
  EXPECT_EQ(failed.status, SCFStabilityStatus::kInconclusive);
  EXPECT_EQ(failed.eigen.solve.status, SolverStatus::kOperatorFailure);
  EXPECT_FALSE(failed.mode_valid);
  EXPECT_EQ(output, saved);
  EXPECT_THROW(
      workspace.AnalyzeInto(physical, response,
                            space.Slice(initial, 0, 0).AsConst(), mode),
      ArrayError);
  EXPECT_THROW(workspace.AnalyzeInto(physical, response,
                                     NDArray<const T, 2>(output, {2, 1}), mode),
               ArrayError);
  EXPECT_EQ(output, saved);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  if (imaginary_only) {
    EXPECT_THROW(
        workspace.AnalyzeInto(physical, response, initial.AsConst(), mode,
                              [](const auto& geometry, auto x, auto y,
                                 SolverStep) { geometry.Copy(x, y); }),
        ArrayError);
    const auto nonfinite = workspace.AnalyzeInto(
        physical,
        [](const auto&, auto, auto out) {
          FillInto(out, T(std::numeric_limits<double>::quiet_NaN()));
        },
        initial.AsConst(), mode);
    EXPECT_FALSE(nonfinite.mode_valid);
    EXPECT_EQ(nonfinite.eigen.solve.status, SolverStatus::kOperatorFailure);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    return;
  }
  initial.At({1, 0}) = 1;
  std::size_t preconditioner_calls = 0;
  const auto mixed = space.Slice(initial, 0, 1).AsConst();
  const auto bad_preconditioner =
      workspace.AnalyzeInto(physical, response, mixed, mode,
                            [&](const auto&, auto, auto, SolverStep) {
                              ++preconditioner_calls;
                              return false;
                            });
  EXPECT_EQ(preconditioner_calls, 1U);
  EXPECT_EQ(bad_preconditioner.eigen.solve.status,
            SolverStatus::kPreconditionerFailure);
  EXPECT_FALSE(bad_preconditioner.mode_valid);
  EXPECT_EQ(output, saved);
  const auto good_preconditioner = workspace.AnalyzeInto(
      physical, response, mixed, mode,
      [&](const auto& geometry, auto x, auto y, SolverStep) {
        ++preconditioner_calls;
        geometry.Copy(x, y);
      });
  EXPECT_GT(preconditioner_calls, 1U);
  EXPECT_EQ(good_preconditioner.status, SCFStabilityStatus::kUnstable);
  initial.At({1, 0}) = 0;
  output = saved;
  EXPECT_EQ(budget.Stats().allocations, allocations);
  auto low_options = options;
  low_options.eigen.max_matvecs = 1;
  SCFStabilityWorkspace<T> low(2, budget.GetAllocator(), low_options);
  const auto limited =
      low.AnalyzeInto(physical, response, initial.AsConst(), mode);
  EXPECT_EQ(limited.status, SCFStabilityStatus::kInconclusive);
  EXPECT_FALSE(limited.mode_valid);
  EXPECT_EQ(limited.eigen.solve.status, SolverStatus::kMatvecLimit);
  EXPECT_EQ(output, saved);
  const auto recovered = workspace.AnalyzeInto(
      physical, response, initial.AsConst().Conjugate(), mode);
  EXPECT_EQ(recovered.status, SCFStabilityStatus::kUnstable);
}

TEST(HF, ImaginaryStabilityUsesReducedDimensionAndRejectsRealSeeds) {
  CheckInternalStability<std::complex<double>>(true, true);
  CheckInternalStability<std::complex<double>>(false, true);
  SCFStabilityOptions options;
  options.channel = SCFStabilityChannel::kUHFRealToComplex;
  EXPECT_THROW((SCFStabilityWorkspace<double>(1, SystemAllocator(), options)),
               ArrayError);
}

TEST(HF, UHFRealToComplexUsesSameSpinImaginaryTangent) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g")
                       .Build();
  UHF source(mol);
  const auto reference = source.WithBackend(GtoBackend::kLibcint).Run();
  SCFStabilityOptions options;
  options.channel = SCFStabilityChannel::kUHFRealToComplex;
  options.eigen.nroots = options.eigen.block_size = 8;
  for (const auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    GHF target(mol);
    target.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
    const auto embedded = target.EmbedReference(source, reference);
    WithSCFStability(
        target, embedded,
        [&](auto& physical, auto& work, auto&& response, auto initial,
            auto mode) {
          EXPECT_EQ(physical.Coordinates(), 2U);
          EXPECT_EQ(initial.shape()[1], 2U);
          for (const auto pair : physical.Chart(0).Pairs()) {
            EXPECT_EQ(pair[0] % 2, pair[1] % 2);
          }
          const auto report =
              work.AnalyzeInto(physical, response, initial, mode);
          EXPECT_EQ(report.status, SCFStabilityStatus::kNoInstabilityFound);
          EXPECT_EQ(report.eigen.converged_roots, 2U);
          for (std::size_t i = 0; i < mode.Size(); ++i) {
            EXPECT_EQ(mode.At({i}).real(), 0);
          }
          return 0;
        },
        options, mol.MaxMemoryBytes());
    const SCFResult<std::complex<double>> phased(
        mol, 1, embedded.Frame(), embedded.Identity(),
        [&](const Mole&, auto overlap, auto hcore, auto state) {
          CopyInto(embedded.Overlap(), overlap);
          CopyInto(embedded.Hcore(), hcore);
          CopyInto(embedded.Density(), state.Density(0));
          CopyInto(embedded.Fock(), state.Fock(0));
          CopyInto(embedded.Coefficients(), state.Coefficients(0));
          std::ranges::copy(embedded.Energies(), state.energies.begin());
          std::ranges::copy(embedded.Occupations(), state.occupations.begin());
          for (std::size_t i = 0; i < embedded.Frame().dimension; ++i) {
            state.Coefficients(0).At({i, 0}) *= std::complex<double>(0, 1);
          }
          return embedded.Report();
        });
    EXPECT_THROW(AnalyzeStability(target, phased, options), ArrayError);
    const auto diagnostic = source.Stability(target, options);
    EXPECT_EQ(diagnostic.step.stability.channel, options.channel);
    EXPECT_FALSE(diagnostic.step.accepted);
    SCFStableOPTOptions optimization;
    optimization.stability = options;
    const auto result = source.StableOPT(target, optimization);
    EXPECT_FALSE(result.changed_method);
    ASSERT_TRUE(result.external_stability.has_value());
    EXPECT_EQ(result.external_stability->channel, options.channel);
    EXPECT_THROW(target.LatestResult(), ArrayError);
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
  }
  EXPECT_THROW(AnalyzeStability(source, reference, options), ArrayError);
}

TEST(HF, InternalStabilityUsesRealGeometryAndVerifiedPhysicalCurvature) {
  CheckInternalStability<double>();
  CheckInternalStability<std::complex<double>>();
}

TEST(HF, InternalStabilityMultipleRootsMatchIndependentSpectrum) {
  CheckInternalStability<double>(true);
  CheckInternalStability<std::complex<double>>(true);
}

template <class T>
void CheckPartialStabilityRoots() {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 4};
  const std::array<double, 4> occupations{1, 0, 0, 0};
  std::array<T, 16> c{}, d{}, f{};
  for (std::size_t i = 0; i < 4; ++i) {
    c[5 * i] = 1;
  }
  d[0] = 1;
  BudgetAllocator budget(SystemAllocator());
  SCFResponseWorkspace<T> physical(
      frame, BasisDigest{}, 4, 1,
      [&](std::size_t, std::size_t i) { return occupations[i]; },
      SCFIndependentOrbitals{}, budget.GetAllocator());
  SCFStabilityOptions options;
  options.eigen.nroots = 2;
  options.eigen.max_iterations = 1;
  options.eigen.tolerance = {1e-12, 1e-12};
  SCFStabilityWorkspace<T> work(3, budget.GetAllocator(), options);
  NDArraySpace<T, double> space(3);
  std::array<T, 6> seed{};
  const auto initial = space.Bind(seed, 2);
  initial.At({0, 0}) = 1;
  initial.At({1, 1}) = initial.At({2, 1}) = 1;
  std::array<T, 3> output{};
  const NDArray<T, 1> mode(output, {3});
  const auto allocations = budget.Stats().allocations;
  for (const double gap : {-1., 1.}) {
    f[5] = T(gap);
    f[10] = T(2);
    f[15] = T(3);
    physical.Rebase(
        frame, BasisDigest{}, 4,
        [&](std::size_t) { return NDArray<const T, 2>(c, {4, 4}); },
        [&](std::size_t) { return NDArray<const T, 2>(d, {4, 4}); },
        [&](std::size_t) { return NDArray<const T, 2>(f, {4, 4}); },
        [&](std::size_t, std::size_t i) { return occupations[i]; });
    space.Fill(mode, 17.);
    const auto report = work.AnalyzeInto(
        physical,
        [](const AOFrame&, auto, auto response) { FillInto(response, T{}); },
        initial.AsConst(), mode);
    EXPECT_EQ(report.eigen.solve.status, SolverStatus::kPartial);
    EXPECT_EQ(report.eigen.termination, SolverStatus::kIterationLimit);
    EXPECT_EQ(report.eigen.converged_roots, 1U);
    EXPECT_TRUE(report.root.verified);
    EXPECT_NEAR(report.root.value, 2 * gap, 1e-12);
    EXPECT_NEAR(work.Roots()[1].residual, 1, 1e-12);
    if (gap < 0) {
      EXPECT_EQ(report.status, SCFStabilityStatus::kUnstable);
      EXPECT_TRUE(report.mode_valid);
      EXPECT_NEAR(std::abs(output[0]), 1, 1e-12);
      EXPECT_NEAR(std::abs(output[1]) + std::abs(output[2]), 0, 1e-12);
    } else {
      EXPECT_EQ(report.status, SCFStabilityStatus::kInconclusive);
      EXPECT_FALSE(report.mode_valid);
      for (const auto value : output) {
        EXPECT_EQ(value, T(17));
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
}

TEST(HF, StabilityKeepsVerifiedNegativeRootWhenOtherRootsAreUnconverged) {
  CheckPartialStabilityRoots<double>();
  CheckPartialStabilityRoots<std::complex<double>>();
}

TEST(HF, InternalStabilityEmptyTangentDoesNotCallResponse) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 1};
  const std::array<double, 1> one{1}, f{-1};
  BudgetAllocator budget(SystemAllocator());
  SCFResponseWorkspace<double> physical(
      frame, BasisDigest{}, 1, 1, [](auto, auto) { return 1.; },
      SCFIndependentOrbitals{}, budget.GetAllocator());
  SCFStabilityWorkspace<double> workspace(0, budget.GetAllocator());
  const NDArray<const double, 2> initial({}, {0, 0});
  const NDArray<double, 1> mode({}, {0});
  const auto response = [](const auto&, auto, auto) { ADD_FAILURE(); };
  EXPECT_THROW(workspace.AnalyzeInto(physical, response, initial, mode),
               ArrayError);
  physical.Rebase(
      frame, BasisDigest{}, 1,
      [&](auto) { return NDArray<const double, 2>(one, {1, 1}); },
      [&](auto) { return NDArray<const double, 2>(one, {1, 1}); },
      [&](auto) { return NDArray<const double, 2>(f, {1, 1}); },
      [](auto, auto) { return 1.; });
  const auto allocations = budget.Stats().allocations;
  const auto report = workspace.AnalyzeInto(physical, response, initial, mode);
  EXPECT_EQ(report.status, SCFStabilityStatus::kNoInstabilityFound);
  EXPECT_TRUE(report.mode_valid);
  EXPECT_FALSE(report.root.verified);
  EXPECT_EQ(report.eigen.solve.work.a_calls, 0U);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, ComplexMetricDriverAndRankReductionUsePreparedMemory) {
  using C = std::complex<double>;
  const AOFrame frame{{}, AoRepresentation::kSpinor, 2};
  std::array<C, 4> s{1., 0., 0., 2.}, h{-1., C(0, .2), C(0, -.2), 1.};
  std::array<C, 4> d{}, f{}, c{};
  std::array<double, 2> e{}, occupations{};
  const SCFStateView<C> state{frame, 1, d, f, c, e, occupations};
  SCFProblemView<C> problem{frame, NDArray<const C, 2>(s, {2, 2}),
                            NDArray<const C, 2>(h, {2, 2}), .3};
  const std::array filling{SCFOccupation{1, 0, 1}};
  BudgetAllocator budget(SystemAllocator());
  {
    SCFWorkspace<C> workspace(2, 1, budget.GetAllocator());
    const auto allocated = budget.Stats().allocations;
    auto build = [&](SCFStateView<C> current, std::span<C> effective) {
      CopyInto(problem.hcore, current.Fock(0));
      std::ranges::copy(current.fock, effective.begin());
    };
    const auto report = workspace.Run(problem, filling, state, build, false,
                                      SCFIndependentOrbitals{}, nullptr);
    ASSERT_TRUE(report.converged);
    EXPECT_NEAR(report.energy, .3 + (-1 - std::sqrt(9.32)) / 4, 1e-12);
    EXPECT_NEAR(report.electrons, 1, 1e-12);
    EXPECT_LT(report.gradient_norm, 1e-12);
    EXPECT_LT(report.orthogonality_error, 1e-12);
    EXPECT_EQ(budget.Stats().allocations, allocated);
    auto aliased = state;
    aliased.fock = aliased.density;
    const auto preserved = d;
    EXPECT_THROW(workspace.Run(problem, filling, aliased, build), ArrayError);
    EXPECT_EQ(d, preserved);
    s = {1., 0., 0., 1e-14};
    h = {-1., 0., 0., 1.};
    const auto reduced = workspace.Run(problem, filling, state, build);
    EXPECT_TRUE(reduced.converged);
    EXPECT_EQ(reduced.rank, 1U);
    EXPECT_NEAR(reduced.energy, -.7, 1e-13);
    EXPECT_EQ(occupations[1], 0);
    EXPECT_TRUE(std::isinf(e[1]));
    EXPECT_EQ(budget.Stats().allocations, allocated);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  EXPECT_THROW((SCFWorkspace<C>(2, 1, budget.GetAllocator(), {}, 0)),
               ArrayError);
}

template <class T>
void CheckIndependentParticleDiagonal(bool common) {
  struct Grouping : SCFIndependentOrbitals {
    bool common;
    std::size_t OrbitalGroup(std::size_t h) const {
      return common ? 0 : h;
    }
  } orbitals;
  orbitals.common = common;
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  const std::array<double, 6> occupations =
      common ? std::array<double, 6>{1, 1, 0, 1, 0, 0}
             : std::array<double, 6>{1, 0, 0, 0, 1, 0};
  const std::array<double, 6> diagonals =
      common ? std::array<double, 6>{-2, -1, 3, -3, 1, 4}
             : std::array<double, 6>{5, 1, 5, 2, 4, 6};
  std::array<T, 18> c{}, d{}, f{};
  const auto matrix = [](auto& values, std::size_t h) {
    return NDArray<T, 2>(std::span(values).subspan(9 * h, 9), {3, 3});
  };
  for (std::size_t h = 0; h < 2; ++h) {
    for (std::size_t i = 0; i < 3; ++i) {
      c[h * 9 + i * 3 + i] = 1;
      d[h * 9 + i * 3 + i] = occupations[h * 3 + i];
      f[h * 9 + i * 3 + i] = diagonals[h * 3 + i];
    }
    f[h * 9 + 1] = T(.3);
    if constexpr (!std::is_same_v<T, double>) {
      f[h * 9 + 1] += T(0, .2);
    }
    f[h * 9 + 3] = ArrayConjugate(f[h * 9 + 1]);
  }
  BudgetAllocator budget(SystemAllocator());
  SCFResponseWorkspace<T> response(
      frame, BasisDigest{}, 3, 2,
      [&](std::size_t h, std::size_t i) { return occupations[3 * h + i]; },
      orbitals, budget.GetAllocator());
  const auto rebase = [&] {
    response.Rebase(
        frame, BasisDigest{}, 3,
        [&](std::size_t h) { return matrix(c, h).AsConst(); },
        [&](std::size_t h) { return matrix(d, h).AsConst(); },
        [&](std::size_t h) { return matrix(f, h).AsConst(); },
        [&](std::size_t h, std::size_t i) { return occupations[3 * h + i]; });
  };
  rebase();
  std::array<double, 4> values{};
  const auto count = common ? 3U : 4U;
  // A negative stride exercises publication independently of internal packing.
  NDArray<double, 1> out(values, {count}, {-1}, count - 1);
  const auto allocations = budget.Stats().allocations;
  response.OrbitalDiagonalInto(out);
  const std::array<double, 4> expected =
      common ? std::array<double, 4>{8, 24, 8, 0}
             : std::array<double, 4>{-8, 0, -4, 4};
  for (std::size_t i = 0; i < count; ++i) {
    EXPECT_DOUBLE_EQ(out.At({i}), expected[i]);
  }
  // Independent dense energy sum over explicitly rotated identity columns.
  std::size_t k = 0;
  for (std::size_t group = 0; group < (common ? 1U : 2U); ++group) {
    for (std::size_t p = 0; p < 3; ++p) {
      for (std::size_t q = p + 1; q < 3; ++q) {
        bool rotates = false;
        for (std::size_t h = 0; h < 2; ++h) {
          rotates |= (common || group == h) &&
                     occupations[3 * h + p] != occupations[3 * h + q];
        }
        if (!rotates) {
          continue;
        }
        for (int component = 0; component < (std::is_same_v<T, double> ? 1 : 2);
             ++component) {
          const auto energy = [&](double angle) {
            double value = 0;
            for (std::size_t h = 0; h < 2; ++h) {
              std::array<T, 9> rotation{};
              for (std::size_t i = 0; i < 3; ++i) {
                rotation[3 * i + i] = 1;
              }
              if (common || group == h) {
                T phase{1};
                if constexpr (!std::is_same_v<T, double>) {
                  if (component) {
                    phase = T(0, 1);
                  }
                }
                rotation[3 * p + p] = rotation[3 * q + q] = std::cos(angle);
                rotation[3 * q + p] = std::sin(angle) * phase;
                rotation[3 * p + q] = -std::sin(angle) * ArrayConjugate(phase);
              }
              for (std::size_t i = 0; i < 3; ++i) {
                for (std::size_t j = 0; j < 3; ++j) {
                  for (std::size_t a = 0; a < 3; ++a) {
                    value +=
                        std::real(occupations[3 * h + a] * rotation[3 * i + a] *
                                  ArrayConjugate(rotation[3 * j + a]) *
                                  f[h * 9 + j * 3 + i]);
                  }
                }
              }
            }
            return value;
          };
          constexpr double kStep = 1e-4;
          const auto curvature =
              (energy(kStep) + energy(-kStep) - 2 * energy(0)) /
              (kStep * kStep);
          EXPECT_NEAR(curvature, out.At({k}), 3e-6);
        }
        ++k;
      }
    }
  }
  EXPECT_EQ(k, count);
  const auto preserved = values;
  EXPECT_THROW(
      response.OrbitalDiagonalInto(NDArray<double, 1>(values, {count - 1})),
      ArrayError);
  EXPECT_EQ(values, preserved);
  if (common) {
    f.fill(T{});
    for (std::size_t h = 0; h < 2; ++h) {
      f[9 * h] = -std::numeric_limits<double>::max() / 3;
      f[9 * h + 8] = std::numeric_limits<double>::max() / 3;
    }
    rebase();
    EXPECT_THROW(response.OrbitalDiagonalInto(out), ArrayError);
    EXPECT_EQ(values, preserved);
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, OrbitalPreconditionerDiagonalMatchesIndependentEnergyCurvature) {
  for (bool common : {false, true}) {
    CheckIndependentParticleDiagonal<double>(common);
    CheckIndependentParticleDiagonal<std::complex<double>>(common);
  }
}

TEST(HF, AHPreparationUsesRetainedRankAndRejectsUnboundResponse) {
  using C = std::complex<double>;
  const AOFrame frame{{}, AoRepresentation::kSpinor, 2};
  std::array<C, 4> s{1., 0., 0., 1e-14}, h{-1., 0., 0., 1.};
  std::array<C, 4> d{}, f{}, c{};
  std::array<double, 2> e{}, occupations{};
  const SCFStateView<C> state{frame, 1, d, f, c, e, occupations};
  const SCFProblemView<C> problem{frame, NDArray<const C, 2>(s, {2, 2}),
                                  NDArray<const C, 2>(h, {2, 2}), .3};
  const std::array filling{SCFOccupation{1, 0, 1}};
  BudgetAllocator budget(SystemAllocator());
  SCFWorkspace<C> driver(2, 1, budget.GetAllocator());
  bool prepared = false;
  std::size_t allocations = 0;
  const auto build = [&](SCFStateView<C> current, std::span<C> effective) {
    ASSERT_TRUE(prepared);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    CopyInto(problem.hcore, current.Fock(0));
    std::ranges::copy(current.fock, effective.begin());
  };
  const auto response = [](const AOFrame&, auto, auto out) {
    FillInto(out, C{});
  };
  const auto live = budget.Stats().live_bytes;
  const auto prepare = [&](std::size_t rank, auto&& iterate) {
    EXPECT_EQ(rank, 1U);
    EXPECT_EQ(occupations[0], 1.);
    EXPECT_EQ(occupations[1], 0.);
    SCFResponseWorkspace<C> unbound(
        frame, BasisDigest{}, rank, 1,
        [&](std::size_t, std::size_t i) { return occupations[i]; },
        SCFIndependentOrbitals{}, budget.GetAllocator());
    EXPECT_EQ(unbound.Coordinates(), 0U);
    EXPECT_THROW(unbound.OrbitalDiagonalInto(
                     NDArray<double, 1>(std::span<double>{}, {0})),
                 ArrayError);
    const auto allocated_bytes = budget.Stats().live_bytes;
    EXPECT_THROW((SCFResponseWorkspace<C>(
                     frame, BasisDigest{}, rank, 1,
                     [](std::size_t, std::size_t) { return 1.; },
                     SCFIndependentOrbitals{}, budget.GetAllocator())),
                 ArrayError);
    EXPECT_THROW((SCFAHWorkspace<C>(
                     frame, BasisDigest{}, rank, 1,
                     [&](std::size_t, std::size_t i) { return occupations[i]; },
                     SCFIndependentOrbitals{}, budget.GetAllocator(), {}, 0)),
                 ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, allocated_bytes);
    std::array<C, 1> sentinel{C{17, 19}};
    EXPECT_THROW(unbound.GradientInto(NDArray<C, 1>(sentinel, {0})),
                 ArrayError);
    EXPECT_THROW(unbound.ApplyInto(NDArray<const C, 1>(sentinel, {0}),
                                   NDArray<C, 1>(sentinel, {0}), response),
                 ArrayError);
    const auto saved = c;
    EXPECT_THROW(unbound.RotateInto(NDArray<const C, 1>(sentinel, {0}),
                                    NDArray<C, 3>(c, {1, 2, 2})),
                 ArrayError);
    EXPECT_EQ(c, saved);
    EXPECT_EQ(sentinel[0], C(17, 19));
    SCFAHWorkspace<C> ah(
        frame, BasisDigest{}, rank, 1,
        [&](std::size_t, std::size_t i) { return occupations[i]; },
        SCFIndependentOrbitals{}, budget.GetAllocator());
    prepared = true;
    allocations = budget.Stats().allocations;
    return iterate(&ah);
  };
  const auto report = driver.Run(
      problem, filling, state, build, false, SCFIndependentOrbitals{},
      static_cast<SCFSOSCFWorkspace<C>*>(nullptr), response, prepare);
  EXPECT_TRUE(report.converged);
  EXPECT_EQ(report.rank, 1U);
  EXPECT_EQ(report.newton_steps, 0U);
  EXPECT_NEAR(report.energy, -.7, 1e-13);
  EXPECT_EQ(budget.Stats().live_bytes, live);
}

TEST(HF, HydrogenRestrictedAndUnrestrictedDirectAndInCore) {
  constexpr auto spec = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Basis("sto-3g")
                            .MaxMemory(32);
  const auto molecule = spec.Build();
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const auto check = [&](auto&& method) {
      const auto result =
          method.WithBackend(GtoBackend::kLibcint).WithJK(algorithm).Run();
      EXPECT_TRUE(result.Report().converged);
      EXPECT_NEAR(result.Report().energy, -1.1167143251757512, 1e-10);
      EXPECT_NEAR(result.Report().electrons, 2, 1e-12);
      EXPECT_LT(result.Report().gradient_norm, 1e-9);
      EXPECT_LT(result.Report().orthogonality_error, 1e-12);
      EXPECT_GE(result.Report().exact_fock_calls, 3U);
      EXPECT_EQ(result.Report().rank, 2U);
      // Independent energy, density reconstruction, and generalized residual.
      double energy = 1 / 1.4;
      for (std::size_t h = 0; h < result.Channels(); ++h) {
        const auto c = result.Coefficients(h), d = result.Density(h),
                   f = result.Fock(h);
        for (std::size_t p = 0; p < 2; ++p) {
          for (std::size_t q = 0; q < 2; ++q) {
            double density = 0, fc = 0, sc = 0;
            for (std::size_t i = 0; i < 2; ++i) {
              density += c.At({p, i}) * result.Occupations(h)[i] * c.At({q, i});
              fc += f.At({p, i}) * c.At({i, q});
              sc += result.Overlap().At({p, i}) * c.At({i, q});
            }
            EXPECT_NEAR(d.At({p, q}), density, 1e-12);
            EXPECT_NEAR(fc, sc * result.Energies(h)[q], 1e-10);
            energy +=
                .5 * d.At({q, p}) * (result.Hcore().At({p, q}) + f.At({p, q}));
          }
        }
      }
      EXPECT_NEAR(energy, result.Report().energy, 1e-13);
    };
    check(RHF(molecule));
    check(UHF(molecule));
  }
}

TEST(HF, OpenShellLithiumAndResultOwnership) {
  const auto result = [] {
    const auto molecule =
        Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
    return UHF(molecule).WithBackend(GtoBackend::kLibcint).Run();
  }();
  EXPECT_TRUE(result.Report().converged);
  EXPECT_NEAR(result.Report().energy, -7.31552600555543, 1e-9);
  EXPECT_NEAR(result.Report().electrons, 3, 1e-10);
  EXPECT_LT(result.Report().gradient_norm, 1e-7);
  EXPECT_EQ(result.Occupations(0)[0], 1);
  EXPECT_EQ(result.Occupations(0)[1], 1);
  EXPECT_EQ(result.Occupations(1)[0], 1);
  EXPECT_EQ(result.Occupations(1)[1], 0);
  EXPECT_EQ(result.Molecule().View().centers[0].charge, 3U);
}

TEST(HF, WaterDIISClosesTheNonlinearIteration) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, 1.43, 1.11)
                       .Atom("H", 0, -1.43, 1.11)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const auto result =
        RHF(mol).WithBackend(GtoBackend::kLibcint).WithJK(algorithm).Run();
    ASSERT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, -74.963082955730883, 1e-9);
    EXPECT_NEAR(result.Report().electrons, 10, 1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_GT(result.Report().exact_fock_calls, 3U);
  }
}

TEST(HF, RestrictedOpenShellEffectiveFockAndOrbitalDerivative) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 9> overlap{1, 0, 0, 0, 2, 0, 0, 0, 3}, hcore{};
  std::array<double, 18> d{}, f{}, c{}, errors{}, effective{};
  std::array<double, 36> scratch{};
  std::array<double, 6> energies{}, occupations{};
  const SCFStateView<double> state{frame, 2, d, f, c, energies, occupations};
  const SCFProblemView<double> problem{
      frame, NDArray<const double, 2>(overlap, {3, 3}),
      NDArray<const double, 2>(hcore, {3, 3}), 0};
  const auto ca = std::cos(.31), sa = std::sin(.31), cb = std::cos(.47),
             sb = std::sin(.47);
  const std::array rotation{ca,       -sa * cb, sa * sb, sa, ca * cb,
                            -ca * sb, 0.,       sb,      cb};
  const std::array filling{SCFOccupation{2, 0, 1}, SCFOccupation{1, 0, 1}};
  for (std::size_t spin = 0; spin < 2; ++spin) {
    for (std::size_t p = 0; p < 3; ++p) {
      for (std::size_t q = 0; q < 3; ++q) {
        c[spin * 9 + p * 3 + q] =
            rotation[p * 3 + q] / std::sqrt(static_cast<double>(p + 1));
        f[spin * 9 + p * 3 + q] =
            std::sin(static_cast<double>((p + q + 1) * (spin + 1)));
        for (std::size_t i = 0; i < filling[spin].count; ++i) {
          d[spin * 9 + p * 3 + q] +=
              rotation[p * 3 + i] * rotation[q * 3 + i] /
              std::sqrt(static_cast<double>((p + 1) * (q + 1)));
        }
      }
    }
  }
  ROHF::ValidateInitial(problem, filling, state, true, state.Matrix(scratch, 0),
                        state.Matrix(scratch, 1));
  ROHF::EffectiveFockInto(problem, state, filling, scratch, effective);
  std::array<double, 18> mo_fock{};
  for (std::size_t spin = 0; spin < 2; ++spin) {
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        for (std::size_t p = 0; p < 3; ++p) {
          for (std::size_t q = 0; q < 3; ++q) {
            mo_fock[spin * 9 + i * 3 + j] +=
                c[p * 3 + i] * f[spin * 9 + p * 3 + q] * c[q * 3 + j];
          }
        }
        errors[spin * 9 + i * 3 + j] =
            mo_fock[spin * 9 + i * 3 + j] *
            (static_cast<double>(j < filling[spin].count) -
             static_cast<double>(i < filling[spin].count));
      }
    }
  }
  for (std::size_t p = 0; p < 3; ++p) {
    for (std::size_t q = 0; q < 3; ++q) {
      double expected = 0;
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
          auto value = .5 * (mo_fock[i * 3 + j] + mo_fock[9 + i * 3 + j]);
          if ((i == 0 && j == 1) || (i == 1 && j == 0)) {
            value = mo_fock[9 + i * 3 + j];
          }
          if ((i == 1 && j == 2) || (i == 2 && j == 1)) {
            value = mo_fock[i * 3 + j];
          }
          expected += static_cast<double>((p + 1) * (q + 1)) * c[p * 3 + i] *
                      value * c[q * 3 + j];
        }
      }
      EXPECT_NEAR(effective[p * 3 + q], expected, 1e-12);
      EXPECT_EQ(effective[p * 3 + q], effective[9 + p * 3 + q]);
    }
  }
  const auto separate = errors;
  ROHF::MergeErrors(state, errors);
  for (std::size_t i = 0; i < 9; ++i) {
    EXPECT_EQ(errors[i], separate[i] + separate[i + 9]);
    EXPECT_EQ(errors[i + 9], 0);
  }
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t b = a + 1; b < 3; ++b) {
      const auto energy = [&](double angle) {
        auto rotated = c;
        for (std::size_t p = 0; p < 3; ++p) {
          rotated[p * 3 + a] =
              std::cos(angle) * c[p * 3 + a] + std::sin(angle) * c[p * 3 + b];
          rotated[p * 3 + b] =
              std::cos(angle) * c[p * 3 + b] - std::sin(angle) * c[p * 3 + a];
        }
        double value = 0;
        for (std::size_t spin = 0; spin < 2; ++spin) {
          for (std::size_t i = 0; i < filling[spin].count; ++i) {
            for (std::size_t p = 0; p < 3; ++p) {
              for (std::size_t q = 0; q < 3; ++q) {
                value += rotated[p * 3 + i] * f[spin * 9 + p * 3 + q] *
                         rotated[q * 3 + i];
              }
            }
          }
        }
        return value;
      };
      EXPECT_NEAR((energy(1e-5) - energy(-1e-5)) / 2e-5, 2 * errors[b * 3 + a],
                  1e-9);
    }
  }
  // A common-orbital initial determinant is required; no silent projection.
  d[0] += .1;
  EXPECT_THROW(
      ROHF::ValidateInitial(problem, filling, state, true,
                            state.Matrix(scratch, 0), state.Matrix(scratch, 1)),
      ArrayError);
}

TEST(HF, RestrictedOpenShellOccupationsFollowPhysicalMajorityFock) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 18> d{}, f{}, c{};
  std::array<double, 9> scratch{};
  std::array<double, 6> energies{-2, 0, 1}, occupations{};
  const SCFStateView<double> state{frame, 2, d, f, c, energies, occupations};
  c[0] = c[4] = c[8] = 1;
  f[0] = f[9] = -4;
  f[4] = f[13] = 3;
  f[8] = f[17] = -1;
  for (int spin : {1, -1}) {
    const auto filling = ROHF::Filling(3, spin);
    std::size_t diagonalizations = 0;
    ROHF::UpdateOrbitals(state, filling, 3, false,
                         NDArray<double, 2>(scratch, {3, 3}),
                         [&](std::size_t channel) {
                           EXPECT_EQ(channel, 0U);
                           ++diagonalizations;
                         });
    EXPECT_EQ(diagonalizations, 1U);
    const auto major = spin > 0 ? 0U : 1U;
    EXPECT_EQ(occupations[static_cast<std::size_t>(major) * 3], 1);
    EXPECT_EQ(occupations[major * 3 + 1], 0);
    EXPECT_EQ(occupations[major * 3 + 2], 1);
    EXPECT_EQ(occupations[(std::size_t{1} - major) * 3], 1);
    EXPECT_EQ(occupations[(1 - major) * 3 + 2], 0);
    EXPECT_EQ(state.Coefficients(0).At({2, 2}),
              state.Coefficients(1).At({2, 2}));
  }
}

TEST(HF, RestrictedOpenShellRankReductionAndPreparedMemory) {
  const auto mol =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const ROHF orbitals(mol);
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 9> s{1, 0, 0, 0, 2, 0, 0, 0, 1e-14},
      h{-2, 0, 0, 0, -1, 0, 0, 0, 1};
  std::array<double, 18> d{}, f{}, c{};
  std::array<double, 6> e{}, occupation{};
  std::array<double, 36> scratch{};
  const SCFStateView<double> state{frame, 2, d, f, c, e, occupation};
  const SCFProblemView<double> problem{frame,
                                       NDArray<const double, 2>(s, {3, 3}),
                                       NDArray<const double, 2>(h, {3, 3}), 0};
  const auto filling = ROHF::Filling(3, 1);
  BudgetAllocator budget(SystemAllocator());
  {
    SCFWorkspace<double> workspace(3, 2, budget.GetAllocator());
    const auto allocations = budget.Stats().allocations;
    const auto build = [&](SCFStateView<double> current,
                           std::span<double> effective) {
      CopyInto(problem.hcore, current.Fock(0));
      CopyInto(problem.hcore, current.Fock(1));
      ROHF::EffectiveFockInto(problem, current, filling, scratch, effective);
    };
    const auto report =
        workspace.Run(problem, filling, state, build, false, orbitals);
    ASSERT_TRUE(report.converged);
    EXPECT_EQ(report.rank, 2U);
    EXPECT_NEAR(report.energy, -4.5, 1e-12);
    EXPECT_NEAR(report.electrons, 3, 1e-12);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    d[0] += .1;
    const auto saved_d = d, saved_f = f, saved_c = c;
    EXPECT_THROW(workspace.Run(problem, filling, state, build, true, orbitals),
                 ArrayError);
    EXPECT_EQ(d, saved_d);
    EXPECT_EQ(f, saved_f);
    EXPECT_EQ(c, saved_c);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}

TEST(HF, RestrictedOpenShellMoleculesAndSpinExchange) {
  const auto li =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto lithium = ROHF(li).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(lithium.Report().converged);
  EXPECT_NEAR(lithium.Report().energy, -7.315526005555428, 1e-9);
  SCFOptions options;
  options.damping = .1;
  EXPECT_THROW(ROHF(li).WithOptions(options), ArrayError);
  const auto oh = Mole::Create()
                      .Atom("O", 0, 0, 0)
                      .Atom("H", 0, 0, 1.8)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  const auto reference = ROHF(oh).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(reference.Report().converged);
  EXPECT_NEAR(reference.Report().energy, -74.35932211464875, 1e-9);
  const auto direct = ROHF(oh)
                          .WithJK(JKAlgorithm::kDirect)
                          .WithBackend(GtoBackend::kLibcint)
                          .Run();
  ASSERT_TRUE(direct.Report().converged);
  EXPECT_NEAR(direct.Report().energy, reference.Report().energy, 1e-10);
  for (int spin : {1, -1}) {
    // The open pi shell is degenerate: compare backend/spin exchange starting
    // from the same determinant, rather than demanding the same spatial gauge.
    const std::array seed{
        DensityView<double>{reference.Frame(),
                            reference.Density(spin > 0 ? 0 : 1),
                            DensitySymmetry::kHermitian},
        DensityView<double>{reference.Frame(),
                            reference.Density(spin > 0 ? 1 : 0),
                            DensitySymmetry::kHermitian}};
    const auto result = ROHF(oh)
                            .WithSpin(spin)
                            .WithJK(JKAlgorithm::kDirect)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithInitialDensity(seed)
                            .Run();
    ASSERT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-10);
    EXPECT_NEAR(result.Report().electrons, 9, 1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_LT(result.Report().orthogonality_error, 1e-12);
    for (std::size_t h = 0; h < 2; ++h) {
      for (std::size_t p = 0; p < result.Frame().dimension; ++p) {
        for (std::size_t q = 0; q < result.Frame().dimension; ++q) {
          EXPECT_EQ(result.Coefficients(0).At({p, q}),
                    result.Coefficients(1).At({p, q}));
          EXPECT_NEAR(result.Density(h).At({p, q}),
                      reference.Density(spin > 0 ? h : 1 - h).At({p, q}), 1e-8);
        }
      }
    }
  }
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  const auto closed = ROHF(h2).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(closed.Report().converged);
  EXPECT_NEAR(closed.Report().energy, -1.1167143251757512, 1e-10);
}

TEST(HF, GeneralizedSpinBlocksMatchFullDomainWithoutExecutionAllocation) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  const auto frame = GHF(mol).Frame();
  const auto native = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
  EXPECT_NE(frame, native);
  EXPECT_NE(frame, MakeAOFrame(mol.View(), AoRepresentation::kSpinor));
  EXPECT_THROW(MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                           AOFrameLayout::kSpinStacked),
               ArrayError);
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  std::array<double, 16> eri{};
  const NDArray<double, 4> g(eri, {2, 2, 2, 2});
  const GtoPlan integral(request, mol.View(), GtoSymmetry::kS1,
                         mol.GetAllocator());
  integral.Into(mol.View(), g.AsDynamic(), mol.GetAllocator(), context);
  std::array<C, 16> d{}, h{}, f{}, effective{};
  for (std::size_t i = 0; i < d.size(); ++i) {
    d[i] = C(std::sin(static_cast<double>(i + 1)),
             std::cos(static_cast<double>(2 * i + 1)));
  }
  SCFStateView<C> state{frame, 1, d, f, {}, {}, {}};
  std::array<DensityView<C>, 4> densities{};
  std::array<C, 32> jk_data{};
  std::array<JKOutput<C>, 4> outputs{};
  for (std::size_t block = 0; block < 4; ++block) {
    densities[block] = {
        native, GHF::Block(state.Density(0), block / 2, block % 2).AsConst()};
    outputs[block] = {
        NDArray<C, 2>(std::span(jk_data).subspan(8 * block, 4), {2, 2}),
        NDArray<C, 2>(std::span(jk_data).subspan(8 * block + 4, 4), {2, 2})};
  }
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const JKPlan<double> plan(mol.View(), request, algorithm, GtoSymmetry::kS8,
                              mol.GetAllocator(), context);
    BudgetAllocator budget(mol.GetAllocator());
    JKWorkspace<double, C> workspace(plan, 4, budget.GetAllocator());
    const auto allocations = budget.Stats().allocations;
    GetJKInto(workspace, densities, outputs);
    GHF::FockInto(state, NDArray<const C, 2>(h, {4, 4}), outputs, effective);
    // Explicit spin-delta integrals over all spin orbitals, no block helper.
    for (std::size_t p = 0; p < 4; ++p) {
      for (std::size_t q = 0; q < 4; ++q) {
        C expected{};
        for (std::size_t r = 0; r < 4; ++r) {
          for (std::size_t s = 0; s < 4; ++s) {
            if (p / 2 == q / 2 && r / 2 == s / 2) {
              expected += g.At({p % 2, q % 2, r % 2, s % 2}) * d[s * 4 + r];
            }
            if (p / 2 == r / 2 && s / 2 == q / 2) {
              expected -= g.At({p % 2, r % 2, s % 2, q % 2}) * d[r * 4 + s];
            }
          }
        }
        EXPECT_LT(std::abs(f[p * 4 + q] - expected), 1e-12);
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  const NDArray<const C, 2> conjugated(d, {4, 4}, {4, 1}, 0, true);
  EXPECT_EQ(GHF::Block(conjugated, 1, 0).At({0, 1}), std::conj(d[9]));
  const NDArray<const C, 2> reversed(d, {4, 4}, {-4, 1}, 12);
  EXPECT_EQ(GHF::Block(reversed, 1, 0).At({0, 1}), d[5]);
  context.Close();
  runtime.Shutdown();
}

TEST(HF, GeneralizedClosedShellAndComplexSpinRotatedOpenShell) {
  using C = std::complex<double>;
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  const auto closed = GHF(h2).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(closed.Report().converged);
  EXPECT_NEAR(closed.Report().energy, -1.1167143251757512, 1e-10);
  const auto li =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto uhf = UHF(li).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(uhf.Report().converged);
  std::array<C, 100> density{}, stationary{};
  for (std::size_t p = 0; p < 10; ++p) {
    for (std::size_t q = 0; q < 10; ++q) {
      auto a = uhf.Density(0).At({p % 5, q % 5});
      const auto b = uhf.Density(1).At({p % 5, q % 5});
      stationary[p * 10 + q] = p / 5 == q / 5
                                   ? C(.5 * (a + b))
                                   : C(0, (p / 5 == 0 ? -.5 : .5) * (a - b));
      // Perturb an occupied/virtual pair before the global complex spin
      // rotation.
      const auto c = uhf.Coefficients(0);
      const auto rotated = [&](std::size_t i) {
        return std::cos(.12) * c.At({i, 1}) + std::sin(.12) * c.At({i, 2});
      };
      a +=
          rotated(p % 5) * rotated(q % 5) - c.At({p % 5, 1}) * c.At({q % 5, 1});
      density[p * 10 + q] = p / 5 == q / 5
                                ? C(.5 * (a + b))
                                : C(0, (p / 5 == 0 ? -.5 : .5) * (a - b));
    }
  }
  const auto initial = density;
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    auto method = GHF(li);
    method.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
    const std::array inputs{
        DensityView<C>{method.Frame(), NDArray<const C, 2>(density, {10, 10}),
                       DensitySymmetry::kHermitian}};
    auto wrong = inputs;
    wrong[0].frame = MakeAOFrame(li.View(), AoRepresentation::kSpinor);
    EXPECT_THROW(method.WithInitialDensity(wrong), ArrayError);
    method.WithInitialDensity(inputs);
    density.fill(C{});
    const auto result = method.Run();
    density = initial;
    ASSERT_TRUE(result.Report().converged);
    EXPECT_GT(result.Report().exact_fock_calls, 3U);
    EXPECT_NEAR(result.Report().energy, uhf.Report().energy, 1e-10);
    EXPECT_NEAR(result.Report().electrons, 3, 1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_LT(result.Report().orthogonality_error, 1e-12);
    double coherence = 0;
    for (std::size_t p = 0; p < 10; ++p) {
      for (std::size_t q = 0; q < 10; ++q) {
        const auto a = uhf.Fock(0).At({p % 5, q % 5});
        const auto b = uhf.Fock(1).At({p % 5, q % 5});
        const auto expected = p / 5 == q / 5
                                  ? C(.5 * (a + b))
                                  : C(0, (p / 5 == 0 ? -.5 : .5) * (a - b));
        EXPECT_LT(std::abs(result.Fock().At({p, q}) - expected), 1e-8);
        EXPECT_LT(
            std::abs(result.Density().At({p, q}) - stationary[p * 10 + q]),
            1e-8);
        if (p < 5 && q >= 5) {
          coherence += std::norm(result.Density().At({p, q}));
        }
      }
    }
    EXPECT_GT(coherence, .01);
#ifdef AUTOQC_USE_HDF5
    if (algorithm == JKAlgorithm::kInCore) {
      Runtime runtime;
      ExecutionContext context(runtime);
      {
        ScratchPolicy policy;
        policy.max_files = 2;
        ScratchSession session(context, li.GetAllocator(), ".", "ghf-test",
                               "scf", policy);
        const auto path = SaveSCFCheckpoint(session, result);
        auto resumed_method = GHF(li);
        resumed_method.WithBackend(GtoBackend::kLibcint);
        {
          const auto restart = LoadSCFCheckpoint(resumed_method, path.View());
          resumed_method.WithRestart(restart);
          auto wrong_frame = resumed_method.Frame();
          --wrong_frame.dimension;
          EXPECT_THROW(
              (SCFRestart<C>(li, wrong_frame, resumed_method.Identity(), 1,
                             path.View())),
              ArrayError);
        }
        const auto resumed = resumed_method.Run();
        ASSERT_TRUE(resumed.Report().converged);
        EXPECT_NEAR(resumed.Report().energy, result.Report().energy, 1e-11);
        for (std::size_t p = 0; p < 10; ++p) {
          for (std::size_t q = 0; q < 10; ++q) {
            EXPECT_LT(std::abs(resumed.Density().At({p, q}) -
                               result.Density().At({p, q})),
                      1e-8);
          }
        }
        session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
        session.Finish(true);
      }
      context.Close();
      runtime.Shutdown();
    }
#endif
  }
}

TEST(HF, DiracCoulombStagingUsesFullFinalHamiltonianAndSkipsRestart) {
  using C = std::complex<double>;
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  const auto check = [&]<DiracInteraction interaction>(const Mole& mol) {
    constexpr DiracOptions options{.interaction = interaction};
    DHF<options> method(mol);
    method.WithBackend(GtoBackend::kLibcint);
    const auto reference = method.Run();
    ASSERT_TRUE(reference.Report().converged);
    const auto identity = method.Identity();
    method.WithCoulombStaging();
    EXPECT_EQ(method.Identity(), identity);
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      method.WithJK(algorithm);
      const auto result = method.Run();
      ASSERT_TRUE(result.Report().converged);
      EXPECT_EQ(result.Identity(), reference.Identity());
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-8);
      EXPECT_LE(result.Report().gradient_norm, 1e-7);
      EXPECT_LE(result.Report().orthogonality_error, 1e-9);
      EXPECT_NEAR(result.Report().electrons, double(mol.View().electrons),
                  1e-9);
      EXPECT_EQ(result.Report().dirac_preliminary_stages, 2U);
      EXPECT_GT(result.Report().dirac_preliminary_fock_calls, 0U);
      EXPECT_GT(result.Report().exact_fock_calls, 0U);
      const std::array density{DensityView<C>{result.Frame(), result.Density(),
                                              DensitySymmetry::kHermitian}};
      DHF<options> restart(mol);
      restart.WithBackend(GtoBackend::kLibcint)
          .WithJK(algorithm)
          .WithCoulombStaging()
          .WithInitialDensity(density);
      const auto resumed = restart.Run();
      ASSERT_TRUE(resumed.Report().converged);
      EXPECT_EQ(resumed.Report().dirac_preliminary_stages, 0U);
      EXPECT_EQ(resumed.Report().dirac_preliminary_fock_calls, 0U);
      EXPECT_NEAR(resumed.Report().energy, result.Report().energy, 1e-8);
    }
    method.WithJK(JKAlgorithm::kInCore).WithCoulombStaging(1);
    const auto exhausted = method.Run();
    ASSERT_TRUE(exhausted.Report().converged);
    EXPECT_FALSE(exhausted.Report().dirac_preliminary_converged);
    EXPECT_EQ(exhausted.Report().dirac_preliminary_stages, 2U);
    EXPECT_NEAR(exhausted.Report().energy, reference.Report().energy, 1e-8);
    method.WithCoulombStaging(0);
    EXPECT_EQ(method.Run().Report().dirac_preliminary_stages, 0U);
  };
  check.template operator()<DiracInteraction::kCoulomb>(h2);
  check.template operator()<DiracInteraction::kGaunt>(h2);
  check.template operator()<DiracInteraction::kBreit>(h2);

  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto ne = Mole::Create().Atom("Ne", 0, 0, 0).Basis("sto-3g").Build();
  check.template operator()<DiracInteraction::kCoulomb>(li);
  check.template operator()<DiracInteraction::kCoulomb>(ne);
  const auto reference = DHF(li).WithBackend(GtoBackend::kLibcint).Run();
  const auto optimize = [&](auto optimizer) {
    const auto result = DHF(li)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithCoulombStaging()
                            .RunWithOptimizer(optimizer);
    EXPECT_TRUE(result.Report().converged);
    EXPECT_EQ(result.Report().dirac_preliminary_stages, 2U);
    EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-8);
  };
  optimize(SCFAH{});
  optimize(SCFTRAH{});
  optimize(SCFTRAH::Automatic());
  const auto soscf = DHF(li)
                         .WithBackend(GtoBackend::kLibcint)
                         .WithCoulombStaging()
                         .WithSOSCF()
                         .Run();
  EXPECT_TRUE(soscf.Report().converged);
  EXPECT_EQ(soscf.Report().dirac_preliminary_stages, 2U);
  EXPECT_NEAR(soscf.Report().energy, reference.Report().energy, 1e-8);
}
TEST(HF, DiracSSSSOmissionPropagatesThroughStagingAndOptimizers) {
  using C = std::complex<double>;
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto check = [&]<DiracInteraction interaction>(const Mole& mol,
                                                       double expected_energy) {
    constexpr DiracOptions options{137.03599967994, interaction, false};
    DHF<options> method(mol);
    method.WithBackend(GtoBackend::kLibcint);
    const DHF<DiracOptions{.interaction = interaction}> full(mol);
    EXPECT_NE(method.Identity(), full.Identity());
    EXPECT_EQ(method.Frame(), full.Frame());
    const auto reference = method.Run();
    ASSERT_TRUE(reference.Report().converged);
    // PySCF 2.14, repository STO-3G, with_ssss=False, ssss_approx=None.
    EXPECT_NEAR(reference.Report().energy, expected_energy, 1e-9);
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      method.WithJK(algorithm).WithCoulombStaging();
      const auto verify = [&](const auto& result) {
        ASSERT_TRUE(result.Report().converged);
        EXPECT_EQ(result.Identity(), reference.Identity());
        EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9);
        EXPECT_LE(result.Report().gradient_norm, 1e-7);
        EXPECT_LE(result.Report().orthogonality_error, 1e-9);
        EXPECT_NEAR(result.Report().electrons, double(mol.View().electrons),
                    1e-9);
        EXPECT_EQ(result.Report().dirac_preliminary_stages, 1U);
      };
      verify(method.Run());
      verify(method.RunWithOptimizer(SCFAH{}));
      verify(method.RunWithOptimizer(SCFTRAH{}));
      method.WithSOSCF();
      verify(method.Run());
      method.WithOptions(SCFOptions{});
    }
    const std::array density{DensityView<C>{
        reference.Frame(), reference.Density(), DensitySymmetry::kHermitian}};
    method.WithInitialDensity(density);
    const auto resumed = method.Run();
    EXPECT_TRUE(resumed.Report().converged);
    EXPECT_EQ(resumed.Report().dirac_preliminary_stages, 0U);
    EXPECT_NEAR(resumed.Report().energy, reference.Report().energy, 1e-9);
#ifdef AUTOQC_USE_HDF5
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchPolicy policy;
      policy.max_files = 2;
      ScratchSession session(context, mol.GetAllocator(), ".", "dhf-omit",
                             "scf", policy);
      const auto path = SaveSCFCheckpoint(session, reference);
      DHF<options> restart(mol);
      restart.WithBackend(GtoBackend::kLibcint);
      {
        const auto stored = LoadSCFCheckpoint(restart, path.View());
        restart.WithRestart(stored);
      }
      EXPECT_NEAR(restart.Run().Report().energy, reference.Report().energy,
                  1e-9);
      EXPECT_THROW(LoadSCFCheckpoint(full, path.View()), ArrayError);
      session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
#endif
  };
  const std::array expected{-1.1167276303147982, -1.1167122746040032,
                            -1.1167122746040095};
  check.template operator()<DiracInteraction::kCoulomb>(h2, expected[0]);
  check.template operator()<DiracInteraction::kGaunt>(h2, expected[1]);
  check.template operator()<DiracInteraction::kBreit>(h2, expected[2]);
  check.template operator()<DiracInteraction::kCoulomb>(li, -7.316104581273054);
}

TEST(HF, VisscherSCFUsesCorrectedEnergyAndPreservesVariationalOptimization) {
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  const auto lih = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .Atom("H", 0, 0, 3)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  EXPECT_THROW(DHF(h2).WithVisscherCorrection(), ArrayError);
  const auto check = [&]<DiracInteraction interaction>(const Mole& mol) {
    constexpr DiracOptions dirac{137.03599967994, interaction, false};
    DHF<dirac> method(mol);
    method.WithBackend(GtoBackend::kLibcint);
    const auto reference = method.Run();
    const auto expected =
        reference.Report().energy + method.VisscherCorrection(reference);
    const auto plain_identity = method.Identity();
    method.WithVisscherCorrection();
    EXPECT_NE(method.Identity(), plain_identity);
    const auto verify = [&](const auto& result) {
      ASSERT_TRUE(result.Report().converged);
      EXPECT_TRUE(result.Report().energy_corrected);
      EXPECT_NEAR(result.Report().energy, expected, 1e-8);
      EXPECT_NEAR(result.Report().energy_correction,
                  method.VisscherCorrection(result), 1e-20);
      EXPECT_NEAR(result.Report().VariationalEnergy(),
                  reference.Report().energy, 1e-8);
      EXPECT_LE(result.Report().gradient_norm, 1e-7);
    };
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      method.WithJK(algorithm);
      for (auto kind : {DIISKind::kCDIIS, DIISKind::kEDIIS, DIISKind::kADIIS}) {
        SCFOptions options;
        options.max_cycles = 128;
        options.diis = kind;
        method.WithOptions(options);
        verify(method.Run());
      }
      method.WithOptions(SCFOptions{}).WithCoulombStaging();
      verify(method.Run());
      verify(method.RunWithOptimizer(SCFAH{}));
      verify(method.RunWithOptimizer(SCFTRAH{}));
      method.WithSOSCF();
      verify(method.Run());
      method.WithOptions(SCFOptions{}).WithCoulombStaging(0);
    }
    SCFOptions limited;
    limited.max_cycles = 1;
    method.WithOptions(limited);
    const auto unfinished = method.Run();
    EXPECT_FALSE(unfinished.Report().converged);
    EXPECT_TRUE(unfinished.Report().energy_corrected);
    EXPECT_DOUBLE_EQ(unfinished.Report().energy_correction,
                     method.VisscherCorrection(unfinished));
    method.WithOptions(SCFOptions{});
#ifdef AUTOQC_USE_HDF5
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchPolicy policy;
      policy.max_files = 2;
      ScratchSession session(context, mol.GetAllocator(), ".", "visscher",
                             "scf", policy);
      const auto path = SaveSCFCheckpoint(session, unfinished);
      const auto payload = MoleInput::Payload::Pack(
          mol.View(), mol.GetAllocator(), mol.MaxMemoryBytes());
      const auto specs = SCFCheckpointArrays<std::complex<double>>(
          method.Frame().dimension, 1, payload);
      {
        CheckpointReader reader(context, mol.GetAllocator(), path.View(),
                                std::span(specs).first(14));
        IOPlan<double, 1> io(mol.GetAllocator(), 4096);
        std::array<double, 2> stored{};
        reader.ReadBlockInto("scf_energy_correction", {0},
                             NDArray<double, 1>(stored, {2}), io);
        EXPECT_DOUBLE_EQ(stored[0], unfinished.Report().energy_correction);
        EXPECT_DOUBLE_EQ(stored[1], unfinished.Report().VariationalEnergy());
        reader.Close();
      }
      {
        const auto restart = LoadSCFCheckpoint(method, path.View());
        method.WithRestart(restart);
      }
      verify(method.Run());
      method.WithVisscherCorrection(false);
      EXPECT_THROW(method.Run(), ArrayError);
      EXPECT_THROW(LoadSCFCheckpoint(method, path.View()), std::exception);
      session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
#endif
  };
  check.template operator()<DiracInteraction::kCoulomb>(h2);
  check.template operator()<DiracInteraction::kGaunt>(h2);
  check.template operator()<DiracInteraction::kBreit>(h2);
  check.template operator()<DiracInteraction::kCoulomb>(lih);
  check.template operator()<DiracInteraction::kGaunt>(lih);
  check.template operator()<DiracInteraction::kBreit>(lih);
}

TEST(HF, EnergyCorrectionChangesStoppingWithoutHotAllocation) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  std::array<double, 4> s{1, 0, 0, 1}, h{-1, 0, 0, 1}, d{}, f{}, c{};
  std::array<double, 2> e{}, o{};
  SCFStateView<double> state{frame, 1, d, f, c, e, o};
  const SCFProblemView<double> problem{frame, {s, {2, 2}}, {h, {2, 2}}, 0};
  const std::array filling{SCFOccupation{1, 0, 1}};
  struct Builder {
    std::span<const double> h;
    mutable std::size_t corrections = 0;
    bool varying = true;
    void operator()(SCFStateView<double> current,
                    std::span<double> effective) const {
      std::ranges::copy(h, current.fock.begin());
      std::ranges::copy(h, effective.begin());
    }
    std::optional<double> EnergyCorrection(SCFStateView<double>) const {
      ++corrections;
      return varying ? static_cast<double>(corrections) : 100.;
    }
  } build{h};
  BudgetAllocator budget(SystemAllocator());
  SCFOptions options;
  options.max_cycles = 5;
  SCFWorkspace<double> workspace(2, 1, budget.GetAllocator(), options);
  const auto allocations = budget.Stats().allocations;
  auto report = workspace.Run(problem, filling, state, build);
  EXPECT_FALSE(report.converged);
  EXPECT_EQ(build.corrections, 5U);
  EXPECT_DOUBLE_EQ(report.energy, 4);
  EXPECT_DOUBLE_EQ(report.energy_change, 1);
  EXPECT_DOUBLE_EQ(report.VariationalEnergy(), -1);
  build.varying = false;
  build.corrections = 0;
  report = workspace.Run(problem, filling, state, build);
  EXPECT_TRUE(report.converged);
  EXPECT_DOUBLE_EQ(report.energy, 99);
  EXPECT_DOUBLE_EQ(report.energy_change, 0);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, VisscherCorrectionUsesSmallMullikenPopulationsAndExplicitScratch) {
  using C = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nH S\n.8 1\nHe S\n.5 1\nHe P\n.7 1\nEND", "Visscher",
      allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{1, 0}, CenterBasis{2, 0}};
  // A ghost still carries small-component population; its nuclear charge is
  // irrelevant.
  std::array centers{NuclearCenter{{0, 0, 0}, 1, NuclearModel::kPoint, 0},
                     NuclearCenter{{0, 0, 2}, 0, NuclearModel::kPoint, 0}};
  const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr, allocator);
  const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                                 AOFrameLayout::kRkb, .005);
  ASSERT_EQ(frame.dimension, 20U);
  std::array<C, 400> d{}, s{};
  NDArray<C, 2> density(d, {20, 20}), overlap(s, {20, 20});
  for (std::size_t i = 0; i < 20; ++i) {
    overlap.At({i, i}) = 1;
    density.At({i, i}) = i < 10 ? 100. : static_cast<double>(i - 9);
  }
  density.At({10, 13}) = C(.1, .2);
  density.At({13, 10}) = C(.1, -.2);
  overlap.At({10, 13}) = C(.5, .25);
  overlap.At({13, 10}) = C(.5, -.25);
  std::array<double, 3> charges{0, 0, 71};
  const auto input =
      DensityView<C>{frame, density.AsConst(), DensitySymmetry::kHermitian};
  const auto allocations = budget.Stats().allocations;
  const auto evaluate = [&](DensityView<C> view, NDArray<const C, 2> metric) {
    return DiracVisscherCorrection(mol, view, metric, charges);
  };
  EXPECT_NEAR(evaluate(input, overlap.AsConst()), 3.1 * 52.1 / 2, 1e-13);
  EXPECT_NEAR(charges[0], 3.1, 1e-14);
  EXPECT_NEAR(charges[1], 52.1, 1e-14);
  EXPECT_EQ(charges[2], 71);
  // Logical data identical through a reversed, conjugated backing store.
  std::array<C, 400> reversed{};
  NDArray<const C, 2> strided(reversed, {20, 20}, {-20, 1}, 380, true);
  for (std::size_t i = 0; i < 20; ++i) {
    for (std::size_t j = 0; j < 20; ++j) {
      reversed[(19 - i) * 20 + j] = std::conj(density.At({i, j}));
    }
  }
  EXPECT_DOUBLE_EQ(evaluate({frame, strided}, overlap.AsConst()),
                   evaluate(input, overlap.AsConst()));
  EXPECT_EQ(budget.Stats().allocations, allocations);
  auto bad = input;
  ++bad.frame.dimension;
  EXPECT_THROW(evaluate(bad, overlap.AsConst()), ArrayError);
  EXPECT_THROW(DiracVisscherCorrection(mol, input, overlap.AsConst(),
                                       std::span(charges).first(1)),
               ArrayError);
  EXPECT_THROW(DiracVisscherCorrection(
                   mol, input, overlap.AsConst(),
                   std::span(reinterpret_cast<double*>(d.data()), 2)),
               ArrayError);
  const auto original = density.At({10, 13});
  density.At({10, 13}) = C(9, 9);
  EXPECT_THROW(evaluate(input, overlap.AsConst()), ArrayError);
  density.At({10, 13}) = original;
  density.At({0, 0}) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(evaluate(input, overlap.AsConst()), ArrayError);
  density.At({0, 0}) = 100;
  centers[1].position = {0, 0, 0};
  const auto coincident = mol.WithGeometry(centers, LengthUnit::kBohr);
  const auto same_frame = MakeAOFrame(
      coincident.View(), AoRepresentation::kSpinor, AOFrameLayout::kRkb, .005);
  EXPECT_THROW(
      DiracVisscherCorrection(coincident, {same_frame, density.AsConst()},
                              overlap.AsConst(), charges),
      ArrayError);
  FillInto(density, C{});
  EXPECT_DOUBLE_EQ(
      DiracVisscherCorrection(coincident, {same_frame, density.AsConst()},
                              overlap.AsConst(), charges),
      0);
}

TEST(HF, VisscherPostprocessingPreservesVariationalResultAndChecksIdentity) {
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr DiracOptions options{137.03599967994, interaction, false};
    DHF<options> method(h2);
    method.WithBackend(GtoBackend::kLibcint);
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      method.WithJK(algorithm);
      const auto result = method.Run();
      ASSERT_TRUE(result.Report().converged);
      const auto energy = result.Report().energy;
      const auto fock = result.Fock().At({0, 0});
      const auto correction = method.VisscherCorrection(result);
      EXPECT_GT(correction, 0);
      EXPECT_DOUBLE_EQ(method.VisscherCorrection(result), correction);
      EXPECT_DOUBLE_EQ(result.Report().energy, energy);
      EXPECT_EQ(result.Fock().At({0, 0}), fock);
      const DHF<DiracOptions{.interaction = interaction}> full(h2);
      EXPECT_THROW(full.VisscherCorrection(result), ArrayError);
      auto displaced = h2.WithGeometry(
          std::array{NuclearCenter{{0, 0, 0}, 1, NuclearModel::kPoint, 0},
                     NuclearCenter{{0, 0, 2}, 1, NuclearModel::kPoint, 0}},
          LengthUnit::kBohr);
      DHF<options> wrong(displaced);
      EXPECT_THROW(wrong.VisscherCorrection(result), ArrayError);
    }
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();

  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  DHF<DiracOptions{.with_ssss = false}> method(li);
  method.WithBackend(GtoBackend::kLibcint);
  EXPECT_DOUBLE_EQ(method.VisscherCorrection(method.Run()), 0);
}

TEST(HF, DiracMetricScaleElectronicBranchAndPreparedMemory) {
  using C = std::complex<double>;
  const auto mol =
      Mole::Create().Atom("H", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const std::array filling{SCFOccupation{1, 0, 1}};
  const auto check = [&]<DiracOptions physical>() {
    constexpr auto light_speed = physical.light_speed;

    const double scale = .5 / light_speed, b2 = scale * scale;
    const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                                   AOFrameLayout::kRkb, scale);
    ASSERT_EQ(frame.dimension, 4U);
    std::array<C, 16> s{}, h{}, d{}, f{}, c{};
    std::array<double, 4> e{}, occupation{};
    s[0] = s[5] = 1;
    s[10] = s[15] = b2;
    h[0] = -1.;
    h[5] = .2;
    h[10] = h[15] = -.5;
    h[2] = h[8] = h[7] = h[13] = .5;
    const SCFStateView<C> state{frame, 1, d, f, c, e, occupation};
    const SCFProblemView<C> problem{frame, NDArray<const C, 2>(s, {4, 4}),
                                    NDArray<const C, 2>(h, {4, 4}), 0};
    BudgetAllocator budget(SystemAllocator());
    SCFWorkspace<C> workspace(4, 1, budget.GetAllocator());
    DHF<physical> method(mol);
    const auto build = [&](SCFStateView<C> current, std::span<C> effective) {
      CopyInto(problem.hcore, current.Fock(0));
      std::ranges::copy(current.fock, effective.begin());
    };
    const auto allocated = budget.Stats().allocations;
    const auto report =
        workspace.Run(problem, filling, state, build, false, method);
    ASSERT_TRUE(report.converged);
    EXPECT_EQ(report.rank, 4U);
    EXPECT_EQ(occupation, (std::array<double, 4>{0, 0, 1, 0}));
    EXPECT_NEAR(report.electrons, 1, 1e-12);
    EXPECT_LT(report.orthogonality_error, 1e-12);
    EXPECT_LT(e[1], -light_speed * light_speed);
    EXPECT_GT(e[2], -light_speed * light_speed);
    EXPECT_EQ(budget.Stats().allocations, allocated);
    const auto unshifted = e;
    if (light_speed == 137.03599967994) {
      SCFOptions controls;
      controls.max_cycles = 2;
      controls.level_shift = .4;
      SCFWorkspace<C> shifted(4, 1, budget.GetAllocator(), controls);
      const auto before = budget.Stats().allocations;
      const auto shifted_report =
          shifted.Run(problem, filling, state, build, false, method);
      EXPECT_FALSE(shifted_report.converged);
      for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(e[i], unshifted[i] + (i == 3 ? .4 : 0.), 1e-9);
      }
      EXPECT_EQ(budget.Stats().allocations, before);
    }
    // A change of AO normalization cannot remove physical electronic states.
    // Binary factors make the congruence exact even for the c=100000 probe.
    constexpr double kNormalization = 16777216.;
    constexpr std::array normalization{1 / kNormalization, kNormalization,
                                       1 / kNormalization, kNormalization};
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        s[i * 4 + j] *= normalization[i] * normalization[j];
        h[i * 4 + j] *= normalization[i] * normalization[j];
      }
    }
    const auto before_scaled = budget.Stats().allocations;
    const auto scaled =
        workspace.Run(problem, filling, state, build, false, method);
    ASSERT_TRUE(scaled.converged);
    EXPECT_EQ(scaled.rank, 4U);
    EXPECT_NEAR(scaled.energy, report.energy, 1e-9);
    EXPECT_LT(scaled.orthogonality_error, 1e-12);
    EXPECT_EQ(occupation, (std::array<double, 4>{0, 0, 1, 0}));
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_NEAR(e[i], unshifted[i], 1e-12 * std::max(1., std::abs(e[i])));
    }
    EXPECT_EQ(budget.Stats().allocations, before_scaled);

    // Genuine dependence has no balanced RKB/JK map; refuse before building F.
    s = {};
    s[0] = s[5] = s[1] = s[4] = 1;
    s[10] = s[15] = s[11] = s[14] = b2;
    std::size_t fock_calls = 0;
    const auto rejected_build = [&](SCFStateView<C>, std::span<C>) {
      ++fock_calls;
    };
    const auto saved_density = d, saved_fock = f, saved_coefficients = c;
    EXPECT_THROW(
        workspace.Run(problem, filling, state, rejected_build, false, method),
        ArrayError);
    EXPECT_EQ(fock_calls, 0U);
    EXPECT_EQ(d, saved_density);
    EXPECT_EQ(f, saved_fock);
    EXPECT_EQ(c, saved_coefficients);
    EXPECT_EQ(budget.Stats().allocations, before_scaled);
  };
  check.template operator()<DiracOptions{}>();
  check.template operator()<DiracOptions{.light_speed = 100000.}>();

  EXPECT_THROW(
      RkbSCFOrbitals::ElectronicFirst(std::array{-10., -5., -4., 1.}, 2.),
      ArrayError);
  EXPECT_THROW(
      RkbSCFOrbitals::ElectronicFirst(std::array{-10., -5., 1., 0.}, 2.),
      ArrayError);
  SCFOptions options;
  options.damping = .2;
  EXPECT_THROW(DHF(mol).WithOptions(options), ArrayError);
}

TEST(HF, DiracPhysicalInteractionsDirectInCoreAndElectronicResult) {
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .MaxMemory(32)
                      .Build();
  // Pinned independent PySCF2.14 exact full-Coulomb calculations, Bohr/STO-3G.
  const std::array expected{-1.1167276301590605, -1.1167122744482656,
                            -1.1167122744482674};
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const auto check = [&]<DiracInteraction interaction>() {
      constexpr auto i = static_cast<std::size_t>(interaction);

      SCOPED_TRACE(static_cast<int>(algorithm));
      SCOPED_TRACE(i);
      const auto result = DHF<DiracOptions{.interaction = interaction}>(h2)
                              .WithBackend(GtoBackend::kLibcint)
                              .WithJK(algorithm)
                              .Run();
      ASSERT_TRUE(result.Report().converged);
      EXPECT_NEAR(result.Report().energy, expected[i], 1e-10);
      EXPECT_NEAR(result.Report().electrons, 2, 1e-10);
      EXPECT_LT(result.Report().gradient_norm, 1e-7);
      EXPECT_LT(result.Report().orthogonality_error, 1e-10);
      const auto electronic = ElectronicOrbitals(result);
      EXPECT_EQ(electronic.coefficients.shape()[0], 8U);
      EXPECT_EQ(electronic.coefficients.shape()[1], 4U);
      EXPECT_EQ(electronic.identity, ElectronicOrbitals(result).identity);
      EXPECT_EQ(electronic.hamiltonian, result.Identity());
      for (std::size_t p = 0; p < 8; ++p) {
        for (std::size_t q = 0; q < 8; ++q) {
          std::complex<double> reconstructed{};
          for (std::size_t a = 0; a < 4; ++a) {
            reconstructed += electronic.coefficients.At({p, a}) *
                             electronic.occupations[a] *
                             std::conj(electronic.coefficients.At({q, a}));
          }
          EXPECT_NEAR(std::abs(reconstructed - result.Density().At({p, q})), 0,
                      1e-12);
        }
      }
    };
    check.template operator()<DiracInteraction::kCoulomb>();
    check.template operator()<DiracInteraction::kGaunt>();
    check.template operator()<DiracInteraction::kBreit>();
  }
  const auto li =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto odd = DHF(li).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(odd.Report().converged);
  EXPECT_NEAR(odd.Report().energy, -7.316104565431134, 1e-9);
  const auto ne =
      Mole::Create().Atom("Ne", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto filled = DHF(ne).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(filled.Report().converged);
  EXPECT_NEAR(filled.Report().energy, -126.71451498753025, 1e-9);
  for (auto value : ElectronicOrbitals(filled).occupations) {
    EXPECT_EQ(value, 1);
  }
}

#ifdef AUTOQC_USE_HDF5
TEST(HF, DiracCheckpointRebuildsPhysicalFockAndRejectsChangedHamiltonian) {
  const auto mol =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  SCFOptions options;
  options.max_cycles = 2;
  const auto interrupted =
      DHF(mol).WithBackend(GtoBackend::kLibcint).WithOptions(options).Run();
  ASSERT_FALSE(interrupted.Report().converged);
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    ScratchPolicy policy;
    policy.max_files = 2;
    ScratchSession session(context, mol.GetAllocator(), ".", "dhf-test", "scf",
                           policy);
    const auto path = SaveSCFCheckpoint(session, interrupted);
    DHF method(mol);
    method.WithBackend(GtoBackend::kLibcint);
    {
      const auto restart = LoadSCFCheckpoint(method, path.View());
      method.WithRestart(restart);
      const auto reject = [&]<DiracOptions physical>() {
        DHF<physical> changed(mol);
        EXPECT_THROW(LoadSCFCheckpoint(changed, path.View()), ArrayError);
        EXPECT_THROW(changed.WithRestart(restart), ArrayError);
      };
      reject.template
      operator()<DiracOptions{.interaction = DiracInteraction::kGaunt}>();
      reject.template operator()<DiracOptions{.with_ssss = false}>();
      reject.template operator()<DiracOptions{.light_speed = 200}>();
      reject.template
      operator()<DiracOptions{.interaction = DiracInteraction::kBreit}>();
    }
    const auto result = method.Run();
    ASSERT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, -7.316104565431134, 1e-9);
    EXPECT_GT(result.Report().exact_fock_calls, 1U);
    session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
}
#endif

#ifdef AUTOQC_USE_HDF5
TEST(HF, CheckpointRestartsInterruptedCalculationAndRejectsWrongDefinition) {
  const auto molecule = Mole::Create()
                            .Atom("Li", 0, 0, 0)
                            .Bohr()
                            .Basis("sto-3g")
                            .MaxMemory(32)
                            .Build();
  const auto check = [&](auto make_method, const char* label) {
    SCOPED_TRACE(label);
    SCFOptions options;
    options.max_cycles = 2;
    const auto interrupted = make_method(molecule)
                                 .WithBackend(GtoBackend::kLibcint)
                                 .WithOptions(options)
                                 .Run();
    ASSERT_FALSE(interrupted.Report().converged);
    const auto uninterrupted =
        make_method(molecule).WithBackend(GtoBackend::kLibcint).Run();
    ASSERT_TRUE(uninterrupted.Report().converged);
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchPolicy policy;
      policy.max_files = 2;
      ScratchSession session(context, molecule.GetAllocator(), ".", "hf-test",
                             "scf", policy);
      const auto path = SaveSCFCheckpoint(session, interrupted);
      EXPECT_TRUE(path.View().ends_with(".chk"));
      auto method = make_method(molecule);
      method.WithBackend(GtoBackend::kLibcint);
      {
        const auto restart = LoadSCFCheckpoint(method, path.View());
        method.WithRestart(restart);
        EXPECT_THROW(RHF(molecule).WithRestart(restart), ArrayError);
        EXPECT_THROW(make_method(molecule).WithSpin(-1).WithRestart(restart),
                     ArrayError);
        auto changed = make_method(molecule);
        changed.WithRestart(restart).WithSpin(-1);
        EXPECT_THROW(changed.Run(), ArrayError);
      }
      // The method owns its initial density after the read object is destroyed.
      const auto resumed = method.Run();
      EXPECT_TRUE(resumed.Report().converged);
      EXPECT_GE(resumed.Report().exact_fock_calls, 3U);
      EXPECT_NEAR(resumed.Report().energy, uninterrupted.Report().energy,
                  1e-11);
      for (std::size_t h = 0; h < 2; ++h) {
        for (std::size_t p = 0; p < resumed.Frame().dimension; ++p) {
          for (std::size_t q = 0; q < resumed.Frame().dimension; ++q) {
            EXPECT_NEAR(resumed.Density(h).At({p, q}),
                        uninterrupted.Density(h).At({p, q}), 1e-8);
            EXPECT_NEAR(resumed.Fock(h).At({p, q}),
                        uninterrupted.Fock(h).At({p, q}), 1e-8);
          }
        }
      }
      const auto moved =
          Mole::Create().Atom("Li", 0, 0, .1).Bohr().Basis("sto-3g").Build();
      EXPECT_THROW(LoadSCFCheckpoint(make_method(moved), path.View()),
                   ArrayError);
      const auto smaller = Mole::Create()
                               .Atom("Li", 0, 0, 0)
                               .Bohr()
                               .Basis("sto-3g")
                               .MaxMemory(16)
                               .Build();
      EXPECT_NO_THROW(LoadSCFCheckpoint(make_method(smaller), path.View()));
      session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  };
  check([](const Mole& mol) { return UHF(mol); }, "UHF");
  check([](const Mole& mol) { return ROHF(mol); }, "ROHF");
}
#endif

TEST(HF, FockControlsMatchOneStepOperatorsAndReusePreparedStorage) {
  const auto check = []<class T>() {
    const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
    const auto value = [](double real, double imaginary) -> T {
      if constexpr (std::is_same_v<T, double>) {
        (void)imaginary;
        return real;
      } else {
        return {real, imaginary};
      }
    };
    std::array<T, 4> s{1, 0, 0, 2}, h{-1, 0, 0, .4};
    const auto v1 = value(.2, .1), v2 = value(-.17, .09);
    const std::array<T, 4> f1{-.7, v1, ArrayConjugate(v1), .8};
    const std::array<T, 4> f2{-.5, v2, ArrayConjugate(v2), .7};
    std::array<T, 4> d{}, f{}, c{};
    std::array<double, 2> e{}, occupations{};
    const SCFStateView<T> state{frame, 1, d, f, c, e, occupations};
    const SCFProblemView<T> problem{frame, {s, {2, 2}}, {h, {2, 2}}, 0};
    const std::array filling{SCFOccupation{1, 0, 1}};
    BudgetAllocator budget(SystemAllocator());
    SCFOptions options;
    options.max_cycles = 2;
    options.level_shift = .3;
    SCFWorkspace<T> shifted(2, 1, budget.GetAllocator(), options);
    const SCFWorkspace<T> plain(2, 1, budget.GetAllocator());
    EXPECT_EQ(shifted.Bytes(), plain.Bytes());
    const auto eigencheck = [&](const std::array<T, 4>& expected) {
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          T residual{};
          for (std::size_t k = 0; k < 2; ++k) {
            residual +=
                (expected[2 * i + k] - s[2 * i + k] * e[j]) * c[2 * k + j];
          }
          EXPECT_LT(std::abs(residual), 1e-12);
        }
      }
    };
    const auto constant = [&](SCFStateView<T> current, std::span<T> effective) {
      std::ranges::copy(f1, current.fock.begin());
      std::ranges::copy(f1, effective.begin());
    };
    const auto allocated = budget.Stats().allocations;
    EXPECT_FALSE(shifted.Run(problem, filling, state, constant).converged);
    auto expected = f1;
    expected[3] += .6;  // Delta*S*Cvirt*Cvirt^H*S, S_11=2.
    eigencheck(expected);
    EXPECT_EQ(f, f1);
    EXPECT_EQ(budget.Stats().allocations, allocated);
    options.level_shift = 0;
    options.fock_damping = .4;
    options.max_cycles = 3;
    options.mixing.history = 1;  // minimum_history=2 disables extrapolation.
    SCFWorkspace<T> damped(2, 1, budget.GetAllocator(), options);
    auto without_damping = options;
    without_damping.fock_damping = 0;
    const SCFWorkspace<T> undamped(2, 1, budget.GetAllocator(),
                                   without_damping);
    EXPECT_GE(damped.Bytes() - undamped.Bytes(), 4 * sizeof(T));
    EXPECT_THROW(SCFWorkspace<T>(2, 1, budget.GetAllocator(), options,
                                 damped.Bytes() - 1),
                 ArrayError);
    const auto before = budget.Stats().allocations;
    for (int repeat = 0; repeat < 2; ++repeat) {
      std::size_t calls = 0;
      const auto build = [&](SCFStateView<T> current, std::span<T> effective) {
        const auto& next = calls++ == 0 ? f1 : f2;
        std::ranges::copy(next, current.fock.begin());
        std::ranges::copy(next, effective.begin());
      };
      const auto report = damped.Run(problem, filling, state, build);
      EXPECT_FALSE(report.converged);
      EXPECT_EQ(calls, 3U);
      for (std::size_t i = 0; i < 4; ++i) {
        expected[i] = .6 * f2[i] + .4 * f1[i];
      }
      eigencheck(expected);
      EXPECT_EQ(f, f2);
      EXPECT_EQ(budget.Stats().allocations, before);
    }
  };
  check.operator()<double>();
  check.operator()<std::complex<double>>();
  SCFOptions invalid;
  invalid.fock_damping = 1;
  EXPECT_THROW(invalid.Validate(), ArrayError);
  invalid.fock_damping = 0;
  invalid.level_shift = -1;
  EXPECT_THROW(invalid.Validate(), ArrayError);
  invalid.level_shift = std::numeric_limits<double>::infinity();
  EXPECT_THROW(invalid.Validate(), ArrayError);
}

TEST(HF, ROHFLevelShiftRespectsClosedOpenVirtualAndSpinExchange) {
  const auto mol =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const ROHF orbitals(mol);
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 9> s{1, 0, 0, 0, 1, 0, 0, 0, 1},
      h{-2, 0, 0, 0, -1, 0, 0, 0, .5};
  std::array<double, 18> d{}, f{}, c{};
  std::array<double, 6> e{}, occ{};
  std::array<double, 36> scratch{};
  const SCFStateView<double> state{frame, 2, d, f, c, e, occ};
  const SCFProblemView<double> problem{frame, {s, {3, 3}}, {h, {3, 3}}, 0};
  SCFOptions options;
  options.level_shift = .4;
  options.max_cycles = 2;
  BudgetAllocator budget(SystemAllocator());
  SCFWorkspace<double> workspace(3, 2, budget.GetAllocator(), options);
  const auto before = budget.Stats().allocations;
  for (int spin : {1, -1}) {
    const auto filling = ROHF::Filling(3, spin);
    const auto build = [&](SCFStateView<double> current,
                           std::span<double> effective) {
      CopyInto(problem.hcore, current.Fock(0));
      CopyInto(problem.hcore, current.Fock(1));
      ROHF::EffectiveFockInto(problem, current, filling, scratch, effective);
    };
    EXPECT_FALSE(workspace.Run(problem, filling, state, build, false, orbitals)
                     .converged);
    const std::array expected{-2., -.8, .9};
    for (std::size_t i = 0; i < 6; ++i) {
      EXPECT_NEAR(e[i], expected[i % 3], 1e-12);
    }
    EXPECT_EQ(budget.Stats().allocations, before);
  }
}

TEST(HF, AllMethodsAcceptFockControlsAndReturnUnmodifiedPhysicalSolutions) {
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .MaxMemory(64)
                      .Build();
  const auto li = Mole::Create()
                      .Atom("Li", 0, 0, 0)
                      .Bohr()
                      .Basis("sto-3g")
                      .MaxMemory(64)
                      .Build();
  const auto check = [&](auto factory, const Mole& molecule) {
    const auto reference =
        factory(molecule).WithBackend(GtoBackend::kLibcint).Run();
    SCFOptions options;
    options.max_cycles = 128;
    options.fock_damping = .25;
    options.level_shift = .2;
    const auto result = factory(molecule)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithOptions(options)
                            .Run();
    ASSERT_TRUE(reference.Report().converged);
    ASSERT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9);
    EXPECT_LT(result.Report().gradient_norm, options.gradient_tolerance);
    EXPECT_LT(result.Report().orthogonality_error, 1e-9);
    for (std::size_t h = 0; h < result.Channels(); ++h) {
      for (std::size_t i = 0; i < result.Energies(h).size(); ++i) {
        EXPECT_NEAR(result.Energies(h)[i], reference.Energies(h)[i], 1e-6);
      }
    }
  };
  check([](const Mole& mol) { return RHF(mol); }, h2);
  check([](const Mole& mol) { return UHF(mol); }, li);
  check([](const Mole& mol) { return ROHF(mol); }, li);
  check([](const Mole& mol) { return GHF(mol); }, li);
  check([](const Mole& mol) { return DHF(mol); }, li);
  const auto check_magnetic = [&]<DiracInteraction interaction>() {
    const auto reference = DHF<DiracOptions{.interaction = interaction}>(h2)
                               .WithBackend(GtoBackend::kLibcint)
                               .Run();
    SCFOptions options;
    options.max_cycles = 128;
    options.fock_damping = .25;
    options.level_shift = .2;
    const auto result = DHF<DiracOptions{.interaction = interaction}>(h2)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithOptions(options)
                            .Run();
    ASSERT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9);
    for (std::size_t i = 0; i < result.Energies().size(); ++i) {
      EXPECT_NEAR(result.Energies()[i], reference.Energies()[i], 1e-6);
    }
  };
  check_magnetic.template operator()<DiracInteraction::kGaunt>();
  check_magnetic.template operator()<DiracInteraction::kBreit>();
}

TEST(HF, ScalarX2CRankReductionReturnsConsistentMetricWithoutAllocation) {
  const auto view = [](auto& a) { return NDArray<double, 2>(a, {2, 2}); };
  std::array<double, 4> s{1, 0, 0, 0}, t{.5, 0, 0, .3}, v{-.7, 0, 0, -.9},
      w{-.1, 0, 0, -.3};
  std::array<double, 4> h{}, retained{};
  BudgetAllocator budget(SystemAllocator());
  SFX2CWorkspace workspace(2, budget.GetAllocator());
  const auto allocations = budget.Stats().allocations;
  EXPECT_THROW(
      workspace.Compute(view(s).AsConst(), view(t).AsConst(), view(v).AsConst(),
                        view(w).AsConst(), view(h), 10),
      ArrayError);
  const auto report =
      workspace.Compute(view(s).AsConst(), view(t).AsConst(), view(v).AsConst(),
                        view(w).AsConst(), view(h), 10, 1e-10, view(retained));
  EXPECT_EQ(report.large_rank, 1U);
  EXPECT_EQ(report.small_rank, 2U);
  const double expected = -.7 + 200. / (199.4 + std::hypot(199.4, 20.));
  EXPECT_NEAR(h[0], expected, 1e-12);
  for (std::size_t i = 1; i < 4; ++i) {
    EXPECT_NEAR(h[i], 0., 1e-12);
  }
  EXPECT_NEAR(retained[0], 1., 1e-12);
  for (std::size_t i = 1; i < 4; ++i) {
    EXPECT_NEAR(retained[i], 0., 1e-12);
  }
  s[3] = 1;
  t[3] = 0;
  v[3] = .3;
  w[3] = 0;
  const auto other =
      workspace.Compute(view(s).AsConst(), view(t).AsConst(), view(v).AsConst(),
                        view(w).AsConst(), view(h), 10, 1e-10, view(retained));
  EXPECT_EQ(other.large_rank, 2U);
  EXPECT_EQ(other.small_rank, 1U);
  EXPECT_NEAR(h[0], expected, 1e-12);
  EXPECT_NEAR(h[3], .3, 1e-12);
  EXPECT_EQ(retained, s);
  const auto old_h = h, old_s = retained;
  s[3] = -1;
  EXPECT_THROW(
      workspace.Compute(view(s).AsConst(), view(t).AsConst(), view(v).AsConst(),
                        view(w).AsConst(), view(h), 10, 1e-10, view(retained)),
      ArrayError);
  EXPECT_EQ(h, old_h);
  EXPECT_EQ(retained, old_s);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, ScalarX2CDuplicateBasisProducesPhysicalRetainedSCFSpace) {
  auto basis = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n1 1 1\nEND",
                                      "x2c-duplicate", SystemAllocator());
  auto single = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n1 1\nEND",
                                       "x2c-single", SystemAllocator());
  ASSERT_TRUE(basis);
  ASSERT_TRUE(single);
  const auto mol =
      Mole::Create().Atom("He", 0, 0, 0).Basis(basis.Value().View()).Build();
  const auto independent =
      Mole::Create().Atom("He", 0, 0, 0).Basis(single.Value().View()).Build();
  SFX2C1e<X2COneBodyOptions{.uncontract = false}> policy;
  const auto reference = RHF(independent)
                             .WithBackend(GtoBackend::kLibcint)
                             .WithInitialGuess(InitialGuessKind::kCore)
                             .Run(policy);
  const auto check = [&](auto&& method) {
    const auto result = method.WithBackend(GtoBackend::kLibcint)
                            .WithInitialGuess(InitialGuessKind::kCore)
                            .Run(policy);
    EXPECT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-10);
    EXPECT_NEAR(result.Report().electrons, 2., 1e-10);
    EXPECT_LT(result.Report().orthogonality_error, 1e-10);
  };
  check(RHF(mol));
  check(UHF(mol));
  check(ROHF(mol));
  check(GHF(mol));
  auto near =
      BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n1 1 0\n1.000001 0 1\nEND",
                             "x2c-near", SystemAllocator());
  ASSERT_TRUE(near);
  const auto primitive =
      Mole::Create().Atom("He", 0, 0, 0).Basis(near.Value().View()).Build();
  SFX2C1e<> primitive_policy;
  primitive_policy.metric_cutoff = 1e-10;
  EXPECT_THROW(RHF(primitive)
                   .WithBackend(GtoBackend::kLibcint)
                   .WithInitialGuess(InitialGuessKind::kCore)
                   .Run(primitive_policy),
               ArrayError);
}

TEST(HF, ScalarX2CPreparedAnalyticLimitsAndFailureAtomicity) {
  std::array<double, 1> s{2.}, t{3.}, v{0.}, w{0.}, out{-99.};
  const auto view = [](auto& data) { return NDArray<double, 2>(data, {1, 1}); };
  BudgetAllocator budget(SystemAllocator());
  {
    SFX2CWorkspace workspace(1, budget.GetAllocator());
    const auto allocations = budget.Stats().allocations;
    for (double c : {10., 137.03599967994, 1000., 100000.}) {
      workspace.Compute(view(s).AsConst(), view(t).AsConst(), view(v).AsConst(),
                        view(w).AsConst(), view(out), c);
      const auto energy =
          (2 * t[0] / s[0]) / (std::sqrt(1 + 2 * t[0] / (s[0] * c * c)) + 1);
      EXPECT_NEAR(out[0], energy * s[0], 3e-13);
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
    const auto preserved = out;
    s[0] = 0;
    EXPECT_THROW(
        workspace.Compute(view(s).AsConst(), view(t).AsConst(),
                          view(v).AsConst(), view(w).AsConst(), view(out)),
        ArrayError);
    EXPECT_EQ(out, preserved);
    s[0] = 2;
    EXPECT_THROW(
        workspace.Compute(view(s).AsConst(), view(t).AsConst(),
                          view(v).AsConst(), view(w).AsConst(), view(s)),
        ArrayError);
    EXPECT_EQ(s[0], 2.);
    EXPECT_THROW(
        workspace.Compute(view(s).AsConst(), view(t).AsConst(),
                          view(v).AsConst(), view(w).AsConst(), view(out), 0),
        ArrayError);
    EXPECT_EQ(out, preserved);
    EXPECT_THROW(
        (SFX2CWorkspace(1, budget.GetAllocator(), workspace.Bytes() - 1)),
        ArrayError);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  SFX2CWorkspace empty(0, budget.GetAllocator());
  NDArray<double, 2> zero(std::span<double>{}, {0, 0});
  EXPECT_NO_THROW(empty.Compute(zero.AsConst(), zero.AsConst(), zero.AsConst(),
                                zero.AsConst(), zero));
}

TEST(HF, X2CHermitianCheckUsesWholeMatrixScale) {
  using C = std::complex<double>;
  const std::array<C, 4> s{1., 0., 0., 1.}, t{1., 0., 0., 1.},
      v{-2., 0., 0., -3.};
  std::array<C, 4> w{-1e6, C{0, 3e-10}, 0., -2e6}, output{};
  const auto matrix = [](auto& values) {
    return NDArray<const C, 2>(values, {2, 2});
  };
  BudgetAllocator budget(SystemAllocator());
  X2CWorkspace<C> workspace(2, budget.GetAllocator());
  const auto allocations = budget.Stats().allocations;
  const NDArray<C, 2> target(output, {2, 2});
  EXPECT_NO_THROW(
      workspace.Compute(matrix(s), matrix(t), matrix(v), matrix(w), target));
  const auto preserved = output;
  w[1] = C{0, .1};
  EXPECT_THROW(
      workspace.Compute(matrix(s), matrix(t), matrix(v), matrix(w), target),
      ArrayError);
  EXPECT_EQ(output, preserved);
  w[1] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(
      workspace.Compute(matrix(s), matrix(t), matrix(v), matrix(w), target),
      ArrayError);
  EXPECT_EQ(output, preserved);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, ScalarX2CCovarianceStridesAndNonHermitianRejection) {
  constexpr double c = 137.03599967994;
  const std::array<double, 4> transform{1., .3, -.4, 1.2};
  const std::array<double, 2> sd{1., 2.}, td{.7, 1.3}, vd{-2., -4.},
      wd{-.9, -3.};
  const auto congruence = [&](auto diagonal) {
    std::array<double, 4> result{};
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        for (std::size_t k = 0; k < 2; ++k) {
          result[i * 2 + j] +=
              transform[k * 2 + i] * diagonal[k] * transform[k * 2 + j];
        }
      }
    }
    return result;
  };
  auto s = congruence(sd), t = congruence(td), v = congruence(vd),
       w = congruence(wd);
  std::array<double, 2> energies;
  for (std::size_t i = 0; i < 2; ++i) {
    const double a = vd[i] / sd[i], d = wd[i] / (2 * td[i]) - 2 * c * c;
    const double b = 2 * c * td[i] / std::sqrt(2 * td[i] * sd[i]);
    energies[i] = sd[i] * (a + 2 * b * b / (std::hypot(a - d, 2 * b) + a - d));
  }
  const auto expected = congruence(energies);
  std::array<double, 8> out;
  out.fill(-99.);
  NDArray<double, 2> output(out, {2, 2}, {4, 1});
  output = output.SliceAxis(0, NDArraySlice::Range({}, {}, -1));
  const auto matrix = [](auto& data) {
    return NDArray<const double, 2>(data, {2, 2});
  };
  BudgetAllocator budget(SystemAllocator());
  SFX2CWorkspace workspace(2, budget.GetAllocator());
  const auto allocated = budget.Stats().allocations;
  for (int i = 0; i < 2; ++i) {
    workspace.Compute(matrix(s), matrix(t), matrix(v), matrix(w), output);
    for (std::size_t j = 0; j < 4; ++j) {
      EXPECT_NEAR(output.At({j / 2, j % 2}), expected[j], 2e-12);
    }
  }
  const auto reverse = [&](auto& data) {
    return matrix(data)
        .SliceAxis(0, NDArraySlice::Range({}, {}, -1))
        .SliceAxis(1, NDArraySlice::Range({}, {}, -1));
  };
  workspace.Compute(reverse(s), reverse(t), reverse(v), reverse(w), output);
  for (std::size_t j = 0; j < 4; ++j) {
    EXPECT_NEAR(output.At({j / 2, j % 2}), expected[3 - j], 2e-12);
  }
  EXPECT_EQ(budget.Stats().allocations, allocated);
  EXPECT_EQ(out[2], -99.);
  EXPECT_EQ(out[6], -99.);
  const auto preserved = out;
  v[1] += .1;
  EXPECT_THROW(
      workspace.Compute(matrix(s), matrix(t), matrix(v), matrix(w), output),
      ArrayError);
  EXPECT_EQ(out, preserved);
  v[1] -= .1;
  w[3] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(
      workspace.Compute(matrix(s), matrix(t), matrix(v), matrix(w), output),
      ArrayError);
  EXPECT_EQ(out, preserved);
}

#ifdef AUTOQC_USE_LIBCINT
TEST(HF, ScalarX2CComposesWithAllSpatialMethodsAndPreservesOverlap) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0., 0., 0.)
                            .Atom("H", 0., 0., 1.4)
                            .Basis("sto-3g")
                            .Bohr()
                            .Build();
  const auto nr = RHF(molecule).WithBackend(GtoBackend::kLibcint).Run();
  const SFX2C1e hamiltonian;
  const auto check = [&](auto& method) {
    const auto result =
        method.WithBackend(GtoBackend::kLibcint).Run(hamiltonian);
    EXPECT_TRUE(result.Report().converged);
    EXPECT_LT(result.Report().energy, nr.Report().energy);
    const auto n = nr.Frame().dimension;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        EXPECT_NEAR(std::real(result.Overlap().At({i, j})),
                    nr.Overlap().At({i, j}), 2e-12);
      }
    }
    EXPECT_EQ(result.Identity(), hamiltonian.Identity(method.Identity()));
    EXPECT_NE(result.Identity(), method.Identity());
  };
  RHF rhf(molecule);
  UHF uhf(molecule);
  ROHF rohf(molecule);
  GHF ghf(molecule);
  check(rhf);
  check(uhf);
  check(rohf);
  check(ghf);
  SFX2C1e<X2COneBodyOptions{.uncontract = false}> contracted;
  const auto dc = rhf.Run(contracted);
  EXPECT_TRUE(dc.Report().converged);
  EXPECT_NE(dc.Identity(), hamiltonian.Identity(rhf.Identity()));
  const SFX2C1e<X2COneBodyOptions{.light_speed = 1000}> nonrelativistic;
  const auto limit = rhf.Run(nonrelativistic);
  EXPECT_LT(std::abs(limit.Report().energy - nr.Report().energy), 1e-6);
}
TEST(HF,
     ScalarX2CDecontractionPreservesGeneralContractionsAndDuplicatePrimitives) {
  BudgetAllocator budget(SystemAllocator());
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nH S\n2 .7 .2\n.5 .4 -.3\n.5 .1 .8\nEND\n", "x2c-test",
      budget.GetAllocator());
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  const std::array assignment{CenterBasis{1, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 1, NuclearModel::kPoint, 0}};
  const Mole molecule(assignment, bases, centers, 0, LengthUnit::kBohr,
                      budget.GetAllocator());
  std::array<double, 4> s{}, h{}, scratch{}, reference{};
  NDArray<double, 2> overlap(s, {2, 2}), hcore(h, {2, 2}),
      work(scratch, {2, 2}), ref(reference, {2, 2});
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpherical);
  const auto allocated = budget.Stats().live_bytes;
  SFX2C1e{}.Into(molecule.View(), request, overlap, hcore, work,
                 budget.GetAllocator(), context, 1000000);
  EXPECT_EQ(budget.Stats().live_bytes, allocated);
  const GtoPlan plan(request, molecule.View(), GtoSymmetry::kS1,
                     budget.GetAllocator());
  plan.Into(molecule.View(), ref.AsDynamic(), budget.GetAllocator(), context);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(s[i], reference[i], 2e-12);
    EXPECT_TRUE(std::isfinite(h[i]));
  }
  EXPECT_NEAR(h[1], h[2], 1e-12);
  context.Close();
  runtime.Shutdown();
}

TEST(HF, ScalarX2COneBodyRejectsInvalidResourcesAndBackendBeforePublication) {
  const auto molecule =
      Mole::Create().Atom("H", 0, 0, 0).Basis("sto-3g").Build();
  std::array<double, 1> s{-91.}, h{-92.}, scratch{};
  NDArray<double, 2> overlap(s, {1, 1}), hcore(h, {1, 1}),
      work(scratch, {1, 1});
  Runtime runtime;
  ExecutionContext context(runtime);
  BudgetAllocator budget(SystemAllocator());
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpherical);
  const SFX2C1e builder;
  EXPECT_THROW(builder.Into(molecule.View(), request, overlap, hcore, work,
                            budget.GetAllocator(), context, 16),
               std::bad_alloc);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  EXPECT_EQ(s[0], -91.);
  EXPECT_EQ(h[0], -92.);
  auto mutable_policy = builder;
  const NDArray<double, 2> alias(std::span(&mutable_policy.metric_cutoff, 1),
                                 {1, 1});
  EXPECT_THROW(mutable_policy.Into(molecule.View(), request, alias, hcore, work,
                                   budget.GetAllocator(), context, 1000000),
               ArrayError);
  EXPECT_EQ(decltype(mutable_policy)::kLightSpeed,
            decltype(builder)::kLightSpeed);
  request.backend = GtoBackend::kMd;
  EXPECT_THROW(builder.Into(molecule.View(), request, overlap, hcore, work,
                            budget.GetAllocator(), context, 1000000),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  EXPECT_EQ(s[0], -91.);
  EXPECT_EQ(h[0], -92.);
  request.backend = GtoBackend::kLibcint;
  request.op = GtoOperator::kScalarPNuclearP;
  const std::array inputs{molecule.View()};
  EXPECT_EQ(GtoRank(request.op), 2U);
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kNative);
  request.representation = AoRepresentation::kSpinor;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
  context.Close();
  runtime.Shutdown();
}
#ifdef AUTOQC_USE_HDF5
TEST(HF, ScalarX2CCheckpointPreservesHamiltonianIdentity) {
  const auto molecule =
      Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const SFX2C1e builder;
  SCFOptions options;
  options.max_cycles = 2;
  const auto interrupted = UHF(molecule)
                               .WithBackend(GtoBackend::kLibcint)
                               .WithOptions(options)
                               .Run(builder);
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    ScratchPolicy policy;
    policy.max_files = 2;
    ScratchSession session(context, molecule.GetAllocator(), ".", "x2c-test",
                           "scf", policy);
    const auto path = SaveSCFCheckpoint(session, interrupted);
    UHF method(molecule);
    method.WithBackend(GtoBackend::kLibcint);
    {
      const auto restart =
          LoadSCFCheckpoint(method, path.View(), 4096, builder);
      EXPECT_THROW(method.WithRestart(restart), ArrayError);
      method.WithRestart(restart, builder);
      EXPECT_THROW(method.Run(), ArrayError);
      const SFX2C1e<X2COneBodyOptions{.uncontract = false}> changed;
      EXPECT_THROW(method.Run(changed), ArrayError);
      const SFX2C1e<X2COneBodyOptions{.light_speed = 200}> changed_speed;
      EXPECT_THROW(LoadSCFCheckpoint(method, path.View(), 4096, changed_speed),
                   ArrayError);
    }
    const auto resumed = method.Run(builder);
    const auto fresh =
        UHF(molecule).WithBackend(GtoBackend::kLibcint).Run(builder);
    EXPECT_TRUE(resumed.Report().converged);
    EXPECT_NEAR(resumed.Report().energy, fresh.Report().energy, 1e-10);
    session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
}
#endif
#endif

#ifdef AUTOQC_USE_LIBCINT
TEST(HF, EnergyDIISUsesPhysicalChannelsAndFreshFinalFock) {
  const auto molecule =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  const auto check = [&](auto make, const Mole& mol) {
    const auto reference = make(mol).WithBackend(GtoBackend::kLibcint).Run();
    for (auto kind : {DIISKind::kEDIIS, DIISKind::kADIIS}) {
      SCFOptions options;
      options.max_cycles = 128;
      options.diis = kind;
      // The mixed GHF guess is already below 1e-3; still exercise an energy
      // step.
      options.diis_switch_gradient = 1e-4;
      std::size_t calls = 0;
      auto decline = [&](NDArray<const double, 1>, NDArray<const double, 2>,
                         NDArray<double, 1>, SimplexOptions) {
        ++calls;
        return false;
      };
      const auto result = make(mol)
                              .WithBackend(GtoBackend::kLibcint)
                              .WithOptions(options)
                              .RunWithMixingOptimizer(decline);
      ASSERT_TRUE(result.Report().converged);
      EXPECT_GE(calls, result.Report().energy_diis_steps);
      EXPECT_EQ(result.Report().simplex_fallback_steps,
                result.Report().energy_diis_steps);
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 2e-9);
      EXPECT_EQ(result.Report().diis_switches, 1U);
      EXPECT_EQ(result.Report().diis_kind, DIISKind::kCDIIS);
      EXPECT_LE(result.Report().diis_switch_cycle, result.Report().iterations);
      if (mol.NumAOs(AoRepresentation::kSpherical) > 2) {
        EXPECT_GT(result.Report().energy_diis_steps, 0U);
      }
      EXPECT_EQ(result.Report().simplex_partial_steps, 0U);
      for (std::size_t channel = 0; channel < result.Channels(); ++channel) {
        const auto f = result.Fock(channel), old = reference.Fock(channel);
        for (std::size_t j = 0; j < f.Size(); ++j) {
          EXPECT_LT(std::abs(f.Read(f.LinearOffset(j)) -
                             old.Read(old.LinearOffset(j))),
                    2e-6);
        }
      }
    }
  };
  check([](const Mole& m) { return RHF(m); }, h2);
  check([](const Mole& m) { return UHF(m); }, molecule);
  check([](const Mole& m) { return ROHF(m); }, molecule);
  check([](const Mole& m) { return GHF(m); }, molecule);
  check([](const Mole& m) { return DHF(m); }, molecule);
}
#endif

TEST(HF, EnergyDIISRunResetsHistoryAndUsesOnlyPreparedMemory) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  std::array<double, 4> s{1., 0., 0., 1.}, h{-1., .2, .2, .5}, d{}, f{}, c{};
  std::array<double, 2> eps{}, occ{};
  const SCFProblemView<double> problem{frame, {s, {2, 2}}, {h, {2, 2}}, 0.};
  const SCFStateView<double> state{frame, 1, d, f, c, eps, occ};
  const std::array filling{SCFOccupation{1, 0, 2}};
  BudgetAllocator budget(SystemAllocator());
  SCFWorkspace<double> baseline(2, 1, budget.GetAllocator());
  for (auto kind : {DIISKind::kEDIIS, DIISKind::kADIIS}) {
    SCFOptions options;
    options.diis = kind;
    SCFWorkspace<double> workspace(2, 1, budget.GetAllocator(), options);
    EXPECT_EQ(workspace.Bytes(), baseline.Bytes());
    const auto allocations = budget.Stats().allocations;
    for (int repeat = 0; repeat < 2; ++repeat) {
      const auto report = workspace.Run(
          problem, filling, state,
          [&](auto current, std::span<double> effective) {
            for (std::size_t i = 0; i < 4; ++i) {
              current.fock[i] = effective[i] = h[i] + .3 * current.density[i];
            }
          });
      EXPECT_TRUE(report.converged);
      EXPECT_GT(report.energy_diis_steps, 0U);
      EXPECT_EQ(report.diis_switches, 0U);
      EXPECT_EQ(report.simplex_partial_steps, 0U);
      EXPECT_EQ(budget.Stats().allocations, allocations);
    }
  }
}

TEST(HF, SOSCFPreparedIterationUsesPhysicalEnergyAndResetsHistory) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  std::array<double, 4> overlap{1, 0, 0, 1}, h{-1, .2, .2, .5}, d{}, f{}, c{};
  std::array<double, 2> eps{}, occ{};
  const SCFProblemView<double> problem{
      frame, {overlap, {2, 2}}, {h, {2, 2}}, 0};
  const SCFStateView<double> state{frame, 1, d, f, c, eps, occ};
  const std::array filling{SCFOccupation{1, 0, 2}};
  const auto build = [&](auto current, std::span<double> effective) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        effective[2 * i + j] = current.fock[2 * i + j] =
            h[2 * i + j] + .2 * static_cast<double>((i + 1) * (j + 1)) *
                               current.density[2 * i + j];
      }
    }
  };
  BudgetAllocator budget(SystemAllocator());
  SCFOptions options;
  options.max_cycles = 128;
  SCFWorkspace<double> reference(2, 1, budget.GetAllocator(), options);
  const auto expected = reference.Run(problem, filling, state, build);
  ASSERT_TRUE(expected.converged);
  options.soscf.emplace();
  options.soscf->start_gradient = 10;
  SCFWorkspace<double> workspace(2, 1, budget.GetAllocator(), options);
  const SCFIndependentOrbitals orbitals;
  SCFSOSCFWorkspace<double> soscf(2, 1, budget.GetAllocator(), *options.soscf,
                                  orbitals);
  struct CorrectedBuild {
    const decltype(build)& physical;
    void operator()(SCFStateView<double> current,
                    std::span<double> effective) const {
      physical(current, effective);
    }
    std::optional<double> EnergyCorrection(SCFStateView<double>) const {
      return 100.;
    }
  } corrected{build};
  const auto allocations = budget.Stats().allocations;
  for (int repeat = 0; repeat < 2; ++repeat) {
    const auto report =
        workspace.Run(problem, filling, state, build, false, orbitals, &soscf);
    EXPECT_TRUE(report.converged);
    EXPECT_GT(report.soscf_steps, 0U);
    EXPECT_GT(report.soscf_starts, 0U);
    EXPECT_NEAR(report.energy, expected.energy, 2e-10);
    EXPECT_LT(report.gradient_norm, options.gradient_tolerance);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  const auto shifted = workspace.Run(problem, filling, state, corrected, false,
                                     orbitals, &soscf);
  EXPECT_TRUE(shifted.converged);
  EXPECT_GT(shifted.soscf_steps, 0U);
  EXPECT_NEAR(shifted.VariationalEnergy(), expected.energy, 2e-10);
  EXPECT_DOUBLE_EQ(shifted.energy_correction, 100.);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_THROW(workspace.Run(problem, filling, state, build), ArrayError);
  EXPECT_THROW(SCFSOSCFWorkspace<double>(2, 1, budget.GetAllocator(),
                                         *options.soscf, orbitals, 1),
               ArrayError);
  options.damping = .1;
  EXPECT_THROW(options.Validate(), ArrayError);
}

TEST(HF, SOSCFRejectedTrialRestoresAllPhysicalBuffers) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  std::array<double, 4> d{2, 0, 0, 0}, f{-1, .2, .2, .5}, c{1, 0, 0, 1},
      effective = f;
  std::array<double, 2> eps{-1, .5}, occ{2, 0};
  const SCFStateView<double> state{frame, 1, d, f, c, eps, occ};
  const auto saved_d = d, saved_f = f, saved_c = c;
  SOSCFOptions options;
  options.start_gradient = 10;
  options.line_search_steps = 2;
  const SCFIndependentOrbitals orbitals;
  BudgetAllocator budget(SystemAllocator());
  SCFSOSCFWorkspace<double> soscf(2, 1, budget.GetAllocator(), options,
                                  orbitals);
  const auto allocations = budget.Stats().allocations;
  EXPECT_EQ(budget.Stats().live_bytes, soscf.Bytes() - sizeof(soscf));
  SCFReport report;
  report.energy = -2;
  report.gradient_norm = 1;
  const auto build = [](auto current, std::span<double> iteration) {
    for (std::size_t i = 0; i < current.fock.size(); ++i) {
      current.fock[i] = iteration[i] = current.density[i] + 1;
    }
  };
  const auto density = [&](std::size_t) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        d[2 * i + j] = 2 * c[2 * i] * c[2 * j];
      }
    }
  };
  EXPECT_FALSE(soscf.TryStep(
      state, std::span<double>(effective), 2, orbitals, build, density,
      [] { return 100.; }, report));
  EXPECT_EQ(report.soscf_trials, 2U);
  EXPECT_EQ(report.exact_fock_calls, 2U);
  EXPECT_EQ(report.soscf_fallbacks, 1U);
  EXPECT_EQ(report.soscf_steps, 0U);
  EXPECT_EQ(d, saved_d);
  EXPECT_EQ(f, saved_f);
  EXPECT_EQ(c, saved_c);
  EXPECT_EQ(effective, saved_f);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, SOSCFCallbackExceptionsRestoreStateAndChargeEnteredFockCalls) {
  const auto check = []<LapackScalar T>() {
    for (int failure : {0, 1, 2}) {
      SCOPED_TRACE(failure);
      const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
      std::array<T, 4> d{2, 0, 0, 0}, f{-1, .2, .2, .5}, c{1, 0, 0, 1};
      if constexpr (std::same_as<T, std::complex<double>>) {
        f[1] = {.2, -.1};
        f[2] = std::conj(f[1]);
      }
      auto effective = f;
      const auto saved_d = d, saved_f = f, saved_c = c;
      std::array<double, 2> eps{-1, .5}, occ{2, 0};
      const SCFStateView<T> state{frame, 1, d, f, c, eps, occ};
      SOSCFOptions options;
      options.start_gradient = 10;
      options.max_fock_calls = 1;
      const SCFIndependentOrbitals orbitals;
      BudgetAllocator budget(SystemAllocator());
      SCFSOSCFWorkspace<T> work(2, 1, budget.GetAllocator(), options, orbitals);
      const auto allocations = budget.Stats().allocations;
      SCFReport report;
      report.energy = -2;
      report.gradient_norm = 1;
      std::size_t builds = 0;
      const auto density = [&](std::size_t) {
        for (std::size_t i = 0; i < 2; ++i) {
          for (std::size_t j = 0; j < 2; ++j) {
            d[2 * i + j] = T(2) * c[2 * i] * ArrayConjugate(c[2 * j]);
          }
        }
      };
      const auto build = [&](auto current, std::span<T> iteration) {
        ++builds;
        std::ranges::copy(saved_f, current.fock.begin());
        std::ranges::copy(saved_f, iteration.begin());
      };
      const auto energy = [&] {
        double value = 0;
        for (std::size_t i = 0; i < 2; ++i) {
          for (std::size_t j = 0; j < 2; ++j) {
            value += std::real(d[2 * i + j] * f[2 * j + i]);
          }
        }
        return value;
      };
      EXPECT_THROW(work.TryStep(
                       state, std::span(effective), 2, orbitals,
                       [&](auto current, auto iteration) {
                         build(current, iteration);
                         if (failure == 1) {
                           current.fock[0] += T(1);
                           iteration[0] += T(1);
                           throw ArrayError(ArrayErrorCode::kBackend);
                         }
                       },
                       [&](auto channel) {
                         density(channel);
                         if (failure == 0) {
                           throw ArrayError(ArrayErrorCode::kBackend);
                         }
                       },
                       [&] {
                         if (failure == 2) {
                           throw ArrayError(ArrayErrorCode::kBackend);
                         }
                         return energy();
                       },
                       report),
                   ArrayError);
      EXPECT_EQ(d, saved_d);
      EXPECT_EQ(f, saved_f);
      EXPECT_EQ(c, saved_c);
      EXPECT_EQ(effective, saved_f);
      EXPECT_EQ(report.exact_fock_calls, builds);
      EXPECT_EQ(report.soscf_trials, builds);
      EXPECT_EQ(builds, failure == 0 ? 0U : 1U);
      EXPECT_EQ(report.soscf_steps, 0U);
      const auto retry = [&] {
        return work.TryStep(state, std::span(effective), 2, orbitals, build,
                            density, energy, report);
      };
      if (failure == 0) {
        EXPECT_TRUE(retry());
        EXPECT_EQ(builds, 1U);
        EXPECT_EQ(report.soscf_steps, 1U);
      } else {
        EXPECT_FALSE(retry());
        EXPECT_EQ(builds, 1U);
        EXPECT_EQ(d, saved_d);
        EXPECT_EQ(f, saved_f);
        EXPECT_EQ(c, saved_c);
        EXPECT_EQ(effective, saved_f);
      }
      EXPECT_EQ(report.exact_fock_calls, 1U);
      EXPECT_EQ(report.soscf_trials, 1U);
      EXPECT_EQ(budget.Stats().allocations, allocations);
    }
  };
  check.template operator()<double>();
  check.template operator()<std::complex<double>>();
}

TEST(HF, KDIISCountsFailedFockCallbacksWithoutAcceptingAStep) {
  for (bool density_failure : {false, true}) {
    const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
    std::array<double, 4> d{2, 0, 0, 0}, f{-1, .2, .2, .5}, c{1, 0, 0, 1},
        effective = f;
    std::array<double, 2> eps{-1, .5}, occ{2, 0};
    const SCFStateView<double> state{frame, 1, d, f, c, eps, occ};
    const SCFIndependentOrbitals orbitals;
    BudgetAllocator budget(SystemAllocator());
    SCFKDIISWorkspace<double> work(state, 2, orbitals, budget.GetAllocator());
    const auto allocations = budget.Stats().allocations;
    SCFReport report;
    std::size_t builds = 0;
    EXPECT_THROW(work.TryStep(
                     state, std::span(effective), 2, orbitals,
                     [&](auto, auto) {
                       ++builds;
                       throw ArrayError(ArrayErrorCode::kBackend);
                     },
                     [&](auto) {
                       if (density_failure) {
                         throw ArrayError(ArrayErrorCode::kBackend);
                       }
                     },
                     [] { return 0.; }, report, 1e-7, nullptr),
                 ArrayError);
    EXPECT_EQ(report.exact_fock_calls, builds);
    EXPECT_EQ(builds, density_failure ? 0U : 1U);
    EXPECT_EQ(report.kdiis_steps, 0U);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
}

#ifdef AUTOQC_USE_LIBCINT

TEST(HF, AutomaticStabilityValidatesReferenceIdentityAndOwnsReport) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 2.5)
                            .Basis("sto-3g")
                            .Build();
  UHF method(molecule);
  const auto reference = method.WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(reference.Report().converged);
  const auto report = AnalyzeStability(method, reference);
  EXPECT_EQ(report.status, SCFStabilityStatus::kUnstable);
  EXPECT_NEAR(report.root.value, -1.0218110686560922, 1e-9);
  EXPECT_THROW(AnalyzeStability(ROHF(molecule), reference), ArrayError);
  const auto other_mol = Mole::Create()
                             .Atom("H", 0, 0, 0)
                             .Atom("H", 0, 0, .74)
                             .Basis("sto-3g")
                             .Build();
  EXPECT_THROW(AnalyzeStability(UHF(other_mol), reference), ArrayError);
  EXPECT_THROW(method.WithResponse(
                   reference, [](auto&&, std::size_t) { return false; },
                   reference.Bytes() - 1),
               ArrayError);
  const auto remaining = method.WithResponse(
      reference, [](auto&&, std::size_t bytes) { return bytes; });
  EXPECT_LT(remaining, molecule.MaxMemoryBytes() - reference.Bytes());
  method.WithResponse(reference, [&](auto&& response, std::size_t) {
    std::array<double, 8> values{};
    auto out = NDArray<double, 3>(values, {2, 2, 2});
    const auto saved = values;
    EXPECT_THROW(response(reference.Frame(), out.AsConst(), out), ArrayError);
    auto wrong = reference.Frame();
    wrong.identity[0] ^= 1;
    const std::array<double, 8> density{};
    EXPECT_THROW(
        response(wrong, NDArray<const double, 3>(density, {2, 2, 2}), out),
        ArrayError);
    EXPECT_EQ(values, saved);
    return true;
  });
  const auto detached = [] {
    const auto mol = Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").Build();
    RHF hf(mol);
    const auto result = hf.WithBackend(GtoBackend::kLibcint).Run();
    return AnalyzeStability(hf, result);
  }();
  EXPECT_TRUE(detached.mode_valid);
  EXPECT_EQ(detached.status, SCFStabilityStatus::kNoInstabilityFound);
  EXPECT_EQ(detached.eigen.solve.work.a_calls, 0U);
  EXPECT_FALSE(detached.root.verified);
  RHF scalar(molecule);
  scalar.WithBackend(GtoBackend::kLibcint);
  const auto relativistic = scalar.Run(SFX2C1e{});
  EXPECT_THROW(AnalyzeStability(scalar, relativistic), ArrayError);
  const auto sf = AnalyzeStability(scalar, relativistic, {}, SFX2C1e{});
  EXPECT_TRUE(sf.mode_valid);
  DHF dirac(molecule);
  const auto four_component = dirac.WithBackend(GtoBackend::kLibcint).Run();
  DHF<DiracOptions{.interaction = DiracInteraction::kGaunt}> changed_dirac(
      molecule);
  EXPECT_THROW(AnalyzeStability(changed_dirac, four_component), ArrayError);
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  RHF incomplete(water);
  SCFOptions options;
  options.max_cycles = 1;
  const auto stopped =
      incomplete.WithBackend(GtoBackend::kLibcint).WithOptions(options).Run();
  ASSERT_FALSE(stopped.Report().converged);
  EXPECT_THROW(AnalyzeStability(incomplete, stopped), ArrayError);
}

TEST(HF, RHFSpinBreakingResponseMatchesIndependentUHFProjection) {
  for (const double distance : {.74, 2.5}) {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, distance)
                         .Basis("sto-3g")
                         .Build();
    RHF method(mol);
    const auto reference = method.WithBackend(GtoBackend::kLibcint).Run();
    ASSERT_TRUE(reference.Report().converged);
    const SCFStabilityResult<double> empty{reference, {}, {}, {}};
    EXPECT_THROW(empty.Density(), ArrayError);
    BudgetAllocator budget(mol.GetAllocator());
    SCFResponseWorkspace<double> physical(reference, method,
                                          budget.GetAllocator());
    ASSERT_EQ(physical.Coordinates(), 1U);
    SCFStabilityOptions options;
    options.eigen.tolerance = {1e-12, 1e-12};
    SCFStabilityWorkspace<double> stability(1, budget.GetAllocator(), options);
    Runtime runtime;
    ExecutionContext context(runtime);
    GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       AoRepresentation::kSpherical);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const JKPlan<double> plan(mol.View(), request, JKAlgorithm::kInCore,
                              GtoSymmetry::kS8, budget.GetAllocator(), context);
    JKWorkspace<double, double> jk(plan, 1, budget.GetAllocator());
    const std::array<double, 1> seed{1};
    std::array<double, 1> mode{};
    const auto allocations = budget.Stats().allocations;
    const auto report = stability.AnalyzeInto(
        physical,
        [&](const AOFrame& frame, auto d, auto f) {
          RHF::SpinBreakingResponseInto(
              jk, frame, NDArray<const double, 2>(d.Storage(), {2, 2}),
              NDArray<double, 2>(f.Storage(), {2, 2}));
        },
        NDArray<const double, 2>(seed, {1, 1}), NDArray<double, 1>(mode, {1}));
    ASSERT_TRUE(report.mode_valid && report.root.verified);
    EXPECT_EQ(report.status, distance > 2
                                 ? SCFStabilityStatus::kUnstable
                                 : SCFStabilityStatus::kNoInstabilityFound);
    // PySCF full UHF Hessian projected by [I;-I], independently checked by
    // opposite-spin energy differences (not normalized by sqrt(2)).
    EXPECT_NEAR(report.root.value,
                distance > 2 ? -2.0436221373121812 : 1.6191019270319496, 1e-9);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    std::array<double, 4> coulomb{};
    const RHF::SpinBreakingResponse operation(reference.Frame(), jk);
    operation.CoulombInto(reference.Density(),
                          NDArray<double, 2>(coulomb, {2, 2}));
    EXPECT_EQ(budget.Stats().allocations, allocations);
    std::array<double, 4> destination{17, 17, 17, 17};
    auto wrong_frame = reference.Frame();
    ++wrong_frame.dimension;
    EXPECT_THROW(
        RHF::SpinBreakingResponseInto(jk, wrong_frame, reference.Density(),
                                      NDArray<double, 2>(destination, {2, 2})),
        ArrayError);
    EXPECT_EQ(destination, (std::array<double, 4>{17, 17, 17, 17}));
    const NDArray<double, 2> aliased(destination, {2, 2});
    EXPECT_THROW(RHF::SpinBreakingResponseInto(jk, reference.Frame(),
                                               aliased.AsConst(), aliased),
                 ArrayError);
    EXPECT_EQ(destination, (std::array<double, 4>{17, 17, 17, 17}));
    context.Close();
    runtime.Shutdown();
    SCFStabilityOptions external;
    external.channel = SCFStabilityChannel::kRHFSpinBreaking;
    external.eigen.nroots = 5;
    for (const auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      const auto analysis = method.WithJK(algorithm).Stability(external);
      EXPECT_EQ(analysis.step.stability.channel, external.channel);
      EXPECT_EQ(analysis.step.stability.status, report.status);
      EXPECT_NEAR(analysis.step.stability.root.value, report.root.value, 1e-10);
      EXPECT_EQ(analysis.step.stability.eigen.converged_roots, 1U);
      EXPECT_EQ(analysis.step.accepted, distance > 2);
      EXPECT_EQ(analysis.Channels(), 2U);
      EXPECT_EQ(analysis.coefficients.Size(), 8U);
      EXPECT_EQ(analysis.density.Size(), 8U);
      for (std::size_t h = 0; h < 2; ++h) {
        const auto density = analysis.Density(h).matrix;
        double charge = 0;
        for (std::size_t i = 0; i < 2; ++i) {
          for (std::size_t j = 0; j < 2; ++j) {
            charge += density.At({i, j}) * reference.Overlap().At({j, i});
          }
        }
        EXPECT_NEAR(charge, 1., 1e-12);
      }
      EXPECT_THROW(analysis.Density(2), ArrayError);
      const std::array spin_densities{analysis.Density(0), analysis.Density(1)};
      EXPECT_THROW(method.WithInitialDensity(spin_densities), ArrayError);
      if (analysis.step.accepted) {
        EXPECT_GT(analysis.step.evaluations, 0U);
        EXPECT_LT(analysis.step.energy, reference.Report().VariationalEnergy());
        UHF target(mol);
        SCFOptions convergence;
        convergence.max_cycles = 128;
        convergence.energy_tolerance = 1e-12;
        convergence.gradient_tolerance = convergence.density_tolerance = 1e-9;
        const std::array densities{analysis.Density(0), analysis.Density(1)};
        target.WithOptions(convergence)
            .WithBackend(GtoBackend::kLibcint)
            .WithInitialDensity(densities);
        const auto optimized = target.RunWithOptimizer(SCFCIAH{});
        EXPECT_TRUE(optimized.Report().converged);
        EXPECT_NEAR(optimized.Report().energy, -.9338672047673868, 1e-9);
      } else {
        EXPECT_EQ(analysis.step.evaluations, 0U);
      }
      EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
                reference.Density().StorageBegin());
    }
    SCFStabilityStepOptions reject;
    reject.max_step = reject.minimum_step = 1000.;
    reject.max_trials = 1;
    const auto restored =
        PrepareStabilityRestart(method, reference, external, reject);
    EXPECT_FALSE(restored.step.accepted);
    EXPECT_EQ(restored.step.evaluations, distance > 2 ? 1U : 0U);
    for (std::size_t h = 0; h < 2; ++h) {
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          EXPECT_NEAR(restored.Density(h).matrix.At({i, j}),
                      .5 * reference.Density().At({i, j}), 1e-13);
        }
      }
    }
    const auto internal = method.Stability();
    EXPECT_EQ(internal.step.stability.channel, SCFStabilityChannel::kInternal);
    EXPECT_EQ(internal.step.stability.status,
              SCFStabilityStatus::kNoInstabilityFound);
    SCFStableOPTOptions unsupported;
    unsupported.stability = external;
    EXPECT_THROW(method.StableOPT(unsupported), ArrayError);
    auto invalid = external;
    invalid.channel = static_cast<SCFStabilityChannel>(255);
    EXPECT_THROW(method.Stability(invalid), ArrayError);
    const auto scalar = method.Run(SFX2C1e{});
    EXPECT_THROW(method.Stability(external), ArrayError);
    const auto matching = method.Stability(external, SFX2C1e{});
    EXPECT_TRUE(matching.step.stability.mode_valid);
    EXPECT_EQ(matching.reference.Identity(), scalar.Identity());
    EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
              scalar.Density().StorageBegin());
  }
}

TEST(HF, InternalStabilityFindsStretchedHydrogenSpinBreakingMode) {
  for (const double distance : {.74, 2.5}) {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, distance)
                         .Basis("sto-3g")
                         .Build();
    UHF method(mol);
    SCFOptions options;
    options.max_cycles = 128;
    options.energy_tolerance = 1e-12;
    options.gradient_tolerance = options.density_tolerance = 1e-10;
    const auto reference =
        method.WithBackend(GtoBackend::kLibcint).WithOptions(options).Run();
    ASSERT_TRUE(reference.Report().converged);
    BudgetAllocator budget(mol.GetAllocator());
    SCFResponseWorkspace<double> physical(reference, method,
                                          budget.GetAllocator());
    ASSERT_TRUE(physical.Coordinates() == 2);
    SCFStabilityOptions stability_options;
    stability_options.eigen.tolerance = {1e-12, 1e-12};
    SCFStabilityWorkspace<double> stability(2, budget.GetAllocator(),
                                            stability_options);
    Runtime runtime;
    ExecutionContext context(runtime);
    GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       AoRepresentation::kSpherical);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const JKPlan<double> plan(mol.View(), request, JKAlgorithm::kInCore,
                              GtoSymmetry::kS8, budget.GetAllocator(), context);
    JKWorkspace<double, double> jk(plan, 2, budget.GetAllocator());
    std::array<double, 16> jk_values{};
    const auto block = [&](std::size_t k) {
      return NDArray<double, 2>(std::span(jk_values).subspan(4 * k, 4), {2, 2});
    };
    const std::array output{JKOutput<double>{block(0), block(1)},
                            JKOutput<double>{block(2), block(3)}};
    std::size_t calls = 0;
    const auto response = [&](const AOFrame& frame, NDArray<const double, 3> d,
                              NDArray<double, 3> f) {
      ASSERT_TRUE(frame == plan.Frame());
      ++calls;
      const std::array input{
          DensityView<double>{
              frame, NDArray<const double, 2>(d.Storage().first(4), {2, 2}),
              DensitySymmetry::kGeneral},
          DensityView<double>{
              frame, NDArray<const double, 2>(d.Storage().subspan(4), {2, 2}),
              DensitySymmetry::kGeneral}};
      GetJKInto(jk, input, output);
      for (std::size_t h = 0; h < 2; ++h) {
        const NDArray<double, 2> out(f.Storage().subspan(h * 4, 4), {2, 2});
        CopyInto(output[0].j, out);
        CopyInto(output[1].j, out, 1., 1.);
        CopyInto(output[h].k, out, -1., 1.);
      }
    };
    const std::array<double, 4> seeds{1, 0, 0, 1};
    const NDArray<const double, 2> initial(seeds, {2, 2});
    std::array<double, 2> direction{}, step{};
    const NDArray<double, 1> mode(direction, {2});
    NDArraySpace<double> trust_space(2);
    TrustRegionDirectionOptions trust_options;
    trust_options.radius = .01;
    const auto trust_plan = TrustRegionWorkspace(trust_space, trust_options);
    auto trust_memory = trust_plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(trust_memory);
    SolverWorkspace trust_work(trust_plan, trust_space,
                               trust_memory.Value().Span());
    const auto allocations = budget.Stats().allocations;
    const auto report =
        stability.AnalyzeInto(physical, response, initial, mode);
    ASSERT_TRUE(report.mode_valid && report.root.verified);
    ASSERT_TRUE(report.status ==
                (distance > 2 ? SCFStabilityStatus::kUnstable
                              : SCFStabilityStatus::kNoInstabilityFound));
    ASSERT_TRUE(report.eigen.solve.work.a_calls == calls);
    std::array<double, 8> coefficients{}, density{}, potential{};
    const auto energy = [&](double angle) {
      for (std::size_t i = 0; i < 2; ++i) {
        step[i] = angle * direction[i];
      }
      physical.RotateInto(NDArray<const double, 1>(step, {2}),
                          NDArray<double, 3>(coefficients, {2, 2, 2}));
      for (std::size_t h = 0; h < 2; ++h) {
        for (std::size_t i = 0; i < 2; ++i) {
          for (std::size_t j = 0; j < 2; ++j) {
            density[h * 4 + i * 2 + j] =
                coefficients[h * 4 + i * 2] * coefficients[h * 4 + j * 2];
          }
        }
      }
      response(reference.Frame(), NDArray<const double, 3>(density, {2, 2, 2}),
               NDArray<double, 3>(potential, {2, 2, 2}));
      double value = NuclearRepulsion(mol.View());
      for (std::size_t h = 0; h < 2; ++h) {
        for (std::size_t i = 0; i < 2; ++i) {
          for (std::size_t j = 0; j < 2; ++j) {
            value += density[h * 4 + i * 2 + j] *
                     (reference.Hcore().At({j, i}) +
                      .5 * potential[h * 4 + j * 2 + i]);
          }
        }
      }
      return value;
    };
    constexpr double kStep = 1e-4;
    const double base = energy(0), plus = energy(kStep), minus = energy(-kStep);
    const double curvature = (plus + minus - 2 * base) / (kStep * kStep);
    ASSERT_TRUE(std::abs(curvature - report.root.value) < 1e-5);
    ASSERT_TRUE(std::abs(base - reference.Report().energy) < 1e-10);
    if (distance > 2) {
      ASSERT_TRUE(plus < base && minus < base);
    }
    ASSERT_TRUE(budget.Stats().allocations == allocations);
    // PySCF 2.14 with the project STO-3G basis; full real-pair curvature
    // is twice newton_ah.gen_g_hop_uhf (independently energy-differenced).
    EXPECT_NEAR(report.root.value,
                distance > 2 ? -1.0218110686560922 : .809550963515976, 1e-9);
    msg::println("Stability H2 distance={} root={:.12g} energy_fd={:.12g}",
                 distance, report.root.value, curvature);
    std::array<double, 2> gradient{};
    physical.GradientInto(NDArray<double, 1>(gradient, {2}));
    const auto before_calls = calls;
    const auto trust = TrustRegionDirectionInto(
        trust_space,
        [&](auto x, auto y) { physical.ApplyInto(x, y, response); },
        IdentityPreconditioner{}, NDArray<const double, 1>(gradient, {2}),
        initial, mode, trust_options, trust_work);
    ASSERT_TRUE(trust.solve.output_valid)
        << static_cast<int>(trust.solve.status);
    EXPECT_EQ(calls - before_calls, trust.solve.work.a_calls);
    EXPECT_TRUE(trust.solve.final_verified);
    EXPECT_TRUE(trust.full_space);
    const double trial_energy = energy(1);
    if (distance > 2) {
      EXPECT_TRUE(trust.reduced.hard_case);
      EXPECT_NEAR(trust.norm, .01, 1e-12);
      EXPECT_LT(trial_energy, base);
      EXPECT_NEAR(base - trial_energy, trust.predicted_reduction, 1e-8);
    } else {
      EXPECT_LE(trust.norm, 1e-9);
      EXPECT_NEAR(trial_energy, base, 1e-12);
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
    msg::println(
        "TR UHF H2 distance={} predicted={:.12g} actual={:.12g} "
        "residual={:.6e} hv={}",
        distance, trust.predicted_reduction, base - trial_energy,
        trust.solve.true_residual, trust.solve.work.a_calls);
    context.Close();
    runtime.Shutdown();
  }
}

template <class Method>
void CheckMolecularHessian(Method& method, std::string_view name,
                           std::optional<bool> preconditioner = {}) {
  using T = typename Method::Scalar;
  const auto reference = method.WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(reference.Report().converged);
  const auto& mol = reference.Molecule();
  const auto frame = reference.Frame();
  const auto n = frame.dimension, channels = reference.Channels(),
             square = n * n;
  const auto count = channels * square;
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     std::derived_from<Method, RkbSCFOrbitals>
                         ? AoRepresentation::kSpinor
                         : AoRepresentation::kSpherical);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  BudgetAllocator budget(mol.GetAllocator());
  const auto initial_bytes = budget.Stats().live_bytes;
  SCFResponseWorkspace<T> response(reference, method, budget.GetAllocator());
  EXPECT_EQ(response.Bytes(),
            sizeof(response) + budget.Stats().live_bytes - initial_bytes);
  EXPECT_EQ(response.Frame(), frame);
  EXPECT_EQ(response.Identity(), reference.Identity());
  const auto dimension = response.Coordinates();
  ASSERT_GT(dimension, 0U);
  std::size_t chart_scratch = 0;
  for (std::size_t g = 0; g < response.OrbitalGroups(); ++g) {
    chart_scratch =
        std::max(chart_scratch, response.Chart(g).GradientWorkspaceElements());
  }
  auto matrices = AllocateSolverBuffer<T>(budget.GetAllocator(),
                                          5 * count + square + chart_scratch);
  auto vectors = AllocateSolverBuffer<T>(budget.GetAllocator(), 8 * dimension);
  const auto matrix = [&](std::size_t part, std::size_t h = 0) {
    return NDArray<T, 2>(
        matrices.Span().subspan(part * count + h * square, square), {n, n});
  };
  const auto vector = [&](std::size_t index) {
    return NDArray<T, 1>(vectors.Span().subspan(index * dimension, dimension),
                         {dimension});
  };
  const auto point = [&](auto v, std::size_t g) {
    return v.SliceAxis(0,
                       NDArraySlice::Range(response.CoordinateOffset(g),
                                           response.CoordinateOffset(g + 1)));
  };
  for (std::size_t i = 0; i < dimension; ++i) {
    vector(0).At({i}) = .1 * std::sin(static_cast<double>(i + 1));
    vector(1).At({i}) = .1 * std::cos(static_cast<double>(i + 2));
    if constexpr (!std::is_same_v<T, double>) {
      vector(0).At({i}) += T(0, .07 * std::cos(static_cast<double>(i + 2)));
      vector(1).At({i}) += T(0, .07 * std::sin(static_cast<double>(i + 1)));
    }
  }
  const auto verify = [&](auto& jk, const AOFrame& integral_frame,
                          std::size_t rhs, JKAlgorithm algorithm) {
    const auto m = integral_frame.dimension;
    auto values =
        AllocateSolverBuffer<T>(budget.GetAllocator(), 2 * rhs * m * m);
    std::array<JKOutput<T>, 4> outputs{};
    for (std::size_t r = 0; r < rhs; ++r) {
      outputs[r] = {
          NDArray<T, 2>(values.Span().subspan(2 * r * m * m, m * m), {m, m}),
          NDArray<T, 2>(values.Span().subspan((2 * r + 1) * m * m, m * m),
                        {m, m})};
    }
    std::size_t calls = 0;
    const auto potential = [&](const AOFrame& density_frame,
                               NDArray<const T, 3> d, NDArray<T, 3> f) {
      EXPECT_EQ(density_frame, frame);
      ++calls;
      std::array<DensityView<T>, 4> densities{};
      for (std::size_t r = 0; r < rhs; ++r) {
        NDArray<const T, 2> block(
            d.Storage().subspan((r < channels ? r : 0) * square, square),
            {n, n});
        if constexpr (std::is_same_v<Method, GHF>) {
          block = GHF::Block(NDArray<const T, 2>(d.Storage(), {n, n}), r / 2,
                             r % 2);
        }
        densities[r] = {integral_frame, block, DensitySymmetry::kGeneral};
      }
      GetJKInto(jk, std::span(densities).first(rhs),
                std::span(outputs).first(rhs));
      if constexpr (std::derived_from<Method, RkbSCFOrbitals>) {
        NDArray<T, 2> out(f.Storage(), {n, n});
        CopyInto(outputs[0].j, out);
        CopyInto(outputs[0].k, out, T{-1}, T{1});
      } else {
        const std::array<T, 1> zero{};
        const NDArray<const T, 2> hcore(zero, {n, n}, {0, 0});
        const SCFStateView<T> state{frame, channels, {}, f.Storage(),
                                    {},    {},       {}};
        Method::FockInto(state, hcore, std::span(outputs).first(rhs),
                         matrices.Span().subspan(4 * count, count));
      }
    };
    const auto evaluate = [&](NDArray<const T, 1> x, NDArray<T, 1> gradient) {
      for (std::size_t g = 0; g < response.OrbitalGroups(); ++g) {
        const auto rows = response.Chart(g).Channels();
        for (std::size_t h = g; h < g + rows; ++h) {
          response.Chart(g).RotateInto(reference.Coefficients(h), point(x, g),
                                       matrix(0, h));
        }
      }
      for (std::size_t h = 0; h < channels; ++h) {
        const auto c = matrix(0, h), d = matrix(1, h);
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            T sum{};
            for (std::size_t k = 0; k < reference.Occupations(h).size(); ++k) {
              sum += reference.Occupations(h)[k] * c.At({i, k}) *
                     ArrayConjugate(c.At({j, k}));
            }
            d.At({i, j}) = sum;
          }
        }
      }
      potential(frame,
                NDArray<const T, 3>(matrices.Span().subspan(count, count),
                                    {channels, n, n}),
                NDArray<T, 3>(matrices.Span().subspan(2 * count, count),
                              {channels, n, n}));
      for (std::size_t h = 0; h < channels; ++h) {
        CopyInto(reference.Hcore(), matrix(2, h), T{1}, T{1});
        // Use the opposite association from the production snapshot transform.
        MatmulInto(matrix(2, h), matrix(0, h), matrix(5));
        MatmulInto(matrix(0, h).Adjoint(), matrix(5), matrix(3, h));
      }
      for (std::size_t g = 0; g < response.OrbitalGroups(); ++g) {
        const auto rows = response.Chart(g).Channels();
        response.Chart(g).GradientInto(
            NDArray<const T, 3>(
                matrices.Span().subspan(3 * count + g * square, rows * square),
                {rows, n, n}),
            point(x, g), point(gradient, g),
            matrices.Span().subspan(5 * count + square, chart_scratch));
      }
      response.GradientAtInto(
          frame, x,
          NDArray<const T, 3>(matrices.Span().subspan(2 * count, count),
                              {channels, n, n}),
          vector(7));
      for (std::size_t i = 0; i < dimension; ++i) {
        EXPECT_NEAR(std::abs(vector(7).At({i}) - gradient.At({i})), 0, 2e-9);
      }
      double energy = NuclearRepulsion(mol.View());
      for (std::size_t h = 0; h < channels; ++h) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            energy += .5 * std::real(matrix(1, h).At({j, i}) *
                                     (reference.Hcore().At({i, j}) +
                                      matrix(2, h).At({i, j})));
          }
        }
      }
      return energy;
    };
    NDArraySpace<T, double> stability_space(dimension);
    SCFStabilityOptions stability_options;
    stability_options.eigen.tolerance = {1e-10, 1e-9};
    const auto before_stability = budget.Stats().live_bytes;
    SCFStabilityWorkspace<T> stability(dimension, budget.GetAllocator(),
                                       stability_options);
    EXPECT_EQ(stability.Bytes(),
              sizeof(stability) + budget.Stats().live_bytes - before_stability);
    auto seed_storage =
        AllocateSolverBuffer<T>(budget.GetAllocator(), 2 * dimension);
    const auto stability_initial = stability_space.Bind(seed_storage.Span(), 2);
    for (std::size_t k = 0; k < 2; ++k) {
      for (std::size_t i = 0; i < dimension; ++i) {
        T value(std::sin(static_cast<double>((i + 1) * (k + 1))));
        if constexpr (!std::same_as<T, double>) {
          value += T(0, std::cos(static_cast<double>((i + 2) * (k + 1))));
        }
        stability_initial.At({i, k}) = value;
      }
    }
    const auto stability_allocations = budget.Stats().allocations;
    for (int repeat = 0; repeat < 2; ++repeat) {
      const auto before_calls = calls;
      const auto report = stability.AnalyzeInto(
          response, potential, stability_initial.AsConst(), vector(6));
      ASSERT_TRUE(report.mode_valid)
          << name << " " << static_cast<int>(algorithm) << " "
          << int(report.eigen.solve.status) << " " << report.gradient_norm;
      EXPECT_EQ(calls - before_calls, report.eigen.solve.work.a_calls);
      EXPECT_LE(report.gradient_norm, stability_options.gradient_tolerance);
      EXPECT_LE(report.root.residual, report.root.threshold);
      EXPECT_NEAR(stability_space.Norm(vector(6)), 1, 1e-12);
      if (repeat == 0) {
        method.WithJK(algorithm);
        const auto automatic =
            AnalyzeStability(method, reference, stability_options);
        ASSERT_TRUE(automatic.mode_valid)
            << name << " " << int(automatic.status);
        EXPECT_EQ(automatic.status, report.status);
        EXPECT_NEAR(automatic.root.value, report.root.value, 1e-9);
        EXPECT_LE(automatic.root.residual, automatic.root.threshold);
      }
      response.ApplyInto(vector(6).AsConst(), vector(7), potential);
      const double rayleigh = stability_space.Dotc(vector(6), vector(7));
      EXPECT_NEAR(rayleigh, report.root.value, 1e-8);
      CopyInto(vector(6), vector(7), T(-report.root.value), T(1));
      EXPECT_LE(stability_space.Norm(vector(7)), 2 * report.root.threshold);
      EXPECT_EQ(budget.Stats().allocations, stability_allocations);
      msg::println(
          "Stability method={} jk={} repeat={} status={} root={:.12g} "
          "residual={:.6e} gradient={:.6e} hv={} bytes={}",
          name, static_cast<int>(algorithm), repeat, int(report.status),
          report.root.value, report.root.residual, report.gradient_norm,
          report.eigen.solve.work.a_calls, stability.Bytes());
    }
    SCFAHOptions ah_options;
    ah_options.orbital_preconditioner = preconditioner;
    ah_options.start_gradient = 10;
    ah_options.direction.max_step = .2;
    const auto before_ah = budget.Stats().live_bytes;
    SCFAHWorkspace<T> ah(reference, method, budget.GetAllocator(), ah_options);
    EXPECT_EQ(ah.Bytes(), sizeof(ah) + budget.Stats().live_bytes - before_ah);
    SCFOptions scf_options;
    scf_options.max_cycles = 128;
    SCFWorkspace<T> driver(n, channels, budget.GetAllocator(), scf_options);
    auto state_data = AllocateSolverBuffer<T>(budget.GetAllocator(), 3 * count);
    auto state_real =
        AllocateSolverBuffer<double>(budget.GetAllocator(), 2 * channels * n);
    const SCFStateView<T> state{frame,
                                channels,
                                state_data.Span().first(count),
                                state_data.Span().subspan(count, count),
                                state_data.Span().subspan(2 * count, count),
                                state_real.Span().first(channels * n),
                                state_real.Span().subspan(channels * n)};
    const SCFProblemView<T> problem{frame, reference.Overlap(),
                                    reference.Hcore(),
                                    NuclearRepulsion(mol.View())};
    std::array<SCFOccupation, 2> filling{};
    for (std::size_t h = 0; h < channels; ++h) {
      for (double occupation : reference.Occupations(h)) {
        if (occupation != 0) {
          ++filling[h].count;
          filling[h].weight = occupation;
        }
      }
    }
    const auto build = [&](auto current, std::span<T> effective) {
      potential(frame, NDArray<const T, 3>(current.density, {channels, n, n}),
                NDArray<T, 3>(current.fock, {channels, n, n}));
      for (std::size_t h = 0; h < channels; ++h) {
        CopyInto(reference.Hcore(), current.Fock(h), T{1}, T{1});
      }
      std::ranges::copy(current.fock, effective.begin());
      method.EffectiveFockInto(
          problem, current,
          std::span<const SCFOccupation>(filling).first(channels),
          values.Span(), effective);
    };
    const auto allocations = budget.Stats().allocations;
    for (int repeat = 0; repeat < 2; ++repeat) {
      if constexpr (std::derived_from<Method, RkbSCFOrbitals>) {
        for (std::size_t i = 0; i < dimension; ++i) {
          vector(6).At({i}) = T(.04 * std::sin(static_cast<double>(i + 1)),
                                .03 * std::cos(static_cast<double>(i + 2)));
        }
        response.RotateInto(
            vector(6).AsConst(),
            NDArray<T, 3>(state.coefficients, {channels, n, n}));
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            T value{};
            for (std::size_t k = 0; k < reference.Report().rank; ++k) {
              value += reference.Occupations()[k] *
                       state.Coefficients(0).At({i, k}) *
                       ArrayConjugate(state.Coefficients(0).At({j, k}));
            }
            state.Density(0).At({i, j}) = value;
          }
        }
      }
      const auto before_calls = calls;
      const auto report = driver.Run(
          problem, std::span<const SCFOccupation>(filling).first(channels),
          state, build, std::derived_from<Method, RkbSCFOrbitals>, method, &ah,
          potential);
      EXPECT_TRUE(report.converged)
          << name << " " << static_cast<int>(algorithm);
      EXPECT_NEAR(report.energy, reference.Report().energy, 1e-9);
      EXPECT_GT(report.newton_steps, 0U);
      EXPECT_LE(report.gradient_norm, scf_options.gradient_tolerance);
      EXPECT_LE(report.orthogonality_error, 1e-9);
      EXPECT_EQ(calls - before_calls,
                report.exact_fock_calls + report.newton_hessian_calls);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      msg::println(
          "NativeAH method={} jk={} repeat={} converged={} energy={:.15g} "
          "gradient={:.6e} steps={} trials={} rejected={} fallback={} hv={} "
          "fock={} bytes={}",
          name, static_cast<int>(algorithm), repeat, report.converged,
          report.energy, report.gradient_norm, report.newton_steps,
          report.newton_trials, report.newton_rejected, report.newton_fallbacks,
          report.newton_hessian_calls, report.exact_fock_calls, ah.Bytes());
    }
    // Nonzero keyframe: differentiate the independently assembled physical
    // energy, not a second call to the production gradient implementation.
    evaluate(vector(0).AsConst(), vector(4));
    const double exact_derivative = stability_space.Dotc(vector(1), vector(7));
    for (double delta : {1e-3, 1e-4}) {
      CopyInto(vector(0), vector(6));
      CopyInto(vector(1), vector(6), T(delta), T(1));
      const double plus = evaluate(vector(6).AsConst(), vector(4));
      CopyInto(vector(0), vector(6));
      CopyInto(vector(1), vector(6), T(-delta), T(1));
      const double minus = evaluate(vector(6).AsConst(), vector(5));
      const double error =
          std::abs((plus - minus) / (2 * delta) - exact_derivative);
      EXPECT_LT(error, 2e-7);
      msg::println(
          "CIAH keyframe method={} jk={} delta={} energy_fd_error={:.6e}", name,
          static_cast<int>(algorithm), delta, error);
    }
    calls = 0;
    response.ApplyInto(vector(0).AsConst(), vector(2), potential);
    EXPECT_EQ(calls, 1U);
    response.ApplyInto(vector(1).AsConst(), vector(3), potential);
    double uv = 0, vu = 0;
    for (std::size_t i = 0; i < dimension; ++i) {
      uv += std::real(ArrayConjugate(vector(0).At({i})) * vector(3).At({i}));
      vu += std::real(ArrayConjugate(vector(2).At({i})) * vector(1).At({i}));
    }
    EXPECT_NEAR(uv, vu, 1e-9);
    FillInto(vector(6), T{});
    evaluate(vector(6).AsConst(), vector(4));
    response.GradientInto(vector(5));
    for (std::size_t i = 0; i < dimension; ++i) {
      EXPECT_NEAR(std::abs(vector(4).At({i}) - vector(5).At({i})), 0, 2e-9);
    }
    for (double step : {1e-3, 1e-4, 1e-5}) {
      CopyInto(vector(0).AsConst(), vector(6), T(step));
      evaluate(vector(6).AsConst(), vector(4));
      CopyInto(vector(0).AsConst(), vector(6), T(-step));
      evaluate(vector(6).AsConst(), vector(5));
      double error = 0, norm_error = 0, norm_hv = 0;
      for (std::size_t i = 0; i < dimension; ++i) {
        const auto hv = vector(2).At({i});
        const auto delta =
            hv - (vector(4).At({i}) - vector(5).At({i})) / (2 * step);
        error = std::max(error, std::abs(delta));
        norm_error += std::norm(delta);
        norm_hv += std::norm(hv);
      }
      EXPECT_LT(error, std::max(2e-6, 100 * step * step));
      msg::println(
          "PhysicalHv method={} jk={} layout={} channels={} groups={} n={} "
          "step={} max_abs={:.6e} norm_error={:.6e} bytes={}",
          name, static_cast<int>(algorithm), int(frame.layout), channels,
          response.OrbitalGroups(), n, step, error,
          std::sqrt(norm_error) / std::max(1., std::sqrt(norm_hv)),
          response.Bytes());
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
    evaluate(vector(0).AsConst(), vector(4));
    const auto keyframe_fock = NDArray<const T, 3>(
        matrices.Span().subspan(2 * count, count), {channels, n, n});
    auto packed_fock = NDArray<T, 3>(matrices.Span().subspan(4 * count, count),
                                     {channels, n, n});
    auto strided_fock =
        packed_fock.SliceAxis(1, NDArraySlice::Range({}, {}, -1));
    CopyInto(keyframe_fock, strided_fock);
    response.GradientAtInto(frame, vector(0).AsConst(), strided_fock.AsConst(),
                            vector(5));
    for (std::size_t i = 0; i < dimension; ++i) {
      EXPECT_NEAR(std::abs(vector(4).At({i}) - vector(5).At({i})), 0, 2e-9);
    }
    FillInto(vector(7), T{42});
    auto wrong_frame = frame;
    wrong_frame.identity[0] ^= 1;
    EXPECT_THROW(response.GradientAtInto(wrong_frame, vector(0).AsConst(),
                                         keyframe_fock, vector(7)),
                 ArrayError);
    EXPECT_THROW(response.GradientAtInto(frame, vector(0).AsConst(),
                                         keyframe_fock, vector(0)),
                 ArrayError);
    const T saved_fock = packed_fock.At({0, 0, 0});
    packed_fock.At({0, 0, 0}) = T(std::numeric_limits<double>::quiet_NaN());
    EXPECT_THROW(response.GradientAtInto(frame, vector(0).AsConst(),
                                         packed_fock.AsConst(), vector(7)),
                 ArrayError);
    packed_fock.At({0, 0, 0}) = saved_fock;
    auto broken = [](const auto&, auto, auto out) { out.At({0, 0, 0}) = 0; };
    EXPECT_THROW(response.ApplyInto(vector(0).AsConst(), vector(7), broken),
                 ArrayError);
    EXPECT_THROW(response.ApplyInto(vector(0).AsConst(), vector(0), potential),
                 ArrayError);
    for (std::size_t i = 0; i < dimension; ++i) {
      EXPECT_EQ(vector(7).At({i}), T{42});
    }
    response.ApplyInto(vector(0).AsConst(), vector(7), potential);
    for (std::size_t i = 0; i < dimension; ++i) {
      EXPECT_NEAR(std::abs(vector(2).At({i}) - vector(7).At({i})), 0, 1e-12);
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
  };
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    if constexpr (std::derived_from<Method, RkbSCFOrbitals>) {
      const RkbJKPlan plan(mol.View(), request, algorithm, method.Dirac(),
                           budget.GetAllocator(), context);
      RkbJKWorkspace jk(plan, 1, budget.GetAllocator());
      verify(jk, frame, 1, algorithm);
    } else {
      const JKPlan<double> plan(mol.View(), request, algorithm,
                                GtoSymmetry::kS8, budget.GetAllocator(),
                                context);
      JKWorkspace<double, T> jk(plan, Method::kJKChannels,
                                budget.GetAllocator());
      verify(jk, plan.Frame(), Method::kJKChannels, algorithm);
    }
  }
  const auto live = budget.Stats().live_bytes;
  EXPECT_THROW(
      (SCFResponseWorkspace<T>(reference, method, budget.GetAllocator(),
                               response.Bytes() - 1)),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);
  context.Close();
  runtime.Shutdown();
}

TEST(HF, AutomaticNewtonMonitorsActualCyclesAndOwnsBoundedHistory) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const BasisDigest identity{};
  const SCFIndependentOrbitals orbitals;
  std::array<double, 4> overlap{1, 0, 0, 1}, hcore{-1, .2, .2, 1};
  std::array<double, 12> data{2, 0, 0, 0, -1, .2, .2, 1, 1, 0, 0, 1};
  const auto saved = data;
  std::array<double, 4> effective = hcore;
  std::array<double, 2> occupations{2, 0}, energies{-1, 1};
  const SCFStateView<double> state{frame,
                                   1,
                                   std::span(data).first(4),
                                   std::span(data).subspan(4, 4),
                                   std::span(data).subspan(8),
                                   energies,
                                   occupations};
  const SCFProblemView<double> problem{
      frame, {overlap, {2, 2}}, {hcore, {2, 2}}, 0};
  SCFTRAHOptions options;
  options.direction.radius = .04;
  options.automatic =
      SCFAutoOptions{.minimum_cycles = 2, .window = 3, .maximum_cycles = 8};
  BudgetAllocator budget(SystemAllocator());
  SCFTRAHWorkspace<double> work(
      frame, identity, 2, 1,
      [&](auto, std::size_t i) { return occupations[i]; }, orbitals,
      budget.GetAllocator(), options);
  EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
  const auto live = budget.Stats().live_bytes;
  EXPECT_THROW((SCFTRAHWorkspace<double>(
                   frame, identity, 2, 1,
                   [&](auto, std::size_t i) { return occupations[i]; },
                   orbitals, budget.GetAllocator(), options, work.Bytes() - 1)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);
  auto bad = options;
  bad.automatic->window = 1;
  EXPECT_THROW(bad.Validate(1), ArrayError);
  bad = options;
  bad.automatic->minimum_log_decrease = std::numeric_limits<double>::infinity();
  EXPECT_THROW(bad.Validate(1), ArrayError);
  bad = options;
  bad.automatic->minimum_cycles = 9;
  EXPECT_THROW(bad.Validate(1), ArrayError);
  bad = options;
  bad.automatic->window = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW((SCFTRAHWorkspace<double>(
                   frame, identity, 2, 1,
                   [&](auto, std::size_t i) { return occupations[i]; },
                   orbitals, budget.GetAllocator(), bad)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);
  const auto allocations = budget.Stats().allocations;
  std::size_t builds = 0;
  const auto build = [&](auto current, std::span<double> out) {
    ++builds;
    std::ranges::copy(hcore, current.fock.begin());
    std::ranges::copy(hcore, out.begin());
  };
  const auto density = [&](auto) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        state.Density(0).At({i, j}) = 2 * state.Coefficients(0).At({i, 0}) *
                                      state.Coefficients(0).At({j, 0});
      }
    }
  };
  const auto response = [](const auto&, auto, auto out) { FillInto(out, 0.); };
  SCFReport report;
  const auto reset = [&] {
    work.Reset();
    data = saved;
    effective = hcore;
    report = {};
    report.energy = -2;
    builds = 0;
  };
  const auto sample = [&](std::size_t cycle, double gradient) {
    report.iterations = cycle;
    report.gradient_norm = gradient;
    return work.TryStep(
        state, std::span(effective), 2, orbitals, build, density,
        [&] { return SCFEnergy(problem, state); }, report, 1e-10, response);
  };
  reset();
  for (std::size_t cycle = 0; cycle < 5; ++cycle) {
    EXPECT_FALSE(sample(cycle, std::pow(10., -double(cycle))));
    EXPECT_EQ(data, saved);
    EXPECT_EQ(builds, 0U);
    EXPECT_EQ(report.newton_hessian_calls, 0U);
    if (cycle >= 2) {
      EXPECT_NEAR(report.newton_log_gradient_slope, -1, 1e-14);
    }
  }
  EXPECT_TRUE(sample(5, 1));
  EXPECT_EQ(report.newton_activation, SCFNewtonActivation::kSlowProgress);
  EXPECT_EQ(report.newton_activation_cycle, 5U);
  EXPECT_EQ(report.newton_activations, 1U);
  EXPECT_NEAR(report.newton_log_gradient_slope, 1.5, 1e-14);
  reset();
  for (std::size_t cycle : {0U, 2U, 4U, 6U}) {
    EXPECT_FALSE(sample(cycle, std::pow(10., -double(cycle))));
  }
  EXPECT_NEAR(report.newton_log_gradient_slope, -1, 1e-14);
  EXPECT_FALSE(sample(6, 1));  // A repeated observation is not a new iteration.
  EXPECT_THROW(sample(5, 1), ArrayError);
  EXPECT_TRUE(sample(8, 1e-8));
  EXPECT_EQ(report.newton_activation, SCFNewtonActivation::kCycleLimit);
  EXPECT_EQ(report.newton_activation_cycle, 8U);
  EXPECT_NEAR(report.newton_log_gradient_slope, -1, 1e-14);
  reset();
  EXPECT_THROW(sample(0, std::numeric_limits<double>::quiet_NaN()), ArrayError);
  EXPECT_FALSE(sample(0, 1));
  EXPECT_FALSE(sample(1, 1));
  EXPECT_TRUE(sample(2, 1));
  EXPECT_EQ(report.newton_activations, 1U);
  EXPECT_NEAR(report.newton_log_gradient_slope, 0, 1e-14);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, AutomaticSequenceAdmitsBothWorkspacesAndKeepsStagesOrdered) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const BasisDigest identity{};
  const SCFIndependentOrbitals orbitals;
  std::array<double, 4> overlap{1, 0, 0, 1}, hcore{-1, .2, .2, 1};
  std::array<double, 12> data{2, 0, 0, 0, -1, .2, .2, 1, 1, 0, 0, 1};
  const auto saved = data;
  std::array<double, 4> effective = hcore;
  std::array<double, 2> occupations{2, 0}, energies{-1, 1};
  const SCFStateView<double> state{frame,
                                   1,
                                   std::span(data).first(4),
                                   std::span(data).subspan(4, 4),
                                   std::span(data).subspan(8),
                                   energies,
                                   occupations};
  const SCFProblemView<double> problem{
      frame, {overlap, {2, 2}}, {hcore, {2, 2}}, 0};
  SCFAuto strategy;
  strategy.soscf.start_gradient = 1;
  strategy.soscf.max_step = .01;
  strategy.trah.max_steps = 1;
  strategy.trah.automatic =
      SCFAutoOptions{.minimum_cycles = 3, .window = 2, .maximum_cycles = 3};
  BudgetAllocator budget(SystemAllocator());
  const auto occupation = [&](auto, std::size_t i) { return occupations[i]; };
  SCFAutoWorkspace<double> work(frame, identity, 2, 1, occupation, orbitals,
                                budget.GetAllocator(), strategy.soscf,
                                strategy.trah);
  EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
  const auto live = budget.Stats().live_bytes;
  EXPECT_THROW(
      (SCFAutoWorkspace<double>(frame, identity, 2, 1, occupation, orbitals,
                                budget.GetAllocator(), strategy.soscf,
                                strategy.trah, work.Bytes() - 1)),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);
  auto invalid = strategy.trah;
  invalid.automatic.reset();
  const auto before_invalid = budget.Stats().allocations;
  EXPECT_THROW((SCFAutoWorkspace<double>(frame, identity, 2, 1, occupation,
                                         orbitals, budget.GetAllocator(),
                                         strategy.soscf, invalid)),
               ArrayError);
  EXPECT_EQ(budget.Stats().allocations, before_invalid);
  work.Validate(problem, state, orbitals, SCFOptions{});
  work.Reset();
  EXPECT_TRUE(work.PreserveMixingHistoryOnReset());
  const auto allocations = budget.Stats().allocations;
  const auto build = [&](auto current, std::span<double> out) {
    std::ranges::copy(hcore, current.fock.begin());
    std::ranges::copy(hcore, out.begin());
  };
  const auto density = [&](auto) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        state.Density(0).At({i, j}) = 2 * state.Coefficients(0).At({i, 0}) *
                                      state.Coefficients(0).At({j, 0});
      }
    }
  };
  const auto response = [](const auto&, auto, auto out) { FillInto(out, 0.); };
  SCFReport report;
  const auto step = [&](std::size_t cycle) {
    report.iterations = cycle;
    report.gradient_norm = .5;
    report.energy = SCFEnergy(problem, state);
    return work.TryStep(
        state, std::span(effective), 2, orbitals, build, density,
        [&] { return SCFEnergy(problem, state); }, report, 1e-10, response);
  };
  report.diis_kind = DIISKind::kEDIIS;
  EXPECT_FALSE(step(1));
  EXPECT_EQ(data, saved);
  EXPECT_EQ(report.soscf_starts, 0U);
  report.diis_kind = DIISKind::kCDIIS;
  EXPECT_TRUE(step(2));
  EXPECT_EQ(report.soscf_starts, 1U);
  EXPECT_EQ(report.soscf_activation_cycle, 2U);
  EXPECT_EQ(report.newton_activations, 0U);
  EXPECT_FALSE(work.PreserveMixingHistoryOnReset());
  EXPECT_TRUE(step(3));
  EXPECT_EQ(report.newton_activation_cycle, 3U);
  EXPECT_EQ(report.newton_activation, SCFNewtonActivation::kCycleLimit);
  const auto soscf_trials = report.soscf_trials;
  EXPECT_FALSE(step(4));
  EXPECT_EQ(report.newton_fallbacks, 1U);
  EXPECT_EQ(report.soscf_trials, soscf_trials);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, AutomaticSequenceComposesEnergyMixingSOSCFAndTRAHForFiveMethods) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto check = [&](auto method) {
    method.WithBackend(GtoBackend::kLibcint);
    const auto reference = method.Run();
    ASSERT_TRUE(reference.Report().converged);
    for (auto kind : {DIISKind::kEDIIS, DIISKind::kADIIS}) {
      SCFOptions controls;
      controls.max_cycles = 128;
      controls.diis = kind;
      controls.diis_switch_gradient = .1;
      SCFAuto strategy;
      strategy.soscf.max_step = .01;
      strategy.soscf.start_gradient = .1;
      strategy.trah.automatic =
          SCFAutoOptions{.minimum_cycles = 3, .window = 2, .maximum_cycles = 3};
      const auto result =
          method.WithOptions(controls).RunWithOptimizer(strategy);
      const auto& report = result.Report();
      ASSERT_TRUE(report.converged);
      EXPECT_NEAR(report.energy, reference.Report().energy, 1e-9);
      EXPECT_LE(report.gradient_norm, controls.gradient_tolerance);
      EXPECT_LE(report.orthogonality_error, 1e-9);
      EXPECT_EQ(report.diis_kind, DIISKind::kCDIIS);
      EXPECT_EQ(report.diis_switches, 1U);
      EXPECT_GT(report.soscf_steps, 0U);
      EXPECT_LE(report.diis_switch_cycle, report.soscf_activation_cycle);
      if constexpr (std::same_as<decltype(method), RHF>) {
        EXPECT_GT(report.energy_diis_steps, 0U);
        EXPECT_GT(report.newton_steps, 0U);
        EXPECT_LT(report.soscf_activation_cycle,
                  report.newton_activation_cycle);
      }
    }
  };
  check(RHF(water));
  check(UHF(li));
  check(ROHF(li));
  check(GHF(li));
  check(DHF(li));
}

TEST(HF, AutomaticSequenceEscapesSquareH4InternalSaddle) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 1.5, 0, 0)
                            .Atom("H", 0, 1.5, 0)
                            .Atom("H", 1.5, 1.5, 0)
                            .Basis("sto-3g")
                            .Build();
  // PySCF 2.14 core orbitals with a .08-radian HOMO/LUMO rotation.
  const std::array<double, 16> initial{
      1.41117439873706,    .39862961665218566, .22212541209493264,
      -.79041936998994666, .39862961665218566, .31745278290604395,
      .30330224584106918,  .22212541209492884, .22212541209493264,
      .30330224584106918,  .31745278290604356, .39862961665218255,
      -.79041936998994666, .22212541209492884, .39862961665218255,
      1.4111743987370666};
  RHF method(molecule);
  const std::array density{DensityView<double>{
      method.Frame(), NDArray<const double, 2>(initial, {4, 4}),
      DensitySymmetry::kHermitian}};
  SCFOptions controls;
  controls.max_cycles = 128;
  method.WithBackend(GtoBackend::kLibcint)
      .WithJK(JKAlgorithm::kInCore)
      .WithOptions(controls)
      .WithInitialDensity(density);
  const auto conventional = method.Run();
  ASSERT_TRUE(conventional.Report().converged);
  SCFStabilityOptions search;
  search.eigen.block_size = search.eigen.max_subspace = 4;
  const auto saddle = AnalyzeStability(method, conventional, search);
  ASSERT_EQ(saddle.status, SCFStabilityStatus::kUnstable);
  EXPECT_NEAR(conventional.Report().energy, -1.627301193961413, 1e-9);
  EXPECT_NEAR(saddle.root.value, -.693783945172241, 1e-8);
  controls.diis = DIISKind::kADIIS;
  controls.diis_switch_gradient = .1;
  const auto improved =
      method.WithOptions(controls).RunWithOptimizer(SCFAuto{});
  ASSERT_TRUE(improved.Report().converged);
  EXPECT_GT(improved.Report().soscf_steps, 0U);
  EXPECT_NEAR(improved.Report().energy, -1.713998642165922, 1e-9);
  EXPECT_LT(improved.Report().energy, conventional.Report().energy - .08);
  const auto final = AnalyzeStability(method, improved, search);
  EXPECT_EQ(final.status, SCFStabilityStatus::kNoInstabilityFound);
  EXPECT_NEAR(final.root.value, .675304993549949, 1e-8);
  EXPECT_TRUE(final.root.verified);
  EXPECT_LT(final.root.residual, 1e-8);
}

TEST(HF, AutomaticNewtonUsesOrdinaryFiveMethodEntryAndPreservesEasyRun) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto check = [&](const auto& prototype) {
    using Method = std::remove_cvref_t<decltype(prototype)>;
    Method method(prototype.Molecule());
    method.WithBackend(GtoBackend::kLibcint);
    const auto reference = method.Run();
    ASSERT_TRUE(reference.Report().converged);
    const auto easy = method.RunWithOptimizer(SCFTRAH::Automatic());
    ASSERT_TRUE(easy.Report().converged);
    EXPECT_EQ(easy.Report().newton_activations, 0U);
    EXPECT_EQ(easy.Report().newton_hessian_calls, 0U);
    EXPECT_DOUBLE_EQ(easy.Report().energy, reference.Report().energy);
    EXPECT_EQ(easy.Report().exact_fock_calls,
              reference.Report().exact_fock_calls);
    const SCFAutoOptions policy{
        .minimum_cycles = 1, .window = 2, .maximum_cycles = 1};
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      method.WithJK(algorithm);
      const auto verify = [&](auto optimizer) {
        const auto result = method.RunWithOptimizer(optimizer);
        ASSERT_TRUE(result.Report().converged);
        EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9);
        EXPECT_LE(result.Report().gradient_norm, 1e-7);
        EXPECT_LE(result.Report().orthogonality_error, 1e-9);
        EXPECT_EQ(result.Report().newton_activation_cycle, 1U);
        EXPECT_EQ(result.Report().newton_activation,
                  SCFNewtonActivation::kCycleLimit);
        EXPECT_GT(result.Report().newton_steps, 0U);
        using T = typename Method::Scalar;
        std::array<DensityView<T>, 2> densities{};
        for (std::size_t h = 0; h < result.Channels(); ++h) {
          densities[h] = {result.Frame(), result.Density(h),
                          DensitySymmetry::kHermitian};
        }
        Method restarted_method(prototype.Molecule());
        restarted_method.WithBackend(GtoBackend::kLibcint)
            .WithJK(algorithm)
            .WithInitialDensity(std::span(densities).first(result.Channels()));
        const auto restarted = restarted_method.RunWithOptimizer(optimizer);
        EXPECT_TRUE(restarted.Report().converged);
        EXPECT_NEAR(restarted.Report().energy, reference.Report().energy, 1e-9);
      };
      verify(SCFTRAH::Automatic(policy));
      verify(SCFAH::Automatic(policy));
      verify(SCFCIAH::Automatic(policy));
      SCFAuto sequence;
      sequence.trah.automatic = policy;
      verify(sequence);
    }
  };
  check(RHF(water));
  check(UHF(li));
  check(ROHF(li));
  check(GHF(li));
  check(DHF(li));
  const auto n2 = Mole::Create()
                      .Atom("N", 0, 0, 0)
                      .Atom("N", 0, 0, 2.5)
                      .Basis("sto-3g")
                      .Build();
  SCFOptions strict;
  strict.energy_tolerance = 1e-12;
  strict.gradient_tolerance = strict.density_tolerance = 1e-10;
  RHF method(n2);
  method.WithBackend(GtoBackend::kLibcint).WithOptions(strict);
  const auto conventional = method.Run();
  const auto monitored = method.RunWithOptimizer(SCFTRAH::Automatic());
  ASSERT_TRUE(conventional.Report().converged);
  ASSERT_TRUE(monitored.Report().converged);
  EXPECT_EQ(monitored.Report().newton_activations, 0U);
  EXPECT_EQ(monitored.Report().exact_fock_calls,
            conventional.Report().exact_fock_calls);
  EXPECT_EQ(monitored.Report().iterations, conventional.Report().iterations);
  EXPECT_DOUBLE_EQ(monitored.Report().energy, conventional.Report().energy);
}
TEST(HF, StableOPTTransfersToExplicitUHFAndRestoresTargetOnFailure) {
  const auto retained = [] {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 2.5)
                         .Basis("sto-3g")
                         .Build();
    RHF source(mol);
    const auto original = source.WithBackend(GtoBackend::kLibcint).Run();
    UHF target(mol);
    SCFOptions convergence;
    convergence.max_cycles = 128;
    convergence.energy_tolerance = 1e-12;
    convergence.gradient_tolerance = convergence.density_tolerance = 1e-9;
    const auto previous = target.WithBackend(GtoBackend::kLibcint)
                              .WithOptions(convergence)
                              .WithInitialGuess(InitialGuessKind::kCore)
                              .Run();
    EXPECT_TRUE(original.Report().converged);
    SCFStableOPTOptions options;
    options.stability.channel = SCFStabilityChannel::kRHFSpinBreaking;
    options.stability.eigen.nroots = 5;
    options.max_cycles = 0;
    const auto limited = source.StableOPT(target, options);
    EXPECT_EQ(limited.status, SCFStableOPTStatus::kIterationLimit);
    EXPECT_FALSE(limited.changed_method);
    EXPECT_EQ(limited.cycles, 0U);
    EXPECT_EQ(limited.energy_evaluations, 0U);
    EXPECT_EQ(limited.result.Density().StorageBegin(),
              original.Density().StorageBegin());
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              previous.Density().StorageBegin());
    options.max_cycles = 1;
    auto reject = options;
    reject.step.max_step = reject.step.minimum_step = 1000;
    reject.step.max_trials = 1;
    const auto rejected = source.StableOPT(target, reject);
    EXPECT_EQ(rejected.status, SCFStableOPTStatus::kStepRejected);
    EXPECT_FALSE(rejected.changed_method);
    EXPECT_EQ(rejected.external_jk_calls, 3U);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              previous.Density().StorageBegin());
    auto fail = convergence;
    fail.max_cycles = 1;
    target.WithOptions(fail);
    const auto failed = source.StableOPT(target, options);
    EXPECT_EQ(failed.status, SCFStableOPTStatus::kSCFFailed);
    EXPECT_FALSE(failed.changed_method);
    EXPECT_FALSE(failed.last_scf.converged);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              previous.Density().StorageBegin());
    target.WithOptions(convergence).WithBackend(static_cast<GtoBackend>(255));
    EXPECT_ANY_THROW(source.StableOPT(target, options));
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              previous.Density().StorageBegin());
    target.WithBackend(GtoBackend::kLibcint).WithSpin(2);
    EXPECT_THROW(source.StableOPT(target, options), ArrayError);
    target.WithSpin(0);
    const auto other = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("H", 0, 0, 2.6)
                           .Basis("sto-3g")
                           .Build();
    UHF mismatch(other);
    EXPECT_THROW(source.StableOPT(mismatch, options), ArrayError);
    const auto optimized = source.StableOPT(target, options);
    EXPECT_TRUE(optimized.changed_method);
    EXPECT_EQ(optimized.cycles, 1U);
    EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
    EXPECT_EQ(optimized.result.Channels(), 2U);
    EXPECT_EQ(optimized.result.Identity(), target.Identity());
    EXPECT_NEAR(optimized.result.Report().energy, -.9338672047673868, 1e-9);
    EXPECT_TRUE(optimized.external_stability.has_value());
    EXPECT_EQ(optimized.external_stability->channel,
              SCFStabilityChannel::kRHFSpinBreaking);
    EXPECT_EQ(optimized.external_stability->status,
              SCFStabilityStatus::kUnstable);
    EXPECT_EQ(optimized.stability.channel, SCFStabilityChannel::kInternal);
    EXPECT_EQ(optimized.external_jk_calls, 3 * optimized.energy_evaluations);
    EXPECT_EQ(optimized.exact_fock_calls, optimized.last_scf.exact_fock_calls);
    EXPECT_EQ(optimized.hessian_calls,
              optimized.external_stability->eigen.solve.work.a_calls +
                  optimized.stability.eigen.solve.work.a_calls +
                  optimized.last_scf.newton_hessian_calls);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              optimized.result.Density().StorageBegin());
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              original.Density().StorageBegin());
    auto invalid_target_subspace = options;
    invalid_target_subspace.stability.eigen.nroots = 1;
    invalid_target_subspace.stability.eigen.max_subspace = 1;
    invalid_target_subspace.stability.eigen.restart_keep = 1;
    // Valid in the one-dimensional RHF sector, invalid in the two-dimensional
    // UHF search. The already accepted SCF result survives the later error.
    EXPECT_THROW(source.StableOPT(target, invalid_target_subspace), ArrayError);
    EXPECT_TRUE(target.LatestResult().Report().converged);
    EXPECT_NEAR(target.LatestResult().Report().energy, -.9338672047673868,
                1e-9);
    // Original hcore initial guess is restored, rather than retaining the
    // symmetry-broken candidate as an implicit next-run setting.
    const auto replay = target.Run();
    EXPECT_NEAR(replay.Report().energy, previous.Report().energy, 1e-10);
    EXPECT_NEAR(previous.Report().energy, original.Report().energy, 1e-10);
    const auto relativistic = source.Run(SFX2C1e{});
    EXPECT_THROW(source.StableOPT(target, options), ArrayError);
    const auto sf = source.StableOPT(target, options, SFX2C1e{});
    EXPECT_TRUE(sf.changed_method);
    EXPECT_TRUE(sf.result.Report().converged);
    EXPECT_EQ(sf.result.Identity(), SFX2C1e{}.Identity(target.Identity()));
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              relativistic.Density().StorageBegin());
    return optimized.result;
  }();
  EXPECT_TRUE(retained.Report().converged);
  EXPECT_NEAR(retained.Report().energy, -.9338672047673868, 1e-9);
}

TEST(HF, StableOPTExplicitTargetDoesNotRunWhenExternalChannelIsStable) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g")
                       .Build();
  RHF source(mol);
  const auto original = source.WithBackend(GtoBackend::kLibcint).Run();
  UHF target(mol);
  const auto report = source.StableOPT(target);
  EXPECT_FALSE(report.changed_method);
  EXPECT_EQ(report.status, SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_EQ(report.cycles, 0U);
  EXPECT_EQ(report.energy_evaluations, 0U);
  EXPECT_EQ(report.result.Density().StorageBegin(),
            original.Density().StorageBegin());
  EXPECT_THROW(target.LatestResult(), ArrayError);
}

TEST(HF, MemberStabilityAndStableOPTUseLatestResultAndKeepOldSnapshots) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.5)
                       .Basis("sto-3g")
                       .Build();
  UHF method(mol);
  EXPECT_THROW(method.Stability(), ArrayError);
  SCFOptions scf;
  scf.max_cycles = 128;
  scf.energy_tolerance = 1e-12;
  scf.gradient_tolerance = scf.density_tolerance = 1e-9;
  const auto original =
      method.WithBackend(GtoBackend::kLibcint).WithOptions(scf).Run();
  ASSERT_TRUE(original.Report().converged);
  const auto saved = original.Density().At({0, 0});
  SCFStabilityOptions search;
  search.eigen.nroots = 5;
  const auto analysis = method.Stability(search);
  EXPECT_EQ(analysis.step.stability.eigen.converged_roots, 2U);
  EXPECT_EQ(analysis.step.stability.status, SCFStabilityStatus::kUnstable);
  EXPECT_TRUE(analysis.step.accepted);
  EXPECT_LT(analysis.step.energy, original.Report().energy);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            original.Density().StorageBegin());
  SCFStableOPTOptions limited;
  limited.max_cycles = 0;
  limited.stability = search;
  const auto exhausted = method.StableOPT(limited);
  EXPECT_EQ(exhausted.status, SCFStableOPTStatus::kIterationLimit);
  EXPECT_EQ(exhausted.cycles, 0U);
  EXPECT_EQ(exhausted.energy_evaluations, 0U);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            original.Density().StorageBegin());
  SCFStableOPTOptions multi;
  multi.stability = search;
  const auto optimized = method.StableOPT(multi);
  EXPECT_EQ(optimized.stability.eigen.converged_roots, 2U);
  EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_GT(optimized.cycles, 0U);
  EXPECT_LT(optimized.result.Report().energy, original.Report().energy - .1);
  EXPECT_TRUE(optimized.result.Report().converged);
  EXPECT_GT(optimized.exact_fock_calls, optimized.energy_evaluations);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            optimized.result.Density().StorageBegin());
  EXPECT_EQ(original.Density().At({0, 0}), saved);
  EXPECT_EQ(method.Stability().step.stability.status,
            SCFStabilityStatus::kNoInstabilityFound);
  method.WithSpin(2);
  EXPECT_THROW(method.Stability(), ArrayError);
  EXPECT_THROW(method.StableOPT(), ArrayError);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            optimized.result.Density().StorageBegin());
}

TEST(HF, UHFStableOPTUsesExplicitGHFTargetAndPreservesSnapshots) {
  const auto retained = [] {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 2.5)
                         .Basis("sto-3g")
                         .Build();
    UHF source(mol);
    source.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto reference = source.Run();
    EXPECT_TRUE(reference.Report().converged);
    GHF target(mol);
    SCFOptions convergence;
    convergence.max_cycles = 128;
    convergence.energy_tolerance = 1e-12;
    convergence.gradient_tolerance = convergence.density_tolerance = 1e-9;
    target.WithOptions(convergence)
        .WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto original = target.Run();
    SCFStableOPTOptions options;
    options.stability.eigen.block_size = 32;
    options.stability.eigen.nroots = 5;
    const auto diagnostic = source.Stability(target, options.stability);
    EXPECT_TRUE(diagnostic.step.accepted);
    EXPECT_EQ(diagnostic.step.stability.status, SCFStabilityStatus::kUnstable);
    EXPECT_LT(diagnostic.step.energy, reference.Report().energy);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              original.Density().StorageBegin());
    options.max_cycles = 0;
    const auto diagnosis = source.StableOPT(target, options);
    EXPECT_FALSE(diagnosis.changed_method);
    EXPECT_EQ(diagnosis.status, SCFStableOPTStatus::kIterationLimit);
    EXPECT_EQ(diagnosis.result.Report().energy, reference.Report().energy);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              original.Density().StorageBegin());
    options.max_cycles = 1;
    options.step.max_step = 1000;
    options.step.max_trials = 1;
    const auto rejected = source.StableOPT(target, options);
    EXPECT_EQ(rejected.status, SCFStableOPTStatus::kStepRejected);
    EXPECT_FALSE(rejected.changed_method);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              original.Density().StorageBegin());
    options.step = {};
    convergence.max_cycles = 1;
    target.WithOptions(convergence);
    const auto failed = source.StableOPT(target, options);
    EXPECT_EQ(failed.status, SCFStableOPTStatus::kSCFFailed);
    EXPECT_FALSE(failed.changed_method);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              original.Density().StorageBegin());
    convergence.max_cycles = 128;
    target.WithOptions(convergence).WithBackend(static_cast<GtoBackend>(255));
    EXPECT_ANY_THROW(source.StableOPT(target, options));
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              original.Density().StorageBegin());
    target.WithBackend(GtoBackend::kLibcint);
    const auto optimized = source.StableOPT(target, options);
    EXPECT_TRUE(optimized.changed_method);
    EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
    EXPECT_EQ(optimized.cycles, 1U);
    EXPECT_TRUE(optimized.result.Report().converged);
    EXPECT_NEAR(optimized.result.Report().energy, -.9338672047673868, 1e-10);
    EXPECT_EQ(optimized.result.Identity(), target.Identity());
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              optimized.result.Density().StorageBegin());
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
    const auto repeated = target.Run();
    EXPECT_NEAR(repeated.Report().energy, original.Report().energy, 1e-10);
    const auto sf = source.Run(SFX2C1e{});
    EXPECT_THROW(source.StableOPT(target, options), ArrayError);
    const auto sf_optimized = source.StableOPT(target, options, SFX2C1e{});
    EXPECT_TRUE(sf_optimized.changed_method);
    EXPECT_EQ(sf_optimized.result.Identity(),
              SFX2C1e{}.Identity(target.Identity()));
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              sf.Density().StorageBegin());
    return optimized.result;
  }();
  EXPECT_TRUE(retained.Report().converged);
  EXPECT_NEAR(retained.Report().energy, -.9338672047673868, 1e-10);
}

TEST(HF, UHFStableOPTFindsNoncollinearGHFMinimumForTriangularHydrogen) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 2, 0, 0)
                       .Atom("H", 1, 1.7320508075688772, 0)
                       .Basis("sto-3g")
                       .Build();
  SCFOptions convergence;
  convergence.max_cycles = 128;
  convergence.energy_tolerance = 1e-12;
  convergence.gradient_tolerance = convergence.density_tolerance = 1e-9;
  UHF source(mol);
  source.WithOptions(convergence)
      .WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = source.RunWithOptimizer(SCFCIAH{});
  ASSERT_TRUE(reference.Report().converged);
  SCFStableOPTOptions options;
  options.max_cycles = 1;
  options.stability.eigen.nroots = 5;
  options.stability.eigen.max_subspace = options.stability.eigen.block_size =
      options.stability.eigen.restart_keep = 64;
  const auto internal = AnalyzeStability(source, reference, options.stability);
  ASSERT_EQ(internal.status, SCFStabilityStatus::kNoInstabilityFound);
  EXPECT_GT(internal.root.value, .9);
  for (const auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
    GHF target(mol);
    target.WithOptions(convergence)
        .WithBackend(GtoBackend::kLibcint)
        .WithJK(algorithm);
    options.stability.channel = SCFStabilityChannel::kUHFSpinMixing;
    const auto external = source.Stability(target, options.stability);
    EXPECT_EQ(external.step.stability.channel,
              SCFStabilityChannel::kUHFSpinMixing);
    const auto embedded = target.EmbedReference(source, reference);
    target.WithResponse(embedded, [&](auto&&, std::size_t available) {
      SCFResponseWorkspace<std::complex<double>> physical(
          embedded, GHF::SpinMixingOrbitals(embedded), mol.GetAllocator(),
          available);
      EXPECT_EQ(physical.Coordinates(), 5U);
      for (const auto pair : physical.Chart(0).Pairs()) {
        EXPECT_NE(pair[0] % 2, pair[1] % 2);
      }
      return 0;
    });
    ASSERT_EQ(external.step.stability.status, SCFStabilityStatus::kUnstable);
    EXPECT_NEAR(external.step.stability.root.value, -.0182858440348765, 1e-10);
    const auto optimized = source.StableOPT(target, options);
    ASSERT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
    EXPECT_TRUE(optimized.changed_method);
    ASSERT_TRUE(optimized.external_stability.has_value());
    EXPECT_EQ(optimized.external_stability->channel,
              SCFStabilityChannel::kUHFSpinMixing);
    EXPECT_NEAR(optimized.external_stability->root.value,
                external.step.stability.root.value, 1e-10);
    EXPECT_EQ(optimized.stability.channel, SCFStabilityChannel::kInternal);
    EXPECT_THROW(AnalyzeStability(target, optimized.result, options.stability),
                 ArrayError);
    EXPECT_EQ(optimized.cycles, 1U);
    EXPECT_NEAR(optimized.result.Report().energy, -1.4002716366173207, 1e-10);
    EXPECT_LT(optimized.result.Report().energy,
              reference.Report().energy - .002);
    double spin_mixing = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 3; j < 6; ++j) {
        spin_mixing = std::max(spin_mixing,
                               std::abs(optimized.result.Density().At({i, j})));
      }
    }
    EXPECT_GT(spin_mixing, .1);
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
  }
}

TEST(HF, RHFRealToComplexPreservesRestrictionAndOwnsItsResult) {
  const auto retained = [] {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 2.5, 0, 0)
                         .Atom("H", 2.5, 2.5, 0)
                         .Atom("H", 0, 2.5, 0)
                         .Basis("sto-3g")
                         .Build();
    SCFOptions convergence;
    convergence.max_cycles = 128;
    convergence.energy_tolerance = 1e-12;
    convergence.gradient_tolerance = convergence.density_tolerance = 1e-9;
    RHF source(mol);
    source.WithOptions(convergence)
        .WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto reference = source.RunWithOptimizer(SCFCIAH{});
    EXPECT_TRUE(reference.Report().converged);
    std::optional<SCFResult<std::complex<double>>> saved;
    for (const auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      ComplexRHF target(mol);
      target.WithOptions(convergence)
          .WithBackend(GtoBackend::kLibcint)
          .WithJK(algorithm);
      SCFStableOPTOptions options;
      options.max_cycles = 1;
      options.stability.channel = SCFStabilityChannel::kRHFRealToComplex;
      options.stability.eigen.nroots = options.stability.eigen.block_size =
          options.stability.eigen.max_subspace =
              options.stability.eigen.restart_keep = 32;
      const auto embedded = target.EmbedReference(source, reference);
      EXPECT_EQ(embedded.Frame(), reference.Frame());
      EXPECT_EQ(embedded.Channels(), 1U);
      EXPECT_NE(embedded.Identity(), reference.Identity());
      for (const auto occupation : embedded.Occupations()) {
        EXPECT_TRUE(occupation == 0 || occupation == 2);
      }
      const auto candidate = source.Stability(target, options.stability);
      EXPECT_EQ(candidate.step.stability.status, SCFStabilityStatus::kUnstable);
      EXPECT_NEAR(candidate.step.stability.root.value, -.001963630145774,
                  1e-10);
      EXPECT_TRUE(candidate.step.accepted);
      EXPECT_LT(candidate.step.energy, reference.Report().energy);
      EXPECT_THROW(target.LatestResult(), ArrayError);
      const auto result = source.StableOPT(target, options);
      EXPECT_EQ(result.status, SCFStableOPTStatus::kNoInstabilityFound);
      EXPECT_TRUE(result.changed_method);
      EXPECT_EQ(result.cycles, 1U);
      EXPECT_EQ(result.stability.channel, SCFStabilityChannel::kInternal);
      EXPECT_GT(result.stability.root.value, .001);
      EXPECT_TRUE(result.external_stability.has_value());
      EXPECT_TRUE(result.result.Report().converged);
      EXPECT_NEAR(result.result.Report().energy, -1.401098906928518, 1e-9);
      EXPECT_LE(result.result.Report().gradient_norm, 1e-9);
      double imaginary = 0;
      for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
          imaginary = std::max(
              imaginary, std::abs(result.result.Density().At({i, j}).imag()));
        }
      }
      EXPECT_GT(imaginary, .01);
      EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
                reference.Density().StorageBegin());
      EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
                result.result.Density().StorageBegin());
      EXPECT_THROW(AnalyzeStability(target, result.result, options.stability),
                   ArrayError);
      options.stability.channel = SCFStabilityChannel::kUHFRealToComplex;
      EXPECT_THROW(AnalyzeStability(target, embedded, options.stability),
                   ArrayError);
      saved = result.result;
    }
    return *saved;
  }();
  EXPECT_NEAR(retained.Report().energy, -1.401098906928518, 1e-9);
  EXPECT_TRUE(std::isfinite(retained.Density().At({0, 0}).real()));
}

TEST(HF, ComplexRHFSupportsOrdinaryRunScalarRelativityAndRankLoss) {
  for (const bool ghost : {false, true}) {
    const auto mol = ghost ? Mole::Create()
                                 .Atom("H", 0, 0, 0)
                                 .Atom("H", 0, 0, .74)
                                 .GhostAtom("H", 0, 0, 0)
                                 .Basis("sto-3g")
                                 .Build()
                           : Mole::Create()
                                 .Atom("H", 0, 0, 0)
                                 .Atom("H", 0, 0, .74)
                                 .Basis("sto-3g")
                                 .Build();
    RHF source(mol);
    const auto reference = source.WithBackend(GtoBackend::kLibcint).Run();
    ASSERT_TRUE(reference.Report().converged);
    ComplexRHF target(mol);
    const auto ordinary = target.WithBackend(GtoBackend::kLibcint).Run();
    EXPECT_TRUE(ordinary.Report().converged);
    EXPECT_NEAR(ordinary.Report().energy, reference.Report().energy, 1e-10);
    EXPECT_EQ(ordinary.Report().rank, 2U);
    const auto embedded = target.EmbedReference(source, reference);
    EXPECT_EQ(embedded.Report().rank, 2U);
    EXPECT_NEAR(embedded.Density().At({0, 0}).real(),
                reference.Density().At({0, 0}), 1e-14);
    const auto diagnostic = source.Stability(target);
    EXPECT_EQ(diagnostic.step.stability.channel,
              SCFStabilityChannel::kRHFRealToComplex);
    EXPECT_EQ(diagnostic.step.stability.status,
              SCFStabilityStatus::kNoInstabilityFound);
    const auto optimized = source.StableOPT(target);
    EXPECT_FALSE(optimized.changed_method);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              ordinary.Density().StorageBegin());
    if (!ghost) {
      const auto sf = source.Run(SFX2C1e{});
      EXPECT_THROW(target.EmbedReference(source, sf), ArrayError);
      const auto sf_embedded = target.EmbedReference(source, sf, SFX2C1e{});
      const auto sf_result = target.Run(SFX2C1e{});
      EXPECT_TRUE(sf_result.Report().converged);
      EXPECT_EQ(sf_embedded.Identity(), sf_result.Identity());
      EXPECT_NEAR(sf_result.Report().energy, sf.Report().energy, 1e-10);
    }
  }
}

TEST(HF, UHFRealToComplexNegativeModeRestartsSquareHydrogen) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 2.5, 0, 0)
                       .Atom("H", 2.5, 2.5, 0)
                       .Atom("H", 0, 2.5, 0)
                       .Basis("sto-3g")
                       .Build();
  SCFOptions convergence;
  convergence.max_cycles = 128;
  convergence.energy_tolerance = 1e-12;
  convergence.gradient_tolerance = convergence.density_tolerance = 1e-9;
  UHF source(mol);
  source.WithOptions(convergence)
      .WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = source.RunWithOptimizer(SCFCIAH{});
  ASSERT_TRUE(reference.Report().converged);
  SCFStableOPTOptions options;
  options.max_cycles = 1;
  options.stability.channel = SCFStabilityChannel::kUHFRealToComplex;
  options.stability.eigen.nroots = options.stability.eigen.block_size =
      options.stability.eigen.restart_keep =
          options.stability.eigen.max_subspace = 64;
  for (const auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    GHF target(mol);
    target.WithOptions(convergence)
        .WithBackend(GtoBackend::kLibcint)
        .WithJK(algorithm);
    const auto candidate = source.Stability(target, options.stability);
    ASSERT_EQ(candidate.step.stability.status, SCFStabilityStatus::kUnstable);
    ASSERT_TRUE(candidate.step.accepted);
    EXPECT_NEAR(candidate.step.stability.root.value, -.00098181507288732,
                1e-10);
    EXPECT_LT(candidate.step.energy, reference.Report().energy - 1e-6);
    double imaginary = 0;
    for (const auto value : candidate.density.Span()) {
      imaginary = std::max(imaginary, std::abs(value.imag()));
    }
    EXPECT_GT(imaginary, .09);
    EXPECT_THROW(target.LatestResult(), ArrayError);
    const auto result = source.StableOPT(target, options);
    ASSERT_EQ(result.status, SCFStableOPTStatus::kNoInstabilityFound);
    ASSERT_TRUE(result.changed_method);
    ASSERT_TRUE(result.external_stability.has_value());
    EXPECT_EQ(result.external_stability->channel, options.stability.channel);
    EXPECT_NEAR(result.external_stability->root.value,
                candidate.step.stability.root.value, 1e-10);
    EXPECT_EQ(result.cycles, 1U);
    EXPECT_EQ(result.stability.channel, SCFStabilityChannel::kInternal);
    EXPECT_GE(result.stability.root.value, -1e-6);
    EXPECT_TRUE(result.result.Report().converged);
    EXPECT_NEAR(result.result.Report().energy, -1.8690279428910588, 1e-9);
    EXPECT_LE(result.result.Report().gradient_norm, 1e-9);
    EXPECT_LT(result.result.Report().energy, reference.Report().energy - .4);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              result.result.Density().StorageBegin());
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
    EXPECT_GT(result.exact_fock_calls, 0U);
    EXPECT_GT(result.hessian_calls, 0U);
  }
}

TEST(HF, UHFStableOPTLeavesEmptyGHFTargetUntouchedForStableSource) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g")
                       .Build();
  UHF source(mol);
  const auto reference = source.WithBackend(GtoBackend::kLibcint).Run();
  GHF target(mol);
  target.WithBackend(GtoBackend::kLibcint);
  const auto diagnostic = source.Stability(target);
  EXPECT_FALSE(diagnostic.step.accepted);
  const auto report = source.StableOPT(target);
  EXPECT_FALSE(report.changed_method);
  EXPECT_EQ(report.status, SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_EQ(report.cycles, 0U);
  EXPECT_EQ(report.result.Report().energy, reference.Report().energy);
  EXPECT_THROW(target.LatestResult(), ArrayError);
  EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
}

TEST(HF, UHFEmbeddingPreservesDeterminantAndRetainedMetricSpace) {
  const auto retained = [] {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 2.5)
                         .GhostAtom("H", 0, 0, 0)
                         .Basis("sto-3g")
                         .Build();
    UHF source(mol);
    source.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto reference = source.Run();
    EXPECT_TRUE(reference.Report().converged);
    GHF target(mol);
    target.WithBackend(GtoBackend::kLibcint);
    const auto embedded = target.EmbedReference(source, reference);
    const auto n = reference.Frame().dimension;
    const auto rank = reference.Report().rank;
    EXPECT_LT(rank, n);
    EXPECT_EQ(embedded.Report().rank, 2 * rank);
    EXPECT_EQ(embedded.Identity(), target.Identity());
    EXPECT_EQ(embedded.Report().energy, reference.Report().energy);
    EXPECT_EQ(embedded.Report().exact_fock_calls,
              reference.Report().exact_fock_calls);
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
    EXPECT_THROW(target.LatestResult(), ArrayError);
    for (std::size_t i = 0; i < 2 * n; ++i) {
      for (std::size_t j = 0; j < 2 * n; ++j) {
        const bool same_spin = i / n == j / n;
        EXPECT_EQ(embedded.Density().At({i, j}),
                  same_spin ? reference.Density(i / n).At({i % n, j % n}) : 0.);
        EXPECT_EQ(embedded.Fock().At({i, j}),
                  same_spin ? reference.Fock(i / n).At({i % n, j % n}) : 0.);
        std::complex<double> reconstructed{};
        for (std::size_t k = 0; k < 2 * rank; ++k) {
          reconstructed += embedded.Coefficients().At({i, k}) *
                           embedded.Occupations()[k] *
                           std::conj(embedded.Coefficients().At({j, k}));
        }
        EXPECT_NEAR(std::abs(reconstructed - embedded.Density().At({i, j})), 0,
                    1e-10);
        if (j >= 2 * rank) {
          EXPECT_EQ(embedded.Coefficients().At({i, j}), 0.);
        }
      }
    }
    SCFStabilityOptions options;
    options.eigen.block_size = 32;
    const auto stability = AnalyzeStability(target, embedded, options);
    EXPECT_EQ(stability.status, SCFStabilityStatus::kUnstable);
    EXPECT_LT(stability.root.value, -1.);
    const auto other = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("H", 0, 0, 2.6)
                           .GhostAtom("H", 0, 0, 0)
                           .Basis("sto-3g")
                           .Build();
    EXPECT_THROW(GHF(other).EmbedReference(source, reference), ArrayError);
    EXPECT_THROW(target.EmbedReference(source.WithSpin(2), reference),
                 ArrayError);
    source.WithSpin(0);
    EXPECT_THROW(target.EmbedReference(source, reference, SFX2C1e{}),
                 ArrayError);
    // The current primitive X2C builder explicitly rejects ghost centers.
    EXPECT_THROW(source.Run(SFX2C1e{}), ArrayError);
    const auto sf_mol = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 2.5)
                            .Basis("sto-3g")
                            .Build();
    UHF sf_source(sf_mol);
    sf_source.WithBackend(GtoBackend::kLibcint);
    GHF sf_target(sf_mol);
    sf_target.WithBackend(GtoBackend::kLibcint);
    const auto sf = sf_source.Run(SFX2C1e{});
    EXPECT_THROW(sf_target.EmbedReference(sf_source, sf), ArrayError);
    const auto sf_embedded = sf_target.EmbedReference(sf_source, sf, SFX2C1e{});
    EXPECT_EQ(sf_embedded.Identity(), SFX2C1e{}.Identity(sf_target.Identity()));
    EXPECT_EQ(
        AnalyzeStability(sf_target, sf_embedded, options, SFX2C1e{}).status,
        SCFStabilityStatus::kUnstable);
    SCFOptions stopped;
    stopped.max_cycles = 1;
    const auto incomplete = source.WithOptions(stopped).Run();
    EXPECT_FALSE(incomplete.Report().converged);
    EXPECT_THROW(target.EmbedReference(source, incomplete), ArrayError);
    return embedded;
  }();
  EXPECT_TRUE(retained.Report().converged);
  EXPECT_TRUE(std::isfinite(retained.Density().At({0, 0}).real()));
}

TEST(HF, ROHFReleaseUsesPhysicalGradientAndPublishesOnlyTarget) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, 0, .97)
                       .Basis("sto-3g")
                       .Build();
  SCFOptions convergence;
  convergence.max_cycles = 128;
  convergence.energy_tolerance = 1e-12;
  convergence.gradient_tolerance = convergence.density_tolerance = 1e-9;
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    ROHF source(mol);
    source.WithBackend(GtoBackend::kLibcint)
        .WithJK(algorithm)
        .WithOptions(convergence);
    const auto original = source.Run();
    ASSERT_TRUE(original.Report().converged);
    UHF target(mol);
    target.WithBackend(GtoBackend::kLibcint)
        .WithJK(algorithm)
        .WithOptions(convergence);
    const auto embedded = target.EmbedReference(source, original);
    EXPECT_EQ(embedded.Report().energy, original.Report().energy);
    EXPECT_EQ(embedded.Identity(), target.Identity());
    for (std::size_t h = 0; h < 2; ++h) {
      for (std::size_t i = 0; i < original.Frame().dimension; ++i) {
        for (std::size_t j = 0; j < original.Frame().dimension; ++j) {
          EXPECT_EQ(embedded.Fock(h).At({i, j}), original.Fock(h).At({i, j}));
        }
      }
    }
    const auto diagnostic = source.Stability(target);
    EXPECT_EQ(diagnostic.step.stability.status,
              SCFStabilityStatus::kNotStationary);
    EXPECT_GT(diagnostic.step.stability.gradient_norm, .01);
    EXPECT_TRUE(diagnostic.step.accepted);
    EXPECT_LT(diagnostic.step.energy, original.Report().energy);
    EXPECT_THROW(target.LatestResult(), ArrayError);
    SCFStableOPTOptions stopped;
    stopped.max_cycles = 0;
    const auto no_cycles = source.StableOPT(target, stopped);
    EXPECT_EQ(no_cycles.status, SCFStableOPTStatus::kIterationLimit);
    EXPECT_EQ(no_cycles.stability.status, SCFStabilityStatus::kNotStationary);
    EXPECT_FALSE(no_cycles.changed_method);
    EXPECT_EQ(no_cycles.cycles, 0U);
    EXPECT_EQ(no_cycles.energy_evaluations, 0U);
    EXPECT_THROW(target.LatestResult(), ArrayError);
    const auto optimized = source.StableOPT(target);
    EXPECT_TRUE(optimized.changed_method);
    EXPECT_GT(optimized.cycles, 0U);
    EXPECT_TRUE(optimized.result.Report().converged);
    EXPECT_LT(optimized.result.Report().energy,
              original.Report().energy - 1e-5);
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              original.Density().StorageBegin());
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
              optimized.result.Density().StorageBegin());
    const auto cached = target.LatestResult();
    const auto cached_data = cached.Density().StorageBegin();
    const auto stopped_cached = source.StableOPT(target, stopped);
    EXPECT_FALSE(stopped_cached.changed_method);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(), cached_data);
    auto short_run = convergence;
    short_run.max_cycles = 1;
    target.WithOptions(short_run);
    const auto failed = source.StableOPT(target);
    EXPECT_EQ(failed.status, SCFStableOPTStatus::kSCFFailed);
    EXPECT_FALSE(failed.changed_method);
    EXPECT_EQ(failed.cycles, 1U);
    EXPECT_FALSE(failed.last_scf.converged);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(), cached_data);
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              original.Density().StorageBegin());
    SCFStableOPTOptions invalid;
    invalid.stability.eigen.nroots = 0;
    EXPECT_THROW(source.StableOPT(target, invalid), ArrayError);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(), cached_data);
    target.WithOptions(convergence);
    target.WithSpin(-1);
    EXPECT_THROW(target.EmbedReference(source, original), ArrayError);
  }
}

TEST(HF, ROHFReleasePreservesStationaryRankAndScalarHamiltonian) {
  for (bool ghost : {false, true}) {
    const auto mol = ghost ? Mole::Create()
                                 .Atom("H", 0, 0, 0)
                                 .Atom("H", 0, 0, .74)
                                 .GhostAtom("H", 0, 0, 0)
                                 .Basis("sto-3g")
                                 .Build()
                           : Mole::Create()
                                 .Atom("H", 0, 0, 0)
                                 .Atom("H", 0, 0, .74)
                                 .Basis("sto-3g")
                                 .Build();
    ROHF source(mol);
    source.WithBackend(GtoBackend::kLibcint);
    UHF target(mol);
    target.WithBackend(GtoBackend::kLibcint);
    const auto check = [&](const auto& hamiltonian) {
      const auto reference = source.Run(hamiltonian);
      ASSERT_TRUE(reference.Report().converged);
      const auto cached = target.Run(hamiltonian);
      ASSERT_TRUE(cached.Report().converged);
      const auto embedded =
          target.EmbedReference(source, reference, hamiltonian);
      EXPECT_EQ(embedded.Report().rank, 2U);
      EXPECT_EQ(embedded.Identity(), cached.Identity());
      EXPECT_NEAR(embedded.Report().energy, cached.Report().energy, 1e-10);
      if (ghost) {
        for (std::size_t h = 0; h < 2; ++h) {
          EXPECT_EQ(embedded.Occupations(h).size(), 2U);
          for (std::size_t row = 0; row < 3; ++row) {
            EXPECT_EQ(embedded.Coefficients(h).At({row, 2}), 0);
          }
        }
      }
      const auto diagnostic =
          source.Stability(target, SCFStabilityOptions{}, hamiltonian);
      EXPECT_EQ(diagnostic.step.stability.status,
                SCFStabilityStatus::kNoInstabilityFound);
      EXPECT_FALSE(diagnostic.step.accepted);
      const auto optimized =
          source.StableOPT(target, SCFStableOPTOptions{}, hamiltonian);
      EXPECT_FALSE(optimized.changed_method);
      EXPECT_EQ(optimized.cycles, 0U);
      EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
                cached.Density().StorageBegin());
      EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
                reference.Density().StorageBegin());
    };
    check(NonrelativisticOneBody{});
    if (!ghost) {
      check(SFX2C1e{});
      EXPECT_THROW(target.EmbedReference(source, source.LatestResult()),
                   ArrayError);
      EXPECT_THROW(source.Stability(target), ArrayError);
    }
  }
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, 0, .97)
                       .Basis("sto-3g")
                       .Build();
  SCFOptions options;
  options.max_cycles = 128;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  ROHF source(mol);
  source.WithBackend(GtoBackend::kLibcint).WithOptions(options);
  const auto reference = source.Run(SFX2C1e{});
  ASSERT_TRUE(reference.Report().converged);
  UHF target(mol);
  target.WithBackend(GtoBackend::kLibcint).WithOptions(options);
  const auto released =
      source.StableOPT(target, SCFStableOPTOptions{}, SFX2C1e{});
  EXPECT_TRUE(released.changed_method);
  EXPECT_TRUE(released.result.Report().converged);
  EXPECT_LT(released.result.Report().energy, reference.Report().energy - 1e-5);
  EXPECT_EQ(released.result.Identity(), SFX2C1e{}.Identity(target.Identity()));
}

TEST(HF, ResultsSharePayloadAndOutliveMethodAndLaterRuns) {
  const auto retained = [] {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, .74)
                         .Basis("sto-3g")
                         .Build();
    RHF method(mol);
    EXPECT_THROW(method.LatestResult(), ArrayError);
    const auto first = method.WithBackend(GtoBackend::kLibcint).Run();
    EXPECT_EQ(first.Density().StorageBegin(),
              method.LatestResult().Density().StorageBegin());
    auto copy = first;
    EXPECT_EQ(copy.Coefficients().StorageBegin(),
              first.Coefficients().StorageBegin());
    const double saved = first.Density().At({0, 0});
    const auto next = method.RunWithOptimizer(SCFCIAH{});
    EXPECT_EQ(next.Density().StorageBegin(),
              method.LatestResult().Density().StorageBegin());
    EXPECT_NE(first.Density().StorageBegin(), next.Density().StorageBegin());
    EXPECT_EQ(first.Density().At({0, 0}), saved);
    EXPECT_NEAR(first.Report().energy, next.Report().energy, 1e-10);
    return copy;
  }();
  EXPECT_TRUE(retained.Report().converged);
  EXPECT_NEAR(retained.Report().energy, -1.1167593073964255, 1e-9);
  EXPECT_TRUE(std::isfinite(retained.Density().At({0, 0})));
  auto moved = retained;
  const auto pointer = moved.Density().StorageBegin();
  const auto destination = std::move(moved);
  EXPECT_EQ(destination.Density().StorageBegin(), pointer);
  EXPECT_EQ(destination.Frame(), retained.Frame());
}

TEST(HF, KDIISUsesTheSharedFiveMethodDriverWithoutDiagonalizingOrbitalSteps) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto check = [&](auto make, const Mole& mol, std::string_view name) {
    const auto reference = make(mol).WithBackend(GtoBackend::kLibcint).Run();
    ASSERT_TRUE(reference.Report().converged);
    for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
      SCFOptions controls;
      controls.max_cycles = 128;
      auto method = make(mol);
      method.WithBackend(GtoBackend::kLibcint)
          .WithJK(algorithm)
          .WithOptions(controls);
      const auto result = method.RunWithOptimizer(SCFKDIIS{});
      const auto& report = result.Report();
      EXPECT_TRUE(report.converged) << name;
      EXPECT_NEAR(report.energy, reference.Report().energy, 2e-9) << name;
      EXPECT_LE(report.gradient_norm, controls.gradient_tolerance);
      EXPECT_LE(report.orthogonality_error, 1e-10);
      EXPECT_GT(report.kdiis_steps, 0U) << name;
      EXPECT_GT(report.kdiis_extrapolations, 0U) << name;
      const auto groups = method.OrbitalGroup(method.Channels() - 1) + 1;
      EXPECT_LT(report.orbital_diagonalizations,
                groups * (report.iterations + 1))
          << name;
      EXPECT_EQ(result.Identity(), reference.Identity());
      EXPECT_EQ(result.Density().StorageBegin(),
                method.LatestResult().Density().StorageBegin());
      msg::println(
          "KDIIS method={} jk={} converged={} energy={:.15f} "
          "fock={} steps={} extrapolations={} diagonals={} limited={}",
          name, static_cast<int>(algorithm), report.converged, report.energy,
          report.exact_fock_calls, report.kdiis_steps,
          report.kdiis_extrapolations, report.orbital_diagonalizations,
          report.kdiis_limited_steps);
    }
  };
  check([](const Mole& m) { return RHF(m); }, water, "RHF");
  check([](const Mole& m) { return UHF(m); }, li, "UHF");
  check([](const Mole& m) { return ROHF(m); }, li, "ROHF");
  check([](const Mole& m) { return GHF(m); }, li, "GHF");
  check([](const Mole& m) { return DHF(m); }, li, "DHF");
}

TEST(HF, CIAHUsesSharedDriverForAllFiveMethods) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto check = [&](const auto& prototype, std::string_view name) {
    using Method = std::remove_cvref_t<decltype(prototype)>;
    Method baseline(prototype.Molecule());
    const auto reference = baseline.WithBackend(GtoBackend::kLibcint).Run();
    ASSERT_TRUE(reference.Report().converged);
    if constexpr (!std::same_as<Method, RHF>) {
      SCFStabilityOptions external;
      external.channel = SCFStabilityChannel::kRHFSpinBreaking;
      EXPECT_THROW(baseline.Stability(external), ArrayError);
      EXPECT_EQ(baseline.LatestResult().Density().StorageBegin(),
                reference.Density().StorageBegin());
    }
    for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
      Method method(prototype.Molecule());
      method.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
      const auto result = method.RunWithOptimizer(SCFCIAH{});
      EXPECT_EQ(result.Density().StorageBegin(),
                method.LatestResult().Density().StorageBegin());
      EXPECT_TRUE(result.Report().converged) << name;
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9)
          << name;
      EXPECT_LE(result.Report().gradient_norm, 1e-7);
      EXPECT_GT(result.Report().newton_steps, 0U) << name;
      EXPECT_GT(result.Report().ciah_keyframes, 0U);
      EXPECT_GE(result.Report().ciah_micro_steps,
                result.Report().ciah_keyframes);
      EXPECT_EQ(result.Identity(), reference.Identity());
      msg::println(
          "CIAH method={} jk={} converged={} energy={:.15f} macro={} micro={} "
          "keyframes={} hv={} reject={} fallback={}",
          name, static_cast<int>(algorithm), result.Report().converged,
          result.Report().energy, result.Report().newton_steps,
          result.Report().ciah_micro_steps, result.Report().ciah_keyframes,
          result.Report().newton_hessian_calls, result.Report().newton_rejected,
          result.Report().newton_fallbacks);
    }
  };
  check(RHF(water), "RHF");
  check(UHF(li), "UHF");
  check(ROHF(li), "ROHF");
  check(GHF(li), "GHF");
  check(DHF(li), "DHF");
}

TEST(HF, CIAHKeyframeFailureRestoresStateAndUsesPreparedMemory) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const BasisDigest identity{};
  const SCFIndependentOrbitals orbitals;
  const std::array<double, 4> hcore{-1, .2, .2, 1};
  std::array<double, 12> data{2, 0, 0, 0, -1, .2, .2, 1, 1, 0, 0, 1};
  std::array<double, 4> effective = hcore;
  std::array<double, 2> occupations{2, 0}, energies{-1, 1};
  const SCFStateView<double> state{frame,
                                   1,
                                   std::span(data).first(4),
                                   std::span(data).subspan(4, 4),
                                   std::span(data).subspan(8),
                                   energies,
                                   occupations};
  const auto saved = data;
  BudgetAllocator budget(SystemAllocator());
  SCFCIAHOptions options;
  options.keyframe_interval = 1;
  SCFCIAHWorkspace<double> work(
      frame, identity, 2, 1,
      [&](std::size_t, std::size_t i) { return occupations[i]; }, orbitals,
      budget.GetAllocator(), options);
  EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
  EXPECT_THROW((SCFCIAHWorkspace<double>(
                   frame, identity, 2, 1,
                   [&](std::size_t, std::size_t i) { return occupations[i]; },
                   orbitals, budget.GetAllocator(), options, work.Bytes() - 1)),
               ArrayError);
  const auto allocations = budget.Stats().allocations;
  const auto density = [&](std::size_t) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        state.Density(0).At({i, j}) = 2 * state.Coefficients(0).At({i, 0}) *
                                      state.Coefficients(0).At({j, 0});
      }
    }
  };
  const auto build = [&](auto current, auto out) {
    std::ranges::copy(hcore, current.fock.begin());
    std::ranges::copy(hcore, out.begin());
  };
  const auto response = [](const auto&, auto, auto f) { FillInto(f, 0.); };
  SCFReport report;
  report.energy = -2;
  report.gradient_norm = 1;
  EXPECT_FALSE(work.TryStep(
      state, std::span(effective), 2, orbitals, build, density,
      [] { return 100.; }, report, 1e-7, response));
  EXPECT_EQ(data, saved);
  EXPECT_EQ(effective, hcore);
  EXPECT_EQ(report.ciah_keyframes, 1U);
  // Rejecting one local model must not permanently disable later macro steps.
  EXPECT_TRUE(work.TryStep(
      state, std::span(effective), 2, orbitals, build, density,
      [&] {
        double energy = 0;
        for (std::size_t i = 0; i < 4; ++i) {
          energy += state.density[i] * hcore[i];
        }
        return energy;
      },
      report, 1e-7, response));
  EXPECT_GT(report.exact_fock_calls, 1U);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  data = saved;
  effective = hcore;
  work.Reset();
  report = {};
  report.energy = -2;
  report.gradient_norm = 1;
  EXPECT_THROW(work.TryStep(
                   state, std::span(effective), 2, orbitals,
                   [&](auto current, auto out) {
                     build(current, out);
                     current.fock[0] = 42;
                     throw 7;
                   },
                   density, [] { return -2.; }, report, 1e-7, response),
               int);
  EXPECT_EQ(data, saved);
  EXPECT_EQ(effective, hcore);
  EXPECT_EQ(report.exact_fock_calls, 1U);
  work.Reset();
  report = {};
  report.energy = -2;
  report.gradient_norm = 1;
  EXPECT_TRUE(work.TryStep(
      state, std::span(effective), 2, orbitals, build, density,
      [&] {
        double energy = 0;
        for (std::size_t i = 0; i < 4; ++i) {
          energy += state.density[i] * hcore[i];
        }
        return energy;
      },
      report, 1e-7, response));
  EXPECT_GT(report.ciah_micro_steps, 0U);
  EXPECT_GT(report.ciah_keyframes, 0U);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  data = saved;
  effective = hcore;
  work.Reset();
  report = {};
  report.energy = -2;
  report.gradient_norm = 1;
  EXPECT_THROW(work.TryStep(
                   state, state.fock, 2, orbitals, build, density,
                   [] { return -2.; }, report, 1e-7, response),
               ArrayError);
  EXPECT_EQ(data, saved);
  std::array<double, 12> committed{};
  std::size_t trials = 0;
  const auto guarded_energy = [&] {
    ++trials;
    if (trials > 1) {
      return 100.;
    }
    committed = data;
    double value = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      value += state.density[i] * hcore[i];
    }
    return value;
  };
  EXPECT_TRUE(work.TryStep(state, std::span(effective), 2, orbitals, build,
                           density, guarded_energy, report, 1e-7, response));
  EXPECT_EQ(trials, 2U);
  EXPECT_EQ(data, committed);
  EXPECT_EQ(effective, hcore);
  EXPECT_EQ(report.newton_rejected, 1U);
  data = saved;
  effective = hcore;
  work.Reset();
  report = {};
  report.energy = -2;
  report.gradient_norm = 1;
  report.newton_hessian_calls = options.max_hessian_calls;
  EXPECT_FALSE(work.TryStep(state, std::span(effective), 2, orbitals, build,
                            density, guarded_energy, report, 1e-7, response));
  EXPECT_EQ(data, saved);
  EXPECT_EQ(report.exact_fock_calls, 0U);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, NativeTRAHUsesOrdinaryFiveMethodEntryAndRestart) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto check = [&](const auto& prototype, std::string_view name) {
    using Method = std::remove_cvref_t<decltype(prototype)>;
    using T = typename Method::Scalar;
    Method method(prototype.Molecule());
    method.WithBackend(GtoBackend::kLibcint);
    const auto reference = method.Run();
    ASSERT_TRUE(reference.Report().converged);
    SCFTRAH optimizer;
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      Method current(prototype.Molecule());
      current.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
      const auto result = current.RunWithOptimizer(optimizer);
      ASSERT_TRUE(result.Report().converged)
          << name << " " << static_cast<int>(algorithm);
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9);
      EXPECT_LE(result.Report().gradient_norm, 1e-7);
      EXPECT_LE(result.Report().orthogonality_error, 1e-9);
      EXPECT_EQ(result.Identity(), reference.Identity());
      EXPECT_GT(result.Report().newton_steps, 0U);
      EXPECT_GT(result.Report().trah_iterations, 0U);
      EXPECT_LE(result.Report().newton_hessian_calls,
                optimizer.options.max_hessian_calls);
      EXPECT_LE(result.Report().newton_trials,
                optimizer.options.max_fock_calls);
      std::array<DensityView<T>, 2> densities{};
      for (std::size_t h = 0; h < result.Channels(); ++h) {
        densities[h] = {result.Frame(), result.Density(h),
                        DensitySymmetry::kHermitian};
      }
      current.WithInitialDensity(std::span(densities).first(result.Channels()));
      const auto restarted = current.RunWithOptimizer(optimizer);
      EXPECT_TRUE(restarted.Report().converged);
      EXPECT_NEAR(restarted.Report().energy, reference.Report().energy, 1e-9);
      msg::println(
          "TRAH_ENTRY method={} jk={} energy={:.15f} steps={} trials={} "
          "rejected={} hv={} fallback={} radius={} ratio={}",
          name, static_cast<int>(algorithm), result.Report().energy,
          result.Report().newton_steps, result.Report().newton_trials,
          result.Report().newton_rejected, result.Report().newton_hessian_calls,
          result.Report().newton_fallbacks, result.Report().trah_radius,
          result.Report().trah_ratio);
    }
  };
  check(RHF(water), "RHF");
  check(UHF(li), "UHF");
  check(ROHF(li), "ROHF");
  check(GHF(li), "GHF");
  check(DHF(li), "DHF");
  check(DHF<DiracOptions{.interaction = DiracInteraction::kGaunt}>(li),
        "Gaunt");
  check(DHF<DiracOptions{.interaction = DiracInteraction::kBreit}>(li),
        "Breit");
  const auto scalar = RHF(water)
                          .WithBackend(GtoBackend::kLibcint)
                          .RunWithOptimizer(SCFTRAH{}, SFX2C1e{});
  const auto scalar_reference =
      RHF(water).WithBackend(GtoBackend::kLibcint).Run(SFX2C1e{});
  ASSERT_TRUE(scalar.Report().converged);
  EXPECT_NEAR(scalar.Report().energy, scalar_reference.Report().energy, 1e-9);
  EXPECT_GT(scalar.Report().newton_steps, 0U);
}

TEST(HF, NativeTRAHControlsRadiusAndRestoresRejectedPhysicalState) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const BasisDigest identity{};
  const SCFIndependentOrbitals orbitals;
  std::array<double, 4> overlap{1, 0, 0, 1}, hcore{-1, .2, .2, 1};
  std::array<double, 12> data{2, 0, 0, 0, -1, .2, .2, 1, 1, 0, 0, 1};
  std::array<double, 4> effective = hcore;
  std::array<double, 2> occupations{2, 0}, energies{-1, 1};
  const SCFStateView<double> state{frame,
                                   1,
                                   std::span(data).first(4),
                                   std::span(data).subspan(4, 4),
                                   std::span(data).subspan(8),
                                   energies,
                                   occupations};
  const SCFProblemView<double> problem{
      frame, NDArray<const double, 2>(overlap, {2, 2}),
      NDArray<const double, 2>(hcore, {2, 2}), 0};
  const auto saved = data;
  BudgetAllocator budget(SystemAllocator());
  SCFTRAHOptions options;
  options.direction.radius = .04;
  options.maximum_radius = .2;
  options.retries = 3;
  const auto before = budget.Stats().live_bytes;
  SCFTRAHWorkspace<double> trah(
      frame, identity, 2, 1,
      [&](auto, std::size_t i) { return occupations[i]; }, orbitals,
      budget.GetAllocator(), options);
  EXPECT_EQ(trah.Bytes(), sizeof(trah) + budget.Stats().live_bytes - before);
  const auto live = budget.Stats().live_bytes;
  EXPECT_THROW((SCFTRAHWorkspace<double>(
                   frame, identity, 2, 1,
                   [&](auto, std::size_t i) { return occupations[i]; },
                   orbitals, budget.GetAllocator(), options, trah.Bytes() - 1)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);
  trah.Validate(problem, state, orbitals, SCFOptions{});
  const auto density = [&](std::size_t) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        state.Density(0).At({i, j}) = 2 * state.Coefficients(0).At({i, 0}) *
                                      state.Coefficients(0).At({j, 0});
      }
    }
  };
  const auto build = [&](auto current, std::span<double> out) {
    std::ranges::copy(hcore, current.fock.begin());
    std::ranges::copy(hcore, out.begin());
  };
  const auto physical_energy = [&] { return SCFEnergy(problem, state); };
  const auto response = [](const auto&, auto, auto out) { FillInto(out, 0.); };
  const auto reset = [&] {
    data = saved;
    effective = hcore;
    trah.Reset();
  };
  auto progress_options = options;
  progress_options.direction.radius = .08;
  SCFTRAHWorkspace<double> progress_work(
      frame, identity, 2, 1,
      [&](auto, std::size_t i) { return occupations[i]; }, orbitals,
      budget.GetAllocator(), progress_options);
  auto floor_options = options;
  floor_options.minimum_radius = .035;
  SCFTRAHWorkspace<double> floor_work(
      frame, identity, 2, 1,
      [&](auto, std::size_t i) { return occupations[i]; }, orbitals,
      budget.GetAllocator(), floor_options);
  const auto allocations = budget.Stats().allocations;
  for (double ratio : {-1., .1, .5, 1.}) {
    reset();
    SCFReport report;
    report.energy = -2;
    report.gradient_norm = 1;
    EXPECT_EQ(trah.TryStep(
                  state, std::span(effective), 2, orbitals, build, density,
                  [&] {
                    const double r = report.trah_radius;
                    return report.energy - ratio * (.8 * r - 4 * r * r);
                  },
                  report, 1e-7, response),
              ratio > 0);
    if (ratio > 0) {
      EXPECT_EQ(report.newton_steps, 1U);
      EXPECT_NEAR(report.trah_ratio, ratio, 1e-10);
      // Restore the same point without Reset to observe the retained radius.
      data = saved;
      effective = hcore;
      SCFReport next;
      next.energy = -2;
      next.gradient_norm = 1;
      ASSERT_TRUE(trah.TryStep(state, std::span(effective), 2, orbitals, build,
                               density, physical_energy, next, 1e-7, response));
      EXPECT_NEAR(next.trah_radius,
                  ratio <= .25 ? .028 : (ratio > .75 ? .048 : .04), 1e-12);
    } else {
      EXPECT_EQ(report.newton_trials, 3U);
      EXPECT_EQ(report.newton_rejected, 3U);
      EXPECT_EQ(report.newton_fallbacks, 1U);
      EXPECT_EQ(data, saved);
      EXPECT_EQ(effective, hcore);
    }
  }
  reset();
  SCFReport retry;
  retry.energy = -2;
  retry.gradient_norm = 1;
  std::size_t trials = 0;
  ASSERT_TRUE(trah.TryStep(
      state, std::span(effective), 2, orbitals, build, density,
      [&] { return ++trials == 1 ? -1. : physical_energy(); }, retry, 1e-7,
      response));
  EXPECT_EQ(retry.newton_trials, 2U);
  EXPECT_EQ(retry.newton_rejected, 1U);
  EXPECT_NEAR(retry.trah_radius, .028, 1e-12);
  EXPECT_LT(physical_energy(), -2);
  EXPECT_NEAR(
      std::abs(state.Coefficients(0).At({1, 0})), std::sin(.028),
      options.direction.radius * options.direction.reduced.radius_relative);
  EXPECT_NEAR(state.Coefficients(0).At({0, 0}), std::cos(.028), 1e-12);
  reset();
  SCFReport failed;
  failed.energy = -2;
  failed.gradient_norm = 1;
  EXPECT_THROW(trah.TryStep(
                   state, std::span(effective), 2, orbitals,
                   [&](auto current, auto out) {
                     current.fock[0] = 99;
                     out[0] = 77;
                     throw 42;
                   },
                   density, physical_energy, failed, 1e-7, response),
               int);
  EXPECT_EQ(data, saved);
  EXPECT_EQ(effective, hcore);
  EXPECT_EQ(failed.exact_fock_calls, 1U);
  // After rollback the response must still be based on the original C/D/F.
  SCFReport recovered;
  recovered.energy = -2;
  recovered.gradient_norm = 1;
  ASSERT_TRUE(trah.TryStep(state, std::span(effective), 2, orbitals, build,
                           density, physical_energy, recovered, 1e-7,
                           response));
  EXPECT_NEAR(
      recovered.newton_predicted_reduction, .8 * .04 - 4 * .04 * .04,
      options.direction.radius * options.direction.reduced.radius_relative);
  reset();
  SCFReport roundoff;
  roundoff.energy = -2;
  roundoff.gradient_norm = 1;
  EXPECT_FALSE(trah.TryStep(
      state, std::span(effective), 2, orbitals, build, density,
      [] { return -2.; }, roundoff, 1e-7, response));
  EXPECT_EQ(roundoff.newton_trials, 1U);
  EXPECT_EQ(roundoff.newton_rejected, 1U);
  EXPECT_EQ(data, saved);
  EXPECT_EQ(effective, hcore);
  reset();
  SCFReport exhausted;
  exhausted.energy = -2;
  exhausted.gradient_norm = 1;
  exhausted.newton_hessian_calls = options.max_hessian_calls;
  EXPECT_FALSE(trah.TryStep(state, std::span(effective), 2, orbitals, build,
                            density, physical_energy, exhausted, 1e-7,
                            response));
  EXPECT_EQ(exhausted.newton_trials, 0U);
  EXPECT_EQ(data, saved);
  EXPECT_EQ(effective, hcore);
  for (bool one_ulp : {false, true}) {
    reset();
    progress_work.Reset();
    SCFReport progress;
    progress.energy = -2;
    progress.gradient_norm = 1;
    EXPECT_TRUE(progress_work.TryStep(
        state, std::span(effective), 2, orbitals, build, density,
        [&] { return one_ulp ? std::nextafter(-2., 0.) : -2.; }, progress, 1e-7,
        response));
    EXPECT_EQ(progress.newton_roundoff_steps, 1U);
    EXPECT_TRUE(std::isnan(progress.trah_ratio));
  }
  reset();
  SCFReport floor;
  floor.energy = -2;
  floor.gradient_norm = 1;
  EXPECT_FALSE(floor_work.TryStep(
      state, std::span(effective), 2, orbitals, build, density,
      [] { return -1.; }, floor, 1e-7, response));
  EXPECT_EQ(floor.newton_trials, 1U);
  EXPECT_EQ(data, saved);
  EXPECT_EQ(effective, hcore);
  reset();
  SCFReport nonfinite;
  nonfinite.energy = -2;
  nonfinite.gradient_norm = 1;
  EXPECT_FALSE(trah.TryStep(
      state, std::span(effective), 2, orbitals, build, density,
      [] { return std::numeric_limits<double>::quiet_NaN(); }, nonfinite, 1e-7,
      response));
  EXPECT_EQ(nonfinite.newton_trials, 3U);
  EXPECT_EQ(data, saved);
  EXPECT_EQ(effective, hcore);
  reset();
  SCFReport alias;
  alias.energy = -2;
  alias.gradient_norm = 1;
  EXPECT_THROW(trah.TryStep(state, state.fock, 2, orbitals, build, density,
                            physical_energy, alias, 1e-7, response),
               ArrayError);
  EXPECT_EQ(alias.newton_trials, 0U);
  EXPECT_EQ(data, saved);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}
TEST(HF, AutomaticAHEntryUsesPhysicalResponseAndAcceptsRestartDensity) {
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto check = [&](const auto& prototype, std::string_view name,
                         double scale = 1.) {
    using Method = std::remove_cvref_t<decltype(prototype)>;
    Method method(prototype.Molecule());
    using T = typename Method::Scalar;
    method.WithBackend(GtoBackend::kLibcint);
    const auto reference = method.Run();
    ASSERT_TRUE(reference.Report().converged);
    SCFAH optimizer;
    optimizer.options.start_gradient = 10;
    optimizer.options.direction.max_step = .2;
    optimizer.options.direction.gradient_scale = scale;
    for (const auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      Method method(prototype.Molecule());
      method.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
      auto result = method.RunWithOptimizer(optimizer);
      ASSERT_TRUE(result.Report().converged);
      EXPECT_EQ(result.Identity(), reference.Identity());
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9);
      EXPECT_LE(result.Report().gradient_norm, 1e-7);
      EXPECT_LE(result.Report().orthogonality_error, 1e-9);
      EXPECT_GT(result.Report().newton_steps, 0U);
      // UHF also exercises a non-idempotent guess; ROHF retains its stricter
      // common-orbital/idempotency contract.
      const auto n = result.Frame().dimension, channels = result.Channels();
      auto data = AllocateSolverBuffer<T>(result.Molecule().GetAllocator(),
                                          channels * n * n);
      std::array<DensityView<T>, 2> densities{};
      for (std::size_t h = 0; h < channels; ++h) {
        NDArray<T, 2> density(data.Span().subspan(h * n * n, n * n), {n, n});
        CopyInto(result.Density(h), density);
        // Swap the two references' spin densities where possible; their total
        // electron number remains fixed, but CnC† need not match the guess.
        if constexpr (std::is_same_v<Method, UHF>) {
          CopyInto(result.Density(1 - h), density, T{.25}, T{.75});
        }
        densities[h] = {result.Frame(), density.AsConst(),
                        DensitySymmetry::kHermitian};
      }
      method.WithInitialDensity(std::span(densities).first(channels));
      const auto restarted = method.RunWithOptimizer(optimizer);
      EXPECT_TRUE(restarted.Report().converged);
      EXPECT_NEAR(restarted.Report().energy, reference.Report().energy, 1e-9);
      msg::println(
          "AH_ENTRY method={} jk={} energy={:.15f} steps={} hv={} "
          "restart_steps={}",
          name, static_cast<int>(algorithm), result.Report().energy,
          result.Report().newton_steps, result.Report().newton_hessian_calls,
          restarted.Report().newton_steps);
    }
  };
  check(RHF(water), "RHF");
  check(UHF(li), "UHF");
  check(ROHF(li), "ROHF");
  check(GHF(li), "GHF");
  check(DHF(li), "DHF");
  check(DHF<DiracOptions{.interaction = DiracInteraction::kGaunt}>(li),
        "Gaunt");
  check(DHF<DiracOptions{.interaction = DiracInteraction::kBreit}>(li),
        "Breit");
  check(RHF(water), "RHF-scaled", .25);
  check(UHF(li), "UHF-scaled", 4.);
  check(ROHF(li), "ROHF-scaled", 4.);
  check(GHF(li), "GHF-scaled", 4.);
  check(DHF(li), "DHF-scaled", 4.);
  RHF invalid(water);
  EXPECT_THROW(invalid.WithSOSCF().RunWithOptimizer(SCFAH{}), ArrayError);
  SCFOptions options;
  options.damping = .1;
  EXPECT_THROW(invalid.WithOptions(options).RunWithOptimizer(SCFAH{}),
               ArrayError);
  SCFAH identity;
  identity.options.orbital_preconditioner = false;
  const auto unpreconditioned = RHF(water).RunWithOptimizer(identity);
  const auto preconditioned = RHF(water).RunWithOptimizer(SCFAH{});
  EXPECT_TRUE(unpreconditioned.Report().converged);
  EXPECT_TRUE(preconditioned.Report().converged);
  EXPECT_NEAR(unpreconditioned.Report().energy, preconditioned.Report().energy,
              1e-9);
  msg::println(
      "AH_PRECONDITION hv_before={} hv_after={} energy_before={:.15f} "
      "energy_after={:.15f}",
      unpreconditioned.Report().newton_hessian_calls,
      preconditioned.Report().newton_hessian_calls,
      unpreconditioned.Report().energy, preconditioned.Report().energy);
  RHF sf(water);
  const auto scalar_reference = sf.Run(SFX2C1e{});
  const auto scalar_ah = sf.RunWithOptimizer(SCFAH{}, SFX2C1e{});
  EXPECT_TRUE(scalar_ah.Report().converged);
  EXPECT_EQ(scalar_ah.Identity(), scalar_reference.Identity());
  EXPECT_NEAR(scalar_ah.Report().energy, scalar_reference.Report().energy,
              1e-9);
}

TEST(HF, MolecularHessianIncludesAllPhysicalSpinChannels) {
  const auto li =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  RHF rhf(water);
  UHF uhf(li);
  ROHF rohf(li);
  GHF ghf(li);
  DHF dhf(li);
  CheckMolecularHessian(rhf, "RHF");
  CheckMolecularHessian(uhf, "UHF");
  CheckMolecularHessian(rohf, "ROHF");
  CheckMolecularHessian(ghf, "GHF");
  CheckMolecularHessian(dhf, "DHF");
  CheckMolecularHessian(dhf, "DHF-orbital", true);
  DHF<DiracOptions{.with_ssss = false}> omitted(li);
  CheckMolecularHessian(omitted, "DHF-omit-ssss");
}

TEST(HF, MolecularHessianIncludesGauntAndBreitResponse) {
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  const auto check = [&]<DiracInteraction interaction>() {
    DHF<DiracOptions{.interaction = interaction}> full(h2);
    CheckMolecularHessian(
        full, interaction == DiracInteraction::kGaunt ? "Gaunt" : "Breit");
    DHF<DiracOptions{.interaction = interaction, .with_ssss = false}> omitted(
        h2);
    CheckMolecularHessian(omitted, "magnetic-omit-ssss");
  };
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
}

TEST(HF, PhysicalResponseOwnsSnapshotAndValidatesEmptySpace) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  BudgetAllocator budget(SystemAllocator());
  const auto zero_response = [](const AOFrame&, auto, auto f) {
    FillInto(f, 0.);
  };
  std::array<double, 1> v{.2}, expected{}, gexpected{}, output{}, gradient{};
  const NDArray<const double, 1> direction(v, {1});
  {
    auto frozen = [&] {
      RHF hf(mol);
      const auto reference = hf.WithBackend(GtoBackend::kLibcint).Run();
      SCFResponseWorkspace<double> original(reference, hf,
                                            budget.GetAllocator());
      original.ApplyInto(direction, NDArray<double, 1>(expected, {1}),
                         zero_response);
      original.GradientInto(NDArray<double, 1>(gexpected, {1}));
      return SCFResponseWorkspace<double>(reference, hf, budget.GetAllocator());
    }();
    EXPECT_EQ(frozen.Bytes(), sizeof(frozen) + budget.Stats().live_bytes);
    const auto allocations = budget.Stats().allocations;
    frozen.ApplyInto(direction, NDArray<double, 1>(output, {1}), zero_response);
    frozen.GradientInto(NDArray<double, 1>(gradient, {1}));
    EXPECT_EQ(output, expected);
    EXPECT_EQ(gradient, gexpected);
    EXPECT_THROW(frozen.ApplyInto(direction,
                                  NDArray<double, 1>(output, {1}, {1}, 0, true),
                                  zero_response),
                 ArrayError);
    v[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(frozen.ApplyInto(direction, NDArray<double, 1>(output, {1}),
                                  zero_response),
                 ArrayError);
    EXPECT_EQ(output, expected);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  const SCFResult<double> empty(
      mol, 1, AoRepresentation::kSpherical, BasisDigest{},
      [](const auto&, auto s, auto h, auto state) {
        FillInto(s, 0.);
        FillInto(h, 0.);
        for (auto data : {state.coefficients, state.fock, state.density}) {
          std::ranges::fill(data, 0.);
        }
        return SCFReport{};
      });
  SCFResponseWorkspace<double> frozen(empty, SCFIndependentOrbitals{},
                                      budget.GetAllocator());
  EXPECT_EQ(frozen.Coordinates(), 0U);
  const NDArray<double, 1> nothing(std::span<double>{}, {0});
  frozen.ApplyInto(nothing.AsConst(), nothing, [](const auto&, auto, auto) {
    FAIL() << "empty orbital space must not request JK";
  });
  frozen.GradientInto(nothing);
  const SCFResult<double> inconsistent(
      mol, 1, AoRepresentation::kSpherical, BasisDigest{},
      [](const auto&, auto s, auto h, auto state) {
        FillInto(s, 0.);
        FillInto(h, 0.);
        for (auto data : {state.coefficients, state.fock, state.density}) {
          std::ranges::fill(data, 0.);
        }
        state.Coefficients(0).At({0, 0}) = 1;
        state.Coefficients(0).At({1, 1}) = 1;
        state.occupations[0] = 2;
        state.occupations[1] = 0;
        SCFReport report;
        report.rank = 2;
        return report;
      });
  const auto live = budget.Stats().live_bytes;
  EXPECT_THROW(
      (SCFResponseWorkspace<double>(inconsistent, SCFIndependentOrbitals{},
                                    budget.GetAllocator())),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);
}

TEST(HF, NativeAugmentedHessianStepLowersPhysicalRHFEnergy) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  RHF method(mol);
  const auto reference = method.WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(reference.Report().converged);
  BudgetAllocator budget(mol.GetAllocator());
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const JKPlan<double> plan(mol.View(), request, JKAlgorithm::kInCore,
                            GtoSymmetry::kS8, budget.GetAllocator(), context);
  JKWorkspace<double, double> jk(plan, 1, budget.GetAllocator());
  std::array<double, 8> jk_data{};
  const std::array outputs{JKOutput<double>{
      NDArray<double, 2>(std::span(jk_data).first(4), {2, 2}),
      NDArray<double, 2>(std::span(jk_data).subspan(4), {2, 2})}};
  const auto potential = [&](const AOFrame& frame, NDArray<const double, 3> d,
                             NDArray<double, 3> f) {
    const std::array densities{DensityView<double>{
        frame, NDArray<const double, 2>(d.Storage(), {2, 2}),
        DensitySymmetry::kHermitian}};
    GetJKInto(jk, densities, outputs);
    const NDArray<double, 2> result(f.Storage(), {2, 2});
    CopyInto(outputs[0].j, result);
    CopyInto(outputs[0].k, result, -.5, 1.);
  };
  const std::array<double, 2> occupation{2, 0};
  const SCFOrbitalChart chart(NDArray<const double, 2>(occupation, {1, 2}),
                              budget.GetAllocator());
  const SCFResult<double> base(
      mol, 1, reference.Frame(), reference.Identity(),
      [&](const auto&, auto overlap, auto hcore, auto state) {
        CopyInto(reference.Overlap(), overlap);
        CopyInto(reference.Hcore(), hcore);
        const std::array<double, 1> displacement{.2};
        chart.RotateInto(reference.Coefficients(),
                         NDArray<const double, 1>(displacement, {1}),
                         state.Coefficients(0));
        for (std::size_t i = 0; i < 2; ++i) {
          for (std::size_t j = 0; j < 2; ++j) {
            state.Density(0).At({i, j}) = 2 * state.Coefficients(0).At({i, 0}) *
                                          state.Coefficients(0).At({j, 0});
          }
        }
        potential(state.frame,
                  NDArray<const double, 3>(state.density, {1, 2, 2}),
                  NDArray<double, 3>(state.fock, {1, 2, 2}));
        CopyInto(hcore, state.Fock(0), 1., 1.);
        std::ranges::copy(occupation, state.occupations.begin());
        SCFReport report;
        report.rank = 2;
        report.energy =
            SCFEnergy(SCFProblemView<double>{state.frame, overlap.AsConst(),
                                             hcore.AsConst(),
                                             NuclearRepulsion(mol.View())},
                      state);
        return report;
      });
  SCFResponseWorkspace<double> response(base, method, budget.GetAllocator());
  NDArraySpace<double> space(response.Coordinates());
  AugmentedHessianSpace augmented(space);
  AugmentedHessianOptions options;
  options.eigen.max_subspace = 2;
  options.eigen.restart_keep = 1;
  options.max_step = .15;
  const auto ah_plan = EigenWorkspace(augmented, options.eigen);
  auto ah_backing = ah_plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(ah_backing);
  SolverWorkspace ah_work(ah_plan, augmented, ah_backing.Value().Span());
  std::array<double, 4> seeds{};
  std::array<double, 2> trial_data{};
  auto initial = augmented.Bind(seeds, 2),
       trial = augmented.Bind(trial_data, 1);
  augmented.Fill(initial);
  initial.heads[0] = 1;
  space.Column(initial.vectors, 1).At({0}) = 1;
  std::array<double, 1> gradient{}, step{}, hp{};
  response.GradientInto(NDArray<double, 1>(gradient, {1}));
  TrustRegionDirectionOptions trust_options;
  trust_options.radius = .15;
  const auto trust_plan = TrustRegionWorkspace(space, trust_options);
  auto trust_memory = trust_plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(trust_memory);
  SolverWorkspace trust_work(trust_plan, space, trust_memory.Value().Span());
  const auto allocations = budget.Stats().allocations;
  auto apply = [&](auto x, auto y) { response.ApplyInto(x, y, potential); };
  const auto report = AugmentedHessianDirectionInto(
      augmented, apply, IdentityPreconditioner{},
      NDArray<const double, 1>(gradient, {1}), augmented.ReadOnly(initial),
      trial, NDArray<double, 1>(hp, {1}), NDArray<double, 1>(step, {1}),
      options, ah_work);
  ASSERT_TRUE(report.output_valid);
  EXPECT_TRUE(report.clipped);
  EXPECT_GT(report.predicted_reduction, 0);
  std::array<double, 4> c{}, d{}, f{};
  const auto evaluate_step = [&] {
    response.Chart(0).RotateInto(base.Coefficients(),
                                 NDArray<const double, 1>(step, {1}),
                                 NDArray<double, 2>(c, {2, 2}));
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        d[2 * i + j] = 2 * c[2 * i] * c[2 * j];
      }
    }
    potential(base.Frame(), NDArray<const double, 3>(d, {1, 2, 2}),
              NDArray<double, 3>(f, {1, 2, 2}));
    double value = NuclearRepulsion(mol.View());
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        value +=
            .5 * d[2 * j + i] * (2 * base.Hcore().At({i, j}) + f[2 * i + j]);
      }
    }
    return value;
  };
  const double energy = evaluate_step();
  EXPECT_LT(energy, base.Report().energy);
  EXPECT_GE(energy, reference.Report().energy - 1e-12);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  msg::println(
      "AH physical base_energy={:.15g} trial_energy={:.15g} predicted={:.9e} "
      "actual={:.9e} norm={} h_calls={}",
      base.Report().energy, energy, report.predicted_reduction,
      base.Report().energy - energy, report.norm, report.hessian_calls);
  const auto trust = TrustRegionDirectionInto(
      space, apply, IdentityPreconditioner{},
      NDArray<const double, 1>(gradient, {1}), space.Bind({}, 0),
      NDArray<double, 1>(step, {1}), trust_options, trust_work);
  ASSERT_TRUE(trust.solve.output_valid) << static_cast<int>(trust.solve.status);
  EXPECT_TRUE(trust.solve.final_verified);
  EXPECT_TRUE(trust.full_space);
  EXPECT_NEAR(trust.norm, .15, 1e-10);
  const double trust_energy = evaluate_step();
  EXPECT_LT(trust_energy, base.Report().energy);
  EXPECT_GE(trust_energy, reference.Report().energy - 1e-12);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  msg::println(
      "TR RHF base_energy={:.15g} trial_energy={:.15g} predicted={:.9e} "
      "actual={:.9e} hv={}",
      base.Report().energy, trust_energy, trust.predicted_reduction,
      base.Report().energy - trust_energy, trust.solve.work.a_calls);
  const auto base_c = [&](std::size_t) { return base.Coefficients(); };
  const auto base_d = [&](std::size_t) { return base.Density(); };
  const auto base_f = [&](std::size_t) { return base.Fock(); };
  const auto base_occ = [&](std::size_t, std::size_t i) {
    return occupation[i];
  };
  std::array<double, 4> invalid{};
  CopyInto(base.Fock(), NDArray<double, 2>(invalid, {2, 2}));
  invalid[1] += .2;
  EXPECT_THROW(response.Rebase(
                   base.Frame(), base.Identity(), 2, base_c, base_d,
                   [&](std::size_t) {
                     return NDArray<const double, 2>(invalid, {2, 2});
                   },
                   base_occ),
               ArrayError);
  EXPECT_THROW(
      response.Rebase(base.Frame(), base.Identity(), 2, base_c, base_d, base_f,
                      [](std::size_t, std::size_t) { return 0.; }),
      ArrayError);
  auto wrong_identity = base.Identity();
  wrong_identity[0] ^= 1;
  EXPECT_THROW(response.Rebase(base.Frame(), wrong_identity, 2, base_c, base_d,
                               base_f, base_occ),
               ArrayError);
  invalid.fill(0);
  EXPECT_THROW(response.Rebase(
                   base.Frame(), base.Identity(), 2, base_c,
                   [&](std::size_t) {
                     return NDArray<const double, 2>(invalid, {2, 2});
                   },
                   base_f, base_occ),
               ArrayError);
  std::array<double, 1> checked{};
  response.GradientInto(NDArray<double, 1>(checked, {1}));
  EXPECT_EQ(checked, gradient);

  SCFAHOptions ah_options;
  ah_options.start_gradient = 10;
  ah_options.direction.max_step = .15;
  ah_options.line_search_steps = 2;
  const auto before_ah = budget.Stats().live_bytes;
  SCFAHWorkspace<double> ah(base, method, budget.GetAllocator(), ah_options);
  EXPECT_EQ(ah.Bytes(), sizeof(ah) + budget.Stats().live_bytes - before_ah);
  std::array<double, 12> state_data{};
  std::array<double, 2> eps{}, occ{2, 0};
  std::array<double, 4> effective{};
  const SCFStateView<double> state{base.Frame(),
                                   1,
                                   std::span(state_data).first(4),
                                   std::span(state_data).subspan(4, 4),
                                   std::span(state_data).subspan(8, 4),
                                   eps,
                                   occ};
  CopyInto(base.Density(), state.Density(0));
  CopyInto(base.Fock(), state.Fock(0));
  CopyInto(base.Coefficients(), state.Coefficients(0));
  std::ranges::copy(state.fock, effective.begin());
  const auto saved = state_data;
  const auto saved_effective = effective;
  const SCFProblemView<double> problem{
      base.Frame(), base.Overlap(), base.Hcore(), NuclearRepulsion(mol.View())};
  ah.Validate(problem, state, method, SCFOptions{});
  struct NoActive : SCFIndependentOrbitals {
    static bool SOSCFActive(std::size_t, std::size_t) {
      return false;
    }
  };
  EXPECT_THROW(ah.Validate(problem, state, NoActive{}, SCFOptions{}),
               ArrayError);

  SCFOptions damped;
  damped.damping = .1;
  EXPECT_THROW(ah.Validate(problem, state, method, damped), ArrayError);
  const auto density = [&](std::size_t) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        state.Density(0).At({i, j}) = 2 * state.Coefficients(0).At({i, 0}) *
                                      state.Coefficients(0).At({j, 0});
      }
    }
  };
  const auto build = [&](auto current, std::span<double> out) {
    potential(current.frame,
              NDArray<const double, 3>(current.density, {1, 2, 2}),
              NDArray<double, 3>(current.fock, {1, 2, 2}));
    CopyInto(base.Hcore(), current.Fock(0), 1., 1.);
    std::ranges::copy(current.fock, out.begin());
  };
  const auto prepared_allocations = budget.Stats().allocations;
  // Failed trial callbacks must not leak trial orbitals/density/Fock.
  for (int failure_stage : {0, 1, 2}) {
    ah.Reset();
    SCFReport interrupted;
    interrupted.energy = base.Report().energy;
    interrupted.gradient_norm = 1;
    EXPECT_THROW(
        ah.TryStep(
            state, std::span<double>(effective), 2, method,
            [&](auto current, std::span<double> out) {
              build(current, out);
              if (failure_stage == 1) {
                throw 42;
              }
            },
            [&](std::size_t h) {
              density(h);
              if (failure_stage == 0) {
                throw 42;
              }
            },
            [&]() -> double { throw 42; }, interrupted, 1e-7, potential),
        int);
    EXPECT_EQ(state_data, saved);
    EXPECT_EQ(effective, saved_effective);
    EXPECT_EQ(interrupted.newton_trials, failure_stage == 0 ? 0U : 1U);
    EXPECT_EQ(interrupted.exact_fock_calls, failure_stage == 0 ? 0U : 1U);
    EXPECT_EQ(interrupted.newton_steps, 0U);
    EXPECT_EQ(budget.Stats().allocations, prepared_allocations);
    // Reuse the same workspace after the exception, without reconstructing it.
    EXPECT_FALSE(ah.TryStep(
        state, std::span<double>(effective), 2, method, build, density,
        [] { return 100.; }, interrupted, 1e-7, potential));
    EXPECT_EQ(state_data, saved);
    EXPECT_EQ(effective, saved_effective);
    state_data = saved;
    effective = saved_effective;
  }
  ah.Reset();
  SCFReport rejected;
  rejected.energy = base.Report().energy;
  rejected.gradient_norm = 1;
  EXPECT_FALSE(ah.TryStep(
      state, std::span<double>(effective), 2, method, build, density,
      [] { return 100.; }, rejected, 1e-7, potential));
  EXPECT_EQ(rejected.newton_trials, 2U);
  EXPECT_EQ(rejected.exact_fock_calls, 2U);
  EXPECT_EQ(rejected.newton_rejected, 2U);
  EXPECT_EQ(rejected.newton_fallbacks, 1U);
  EXPECT_EQ(state_data, saved);
  EXPECT_EQ(effective, saved_effective);
  for (bool one_ulp : {false, true}) {
    for (bool progress : {false, true}) {
      ah.Reset();
      SCFReport flat;
      flat.energy = base.Report().energy;
      flat.gradient_norm = 1;
      const bool accepted = ah.TryStep(
          state, std::span<double>(effective), 2, method,
          [&](auto current, std::span<double> out) {
            build(current, out);
            if (!progress) {
              for (auto& value : current.fock) {
                value *= 1000;
              }
              std::ranges::copy(current.fock, out.begin());
            }
          },
          density,
          [&] {
            return one_ulp ? std::nextafter(
                                 flat.energy,
                                 -std::numeric_limits<double>::infinity())
                           : flat.energy;
          },
          flat, 1e-7, potential);
      EXPECT_EQ(accepted, progress);
      EXPECT_EQ(flat.newton_trials, 1U);
      EXPECT_EQ(flat.newton_roundoff_steps, progress ? 1U : 0U);
      EXPECT_EQ(flat.newton_rejected, progress ? 0U : 1U);
      EXPECT_EQ(flat.newton_fallbacks, progress ? 0U : 1U);
      EXPECT_EQ(flat.newton_steps, progress ? 1U : 0U);
      if (!progress) {
        EXPECT_EQ(state_data, saved);
        EXPECT_EQ(effective, saved_effective);
      }
      state_data = saved;
      effective = saved_effective;
    }
  }
  ah.Reset();
  SCFReport failed;
  failed.energy = base.Report().energy;
  failed.gradient_norm = 1;
  EXPECT_FALSE(ah.TryStep(
      state, std::span<double>(effective), 2, method, build, density,
      [] { return 100.; }, failed, 1e-7,
      [](const auto&, auto, auto out) {
        FillInto(out, std::numeric_limits<double>::quiet_NaN());
      }));
  EXPECT_EQ(failed.newton_trials, 0U);
  EXPECT_EQ(failed.newton_fallbacks, 1U);
  EXPECT_EQ(state_data, saved);
  EXPECT_EQ(effective, saved_effective);
  EXPECT_EQ(budget.Stats().allocations, prepared_allocations);
  const auto live = budget.Stats().live_bytes;
  EXPECT_THROW((SCFAHWorkspace<double>(base, method, budget.GetAllocator(),
                                       ah_options, ah.Bytes() - 1)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);

  const auto rebase_allocations = budget.Stats().allocations;
  // A changed physical base must change the derivative, without changing its
  // chart.
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      f[2 * i + j] += base.Hcore().At({i, j});
    }
  }
  response.Rebase(
      base.Frame(), base.Identity(), 2,
      [&](std::size_t) { return NDArray<const double, 2>(c, {2, 2}); },
      [&](std::size_t) { return NDArray<const double, 2>(d, {2, 2}); },
      [&](std::size_t) { return NDArray<const double, 2>(f, {2, 2}); },
      base_occ);
  response.GradientInto(NDArray<double, 1>(checked, {1}));
  EXPECT_GT(std::abs(checked[0] - gradient[0]), 1e-3);
  const auto finite_energy = [&](double displacement) {
    const std::array<double, 1> x{displacement};
    response.RotateInto(NDArray<const double, 1>(x, {1}),
                        NDArray<double, 3>(state.coefficients, {1, 2, 2}));
    density(0);
    build(state, effective);
    return SCFEnergy(problem, state);
  };
  EXPECT_NEAR(checked[0], (finite_energy(1e-5) - finite_energy(-1e-5)) / (2e-5),
              1e-8);
  EXPECT_EQ(budget.Stats().allocations, rebase_allocations);
  context.Close();
  runtime.Shutdown();
}

TEST(HF, SOSCFFiveMethodsMatchFreshConventionalSolutions) {
  const auto li =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto check = [&](auto make, const Mole& mol) {
    const auto reference = make(mol).WithBackend(GtoBackend::kLibcint).Run();
    SCFOptions options;
    options.max_cycles = 128;
    SOSCFOptions soscf;
    soscf.start_gradient = .2;
    const auto result = make(mol)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithOptions(options)
                            .WithSOSCF(soscf)
                            .Run();
    EXPECT_TRUE(result.Report().converged);
    EXPECT_GT(result.Report().soscf_steps, 0U);
    EXPECT_NEAR(result.Report().energy, reference.Report().energy, 2e-9);
    EXPECT_LT(result.Report().gradient_norm, options.gradient_tolerance);
  };
  check([](const Mole& m) { return RHF(m); }, water);
  check([](const Mole& m) { return UHF(m); }, li);
  check([](const Mole& m) { return ROHF(m); }, li);
  check([](const Mole& m) { return GHF(m); }, li);
  check([](const Mole& m) { return DHF(m); }, li);
}
#endif

TEST(HF, SOSCFMetricRankLossAndFockBudgetFallback) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 9> overlap{1, 0, 0, 0, 1, 0, 0, 0, 0},
      h{-1, .2, 0, .2, .5, 0, 0, 0, 7}, d{}, f{}, c{};
  std::array<double, 3> eps{}, occ{};
  const SCFProblemView<double> problem{
      frame, {overlap, {3, 3}}, {h, {3, 3}}, 0};
  const SCFStateView<double> state{frame, 1, d, f, c, eps, occ};
  const std::array filling{SCFOccupation{1, 0, 2}};
  SCFOptions options;
  options.max_cycles = 128;
  options.soscf.emplace();
  options.soscf->start_gradient = 10;
  options.soscf->max_fock_calls = 1;
  BudgetAllocator budget(SystemAllocator());
  SCFWorkspace<double> workspace(3, 1, budget.GetAllocator(), options);
  SCFIndependentOrbitals orbitals;
  SCFSOSCFWorkspace<double> soscf(3, 1, budget.GetAllocator(), *options.soscf,
                                  orbitals);
  std::size_t calls = 0;
  const auto allocated = budget.Stats().allocations;
  auto build = [&](auto current, std::span<double> effective) {
    ++calls;
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        effective[3 * i + j] = current.fock[3 * i + j] =
            h[3 * i + j] + .2 * static_cast<double>((i + 1) * (j + 1)) *
                               current.density[3 * i + j];
      }
    }
  };
  const auto report =
      workspace.Run(problem, filling, state, build, false, orbitals, &soscf);
  EXPECT_TRUE(report.converged);
  EXPECT_EQ(report.rank, 2U);
  EXPECT_EQ(report.exact_fock_calls, calls);
  EXPECT_EQ(report.soscf_trials, 1U);
  EXPECT_EQ(report.soscf_steps, 1U);
  EXPECT_GT(report.soscf_fallbacks, 0U);
  EXPECT_EQ(budget.Stats().allocations, allocated);
  EXPECT_EQ(occ[2], 0);
  EXPECT_TRUE(std::isinf(eps[2]));
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(c[3 * i + 2], 0);
  }
}

TEST(HF, OrbitalProjectionUsesMetricRankStridesAndExplicitNormalization) {
  using C = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  OrbitalProjectionWorkspace<C> workspace(2, 2, 1, budget.GetAllocator());
  EXPECT_THROW(OrbitalProjectionWorkspace<C>(2, 2, 1, budget.GetAllocator(),
                                             workspace.Bytes() - 1),
               ArrayError);
  std::array<C, 4> s{1, .2, .2, 2}, cross{1, .1, .2, 1};
  std::array<C, 2> source{C(0, -1), C(1)}, output{C(42), C(42)};
  const NDArray<const C, 2> c(source, {2, 1}, {-1, 1}, 1, true);
  const NDArray<C, 2> out(output, {2, 1}, {-1, 1}, 1);
  const auto allocations = budget.Stats().allocations;
  const auto compute = [&](bool normalize) {
    return workspace.Compute(NDArray<const C, 2>(s, {2, 2}),
                             NDArray<const C, 2>(cross, {2, 2}), c, out,
                             normalize);
  };
  EXPECT_EQ(compute(false).rank, 2U);
  EXPECT_NEAR(std::abs(output[1] - C(1)), 0, 1e-12);
  EXPECT_NEAR(std::abs(output[0] - C(0, .5)), 0, 1e-12);
  EXPECT_EQ(compute(true).rank, 2U);
  EXPECT_NEAR(std::abs(output[1] - C(1 / std::sqrt(1.5))), 0, 1e-12);
  EXPECT_NEAR(std::abs(output[0] - C(0, .5 / std::sqrt(1.5))), 0, 1e-12);
  EXPECT_THROW(workspace.Compute(NDArray<const C, 2>(s, {2, 2}),
                                 NDArray<const C, 2>(cross, {2, 2}), c,
                                 NDArray<C, 2>(source, {2, 1})),
               ArrayError);
  s = {1, 1, 1, 1};
  cross = {1, 0, 1, 0};
  EXPECT_EQ(compute(true).rank, 1U);
  EXPECT_NEAR(std::abs(output[0] - C(.5)), 0, 1e-12);
  EXPECT_NEAR(std::abs(output[1] - C(.5)), 0, 1e-12);
  const auto saved = output;
  s[3] = -1;
  EXPECT_THROW(compute(true), ArrayError);
  EXPECT_EQ(output, saved);
  s = {1, 0, 0, 1};
  cross.fill(0);
  EXPECT_THROW(compute(true), ArrayError);
  EXPECT_EQ(output, saved);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(HF, CrossOverlapHasAnalyticGaussianValuesAndPreflightsOutput) {
  auto left = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n.7 1\nEND",
                                     "cross-left", SystemAllocator());
  auto right = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1.2 1\nEND",
                                      "cross-right", SystemAllocator());
  ASSERT_TRUE(left);
  ASSERT_TRUE(right);
  const auto bra = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1)
                       .Bohr()
                       .Basis(left.Value().View())
                       .Build();
  const auto ket = Mole::Create()
                       .Atom("H", 0, 0, .3)
                       .Bohr()
                       .Basis(right.Value().View())
                       .Build();
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpherical);
  std::array<double, 2> data{42, 42};
  const NDArray<double, 2> output(data, {2, 1}, {-1, 1}, 1);
  EXPECT_THROW(CrossOverlapInto(bra.View(), ket.View(), request, output,
                                bra.GetAllocator(), sizeof(data) - 1),
               ArrayError);
  EXPECT_EQ(data, (std::array<double, 2>{42, 42}));
  CrossOverlapInto(bra.View(), ket.View(), request, output, bra.GetAllocator());
  for (std::size_t i = 0; i < 2; ++i) {
    const auto distance = static_cast<double>(i) - .3;
    const auto expected = std::pow(2 * std::sqrt(.7 * 1.2) / 1.9, 1.5) *
                          std::exp(-.7 * 1.2 / 1.9 * distance * distance);
    EXPECT_NEAR(output.At({i, 0}), expected, 1e-13);
  }
  const auto saved = data;
  request.op = GtoOperator::kKinetic;
  EXPECT_THROW(CrossOverlapInto(bra.View(), ket.View(), request, output,
                                bra.GetAllocator()),
               ArrayError);
  EXPECT_EQ(data, saved);
}

TEST(HF, SmallCrossOverlapMatchesAnalyticGaussianMomentumMetric) {
  using C = std::complex<double>;
  auto left = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n.7 1\nEND",
                                     "small-left", SystemAllocator());
  auto right = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1.2 1\nEND",
                                      "small-right", SystemAllocator());
  ASSERT_TRUE(left);
  ASSERT_TRUE(right);
  const auto bra = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Bohr()
                       .Basis(left.Value().View())
                       .Build();
  const auto ket = Mole::Create()
                       .Atom("H", 0, 0, .3)
                       .Bohr()
                       .Basis(right.Value().View())
                       .Build();
  std::array<C, 4> data{};
  const NDArray<C, 2> output(data, {2, 2});
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kSmallOverlap,
                     AoRepresentation::kSpinor);
  CrossOverlapInto(bra.View(), ket.View(), request, output, bra.GetAllocator());
  const auto reduced = .7 * 1.2 / 1.9;
  const auto overlap =
      std::pow(2 * std::sqrt(.7 * 1.2) / 1.9, 1.5) * std::exp(-reduced * .09);
  const auto expected = 2 * reduced * (3 - 2 * reduced * .09) * overlap;
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_NEAR(std::abs(output.At({i, j}) - (i == j ? expected : 0)), 0,
                  1e-13);
    }
  }
}

TEST(HF, RkbOrbitalProjectionBalancesMetricAndChangesSmallComponentScale) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  const auto source = DHF(mol).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(source.Report().converged);
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const auto n = source.Frame().dimension;
  for (const double scale : {source.Frame().small_component_scale, 1e-8, .1}) {
    const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                                   AOFrameLayout::kRkb, scale);
    const auto density =
        ProjectInitialOrbitals<C>(mol, frame, 1, source, request);
    const double ratio = source.Frame().small_component_scale / scale;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        // Compare in balanced coordinates to avoid magnifying rounding by
        // 1/k^2.
        const auto actual =
            density.Span()[i * n + j] /
            ((i >= n / 2 ? ratio : 1.) * (j >= n / 2 ? ratio : 1.));
        EXPECT_NEAR(std::abs(actual - source.Density().At({i, j})), 0, 1e-10);
      }
    }
  }
  EXPECT_THROW(
      ProjectInitialOrbitals<C>(mol, source.Frame(), 2, source, request),
      ArrayError);
  const auto tiny = MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                                AOFrameLayout::kRkb, 1e-300);
  EXPECT_THROW(ProjectInitialOrbitals<C>(mol, tiny, 1, source, request),
               ArrayError);
}

TEST(HF, RkbSmallBasisOrbitalsSeedLargerBasis) {
  const auto small =
      Mole::Create().Atom("He", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto large =
      Mole::Create().Atom("He", 0, 0, 0).Bohr().Basis("cc-pvdz").Build();
  const auto source = DHF(small).WithBackend(GtoBackend::kLibcint).Run();
  const auto projected = DHF(large)
                             .WithBackend(GtoBackend::kLibcint)
                             .WithInitialGuess(source)
                             .Run();
  const auto reference = DHF(large).WithBackend(GtoBackend::kLibcint).Run();
  EXPECT_TRUE(projected.Report().converged);
  EXPECT_NEAR(projected.Report().energy, reference.Report().energy, 1e-9);
#if defined(AUTOQC_USE_HDF5)
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    ScratchSession session(context, small.GetAllocator(), ".", "rkb-projection",
                           "scf");
    const auto path = SaveSCFCheckpoint(session, source);
    const auto saved = LoadSCFOrbitals<std::complex<double>>(path.View());
    const auto restored = DHF(large)
                              .WithBackend(GtoBackend::kLibcint)
                              .WithInitialGuess(saved)
                              .Run();
    EXPECT_TRUE(restored.Report().converged);
    EXPECT_NEAR(restored.Report().energy, reference.Report().energy, 1e-9);
    session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
#endif
}

TEST(HF, AtomDefaultPreservesExplicitMinaoAndCoreGuesses) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Basis("sto-3g")
                            .Build();
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  const auto density = MakeMinaoDensity(molecule, request);
  // Independent PySCF 2.14 ANO oracle with repository STO-3G version 1.
  const std::array expected{.924597042518861, .09577057885790186,
                            .09577057885790186, .9245970425188602};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(density.Span()[i], expected[i], 1e-12);
  }
  const auto frame = RHF::MakeFrame(molecule.View());
  const auto atomic = MakeInitialGuess<double>(molecule, frame, 1, request);
  const std::array atomic_expected{1., 0., 0., 1.};
  for (std::size_t i = 0; i < atomic_expected.size(); ++i) {
    EXPECT_NEAR(atomic.Span()[i], atomic_expected[i], 1e-12);
  }
  SCFOptions options;
  options.max_cycles = 1;
  const auto automatic = RHF(molecule)
                             .WithOptions(options)
                             .WithBackend(GtoBackend::kLibcint)
                             .Run();
  const auto atom = RHF(molecule)
                        .WithOptions(options)
                        .WithBackend(GtoBackend::kLibcint)
                        .WithInitialGuess(InitialGuessKind::kAtom)
                        .Run();
  const auto minao = RHF(molecule)
                         .WithOptions(options)
                         .WithBackend(GtoBackend::kLibcint)
                         .WithInitialGuess(InitialGuessKind::kMinao)
                         .Run();
  const auto core = RHF(molecule)
                        .WithOptions(options)
                        .WithBackend(GtoBackend::kLibcint)
                        .WithInitialGuess(InitialGuessKind::kCore)
                        .Run();
  EXPECT_EQ(automatic.Report().energy, atom.Report().energy);
  EXPECT_EQ(automatic.Report().exact_fock_calls,
            atom.Report().exact_fock_calls);
  EXPECT_NEAR(minao.Report().energy, atom.Report().energy, 1e-10);
  EXPECT_EQ(automatic.Report().exact_fock_calls, 2U);
  EXPECT_EQ(core.Report().exact_fock_calls, 1U);
  EXPECT_NEAR(automatic.Report().electrons, 2, 1e-12);
  double raw_electrons = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      raw_electrons +=
          density.Span()[2 * i + j] * automatic.Overlap().At({j, i});
    }
  }
  EXPECT_NEAR(raw_electrons, 1.9754806574806678, 1e-12);
  const auto ghost =
      Mole::Create().GhostAtom("H", 0, 0, 0).Basis("sto-3g").Build();
  EXPECT_EQ(MakeMinaoDensity(ghost, request).Span()[0], 0);
  EXPECT_THROW(MakeMinaoDensity(ghost, request, -1.), ArrayError);
}

TEST(HF, AtomicReferenceAndIsolatedProblemPreserveNuclearAndBasisDefinitions) {
  for (std::size_t z = 1; z < kAtomicReferences.size(); ++z) {
    double electrons = 0;
    for (std::size_t l = 0; l < 4; ++l) {
      for (std::size_t radial = 0; radial < 8; ++radial) {
        electrons +=
            static_cast<double>(2 * l + 1) *
            AtomicSphericalOccupation(static_cast<std::uint32_t>(z), l, radial);
      }
    }
    EXPECT_NEAR(electrons, double(z), 1e-12);
  }
  EXPECT_NEAR(AtomicSphericalOccupation(6, 1, 0), 2. / 3., 1e-15);
  EXPECT_THROW(AtomicSphericalOccupation(118, 0, 0), ArrayError);
  const auto atom = [] {
    const auto molecule = Mole::Create()
                              .Atom("Li", 0, 0, 0)
                              .Atom("H", 0, 0, 3)
                              .Bohr()
                              .Basis("sto-3g")
                              .BasisForAtom(1, "cc-pvdz")
                              .Nucleus(1, NuclearModel::kGaussian, 12.)
                              .Build();
    return BuildAtomicProblem(molecule, 1);
  }();
  EXPECT_EQ(atom.NumAtoms(), 1U);
  EXPECT_EQ(atom.NumAOs(AoRepresentation::kSpherical), 5U);
  EXPECT_EQ(atom.View().electrons, 1U);
  EXPECT_EQ(atom.View().centers[0].position[2], 3.);
  EXPECT_EQ(atom.View().centers[0].model, NuclearModel::kGaussian);
  EXPECT_EQ(atom.View().centers[0].zeta, 12.);
  const auto ion = BuildAtomicProblem(atom, 0, 1);
  EXPECT_EQ(ion.View().electrons, 0U);
  EXPECT_THROW(BuildAtomicProblem(atom, 1), ArrayError);
}

TEST(
    HF,
    SphericalAtomicReferenceMatchesIndependentEnergiesAndFractionalOccupations) {
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  const std::array symbols{"H", "C", "Fe"};
  const std::array energies{-0.49927840341958307, -37.327421827178156,
                            -1261.5740069075962};
  for (std::size_t a = 0; a < symbols.size(); ++a) {
    const auto atom =
        Mole::Create().Atom(symbols[a], 0, 0, 0).Basis("cc-pvdz").Build();
    const auto result = MakeAtomicReference(atom, request);
    EXPECT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, energies[a], 2e-9);
    EXPECT_NEAR(result.Report().electrons, double(atom.View().electrons),
                1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_LT(result.Report().orthogonality_error, 1e-10);
    double total = 0;
    std::size_t fractional = 0;
    for (double value : result.Occupations()) {
      total += value;
      fractional += value > 0 && value < 2;
    }
    EXPECT_NEAR(total, double(atom.View().electrons), 1e-12);
    EXPECT_EQ(fractional, a == 0 ? 1U : (a == 1 ? 3U : 5U));
    if (a == 1) {
      BudgetAllocator budget(SystemAllocator());
      AtomicRHFOrbitals policy(atom.View(), result.Overlap(),
                               budget.GetAllocator(), 1e-10);
      const auto n = result.Frame().dimension;
      auto c = GtoAllocate<double>(budget.GetAllocator(), n * n);
      auto real = GtoAllocate<double>(budget.GetAllocator(), 2 * n);
      const SCFStateView<double> state{
          result.Frame(),        1, {}, {}, c.Span(), real.Span().first(n),
          real.Span().subspan(n)};
      const auto allocations = budget.Stats().allocations;
      for (int repeat = 0; repeat < 3; ++repeat) {
        policy.Diagonalize(result.Fock(), state, 0, result.Report().rank);
      }
      EXPECT_EQ(budget.Stats().allocations, allocations);
      BudgetAllocator tiny(SystemAllocator(), 1);
      EXPECT_THROW((AtomicRHFOrbitals(atom.View(), result.Overlap(),
                                      tiny.GetAllocator(), 1e-10)),
                   std::bad_alloc);
      EXPECT_EQ(tiny.Stats().live_bytes, 0U);
      auto stale = atom.View();
      stale.state_hash[0] ^= 1;
      EXPECT_THROW((AtomicRHFOrbitals(stale, result.Overlap(),
                                      budget.GetAllocator(), 1e-10)),
                   ArrayError);
      EXPECT_THROW(policy.Diagonalize(result.Fock(), state, 0, n - 1),
                   ArrayError);
      SCFOptions short_run;
      short_run.max_cycles = 1;
      EXPECT_THROW(MakeAtomicReference(atom, request, short_run), ArrayError);
    }
  }
}

TEST(HF, AtomicAndHuckelGuessesSupportMixedBasisGhostsAndAllFiveMethods) {
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .GhostAtom("H", 0, 2, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  auto density = MakeAtomicDensity(mol, request);
  const std::array expected{1., 0., 0., 0., 0., 0., 0., 0., 1.};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(density.Span()[i], expected[i], 1e-12);
  }
  const auto mixed = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 2)
                         .Bohr()
                         .Basis("sto-3g")
                         .BasisForAtom(1, "cc-pvdz")
                         .Build();
  std::array<std::size_t, 2> dimensions{};
  WithAtomicReferences(mixed, request,
                       [&](std::size_t center, const auto& atom) {
                         dimensions[center] = atom.Frame().dimension;
                       });
  EXPECT_EQ(dimensions, (std::array<std::size_t, 2>{1, 5}));
  const auto h2 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, 1.4)
                      .Bohr()
                      .Basis("sto-3g")
                      .Build();
  for (const auto kind : {InitialGuessKind::kAtom, InitialGuessKind::kHuckel,
                          InitialGuessKind::kModifiedHuckel}) {
    const auto check = [&](auto method) {
      const auto result =
          method.WithBackend(GtoBackend::kLibcint).WithInitialGuess(kind).Run();
      EXPECT_TRUE(result.Report().converged);
      EXPECT_NEAR(result.Report().electrons, 2., 1e-10);
      EXPECT_LT(result.Report().gradient_norm, 1e-7);
      return result.Report().energy;
    };
    const auto energy = check(RHF(h2));
    EXPECT_NEAR(check(UHF(h2)), energy, 1e-10);
    EXPECT_NEAR(check(ROHF(h2)), energy, 1e-10);
    EXPECT_NEAR(check(GHF(h2)), energy, 1e-10);
    EXPECT_NEAR(check(DHF(h2)), -1.1167276301590605, 1e-8);
  }
  const auto ion = BuildAtomicProblem(h2, 0, 1);
  EXPECT_THROW(MakeAtomicReference(ion, request), ArrayError);
  const std::array wrong_population{SCFOccupation{2, 0, 2}};
  EXPECT_THROW(MakeHuckelDensity(h2, request, wrong_population), ArrayError);
  auto duplicate = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n1 1 1\nEND",
                                          "atomic-rank", SystemAllocator());
  ASSERT_TRUE(duplicate);
  const auto helium = Mole::Create()
                          .Atom("He", 0, 0, 0)
                          .Basis(duplicate.Value().View())
                          .Build();
  const auto reduced = MakeAtomicReference(helium, request);
  EXPECT_EQ(reduced.Report().rank, 1U);
  const double pi = std::acos(-1.);
  EXPECT_NEAR(reduced.Report().energy,
              3 - 8 * std::sqrt(2 / pi) + 2 / std::sqrt(pi), 1e-12);
  EXPECT_NEAR(reduced.Report().electrons, 2., 1e-12);
}

template <class T>
struct CountingCoulombJK {
  JKWorkspace<double, T>& workspace;
  std::size_t& calls;
  JKReport Compute(std::span<const DensityView<T>> densities,
                   std::span<const JKOutput<T>> output, bool j, bool k,
                   GtoWrite write) {
    ++calls;
    return workspace.Compute(densities, output, j, k, write);
  }
};

TEST(HF, CustomJKPreparationUsesSharedFourMethodDriverAndChecksFrame) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  const auto check = [&]<class Method>(Method&& method) {
    using T = typename std::remove_reference_t<Method>::Scalar;
    method.WithBackend(GtoBackend::kLibcint);
    const auto reference = method.Run();
    std::size_t prepared = 0, calls = 0;
    bool wrong_frame = false;
    const auto prepare = [&](const Mole& owned, GtoRequest request, JKAlgorithm,
                             ExecutionContext& context, std::size_t rhs,
                             auto&& consume) {
      ++prepared;
      // Deliberately use direct even though the method default is in-core.
      const JKPlan<double> plan(owned.View(), request, JKAlgorithm::kDirect,
                                GtoSymmetry::kS8, owned.GetAllocator(),
                                context);
      JKWorkspace<double, T> workspace(plan, rhs, owned.GetAllocator());
      CountingCoulombJK<T> provider{workspace, calls};
      auto frame = plan.Frame();
      if (wrong_frame) {
        frame.identity[0] ^= 1;
      }
      return consume(frame, provider);
    };
    const auto actual = method.RunWithJK(prepare);
    EXPECT_EQ(prepared, 1U);
    EXPECT_EQ(calls, actual.Report().exact_fock_calls);
    EXPECT_GT(calls, 0U);
    EXPECT_TRUE(actual.Report().converged);
    EXPECT_EQ(actual.Identity(), reference.Identity());
    EXPECT_NEAR(actual.Report().energy, reference.Report().energy, 1e-10);
    const auto optimized = method.RunWithOptimizer(
        SCFTRAH::Automatic(), NonrelativisticOneBody{}, prepare);
    EXPECT_TRUE(optimized.Report().converged);
    EXPECT_NEAR(optimized.Report().energy, reference.Report().energy, 1e-10);
    const auto saved = calls;
    wrong_frame = true;
    EXPECT_THROW(method.RunWithJK(prepare), ArrayError);
    EXPECT_EQ(calls, saved);
  };
  const auto missing = [](const Mole&, GtoRequest, JKAlgorithm,
                          ExecutionContext&, std::size_t,
                          auto&&) { return SCFReport{}; };
  EXPECT_THROW(RHF(mol).RunWithJK(missing), ArrayError);
  check(RHF(mol));
  check(UHF(mol));
  check(ROHF(mol));
  check(GHF(mol));
}

struct CountingRkbJK {
  RkbJKWorkspace& workspace;
  std::array<std::size_t, 3>& calls;
  JKReport Compute(std::span<const DensityView<std::complex<double>>> densities,
                   std::span<const JKOutput<std::complex<double>>> output,
                   bool j, bool k, GtoWrite write, DiracCoulombLevel level) {
    ++calls[static_cast<std::size_t>(level)];
    return workspace.Compute(densities, output, j, k, write, level);
  }
};

TEST(HF, CustomRkbJKReceivesHamiltonianAndCoulombStaging) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  const auto check = [&]<DiracInteraction interaction>() {
    auto method = DHF<DiracOptions{.interaction = interaction}>(mol);
    method.WithBackend(GtoBackend::kLibcint).WithCoulombStaging(8);
    const auto reference = method.Run();
    std::array<std::size_t, 3> calls{};
    std::size_t prepared = 0;
    const auto prepare = [&](const Mole& owned, GtoRequest request,
                             JKAlgorithm algorithm, auto actual,
                             ExecutionContext& context, std::size_t rhs,
                             auto&& consume) {
      ++prepared;
      static_assert(decltype(actual)::kOptions.interaction == interaction);
      const RkbJKPlan plan(owned.View(), request, algorithm, actual,
                           owned.GetAllocator(), context);
      RkbJKWorkspace workspace(plan, rhs, owned.GetAllocator());
      CountingRkbJK provider{workspace, calls};
      return consume(plan.Frame(), provider);
    };
    const auto actual = method.RunWithJK(prepare);
    EXPECT_EQ(prepared, 1U);
    for (auto count : calls) {
      EXPECT_GT(count, 0U);
    }
    EXPECT_EQ(calls[0] + calls[1],
              actual.Report().dirac_preliminary_fock_calls);
    EXPECT_EQ(calls[2], actual.Report().exact_fock_calls);
    EXPECT_TRUE(actual.Report().converged);
    EXPECT_EQ(actual.Report().initial_guess.exact_fock_calls,
              reference.Report().initial_guess.exact_fock_calls);
    EXPECT_EQ(actual.Identity(), reference.Identity());
    EXPECT_NEAR(actual.Report().energy, reference.Report().energy, 1e-10);
    const auto optimized =
        method.RunWithOptimizer(SCFTRAH::Automatic(), prepare);
    EXPECT_TRUE(optimized.Report().converged);
    EXPECT_EQ(optimized.Report().initial_guess.exact_fock_calls,
              reference.Report().initial_guess.exact_fock_calls);
    EXPECT_NEAR(optimized.Report().energy, reference.Report().energy, 1e-10);
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
}

TEST(HF, ModifiedHuckelMatchesIndependentWaterDensity) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, 1.4, 1.1)
                       .Atom("H", 0, -1.4, 1.1)
                       .Bohr()
                       .Basis("cc-pvdz")
                       .Build();
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  const auto result = MakeInitialGuess<double>(
      mol, RHF(mol).Frame(), 1, request, InitialGuessKind::kModifiedHuckel);
  const auto n = mol.NumAOs(AoRepresentation::kSpherical);
  // PySCF 2.14 updated GWH, identical cc-pvdz.1.nw, converged atomic
  // references.
  const std::array<std::array<std::size_t, 2>, 7> indices{
      {{0, 0}, {0, 1}, {1, 1}, {2, 2}, {0, 14}, {14, 14}, {14, 19}}};
  const std::array expected{1.9975735397820822,   -.03023673652775337,
                            1.561785214853576,    .0016958306935573944,
                            .0019932123537357654, .37659114581555175,
                            -.2685111737448187};
  for (std::size_t i = 0; i < indices.size(); ++i) {
    EXPECT_NEAR(result.Span()[indices[i][0] * n + indices[i][1]], expected[i],
                1e-10);
  }
  SCFCheckHermitian(NDArray<const double, 2>(result.Span(), {n, n}));
}

TEST(HF, SmallBasisOrbitalsAndCheckpointSeedLargerBasis) {
  const auto small = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .Basis("sto-3g")
                         .Build();
  const auto large = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .Basis("cc-pvdz")
                         .Build();
  const auto source = RHF(small).WithBackend(GtoBackend::kLibcint).Run();
  const auto reference = RHF(large).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(source.Report().converged);
  ASSERT_TRUE(reference.Report().converged);
  RHF method(large);
  method.WithBackend(GtoBackend::kLibcint).WithInitialGuess(source);
  const auto projected = method.Run();
  ASSERT_TRUE(projected.Report().converged);
  EXPECT_NEAR(projected.Report().energy, reference.Report().energy, 1e-10);
  EXPECT_NEAR(projected.Report().electrons, 2, 1e-10);
  const auto generalized = GHF(small).WithBackend(GtoBackend::kLibcint).Run();
  const auto g = GHF(large)
                     .WithBackend(GtoBackend::kLibcint)
                     .WithInitialGuess(generalized)
                     .Run();
  EXPECT_TRUE(g.Report().converged);
  EXPECT_NEAR(g.Report().energy, reference.Report().energy, 1e-9);
  const auto atom_small =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto atom_large =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("cc-pvdz").Build();
  const auto usource =
      UHF(atom_small).WithSpin(1).WithBackend(GtoBackend::kLibcint).Run();
  const auto uref =
      UHF(atom_large).WithSpin(1).WithBackend(GtoBackend::kLibcint).Run();
  const auto u = UHF(atom_large)
                     .WithSpin(1)
                     .WithBackend(GtoBackend::kLibcint)
                     .WithInitialGuess(usource)
                     .Run();
  EXPECT_TRUE(u.Report().converged);
  EXPECT_NEAR(u.Report().energy, uref.Report().energy, 1e-9);
#ifdef AUTOQC_USE_HDF5
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    ScratchSession session(context, small.GetAllocator(), ".", "guess-test",
                           "scf");
    const auto path = SaveSCFCheckpoint(session, source);
    {
      const auto loaded = LoadSCFOrbitals(RHF(small), path.View());
      method.WithInitialGuess(loaded);
      EXPECT_EQ(loaded.Occupations().size(), source.Occupations().size());
      for (std::size_t i = 0; i < source.Coefficients().Size(); ++i) {
        EXPECT_EQ(loaded.Coefficients().Read(i), source.Coefficients().Read(i));
      }
      EXPECT_THROW(method.WithRestart(loaded), ArrayError);
    }
    const auto restarted = method.Run();
    EXPECT_TRUE(restarted.Report().converged);
    EXPECT_NEAR(restarted.Report().energy, projected.Report().energy, 1e-12);
    session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
#endif
}

#ifdef AUTOQC_USE_HDF5
TEST(HF, CheckpointConvenienceSaveOwnsSessionAndPreservesRestartContract) {
  constexpr auto can_borrow = []<class R>() {
    return requires(R&& restart) { std::forward<R>(restart).Densities(); };
  };
  static_assert(can_borrow.template operator()<SCFRestart<double>&>());
  static_assert(can_borrow.template operator()<const SCFRestart<double>&>());
  static_assert(!can_borrow.template operator()<SCFRestart<double>>());
  static_assert(!can_borrow.template operator()<const SCFRestart<double>>());
  static_assert(
      !can_borrow.template operator()<SCFRestart<std::complex<double>>>());
  if (!CheckpointWriteAvailable()) {
    GTEST_SKIP() << "checkpoint publication backend unavailable";
  }
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(16)
                       .Build();
  SCFOptions once;
  once.max_cycles = 1;
  const auto cleanup = [](ScratchPath path) {
    // Remove only this save's file, module directory and unique run directory.
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(std::remove(path.CStr()), 0);
      const auto slash = path.View().find_last_of('/');
      ASSERT_NE(slash, std::string_view::npos);
      ScratchPath parent;
      parent.Assign(path.View().substr(0, slash));
      path = parent;
    }
  };
  const auto check = [&](auto make_method, std::string_view name) {
    using T = typename decltype(make_method(mol))::Scalar;
    const auto saved = [&] {
      auto method = make_method(mol);
      const auto result = method.WithBackend(GtoBackend::kLibcint)
                              .WithOptions(once)
                              .WithInitialGuess(InitialGuessKind::kCore)
                              .Run();
      return std::pair{SaveSCFCheckpoint(result, ".", name, 7, 32), result};
    }();
    const auto& [path, reference] = saved;
    EXPECT_TRUE(path.View().ends_with(name));
    EXPECT_THROW(SaveSCFCheckpoint(reference, ".", "../escape.chk"),
                 StorageError);
    EXPECT_THROW(SaveSCFCheckpoint(reference, ".", name, 0), ArrayError);
    EXPECT_THROW(SaveSCFCheckpoint(reference, ".", name, 8, 1), ArrayError);
    EXPECT_THROW(SaveSCFCheckpoint(reference, "", name), StorageError);
    const auto second = SaveSCFCheckpoint(reference, ".", name, 7, 32);
    EXPECT_NE(path.View(), second.View());
    auto method = make_method(mol);
    method.WithBackend(GtoBackend::kLibcint).WithOptions(once);
    {
      const auto restart = LoadSCFCheckpoint(method, path.View(), 32);
      EXPECT_EQ(restart.Frame(), reference.Frame());
      for (std::size_t h = 0; h < reference.Channels(); ++h) {
        for (std::size_t i = 0; i < reference.Density(h).Size(); ++i) {
          EXPECT_EQ(restart.Densities()[h].matrix.Read(i),
                    reference.Density(h).Read(i));
        }
      }
      method.WithRestart(restart);
    }
    {
      const auto orbitals = LoadSCFOrbitals<T>(second.View(), 16, 32);
      EXPECT_EQ(orbitals.Frame(), reference.Frame());
      for (std::size_t i = 0; i < reference.Coefficients().Size(); ++i) {
        EXPECT_EQ(orbitals.Coefficients().Read(i),
                  reference.Coefficients().Read(i));
      }
    }
    cleanup(path);
    cleanup(second);
    const auto resumed = method.Run();
    EXPECT_EQ(resumed.Identity(), reference.Identity());
    EXPECT_NEAR(resumed.Report().electrons, 2, 1e-10);
    EXPECT_LE(resumed.Report().orthogonality_error, 1e-9);
  };
  check([](const Mole& molecule) { return RHF(molecule); }, "rhf.chk");
  check([](const Mole& molecule) { return DHF(molecule); }, "dhf.chk");
}

TEST(HF, CheckpointOrbitalsDiscoverSourceAndOwnItAfterFileAndMoleculeDie) {
  std::optional<SCFCheckpointOrbitals<double>> snapshot;
  {
    const auto small = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("H", 0, 0, 1.4)
                           .Bohr()
                           .Basis("sto-3g")
                           .MaxMemory(8)
                           .Build();
    const auto result = RHF(small).WithBackend(GtoBackend::kLibcint).Run();
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, small.GetAllocator(), ".",
                             "discover-test", "scf");
      const auto path = SaveSCFCheckpoint(session, result);
      snapshot.emplace(path.View(), 8, 32);
      EXPECT_EQ(snapshot->Identity(), result.Identity());
      EXPECT_EQ(snapshot->Frame(), result.Frame());
      EXPECT_EQ(snapshot->Molecule().View().state_hash,
                small.View().state_hash);
      EXPECT_LT(snapshot->Bytes(), 8'000'000U);
      for (std::size_t i = 0; i < result.Coefficients().Size(); ++i) {
        EXPECT_EQ(snapshot->Coefficients().Read(i),
                  result.Coefficients().Read(i));
      }
      EXPECT_THROW(LoadSCFOrbitals<std::complex<double>>(path.View(), 8, 32),
                   ArrayError);
      EXPECT_THROW(LoadSCFOrbitals(path.View(), 0, 32), ArrayError);
      session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  }
  ASSERT_TRUE(snapshot);
  const auto target = Mole::Create()
                          .Atom("H", 0, 0, 0)
                          .Atom("H", 0, 0, 1.4)
                          .Bohr()
                          .Basis("cc-pvdz")
                          .Build();
  auto method = RHF(target);
  method.WithBackend(GtoBackend::kLibcint).WithInitialGuess(*snapshot);
  snapshot.reset();
  const auto projected = method.Run();
  const auto reference = RHF(target).WithBackend(GtoBackend::kLibcint).Run();
  EXPECT_TRUE(projected.Report().converged);
  EXPECT_NEAR(projected.Report().energy, reference.Report().energy, 1e-10);
}

TEST(HF, ComplexRHFCheckpointPreservesPhaseAndProjectsAfterSourceLifetime) {
  using T = std::complex<double>;
  std::optional<SCFCheckpointOrbitals<T>> snapshot;
  SCFOptions convergence;
  convergence.max_cycles = 128;
  convergence.energy_tolerance = 1e-12;
  convergence.gradient_tolerance = convergence.density_tolerance = 1e-9;
  {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 2.5, 0, 0)
                         .Atom("H", 2.5, 2.5, 0)
                         .Atom("H", 0, 2.5, 0)
                         .Basis("sto-3g")
                         .Build();
    RHF real(mol);
    real.WithOptions(convergence)
        .WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    ASSERT_TRUE(real.RunWithOptimizer(SCFCIAH{}).Report().converged);
    ComplexRHF method(mol);
    method.WithOptions(convergence).WithBackend(GtoBackend::kLibcint);
    const auto optimized = real.StableOPT(method);
    ASSERT_TRUE(optimized.changed_method);
    const auto& result = optimized.result;
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, mol.GetAllocator(), ".",
                             "complex-checkpoint", "scf");
      const auto path = SaveSCFCheckpoint(session, result);
      snapshot.emplace(path.View(), 32, 32);
      const auto restart = LoadSCFCheckpoint(method, path.View(), 32);
      EXPECT_EQ(snapshot->Frame(), result.Frame());
      EXPECT_EQ(snapshot->Frame().layout, AOFrameLayout::kNative);
      EXPECT_EQ(snapshot->Identity(), result.Identity());
      EXPECT_EQ(snapshot->Channels(), 1U);
      EXPECT_LT(snapshot->Bytes(), 32'000'000U);
      EXPECT_TRUE(
          std::ranges::equal(snapshot->Occupations(), result.Occupations()));
      for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
          EXPECT_EQ(snapshot->Coefficients().At({i, j}),
                    result.Coefficients().At({i, j}));
          EXPECT_EQ(restart.Densities()[0].matrix.At({i, j}),
                    result.Density().At({i, j}));
        }
      }
      EXPECT_THROW(LoadSCFOrbitals<double>(path.View(), 32, 32), ArrayError);
      EXPECT_THROW(LoadSCFOrbitals<T>(path.View(), 0, 32), ArrayError);
      EXPECT_THROW(LoadSCFCheckpoint(RHF(mol), path.View(), 32), ArrayError);
      EXPECT_THROW(LoadSCFCheckpoint(method, path.View(), 32, SFX2C1e{}),
                   ArrayError);
      const auto other = Mole::Create()
                             .Atom("H", 0, 0, 0)
                             .Atom("H", 2.5, 0, 0)
                             .Atom("H", 2.5, 2.5, 0)
                             .Atom("H", 0, 2.5, 0)
                             .Basis("cc-pvdz")
                             .Build();
      ComplexRHF changed_basis(other);
      EXPECT_THROW(changed_basis.WithRestart(restart), ArrayError);
      session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
      method.WithRestart(restart);
      const auto resumed = method.RunWithOptimizer(SCFCIAH{});
      EXPECT_TRUE(resumed.Report().converged);
      EXPECT_NEAR(resumed.Report().energy, result.Report().energy, 1e-10);
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  }
  ASSERT_TRUE(snapshot);
  const auto large = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 2.5, 0, 0)
                         .Atom("H", 2.5, 2.5, 0)
                         .Atom("H", 0, 2.5, 0)
                         .Basis("cc-pvdz")
                         .Build();
  ComplexRHF target(large);
  target.WithOptions(convergence).WithBackend(GtoBackend::kLibcint);
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpherical);
  const auto projected =
      ProjectInitialOrbitals<T>(large, target.Frame(), 1, *snapshot, request);
  double imaginary = 0;
  for (const auto value : projected.Span()) {
    imaginary = std::max(imaginary, std::abs(value.imag()));
  }
  EXPECT_GT(imaginary, .01);
  target.WithInitialGuess(*snapshot);
  snapshot.reset();
  const auto result = target.RunWithOptimizer(SCFCIAH{});
  ASSERT_TRUE(result.Report().converged);
  EXPECT_NEAR(result.Report().energy, -1.72015396747118, 1e-9);
  EXPECT_LE(result.Report().gradient_norm, 1e-9);
  const auto n = target.Frame().dimension;
  T charge{};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      charge += projected.Span()[i * n + j] * result.Overlap().At({j, i});
    }
  }
  EXPECT_NEAR(charge.real(), 4, 1e-10);
  EXPECT_NEAR(charge.imag(), 0, 1e-12);
}

TEST(HF, CheckpointDiscoveryPreservesSpinAndRkbFrames) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  const auto check = [&]<class Method>(Method&& method) {
    using T = typename std::remove_reference_t<Method>::Scalar;
    const auto result = method.WithBackend(GtoBackend::kLibcint).Run();
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, mol.GetAllocator(), ".", "spin-discovery",
                             "scf");
      const auto path = SaveSCFCheckpoint(session, result);
      {
        const auto loaded = LoadSCFOrbitals<T>(path.View(), 8, 32);
        EXPECT_EQ(loaded.Frame(), result.Frame());
        EXPECT_EQ(loaded.Channels(), result.Channels());
        for (std::size_t h = 0; h < loaded.Channels(); ++h) {
          for (std::size_t i = 0; i < result.Coefficients(h).Size(); ++i) {
            EXPECT_EQ(loaded.Coefficients(h).Read(i),
                      result.Coefficients(h).Read(i));
          }
          EXPECT_TRUE(
              std::ranges::equal(loaded.Occupations(h), result.Occupations(h)));
        }
      }
      session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  };
  check(UHF(mol));
  check(GHF(mol));
  check(DHF(mol));
  check(DHF<DiracOptions{.with_ssss = false}>(mol).WithVisscherCorrection());
}
#endif

}  // namespace autoqc

#ifdef AUTOQC_USE_ZQUATEV
namespace autoqc {
TEST(HF, KramersPolicyUsesSharedIterationAndPreservesPairs) {
  using C = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  const AOFrame frame{{}, AoRepresentation::kSpinor, 4};
  const std::array<std::size_t, 4> order{2, 0, 3, 1};
  const std::array<C, 16> paired{
      -1., C(.1, .2),   0.,  C(-.07, .03), C(.1, -.2),    .4, C(.07, -.03), 0.,
      0.,  C(.07, .03), -1., C(.1, -.2),   C(-.07, -.03), 0., C(.1, .2),    .4};
  std::array<C, 16> s{}, h{}, d{}, f{}, c{};
  for (std::size_t i = 0; i < 4; ++i) {
    s[i * 4 + i] = 1.;
    for (std::size_t j = 0; j < 4; ++j) {
      h[order[i] * 4 + order[j]] = paired[i * 4 + j];
    }
  }
  std::array<double, 4> energies{}, occupations{};
  const SCFProblemView<C> problem{frame, {s, {4, 4}}, {h, {4, 4}}, 0};
  const SCFStateView<C> state{frame, 1, d, f, c, energies, occupations};
  const std::array filling{SCFOccupation{2, 0, 1}};
  const auto size = KramersGeneralizedEighWorkspace(4);
  auto scratch = GtoAllocate<C>(budget.GetAllocator(), size.controlled.scalar);
  auto real = GtoAllocate<double>(budget.GetAllocator(), size.controlled.real);
  const LapackWorkspace<C> work{scratch.Span(), real.Span(), {}};
  const SCFKramersOrbitals orbitals(frame, order, work, size.Bytes());
  SCFWorkspace<C> iteration(4, 1, budget.GetAllocator());
  const auto build = [&](SCFStateView<C> current, std::span<C> effective) {
    for (std::size_t i = 0; i < 16; ++i) {
      current.fock[i] = h[i] + .15 * current.density[i];
      effective[i] = current.fock[i];
    }
  };
  const auto allocations = budget.Stats().allocations;
  const auto report =
      iteration.Run(problem, filling, state, build, false, orbitals);
  ASSERT_TRUE(report.converged);
  EXPECT_EQ(report.rank, 4U);
  EXPECT_NEAR(report.energy, -.45 - 2 * std::sqrt(.5458), 1e-12);
  EXPECT_NEAR(report.electrons, 2, 1e-12);
  EXPECT_LT(report.gradient_norm, 1e-12);
  EXPECT_LT(report.orthogonality_error, 1e-12);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_EQ(energies[0], energies[1]);
  EXPECT_EQ(energies[2], energies[3]);
  EXPECT_LT(energies[1], energies[2]);
  EXPECT_EQ(occupations, (std::array<double, 4>{1, 1, 0, 0}));
  for (std::size_t pair = 0; pair < 2; ++pair) {
    for (std::size_t i = 0; i < 2; ++i) {
      EXPECT_NEAR(std::abs(c[order[i] * 4 + 2 * pair + 1] +
                           std::conj(c[order[i + 2] * 4 + 2 * pair])),
                  0., 1e-12);
      EXPECT_NEAR(std::abs(c[order[i + 2] * 4 + 2 * pair + 1] -
                           std::conj(c[order[i] * 4 + 2 * pair])),
                  0., 1e-12);
    }
  }
  const auto kr_density = d;
  const auto ordinary = iteration.Run(problem, filling, state, build);
  EXPECT_TRUE(ordinary.converged);
  EXPECT_NEAR(ordinary.energy, report.energy, 1e-12);
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_NEAR(std::abs(d[i] - kr_density[i]), 0., 1e-12);
  }
  const std::array odd{SCFOccupation{1, 0, 1}};
  EXPECT_THROW(iteration.Run(problem, odd, state, build, false, orbitals),
               ArrayError);
  h[0] += .01;
  EXPECT_THROW(iteration.Run(problem, filling, state, build, false, orbitals),
               ArrayError);
  EXPECT_THROW(SCFKramersOrbitals(frame, order, work, size.Bytes() - 1),
               ArrayError);
  const std::array<std::size_t, 4> duplicate{0, 0, 2, 3};
  EXPECT_THROW(SCFKramersOrbitals(frame, duplicate, work), ArrayError);
  EXPECT_THROW(orbitals.ValidateOptimizer(true), ArrayError);
  EXPECT_THROW(orbitals.ValidateOptimizer(&iteration), ArrayError);
  h[0] -= .01;
  s[order[1] * 4 + order[1]] = 0.;
  s[order[3] * 4 + order[3]] = 0.;
  const auto truncated =
      iteration.Run(problem, filling, state, build, false, orbitals);
  ASSERT_TRUE(truncated.converged);
  EXPECT_EQ(truncated.rank, 2U);
  EXPECT_NEAR(truncated.energy, -1.85, 1e-12);
  SCFResponseWorkspace<C, SCFKramersOrbitalChart> response(
      frame, BasisDigest{}, truncated.rank, 1,
      [&](std::size_t, std::size_t i) { return occupations[i]; }, orbitals,
      budget.GetAllocator());
  response.Rebase(
      frame, BasisDigest{}, truncated.rank,
      [&](std::size_t) { return state.Coefficients(0).AsConst(); },
      [&](std::size_t) { return state.Density(0).AsConst(); },
      [&](std::size_t) { return state.Fock(0).AsConst(); },
      [&](std::size_t, std::size_t i) { return occupations[i]; });
  EXPECT_EQ(response.Coordinates(), 0U);
  std::size_t calls = 0;
  response.ApplyInto(NDArray<const C, 1>(std::span<const C>{}, {0}),
                     NDArray<C, 1>(std::span<C>{}, {0}),
                     [&](const auto&, auto, auto) { ++calls; });
  EXPECT_EQ(calls, 0U);
  EXPECT_EQ(occupations, (std::array<double, 4>{1, 1, 0, 0}));
  EXPECT_TRUE(std::isinf(energies[2]) && std::isinf(energies[3]));
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(c[i * 4 + 2], C{});
    EXPECT_EQ(c[i * 4 + 3], C{});
  }
}
}  // namespace autoqc
#endif

namespace autoqc {
TEST(HF, ComplexX2CMatchesIndependentTwoStateRootsAndPreservesFailures) {
  using C = std::complex<double>;
  const std::array<C, 4> u{.6, C(0, .8), C(0, .8), .6};
  const auto rotated = [&](double a, double b) {
    std::array<C, 4> result{};
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        result[i * 2 + j] = a * u[i * 2] * std::conj(u[j * 2]) +
                            b * u[i * 2 + 1] * std::conj(u[j * 2 + 1]);
      }
    }
    return result;
  };
  auto s = rotated(1., 1.4), t = rotated(.5, .8), v = rotated(-.7, -1.1),
       w = rotated(-.1, -.25);
  std::array<C, 4> h{}, retained{};
  const auto view = [](auto& a) { return NDArray<C, 2>(a, {2, 2}); };
  BudgetAllocator budget(SystemAllocator());
  X2CWorkspace<C> workspace(2, budget.GetAllocator());
  const auto allocations = budget.Stats().allocations;
  for (const double light_speed : {10., 137.03599967994}) {
    const auto root = [&](double si, double ti, double vi, double wi) {
      const double a = vi / si,
                   d = wi / (2 * ti) - 2 * light_speed * light_speed;
      const double b = light_speed * std::sqrt(2 * ti / si), delta = a - d;
      return si * (a + 2 * b * b / (delta + std::hypot(delta, 2 * b)));
    };
    const auto expected =
        rotated(root(1., .5, -.7, -.1), root(1.4, .8, -1.1, -.25));
    const auto report = workspace.Compute(
        view(s).AsConst(), view(t).AsConst(), view(v).AsConst(),
        view(w).AsConst(), view(h), light_speed, 1e-13, view(retained));
    EXPECT_EQ(report.large_rank, 2U);
    EXPECT_EQ(report.small_rank, 2U);
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_NEAR(std::abs(h[i] - expected[i]), 0., 1e-10);
      EXPECT_NEAR(std::abs(retained[i] - s[i]), 0., 1e-12);
    }
  }
  const auto saved = h;
  v[0] += C(0, .001);
  EXPECT_THROW(workspace.Compute(view(s).AsConst(), view(t).AsConst(),
                                 view(v).AsConst(), view(w).AsConst(), view(h)),
               ArrayError);
  EXPECT_EQ(h, saved);
  EXPECT_THROW(
      (X2CWorkspace<C>(2, budget.GetAllocator(), workspace.Bytes() - 1)),
      ArrayError);
  v[0] -= C(0, .001);
  s = rotated(1., 0.);
  const auto rank_loss =
      workspace.Compute(view(s).AsConst(), view(t).AsConst(), view(v).AsConst(),
                        view(w).AsConst(), view(h), 10., 1e-10, view(retained));
  EXPECT_EQ(rank_loss.large_rank, 1U);
  EXPECT_EQ(rank_loss.small_rank, 2U);
  const auto expected_reduced =
      rotated(-.7 + 200. / (199.4 + std::hypot(199.4, 20.)), 0.);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(std::abs(h[i] - expected_reduced[i]), 0., 1e-12);
    EXPECT_NEAR(std::abs(retained[i] - s[i]), 0., 1e-12);
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
}
}  // namespace autoqc

#ifdef AUTOQC_USE_ZQUATEV
namespace autoqc {
TEST(HF, SpinorX2CMolecularKramersAndOrdinarySCFAgreeWithPySCF) {
  using C = std::complex<double>;
  constexpr std::size_t kN = 14, kSquare = kN * kN;
  const auto molecule = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .Atom("H", .8, .6, .1)
                            .Atom("H", -.7, .5, -.2)
                            .Basis("sto-3g", 0)
                            .MaxMemory(64)
                            .Build();
  const auto frame = MakeAOFrame(molecule.View(), AoRepresentation::kSpinor);
  ASSERT_EQ(frame.dimension, kN);
  const auto allocator = molecule.GetAllocator();
  std::array<C, kSquare> s{}, t{}, v{}, w{}, h{}, d{}, f{}, c{}, j{}, k{};
  const auto matrix = [](auto& a) { return NDArray<C, 2>(a, {kN, kN}); };
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  for (auto op : {GtoOperator::kOverlap, GtoOperator::kKinetic,
                  GtoOperator::kNuclear, GtoOperator::kSmallNuclear}) {
    request.op = op;
    const GtoPlan plan(request, molecule.View(), GtoSymmetry::kS1, allocator);
    auto output = op == GtoOperator::kOverlap   ? matrix(s)
                  : op == GtoOperator::kKinetic ? matrix(t)
                  : op == GtoOperator::kNuclear ? matrix(v)
                                                : matrix(w);
    plan.Into(molecule.View(), output.AsDynamic(), allocator, context);
  }
  {
    X2CWorkspace<C> decouple(kN, allocator, molecule.MaxMemoryBytes());
    const auto ranks =
        decouple.Compute(matrix(s).AsConst(), matrix(t).AsConst(),
                         matrix(v).AsConst(), matrix(w).AsConst(), matrix(h));
    EXPECT_EQ(ranks.large_rank, kN);
    EXPECT_EQ(ranks.small_rank, kN);
  }
  // Full complex PySCF 2.14 X2C1e, contracted STO-3G, same c and point nuclei.
  EXPECT_NEAR(
      std::abs(h[6 * kN + 12] - C(1.562939414917322, -1.166970330741302)), 0.,
      1e-8);
  EXPECT_NEAR(
      std::abs(h[6 * kN + 10] - C(-1.3635926782275027, -1.0703484508824614)),
      0., 1e-8);
  std::array<double, kN> energies{}, occupations{};
  const SCFStateView<C> state{frame, 1, d, f, c, energies, occupations};
  const SCFProblemView<C> problem{frame, matrix(s).AsConst(),
                                  matrix(h).AsConst(),
                                  NuclearRepulsion(molecule.View())};
  const std::array filling{SCFOccupation{10, 0, 1}};
  std::array<std::size_t, kN> order{};
  SpinorKramersOrderInto(molecule.View(), order);
  const auto size = KramersGeneralizedEighWorkspace(kN);
  auto scalar = GtoAllocate<C>(allocator, size.controlled.scalar);
  auto real = GtoAllocate<double>(allocator, size.controlled.real);
  // X2C's full complex eigensolve has roundoff-level time-reversal defects.
  const SCFKramersOrbitals orbitals(
      frame, order, {scalar.Span(), real.Span(), {}}, size.Bytes(), 1e-11);
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  SCFWorkspace<C> iteration(kN, 1, allocator, options);
  request.op = GtoOperator::kCoulomb;
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const JKPlan<C> plan(molecule.View(), request, algorithm, GtoSymmetry::kS1,
                         allocator, context);
    JKWorkspace<C> jk(plan, 1, allocator);
    const auto build = [&](SCFStateView<C> current, std::span<C> effective) {
      const std::array densities{DensityView<C>{
          frame, current.Density(0).AsConst(), DensitySymmetry::kHermitian}};
      const std::array outputs{JKOutput<C>{matrix(j), matrix(k)}};
      GetJKInto(jk, densities, outputs);
      for (std::size_t i = 0; i < kSquare; ++i) {
        current.fock[i] = h[i] + j[i] - k[i];
        effective[i] = current.fock[i];
      }
    };
    const auto paired =
        iteration.Run(problem, filling, state, build, false, orbitals);
    ASSERT_TRUE(paired.converged);
    EXPECT_NEAR(paired.energy, -74.99000665757976, 1e-8);
    EXPECT_NEAR(paired.electrons, 10., 1e-10);
    EXPECT_LT(paired.gradient_norm, 1e-7);
    EXPECT_LT(paired.orthogonality_error, 1e-9);
    const auto saved_density = d;
    const auto ordinary = iteration.Run(problem, filling, state, build);
    ASSERT_TRUE(ordinary.converged);
    EXPECT_NEAR(ordinary.energy, paired.energy, 1e-9);
    double density_error = 0;
    for (std::size_t i = 0; i < kSquare; ++i) {
      density_error =
          std::max(density_error, std::abs(d[i] - saved_density[i]));
    }
    EXPECT_LT(density_error, 1e-7);
    msg::println(
        "spinor X2C jk={} E={:.14f} gradient={:.3e} metric={:.3e} "
        "density={:.3e}",
        static_cast<int>(algorithm), paired.energy, paired.gradient_norm,
        paired.orthogonality_error, density_error);
  }
  context.Close();
  runtime.Shutdown();
}
}  // namespace autoqc
#endif

#ifdef AUTOQC_USE_ZQUATEV
namespace autoqc {
TEST(HF, KramersFacadeUsesMolecularX2CAndKeepsResultSnapshots) {
  using C = std::complex<double>;
  const auto molecule = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .Atom("H", .8, .6, .1)
                            .Atom("H", -.7, .5, -.2)
                            .Basis("sto-3g", 0)
                            .MaxMemory(64)
                            .Build();
  X2C1e<X2COneBodyOptions{.uncontract = false}> hamiltonian;
  const auto retained = [&] {
    KRHF method(molecule);
    SCFOptions options;
    options.energy_tolerance = 1e-12;
    options.gradient_tolerance = options.density_tolerance = 1e-9;
    method.WithBackend(GtoBackend::kLibcint).WithOptions(options);
    EXPECT_THROW(method.LatestResult(), ArrayError);
    const auto first =
        method.Run(hamiltonian);  // default atomic density in native spinors
    EXPECT_TRUE(first.Report().converged);
    EXPECT_NEAR(first.Report().energy, -74.99000665757976, 1e-8);
    EXPECT_EQ(first.Frame().representation, AoRepresentation::kSpinor);
    EXPECT_EQ(first.Frame().layout, AOFrameLayout::kNative);
    EXPECT_EQ(first.Channels(), 1U);
    EXPECT_EQ(first.Density().StorageBegin(),
              method.LatestResult().Density().StorageBegin());
    const auto saved = first.Density().At({0, 0});
    const auto prepare = [](const Mole& owned, GtoRequest request,
                            JKAlgorithm algorithm, ExecutionContext& context,
                            std::size_t rhs, auto&& consume) {
      const JKPlan<C> plan(owned.View(), request, algorithm, GtoSymmetry::kS1,
                           owned.GetAllocator(), context);
      JKWorkspace<C> jk(plan, rhs, owned.GetAllocator());
      return consume(plan.Frame(), jk);
    };
    const auto direct = method.WithJK(JKAlgorithm::kDirect)
                            .WithInitialGuess(InitialGuessKind::kCore)
                            .RunWithJK(prepare, hamiltonian);
    EXPECT_TRUE(direct.Report().converged);
    EXPECT_NEAR(direct.Report().energy, first.Report().energy, 1e-9);
    EXPECT_NE(first.Density().StorageBegin(), direct.Density().StorageBegin());
    EXPECT_EQ(first.Density().At({0, 0}), saved);
    auto invalid = hamiltonian;
    invalid.metric_cutoff = 0;
    EXPECT_THROW(method.Run(invalid), ArrayError);
    EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
              direct.Density().StorageBegin());
    EXPECT_NO_THROW(method.WithSOSCF());
    method.WithOptions(options);
    const auto owner = method.Molecule().ResourceOwner();
    const auto available = owner->AvailableBytes();
    EXPECT_THROW(method.WithOrbitals(method.Molecule(), hamiltonian, available,
                                     [](const auto&) { return 0; }),
                 ArrayError);
    EXPECT_EQ(owner->AvailableBytes(), available);
    return first;
  }();
  EXPECT_TRUE(std::isfinite(retained.Density().At({0, 0}).real()));
  EXPECT_NEAR(retained.Report().energy, -74.99000665757976, 1e-8);
  KRHF uncontracted(molecule);
  SCFOptions tight;
  tight.energy_tolerance = 1e-12;
  tight.gradient_tolerance = tight.density_tolerance = 1e-9;
  const auto primitive = uncontracted.WithBackend(GtoBackend::kLibcint)
                             .WithOptions(tight)
                             .Run(X2C1e{});
  ASSERT_TRUE(primitive.Report().converged);
  EXPECT_NEAR(primitive.Report().energy, -74.98648873501557, 1e-8);
  EXPECT_NE(primitive.Identity(), retained.Identity());
  msg::println("KRHF facade contracted={:.14f} uncontracted={:.14f}",
               retained.Report().energy, primitive.Report().energy);
  const auto odd = Mole::Create().Atom("H", 0, 0, 0).Basis("sto-3g", 0).Build();
  EXPECT_THROW(KRHF(odd).WithBackend(GtoBackend::kLibcint).Run(hamiltonian),
               ArrayError);
}
}  // namespace autoqc
#endif

#ifdef AUTOQC_USE_ZQUATEV
namespace autoqc {
TEST(HF, KramersHamiltonianChoosesTwoOrFourComponents) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g", 0)
                       .MaxMemory(32)
                       .Build();
  KRHF method(mol);
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  method.WithBackend(GtoBackend::kLibcint)
      .WithOptions(options)
      .WithInitialGuess(InitialGuessKind::kCore);
  EXPECT_THROW(method.Frame(), ArrayError);
  EXPECT_EQ(method.Frame(X2C1e{}).dimension, 4U);
  const auto two = method.Run(X2C1e{});
  ASSERT_TRUE(two.Report().converged);
  const auto saved = two.Density().At({0, 0});
  const std::array<double, 3> expected{-1.1167726118665964, -1.1167572458883499,
                                       -1.1167572458883459};
  const std::array reference_spectrum{
      std::array<double, 8>{-37559.848790656019, -37559.848790656004,
                            -37558.689502781242, -37558.689502781228,
                            -0.5785611306549433, -0.57856113065202763,
                            0.67108714269691327, 0.67108714269771674},
      std::array<double, 8>{-37559.357345112381, -37559.357345112367,
                            -37558.329195191291, -37558.329195191174,
                            -0.57854576458722862, -0.57854576458495888,
                            0.67111376423585523, 0.67111376423724678},
      std::array<double, 8>{-37559.521165092228, -37559.521165092207,
                            -37558.449302843088, -37558.449302843081,
                            -0.57854576458945073, -0.57854576458665663,
                            0.67110968908391744, 0.67110968908583979}};
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr auto i = static_cast<std::size_t>(interaction);
    SCOPED_TRACE(i);
    const DiracHamiltonian<DiracOptions{.interaction = interaction}>
        hamiltonian;
    EXPECT_EQ(method.Frame(hamiltonian).dimension, 8U);
    const auto result = method.Run(hamiltonian);
    ASSERT_TRUE(result.Report().converged);
    EXPECT_EQ(result.Frame().layout, AOFrameLayout::kRkb);
    EXPECT_EQ(result.Frame().dimension, 8U);
    EXPECT_NEAR(result.Report().energy, expected[i], 1e-8);
    EXPECT_NEAR(result.Report().electrons, 2., 1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_LT(result.Report().orthogonality_error, 1e-9);
    for (std::size_t j = 0; j < 8; ++j) {
      EXPECT_NEAR(result.Energies()[j], reference_spectrum[i][j], 1e-8);
      EXPECT_EQ(result.Occupations()[j], j == 4 || j == 5 ? 1. : 0.);
    }
    for (std::size_t j = 0; j < 4; ++j) {
      EXPECT_EQ(result.Energies()[2 * j], result.Energies()[2 * j + 1]);
    }
    const auto ordinary = DHF<decltype(hamiltonian)::kOptions>(mol)
                              .WithBackend(GtoBackend::kLibcint)
                              .WithOptions(options)
                              .WithCoulombStaging(0)
                              .WithInitialGuess(InitialGuessKind::kCore)
                              .Run();
    ASSERT_TRUE(ordinary.Report().converged);
    EXPECT_NEAR(result.Report().energy, ordinary.Report().energy, 1e-9);
    EXPECT_EQ(two.Frame().dimension, 4U);
    EXPECT_EQ(two.Density().At({0, 0}), saved);
    EXPECT_EQ(method.Frame().dimension, 8U);
    msg::println("KRHF Hamiltonian interaction={} components=4 E={:.14f}", i,
                 result.Report().energy);
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
  const auto again = method.Run(X2C1e{});
  EXPECT_TRUE(again.Report().converged);
  EXPECT_EQ(method.Frame().dimension, 4U);
  EXPECT_NEAR(again.Report().energy, two.Report().energy, 1e-10);
}

TEST(HF, NativeSpinorProjectionPreservesDensityAndChecksDomains) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", .2, .3, 1.3)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(16)
                       .Build();
  const X2C1e hamiltonian;
  const auto source =
      KRHF(mol).WithBackend(GtoBackend::kLibcint).Run(hamiltonian);
  ASSERT_TRUE(source.Report().converged);
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor);
  const auto density =
      ProjectInitialOrbitals<C>(mol, source.Frame(), 1, source, request);
  for (std::size_t i = 0; i < density.Size(); ++i) {
    EXPECT_NEAR(std::abs(density.Span()[i] - source.Density().Read(i)), 0,
                1e-10);
  }
  EXPECT_THROW(
      ProjectInitialOrbitals<C>(mol, source.Frame(), 2, source, request),
      ArrayError);
  const auto replay = X2CHF(mol)
                          .WithBackend(GtoBackend::kLibcint)
                          .WithInitialGuess(source)
                          .Run(hamiltonian);
  EXPECT_TRUE(replay.Report().converged);
  EXPECT_NEAR(replay.Report().energy, source.Report().energy, 1e-9);
}

TEST(HF, KramersProjectedGuessUsesExplicitModelBeforeFirstRun) {
  const auto spec = Mole::Create()
                        .Atom("H", 0, 0, 0)
                        .Atom("H", .2, .3, 1.3)
                        .Bohr()
                        .MaxMemory(16);
  const auto small = spec.Basis("sto-3g").Build();
  const auto large = spec.Basis("cc-pvdz").Build();
  const X2C1e two;
  const DiracHamiltonian four;
  const DiracHamiltonian<DiracOptions{.light_speed = 90,
                                      .interaction = DiracInteraction::kBreit}>
      source_model;
  SCFOptions options;
  options.max_cycles = 128;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  KRHF target(large);
  target.WithBackend(GtoBackend::kLibcint)
      .WithJK(JKAlgorithm::kDirect)
      .WithOptions(options);
  double small_energy = 0;
  {
    const auto source = KRHF(small)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithOptions(options)
                            .Run(two);
    ASSERT_TRUE(source.Report().converged);
    small_energy = source.Report().energy;
    target.WithInitialGuess(source, two);
    EXPECT_THROW(target.WithInitialGuess(source, four), ArrayError);
  }
  EXPECT_THROW(target.Frame(), ArrayError);
  const auto projected = target.Run(two);
  ASSERT_TRUE(projected.Report().converged);
  const auto reference = KRHF(large)
                             .WithBackend(GtoBackend::kLibcint)
                             .WithJK(JKAlgorithm::kDirect)
                             .WithOptions(options)
                             .Run(two);
  ASSERT_TRUE(reference.Report().converged);
  EXPECT_NEAR(projected.Report().energy, reference.Report().energy, 1e-9);
  KRHF fresh(small);
  fresh.WithBackend(GtoBackend::kLibcint).WithOptions(options);
  {
    const auto source = KRHF(small)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithOptions(options)
                            .Run(source_model);
    ASSERT_TRUE(source.Report().converged);
    EXPECT_THROW(fresh.WithInitialGuess(source), ArrayError);
    fresh.WithInitialGuess(source, four);
    EXPECT_THROW(fresh.WithInitialGuess(source, two), ArrayError);
  }
  EXPECT_THROW(fresh.Frame(), ArrayError);
  const auto rkb = fresh.Run(four);
  ASSERT_TRUE(rkb.Report().converged);
  const auto four_reference = KRHF(small)
                                  .WithBackend(GtoBackend::kLibcint)
                                  .WithOptions(options)
                                  .Run(four);
  EXPECT_TRUE(four_reference.Report().converged);
  EXPECT_NEAR(rkb.Report().energy, four_reference.Report().energy, 1e-9);
  for (std::size_t j = 0; j < rkb.Frame().dimension / 2; ++j) {
    EXPECT_EQ(rkb.Occupations()[j], 0);
  }
  fresh.WithInitialGuess(projected, two);
  const auto back = fresh.Run(two);
  EXPECT_TRUE(back.Report().converged);
  EXPECT_NEAR(back.Report().energy, small_energy, 1e-9);
  EXPECT_EQ(rkb.Frame().layout, AOFrameLayout::kRkb);
  EXPECT_EQ(fresh.Frame(), fresh.Frame(two));
}

#ifdef AUTOQC_USE_HDF5
TEST(HF, KramersCheckpointUsesRequestedFrameBeforeAnyRunOrAfterAnotherModel) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(8)
                       .Build();
  const X2C1e two;
  const DiracHamiltonian<DiracOptions{.light_speed = 90,
                                      .interaction = DiracInteraction::kBreit}>
      four;
  const auto check = [&](const auto& hamiltonian, const auto& other) {
    KRHF source(mol);
    const auto result =
        source.WithBackend(GtoBackend::kLibcint).Run(hamiltonian);
    ASSERT_TRUE(result.Report().converged);
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, mol.GetAllocator(), ".", "kr-frame",
                             "scf");
      const auto path = SaveSCFCheckpoint(session, result);
      KRHF fresh(mol);
      fresh.WithBackend(GtoBackend::kLibcint);
      EXPECT_THROW(fresh.Frame(), ArrayError);
      {
        const auto restart =
            LoadSCFCheckpoint(fresh, path.View(), 32, hamiltonian);
        EXPECT_EQ(restart.Frame(), result.Frame());
        fresh.WithRestart(restart, hamiltonian);
        const auto orbitals =
            LoadSCFOrbitals(fresh, path.View(), 32, hamiltonian);
        EXPECT_EQ(orbitals.Frame(), result.Frame());
        EXPECT_TRUE(std::ranges::equal(orbitals.Coefficients().Storage(),
                                       result.Coefficients().Storage()));
        EXPECT_TRUE(
            std::ranges::equal(orbitals.Occupations(), result.Occupations()));
      }
      EXPECT_THROW(fresh.Frame(), ArrayError);
      const auto resumed = fresh.Run(hamiltonian);
      EXPECT_TRUE(resumed.Report().converged);
      EXPECT_NEAR(resumed.Report().energy, result.Report().energy, 1e-10);
      KRHF switched(mol);
      const auto previous =
          switched.WithBackend(GtoBackend::kLibcint).Run(other);
      ASSERT_TRUE(previous.Report().converged);
      EXPECT_NE(previous.Frame(), result.Frame());
      EXPECT_THROW(LoadSCFCheckpoint(switched, path.View(), 32, other),
                   ArrayError);
      EXPECT_EQ(switched.LatestResult().Density().StorageBegin(),
                previous.Density().StorageBegin());
      {
        const auto restart =
            LoadSCFCheckpoint(switched, path.View(), 32, hamiltonian);
        EXPECT_EQ(restart.Frame(), result.Frame());
        switched.WithRestart(restart, hamiltonian);
      }
      session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
      const auto changed = switched.Run(hamiltonian);
      EXPECT_TRUE(changed.Report().converged);
      EXPECT_EQ(changed.Frame(), result.Frame());
      EXPECT_NEAR(changed.Report().energy, result.Report().energy, 1e-10);
      EXPECT_EQ(previous.Frame(), switched.Frame(other));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  };
  check(two, four);
  check(four, two);
}
#endif
}  // namespace autoqc
#endif

namespace autoqc {
TEST(HF, X2CPictureChangePreservesMetricAndElectronicGaugeWithoutAllocation) {
  const auto check = []<LapackScalar T>() {
    const std::array<double, 2> s{2., 3.}, small{4., 5.}, angle{.2, .4};
    std::array<T, 4> rotation{.6, .8, -.8, .6};
    if constexpr (std::is_same_v<T, std::complex<double>>) {
      rotation = {.6, T(0, .8), T(0, .8), .6};
    }
    std::array<T, 16> metric{}, op{};
    std::array<T, 8> coefficients{}, isometry{}, lifted{};
    std::array<T, 4> expected{}, result{};
    const NDArray<T, 2> m(metric, {4, 4}), o(op, {4, 4}),
        c(coefficients, {4, 2}), out(result, {2, 2});
    for (std::size_t i = 0; i < 4; ++i) {
      const auto a = i % 2;
      m.At({i, i}) = i < 2 ? s[a] : small[a];
      const auto amplitude = i < 2 ? std::cos(angle[a]) / std::sqrt(s[a])
                                   : std::sin(angle[a]) / std::sqrt(small[a]);
      for (std::size_t j = 0; j < 2; ++j) {
        c.At({i, j}) = amplitude * rotation[2 * a + j];
      }
      isometry[2 * i + a] = amplitude * std::sqrt(s[a]);
      for (std::size_t j = 0; j < 4; ++j) {
        if constexpr (std::is_same_v<T, std::complex<double>>) {
          o.At({i, j}) =
              T(.1 * static_cast<double>(i + j + 1),
                .07 * (static_cast<double>(i) - static_cast<double>(j)));
        } else {
          o.At({i, j}) = .1 * static_cast<double>(i + j + 1);
        }
      }
    }
    // Independent direct sum with an analytically known FW isometry.
    for (std::size_t a = 0; a < 2; ++a) {
      for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t i = 0; i < 4; ++i) {
          for (std::size_t j = 0; j < 4; ++j) {
            expected[2 * a + b] += ArrayConjugate(isometry[2 * i + a]) *
                                   o.At({i, j}) * isometry[2 * j + b];
          }
        }
      }
    }
    BudgetAllocator budget(SystemAllocator());
    X2CWorkspace<T> workspace(2, budget.GetAllocator());
    const auto allocated = budget.Stats().allocations;
    for (int repeat = 0; repeat < 2; ++repeat) {
      workspace.PictureChange(c.AsConst(), m.AsConst(), o.AsConst(), out, 1e-13,
                              NDArray<T, 2>(lifted, {4, 2}));
      for (std::size_t i = 0; i < lifted.size(); ++i) {
        EXPECT_NEAR(std::abs(lifted[i] - isometry[i]), 0., 2e-14);
      }
      for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(std::abs(result[i] - expected[i]), 0., 2e-14);
      }
    }
    workspace.PictureChange(c.AsConst(), m.AsConst(), m.AsConst(), out);
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_NEAR(std::abs(out.At({i, j}) - T(i == j ? s[i] : 0.)), 0.,
                    2e-14);
      }
    }
    const auto reverse = [](auto view) {
      return view.SliceAxis(0, NDArraySlice::Range({}, {}, -1));
    };
    // Reversing electronic columns is a gauge change, not an AO reorder.
    const auto reversed_columns =
        c.AsConst().SliceAxis(1, NDArraySlice::Range({}, {}, -1));
    workspace.PictureChange(reversed_columns.Conjugate(),
                            m.AsConst().Conjugate(), o.AsConst().Conjugate(),
                            reverse(out));
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_NEAR(std::abs(reverse(out).At({i, j}) -
                             ArrayConjugate(expected[2 * i + j])),
                    0., 2e-14);
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocated);
    const auto saved = result;
    EXPECT_THROW(workspace.PictureChange(c.AsConst(), m.AsConst(), o.AsConst(),
                                         out, 1e-13, c),
                 ArrayError);
    EXPECT_EQ(result, saved);
    const auto saved_lift = lifted;
    op[1] += 1;
    EXPECT_THROW(
        workspace.PictureChange(c.AsConst(), m.AsConst(), o.AsConst(), out,
                                1e-13, NDArray<T, 2>(lifted, {4, 2})),
        ArrayError);
    EXPECT_EQ(lifted, saved_lift);
    EXPECT_THROW(
        workspace.PictureChange(c.AsConst(), m.AsConst(), o.AsConst(), out),
        ArrayError);
    EXPECT_EQ(result, saved);
    op[1] -= 1;
    coefficients[0] *= 2;
    EXPECT_THROW(
        workspace.PictureChange(c.AsConst(), m.AsConst(), o.AsConst(), out),
        ArrayError);
    EXPECT_EQ(result, saved);
    EXPECT_THROW(
        workspace.PictureChange(c.AsConst(), m.AsConst(), o.AsConst(), out, 0),
        ArrayError);
    EXPECT_EQ(result, saved);
    EXPECT_THROW(workspace.PictureChange(c.AsConst(), m.AsConst(), o.AsConst(),
                                         NDArray<T, 2>(coefficients, {2, 2})),
                 ArrayError);
    EXPECT_THROW(
        (X2CWorkspace<T>(2, budget.GetAllocator(), workspace.Bytes() - 1)),
        ArrayError);
  };
  check.template operator()<double>();
  check.template operator()<std::complex<double>>();
}

TEST(HF, X2CPictureChangeRejectsSingularLargeBranchBeforePublication) {
  using C = std::complex<double>;
  std::array<C, 16> metric{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  std::array<C, 8> coefficients{1, 0, 0, 0, 0, 1, 0, 0};
  std::array<C, 4> result{17, 17, 17, 17};
  const NDArray<const C, 2> m(metric, {4, 4}), c(coefficients, {4, 2});
  const NDArray<C, 2> out(result, {2, 2});
  X2CWorkspace<C> workspace(2, SystemAllocator());
  const auto saved = result;
  EXPECT_THROW(workspace.PictureChange(c, m, m, out), ArrayError);
  EXPECT_EQ(result, saved);
  coefficients[2] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(workspace.PictureChange(c, m, m, out), ArrayError);
  EXPECT_EQ(result, saved);
  X2CWorkspace<C> empty(0, SystemAllocator());
  const NDArray<C, 2> zero(std::span<C>{}, {0, 0});
  EXPECT_NO_THROW(empty.PictureChange(zero.AsConst(), zero.AsConst(),
                                      zero.AsConst(), zero));
}
}  // namespace autoqc

namespace autoqc {
TEST(HF, AtomicDiracSphericalFractionsMatchIndependentReference) {
  using C = std::complex<double>;
  struct Reference {
    double energy;
    std::array<double, 6> density;
  };
  // Unchanged local X2CAMF C oracle: s(8),s(1),p(.8),d(.6), point nucleus.
  const std::array<Reference, 6> references{{
      {-56.756573001568356,
       {1.3298186213107506, -.6626812210587697, .66663118019636725,
        .66663116994781957, 1.3296599744688136, 1.3295013725665683}},
      {-56.754302589683228,
       {1.3298185603940997, -.66268119743578424, .66663117325575949,
        .66663116852156667, 1.3297367329169967, 1.3296549395221662}},
      {-56.754507002024432,
       {1.3298185650376517, -.6626812016402801, .66663117459388077,
        .6666311685720514, 1.3297312604881606, 1.3296439929423842}},
      {-90.136847666816806,
       {1.3298185473553197, -.66268120846591616, .99994677488462791,
        .99994675408909295, 1.3297521582833072, 1.3296858181791897}},
      {-90.134208948199628,
       {1.3298184847656833, -.66268118444538926, .99994676380808634,
        .99994675118666787, 1.3298306980829477, 1.3298429608850753}},
      {-90.134458315401844,
       {1.3298184897015852, -.66268118864092151, .9999467658147746,
        .99994675126242005, 1.3298248460560129, 1.3298312545974653}},
  }};
  const std::array<std::array<std::size_t, 2>, 6> locations{
      {{0, 0}, {0, 2}, {4, 4}, {6, 6}, {0, 20}, {20, 20}}};
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  for (std::size_t element = 0; element < 2; ++element) {
    auto basis = BasisData::ParseNwchem(
        element == 0
            ? "BASIS SPHERICAL\nO S\n8 1\nO S\n1 1\nO P\n.8 1\nO D\n.6 1\nEND"
            : "BASIS SPHERICAL\nNe S\n8 1\nNe S\n1 1\nNe P\n.8 1\nNe D\n.6 "
              "1\nEND",
        "atomic Dirac oracle", SystemAllocator());
    ASSERT_TRUE(basis);
    const auto molecule = Mole::Create()
                              .Atom(element == 0 ? "O" : "Ne", 0, 0, 0)
                              .Bohr()
                              .Basis(basis.Value().View())
                              .MaxMemory(64)
                              .Build();
    const double p = element == 0 ? 4. : 6.;
    const std::array populations{4., p / 3., 2 * p / 3.};
    const auto check = [&]<DiracInteraction interaction>() {
      constexpr auto magnetic = static_cast<std::size_t>(interaction);
      constexpr DiracOptions dirac{.interaction = interaction};
      const RkbHamiltonian<dirac> model;
      for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
        SCOPED_TRACE(element * 10 + magnetic);
        SCOPED_TRACE(static_cast<int>(algorithm));
        const auto result =
            algorithm == JKAlgorithm::kInCore
                ? MakeAtomicDiracReference(molecule, request, model, options,
                                           algorithm)
                : MakeAtomicDiracReference(molecule, populations, request,
                                           model, options, algorithm);
        const auto& reference = references[element * 3 + magnetic];
        EXPECT_TRUE(result.Report().converged);
        EXPECT_EQ(result.Report().rank, 40U);
        EXPECT_NEAR(result.Report().energy, reference.energy, 1e-9);
        EXPECT_NEAR(result.Report().electrons, element == 0 ? 8. : 10., 1e-8);
        EXPECT_LT(result.Report().gradient_norm, 1e-7);
        EXPECT_LT(result.Report().orthogonality_error, 1e-9);
        for (std::size_t i = 0; i < locations.size(); ++i) {
          EXPECT_NEAR(
              std::abs(result.Density().At({locations[i][0], locations[i][1]}) -
                       C(reference.density[i])),
              0., 1e-9);
        }
        for (std::size_t i = 0; i < 40; ++i) {
          EXPECT_EQ(result.Occupations()[i],
                    i < 20 || i >= 30 ? 0. : (i < 24 ? 1. : p / 6.));
          EXPECT_EQ(
              result.Energies()[i] < -dirac.light_speed * dirac.light_speed,
              i < 20);
        }
      }
    };
    check.template operator()<DiracInteraction::kCoulomb>();
    check.template operator()<DiracInteraction::kGaunt>();
    check.template operator()<DiracInteraction::kBreit>();
  }
}

TEST(HF, AtomicDiracPreparedPolicyHasExplicitMemoryAndFailureContracts) {
  using C = std::complex<double>;
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nO S\n8 1\nO S\n1 1\nO P\n.8 1\nO D\n.6 1\nEND",
      "atomic Dirac policy", SystemAllocator());
  ASSERT_TRUE(basis);
  const auto molecule = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .Bohr()
                            .Basis(basis.Value().View())
                            .MaxMemory(64)
                            .Build();
  const std::array populations{4., 4. / 3., 8. / 3.};
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  constexpr DiracOptions dirac;
  const RkbHamiltonian<dirac> model;
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  const auto reference =
      MakeAtomicDiracReference(molecule, populations, request, model, options);
  const auto n = reference.Frame().dimension, square = n * n;
  BudgetAllocator tracked(molecule.GetAllocator());
  AtomicRkbOrbitals orbitals(reference.Molecule().View(), reference.Overlap(),
                             populations, model, tracked.GetAllocator(),
                             options.overlap_cutoff);
  auto data = GtoAllocate<C>(tracked.GetAllocator(), 5 * square);
  auto real = GtoAllocate<double>(tracked.GetAllocator(), 2 * n);
  const SCFStateView<C> state{reference.Frame(),
                              1,
                              data.Span().subspan(0, square),
                              data.Span().subspan(square, square),
                              data.Span().subspan(2 * square, square),
                              real.Span().first(n),
                              real.Span().subspan(n)};
  const SCFProblemView<C> problem{reference.Frame(), reference.Overlap(),
                                  reference.Hcore(), 0};
  Runtime runtime;
  ExecutionContext context(runtime);
  const RkbJKPlan plan(molecule.View(), request, JKAlgorithm::kInCore, dirac,
                       tracked.GetAllocator(), context,
                       molecule.MaxMemoryBytes());
  RkbJKWorkspace jk(plan, 1, tracked.GetAllocator());
  SCFWorkspace<C> iteration(n, 1, tracked.GetAllocator(), options);
  const auto build = [&](SCFStateView<C> current, std::span<C> effective) {
    const std::array densities{DensityView<C>{reference.Frame(),
                                              current.Density(0).AsConst(),
                                              DensitySymmetry::kHermitian}};
    const std::array outputs{JKOutput<C>{
        NDArray<C, 2>(data.Span().subspan(3 * square, square), {n, n}),
        NDArray<C, 2>(data.Span().subspan(4 * square, square), {n, n})}};
    GetJKInto(jk, densities, outputs);
    CopyInto(reference.Hcore(), current.Fock(0));
    CopyInto(outputs[0].j, current.Fock(0), C{1}, C{1});
    CopyInto(outputs[0].k, current.Fock(0), C{-1}, C{1});
    std::ranges::copy(current.fock, effective.begin());
  };
  const std::array filling{SCFOccupation{8, 0, 1.}};
  const auto allocations = tracked.Stats().allocations;
  for (int repeat = 0; repeat < 2; ++repeat) {
    const auto report =
        iteration.Run(problem, filling, state, build, false, orbitals);
    EXPECT_TRUE(report.converged);
    EXPECT_NEAR(report.energy, reference.Report().energy, 1e-10);
    for (std::size_t i = 0; i < square; ++i) {
      EXPECT_NEAR(std::abs(state.density[i] - reference.Density().Read(i)), 0.,
                  1e-9);
    }
  }
  EXPECT_EQ(tracked.Stats().allocations, allocations);
  std::ranges::fill(state.coefficients, C{17});
  std::ranges::fill(state.energies, 17.);
  std::ranges::fill(state.occupations, 17.);
  auto wrong = state;
  wrong.frame.identity[0] ^= 1;
  EXPECT_THROW(orbitals.Diagonalize(reference.Fock(), wrong, 0, n), ArrayError);
  EXPECT_THROW(orbitals.Diagonalize(reference.Fock(), state, 0, n - 1),
               ArrayError);
  EXPECT_THROW(
      orbitals.Diagonalize(state.Coefficients(0).AsConst(), state, 0, n),
      ArrayError);
  auto changed_metric = problem;
  changed_metric.overlap = state.Density(0).AsConst();
  EXPECT_THROW(orbitals.Orthogonalize(changed_metric, state.Coefficients(0),
                                      options.overlap_cutoff),
               ArrayError);
  EXPECT_TRUE(
      std::ranges::all_of(state.coefficients, [](C x) { return x == C{17}; }));
  EXPECT_TRUE(std::ranges::all_of(state.occupations,
                                  [](double x) { return x == 17.; }));
  EXPECT_TRUE(
      std::ranges::all_of(state.energies, [](double x) { return x == 17.; }));
  const auto before = tracked.Stats().allocations;
  auto stale = molecule.View();
  stale.state_hash[0] ^= 1;
  EXPECT_THROW(
      (AtomicRkbOrbitals(stale, reference.Overlap(), populations, model,
                         tracked.GetAllocator(), options.overlap_cutoff)),
      ArrayError);
  const auto reject = [&](auto population, std::size_t limit) {
    EXPECT_THROW(
        (AtomicRkbOrbitals(reference.Molecule().View(), reference.Overlap(),
                           population, model, tracked.GetAllocator(),
                           options.overlap_cutoff, limit)),
        ArrayError);
  };
  reject(populations, orbitals.Bytes() - 1);
  reject(std::array{4., 0., 0.}, kMaxAllocation);
  reject(std::array{4., 3., 1.}, kMaxAllocation);
  reject(std::array{4., -1., 5.}, kMaxAllocation);
  reject(std::array{4., std::numeric_limits<double>::quiet_NaN(), 0.},
         kMaxAllocation);
  EXPECT_EQ(tracked.Stats().allocations, before);
  EXPECT_THROW(AtomicRkbOrbitals::ValidateOptimizer(true), ArrayError);
  auto bad_options = options;
  bad_options.soscf.emplace();
  EXPECT_THROW(AtomicRkbOrbitals::ValidateOptions(bad_options), ArrayError);
  const auto available = molecule.ResourceOwner()->AvailableBytes();
  auto short_run = options;
  short_run.max_cycles = 1;
  EXPECT_THROW(MakeAtomicDiracReference(molecule, populations, request, model,
                                        short_run),
               ArrayError);
  EXPECT_EQ(molecule.ResourceOwner()->AvailableBytes(), available);
  const auto limited = Mole::Create()
                           .Atom("O", 0, 0, 0)
                           .Bohr()
                           .Basis(basis.Value().View())
                           .MaxMemory(1)
                           .Build();
  const auto remaining = limited.ResourceOwner()->AvailableBytes();
  EXPECT_THROW(
      MakeAtomicDiracReference(limited, populations, request, model, options),
      ArrayError);
  EXPECT_EQ(limited.ResourceOwner()->AvailableBytes(), remaining);
  context.Close();
  runtime.Shutdown();
}

TEST(HF, AtomicDiracOneElectronOmitsSelfFieldAndOwnsItsResult) {
  const auto result = [] {
    auto basis = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n.8 1\nEND",
                                        "one electron", SystemAllocator());
    const auto atom = Mole::Create()
                          .Atom("H", 0, 0, 0)
                          .Bohr()
                          .Basis(basis.Value().View())
                          .MaxMemory(8)
                          .Build();
    const std::array population{1.};
    GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor};
    return MakeAtomicDiracReference(atom, population, request);
  }();
  const double c = 137.03599967994, exponent = .8, t = 1.5 * exponent;
  const double v = -2 * std::sqrt(2 * exponent / std::acos(-1.));
  const double w = 2 * exponent * v;
  const double b = c * std::sqrt(2 * t), delta = v - w / (2 * t) + 2 * c * c;
  const double expected = v + 2 * b * b / (delta + std::hypot(delta, 2 * b));
  EXPECT_TRUE(result.Report().converged);
  EXPECT_NEAR(result.Report().energy, expected, 1e-10);
  EXPECT_NEAR(result.Report().electrons, 1., 1e-10);
  EXPECT_NEAR(result.Report().orthogonality_error, 0., 1e-10);
  const std::array expected_occupations{0., 0., .5, .5};
  EXPECT_TRUE(std::ranges::equal(result.Occupations(), expected_occupations));
  for (std::size_t i = 0; i < result.Fock().Size(); ++i) {
    EXPECT_EQ(result.Fock().Read(i), result.Hcore().Read(i));
  }
}

TEST(HF, AtomicDiracStaticModelsPreserveDefaultAndSeparatePhysicalIdentity) {
  const auto atom = Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").Build();
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const auto reference = MakeAtomicDiracReference(atom, request);
  const auto explicit_default =
      MakeAtomicDiracReference(atom, request, RkbHamiltonian<>{});
  EXPECT_EQ(reference.Identity(), explicit_default.Identity());
  EXPECT_EQ(reference.Report().energy, explicit_default.Report().energy);
  const auto check = [&]<DiracOptions physical>() {
    const auto result =
        MakeAtomicDiracReference(atom, request, RkbHamiltonian<physical>{});
    EXPECT_TRUE(result.Report().converged);
    EXPECT_EQ(result.Frame().small_component_scale, .5 / physical.light_speed);
    EXPECT_NE(result.Identity(), reference.Identity());
    EXPECT_NEAR(result.Report().electrons, 2, 1e-10);
    EXPECT_LT(result.Report().orthogonality_error, 1e-10);
  };
  check.template operator()<DiracOptions{.light_speed = 40.}>();
  check.template operator()<DiracOptions{.with_ssss = false}>();
}
}  // namespace autoqc

namespace autoqc {
TEST(HF, AtomicDiracRejectsRadialRankLossWithoutLeakingResultResources) {
  auto basis =
      BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n1 1 1\nEND",
                             "duplicate radial space", SystemAllocator());
  ASSERT_TRUE(basis);
  const auto atom = Mole::Create()
                        .Atom("He", 0, 0, 0)
                        .Bohr()
                        .Basis(basis.Value().View())
                        .MaxMemory(8)
                        .Build();
  const std::array population{2.};
  const GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                           AoRepresentation::kSpinor};
  const auto available = atom.ResourceOwner()->AvailableBytes();
  EXPECT_THROW(MakeAtomicDiracReference(atom, population, request), ArrayError);
  EXPECT_EQ(atom.ResourceOwner()->AvailableBytes(), available);
}
}  // namespace autoqc

namespace autoqc {
TEST(HF, AtomicDiracNeutralConfigurationIsConstexprAndDistinctFromNRSRHF) {
  constexpr auto oxygen = AtomicDiracPopulations(8);
  static_assert(oxygen[0] == 4. && oxygen[1] == 4. / 3. &&
                oxygen[2] == 8. / 3.);
  for (std::uint32_t z = 1; z <= 118; ++z) {
    double electrons = 0;
    for (auto p : AtomicDiracPopulations(z)) {
      EXPECT_GE(p, 0.);
      electrons += p;
    }
    EXPECT_NEAR(electrons, double(z), 1e-12);
  }
  struct Configuration {
    std::uint32_t z;
    std::array<int, 4> spdf;
  };
  const std::array references{
      Configuration{21, {8, 12, 1, 0}},    Configuration{24, {7, 12, 5, 0}},
      Configuration{26, {8, 12, 6, 0}},    Configuration{46, {8, 18, 20, 0}},
      Configuration{58, {12, 24, 21, 1}},  Configuration{64, {12, 24, 21, 7}},
      Configuration{92, {14, 30, 31, 17}}, Configuration{103, {14, 31, 30, 28}},
      Configuration{110, {13, 30, 39, 28}}};
  for (auto [z, spdf] : references) {
    const auto populations = AtomicDiracPopulations(z);
    EXPECT_DOUBLE_EQ(populations[0], spdf[0]);
    for (std::size_t l = 1; l < 4; ++l) {
      EXPECT_NEAR(populations[2 * l - 1] + populations[2 * l], spdf[l], 1e-13);
      EXPECT_NEAR(populations[2 * l - 1] / double(2 * l),
                  populations[2 * l] / double(2 * l + 2), 1e-14);
    }
  }
  EXPECT_NE(AtomicDiracPopulations(26)[0], kAtomicReferences[26].electrons[0]);
  EXPECT_THROW(AtomicDiracPopulations(0), ArrayError);
  EXPECT_THROW(AtomicDiracPopulations(119), ArrayError);
  const auto ion =
      Mole::Create().Atom("Ne", 0, 0, 0).Charge(1).Basis("sto-3g", 0).Build();
  const auto available = ion.ResourceOwner()->AvailableBytes();
  const GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                           AoRepresentation::kSpinor};
  EXPECT_THROW(MakeAtomicDiracReference(ion, request), ArrayError);
  EXPECT_EQ(ion.ResourceOwner()->AvailableBytes(), available);
}

TEST(HF, ScopedAtomicDiracReferenceUsesOnlyExplicitResources) {
  using C = std::complex<double>;
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nO S\n8 1\nO S\n1 1\nO P\n.8 1\nO D\n.6 1\nEND",
      "scoped atomic reference", SystemAllocator());
  ASSERT_TRUE(basis);
  const auto molecule = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .Atom("O", 2, 0, 0)
                            .Bohr()
                            .Basis(basis.Value().View())
                            .MaxMemory(64)
                            .Build();
  BudgetAllocator tracked(SystemAllocator(), 64'000'000);
  const auto atom =
      BuildAtomicProblem(molecule.View(), 1, tracked.GetAllocator());
  EXPECT_FALSE(atom.ResourceOwner());
  EXPECT_EQ(atom.NumAtoms(), 1U);
  EXPECT_EQ(atom.View().electrons, 8);
  const auto populations = AtomicDiracPopulations(8);
  Runtime runtime;
  ExecutionContext context(runtime);
  const auto resources = AcquireDefaultResources();
  const auto default_allocations = resources->Stats().allocations;
  const auto live = tracked.Stats().live_bytes;
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  std::size_t calls = 0;
  const auto consume = [&](const SCFProblemView<C>& problem,
                           SCFStateView<C> state, Allocator allocator,
                           std::size_t available) {
    ++calls;
    EXPECT_EQ(problem.frame.dimension, 40U);
    EXPECT_GT(available, 0U);
    EXPECT_NEAR(SCFEnergy(problem, state), -56.756573001568356, 1e-9);
    EXPECT_NEAR(state.Density(0).At({4, 4}).real(), .66663118019636725, 1e-9);
    const auto before = tracked.Stats().live_bytes;
    auto temporary = GtoAllocate<C>(allocator, 4);
    EXPECT_EQ(tracked.Stats().live_bytes, before + 4 * sizeof(C));
  };
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const auto report = WithAtomicDiracReference(
        atom, populations, request, {}, options, algorithm,
        tracked.GetAllocator(), context, 64'000'000 - live, consume);
    EXPECT_TRUE(report.converged);
    EXPECT_EQ(tracked.Stats().live_bytes, live);
    EXPECT_EQ(resources->Stats().allocations, default_allocations);
  }
  EXPECT_EQ(calls, 2U);
  EXPECT_THROW(
      WithAtomicDiracReference(atom, populations, request, {}, options,
                               JKAlgorithm::kInCore, tracked.GetAllocator(),
                               context, 1, consume),
      ArrayError);
  auto short_run = options;
  short_run.max_cycles = 1;
  EXPECT_THROW(
      WithAtomicDiracReference(atom, populations, request, {}, short_run,
                               JKAlgorithm::kInCore, tracked.GetAllocator(),
                               context, 64'000'000 - live, consume),
      ArrayError);
  EXPECT_THROW(WithAtomicDiracReference(atom, std::array{4., 0., 0.}, request,
                                        {}, options, JKAlgorithm::kInCore,
                                        tracked.GetAllocator(), context,
                                        64'000'000 - live, consume),
               ArrayError);
  EXPECT_EQ(calls, 2U);
  EXPECT_EQ(tracked.Stats().live_bytes, live);
  EXPECT_THROW(
      WithAtomicDiracReference(atom, populations, request, {}, options,
                               JKAlgorithm::kInCore, tracked.GetAllocator(),
                               context, 64'000'000 - live,
                               [](const auto&, auto, Allocator, std::size_t) {
                                 throw std::runtime_error("consumer");
                               }),
      std::runtime_error);
  EXPECT_EQ(tracked.Stats().live_bytes, live);
  EXPECT_EQ(resources->Stats().allocations, default_allocations);
  context.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

namespace autoqc {
TEST(HF,
     X2CAMFMatchesIndependentMolecularMatricesAndPreservesOutputsOnFailure) {
  using C = std::complex<double>;
  // PySCF molecular X2C1e + separately compiled local C atomic SO2 oracle.
  const std::array<std::array<C, 4>, 6> expected{{
      {C{-27.404486881604292, -4.9303806576313238e-32},
       C{-8.7395875248257848, 0}, C{-8.739587524797086, 0},
       C{-0.016872376408576865, 0.040493703391641128}},
      {C{-27.402847909013953, -4.9303806576313238e-32},
       C{-8.739430892224517, 0}, C{-8.7394308921958181, 0},
       C{-0.016872376408576865, 0.040493703391641128}},
      {C{-27.40293481583441, -4.9303806576313238e-32},
       C{-8.7394533740332463, 0}, C{-8.7394533740045475, 0},
       C{-0.016872376408576865, 0.040493703391641128}},
      {C{-27.404487987115719, 6.018531076210112e-36}, C{-8.7395881916638203, 0},
       C{-9.3497098986697207, 5.5511151231257827e-17},
       C{-0.013718991214664633, 0.032925578923584851}},
      {C{-27.40284901452538, 6.018531076210112e-36}, C{-8.7394315590625524, 0},
       C{-9.3494563168609091, 5.5511151231257827e-17},
       C{-0.013718991214664633, 0.032925578923584851}},
      {C{-27.402935921345836, 6.018531076210112e-36}, C{-8.7394540408712817, 0},
       C{-9.3494932421001931, 5.5511151231257827e-17},
       C{-0.013718991214664633, 0.032925578923584851}},
  }};
  const std::array<std::array<std::size_t, 2>, 4> locations{
      {{0, 0}, {6, 6}, {26, 26}, {6, 25}}};
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nO S\n8 1\nO S\n1 1\nO P\n.8 1\nO D\n.6 1\nEND",
      "AMF matrix", SystemAllocator());
  auto different = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nO S\n12 1\nO S\n1.5 1\nO P\n1.1 1\nO D\n.7 1\nEND",
      "different AMF basis", SystemAllocator());
  ASSERT_TRUE(basis);
  ASSERT_TRUE(different);
  for (std::size_t variant = 0; variant < 2; ++variant) {
    const auto molecule =
        Mole::Create()
            .Atom("O", 0, 0, 0)
            .Atom("O", .3, -.2, 2.4)
            .Bohr()
            .Basis(basis.Value().View())
            .BasisForAtom(
                1, variant ? different.Value().View() : basis.Value().View())
            .MaxMemory(64)
            .Build();
    BudgetAllocator tracked(SystemAllocator(), 64'000'000);
    auto data = GtoAllocate<C>(tracked.GetAllocator(), 2UZ * 40 * 40);
    const NDArray<C, 2> s(data.Span().first(1600), {40, 40}),
        h(data.Span().subspan(1600), {40, 40});
    const auto live = tracked.Stats().live_bytes;
    Runtime runtime;
    ExecutionContext context(runtime);
    const auto resources = AcquireDefaultResources();
    const auto allocations = resources->Stats().allocations;
    GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                       AoRepresentation::kSpinor};
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const auto check = [&]<DiracOptions physical>() {
      X2CAMF<physical, false> model;
      model.Into(molecule.View(), request, s, h, h, tracked.GetAllocator(),
                 context, 64'000'000);
      constexpr auto magnetic = static_cast<std::size_t>(physical.interaction);
      for (std::size_t i = 0; i < locations.size(); ++i) {
        EXPECT_NEAR(std::abs(h.At({locations[i][0], locations[i][1]}) -
                             expected[3 * variant + magnetic][i]),
                    0., 1e-9);
      }
      EXPECT_NO_THROW(SCFCheckHermitian(h.AsConst()));
      EXPECT_EQ(tracked.Stats().live_bytes, live);
      EXPECT_EQ(resources->Stats().allocations, allocations);
    };
    check.template operator()<DiracOptions{}>();
    check.template
    operator()<DiracOptions{.interaction = DiracInteraction::kGaunt}>();
    check.template
    operator()<DiracOptions{.interaction = DiracInteraction::kBreit}>();
    X2CAMF<DiracOptions{.interaction = DiracInteraction::kBreit}, false> model;
    static_assert(decltype(model)::kOptions.interaction ==
                  DiracInteraction::kBreit);
    const auto identity = model.Identity(molecule.View().state_hash);
    model.atomic_algorithm = JKAlgorithm::kInCore;
    EXPECT_EQ(model.Identity(molecule.View().state_hash), identity);
    X2CAMF<DiracOptions{}, false> coulomb;
    EXPECT_NE(coulomb.Identity(molecule.View().state_hash), identity);
    FillInto(s, C{17});
    FillInto(h, C{17});
    EXPECT_THROW(model.Into(molecule.View(), request, s, s, h,
                            tracked.GetAllocator(), context, 64'000'000),
                 ArrayError);
    EXPECT_THROW(model.Into(molecule.View(), request, s, h, h,
                            tracked.GetAllocator(), context, 1),
                 ArrayError);
    model.atomic_options.max_cycles = 1;
    EXPECT_THROW(model.Into(molecule.View(), request, s, h, h,
                            tracked.GetAllocator(), context, 64'000'000),
                 ArrayError);
    EXPECT_TRUE(std::ranges::all_of(data.Span(),
                                    [](C value) { return value == C{17}; }));
    EXPECT_EQ(tracked.Stats().live_bytes, live);
    EXPECT_EQ(resources->Stats().allocations, allocations);
    context.Close();
    runtime.Shutdown();
  }
}
}  // namespace autoqc

namespace autoqc {
TEST(HF, X2CHFUsesNativeSpinorsAndPreservesIndependentResults) {
  const auto molecule = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .Atom("H", .8, .6, .1)
                            .Atom("H", -.7, .5, -.2)
                            .Basis("sto-3g", 0)
                            .MaxMemory(64)
                            .Build();
  X2C1e<X2COneBodyOptions{.uncontract = false}> model;
  const auto retained = [&] {
    X2CHF method(molecule);
    SCFOptions options;
    options.energy_tolerance = 1e-12;
    options.gradient_tolerance = options.density_tolerance = 1e-9;
    method.WithBackend(GtoBackend::kLibcint).WithOptions(options);
    const auto first = method.Run(model);
    EXPECT_TRUE(first.Report().converged);
    EXPECT_NEAR(first.Report().energy, -74.99000665757976, 1e-8);
    EXPECT_EQ(first.Frame(), method.Frame());
    EXPECT_EQ(first.Frame().layout, AOFrameLayout::kNative);
    EXPECT_EQ(first.Frame().representation, AoRepresentation::kSpinor);
    EXPECT_EQ(first.Channels(), 1U);
    EXPECT_EQ(first.Density().StorageBegin(),
              method.LatestResult().Density().StorageBegin());
    const auto saved = first.Density().At({0, 0});
    const auto direct = method.WithJK(JKAlgorithm::kDirect).Run(model);
    EXPECT_TRUE(direct.Report().converged);
    EXPECT_NEAR(first.Report().energy, direct.Report().energy, 1e-9);
    EXPECT_NE(first.Density().StorageBegin(), direct.Density().StorageBegin());
    EXPECT_EQ(first.Density().At({0, 0}), saved);
    const auto available = method.Molecule().ResourceOwner()->AvailableBytes();
    EXPECT_THROW(method.Run(DiracHamiltonian{}), ArrayError);
    EXPECT_EQ(method.Molecule().ResourceOwner()->AvailableBytes(), available);
    EXPECT_EQ(method.LatestResult().Identity(), direct.Identity());
    const std::array density{DensityView<std::complex<double>>{
        first.Frame(), first.Density(), DensitySymmetry::kHermitian}};
    method.WithInitialDensity(density);
    EXPECT_TRUE(method.Run(model).Report().converged);
    return first;
  }();
  EXPECT_TRUE(std::isfinite(retained.Density().At({0, 0}).real()));
}

TEST(HF, X2CHFDefaultsToAMFAndAcceptsOddElectronReferences) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  X2CHF method(mol);
  method.WithBackend(GtoBackend::kLibcint);
  const auto automatic = method.Run();
  ASSERT_TRUE(automatic.Report().converged);
  EXPECT_EQ(automatic.Identity(), X2CAMF{}.Identity(method.Identity()));
  EXPECT_NEAR(automatic.Report().electrons, 1, 1e-10);
  const auto explicit_amf = method.Run(X2CAMF{});
  EXPECT_EQ(explicit_amf.Identity(), automatic.Identity());
  EXPECT_NEAR(explicit_amf.Report().energy, automatic.Report().energy, 1e-12);
#ifdef AUTOQC_USE_HDF5
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    ScratchPolicy policy;
    policy.max_files = 2;
    ScratchSession session(context, mol.GetAllocator(), ".", "x2chf-test",
                           "scf", policy);
    const auto path = SaveSCFCheckpoint(session, automatic);
    const auto restart = LoadSCFCheckpoint(method, path.View(), 4096, X2CAMF{});
    EXPECT_THROW(method.WithRestart(restart, X2C1e{}), ArrayError);
    method.WithRestart(restart);
    EXPECT_TRUE(method.Run().Report().converged);
  }
  context.Close();
  runtime.Shutdown();
#endif
  EXPECT_NO_THROW(method.Stability());
  const std::array density{DensityView<std::complex<double>>{
      automatic.Frame(), automatic.Density(), DensitySymmetry::kHermitian}};
  method.WithInitialDensity(density);
  const auto one_body = method.Run(X2C1e{});
  EXPECT_TRUE(one_body.Report().converged);
  EXPECT_NE(one_body.Identity(), automatic.Identity());
  EXPECT_NO_THROW(method.Stability(SCFStabilityOptions{}, X2C1e{}));
  EXPECT_THROW(method.Stability(), ArrayError);
}
}  // namespace autoqc

namespace autoqc {
TEST(HF, X2CMMFRecoversFourComponentReferenceAndOwnsItsPreparation) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("F", .3, -.2, 1.7)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  // Independent PySCF2.14 explicit X/R reference, point nucleus/contracted AO.
  const std::array energies{-98.64100368130354, -98.62989865720729,
                            -98.63029032103174};
  const std::array offsets{-0.0012913853502567463, -0.012397838809903305,
                           -0.012006032000229538};
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr auto i = static_cast<std::size_t>(interaction);

    const auto model = [&] {
      const auto reference = DHF<DiracOptions{.interaction = interaction}>(mol)
                                 .WithBackend(GtoBackend::kLibcint)
                                 .WithOptions(options)
                                 .Run();
      EXPECT_TRUE(reference.Report().converged);
      EXPECT_NEAR(reference.Report().energy, energies[i], 1e-8);
      return X2CMMF(reference);
    }();
    EXPECT_NEAR(model.EnergyOffset(), offsets[i], 1e-10);
    X2CHF method(mol);
    method.WithBackend(GtoBackend::kLibcint).WithOptions(options);
    const std::array density{DensityView<std::complex<double>>{
        method.Frame(), model.Density(), DensitySymmetry::kHermitian}};
    const auto result = method.WithInitialDensity(density).Run(model);
    ASSERT_TRUE(result.Report().converged);
    EXPECT_TRUE(result.Report().energy_corrected);
    EXPECT_NEAR(result.Report().energy, energies[i], 1e-8);
    EXPECT_NEAR(result.Report().energy - result.Report().variational_energy,
                offsets[i], 1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_EQ(model.Decoupling().shape()[0], 2 * result.Frame().dimension);
    const auto owner = result.Molecule().ResourceOwner();
    const auto before = owner->AvailableBytes();
    EXPECT_THROW((X2CMMF(result)), ArrayError);
    EXPECT_EQ(before, owner->AvailableBytes());
    const auto wrong = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("F", .3, -.2, 1.8)
                           .Bohr()
                           .Basis("sto-3g", 0)
                           .Build();
    EXPECT_THROW(model.MakeFrame(wrong.View()), ArrayError);
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
}
TEST(HF, MPPreparationReportRejectsMolecularAliasBeforeBudgetAdmission) {
  using C = std::complex<double>;
  const auto mol =
      Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g", 0).Build();
  auto* report = reinterpret_cast<AtomicPreparationReport*>(
      const_cast<NuclearCenter*>(mol.View().centers.data()));
  std::array<C, 24> values{};
  const auto saved = values;
  const NDArray<C, 2> d4(std::span(values).first(16), {4, 4}),
      d2(std::span(values).subspan(16, 4), {2, 2}),
      s(std::span(values).first(4), {2, 2}),
      h(std::span(values).subspan(4, 4), {2, 2}),
      lift(std::span(values).subspan(8, 8), {4, 2});
  Runtime runtime;
  ExecutionContext context(runtime);
  BudgetAllocator tracked(mol.GetAllocator());
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                           AoRepresentation::kSpinor);
  // A one-byte budget makes the old missing alias check fail safely, without
  // ever dereferencing the intentionally invalid report pointer.
  for (const bool potential : {false, true}) {
    try {
      if (potential) {
        X2CModelPotentialInto<DiracOptions{}>(
            mol.View(), s, h, lift, request, {}, JKAlgorithm::kDirect,
            tracked.GetAllocator(), context, 1, report);
      } else {
        X2CAtomicModelDensitiesInto<DiracOptions{}>(
            mol.View(), d4, d2, request, {}, JKAlgorithm::kDirect,
            tracked.GetAllocator(), context, 1, report);
      }
      FAIL() << "aliased preparation report accepted";
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), ArrayErrorCode::kAliasing);
    }
  }
  EXPECT_EQ(values, saved);
  EXPECT_EQ(tracked.Stats().allocations, 0U);
  EXPECT_EQ(mol.View().centers[0].charge, 2);
  context.Close();
  runtime.Shutdown();
}

TEST(HF, InitialGuessReportsRejectBorrowedMolecularStorage) {
  const auto mol =
      Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g", 0).Build();
  auto* report = reinterpret_cast<InitialGuessReport*>(
      const_cast<NuclearCenter*>(mol.View().centers.data()));
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  for (const int entry : {0, 1, 2}) {
    try {
      if (entry == 0) {
        (void)MakeAtomicDensity(mol, request, report);
      } else if (entry == 1) {
        (void)MakeHuckelDensity(mol, request, {}, 1e-10, false, report);
      } else {
        (void)MakeInitialGuess<double>(mol, RHF::MakeFrame(mol.View()), 1,
                                       request, InitialGuessKind::kAtom, 1e-10,
                                       {}, report);
      }
      FAIL() << "aliased initial-guess report accepted";
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), ArrayErrorCode::kAliasing);
    }
  }
  EXPECT_EQ(mol.View().centers[0].charge, 2);
}

TEST(HF, AtomicModelDensityDirectSumReusesAtomsAndLeavesGhostEmpty) {
  using C = std::complex<double>;
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.7 1\nEND",
                                       "MP atoms", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0},
                               CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{2, 0, 0}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{4, 0, 0}, 0, NuclearModel::kPoint, 0}};
  const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr, allocator);
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  constexpr DiracOptions kPhysical{137.03599967994, DiracInteraction::kBreit};
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  std::array<C, 144> values4{};
  std::array<C, 36> values2{};
  const NDArray<C, 2> d4(values4, {12, 12}), d2(values2, {6, 6});
  BudgetAllocator tracked(allocator);
  AtomicPreparationReport preparation;
  EXPECT_EQ(X2CAtomicModelDensitiesInto<kPhysical>(
                mol.View(), d4, d2, request, options, JKAlgorithm::kDirect,
                tracked.GetAllocator(), context, kMaxAllocation, &preparation),
            1);
  EXPECT_EQ(preparation.atomic_calculations, 1U);
  EXPECT_GT(preparation.exact_fock_calls, 0U);
  EXPECT_EQ(tracked.Stats().live_bytes, 0);
  for (std::size_t i = 0; i < 6; ++i) {
    for (std::size_t j = 0; j < 6; ++j) {
      EXPECT_NEAR(std::abs(d2.At({i, j}) - C{i == j && i < 4 ? 1. : 0.}), 0,
                  1e-12);
    }
  }
  for (std::size_t i = 0; i < 12; ++i) {
    for (std::size_t j = 0; j < 12; ++j) {
      if ((i % 6) / 2 != (j % 6) / 2 || i % 6 >= 4 || j % 6 >= 4) {
        EXPECT_EQ(d4.At({i, j}), C{});
      }
    }
  }
  const auto saved4 = values4;
  const auto saved2 = values2;
  EXPECT_THROW(X2CAtomicModelDensitiesInto<kPhysical>(
                   mol.View(), d4, d2, request, options, JKAlgorithm::kDirect,
                   tracked.GetAllocator(), context, 1),
               ArrayError);
  EXPECT_EQ(values4, saved4);
  EXPECT_EQ(values2, saved2);
  EXPECT_EQ(tracked.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(HF, ModelFockDecouplingPreservesMetricAndRejectsCollapsedGap) {
  using C = std::complex<double>;
  std::array<C, 16> metric{}, fock{};
  std::array<C, 4> output{};
  std::array<C, 8> lift{};
  const NDArray<C, 2> s(metric, {4, 4}), f(fock, {4, 4}), h(output, {2, 2}),
      u(lift, {4, 2});
  for (std::size_t i = 0; i < 4; ++i) {
    s.At({i, i}) = i < 2 ? 1. : .0025;
    f.At({i, i}) = i < 2 ? -1. : -.5;
  }
  f.At({0, 1}) = {.1, .2};
  f.At({1, 0}) = {.1, -.2};
  BudgetAllocator tracked(SystemAllocator());
  {
    X2CWorkspace<C> workspace(2, tracked.GetAllocator());
    const auto before = tracked.Stats().live_bytes;
    workspace.Decouple(s.AsConst(), f.AsConst(), h, u, 10.);
    EXPECT_EQ(tracked.Stats().live_bytes, before);
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_NEAR(std::abs(h.At({i, j}) - f.At({i, j})), 0., 1e-12);
      }
    }
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_NEAR(std::abs(u.At({i, j}) - C(i == j ? 1. : 0.)), 0., 1e-12);
      }
    }
    const auto saved_h = output;
    const auto saved_u = lift;
    f.At({0, 0}) = -150.;
    EXPECT_THROW(workspace.Decouple(s.AsConst(), f.AsConst(), h, u, 10.),
                 ArrayError);
    EXPECT_EQ(output, saved_h);
    EXPECT_EQ(lift, saved_u);
    EXPECT_THROW(workspace.Decouple(s.AsConst(), f.AsConst(),
                                    NDArray<C, 2>(metric, {2, 2}), u, 10.),
                 ArrayError);
    EXPECT_EQ(metric[0], C{1});
  }
  EXPECT_EQ(tracked.Stats().live_bytes, 0);
}

TEST(HF, MolecularMPMatchesIndependentBreitModelAndPublishesAtomically) {
  using C = std::complex<double>;
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n2 1\nHe S\n.5 1\nEND", "MP", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{.2, -.1, 2.5}, 2, NuclearModel::kPoint, 0}};
  const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr, allocator);
  // Independent X2CAMF atomic densities + PySCF molecular JK + SciPy X/R.
  constexpr std::array expected{
      -2.3104437929119177, -2.264693090174681,  -.023481202220968257,
      -.2736729181304871,  -2.2646930901746813, -2.303241198980607,
      -.27367291813048744, -.6174496514222244,  -.023481202220968264,
      -.27367291813048744, -2.3104437929119257, -2.264693090174669,
      -.2736729181304871,  -.6174496514222242,  -2.2646930901746694,
      -2.3032411989806088};
  std::array<C, 256> data{};
  const NDArray<C, 2> s(std::span(data).first(64), {8, 8}),
      h(std::span(data).subspan(64, 64), {8, 8}),
      u(std::span(data).subspan(128), {16, 8});
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  constexpr DiracOptions kPhysical{137.03599967994, DiracInteraction::kBreit};
  BudgetAllocator tracked(allocator);
  AtomicPreparationReport preparation{99, 88};
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    EXPECT_EQ(
        X2CModelPotentialInto<kPhysical>(mol.View(), s, h, u, request, options,
                                         algorithm, tracked.GetAllocator(),
                                         context, kMaxAllocation, &preparation),
        1);
    EXPECT_EQ(preparation.atomic_calculations, 1U);
    const auto atomic = MakeAtomicDiracReference(
        BuildAtomicProblem(mol, 0), AtomicDiracPopulations(2), request,
        RkbHamiltonian<kPhysical>{}, options, algorithm);
    EXPECT_EQ(preparation.exact_fock_calls, atomic.Report().exact_fock_calls);
    EXPECT_EQ(tracked.Stats().live_bytes, 0);
    for (std::size_t i = 0; i < 8; ++i) {
      for (std::size_t j = 0; j < 8; ++j) {
        EXPECT_NEAR(
            std::abs(h.At({i, j}) -
                     C(i % 2 == j % 2 ? expected[(i / 2) * 4 + j / 2] : 0.)),
            0., 5e-10);
      }
    }
  }
  const auto saved = data;
  const auto saved_report = preparation;
  EXPECT_THROW(X2CModelPotentialInto<kPhysical>(
                   mol.View(), s, h, u, request, options, JKAlgorithm::kDirect,
                   tracked.GetAllocator(), context, 1, &preparation),
               ArrayError);
  EXPECT_EQ(data, saved);
  EXPECT_EQ(preparation.atomic_calculations, saved_report.atomic_calculations);
  EXPECT_EQ(preparation.exact_fock_calls, saved_report.exact_fock_calls);
  EXPECT_EQ(tracked.Stats().live_bytes, 0);
  EXPECT_THROW(X2CModelPotentialInto<kPhysical>(
                   mol.View(), s, s, u, request, options, JKAlgorithm::kDirect,
                   tracked.GetAllocator(), context),
               ArrayError);
  EXPECT_EQ(data, saved);
  context.Close();
  runtime.Shutdown();
}

TEST(HF, PreparedMPRunsSCFAndRetainsTheSameDecouplingAfterMoleDies) {
  using C = std::complex<double>;
  constexpr DiracOptions kPhysical{137.03599967994, DiracInteraction::kBreit};
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  const auto retained = [&] {
    auto basis = BasisData::ParseNwchem(
        "BASIS SPHERICAL\nHe S\n2 1\nHe S\n.5 1\nEND", "MP", SystemAllocator());
    EXPECT_TRUE(basis);
    const auto molecule = Mole::Create()
                              .Atom("He", 0, 0, 0)
                              .Atom("He", .2, -.1, 2.5)
                              .Bohr()
                              .Basis(basis.Value().View())
                              .MaxMemory(64)
                              .Build();
    X2CMP<kPhysical> model(molecule, JKAlgorithm::kDirect, options);
    auto method = X2CHF(molecule);
    method.WithBackend(GtoBackend::kLibcint).WithOptions(options);
    EXPECT_EQ(model.PreparationReport().atomic_calculations, 1U);
    EXPECT_GT(model.PreparationReport().exact_fock_calls, 0U);
    auto result = method.Run(model);
    EXPECT_EQ(result.Report().hamiltonian_preparation.exact_fock_calls, 0U);
    EXPECT_TRUE(result.Report().converged);
    // PySCF native spinor SCF with independently constructed MP hcore.
    EXPECT_NEAR(result.Report().energy, -5.230246221206366, 1e-9);
    return std::pair(std::move(model), std::move(result));
  }();
  const auto& [model, reference] = retained;
  auto method = X2CHF(reference.Molecule());
  method.WithBackend(GtoBackend::kLibcint).WithOptions(options);
  std::array<C, 128> values{};
  const NDArray<C, 2> c4(values, {16, 8});
  const auto resources = AcquireDefaultResources();
  const auto calls = resources->Stats().allocations;
  model.BackTransformInto(method, reference, c4);
  EXPECT_EQ(resources->Stats().allocations, calls);
  for (std::size_t i = 0; i < 16; ++i) {
    for (std::size_t j = 0; j < 8; ++j) {
      C expected{};
      for (std::size_t k = 0; k < 8; ++k) {
        expected +=
            model.Decoupling().At({i, k}) * reference.Coefficients().At({k, j});
      }
      EXPECT_NEAR(std::abs(c4.At({i, j}) - expected), 0., 1e-12);
    }
  }
  const auto saved = values;
  const auto prepared = model.PreparationReport();
  const auto replay = method.Run(model);
  ASSERT_TRUE(replay.Report().converged);
  EXPECT_EQ(replay.Report().hamiltonian_preparation.exact_fock_calls, 0U);
  EXPECT_EQ(model.PreparationReport().exact_fock_calls,
            prepared.exact_fock_calls);
  X2C1e<X2COneBodyOptions{.uncontract = false}> wrong_model;
  const auto wrong = method.Run(wrong_model);
  ASSERT_TRUE(wrong.Report().converged);
  EXPECT_THROW(model.BackTransformInto(method, wrong, c4), ArrayError);
  EXPECT_EQ(values, saved);
  // Holding another latest result must not invalidate the earlier MP result.
  EXPECT_NO_THROW(model.BackTransformInto(method, reference, c4));
}

TEST(HF, X2CCorrActiveSpaceChecksPartitionAndOwnsItsHamiltonian) {
  constexpr DiracOptions kPhysical{137.03599967994, DiracInteraction::kBreit};
  const auto retained = [&] {
    auto basis =
        BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n2 1\nHe S\n.5 1\nEND",
                               "corr", SystemAllocator());
    EXPECT_TRUE(basis);
    const auto molecule = Mole::Create()
                              .Atom("He", 0, 0, 0)
                              .Atom("He", .2, -.1, 2.5)
                              .Bohr()
                              .Basis(basis.Value().View())
                              .MaxMemory(64)
                              .Build();
    SCFOptions options;
    options.energy_tolerance = 1e-12;
    options.gradient_tolerance = options.density_tolerance = 1e-9;
    const X2CMP<kPhysical> model(molecule, JKAlgorithm::kDirect, options);
    auto method = X2CHF(molecule);
    method.WithBackend(GtoBackend::kLibcint).WithOptions(options);
    const auto reference = method.Run(model);
    EXPECT_TRUE(reference.Report().converged);
    const std::array<std::size_t, 2> core{0, 1};
    const std::array<std::size_t, 4> active{2, 3, 4, 5};
    auto space = X2CCorrActiveSpace(method, reference, model, core, active);
    EXPECT_NEAR(space.CoreEnergy(), -3.142082569440456, 1e-10);
    EXPECT_EQ(space.NumElectrons(), 2);
    EXPECT_EQ(space.Report().integral_batches, 1792);
    const X2CCorrActiveSpace cached(method, reference, model, core, active,
                                    JKAlgorithm::kInCore);
    EXPECT_NEAR(cached.CoreEnergy(), space.CoreEnergy(), 1e-11);
    for (std::size_t i = 0; i < 256; ++i) {
      EXPECT_NEAR(std::abs(cached.TwoBody().Read(i) - space.TwoBody().Read(i)),
                  0, 1e-11);
    }
    const std::array<std::size_t, 4> reordered{5, 2, 4, 3},
        permutation{3, 0, 2, 1};
    const X2CCorrActiveSpace permuted(method, reference, model, core,
                                      reordered);
    for (std::size_t p = 0; p < 4; ++p) {
      for (std::size_t q = 0; q < 4; ++q) {
        EXPECT_NEAR(
            std::abs(permuted.OneBody().At({p, q}) -
                     space.OneBody().At({permutation[p], permutation[q]})),
            0, 1e-11);
        for (std::size_t r = 0; r < 4; ++r) {
          for (std::size_t t = 0; t < 4; ++t) {
            EXPECT_NEAR(
                std::abs(permuted.TwoBody().At({p, q, r, t}) -
                         space.TwoBody().At({permutation[p], permutation[q],
                                             permutation[r], permutation[t]})),
                0, 1e-11);
          }
        }
      }
    }
    const std::array<std::size_t, 4> occupied{0, 1, 2, 3};
    const X2CCorrActiveSpace empty(method, reference, model, occupied, {});
    EXPECT_EQ(empty.NumElectrons(), 0);
    EXPECT_EQ(empty.OneBody().Size(), 0);
    EXPECT_EQ(empty.TwoBody().Size(), 0);
    EXPECT_NEAR(empty.CoreEnergy(), -5.230303388742627, 1e-9);
#ifdef AUTOQC_USE_ZQUATEV
    KRHF paired(molecule);
    paired.WithBackend(GtoBackend::kLibcint).WithOptions(options);
    const auto paired_reference = paired.Run(model);
    EXPECT_TRUE(paired_reference.Report().converged);
    EXPECT_NEAR(paired_reference.Report().energy, reference.Report().energy,
                1e-10);
    for (std::size_t i = 0; i < reference.Density().Size(); ++i) {
      EXPECT_NEAR(std::abs(paired_reference.Density().Read(i) -
                           reference.Density().Read(i)),
                  0, 1e-9);
    }
    const X2CCorrActiveSpace paired_space(paired, paired_reference, model, core,
                                          active);
    EXPECT_NEAR(paired_space.CoreEnergy(), space.CoreEnergy(), 1e-10);
    // Method identity must survive even when the physical solutions coincide.
    EXPECT_THROW(
        X2CCorrActiveSpace(method, paired_reference, model, core, active),
        ArrayError);
#endif
    const auto wrong_method = GHF(molecule);
    const auto resources = AcquireDefaultResources();
    const auto calls = resources->Stats().allocations;
    const std::array<std::size_t, 2> duplicate{0, 0}, virtuals{4, 5};
    const std::array<std::size_t, 4> overlap{1, 2, 3, 4}, outside{2, 3, 4, 8};
    EXPECT_THROW(
        X2CCorrActiveSpace(method, reference, model, duplicate, active),
        ArrayError);
    EXPECT_THROW(X2CCorrActiveSpace(method, reference, model, core, overlap),
                 ArrayError);
    EXPECT_THROW(
        X2CCorrActiveSpace(method, reference, model, virtuals, occupied),
        ArrayError);
    EXPECT_THROW(X2CCorrActiveSpace(method, reference, model, core, virtuals),
                 ArrayError);
    EXPECT_THROW(X2CCorrActiveSpace(method, reference, model, core, outside),
                 ArrayError);
    EXPECT_THROW(
        X2CCorrActiveSpace(wrong_method, reference, model, core, active),
        ArrayError);
    EXPECT_EQ(resources->Stats().allocations, calls);
    {
      const auto free = molecule.ResourceOwner()->AvailableBytes();
      EXPECT_GT(free, 1);
      auto reservation =
          GtoAllocate<std::byte>(molecule.GetAllocator(), free - 1);
      const auto allocations = resources->Stats().allocations;
      EXPECT_THROW(X2CCorrActiveSpace(method, reference, model, core, active),
                   ArrayError);
      EXPECT_EQ(resources->Stats().allocations, allocations);
    }
    return space;
  }();
  EXPECT_EQ(retained.ActiveOrbitals()[0], 2);
  EXPECT_EQ(retained.InactiveOrbitals()[1], 1);
  EXPECT_NEAR(retained.CoreEnergy(), -3.142082569440456, 1e-10);
  EXPECT_TRUE(std::isfinite(std::abs(retained.TwoBody().At({0, 0, 0, 0}))));
}

TEST(HF, X2CCorrPSpinorsMatchIndependentTwoElectronSpectrum) {
  using C = std::complex<double>;
  constexpr DiracOptions kPhysical{137.03599967994, DiracInteraction::kBreit};
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n2 1\nHe S\n.5 1\nHe P\n.7 1\nH S\n.8 1\nEND",
      "corr-sp", SystemAllocator());
  ASSERT_TRUE(basis);
  const auto molecule = Mole::Create()
                            .Atom("He", 0, 0, 0)
                            .Atom("H", .2, -.1, 2.5)
                            .Atom("H", -1.4, .5, .4)
                            .Bohr()
                            .Basis(basis.Value().View())
                            .MaxMemory(64)
                            .Build();
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  // Independent spherical atomic X2CAMF + PySCF 2.14 raw spinor integrals,
  // SciPy MP decoupling and explicit fermion enumeration; no AutoQC input.
  constexpr std::array expected{-2.921022974033328,  -2.9210219210797876,
                                -2.9210194564123544, -2.914004281434044,
                                -2.6480993364079084, -2.211649083289839};
  const auto check = [&](auto& method, const auto& model,
                         JKAlgorithm algorithm) {
    method.WithBackend(GtoBackend::kLibcint)
        .WithJK(algorithm)
        .WithOptions(options)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto reference = method.Run(model);
    ASSERT_TRUE(reference.Report().converged);
    EXPECT_NEAR(reference.Report().energy, -2.754945354413399, 1e-9);
    const std::array<std::size_t, 2> core{0, 1};
    const std::array<std::size_t, 4> active{2, 3, 4, 5};
    const X2CCorrActiveSpace space(method, reference, model, core, active,
                                   algorithm);
    EXPECT_EQ(space.NumElectrons(), 2);
    EXPECT_NEAR(space.CoreEnergy(), -2.3575498742786, 1e-9);
    const auto h = space.OneBody();
    const auto g = space.TwoBody();
    double imaginary = 0;
    for (auto value : g.Storage()) {
      imaginary = std::max(imaginary, std::abs(value.imag()));
    }
    EXPECT_GT(imaginary, 1e-8);
    constexpr std::array<std::array<std::size_t, 2>, 6> pairs{
        {{{0, 1}}, {{0, 2}}, {{0, 3}}, {{1, 2}}, {{1, 3}}, {{2, 3}}}};
    std::array<C, 36> values{}, vectors{};
    const NDArray<C, 2> two_electrons(values, {6, 6}), c(vectors, {6, 6});
    // Slater-Condon matrix on |ij>, i<j, independently of the shell executor.
    for (std::size_t row = 0; row < pairs.size(); ++row) {
      const auto [i, j] = pairs[row];
      for (std::size_t column = 0; column < pairs.size(); ++column) {
        const auto [k, l] = pairs[column];
        two_electrons.At({row, column}) =
            (row == column ? space.CoreEnergy() : 0) +
            (j == l ? h.At({i, k}) : C{}) - (j == k ? h.At({i, l}) : C{}) -
            (i == l ? h.At({j, k}) : C{}) + (i == k ? h.At({j, l}) : C{}) +
            g.At({i, k, j, l}) - g.At({i, l, j, k});
      }
    }
    SCFCheckHermitian(two_electrons.AsConst());
    const auto work = EighWorkspace<C>(6);
    auto scalar = GtoAllocate<C>(molecule.GetAllocator(), work.scalar);
    auto real = GtoAllocate<double>(molecule.GetAllocator(), work.real);
    auto integer = GtoAllocate<int>(molecule.GetAllocator(), work.integer);
    std::array<double, 6> eigenvalues{};
    ASSERT_EQ(EighInto(two_electrons, NDArray<double, 1>(eigenvalues, {6}), c,
                       {scalar.Span(), real.Span(), integer.Span()}),
              0);
    for (std::size_t root = 0; root < expected.size(); ++root) {
      EXPECT_NEAR(eigenvalues[root], expected[root], 1e-9);
    }
  };
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const X2CMP<kPhysical> model(molecule, algorithm, options);
    auto method = X2CHF(molecule);
    check(method, model, algorithm);
#ifdef AUTOQC_USE_ZQUATEV
    auto paired = KRHF(molecule);
    check(paired, model, algorithm);
#endif
  }
}

}  // namespace autoqc

namespace autoqc {
TEST(HF, QEDRadialPointAndGaussianMatchIndependentReferences) {
  // mpmath50-digit original spectral integrals, not the production mapping.
  const std::array<std::array<double, 5>, 6> cases{{
      {1, -1.3534950070544691059071194421, 41.2044140890299293260177284105,
       0.0000000297187126418506157266044895174,
       0.308022938133652929100824387667},
      {8, -10.8279600564357528472569555368, 187.441973642074265062714330368,
       0.000149108864528368365611906009193, 2.46418350506922343280659510133},
      {9, -12.1814550634902219531640749789, 202.158422599981290872446754146,
       0.000245058277252841115586133396406, 2.772206443202876361907419489},
      {10, -13.534950070544691059071194421, 216.031335899708643690103653345,
       0.000382960407438057506361685671471, 3.08022938133652929100824387667},
      {55, -74.4422253879958008248915693154, 481.950306021509189861642892339,
       0.721830568160464731953462316217, 16.9412615973509111005453413217},
      {92, -124.521540649011157743454988673, 400.766812228868155259872246795,
       7.84540182193663057396550999379, 28.3381103082960694772758436653},
  }};
  for (const auto& item : cases) {
    const QEDRadialPotential potential(static_cast<std::uint32_t>(item[0]));
    const auto value = potential.Point(.001);
    const std::array actual{value.uehling, value.high_frequency,
                            value.low_frequency, value.magnetic};
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_NEAR(actual[i], item[i + 1],
                  1e-10 * std::max(1., std::abs(item[i + 1])));
    }
  }
  const QEDRadialPotential potential(55);
  const auto center = potential.Gaussian(0, 1e8);
  EXPECT_NEAR(center.uehling, -3071.9602125979847, 1e-7);
  EXPECT_EQ(center.magnetic, 0);
  const auto finite = potential.Gaussian(.001, 1e8);
  EXPECT_NEAR(finite.uehling, -74.64750776540337, 1e-8);
  EXPECT_TRUE(std::isfinite(finite.high_frequency));
  EXPECT_TRUE(std::isfinite(finite.low_frequency));
  EXPECT_TRUE(std::isfinite(finite.magnetic));
  EXPECT_THROW(QEDRadialPotential(0), ArrayError);
  EXPECT_THROW(QEDRadialPotential(121), ArrayError);
  EXPECT_THROW(QEDRadialPotential(55, 55), ArrayError);
  EXPECT_THROW(potential.Point(0), ArrayError);
  EXPECT_THROW(potential.Point(-1), ArrayError);
  EXPECT_THROW(potential.Point(std::numeric_limits<double>::quiet_NaN()),
               ArrayError);
  EXPECT_THROW(potential.Gaussian(-1, 1e8), ArrayError);
  EXPECT_THROW(potential.Gaussian(0, 0), ArrayError);
  EXPECT_THROW(potential.Gaussian(0, std::numeric_limits<double>::infinity()),
               ArrayError);
}
}  // namespace autoqc

namespace autoqc {
TEST(HF, QEDPreparedShellIntegralsMatchIndependentSpatialReference) {
  using C = std::complex<double>;
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nCs S\n10000 1\nEND",
                                       "QED spatial test", SystemAllocator());
  ASSERT_TRUE(parsed);
  const GtoSpinorShellValues shell(parsed.Value().View(), 0, SystemAllocator());
  BudgetAllocator budget(SystemAllocator(), 1 << 20);
  const NuclearCenter nucleus{{0, 0, 0}, 55, NuclearModel::kPoint, 0};
  const auto radius = std::sqrt(60. / 2e4);
  const auto bytes = QEDIntegralGrid::MemoryBytes(128, 3);
  const QEDIntegralGrid grid(nucleus, 137.03599967994, radius, 128, 3,
                             budget.GetAllocator(), bytes);
  EXPECT_EQ(budget.Stats().live_bytes + sizeof(QEDIntegralGrid), bytes);
  const auto allocations = budget.Stats().allocations;
  EXPECT_THROW(QEDIntegralGrid(nucleus, 137.03599967994, radius, 128, 3,
                               budget.GetAllocator(), bytes - 1),
               ArrayError);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  std::array<C, 64> data{};
  std::array<C, 32> scratch{};
  NDArray<C, 3> output(data, {4, 4, 4});
  EXPECT_EQ(QEDIntegralGrid::WorkspaceElements(shell, shell), scratch.size());
  grid.ShellPairInto(shell, {}, shell, {}, output, scratch);
  // Independent analytic S angular reduction plus weighted-log spectral
  // integration; no production quadrature or AO normalization used.
  const std::array ll{-1.9717698461786828, 11.421269031625458,
                      .4999930493057796};
  const std::array ss{-.13293756697146655, .6745291869036972,
                      .1726612245436975};
  for (std::size_t term = 0; term < 4; ++term) {
    for (std::size_t p = 0; p < 4; ++p) {
      for (std::size_t q = 0; q < 4; ++q) {
        double expected = 0;
        if (term < 3 && p == q) {
          expected = p < 2 ? ll[term] : ss[term];
        }
        if (term == 3 && p % 2 == q % 2 && p / 2 != q / 2) {
          expected = 1.5854800791959034;
        }
        EXPECT_NEAR(std::abs(output.At({term, p, q}) - expected), 0, 1e-8);
      }
    }
  }
  const auto saved = data;
  grid.ShellPairInto(shell, {}, shell, {}, output, scratch);
  EXPECT_EQ(saved, data);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_THROW(grid.ShellPairInto(shell, {}, shell, {}, output,
                                  std::span(scratch).first(31)),
               ArrayError);
  EXPECT_EQ(saved, data);
  EXPECT_THROW(grid.ShellPairInto(shell, {}, shell, {}, output,
                                  std::span(data).first(32)),
               ArrayError);
  EXPECT_EQ(saved, data);
  EXPECT_THROW(grid.ShellPairInto(
                   shell, {std::numeric_limits<double>::quiet_NaN(), 0, 0},
                   shell, {}, output, scratch),
               ArrayError);
  EXPECT_EQ(saved, data);
  EXPECT_THROW(QEDIntegralGrid(nucleus, 137.03599967994, radius, 0, 3,
                               budget.GetAllocator()),
               ArrayError);
  EXPECT_THROW(QEDIntegralGrid(nucleus, 137.03599967994, radius, 128, 0,
                               budget.GetAllocator()),
               ArrayError);
  // One radial node deliberately checks the finite-field sampling contract,
  // not spatial convergence: r=radius/4=.001 and weight=r^2 dr=4e-9.
  const QEDIntegralGrid finite({{0, 0, 0}, 55, NuclearModel::kGaussian, 1e8},
                               137.03599967994, .004, 1, 3,
                               budget.GetAllocator());
  const auto finite_allocations = budget.Stats().allocations;
  finite.ShellPairInto(shell, {}, shell, {}, output, scratch);
  const double finite_ll =
      -74.64750776540336873817076442196348949219 * 4 * std::numbers::pi * 4e-9 *
      std::pow(2e4 / std::numbers::pi, 1.5) * std::exp(-.02);
  EXPECT_NEAR(output.At({0, 0, 0}).real(), finite_ll, 1e-9);
  EXPECT_NEAR(output.At({0, 2, 2}).real(),
              finite_ll * 100 / (137.03599967994 * 137.03599967994), 1e-9);
  EXPECT_EQ(budget.Stats().allocations, finite_allocations);
  EXPECT_THROW(
      QEDIntegralGrid::MemoryBytes(std::numeric_limits<std::size_t>::max(), 3),
      ArrayError);
}
}  // namespace autoqc

namespace autoqc {
TEST(HF, QEDMolecularAssemblyRetainsGhostBasisAndPublishesAtomically) {
  using C = std::complex<double>;
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nNe S\n10000 1\nEND",
                                       "QED molecular test", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{10, 0}, CenterBasis{10, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 10, NuclearModel::kPoint, 0},
      NuclearCenter{{0, 0, 0}, 0, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 8, LengthUnit::kBohr,
                      SystemAllocator());
  std::array<C, 256> data{};
  const std::array outputs{
      NDArray<C, 2>(std::span(data).subspan(0, 64), {8, 8}),
      NDArray<C, 2>(std::span(data).subspan(64, 64), {8, 8}),
      NDArray<C, 2>(std::span(data).subspan(128, 64), {8, 8}),
      NDArray<C, 2>(std::span(data).subspan(192, 64), {8, 8})};
  BudgetAllocator budget(SystemAllocator(), 1 << 20);
  const QEDQuadrature quadrature{.06, 256, 3};
  const auto frame =
      QEDOneBodyInto(molecule.View(), 137.03599967994, quadrature, outputs,
                     budget.GetAllocator(), 1 << 20);
  EXPECT_EQ(frame.dimension, 8);
  EXPECT_EQ(frame.layout, AOFrameLayout::kRkb);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  // Analytic S angular integration and independent original spectral kernel.
  // Both identical basis centers remain, but only the charged Ne contributes.
  const std::array ll{-.3585036083961476, 6.106163567194412,
                      .0003573468824390978};
  const std::array ss{-.02417046672208483, .4518154593344406,
                      .0001389767613461731};
  for (std::size_t t = 0; t < 4; ++t) {
    for (std::size_t p = 0; p < 8; ++p) {
      for (std::size_t q = 0; q < 8; ++q) {
        double expected = 0;
        if (p % 2 == q % 2) {
          if (t < 3 && p / 4 == q / 4) {
            expected = p < 4 ? ll[t] : ss[t];
          }
          if (t == 3 && p / 4 != q / 4) {
            expected = .28826910530834615;
          }
        }
        EXPECT_NEAR(std::abs(outputs[t].At({p, q}) - expected), 0, 1e-8);
      }
    }
  }
  const auto saved = data;
  EXPECT_THROW(QEDOneBodyInto(molecule.View(), 137.03599967994, quadrature,
                              outputs, budget.GetAllocator(), 1),
               ArrayError);
  EXPECT_EQ(data, saved);
  auto alias = outputs;
  alias[3] = alias[0];
  EXPECT_THROW(QEDOneBodyInto(molecule.View(), 137.03599967994, quadrature,
                              alias, budget.GetAllocator()),
               ArrayError);
  EXPECT_EQ(data, saved);
  auto stale = molecule.View();
  stale.state_hash[0] ^= 1;
  EXPECT_THROW(QEDOneBodyInto(stale, 137.03599967994, quadrature, outputs,
                              budget.GetAllocator()),
               ArrayError);
  EXPECT_EQ(data, saved);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  BudgetAllocator empty(SystemAllocator(), 0);
  EXPECT_THROW(QEDOneBodyInto(molecule.View(), 137.03599967994, quadrature,
                              outputs, empty.GetAllocator()),
               std::bad_alloc);
  EXPECT_EQ(data, saved);
}
}  // namespace autoqc

#ifdef AUTOQC_USE_ZQUATEV
namespace autoqc {
template <class Hamiltonian>
Buffer<std::complex<double>> CheckKramersPhysicalResponse(
    const KRHF& method, const SCFResult<std::complex<double>>& reference,
    const Hamiltonian& hamiltonian) {
  using C = std::complex<double>;
  const auto n = reference.Frame().dimension, square = n * n;
  const auto allocator = reference.Molecule().GetAllocator();
  auto initial = AllocateSolverBuffer<C>(allocator, square);
  method.WithResponse(
      reference,
      [&](auto&& response, std::size_t available) {
        return method.WithOrbitals(
            reference.Molecule(), hamiltonian, 0,
            [&](const auto& orbitals, std::size_t prepared_bytes) {
              BudgetAllocator budget(allocator);
              SCFResponseWorkspace<C, SCFKramersOrbitalChart> physical(
                  reference, orbitals, budget.GetAllocator(),
                  available - prepared_bytes);
              EXPECT_EQ(physical.Bytes() - sizeof(physical),
                        budget.Stats().live_bytes);
              const auto count = physical.Coordinates();
              std::size_t occupied_pairs = 0, virtual_pairs = 0;
              for (std::size_t i = 0; i < n; i += 2) {
                if (orbitals.SOSCFActive(reference.Report().rank, i)) {
                  if (reference.Occupations()[i] == 1) {
                    ++occupied_pairs;
                  } else {
                    ++virtual_pairs;
                  }
                }
              }
              EXPECT_EQ(count, 2 * occupied_pairs * virtual_pairs);
              auto payload = AllocateSolverBuffer<C>(budget.GetAllocator(),
                                                     9 * square + 8 * count);
              auto gaps =
                  AllocateSolverBuffer<double>(budget.GetAllocator(), count);
              const auto matrix = [&](std::size_t slot) {
                return NDArray<C, 2>(
                    payload.Span().subspan(slot * square, square), {n, n});
              };
              const auto block = [&](std::size_t slot) {
                return NDArray<C, 3>(matrix(slot).Storage(), {1, n, n});
              };
              const auto vector = [&](std::size_t slot) {
                return NDArray<C, 1>(
                    payload.Span().subspan(9 * square + slot * count, count),
                    {count});
              };
              const auto x = vector(0), v = vector(1), g = vector(2),
                         hv = vector(3), plus = vector(4), minus = vector(5),
                         gp = vector(6), gm = vector(7);
              for (std::size_t k = 0; k < count; ++k) {
                x.At({k}) = C(.13 * std::sin(static_cast<double>(k + 1)),
                              .09 * std::cos(static_cast<double>(k + 2)));
                v.At({k}) = C(.21 * std::cos(static_cast<double>(k + 1)),
                              .17 * std::sin(static_cast<double>(k + 2)));
              }
              const auto make_physical = [&] {
                const auto c = matrix(0), d = matrix(1), f = matrix(3);
                for (std::size_t i = 0; i < n; ++i) {
                  for (std::size_t j = 0; j < n; ++j) {
                    C value{};
                    for (std::size_t k = 0; k < reference.Report().rank; ++k) {
                      value += c.At({i, k}) * reference.Occupations()[k] *
                               std::conj(c.At({j, k}));
                    }
                    d.At({i, j}) = value;
                  }
                }
                response(reference.Frame(), block(1).AsConst(), block(2));
                double energy = NuclearRepulsion(reference.Molecule().View());
                for (std::size_t i = 0; i < n; ++i) {
                  for (std::size_t j = 0; j < n; ++j) {
                    const auto h = reference.Hcore().At({i, j}),
                               potential = matrix(2).At({i, j});
                    f.At({i, j}) = h + potential;
                    energy += std::real(d.At({j, i}) * (h + .5 * potential));
                  }
                }
                return energy;
              };
              physical.RotateInto(x.AsConst(), block(0));
              (void)make_physical();
              CopyInto(matrix(0).AsConst(), matrix(5));
              CopyInto(matrix(1).AsConst(), matrix(6));
              CopyInto(matrix(3).AsConst(), matrix(7));
              CopyInto(matrix(1).AsConst(),
                       NDArray<C, 2>(initial.Span(), {n, n}));
              const auto rebase = [&](auto c) {
                physical.Rebase(
                    reference.Frame(), reference.Identity(),
                    reference.Report().rank, [&](std::size_t) { return c; },
                    [&](std::size_t) { return matrix(6).AsConst(); },
                    [&](std::size_t) { return matrix(7).AsConst(); },
                    [&](std::size_t, std::size_t i) {
                      return reference.Occupations()[i];
                    });
              };
              rebase(matrix(5).AsConst());
              physical.GradientInto(g);
              CopyInto(matrix(5).AsConst(), matrix(8));
              matrix(8).At({0, 0}) += .01;
              EXPECT_THROW(rebase(matrix(8).AsConst()), ArrayError);
              physical.GradientInto(gp);
              for (std::size_t k = 0; k < count; ++k) {
                EXPECT_EQ(g.At({k}), gp.At({k}));
              }
              const auto evaluate = [&](auto step, auto gradient) {
                physical.RotateInto(step, block(0));
                const double value = make_physical();
                physical.GradientAtInto(reference.Frame(), step,
                                        block(3).AsConst(), gradient);
                return value;
              };
              const auto resources = AcquireDefaultResources();
              const auto allocations = resources->Stats().allocations;
              const auto local_allocations = budget.Stats().allocations;
              double gradient_abs = 0, gradient_error = 0, gradient_norm = 0;
              (void)evaluate(x.AsConst(), g);
              constexpr double kStep = 1e-5;
              for (std::size_t k = 0; k < count; ++k) {
                for (const C unit : {C(1), C(0, 1)}) {
                  CopyInto(x.AsConst(), plus);
                  CopyInto(x.AsConst(), minus);
                  plus.At({k}) += kStep * unit;
                  minus.At({k}) -= kStep * unit;
                  const auto ep = evaluate(plus.AsConst(), gp),
                             em = evaluate(minus.AsConst(), gm);
                  const double fd = (ep - em) / (2 * kStep);
                  const double error =
                      std::abs(std::real(std::conj(unit) * g.At({k})) - fd);
                  gradient_abs = std::max(gradient_abs, error);
                  gradient_error += error * error;
                  gradient_norm += fd * fd;
                  EXPECT_NEAR(error, 0, 1e-7);
                }
              }
              physical.ApplyInto(v.AsConst(), hv, response);
              CopyInto(v.AsConst(), plus, C(kStep));
              CopyInto(v.AsConst(), minus, C(-kStep));
              (void)evaluate(plus.AsConst(), gp);
              (void)evaluate(minus.AsConst(), gm);
              double hessian_abs = 0, hessian_error = 0, hessian_norm = 0;
              for (std::size_t k = 0; k < count; ++k) {
                const auto fd = (gp.At({k}) - gm.At({k})) / (2 * kStep);
                const double error = std::abs(hv.At({k}) - fd);
                hessian_abs = std::max(hessian_abs, error);
                hessian_error += error * error;
                hessian_norm += std::norm(fd);
                EXPECT_NEAR(error, 0, 1e-7);
              }
              physical.OrbitalDiagonalInto(
                  NDArray<double, 1>(gaps.Span(), {count}));
              const auto diagonal = [&](std::size_t p) {
                C value{};
                for (std::size_t i = 0; i < n; ++i) {
                  for (std::size_t j = 0; j < n; ++j) {
                    value += std::conj(matrix(5).At({i, p})) *
                             matrix(7).At({i, j}) * matrix(5).At({j, p});
                  }
                }
                return std::real(value);
              };
              std::size_t k = 0;
              for (std::size_t p = 0; p < n; p += 2) {
                for (std::size_t q = p + 2; q < n; q += 2) {
                  if (!orbitals.SOSCFActive(reference.Report().rank, p) ||
                      !orbitals.SOSCFActive(reference.Report().rank, q)) {
                    continue;
                  }
                  const auto weight =
                      reference.Occupations()[p] - reference.Occupations()[q];
                  if (weight == 0) {
                    continue;
                  }
                  EXPECT_NEAR(gaps.Span()[k++],
                              2 * weight *
                                  (diagonal(q) + diagonal(q + 1) - diagonal(p) -
                                   diagonal(p + 1)),
                              1e-10);
                  EXPECT_NEAR(gaps.Span()[k++],
                              2 * weight *
                                  (diagonal(q) + diagonal(q + 1) - diagonal(p) -
                                   diagonal(p + 1)),
                              1e-10);
                }
              }
              EXPECT_EQ(k, count);
              if (reference.Frame().layout == AOFrameLayout::kRkb) {
                for (std::size_t i = 0; i < n; ++i) {
                  for (std::size_t j = 0; j < reference.Report().rank / 2;
                       ++j) {
                    EXPECT_EQ(matrix(0).At({i, j}), matrix(5).At({i, j}));
                  }
                }
              }
              const auto order = orbitals.KramersOrder();
              for (std::size_t p = 0; p < n; p += 2) {
                for (std::size_t i = 0; i < n / 2; ++i) {
                  EXPECT_NEAR(
                      std::abs(matrix(0).At({order[i], p + 1}) +
                               std::conj(matrix(0).At({order[n / 2 + i], p}))),
                      0, 1e-10);
                  EXPECT_NEAR(std::abs(matrix(0).At({order[n / 2 + i], p + 1}) -
                                       std::conj(matrix(0).At({order[i], p}))),
                              0, 1e-10);
                }
              }
              EXPECT_EQ(budget.Stats().allocations, local_allocations);
              EXPECT_EQ(resources->Stats().allocations, allocations);
              const auto used = physical.Bytes();
              EXPECT_THROW(
                  (SCFResponseWorkspace<C, SCFKramersOrbitalChart>(
                      reference, orbitals, budget.GetAllocator(), used - 1)),
                  ArrayError);
              SCFResponseWorkspace<C, SCFKramersOrbitalChart> exact(
                  reference, orbitals, budget.GetAllocator(), used);
              EXPECT_EQ(exact.Bytes(), used);
              msg::println(
                  "KRPhysical n={} coordinates={} gradient_abs={:.9e} "
                  "gradient_norm={:.9e} hessian_abs={:.9e} hessian_norm={:.9e} "
                  "bytes={}",
                  n, count, gradient_abs,
                  std::sqrt(gradient_error) /
                      std::max(1., std::sqrt(gradient_norm)),
                  hessian_abs,
                  std::sqrt(hessian_error) /
                      std::max(1., std::sqrt(hessian_norm)),
                  used);
              return 0;
            });
      },
      kMaxAllocation, hamiltonian);
  return initial;
}

template <class Hamiltonian>
void CheckKramersSecondOrder(const Mole& mol, const Hamiltonian& hamiltonian) {
  using C = std::complex<double>;
  KRHF method(mol);
  SCFOptions options;
  options.max_cycles = 128;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  method.WithBackend(GtoBackend::kLibcint)
      .WithOptions(options)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto original = method.Run(hamiltonian);
  EXPECT_TRUE(original.Report().converged);
  const auto saved = original.Density().At({0, 0});
  const auto initial =
      CheckKramersPhysicalResponse(method, original, hamiltonian);
  const auto n = original.Frame().dimension;
  const std::array densities{DensityView<C>{
      original.Frame(), NDArray<const C, 2>(initial.Span(), {n, n}),
      DensitySymmetry::kHermitian}};
  SCFAH ah;
  ah.options.start_gradient = 1e6;
  SCFCIAH ciah;
  ciah.options.start_gradient = 1e6;
  const auto check = [&](const auto& optimizer) {
    method.WithInitialDensity(densities, hamiltonian);
    const auto result = method.RunWithOptimizer(optimizer, hamiltonian);
    EXPECT_TRUE(result.Report().converged);
    EXPECT_GT(result.Report().newton_trials, 0U);
    EXPECT_NEAR(result.Report().energy, original.Report().energy, 1e-8);
    EXPECT_LT(result.Report().orthogonality_error, 1e-9);
    EXPECT_EQ(original.Density().At({0, 0}), saved);
    msg::println(
        "KRSolve n={} E={:.14f} steps={} trials={} fallback={} Fock={} Hv={}",
        n, result.Report().energy, result.Report().newton_steps,
        result.Report().newton_trials, result.Report().newton_fallbacks,
        result.Report().exact_fock_calls, result.Report().newton_hessian_calls);
  };
  check(ah);
  check(ciah);
  check(SCFTRAH{});
  const auto latest = method.LatestResult();
  const auto analysis = method.Stability(SCFStabilityOptions{}, hamiltonian);
  EXPECT_EQ(analysis.step.stability.status,
            SCFStabilityStatus::kNoInstabilityFound);
  SCFStableOPTOptions stable;
  stable.max_cycles = 0;
  const auto optimized = method.StableOPT(stable, hamiltonian);
  EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_EQ(optimized.cycles, 0U);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            latest.Density().StorageBegin());
  EXPECT_EQ(original.Density().At({0, 0}), saved);
  SCFStabilityOptions unsupported;
  unsupported.channel = SCFStabilityChannel::kUHFSpinMixing;
  EXPECT_THROW(method.Stability(unsupported, hamiltonian), ArrayError);
  EXPECT_THROW(method.WithResponse(
                   original, [](auto&&, std::size_t) { return 0; },
                   original.Bytes() - 1, hamiltonian),
               ArrayError);
  method.WithInitialDensity(densities, hamiltonian);
  const auto kdiis = method.RunWithOptimizer(SCFKDIIS{}, hamiltonian);
  EXPECT_TRUE(kdiis.Report().converged);
  EXPECT_GT(kdiis.Report().kdiis_steps, 0U);
  EXPECT_NEAR(kdiis.Report().energy, original.Report().energy, 1e-8);
  EXPECT_LT(kdiis.Report().orthogonality_error, 1e-9);
  SOSCFOptions soscf;
  soscf.start_gradient = 1e6;
  method.WithInitialDensity(densities, hamiltonian).WithSOSCF(soscf);
  const auto bfgs = method.Run(hamiltonian);
  EXPECT_TRUE(bfgs.Report().converged);
  EXPECT_GT(bfgs.Report().soscf_steps, 0U);
  EXPECT_NEAR(bfgs.Report().energy, original.Report().energy, 1e-8);
  EXPECT_LT(bfgs.Report().orthogonality_error, 1e-9);
  EXPECT_EQ(original.Density().At({0, 0}), saved);
  method.WithOptions(options);
  msg::println("KR first-order n={} KDIIS={} SOSCF={} E_k={:.14f} E_s={:.14f}",
               n, kdiis.Report().kdiis_steps, bfgs.Report().soscf_steps,
               kdiis.Report().energy, bfgs.Report().energy);
  EXPECT_THROW(method.WithResponse(
                   original, [](auto&&, std::size_t) { return 0; },
                   kMaxAllocation, X2C1e{}),
               ArrayError);
}

TEST(HF,
     KramersSharedPhysicalResponseAndSecondOrderPreserveTwoAndFourComponents) {
  for (const bool finite : {false, true}) {
    const auto spec = Mole::Create()
                          .Atom("H", 0, 0, 0)
                          .Atom("H", 0, 0, .74)
                          .Basis("sto-3g", 0)
                          .MaxMemory(64);
    const auto mol = finite ? spec.Nucleus(0, NuclearModel::kGaussian, 1e6)
                                  .Nucleus(1, NuclearModel::kGaussian, 1e6)
                                  .Build()
                            : spec.Build();
    SCOPED_TRACE(finite);
    CheckKramersSecondOrder(mol,
                            X2C1e<X2COneBodyOptions{.uncontract = false}>{});
    CheckKramersSecondOrder(mol, DiracHamiltonian<>{});
    CheckKramersSecondOrder(
        mol, DiracHamiltonian<DiracOptions{.interaction =
                                               DiracInteraction::kGaunt}>{});
    CheckKramersSecondOrder(
        mol, DiracHamiltonian<DiracOptions{.interaction =
                                               DiracInteraction::kBreit}>{});
  }
}
}  // namespace autoqc
namespace autoqc {
TEST(HF, KramersStableOPTEscapesInternalSaddleAndPreservesSnapshots) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 1.5, 0, 0)
                       .Atom("H", 0, 1.5, 0)
                       .Atom("H", 1.5, 1.5, 0)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  // The existing PySCF 2.14 square-H4 seed; l=0 spinors have two
  // identical spatial density blocks, each with half the RHF population.
  const std::array<double, 16> spatial{
      1.41117439873706,    .39862961665218566, .22212541209493264,
      -.79041936998994666, .39862961665218566, .31745278290604395,
      .30330224584106918,  .22212541209492884, .22212541209493264,
      .30330224584106918,  .31745278290604356, .39862961665218255,
      -.79041936998994666, .22212541209492884, .39862961665218255,
      1.4111743987370666};
  std::array<C, 64> input{};
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      for (std::size_t spin = 0; spin < 2; ++spin) {
        input[(2 * i + spin) * 8 + 2 * j + spin] = .5 * spatial[4 * i + j];
      }
    }
  }
  KRHF method(mol);
  const X2C1e<X2COneBodyOptions{.uncontract = false}> h;
  const std::array initial{DensityView<C>{method.Frame(h),
                                          NDArray<const C, 2>(input, {8, 8}),
                                          DensitySymmetry::kHermitian}};
  SCFOptions options;
  options.max_cycles = 128;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  method.WithBackend(GtoBackend::kLibcint)
      .WithOptions(options)
      .WithInitialDensity(initial, h);
  const auto reference = method.Run(h);
  ASSERT_TRUE(reference.Report().converged);
  SCFStabilityOptions search;
  search.eigen.nroots = 4;
  search.eigen.block_size = search.eigen.max_subspace = 16;
  (void)CheckKramersPhysicalResponse(method, reference, h);
  const auto analysis = method.Stability(search, h);
  msg::println("KRSaddle E={:.14f} root={:.12e} status={}",
               reference.Report().energy, analysis.step.stability.root.value,
               static_cast<int>(analysis.step.stability.status));
  ASSERT_EQ(analysis.step.stability.status, SCFStabilityStatus::kUnstable);
  EXPECT_TRUE(analysis.step.stability.root.verified);
  EXPECT_TRUE(analysis.step.accepted);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
  SCFStableOPTOptions opt;
  opt.stability = search;
  opt.max_cycles = 0;
  const auto exhausted = method.StableOPT(opt, h);
  EXPECT_EQ(exhausted.status, SCFStableOPTStatus::kIterationLimit);
  EXPECT_EQ(exhausted.cycles, 0U);
  opt.max_cycles = 4;
  auto reject = opt;
  reject.step.max_step = reject.step.minimum_step = 1000;
  reject.step.max_trials = 1;
  const auto rejected = method.StableOPT(reject, h);
  EXPECT_EQ(rejected.status, SCFStableOPTStatus::kStepRejected);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
  const auto saved = reference.Density().At({0, 0});
  const auto optimized = method.StableOPT(opt, h);
  msg::println("KRStableOPT status={} cycles={} E={:.14f} root={:.12e}",
               static_cast<int>(optimized.status), optimized.cycles,
               optimized.result.Report().energy,
               optimized.stability.root.value);
  msg::println(
      "KRRestart conv={} E={:.14f} grad={:.6e} iter={} steps={} trials={} "
      "fallback={} Fock={}",
      optimized.last_scf.converged, optimized.last_scf.energy,
      optimized.last_scf.gradient_norm, optimized.last_scf.iterations,
      optimized.last_scf.newton_steps, optimized.last_scf.newton_trials,
      optimized.last_scf.newton_fallbacks, optimized.last_scf.exact_fock_calls);
  EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_GT(optimized.cycles, 0U);
  EXPECT_LT(optimized.result.Report().energy, reference.Report().energy - .05);
  EXPECT_TRUE(optimized.result.Report().converged);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            optimized.result.Density().StorageBegin());
  EXPECT_EQ(reference.Density().At({0, 0}), saved);
}
}  // namespace autoqc

#endif

namespace autoqc {
struct KramersStepsOrbitalsForTest : SCFIndependentOrbitals {
  using OrbitalChart = SCFKramersOrbitalChart;
  std::span<const std::size_t> order;
  std::size_t first_active;
  std::span<const std::size_t> KramersOrder() const {
    return order;
  }
  bool SOSCFActive(std::size_t rank, std::size_t i) const {
    return i >= first_active && i < rank;
  }
};

TEST(HF, KramersKDIISUsesTheFullQuaternionExponentialWithoutAllocation) {
  using C = std::complex<double>;
  for (const std::size_t n : {2U, 8U, 12U}) {
    SCOPED_TRACE(n);
    const std::size_t first = n == 12 ? 6 : 0;
    const std::size_t occupied = n == 2 ? n : (n == 8 ? 4 : 2);
    const AOFrame frame{{}, AoRepresentation::kSpinor, n};
    std::array<std::size_t, 12> order{};
    std::array<double, 12> weights{}, energies{}, occupations{};
    std::array<C, 144> overlap{}, hcore{}, coefficients{}, density{}, fock{},
        effective{}, generator{}, eigenvectors{}, expected{};
    for (std::size_t i = 0; i < n; ++i) {
      order[i] = (i + 3) % n;
    }
    const auto row = [&](std::size_t i) {
      return order[(i % 2) * (n / 2) + i / 2];
    };
    for (std::size_t i = 0; i < n; ++i) {
      const auto pair = i / 2;
      const auto spatial_index = static_cast<double>(pair);
      weights[i] = 1 + .2 * spatial_index;
      occupations[i] = static_cast<double>(i >= first && i < first + occupied);
      energies[i] = -2 + spatial_index;
      overlap[row(i) * n + row(i)] = weights[i];
      coefficients[row(i) * n + i] = 1 / std::sqrt(weights[i]);
      fock[row(i) * n + row(i)] = weights[i] * energies[i];
    }
    double norm = 0;
    for (std::size_t p = first; p < first + occupied; p += 2) {
      for (std::size_t q = first + occupied; q < n; q += 2) {
        const C a{.004 * static_cast<double>(p + q + 1),
                  .003 * static_cast<double>(q - p)},
            b{-.003 * static_cast<double>(p + 1),
              .002 * static_cast<double>(q + 2)};
        const std::array values{a, -std::conj(b), b, std::conj(a)};
        for (std::size_t s = 0; s < 2; ++s) {
          for (std::size_t t = 0; t < 2; ++t) {
            const auto i = q + s, j = p + t;
            const auto z = values[2 * s + t];
            fock[row(i) * n + row(j)] = z * std::sqrt(weights[i] * weights[j]);
            fock[row(j) * n + row(i)] = std::conj(fock[row(i) * n + row(j)]);
            generator[i * n + j] = -z / (energies[i] - energies[j]);
            generator[j * n + i] = -std::conj(generator[i * n + j]);
          }
        }
        norm = std::hypot(norm, 4 * std::abs(a));
        norm = std::hypot(norm, 4 * std::abs(b));
      }
    }
    // Independent spectral exponential of i*K, in LAPACK column-major order.
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        eigenvectors[i + j * n] = C{0, 1} * generator[i * n + j];
      }
    }
    std::array<double, 12> eigenvalues{};
    std::array<double, 36> real_work{};
    std::array<C, 36> work{};
    ASSERT_EQ(LapackEigh(int(n), eigenvectors.data(), eigenvalues.data(),
                         work.data(), int(work.size()), real_work.data()),
              0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        C u{};
        for (std::size_t k = 0; k < n; ++k) {
          u += eigenvectors[i + k * n] * std::exp(C{0, -eigenvalues[k]}) *
               std::conj(eigenvectors[j + k * n]);
        }
        expected[row(i) * n + j] = u / std::sqrt(weights[i]);
      }
    }
    const auto square = n * n;
    const SCFStateView<C> state{frame,
                                1,
                                std::span(density).first(square),
                                std::span(fock).first(square),
                                std::span(coefficients).first(square),
                                std::span(energies).first(n),
                                std::span(occupations).first(n)};
    const SCFProblemView<C> problem{frame,
                                    {std::span(overlap).first(square), {n, n}},
                                    {std::span(hcore).first(square), {n, n}},
                                    0};
    const KramersStepsOrbitalsForTest orbitals{
        {}, std::span(order).first(n), first};
    BudgetAllocator budget(SystemAllocator());
    SCFKDIISWorkspace<C, SCFKramersOrbitalChart> steps(state, n, orbitals,
                                                       budget.GetAllocator());
    EXPECT_EQ(steps.Bytes(), sizeof(steps) + budget.Stats().live_bytes);
    const auto live = budget.Stats().live_bytes;
    EXPECT_THROW(
        (SCFKDIISWorkspace<C, SCFKramersOrbitalChart>(
            state, n, orbitals, budget.GetAllocator(), {}, steps.Bytes() - 1)),
        ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, live);
    steps.Validate(problem, state, orbitals, SCFOptions{});
    const auto allocations = budget.Stats().allocations;
    SCFReport report;
    std::size_t calls = 0;
    const auto update_density = [&](std::size_t) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          C value{};
          for (std::size_t k = 0; k < n; ++k) {
            value += coefficients[i * n + k] * occupations[k] *
                     std::conj(coefficients[j * n + k]);
          }
          density[i * n + j] = value;
        }
      }
    };
    EXPECT_EQ(steps.TryStep(
                  state, std::span(effective).first(square), n, orbitals,
                  [&](auto, auto) { ++calls; }, update_density,
                  [] { return 0.; }, report, 1e-9, nullptr),
              n != 2);
    EXPECT_EQ(calls, std::size_t(n != 2));
    EXPECT_EQ(report.kdiis_steps, std::size_t(n != 2));
    EXPECT_EQ(report.orbital_diagonalizations, 0U);
    EXPECT_NEAR(report.kdiis_gradient_norm, norm, 2e-15);
    for (std::size_t i = 0; i < square; ++i) {
      EXPECT_NEAR(std::abs(coefficients[i] - expected[i]), 0, 3e-14);
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        C dot{};
        for (std::size_t k = 0; k < n; ++k) {
          dot += std::conj(coefficients[row(k) * n + i]) * weights[k] *
                 coefficients[row(k) * n + j];
        }
        EXPECT_NEAR(std::abs(dot - double(i == j)), 0, 3e-14);
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
    SCFKramersOrbitalChart chart(
        NDArray<const double, 2>(std::span(occupations).first(n), {1, n}),
        std::span(order).first(n), budget.GetAllocator());
    EXPECT_NO_THROW(chart.ValidateBase(state.Coefficients(0).AsConst()));

    // SOSCF uses the same tied coordinates, but its fixed product chart.
    const auto restore_base = [&] {
      std::ranges::fill(coefficients, C{});
      for (std::size_t i = 0; i < n; ++i) {
        coefficients[row(i) * n + i] = 1 / std::sqrt(weights[i]);
      }
      update_density(0);
    };
    restore_base();
    const auto base = coefficients;
    const auto original_fock = fock;
    const auto physical_energy = [&] {
      double value = 0;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          value += std::real(density[i * n + j] * fock[j * n + i]);
        }
      }
      return value;
    };
    const auto base_energy = physical_energy();
    SOSCFOptions options;
    options.start_gradient = 10;
    options.line_search_steps = 2;
    const auto before_soscf = budget.Stats().live_bytes;
    SCFSOSCFWorkspace<C, SCFKramersOrbitalChart> soscf(
        n, 1, budget.GetAllocator(), options, orbitals);
    EXPECT_EQ(soscf.Bytes(),
              sizeof(soscf) + budget.Stats().live_bytes - before_soscf);
    const auto soscf_live = budget.Stats().live_bytes;
    EXPECT_THROW(
        (SCFSOSCFWorkspace<C, SCFKramersOrbitalChart>(
            n, 1, budget.GetAllocator(), options, orbitals, soscf.Bytes() - 1)),
        ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, soscf_live);
    const auto soscf_allocations = budget.Stats().allocations;
    for (const bool reject : {false, true}) {
      restore_base();
      const auto base_density = density;
      effective = fock;
      soscf.Reset();
      SCFReport r;
      r.gradient_norm = 1;
      r.energy = reject ? -100 : base_energy;
      EXPECT_EQ(soscf.TryStep(
                    state, std::span(effective).first(square), n, orbitals,
                    [](auto current, auto out) {
                      std::ranges::copy(current.fock, out.begin());
                    },
                    update_density,
                    [&] { return reject ? 100. : physical_energy(); }, r, 1e-9),
                n != 2 && !reject);
      if (n != 2 && !reject) {
        EXPECT_GT(r.soscf_steps, 0U);
        EXPECT_LT(physical_energy(), base_energy);
      } else {
        EXPECT_EQ(coefficients, base);
        EXPECT_EQ(density, base_density);
        EXPECT_EQ(fock, original_fock);
        EXPECT_EQ(effective, fock);
      }
      EXPECT_NO_THROW(chart.ValidateBase(state.Coefficients(0).AsConst()));
      EXPECT_EQ(budget.Stats().allocations, soscf_allocations);
    }
    const auto saved = coefficients;
    if (n != 2) {
      occupations[first] = 0;
      EXPECT_THROW(steps.TryStep(
                       state, std::span(effective).first(square), n, orbitals,
                       [](auto, auto) {}, [](auto) {}, [] { return 0.; },
                       report, 1e-9, nullptr),
                   ArrayError);
      EXPECT_EQ(coefficients, saved);
      occupations[first] = 1;
    }
  }
}
}  // namespace autoqc

namespace autoqc {
template <class Target, class Hamiltonian>
void CheckKramersRelease(const Mole& molecule, const Hamiltonian& hamiltonian,
                         double distance) {
  using C = std::complex<double>;
  SCFOptions controls;
  controls.max_cycles = 128;
  controls.energy_tolerance = 1e-12;
  controls.gradient_tolerance = controls.density_tolerance = 1e-9;
  KRHF source(molecule);
  Target target(molecule);
  source.WithBackend(GtoBackend::kLibcint)
      .WithOptions(controls)
      .WithInitialGuess(InitialGuessKind::kCore);
  target.WithBackend(GtoBackend::kLibcint)
      .WithOptions(controls)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = source.Run(hamiltonian);
  ASSERT_TRUE(reference.Report().converged);
  const auto saved = reference.Density().At({0, 0});
  const auto original = reference.Density().StorageBegin();
  const auto embedded = target.EmbedReference(source, reference, hamiltonian);
  EXPECT_EQ(embedded.Frame(), reference.Frame());
  EXPECT_NE(embedded.Identity(), reference.Identity());
  EXPECT_EQ(embedded.Report().rank, reference.Report().rank);
  EXPECT_NE(embedded.Density().StorageBegin(), original);
  for (const auto& matrices :
       {std::array{embedded.Overlap(), reference.Overlap()},
        std::array{embedded.Hcore(), reference.Hcore()},
        std::array{embedded.Density(), reference.Density()},
        std::array{embedded.Fock(), reference.Fock()},
        std::array{embedded.Coefficients(), reference.Coefficients()}}) {
    EXPECT_TRUE(
        std::ranges::equal(matrices[0].Storage(), matrices[1].Storage()));
  }
  EXPECT_TRUE(
      std::ranges::equal(embedded.Occupations(), reference.Occupations()));
  EXPECT_TRUE(std::ranges::equal(embedded.Energies(), reference.Energies()));
  EXPECT_THROW(target.LatestResult(), ArrayError);
  const auto restricted = source.Stability(SCFStabilityOptions{}, hamiltonian);
  EXPECT_EQ(restricted.step.stability.status,
            SCFStabilityStatus::kNoInstabilityFound);
  const auto released =
      source.Stability(target, SCFStabilityOptions{}, hamiltonian);
  EXPECT_EQ(released.reference.Identity(), embedded.Identity());
  const auto expected = distance > 1 ? SCFStabilityStatus::kUnstable
                                     : SCFStabilityStatus::kNoInstabilityFound;
  EXPECT_EQ(released.step.stability.status, expected);
  EXPECT_EQ(source.LatestResult().Density().StorageBegin(), original);
  EXPECT_THROW(target.LatestResult(), ArrayError);
  if (distance > 1) {
    EXPECT_TRUE(released.step.accepted);
    EXPECT_LT(released.step.energy, reference.Report().energy);
    // Independent occupied-column density verifies that the sea stays empty.
    const auto n = reference.Frame().dimension;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        C density{};
        for (std::size_t k = 0; k < reference.Report().rank; ++k) {
          density += released.coefficients.Span()[i * n + k] *
                     reference.Occupations()[k] *
                     std::conj(released.coefficients.Span()[j * n + k]);
        }
        EXPECT_NEAR(std::abs(density - released.Density().matrix.At({i, j})), 0,
                    2e-13);
      }
    }
    if constexpr (std::derived_from<Target, RkbSCFOrbitals>) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n / 2; ++j) {
          EXPECT_EQ(released.coefficients.Span()[i * n + j],
                    reference.Coefficients().At({i, j}));
        }
      }
    }
  }
  SCFStableOPTOptions options;
  options.max_cycles = 0;
  const auto diagnostic = source.StableOPT(target, options, hamiltonian);
  EXPECT_FALSE(diagnostic.changed_method);
  EXPECT_EQ(diagnostic.cycles, 0U);
  EXPECT_EQ(diagnostic.status, distance > 1
                                   ? SCFStableOPTStatus::kIterationLimit
                                   : SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_THROW(target.LatestResult(), ArrayError);
  options.max_cycles = 4;
  const auto optimized = source.StableOPT(target, options, hamiltonian);
  EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_EQ(optimized.changed_method, distance > 1);
  EXPECT_TRUE(optimized.result.Report().converged);
  EXPECT_LT(optimized.result.Report().gradient_norm, 1e-7);
  EXPECT_LT(optimized.result.Report().orthogonality_error, 1e-9);
  EXPECT_NEAR(optimized.result.Report().electrons, 2, 1e-9);
  if (distance > 1) {
    EXPECT_GT(optimized.cycles, 0U);
    EXPECT_LT(optimized.result.Report().energy, reference.Report().energy - .1);
    const auto latest = target.LatestResult().Density().StorageBegin();
    EXPECT_EQ(latest, optimized.result.Density().StorageBegin());
    // A diagnostic-only call must restore an already-published target result.
    options.max_cycles = 0;
    const auto repeated = source.StableOPT(target, options, hamiltonian);
    EXPECT_FALSE(repeated.changed_method);
    EXPECT_EQ(target.LatestResult().Density().StorageBegin(), latest);
  } else {
    EXPECT_EQ(optimized.cycles, 0U);
    EXPECT_THROW(target.LatestResult(), ArrayError);
  }
  SCFStabilityOptions wrong;
  wrong.channel = SCFStabilityChannel::kUHFSpinMixing;
  EXPECT_THROW(source.Stability(target, wrong, hamiltonian), ArrayError);
  options.stability = wrong;
  EXPECT_THROW(source.StableOPT(target, options, hamiltonian), ArrayError);
  EXPECT_EQ(reference.Density().At({0, 0}), saved);
  EXPECT_EQ(source.LatestResult().Density().StorageBegin(), original);
  msg::println(
      "KRRelease n={} R={} E_ref={:.14f} root={:.12g} E_opt={:.14f} cycles={}",
      reference.Frame().dimension, distance, reference.Report().energy,
      released.step.stability.root.value, optimized.result.Report().energy,
      optimized.cycles);
}

TEST(HF, KramersReleaseFindsBrokenSymmetryInNativeAndElectronicRkbSpaces) {
  for (const bool finite : {false, true}) {
    for (const double distance : {.74, 2.5}) {
      const auto spec = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, distance)
                            .Basis("sto-3g", 0)
                            .MaxMemory(64);
      const auto mol = finite ? spec.Nucleus(0, NuclearModel::kGaussian, 1e6)
                                    .Nucleus(1, NuclearModel::kGaussian, 1e6)
                                    .Build()
                              : spec.Build();
      SCOPED_TRACE(finite);
      SCOPED_TRACE(distance);
      CheckKramersRelease<X2CHF>(
          mol, X2C1e<X2COneBodyOptions{.uncontract = false}>{}, distance);
      CheckKramersRelease<DHF<>>(mol, DiracHamiltonian<>{}, distance);
      constexpr DiracOptions gaunt{.interaction = DiracInteraction::kGaunt};
      constexpr DiracOptions breit{.interaction = DiracInteraction::kBreit};
      CheckKramersRelease<DHF<gaunt>>(mol, DiracHamiltonian<gaunt>{}, distance);
      CheckKramersRelease<DHF<breit>>(mol, DiracHamiltonian<breit>{}, distance);
    }
  }
}

TEST(HF, KramersReleaseValidatesPhysicsBudgetsAndOwnsTheCopiedReference) {
  const auto make = [](std::size_t memory = 64, double distance = .74) {
    return Mole::Create()
        .Atom("H", 0, 0, 0)
        .Atom("H", 0, 0, distance)
        .Basis("sto-3g", 0)
        .MaxMemory(memory)
        .Build();
  };
  const auto mol = make();
  const X2C1e<X2COneBodyOptions{.uncontract = false}> h;
  KRHF source(mol);
  source.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = source.Run(h);
  X2CHF target(mol), wrong(make(64, 1.));
  EXPECT_THROW(target.EmbedReference(source, reference, X2C1e<>{}), ArrayError);
  EXPECT_THROW(wrong.EmbedReference(source, reference, h), ArrayError);
  const auto limited = make(1);
  X2CHF tiny(limited);
  const auto owner = limited.ResourceOwner();
  auto held = AllocateSolverBuffer<std::byte>(limited.GetAllocator(),
                                              owner->AvailableBytes() - 1024);
  const auto remaining = owner->AvailableBytes();
  EXPECT_THROW(tiny.EmbedReference(source, reference, h), std::bad_alloc);
  EXPECT_EQ(owner->AvailableBytes(), remaining);
  EXPECT_THROW(tiny.LatestResult(), ArrayError);
  held = {};
  EXPECT_NO_THROW(tiny.EmbedReference(source, reference, h));
  const auto four = source.Run(DiracHamiltonian<>{});
  DHF<> dhf(mol);
  EXPECT_THROW(target.EmbedReference(source, four, DiracHamiltonian<>{}),
               ArrayError);
  EXPECT_THROW(
      dhf.EmbedReference(source, four,
                         DiracHamiltonian<DiracOptions{
                             .interaction = DiracInteraction::kGaunt}>{}),
      ArrayError);
  const DiracHamiltonian<DiracOptions{.interaction = DiracInteraction::kGaunt}>
      gaunt;
  const auto gaunt_reference = source.Run(gaunt);
  EXPECT_THROW(dhf.EmbedReference(source, gaunt_reference, gaunt), ArrayError);
  constexpr DiracOptions omitted{.with_ssss = false};
  const DiracHamiltonian<omitted> omit;
  const auto omitted_reference = source.Run(omit);
  DHF<omitted> corrected(mol);
  corrected.WithVisscherCorrection();
  EXPECT_THROW(corrected.EmbedReference(source, omitted_reference, omit),
               ArrayError);
  const auto copy = [&] {
    const auto local = make();
    KRHF local_source(local);
    X2CHF local_target(local);
    local_source.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    return local_target.EmbedReference(local_source, local_source.Run(h), h);
  }();
  EXPECT_TRUE(copy.Report().converged);
  EXPECT_NEAR(copy.Report().energy, reference.Report().energy, 1e-10);
  EXPECT_NEAR(copy.Density().At({0, 0}).imag(), 0, 1e-12);
}
}  // namespace autoqc

namespace autoqc {
struct InitialSpinDensityJKForTest {
  JKWorkspace<double, std::complex<double>>& workspace;
  std::span<std::complex<double>> first;
  std::size_t& calls;
  JKReport Compute(std::span<const DensityView<std::complex<double>>> densities,
                   std::span<const JKOutput<std::complex<double>>> output,
                   bool j, bool k, GtoWrite write) {
    if (calls++ == 0) {
      const auto n = densities[0].frame.dimension;
      for (std::size_t block = 0; block < 4; ++block) {
        for (std::size_t p = 0; p < n; ++p) {
          for (std::size_t q = 0; q < n; ++q) {
            first[(block / 2 * n + p) * 2 * n + (block % 2 * n + q)] =
                densities[block].matrix.At({p, q});
          }
        }
      }
    }
    return workspace.Compute(densities, output, j, k, write);
  }
};

#if defined(AUTOQC_USE_ZQUATEV)
TEST(HF, InitialDensityRetainsFrameAcrossHamiltonianAndGuessChanges) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(16)
                       .Build();
  constexpr DiracOptions slow{.light_speed = 90};
  constexpr DiracOptions magnetic{.light_speed = 90,
                                  .interaction = DiracInteraction::kGaunt};
  const DiracHamiltonian<slow> h90;
  const DiracHamiltonian<> standard;
  SCFOptions once;
  once.max_cycles = 1;
  const auto source = DHF<slow>(mol)
                          .WithBackend(GtoBackend::kLibcint)
                          .WithOptions(once)
                          .WithInitialGuess(InitialGuessKind::kCore)
                          .Run();
  KRHF method(mol);
  method.WithBackend(GtoBackend::kLibcint).WithOptions(once);
  ASSERT_EQ(method.Frame(h90).dimension, method.Frame(standard).dimension);
  ASSERT_NE(method.Frame(h90), method.Frame(standard));
  method.WithInitialGuess(source, h90);
  const auto retained = method.Run(h90);
  const auto saved = retained.Density().At({0, 0});
  std::size_t preparations = 0;
  const auto stop = [&](const Mole&, GtoRequest, JKAlgorithm,
                        auto&&...) -> SCFReport {
    ++preparations;
    throw ArrayError(ArrayErrorCode::kBackend);
  };
  const auto expect_rejection = [&](auto&& run) {
    preparations = 0;
    const auto available = method.Molecule().ResourceOwner()->AvailableBytes();
    try {
      run();
      ADD_FAILURE() << "wrong initial-density frame was accepted";
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), ArrayErrorCode::kLayout);
    }
    EXPECT_EQ(preparations, 0U);
    EXPECT_EQ(method.Molecule().ResourceOwner()->AvailableBytes(), available);
    EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
              retained.Density().StorageBegin());
    EXPECT_EQ(retained.Density().At({0, 0}), saved);
  };
  expect_rejection([&] { method.RunWithJK(stop, standard); });
  const std::array density{DensityView<C>{source.Frame(), source.Density(),
                                          DensitySymmetry::kHermitian}};
  method.WithInitialDensity(density, h90);
  expect_rejection([&] { method.RunWithJK(stop, standard); });
  EXPECT_THROW(method.WithInitialDensity(density, standard), ArrayError);
  expect_rejection([&] { method.RunWithJK(stop, standard); });
  // Initial guesses may cross Hamiltonians when their AO coordinates agree.
  preparations = 0;
  try {
    method.RunWithJK(stop, DiracHamiltonian<magnetic>{});
    ADD_FAILURE() << "sentinel preparation did not stop execution";
  } catch (const ArrayError& error) {
    EXPECT_EQ(error.Code(), ArrayErrorCode::kBackend);
  }
  EXPECT_EQ(preparations, 1U);
  method.WithInitialGuess(InitialGuessKind::kCore);
  preparations = 0;
  try {
    method.RunWithJK(stop, standard);
    ADD_FAILURE() << "sentinel preparation did not stop execution";
  } catch (const ArrayError& error) {
    EXPECT_EQ(error.Code(), ArrayErrorCode::kBackend);
  }
  EXPECT_EQ(preparations, 1U);
  DHF<> unrestricted(mol);
  unrestricted.WithBackend(GtoBackend::kLibcint).WithOptions(once);
  unrestricted.WithInitialGuess(source, h90);
  expect_rejection([&] { unrestricted.RunWithJK(stop); });
  EXPECT_THROW(unrestricted.LatestResult(), ArrayError);
  // An explicit reprojection converts the RKB scale, rather than reusing bytes.
  unrestricted.WithInitialGuess(source);
  const auto converted = unrestricted.Run();
  EXPECT_EQ(converted.Frame(), unrestricted.Frame());
  EXPECT_NEAR(converted.Report().electrons, 2, 1e-10);
  EXPECT_LE(converted.Report().orthogonality_error, 1e-9);
}
#endif

TEST(HF, UnrestrictedInitialMixingPreservesMetricAndExplicitInputs) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 4)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(16)
                       .Build();
  SCFOptions once;
  once.max_cycles = 1;
  const auto check = [&](const auto& hamiltonian) {
    const auto plain = UHF(mol)
                           .WithBackend(GtoBackend::kLibcint)
                           .WithOptions(once)
                           .WithInitialGuess(InitialGuessKind::kCore)
                           .Run(hamiltonian);
    const auto mixed = UHF(mol)
                           .WithBackend(GtoBackend::kLibcint)
                           .WithOptions(once)
                           .WithInitialGuess(InitialGuessKind::kCore)
                           .WithInitialSpinMixing()
                           .Run(hamiltonian);
    EXPECT_FALSE(mixed.Report().converged);
    EXPECT_EQ(mixed.Identity(), plain.Identity());
    EXPECT_EQ(mixed.Report().exact_fock_calls, plain.Report().exact_fock_calls);
    EXPECT_EQ(mixed.Report().orbital_diagonalizations,
              plain.Report().orbital_diagonalizations);
    for (std::size_t h = 0; h < 2; ++h) {
      const double cosine = std::sqrt(.5), sine = h == 0 ? cosine : -cosine;
      const auto c = mixed.Coefficients(h), d = mixed.Density(h);
      double charge = 0;
      for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_NEAR(c.At({i, 0}),
                    cosine * plain.Coefficients(h).At({i, 0}) +
                        sine * plain.Coefficients(h).At({i, 1}),
                    1e-13);
        EXPECT_NEAR(c.At({i, 1}),
                    -sine * plain.Coefficients(h).At({i, 0}) +
                        cosine * plain.Coefficients(h).At({i, 1}),
                    1e-13);
        for (std::size_t j = 0; j < 2; ++j) {
          charge += d.At({i, j}) * mixed.Overlap().At({j, i});
          double metric = 0, projector = 0;
          for (std::size_t p = 0; p < 2; ++p) {
            for (std::size_t q = 0; q < 2; ++q) {
              const auto s = mixed.Overlap().At({p, q});
              metric += c.At({p, i}) * s * c.At({q, j});
              projector += d.At({i, p}) * s * d.At({q, j});
            }
          }
          EXPECT_NEAR(metric, double(i == j), 1e-12);
          EXPECT_NEAR(projector, d.At({i, j}), 1e-12);
        }
      }
      EXPECT_NEAR(charge, 1, 1e-12);
    }
    const std::array densities{
        DensityView<double>{plain.Frame(), plain.Density(0),
                            DensitySymmetry::kHermitian},
        DensityView<double>{plain.Frame(), plain.Density(1),
                            DensitySymmetry::kHermitian}};
    const auto supplied = UHF(mol)
                              .WithBackend(GtoBackend::kLibcint)
                              .WithOptions(once)
                              .WithInitialSpinMixing()
                              .WithInitialDensity(densities)
                              .Run(hamiltonian);
    const auto projected = UHF(mol)
                               .WithBackend(GtoBackend::kLibcint)
                               .WithOptions(once)
                               .WithInitialSpinMixing()
                               .WithInitialGuess(plain, hamiltonian)
                               .Run(hamiltonian);
    for (std::size_t h = 0; h < 2; ++h) {
      for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(supplied.Density(h).Read(i), plain.Density(h).Read(i));
        EXPECT_NEAR(projected.Density(h).Read(i), plain.Density(h).Read(i),
                    1e-12);
      }
    }
  };
  check(NonrelativisticOneBody{});
  check(SFX2C1e{});
  UHF method(mol);
  for (double bad : {-.1, std::numbers::pi / 4 + .01,
                     std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_THROW(method.WithInitialSpinMixing(bad), ArrayError);
  }
  const auto identity = method.Identity();
  method.WithInitialSpinMixing();
  EXPECT_EQ(method.Identity(), identity);
  EXPECT_THROW(method.WithSpin(2), ArrayError);
  EXPECT_EQ(method.Identity(), identity);
  method.WithInitialSpinMixing(0).WithSpin(2);
  EXPECT_THROW(method.WithInitialSpinMixing(), ArrayError);
  method.WithSpin(0).WithInitialSpinMixing();
  std::array<double, 8> density{}, fock{}, coefficients{1, 0, 0, 0, 1, 0, 0, 0};
  std::array<double, 4> energies{}, occupations{1, 0, 1, 0}, scratch{};
  const SCFStateView<double> state{method.Frame(), 2,        density,    fock,
                                   coefficients,   energies, occupations};
  const std::array filling{SCFOccupation{1, 0, 1}, SCFOccupation{1, 0, 1}};
  const auto saved = coefficients;
  std::size_t diagonals = 0;
  method.UpdateOrbitals(state, filling, 1, true,
                        NDArray<double, 2>(scratch, {2, 2}),
                        [&](auto) { ++diagonals; });
  EXPECT_EQ(coefficients, saved);
  EXPECT_EQ(diagonals, 2U);
}

TEST(HF, UnrestrictedInitialMixingFindsBrokenSpinHydrogenWithAtomDefault) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 4)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(16)
                       .Build();
  SCFOptions options;
  options.max_cycles = 128;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  const auto symmetric =
      UHF(mol).WithBackend(GtoBackend::kLibcint).WithOptions(options).Run();
  const auto disabled = UHF(mol)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithOptions(options)
                            .WithInitialSpinMixing(0)
                            .Run();
  ASSERT_TRUE(symmetric.Report().converged);
  EXPECT_EQ(disabled.Report().energy, symmetric.Report().energy);
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const auto result = UHF(mol)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithJK(algorithm)
                            .WithOptions(options)
                            .WithInitialSpinMixing()
                            .Run();
    ASSERT_TRUE(result.Report().converged);
    // PySCF2.14/rawsto-3g.0/H2(4Bohr)/atom+breaksym='mix'.
    EXPECT_NEAR(result.Report().energy, -.9358423283198214, 1e-9);
    EXPECT_LT(result.Report().energy, symmetric.Report().energy - .05);
    EXPECT_LE(result.Report().gradient_norm, options.gradient_tolerance);
    EXPECT_NEAR(result.Report().electrons, 2, 1e-10);
    EXPECT_LE(result.Report().orthogonality_error, 1e-10);
    EXPECT_EQ(result.Identity(), symmetric.Identity());
  }
}

TEST(HF, GeneralizedInitialSpinMixingPreservesTraceAndExplicitDensities) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g", 0)
                       .MaxMemory(32)
                       .Build();
  const auto frame = GHF::MakeFrame(mol.View());
  const auto n = frame.dimension, half = n / 2;
  const GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                           AoRepresentation::kSpherical};
  auto expected = MakeInitialGuess<C>(mol, frame, 1, request);
  auto first = AllocateSolverBuffer<C>(mol.GetAllocator(), n * n);
  std::size_t calls = 0;
  const auto prepare = [&](const Mole& owned, GtoRequest req,
                           JKAlgorithm algorithm, ExecutionContext& context,
                           std::size_t rhs, auto&& consume) {
    const JKPlan<double> plan(owned.View(), req, algorithm, GtoSymmetry::kS8,
                              owned.GetAllocator(), context);
    JKWorkspace<double, C> work(plan, rhs, owned.GetAllocator());
    InitialSpinDensityJKForTest provider{work, first.Span(), calls};
    return consume(plan.Frame(), provider);
  };
  GHF mf(mol);
  mf.WithBackend(GtoBackend::kLibcint);
  for (double strength : {.05, .2, 0.}) {
    calls = 0;
    mf.WithInitialSpinMixing(strength);
    if (strength == .2) {
      for (double bad : {-.1, 1.1, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW(mf.WithInitialSpinMixing(bad), ArrayError);
      }
    }
    const auto result = mf.RunWithJK(prepare);
    EXPECT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, -1.116714325062551, 1e-10);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        auto value = expected.Span()[i * n + j];
        if (i / half != j / half && i % half == j % half) {
          value = strength * expected.Span()[(i % half) * n + i % half];
        }
        EXPECT_NEAR(std::abs(first.Span()[i * n + j] - value), 0, 2e-14);
      }
    }
    // Spin-stacked S has zero off-diagonal spin blocks.
    C old_trace{}, new_trace{};
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        old_trace += expected.Span()[i * n + j] * result.Overlap().At({j, i});
        new_trace += first.Span()[i * n + j] * result.Overlap().At({j, i});
        EXPECT_NEAR(std::abs(first.Span()[i * n + j] -
                             std::conj(first.Span()[j * n + i])),
                    0, 1e-14);
      }
    }
    EXPECT_NEAR(std::abs(new_trace - old_trace), 0, 1e-14);
  }
  const auto original = mf.Run();
  const auto check_explicit = [&] {
    calls = 0;
    const auto next = mf.RunWithJK(prepare);
    EXPECT_TRUE(next.Report().converged);
    for (std::size_t i = 0; i < n * n; ++i) {
      EXPECT_NEAR(std::abs(first.Span()[i] - original.Density().Storage()[i]),
                  0, 2e-13);
    }
    EXPECT_EQ(next.Identity(), original.Identity());
  };
  mf.WithInitialSpinMixing(.5);
  const std::array input{
      DensityView<C>{frame, original.Density(), DensitySymmetry::kHermitian}};
  mf.WithInitialDensity(input);
  check_explicit();
  mf.WithInitialGuess(original);
  check_explicit();
}

TEST(HF, GeneralizedOxygenDefaultGuessReachesTheLowerUnrestrictedState) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("O", 0, 0, 2.28)
                       .Bohr()
                       .Basis("cc-pvdz", 1)
                       .MaxMemory(64)
                       .Build();
  SCFOptions options;
  options.max_cycles = 128;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-8;
  GHF mf(mol);
  mf.WithBackend(GtoBackend::kLibcint).WithOptions(options);
  const auto mixed = mf.Run();
  EXPECT_TRUE(mixed.Report().converged);
  // Independent PySCF2.14 with the same raw cc-pVDZ1 basis and geometry.
  EXPECT_NEAR(mixed.Report().energy, -149.62792807959661, 1e-9);
  EXPECT_LT(mixed.Report().gradient_norm, 1e-7);
  mf.WithInitialSpinMixing(0);
  const auto atomic = mf.Run();
  EXPECT_TRUE(atomic.Report().converged);
  EXPECT_NEAR(atomic.Report().energy, mixed.Report().energy, 1e-9);
  EXPECT_EQ(atomic.Identity(), mixed.Identity());
  // This higher unperturbed stationary state belongs to the explicit MINAO
  // starting density, not to the default spherical atomic density.
  mf.WithInitialGuess(InitialGuessKind::kMinao);
  const auto unperturbed = mf.Run();
  EXPECT_TRUE(unperturbed.Report().converged);
  EXPECT_NEAR(unperturbed.Report().energy, -149.5431072529126, 1e-9);
  EXPECT_EQ(unperturbed.Identity(), mixed.Identity());
  EXPECT_GT(unperturbed.Report().energy - mixed.Report().energy, .08);
}
TEST(HF, IndependentNuclearAndBasisCentersAcrossSpatialAndSpinorMethods) {
  for (bool finite : {false, true}) {
    auto spec = Mole::Create()
                    .Nucleus("H", 0, 0, 0)
                    .Nucleus("H", 0, 0, .74)
                    .GhostAtom("H", 0, 0, -.15)
                    .GhostAtom("H", 0, 0, .89)
                    .Basis("sto-3g", 0)
                    .MaxMemory(128);
    if (finite) {
      spec = spec.Nucleus(0, NuclearModel::kGaussian, 1e6)
                 .Nucleus(1, NuclearModel::kGaussian, 1e6);
    }
    const auto mol = spec.Build();
    const auto check = [&](auto& method, const auto&... h) {
      SCFOptions options;
      options.energy_tolerance = 1e-12;
      options.gradient_tolerance = options.density_tolerance = 1e-9;
      method.WithBackend(GtoBackend::kLibcint)
          .WithOptions(options)
          .WithInitialGuess(InitialGuessKind::kCore);
      double first = 0;
      for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
        method.WithJK(algorithm);
        const auto result = method.Run(h...);
        EXPECT_TRUE(result.Report().converged);
        EXPECT_NEAR(result.Report().electrons, 2., 1e-9);
        EXPECT_LT(result.Report().gradient_norm, 1e-7);
        EXPECT_LT(result.Report().orthogonality_error, 1e-9);
        if (algorithm == JKAlgorithm::kInCore) {
          first = result.Report().energy;
        } else {
          EXPECT_NEAR(result.Report().energy, first, 1e-10);
        }
      }
    };
    RHF rhf(mol);
    check(rhf);
    UHF uhf(mol);
    check(uhf);
    ROHF rohf(mol);
    check(rohf);
    GHF ghf(mol);
    check(ghf);
    X2CHF x2c(mol);
    check(x2c, X2C1e<X2COneBodyOptions{.uncontract = false}>{});
    DHF<> dc(mol);
    check(dc);
    DHF<DiracOptions{.interaction = DiracInteraction::kGaunt}> gaunt(mol);
    check(gaunt);
    DHF<DiracOptions{.interaction = DiracInteraction::kBreit}> breit(mol);
    check(breit);
#if defined(AUTOQC_USE_ZQUATEV)
    KRHF kr(mol);
    check(kr, X2C1e<X2COneBodyOptions{.uncontract = false}>{});
    check(kr, DiracHamiltonian<>{});
#endif
  }
}
TEST(HF, FloatingBasisMinaoSAPAtomicReferenceBoundaryAndCheckpoint) {
  const auto mol = Mole::Create()
                       .Nucleus("H", 0, 0, 0)
                       .Nucleus("H", 0, 0, .74)
                       .GhostAtom("H", 0, 0, -.15)
                       .GhostAtom("H", 0, 0, .89)
                       .Basis("sto-3g", 0)
                       .MaxMemory(128)
                       .Build();
  RHF mf(mol);
  mf.WithBackend(GtoBackend::kLibcint);
  EXPECT_THROW(mf.Run(), ArrayError);
  const auto minao = mf.WithInitialGuess(InitialGuessKind::kMinao).Run();
  ASSERT_TRUE(minao.Report().converged);
  EXPECT_NEAR(minao.Report().energy, -.9531472157334813, 1e-10);
  mf.WithInitialGuess(InitialGuessKind::kSAP);
  const auto sap = mf.Run();
  EXPECT_TRUE(sap.Report().converged);
  EXPECT_NEAR(sap.Report().energy, minao.Report().energy, 1e-10);
  for (auto kind : {InitialGuessKind::kAtom, InitialGuessKind::kHuckel,
                    InitialGuessKind::kModifiedHuckel}) {
    mf.WithInitialGuess(kind);
    EXPECT_THROW(mf.Run(), ArrayError);
    EXPECT_EQ(mf.LatestResult().Density().StorageBegin(),
              sap.Density().StorageBegin());
  }
  X2CHF amf(mol);
  amf.WithBackend(GtoBackend::kLibcint);
  EXPECT_THROW(amf.Run(), ArrayError);
  const auto bare = Mole::Create().Nucleus("He", 0, 0, 0).Build();
  RHF zero(bare);
  zero.WithBackend(GtoBackend::kLibcint);
  EXPECT_THROW(zero.Run(), ArrayError);
#ifdef AUTOQC_USE_HDF5
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    ScratchPolicy policy;
    policy.max_files = 2;
    ScratchSession session(context, mol.GetAllocator(), ".",
                           "floating-center-test", "scf", policy);
    const auto path = SaveSCFCheckpoint(session, minao);
    RHF resumed(mol);
    resumed.WithBackend(GtoBackend::kLibcint);
    {
      const auto restart = LoadSCFCheckpoint(resumed, path.View());
      resumed.WithRestart(restart);
    }
    const auto result = resumed.Run();
    EXPECT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, minao.Report().energy, 1e-10);
    session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
#endif
}

}  // namespace autoqc
