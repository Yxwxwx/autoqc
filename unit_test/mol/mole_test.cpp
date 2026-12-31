#include "mol/mole.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <gtest/gtest.h>

#include "CcPvdz.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole_io.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/threading.hpp"
#if defined(AUTOQC_USE_HDF5)
#include "utils/storage.hpp"
#endif

#if defined(AUTOQC_TEST_MPI)
#include <mpi.h>
#else
#include "utils/memory_plan.hpp"
#endif
#if defined(AUTOQC_TEST_SDK)
#include "mol/mole_builder.hpp"
#endif
#if defined(AUTOQC_TEST_LIBINTX) && !defined(AUTOQC_TEST_MPI)
#include <exception>

#include <libintx/config.h>
#endif
#if defined(AUTOQC_TEST_MD) && !defined(AUTOQC_TEST_MPI)

#include "mdgint/runtime.hpp"
#if defined(_OPENMP) && defined(AUTOQC_BLAS_THREADED) && defined(AUTOQC_USE_MKL)
#include <mkl_service.h>

#endif
#endif

#if !defined(AUTOQC_TEST_MPI)
// basis

namespace autoqc {

TEST(Basis, RejectsMalformedAndUnsupportedInput) {
  constexpr char kMixedRepresentations[] =
      "BASIS SPHERICAL\nH S\n1 1\nEND\n"
      "BASIS CARTESIAN\nH S\n1 1\nEND";
  for (const auto* text : {"",
                           "BASIS\nH S\n1 1\nEND",
                           "BASIS NOPRINT\nH S\n1 1\nEND",
                           kMixedRepresentations,
                           "BASIS SPHERICAL\nEND",
                           "BASIS SPHERICAL\nH S\n1 1",
                           "BASIS SPHERICAL\nH S\nEND",
                           "BASIS SPHERICAL\nH S\n-1 1\nEND",
                           "BASIS SPHERICAL\nH S\n0 1\nEND",
                           "BASIS SPHERICAL\nH S\n1 0\nEND",
                           "BASIS SPHERICAL\nH S\n1 nan\nEND",
                           "BASIS SPHERICAL\nH S\n1 1e999\nEND",
                           "BASIS SPHERICAL\nH S\n1 1x\nEND",
                           "BASIS SPHERICAL\nH S\n1 1 0\n2 1\nEND",
                           "BASIS SPHERICAL\nH SP\n1 1\nEND",
                           "BASIS SPHERICAL\nH S extra\n1 1\nEND",
                           "BASIS SPHERICAL\nH J\n1 1\nEND",
                           "BASIS SPHERICAL\nH S\n1 1\nEND\nECP",
                           "BASIS SPHERICAL\nREL\nEND",
                           "BASIS SPHERICAL\nXx S\n1 1\nEND",
                           "BASIS SPHERICAL CARTESIAN\nH S\n1 1\nEND",
                           "BASIS SPHERICAL\nBASIS SPHERICAL\nH S\n1 1\nEND",
                           "BASIS SPHERICAL\nH S\n1 1\nEND x",
                           "BASIS \"unclosed SPHERICAL\nH S\n1 1\nEND"}) {
    EXPECT_THROW(InspectNwchem(text, "bad.nwchem"), BasisError) << text;
  }
  constexpr char kWide[] =
      "BASIS SPHERICAL\nH S\n1D+0"
      " 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1"
      " 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1"
      " 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1"
      " 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 -2D-1\nEND";
  auto wide = BasisData::ParseNwchem(kWide, "wide", SystemAllocator());
  ASSERT_TRUE(wide);
  EXPECT_EQ(wide.Value().View().shells.front().nctr, 65UZ);
  EXPECT_DOUBLE_EQ(wide.Value().View().coefficients.back(), -.2);
  EXPECT_THROW((void)BasisData::ParseSizedNwchem(kWide, "wide",
                                                 SystemAllocator(), {1, 1, 64}),
               BasisError);
  EXPECT_THROW((void)BasisData::ParseSizedNwchem(kWide, "wide",
                                                 SystemAllocator(), {1, 1, 66}),
               BasisError);
  try {
    (void)InspectNwchem("BASIS SPHERICAL\nO S\n1 .bad\nEND", "bad.nwchem");
    FAIL();
  } catch (const BasisError& error) {
    EXPECT_NE(
        std::string_view(error.what()).find("bad.nwchem:3: element=8 shell=0"),
        std::string_view::npos);
  }
}

}  // namespace autoqc
#endif

#if !defined(AUTOQC_TEST_MPI)
// basis layout
namespace autoqc {
static constexpr std::array kWaterCenters{CenterBasis{8, 0}, CenterBasis{1, 0},
                                          CenterBasis{1, 0}};
static constexpr std::array kWaterBases{kCcPvdz};
static constexpr auto kLayoutCounts =
    CountBasisLayout(kWaterCenters, kWaterBases);
static constexpr auto kWaterLayout =
    MakeStaticBasisLayout<kLayoutCounts.shells>(kWaterCenters, kWaterBases);
static_assert(kWaterLayout.counts.nao[0] == 25);
static_assert(kWaterLayout.counts.nao[1] == 24);
static_assert(kWaterLayout.counts.nao[2] == 48);
static_assert(kWaterLayout.instances.size() == 7);
static_assert(kWaterLayout.atom_shell_offsets[1] == 3);
static_assert(kWaterLayout.ao_loc[1][3] == 14);
static_assert(kWaterLayout.ao_loc[1].back() == 24);
static constexpr auto kFockPlan = ModuleMemoryPlan<1>::Prepare(
    std::array{ModuleMemorySlot::For<std::complex<double>>(
        ArrayMultiply(kLayoutCounts.nao[2], kLayoutCounts.nao[2]), 0, 1,
        MemoryPurpose::kPersistent)});
static_assert(kFockPlan.Bytes() ==
              std::size_t{48} * 48 * sizeof(std::complex<double>));

TEST(BasisLayout, StaticCompiledPayloadAndRuntimeLayoutAgree) {
  constexpr GtoRequest eris{GtoBackend::kMd, GtoOperator::kCoulomb,
                            AoRepresentation::kSpherical};
  constexpr auto packed =
      GtoPlan::Describe(eris, kLayoutCounts, GtoSymmetry::kS8);
  static_assert(packed.count == 406 && packed.stored_blocks == 28);
  static_assert(packed.rank == 1 &&
                packed.component_bytes == 45150 * sizeof(double));
  constexpr auto full =
      GtoPlan::Describe(eris, kLayoutCounts, GtoSymmetry::kS1);
  static_assert(full.Shape().size() == 4 &&
                full.component_bytes == 24UZ * 24 * 24 * 24 * sizeof(double));
  auto invalid = kLayoutCounts;
  invalid.nao[1] = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW(GtoPlan::Describe(eris, invalid, GtoSymmetry::kS8), ArrayError);
  invalid = kLayoutCounts;
  invalid.shells = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW(GtoPlan::Describe(eris, invalid, GtoSymmetry::kS1), ArrayError);
  BasisHash encoded, expected;
  encoded.Scalar(-0.);
  encoded.Scalar(std::complex<double>{1., -2.});
  expected.Word(0x8000000000000000ULL);
  expected.Word(0x3ff0000000000000ULL);
  expected.Word(0xc000000000000000ULL);
  EXPECT_EQ(encoded.Finish(), expected.Finish());
  const auto basis = CcPvdzBasis();
  ValidateBasis(basis);
  EXPECT_EQ(basis.identity, kCcPvdz.identity);
  std::array<BasisShellInstance, 7> shells{};
  std::array<std::size_t, 4> atom{};
  std::array<std::array<std::size_t, 8>, 3> ao{};
  FillBasisLayout(kWaterCenters, kWaterBases, shells, atom,
                  {ao[0], ao[1], ao[2]});
  EXPECT_EQ(atom, kWaterLayout.atom_shell_offsets);
  EXPECT_EQ(ao, kWaterLayout.ao_loc);
  for (std::size_t i = 0; i < shells.size(); ++i) {
    EXPECT_EQ(shells[i].center, kWaterLayout.instances[i].center);
    EXPECT_EQ(shells[i].radial_shell, kWaterLayout.instances[i].radial_shell);
  }
}

}  // namespace autoqc

#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_SDK)
// mole fluent
namespace autoqc {

static constexpr auto kWaterDefinition = Mole::Create()
                                             .Atom("O", 0, 0, 0)
                                             .Atom("H", 0, .757, .587)
                                             .Atom("H", 0, -.757, .587)
                                             .Basis("cc-pvdz")
                                             .Angstrom();
static_assert(kWaterDefinition.NumAtoms() == 3 &&
              kWaterDefinition.NumShells() == 7);
static_assert(kWaterDefinition.NumAOs(AoRepresentation::kCartesian) == 25);
static_assert(kWaterDefinition.NumAOs(AoRepresentation::kSpherical) == 24);
static_assert(kWaterDefinition.NumAOs(AoRepresentation::kSpinor) == 48);
static_assert(
    kWaterDefinition.ShellAOs(0, AoRepresentation::kSpherical).begin == 0);
static_assert(kWaterDefinition.ShellAOs(0, AoRepresentation::kSpherical).end ==
              3);
static_assert(
    kWaterDefinition.ShellAOs(6, AoRepresentation::kSpherical).begin == 21);
static_assert(kWaterDefinition.ShellAOs(6, AoRepresentation::kSpherical).end ==
              24);
static_assert(kWaterDefinition.ShellAOs(6, AoRepresentation::kSpinor).end ==
              48);
static constexpr auto kMixed =
    kWaterDefinition.BasisForAtom(2, "sto-3g").Basis("cc-pvdz", 1);
static_assert(kMixed.NumAOs(AoRepresentation::kSpherical) == 20);

static constexpr auto kSmallMemory =
    Mole::Create().MaxMemory(1).Atom("He", 0, 0, 0).Basis("sto-3g").Bohr();
static_assert(kSmallMemory.MaxMemory() == 1);
static_assert(kSmallMemory.MaxMemoryBytes() == 1000000);
static_assert(kSmallMemory.Atom("He", 2, 0, 0).MaxMemory() == 1);

constexpr auto kIndependentNuclearDefinition = Mole::Create()
                                                   .Nucleus("H", 0, 0, 0)
                                                   .Nucleus("H", 0, 0, .74)
                                                   .GhostAtom("H", 0, 0, -.15)
                                                   .GhostAtom("H", 0, 0, .89)
                                                   .Basis("sto-3g", 0)
                                                   .MaxMemory(64);
static_assert(kIndependentNuclearDefinition.NumAtoms() == 4);
static_assert(kIndependentNuclearDefinition.NumShells() == 2);
static_assert(
    kIndependentNuclearDefinition.NumAOs(AoRepresentation::kSpherical) == 2);
static_assert(Mole::Create().Nucleus("He", 0, 0, 0).NumShells() == 0);
static_assert(kIndependentNuclearDefinition.BasisForAtom(0, "sto-3g", 0)
                  .NumShells() == 3);

TEST(MoleFluent, MemoryPolicyIsConstexprSharedAndNotScientificIdentity) {
  const auto process = AcquireDefaultResources();
  const auto before = process->Stats().live_bytes;
  {
    const auto small = kSmallMemory.Build();
    const auto large = kSmallMemory.MaxMemory(2).Build();
    EXPECT_EQ(small.MaxMemory(), 1U);
    EXPECT_EQ(small.MaxMemoryBytes(), 1000000U);
    EXPECT_EQ(small.View().max_memory, 1U);
    EXPECT_EQ(small.View().state_hash, large.View().state_hash);
    EXPECT_EQ(small.View().layout_hash, large.View().layout_hash);
    EXPECT_FALSE(Buffer<std::byte>::Create(small.GetAllocator(), 1000000));
    auto data = Buffer<std::byte>::Create(small.GetAllocator(), 900000);
    ASSERT_TRUE(data);
    EXPECT_FALSE(Buffer<std::byte>::Create(small.GetAllocator(), 200000));
    auto independent = Buffer<std::byte>::Create(large.GetAllocator(), 1200000);
    ASSERT_TRUE(independent);
    const auto used = process->Limit() - process->AvailableBytes();
    EXPECT_EQ(small.AvailableBytes(used - 1), 0U);
    EXPECT_EQ(small.AvailableBytes(used + 17), 17U);
    EXPECT_EQ(small.AvailableBytes(kMaxAllocation),
              small.ResourceOwner()->AvailableBytes());
    {
      const auto held = large.ResourceOwner()->ReserveExternalBytes(16);
      EXPECT_EQ(small.AvailableBytes(used + 17), 1U);
      EXPECT_EQ(large.AvailableBytes(used + 17), 1U);
    }
    EXPECT_EQ(small.AvailableBytes(used + 17), 17U);
    const auto changed =
        small.WithGeometry(small.View().centers, LengthUnit::kBohr);
    EXPECT_EQ(changed.MaxMemory(), 1U);
    EXPECT_EQ(changed.GetAllocator(), small.GetAllocator());
    EXPECT_FALSE(Buffer<std::byte>::Create(changed.GetAllocator(), 200000));
  }
  EXPECT_EQ(process->Stats().live_bytes, before);
  {
    std::shared_ptr<const MoleOwner> owner;
    auto data = [&] {
      const auto temporary = kSmallMemory.Build();
      owner = temporary.ResourceOwner();
      return Buffer<std::byte>::Create(temporary.GetAllocator(), 10000);
    }();
    ASSERT_TRUE(data);
    data.Value().Span()[0] = std::byte{42};
    EXPECT_EQ(data.Value().Span()[0], std::byte{42});
  }
  EXPECT_EQ(process->Stats().live_bytes, before);
  EXPECT_THROW(kSmallMemory.MaxMemory(0).Build(), ArrayError);
  EXPECT_THROW(kSmallMemory.MaxMemory(std::numeric_limits<std::size_t>::max()),
               ArrayError);
  EXPECT_EQ(process->Stats().live_bytes, before);
}

static Mole FromTemporaryBasis() {
  const auto source = kWaterDefinition.Build();
  return kWaterDefinition.Basis(source.View().bases[0]).Build();
}
static Mole FromLocalGeometry() {
  const auto source = FromTemporaryBasis();
  auto centers = std::array{source.View().centers[0], source.View().centers[1],
                            source.View().centers[2]};
  centers[1].position[0] = .3;
  return source.WithGeometry(centers, LengthUnit::kBohr);
}

TEST(MoleFluent, ReturnedObjectsOwnBasisAndGeometryAfterSourcesDie) {
  constexpr auto plan = kWaterDefinition.MaxMemory(1).Prepare();
  constexpr auto embedded = kWaterDefinition.Basis(kCcPvdzView).Prepare();
  static_assert(plan.NumElectrons() == 10);
  static_assert(embedded.ResidentBytes() -
                    FindBasis("cc-pvdz", 1).Counts().Bytes() ==
                plan.ResidentBytes() - plan.CompiledBytes());
  static_assert(embedded.PeakBytes() == embedded.ResidentBytes());
  static_assert(embedded.CompiledBytes() == 0);
  static_assert(plan.CompiledBytes() ==
                FindBasis("cc-pvdz", 1).CompiledBytes());
  static_assert(plan.PeakBytes() == plan.ResidentBytes());
  static_assert(embedded.NumAOs(AoRepresentation::kSpinor) == 48);
  const auto original = plan.Build();
  EXPECT_EQ(original.LocalResourceBytes(), plan.Memory().payload_bytes);
  EXPECT_EQ(original.ResourceOwner()->LiveBytes() + plan.CompiledBytes(),
            plan.ResidentBytes());
  EXPECT_EQ(original.ResourceOwner()->PeakBytes() + plan.CompiledBytes(),
            plan.PeakBytes());
  EXPECT_EQ(
      original.MaxMemoryBytes() - original.ResourceOwner()->AvailableBytes(),
      plan.ResidentBytes());
  constexpr auto mixed = kWaterDefinition.BasisForAtom(1, "sto-3g").Prepare();
  const auto two = mixed.Build();
  EXPECT_EQ(two.ResourceOwner()->LiveBytes() + mixed.CompiledBytes(),
            mixed.ResidentBytes());
  EXPECT_EQ(two.ResourceOwner()->PeakBytes() + mixed.CompiledBytes(),
            mixed.PeakBytes());
  const auto shared = original.View().bases.front();
  EXPECT_EQ(two.View().bases.front().shells.data(), shared.shells.data());
  EXPECT_EQ(two.View().bases.front().exponents.data(), shared.exponents.data());
  EXPECT_EQ(two.View().bases.front().coefficients.data(),
            shared.coefficients.data());
  const auto compiled = embedded.Build();
  EXPECT_EQ(compiled.ResourceOwner()->PeakBytes(), embedded.PeakBytes());
  EXPECT_EQ(compiled.View().state_hash, original.View().state_hash);
  const auto file =
      kWaterDefinition.BasisFile(AUTOQC_BASIS_CATALOG_DIR "/cc-pvdz.1.nw")
          .Build();
  EXPECT_EQ(file.View().state_hash, original.View().state_hash);
  const auto parsed = file.View().bases.front();
  EXPECT_NE(shared.Prepared(), nullptr);
  EXPECT_EQ(parsed.Prepared(), nullptr);
  auto sliced = shared;
  sliced.shells = sliced.shells.first(1);
  EXPECT_EQ(sliced.Prepared(), nullptr);
  original.RequireLayout(file.View().layout);
  const auto snapshot =
      original.WithGeometry(original.View().centers, LengthUnit::kBohr);
  snapshot.RequireLayout(file.View().layout);
  EXPECT_EQ(snapshot.View().state_hash, original.View().state_hash);
  EXPECT_EQ(parsed.identity, shared.identity);
  EXPECT_TRUE(std::ranges::equal(parsed.shells, shared.shells));
  EXPECT_TRUE(std::ranges::equal(parsed.exponents, shared.exponents));
  EXPECT_TRUE(std::ranges::equal(parsed.coefficients, shared.coefficients));
  EXPECT_THROW(
      (void)kWaterDefinition.Selection(0).compiled.View(FindBasis("sto-3g")),
      BasisError);
  auto truncated = kCcPvdzView;
  truncated.coefficients = truncated.coefficients.first(1);
  EXPECT_THROW((void)kWaterDefinition.Basis(kCcPvdzView)
                   .BasisForAtom(1, truncated)
                   .Build(),
               ArrayError);
  const auto clone = FromTemporaryBasis();
  const auto changed = FromLocalGeometry();
  EXPECT_EQ(clone.View().state_hash, original.View().state_hash);
  EXPECT_EQ(changed.View().layout_hash, original.View().layout_hash);
  EXPECT_NE(changed.View().state_hash, original.View().state_hash);
  EXPECT_DOUBLE_EQ(changed.View().centers[1].position[0], .3);
  EXPECT_NO_THROW(ValidateBasis(changed.View().bases[0]));
}

TEST(MoleFluent, GhostGaussianAndBohrRemainExplicitScientificChoices) {
  constexpr auto spec = Mole::Create()
                            .Atom("H", 1, 0, 0)
                            .GhostAtom("H", 2, 0, 0)
                            .Basis("sto-3g")
                            .Bohr()
                            .Nucleus(0, NuclearModel::kGaussian, 2e8);
  const auto mol = spec.Build();
  EXPECT_EQ(mol.View().electrons, 1);
  EXPECT_EQ(mol.NumAOs(AoRepresentation::kSpherical), 2);
  EXPECT_EQ(mol.View().centers[1].charge, 0);
  EXPECT_EQ(mol.View().assignments[1].element, 1);
  EXPECT_EQ(mol.View().centers[0].model, NuclearModel::kGaussian);
  EXPECT_DOUBLE_EQ(mol.View().centers[0].position[0], 1);
}

}  // namespace autoqc
#endif

#if !defined(AUTOQC_TEST_MPI)
// gto math
namespace autoqc {
static_assert(SpinorAngularSize(0) == 2);
static_assert(SpinorAngularSize(3, 3) == 6);
static_assert(SpinorAngularSize(3, -4) == 8);
static_assert(LabelSpinor(1, 0).kappa == 1 && LabelSpinor(1, 0).two_mj == -1);
static_assert(LabelSpinor(1, 2).kappa == -2 && LabelSpinor(1, 2).two_mj == -3);
static_assert(TimeReverseSpinor(0, 0).index == 1 &&
              TimeReverseSpinor(0, 0).phase == -1);
static_assert(TimeReverseSpinor(1, 2).index == 5 &&
              TimeReverseSpinor(1, 2).phase == 1);
static_assert(CartesianPowers(2, 1) == std::array<std::uint32_t, 3>{1, 1, 0});

}  // namespace autoqc

#endif

#if !defined(AUTOQC_TEST_MPI) && \
    (defined(AUTOQC_TEST_DEFAULT_GTO) || defined(AUTOQC_TEST_MD))
namespace autoqc {
static std::size_t Pair(std::size_t i, std::size_t j) {
  return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i;
}
}  // namespace autoqc
#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_DEFAULT_GTO)
// gto tensor
namespace autoqc {
static GtoRequest TensorRequest(GtoOperator op,
                                AoRepresentation representation) {
  GtoRequest request{kGtoBackend, op, representation};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  return request;
}
TEST(GtoTensor, DensePackedParallelAndResourceLifetime) {
  BudgetAllocator budget(SystemAllocator());
  {
    const auto allocator = budget.GetAllocator();
    auto basis = BasisData::ParseNwchem(
        "BASIS SPHERICAL\nHe S\n.5 1 .2\n1.1 .3 1\nHe P\n.7 1\nHe P\n1.2 "
        "1\nEND",
        "tensor", allocator);
    ASSERT_TRUE(basis);
    const std::array bases{basis.Value().View()};
    const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0}};
    const std::array centers{
        NuclearCenter{{.1, -.2, .3}, 2, NuclearModel::kPoint, 0},
        NuclearCenter{{.8, .4, -.5}, 2, NuclearModel::kPoint, 0}};
    const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                        allocator);
    Runtime runtime;
    ExecutionPolicy policy;
#ifdef _OPENMP
    policy.mode = ExecutionMode::kOuterParallel;
    policy.max_threads = 2;
#endif
    ExecutionContext parallel(runtime, policy), serial(runtime);
    for (auto representation :
         {AoRepresentation::kCartesian, AoRepresentation::kSpherical,
          AoRepresentation::kSpinor}) {
      const auto request = TensorRequest(GtoOperator::kCoulomb, representation);
      const GtoPlan plan(request, molecule.View(), GtoSymmetry::kS1, allocator);
      const auto layout = GtoPlan::Describe(
          request, molecule.View().layout.counts, GtoSymmetry::kS1);
      EXPECT_EQ(plan.Size(), layout.count);
      EXPECT_TRUE(std::ranges::equal(plan.Shape(), layout.Shape()));
      auto altered_basis = molecule.View().bases[0];
      std::array<double, 6> altered_coefficients{};
      ASSERT_EQ(altered_basis.coefficients.size(), altered_coefficients.size());
      std::copy(altered_basis.coefficients.begin(),
                altered_basis.coefficients.end(), altered_coefficients.begin());
      altered_coefficients[0] += 1.;
      altered_basis.coefficients = altered_coefficients;
      const std::array altered_bases{altered_basis};
      auto altered_input = molecule.View();
      altered_input.bases = altered_bases;
      const std::array altered_inputs{altered_input};
      const auto shell_plan = plan.MaterializeShellPlan(allocator);
      EXPECT_THROW(GtoEngine(shell_plan, altered_inputs, allocator),
                   ArrayError);
      const auto evaluate = [&]<class T>() {
        auto a = Buffer<T>::Create(allocator, ArrayProduct(plan.Shape()));
        auto b = Buffer<T>::Create(allocator, ArrayProduct(plan.Shape()));
        ASSERT_TRUE(a);
        ASSERT_TRUE(b);
        const auto n = plan.Shape()[0];
        const NDArray<T, 4> av(a.Value().Span(), {n, n, n, n}),
            bv(b.Value().Span(), {n, n, n, n});
        std::fill(a.Value().Span().begin(), a.Value().Span().end(), T{17});
        EXPECT_THROW(
            plan.Into(altered_input, av.AsDynamic(), allocator, parallel),
            ArrayError);
        for (auto value : a.Value().Span()) {
          EXPECT_EQ(value, T{17});
        }
        plan.Into(molecule.View(), av.AsDynamic(), allocator, parallel);
        plan.Into(molecule.View(), bv.AsDynamic(), allocator, serial);
        for (std::size_t i = 0; i < av.Size(); ++i) {
          EXPECT_NEAR(std::abs(av.data()[i] - bv.data()[i]), 0., 1e-12);
        }
        // Check the tensor scatter against independent single-quartet calls.
        const std::array inputs{molecule.View()};
        const std::array probes{GtoTask{{GtoShell{0, 0}, GtoShell{0, 0},
                                         GtoShell{0, 1}, GtoShell{0, 2}}},
                                GtoTask{{GtoShell{0, 2}, GtoShell{0, 1},
                                         GtoShell{0, 3}, GtoShell{0, 0}}}};
        const GtoPlan reference_plan(request, inputs, probes, allocator);
        GtoEngine reference_engine(reference_plan, inputs, allocator);
        const auto ao =
            molecule.View().layout.ao_loc[as<std::size_t>(representation)];
        for (std::size_t t = 0; t < probes.size(); ++t) {
          const auto shape = reference_plan.Shape(t);
          auto values = Buffer<T>::Create(allocator, ArrayProduct(shape));
          ASSERT_TRUE(values);
          std::array<std::ptrdiff_t, 4> strides{};
          ContiguousStrides(shape, strides, ArrayOrder::kRowMajor);
          const NDArray<T> reference(values.Value().Span(), shape, strides);
          const std::array outputs{reference};
          reference_engine.ComputeBatch(inputs, t, outputs);
          for (std::size_t i = 0; i < shape[0]; ++i) {
            for (std::size_t j = 0; j < shape[1]; ++j) {
              for (std::size_t k = 0; k < shape[2]; ++k) {
                for (std::size_t l = 0; l < shape[3]; ++l) {
                  EXPECT_NEAR(
                      std::abs(reference.At({i, j, k, l}) -
                               av.At({ao[probes[t].axes[0].shell] + i,
                                      ao[probes[t].axes[1].shell] + j,
                                      ao[probes[t].axes[2].shell] + k,
                                      ao[probes[t].axes[3].shell] + l})),
                      0., 1e-12);
                }
              }
            }
          }
        }
        BudgetAllocator rejected(SystemAllocator(), 0);
        std::fill(a.Value().Span().begin(), a.Value().Span().end(), T{17});
        EXPECT_THROW(plan.Into(molecule.View(), av.AsDynamic(),
                               rejected.GetAllocator(), serial),
                     std::bad_alloc);
        for (auto value : a.Value().Span()) {
          EXPECT_EQ(value, T{17});
        }
        if constexpr (std::is_same_v<T, double>) {
          for (auto symmetry : {GtoSymmetry::kS4, GtoSymmetry::kS8}) {
            const GtoPlan packed(request, molecule.View(), symmetry, allocator);
            const auto storage = GtoPlan::Describe(
                request, molecule.View().layout.counts, symmetry);
            EXPECT_TRUE(std::ranges::equal(packed.Shape(), storage.Shape()));
            auto values = Buffer<double>::Create(
                allocator, storage.component_bytes / sizeof(double));
            ASSERT_TRUE(values);
            std::array<std::ptrdiff_t, 2> strides{};
            ContiguousStrides(packed.Shape(),
                              std::span(strides).first(packed.Shape().size()),
                              ArrayOrder::kRowMajor);
            const NDArray<double> output(
                values.Value().Span(), packed.Shape(),
                std::span(strides).first(packed.Shape().size()));
            std::ranges::fill(values.Value().Span(),
                              std::numeric_limits<double>::quiet_NaN());
            packed.Into(molecule.View(), output, allocator, parallel);
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                for (std::size_t k = 0; k < n; ++k) {
                  for (std::size_t l = 0; l < n; ++l) {
                    const auto p = Pair(i, j), q = Pair(k, l);
                    const auto index = symmetry == GtoSymmetry::kS8
                                           ? Pair(p, q)
                                           : p * packed.Shape()[1] + q;
                    EXPECT_NEAR(values.Value().Span()[index],
                                bv.data()[((i * n + j) * n + k) * n + l],
                                1e-12);
                  }
                }
              }
            }
            if (symmetry == GtoSymmetry::kS4 &&
                representation == AoRepresentation::kSpherical) {
              auto partial = Buffer<double>::Create(allocator, output.Size());
              auto sum = Buffer<double>::Create(allocator, output.Size());
              ASSERT_TRUE(partial);
              ASSERT_TRUE(sum);
              const NDArray<double> partition(partial.Value().Span(),
                                              packed.Shape(), strides);
              constexpr std::size_t kParts = 3;
              EXPECT_THROW(packed.Into(molecule.View(), partition, allocator,
                                       parallel, kParts, kParts),
                           ArrayError);
              std::ranges::fill(sum.Value().Span(), 0.);
              for (auto part = 0UZ; part < kParts; ++part) {
                FillInto(partition, std::numeric_limits<double>::quiet_NaN());
                packed.Into(molecule.View(), partition, allocator, parallel,
                            part, kParts);
                for (auto i = 0UZ; i < partition.Size(); ++i) {
                  const auto value = partition.data()[i];
                  auto& accumulated = sum.Value().Span()[i];
                  if (value != 0.) {
                    EXPECT_EQ(accumulated, 0.);
                    accumulated += value;
                  }
                }
              }
              for (auto i = 0UZ; i < output.Size(); ++i) {
                EXPECT_NEAR(sum.Value().Span()[i], output.data()[i], 1e-12);
              }
            }
          }
        }
      };
      if (representation == AoRepresentation::kSpinor) {
        evaluate.template operator()<std::complex<double>>();
      } else {
        evaluate.template operator()<double>();
      }
    }
    const auto spinor =
        TensorRequest(GtoOperator::kCoulomb, AoRepresentation::kSpinor);
    EXPECT_THROW(GtoPlan(spinor, molecule.View(), GtoSymmetry::kS4, allocator),
                 ArrayError);
    const auto one =
        TensorRequest(GtoOperator::kOverlap, AoRepresentation::kSpherical);
    EXPECT_THROW(GtoPlan(one, molecule.View(), GtoSymmetry::kS8, allocator),
                 ArrayError);
    parallel.Close();
    serial.Close();
    runtime.Shutdown();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}

}  // namespace autoqc
#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_LIBCINT)
// gto integrals
namespace autoqc {
static_assert(!std::is_default_constructible_v<GtoRequest>);
static_assert(!std::is_constructible_v<GtoEngine, GtoPlan&&,
                                       std::span<const MoleView>, Allocator>);

}  // namespace autoqc

#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_MD)
// gto md
namespace autoqc {
#ifdef MDGINT_RUNTIME_SIMD
extern "C" const mdgint::IntegralKernelTable* MdgintBaseline();
extern "C" const mdgint::IntegralKernelTable* MdgintAvx2();
extern "C" const mdgint::IntegralKernelTable* MdgintAvx512();

#endif

static GtoRequest MdRequest(GtoOperator op, AoRepresentation representation) {
  GtoRequest request{GtoBackend::kMd, op, representation};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  return request;
}

#ifdef AUTOQC_TEST_LIBCINT
TEST(GtoMd, SpinFreeOutletsMatchLibcintForGeneralShellsAndGaussianNuclei) {
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.9 .6 0\n.4 -.2 .7\n"
      "He P\n.8 .9 .1\n.3 -.3 .8\nHe D\n1.1 1\nHe S\n.6 1\nEND",
      "spin-free", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{.1, -.2, 0}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{-.3, .1, .7}, 2, NuclearModel::kGaussian, 17.}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  const std::array inputs{molecule.View()};
  const auto check = [&]<class T>(GtoOperator op) {
    const auto representation = std::is_same_v<T, double>
                                    ? AoRepresentation::kSpherical
                                    : AoRepresentation::kSpinor;
    const std::array tasks{GtoTask{
        {GtoShell{0, 0}, GtoShell{0, 5}, GtoShell{0, 2}, GtoShell{0, 7}}}};
    GtoRequest request{GtoBackend::kLibcint, op, representation};
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan reference(request, inputs, tasks, allocator);
    auto expected = GtoAllocate<T>(allocator, ArrayProduct(reference.Shape(0)));
    auto actual = GtoAllocate<T>(allocator, expected.Size());
    std::array<std::ptrdiff_t, 4> strides{};
    auto used = std::span(strides).first(reference.Rank());
    ContiguousStrides(reference.Shape(0), used, ArrayOrder::kRowMajor);
    const std::array ref{NDArray<T>(expected.Span(), reference.Shape(0), used)};
    const std::array out{NDArray<T>(actual.Span(), reference.Shape(0), used)};
    GtoEngine reference_engine(reference, inputs, allocator);
    reference_engine.ComputeBatch(inputs, 0, ref);
    request.backend = GtoBackend::kMd;
    for (const auto precision :
         {GtoPrecision::kBinary64, GtoPrecision::kExtended}) {
      request.precision = precision;
      const GtoPlan plan(request, inputs, tasks, allocator);
      GtoEngine engine(plan, inputs, allocator);
      std::ranges::fill(actual.Span(),
                        T(std::numeric_limits<double>::quiet_NaN()));
      const auto allocations = budget.Stats().allocations;
      engine.ComputeBatch(inputs, 0, out);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      for (std::size_t i = 0; i < actual.Size(); ++i) {
        EXPECT_TRUE(std::isfinite(std::abs(actual.Span()[i])));
        EXPECT_LE(std::abs(actual.Span()[i] - expected.Span()[i]),
                  1e-11 + 1e-10 * std::abs(expected.Span()[i]));
      }
      auto invalid = request;
      invalid.representation = std::is_same_v<T, double>
                                   ? AoRepresentation::kSpinor
                                   : AoRepresentation::kSpherical;
      EXPECT_EQ(QueryGto(invalid, inputs).support, GtoSupport::kUnsupported);
    }
  };
  check.template operator()<double>(GtoOperator::kScalarPNuclearP);
  check.template operator()<std::complex<double>>(
      GtoOperator::kScalarCoulombSSLL);
  check.template operator()<std::complex<double>>(
      GtoOperator::kScalarCoulombSSSS);
}

TEST(GtoMd, AllMagneticPermutationsMatchLibcintAndAdmitBothBuffers) {
  using C = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n1.3 .7\n.6 -.2\n"
      "He P\n1.6 -.4 .1\n.8 .5 .3\nHe D\n1.4 .6\n.7 -.3\n"
      "He F\n1.7 .5\n.9 .2\nEND",
      "magnetic", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0},
                               CenterBasis{2, 0}, CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{.1, -.2, 0}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{-.3, .1, .2}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{.2, .3, -.1}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{-.1, 0, .4}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  const std::array inputs{molecule.View()};
  const std::array tasks{GtoTask{
      {GtoShell{0, 0}, GtoShell{0, 5}, GtoShell{0, 10}, GtoShell{0, 15}}}};
  for (const auto op : {GtoOperator::kGauntLSLS, GtoOperator::kGauntLSSL,
                        GtoOperator::kGauntSLLS, GtoOperator::kGauntSLSL,
                        GtoOperator::kBreitLSLS, GtoOperator::kBreitLSSL,
                        GtoOperator::kBreitSLLS, GtoOperator::kBreitSLSL}) {
    auto request = MdRequest(op, AoRepresentation::kSpinor);
    EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kNative);
    auto reference = request;
    reference.backend = GtoBackend::kLibcint;
    reference.exponent_cutoff = 700;
    const GtoPlan cint(reference, inputs, tasks, allocator);
    auto expected = GtoAllocate<C>(allocator, ArrayProduct(cint.Shape(0)));
    auto actual = GtoAllocate<C>(allocator, expected.Size());
    std::array<std::ptrdiff_t, 4> strides{};
    ContiguousStrides(cint.Shape(0), strides, ArrayOrder::kRowMajor);
    const std::array target{NDArray<C>(actual.Span(), cint.Shape(0), strides)};
    const std::array ref_target{
        NDArray<C>(expected.Span(), cint.Shape(0), strides)};
    GtoEngine reference_engine(cint, inputs, allocator);
    reference_engine.ComputeBatch(inputs, 0, ref_target);
    for (const auto precision :
         {GtoPrecision::kBinary64, GtoPrecision::kExtended}) {
      request.precision = precision;
      const GtoPlan plan(request, inputs, tasks, allocator);
      const bool reflected =
          op == GtoOperator::kGauntSLLS || op == GtoOperator::kGauntSLSL ||
          op == GtoOperator::kBreitSLLS || op == GtoOperator::kBreitSLSL;
      const auto external = plan.ExternalMemory();
      EXPECT_EQ(external.batch_payload_bytes,
                actual.Bytes() * (reflected ? 2 : 1));
      EXPECT_TRUE(external.unbounded_internal);
      const auto limit = plan.Memory().Bytes() +
                         external.packing_payload_bytes +
                         external.batch_payload_bytes;
      EXPECT_THROW(GtoPlan(request, inputs, tasks, allocator, limit - 1),
                   ArrayError);
      const GtoPlan admitted(request, inputs, tasks, allocator, limit);
      GtoEngine engine(admitted, inputs, allocator);
      std::ranges::fill(actual.Span(),
                        C(std::numeric_limits<double>::quiet_NaN()));
      const auto allocations = budget.Stats().allocations;
      engine.ComputeBatch(inputs, 0, target);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      for (std::size_t i = 0; i < actual.Size(); ++i) {
        EXPECT_LE(std::abs(actual.Span()[i] - expected.Span()[i]),
                  1e-11 + 1e-10 * std::abs(expected.Span()[i]));
      }
    }
  }
}
#endif

}  // namespace autoqc
#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_LIBINTX)
// gto libintx
namespace autoqc {}  // namespace autoqc

#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_GTO)
// gto state
namespace autoqc {

static constexpr std::array kStateTasks{
    GtoTask{{GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}}}};

class GtoState : public testing::TestWithParam<GtoBackend> {
 protected:
  GtoRequest Request() const {
    GtoRequest request{GetParam(), GtoOperator::kCoulomb,
                       AoRepresentation::kSpherical};
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    return request;
  }
};

#if defined(AUTOQC_TEST_SDK)
TEST_P(GtoState, FluentOwningMoleculeUsesExistingIntegralContracts) {
  const auto resources = AcquireDefaultResources();
  const auto baseline = resources->Stats().live_bytes;
  {
    const auto mol =
        Mole::Create().Atom("He", .1, -.2, .3).Basis("sto-3g").Bohr().Build();
    const auto view = mol.View();
    const Mole borrowed(view.assignments, view.bases, view.centers, view.charge,
                        LengthUnit::kBohr, resources->GetAllocator());
    EXPECT_THROW((void)borrowed.AvailableBytes(kMaxAllocation), ArrayError);
    const std::array inputs{mol.View()}, reference{borrowed.View()};
    const GtoPlan plan(Request(), inputs, kStateTasks,
                       resources->GetAllocator());
    const GtoPlan old_plan(Request(), reference, kStateTasks,
                           resources->GetAllocator());
    EXPECT_EQ(plan.Key(), old_plan.Key());
    GtoEngine engine(plan, inputs, resources->GetAllocator());
    GtoEngine old_engine(old_plan, reference, resources->GetAllocator());
    std::array<double, 1> value{}, expected{};
    const NDArray<double, 4> value_view(value, {1, 1, 1, 1});
    const NDArray<double, 4> expected_view(expected, {1, 1, 1, 1});
    const std::array output{value_view.AsDynamic()};
    const std::array old_output{expected_view.AsDynamic()};
    engine.ComputeBatch(inputs, 0, output);
    old_engine.ComputeBatch(reference, 0, old_output);
    ASSERT_TRUE(std::isfinite(value[0]));
    EXPECT_GT(value[0], 0);
    EXPECT_NEAR(value[0], expected[0], 1e-12);
  }
  EXPECT_EQ(resources->Stats().live_bytes, baseline);
}
#endif

#if defined(AUTOQC_TEST_LIBCINT)
INSTANTIATE_TEST_SUITE_P(Libcint, GtoState,
                         testing::Values(GtoBackend::kLibcint));
#endif
#if defined(AUTOQC_TEST_MD)
INSTANTIATE_TEST_SUITE_P(Md, GtoState, testing::Values(GtoBackend::kMd));
#endif
#if defined(AUTOQC_TEST_LIBINTX)
INSTANTIATE_TEST_SUITE_P(Libintx, GtoState,
                         testing::Values(GtoBackend::kLibintx));
#endif
#if defined(AUTOQC_TEST_LIBINT2)
INSTANTIATE_TEST_SUITE_P(Libint2, GtoState,
                         testing::Values(GtoBackend::kLibint2));
#endif
}  // namespace autoqc
#endif

#if defined(AUTOQC_TEST_CONSUMER)
// Integral consumption, resources and parallelism
namespace autoqc {
static constexpr std::array kTasks{
    GtoTask{{GtoShell{0, 0}, GtoShell{0, 1}, GtoShell{0, 2}, GtoShell{0, 3}}},
    GtoTask{{GtoShell{0, 1}, GtoShell{0, 2}, GtoShell{0, 4}, GtoShell{0, 5}}},
    GtoTask{{GtoShell{0, 2}, GtoShell{0, 2}, GtoShell{0, 6}, GtoShell{0, 6}}},
    GtoTask{{GtoShell{0, 1}, GtoShell{0, 0}, GtoShell{0, 2}, GtoShell{0, 0}}},
    GtoTask{{GtoShell{0, 3}, GtoShell{0, 0}, GtoShell{0, 4}, GtoShell{0, 2}}},
    GtoTask{{GtoShell{0, 1}, GtoShell{0, 2}, GtoShell{0, 4}, GtoShell{0, 4}}},
    GtoTask{{GtoShell{0, 1}, GtoShell{0, 2}, GtoShell{0, 6}, GtoShell{0, 4}}},
    GtoTask{{GtoShell{0, 1}, GtoShell{0, 2}, GtoShell{0, 4}, GtoShell{0, 6}}},
    GtoTask{{GtoShell{0, 1}, GtoShell{0, 2}, GtoShell{0, 6}, GtoShell{0, 6}}},
    GtoTask{{GtoShell{0, 4}, GtoShell{0, 4}, GtoShell{0, 1}, GtoShell{0, 2}}},
    GtoTask{{GtoShell{0, 6}, GtoShell{0, 4}, GtoShell{0, 1}, GtoShell{0, 2}}},
    GtoTask{{GtoShell{0, 4}, GtoShell{0, 6}, GtoShell{0, 1}, GtoShell{0, 2}}},
    GtoTask{{GtoShell{0, 6}, GtoShell{0, 6}, GtoShell{0, 1}, GtoShell{0, 2}}}};
class IntegralWorker {
 public:
  IntegralWorker(Allocator allocator, GtoRequest request,
                 std::span<const MoleView> inputs,
                 std::span<const std::size_t> ids)
      : resource_(allocator), outputs_(&resource_), count_(ids.size()) {
    std::copy(ids.begin(), ids.end(), ids_.begin());
    std::array<GtoTask, kTasks.size()> tasks{};
    for (std::size_t i = 0; i < count_; ++i) {
      tasks[i] = kTasks[ids[i]];
    }
    plan_.emplace(request, inputs, std::span(tasks).first(count_), allocator);
    engine_.emplace(*plan_, inputs, allocator);
    std::size_t total = 0;
    for (std::size_t i = 0; i < count_; ++i) {
      total = ArraySizeAdd(total, ArrayProduct(plan_->Shape(i)));
    }
    auto result = Buffer<double>::Create(allocator, total);
    ArrayRequire(static_cast<bool>(result), ArrayErrorCode::kWorkspace);
    data_ = std::move(result).Value();
    outputs_.reserve(count_);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < count_; ++i) {
      std::array<std::size_t, 4> shape{};
      std::copy(plan_->Shape(i).begin(), plan_->Shape(i).end(), shape.begin());
      const auto elements = ArrayProduct(shape);
      views_[i] =
          NDArray<double, 4>(data_.Span().subspan(offset, elements), shape);
      outputs_.push_back(views_[i].AsDynamic());
      offset += elements;
    }
  }
  void Consume(std::span<const MoleView> inputs,
               std::array<double, kTasks.size()>& sums,
               std::array<double, kTasks.size()>& owners) {
    engine_->ComputeBatch(inputs, 0, outputs_);
    for (std::size_t t = 0; t < count_; ++t) {
      double sum = 0;
      for (std::size_t i = 0; i < views_[t].Size(); ++i) {
        sum += views_[t].data()[i] * as<double>(1 + i % 17);
      }
      sums[ids_[t]] = sum;
      owners[ids_[t]] = 1;
    }
  }

 private:
  PmrResource resource_;
  std::optional<GtoPlan> plan_;
  std::optional<GtoEngine> engine_;
  Buffer<double> data_;
  std::array<NDArray<double, 4>, kTasks.size()> views_{};
  std::pmr::vector<NDArray<double>> outputs_;
  std::array<std::size_t, kTasks.size()> ids_{};
  std::size_t count_;
};
static std::array<double, kTasks.size()> Consume(ExecutionContext& context,
                                                 MoleView molecule,
                                                 GtoBackend backend,
                                                 BudgetAllocator<>& budget,
                                                 bool inject_failure = false,
                                                 bool reference = false) {
  const std::array inputs{molecule};
  std::array<std::uint64_t, 64> identity{};
  for (std::size_t i = 0; i < 32; ++i) {
    identity[i] = molecule.state_hash[i];
    identity[32 + i] = molecule.layout_hash[i];
  }
  context.MatchWords(identity);
  GtoRequest request{backend, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical};
  if (backend != GtoBackend::kLibcint) {
    request.memory_mode = GtoMemoryMode::kAllowExternal;
  }
  const auto worker_count =
      context.Policy().mode == ExecutionMode::kSerial ? 1U : 2U;
  std::array<std::optional<IntegralWorker>, 2> workers;
  std::size_t local_tasks = 0, work = 0;
  context.Validate([&] {
    if (inject_failure && context.Rank() == context.Size() - 1) {
      throw std::bad_alloc();
    }
    std::array<std::size_t, kTasks.size()> local{};
    for (std::size_t t = 0; t < kTasks.size(); ++t) {
      if (as<int>(t % as<std::size_t>(context.Size())) == context.Rank()) {
        local[local_tasks++] = t;
      }
    }
    work = std::min<std::size_t>(worker_count, local_tasks);
    for (std::size_t w = 0; w < work; ++w) {
      const auto begin = local_tasks * w / work,
                 end = local_tasks * (w + 1) / work;
      workers[w].emplace(budget.GetAllocator(), request, inputs,
                         std::span(local).subspan(begin, end - begin));
    }
  });
  std::array<double, kTasks.size()> result{}, owners{};
  const auto allocations = budget.Stats().allocations;
  context.Execute(work, [&](std::size_t w, WorkerContext&) {
    workers[w]->Consume(inputs, result, owners);
  });
  context.Require(allocations == budget.Stats().allocations);
  for (std::size_t t = 0; t < kTasks.size(); ++t) {
    ArrayRequire(context.Sum(owners[t]) == 1, ArrayErrorCode::kLayout);
    result[t] = context.Sum(result[t]);
  }
  autoqc::msg::print<3>(
      "phase={} rank={} backend={} tasks={} workers={} threads={}\n",
      reference ? "reference" : "execution", context.Rank(),
      as<unsigned>(backend), local_tasks, work, context.Stats().actual_threads);
  return result;
}
static RuntimeOptions GtoConsumerRuntime(bool mpi) {
  return {.use_mpi = mpi,
          .topology = {.max_ranks_per_node = 2,
                       .node_threads = 4,
                       .node_memory_bytes = 1024UZ * 1024 * 1024}};
}
static int CheckIntegralConsumer(GtoBackend backend, bool parallel, bool mpi) {
  Runtime runtime(GtoConsumerRuntime(mpi));
  ExecutionPolicy policy;
  if (parallel) {
    policy.mode = ExecutionMode::kOuterParallel;
    policy.max_threads = 2;
  }
  policy.transfer_bytes = 32;
  ExecutionContext context(runtime, policy);
  constexpr std::array assignments{CenterBasis{8, 0}, CenterBasis{1, 0},
                                   CenterBasis{1, 0}};
  constexpr std::array nuclei{
      NuclearCenter{{.1, -.2, .3}, 8, NuclearModel::kPoint, 0},
      NuclearCenter{{.7, .4, -.1}, 1, NuclearModel::kPoint, 0},
      NuclearCenter{{-.5, .6, .8}, 1, NuclearModel::kPoint, 0}};
  const std::array bases{CcPvdzBasis()};
  BudgetAllocator budget(SystemAllocator());
  {
    std::optional<Mole> molecule;
    context.Validate([&] {
      molecule.emplace(assignments, bases, nuclei, 0, LengthUnit::kBohr,
                       budget.GetAllocator());
    });
    std::array<double, kTasks.size()> expected{};
    CollectivePhase(context, [&] {
      if (context.Rank() == 0) {
        auto serial = context.Local();
        expected =
            Consume(serial, molecule->View(), backend, budget, false, true);
        serial.Close();
      }
    });
    context.Broadcast(std::span(expected), 0);
    const auto result = Consume(context, molecule->View(), backend, budget);
    context.Validate([&] {
      for (std::size_t i = 0; i < result.size(); ++i) {
        ArrayRequire(std::abs(result[i] - expected[i]) <=
                         1e-11 + 1e-10 * std::abs(expected[i]),
                     ArrayErrorCode::kNumeric);
      }
    });
    // Only the selected root reads/parses text. Receivers own the reconstructed
    // payload after both the parsed basis and root's source Mole are destroyed.
    const int input_root = context.Size() - 1;
    std::optional<BasisData> parsed;
    std::optional<Mole> source;
    std::optional<MoleView> source_view;
    context.Validate([&] {
      if (context.Rank() == input_root) {
        auto text = ReadBasisText(AUTOQC_BASIS_CATALOG_DIR "/cc-pvdz.1.nw",
                                  budget.GetAllocator(), 1 << 20);
        ArrayRequire(static_cast<bool>(text));
        const auto bytes = text.Value().Span();
        auto data =
            BasisData::ParseNwchem(std::string_view(bytes.data(), bytes.size()),
                                   "root-only", budget.GetAllocator());
        ArrayRequire(static_cast<bool>(data));
        parsed.emplace(std::move(data).Value());
        const std::array dynamic_bases{parsed->View()};
        source.emplace(assignments, dynamic_bases, nuclei, 0, LengthUnit::kBohr,
                       budget.GetAllocator());
        source_view = source->View();
      }
    });
    {
      const auto received =
          MoleInput::Broadcast(context, source_view ? &*source_view : nullptr,
                               input_root, budget.GetAllocator(), 1 << 20);
      source_view.reset();
      source.reset();
      parsed.reset();
      context.Require(received.View().state_hash ==
                      molecule->View().state_hash);
      const auto dynamic_result =
          Consume(context, received.View(), backend, budget);
      context.Validate([&] {
        for (std::size_t i = 0; i < dynamic_result.size(); ++i) {
          ArrayRequire(std::abs(dynamic_result[i] - expected[i]) <=
                           1e-11 + 1e-10 * std::abs(expected[i]),
                       ArrayErrorCode::kNumeric);
        }
      });
#if defined(AUTOQC_USE_HDF5)
      context.Validate([&] {
        if (context.Rank() == input_root) {
          Runtime local_runtime;
          ExecutionContext serial(local_runtime);
          std::array<char, 160> path{};
          const auto nonce =
              std::chrono::steady_clock::now().time_since_epoch().count();
          const auto formatted = msg::format_to_n(path.data(), path.size() - 1,
                                                  "gto-input-{}-{}.h5",
                                                  as<unsigned>(backend), nonce);
          *formatted.out = '\0';
          const auto length = formatted.size;
          ArrayRequire(length > 0 && as<std::size_t>(length) < path.size());
          {
            HdfFile file(serial, budget.GetAllocator(), path.data(),
                         HdfFileMode::kCreateExclusive);
            MoleInput::Write(file, received.View(), budget.GetAllocator(),
                             1 << 20, 32);
            file.Close();
          }
          {
            HdfFile file(serial, budget.GetAllocator(), path.data(),
                         HdfFileMode::kReadOnly);
            const auto restored =
                MoleInput::Read(file, budget.GetAllocator(), 1 << 20, 32);
            file.Close();
            ArrayRequire(restored.View().state_hash ==
                         received.View().state_hash);
            const auto restored_result =
                Consume(serial, restored.View(), backend, budget, false, true);
            for (std::size_t i = 0; i < restored_result.size(); ++i) {
              ArrayRequire(std::abs(restored_result[i] - expected[i]) <=
                               1e-11 + 1e-10 * std::abs(expected[i]),
                           ArrayErrorCode::kNumeric);
            }
          }
          ArrayRequire(std::remove(path.data()) == 0);
          serial.Close();
          local_runtime.Shutdown();
        }
      });
#endif
      // A receiver's budget rejection must fail collectively before transfer.
      const auto view = received.View();
      bool failed = false;
      const auto before = budget.Stats().live_bytes;
      try {
        (void)MoleInput::Broadcast(
            context, context.Rank() == input_root ? &view : nullptr, input_root,
            budget.GetAllocator(), context.Rank() == 0 ? 0 : 1 << 20);
      } catch (const ArrayError&) {
        failed = true;
      }
      context.Require(failed && before == budget.Stats().live_bytes);
    }
    const auto live = budget.Stats().live_bytes;
    bool rejected = false;
    try {
      (void)Consume(context, molecule->View(), backend, budget, true);
    } catch (const ArrayError&) {
      rejected = true;
    }
    context.Require(rejected && live == budget.Stats().live_bytes);
  }
  context.Require(budget.Stats().live_bytes == 0);
  context.Close();
  runtime.Shutdown();
  return 0;
}
}  // namespace autoqc
namespace autoqc {
#if defined(AUTOQC_TEST_MPI)
static constexpr bool kConsumerMpi = true;
#else
static constexpr bool kConsumerMpi = false;
#endif
class GtoConsumer : public testing::TestWithParam<GtoBackend> {};
TEST_P(GtoConsumer, Serial) {
  EXPECT_EQ(CheckIntegralConsumer(GetParam(), false, kConsumerMpi), 0);
}
#ifdef _OPENMP
TEST_P(GtoConsumer, OpenMP) {
  EXPECT_EQ(CheckIntegralConsumer(GetParam(), true, kConsumerMpi), 0);
}
#endif
#if defined(AUTOQC_TEST_LIBCINT)
INSTANTIATE_TEST_SUITE_P(Libcint, GtoConsumer,
                         testing::Values(GtoBackend::kLibcint));
#endif
#if defined(AUTOQC_TEST_MD)
INSTANTIATE_TEST_SUITE_P(Md, GtoConsumer, testing::Values(GtoBackend::kMd));
#endif
#if defined(AUTOQC_TEST_LIBINTX)
INSTANTIATE_TEST_SUITE_P(Libintx, GtoConsumer,
                         testing::Values(GtoBackend::kLibintx));
#endif
}  // namespace autoqc
#endif

#if defined(AUTOQC_TEST_SDK) && !defined(AUTOQC_TEST_MPI) && defined(__unix__)
#include <stdlib.h>
#include <unistd.h>
namespace autoqc {
TEST(SdkDeathTest, ResourceBootstrap) {
  ASSERT_EXIT(
      {
        ASSERT_EQ(setenv("AUTOQC_MEMORY", "1", 1), 0);
        EXPECT_THROW(AcquireDefaultResources(), std::bad_alloc);
        ASSERT_EQ(setenv("AUTOQC_MEMORY", "invalid", 1), 0);
        EXPECT_THROW(AcquireDefaultResources(), ArrayError);
        ASSERT_EQ(setenv("AUTOQC_MEMORY", "1MiB", 1), 0);
        ASSERT_EQ(setenv("AUTOQC_THREADS", "2", 1), 0);
        {
          const auto first = AcquireDefaultResources();
          EXPECT_EQ(first->Limit(), std::size_t{1024} * 1024);
          EXPECT_EQ(first->Threads(), 2);
          ASSERT_EQ(setenv("AUTOQC_MEMORY", "2MiB", 1), 0);
          ASSERT_EQ(setenv("AUTOQC_THREADS", "3", 1), 0);
          const auto second = AcquireDefaultResources();
          EXPECT_EQ(first, second);
          EXPECT_EQ(second->Limit(), std::size_t{1024} * 1024);
        }
        const auto again = AcquireDefaultResources();
        EXPECT_EQ(again->Limit(), std::size_t{1024} * 1024);
        EXPECT_EQ(again->Threads(), 2);
        _exit(testing::Test::HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0), "");
}
}  // namespace autoqc
#endif

#if defined(AUTOQC_TEST_MPI)
int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::GtoConsumerRuntime(true), &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int result = 1;
  try {
    result = RUN_ALL_TESTS();
#if defined(AUTOQC_USE_MPI)
    int global = 1;
    MPI_Allreduce(&result, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    result = global;
#endif
    runtime.Shutdown();
  } catch (...) {
#if defined(AUTOQC_USE_MPI)
    MPI_Abort(MPI_COMM_WORLD, 3);
#endif
    return 3;
  }
  return result;
} catch (...) {
#if defined(AUTOQC_USE_MPI)
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized) {
    MPI_Abort(MPI_COMM_WORLD, 3);
  }
#endif
  return 3;
}

#endif

#ifdef AUTOQC_TEST_SDK
namespace autoqc {
DefaultResourceLease HeaderResourceLeaseFromOtherTu();

TEST(MoleFluent, HeaderResourcesAreSharedAcrossTranslationUnits) {
  const auto local = AcquireDefaultResources();
  const auto remote = HeaderResourceLeaseFromOtherTu();
  ASSERT_EQ(local, remote);
  const auto before = local->Stats().live_bytes;
  {
    auto memory = Buffer<double>::Create(local->GetAllocator(), 4);
    ASSERT_TRUE(memory);
    EXPECT_EQ(remote->Stats().live_bytes, before + 4 * sizeof(double));
  }
  EXPECT_EQ(remote->Stats().live_bytes, before);
}

TEST(MoleFluent, SharedProgramAdmissionRollbackAndConcurrentOwners) {
  static const std::array<int, 2> kIdentity{};
  struct Program {
    static constexpr std::size_t StaticBytes() {
      return 4096;
    }
    static const void* StaticIdentity() {
      return &kIdentity[0];
    }
  };
  struct NoProgram {};
  const auto process = AcquireDefaultResources();
  const auto process_bytes = process->ProgramBytes();
  const auto initial_allocations = process->Stats().allocations;
  const std::shared_ptr<const MoleOwner> no_owner;
  {
    auto empty = ReserveProgramBytes<NoProgram>(no_owner);
    EXPECT_EQ(empty.first.Bytes(), 0U);
    EXPECT_EQ(empty.second.Bytes(), 0U);
  }
  EXPECT_THROW(ReserveProgramBytes<Program>(no_owner), ArrayError);
  EXPECT_EQ(process->Stats().allocations, initial_allocations);
  constexpr auto spec =
      Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").MaxMemory(1);
  const auto first = spec.Build(), second = spec.Build();
  const auto a = first.ResourceOwner(), b = second.ResourceOwner();
  const auto live = process->Stats().live_bytes;
  EXPECT_THROW(a->ReserveProgramBytes(&kIdentity[1], first.MaxMemoryBytes()),
               ArrayError);
  EXPECT_EQ(a->ProgramBytes(), 0U);
  EXPECT_EQ(process->ProgramBytes(), process_bytes);
  EXPECT_EQ(process->Stats().live_bytes, live);
  {
    auto provisional = ReserveProgramBytes<Program>(a);
    const auto count = process->Stats().allocations;
    auto same = a->ReserveProgramBytes(&kIdentity[0], 4096);
    EXPECT_EQ(process->Stats().allocations, count);
    auto other = ReserveProgramBytes<Program>(b);
    EXPECT_EQ(a->ProgramBytes(), 4096U);
    EXPECT_EQ(b->ProgramBytes(), 4096U);
    EXPECT_EQ(process->ProgramBytes(), process_bytes + 4096);
  }
  EXPECT_EQ(a->ProgramBytes(), 0U);
  EXPECT_EQ(b->ProgramBytes(), 0U);
  EXPECT_EQ(process->ProgramBytes(), process_bytes);
  EXPECT_EQ(process->Stats().live_bytes, live);
#ifdef _OPENMP
#pragma omp parallel num_threads(4)
#endif
  {
    const auto& owner =
#ifdef _OPENMP
        omp_get_thread_num() % 2 ? a : b;
#else
        a;
#endif
    auto held = ReserveProgramBytes<Program>(owner);
#ifdef _OPENMP
#pragma omp barrier
#endif
    EXPECT_EQ(process->ProgramBytes(), process_bytes + 4096);
    held.first.Commit();
    held.second.Commit();
  }
  EXPECT_EQ(a->ProgramBytes(), 4096U);
#ifdef _OPENMP
  EXPECT_EQ(b->ProgramBytes(), 4096U);
#endif
  const auto allocations = process->Stats().allocations;
  {
    auto hit = ReserveProgramBytes<Program>(a);
    EXPECT_EQ(process->Stats().allocations, allocations);
  }
  EXPECT_EQ(process->ProgramBytes(), process_bytes + 4096);
}
}  // namespace autoqc
#endif
