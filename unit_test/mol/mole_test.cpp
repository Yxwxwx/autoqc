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
#include <numbers>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "CcPvdz.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole_io.hpp"
#include "utils/allocator.hpp"
#include "utils/kramers.hpp"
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
#include <complex>
#include <limits>
#include <numbers>

#include "Primitive.hpp"
#include "Sto3g.hpp"
#include "utils/memory_plan.hpp"
#endif
#if defined(AUTOQC_TEST_CONSUMER)
#include <optional>
#include <vector>
#endif
#if defined(AUTOQC_TEST_SDK) && !defined(AUTOQC_TEST_MPI)
#include <barrier>
#include <string>
#include <thread>
#include <type_traits>

#include "mol/atomic.hpp"
#include "mol/mole_builder.hpp"
#include "mol/selection.hpp"
#endif
#if defined(AUTOQC_TEST_LIBCINT) && !defined(AUTOQC_TEST_MPI)
#include <functional>
#endif
#if (defined(AUTOQC_TEST_LIBCINT) || defined(AUTOQC_TEST_MD)) && \
    !defined(AUTOQC_TEST_MPI)
#include <type_traits>
#endif
#if (defined(AUTOQC_TEST_MD) || defined(AUTOQC_TEST_LIBINTX)) && \
    !defined(AUTOQC_TEST_MPI) && defined(_OPENMP)
#include <omp.h>
#endif
#if defined(AUTOQC_TEST_LIBINTX) && !defined(AUTOQC_TEST_MPI)
#include <exception>

#include <libintx/config.h>
#endif
#if defined(AUTOQC_TEST_MD) && !defined(AUTOQC_TEST_MPI)
#include <cfenv>
#include <stdexcept>

#include "mdgint/boys.hpp"
#include "mdgint/mdgint.hpp"
#include "mdgint/runtime.hpp"
#if defined(MDGINT_RUNTIME_SIMD) || \
    (defined(MDGINT_SIMD_WIDTH) && MDGINT_SIMD_WIDTH > 1)
#include "utils/simd.hpp"
#endif
#if defined(_OPENMP) && defined(AUTOQC_BLAS_THREADED) && defined(AUTOQC_USE_MKL)
#include <mkl_service.h>

#include <exception>
#endif
#endif

#if !defined(AUTOQC_TEST_MPI)
// basis

namespace autoqc {
static constexpr std::string_view kBasis =
    "BASIS \"ao basis\" SPHERICAL PRINT\nH S\n2 1 0\n1 0 1\nH P\n.5 1\nEND\n";

static BasisData Parse(std::string_view text) {
  auto result = BasisData::ParseNwchem(text, "test.nwchem", SystemAllocator());
  if (!result) {
    throw ArrayError(ArrayErrorCode::kWorkspace);
  }
  return std::move(result).Value();
}
TEST(Basis, RawContractionMajorAndCounts) {
  const auto counts = InspectNwchem(kBasis, "test.nwchem");
  EXPECT_EQ(counts.shells, 2);
  EXPECT_EQ(counts.exponents, 3);
  EXPECT_EQ(counts.coefficients, 5);
  auto basis = Parse(kBasis);
  const auto view = basis.View();
  ValidateBasis(view);
  EXPECT_EQ(view.shells[0].nctr, 2);
  EXPECT_EQ(view.shells[1].l, 1);
  EXPECT_EQ(view.shells[1].coefficient_offset, 4);
  const std::array expected{1., 0., 0., 1., 1.};
  EXPECT_TRUE(
      std::equal(expected.begin(), expected.end(), view.coefficients.begin()));
}
TEST(Basis, SourceSha256KnownVectors) {
  const auto hex = [](BasisDigest digest) {
    std::array<char, 65> result{};
    constexpr std::string_view digits = "0123456789abcdef";
    for (std::size_t i = 0; i < digest.size(); ++i) {
      result[2 * i] = digits[digest[i] >> 4];
      result[2 * i + 1] = digits[digest[i] & 15];
    }
    return result;
  };
  EXPECT_STREQ(
      hex(BasisSourceHash("")).data(),
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_STREQ(
      hex(BasisSourceHash("abc")).data(),
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_STREQ(
      hex(BasisSourceHash(
              "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"))
          .data(),
      "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}
TEST(Basis, BomCommentsCrLfSpAndFortranNumbers) {
  const auto basis = Parse(
      "\xef\xbb\xbf# source\r\nBaSiS \"ao basis\" CaRtEsIaN NOPRINT\r\n"
      "C SP ! split\r\n+2D+0 .5d0 0\r\n1e0 0 -1E-1 # row\r\nEND\r\n");
  const auto view = basis.View();
  ASSERT_EQ(view.shells.size(), 2);
  EXPECT_EQ(view.shells[0].element, 6);
  EXPECT_EQ(view.shells[1].l, 1);
  EXPECT_EQ(view.coefficients[3], -.1);
  EXPECT_EQ(view.representation, AoRepresentation::kCartesian);
}
TEST(Basis, HighAngularAndExplicitLegacyDialect) {
  auto basis = Parse("BASIS SPHERICAL\nNe L\n1 1\nNe E\n.1 1\nEND");
  EXPECT_EQ(basis.View().shells[0].l, 8);
  EXPECT_EQ(basis.View().shells[1].l, 24);
  const auto legacy = BasisData::ParseNwchem(
      "Ne L\n1 1 .5", "body", SystemAllocator(),
      {NwchemDialect::kLegacySp, AoRepresentation::kSpherical});
  ASSERT_TRUE(legacy);
  EXPECT_EQ(legacy.Value().View().shells[1].l, 1);
  EXPECT_THROW(InspectNwchem("H S\n1 1", "body"), BasisError);
  EXPECT_THROW(
      InspectNwchem("H S\n1 1", "body", {{}, AoRepresentation::kSpherical}),
      BasisError);
}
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
  try {
    (void)InspectNwchem("BASIS SPHERICAL\nO S\n1 .bad\nEND", "bad.nwchem");
    FAIL();
  } catch (const BasisError& error) {
    EXPECT_NE(
        std::string_view(error.what()).find("bad.nwchem:3: element=8 shell=0"),
        std::string_view::npos);
  }
}
TEST(Basis, AllocationFailuresReleasePartialPayload) {
  const auto bytes = InspectNwchem(kBasis, "test").Bytes();
  for (const auto limit :
       {std::size_t{0}, sizeof(RadialShell) * 2, bytes - 1, bytes}) {
    BudgetAllocator budget(SystemAllocator(), limit);
    {
      auto parsed =
          BasisData::ParseNwchem(kBasis, "test", budget.GetAllocator());
      EXPECT_EQ(static_cast<bool>(parsed), limit == bytes);
      if (parsed) {
        EXPECT_EQ(budget.Stats().live_bytes, bytes);
      }
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0);
  }
}
TEST(Basis, SeparateSourceValueAndLayoutIdentities) {
  const auto first = Parse("BASIS SPHERICAL\nH S\n1 1\nEND");
  const auto comment = Parse("# origin\nBASIS SPHERICAL\nH S\n1.0 1D0\nEND");
  const auto changed = Parse("BASIS SPHERICAL\nH S\n2 1\nEND");
  const auto a = first.View().identity, b = comment.View().identity,
             c = changed.View().identity;
  EXPECT_NE(a.source_hash, b.source_hash);
  EXPECT_EQ(a.value_hash, b.value_hash);
  EXPECT_EQ(a.layout_hash, b.layout_hash);
  EXPECT_NE(a.value_hash, c.value_hash);
  EXPECT_EQ(a.layout_hash, c.layout_hash);
}
TEST(Basis, StableExactDecontractionSkipsUnusedRows) {
  const auto basis = Parse(
      "BASIS SPHERICAL\nNe S\n4 0 0\n2 1 0\n1 0 1\nNe S\n2 "
      "1\n1.0000000000000002 1\nNe P\n2 1\nEND");
  auto result = BasisData::Uncontract(basis.View(), SystemAllocator());
  ASSERT_TRUE(result);
  const auto view = result.Value().View();
  ASSERT_EQ(view.shells.size(), 4);
  EXPECT_EQ(view.exponents[0], 2);
  EXPECT_EQ(view.exponents[1], 1);
  EXPECT_GT(view.exponents[2], 1);
  EXPECT_EQ(view.shells[3].l, 1);
  EXPECT_EQ(view.identity.transform, BasisTransform::kUncontract);
  EXPECT_EQ(view.identity.source_hash, basis.View().identity.source_hash);
  auto repeated = BasisData::Uncontract(view, SystemAllocator());
  ASSERT_TRUE(repeated);
  EXPECT_EQ(repeated.Value().View().identity, view.identity);
}
TEST(Basis, ExternalDataBoundsAndOverflow) {
  const std::array<double, 1> data{1};
  std::array<RadialShell, 1> shells{{{1, 0, 1, 1, 0, 0}}};
  const BasisView view{shells, data, data, {}};
  EXPECT_NO_THROW(ValidateBasis(view));
  shells[0].coefficient_offset = kMaxAllocation;
  EXPECT_THROW(ValidateBasis(view), ArrayError);
  shells[0] = {1, 0, kMaxAllocation, 2, 0, 0};
  EXPECT_THROW(ValidateBasis(view), ArrayError);
  EXPECT_THROW(AngularSize(kMaxAllocation, AoRepresentation::kSpinor),
               ArrayError);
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
TEST(BasisLayout, RepositoryFilesMatchCompiledPayloadsAndWaterLayouts) {
  constexpr std::array cc{kCcPvdz}, sto{kSto3g};
  constexpr auto cc_counts = CountBasisLayout(kWaterCenters, cc);
  constexpr auto sto_counts = CountBasisLayout(kWaterCenters, sto);
  static_assert(cc_counts.nao == std::array<std::size_t, 3>{25, 24, 48});
  static_assert(sto_counts.nao == std::array<std::size_t, 3>{7, 7, 14});
  constexpr auto water =
      MakeStaticBasisLayout<cc_counts.shells>(kWaterCenters, cc);
  static_assert(water.ao_loc[1].back() == 24 && cc_counts.shells == 7);
  static_assert(sto_counts.shells == 5);
  const std::array paths{AUTOQC_BASIS_CATALOG_DIR "/cc-pvdz.1.nw",
                         AUTOQC_BASIS_CATALOG_DIR "/sto-3g.1.nw"};
  const std::array embedded{CcPvdzBasis(), Sto3gBasis()};
  for (std::size_t i = 0; i < paths.size(); ++i) {
    auto text =
        ReadBasisText(paths[i], SystemAllocator(), std::size_t{1024} * 1024);
    ASSERT_TRUE(text);
    auto parsed =
        BasisData::ParseNwchem({text.Value().Data(), text.Value().Size()},
                               paths[i], SystemAllocator());
    ASSERT_TRUE(parsed);
    const auto dynamic = parsed.Value().View();
    EXPECT_EQ(dynamic.identity, embedded[i].identity);
    EXPECT_TRUE(std::ranges::equal(dynamic.shells, embedded[i].shells));
    EXPECT_TRUE(std::ranges::equal(dynamic.exponents, embedded[i].exponents));
    EXPECT_TRUE(
        std::ranges::equal(dynamic.coefficients, embedded[i].coefficients));
    const std::array bases{dynamic};
    const auto counts = CountBasisLayout(kWaterCenters, bases);
    EXPECT_EQ(counts.nao, i == 0 ? cc_counts.nao : sto_counts.nao);
    EXPECT_EQ(counts.shells, i == 0 ? cc_counts.shells : sto_counts.shells);
    const std::array absent{CenterBasis{118, 0}};
    EXPECT_THROW(CountBasisLayout(absent, bases), ArrayError);
  }
}
TEST(BasisLayout, StaticCompiledPayloadAndRuntimeLayoutAgree) {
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
TEST(BasisLayout, CompiledDimensionsBindExistingMemoryPlan) {
  BudgetAllocator budget(SystemAllocator(), kFockPlan.Bytes());
  auto storage = kFockPlan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(storage);
  ModuleResources resources(kFockPlan, storage.Value().Span());
  resources.BeginPhase(0);
  const auto fock = resources.Get<std::complex<double>>(0);
  const auto n = kLayoutCounts.nao[2];
  NDArray<std::complex<double>, 2> matrix(fock, {n, n});
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      matrix.At({i, j}) = {static_cast<double>(i + j),
                           static_cast<double>(i) - static_cast<double>(j)};
    }
  }
  EXPECT_EQ(matrix.At({5, 7}), std::complex<double>(12, -2));
  EXPECT_EQ(budget.Stats().live_bytes, kFockPlan.Bytes());
  BudgetAllocator insufficient(SystemAllocator(), kFockPlan.Bytes() - 1);
  EXPECT_FALSE(kFockPlan.Allocate(insufficient.GetAllocator()));
}
TEST(BasisLayout, MissingElementAndCapacityRejected) {
  const std::array missing{CenterBasis{118, 0}};
  EXPECT_THROW(CountBasisLayout(missing, kWaterBases), ArrayError);
  EXPECT_THROW(MakeStaticBasisLayout<1>(kWaterCenters, kWaterBases),
               ArrayError);
}

TEST(BasisLayout, RepositoryTextAndLinkedPayloadHaveIdenticalValues) {
  auto loaded = ReadBasisText(AUTOQC_BASIS_CATALOG_DIR "/cc-pvdz.1.nw",
                              SystemAllocator(), 1 << 20);
  ASSERT_TRUE(loaded);
  const auto& text = loaded.Value();
  auto dynamic = BasisData::ParseNwchem({text.Data(), text.Size()}, "cc-pvdz",
                                        SystemAllocator());
  ASSERT_TRUE(dynamic);
  const auto parsed = dynamic.Value().View(), embedded = CcPvdzBasis();
  EXPECT_EQ(parsed.identity, embedded.identity);
  EXPECT_EQ(parsed.shells.size(), embedded.shells.size());
  EXPECT_EQ(parsed.exponents.size(), embedded.exponents.size());
  EXPECT_EQ(parsed.coefficients.size(), embedded.coefficients.size());
  EXPECT_TRUE(std::equal(parsed.shells.begin(), parsed.shells.end(),
                         embedded.shells.begin(), embedded.shells.end()));
  EXPECT_TRUE(std::equal(parsed.exponents.begin(), parsed.exponents.end(),
                         embedded.exponents.begin(), embedded.exponents.end()));
  EXPECT_TRUE(std::equal(parsed.coefficients.begin(), parsed.coefficients.end(),
                         embedded.coefficients.begin(),
                         embedded.coefficients.end()));
  auto primitive = BasisData::Uncontract(parsed, SystemAllocator());
  ASSERT_TRUE(primitive);
  EXPECT_EQ(primitive.Value().View().identity, PrimitiveBasis().identity);
}
TEST(BasisLayout, SpShellsAndDecontractedNe) {
  const auto sto = Sto3gBasis();
  const auto carbon = std::ranges::find_if(
      sto.shells, [](const auto& shell) { return shell.element == 6; });
  ASSERT_NE(carbon, sto.shells.end());
  ASSERT_GE(sto.shells.end() - carbon, 3);
  EXPECT_EQ(carbon[1].l, 0);
  EXPECT_EQ(carbon[2].l, 1);
  constexpr std::array ne{CenterBasis{10, 0}};
  constexpr std::array manifests{kPrimitive};
  constexpr auto counts = CountBasisLayout(ne, manifests);
  static_assert(counts.shells == 14 && counts.nao[1] == 26);
  EXPECT_EQ(PrimitiveBasis().identity.transform, BasisTransform::kUncontract);
}
TEST(BasisLayout, PayloadRejectsMismatchedHeaderIdentity) {
  auto stale = kCcPvdz.identity;
  stale.value_hash[0] ^= 1;
  EXPECT_THROW(CcPvdzBasis(stale), ArrayError);
}
}  // namespace autoqc

namespace autoqc {
TEST(BasisLayout, SyntheticContractionUsesPlannedCallerOwnedArrays) {
  using Complex = std::complex<double>;
  constexpr auto n = kLayoutCounts.nao[2];
  constexpr auto request =
      ModuleMemorySlot::For<Complex>(n * n, 0, 1, MemoryPurpose::kPersistent);
  constexpr auto plan =
      ModuleMemoryPlan<3>::Prepare(std::array{request, request, request});
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto storage = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(storage);
  ModuleResources resources(plan, storage.Value().Span());
  resources.BeginPhase(0);
  NDArray<Complex, 2> left(resources.Get<Complex>(0), {n, n});
  NDArray<Complex, 2> right(resources.Get<Complex>(1), {n, n});
  NDArray<Complex, 2> output(resources.Get<Complex>(2), {n, n});
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      left.At({i, j}) = {static_cast<double>(i + 1) / 64,
                         static_cast<double>(j) / 128};
      right.At({i, j}) = {static_cast<double>(j + 1) / 32,
                          -static_cast<double>(i) / 128};
    }
  }
  const auto allocations = budget.Stats().allocations;
  EXPECT_EQ(MatmulWorkspace(left, right, output), 0);
  MatmulInto(left, right, output);
  double max_error = 0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      Complex reference{};
      for (std::size_t k = 0; k < n; ++k) {
        reference += left.At({i, k}) * right.At({k, j});
      }
      max_error = std::max(max_error, std::abs(output.At({i, j}) - reference));
    }
  }
  EXPECT_LE(max_error, 1e-11);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  RecordProperty("max_absolute_error", max_error);
  RecordProperty("controlled_payload_bytes", static_cast<int>(plan.Bytes()));
}
}  // namespace autoqc

namespace autoqc {
TEST(BasisLayout, ExplicitTextLoadingChecksInputAndAllocationBudgets) {
  constexpr const char* path = AUTOQC_BASIS_CATALOG_DIR "/cc-pvdz.1.nw";
  BudgetAllocator budget(SystemAllocator(), 1);
  EXPECT_THROW((void)ReadBasisText(path, budget.GetAllocator(), 1), BasisError);
  EXPECT_EQ(budget.Stats().allocations, 0);
  EXPECT_FALSE(ReadBasisText(path, budget.GetAllocator(), 1 << 20));
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  EXPECT_THROW((void)ReadBasisText("/autoqc/nonexistent-basis.nwchem",
                                   SystemAllocator(), 1 << 20),
               BasisError);
}
}  // namespace autoqc
#endif

#if !defined(AUTOQC_TEST_MPI)
// mole
namespace autoqc {
static constexpr std::array kAssignments{CenterBasis{8, 0}, CenterBasis{1, 0},
                                         CenterBasis{1, 0}};
static constexpr std::array kNuclei{
    NuclearCenter{{.1, -.2, .3}, 8, NuclearModel::kPoint, 0},
    NuclearCenter{{.7, .4, -.1}, 1, NuclearModel::kPoint, 0},
    NuclearCenter{{-.5, .6, .8}, 1, NuclearModel::kPoint, 0}};
static constexpr std::array kManifests{kCcPvdz};
static constexpr auto kMoleCounts = CountBasisLayout(kAssignments, kManifests);
static constexpr auto kLayout =
    MakeStaticBasisLayout<kMoleCounts.shells>(kAssignments, kManifests);

TEST(Mole, StaticAndDynamicViewsAndExplicitMemory) {
  const std::array bases{CcPvdzBasis()};
  const auto plan = Mole::Plan(kAssignments, bases);
  BudgetAllocator budget(SystemAllocator(), plan.payload_bytes);
  {
    const Mole molecule(kAssignments, bases, kNuclei, 0, LengthUnit::kBohr,
                        budget.GetAllocator());
    EXPECT_NO_THROW(molecule.RequireLayout(kLayout.View()));
    const auto view = molecule.View();
    EXPECT_EQ(view.electrons, 10);
    EXPECT_EQ(view.layout.counts.nao[1], 24);
    EXPECT_EQ(view.layout.ao_loc[1].back(), 24);
    EXPECT_EQ(view.layout.shells[3].center, 1);
    EXPECT_EQ(view.centers[0].position, kNuclei[0].position);
    EXPECT_EQ(view.bases[0].exponents.data(), bases[0].exponents.data());
    EXPECT_EQ(budget.Stats().live_bytes, plan.payload_bytes);
    const auto allocations = budget.Stats().allocations;
    for (int i = 0; i < 50; ++i) {
      EXPECT_EQ(molecule.View().electrons, 10);
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  BudgetAllocator small(SystemAllocator(), plan.payload_bytes - 1);
  EXPECT_THROW(Mole(kAssignments, bases, kNuclei, 0, LengthUnit::kBohr,
                    small.GetAllocator()),
               std::bad_alloc);
  EXPECT_EQ(small.Stats().live_bytes, 0);
}
TEST(Mole, GeometryAndNuclearStateCreateNewIdentities) {
  const std::array bases{CcPvdzBasis()};
  const Mole original(kAssignments, bases, kNuclei, 0, LengthUnit::kBohr,
                      SystemAllocator());
  auto nuclei = kNuclei;
  nuclei[1].position[0] += .01;
  const auto changed =
      original.WithGeometry(nuclei, LengthUnit::kBohr, SystemAllocator());
  EXPECT_EQ(changed.View().layout_hash, original.View().layout_hash);
  EXPECT_NE(changed.View().state_hash, original.View().state_hash);
  EXPECT_EQ(original.View().centers[1].position, kNuclei[1].position);
  nuclei = kNuclei;
  nuclei[0].model = NuclearModel::kGaussian;
  nuclei[0].zeta = 2e8;
  const auto finite =
      original.WithGeometry(nuclei, LengthUnit::kBohr, SystemAllocator());
  EXPECT_NE(finite.View().state_hash, original.View().state_hash);
  const auto same =
      original.WithGeometry(kNuclei, LengthUnit::kBohr, SystemAllocator());
  EXPECT_EQ(same.View().state_hash, original.View().state_hash);
  const auto frame = MakeAOFrame(original.View(), AoRepresentation::kSpherical);
  EXPECT_NE(frame, MakeAOFrame(changed.View(), AoRepresentation::kSpherical));
  EXPECT_EQ(frame, MakeAOFrame(finite.View(), AoRepresentation::kSpherical));
  EXPECT_EQ(frame, MakeAOFrame(same.View(), AoRepresentation::kSpherical));
  EXPECT_NE(frame, MakeAOFrame(original.View(), AoRepresentation::kSpinor));
  const Mole ion(kAssignments, bases, kNuclei, 1, LengthUnit::kBohr,
                 SystemAllocator(), 17);
  EXPECT_EQ(frame, MakeAOFrame(ion.View(), AoRepresentation::kSpherical));
}
TEST(Mole, UnitsGhostAndMixedCenterBases) {
  const std::array bases{CcPvdzBasis(), Sto3gBasis()};
  auto atoms = kAssignments;
  atoms[2].basis_slot = 1;
  auto nuclei = kNuclei;
  nuclei[2].charge = 0;
  nuclei[0].position = {kBohrInAngstrom, 0, 0};
  const Mole molecule(atoms, bases, nuclei, -1, LengthUnit::kAngstrom,
                      SystemAllocator());
  const auto view = molecule.View();
  EXPECT_EQ(view.electrons, 10);
  EXPECT_EQ(view.centers[0].position[0], 1);
  EXPECT_EQ(view.layout.counts.nao[1], 20);
  EXPECT_EQ(view.assignments[2].element, 1);
  EXPECT_EQ(view.centers[2].charge, 0);
  EXPECT_THROW(molecule.RequireLayout(kLayout.View()), ArrayError);
}
TEST(Mole, PreflightRejectsBadValuesAndStaleBasisIdentity) {
  const std::array bases{CcPvdzBasis()};
  BudgetAllocator budget(SystemAllocator());
  auto nuclei = kNuclei;
  nuclei[0].position[1] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(Mole(kAssignments, bases, nuclei, 0, LengthUnit::kBohr,
                    budget.GetAllocator()),
               ArrayError);
  nuclei = kNuclei;
  nuclei[0].model = NuclearModel::kGaussian;
  EXPECT_THROW(Mole(kAssignments, bases, nuclei, 0, LengthUnit::kBohr,
                    budget.GetAllocator()),
               ArrayError);
  EXPECT_THROW(Mole(kAssignments, bases, kNuclei, 11, LengthUnit::kBohr,
                    budget.GetAllocator()),
               ArrayError);
  auto stale = bases;
  stale[0].identity.value_hash[0] ^= 1;
  EXPECT_THROW(Mole(kAssignments, stale, kNuclei, 0, LengthUnit::kBohr,
                    budget.GetAllocator()),
               ArrayError);
  EXPECT_EQ(budget.Stats().allocations, 0);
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

TEST(MoleSelection, IndependentNuclearAndFloatingBasisCenters) {
  const auto mol = kIndependentNuclearDefinition.Build();
  const auto input = mol.View();
  EXPECT_FALSE(input.assignments[0].HasBasis());
  EXPECT_FALSE(input.assignments[1].HasBasis());
  EXPECT_TRUE(input.assignments[2].HasBasis());
  EXPECT_EQ(input.electrons, 2U);
  const auto nuclei = SelectNuclearSources(mol, "H");
  EXPECT_EQ(nuclei.Size(), 2U);
  EXPECT_EQ(SelectAOs(mol, SelectCenters(mol, nuclei)).Size(), 0U);
  EXPECT_THROW(MakeNuclearSourceId(input, 2), ArrayError);
  const auto floating =
      SelectCenters(mol, {MakeCenterId(input, 3), MakeCenterId(input, 2)});
  const std::array<std::size_t, 2> expected{1, 0};
  const auto floating_aos = SelectAOs(mol, floating);
  EXPECT_TRUE(std::ranges::equal(floating_aos.Indices(), expected));
  const auto selected =
      SelectCenters(mol, {MakeCenterId(input, 2), MakeCenterId(input, 0)});
  const auto fragment = MakeFragment(
      mol, selected, FragmentSpec(0, 1, FragmentNuclei::kSelectedOnly));
  EXPECT_EQ(fragment.Molecule().NumAOs(AoRepresentation::kSpherical), 1U);
  EXPECT_EQ(fragment.Molecule().View().electrons, 1U);
  EXPECT_TRUE(fragment.Molecule().View().assignments[0].HasBasis());
  EXPECT_FALSE(fragment.Molecule().View().assignments[1].HasBasis());
  const auto fragment_aos = fragment.AOs();
  EXPECT_EQ(fragment_aos.Indices()[0], 0U);
  const auto atom = BuildAtomicProblem(mol, MakeAtomId(input, 0));
  EXPECT_EQ(atom.NumAOs(AoRepresentation::kSpherical), 0U);
  EXPECT_EQ(atom.View().electrons, 1U);
  std::array<NuclearCenter, 4> moved{};
  std::ranges::copy(input.centers, moved.begin());
  moved[0].position[0] += .1;
  const auto displaced = mol.WithGeometry(moved, LengthUnit::kBohr);
  EXPECT_NE(displaced.View().state_hash, input.state_hash);
  EXPECT_EQ(MakeAOFrame(displaced.View(), AoRepresentation::kSpherical),
            MakeAOFrame(input, AoRepresentation::kSpherical));
  EXPECT_THROW(ValidateMolecularId(displaced.View(), nuclei.At(0)), ArrayError);
  moved[2].position[0] += .1;
  const auto basis_displaced = mol.WithGeometry(moved, LengthUnit::kBohr);
  EXPECT_NE(MakeAOFrame(basis_displaced.View(), AoRepresentation::kSpherical),
            MakeAOFrame(input, AoRepresentation::kSpherical));
}
TEST(Mole, NoBasisIsExplicitAndDefaultIdentitiesRemainCompatible) {
  const auto bare = Mole::Create().Nucleus("He", 0, 0, 0).MaxMemory(4).Build();
  EXPECT_EQ(bare.NumAOs(AoRepresentation::kSpherical), 0U);
  EXPECT_TRUE(bare.View().bases.empty());
  EXPECT_EQ(bare.View().electrons, 2U);
  EXPECT_EQ(IdentifyMole(bare.View()).state, bare.View().state_hash);
  EXPECT_THROW(Mole::Create().Atom("H", 0, 0, 0).Build(), BasisError);
  EXPECT_THROW(Mole::Create().Nucleus("H", 0, 0, 0).NoBasis(1), ArrayError);
  const std::array<CenterBasis, 1> invalid{{{1, kNoBasis - 1}}};
  EXPECT_THROW(CountBasisLayout(invalid, std::span<const BasisView>{}),
               ArrayError);
  const std::array<CenterBasis, 1> none{{{1, kNoBasis}}};
  EXPECT_EQ(CountBasisLayout(none, std::span<const BasisView>{}).nao[1], 0U);
  const std::array<BasisManifest, 0> manifests{};
  constexpr std::array<CenterBasis, 1> no_basis{{{1, kNoBasis}}};
  const auto layout = MakeStaticBasisLayout<0>(no_basis, manifests);
  EXPECT_EQ(layout.atom_shell_offsets[1], 0U);
}
TEST(MoleInput, NoBasisVersionThreePayloadAndCorruption) {
  BudgetAllocator tracked(SystemAllocator());
  {
    const auto mol = kIndependentNuclearDefinition.Build();
    auto payload =
        MoleInput::Payload::Pack(mol.View(), tracked.GetAllocator(), 1 << 20);
    EXPECT_EQ(payload.header[1], 3U);
    EXPECT_EQ(payload.words.Span()[10],
              std::numeric_limits<std::uint64_t>::max());
    const MoleInput restored(std::move(payload), tracked.GetAllocator(),
                             1 << 20);
    EXPECT_EQ(restored.View().state_hash, mol.View().state_hash);
    EXPECT_FALSE(restored.View().assignments[0].HasBasis());
    EXPECT_EQ(restored.View().layout.counts.nao[1], 2U);
    for (int kind = 0; kind < 3; ++kind) {
      auto bad =
          MoleInput::Payload::Pack(mol.View(), tracked.GetAllocator(), 1 << 20);
      if (kind == 0) {
        bad.header[1] = 2;
      }
      if (kind == 1) {
        bad.words.Span()[10] = std::numeric_limits<std::uint64_t>::max() - 1;
      }
      if (kind == 2) {
        bad.header[1] = 4;
      }
      EXPECT_THROW((MoleInput(std::move(bad), tracked.GetAllocator(), 1 << 20)),
                   ArrayError);
    }
    const auto bare = Mole::Create().Nucleus("He", 0, 0, 0).Build();
    auto packed =
        MoleInput::Payload::Pack(bare.View(), tracked.GetAllocator(), 1 << 20);
    EXPECT_EQ(packed.header[3], 0U);
    const MoleInput pure(std::move(packed), tracked.GetAllocator(), 1 << 20);
    EXPECT_EQ(pure.View().electrons, 2U);
    EXPECT_TRUE(pure.View().bases.empty());
    auto limited =
        MoleInput::Payload::Pack(mol.View(), tracked.GetAllocator(), 1 << 20);
    EXPECT_THROW((MoleInput(std::move(limited), tracked.GetAllocator(), 1)),
                 ArrayError);
  }
  EXPECT_EQ(tracked.Stats().live_bytes, 0U);
}

TEST(MoleSelection, TypedDomainsOrderGhostsAndAOAddresses) {
  static_assert(!std::is_convertible_v<CenterId, AtomId>);
  static_assert(!std::is_convertible_v<NuclearSourceId, CenterId>);
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, -1.43, 1.1)
                       .GhostAtom("H", 0, 1.43, 1.1)
                       .Bohr()
                       .Basis("cc-pvdz", 1)
                       .BasisForAtom(1, "sto-3g")
                       .Nucleus(0, NuclearModel::kGaussian, 1e6)
                       .Charge(-1)
                       .MaxMemory(32)
                       .Build();
  EXPECT_EQ(SelectCenters(mol, "H").Size(), 2U);
  const auto atoms = SelectAtoms(mol, "H");
  const auto nuclei = SelectNuclearSources(mol, "H");
  ASSERT_EQ(atoms.Size(), 1U);
  ASSERT_EQ(nuclei.Size(), 1U);
  EXPECT_EQ(atoms.At(0), MakeAtomId(mol.View(), 1));
  EXPECT_EQ(nuclei.At(0), MakeNuclearSourceId(mol.View(), 1));
  const auto physical = SelectCenters(mol, atoms);
  EXPECT_EQ(physical.At(0), MakeCenterId(mol.View(), 1));
  EXPECT_THROW(MakeAtomId(mol.View(), 2), ArrayError);
  EXPECT_THROW(MakeNuclearSourceId(mol.View(), 2), ArrayError);
  const auto chosen = SelectCenters(
      mol, {MakeCenterId(mol.View(), 2), MakeCenterId(mol.View(), 0)});
  const auto shells = SelectShells(mol, chosen);
  const std::array<std::size_t, 5> expected_shells{4, 5, 0, 1, 2};
  EXPECT_TRUE(std::ranges::equal(shells.Indices(), expected_shells));
  const auto aos = SelectAOs(mol, chosen);
  const auto shell_aos = SelectAOs(mol, shells);
  const std::array<std::size_t, 19> expected_aos{
      15, 16, 17, 18, 19, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
  EXPECT_TRUE(std::ranges::equal(aos.Indices(), expected_aos));
  EXPECT_TRUE(std::ranges::equal(aos.Indices(), shell_aos.Indices()));
  const auto label =
      LabelAO(mol, MakeAOIndex(mol.View(), AoRepresentation::kSpherical, 17));
  EXPECT_EQ(label.center, MakeCenterId(mol.View(), 2));
  EXPECT_EQ(label.shell, MakeBasisShellId(mol.View(), 5));
  EXPECT_EQ(label.l, 1U);
  EXPECT_EQ(label.angular, 0U);
  EXPECT_EQ(label.contraction, 0U);
  EXPECT_EQ(
      LabelAO(mol, MakeAOIndex(mol.View(), AoRepresentation::kSpherical, 16))
          .contraction,
      1U);
  const auto atom = BuildAtomicProblem(mol, MakeAtomId(mol.View(), 0));
  EXPECT_EQ(atom.View().electrons, 8U);
  EXPECT_EQ(atom.View().centers[0].model, NuclearModel::kGaussian);
  EXPECT_EQ(atom.View().centers[0].zeta, 1e6);
  const auto ghost = BuildAtomicProblem(mol, MakeCenterId(mol.View(), 2));
  EXPECT_EQ(ghost.View().electrons, 0U);
  auto stale = chosen.At(0);
  stale.molecule[0] ^= 1;
  EXPECT_THROW(SelectCenters(mol, {stale}), ArrayError);
  EXPECT_THROW(SelectCenters(mol, {chosen.At(0), chosen.At(0)}), ArrayError);
  EXPECT_THROW(SelectCenters(mol, "invalid-element"), BasisError);
  EXPECT_EQ(SelectCenters(mol, "Xe").Size(), 0U);
}

TEST(MoleSelection, GatherAndZeroEmbedUseExplicitDomainsAndNoAllocation) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, -1.43, 1.1)
                       .Atom("H", 0, 1.43, 1.1)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(32)
                       .Build();
  const auto rep = AoRepresentation::kSpherical;
  const std::array<std::size_t, 3> selected{4, 0, 2};
  const auto map = SelectAOs(
      mol, {MakeAOIndex(mol.View(), rep, 4), MakeAOIndex(mol.View(), rep, 0),
            MakeAOIndex(mol.View(), rep, 2)});
  std::array<C, 49> raw{}, parent{};
  std::array<C, 9> local{};
  for (std::size_t i = 0; i < raw.size(); ++i) {
    raw[i] = C(static_cast<double>(i) - 5, static_cast<double>(i % 11) + .3);
  }
  const NDArray<const C, 2> source(raw, {7, 7}, {-7, 1}, 42, true);
  const auto destination = NDArray<C, 2>(local, {3, 3}).TransposeView({1, 0});
  const auto resources = AcquireDefaultResources();
  const auto allocations = resources->Stats().allocations;
  map.GatherMatrixInto(map.ParentFrame(), source, destination);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      EXPECT_EQ(destination.At({i, j}),
                std::conj(raw[7 * (6 - selected[i]) + selected[j]]));
    }
  }
  map.EmbedMatrixInto(map.LocalFrame(), destination.AsConst(),
                      NDArray<C, 2>(parent, {7, 7}));
  for (std::size_t i = 0; i < 7; ++i) {
    for (std::size_t j = 0; j < 7; ++j) {
      C expected{};
      for (std::size_t a = 0; a < 3; ++a) {
        for (std::size_t b = 0; b < 3; ++b) {
          if (i == selected[a] && j == selected[b]) {
            expected = std::conj(raw[7 * (6 - i) + j]);
          }
        }
      }
      EXPECT_EQ(parent[7 * i + j], expected);
    }
  }
  std::array<C, 6> rows{};
  std::array<C, 14> embedded{};
  const NDArray<const C, 2> row_source(std::span(raw).first(14), {7, 2},
                                       {-2, 1}, 12, true);
  map.GatherRowsInto(map.ParentFrame(), row_source,
                     NDArray<C, 2>(rows, {3, 2}));
  map.EmbedRowsInto(map.LocalFrame(), NDArray<const C, 2>(rows, {3, 2}),
                    NDArray<C, 2>(embedded, {7, 2}));
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_EQ(rows[2 * i + j], std::conj(raw[2 * (6 - selected[i]) + j]));
      EXPECT_EQ(embedded[2 * selected[i] + j], rows[2 * i + j]);
    }
  }
  EXPECT_EQ(resources->Stats().allocations, allocations);
  const auto before_rows = rows;
  EXPECT_THROW(
      map.GatherRowsInto(map.ParentFrame(), row_source,
                         NDArray<C, 2>(std::span(rows).first(4), {2, 2})),
      ArrayError);
  EXPECT_EQ(rows, before_rows);
  const auto before = local;
  EXPECT_THROW(map.GatherMatrixInto(map.LocalFrame(), source, destination),
               ArrayError);
  EXPECT_EQ(local, before);
  EXPECT_THROW(
      map.GatherMatrixInto(map.ParentFrame(), source,
                           NDArray<C, 2>(std::span(raw).first(9), {3, 3})),
      ArrayError);
  std::array<std::size_t, 7> integers{};
  auto* metadata = const_cast<std::size_t*>(map.Indices().data());
  EXPECT_THROW(
      map.GatherRowsInto(
          map.ParentFrame(), NDArray<const std::size_t, 2>(integers, {7, 1}),
          NDArray<std::size_t, 2>(std::span(metadata, 3), {3, 1})),
      ArrayError);
  EXPECT_TRUE(std::ranges::equal(map.Indices(), selected));
  const auto empty = SelectAOs(mol, std::span<const AOIndex>{});
  parent.fill(C{7});
  empty.EmbedMatrixInto(empty.LocalFrame(),
                        NDArray<const C, 2>(std::span<const C>{}, {0, 0}),
                        NDArray<C, 2>(parent, {7, 7}));
  EXPECT_EQ(parent, (std::array<C, 49>{}));
}

TEST(MoleFragment, PreservesRequestedOrderAndExplicitElectronicState) {
  const auto fragment = [] {
    const auto mol = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -1.43, 1.1)
                         .Atom("H", 0, 1.43, 1.1)
                         .Bohr()
                         .Basis("sto-3g")
                         .Charge(-1)
                         .MaxMemory(32)
                         .Build();
    const auto centers = SelectCenters(
        mol, {MakeCenterId(mol.View(), 2), MakeCenterId(mol.View(), 0)});
    const auto negative =
        MakeFragment(mol, centers, {0, -1, FragmentNuclei::kSelectedOnly});
    const auto positive =
        MakeFragment(mol, centers, {0, 1, FragmentNuclei::kSelectedOnly});
    EXPECT_EQ(negative.Molecule().View().state_hash,
              positive.Molecule().View().state_hash);
    EXPECT_NE(negative.Identity(), positive.Identity());
    return MakeFragment(mol, centers, {0, -1, FragmentNuclei::kSelectedOnly});
  }();
  const auto& child = fragment.Molecule();
  ASSERT_EQ(child.NumAtoms(), 2U);
  EXPECT_EQ(child.View().assignments[0].element, 1U);
  EXPECT_EQ(child.View().assignments[1].element, 8U);
  EXPECT_EQ(child.View().charge, 0);
  EXPECT_EQ(child.View().electrons, 9U);
  EXPECT_EQ(fragment.Spin(), -1);
  EXPECT_EQ(fragment.Electrons(), (std::array<std::uint64_t, 2>{4, 5}));
  EXPECT_EQ(fragment.ParentCenters()[0], 2U);
  EXPECT_EQ(fragment.ParentCenters()[1], 0U);
  const auto map = fragment.AOs();
  EXPECT_EQ(map.LocalFrame(),
            MakeAOFrame(child.View(), AoRepresentation::kSpherical));
  const std::array<std::size_t, 6> expected{6, 0, 1, 2, 3, 4};
  EXPECT_TRUE(std::ranges::equal(map.Indices(), expected));
  EXPECT_EQ(fragment.ParentCenter(MakeCenterId(child.View(), 0)).index, 2U);
}

TEST(MoleFragment, GhostPolicySpinBoundariesAndFailureCleanup) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(1)
                       .Build();
  const auto centers = SelectCenters(mol, {MakeCenterId(mol.View(), 0)});
  const auto fragment =
      MakeFragment(mol, centers, {0, 1, FragmentNuclei::kGhostEnvironment});
  ASSERT_EQ(fragment.Molecule().NumAtoms(), 2U);
  EXPECT_EQ(fragment.Molecule().View().centers[0].charge, 1U);
  EXPECT_EQ(fragment.Molecule().View().centers[1].charge, 0U);
  EXPECT_EQ(mol.View().centers[1].charge, 1U);
  EXPECT_EQ(SelectAtoms(fragment.Molecule(), "H").Size(), 1U);
  EXPECT_EQ(SelectCenters(fragment.Molecule(), "H").Size(), 2U);
  EXPECT_EQ(fragment.AOs().LocalFrame(), fragment.AOs().ParentFrame());
  EXPECT_THROW(
      MakeFragment(mol, centers, {0, 0, FragmentNuclei::kSelectedOnly}),
      ArrayError);
  EXPECT_THROW(MakeFragment(mol, centers,
                            {0, std::numeric_limits<int>::min(),
                             FragmentNuclei::kSelectedOnly}),
               ArrayError);
  EXPECT_THROW(
      MakeFragment(mol, centers, {0, 1, static_cast<FragmentNuclei>(255)}),
      ArrayError);
  const auto empty = SelectCenters(mol, std::span<const CenterId>{});
  EXPECT_THROW(MakeFragment(mol, empty, {0, 0, FragmentNuclei::kSelectedOnly}),
               ArrayError);
  const auto basis_only =
      MakeFragment(mol, empty, {0, 0, FragmentNuclei::kGhostEnvironment});
  EXPECT_EQ(basis_only.Molecule().View().electrons, 0U);
  EXPECT_EQ(basis_only.Electrons(), (std::array<std::uint64_t, 2>{0, 0}));
  const auto huge = MakeFragment(mol, centers,
                                 {std::numeric_limits<std::int64_t>::min(), 1,
                                  FragmentNuclei::kSelectedOnly});
  EXPECT_EQ(huge.Electrons(),
            (std::array<std::uint64_t, 2>{(std::uint64_t{1} << 62) + 1,
                                          std::uint64_t{1} << 62}));
  const auto spin_min =
      MakeFragment(mol, centers,
                   {-2147483647LL, std::numeric_limits<int>::min(),
                    FragmentNuclei::kSelectedOnly});
  EXPECT_EQ(spin_min.Electrons(),
            (std::array<std::uint64_t, 2>{0, std::uint64_t{1} << 31}));
  const auto resources = AcquireDefaultResources();
  {
    const auto available = mol.ResourceOwner()->AvailableBytes();
    ASSERT_GT(available, 64U);
    auto reserve =
        Buffer<std::byte>::Create(mol.GetAllocator(), available - 64);
    ASSERT_TRUE(reserve);
    const auto before = resources->Stats().live_bytes;
    EXPECT_THROW(
        MakeFragment(mol, centers, {0, 1, FragmentNuclei::kSelectedOnly}),
        std::bad_alloc);
    EXPECT_EQ(resources->Stats().live_bytes, before);
  }
  const auto retry =
      MakeFragment(mol, centers, {0, 1, FragmentNuclei::kSelectedOnly});
  EXPECT_EQ(retry.Molecule().View().electrons, 1U);
}

#if defined(AUTOQC_TEST_LIBCINT)
template <class T>
void CheckFragmentBasisMap(const Mole& parent, const MoleFragment& fragment,
                           AoRepresentation representation) {
  const auto& child = fragment.Molecule();
  const auto n = parent.NumAOs(representation),
             m = child.NumAOs(representation);
  const auto map = fragment.AOs(representation);
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     representation);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  auto data = GtoAllocate<T>(parent.GetAllocator(), n * n + 2 * m * m);
  const NDArray<T, 2> ps(data.Span().first(n * n), {n, n});
  const NDArray<T, 2> cs(data.Span().subspan(n * n, m * m), {m, m});
  const NDArray<T, 2> gathered(data.Span().last(m * m), {m, m});
  CrossOverlapInto(parent.View(), parent.View(), request, ps,
                   parent.GetAllocator());
  CrossOverlapInto(child.View(), child.View(), request, cs,
                   parent.GetAllocator());
  map.GatherMatrixInto(map.ParentFrame(), ps.AsConst(), gathered);
  for (std::size_t i = 0; i < m * m; ++i) {
    EXPECT_LT(std::abs(cs.Storage()[i] - gathered.Storage()[i]), 1e-11);
  }
  request.op = GtoOperator::kNuclear;
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    const GtoPlan plan(request, parent.View(), GtoSymmetry::kS1,
                       parent.GetAllocator());
    plan.Into(parent.View(), ps.AsDynamic(), parent.GetAllocator(), context);
  }
  {
    const GtoPlan plan(request, child.View(), GtoSymmetry::kS1,
                       parent.GetAllocator());
    plan.Into(child.View(), cs.AsDynamic(), parent.GetAllocator(), context);
  }
  map.GatherMatrixInto(map.ParentFrame(), ps.AsConst(), gathered);
  double difference = 0;
  for (std::size_t i = 0; i < m * m; ++i) {
    difference =
        std::max(difference, std::abs(cs.Storage()[i] - gathered.Storage()[i]));
  }
  EXPECT_GT(difference,
            1e-4);  // Removed H potential is not an AO-only selection.
  context.Close();
}
TEST(MoleFragment, OverlapMapsExactlyAndNuclearPolicyChangesTheOperator) {
  const auto parent = Mole::Create()
                          .Atom("O", 0, 0, 0)
                          .Atom("H", 0, -1.43, 1.1)
                          .GhostAtom("H", 0, 1.43, 1.1)
                          .Bohr()
                          .Basis("cc-pvdz", 1)
                          .BasisForAtom(1, "sto-3g")
                          .Nucleus(0, NuclearModel::kGaussian, 1e6)
                          .MaxMemory(32)
                          .Build();
  const auto centers = SelectCenters(
      parent, {MakeCenterId(parent.View(), 2), MakeCenterId(parent.View(), 0)});
  for (const auto policy :
       {FragmentNuclei::kSelectedOnly, FragmentNuclei::kGhostEnvironment}) {
    const auto fragment = MakeFragment(parent, centers, {0, 2, policy});
    EXPECT_EQ(fragment.Molecule()
                  .View()
                  .centers[policy == FragmentNuclei::kSelectedOnly ? 1 : 0]
                  .model,
              NuclearModel::kGaussian);
    for (const auto rep :
         {AoRepresentation::kCartesian, AoRepresentation::kSpherical}) {
      CheckFragmentBasisMap<double>(parent, fragment, rep);
    }
    CheckFragmentBasisMap<std::complex<double>>(parent, fragment,
                                                AoRepresentation::kSpinor);
  }
}
#endif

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

TEST(MoleFluent, ExternalReservationsChargeMoleculeAndProcessAndRollback) {
  const auto process = AcquireDefaultResources();
  const auto molecule = kSmallMemory.Build();
  const auto owner = molecule.ResourceOwner();
  const auto available = owner->AvailableBytes();
  const auto process_available = process->AvailableBytes();
  const auto stats = process->Stats();
  ASSERT_GT(process_available, available + 1);
  {
    auto reservation = owner->ReserveExternalBytes(available);
    EXPECT_EQ(owner->AvailableBytes(), 0U);
    EXPECT_EQ(process->AvailableBytes(), process_available - available);
    EXPECT_EQ(process->Stats().live_bytes, stats.live_bytes);
    EXPECT_EQ(process->Stats().allocations, stats.allocations);
    EXPECT_FALSE(Buffer<std::byte>::Create(molecule.GetAllocator(), 1));
    EXPECT_THROW(owner->ReserveExternalBytes(1), ArrayError);
  }
  EXPECT_EQ(owner->AvailableBytes(), available);
  EXPECT_EQ(process->AvailableBytes(), process_available);
  // The process admission succeeds first; failed molecular admission rolls it
  // back.
  EXPECT_THROW(owner->ReserveExternalBytes(available + 1), ArrayError);
  EXPECT_EQ(process->AvailableBytes(), process_available);
  {
    auto reservation = process->ReserveBytes(process_available - 16);
    ASSERT_TRUE(reservation);
    EXPECT_EQ(owner->AvailableBytes(), 16U);
    EXPECT_THROW(owner->ReserveExternalBytes(17), ArrayError);
    EXPECT_EQ(owner->AvailableBytes(), 16U);
  }
  EXPECT_EQ(owner->AvailableBytes(), available);
  EXPECT_EQ(process->AvailableBytes(), process_available);
}

TEST(MoleFluent, NamedVersionsAndMixedOverridesAreOrderIndependent) {
  const auto mol = kWaterDefinition.Build();
  EXPECT_EQ(mol.NumAtoms(), 3);
  EXPECT_EQ(mol.NumShells(), 7);
  EXPECT_EQ(mol.NumAOs(AoRepresentation::kSpherical), 24);
  EXPECT_EQ(mol.View().electrons, 10);
  EXPECT_DOUBLE_EQ(mol.View().centers[1].position[1], .757 / kBohrInAngstrom);
  const auto explicit_version = kWaterDefinition.Basis("CC-PVDZ", 1).Build();
  EXPECT_EQ(mol.View().state_hash, explicit_version.View().state_hash);
  const auto mixed = kMixed.Build();
  const auto reverse =
      kWaterDefinition.Basis("cc-pvdz", 1).BasisForAtom(2, "sto-3g").Build();
  EXPECT_EQ(mixed.NumAOs(AoRepresentation::kSpherical), 20);
  EXPECT_EQ(mixed.View().state_hash, reverse.View().state_hash);
  EXPECT_EQ(mol.View().bases[0].identity, FindBasis("cc-pvdz").Identity());
}

TEST(MoleFluent, NamedAndDynamicFilePathsKeepEveryShellAndIdentity) {
  for (const char* name : {"cc-pvdz", "sto-3g"}) {
    const auto named = kWaterDefinition.Basis(name).Build();
    const auto file = std::string(AUTOQC_TEST_BASIS_DIR) + "/" +
                      std::string(FindBasis(name).file);
    const auto dynamic = kWaterDefinition.BasisFile(file).Build();
    const auto a = named.View(), b = dynamic.View();
    EXPECT_EQ(a.layout_hash, b.layout_hash);
    EXPECT_EQ(a.state_hash, b.state_hash);
    EXPECT_EQ(a.bases[0].identity, b.bases[0].identity);
    EXPECT_EQ(a.layout.shells.size(), b.layout.shells.size());
    for (std::size_t i = 0; i < a.layout.shells.size(); ++i) {
      EXPECT_EQ(a.layout.shells[i], b.layout.shells[i]);
    }
    for (std::size_t r = 0; r < 3; ++r) {
      EXPECT_TRUE(
          std::equal(a.layout.ao_loc[r].begin(), a.layout.ao_loc[r].end(),
                     b.layout.ao_loc[r].begin(), b.layout.ao_loc[r].end()));
    }
  }
}

static BasisData ParsedTestBasis(const char* file) {
  const auto path = std::string(AUTOQC_TEST_BASIS_DIR) + "/" + file;
  auto text = ReadBasisText(path.c_str(), SystemAllocator(),
                            std::size_t{64} * 1024 * 1024);
  if (!text) {
    throw std::bad_alloc{};
  }
  auto basis = BasisData::ParseNwchem(
      {text.Value().Data(), text.Value().Size()}, path, SystemAllocator());
  if (!basis) {
    throw std::bad_alloc{};
  }
  return std::move(basis).Value();
}

TEST(MoleFluent, MixedStaticDefinitionMatchesExplicitDynamicBasisAndAOOrder) {
  const auto cc = ParsedTestBasis("cc-pvdz.1.nw");
  const auto sto = ParsedTestBasis("sto-3g.1.nw");
  const auto named = kMixed.Build();
  const std::array assignments{CenterBasis{8, 0}, CenterBasis{1, 0},
                               CenterBasis{1, 1}};
  const std::array bases{cc.View(), sto.View()};
  const Mole dynamic(assignments, bases, named.View().centers, 0,
                     LengthUnit::kBohr, SystemAllocator());
  EXPECT_EQ(named.View().state_hash, dynamic.View().state_hash);
  EXPECT_NO_THROW(named.RequireLayout(dynamic.View().layout));
  const auto custom =
      kWaterDefinition.Basis(cc.View()).BasisForAtom(2, sto.View()).Build();
  EXPECT_EQ(custom.View().state_hash, dynamic.View().state_hash);
  EXPECT_NO_THROW(custom.RequireLayout(named.View().layout));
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
  const auto original = kWaterDefinition.Build();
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

TEST(MoleFluent, ErrorsReleaseAllManagedMemoryAndRejectUnsupportedMetadata) {
  const auto resources = AcquireDefaultResources();
  const auto before = resources->Stats().live_bytes;
  EXPECT_THROW(kWaterDefinition.Basis("not-a-basis"), BasisError);
  EXPECT_THROW(kWaterDefinition.Basis("cc-pvdz", 9999), BasisError);
  EXPECT_THROW(Mole::Create().Atom("Xx", 0, 0, 0), BasisError);
  EXPECT_THROW(
      kWaterDefinition.Atom("H", std::numeric_limits<double>::infinity(), 0, 0),
      BasisError);
  EXPECT_THROW(Mole::Create().Atom("Og", 0, 0, 0).Basis("cc-pvdz").Build(),
               BasisError);
  EXPECT_THROW(kWaterDefinition.Charge(100).Build(), ArrayError);
  EXPECT_THROW(kWaterDefinition.BasisFile("missing-file.nw").Build(),
               BasisError);
  EXPECT_THROW(BuildMole({}, {}, 0, LengthUnit::kBohr, "stale"), BasisError);
  for (const auto& entry : kBasisCatalog) {
    if (!entry.reason.empty()) {
      EXPECT_THROW(FindBasis(entry.name, entry.version), BasisError);
      break;
    }
  }
  EXPECT_EQ(resources->Stats().live_bytes, before);
}

TEST(MoleFluent,
     SharedBudgetFailureIsRecoverableAndDoesNotGrowAfterDestruction) {
  const auto resources = AcquireDefaultResources();
  const auto baseline = resources->Stats().live_bytes;
  {
    const auto first = kWaterDefinition.Build();
    const auto first_bytes = resources->Stats().live_bytes;
    EXPECT_GT(first_bytes, baseline);
    {
      const auto second = kMixed.Build();
      EXPECT_GT(resources->Stats().live_bytes, first_bytes);
      auto blocker = Buffer<std::byte>::CreateForOverwrite(
          resources->GetAllocator(),
          resources->Limit() - resources->Stats().live_bytes);
      ASSERT_TRUE(blocker);
      EXPECT_THROW(kWaterDefinition.Build(), std::bad_alloc);
    }
    EXPECT_EQ(resources->Stats().live_bytes, first_bytes);
    EXPECT_NO_THROW(kWaterDefinition.Build());
  }
  for (int i = 0; i < 10; ++i) {
    const auto mol = kWaterDefinition.Build();
    EXPECT_EQ(mol.NumShells(), 7);
  }
  EXPECT_EQ(resources->Stats().live_bytes, baseline);
}

TEST(MoleFluent, ConcurrentFirstInitializationSharesOneResourceAndCleansUp) {
  constexpr std::size_t kThreads = 8;
  std::barrier ready(static_cast<std::ptrdiff_t>(kThreads));
  std::array<DefaultResourceLease, kThreads> owners;
  std::array<std::thread, kThreads> threads;
  for (std::size_t t = 0; t < kThreads; ++t) {
    threads[t] = std::thread([&, t] {
      ready.arrive_and_wait();
      owners[t] = AcquireDefaultResources();
      const auto mol = kMixed.Build();
      EXPECT_EQ(mol.NumAOs(AoRepresentation::kSpherical), 20);
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (const auto& owner : owners) {
    EXPECT_EQ(owner, owners[0]);
  }
  EXPECT_EQ(owners[0]->Stats().live_allocations, 1);
}

}  // namespace autoqc
#endif

#if !defined(AUTOQC_TEST_MPI)
// mole io
namespace autoqc {
static constexpr std::string_view kText =
    "BASIS SPHERICAL\nH SP\n 2.0 0.4 0.2\n 0.5 0.3 0.6\nH S\n 0.8 0.7 0.2\n "
    "0.1 0.4 -0.1\nEND\n";
static MoleInput DynamicInput(ExecutionContext& context, Allocator allocator) {
  std::array<char, 128> path{};
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto formatted = msg::format_to_n(path.data(), path.size() - 1,
                                          "mole-source-{}.nwchem", nonce);
  *formatted.out = '\0';
  const auto length = formatted.size;
  ArrayRequire(length > 0 && static_cast<std::size_t>(length) < path.size());
  auto* file = std::fopen(path.data(), "wb");
  ArrayRequire(file != nullptr);
  const auto written = autoqc::msg::write(file, {kText.data(), kText.size()});
  const int closed = std::fclose(file);
  ArrayRequire(written == kText.size() && closed == 0);
  auto text = ReadBasisText(path.data(), allocator, 4096);
  ArrayRequire(std::remove(path.data()) == 0 && static_cast<bool>(text));
  const auto bytes = text.Value().Span();
  auto result =
      BasisData::ParseNwchem(std::string_view(bytes.data(), bytes.size()),
                             "removed-source", allocator);
  ArrayRequire(static_cast<bool>(result));
  auto basis = std::move(result).Value();
  auto primitive_result = BasisData::Uncontract(basis.View(), allocator);
  ArrayRequire(static_cast<bool>(primitive_result));
  auto primitive = std::move(primitive_result).Value();
  const std::array bases{basis.View(), primitive.View()};
  const std::array assignments{CenterBasis{1, 0}, CenterBasis{1, 1}};
  const std::array nuclei{
      NuclearCenter{{.1, .3, -.4}, 1, NuclearModel::kGaussian, 2.5},
      NuclearCenter{{-.7, .4, .2}, 0, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, nuclei, -1, LengthUnit::kAngstrom,
                      allocator, 17);
  const auto view = molecule.View();
  return MoleInput::Broadcast(context, &view, 0, allocator, 1 << 20);
}
TEST(MoleInput, OwnsDynamicMixedGhostGaussianData) {
  Runtime runtime;
  ExecutionContext context(runtime);
  BudgetAllocator budget(SystemAllocator());
  {
    const auto input = DynamicInput(context, budget.GetAllocator());
    const auto view = input.View();
    EXPECT_EQ(view.bases.size(), 2);
    EXPECT_EQ(view.max_memory, 17U);
    EXPECT_EQ(view.electrons, 2);
    EXPECT_EQ(view.charge, -1);
    EXPECT_EQ(view.centers[1].charge, 0);
    EXPECT_EQ(view.centers[0].zeta, 2.5);
    EXPECT_EQ(view.centers[0].position[0], .1 / kBohrInAngstrom);
    for (const auto& basis : view.bases) {
      EXPECT_EQ(IdentifyBasis(basis), basis.identity);
    }
    const auto identity = IdentifyMole(view);
    EXPECT_EQ(identity.state, view.state_hash);
    EXPECT_EQ(view.bases[0].identity.source_hash, BasisSourceHash(kText));
    EXPECT_EQ(view.bases[1].identity.transform, BasisTransform::kUncontract);
    const auto allocations = budget.Stats().allocations;
    EXPECT_THROW(
        MoleInput::Broadcast(context, &view, 0, budget.GetAllocator(), 0),
        ArrayError);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t limit : {0, 128, 512, 1024, 2048, 4096}) {
      BudgetAllocator small(SystemAllocator(), limit);
      bool rejected = false;
      try {
        const auto copy = MoleInput::Broadcast(context, &view, 0,
                                               small.GetAllocator(), 1 << 20);
        EXPECT_EQ(copy.View().state_hash, view.state_hash);
      } catch (const ArrayError&) {
        rejected = true;
      } catch (const std::bad_alloc&) {
        rejected = true;
      }
      if (limit == 0) {
        EXPECT_TRUE(rejected);
      }
      EXPECT_EQ(small.Stats().live_bytes, 0);
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}
TEST(MoleInput, EmbeddedPayloadRejectsMalformedStorageBeforeDecode) {
  BudgetAllocator budget(SystemAllocator());
  {
    MoleInput::Payload payload;
    payload.header = {0x4151434d, 2, 1, 1, 1, 1, 1, 0};
    EXPECT_THROW(
        (MoleInput(std::move(payload), budget.GetAllocator(), 1 << 20)),
        ArrayError);
    EXPECT_EQ(budget.Stats().allocations, 0U);
    payload = {};
    payload.header = {0x4151434d, 2, 1, 1, 1, 1, 1, 0};
    payload.header[2] = std::numeric_limits<std::uint64_t>::max();
    EXPECT_THROW(
        (MoleInput(std::move(payload), budget.GetAllocator(), 1 << 20)),
        ArrayError);
    EXPECT_EQ(budget.Stats().allocations, 0U);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}

#if defined(AUTOQC_USE_HDF5)
class InputTestPath {
 public:
  InputTestPath() {
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto formatted = msg::format_to_n(
        path_.data(), static_cast<std::ptrdiff_t>(path_.size() - 1),
        "mole-input-{}.h5", id);
    *formatted.out = '\0';
  }
  InputTestPath(const InputTestPath&) = delete;
  InputTestPath& operator=(const InputTestPath&) = delete;
  ~InputTestPath() {
    std::remove(path_.data());
  }
  const char* Get() const {
    return path_.data();
  }

 private:
  std::array<char, 128> path_{};
};
#if defined(AUTOQC_TEST_SDK) && !defined(AUTOQC_TEST_MPI)
TEST(MoleInput, NuclearOnlyAndFloatingBasisHdfRoundTrip) {
  Runtime runtime;
  ExecutionContext context(runtime);
  for (bool bare : {false, true}) {
    InputTestPath path;
    const auto mol = bare ? Mole::Create().Nucleus("He", 0, 0, 0).Build()
                          : kIndependentNuclearDefinition.Build();
    HdfFile file(context, mol.GetAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive);
    MoleInput::Write(file, mol.View(), mol.GetAllocator(), 1 << 20, 32);
    const auto restored =
        MoleInput::Read(file, mol.GetAllocator(), 1 << 20, 32);
    EXPECT_EQ(restored.View().state_hash, mol.View().state_hash);
    EXPECT_FALSE(restored.View().assignments[0].HasBasis());
    EXPECT_EQ(restored.View().layout.counts.nao[1], bare ? 0U : 2U);
    file.Close();
  }
  context.Close();
  runtime.Shutdown();
}
#endif
TEST(MoleInput, CompleteInputHdfRoundTripAfterSourceDestruction) {
  Runtime runtime;
  ExecutionContext context(runtime);
  InputTestPath path;
  BudgetAllocator budget(SystemAllocator());
  BasisDigest state{}, layout{};
  {
    const auto source = DynamicInput(context, budget.GetAllocator());
    state = source.View().state_hash;
    layout = source.View().layout_hash;
    HdfFile file(context, budget.GetAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive);
    MoleInput::Write(file, source.View(), budget.GetAllocator(), 1 << 20, 16);
    file.Close();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  {
    HdfFile file(context, budget.GetAllocator(), path.Get(),
                 HdfFileMode::kReadOnly);
    const auto live = budget.Stats().live_bytes;
    for (std::size_t limit : {0, 64, 256, 1024}) {
      EXPECT_THROW(MoleInput::Read(file, budget.GetAllocator(), limit, 16),
                   ArrayError);
      EXPECT_EQ(budget.Stats().live_bytes, live);
    }
    const auto restored =
        MoleInput::Read(file, budget.GetAllocator(), 1 << 20, 16);
    file.Close();
    EXPECT_EQ(restored.View().state_hash, state);
    EXPECT_EQ(restored.View().max_memory, 17U);
    EXPECT_EQ(restored.View().layout_hash, layout);
    EXPECT_EQ(restored.View().bases[0].identity.source_hash,
              BasisSourceHash(kText));
    EXPECT_EQ(restored.View().bases[0].shells.size(), 3);
    EXPECT_EQ(restored.View().bases[0].shells[2].nctr, 2);
    EXPECT_EQ(restored.View().centers[0].model, NuclearModel::kGaussian);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}
TEST(MoleInput, LegacyVersionOneUsesDefaultMemoryPolicy) {
  Runtime runtime;
  ExecutionContext context(runtime);
  InputTestPath current_path, legacy_path;
  const auto allocator = SystemAllocator();
  const auto source = DynamicInput(context, allocator);
  std::array<std::uint64_t, 8> header{};
  Buffer<std::uint64_t> words;
  Buffer<double> values;
  {
    HdfFile file(context, allocator, current_path.Get(),
                 HdfFileMode::kCreateExclusive);
    MoleInput::Write(file, source.View(), allocator, 1 << 20, 32);
    IOPlan<std::uint64_t, 1> word_io(allocator, 32);
    IOPlan<double, 1> value_io(allocator, 32);
    ReadMoleInputField(file, "mole_header", std::span(header), word_io);
    auto word_data = file.Open<std::uint64_t, 1>("mole_words");
    auto value_data = file.Open<double, 1>("mole_values");
    words = MoleInputBuffer<std::uint64_t>(allocator,
                                           word_data.Describe().shape[0]);
    values = MoleInputBuffer<double>(allocator, value_data.Describe().shape[0]);
    word_data.ReadBlockInto(
        {0}, NDArray<std::uint64_t, 1>(words.Span(), {words.Size()}), word_io);
    value_data.ReadBlockInto(
        {0}, NDArray<double, 1>(values.Span(), {values.Size()}), value_io);
    word_data.Close();
    value_data.Close();
    file.Close();
  }
  ASSERT_EQ(header[1], 2U);
  header[1] = 1;
  for (std::size_t i = 8; i + 1 < words.Size(); ++i) {
    words.Span()[i] = words.Span()[i + 1];
  }
  {
    HdfFile file(context, allocator, legacy_path.Get(),
                 HdfFileMode::kCreateExclusive);
    IOPlan<std::uint64_t, 1> word_io(allocator, 32);
    IOPlan<double, 1> value_io(allocator, 32);
    WriteMoleInputField(file, "mole_header", std::span(header), word_io);
    WriteMoleInputField(file, "mole_words",
                        words.Span().first(words.Size() - 1), word_io);
    WriteMoleInputField(file, "mole_values", values.Span(), value_io);
    std::array<std::uint64_t, 1> complete{1};
    WriteMoleInputField(file, "mole_complete", std::span(complete), word_io);
    file.Close();
  }
  {
    HdfFile file(context, allocator, legacy_path.Get(), HdfFileMode::kReadOnly);
    const auto restored = MoleInput::Read(file, allocator, 1 << 20, 32);
    EXPECT_EQ(restored.View().state_hash, source.View().state_hash);
    EXPECT_EQ(restored.View().max_memory, kDefaultMoleMaxMemory);
    file.Close();
  }
  context.Close();
  runtime.Shutdown();
}

static void Corrupt(HdfFile& file, const char* name, std::size_t offset,
                    std::uint64_t value) {
  auto data = file.Open<std::uint64_t, 1>(name);
  IOPlan<std::uint64_t, 1> plan(SystemAllocator(), 8);
  std::array<std::uint64_t, 1> values{value};
  data.WriteBlock({offset}, NDArray<std::uint64_t, 1>(values, {1}), plan);
  data.Close();
}
TEST(MoleInput, RejectsOversizedCorruptAndIncompleteDataWithoutLeaks) {
  Runtime runtime;
  ExecutionContext context(runtime);
  BudgetAllocator budget(SystemAllocator());
  for (int damage = 0; damage < 8; ++damage) {
    InputTestPath path;
    {
      const auto source = DynamicInput(context, budget.GetAllocator());
      HdfFile file(context, budget.GetAllocator(), path.Get(),
                   HdfFileMode::kCreateExclusive);
      MoleInput::Write(file, source.View(), budget.GetAllocator(), 1 << 20, 16);
      if (damage == 0) {
        Corrupt(file, "mole_header", 1, 99);
      }
      if (damage == 1) {
        Corrupt(file, "mole_header", 4,
                std::numeric_limits<std::uint64_t>::max());
      }
      if (damage == 2) {
        Corrupt(file, "mole_complete", 0, 0);
      }
      if (damage == 3) {
        Corrupt(file, "mole_words", 9, 119);
      }
      if (damage == 4) {
        Corrupt(file, "mole_words", 0, 0);
      }
      if (damage == 5) {
        Corrupt(file, "mole_words", 17,
                std::numeric_limits<std::uint64_t>::max());
      }
      if (damage == 6) {
        Corrupt(file, "mole_words", 38,
                std::numeric_limits<std::uint64_t>::max());
      }
      if (damage == 7) {
        auto values = file.Open<double, 1>("mole_values");
        IOPlan<double, 1> plan(budget.GetAllocator(), 8);
        std::array<double, 1> bad{std::numeric_limits<double>::quiet_NaN()};
        values.WriteBlock({8}, NDArray<double, 1>(bad, {1}), plan);
        values.Close();
      }
      file.Close();
    }
    {
      HdfFile file(context, budget.GetAllocator(), path.Get(),
                   HdfFileMode::kReadOnly);
      const auto live = budget.Stats().live_bytes;
      EXPECT_ANY_THROW(
          MoleInput::Read(file, budget.GetAllocator(), 1 << 20, 16));
      EXPECT_EQ(budget.Stats().live_bytes, live);
      file.Close();
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0);
  }
  context.Close();
  runtime.Shutdown();
}
#endif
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

TEST(GtoMath, AnalyticSPrimitiveAndContractedRadialNorm) {
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nH S\n.5 1\nH D\n.7 .6 -.3\n2 .4 .7\nEND", "analytic",
      SystemAllocator());
  ASSERT_TRUE(basis);
  std::array<double, 1> single{};
  NormalizeRadialCoefficientsInto(basis.Value().View(), 0, single);
  const auto norm = single[0] * CartesianAngularNormalization({0, 0, 0});
  EXPECT_NEAR(norm, std::pow(1 / std::numbers::pi, .75), 1e-14);
  std::array<double, 4> coefficients{};
  NormalizeRadialCoefficientsInto(basis.Value().View(), 1, coefficients);
  for (std::size_t c = 0; c < 2; ++c) {
    long double overlap = 0;
    const std::array<long double, 2> exponents{.7L, 2.L};
    for (std::size_t p = 0; p < 2; ++p) {
      for (std::size_t q = 0; q < 2; ++q) {
        overlap += coefficients[2 * c + p] * coefficients[2 * c + q] *
                   std::tgamma(3.5L) /
                   (2 * std::pow(exponents[p] + exponents[q], 3.5L));
      }
    }
    EXPECT_NEAR(static_cast<double>(overlap), 1, 1e-13);
  }
  EXPECT_EQ(basis.Value().View().coefficients[1], .6);
}
TEST(GtoMath, CartesianSphericalMetricIdentity) {
  double max_error = 0;
  for (std::uint32_t l = 0; l <= 6; ++l) {
    const auto nc = AngularSize(l, AoRepresentation::kCartesian),
               ns = AngularSize(l, AoRepresentation::kSpherical);
    std::array<double, std::size_t{28} * 13> data{};
    std::array<long double, std::size_t{28} * 28> gram{};
    NDArray<double, 2> transform(std::span(data).first(nc * ns), {nc, ns});
    CartesianToSphericalInto(l, transform);
    for (std::size_t a = 0; a < nc; ++a) {
      for (std::size_t b = 0; b < nc; ++b) {
        const auto pa = CartesianPowers(l, a), pb = CartesianPowers(l, b);
        long double angular =
            2 / std::tgamma(static_cast<long double>(l) + 1.5L);
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const auto total = pa[axis] + pb[axis];
          if (total % 2) {
            angular = 0;
            break;
          }
          angular *= std::tgamma((static_cast<long double>(total) + 1) / 2);
        }
        gram[a * nc + b] = angular * CartesianAngularNormalization(pa) *
                           CartesianAngularNormalization(pb);
      }
    }
    for (std::size_t i = 0; i < ns; ++i) {
      for (std::size_t j = 0; j < ns; ++j) {
        long double value = 0;
        for (std::size_t a = 0; a < nc; ++a) {
          for (std::size_t b = 0; b < nc; ++b) {
            value +=
                transform.At({a, i}) * gram[a * nc + b] * transform.At({b, j});
          }
        }
        const auto error =
            std::abs(static_cast<double>(value) - (i == j ? 1 : 0));
        max_error = std::max(max_error, error);
        EXPECT_LE(error, 1e-11) << l << ' ' << i << ' ' << j;
      }
    }
    if (l == 1) {
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
          EXPECT_NEAR(transform.At({i, j}), i == j ? 1 : 0, 1e-15);
        }
      }
    }
  }
  RecordProperty("max_metric_error", max_error);
}
TEST(GtoMath, SpinorUnitaryBranchesAndPhases) {
  for (std::uint32_t l = 0; l <= 8; ++l) {
    const auto ns = AngularSize(l, AoRepresentation::kSpherical),
               n = SpinorAngularSize(l);
    std::array<std::complex<double>, std::size_t{34} * 34> data{};
    NDArray<std::complex<double>, 2> transform(
        std::span(data).first(2 * ns * n), {2 * ns, n});
    SphericalToSpinorInto(l, transform);
    for (std::size_t i = 0; i < n; ++i) {
      const auto partner = TimeReverseSpinor(l, i);
      const auto twice = TimeReverseSpinor(l, partner.index);
      EXPECT_EQ(twice.index, i);
      EXPECT_EQ(twice.phase * partner.phase, -1);
      for (std::size_t r = 0; r < ns; ++r) {
        EXPECT_NEAR(
            std::abs(-std::conj(transform.At({ns + r, i})) -
                     double(partner.phase) * transform.At({r, partner.index})),
            0, 1e-14);
        EXPECT_NEAR(std::abs(std::conj(transform.At({r, i})) -
                             double(partner.phase) *
                                 transform.At({ns + r, partner.index})),
                    0, 1e-14);
      }
      for (std::size_t j = 0; j < n; ++j) {
        std::complex<double> inner{};
        for (std::size_t r = 0; r < 2 * ns; ++r) {
          inner += std::conj(transform.At({r, i})) * transform.At({r, j});
        }
        EXPECT_LE(std::abs(inner - (i == j ? 1. : 0.)), 1e-14);
      }
    }
    if (l == 0) {
      EXPECT_EQ(transform.At({0, 1}), 1.);
      EXPECT_EQ(transform.At({1, 0}), 1.);
    }
    if (l > 0) {
      const auto branch = SpinorAngularSize(l, static_cast<int>(l));
      std::array<std::complex<double>, std::size_t{34} * 16> partial_data{};
      NDArray<std::complex<double>, 2> partial(
          std::span(partial_data).first(2 * ns * branch), {2 * ns, branch});
      SphericalToSpinorInto(l, partial, static_cast<int>(l));
      for (std::size_t i = 0; i < 2 * ns; ++i) {
        for (std::size_t j = 0; j < branch; ++j) {
          EXPECT_EQ(partial.At({i, j}), transform.At({i, j}));
        }
      }
      for (std::size_t j = 0; j < branch; ++j) {
        EXPECT_EQ(TimeReverseSpinor(l, j, static_cast<int>(l)).index,
                  TimeReverseSpinor(l, j).index);
      }
    }
    const auto lower = 2 * static_cast<std::size_t>(l);
    for (std::size_t j = lower; j < n; ++j) {
      const auto selected =
          TimeReverseSpinor(l, j - lower, -static_cast<int>(l) - 1);
      EXPECT_EQ(selected.index + lower, TimeReverseSpinor(l, j).index);
      EXPECT_EQ(selected.phase, TimeReverseSpinor(l, j).phase);
    }
  }
}
TEST(GtoMath, RejectsZeroNormWrongShapeAndInvalidBranch) {
  auto basis = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1 1\n1 -1\nEND",
                                      "zero norm", SystemAllocator());
  ASSERT_TRUE(basis);
  std::array<double, 2> output{};
  EXPECT_THROW(NormalizeRadialCoefficientsInto(basis.Value().View(), 0, output),
               ArrayError);
  EXPECT_THROW(SpinorAngularSize(1, 2), ArrayError);
  EXPECT_THROW(TimeReverseSpinor(1, 6), ArrayError);
  EXPECT_THROW(TimeReverseSpinor(1, 0, 2), ArrayError);
  EXPECT_THROW(CartesianToSphericalInto(2, NDArray<double, 2>(output, {1, 2})),
               ArrayError);
}

TEST(GtoMath, SpinorKramersOrderAndPhysicalTimeEvenIntegrals) {
  BudgetAllocator budget(SystemAllocator());
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.5 1\nHe P\n.7 1 .2\n1.2 .3 1\nHe D\n.8 1\nEND",
      "kramers", budget.GetAllocator());
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{.1, -.2, .3}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{.8, .4, -.5}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      budget.GetAllocator());
  std::array<std::size_t, 48> order{};
  const auto allocations = budget.Stats().allocations;
  SpinorKramersOrderInto(molecule.View(), order);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  // Independent explicit enumeration of s, two p contractions, and d.
  const std::array<std::size_t, 12> first{1,  2,  4,  6,  8,  10,
                                          12, 15, 17, 19, 21, 23};
  const std::array<std::size_t, 12> second{0,  3,  7,  5,  9,  13,
                                           11, 16, 14, 22, 20, 18};
  for (std::size_t atom = 0; atom < 2; ++atom) {
    for (std::size_t i = 0; i < 12; ++i) {
      EXPECT_EQ(order[atom * 12 + i], atom * 24 + first[i]);
      EXPECT_EQ(order[24 + atom * 12 + i], atom * 24 + second[i]);
    }
  }
  std::array<std::size_t, 96> rkb_order{};
  SpinorKramersOrderInto(molecule.View(), rkb_order, AOFrameLayout::kRkb);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  for (std::size_t atom = 0; atom < 2; ++atom) {
    for (std::size_t i = 0; i < 12; ++i) {
      const auto column = atom * 12 + i, offset = atom * 24;
      EXPECT_EQ(rkb_order[column], offset + first[i]);
      EXPECT_EQ(rkb_order[24 + column], 48 + offset + first[i]);
      EXPECT_EQ(rkb_order[48 + column], offset + second[i]);
      EXPECT_EQ(rkb_order[72 + column], 48 + offset + second[i]);
    }
  }
  const auto saved_rkb = rkb_order;
  EXPECT_THROW(SpinorKramersOrderInto(molecule.View(), rkb_order,
                                      AOFrameLayout::kSpinStacked),
               ArrayError);
  EXPECT_THROW(
      SpinorKramersOrderInto(molecule.View(), std::span(rkb_order).first(95),
                             AOFrameLayout::kRkb),
      ArrayError);
  EXPECT_EQ(rkb_order, saved_rkb);
  const auto saved = order;
  EXPECT_THROW(
      SpinorKramersOrderInto(molecule.View(), std::span(order).first(47)),
      ArrayError);
  auto malformed = molecule.View();
  malformed.layout.counts.nao[2] += 2;
  EXPECT_THROW(SpinorKramersOrderInto(malformed, order), ArrayError);
  malformed = molecule.View();
  malformed.layout.ao_loc[2] = std::span(order).first(7);
  EXPECT_THROW(SpinorKramersOrderInto(malformed, order), ArrayError);
  EXPECT_EQ(order, saved);
#ifdef AUTOQC_TEST_LIBCINT
  std::array<std::complex<double>, 48UZ * 48> native{}, paired{};
  std::array<std::complex<double>, 96UZ * 96> rkb_h{}, rkb_s{}, rkb_paired{};
  constexpr double kSmallScale = 1 / (2 * 137.035999084);

#ifdef AUTOQC_USE_ZQUATEV
  std::array<std::complex<double>, 48UZ * 48> native_s{}, paired_s{};
#endif
  const NDArray<std::complex<double>, 2> raw(native, {48, 48}),
      transformed(paired, {48, 48});
  Runtime runtime;
  ExecutionContext serial(runtime);
  double maximum_imaginary = 0;
  for (auto op :
       {GtoOperator::kOverlap, GtoOperator::kKinetic, GtoOperator::kNuclear,
        GtoOperator::kSmallOverlap, GtoOperator::kSmallNuclear}) {
    GtoRequest request{GtoBackend::kLibcint, op, AoRepresentation::kSpinor};
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan plan(request, molecule.View(), GtoSymmetry::kS1,
                       budget.GetAllocator());
    plan.Into(molecule.View(), raw.AsDynamic(), budget.GetAllocator(), serial);
    for (std::size_t i = 0; i < 48; ++i) {
      for (std::size_t j = 0; j < 48; ++j) {
        const auto value = raw.At({i, j});
        if (op == GtoOperator::kOverlap) {
          rkb_s[i * 96 + j] = value;
        } else if (op == GtoOperator::kSmallOverlap) {
          rkb_s[(i + 48) * 96 + j + 48] = kSmallScale * kSmallScale * value;
          rkb_h[i * 96 + j + 48] = .5 * value;
          rkb_h[(i + 48) * 96 + j] = .5 * value;
          rkb_h[(i + 48) * 96 + j + 48] = -.5 * value;
        } else if (op == GtoOperator::kNuclear) {
          rkb_h[i * 96 + j] = value;
        } else if (op == GtoOperator::kSmallNuclear) {
          rkb_h[(i + 48) * 96 + j + 48] += kSmallScale * kSmallScale * value;
        }
        transformed.At({i, j}) = raw.At({order[i], order[j]});
        maximum_imaginary =
            std::max(maximum_imaginary, std::abs(raw.At({i, j}).imag()));
      }
    }
    EXPECT_NO_THROW(KramersCheckHermitian(
        transformed.AsConst(), 512 * std::numeric_limits<double>::epsilon()));
#ifdef AUTOQC_USE_ZQUATEV
    if (op == GtoOperator::kOverlap) {
      native_s = native;
      paired_s = paired;
    }
#endif
  }
  EXPECT_GT(maximum_imaginary, 1e-5);
  for (const auto& matrix : {std::span(rkb_s), std::span(rkb_h)}) {
    for (std::size_t i = 0; i < 96; ++i) {
      for (std::size_t j = 0; j < 96; ++j) {
        rkb_paired[i * 96 + j] = matrix[rkb_order[i] * 96 + rkb_order[j]];
      }
    }
    EXPECT_NO_THROW(KramersCheckHermitian(
        {rkb_paired, {96, 96}}, 512 * std::numeric_limits<double>::epsilon()));
  }

#ifdef AUTOQC_USE_ZQUATEV
  // Last operator is W=<sigma.p chi|V|sigma.p chi>, including complex SOC.
  const auto needed = KramersGeneralizedEighWorkspace(48);
  auto scratch = Buffer<std::complex<double>>::Create(budget.GetAllocator(),
                                                      needed.controlled.scalar);
  auto real =
      Buffer<double>::Create(budget.GetAllocator(), needed.controlled.real);
  ASSERT_TRUE(scratch);
  ASSERT_TRUE(real);
  std::array<std::complex<double>, 48UZ * 48> coefficients{}, native_c{}, sc{};
  std::array<double, 24> eigen{};
  const auto solved = KramersGeneralizedEighInto(
      transformed.AsConst(), {paired_s, {48, 48}}, {eigen, {24}},
      {coefficients, {48, 48}},
      {scratch.Value().Span(), real.Value().Span(), {}}, 1e-12, needed.Bytes());
  ASSERT_EQ(solved.info, 0);
  ASSERT_EQ(solved.rank, 48U);
  for (std::size_t i = 0; i < 48; ++i) {
    for (std::size_t j = 0; j < 48; ++j) {
      native_c[order[i] * 48 + j] = coefficients[i * 48 + j];
    }
  }
  double residual = 0, metric_defect = 0;
  for (std::size_t i = 0; i < 48; ++i) {
    for (std::size_t j = 0; j < 48; ++j) {
      std::complex<double> hc{};
      for (std::size_t k = 0; k < 48; ++k) {
        hc += native[i * 48 + k] * native_c[k * 48 + j];
        sc[i * 48 + j] += native_s[i * 48 + k] * native_c[k * 48 + j];
      }
      residual =
          std::max(residual, std::abs(hc - eigen[j % 24] * sc[i * 48 + j]));
    }
  }
  for (std::size_t i = 0; i < 48; ++i) {
    for (std::size_t j = 0; j < 48; ++j) {
      std::complex<double> gram{};
      for (std::size_t k = 0; k < 48; ++k) {
        gram += std::conj(native_c[k * 48 + i]) * sc[k * 48 + j];
      }
      metric_defect =
          std::max(metric_defect, std::abs(gram - static_cast<double>(i == j)));
    }
  }
  EXPECT_LT(residual, 1e-9);
  EXPECT_LT(metric_defect, 1e-10);
  msg::println("libcint Kramers AO solve rank={} residual={:.3e} metric={:.3e}",
               solved.rank, residual, metric_defect);
  // Independent PySCF 2.14/scipy full complex RKB generalized spectrum.
  const std::array<double, 48> rkb_reference{
      -37569.63851195031,    -37569.336294979745,   -37567.563573579238,
      -37566.851541068012,   -37566.848823329499,   -37565.867521697372,
      -37564.83634801751,    -37564.718849015895,   -37564.718363497559,
      -37564.504822502138,   -37564.104808299431,   -37563.996995796282,
      -37563.611009865912,   -37563.505663853648,   -37563.457406553112,
      -37562.802562119359,   -37562.738652703265,   -37562.664135185361,
      -37562.024007397165,   -37561.713991585711,   -37561.680813933679,
      -37561.070677665513,   -37560.357703507136,   -37560.307483694982,
      -3.578495974435699,    -2.1493406042926666,   -1.5124669253646148,
      -1.5123770375242269,   -0.97052383408986809,  -0.56706156909850614,
      -0.54842417334601734,  -0.54836841015094551,  -0.41766416487606856,
      -0.093287934063905273, -0.093192695130362033, 0.47248930398573735,
      0.51960845414415713,   0.51969697103595724,   0.87125104505781403,
      0.87133112208160057,   1.2120281873828409,    1.2121841941308473,
      1.3135606083547,       1.8200638218194418,    1.820183017903001,
      2.045441299550018,     2.045581081755016,     3.3872264913690313};
  std::array<std::complex<double>, 96UZ * 96> rkb_metric{}, rkb_c{}, rkb_sc{};
  for (std::size_t i = 0; i < 96; ++i) {
    for (std::size_t j = 0; j < 96; ++j) {
      rkb_metric[i * 96 + j] = rkb_s[rkb_order[i] * 96 + rkb_order[j]];
    }
  }
  const auto rkb_needed = KramersGeneralizedEighWorkspace(96);
  auto rkb_scratch = Buffer<std::complex<double>>::Create(
      budget.GetAllocator(), rkb_needed.controlled.scalar);
  auto rkb_real =
      Buffer<double>::Create(budget.GetAllocator(), rkb_needed.controlled.real);
  ASSERT_TRUE(rkb_scratch);
  ASSERT_TRUE(rkb_real);
  std::array<double, 48> rkb_eigen{};
  const auto rkb_solved = KramersGeneralizedEighInto(
      {rkb_paired, {96, 96}}, {rkb_metric, {96, 96}}, {rkb_eigen, {48}},
      {rkb_c, {96, 96}},
      {rkb_scratch.Value().Span(), rkb_real.Value().Span(), {}});
  ASSERT_EQ(rkb_solved.info, 0);
  ASSERT_EQ(rkb_solved.rank, 96U);
  double spectrum_error = 0, rkb_residual = 0, rkb_gram = 0;
  for (std::size_t j = 0; j < 48; ++j) {
    spectrum_error =
        std::max(spectrum_error, std::abs(rkb_eigen[j] - rkb_reference[j]));
  }
  for (std::size_t i = 0; i < 96; ++i) {
    for (std::size_t j = 0; j < 96; ++j) {
      std::complex<double> hc{};
      for (std::size_t k = 0; k < 96; ++k) {
        hc += rkb_h[rkb_order[i] * 96 + rkb_order[k]] * rkb_c[k * 96 + j];
        rkb_sc[i * 96 + j] +=
            rkb_s[rkb_order[i] * 96 + rkb_order[k]] * rkb_c[k * 96 + j];
      }
      rkb_residual = std::max(
          rkb_residual, std::abs(hc - rkb_eigen[j % 48] * rkb_sc[i * 96 + j]));
    }
  }
  for (std::size_t i = 0; i < 96; ++i) {
    for (std::size_t j = 0; j < 96; ++j) {
      std::complex<double> gram{};
      for (std::size_t k = 0; k < 96; ++k) {
        gram += std::conj(rkb_c[k * 96 + i]) * rkb_sc[k * 96 + j];
      }
      rkb_gram =
          std::max(rkb_gram, std::abs(gram - static_cast<double>(i == j)));
    }
  }
  EXPECT_LT(spectrum_error, 1e-8);
  EXPECT_LT(rkb_residual, 1e-8);
  EXPECT_LT(rkb_gram, 1e-9);
  msg::println(
      "libcint RKB Kramers rank={} spectrum={:.3e} residual={:.3e} "
      "metric={:.3e}",
      rkb_solved.rank, spectrum_error, rkb_residual, rkb_gram);

#endif
  serial.Close();
  runtime.Shutdown();
#endif
}
}  // namespace autoqc

namespace autoqc {
TEST(GtoMath, NormalizationScaleAndAliasFailuresAreExplicit) {
  const std::array<RadialShell, 1> shells{{{1, 0, 2, 1, 0, 0}}};
  const std::array<double, 2> exponents{.5, 2};
  std::array<double, 2> coefficients{1e200, -3e199}, output{}, reference{};
  const BasisView basis{shells, exponents, coefficients, {}};
  NormalizeRadialCoefficientsInto(basis, 0, output);
  coefficients = {1., -.3};
  NormalizeRadialCoefficientsInto(basis, 0, reference);
  for (std::size_t i = 0; i < output.size(); ++i) {
    EXPECT_NEAR(output[i], reference[i], 1e-14);
  }
  EXPECT_THROW(NormalizeRadialCoefficientsInto(basis, 0, coefficients),
               ArrayError);
  const std::array<double, 2> repeated{1, 1};
  coefficients = {1., -1. + std::numeric_limits<double>::epsilon()};
  const BasisView cancellation{shells, repeated, coefficients, {}};
  EXPECT_THROW(NormalizeRadialCoefficientsInto(cancellation, 0, output),
               ArrayError);
}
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
            molecule.View()
                .layout.ao_loc[static_cast<std::size_t>(representation)];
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
            auto values =
                Buffer<double>::Create(allocator, ArrayProduct(packed.Shape()));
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
TEST(GtoTensor, BoundedPairBatchesMatchAnalyticCoulomb) {
  const auto allocator = SystemAllocator();
  auto basis = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                      "pair-batches", allocator);
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  std::array<CenterBasis, 8> assignments{};
  std::array<NuclearCenter, 8> centers{};
  for (std::size_t i = 0; i < centers.size(); ++i) {
    assignments[i] = CenterBasis{2, 0};
    centers[i] = NuclearCenter{
        {.21 * static_cast<double>(i), -.13 * static_cast<double>(i % 3),
         .07 * static_cast<double>(i % 2)},
        2,
        NuclearModel::kPoint,
        0};
  }
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  Runtime runtime;
  ExecutionContext context(runtime);
  const auto request =
      TensorRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical);
  std::size_t s4_peak = 0;
  for (auto symmetry : {GtoSymmetry::kS1, GtoSymmetry::kS4, GtoSymmetry::kS8}) {
    const GtoPlan plan(request, molecule.View(), symmetry, allocator);
    ASSERT_EQ(plan.Size(), 666U);
    auto values = Buffer<double>::Create(allocator, ArrayProduct(plan.Shape()));
    ASSERT_TRUE(values);
    std::array<std::ptrdiff_t, 4> strides{};
    const auto used = std::span(strides).first(plan.Shape().size());
    ContiguousStrides(plan.Shape(), used, ArrayOrder::kRowMajor);
    const NDArray<double> output(values.Value().Span(), plan.Shape(), used);
    std::ranges::fill(values.Value().Span(),
                      std::numeric_limits<double>::quiet_NaN());
    BudgetAllocator worker_budget(allocator);
    plan.Into(molecule.View(), output, worker_budget.GetAllocator(), context);
    EXPECT_EQ(worker_budget.Stats().live_bytes, 0U);
    // Eight identical one-AO shells create full 8x8 pair tiles and a tail.
    for (std::size_t i = 0; i < 8; ++i) {
      for (std::size_t j = 0; j < 8; ++j) {
        for (std::size_t k = 0; k < 8; ++k) {
          for (std::size_t l = 0; l < 8; ++l) {
            double separation = 0, t = 0;
            for (std::size_t axis = 0; axis < 3; ++axis) {
              const auto a = centers[i].position[axis],
                         b = centers[j].position[axis],
                         c = centers[k].position[axis],
                         d = centers[l].position[axis];
              separation += (a - b) * (a - b) + (c - d) * (c - d);
              const auto delta = (a + b - c - d) / 2;
              t += .5 * delta * delta;
            }
            const auto boys = t == 0 ? 1.
                                     : .5 * std::sqrt(std::numbers::pi / t) *
                                           std::erf(std::sqrt(t));
            const auto expected = std::sqrt(2 / std::numbers::pi) *
                                  std::exp(-.25 * separation) * boys;
            const auto p = Pair(i, j), q = Pair(k, l);
            const auto offset = symmetry == GtoSymmetry::kS1
                                    ? ((i * 8 + j) * 8 + k) * 8 + l
                                : symmetry == GtoSymmetry::kS4 ? p * 36 + q
                                                               : Pair(p, q);
            EXPECT_NEAR(output.data()[offset], expected, 1e-12);
          }
        }
      }
    }
    const auto peak = worker_budget.Stats().peak_bytes;
    ASSERT_GT(peak, 0U);
    if (symmetry == GtoSymmetry::kS4) {
      s4_peak = peak;
    } else if (symmetry == GtoSymmetry::kS8 &&
               request.backend == GtoBackend::kMd) {
      EXPECT_LT(peak, s4_peak);
    }
    BudgetAllocator exact(allocator, peak);
    plan.Into(molecule.View(), output, exact.GetAllocator(), context);
    EXPECT_EQ(exact.Stats().peak_bytes, peak);
    EXPECT_EQ(exact.Stats().live_bytes, 0U);
    BudgetAllocator rejected(allocator, peak - 1);
    std::ranges::fill(values.Value().Span(), 17.);
    EXPECT_THROW(
        plan.Into(molecule.View(), output, rejected.GetAllocator(), context),
        std::bad_alloc);
    EXPECT_EQ(rejected.Stats().live_bytes, 0U);
    for (const auto value : values.Value().Span()) {
      EXPECT_EQ(value, 17.);
    }
  }
  const Mole single(std::span(assignments).first(1), bases,
                    std::span(centers).first(1), 0, LengthUnit::kBohr,
                    allocator);
  const GtoPlan packed(request, single.View(), GtoSymmetry::kS8, allocator);
  // The input buffer must reject as a target before worker allocation.
  const auto coefficient = bases[0].coefficients[0];
  const NDArray<double, 1> alias(
      std::span(const_cast<double*>(bases[0].coefficients.data()), 1), {1});
  BudgetAllocator denied(allocator, 0);
  EXPECT_THROW(packed.Into(single.View(), alias.AsDynamic(),
                           denied.GetAllocator(), context),
               ArrayError);
  EXPECT_EQ(bases[0].coefficients[0], coefficient);
  EXPECT_EQ(denied.Stats().peak_bytes, 0U);
  context.Close();
  runtime.Shutdown();
}
TEST(GtoTensor, SharedOutputLayoutsKeepAliasAndInjectivityChecks) {
  const auto allocator = SystemAllocator();
  auto basis = BasisData::ParseNwchem("BASIS SPHERICAL\nHe P\n.7 1\nEND",
                                      "shared-layout", allocator);
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0., 0., 0.}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  const std::array inputs{molecule.View()};
  const GtoTask task{
      {GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}}};
  const std::array tasks{task, task};
  const GtoPlan plan(
      TensorRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical),
      inputs, tasks, allocator);
  GtoEngine engine(plan, inputs, allocator);
  std::array<double, 162> values{};
  const auto shape = plan.Shape(0);
  std::array<std::ptrdiff_t, 4> strides{};
  ContiguousStrides(shape, strides, ArrayOrder::kRowMajor);
  const NDArray<double> first(std::span(values).first(81), shape, strides);
  const auto second = first.Rebind(std::span(values).last(81));
  const std::array outputs{first, second};
  engine.ComputeBatch(inputs, 0, outputs);
  for (std::size_t i = 0; i < 81; ++i) {
    EXPECT_NEAR(values[i], values[i + 81], 1e-12);
  }
  const std::array<std::ptrdiff_t, 4> overlapping{1, 1, 1, 1};
  const NDArray<double> bad(std::span(values).first(81), shape, overlapping);
  const auto bad_second = bad.Rebind(std::span(values).last(81));
  for (const auto& invalid :
       {std::array{bad, bad_second}, std::array{first, bad_second},
        std::array{first, first.Rebind(std::span(values).first(81))}}) {
    values.fill(17.);
    EXPECT_THROW(engine.ComputeBatch(inputs, 0, invalid), ArrayError);
    for (const auto value : values) {
      EXPECT_EQ(value, 17.);
    }
  }
}
TEST(GtoTensor, UnifiedPlanMaterializationOwnsItsResources) {
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.5 1\nHe P\n.7 1\nHe S\n.9 1\nHe P\n1.1 1\nEND",
      "materialization", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0., 0., 0.}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  const std::array inputs{molecule.View()};
  const auto request =
      TensorRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical);
  std::array<GtoTask, 55> tasks{};
  std::size_t count = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      for (std::size_t k = 0; k <= i; ++k) {
        for (std::size_t l = 0; l <= k; ++l) {
          if (Pair(i, j) >= Pair(k, l)) {
            tasks[count++] = GtoTask{{GtoShell{0, i}, GtoShell{0, j},
                                      GtoShell{0, k}, GtoShell{0, l}}};
          }
        }
      }
    }
  }
  ASSERT_EQ(count, tasks.size());
  const GtoPlan explicit_plan(request, inputs, tasks, allocator);
  EXPECT_THROW(explicit_plan.Shape(), ArrayError);
  BudgetAllocator planner(allocator), expanded(allocator),
      rejected(allocator, 0);
  {
    const auto materialized = [&] {
      const GtoPlan whole(request, molecule.View(), GtoSymmetry::kS8,
                          planner.GetAllocator());
      EXPECT_EQ(whole.Size(), tasks.size());
      EXPECT_EQ(planner.Stats().live_bytes, whole.MetadataBytes());
      if (request.backend == GtoBackend::kMd) {
        EXPECT_LT(whole.MetadataBytes(), explicit_plan.MetadataBytes() / 2);
      }
      EXPECT_THROW(whole.Shape(0), ArrayError);
      EXPECT_THROW(whole.MaterializeShellPlan(rejected.GetAllocator()),
                   std::bad_alloc);
      EXPECT_EQ(rejected.Stats().live_bytes, 0U);
      return whole.MaterializeShellPlan(expanded.GetAllocator());
    }();
    EXPECT_EQ(planner.Stats().live_bytes, 0U);
    EXPECT_EQ(expanded.Stats().live_bytes, materialized.MetadataBytes());
    ASSERT_EQ(materialized.Size(), explicit_plan.Size());
    GtoEngine actual(materialized, inputs, allocator),
        reference(explicit_plan, inputs, allocator);
    for (std::size_t t = 0; t < tasks.size(); ++t) {
      ASSERT_TRUE(
          std::ranges::equal(materialized.Shape(t), explicit_plan.Shape(t)));
      std::array<double, 81> a{}, b{};
      std::array<std::ptrdiff_t, 4> strides{};
      ContiguousStrides(materialized.Shape(t), strides, ArrayOrder::kRowMajor);
      const std::array output_a{
          NDArray<double>(a, materialized.Shape(t), strides)},
          output_b{NDArray<double>(b, explicit_plan.Shape(t), strides)};
      actual.ComputeBatch(inputs, t, output_a);
      reference.ComputeBatch(inputs, t, output_b);
      for (std::size_t i = 0; i < output_a[0].Size(); ++i) {
        EXPECT_NEAR(a[i], b[i], 1e-12);
      }
    }
  }
  EXPECT_EQ(expanded.Stats().live_bytes, 0U);
}

TEST(GtoTensor, InterleavedShellPairsAndPackedCoulombConsumption) {
  constexpr std::size_t kNumAOs = 8;
  constexpr auto kNumPairs = kNumAOs * (kNumAOs + 1) / 2;
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.5 1\nH S\n.7 1\nLi P\n.9 1 .2\n.45 .3 1\nEND",
      "interleaved", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{1, 0},
                               CenterBasis{3, 0}};
  const std::array centers{
      NuclearCenter{{0., 0., 0.}, 2, NuclearModel::kPoint, 0.},
      NuclearCenter{{.2, .1, -.3}, 1, NuclearModel::kPoint, 0.},
      NuclearCenter{{.5, -.2, .7}, 3, NuclearModel::kPoint, 0.}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  const auto request =
      TensorRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical);
  const std::array inputs{molecule.View()};
  const std::array tasks{GtoTask{
      {GtoShell{0, 2}, GtoShell{0, 1}, GtoShell{0, 2}, GtoShell{0, 0}}}};
  const GtoPlan reference_plan(request, inputs, tasks, allocator);
  GtoEngine reference_engine(reference_plan, inputs, allocator);
  std::array<double, 36> reference_values{};
  const NDArray<double, 4> reference(reference_values, {6, 1, 6, 1});
  const std::array reference_outputs{reference.AsDynamic()};
  reference_engine.ComputeBatch(inputs, 0, reference_outputs);
  EXPECT_GT(std::abs(reference.At({0, 0, 1, 0})), 1e-9);
  Runtime runtime;
  ExecutionPolicy policy;
#ifdef _OPENMP
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = 2;
#endif
  ExecutionContext context(runtime, policy);
  std::array<double, kNumAOs * kNumAOs * kNumAOs * kNumAOs> dense{};
  const GtoPlan dense_plan(request, molecule.View(), GtoSymmetry::kS1,
                           allocator);
  const NDArray<double, 4> dense_view(dense,
                                      {kNumAOs, kNumAOs, kNumAOs, kNumAOs});
  dense_plan.Into(molecule.View(), dense_view.AsDynamic(), allocator, context);
  for (const auto symmetry : {GtoSymmetry::kS4, GtoSymmetry::kS8}) {
    const GtoPlan plan(request, molecule.View(), symmetry, allocator);
    auto allocation =
        Buffer<double>::Create(allocator, ArrayProduct(plan.Shape()));
    ASSERT_TRUE(allocation);
    auto& data = allocation.Value();
    std::fill(data.Span().begin(), data.Span().end(),
              std::numeric_limits<double>::quiet_NaN());
    std::array<std::ptrdiff_t, 2> strides{};
    ContiguousStrides(plan.Shape(),
                      std::span(strides).first(plan.Shape().size()),
                      ArrayOrder::kRowMajor);
    const NDArray<double> output(data.Span(), plan.Shape(),
                                 std::span(strides).first(plan.Shape().size()));
    plan.Into(molecule.View(), output, allocator, context);
    EXPECT_NEAR(
        data.Data()[symmetry == GtoSymmetry::kS8 ? 25 : 4 * kNumPairs + 6],
        reference.At({0, 0, 1, 0}), 1e-12);
    for (const auto value : data.Span()) {
      EXPECT_TRUE(std::isfinite(value));
    }
    const auto element = [&](std::size_t i, std::size_t j, std::size_t k,
                             std::size_t l) {
      const auto p = Pair(i, j), q = Pair(k, l);
      return data.Data()[symmetry == GtoSymmetry::kS8 ? Pair(p, q)
                                                      : p * kNumPairs + q];
    };
    for (const bool symmetric_density : {false, true}) {
      std::array<double, kNumAOs * kNumAOs> density{};
      for (std::size_t i = 0; i < kNumAOs; ++i) {
        for (std::size_t j = 0; j < kNumAOs; ++j) {
          density[i * kNumAOs + j] =
              symmetric_density
                  ? std::sin(static_cast<double>(i + j + 1))
                  : std::sin(static_cast<double>(i * kNumAOs + j + 1));
        }
      }
      for (std::size_t i = 0; i < kNumAOs; ++i) {
        for (std::size_t j = 0; j < kNumAOs; ++j) {
          double packed_j = 0, packed_k = 0, dense_j = 0, dense_k = 0;
          for (std::size_t k = 0; k < kNumAOs; ++k) {
            for (std::size_t l = 0; l < kNumAOs; ++l) {
              packed_j += element(i, j, k, l) * density[k * kNumAOs + l];
              packed_k += element(i, k, j, l) * density[k * kNumAOs + l];
              dense_j +=
                  dense[((i * kNumAOs + j) * kNumAOs + k) * kNumAOs + l] *
                  density[k * kNumAOs + l];
              dense_k +=
                  dense[((i * kNumAOs + k) * kNumAOs + j) * kNumAOs + l] *
                  density[k * kNumAOs + l];
            }
          }
          EXPECT_NEAR(packed_j, dense_j, 2e-12);
          EXPECT_NEAR(packed_k, dense_k, 2e-12);
        }
      }
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(GtoTensor, SmallOverlapMatchesTwiceKinetic) {
  if constexpr (kGtoBackend != GtoBackend::kLibcint &&
                kGtoBackend != GtoBackend::kMd) {
    GTEST_SKIP() << "selected provider does not export RKB kernels";
  }
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n11720 1\nHe P\n17.7 1\nEND", "rkb",
      SystemAllocator());
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{.1, -.2, .3}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      SystemAllocator());
  const auto small =
      TensorRequest(GtoOperator::kSmallOverlap, AoRepresentation::kSpinor);
  const auto kinetic =
      TensorRequest(GtoOperator::kKinetic, AoRepresentation::kSpinor);
  const GtoPlan sp(small, molecule.View(), GtoSymmetry::kS1, SystemAllocator());
  const GtoPlan tp(kinetic, molecule.View(), GtoSymmetry::kS1,
                   SystemAllocator());
  std::array<std::complex<double>, 64> s{}, t{};
  const NDArray<std::complex<double>, 2> sv(s, {8, 8}), tv(t, {8, 8});
  Runtime runtime;
  ExecutionContext serial(runtime);
  sp.Into(molecule.View(), sv.AsDynamic(), SystemAllocator(), serial);
  tp.Into(molecule.View(), tv.AsDynamic(), SystemAllocator(), serial);
  for (std::size_t i = 0; i < s.size(); ++i) {
    EXPECT_LE(
        std::abs(s[i] - 2. * t[i]),
        64 * std::numeric_limits<double>::epsilon() * (1 + std::abs(s[i])));
  }
  auto breit =
      TensorRequest(GtoOperator::kBreitLSLS, AoRepresentation::kSpinor);
  breit.memory_mode = GtoMemoryMode::kControlled;
  const std::array inputs{molecule.View()};
  EXPECT_EQ(QueryGto(breit, inputs).support, GtoSupport::kUnsupported);
  serial.Close();
  runtime.Shutdown();
}

}  // namespace autoqc
#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_LIBCINT)
// gto integrals
namespace autoqc {
static_assert(!std::is_default_constructible_v<GtoRequest>);
static_assert(!std::is_constructible_v<GtoEngine, GtoPlan&&,
                                       std::span<const MoleView>, Allocator>);

TEST(GtoIntegrals, WholePlanStreamsBoundedShellBatches) {
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.5 1 .2\n1.1 .3 1\nHe P\n.7 1\n"
      "He D\n1.2 1\nEND",
      "bounded shells", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{.1, -.2, .3}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  const std::array inputs{molecule.View()};
  for (auto op : {GtoOperator::kCoulomb, GtoOperator::kCoulombSSLL,
                  GtoOperator::kCoulombSSSS, GtoOperator::kGauntLSSL,
                  GtoOperator::kBreitSLLS}) {
    for (auto representation :
         {AoRepresentation::kSpherical, AoRepresentation::kSpinor}) {
      if (representation != AoRepresentation::kSpinor &&
          op != GtoOperator::kCoulomb) {
        continue;
      }
      SCOPED_TRACE(static_cast<int>(op));
      SCOPED_TRACE(static_cast<int>(representation));
      GtoRequest request{GtoBackend::kLibcint, op, representation};
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      std::array<GtoTask, 81> tasks{};
      std::size_t count = 0;
      // Independent ordered enumeration, without the production pair helpers.
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
          for (std::size_t k = 0; k < 3; ++k) {
            for (std::size_t l = 0; l < 3; ++l) {
              if (representation != AoRepresentation::kSpinor &&
                  (i < j || k < l || i < k || (i == k && j < l))) {
                continue;
              }
              tasks[count++] = GtoTask{{GtoShell{0, i}, GtoShell{0, j},
                                        GtoShell{0, k}, GtoShell{0, l}}};
            }
          }
        }
      }
      BudgetAllocator planner(allocator);
      const GtoPlan plan(request, molecule.View(), GtoSymmetry::kS1,
                         planner.GetAllocator());
      const GtoPlan reference(request, inputs, std::span(tasks).first(count),
                              allocator);
      ASSERT_EQ(plan.Size(), count);
      EXPECT_EQ(plan.Memory().Bytes(), reference.Memory().Bytes());
      EXPECT_LT(plan.MetadataBytes(), reference.MetadataBytes());
      EXPECT_EQ(plan.MetadataBytes(), planner.Stats().live_bytes);
      EXPECT_THROW(plan.ShellTask(count), ArrayError);
      EXPECT_THROW(reference.ShellTask(0), ArrayError);
      if (op == GtoOperator::kCoulomb &&
          representation == AoRepresentation::kSpinor) {
        auto limited = molecule.View();
        limited.max_memory = 1;
        auto bounded_request = request;
        bounded_request.memory_mode = GtoMemoryMode::kControlled;
        const GtoPlan bounded(bounded_request, limited, GtoSymmetry::kS1,
                              allocator);
        auto data = GtoAllocate<std::complex<double>>(
            allocator, ArrayProduct(bounded.Shape()));
        std::ranges::fill(data.Span(), std::complex<double>{17});
        std::array<std::ptrdiff_t, 4> strides{};
        ContiguousStrides(bounded.Shape(), strides, ArrayOrder::kRowMajor);
        const NDArray<std::complex<double>> output(data.Span(), bounded.Shape(),
                                                   strides);
        BudgetAllocator denied(allocator, 0);
        Runtime runtime;
        ExecutionContext context(runtime);
        // Individually feasible engine, but the complete result exceeds 1 MB.
        EXPECT_THROW(
            bounded.Into(limited, output, denied.GetAllocator(), context),
            ArrayError);
        EXPECT_EQ(denied.Stats().allocations, 0U);
        EXPECT_TRUE(std::ranges::all_of(
            data.Span(), [](auto value) { return value == 17.; }));
        context.Close();
        runtime.Shutdown();
      }
      for (std::size_t i = 0; i < count; ++i) {
        const auto task = plan.ShellTask(i);
        for (std::size_t axis = 0; axis < 4; ++axis) {
          EXPECT_EQ(task.axes[axis].slot, 0U);
          EXPECT_EQ(task.axes[axis].shell, tasks[i].axes[axis].shell);
        }
      }
      const auto evaluate = [&]<class T>() {
        constexpr auto kCapacity = GtoEngine::kBatchLimit;
        std::size_t max_size = 0;
        for (std::size_t i = 0; i < count; ++i) {
          max_size = std::max(max_size, ArrayProduct(reference.Shape(i)));
        }
        auto actual = GtoAllocate<T>(allocator, kCapacity * max_size);
        auto expected = GtoAllocate<T>(allocator, kCapacity * max_size);
        BudgetAllocator workers(allocator);
        GtoEngine engine(plan, inputs, workers.GetAllocator()),
            oracle(reference, inputs, allocator);
        const auto allocations = workers.Stats().allocations;
        const auto planned_allocations = planner.Stats().allocations;
        std::array<std::array<std::size_t, 4>, kCapacity> shapes{};
        std::array<std::array<std::ptrdiff_t, 4>, kCapacity> strides{};
        PmrResource descriptors(allocator);
        std::pmr::vector<NDArray<T>> outputs(&descriptors),
            references(&descriptors);
        outputs.reserve(kCapacity + 1);
        references.reserve(kCapacity);
        const auto ao =
            molecule.View()
                .layout.ao_loc[static_cast<std::size_t>(representation)];
        for (std::size_t first = 0; first < count; first += kCapacity) {
          const auto size = std::min(kCapacity, count - first);
          outputs.clear();
          references.clear();
          for (std::size_t b = 0; b < size; ++b) {
            const auto task = plan.ShellTask(first + b);
            for (std::size_t axis = 0; axis < 4; ++axis) {
              const auto shell = task.axes[axis].shell;
              shapes[b][axis] = ao[shell + 1] - ao[shell];
            }
            ContiguousStrides(shapes[b], strides[b], ArrayOrder::kRowMajor);
            outputs.emplace_back(actual.Span().subspan(b * max_size), shapes[b],
                                 strides[b]);
            references.emplace_back(expected.Span().subspan(b * max_size),
                                    shapes[b], strides[b]);
          }
          auto batch = std::span(outputs).first(size);
          std::ranges::fill(actual.Span(), T{17});
          // A bad final block must be rejected before writing the first block.
          const auto saved = outputs[size - 1];
          outputs[size - 1] = outputs[0];
          if (size > 1) {
            EXPECT_THROW(engine.ComputeBatch(inputs, first, batch), ArrayError);
            EXPECT_TRUE(std::ranges::all_of(actual.Span(),
                                            [](T x) { return x == T{17}; }));
          }
          outputs[size - 1] = saved;
          engine.ComputeBatch(inputs, first, batch);
          oracle.ComputeBatch(inputs, first, std::span(references).first(size));
          for (std::size_t b = 0; b < size; ++b) {
            for (std::size_t j = 0; j < outputs[b].Size(); ++j) {
              EXPECT_NEAR(
                  std::abs(outputs[b].data()[j] - references[b].data()[j]), 0.,
                  2e-11);
            }
          }
          engine.ComputeBatch(inputs, first, batch, GtoWrite::kAccumulate);
          for (std::size_t b = 0; b < size; ++b) {
            for (std::size_t j = 0; j < outputs[b].Size(); ++j) {
              EXPECT_NEAR(std::abs(outputs[b].data()[j] -
                                   T{2} * references[b].data()[j]),
                          0., 4e-11);
            }
          }
        }
        EXPECT_NO_THROW(
            engine.ComputeBatch(inputs, count, std::span<const NDArray<T>>{}));
        EXPECT_THROW(
            engine.ComputeBatch(inputs, count, std::span(outputs).first(1)),
            ArrayError);
        outputs.resize(kCapacity + 1, outputs[0]);
        EXPECT_THROW(engine.ComputeBatch(inputs, 0, std::span(outputs)),
                     ArrayError);
        auto denied = inputs;
        denied[0].max_memory = 0;
        std::ranges::fill(actual.Span(), T{17});
        EXPECT_THROW(
            engine.ComputeBatch(denied, 0, std::span(outputs).first(1)),
            ArrayError);
        EXPECT_TRUE(std::ranges::all_of(
            actual.Span(), [](T value) { return value == T{17}; }));
        EXPECT_EQ(workers.Stats().allocations, allocations);
        EXPECT_EQ(planner.Stats().allocations, planned_allocations);
      };
      if (representation == AoRepresentation::kSpinor) {
        evaluate.template operator()<std::complex<double>>();
      } else {
        evaluate.template operator()<double>();
      }
    }
  }
}

struct IntegralTestBasis {
  std::array<RadialShell, 1> shells{{{2, 0, 1, 1, 0, 0}}};
  std::array<double, 1> exponents{.5};
  std::array<double, 2> coefficients{1, 1};
  BasisView View() const {
    BasisView view{shells,
                   exponents,
                   std::span(coefficients).first(shells[0].nctr),
                   {},
                   AoRepresentation::kSpherical};
    view.identity = IdentifyBasis(view);
    return view;
  }
};
static constexpr std::array kIntegralAssignments{CenterBasis{2, 0}};
static constexpr std::array kIntegralNuclei{
    NuclearCenter{{.1, -.2, .3}, 2, NuclearModel::kPoint, 0}};
static constexpr std::array kIntegralTasks{
    GtoTask{{GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}}}};

TEST(GtoIntegrals, AnalyticRealSAndGaussianNucleus) {
  const IntegralTestBasis data;
  const std::array bases{data.View()};
  const Mole molecule(kIntegralAssignments, bases, kIntegralNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array operators{GtoOperator::kOverlap, GtoOperator::kKinetic,
                             GtoOperator::kNuclear, GtoOperator::kCoulomb};
  const std::array expected{1., .75, -4 / std::sqrt(std::numbers::pi),
                            std::sqrt(2 / std::numbers::pi)};
  for (std::size_t op = 0; op < operators.size(); ++op) {
    const GtoRequest request{GtoBackend::kLibcint, operators[op],
                             AoRepresentation::kSpherical};
    BudgetAllocator planner(SystemAllocator());
    const GtoPlan plan(request, inputs, kIntegralTasks, planner.GetAllocator());
    EXPECT_EQ(planner.Stats().live_bytes, plan.MetadataBytes());
    BudgetAllocator budget(SystemAllocator(), plan.Memory().Bytes());
    {
      GtoEngine engine(plan, inputs, budget.GetAllocator());
      EXPECT_EQ(budget.Stats().allocations, 1);
      std::array<double, 1> value{};
      const std::array<std::ptrdiff_t, 4> strides{1, 1, 1, 1};
      const std::array outputs{NDArray<double>(
          value, plan.Shape(0), std::span(strides).first(plan.Rank()))};
      engine.ComputeBatch(inputs, 0, outputs);
      EXPECT_NEAR(value[0], expected[op], 2e-13);
      engine.ComputeBatch(inputs, 0, outputs, GtoWrite::kAccumulate);
      EXPECT_NEAR(value[0], 2 * expected[op], 4e-13);
      EXPECT_EQ(budget.Stats().allocations, 1);
      EXPECT_EQ(budget.Stats().live_bytes, plan.Memory().Bytes());
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0);
    BudgetAllocator small(SystemAllocator(), plan.Memory().Bytes() - 1);
    EXPECT_THROW(GtoEngine(plan, inputs, small.GetAllocator()), std::bad_alloc);
    EXPECT_EQ(small.Stats().live_bytes, 0);
  }
  auto nuclei = kIntegralNuclei;
  nuclei[0].model = NuclearModel::kGaussian;
  nuclei[0].zeta = 2;
  const auto finite =
      molecule.WithGeometry(nuclei, LengthUnit::kBohr, SystemAllocator());
  const std::array finite_inputs{finite.View()};
  const GtoPlan plan({GtoBackend::kLibcint, GtoOperator::kNuclear,
                      AoRepresentation::kCartesian},
                     finite_inputs, kIntegralTasks, SystemAllocator());
  GtoEngine engine(plan, finite_inputs, SystemAllocator());
  std::array<double, 1> value{};
  const NDArray<double, 2> output(value, {1, 1});
  const std::array outputs{output.AsDynamic()};
  engine.ComputeBatch(finite_inputs, 0, outputs);
  EXPECT_NEAR(value[0], -4 / std::sqrt(std::numbers::pi) * std::sqrt(2. / 3),
              2e-13);
}

TEST(GtoIntegrals, RealSpinorKernelsAndChemistsIndices) {
  const IntegralTestBasis data;
  const std::array bases{data.View()};
  const Mole molecule(kIntegralAssignments, bases, kIntegralNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  for (const auto op : {GtoOperator::kOverlap, GtoOperator::kKinetic,
                        GtoOperator::kNuclear, GtoOperator::kCoulomb}) {
    const GtoPlan plan({GtoBackend::kLibcint, op, AoRepresentation::kSpinor},
                       inputs, kIntegralTasks, SystemAllocator());
    GtoEngine engine(plan, inputs, SystemAllocator());
    std::array<std::complex<double>, 16> value{};
    const std::array<std::ptrdiff_t, 4> strides{8, 4, 2, 1};
    const std::array outputs{NDArray<std::complex<double>>(
        value, plan.Shape(0), std::span(strides).last(plan.Rank()))};
    engine.ComputeBatch(inputs, 0, outputs);
    const auto coefficient = op == GtoOperator::kOverlap   ? 1.
                             : op == GtoOperator::kKinetic ? .75
                             : op == GtoOperator::kNuclear
                                 ? -4 / std::sqrt(std::numbers::pi)
                                 : std::sqrt(2 / std::numbers::pi);
    for (std::size_t i = 0; i < outputs[0].Size(); ++i) {
      const bool diagonal = i % 2 == (i / 2) % 2 &&
                            (plan.Rank() == 2 || (i / 4) % 2 == (i / 8) % 2);
      EXPECT_NEAR(std::abs(value[i] - (diagonal ? coefficient : 0)), 0, 3e-13);
    }
  }
}

TEST(GtoIntegrals,
     CartesianNormalizationGeneralContractionsAndNegativeStrides) {
  IntegralTestBasis data;
  data.shells[0].l = 2;
  data.shells[0].nctr = 2;
  const std::array bases{data.View()};
  const Mole molecule(kIntegralAssignments, bases, kIntegralNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  const GtoPlan plan({GtoBackend::kLibcint, GtoOperator::kOverlap,
                      AoRepresentation::kCartesian},
                     inputs, kIntegralTasks, SystemAllocator());
  EXPECT_EQ(plan.Shape(0)[0], 12);
  GtoEngine engine(plan, inputs, SystemAllocator());
  std::array<double, 144> values{};
  const NDArray<double, 2> output(values, {12, 12}, {-12, 1}, 132);
  const std::array outputs{output.AsDynamic()};
  engine.ComputeBatch(inputs, 0, outputs);
  for (std::size_t a = 0; a < 12; ++a) {
    EXPECT_NEAR(output.At({a, a}), 1, 3e-13);
    EXPECT_NEAR(output.At({a, (a + 6) % 12}), 1, 3e-13);
  }
  EXPECT_NEAR(output.At({0, 3}), 1. / 3, 3e-13);
  EXPECT_NEAR(output.At({0, 1}), 0, 3e-13);
}

TEST(GtoIntegrals, MixedSlotsScreenedZeroAndStalePlan) {
  const IntegralTestBasis data;
  const std::array bases{data.View()};
  const Mole molecule(kIntegralAssignments, bases, kIntegralNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  auto nuclei = kIntegralNuclei;
  nuclei[0].position[0] += 100;
  const auto far =
      molecule.WithGeometry(nuclei, LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View(), far.View()};
  auto tasks = std::array{kIntegralTasks[0], kIntegralTasks[0]};
  tasks[1].axes[1].slot = 1;
  const GtoPlan plan({GtoBackend::kLibcint, GtoOperator::kOverlap,
                      AoRepresentation::kSpherical},
                     inputs, tasks, SystemAllocator());
  GtoEngine engine(plan, inputs, SystemAllocator());
  std::array<double, 2> values{7, 9};
  const NDArray<double, 2> local(std::span(values).first(1), {1, 1});
  const NDArray<double, 2> remote(std::span(values).last(1), {1, 1});
  const std::array outputs{local.AsDynamic(), remote.AsDynamic()};
  engine.ComputeBatch(inputs, 0, outputs);
  EXPECT_NEAR(values[0], 1, 2e-13);
  EXPECT_EQ(values[1], 0);
  values[1] = 3;
  engine.ComputeBatch(inputs, 1, std::span(outputs).last(1),
                      GtoWrite::kAccumulate);
  EXPECT_EQ(values[1], 3);
  const std::array changed{far.View(), far.View()};
  EXPECT_THROW(engine.ComputeBatch(changed, 0, outputs), ArrayError);
  EXPECT_THROW(GtoEngine(plan, changed, SystemAllocator()), ArrayError);
  const std::array aliased{local.AsDynamic(), local.AsDynamic()};
  EXPECT_THROW(engine.ComputeBatch(inputs, 0, aliased), ArrayError);
  EXPECT_THROW(engine.ComputeBatch(inputs, 2, outputs), ArrayError);
}

TEST(GtoIntegrals, CoulombOptimizerOwnershipAndBudget) {
  const IntegralTestBasis data;
  const std::array bases{data.View()};
  const Mole molecule(kIntegralAssignments, bases, kIntegralNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical};
  EXPECT_FALSE(QueryGto(request, inputs).external_allocations);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  EXPECT_TRUE(QueryGto(request, inputs).external_allocations);
  BudgetAllocator planner(SystemAllocator()), cloned(SystemAllocator());
  {
    const auto materialized = [&] {
      const GtoPlan plan(request, inputs, kIntegralTasks,
                         planner.GetAllocator());
      EXPECT_EQ(planner.Stats().live_bytes, plan.MetadataBytes());
      EXPECT_GT(plan.ExternalMemory().packing_payload_bytes, 0U);
      EXPECT_TRUE(plan.ExternalMemory().unbounded_internal);
      const auto admitted =
          plan.Memory().Bytes() + plan.ExternalMemory().packing_payload_bytes;
      EXPECT_THROW(GtoPlan(request, inputs, kIntegralTasks, SystemAllocator(),
                           admitted - 1),
                   ArrayError);
      EXPECT_NO_THROW(GtoPlan(request, inputs, kIntegralTasks,
                              SystemAllocator(), admitted));
      return plan.MaterializeShellPlan(cloned.GetAllocator());
    }();
    EXPECT_EQ(planner.Stats().live_bytes, 0U);
    EXPECT_EQ(cloned.Stats().live_bytes, materialized.MetadataBytes());
    GtoEngine engine(materialized, inputs, SystemAllocator());
    std::array<double, 1> value{};
    const NDArray<double, 4> output(value, {1, 1, 1, 1});
    const std::array outputs{output.AsDynamic()};
    engine.ComputeBatch(inputs, 0, outputs);
    EXPECT_NEAR(value[0], std::sqrt(2 / std::numbers::pi), 2e-13);
    engine.ComputeBatch(inputs, 0, outputs, GtoWrite::kAccumulate);
    EXPECT_NEAR(value[0], 2 * std::sqrt(2 / std::numbers::pi), 4e-13);
  }
  EXPECT_EQ(cloned.Stats().live_bytes, 0U);
}

TEST(GtoIntegrals, CapabilitiesBudgetFailureAndInvalidBatchAreExplicit) {
  const IntegralTestBasis data;
  const std::array bases{data.View()};
  const Mole molecule(kIntegralAssignments, bases, kIntegralNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpherical};
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kNative);
  request.derivative_order = 1;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
  EXPECT_THROW(GtoPlan(request, inputs, kIntegralTasks, SystemAllocator()),
               ArrayError);
  request.derivative_order = 0;
  request.backend = GtoBackend::kLibintx;
  const auto support = QueryGto(request, inputs).support;
  EXPECT_TRUE(support == GtoSupport::kUnsupported ||
              support == GtoSupport::kUnavailable);
  EXPECT_THROW(GtoPlan(request, inputs, kIntegralTasks, SystemAllocator()),
               ArrayError);
  request.backend = GtoBackend::kLibcint;
  BudgetAllocator zero(SystemAllocator(), 0);
  EXPECT_THROW(GtoPlan(request, inputs, kIntegralTasks, zero.GetAllocator()),
               std::bad_alloc);
  EXPECT_EQ(zero.Stats().live_bytes, 0);
  EXPECT_THROW(GtoPlan(request, inputs, kIntegralTasks, SystemAllocator(), 1),
               ArrayError);
  const std::array tasks{kIntegralTasks[0], kIntegralTasks[0]};
  const GtoPlan plan(request, inputs, tasks, SystemAllocator());
  GtoEngine engine(plan, inputs, SystemAllocator());
  std::array<double, 3> values{7, 8, 9};
  const NDArray<double, 2> valid(std::span(values).first(1), {1, 1});
  const NDArray<double, 2> invalid(std::span(values).last(2), {1, 2});
  const std::array outputs{valid.AsDynamic(), invalid.AsDynamic()};
  EXPECT_THROW(engine.ComputeBatch(inputs, 0, outputs), ArrayError);
  EXPECT_EQ(values[0], 7);
}
TEST(GtoIntegrals, TightDiffuseAndHigherAngularOverlapNorms) {
  for (std::uint32_t l = 0; l <= 8; ++l) {
    for (const double exponent : {1e-8, .5, 1e8}) {
      IntegralTestBasis data;
      data.shells[0].l = l;
      data.exponents[0] = exponent;
      const std::array bases{data.View()};
      const Mole molecule(kIntegralAssignments, bases, kIntegralNuclei, 0,
                          LengthUnit::kBohr, SystemAllocator());
      const std::array inputs{molecule.View()};
      for (const auto representation :
           {AoRepresentation::kCartesian, AoRepresentation::kSpherical}) {
        const GtoPlan plan(
            {GtoBackend::kLibcint, GtoOperator::kOverlap, representation},
            inputs, kIntegralTasks, SystemAllocator());
        GtoEngine engine(plan, inputs, SystemAllocator());
        const auto n = plan.Shape(0)[0];
        auto values = Buffer<double>::Create(SystemAllocator(), n * n);
        ASSERT_TRUE(values);
        const NDArray<double, 2> output(values.Value().Span(), {n, n});
        const std::array outputs{output.AsDynamic()};
        engine.ComputeBatch(inputs, 0, outputs);
        for (std::size_t a = 0; a < n; ++a) {
          EXPECT_NEAR(output.At({a, a}), 1., 2e-11)
              << "l=" << l << " exponent=" << exponent;
        }
      }
    }
  }
}
TEST(GtoIntegrals, InputAliasingAndForgedGeometryAreRejected) {
  IntegralTestBasis data;
  const std::array bases{data.View()};
  const Mole molecule(kIntegralAssignments, bases, kIntegralNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  const GtoPlan plan({GtoBackend::kLibcint, GtoOperator::kOverlap,
                      AoRepresentation::kSpherical},
                     inputs, kIntegralTasks, SystemAllocator());
  GtoEngine engine(plan, inputs, SystemAllocator());
  const NDArray<double, 2> alias(data.exponents, {1, 1});
  const std::array outputs{alias.AsDynamic()};
  EXPECT_THROW(engine.ComputeBatch(inputs, 0, outputs), ArrayError);
  EXPECT_EQ(data.exponents[0], .5);
  auto forged = inputs;
  auto centers = kIntegralNuclei;
  centers[0].position[0] += 1;
  forged[0].centers = centers;
  EXPECT_THROW(GtoEngine(plan, forged, SystemAllocator()), ArrayError);
}
TEST(GtoIntegrals, ComplexPairExchangeAndBraConjugation) {
  IntegralTestBasis data;
  data.shells[0].l = 1;
  const std::array bases{data.View()};
  const Mole first(kIntegralAssignments, bases, kIntegralNuclei, 0,
                   LengthUnit::kBohr, SystemAllocator());
  auto nuclei = kIntegralNuclei;
  nuclei[0].position = {.7, .4, -.1};
  const auto second =
      first.WithGeometry(nuclei, LengthUnit::kBohr, SystemAllocator());
  nuclei[0].position = {-.5, .6, .8};
  const auto third =
      first.WithGeometry(nuclei, LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{first.View(), second.View(), third.View()};
  const std::array tasks{
      GtoTask{{GtoShell{0, 0}, GtoShell{1, 0}, GtoShell{2, 0}, GtoShell{0, 0}}},
      GtoTask{{GtoShell{2, 0}, GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{1, 0}}},
      GtoTask{
          {GtoShell{1, 0}, GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{2, 0}}}};
  const GtoPlan plan(
      {GtoBackend::kLibcint, GtoOperator::kCoulomb, AoRepresentation::kSpinor},
      inputs, tasks, SystemAllocator());
  GtoEngine engine(plan, inputs, SystemAllocator());
  constexpr std::size_t kBlock = std::size_t{6} * 6 * 6 * 6;
  auto values =
      Buffer<std::complex<double>>::Create(SystemAllocator(), 3 * kBlock);
  ASSERT_TRUE(values);
  const NDArray<std::complex<double>, 4> original(
      values.Value().Span().first(kBlock), {6, 6, 6, 6});
  const NDArray<std::complex<double>, 4> exchange(
      values.Value().Span().subspan(kBlock, kBlock), {6, 6, 6, 6});
  const NDArray<std::complex<double>, 4> conjugate(
      values.Value().Span().last(kBlock), {6, 6, 6, 6});
  const std::array outputs{original.AsDynamic(), exchange.AsDynamic(),
                           conjugate.AsDynamic()};
  engine.ComputeBatch(inputs, 0, outputs);
  double imaginary = 0;
  for (std::size_t i = 0; i < 6; ++i) {
    for (std::size_t j = 0; j < 6; ++j) {
      for (std::size_t k = 0; k < 6; ++k) {
        for (std::size_t l = 0; l < 6; ++l) {
          const auto value = original.At({i, j, k, l});
          imaginary = std::max(imaginary, std::abs(value.imag()));
          EXPECT_NEAR(std::abs(value - exchange.At({k, l, i, j})), 0, 2e-13);
          EXPECT_NEAR(std::abs(std::conj(value) - conjugate.At({j, i, l, k})),
                      0, 2e-13);
        }
      }
    }
  }
  EXPECT_GT(imaginary, 1e-5);
}
}  // namespace autoqc

namespace autoqc {
TEST(GtoIntegrals, BatchOrderAndCrossDescriptorAliasing) {
  const IntegralTestBasis data;
  const std::array bases{data.View()};
  const Mole molecule(kIntegralAssignments, bases, kIntegralNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array tasks{kIntegralTasks[0], kIntegralTasks[0],
                         kIntegralTasks[0], kIntegralTasks[0]};
  const GtoPlan plan({GtoBackend::kLibcint, GtoOperator::kOverlap,
                      AoRepresentation::kSpherical},
                     inputs, tasks, SystemAllocator());
  GtoEngine engine(plan, inputs, SystemAllocator());
  std::array<double, 4> values{};
  const std::array views{
      NDArray<double, 2>(std::span(values).subspan(0, 1), {1, 1}),
      NDArray<double, 2>(std::span(values).subspan(1, 1), {1, 1}),
      NDArray<double, 2>(std::span(values).subspan(2, 1), {1, 1}),
      NDArray<double, 2>(std::span(values).subspan(3, 1), {1, 1})};
  auto outputs = std::array{views[0].AsDynamic(), views[1].AsDynamic(),
                            views[2].AsDynamic(), views[3].AsDynamic()};
  engine.ComputeBatch(inputs, 0, outputs);
  for (double value : values) {
    EXPECT_NEAR(value, 1., 1e-13);
  }
  std::swap(outputs[0], outputs[2]);
  std::swap(outputs[1], outputs[3]);
  values.fill(7.);
  engine.ComputeBatch(inputs, 0, outputs);
  for (double value : values) {
    EXPECT_NEAR(value, 1., 1e-13);
  }
  outputs[3] = outputs[0];
  values.fill(7.);
  EXPECT_THROW(engine.ComputeBatch(inputs, 0, outputs), ArrayError);
  EXPECT_EQ(values, (std::array<double, 4>{7., 7., 7., 7.}));

  alignas(double) std::array<std::size_t, 2> shape{1, 1};
  alignas(double) std::array<std::ptrdiff_t, 2> strides{1, 1};
  const NDArray<double> borrowed(std::span(values).first(1), shape, strides);
  // Deliberately invalid output storage must be rejected before any typed
  // write.
  for (void* metadata :
       {static_cast<void*>(shape.data()), static_cast<void*>(strides.data())}) {
    const NDArray<double, 2> corrupt({static_cast<double*>(metadata), 1},
                                     {1, 1});
    auto aliases = std::array{borrowed, corrupt.AsDynamic(),
                              views[2].AsDynamic(), views[3].AsDynamic()};
    std::sort(aliases.begin(), aliases.end(), [](const auto& a, const auto& b) {
      return std::less<>{}(a.StorageBegin(), b.StorageBegin());
    });
    EXPECT_THROW(engine.ComputeBatch(inputs, 0, aliases), ArrayError);
    EXPECT_EQ(values, (std::array<double, 4>{7., 7., 7., 7.}));
    EXPECT_EQ(shape, (std::array<std::size_t, 2>{1, 1}));
    EXPECT_EQ(strides, (std::array<std::ptrdiff_t, 2>{1, 1}));
  }
}
}  // namespace autoqc
#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_MD)
// gto md
namespace autoqc {
#ifdef MDGINT_RUNTIME_SIMD
extern "C" const mdgint::IntegralKernelTable* MdgintBaseline();
extern "C" const mdgint::IntegralKernelTable* MdgintAvx2();
extern "C" const mdgint::IntegralKernelTable* MdgintAvx512();

TEST(GtoMd, RuntimeKernelsPreserveAnalyticValuesAndFailures) {
  const std::array getters{MdgintBaseline, MdgintAvx2, MdgintAvx512};
  const mdgint::Shell shell{{0, 0, 0}, 0, {.5}, {1}, 1};
  const std::array shells{shell, shell, shell};
  const mdgint::ShellBatchView batch{
      mdgint::ShellRange{shells, {}}, mdgint::ShellRange{shells, {}},
      mdgint::ShellRange{std::span(&shell, 1), {}},
      mdgint::ShellRange{std::span(&shell, 1), {}}};
  const mdgint::ShellBatchView empty{};
  const double overlap = std::pow(std::numbers::pi, 1.5);
  const double eri = std::sqrt(2.) * std::pow(std::numbers::pi, 2.5);
  // Raw spherical/spinor s functions include Y_00 = 1 / sqrt(4*pi).
  constexpr double harmonic_pair = 1 / (4 * std::numbers::pi);
  __builtin_cpu_init();
  const std::size_t last_isa =
      !(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
          ? 0
          : (__builtin_cpu_supports("avx512f") &&
                     __builtin_cpu_supports("avx512cd") &&
                     __builtin_cpu_supports("avx512dq") &&
                     __builtin_cpu_supports("avx512vl")
                 ? 2
                 : 1);
  for (std::size_t isa = 0; isa <= last_isa; ++isa) {
    const auto& kernels = *getters[isa]();
    for (const auto* spatial : {&kernels.cartesian, &kernels.spherical}) {
      const double factor = spatial == &kernels.cartesian ? 1 : harmonic_pair;
      const auto one =
          spatial->one(mdgint::Operator::Overlap, shell, shell, {}, {});
      ASSERT_EQ(one.size(), 1);
      EXPECT_NEAR(one[0], factor * overlap, 2e-13);
      const auto two = spatial->two(mdgint::Operator::Coulomb, shell, shell,
                                    shell, shell, {});
      ASSERT_EQ(two.size(), 1);
      EXPECT_NEAR(two[0], factor * factor * eri, 2e-12);
      const auto values = spatial->batch(mdgint::Operator::Coulomb, batch, {});
      ASSERT_EQ(values.size(), 3);
      for (const auto value : values) {
        EXPECT_NEAR(value, factor * factor * eri, 2e-12);
      }
      EXPECT_TRUE(spatial->batch(mdgint::Operator::Coulomb, empty, {}).empty());
      EXPECT_THROW(
          spatial->one(mdgint::Operator::Coulomb, shell, shell, {}, {}),
          std::invalid_argument);
    }
    const auto one =
        kernels.spinor.one(mdgint::Operator::Overlap, shell, shell, {}, {});
    ASSERT_EQ(one.size(), 4);
    for (std::size_t i = 0; i < one.size(); ++i) {
      EXPECT_NEAR(
          std::abs(one[i] - (i % 3 == 0 ? harmonic_pair * overlap : 0.)), 0.,
          2e-13);
    }
    const auto two = kernels.spinor.two(mdgint::Operator::Coulomb, shell, shell,
                                        shell, shell, {});
    const auto values =
        kernels.spinor.batch(mdgint::Operator::Coulomb, batch, {});
    ASSERT_EQ(two.size(), 16);
    ASSERT_EQ(values.size(), 48);
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto index = i % 16;
      const double expected =
          index / 8 == index / 4 % 2 && index / 2 % 2 == index % 2
              ? harmonic_pair * harmonic_pair * eri
              : 0.;
      EXPECT_NEAR(std::abs(values[i] - expected), 0., 2e-12);
      EXPECT_NEAR(std::abs(two[index] - expected), 0., 2e-12);
    }
    EXPECT_TRUE(
        kernels.spinor.batch(mdgint::Operator::Coulomb, empty, {}).empty());
  }
  EXPECT_THROW(mdgint::Components(-1, mdgint::Representation::Cartesian),
               std::invalid_argument);
  EXPECT_THROW(mdgint::SpinorComponents(7), std::invalid_argument);
}
#endif

TEST(GtoMd, BoysTablesMatchExtendedAcrossAllBins) {
  for (const int maximum : {8, 12, 25, 28}) {
    for (int bin = 0; bin < 117 * 7; ++bin) {
      for (double fraction : {0., .5, std::nextafter(1., 0.)}) {
        const double x = (bin + fraction) / 7.;
        std::array<double, 29> actual{};
        std::array<long double, 29> expected{};
        mdgint::Boys(std::span(actual).first(maximum + 1), x, 1e-14);
        mdgint::Boys(std::span(expected).first(maximum + 1),
                     static_cast<long double>(x), 1e-20L);
        for (int order = 0; order <= maximum; ++order) {
          EXPECT_LE(std::abs(actual[order] / expected[order] - 1), 1e-14L)
              << "maximum=" << maximum << " order=" << order << " x=" << x;
        }
      }
    }
  }
}
#if defined(MDGINT_SIMD_WIDTH) && MDGINT_SIMD_WIDTH > 1
template <int kWidth, int kOrder>
static void CheckMdBoysPacket() {
  const std::array arguments{
      0.,
      117.,
      std::nextafter(117., 0.),
      std::nextafter(117., std::numeric_limits<double>::infinity()),
      1e-12,
      1e4,
      std::numeric_limits<double>::infinity(),
      116.9};
  for (int pattern = 0; pattern < 3; ++pattern) {
    mdgint::QuartetPacket<kWidth> input;
    input.value =
        autoqc::SimdGenerate<typename mdgint::QuartetPacket<kWidth>::Vector>(
            [&](auto lane) {
              return pattern == 0   ? arguments[lane]
                     : pattern == 1 ? 0.1 + lane
                                    : 117. + lane;
            });
    std::array<mdgint::QuartetPacket<kWidth>, kOrder + 1> actual;
    std::feclearexcept(FE_ALL_EXCEPT);
    mdgint::QuartetBoys<kWidth, kOrder>(input, 1e-14, actual);
    EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
    for (int lane = 0; lane < kWidth; ++lane) {
      std::array<long double, kOrder + 1> expected{};
      mdgint::Boys<long double>(expected, input[lane], 1e-18L);
      for (int order = 0; order <= kOrder; ++order) {
        const auto reference = static_cast<double>(expected[order]);
        EXPECT_TRUE(std::isfinite(actual[order][lane]));
        EXPECT_NEAR(actual[order][lane], reference,
                    std::max(1e-300, 3e-13 * std::abs(reference)))
            << "width=" << kWidth << " order=" << order
            << " argument=" << input[lane];
      }
    }
  }
}
TEST(GtoMd, SimdBoysMatchesExtendedScalarAtInterpolationBoundary) {
  CheckMdBoysPacket<4, 0>();
  CheckMdBoysPacket<4, 8>();
  CheckMdBoysPacket<4, 20>();
  CheckMdBoysPacket<4, 28>();
#if MDGINT_SIMD_WIDTH == 8
  CheckMdBoysPacket<8, 0>();
  CheckMdBoysPacket<8, 8>();
  CheckMdBoysPacket<8, 20>();
  CheckMdBoysPacket<8, 28>();
#endif
}
#endif
static constexpr std::array kMdAssignments{CenterBasis{2, 0}};
static constexpr std::array kMdNuclei{
    NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
static constexpr GtoTask kMdTask{
    {GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}}};
static GtoRequest MdRequest(GtoOperator op, AoRepresentation representation) {
  GtoRequest request{GtoBackend::kMd, op, representation};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  return request;
}
TEST(GtoMd, SameCenterBreitConservesAngularMomentum) {
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n11720 1\nHe S\n.07896 1\nEND", "md-breit-s",
      SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole molecule(kMdAssignments, bases, kMdNuclei, 0, LengthUnit::kBohr,
                      SystemAllocator());
  const std::array inputs{molecule.View()};
  for (const auto op : {GtoOperator::kBreitLSLS, GtoOperator::kBreitLSSL}) {
    for (const std::array<std::size_t, 4> shells :
         {std::array<std::size_t, 4>{0, 0, 0, 0},
          {0, 1, 0, 1},
          {1, 0, 0, 1},
          {1, 1, 1, 1}}) {
      const std::array tasks{
          GtoTask{{GtoShell{0, shells[0]}, GtoShell{0, shells[1]},
                   GtoShell{0, shells[2]}, GtoShell{0, shells[3]}}}};
      std::array<std::complex<double>, 16> previous{};
      for (const auto precision :
           {GtoPrecision::kBinary64, GtoPrecision::kExtended}) {
        auto request = MdRequest(op, AoRepresentation::kSpinor);
        request.precision = precision;
        if (precision == GtoPrecision::kExtended) {
          request.boys_tolerance = 1e-18;
        }
        const GtoPlan plan(request, inputs, tasks, SystemAllocator());
        GtoEngine engine(plan, inputs, SystemAllocator());
        std::array<std::complex<double>, 16> values{};
        const NDArray<std::complex<double>, 4> output(values, {2, 2, 2, 2});
        const std::array outputs{output.AsDynamic()};
        engine.ComputeBatch(inputs, 0, outputs);
        double maximum = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
          EXPECT_TRUE(std::isfinite(values[i].real()));
          EXPECT_TRUE(std::isfinite(values[i].imag()));
          maximum = std::max(maximum, std::abs(values[i]));
          // Central s spinors have m=+/-1/2; a scalar operator conserves
          // m_a+m_c=m_b+m_d, independently of the radial exponents.
          if (i / 8 + i / 2 % 2 != i / 4 % 2 + i % 2) {
            EXPECT_LE(std::abs(values[i]), 1e-11);
          }
          if (precision == GtoPrecision::kExtended) {
            EXPECT_LE(std::abs(values[i] - previous[i]),
                      1e-12 * (1 + std::abs(values[i])));
          }
        }
        EXPECT_GT(maximum, shells == (std::array<std::size_t, 4>{0, 0, 0, 0})
                               ? 1e5
                               : 0.);
        previous = values;
      }
    }
  }
}
TEST(GtoMd, ExplicitMemoryAdmissionAndAnalyticOperators) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "md-s", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole molecule(kMdAssignments, bases, kMdNuclei, 0, LengthUnit::kBohr,
                      SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array tasks{kMdTask};
  const GtoRequest strict{GtoBackend::kMd, GtoOperator::kOverlap,
                          AoRepresentation::kSpherical};
  EXPECT_EQ(QueryGto(strict, inputs).support, GtoSupport::kUnsupported);
  BudgetAllocator empty(SystemAllocator(), 0);
  EXPECT_THROW(GtoPlan(strict, inputs, tasks, empty.GetAllocator()),
               ArrayError);
  EXPECT_EQ(empty.Stats().allocations, 0);
  const std::array operators{GtoOperator::kOverlap, GtoOperator::kKinetic,
                             GtoOperator::kNuclear, GtoOperator::kCoulomb};
  const std::array expected{1., .75, -4 / std::sqrt(std::numbers::pi),
                            std::sqrt(2 / std::numbers::pi)};
  for (std::size_t op = 0; op < operators.size(); ++op) {
    auto request = MdRequest(operators[op], AoRepresentation::kSpherical);
    EXPECT_TRUE(QueryGto(request, inputs).external_allocations);
    const GtoPlan plan(request, inputs, tasks, SystemAllocator());
    EXPECT_TRUE(plan.ExternalMemory().unbounded_internal);
    const auto admitted = plan.Memory().Bytes() +
                          plan.ExternalMemory().packing_payload_bytes +
                          plan.ExternalMemory().batch_payload_bytes;
    EXPECT_THROW(
        GtoPlan(request, inputs, tasks, SystemAllocator(), admitted - 1),
        ArrayError);
    EXPECT_NO_THROW(
        GtoPlan(request, inputs, tasks, SystemAllocator(), admitted));
    BudgetAllocator controlled(SystemAllocator(), plan.Memory().Bytes());
    {
      GtoEngine engine(plan, inputs, controlled.GetAllocator());
      EXPECT_EQ(controlled.Stats().allocations, 1);
      EXPECT_EQ(controlled.Stats().live_bytes, plan.Memory().Bytes());
      EXPECT_GE(engine.ExternalBindingBytes(),
                plan.ExternalMemory().packing_payload_bytes);
      std::array<double, 1> value{};
      constexpr std::array<std::ptrdiff_t, 4> strides{1, 1, 1, 1};
      const std::array outputs{NDArray<double>(
          value, plan.Shape(0), std::span(strides).first(plan.Rank()))};
      std::feclearexcept(FE_ALL_EXCEPT);
      engine.ComputeBatch(inputs, 0, outputs);
      EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
      EXPECT_NEAR(value[0], expected[op], 1e-12);
      engine.ComputeBatch(inputs, 0, outputs, GtoWrite::kAccumulate);
      EXPECT_NEAR(value[0], 2 * expected[op], 2e-12);
      EXPECT_EQ(controlled.Stats().allocations, 1);
    }
    EXPECT_EQ(controlled.Stats().live_bytes, 0);
    BudgetAllocator short_budget(SystemAllocator(), plan.Memory().Bytes() - 1);
    EXPECT_THROW(GtoEngine(plan, inputs, short_budget.GetAllocator()),
                 std::bad_alloc);
    EXPECT_EQ(short_budget.Stats().live_bytes, 0);
  }
}
static double AnalyticMdS(const GtoTask& task) {
  const auto a = static_cast<double>(task.axes[0].slot),
             b = static_cast<double>(task.axes[1].slot);
  const auto c = static_cast<double>(task.axes[2].slot),
             d = static_cast<double>(task.axes[3].slot);
  const auto pq = (a + b - c - d) / 2;
  const auto argument = .5 * pq * pq;
  const auto boys = argument == 0
                        ? 1.
                        : .5 * std::sqrt(std::numbers::pi / argument) *
                              std::erf(std::sqrt(argument));
  return std::sqrt(2 / std::numbers::pi) *
         std::exp(-.25 * ((a - b) * (a - b) + (c - d) * (c - d))) * boys;
}
template <class T>
static void CheckMdBatch() {
  constexpr bool spinor = std::is_same_v<T, std::complex<double>>;
  constexpr std::size_t n = spinor ? 2 : 1;
  constexpr std::size_t elements = n * n * n * n;
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "md-batch", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole first(kMdAssignments, bases, kMdNuclei, 0, LengthUnit::kBohr,
                   SystemAllocator());
  auto centers = kMdNuclei;
  centers[0].position[0] = 1;
  const auto second =
      first.WithGeometry(centers, LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{first.View(), second.View()};
  for (const bool fixed_bra : {false, true}) {
    std::array<GtoTask, 4> tasks{kMdTask, kMdTask, kMdTask, kMdTask};
    for (std::size_t t = 0; t < 4; ++t) {
      tasks[t].axes[fixed_bra ? 2 : 0].slot = t / 2;
      tasks[t].axes[fixed_bra ? 3 : 1].slot = t % 2;
    }
    const GtoPlan plan(
        MdRequest(GtoOperator::kCoulomb, spinor ? AoRepresentation::kSpinor
                                                : AoRepresentation::kSpherical),
        inputs, tasks, SystemAllocator());
    GtoEngine engine(plan, inputs, SystemAllocator());
    std::array<T, 4UZ * elements> values{};
    const NDArray<T, 4> a(std::span(values).subspan(0, elements), {n, n, n, n});
    const NDArray<T, 4> b(std::span(values).subspan(elements, elements),
                          {n, n, n, n});
    const NDArray<T, 4> c(std::span(values).subspan(2 * elements, elements),
                          {n, n, n, n});
    const NDArray<T, 4> d(std::span(values).subspan(3 * elements, elements),
                          {n, n, n, n});
    const std::array outputs{a.AsDynamic(), b.AsDynamic(), c.AsDynamic(),
                             d.AsDynamic()};
    const auto check = [&](std::size_t first_task, std::size_t last_task) {
      for (std::size_t t = 0; t < 4; ++t) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t k = 0; k < n; ++k) {
              for (std::size_t l = 0; l < n; ++l) {
                const double expected =
                    t >= first_task && t < last_task && i == j && k == l
                        ? AnalyticMdS(tasks[t])
                        : 0.;
                EXPECT_NEAR(
                    std::abs(
                        values[t * elements + ((i * n + j) * n + k) * n + l] -
                        expected),
                    0, 1e-12);
              }
            }
          }
        }
      }
    };
    std::feclearexcept(FE_ALL_EXCEPT);
    engine.ComputeBatch(inputs, 0, outputs);
    EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
    check(0, 4);
    values.fill(T{});
    std::feclearexcept(FE_ALL_EXCEPT);
    engine.ComputeBatch(inputs, 1, std::span(outputs).subspan(1, 2));
    EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
    check(1, 3);
  }
}
TEST(GtoMd, NativeBatchBothSharedPairsAndPartialSubranges) {
  CheckMdBatch<double>();
  CheckMdBatch<std::complex<double>>();
}
TEST(GtoMd, BorrowedBatchSupportsReorderedRepeatedShellsAndRejectsIndices) {
  std::array<mdgint::Shell, 5> shells;
  for (std::size_t i = 0; i < shells.size(); ++i) {
    auto& shell = shells[i];
    shell.center = {.2 * static_cast<double>(i), -.1, .3};
    shell.angular = 1;
    shell.exponents = {.4 + .1 * static_cast<double>(i), 1.3};
    // Mixed primitive lengths force the contraction permutation, including
    // an all-zero contraction and negative coefficients.
    shell.coefficients = i % 3 == 0   ? std::vector{1., -.2, .1, .8}
                         : i % 3 == 1 ? std::vector{1., 0., 0., .8}
                                      : std::vector{0., -.2, 0., 0.};
    shell.contractions = 2;
  }
  const std::array<std::size_t, 9> bra{4, 0, 3, 1, 4, 2, 0, 2, 1};
  const std::array<std::size_t, 2> ket{3, 0};
  const std::array<std::size_t, 1> repeated{2};
  const mdgint::ShellBatchView batch{
      mdgint::ShellRange{shells, bra}, mdgint::ShellRange{shells, bra},
      mdgint::ShellRange{shells, ket}, mdgint::ShellRange{shells, ket}};
  for (const auto representation :
       {mdgint::Representation::Cartesian, mdgint::Representation::Spherical}) {
    for (const auto arithmetic :
         {mdgint::Arithmetic::FP64, mdgint::Arithmetic::Extended}) {
      const mdgint::Accuracy accuracy{arithmetic, 1e-14};
      const auto actual = representation == mdgint::Representation::Cartesian
                              ? mdgint::ComputeCartBatch(
                                    mdgint::Operator::Coulomb, batch, accuracy)
                              : mdgint::ComputeSphBatch(
                                    mdgint::Operator::Coulomb, batch, accuracy);
      constexpr std::size_t kBlock = std::size_t{6} * 6 * 6 * 6;
      ASSERT_EQ(actual.size(), bra.size() * ket.size() * kBlock);
      for (std::size_t q = 0; q < ket.size(); ++q) {
        for (std::size_t p = 0; p < bra.size(); ++p) {
          const mdgint::Accuracy reference_accuracy{
              mdgint::Arithmetic::Extended, 1e-18};
          const auto reference =
              representation == mdgint::Representation::Cartesian
                  ? mdgint::ComputeCart(mdgint::Operator::Coulomb,
                                        shells[bra[p]], shells[bra[p]],
                                        shells[ket[q]], shells[ket[q]],
                                        reference_accuracy)
                  : mdgint::ComputeSph(mdgint::Operator::Coulomb,
                                       shells[bra[p]], shells[bra[p]],
                                       shells[ket[q]], shells[ket[q]],
                                       reference_accuracy);
          for (std::size_t i = 0; i < kBlock; ++i) {
            EXPECT_NEAR(actual[(q * bra.size() + p) * kBlock + i], reference[i],
                        2e-12 * (1 + std::abs(reference[i])));
          }
        }
      }
    }
  }
  const mdgint::ShellBatchView single{mdgint::ShellRange{shells, repeated},
                                      mdgint::ShellRange{shells, repeated},
                                      mdgint::ShellRange{shells, repeated},
                                      mdgint::ShellRange{shells, repeated}};
  const auto spinor =
      mdgint::ComputeSpinorBatch(mdgint::Operator::Coulomb, single);
  const auto reference = mdgint::ComputeSpinor(
      mdgint::Operator::Coulomb, shells[2], shells[2], shells[2], shells[2]);
  ASSERT_EQ(spinor.size(), reference.size());
  for (std::size_t i = 0; i < spinor.size(); ++i) {
    EXPECT_NEAR(std::abs(spinor[i] - reference[i]), 0., 1e-12);
  }
  EXPECT_TRUE(mdgint::ComputeCart(mdgint::Operator::Coulomb, {}).empty());
  EXPECT_TRUE(mdgint::ComputeSph(mdgint::Operator::Coulomb, {}).empty());
  EXPECT_TRUE(mdgint::ComputeSpinor(mdgint::Operator::Coulomb, {}).empty());
  auto invalid = batch;
  const std::array<std::size_t, 9> bad_indices{0, 1, 2, 3, 4, 5, 0, 0, 0};
  invalid[0].indices = bad_indices;
  EXPECT_THROW(mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, invalid),
               std::out_of_range);
  invalid = batch;
  invalid[1].indices = repeated;
  EXPECT_THROW(mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, invalid),
               std::invalid_argument);
  for (const auto& shell : shells) {
    EXPECT_EQ(shell.exponents.size(), 2U);
    EXPECT_EQ(shell.coefficients.size(), 4U);
    EXPECT_EQ(shell.contractions, 2);
  }
}
TEST(GtoMd, SparseContractionsPreserveSimdTailOrder) {
  std::array<mdgint::Shell, 3> shells;
  for (std::size_t i = 0; i < shells.size(); ++i) {
    shells[i] = {{.2 * static_cast<double>(i), -.1, .3},
                 0,
                 {.4, .8, 1.3},
                 {1., -.2, .3, 0., .7, -.1, 0., 0., i == 1 ? 0. : 1.1},
                 3};
  }
  const std::array<std::size_t, 3> bra_a{0, 1, 2}, bra_b{2, 0, 1};
  const std::array<std::size_t, 2> ket_a{0, 1}, ket_b{1, 0};
  const mdgint::ShellBatchView batch{
      mdgint::ShellRange{shells, bra_a}, mdgint::ShellRange{shells, bra_b},
      mdgint::ShellRange{shells, ket_a}, mdgint::ShellRange{shells, ket_b}};
  constexpr std::size_t kBlock = std::size_t{3} * 3 * 3 * 3;
  for (const bool spherical : {false, true}) {
    std::array<double, 6UZ * kBlock> reference{};
    for (std::size_t q = 0; q < ket_a.size(); ++q) {
      for (std::size_t p = 0; p < bra_a.size(); ++p) {
        const mdgint::Accuracy precise{mdgint::Arithmetic::Extended, 1e-18};
        const auto values =
            spherical ? mdgint::ComputeSph(mdgint::Operator::Coulomb,
                                           shells[bra_a[p]], shells[bra_b[p]],
                                           shells[ket_a[q]], shells[ket_b[q]],
                                           precise)
                      : mdgint::ComputeCart(mdgint::Operator::Coulomb,
                                            shells[bra_a[p]], shells[bra_b[p]],
                                            shells[ket_a[q]], shells[ket_b[q]],
                                            precise);
        ASSERT_EQ(values.size(), kBlock);
        std::copy(values.begin(), values.end(),
                  reference.begin() + (q * bra_a.size() + p) * kBlock);
      }
    }
    const auto check = [&](const auto& values) {
      ASSERT_EQ(values.size(), reference.size());
      for (std::size_t i = 0; i < reference.size(); ++i) {
        EXPECT_NEAR(values[i], reference[i],
                    2e-12 * (1 + std::abs(reference[i])));
      }
    };
#ifdef MDGINT_RUNTIME_SIMD
    const std::array getters{MdgintBaseline, MdgintAvx2, MdgintAvx512};
    for (std::size_t isa = 0; isa <= static_cast<std::size_t>(SimdRuntimeIsa());
         ++isa) {
      const auto& kernels = *getters[isa]();
      const auto& spatial = spherical ? kernels.spherical : kernels.cartesian;
      check(spatial.batch(mdgint::Operator::Coulomb, batch, {}));
    }
#else
    check(spherical
              ? mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, batch)
              : mdgint::ComputeCartBatch(mdgint::Operator::Coulomb, batch));
#endif
  }
}

TEST(GtoMd, HigherOrderContractionsReusePrimitives) {
  const std::array<std::array<int, 4>, 5> angular{
      {{0, 0, 2, 1}, {1, 0, 1, 1}, {1, 1, 1, 1}, {1, 0, 2, 2}, {2, 1, 2, 1}}};
  const std::array<std::array<int, 4>, 2> columns{{{2, 1, 2, 1}, {2, 2, 2, 2}}};
  for (const auto shape : angular) {
    for (const auto ctr : columns) {
      for (const bool coincident : {false, true}) {
        std::array<std::array<mdgint::Shell, 3>, 4> shells;
        for (std::size_t a = 0; a < 4; ++a) {
          for (std::size_t i = 0; i < 3; ++i) {
            auto& shell = shells[a][i];
            shell.angular = shape[a];
            shell.contractions = ctr[a];
            shell.center = coincident
                               ? std::array{0., 0., 0.}
                               : std::array{.11 * static_cast<double>(i),
                                            -.13 * static_cast<double>(a),
                                            .07 * static_cast<double>(i)};
            for (int q = 0; q < 3; ++q) {
              shell.exponents.push_back(.45 + .31 * q +
                                        .03 * static_cast<double>(i));
            }
            for (int c = 0; c < ctr[a]; ++c) {
              for (int q = 0; q < 3; ++q) {
                shell.coefficients.push_back((q % 2 == 0 ? .8 : -.23) *
                                             (c == 0 ? 1. : .3 + .03 * q));
              }
            }
          }
        }
        const std::array<std::size_t, 2> bra{2, 0};
        const std::array<std::size_t, 3> ket{2, 0, 2};
        mdgint::ShellBatchView batch{mdgint::ShellRange{shells[0], bra},
                                     mdgint::ShellRange{shells[1], bra},
                                     mdgint::ShellRange{shells[2], ket},
                                     mdgint::ShellRange{shells[3], ket}};
        if (coincident) {
          if (shape[0] == shape[1] && ctr[0] == ctr[1]) {
            batch[1] = batch[0];
          }
          if (shape[2] == shape[3] && ctr[2] == ctr[3]) {
            batch[3] = batch[2];
          }
        }
        EXPECT_TRUE(mdgint::GeneralCoulombBatch(batch));
        EXPECT_FALSE(mdgint::GeneralCoulombBatch(batch, false));
        const auto check = [&] {
          const auto reference =
              mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, batch,
                                      {mdgint::Arithmetic::Extended, 1e-18});
          const auto compare = [&](const auto& values) {
            ASSERT_EQ(values.size(), reference.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
              EXPECT_TRUE(std::isfinite(values[i]));
              EXPECT_LE(std::abs(values[i] - reference[i]),
                        2e-12 * (1 + std::abs(reference[i])));
            }
          };
#ifdef MDGINT_RUNTIME_SIMD
          const std::array getters{MdgintBaseline, MdgintAvx2, MdgintAvx512};
          for (std::size_t isa = 0;
               isa <= static_cast<std::size_t>(SimdRuntimeIsa()); ++isa) {
            compare(getters[isa]()->spherical.batch(mdgint::Operator::Coulomb,
                                                    batch, {}));
          }
#else
          compare(mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, batch));
#endif
        };
        check();
        auto& coefficient = shells[0][0].coefficients[0];
        const auto saved = coefficient;
        for (const double extreme : {0x1p-250, 0x1p250}) {
          coefficient = extreme;
          EXPECT_FALSE(mdgint::GeneralCoulombBatch(batch));
          const auto values =
              mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, batch);
          EXPECT_TRUE(
              std::all_of(values.begin(), values.end(),
                          [](double value) { return std::isfinite(value); }));
        }
        coefficient = saved;
      }
    }
  }
}
TEST(GtoMd, LowOrderRadialSeedsMatchExtendedAtScaleAndBoundary) {
  const std::array<std::array<int, 4>, 7> shapes{{{1, 0, 1, 0},
                                                  {1, 0, 1, 1},
                                                  {1, 1, 1, 1},
                                                  {2, 1, 1, 1},
                                                  {2, 1, 2, 1},
                                                  {2, 2, 1, 2},
                                                  {2, 2, 2, 2}}};
  for (const auto& shape : shapes) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    for (double scale : {1e-6, 1., 1e6}) {
      SCOPED_TRACE(scale);
      for (int geometry : {0, 1, 2}) {
        SCOPED_TRACE(geometry);
        for (int primitives : {1, 3}) {
          SCOPED_TRACE(primitives);
          std::array<std::array<mdgint::Shell, 3>, 4> shells;
          const double length = 1 / std::sqrt(scale);
          const double separation = geometry == 2 ? std::sqrt(234.) : .13;
          for (std::size_t axis = 0; axis < 4; ++axis) {
            for (std::size_t i = 0; i < 3; ++i) {
              auto& shell = shells[axis][i];
              shell.angular = shape[axis];
              const double index = static_cast<double>(i);
              shell.center =
                  geometry == 0
                      ? mdgint::Vec3{0, 0, 0}
                      : mdgint::Vec3{(axis < 2 ? .013 * index
                                               : separation + .017 * index) *
                                         length,
                                     axis < 2 ? 0 : .013 * index * length,
                                     axis < 2 ? 0 : -.01 * index * length};
              for (int primitive = 0; primitive < primitives; ++primitive) {
                shell.exponents.push_back(scale *
                                          (.5 + .2 * primitive + .03 * index));
                shell.coefficients.push_back(
                    (primitive % 2 == 0 ? .8 : -.23) *
                    std::pow(shell.exponents.back(), .75 + .5 * shell.angular));
              }
              if (shape == shapes[0] && (axis == 0 || axis == 2)) {
                shell.contractions = 3;
                for (int column = 1; column < 3; ++column) {
                  for (int primitive = 0; primitive < primitives; ++primitive) {
                    shell.coefficients.push_back(shell.coefficients[primitive] /
                                                 (column + 1));
                  }
                }
              }
            }
          }
          const mdgint::ShellBatch batch{shells[0], shells[1],
                                         std::span(shells[2]).first(2),
                                         std::span(shells[3]).first(2)};
          const auto expected =
              mdgint::ComputeSph(mdgint::Operator::Coulomb, batch,
                                 {mdgint::Arithmetic::Extended, 1e-18});
          const auto check = [&](const auto& actual) {
            ASSERT_EQ(actual.size(), expected.size());
            for (std::size_t i = 0; i < actual.size(); ++i) {
              ASSERT_TRUE(std::isfinite(actual[i]));
              ASSERT_LE(std::abs(actual[i] - expected[i]),
                        2e-12 * (1 + std::abs(expected[i])))
                  << "element=" << i;
            }
          };
          std::feclearexcept(FE_ALL_EXCEPT);
#ifdef MDGINT_RUNTIME_SIMD
          const mdgint::ShellBatchView borrowed{
              mdgint::ShellRange{batch[0], {}},
              mdgint::ShellRange{batch[1], {}},
              mdgint::ShellRange{batch[2], {}},
              mdgint::ShellRange{batch[3], {}}};
          const std::array getters{MdgintBaseline, MdgintAvx2, MdgintAvx512};
          for (std::size_t isa = 0;
               isa <= static_cast<std::size_t>(SimdRuntimeIsa()); ++isa) {
            check(getters[isa]()->spherical.batch(mdgint::Operator::Coulomb,
                                                  borrowed, {}));
          }
#else
          check(mdgint::ComputeSph(mdgint::Operator::Coulomb, batch));
#endif
          EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
        }
      }
    }
  }
}

TEST(GtoMd, LowOrderBatchesMatchExtendedAcrossKernels) {
  const std::array<std::array<int, 4>, 36> angular{
      {{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 0, 2, 0}, {0, 0, 1, 0}, {0, 0, 1, 1},
       {1, 0, 1, 0}, {1, 0, 1, 1}, {1, 0, 2, 0}, {1, 0, 3, 0}, {2, 0, 1, 0},
       {2, 0, 2, 1}, {1, 1, 3, 0}, {0, 1, 0, 0}, {0, 2, 0, 1}, {1, 1, 0, 0},
       {1, 0, 0, 0}, {0, 0, 0, 1}, {1, 0, 0, 1}, {0, 1, 1, 0}, {0, 1, 0, 1},
       {2, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 2, 0}, {0, 0, 0, 2}, {2, 1, 1, 1},
       {1, 1, 1, 2}, {3, 0, 2, 0}, {3, 0, 3, 0}, {6, 0, 0, 0}, {0, 0, 0, 3},
       {0, 0, 3, 0}, {1, 0, 0, 3}, {1, 0, 1, 2}, {1, 0, 2, 1}, {2, 0, 0, 3},
       {2, 0, 1, 2}}};
  for (const auto& shape : angular) {
    const int order = shape[0] + shape[1] + shape[2] + shape[3];
    const bool split = shape[0] + shape[1] == 1 && shape[2] + shape[3] == 1;
    const bool single_d =
        order == 2 && std::ranges::find(shape, 2) != shape.end();
    // Odd primitive counts cover SIMD tails and multiple 32-row ket panels.
    for (const int primitives : {1, order <= 2 ? 7 : 3}) {
      for (const auto contractions : {std::array{1, 1}, std::array{2, 2},
                                      std::array{2, 1}, std::array{1, 2}}) {
        if (order > 2 && contractions[0] != contractions[1]) {
          continue;
        }
        std::array<std::array<mdgint::Shell, 3>, 4> shells;
        for (std::size_t a = 0; a < shells.size(); ++a) {
          for (std::size_t i = 0; i < shells[a].size(); ++i) {
            auto& shell = shells[a][i];
            shell.angular = shape[a];
            shell.center = {.11 * static_cast<double>(i),
                            -.13 * static_cast<double>(a), .07};
            for (int p = 0;
                 p < std::max(1, primitives - static_cast<int>(i % 2)); ++p) {
              shell.exponents.push_back(.45 + .31 * p +
                                        .03 * static_cast<double>(i));
              shell.coefficients.push_back(p % 2 == 0 ? .8 : -.23);
            }
            if ((a == 0 || a == 2) && contractions[a / 2] == 2) {
              shell.contractions = 2;
              const auto count = shell.exponents.size();
              for (std::size_t p = 0; p < count; ++p) {
                shell.coefficients.push_back(
                    p == 0 ? 0 : .3 * shell.coefficients[p]);
              }
            }
          }
        }
        for (const std::size_t bra : {1U, 2U}) {
          for (const std::size_t ket : {1U, 3U}) {
            const mdgint::ShellBatchView batch{
                mdgint::ShellRange{std::span(shells[0]).first(bra), {}},
                mdgint::ShellRange{std::span(shells[1]).first(bra), {}},
                mdgint::ShellRange{std::span(shells[2]).first(ket), {}},
                mdgint::ShellRange{std::span(shells[3]).first(ket), {}}};
            const auto expected =
                mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, batch,
                                        {mdgint::Arithmetic::Extended, 1e-18});
            const auto check = [](const auto& values, const auto& reference) {
              ASSERT_EQ(values.size(), reference.size());
              for (std::size_t i = 0; i < values.size(); ++i) {
                EXPECT_LE(std::abs(values[i] - reference[i]),
                          2e-12 * (1 + std::abs(reference[i])));
              }
            };
#ifdef MDGINT_RUNTIME_SIMD
            const std::array getters{MdgintBaseline, MdgintAvx2, MdgintAvx512};
            for (std::size_t isa = 0;
                 isa <= static_cast<std::size_t>(SimdRuntimeIsa()); ++isa) {
              check(getters[isa]()->spherical.batch(mdgint::Operator::Coulomb,
                                                    batch, {}),
                    expected);
            }
#else
            check(mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, batch),
                  expected);
#endif
            if ((order == 1 || split || single_d) && contractions[0] == 2 &&
                contractions[1] == 2 && bra == 2 && ket == 3) {
              const auto spinor = mdgint::ComputeSpinorBatch(
                  mdgint::Operator::Coulomb, batch,
                  {mdgint::Arithmetic::Extended, 1e-18});
#ifdef MDGINT_RUNTIME_SIMD
              for (std::size_t isa = 0;
                   isa <= static_cast<std::size_t>(SimdRuntimeIsa()); ++isa) {
                check(getters[isa]()->spinor.batch(mdgint::Operator::Coulomb,
                                                   batch, {}),
                      spinor);
              }
#else
              check(
                  mdgint::ComputeSpinorBatch(mdgint::Operator::Coulomb, batch),
                  spinor);
#endif
            }
          }
        }
      }
    }
  }
}

TEST(GtoMd, SameShellPrimitivePairsPreserveDistinctContractionWeights) {
  const std::array<std::array<int, 4>, 5> angular{
      {{0, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 1, 0}, {1, 1, 0, 0}, {0, 0, 1, 1}}};
  for (const int contractions : {1, 2}) {
    for (const auto& shape : angular) {
      for (unsigned mask = 0; mask < 4; ++mask) {
        if (((mask & 1) && shape[0] != shape[1]) ||
            ((mask & 2) && shape[2] != shape[3])) {
          continue;
        }
        // Nine primitives retain 45 representatives, crossing the 32-row panel.
        for (const int primitives : {1, 9}) {
          SCOPED_TRACE(::testing::Message()
                       << shape[0] << shape[1] << shape[2] << shape[3] << ":"
                       << mask << ":" << primitives);
          std::array<mdgint::Shell, 4> shells;
          for (std::size_t axis = 0; axis < shells.size(); ++axis) {
            auto& shell = shells[axis];
            shell.angular = shape[axis];
            shell.contractions = contractions;
            shell.center = {.13 * static_cast<double>(axis), -.2, .07};
            for (int p = 0; p < primitives; ++p) {
              shell.exponents.push_back(.45 + .31 * p);
            }
            for (int c = 0; c < contractions; ++c) {
              for (int p = 0; p < primitives; ++p) {
                shell.coefficients.push_back(c == 0 ? (p % 2 ? -.23 : .8)
                                                    : (p == 0 ? 0. : .1 * p));
              }
            }
          }
          mdgint::ShellBatchView shared, separate;
          for (std::size_t axis = 0; axis < shells.size(); ++axis) {
            const auto source =
                (mask & (1U << (axis / 2))) ? axis - axis % 2 : axis;
            if (source != axis) {
              shells[axis] = shells[source];
            }
            shared[axis] = {std::span(shells).subspan(source, 1), {}};
            separate[axis] = {std::span(shells).subspan(axis, 1), {}};
          }
          const auto expected =
              mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, shared,
                                      {mdgint::Arithmetic::Extended, 1e-18});
          const auto check = [&](const auto& values) {
            ASSERT_EQ(values.size(), expected.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
              EXPECT_LE(std::abs(values[i] - expected[i]),
                        2e-12 * (1 + std::abs(expected[i])));
            }
          };
          for (const auto& batch : {shared, separate}) {
#ifdef MDGINT_RUNTIME_SIMD
            const std::array getters{MdgintBaseline, MdgintAvx2, MdgintAvx512};
            for (std::size_t isa = 0;
                 isa <= static_cast<std::size_t>(SimdRuntimeIsa()); ++isa) {
              check(getters[isa]()->spherical.batch(mdgint::Operator::Coulomb,
                                                    batch, {}));
            }
#endif
            check(mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, batch));
          }
        }
      }
    }
  }
}

TEST(GtoMd, SingleColumnPrimitiveSymmetryAndFiniteFallback) {
  const std::array<std::array<int, 2>, 6> angular{
      {{0, 0}, {1, 1}, {0, 1}, {0, 2}, {0, 3}, {0, 6}}};
  for (const auto& shape : angular) {
    std::array<mdgint::Shell, 2> bra;
    std::array<mdgint::Shell, 6> ket;
    for (auto& shell : bra) {
      shell = {{.1, -.2, .3}, shape[0], {.3, .8, 1.7}, {.7, -.2, .4}};
    }
    for (std::size_t i = 0; i < 3; ++i) {
      ket[i] = {{.2 * static_cast<double>(i), .3, -.1},
                shape[1],
                {.4, .9, 1.6},
                {.8, -.3, .2}};
      ket[i + 3] = ket[i];
    }
    const std::array<std::size_t, 3> first{0, 1, 2}, mixed{0, 4, 2},
        clones{3, 4, 5};
    const mdgint::ShellBatchView shared{
        mdgint::ShellRange{std::span(bra).first(1), {}},
        mdgint::ShellRange{std::span(bra).first(1), {}},
        mdgint::ShellRange{ket, first}, mdgint::ShellRange{ket, mixed}};
    auto separate = shared;
    separate[1] = {std::span(bra).last(1), {}};
    separate[3] = {ket, clones};
    for (bool spherical : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << shape[0] << ":" << shape[1] << ":" << spherical);
      const auto reference =
          spherical
              ? mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, separate,
                                        {mdgint::Arithmetic::Extended, 1e-18})
              : mdgint::ComputeCartBatch(mdgint::Operator::Coulomb, separate,
                                         {mdgint::Arithmetic::Extended, 1e-18});
      const auto check = [&](const auto& values) {
        ASSERT_EQ(values.size(), reference.size());
        long double error2 = 0, norm2 = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
          EXPECT_TRUE(std::isfinite(values[i]));
          const auto error = std::abs(values[i] - reference[i]);
          EXPECT_LE(error, 2e-12 * (1 + std::abs(reference[i])));
          error2 += static_cast<long double>(error) * error;
          norm2 += static_cast<long double>(reference[i]) * reference[i];
        }
        EXPECT_LE(std::sqrt(error2 / std::max(1.L, norm2)), 2e-12L);
      };
      for (const auto& batch : {shared, separate}) {
#ifdef MDGINT_RUNTIME_SIMD
        const std::array getters{MdgintBaseline, MdgintAvx2, MdgintAvx512};
        for (std::size_t isa = 0;
             isa <= static_cast<std::size_t>(SimdRuntimeIsa()); ++isa) {
          const auto& kernels = *getters[isa]();
          const auto& spatial =
              spherical ? kernels.spherical : kernels.cartesian;
          check(spatial.batch(mdgint::Operator::Coulomb, batch, {}));
        }
#else
        check(spherical
                  ? mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, batch)
                  : mdgint::ComputeCartBatch(mdgint::Operator::Coulomb, batch));
#endif
      }
    }
  }
  for (bool large_ket : {false, true}) {
    const mdgint::Shell a{
        {0, 0, 0}, 0, {10000.}, {large_ket ? 1e-100 : 3.5e154}};
    // Distinct shell identity is required to compare folded/unfolded paths.
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    const auto b = a;
    const double coefficient =
        large_ket ? 4e154 : std::sqrt(4 * std::numbers::pi);
    const mdgint::Shell c{
        {0, 0, 0}, 0, {10000., 11000.}, {coefficient, coefficient}};
    const mdgint::ShellBatchView batch{
        mdgint::ShellRange{std::span(&a, 1), {}},
        mdgint::ShellRange{std::span(&b, 1), {}},
        mdgint::ShellRange{std::span(&c, 1), {}},
        mdgint::ShellRange{std::span(&c, 1), {}}};
    // Cross-scale the closed-form s integral before multiplying large
    // coefficients, including when long double has binary64 range.
    const double p = a.exponents[0] + b.exponents[0];
    double expected = 0.;
    for (std::size_t i = 0; i < c.exponents.size(); ++i) {
      for (std::size_t j = 0; j < c.exponents.size(); ++j) {
        const double q = c.exponents[i] + c.exponents[j];
        expected += std::sqrt(std::numbers::pi) / (8 * std::sqrt(p + q)) *
                    (a.coefficients[0] / p * c.coefficients[i]) *
                    (b.coefficients[0] / q * c.coefficients[j]);
      }
    }
    ASSERT_TRUE(std::isfinite(expected));
    const auto check = [&](const auto& values) {
      ASSERT_EQ(values.size(), 1);
      EXPECT_TRUE(std::isfinite(values[0]));
      EXPECT_NEAR(values[0], expected, 2e-12 * std::abs(expected));
    };
#ifdef MDGINT_RUNTIME_SIMD
    const std::array getters{MdgintBaseline, MdgintAvx2, MdgintAvx512};
    for (std::size_t isa = 0; isa <= static_cast<std::size_t>(SimdRuntimeIsa());
         ++isa) {
      check(getters[isa]()->spherical.batch(mdgint::Operator::Coulomb, batch,
                                            {}));
    }
#else
    check(mdgint::ComputeSphBatch(mdgint::Operator::Coulomb, batch));
#endif
  }
}

TEST(GtoMd, SchwarzScreeningPreservesOwnershipZerosAndSnapshotIdentity) {
  BudgetAllocator budget(SystemAllocator());
  {
    const auto allocator = budget.GetAllocator();
    auto parsed = BasisData::ParseNwchem(
        "BASIS SPHERICAL\nHe S\n.5 1 .2\n1.3 -.2 1\nHe P\n.8 1\nEND", "schwarz",
        allocator);
    ASSERT_TRUE(parsed);
    const std::array bases{parsed.Value().View()};
    const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0},
                                 CenterBasis{2, 0}};
    const std::array centers{
        NuclearCenter{{0., 0., 0.}, 2, NuclearModel::kPoint, 0},
        NuclearCenter{{.8, -.2, .3}, 2, NuclearModel::kPoint, 0},
        NuclearCenter{{12., .4, -.1}, 2, NuclearModel::kPoint, 0}};
    const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                        allocator);
    auto changed_centers = centers;
    changed_centers[1].position[0] += .1;
    const Mole changed(assignments, bases, changed_centers, 0,
                       LengthUnit::kBohr, allocator);
    auto request =
        MdRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical);
    const GtoPlan reference_plan(request, molecule.View(), GtoSymmetry::kS1,
                                 allocator);
    EXPECT_TRUE(reference_plan.SchwarzBounds().empty());
    Runtime runtime;
    ExecutionPolicy policy;
#ifdef _OPENMP
    policy.mode = ExecutionMode::kOuterParallel;
    policy.max_threads = 2;
#endif
    ExecutionContext context(runtime, policy);
    const auto n = reference_plan.Shape()[0];
    auto reference =
        Buffer<double>::Create(allocator, ArrayProduct(reference_plan.Shape()));
    ASSERT_TRUE(reference);
    const NDArray<double, 4> dense(reference.Value().Span(), {n, n, n, n});
    reference_plan.Into(molecule.View(), dense.AsDynamic(), allocator, context);
    const auto ao = molecule.View().layout.ao_loc[1];
    for (const auto cutoff :
         {std::numeric_limits<double>::denorm_min(), 1e-8, 100.}) {
      request.schwarz_cutoff = cutoff;
      for (const auto symmetry :
           {GtoSymmetry::kS1, GtoSymmetry::kS4, GtoSymmetry::kS8}) {
        BudgetAllocator planner(allocator);
        const GtoPlan plan(request, molecule.View(), symmetry,
                           planner.GetAllocator());
        EXPECT_EQ(planner.Stats().live_bytes, plan.MetadataBytes());
        EXPECT_NE(plan.Key(), reference_plan.Key());
        const auto bounds = plan.SchwarzBounds();
        ASSERT_EQ(bounds.size(), Pair(ao.size() - 2, ao.size() - 2) + 1);
        auto data =
            Buffer<double>::Create(allocator, ArrayProduct(plan.Shape()));
        ASSERT_TRUE(data);
        std::array<std::ptrdiff_t, 4> strides{};
        auto used_strides = std::span(strides).first(plan.Shape().size());
        ContiguousStrides(plan.Shape(), used_strides, ArrayOrder::kRowMajor);
        const NDArray<double> output(data.Value().Span(), plan.Shape(),
                                     used_strides);
        for (const double dirty :
             {17., std::numeric_limits<double>::quiet_NaN()}) {
          std::fill(data.Value().Span().begin(), data.Value().Span().end(),
                    dirty);
          plan.Into(molecule.View(), output, allocator, context);
          std::size_t skipped = 0, retained = 0;
          for (std::size_t a = 0; a + 1 < ao.size(); ++a) {
            for (std::size_t b = 0; b + 1 < ao.size(); ++b) {
              for (std::size_t c = 0; c + 1 < ao.size(); ++c) {
                for (std::size_t d = 0; d + 1 < ao.size(); ++d) {
                  const long double bound =
                      static_cast<long double>(bounds[Pair(a, b)]) *
                      bounds[Pair(c, d)];
                  const bool discard = bound < cutoff * (1 - 1e-12L);
                  skipped += discard;
                  retained += !discard;
                  for (auto i = ao[a]; i < ao[a + 1]; ++i) {
                    for (auto j = ao[b]; j < ao[b + 1]; ++j) {
                      for (auto k = ao[c]; k < ao[c + 1]; ++k) {
                        for (auto l = ao[d]; l < ao[d + 1]; ++l) {
                          const auto p = Pair(i, j), q = Pair(k, l);
                          const auto index = symmetry == GtoSymmetry::kS1
                                                 ? ((i * n + j) * n + k) * n + l
                                             : symmetry == GtoSymmetry::kS4
                                                 ? p * plan.Shape()[1] + q
                                                 : Pair(p, q);
                          const double actual = data.Value().Span()[index];
                          const double expected = dense.At({i, j, k, l});
                          EXPECT_LE(std::abs(expected),
                                    bound * (1 + 1e-12L) + 1e-30L);
                          EXPECT_NEAR(actual, discard ? 0. : expected, 2e-12);
                          EXPECT_LE(std::abs(actual - expected),
                                    cutoff + 2e-12);
                        }
                      }
                    }
                  }
                }
              }
            }
          }
          if (cutoff < 1e-300) {
            EXPECT_EQ(skipped, 0U);
          } else {
            EXPECT_GT(skipped, 0U);
          }
          if (cutoff == 100.) {
            EXPECT_EQ(retained, 0U);
          } else {
            EXPECT_GT(retained, 0U);
          }
        }
        std::fill(data.Value().Span().begin(), data.Value().Span().end(), 23.);
        EXPECT_THROW(plan.Into(changed.View(), output, allocator, context),
                     ArrayError);
        EXPECT_TRUE(std::ranges::all_of(data.Value().Span(),
                                        [](double x) { return x == 23.; }));
        BudgetAllocator denied(allocator, 0);
        EXPECT_THROW(
            plan.Into(molecule.View(), output, denied.GetAllocator(), context),
            std::bad_alloc);
        EXPECT_TRUE(std::ranges::all_of(data.Value().Span(),
                                        [](double x) { return x == 23.; }));
      }
    }
    // Materialization owns its bounds; screened assign and accumulate differ.
    const auto materialized = [&] {
      const GtoPlan source(request, molecule.View(), GtoSymmetry::kS8,
                           allocator);
      return source.MaterializeShellPlan(allocator);
    }();
    const std::array inputs{molecule.View()};
    GtoEngine engine(materialized, inputs, allocator);
    std::array<double, 16> values{};
    const NDArray<double, 4> view(values, {2, 2, 2, 2});
    const std::array outputs{view.AsDynamic()};
    values.fill(std::numeric_limits<double>::quiet_NaN());
    engine.ComputeBatch(inputs, 0, outputs);
    EXPECT_TRUE(std::ranges::all_of(values, [](double x) { return x == 0.; }));
    values.fill(7.);
    engine.ComputeBatch(inputs, 0, outputs, GtoWrite::kAccumulate);
    EXPECT_TRUE(std::ranges::all_of(values, [](double x) { return x == 7.; }));
    context.Close();
    runtime.Shutdown();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}

TEST(GtoMd, SchwarzHighAngularAndRadialScales) {
  BudgetAllocator budget(SystemAllocator());
  {
    const auto allocator = budget.GetAllocator();
    struct Case {
      std::uint32_t l;
      double exponent_scale, center_scale;
    };
    for (const auto sample :
         {Case{3, 1e6, 1e-3}, Case{3, 1e-6, 1e3}, Case{6, 1., 1e-9}}) {
      std::array<RadialShell, 4> radial{};
      std::array<std::array<double, 2>, 4> exponents{};
      const std::array coefficients{.85, -.23};
      std::array<BasisView, 4> bases{};
      std::array<CenterBasis, 4> assignments{};
      std::array<NuclearCenter, 4> centers{};
      for (std::size_t a = 0; a < 4; ++a) {
        radial[a] = {2, a % 2 == 0 ? sample.l : 0, 2, 1, 0, 0};
        exponents[a] = {
            (.45 + .17 * static_cast<double>(a)) * sample.exponent_scale,
            (1.2 + .21 * static_cast<double>(a)) * sample.exponent_scale};
        bases[a] = {std::span(radial).subspan(a, 1),
                    exponents[a],
                    coefficients,
                    {},
                    AoRepresentation::kSpherical};
        bases[a].identity = IdentifyBasis(bases[a]);
        assignments[a] = {2, a};
        centers[a] = {
            {.13 * static_cast<double>(a) * sample.center_scale,
             .07 * static_cast<double>((a * a % 7)) * sample.center_scale,
             -.11 * static_cast<double>((a * 3 % 5)) * sample.center_scale},
            2,
            NuclearModel::kPoint,
            0};
      }
      const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                          allocator);
      const std::array inputs{molecule.View()};
      const std::array tasks{GtoTask{
          {GtoShell{0, 0}, GtoShell{0, 1}, GtoShell{0, 2}, GtoShell{0, 3}}}};
      auto request =
          MdRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical);
      auto precise = request;
      precise.precision = GtoPrecision::kExtended;
      precise.boys_tolerance = 1e-18;
      const GtoPlan reference_plan(precise, inputs, tasks, allocator);
      request.schwarz_cutoff = 1e-12;
      const GtoPlan plan(request, inputs, tasks, allocator);
      auto reference =
          Buffer<double>::Create(allocator, ArrayProduct(plan.Shape(0)));
      auto actual =
          Buffer<double>::Create(allocator, ArrayProduct(plan.Shape(0)));
      ASSERT_TRUE(reference);
      ASSERT_TRUE(actual);
      std::array<std::ptrdiff_t, 4> strides{};
      ContiguousStrides(plan.Shape(0), strides, ArrayOrder::kRowMajor);
      const std::array expected{
          NDArray<double>(reference.Value().Span(), plan.Shape(0), strides)};
      const std::array outputs{
          NDArray<double>(actual.Value().Span(), plan.Shape(0), strides)};
      GtoEngine reference_engine(reference_plan, inputs, allocator);
      GtoEngine engine(plan, inputs, allocator);
      reference_engine.ComputeBatch(inputs, 0, expected);
      std::ranges::fill(actual.Value().Span(),
                        std::numeric_limits<double>::quiet_NaN());
      engine.ComputeBatch(inputs, 0, outputs);
      const auto bounds = plan.SchwarzBounds();
      const long double bound =
          static_cast<long double>(bounds[Pair(0, 1)]) * bounds[Pair(2, 3)];
      ASSERT_TRUE(std::isfinite(bound));
      const bool discarded = bound < request.schwarz_cutoff * (1 - 1e-12L);
      for (std::size_t i = 0; i < actual.Value().Size(); ++i) {
        const double value = reference.Value().Span()[i];
        EXPECT_LE(std::abs(value), bound * (1 + 1e-12L) + 1e-30L);
        EXPECT_NEAR(actual.Value().Span()[i], discarded ? 0. : value,
                    2e-12 * (1 + std::abs(value)));
      }
      auto changed_exponents = exponents;
      changed_exponents[0][0] *= 1.01;
      auto changed_bases = bases;
      changed_bases[0].exponents = changed_exponents[0];
      changed_bases[0].identity = IdentifyBasis(changed_bases[0]);
      const Mole changed(assignments, changed_bases, centers, 0,
                         LengthUnit::kBohr, allocator);
      std::ranges::fill(actual.Value().Span(), 17.);
      const std::array changed_inputs{changed.View()};
      EXPECT_THROW(engine.ComputeBatch(changed_inputs, 0, outputs), ArrayError);
      EXPECT_TRUE(std::ranges::all_of(actual.Value().Span(),
                                      [](double x) { return x == 17.; }));
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}

TEST(GtoMd, SchwarzRejectsUnsupportedAndNonFiniteSettings) {
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "invalid-schwarz", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0., 0., 0.}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  const std::array inputs{molecule.View()};
  auto request = MdRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical);
  for (const auto cutoff : {-1., std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
    request.schwarz_cutoff = cutoff;
    EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
  }
  request.schwarz_cutoff = 1e-10;
  for (const auto representation :
       {AoRepresentation::kCartesian, AoRepresentation::kSpinor}) {
    request.representation = representation;
    EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
  }
  request.representation = AoRepresentation::kSpherical;
  request.op = GtoOperator::kOverlap;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
}

TEST(GtoMd, GeneralCoulombBatchesPreserveStridesStateAndBudget) {
  BudgetAllocator budget(SystemAllocator());
  {
    const auto allocator = budget.GetAllocator();
    auto parsed = BasisData::ParseNwchem(
        "BASIS SPHERICAL\nHe S\n.4 .8 0\n1.2 -.2 .7\n2.1 .1 -.3\n"
        "He P\n.7 1 .3\n1.9 0 1\nHe D\n.9 1 -.2\n1.7 0 .8\n"
        "He S\n.6 1\n1.4 -.2\nEND",
        "md-general", allocator);
    ASSERT_TRUE(parsed);
    ASSERT_EQ(parsed.Value().View().shells.size(), 4);
    ASSERT_EQ(parsed.Value().View().shells[3].l, 0);
    ASSERT_EQ(parsed.Value().View().shells[3].nctr, 1);
    const std::array bases{parsed.Value().View()};
    const Mole molecule(kMdAssignments, bases, kMdNuclei, 0, LengthUnit::kBohr,
                        allocator);
    auto centers = kMdNuclei;
    centers[0].position = {.3, -.2, .7};
    const auto changed =
        molecule.WithGeometry(centers, LengthUnit::kBohr, allocator);
    const std::array inputs{molecule.View(), changed.View()};
    const std::array stale{changed.View(), changed.View()};
    for (const auto shells :
         {std::array{1U, 0U, 0U, 1U}, std::array{1U, 0U, 0U, 0U},
          std::array{1U, 1U, 0U, 0U}, std::array{0U, 0U, 1U, 1U},
          std::array{1U, 0U, 1U, 0U}, std::array{0U, 1U, 0U, 1U},
          std::array{0U, 1U, 1U, 0U}, std::array{2U, 0U, 0U, 0U},
          std::array{0U, 2U, 0U, 0U}, std::array{0U, 0U, 2U, 0U},
          std::array{0U, 0U, 0U, 2U}, std::array{2U, 1U, 0U, 0U},
          std::array{0U, 0U, 2U, 1U}, std::array{0U, 3U, 3U, 3U},
          std::array{3U, 3U, 0U, 3U}, std::array{1U, 3U, 3U, 3U},
          std::array{3U, 3U, 1U, 3U}, std::array{2U, 3U, 3U, 3U},
          std::array{3U, 3U, 2U, 3U}, std::array{1U, 1U, 3U, 3U},
          std::array{3U, 3U, 1U, 1U}}) {
      for (const auto representation :
           {AoRepresentation::kSpherical, AoRepresentation::kCartesian}) {
        for (const bool fixed_bra : {false, true}) {
          std::array<GtoTask, 3> tasks;
          for (std::size_t i = 0; i < tasks.size(); ++i) {
            tasks[i] =
                GtoTask{{GtoShell{0, shells[0]}, GtoShell{0, shells[1]},
                         GtoShell{0, shells[2]}, GtoShell{0, shells[3]}}};
            tasks[i].axes[fixed_bra ? 2 : 0].slot = i / 2;
            tasks[i].axes[fixed_bra ? 3 : 1].slot = i % 2;
          }
          auto request = MdRequest(GtoOperator::kCoulomb, representation);
          const GtoPlan plan(request, inputs, tasks, allocator);
          const auto admitted = plan.Memory().Bytes() +
                                plan.ExternalMemory().packing_payload_bytes +
                                plan.ExternalMemory().batch_payload_bytes;
          EXPECT_THROW(GtoPlan(request, inputs, tasks, allocator, admitted - 1),
                       ArrayError);
          EXPECT_NO_THROW(GtoPlan(request, inputs, tasks, allocator, admitted));
          request.precision = GtoPrecision::kExtended;
          request.boys_tolerance = 1e-18;
          const GtoPlan reference_plan(request, inputs, tasks, allocator);
          GtoEngine reference_engine(reference_plan, inputs, allocator);
          constexpr std::size_t kBlockSize = 288;
          std::array<double, 3UZ * kBlockSize> values{}, reference{};
          std::array<std::ptrdiff_t, 4> strides{-24, 12, 6, 1};
          std::ptrdiff_t origin = 120;
          if (shells[1] == 1 || shells[2] == 1 ||
              std::ranges::find(shells, 2U) != shells.end()) {
            ContiguousStrides(plan.Shape(0), strides, ArrayOrder::kRowMajor);
            origin =
                strides[0] * static_cast<std::ptrdiff_t>(plan.Shape(0)[0] - 1);
            strides[0] = -strides[0];
          }
          const NDArray<double, 4> empty;
          std::array<NDArray<double>, 3> outputs{
              empty.AsDynamic(), empty.AsDynamic(), empty.AsDynamic()},
              references{empty.AsDynamic(), empty.AsDynamic(),
                         empty.AsDynamic()};
          for (std::size_t i = 0; i < tasks.size(); ++i) {
            outputs[i] = NDArray<double>(
                std::span(values).subspan(i * kBlockSize, kBlockSize),
                plan.Shape(i), strides, origin);
            references[i] = NDArray<double>(
                std::span(reference).subspan(i * kBlockSize, kBlockSize),
                reference_plan.Shape(i), strides, origin);
          }
          reference_engine.ComputeBatch(inputs, 0, references);
          BudgetAllocator controlled(allocator, plan.Memory().Bytes());
          {
            GtoEngine engine(plan, inputs, controlled.GetAllocator());
            EXPECT_GE(engine.ExternalBindingBytes(),
                      plan.ExternalMemory().packing_payload_bytes);
            engine.ComputeBatch(inputs, 0, outputs);
            for (std::size_t i = 0; i < values.size(); ++i) {
              EXPECT_NEAR(values[i], reference[i],
                          2e-12 * (1 + std::abs(reference[i])));
            }
            engine.ComputeBatch(inputs, 0, outputs, GtoWrite::kAccumulate);
            for (std::size_t i = 0; i < values.size(); ++i) {
              EXPECT_NEAR(values[i], 2 * reference[i],
                          4e-12 * (1 + std::abs(reference[i])));
            }
            const auto sentinel = values;
            EXPECT_THROW(engine.ComputeBatch(stale, 0, outputs), ArrayError);
            const std::array aliased{outputs[0], outputs[0], outputs[2]};
            EXPECT_THROW(engine.ComputeBatch(inputs, 0, aliased), ArrayError);
            EXPECT_EQ(values, sentinel);
            EXPECT_EQ(controlled.Stats().allocations, 1);
          }
          EXPECT_EQ(controlled.Stats().live_bytes, 0);
          BudgetAllocator short_budget(allocator, plan.Memory().Bytes() - 1);
          EXPECT_THROW(GtoEngine(plan, inputs, short_budget.GetAllocator()),
                       std::bad_alloc);
          EXPECT_EQ(short_budget.Stats().live_bytes, 0);
        }
      }
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

TEST(GtoMd, GeneralContractionAndExtendedPrecision) {
  auto parsed =
      BasisData::ParseNwchem("BASIS SPHERICAL\nHe D\n.5 .8 .2\n1.5 .1 .7\nEND",
                             "md-d", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole molecule(kMdAssignments, bases, kMdNuclei, 0, LengthUnit::kBohr,
                      SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array tasks{kMdTask};
  for (const auto precision :
       {GtoPrecision::kBinary64, GtoPrecision::kExtended}) {
    auto request =
        MdRequest(GtoOperator::kOverlap, AoRepresentation::kCartesian);
    request.precision = precision;
    if (precision == GtoPrecision::kExtended) {
      request.boys_tolerance = 1e-18;
    }
    const GtoPlan plan(request, inputs, tasks, SystemAllocator());
    GtoEngine engine(plan, inputs, SystemAllocator());
    std::array<double, 144> values{};
    const NDArray<double, 2> output(values, {12, 12}, {-12, 1}, 132);
    const std::array outputs{output.AsDynamic()};
    std::feclearexcept(FE_ALL_EXCEPT);
    engine.ComputeBatch(inputs, 0, outputs);
    EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
    for (std::size_t a = 0; a < 12; ++a) {
      EXPECT_NEAR(output.At({a, a}), 1, 1e-12);
    }
  }
}
TEST(GtoMd, TightDiffuseAndHigherAngularOverlapNorms) {
  for (std::uint32_t l = 0; l <= 6; ++l) {
    for (const double exponent : {1e-8, .5, 1e8}) {
      const std::array shells{RadialShell{2, l, 1, 1, 0, 0}};
      const std::array exponents{exponent}, coefficients{1.};
      BasisView basis{
          shells, exponents, coefficients, {}, AoRepresentation::kSpherical};
      basis.identity = IdentifyBasis(basis);
      const std::array bases{basis};
      const Mole molecule(kMdAssignments, bases, kMdNuclei, 0,
                          LengthUnit::kBohr, SystemAllocator());
      const std::array inputs{molecule.View()};
      const std::array tasks{kMdTask};
      for (const auto representation :
           {AoRepresentation::kCartesian, AoRepresentation::kSpherical}) {
        const GtoPlan plan(MdRequest(GtoOperator::kOverlap, representation),
                           inputs, tasks, SystemAllocator());
        GtoEngine engine(plan, inputs, SystemAllocator());
        const auto n = plan.Shape(0)[0];
        auto values = Buffer<double>::Create(SystemAllocator(), n * n);
        ASSERT_TRUE(values);
        const NDArray<double, 2> output(values.Value().Span(), {n, n});
        const std::array outputs{output.AsDynamic()};
        std::feclearexcept(FE_ALL_EXCEPT);
        engine.ComputeBatch(inputs, 0, outputs);
        EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
        for (std::size_t a = 0; a < n; ++a) {
          EXPECT_NEAR(output.At({a, a}), 1., 2e-11)
              << "l=" << l << " exponent=" << exponent;
        }
      }
    }
  }
}
TEST(GtoMd, GaussianNucleiAndUnsupportedRequestsDoNotFallback) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "md-limit", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  auto centers = kMdNuclei;
  centers[0].model = NuclearModel::kGaussian;
  centers[0].zeta = 2;
  const Mole molecule(kMdAssignments, bases, centers, 0, LengthUnit::kBohr,
                      SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array tasks{kMdTask};
  auto request = MdRequest(GtoOperator::kNuclear, AoRepresentation::kSpherical);
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kNative);
  const GtoPlan plan(request, inputs, tasks, SystemAllocator());
  GtoEngine engine(plan, inputs, SystemAllocator());
  std::array<double, 1> value{};
  const NDArray<double, 2> view(value, {1, 1});
  const std::array outputs{view.AsDynamic()};
  engine.ComputeBatch(inputs, 0, outputs);
  EXPECT_NEAR(value[0], -4 / std::sqrt(std::numbers::pi) * std::sqrt(2. / 3),
              2e-13);
  request.op = GtoOperator::kOverlap;
  request.exponent_cutoff = 50;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
  request.exponent_cutoff = 0;
  request.derivative_order = 1;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
}

TEST(GtoMd, GaussianNuclearAnalyticSAndInvalidWidths) {
  const mdgint::Shell s{{0, 0, 0}, 0, {.5}, {1.}};
  for (auto arithmetic :
       {mdgint::Arithmetic::FP64, mdgint::Arithmetic::Extended}) {
    const mdgint::Accuracy accuracy{arithmetic, 1e-14};
    for (double zeta : {1e-200, .2, 2., 2e8, 1e200}) {
      const std::vector<mdgint::Nucleus> nuclei{{{0, 0, 0}, 2, zeta}};
      // Independent radial integral: -Z*2pi/p*sqrt(zeta/(p+zeta)), p=1.
      const double scale = zeta >= 1 ? 1 / std::sqrt(1 + 1 / zeta)
                                     : std::sqrt(zeta) / std::sqrt(1 + zeta);
      const auto cart = mdgint::ComputeCart(mdgint::Operator::Nuclear, s, s,
                                            nuclei, accuracy);
      EXPECT_NEAR(cart[0] / scale, -4 * std::numbers::pi, 2e-12);
      const auto spinor = mdgint::ComputeSpinor(mdgint::Operator::Nuclear, s, s,
                                                nuclei, accuracy);
      const auto small = mdgint::ComputeSpinor(mdgint::Operator::NuclearSS, s,
                                               s, nuclei, accuracy);
      // <sigma.p s|V|sigma.p s> = -4abZ/(4pi) * (-d/dp)(2pi*scale/p).
      const double expected_small = -(1 + .5 / (1 + zeta));
      for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(std::abs(spinor[i] / scale -
                             std::complex<double>(i % 3 == 0 ? -1 : 0)),
                    0, 2e-12);
        EXPECT_NEAR(
            std::abs(small[i] / scale -
                     std::complex<double>(i % 3 == 0 ? expected_small : 0)),
            0, 2e-12);
      }
    }
  }
  for (double zeta : {-1., std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()}) {
    const std::vector<mdgint::Nucleus> nuclei{{{0, 0, 0}, 2, zeta}};
    EXPECT_THROW(mdgint::ComputeCart(mdgint::Operator::Nuclear, s, s, nuclei),
                 std::invalid_argument);
    EXPECT_THROW(
        mdgint::ComputeSpinor(mdgint::Operator::NuclearSS, s, s, nuclei),
        std::invalid_argument);
  }
}

#ifdef AUTOQC_TEST_LIBCINT
TEST(GtoMd, GaussianNormalAndSmallNuclearMatchLibcintThroughIAngularMomentum) {
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n1.3 .8 .2\n.35 -.1 .7\n"
      "He P\n1.3 .8 .2\n.35 -.1 .7\nHe D\n1.3 .8 .2\n.35 -.1 .7\n"
      "He F\n1.3 .8 .2\n.35 -.1 .7\nHe G\n1.3 .8 .2\n.35 -.1 .7\n"
      "He H\n1.3 .8 .2\n.35 -.1 .7\nHe I\n1.3 .8 .2\n.35 -.1 .7\nEND",
      "Gaussian nuclear oracle", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  constexpr std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0},
                                   CenterBasis{2, 0}, CenterBasis{2, 0},
                                   CenterBasis{2, 0}};
  constexpr std::array centers{
      NuclearCenter{{.1, -.2, .3}, 2, NuclearModel::kGaussian, .2},
      NuclearCenter{{.8, .3, -.4}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{-.4, .7, .1}, 2, NuclearModel::kGaussian, 3.},
      NuclearCenter{{.2, .1, -.6}, 2, NuclearModel::kGaussian, 2e8},
      NuclearCenter{{.6, -.7, .8}, 0, NuclearModel::kGaussian, 1.}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      SystemAllocator());
  const std::array inputs{molecule.View()};
  const auto check = [&]<class T>(GtoOperator op,
                                  AoRepresentation representation) {
    double largest_absolute = 0, largest_normalized = 0;
    for (std::size_t a = 0; a < 7; ++a) {
      for (std::size_t b = 0; b < 7; ++b) {
        if (b > 1 && b != a) {
          continue;
        }
        const std::array tasks{GtoTask{{GtoShell{0, a}, GtoShell{0, 7 + b},
                                        GtoShell{0, a}, GtoShell{0, 7 + b}}}};
        GtoRequest cint{GtoBackend::kLibcint, op, representation};
        cint.memory_mode = GtoMemoryMode::kAllowExternal;
        const GtoPlan reference_plan(cint, inputs, tasks, SystemAllocator());
        const auto size = ArrayProduct(reference_plan.Shape(0));
        auto expected = GtoAllocate<T>(SystemAllocator(), size);
        auto actual = GtoAllocate<T>(SystemAllocator(), size);
        const auto shape = reference_plan.Shape(0);
        std::array<std::ptrdiff_t, 2> strides{};
        ContiguousStrides(shape, strides, ArrayOrder::kRowMajor);
        const std::array reference{NDArray<T>(expected.Span(), shape, strides)};
        const std::array output{NDArray<T>(actual.Span(), shape, strides)};
        GtoEngine reference_engine(reference_plan, inputs, SystemAllocator());
        reference_engine.ComputeBatch(inputs, 0, reference);
        for (auto precision :
             {GtoPrecision::kBinary64, GtoPrecision::kExtended}) {
          auto request = MdRequest(op, representation);
          request.precision = precision;
          const GtoPlan plan(request, inputs, tasks, SystemAllocator());
          GtoEngine engine(plan, inputs, SystemAllocator());
          engine.ComputeBatch(inputs, 0, output);
          double maximum = 0, error = 0, norm = 0;
          for (std::size_t i = 0; i < size; ++i) {
            const auto difference =
                std::abs(actual.Span()[i] - expected.Span()[i]);
            maximum = std::max(maximum, difference);
            error = std::hypot(error, difference);
            norm = std::hypot(norm, std::abs(expected.Span()[i]));
          }
          EXPECT_LE(maximum, 2e-10) << "l=" << a << "," << b;
          EXPECT_LE(error / std::max(norm, 1e-30), 2e-10);
          largest_absolute = std::max(largest_absolute, maximum);
          largest_normalized =
              std::max(largest_normalized, error / std::max(norm, 1e-30));
        }
      }
    }
    msg::println(
        "Gaussian MD op={} representation={} max_abs={:.9e} "
        "normalized={:.9e}",
        int(op), int(representation), largest_absolute, largest_normalized);
  };
  check.template operator()<double>(GtoOperator::kNuclear,
                                    AoRepresentation::kCartesian);
  check.template operator()<double>(GtoOperator::kNuclear,
                                    AoRepresentation::kSpherical);
  check.template operator()<std::complex<double>>(GtoOperator::kNuclear,
                                                  AoRepresentation::kSpinor);
  check.template operator()<std::complex<double>>(GtoOperator::kSmallNuclear,
                                                  AoRepresentation::kSpinor);
}
#endif
TEST(GtoMd, MixedBatchOrdersAcrossNarrowAndWideBoundaries) {
  constexpr std::array kShapes{std::array{0, 0, 1, 1}, std::array{0, 1, 1, 1},
                               std::array{0, 2, 1, 2}, std::array{1, 0, 2, 1},
                               std::array{1, 1, 1, 2}, std::array{2, 0, 1, 2},
                               std::array{0, 0, 6, 0}, std::array{0, 1, 3, 3}};
  for (const auto& angular : kShapes) {
    SCOPED_TRACE(::testing::PrintToString(angular));
    std::array<std::array<mdgint::Shell, 9>, 4> shells;
    for (std::size_t axis = 0; axis < shells.size(); ++axis) {
      for (std::size_t pair = 0; pair < shells[axis].size(); ++pair) {
        const double a = static_cast<double>(axis);
        const double p = static_cast<double>(pair);
        shells[axis][pair] = {
            {.2 * a + .013 * p, .11 * a - .017 * p, -.09 * a + .023 * p},
            angular[axis],
            {.7 + .1 * a, .21 + .03 * a},
            {1., -.2}};
      }
    }
    for (const std::size_t count : {1, 4, 5, 9}) {
      SCOPED_TRACE(count);
      const mdgint::ShellBatch batch{
          std::span(shells[0]).first(count), std::span(shells[1]).first(count),
          std::span(shells[2]).first(count), std::span(shells[3]).first(count)};
      for (const auto representation : {mdgint::Representation::Cartesian,
                                        mdgint::Representation::Spherical}) {
        SCOPED_TRACE(::testing::PrintToString(representation));
        const auto evaluate = [&](mdgint::Accuracy accuracy) {
          return representation == mdgint::Representation::Cartesian
                     ? mdgint::ComputeCart(mdgint::Operator::Coulomb, batch,
                                           accuracy)
                     : mdgint::ComputeSph(mdgint::Operator::Coulomb, batch,
                                          accuracy);
        };
        mdgint::Accuracy extended;
        extended.arithmetic = mdgint::Arithmetic::Extended;
        const auto expected = evaluate(extended);
        const auto actual = evaluate({});
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i) {
          EXPECT_NEAR(actual[i], expected[i],
                      1e-11 + 1e-10 * std::abs(expected[i]));
        }
      }
    }
  }
}

}  // namespace autoqc
#if defined(_OPENMP) && defined(AUTOQC_BLAS_THREADED) && defined(AUTOQC_USE_MKL)
namespace autoqc {
TEST(GtoMd, WorkerBindingsRestoreBlasThreadState) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "md-workers", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole molecule(kMdAssignments, bases, kMdNuclei, 0, LengthUnit::kBohr,
                      SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array tasks{kMdTask};
  const GtoPlan plan(
      MdRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical), inputs,
      tasks, SystemAllocator());
  std::array<bool, 4> valid{};
#pragma omp parallel num_threads(4)
  {
    const auto worker = static_cast<std::size_t>(omp_get_thread_num());
    const int prior = mkl_set_num_threads_local(3);
    try {
      BudgetAllocator resource(SystemAllocator(), plan.Memory().Bytes());
      {
        GtoEngine engine(plan, inputs, resource.GetAllocator());
        std::array<double, 1> value{};
        const NDArray<double, 4> output(value, {1, 1, 1, 1});
        const std::array outputs{output.AsDynamic()};
        for (int repeat = 0; repeat < 100; ++repeat) {
          std::feclearexcept(FE_ALL_EXCEPT);
          engine.ComputeBatch(inputs, 0, outputs);
          EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
        }
        valid[worker] =
            std::abs(value[0] - std::sqrt(2 / std::numbers::pi)) < 1e-12 &&
            resource.Stats().allocations == 1 && omp_get_num_threads() == 4;
      }
      valid[worker] = valid[worker] && resource.Stats().live_bytes == 0;
    } catch (const std::exception&) {
      valid[worker] = false;
    }
    const auto restored = mkl_set_num_threads_local(prior);
    valid[worker] = valid[worker] && restored == 3;
  }
  for (const bool correct : valid) {
    EXPECT_TRUE(correct);
  }
}
}  // namespace autoqc
#endif
#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_LIBINTX)
// gto libintx
namespace autoqc {
static constexpr std::array kLibintxAssignments{CenterBasis{2, 0}};
static constexpr std::array kLibintxNuclei{
    NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
static constexpr GtoTask kLibintxTask{
    {GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}, GtoShell{0, 0}}};
static GtoRequest LibintxRequest(GtoOperator op,
                                 AoRepresentation representation) {
  GtoRequest request{GtoBackend::kLibintx, op, representation};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  return request;
}
TEST(GtoLibintx, ExplicitMemoryAdmissionAndAnalyticOperators) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "libintx-s", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole molecule(kLibintxAssignments, bases, kLibintxNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array tasks{kLibintxTask};
  const GtoRequest strict{GtoBackend::kLibintx, GtoOperator::kCoulomb,
                          AoRepresentation::kSpherical};
  EXPECT_EQ(QueryGto(strict, inputs).support, GtoSupport::kUnsupported);
  BudgetAllocator empty(SystemAllocator(), 0);
  EXPECT_THROW(GtoPlan(strict, inputs, tasks, empty.GetAllocator()),
               ArrayError);
  EXPECT_EQ(empty.Stats().allocations, 0);
  const std::array operators{GtoOperator::kCoulomb};
  const std::array expected{std::sqrt(2 / std::numbers::pi)};
  for (std::size_t op = 0; op < operators.size(); ++op) {
    auto request = LibintxRequest(operators[op], AoRepresentation::kSpherical);
    EXPECT_TRUE(QueryGto(request, inputs).external_allocations);
    const GtoPlan plan(request, inputs, tasks, SystemAllocator());
    EXPECT_TRUE(plan.ExternalMemory().unbounded_internal);
    const auto admitted = plan.Memory().Bytes() +
                          plan.ExternalMemory().packing_payload_bytes +
                          plan.ExternalMemory().batch_payload_bytes;
    EXPECT_THROW(
        GtoPlan(request, inputs, tasks, SystemAllocator(), admitted - 1),
        ArrayError);
    EXPECT_NO_THROW(
        GtoPlan(request, inputs, tasks, SystemAllocator(), admitted));
    BudgetAllocator controlled(SystemAllocator(), plan.Memory().Bytes());
    {
      GtoEngine engine(plan, inputs, controlled.GetAllocator());
      EXPECT_EQ(controlled.Stats().allocations, 1);
      EXPECT_EQ(controlled.Stats().live_bytes, plan.Memory().Bytes());
      EXPECT_GT(engine.ExternalBindingBytes(), 0U);
      std::array<double, 1> value{};
      constexpr std::array<std::ptrdiff_t, 4> strides{1, 1, 1, 1};
      const std::array outputs{NDArray<double>(
          value, plan.Shape(0), std::span(strides).first(plan.Rank()))};
      engine.ComputeBatch(inputs, 0, outputs);
      EXPECT_NEAR(value[0], expected[op], 1e-12);
      engine.ComputeBatch(inputs, 0, outputs, GtoWrite::kAccumulate);
      EXPECT_NEAR(value[0], 2 * expected[op], 2e-12);
      EXPECT_EQ(controlled.Stats().allocations, 1);
    }
    EXPECT_EQ(controlled.Stats().live_bytes, 0);
    BudgetAllocator short_budget(SystemAllocator(), plan.Memory().Bytes() - 1);
    EXPECT_THROW(GtoEngine(plan, inputs, short_budget.GetAllocator()),
                 std::bad_alloc);
    EXPECT_EQ(short_budget.Stats().live_bytes, 0);
  }
}
static double AnalyticLibintxS(const GtoTask& task) {
  const auto a = static_cast<double>(task.axes[0].slot),
             b = static_cast<double>(task.axes[1].slot);
  const auto c = static_cast<double>(task.axes[2].slot),
             d = static_cast<double>(task.axes[3].slot);
  const auto pq = (a + b - c - d) / 2;
  const auto argument = .5 * pq * pq;
  const auto boys = argument == 0
                        ? 1.
                        : .5 * std::sqrt(std::numbers::pi / argument) *
                              std::erf(std::sqrt(argument));
  return std::sqrt(2 / std::numbers::pi) *
         std::exp(-.25 * ((a - b) * (a - b) + (c - d) * (c - d))) * boys;
}
TEST(GtoLibintx, NativeBatchBothSharedPairsAndPartialSubranges) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "libintx-batch", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole first(kLibintxAssignments, bases, kLibintxNuclei, 0,
                   LengthUnit::kBohr, SystemAllocator());
  auto centers = kLibintxNuclei;
  centers[0].position[0] = 1;
  const auto second =
      first.WithGeometry(centers, LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{first.View(), second.View()};
  for (const bool fixed_bra : {false, true}) {
    std::array<GtoTask, 4> tasks{kLibintxTask, kLibintxTask, kLibintxTask,
                                 kLibintxTask};
    for (std::size_t t = 0; t < 4; ++t) {
      tasks[t].axes[fixed_bra ? 2 : 0].slot = t / 2;
      tasks[t].axes[fixed_bra ? 3 : 1].slot = t % 2;
    }
    const GtoPlan plan(
        LibintxRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical),
        inputs, tasks, SystemAllocator());
    GtoEngine engine(plan, inputs, SystemAllocator());
    std::array<double, 4> values{};
    const NDArray<double, 4> a(std::span(values).subspan(0, 1), {1, 1, 1, 1});
    const NDArray<double, 4> b(std::span(values).subspan(1, 1), {1, 1, 1, 1});
    const NDArray<double, 4> c(std::span(values).subspan(2, 1), {1, 1, 1, 1});
    const NDArray<double, 4> d(std::span(values).subspan(3, 1), {1, 1, 1, 1});
    const std::array outputs{a.AsDynamic(), b.AsDynamic(), c.AsDynamic(),
                             d.AsDynamic()};
    const auto check = [&](std::size_t first_task, std::size_t last_task) {
      for (std::size_t t = 0; t < 4; ++t) {
        EXPECT_NEAR(
            values[t],
            t >= first_task && t < last_task ? AnalyticLibintxS(tasks[t]) : 0.,
            1e-12);
      }
    };
    engine.ComputeBatch(inputs, 0, outputs);
    check(0, 4);
    values.fill(0.);
    engine.ComputeBatch(inputs, 1, std::span(outputs).subspan(1, 2));
    check(1, 3);
  }
}
TEST(GtoLibintx, SplitContractionsNegativeStrideAndState) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1 -2\nEND",
                                       "split", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole molecule(kLibintxAssignments, bases, kLibintxNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array tasks{kLibintxTask};
  const GtoPlan plan(
      LibintxRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical),
      inputs, tasks, SystemAllocator());
  GtoEngine engine(plan, inputs, SystemAllocator());
  std::array<double, 16> values{};
  const NDArray<double, 4> output(values, {2, 2, 2, 2}, {-8, 4, 2, 1}, 8);
  const std::array outputs{output.AsDynamic()};
  engine.ComputeBatch(inputs, 0, outputs);
  for (std::size_t a = 0; a < 2; ++a) {
    for (std::size_t b = 0; b < 2; ++b) {
      for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t d = 0; d < 2; ++d) {
          const auto expected = (a + b + c + d) % 2
                                    ? -std::sqrt(2 / std::numbers::pi)
                                    : std::sqrt(2 / std::numbers::pi);
          EXPECT_NEAR(output.At({a, b, c, d}), expected, 1e-12);
        }
      }
    }
  }
  auto centers = kLibintxNuclei;
  centers[0].position[0] = 1;
  const auto moved =
      molecule.WithGeometry(centers, LengthUnit::kBohr, SystemAllocator());
  const std::array changed{moved.View()};
  EXPECT_THROW(engine.ComputeBatch(changed, 0, outputs), ArrayError);
  EXPECT_THROW(GtoEngine(plan, changed, SystemAllocator()), ArrayError);
}
TEST(GtoLibintx, UnsupportedRequestsDoNotFallback) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "limits", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole molecule(kLibintxAssignments, bases, kLibintxNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  auto request =
      LibintxRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical);
  request.representation = AoRepresentation::kCartesian;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
  request.representation = AoRepresentation::kSpinor;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kAdapted);
  request.representation = AoRepresentation::kSpherical;
  request.op = GtoOperator::kOverlap;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kAdapted);
  request.op = GtoOperator::kCoulomb;
  request.precision = GtoPrecision::kExtended;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
  request.precision = GtoPrecision::kBinary64;
  request.exponent_cutoff = 40;
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
}
TEST(GtoLibintx, PrimitiveLimitAndNativeIntegerOverflow) {
  std::array<double, libintx::KMAX + 1> exponents{}, coefficients{};
  exponents.fill(.5);
  coefficients.fill(1.);
  const std::array shells{RadialShell{2, 0, exponents.size(), 1, 0, 0}};
  BasisView basis{
      shells, exponents, coefficients, {}, AoRepresentation::kSpherical};
  basis.identity = IdentifyBasis(basis);
  const std::array bases{basis};
  const Mole molecule(kLibintxAssignments, bases, kLibintxNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array tasks{kLibintxTask};
  auto request =
      LibintxRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical);
  EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
  BudgetAllocator empty(SystemAllocator(), 0);
  EXPECT_THROW(GtoPlan(request, inputs, tasks, empty.GetAllocator()),
               ArrayError);
  EXPECT_EQ(empty.Stats().allocations, 0);
  if constexpr (libintx::LMAX >= 2) {
    const std::array large_shells{RadialShell{2, 2, 1, 64, 0, 0}};
    std::array<double, 64> columns{};
    columns.fill(1.);
    BasisView large{large_shells,
                    std::span(exponents).first(1),
                    columns,
                    {},
                    AoRepresentation::kSpherical};
    large.identity = IdentifyBasis(large);
    const std::array large_bases{large};
    const Mole big(kLibintxAssignments, large_bases, kLibintxNuclei, 0,
                   LengthUnit::kBohr, SystemAllocator());
    const std::array big_inputs{big.View()};
    BudgetAllocator planner(SystemAllocator());
    EXPECT_THROW(GtoPlan(request, big_inputs, tasks, planner.GetAllocator()),
                 ArrayError);
    EXPECT_EQ(planner.Stats().live_bytes, 0);
  }
}
}  // namespace autoqc

#if defined(_OPENMP) && defined(AUTOQC_BLAS_THREADED) && defined(AUTOQC_USE_MKL)
namespace autoqc {
TEST(GtoLibintx, WorkerBindingsRestoreBlasThreadState) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "libintx-workers", SystemAllocator());
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const Mole molecule(kLibintxAssignments, bases, kLibintxNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{molecule.View()};
  const std::array tasks{kLibintxTask};
  const GtoPlan plan(
      LibintxRequest(GtoOperator::kCoulomb, AoRepresentation::kSpherical),
      inputs, tasks, SystemAllocator());
  std::array<bool, 4> valid{};
#pragma omp parallel num_threads(4)
  {
    const auto worker = static_cast<std::size_t>(omp_get_thread_num());
    const int prior = mkl_set_num_threads_local(3);
    try {
      BudgetAllocator resource(SystemAllocator(), plan.Memory().Bytes());
      {
        GtoEngine engine(plan, inputs, resource.GetAllocator());
        std::array<double, 1> value{};
        const NDArray<double, 4> output(value, {1, 1, 1, 1});
        const std::array outputs{output.AsDynamic()};
        for (int repeat = 0; repeat < 100; ++repeat) {
          engine.ComputeBatch(inputs, 0, outputs);
        }
        valid[worker] =
            std::abs(value[0] - std::sqrt(2 / std::numbers::pi)) < 1e-12 &&
            resource.Stats().allocations == 1 && omp_get_num_threads() == 4;
      }
      valid[worker] = valid[worker] && resource.Stats().live_bytes == 0;
    } catch (const std::exception&) {
      valid[worker] = false;
    }
    const auto restored = mkl_set_num_threads_local(prior);
    valid[worker] = valid[worker] && restored == 3;
  }
  for (const bool correct : valid) {
    EXPECT_TRUE(correct);
  }
}
}  // namespace autoqc
#endif
#endif

#if !defined(AUTOQC_TEST_MPI) && defined(AUTOQC_TEST_GTO)
// gto state
namespace autoqc {
struct GtoStateBasis {
  std::array<RadialShell, 1> shells{{{2, 0, 2, 1, 0, 0}}};
  std::array<double, 2> exponents{.5, 1.2}, coefficients{1., .2};
  BasisView View() const {
    BasisView view{
        shells, exponents, coefficients, {}, AoRepresentation::kSpherical};
    view.identity = IdentifyBasis(view);
    return view;
  }
};
static constexpr std::array kStateAssignments{CenterBasis{2, 0}};
static constexpr std::array kStateNuclei{
    NuclearCenter{{.1, -.2, .3}, 2, NuclearModel::kPoint, 0}};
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

TEST_P(GtoState, GeometryBasisAndNucleiRejectOldBindingsBeforeWriting) {
  const GtoStateBasis data;
  const std::array bases{data.View()};
  const Mole original(kStateAssignments, bases, kStateNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const std::array inputs{original.View()};
  const auto request = Request();
  const GtoPlan plan(request, inputs, kStateTasks, SystemAllocator());
  GtoEngine engine(plan, inputs, SystemAllocator());
  std::array<double, 1> value{};
  const NDArray<double, 4> output(value, {1, 1, 1, 1});
  const std::array outputs{output.AsDynamic()};
  engine.ComputeBatch(inputs, 0, outputs);
  const auto initial = value[0];
  ASSERT_TRUE(std::isfinite(initial));
  const auto check = [&](MoleView changed) {
    EXPECT_EQ(changed.layout.counts.nao, original.View().layout.counts.nao);
    EXPECT_NE(changed.state_hash, original.View().state_hash);
    const std::array current{changed};
    value[0] = 37.;
    EXPECT_THROW(engine.ComputeBatch(current, 0, outputs), ArrayError);
    EXPECT_EQ(value[0], 37.);
    BudgetAllocator rejected(SystemAllocator());
    EXPECT_THROW(GtoEngine(plan, current, rejected.GetAllocator()), ArrayError);
    EXPECT_EQ(rejected.Stats().live_bytes, 0);
    const GtoPlan updated(request, current, kStateTasks, SystemAllocator());
    EXPECT_NE(updated.Key(), plan.Key());
    GtoEngine fresh(updated, current, SystemAllocator());
    fresh.ComputeBatch(current, 0, outputs);
    EXPECT_TRUE(std::isfinite(value[0]));
  };
  auto centers = kStateNuclei;
  centers[0].position[1] += .2;
  const auto moved =
      original.WithGeometry(centers, LengthUnit::kBohr, SystemAllocator());
  check(moved.View());
  centers = kStateNuclei;
  centers[0].model = NuclearModel::kGaussian;
  centers[0].zeta = 3.;
  const auto finite =
      original.WithGeometry(centers, LengthUnit::kBohr, SystemAllocator());
  check(finite.View());
  centers[0].zeta = 4.;
  const auto wider =
      original.WithGeometry(centers, LengthUnit::kBohr, SystemAllocator());
  check(wider.View());
  centers = kStateNuclei;
  centers[0].charge = 1;
  const auto charge =
      original.WithGeometry(centers, LengthUnit::kBohr, SystemAllocator());
  check(charge.View());
  for (bool change_exponent : {true, false}) {
    auto changed = data;
    if (change_exponent) {
      changed.exponents[0] += .1;
    } else {
      changed.coefficients[1] -= .1;
    }
    const std::array updated_bases{changed.View()};
    EXPECT_EQ(updated_bases[0].identity.layout_hash,
              bases[0].identity.layout_hash);
    EXPECT_NE(updated_bases[0].identity.value_hash,
              bases[0].identity.value_hash);
    const Mole updated(kStateAssignments, updated_bases, kStateNuclei, 0,
                       LengthUnit::kBohr, SystemAllocator());
    check(updated.View());
  }
  engine.ComputeBatch(inputs, 0, outputs);
  EXPECT_EQ(value[0], initial);
}

TEST_P(GtoState, KeysTrackSupportedRequestsAndLogicalTaskSlots) {
  const GtoStateBasis data;
  const std::array bases{data.View()};
  const Mole original(kStateAssignments, bases, kStateNuclei, 0,
                      LengthUnit::kBohr, SystemAllocator());
  const Mole same(kStateAssignments, bases, kStateNuclei, 0, LengthUnit::kBohr,
                  SystemAllocator());
  const std::array inputs{original.View(), same.View()};
  const auto request = Request();
  const GtoPlan plan(request, inputs, kStateTasks, SystemAllocator());
  const GtoPlan identical(request, inputs, kStateTasks, SystemAllocator());
  EXPECT_EQ(plan.Key(), identical.Key());
  auto changed_request = request;
  changed_request.nuclear_slot = 1;
  const GtoPlan other_slot(changed_request, inputs, kStateTasks,
                           SystemAllocator());
  EXPECT_NE(plan.Key(), other_slot.Key());
  auto tasks = kStateTasks;
  tasks[0].axes[2].slot = 1;
  const GtoPlan other_task(request, inputs, tasks, SystemAllocator());
  EXPECT_NE(plan.Key(), other_task.Key());
  const auto check_request = [&](GtoRequest changed) {
    const GtoPlan updated(changed, inputs, kStateTasks, SystemAllocator());
    EXPECT_NE(plan.Key(), updated.Key());
  };
  if (GetParam() != GtoBackend::kLibintx) {
    changed_request = request;
    changed_request.op = GtoOperator::kOverlap;
    check_request(changed_request);
    changed_request = request;
    changed_request.representation = AoRepresentation::kSpinor;
    check_request(changed_request);
  }
  changed_request = request;
  if (GetParam() == GtoBackend::kMd) {
    changed_request.precision = GtoPrecision::kExtended;
    check_request(changed_request);
    const GtoPlan extended(changed_request, inputs, kStateTasks,
                           SystemAllocator());
    changed_request.boys_tolerance = 1e-16;
    const GtoPlan precise(changed_request, inputs, kStateTasks,
                          SystemAllocator());
    EXPECT_NE(extended.Key(), precise.Key());
  } else if (GetParam() == GtoBackend::kLibcint) {
    changed_request.memory_mode = GtoMemoryMode::kControlled;
    check_request(changed_request);
    changed_request = request;
    changed_request.exponent_cutoff = 40;
    check_request(changed_request);
  }
}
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
        sum += views_[t].data()[i] * static_cast<double>(1 + i % 17);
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
      if (static_cast<int>(t % static_cast<std::size_t>(context.Size())) ==
          context.Rank()) {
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
      static_cast<unsigned>(backend), local_tasks, work,
      context.Stats().actual_threads);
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
          const auto formatted = msg::format_to_n(
              path.data(), path.size() - 1, "gto-input-{}-{}.h5",
              static_cast<unsigned>(backend), nonce);
          *formatted.out = '\0';
          const auto length = formatted.size;
          ArrayRequire(length > 0 &&
                       static_cast<std::size_t>(length) < path.size());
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
}  // namespace autoqc
#endif

namespace autoqc {
TEST(GtoMath, PreparedSpinorValuesOwnBasisAndExecuteWithoutAllocation) {
  using C = std::complex<double>;
  BudgetAllocator tracked(SystemAllocator());
  auto plan = [&] {
    auto basis = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.7 1\nEND",
                                        "point", SystemAllocator());
    EXPECT_TRUE(basis);
    const auto before = tracked.Stats().allocations;
    EXPECT_THROW(GtoSpinorShellValues(basis.Value().View(), 0,
                                      tracked.GetAllocator(), 1),
                 ArrayError);
    EXPECT_EQ(tracked.Stats().allocations, before);
    return GtoSpinorShellValues(basis.Value().View(), 0,
                                tracked.GetAllocator());
  }();
  EXPECT_EQ(plan.Size(), 2);
  std::array<C, 16> data{};
  NDArray<C, 3> output(data, {4, 2, 2});
  const auto calls = tracked.Stats().allocations;
  const std::array r{.2, -.3, .4};
  const auto value =
      std::pow(1.4 / std::numbers::pi, .75) * std::exp(-.7 * .29);
  plan.Into(r, output);
  for (std::size_t spin = 0; spin < 2; ++spin) {
    EXPECT_NEAR(std::abs(output.At({0, spin, 1 - spin}) - value), 0, 1e-14);
    for (std::size_t d = 0; d < 3; ++d) {
      EXPECT_NEAR(
          std::abs(output.At({d + 1, spin, 1 - spin}) + 1.4 * r[d] * value), 0,
          1e-14);
    }
    for (std::size_t d = 0; d < 4; ++d) {
      EXPECT_EQ(output.At({d, spin, spin}), C{});
    }
  }
  plan.Into({0, 0, 0}, output);
  for (std::size_t d = 1; d < 4; ++d) {
    for (std::size_t spin = 0; spin < 2; ++spin) {
      EXPECT_EQ(output.At({d, spin, 1 - spin}), C{});
    }
  }
  FillInto(output, C(7, 2));
  EXPECT_THROW(
      plan.Into({std::numeric_limits<double>::quiet_NaN(), 0, 0}, output),
      ArrayError);
  EXPECT_THROW(plan.Into({std::numeric_limits<double>::max(), 0, 0}, output),
               ArrayError);
  const NDArray<C, 3> wrong_shape(data, {4, 2, 1});
  EXPECT_THROW(plan.Into(r, wrong_shape), ArrayError);
  for (auto x : data) {
    EXPECT_EQ(x, C(7, 2));
  }
  EXPECT_EQ(tracked.Stats().allocations, calls);
}
}  // namespace autoqc
