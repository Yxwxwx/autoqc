#include "mol/auxiliary.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>

#include <gtest/gtest.h>

#include "mol/autoaux.hpp"
#include "mol/autoaux_data.hpp"
#include "mol/basis.hpp"
#include "mol/basis_catalog.hpp"
#include "mol/df.hpp"
#include "mol/md_df.hpp"
#include "mol/mole_builder.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

TEST(AuxiliaryBasis, InstalledAndExplicit) {
  constexpr auto spec = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .GhostAtom("H", 0, 0, 1)
                            .Nucleus("H", 0, 0, -1)
                            .Basis("cc-pvdz");
  constexpr auto default_counts = AuxiliaryBasis::Counts(spec);
  constexpr auto auto_counts = AuxiliaryBasis::Counts(spec, "autoaux");
  constexpr auto oxygen = AuxiliaryBasis::AutoAux(FindBasis("cc-pvdz"), 8);
  auto invalid = oxygen;
  invalid.channels.front().first = 0;
  EXPECT_THROW((void)invalid.NumShells(), ArrayError);
  EXPECT_THROW(
      (void)CatalogWord(kCatalogAutoAux, kCatalogAutoAux.size() * 4096, 1),
      ArrayError);
  constexpr auto named = AuxiliaryBasis::Prepare(spec);
  constexpr auto aux = AuxiliaryBasis::Prepare(spec, "autoaux");
  static_assert(named.slots == 1 && aux.slots == 2);
  static_assert(named.compiled_bytes ==
                FindBasis("cc-pvdz-rifit").CompiledBytes());
  static_assert(aux.compiled_bytes == 0);
  const auto primary = spec.Build();
  for (const auto& plan : {named, aux}) {
    const auto owner = primary.ResourceOwner();
    const auto before = owner->LiveBytes();
    {
      auto reserved = owner->ReserveExternalBytes(owner->AvailableBytes() -
                                                  plan.peak_bytes + 1);
      EXPECT_THROW((void)AuxiliaryBasis(plan, primary), ArrayError);
    }
    {
      auto reserved = owner->ReserveExternalBytes(owner->AvailableBytes() -
                                                  plan.peak_bytes);
      const AuxiliaryBasis planned(plan, primary);
      EXPECT_EQ(owner->LiveBytes() - before + plan.compiled_bytes,
                plan.resident_bytes);
      EXPECT_EQ(owner->AvailableBytes(), plan.peak_bytes - plan.resident_bytes);
      EXPECT_EQ(planned.View().layout.counts.nao, plan.layout.nao);
    }
    EXPECT_EQ(owner->LiveBytes(), before);
  }
  auto stale = aux;
  --stale.slots;
  EXPECT_THROW((void)AuxiliaryBasis(stale, primary), ArrayError);
  const AuxiliaryBasis fit(primary);
  EXPECT_EQ(fit.View().layout.counts.nao, default_counts.nao);
  const AuxiliaryBasis automatic(primary, "autoaux");
  EXPECT_EQ(automatic.View().layout.counts.nao, auto_counts.nao);
  PmrResource resource(primary.GetAllocator());
  const auto orbital = primary.View().bases[0];
  const auto dynamic = PrepareAutoAux(orbital, 8, &resource);
  EXPECT_EQ(dynamic.NumShells(), oxygen.NumShells());
  auto generated =
      dynamic.Build(orbital.identity.source_hash, primary.GetAllocator());
  ASSERT_TRUE(generated);
  EXPECT_EQ(automatic.View().bases[0].identity,
            generated.Value().View().identity);
  EXPECT_EQ(fit.Name(0), "cc-pvdz-rifit");
  EXPECT_EQ(fit.Name(1), fit.Name(0));
  EXPECT_TRUE(fit.Name(2).empty());
  EXPECT_FALSE(fit.View().assignments[2].HasBasis());
  EXPECT_EQ(fit.View().centers[1].charge, 0U);
  EXPECT_EQ(fit.View().centers[1].position, primary.View().centers[1].position);
  ASSERT_EQ(fit.View().bases.size(), 1UZ);
  EXPECT_EQ(fit.View().bases[0].identity,
            FindBasis("cc-pvdz-rifit").Identity());
  const AuxiliaryBasis explicit_fit(primary, "Def2-Universal-JKFIT");
  EXPECT_EQ(explicit_fit.View().bases[0].identity,
            FindBasis("def2-universal-jkfit").Identity());
  const AuxiliaryBasis literal(primary, "CC-PVDZ-RIFIT");
  const AuxiliaryBasis prepared(named, primary);
  const auto a = literal.View().bases.front();
  const auto b = fit.View().bases.front();
  EXPECT_EQ(a.exponents.data(), b.exponents.data());
  EXPECT_EQ(a.exponents.data(), prepared.View().bases.front().exponents.data());
  EXPECT_EQ(a.identity, b.identity);
  EXPECT_TRUE(std::ranges::equal(a.shells, b.shells));
  EXPECT_TRUE(std::ranges::equal(a.exponents, b.exponents));
  EXPECT_TRUE(std::ranges::equal(a.coefficients, b.coefficients));
  EXPECT_THROW((void)AuxiliaryBasis(primary, "missing"), BasisError);

  constexpr auto split = spec.BasisForAtom(1, "cc-pvtz");
  constexpr auto mixed = AuxiliaryBasis::Prepare(split);
  static_assert(mixed.slots == 2 &&
                mixed.compiled_bytes ==
                    FindBasis("cc-pvdz-rifit").CompiledBytes() +
                        FindBasis("cc-pvtz-jkfit").CompiledBytes());
  const auto molecule = split.Build();
  const AuxiliaryBasis direct(molecule);
  const AuxiliaryBasis bound(mixed, molecule);
  EXPECT_EQ(bound.View().electrons, molecule.View().electrons);
  EXPECT_EQ(bound.View().layout.counts, mixed.layout);
  ASSERT_EQ(direct.View().bases.size(), 2UZ);
  ASSERT_EQ(bound.View().bases.size(), 2UZ);
  for (auto i = 0UZ; i < 2; ++i) {
    const auto view = direct.View().bases[i];
    EXPECT_NE(view.Prepared(), nullptr);
    EXPECT_EQ(view.exponents.data(), bound.View().bases[i].exponents.data());
    EXPECT_EQ(view.identity, FindBasis(direct.Name(i)).Identity());
  }
  auto mismatched = mixed;
  std::swap(mismatched.bindings[0], mismatched.bindings[1]);
  EXPECT_THROW((void)AuxiliaryBasis(mismatched, molecule), BasisError);
  mismatched = mixed;
  ++mismatched.layout.max_l;
  EXPECT_THROW((void)AuxiliaryBasis(mismatched, molecule), ArrayError);
}

TEST(AuxiliaryBasis, AutoAux) {
  constexpr std::array shells{RadialShell{1, 0, 1, 1, 0, 0},
                              RadialShell{1, 1, 1, 1, 1, 0}};
  constexpr std::array exponents{0.25, 1.0};
  constexpr std::array unit{1.0};
  BasisView sp{shells, exponents, unit, {}};
  sp.identity = IdentifyBasis(sp);
  const AuxiliaryBasis generated(
      Mole::Create().Atom("H", 0, 0, 0).Basis(sp).Build());
  ASSERT_EQ(generated.Name(0), "autoaux");
  const auto view = generated.View().bases[0];
  constexpr std::array expected{2.916, 1.62, 0.9, 0.5, 2.5, 1.25, 2.0};
  ASSERT_EQ(view.shells.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(view.shells[i].l, i < 4 ? 0U : i < 6 ? 1U : 2U);
    EXPECT_NEAR(view.exponents[view.shells[i].exponent_offset], expected[i],
                1e-13);
  }
  // The compact primitive is part of one diffuse contraction. Using its
  // exponent directly for the upper bound would produce 13 shells.
  constexpr std::array contracted{RadialShell{1, 0, 2, 1, 0, 0}};
  constexpr std::array pair{1., 1000.}, coefficients{1., 0.1};
  BasisView s{contracted, pair, coefficients, {}};
  s.identity = IdentifyBasis(s);
  const auto mixed = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 1, 0, 0)
                         .Basis("cc-pvdz")
                         .BasisForAtom(1, s)
                         .Build();
  const AuxiliaryBasis aux(mixed, "AutoAux");
  EXPECT_EQ(aux.Name(0), "autoaux");
  ASSERT_EQ(aux.View().bases.size(), 2UZ);
  EXPECT_EQ(aux.View().bases[1].shells.size(), 7UZ);
}

#if defined(AUTOQC_USE_MD) && defined(AUTOQC_USE_LIBCINT)
TEST(AuxiliaryBasis, MDAndLibcint) {
  const auto primary = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("H", 0.1, 0.3, 0.6)
                           .Basis("cc-pvdz")
                           .Build();
  constexpr std::array shells{RadialShell{1, 0, 2, 1, 0, 0},
                              RadialShell{1, 1, 1, 1, 2, 2},
                              RadialShell{1, 2, 1, 1, 3, 2}};
  constexpr std::array exponents{0.25, 1., 0.55, 0.7};
  constexpr std::array coeff{0.3, 0.7, 1.};
  BasisView basis{shells, exponents, coeff, {}};
  basis.identity = IdentifyBasis(basis);
  const auto aux =
      Mole::Create().Atom("H", 0.23, 0.17, -0.33).Basis(basis).Build();
  const auto check = [&]<AoRepresentation rep>() {
    const auto m = aux.NumAOs(rep);
    const auto allocator = primary.GetAllocator();
    const auto limit = primary.MaxMemoryBytes();
    EXPECT_THROW(
        (void)MDDFWorkspace<rep>(primary.View(), aux.View(), allocator, 1),
        ArrayError);
    auto invalid = aux.View();
    invalid.layout.ao_loc[as<std::size_t>(rep)] = {};
    EXPECT_THROW(
        (void)MDDFWorkspace<rep>(primary.View(), invalid, allocator, limit),
        ArrayError);
    GtoDFWorkspace<rep> reference(primary.View(), aux.View(), allocator, limit);
    MDDFWorkspace<rep> md(primary.View(), aux.View(), allocator, limit);
    std::array<double, 1000> actual{}, expected{};
    md.MetricInto({actual, {m, m}});
    reference.MetricInto({expected, {m, m}});
    for (std::size_t i = 0; i < m * m; ++i) {
      ASSERT_NEAR(actual[i], expected[i], 1e-10);
    }
    const NDArray<double, 2> reversed(
        actual, {m, m}, {-as<std::ptrdiff_t>(m + 1), 1}, (m - 1) * (m + 1));
    reference.MetricInto(reversed);
    const auto starts = reference.AuxiliaryOffsets();
    for (auto p = 0UZ; p + 1 < starts.size(); ++p) {
      for (auto q = 0UZ; q + 1 < starts.size(); ++q) {
        const auto h = starts[p + 1] - starts[p], w = starts[q + 1] - starts[q];
        const NDArray<double, 2> block(expected, {h, w});
        reference.MetricShellInto(p, q, block);
        for (auto i = 0UZ; i < h; ++i) {
          for (auto j = 0UZ; j < w; ++j) {
            EXPECT_NEAR(block.At({i, j}),
                        reversed.At({starts[p] + i, starts[q] + j}), 1e-12);
          }
        }
      }
    }
    md.ReadPairPanelInto(3, {actual, {m, 87}});
    reference.ReadPairPanelInto(3, {expected, {m, 87}});
    for (std::size_t i = 0; i < m * 87; ++i) {
      ASSERT_NEAR(actual[i], expected[i], 1e-10);
    }
    if constexpr (rep == AoRepresentation::kSpherical) {
      reference.PrepareSpinor();
      std::array<std::complex<double>, 1600> value{}, target{};
      for (const bool small : {false, true}) {
        md.ReadSpinorPairPanelInto(3, {value, {m, 152}}, small);
        reference.ReadSpinorPairPanelInto(3, {target, {m, 152}}, small);
        for (std::size_t i = 0; i < m * 152; ++i) {
          ASSERT_NEAR(std::abs(value[i] - target[i]), 0., 1e-10)
              << "small=" << small << ", index=" << i;
        }
      }
    }
  };
  check.template operator()<AoRepresentation::kSpherical>();
  check.template operator()<AoRepresentation::kCartesian>();
}
#endif

}  // namespace autoqc
