// CASCI under different symmetry groups on N2 / sto-3g CAS(6e, 6o):
//   1. D2h + FixedSz         (SpatialFCI determinant STP)
//   2. D2h + FixedTotalSpin  (SpinCSFFCI spin-pure singlet 2S=0 & triplet 2S=2)
//   3. C1  + FixedSz         (unblocked determinant reference)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "ci/casci.hpp"
#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "scf/rhf.hpp"
#include "scf/symmetry.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"

int main() {
  using namespace autoqc;

  Runtime runtime;
  ExecutionContext ctx(runtime);

  using D2h = PointGroupTable<PointGroup::kD2h>;
  constexpr std::uint16_t kAg = D2h::kIdentity;
  constexpr std::uint16_t kB1u = 4;  // z-reflection odd irrep

  const auto mol = Mole::Create()
                       .Atom("N", 0.0, 0.0, -0.55)
                       .Atom("N", 0.0, 0.0, 0.55)
                       .Angstrom()
                       .Basis("sto-3g")
                       .MaxMemory(256)
                       .Build();
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  RHF rhf(mol);
  rhf.WithBackend(GtoBackend::kLibcint);
  const auto hf =
      Method<decltype(h), RhfWaveFunction, SymmetrySpec<D2h>>::Bind(h, rhf);
  const auto ref = hf.Run(ctx);

  // Symmetry-adapted MOs are grouped by irrep; sort by energy to pick
  // 1s/2s core (4 inactive) and 2p valence triple bond (6 active).
  std::array<std::size_t, 10> order{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::ranges::sort(order, [&](auto a, auto b) {
    return ref.Energies()[a] < ref.Energies()[b];
  });
  const std::span<const std::size_t> kInactive(order.data(), 4);
  const std::span<const std::size_t> kActive(order.data() + 4, 6);
  const auto all_irreps = ref.PointGroupState().Irreps(0);
  std::array<std::uint16_t, 4> frozen_irreps{};
  std::array<std::uint16_t, 6> active_irreps{};
  std::array<std::uint16_t, 8> spin_frozen{};
  std::array<std::uint16_t, 12> spin_active{};
  for (std::size_t i = 0; i < 4; ++i) {
    frozen_irreps[i] = spin_frozen[i] = spin_frozen[4 + i] =
        all_irreps[kInactive[i]];
  }
  for (std::size_t i = 0; i < 6; ++i) {
    active_irreps[i] = spin_active[i] = spin_active[6 + i] =
        all_irreps[kActive[i]];
  }

  const CASCI casci(hf, ref, CASCIOrbitals{kActive, kInactive});
  CILocalBackend backend{mol, ctx.MemoryLimit()};
  EigenSolverOptions eig{};
  eig.nroots = 1;

  casci.WithHamiltonian<SymmetrySpec<D2h>>(ctx, [&](auto h_ci) {
    // 1. D2h + FixedSz (determinant STP, Sz = 0 singlet ground state)
    const auto h_spatial = CISpatialHamiltonianView<double>::Restricted(h_ci);
    const auto det_solver =
        Method<decltype(h_spatial), SpatialFCI,
               SymmetrySpec<D2h, FixedSz>>::Bind(h_spatial, backend);
    auto det_ag =
        det_solver.PrepareSTP({3, {spin_active, kAg, spin_frozen}}, {}, &ctx);
    WithCISTPEigenstates(
        det_ag, backend, ctx, eig, [&](auto& op, auto, auto e, auto) {
          msg::println("D2h FixedSz  Ag  (dim={:3d}): E = {:.12f} Eh",
                       op.DistributedSpace().Dimension(), e[0]);
        });

    // 2. D2h + FixedTotalSpin (spin-adapted CSF: 1Sigma_g+ and 3Sigma_u+)
    const auto csf_solver =
        Method<decltype(h_ci), SpinCSFFCI,
               SymmetrySpec<D2h, FixedTotalSpin>>::Bind(h_ci, backend);
    constexpr CISTPOptions kCsfGraph{.csf_sigma = CISpinCSFSigma::kGraph};
    auto csf_s0 = csf_solver.PrepareSTP(
        {0, {active_irreps, kAg, frozen_irreps}}, kCsfGraph, &ctx);
    WithCISTPEigenstates(
        csf_s0, backend, ctx, eig, [&](auto& op, auto, auto e, auto) {
          msg::println("D2h CSF 2S=0 Ag  (dim={:3d}): E = {:.12f} Eh",
                       op.DistributedSpace().Dimension(), e[0]);
        });
    auto csf_t1 = csf_solver.PrepareSTP(
        {2, {active_irreps, kB1u, frozen_irreps}}, kCsfGraph, &ctx);
    WithCISTPEigenstates(
        csf_t1, backend, ctx, eig, [&](auto& op, auto, auto e, auto) {
          msg::println("D2h CSF 2S=2 B1u (dim={:3d}): E = {:.12f} Eh",
                       op.DistributedSpace().Dimension(), e[0]);
        });

    // 3. C1 + FixedSz (unblocked determinant space for comparison)
    const auto c1_solver =
        Method<decltype(h_spatial), SpatialFCI,
               SymmetrySpec<NoSymmetry::GroupType, FixedSz>>::Bind(h_spatial,
                                                                   backend);
    auto det_c1 = c1_solver.PrepareSTP({3, {}}, {}, &ctx);
    WithCISTPEigenstates(
        det_c1, backend, ctx, eig, [&](auto& op, auto, auto e, auto) {
          msg::println("C1  FixedSz      (dim={:3d}): E = {:.12f} Eh",
                       op.DistributedSpace().Dimension(), e[0]);
        });
  });

  ctx.Close();
  runtime.Shutdown();
}
