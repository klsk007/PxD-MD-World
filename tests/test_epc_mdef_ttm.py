"""Electronic friction, fluctuation–dissipation and finite-reservoir energy exchange."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from pxd_epc.wannier_epw import HBAR_EV_S, WannierBasisSpec
from pxd_trans_jepa.oracle import FrozenPxDOracle

from pxd_md_world import (
    KB_EV_PER_K,
    ElectronicFriction,
    LatentEvaluation,
    LatentMDConfig,
    LatentVariationalMD,
    TTMConfig,
    build_isotropic_friction,
    build_latent_anchor,
    build_mode_friction,
    build_wannier_epc_friction,
    extract_fermi_dos_from_anchor,
    run_reference_oracle_md,
)
from pxd_md_world import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from pxd_md_world._wannier_friction import _fermi_surface_gram


def _check_friction(friction, masses):
    assert isinstance(friction, ElectronicFriction)
    torch.testing.assert_close(friction.masses, masses)
    n = len(masses)
    root_m = masses.sqrt().repeat_interleave(3)
    translation = torch.eye(3, dtype=masses.dtype).repeat(n, 1)
    for matrix in (friction.Lambda, friction.Gamma):
        assert matrix.shape == (3 * n, 3 * n) and torch.isfinite(matrix).all()
        assert torch.equal(matrix, matrix.T)
        assert torch.linalg.eigvalsh(matrix).min() >= -1e-13 * matrix.norm()
    assert (friction.Lambda @ translation).abs().max() <= 1e-13 * friction.Lambda.norm()
    assert (friction.Gamma @ (root_m[:, None] * translation)).abs().max() <= (
        1e-13 * friction.Gamma.norm()
    )
    assert (friction.evals >= 0).all() and (friction.evals == 0).sum() >= 3
    q = friction.evecs
    torch.testing.assert_close(q.T @ q, torch.eye(3 * n, dtype=masses.dtype), atol=1e-13, rtol=0)
    torch.testing.assert_close((q * friction.evals) @ q.T, friction.Gamma)
    torch.testing.assert_close(friction.Gamma * torch.outer(root_m, root_m), friction.Lambda)


def test_empirical_rates_and_coupling_units(anchor):
    m = anchor.masses
    rates = m.new_tensor([0.2, 0.02, 0.3])
    friction = build_isotropic_friction(m, rates)
    _check_friction(friction, m)

    def projector(vector):
        unit = vector / vector.norm()
        p = torch.eye(len(m), dtype=m.dtype) - torch.outer(unit, unit)
        return torch.kron(p, torch.eye(3, dtype=m.dtype))

    p = projector(m.sqrt())
    torch.testing.assert_close(friction.Gamma, p @ torch.diag(rates.repeat_interleave(3)) @ p)
    raw = torch.diag((m * rates).repeat_interleave(3))
    direct = ElectronicFriction.from_cartesian(m, raw)
    _check_friction(direct, m)
    cart = projector(torch.ones_like(m))
    torch.testing.assert_close(direct.Lambda, cart @ raw @ cart)

    # One cell with 3N-3 active degrees of freedom, G in eV/(fs K).
    rate = 0.0123
    g_cell = 3 * (len(m) - 1) * KB_EV_PER_K * rate
    g_si = g_cell * 1.602176634e-19 / (1e-15 * anchor.cell.det().abs().item() * 1e-30)
    for f in (
        build_isotropic_friction(m, G_ep_eV_per_fs_K=g_cell, dos_per_eV=4),
        build_isotropic_friction(anchor, G_ep_W_per_m3_K=g_si, dos_per_eV=4),
    ):
        _check_friction(f, m)
        torch.testing.assert_close(f.Gamma, rate * p)
        assert f.gamma_e_eV_per_K2 == pytest.approx(math.pi**2 / 3 * KB_EV_PER_K**2 * 4)


def test_rank_deficient_single_precision_friction():
    m = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    # Outer products stored in float32 can have tiny negative eigenvalues
    # when promoted to float64 for diagonalization.
    a = torch.randn(3, 3, 1, generator=torch.Generator().manual_seed(12), dtype=m.dtype)
    blocks = build_isotropic_friction(m, a @ a.mT)
    full = ElectronicFriction.from_cartesian(m, torch.outer(a.flatten(), a.flatten()))
    for f, rank in ((blocks, 3), (full, 1)):
        assert f.evals.dtype == m.dtype
        assert (f.evals >= 0).all() and f.evals.count_nonzero() == rank
        assert f.Lambda.reshape(9, 3, 3).sum(1).abs().max() < 1e-6


def test_mode_projection_including_scf_response(anchor):
    # Independently differentiate the *total* force at tau, including the live SCF response.
    m = anchor.masses
    zero = torch.zeros_like(anchor.tau)
    h = torch.autograd.functional.jacobian(
        lambda u: -anchor.evaluate(u, create_graph=True).forces, zero
    ).reshape(zero.numel(), -1)
    root_m = m.sqrt().repeat_interleave(3)
    w2, q = torch.linalg.eigh(ACCEL * h / torch.outer(root_m, root_m))
    linewidths = torch.linspace(0.01, 0.2, len(w2), dtype=m.dtype)
    f = build_mode_friction(anchor, linewidths)
    _check_friction(f, m)
    expected = (q * torch.where(w2.abs() < 1e-12, 0, linewidths)) @ q.T
    torch.testing.assert_close(f.Gamma, expected, rtol=1e-10, atol=1e-12)

    dos = 4.8
    f = build_mode_friction(anchor, lambda_modes=linewidths, dos_per_eV=dos)
    rates = 2 * math.pi * linewidths * (HBAR_EV_S * 1e15) * w2.clamp_min(0) * dos
    torch.testing.assert_close(f.Gamma, (q * rates) @ q.T, rtol=1e-10, atol=1e-12)


def test_cached_dos_without_oracle(anchor, monkeypatch):
    expected = anchor.oracle.model.dos_head(
        anchor.s_1_ref, anchor.coeff_ref, anchor.reference.k_tf, anchor.z
    )

    def unexpected(*args, **kwargs):
        pytest.fail("DOS extraction must use cached anchor features")

    monkeypatch.setattr(anchor.oracle, "extract_state", unexpected)
    monkeypatch.setattr(anchor.oracle.model.backbone, "forward", unexpected)
    assert extract_fermi_dos_from_anchor(anchor) == pytest.approx(expected.item())
    with pytest.raises(ValueError, match="wannier_head"):
        build_wannier_epc_friction(anchor)


def test_standalone_wannier_friction(atoms):
    oracle = FrozenPxDOracle.standalone(seed=42, enable_dos_head=False)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(518)
        head = oracle.model.base.attach_wannier_head(
            WannierBasisSpec({"H": (0,), "S": (0, 1)}), tb_cutoff=3.7, n_rbf=5, edge_hidden=16
        )
        # Upstream initializes several output projections to zero.
        for p in head.parameters():
            p.normal_(std=0.1)
        head.requires_grad_(False).eval()
    anchor = build_latent_anchor(oracle, atoms, hessian_method="autograd")
    with pytest.raises(ValueError, match="dos_head"):
        extract_fermi_dos_from_anchor(anchor)
    f = build_wannier_epc_friction(anchor, k_mesh=(2, 3, 1), nelect_wannier=8)
    _check_friction(f, anchor.masses)
    assert f.evals.max() > 0
    assert 0 < f.dos_per_eV < math.inf
    assert f.gamma_e_eV_per_K2 == pytest.approx(math.pi**2 / 3 * KB_EV_PER_K**2 * f.dos_per_eV)


def test_wannier_interband_normalization():
    # Two flat levels straddling E_F. The only vertex is an intercell hopping
    # with derivative exp(2 pi i k_x) eV/Å and its Hermitian conjugate.
    hr = torch.zeros(3, 2, 2, dtype=torch.float64)
    hr[0, 0, 0], hr[0, 1, 1] = -0.1, 0.1
    r = hr.new_tensor([[0, 0, 0], [1, 0, 0], [-1, 0, 0]])
    k = hr.new_tensor([[0, 0, 0], [0.25, 0, 0]])
    vertex = hr.new_tensor([1, 0, 0, -1, 0, 0])
    dh = torch.zeros(3, 6, 2, 2, dtype=torch.complex128)
    dh[1, :, 0, 1] = dh[2, :, 1, 0] = vertex
    matrix, dos = _fermi_surface_gram(hr, dh, r, hr.new_ones(3), k, 0, 0.2)
    delta = math.exp(-0.25) / (math.sqrt(math.pi) * 0.2)
    # Two spin channels, two interband transitions per k, one normalized k sum.
    scale = 4 * math.pi * HBAR_EV_S * 1e15 * ACCEL * delta**2
    assert dos == pytest.approx(4 * delta)
    torch.testing.assert_close(matrix, scale * torch.outer(vertex, vertex), rtol=1e-13, atol=0)


def test_seeded_isotropic_mdef_matches_scalar_baoab(anchor):
    cfg = LatentMDConfig(steps=6, ensemble="nvt", seed=42, friction_inv_fs=0.3)
    f = build_isotropic_friction(anchor, cfg.friction_inv_fs)
    nvt = LatentVariationalMD(anchor, cfg).run()
    mdef = LatentVariationalMD(anchor, replace(cfg, ensemble="mdef"), friction=f).run()
    torch.testing.assert_close(mdef.velocities, nvt.velocities, rtol=0, atol=1e-13)
    torch.testing.assert_close(mdef.positions, nvt.positions, rtol=0, atol=1e-13)
    assert (mdef.electronic_temperatures_K == cfg.temperature_K).all()
    for traj in (nvt, LatentVariationalMD(anchor).run(steps=0)):
        assert traj.electronic_temperatures_K is traj.electronic_energies_eV is None
        assert traj.laser_energies_eV is traj.epc_energy_transfer_eV is None


class _HarmonicCell:
    """Analytic anchor for long statistical runs. All internal modes have frequency omega."""

    def __init__(self, n, omega):
        self.masses = torch.linspace(1, 8, n, dtype=torch.float64)
        self.z = torch.ones(n, dtype=torch.long)
        self.tau = self.masses.new_zeros(n, 3)
        self.cell = 20 * torch.eye(3, dtype=self.masses.dtype)
        self.oracle = SimpleNamespace(force_calls=0)
        self.delta_coeff_ref = self.masses.new_zeros(1)
        self.k = self.masses[:, None] * omega**2 / ACCEL

    def evaluate(self, u, seed, *, residual):
        du = u - self.masses @ u / self.masses.sum()
        forces = -self.k * du
        return LatentEvaluation(-0.5 * (forces * du).sum(), forces, seed, 0, seed.sum())


def test_anisotropic_fdt_and_nonzero_com_momentum(monkeypatch):
    cell = _HarmonicCell(3, omega=0)
    m = cell.masses
    tensor = m.new_tensor([[1.3, 0.3, 0.2], [0.3, 2.0, 0.0], [0.2, 0, 0.8]])
    f = build_isotropic_friction(m, tensor * m.new_tensor([0.9, 1, 1.5])[:, None, None])
    _check_friction(f, m)

    def unexpected(*args, **kwargs):
        pytest.fail("The O-step must reuse the cached diagonalization")

    monkeypatch.setattr(torch.linalg, "eigh", unexpected)
    cfg = LatentMDConfig(
        steps=6000, dt_fs=0.8, ensemble="mdef", electronic_temperature_K=650, remove_com=False
    )
    v = LatentVariationalMD(cell, cfg, friction=f).run(torch.full_like(cell.tau, 0.01)).velocities
    momentum = (v * m[:, None]).sum(1)
    assert (momentum - momentum[0]).abs().max() < 1e-13

    # Independent of the boost, each active mass-weighted channel has unit scaled variance.
    active = f.evals > 0
    modal = (m.sqrt()[:, None] * v[100:]).flatten(1) @ f.evecs[:, active]
    modal /= math.sqrt(ACCEL * KB_EV_PER_K * cfg.electronic_temperature_K)
    covariance = modal.T @ modal / len(modal)
    lag_one = (modal[1:] * modal[:-1]).mean(0)
    torch.testing.assert_close(covariance, torch.eye(6, dtype=m.dtype), rtol=0, atol=0.09)
    torch.testing.assert_close(lag_one, (-cfg.dt_fs * f.evals[active]).exp(), rtol=0, atol=0.07)


def _check_ttm_balance(traj):
    # Undo the end kicks to measure the kinetic-energy changes across O alone.
    m = traj.masses[:, None]
    kick = 0.5 * traj.dt_fs * ACCEL * traj.forces / m
    before = (traj.velocities + kick)[:-1]
    after = (traj.velocities - kick)[1:]
    delta = (m * (after.square() - before.square())).sum((1, 2)) / (2 * ACCEL)
    el = traj.electronic_energies_eV
    laser = traj.laser_energies_eV
    transfer = traj.epc_energy_transfer_eV
    assert laser[0] == transfer[0] == 0
    torch.testing.assert_close(transfer.diff(), delta, rtol=0, atol=1e-13)
    torch.testing.assert_close(el - el[0], laser - transfer, rtol=0, atol=1e-12)
    coupled = traj.total_energies_eV + el - laser
    assert (coupled - coupled[0]).abs().max() < 3e-5 * coupled[0].abs()


def test_ttm_real_anchor_and_finite_reservoir(anchor):
    cfg = LatentMDConfig(steps=6, dt_fs=0.125, ensemble="ttm", mode="xl_bomd", temperature_K=50)
    f = build_isotropic_friction(anchor, 0.08, dos_per_eV=120)
    ttm = TTMConfig(initial_temperature_K=2000)
    traj = LatentVariationalMD(anchor, cfg, friction=f, ttm=ttm).run()
    assert traj.n_oracle_calls == 0
    _check_ttm_balance(traj)
    torch.testing.assert_close(
        traj.electronic_energies_eV,
        0.5 * f.gamma_e_eV_per_K2 * traj.electronic_temperatures_K.square(),
    )
    tiny = replace(ttm, gamma_e_eV_per_K2=1e-18)
    with pytest.raises(FloatingPointError, match="electronic energy"):
        LatentVariationalMD(anchor, cfg, friction=f, ttm=tiny).run(torch.zeros_like(anchor.tau))


def test_zero_friction_and_partial_pulse_on_oracle(oracle, atoms, anchor):
    # A pulse centered at t=0 deposits half its full energy after initialization.
    cfg = LatentMDConfig(steps=2, dt_fs=0.1, ensemble="ttm")
    ttm = TTMConfig(
        heat_capacity_model="constant",
        heat_capacity_eV_per_K=0.01,
        laser_energy_eV=2,
        laser_sigma_fs=0.01,
    )
    f = build_isotropic_friction(anchor, 0.0)
    traj = run_reference_oracle_md(oracle, atoms, cfg, friction=f, ttm=ttm)
    nve = run_reference_oracle_md(oracle, atoms, replace(cfg, ensemble="nve"))
    assert traj.n_oracle_calls == cfg.steps + 1
    torch.testing.assert_close(traj.velocities, nve.velocities, atol=1e-13, rtol=0)
    assert not traj.epc_energy_transfer_eV.any()
    assert traj.laser_energies_eV[-1] == pytest.approx(1)
    frame = traj.to_ase_trajectory()[-1]
    assert frame.info["electronic_energy_eV"] == pytest.approx(4)
    assert frame.info["electronic_temperature_K"] == pytest.approx(400)


def test_invalid_bath_inputs(anchor):
    cfg = LatentMDConfig(ensemble="mdef", steps=0)
    m = anchor.masses
    with pytest.raises(ValueError, match="friction"):
        LatentVariationalMD(anchor, cfg)
    with pytest.raises(ValueError, match="masses"):
        LatentVariationalMD(anchor, cfg, friction=build_isotropic_friction(m.flip(0), 0.1)).run()
    with pytest.raises(ValueError, match="nonnegative"):
        build_isotropic_friction(m, -0.1)
    with pytest.raises(ValueError, match="positive semidefinite"):
        build_isotropic_friction(m, -torch.eye(3).repeat(len(m), 1, 1))
    with pytest.raises(ValueError, match="capacity"):
        TTMConfig(heat_capacity_model="constant")
    with pytest.raises(ValueError, match="laser_sigma_fs"):
        TTMConfig(laser_energy_eV=1, laser_sigma_fs=0)
    with pytest.raises(ValueError, match="Sommerfeld"):
        LatentVariationalMD(
            anchor,
            replace(cfg, ensemble="ttm"),
            friction=build_isotropic_friction(m, 0.1),
            ttm=TTMConfig(),
        ).run()


@pytest.mark.parametrize("laser", [False, True], ids=["hot_electrons", "laser_pulse"])
def test_ttm_relaxation_and_energy_conservation(laser):
    cell = _HarmonicCell(48, omega=0.08)
    m = cell.masses[:, None]
    # Harmonic capacity C_i = (3N-3) k_B. Start at the potential minimum.
    ci = 3 * (len(m) - 1) * KB_EV_PER_K
    cfg = LatentMDConfig(
        steps=2000, dt_fs=0.125, ensemble="ttm", seed=17, temperature_K=300 if laser else 50
    )
    v = torch.randn(cell.tau.shape, dtype=m.dtype, generator=torch.Generator().manual_seed(33))
    v /= m.sqrt()
    v -= (v * m).sum(0) / m.sum()
    v *= (ci * cfg.temperature_K * ACCEL / (m * v.square()).sum()).sqrt()
    f = build_isotropic_friction(cell.masses, 0.08)
    if laser:
        ttm = TTMConfig(
            initial_temperature_K=300,
            heat_capacity_model="constant",
            heat_capacity_eV_per_K=2 * ci,
            laser_energy_eV=2000 * ci,
            laser_t0_fs=10,
            laser_sigma_fs=0.5,
        )
    else:
        ttm = TTMConfig(initial_temperature_K=2000, gamma_e_eV_per_K2=ci / 1000)
    traj = LatentVariationalMD(cell, cfg, friction=f, ttm=ttm).run(v)
    _check_ttm_balance(traj)
    te, ti = traj.electronic_temperatures_K, traj.temperatures_K
    assert te[0] == pytest.approx(ttm.initial_temperature_K)
    assert ti[0] == pytest.approx(cfg.temperature_K)
    if laser:
        # Constant electronic heat capacity and a pulse centered 20 sigma after t=0.
        torch.testing.assert_close(traj.electronic_energies_eV, 2 * ci * te)
        times = torch.arange(len(te), dtype=te.dtype) * cfg.dt_fs
        cdf = 0.5 * (1 + torch.erf((times - 10) / (math.sqrt(2) * 0.5)))
        torch.testing.assert_close(
            traj.laser_energies_eV, ttm.laser_energy_eV * cdf, atol=1e-12, rtol=0
        )
        assert te.max() > 1100 and 9 < times[te.argmax()] < 13
        assert traj.epc_energy_transfer_eV[-1] > traj.epc_energy_transfer_eV[te.argmax()]
        equilibrium = (0.5 * 300 + 2 * 300 + 2000) / 3
    else:
        assert not traj.laser_energies_eV.any()
        # Solve C_i T + gamma_e T^2/2 = C_i (50/2 + 2000).
        equilibrium = math.sqrt(1000**2 + 2000 * 2025) - 1000
    assert te[-1000:].mean() == pytest.approx(equilibrium, rel=0.07)
    assert ti[-1000:].mean() == pytest.approx(equilibrium, rel=0.07)
