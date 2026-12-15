"""Trajectory checks use the real frozen oracle and unwrapped periodic coordinates."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from ase import units
from ase.io import read

from pxd_md_world.integrator import (
    LatentMDConfig,
    LatentVariationalMD,
    compute_vdos,
    run_reference_oracle_md,
)
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from pxd_md_world.units import FS_TO_ASE_TIME, KB_EV_PER_K


def test_units_and_ase_round_trip(anchor, tmp_path):
    # ASE currently defaults to CODATA 2014, slightly different from the spec.
    assert FS_TO_ASE_TIME == pytest.approx(units.fs, rel=1e-8)
    assert ACCEL == pytest.approx(units.fs**2, rel=1e-8)
    assert KB_EV_PER_K == pytest.approx(units.kB, rel=4e-7)
    result = LatentVariationalMD(anchor).run(steps=2)
    frames = result.to_ase_trajectory()
    assert len(frames) == 3
    for i, frame in enumerate(frames):
        np.testing.assert_allclose(frame.get_masses(), anchor.masses)
        np.testing.assert_allclose(frame.get_velocities() * units.fs, result.velocities[i])
        assert frame.get_total_energy() == pytest.approx(result.total_energies_eV[i].item())
        assert frame.get_kinetic_energy() == pytest.approx(result.kinetic_energies_eV[i].item())
        assert frame.pbc.all()
    path = tmp_path / "frames.extxyz"
    result.save_extxyz(path)
    restored = read(path, index=":")
    assert len(restored) == 3
    np.testing.assert_allclose(restored[-1].positions, result.positions[-1], atol=1e-8)
    np.testing.assert_allclose(restored[-1].get_forces(), result.forces[-1], atol=1e-8)
    np.testing.assert_allclose(restored[-1].get_masses(), anchor.masses)


@pytest.mark.parametrize("mode", ["warm_scf", "xl_bomd"])
def test_nve_reversibility_energy_and_com(anchor, monkeypatch, mode):
    cfg = LatentMDConfig(steps=24, dt_fs=0.25, mode=mode, temperature_K=8, reanchor_radius=0.25)
    engine = LatentVariationalMD(anchor, cfg)

    def unexpected(*args, **kwargs):
        pytest.fail("An anchored NVE run rebuilt the graph or re-entered the oracle")

    monkeypatch.setattr(anchor.oracle, "extract_state", unexpected)
    monkeypatch.setattr(anchor.oracle.model.backbone, "forward", unexpected)
    monkeypatch.setattr("pxd_epc.graph.find_periodic_neighbors", unexpected)
    traj = engine.run()
    assert traj.n_reanchors == traj.n_oracle_calls == 0
    assert traj.positions.shape == traj.velocities.shape == (cfg.steps + 1, len(anchor.z), 3)
    assert traj.ms_per_step == traj.wall_time_ms / cfg.steps > 0
    assert traj.scf_iters.shape == traj.multipole_norms.shape == (cfg.steps + 1,)
    assert traj.multipole_norms.min() > 0
    assert not traj.positions.requires_grad
    torch.testing.assert_close(traj.positions[0], anchor.tau)
    assert (traj.total_energies_eV - traj.total_energies_eV[0]).abs().max() < 1e-6
    momentum = (traj.velocities * anchor.masses[:, None]).sum(1)
    assert momentum.abs().max() < 1e-13
    dof = 3 * (len(anchor.z) - 1)
    torch.testing.assert_close(
        traj.temperatures_K * (dof * KB_EV_PER_K / 2), traj.kinetic_energies_eV
    )
    backward = engine.run(-traj.velocities[-1], u0=traj.positions[-1] - anchor.tau)
    torch.testing.assert_close(backward.positions, traj.positions.flip(0), rtol=0, atol=1e-10)
    torch.testing.assert_close(backward.velocities, -traj.velocities.flip(0), rtol=0, atol=1e-10)


def test_reanchoring_matches_one_step_oracle_verlet(oracle, atoms, anchor):
    cfg = LatentMDConfig(steps=1, remove_com=False, mode="xl_bomd", reanchor_radius=1e-4)
    v = torch.full_like(anchor.tau, 0.01)
    calls = oracle.force_calls
    latent = LatentVariationalMD(anchor, cfg).run(v)
    assert latent.n_reanchors == 1
    assert latent.n_oracle_calls == oracle.force_calls - calls == anchor.n_oracle_calls
    reference = run_reference_oracle_md(oracle, atoms, cfg, v)
    assert reference.n_oracle_calls == 2
    # The switch of origins must preserve the half-step velocity, even for
    # nonzero net momentum. Check the accelerations in Å/fs² independently.
    a = reference.forces * units.fs**2 / anchor.masses[:, None]
    torch.testing.assert_close(
        latent.positions[1], anchor.tau + cfg.dt_fs * v + 0.5 * cfg.dt_fs**2 * a[0]
    )
    torch.testing.assert_close(latent.velocities[1], v + cfg.dt_fs * a.mean(0))
    torch.testing.assert_close(latent.velocities, reference.velocities, atol=1e-11, rtol=0)
    torch.testing.assert_close(latent.potential_energies_eV, reference.potential_energies_eV)
    np.testing.assert_allclose(atoms.positions, anchor.tau)
    np.testing.assert_allclose(atoms.get_masses(), anchor.masses)


def test_seeded_baoab_and_oracle_initialization(anchor, oracle, atoms):
    cfg = LatentMDConfig(steps=4, ensemble="nvt", seed=999, temperature_K=30.0, friction_inv_fs=0.4)
    engine = LatentVariationalMD(anchor, cfg)
    before = torch.random.get_rng_state()
    first, second = engine.run(), engine.run()
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.equal(first.velocities, second.velocities)
    reference = run_reference_oracle_md(oracle, atoms, replace(cfg, steps=0))
    assert torch.equal(first.velocities[0], reference.velocities[0])
    m = anchor.masses[:, None]
    assert (m * first.velocities).sum(1).abs().max() < 1e-13
    gen = torch.Generator().manual_seed(cfg.seed)
    sigma = (ACCEL * cfg.temperature_K * KB_EV_PER_K / m).sqrt()
    initial = sigma * torch.randn(anchor.tau.shape, generator=gen, dtype=m.dtype)
    bath = sigma * torch.randn(anchor.tau.shape, generator=gen, dtype=m.dtype)
    initial -= (m * initial).sum(0) / m.sum()
    bath -= (m * bath).sum(0) / m.sum()
    dt = cfg.dt_fs
    c = math.exp(-cfg.friction_inv_fs * dt)
    v_b = initial + 0.5 * dt * ACCEL * first.forces[0] / m
    v_o = c * v_b + math.sqrt(1 - c**2) * bath
    torch.testing.assert_close(first.positions[1], anchor.tau + 0.5 * dt * (v_b + v_o))
    torch.testing.assert_close(first.velocities[1], v_o + 0.5 * dt * ACCEL * first.forces[1] / m)


def test_vdos_matches_linear_vacf_and_peak_in_thz():
    t = torch.arange(128, dtype=torch.float64)
    v = torch.zeros((len(t), 2, 3), dtype=t.dtype)
    v[:, 0, 1] = (2 * math.pi * 4 * t / len(t)).cos()
    freq, power = compute_vdos(v, dt_fs=0.5)
    assert freq[power.argmax()] == 62.5
    assert power.min() >= 0
    corr = torch.stack([(v[k:] * v[: len(v) - k]).sum() for k in range(len(v))])
    even = torch.cat((corr, corr.new_zeros(1), corr[1:].flip(0)))
    torch.testing.assert_close(power, torch.fft.rfft(even).real / (len(v) * 2))
    _, flat = compute_vdos(torch.ones_like(v), dt_fs=1.0, remove_mean=True)
    assert not flat.any()


@pytest.mark.parametrize("remove_mean", [False, True])
def test_vdos_no_masses_is_bitwise_compatible(remove_mean):
    v = torch.randn((47, 4, 3), generator=torch.Generator().manual_seed(8))
    centered = v - v.mean(0) if remove_mean else v
    fft = torch.fft.rfft(centered, n=2 * len(v), dim=0)
    old = fft.abs().square().sum((1, 2)) / (len(v) * v.size(1))
    expected_freq = torch.fft.rfftfreq(2 * len(v), d=0.001, dtype=v.dtype)
    for kwargs in ({}, {"masses": None}, {"masses": np.ones(v.size(1))}):
        freq, power = compute_vdos(v, 1.0, remove_mean=remove_mean, **kwargs)
        assert torch.equal(freq, expected_freq)
        assert torch.equal(power, old)


def test_mass_weighted_vdos_parseval_normalization():
    v = torch.randn((57, 3, 3), dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    m = torch.tensor([1.5, 7, 13])
    _, power = compute_vdos(v, 0.5, masses=m, remove_mean=True)
    # Mirror the positive frequencies, counting DC and Nyquist once.
    mean_power = (power[0] + power[-1] + 2 * power[1:-1].sum()) / (2 * len(v))
    centered = v - v.mean(0)
    torch.testing.assert_close(mean_power, (centered.square().sum(2) * m).mean())
    assert power.min() >= 0


def test_vdos_diatomic_peak_weights():
    t = torch.arange(128, dtype=torch.float64)
    v = torch.zeros((len(t), 2, 3), dtype=t.dtype)
    v[:, 0, 0] = (2 * math.pi * 4 * t / len(t)).cos()
    v[:, 1, 2] = (2 * math.pi * 11 * t / len(t)).sin()
    masses = np.array([2.0, 8.0])
    _, power = compute_vdos(v, 1.0, masses=masses)
    # Integer periods give isolated lines at twice each index after zero-padding.
    assert power[22] / power[8] == pytest.approx(4.0)
    _, equal = compute_vdos(v / torch.from_numpy(masses[:, None]).sqrt(), 1.0, masses=masses)
    assert equal[22] / equal[8] == pytest.approx(1.0)


@pytest.mark.parametrize("masses", [[1], [[1], [2]], [1, 0], [2, -1], [1, np.inf], [np.nan, 1]])
def test_vdos_rejects_invalid_masses(masses):
    with pytest.raises(ValueError, match="masses"):
        compute_vdos(torch.ones((4, 2, 3)), 1.0, masses=np.array(masses))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": -1},
        {"dt_fs": float("inf")},
        {"friction_inv_fs": -1},
        {"temperature_K": float("nan")},
        {"ensemble": "npt"},
        {"reanchor_radius": -1},
        {"dissipative_order": 4},
        {"omega_sq": 2.0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        LatentMDConfig(**kwargs)
