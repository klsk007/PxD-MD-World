"""Exercise production preparation and leakage checks without the private GPU stack."""

import sys
from pathlib import Path

import pytest
import torch

from pxd_md_world import EV_PER_AMU_A2_TO_A_PER_FS2, KB_EV_PER_K

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from run_hyd81_300k_gpu_bench import (  # noqa: E402
    full_hessian,
    h3s,
    modes,
    thermal_samples,
    velocities,
    verify_disjoint,
)


def test_nve_matched_temperature_and_com():
    masses = torch.tensor(h3s(3.0).get_masses(), dtype=torch.float32)
    v = velocities(masses)
    assert torch.equal(v, velocities(masses))
    assert torch.allclose((v * masses[:, None]).sum(0), torch.zeros(3), atol=1e-7)
    temp = (v.square() * masses[:, None]).sum() / (21 * KB_EV_PER_K * EV_PER_AMU_A2_TO_A_PER_FS2)
    assert float(temp) == pytest.approx(300.0, abs=1e-4)


def test_fd_sign_translation_projection_and_thermal_ensemble():
    masses = torch.tensor(h3s(3.0).get_masses())
    step = 0.001
    x = torch.zeros(8, 3)
    samples = [(x, x)]
    for col in torch.eye(24):
        for sign in (-1, 1):
            displacement = sign * step * col.view(8, 3)
            samples.append((displacement, -2 * displacement))
    hessian, asym = full_hessian(samples, step)
    assert asym == 0
    assert torch.linalg.matrix_rank(hessian) == 21
    values, vectors = modes(hessian, masses)
    assert len(values) == 21
    with pytest.raises(RuntimeError, match="Unstable"):
        modes(-hessian, masses)
    frames = thermal_samples(values, vectors, masses, n=4000)
    assert torch.equal(frames, thermal_samples(values, -vectors, masses, n=4000))
    assert (frames * masses[None, :, None]).sum(1).abs().max() < 1e-12
    # With unequal masses, zero COM need not imply zero arithmetic mean.
    u = frames.flatten(1)
    mean_potential = 0.5 * ((u @ hessian) * u).sum(1).mean()
    assert float(mean_potential) == pytest.approx(0.5 * 21 * KB_EV_PER_K * 300, rel=0.025)


def test_split_checks_each_pair_and_rejects_duplicate_labels():
    train = torch.arange(50.0).view(-1, 1, 1).expand(-1, 8, 3)
    test = torch.full((1001, 8, 3), 53.0)
    assert verify_disjoint(train, test)["min_cartesian_rms_A"] == pytest.approx(4.0)
    test[-1] = train[30]
    with pytest.raises(ValueError, match="overlap"):
        verify_disjoint(train, test)
    with pytest.raises(ValueError, match="Duplicate"):
        verify_disjoint(train[[2, 2]], test)


def test_cached_baoab_matches_fixed_anchor_inside_radius(anchor):
    from run_hyd81_reanchored_nvt import adaptive_rollout

    from pxd_md_world import LatentMDConfig, LatentVariationalMD

    cfg = LatentMDConfig(steps=4, ensemble="nvt", mode="xl_bomd", seed=2027, reanchor_radius=0.35)
    v = velocities(anchor.masses)
    test, events = adaptive_rollout(anchor, cfg, None, v)
    reference = LatentVariationalMD(anchor, cfg).run(v)
    assert events == []
    for name in ("forces", "positions", "velocities", "multipole_norms", "scf_iters"):
        assert torch.equal(getattr(test, name), getattr(reference, name))


def test_cache_restores_equilibrium_without_moving_nuclei(anchor, monkeypatch):
    import run_hyd81_reanchored_nvt as driver

    from pxd_md_world import LatentMDConfig

    def prescribed_path(oracle, cfg, evaluate, v, **kwargs):
        results = []
        for distance in (0, 0.36, 0.34, 0.29, 0.22):
            u = torch.zeros_like(anchor.tau)
            u[0, 0] = distance
            state = evaluate(u)
            assert torch.equal(state.positions, anchor.tau + u)
            assert torch.equal(state.u, u)
            results.append(state)
        return results

    monkeypatch.setattr(driver, "_integrate", prescribed_path)
    cfg = LatentMDConfig(ensemble="nvt", mode="xl_bomd", reanchor_radius=0.35)
    before = anchor.oracle.force_calls
    run, events = driver.adaptive_rollout(anchor, cfg, None, None)
    assert [(e["step"], e["action"]) for e in events] == [(1, "rebuild"), (3, "restore")]
    assert anchor.oracle.force_calls - before == 1 + 6 * len(anchor.tau)
    assert sum(x.reanchored for x in run) == 1
    torch.testing.assert_close(run[3].forces, anchor.evaluate(run[3].u).forces)
