"""Physics and scoring conventions independent of the production checkpoint."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pxd_md_world import LatentMDConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from paper_ablation import fc2, harmonic_run, optical_peak, score  # noqa: E402
from paper_reference import thermal_draws  # noqa: E402
from run_hyd81_300k_gpu_bench import verify_disjoint  # noqa: E402


def test_fc2_no_electronic_or_linear_term(anchor):
    h = torch.eye(anchor.tau.numel(), dtype=anchor.tau.dtype)
    d = torch.linspace(-0.1, 0.2, len(h), dtype=h.dtype).reshape_as(anchor.tau)
    e, f = fc2(anchor, h, d)
    torch.testing.assert_close(e, anchor.reference.energy + 0.5 * d.square().sum())
    torch.testing.assert_close(f, -d)
    run = harmonic_run(anchor, h, LatentMDConfig(steps=5, dt_fs=1.0), d, torch.zeros_like(d))
    assert run.n_oracle_calls == 0 and not run.scf_iters.any()
    torch.testing.assert_close(run.forces, anchor.tau - run.positions)


def test_mass_projected_optical_peak_ignores_translation():
    t = torch.arange(1001, dtype=torch.float64) / 1000
    v = torch.zeros(1001, 2, 3, dtype=t.dtype)
    v[:, :, 0] = (6 * torch.sin(2 * torch.pi * 9 * t))[:, None]
    v[:, 0, 0] += torch.cos(2 * torch.pi * 11.25 * t)
    v[:, 1, 0] -= 2 * torch.cos(2 * torch.pi * 11.25 * t)
    v[:, 0, 2] = 9 * torch.sin(2 * torch.pi * 13 * t)
    peak = optical_peak(v, torch.tensor([2, 1]), torch.tensor([12, 8]), (8, 14))
    assert peak["optical_peak_THz"] == pytest.approx(11.25, abs=0.001)
    assert max(peak["relative_power"]) == pytest.approx(1)


def test_ablation_errors_have_no_offset_correction():
    e = torch.tensor([0, 1], dtype=torch.float64)
    f = torch.zeros(2, 2, 3, dtype=torch.float64)
    ref = SimpleNamespace(potential_energies_eV=e, forces=f, z=[12, 8])
    x = f.clone()
    x[0, 1, 0] = -0.012
    metrics = score(e + 0.01, x, ref)
    assert metrics["energy_rmse_meV_atom"] == pytest.approx(5)
    assert metrics["force_rmse_meV_per_A"] == pytest.approx(12**0.5)
    assert metrics["force_mae_meV_per_A"] == pytest.approx(1)
    with pytest.raises(ValueError, match="frames"):
        score(e[:1], x, ref)


def test_training_distribution_and_leakage_guard(anchor):
    m = anchor.masses
    h = torch.eye(3 * len(m), dtype=m.dtype)
    u, temps = thermal_draws(h, m)
    assert len(u) == 60
    assert torch.equal(temps, m.new_tensor([300, 600, 900]).repeat_interleave(20))
    assert (u * m[:, None]).sum(1).abs().max() < 1e-10
    assert verify_disjoint(u, -u)["overlapping_frames"] == 0
    with pytest.raises(ValueError, match="overlap"):
        verify_disjoint(u, u[-1:])
