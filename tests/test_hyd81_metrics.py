"""Known trajectories separate test-frame errors from independent rollout drift."""

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from pxd_md_world import LatentMDResult

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from hyd81_metrics import nve_metrics, nvt_metrics  # noqa: E402


@pytest.fixture
def run():
    # The first H bridges two images of S at x=6 and x=9 in an unwrapped cell.
    pos = torch.tensor([[7.5, 0, 0], [0, 0, 0], [1.5, 1.5, 1.5]]).repeat(4, 1, 1)
    pos[:, 0, 0] += torch.tensor([0, 0.25, -0.25, 0])
    velocity = torch.zeros_like(pos)
    velocity[:, 0, 0] = torch.tensor([1, 0, -1, 0])
    return LatentMDResult(
        positions=pos,
        velocities=velocity,
        forces=torch.zeros_like(pos),
        potential_energies_eV=torch.zeros(4),
        kinetic_energies_eV=torch.ones(4),
        total_energies_eV=torch.ones(4),
        temperatures_K=torch.tensor([200.0, 400.0, 200.0, 400.0]),
        scf_iters=torch.tensor([12, 1, 2, 3]),
        multipole_norms=torch.tensor([1.0, 3.0, 1.0, 3.0]),
        n_oracle_calls=4,
        n_reanchors=0,
        wall_time_ms=30.0,
        dt_fs=0.5,
        z=torch.tensor([1, 16, 16]),
        masses=torch.tensor([1.0, 32.0, 32.0]),
        cell=3 * torch.eye(3),
    )


def test_nve_scores_oracle_frames_and_separate_rollouts(run):
    latent = replace(
        run,
        positions=run.positions.clone(),
        velocities=run.velocities.clone(),
        total_energies_eV=torch.tensor([1.0, 1.5, 1.25, 0.75]),
        n_oracle_calls=0,
        wall_time_ms=6.0,
    )
    latent.positions[-1, 0, 1] += 0.75
    latent.velocities[:, 0, 0] = torch.tensor([1, -1, 1, -1])
    energy, force = run.potential_energies_eV.clone(), run.forces.clone()
    energy[0] = -0.125
    force[-1, 0, 0] = 1.0
    scores = nve_metrics(
        {"oracle": run, "harmonic_taylor": latent}, {"harmonic_taylor": (energy, force)}
    )
    json.dumps(scores, allow_nan=False)
    ref, result = scores["oracle"], scores["harmonic_taylor"]
    assert ref["force_rmse_meV_per_A"] == ref["position_rmse_A"] == 0
    assert ref["peak_THz"] == result["peak_error_THz"] == 500
    assert ref["vdos_pearson"] == pytest.approx(1)
    assert result["peak_THz"] == 1000
    expected = np.corrcoef(ref["vdos_power"][1:], result["vdos_power"][1:])[0, 1]
    assert result["vdos_pearson"] == pytest.approx(expected)
    assert result["force_rmse_meV_per_A"] == pytest.approx(1000 / 6)
    assert result["force_mae_meV_per_A"] == pytest.approx(1000 / 36)
    assert result["energy_rmse_meV_per_atom"] == pytest.approx(125 / 6)
    assert result["position_rmse_A"] == pytest.approx(0.75 / 6)
    assert result["energy_drift_meV_per_atom"] == pytest.approx(-250 / 3)
    assert result["max_abs_drift_meV_per_atom"] == pytest.approx(500 / 3)
    assert result["speedup"] == 5
    assert result["ms_per_step"] == result["mean_scf_iters"] == 2


def test_nve_rejects_misaligned_frames(run):
    pair = (run.potential_energies_eV[:1], run.forces)
    with pytest.raises(ValueError, match="every oracle frame"):
        nve_metrics({"oracle": run, "test": run}, {"test": pair})
    with pytest.raises(ValueError, match="initial state"):
        nve_metrics({"oracle": run, "test": replace(run, velocities=-run.velocities)}, {})


def test_nvt_counts_both_periodic_bonds_and_unwrapped_msd(run):
    stats = nvt_metrics(run)
    json.dumps(stats, allow_nan=False)
    assert stats["temperature_mean_K"] == 300
    assert stats["temperature_std_K"] == 100
    assert stats["multipole_norm_mean"] == 2
    assert stats["multipole_norm_std"] == 1
    assert stats["max_H_displacement_A"] == 0.25
    assert stats["H_msd_A2"] == [0, 0.0625, 0.0625, 0]
    assert stats["H_msd_mean_A2"] == 0.03125
    assert stats["HS_bond_min_A"] == pytest.approx(1.25)
    assert stats["HS_bond_mean_A"] == pytest.approx(1.5)
    assert stats["HS_bond_max_A"] == pytest.approx(1.75)
    assert stats["HS_bond_std_A"] == pytest.approx(0.25 / math.sqrt(2))
    assert sum(stats["HS_bond_histogram"]["counts"]) == 8
