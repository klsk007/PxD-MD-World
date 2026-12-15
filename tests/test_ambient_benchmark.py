"""Exercise the production scoring conventions without loading the checkpoint."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pxd_md_world import LatentMDConfig, LatentVariationalMD

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from ambient_dynamics import initial_state, rmse, summarize  # noqa: E402
from run_ambient_nims_300k_bench import force_metrics  # noqa: E402


def test_cartesian_zero_shot_includes_reference_frame():
    reference = np.array([[[0, 0, 0]], [[1.0, 0, -1.0]]])
    predicted = reference.copy()
    predicted[0, 0, 0] += 0.003
    result = force_metrics(predicted, reference)
    assert result["frames"] == 2
    assert result["components"] == 6
    assert result["mae_meV_per_A"] == pytest.approx(0.5)
    assert result["rmse_meV_per_A"] == pytest.approx(3 / np.sqrt(6))
    assert result["frame_rmse_meV_per_A"] == pytest.approx([np.sqrt(3), 0])
    assert result["pearson_r"] == pytest.approx(
        np.corrcoef(predicted.ravel(), reference.ravel())[0, 1]
    )
    with pytest.raises(ValueError, match="matching"):
        force_metrics(predicted[:1], reference)
    with pytest.raises(ValueError, match="Unmatched"):
        rmse(torch.ones(2, 1, 3), torch.ones(1, 1, 3))


def test_thermal_coords_momenta_and_matched_drift_window(anchor):
    h = torch.eye(anchor.tau.numel(), dtype=anchor.tau.dtype)
    u, v, freq = initial_state(anchor, h)
    assert len(freq) == 3 * len(anchor.tau) - 3
    assert torch.all(freq > 0)
    for vector in (u, v):
        assert (anchor.masses[:, None] * vector).sum(0).abs().max() < 1e-11
    config = LatentMDConfig(steps=3, dt_fs=1.0, mode="xl_bomd")
    run = LatentVariationalMD(anchor, config).run(velocities=v, u0=u)
    assert run.n_oracle_calls == 0
    assert summarize(run)["initial_K"] == pytest.approx(300)
    run.total_energies_eV[:] = run.total_energies_eV.new_tensor([1, 1.018, 0.997, 0.970])
    matched = summarize(run, 2)
    assert "ms_per_step" not in matched
    assert matched["final_drift_meV_atom"] == pytest.approx(-1)
    assert matched["max_abs_drift_meV_atom"] == pytest.approx(6)
    assert summarize(run)["max_abs_drift_meV_atom"] == pytest.approx(10)
