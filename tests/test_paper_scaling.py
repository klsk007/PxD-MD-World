"""Regression tests for symmetry reduction, break-even arithmetic and OOM handling."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxd_md_world import LatentMDConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import paper_scaling as scaling  # noqa: E402
from ambient_anchor import prepare_anchor  # noqa: E402
from paper_scaling import _oom, cubic_anchor, cubic_maps, mgo_supercell, speedups  # noqa: E402


@pytest.mark.parametrize("side", [2, 3, 4])
def test_mgo_supercell_maps(side):
    atoms = mgo_supercell(side)
    n = 8 * side**3
    assert len(atoms) == n
    atoms = atoms[np.random.default_rng(123).permutation(n)]
    atoms.positions[0] += atoms.cell[0]
    frac = atoms.get_scaled_positions(wrap=False)
    for site, targets, maps in cubic_maps(atoms):
        assert len(targets) == n // 2
        for axis, perm in enumerate(maps):
            assert np.array_equal(perm[:, site], targets)
            assert (atoms.numbers[perm] == atoms.numbers).all()
            assert (np.sort(perm, axis=1) == np.arange(n)).all()
            diff = frac[perm] - frac[targets, None, :] - np.roll(frac - frac[site], axis, axis=1)
            np.testing.assert_allclose(diff, np.rint(diff), rtol=0, atol=1e-6)
    atoms.positions[-1, 0] += 0.01
    with pytest.raises(ValueError, match="alternating"):
        list(cubic_maps(atoms))


def test_mgo_cubic_vs_translation_fd(oracle):
    atoms = mgo_supercell(1)
    anchor, audit = cubic_anchor(oracle, atoms)
    control, _, _ = prepare_anchor(oracle, atoms)
    assert anchor.n_oracle_calls == audit["n_oracle_calls"] == 5
    assert control.n_oracle_calls == 13
    torch.testing.assert_close(
        anchor.residual_hessian, control.residual_hessian, atol=1e-8, rtol=1e-7
    )


def test_break_even_and_oom(monkeypatch):
    result = speedups(4, 6, 2, 0.5)
    assert result["break_even_ps"] == 0.5
    assert result["rollout_speedup"] == 3
    assert result["inclusive_speedup"]["0.1"] == pytest.approx(1200 / 4400)
    assert result["inclusive_speedup"]["1"] == 1.5
    assert speedups(4, 2, 6, 0.5)["break_even_ps"] is None
    assert speedups(4, None, 2, 0.5)["inclusive_speedup"]["100"] is None
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 17 * 2**20)
    failure = _oom(torch.cuda.OutOfMemoryError("CUDA out of memory"), "rollout")
    assert failure["status"] == "oom" and failure["allocated_at_failure_peak_MiB"] == 17
    with pytest.raises(RuntimeError, match="SCF"):
        _oom(RuntimeError("SCF did not converge"), "rollout")


@pytest.mark.parametrize("latent", [False, True])
def test_rollout_timing_excludes_frame_zero(monkeypatch, latent):
    """Exercise frame-zero synchronization without the production GPU stack."""
    cfg = LatentMDConfig(steps=3, mode="xl_bomd")
    events = []
    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda name=name: events.append(name))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 5 * 2**20)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (35 * 2**20, 40 * 2**20))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 30 * 2**20)
    ticks = iter([1.0, 1.5, 2.25])
    monkeypatch.setattr(scaling, "perf_counter", lambda: next(ticks))
    oracle = SimpleNamespace(force_calls=0)

    def evaluate():
        if not latent:
            oracle.force_calls += 1
        events.append("eval")

    def run(evaluator, config):
        for _ in range(config.steps + 1):
            evaluator.evaluate() if latent else evaluator.extract_state()
        return SimpleNamespace(
            n_oracle_calls=0 if latent else config.steps + 1,
            n_reanchors=0,
            scf_iters=torch.ones(config.steps + 1),
            temperatures_K=[300],
        )

    oracle.extract_state = evaluate
    anchor = SimpleNamespace(evaluate=evaluate) if latent else None
    monkeypatch.setattr(
        scaling, "run_reference_oracle_md", lambda model, atoms, cfg, velocities: run(model, cfg)
    )
    monkeypatch.setattr(
        scaling,
        "LatentVariationalMD",
        lambda model, cfg: SimpleNamespace(run=lambda velocities: run(model, cfg)),
    )
    info = scaling._measure(oracle, [0] * 64, None, cfg, anchor=anchor)
    assert info["ms_per_step"] == 250
    assert info["ms_per_step_including_frame0"] == pytest.approx(1250 / 3)
    assert info["atom_steps_per_s"] == 256
    assert info["peak_MiB"] == 30
    assert info["n_oracle_calls"] == (0 if latent else 4)
    assert events[-7:] == [
        "reset_peak_memory_stats",
        "eval",
        "synchronize",
        "eval",
        "eval",
        "eval",
        "synchronize",
    ]
