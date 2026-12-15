"""Single-GPU MgO NVE scaling, called from run_paper_benchmarks.py.

Each method warms up separately. The step timer starts after force evaluation
at frame zero and ends after the integrator has synchronized and returned.
Peak allocated memory includes frame zero, the resident model and all output
tensors. The oracle measurement runs before building the latent anchor.
"""

import gc
import json
import socket
import traceback
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from time import perf_counter

if socket.gethostname().split(".")[0].startswith("login"):
    raise SystemExit("Requires a scheduled GPU node via jsub")

import numpy as np
import torch
from ambient_anchor import _audit
from ase.io import read
from pxd_epc.graph import build_crystal_graph
from run_hyd81_300k_gpu_bench import log, sha256, velocities

from pxd_md_world import LatentMDConfig, LatentVariationalMD, run_reference_oracle_md
from pxd_md_world.anchor import LatentMDAnchor, _evaluate, _project_asr
from pxd_md_world.latent_functional import AnchoredSCFFunctional

ROOT = Path(__file__).resolve().parents[1]
SIZES = (2, 3, 4)
DURATIONS_PS = (0.1, 1, 10, 50, 100)
MIB = 2**20


def mgo_supercell(side):
    """Repeat the conventional cell extracted from the fixed NIMS lattice."""
    name = "rocksalt-MgO"
    source = ROOT / f"data/nims_phonondb/{name}.extxyz"
    info = json.loads(
        (ROOT / "benchmarks/ambient_nims_300k_benchmark.json").read_text(encoding="utf-8")
    )["materials"][name]
    if sha256(source) != info["source_sha256"]:
        raise ValueError("NIMS MgO checksum mismatch")
    atoms = read(source, index=0)
    ref = info["anchor"]
    np.testing.assert_allclose(atoms.cell.array, ref["cell_A"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(atoms.positions, ref["positions_A"], rtol=0, atol=1e-6)
    if side == 2:
        return atoms.copy()
    unit = atoms[(atoms.get_scaled_positions(wrap=False) < 0.5 - 1e-7).all(1)]
    if len(unit) != 8:
        raise ValueError("Missing conventional MgO sites")
    unit.set_cell(atoms.cell.array / 2)
    return unit.repeat((side,) * 3)


def cubic_maps(atoms):
    """Maps taking each representative +x displacement to all equivalent ones.

    In half-lattice units rocksalt fills a simple cubic grid with alternating
    species. Integer lookup avoids a cubic-in-N distance search. Each map
    acts on all force receivers and rotates the Cartesian force components.
    """
    n = len(atoms)
    side = round(n ** (1 / 3))
    if (
        side**3 != n
        or side % 2
        or not atoms.pbc.all()
        or not np.allclose(atoms.cell.array, np.eye(3) * atoms.cell[0, 0], rtol=0, atol=1e-7)
    ):
        raise ValueError("Expected a cubic rocksalt supercell")
    scaled = atoms.get_scaled_positions(wrap=False)
    grid = side * (scaled - scaled[0])
    ijk = np.rint(grid).astype(np.int64) % side
    if not np.allclose(grid, np.rint(grid), rtol=0, atol=1e-6) or (
        len(np.unique(ijk, axis=0)) != n
        or set(atoms.numbers) != {8, 12}
        or not np.array_equal(ijk.sum(1) % 2 == 0, atoms.numbers == atoms.numbers[0])
    ):
        raise ValueError("Expected a complete alternating MgO lattice")
    lookup = np.empty((side,) * 3, dtype=np.int64)
    lookup[tuple(ijk.T)] = np.arange(n)
    for z in (12, 8):
        targets = np.flatnonzero(atoms.numbers == z)
        site = int(targets[0])
        maps = []
        for axis in range(3):
            rotated = np.roll(ijk - ijk[site], axis, axis=1)
            points = (rotated + ijk[targets, None, :]) % side
            maps.append(lookup[tuple(points.transpose(2, 0, 1))])
        yield site, targets, maps


def cubic_anchor(oracle, atoms, step=0.003):
    """Central FD of the difference of full and live forces, as in ambient_anchor."""
    before = oracle.force_calls
    graph = build_crystal_graph(atoms, oracle.cutoff, oracle.device, oracle.dtype)
    ref = oracle.extract_state(graph)
    ref = replace(ref, masses=ref.pos.new_tensor(atoms.get_masses()))
    scf = AnchoredSCFFunctional(oracle, ref, graph.cell_shifts)
    live = _evaluate(scf, torch.zeros_like(ref.pos), ref.delta_coeff_scf, False)
    f0 = ref.forces - live.forces

    def residual_force(u):
        full = oracle.extract_state(ref.graph_at(ref.pos + u)).forces
        return full.double() - _evaluate(scf, u, ref.delta_coeff_scf, False).forces.double()

    n = len(atoms)
    columns = torch.empty((n, 3, n, 3), dtype=torch.float64, device=ref.pos.device)
    representatives = []
    for site, targets, maps in cubic_maps(atoms):
        representatives.append(site)
        u = torch.zeros_like(ref.pos)
        u[site, 0] = step
        response = (residual_force(-u) - residual_force(u)) / (2 * step)
        to = torch.as_tensor(targets[:, None], device=columns.device)
        for axis, permutation in enumerate(maps):
            images = torch.as_tensor(permutation, device=columns.device)
            columns[images, :, to, axis] = response.roll(axis, dims=1)
    raw = columns.reshape(3 * n, 3 * n)
    hessian = _project_asr(raw).to(ref.pos)
    calls = oracle.force_calls - before
    if calls != 5:
        raise RuntimeError("Expected 1 reference and 2 signed pairs")
    anchor = LatentMDAnchor(
        oracle, ref, scf, ref.energy - live.energy, f0 - f0.mean(0), hessian, "fd", step, calls
    )
    return anchor, dict(
        n_oracle_calls=calls,
        representatives=representatives,
        fd_step_A=step,
        n_irreducible_displacements=2,
        n_translations=n // 2,
        hessian_method="central FD, cyclic axis rotations and fcc translations",
        residual=_audit(hessian, raw),
    )


def speedups(setup_s, oracle_ms, latent_ms, dt_fs):
    """Continuous break-even point and projections for a single fixed anchor."""
    out = dict(
        rollout_speedup=None,
        break_even_ps=None,
        inclusive_speedup={str(t): None for t in DURATIONS_PS},
    )
    if oracle_ms is None or latent_ms is None:
        return out
    out["rollout_speedup"] = oracle_ms / latent_ms
    if oracle_ms > latent_ms:
        out["break_even_ps"] = setup_s * dt_fs / (oracle_ms - latent_ms)
    for t in DURATIONS_PS:
        steps = 1000 * t / dt_fs
        out["inclusive_speedup"][str(t)] = steps * oracle_ms / (1000 * setup_s + steps * latent_ms)
    return out


class _StepClock:
    """Pass through each call and mark the end of frame-zero force evaluation."""

    def __init__(self, model):
        self.model = model
        self.start = None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _mark(self, result):
        if self.start is None:
            torch.cuda.synchronize()
            self.start = perf_counter()
        return result

    def extract_state(self, *args, **kwargs):
        return self._mark(self.model.extract_state(*args, **kwargs))

    def evaluate(self, *args, **kwargs):
        return self._mark(self.model.evaluate(*args, **kwargs))


def _reset():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _oom(exc, phase):
    if (
        not isinstance(exc, torch.cuda.OutOfMemoryError)
        and "cuda out of memory" not in str(exc).lower()
    ):
        raise exc
    info = dict(
        status="oom",
        phase=phase,
        error=str(exc),
        traceback="".join(traceback.format_tb(exc.__traceback__)),
        allocated_at_failure_peak_MiB=torch.cuda.max_memory_allocated() / MIB,
    )
    log("CUDA OOM", phase, info)
    return info


def _setup(oracle, atoms):
    failures = []
    calls = oracle.force_calls
    start = perf_counter()
    for offload in (False, True):
        _reset()
        if not offload:
            start = perf_counter()
        try:
            context = torch.autograd.graph.save_on_cpu() if offload else nullcontext()
            with context:
                anchor, info = cubic_anchor(oracle, atoms)
            torch.cuda.synchronize()
            info.update(
                status="ok",
                setup_s=perf_counter() - start,
                saved_tensors_on_cpu=offload,
                peak_MiB=torch.cuda.max_memory_allocated() / MIB,
                attempts=failures,
                total_calls_with_retries=oracle.force_calls - calls,
            )
            return anchor, info
        except RuntimeError as exc:
            failures.append(_oom(exc, "anchor_cpu_offload" if offload else "anchor"))
    return None, dict(
        status="oom", setup_s=None, attempts=failures, n_oracle_calls=oracle.force_calls - calls
    )


def _measure(oracle, atoms, v, cfg, *, anchor=None):
    """NVE with identical starting velocities. Distinguish warmup vs timed OOM."""
    latent = anchor is not None
    model = anchor if latent else oracle

    def run(evaluator, config):
        if latent:
            return LatentVariationalMD(evaluator, config).run(velocities=v)
        return run_reference_oracle_md(evaluator, atoms, config, velocities=v)

    _reset()
    phase = "warmup"
    before = oracle.force_calls
    result = dict(
        steps=cfg.steps, warmup_steps=2, ms_per_step=None, peak_MiB=None, atom_steps_per_s=None
    )
    free, total = torch.cuda.mem_get_info()
    result.update(free_before_warmup_MiB=free / MIB, device_total_MiB=total / MIB)
    try:
        run(model, replace(cfg, steps=result["warmup_steps"]))
        result["warmup_oracle_calls"] = oracle.force_calls - before
        torch.cuda.synchronize()
        phase = "rollout"
        before = oracle.force_calls
        clock = _StepClock(model)
        torch.cuda.reset_peak_memory_stats()
        result["baseline_MiB"] = torch.cuda.memory_allocated() / MIB
        start = perf_counter()
        trajectory = run(clock, cfg)
        torch.cuda.synchronize()
        end = perf_counter()
        peak = torch.cuda.max_memory_allocated() / MIB
        expected = 0 if latent else cfg.steps + 1
        if oracle.force_calls - before != expected or trajectory.n_oracle_calls != expected:
            raise RuntimeError("Unexpected rollout oracle count")
        ms = 1000 * (end - clock.start) / cfg.steps
        result.update(
            status="ok",
            ms_per_step=ms,
            atom_steps_per_s=len(atoms) * 1000 / ms,
            peak_MiB=peak,
            n_oracle_calls=expected,
            n_reanchors=trajectory.n_reanchors,
            ms_per_step_including_frame0=1000 * (end - start) / cfg.steps,
            mean_scf_iters=float(trajectory.scf_iters[1:].double().mean()),
            initial_K=float(trajectory.temperatures_K[0]),
        )
    except RuntimeError as exc:
        result.update(_oom(exc, phase), n_oracle_calls=oracle.force_calls - before)
    return result


def _run_size(oracle, side):
    atoms = mgo_supercell(side)
    cfg = LatentMDConfig(steps=20, dt_fs=1.0, mode="xl_bomd", seed=2026, temperature_K=300)
    v = velocities(torch.as_tensor(atoms.get_masses(), device=oracle.device, dtype=oracle.dtype))
    log("Scaling MgO", len(atoms))
    full = _measure(oracle, atoms, v, cfg)
    log("Oracle", full)
    anchor, info = _setup(oracle, atoms)
    if anchor is None:
        latent = dict(
            status="anchor_unavailable",
            ms_per_step=None,
            peak_MiB=None,
            atom_steps_per_s=None,
            n_oracle_calls=0,
            steps=0,
        )
    else:
        if side == 2:
            path = ROOT / "outputs/rocksalt-MgO_ambient_nve.npz"
            with np.load(path) as archive:
                ref = archive["residual_hessian"].astype(np.float64)
            delta = anchor.residual_hessian.cpu().numpy() - ref
            info["relative_error_vs_translation_fd"] = float(
                np.linalg.norm(delta) / np.linalg.norm(ref)
            )
        log("Anchor", info)
        latent = _measure(oracle, atoms, v, replace(cfg, steps=100), anchor=anchor)
    log("Latent", latent)
    return dict(
        n_atoms=len(atoms),
        conventional_repeats=side,
        cell_A=atoms.cell.array.tolist(),
        status="ok" if full["status"] == latent["status"] == "ok" else "oom",
        dt_fs=cfg.dt_fs,
        seed=cfg.seed,
        temperature_K=cfg.temperature_K,
        mode=cfg.mode,
        timing="post-initial-force to synchronized NVE return; peak allocation includes frame 0",
        anchor=info,
        oracle=full,
        latent=latent,
        **speedups(info["setup_s"], full["ms_per_step"], latent["ms_per_step"], cfg.dt_fs),
    )


def run_scaling(oracle, results, save):
    if not socket.gethostname().split(".")[0].startswith("node") or oracle.device.type != "cuda":
        raise RuntimeError("Run on a scheduled GPU node")
    for side in SIZES:
        if any(row["n_atoms"] == 8 * side**3 for row in results):
            continue
        results.append(_run_size(oracle, side))
        save()
    _reset()
