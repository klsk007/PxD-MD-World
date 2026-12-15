"""Reproducible fixed-cell NVE comparison of a full oracle and two SCF seeds."""

from __future__ import annotations

import argparse
import json
import math
import platform
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import ase
import torch
from ase import Atoms
from pxd_trans_jepa.oracle import FrozenPxDOracle

from . import (
    LatentMDConfig,
    LatentMDResult,
    LatentVariationalMD,
    __version__,
    build_latent_anchor,
    compute_vdos,
    run_reference_oracle_md,
)


def _crystal(name: str) -> tuple[Atoms, torch.Tensor, float]:
    # The untrained model has saddle points at these high-symmetry cells.
    # Excite one stable symmetry sector without constraining subsequent motion.
    if name == "H3S":
        atoms = Atoms(
            "S2H6",
            scaled_positions=[
                [0, 0, 0],
                [0.5, 0.5, 0.5],
                [0.5, 0, 0],
                [0, 0.5, 0],
                [0, 0, 0.5],
                [0.5, 0.5, 0],
                [0, 0.5, 0.5],
                [0.5, 0, 0.5],
            ],
            cell=[3.10] * 3,
            pbc=True,
        )
        v = torch.zeros((8, 3), dtype=torch.float64)
        v[:, 0] = 0.001 * v.new_tensor([0, 0, 0, 1, -1, -1, 0, 1])
        return atoms, v, 0.5

    a, c = 3.086, 3.524
    atoms = Atoms(
        "MgB2",
        scaled_positions=[[0, 0, 0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]],
        cell=[[a, 0, 0], [-a / 2, math.sqrt(3) * a / 2, 0], [0, 0, c]],
        pbc=True,
    ).repeat((1, 1, 2))
    v = torch.zeros((6, 3), dtype=torch.float64)
    v[:, 2] = 0.0002 * v.new_tensor([0, 1, -1, 0, 1, -1])
    return atoms, v, 2.0


def _metrics(run: LatentMDResult, full: LatentMDResult) -> dict:
    freq, power = compute_vdos(run.velocities, run.dt_fs)
    _, target = compute_vdos(full.velocities, full.dt_fs)
    # Compare the same non-DC bins, without any frequency alignment.
    spectra = torch.stack((power[1:], target[1:]))
    if not torch.all(spectra.std(dim=1) > 0):
        raise ValueError("VDOS correlation requires two nonconstant spectra")
    corr = torch.corrcoef(spectra)[0, 1]
    peak, oracle_peak = freq[1:][spectra.argmax(dim=1)]
    total = run.total_energies_eV
    drift = (total - total[0]) * (1000 / len(run.z))
    return {
        "n_oracle_calls": run.n_oracle_calls,
        "n_reanchors": run.n_reanchors,
        "wall_time_ms": run.wall_time_ms,
        "ms_per_step": run.ms_per_step,
        "speedup": full.ms_per_step / run.ms_per_step,
        "energy_drift_meV_per_atom": drift[-1].item(),
        "max_abs_drift_meV_per_atom": drift.abs().max().item(),
        "vdos_pearson": corr.item(),
        "peak_THz": peak.item(),
        "peak_error_THz": (peak - oracle_peak).abs().item(),
        "mean_scf_iters": run.scf_iters[1:].double().mean().item(),
        "max_displacement_A": (run.positions - run.positions[0]).norm(dim=2).max().item(),
        "position_rmse_A": (run.positions - full.positions).square().mean().sqrt().item(),
    }


def _compare(oracle: FrozenPxDOracle, name: str, args: argparse.Namespace) -> dict:
    atoms, velocities, dt = _crystal(name)
    config = LatentMDConfig(
        steps=args.steps,
        dt_fs=dt if args.dt_fs is None else args.dt_fs,
        seed=args.seed,
        dissipative_order=args.dissipative_order,
        omega_sq=args.omega_sq,
    )
    print(f"{name}: constructing {args.hessian_method} anchor", flush=True)
    start = perf_counter()
    anchor = build_latent_anchor(
        oracle, atoms, hessian_method=args.hessian_method, fd_step=args.fd_step
    )
    setup_ms = 1000 * (perf_counter() - start)
    print(f"{name}: full oracle, {args.steps} steps (anchor {setup_ms / 1000:.1f} s)", flush=True)
    full = run_reference_oracle_md(oracle, atoms, config, velocities)
    result = {
        "n_atoms": len(atoms),
        "dt_fs": config.dt_fs,
        "initial_velocities_A_per_fs": velocities.tolist(),
        "cell_A": atoms.cell.array.tolist(),
        "anchor": {
            "n_oracle_calls": anchor.n_oracle_calls,
            "wall_time_ms": setup_ms,
        },
        "oracle": _metrics(full, full),
    }
    for mode in ("warm_scf", "xl_bomd"):
        print(f"{name}: {mode}", flush=True)
        run = LatentVariationalMD(anchor, replace(config, mode=mode)).run(velocities)
        if run.n_oracle_calls or run.n_reanchors:
            raise RuntimeError("Unexpected oracle call during fixed-anchor rollout")
        metrics = _metrics(run, full)
        metrics["speedup_including_setup"] = full.wall_time_ms / (setup_ms + run.wall_time_ms)
        result[mode] = metrics
        print(f"  {metrics['speedup']:.2f}x rollout, r={metrics['vdos_pearson']:.8f}", flush=True)
    return result


def main(
    argv: list[str] | None = None,
    *,
    default_output: Path = Path("benchmarks/latent_md_benchmark.json"),
) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--checkpoint", type=Path, help="Upstream PxD-SCF checkpoint")
    parser.add_argument("--eqv3-checkpoint", type=Path, help="Matching OMat-G weights for Hyd81")
    parser.add_argument("--eden-yaml-path", type=Path, help="Matching EdenGNN YAML for Hyd81")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        help="Default to the checkpoint precision, or float64 for standalone",
    )
    parser.add_argument("--threads", type=int, default=4, help="Torch intra-op CPU threads")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--dt-fs", type=float, help="Override H3S 0.5 fs and MgB2 2 fs")
    parser.add_argument("--system", choices=("H3S", "MgB2", "both"), default="both")
    parser.add_argument("--hessian-method", choices=("fd", "autograd"), default="fd")
    parser.add_argument(
        "--fd-step", type=float, help="Centered offset in Å (1e-4 for float64, 1e-3 for float32)"
    )
    parser.add_argument("--omega-sq", type=float, default=1.8)
    parser.add_argument("--dissipative-order", type=int, choices=(0, 3, 5), default=0)
    args = parser.parse_args(argv)
    if args.steps < 2 or args.threads < 1:
        parser.error("Use at least two time steps and one CPU thread")
    if not args.checkpoint and (args.eqv3_checkpoint or args.eden_yaml_path):
        parser.error("External model assets require --checkpoint")

    dtype = {"float32": torch.float32, "float64": torch.float64}.get(args.dtype)
    torch.set_num_threads(args.threads)
    if args.checkpoint:
        oracle = FrozenPxDOracle.from_checkpoint(
            args.checkpoint,
            eqv3_checkpoint=args.eqv3_checkpoint,
            eden_yaml_path=args.eden_yaml_path,
            device=args.device,
            dtype=dtype,
        )
    else:
        oracle = FrozenPxDOracle.standalone(
            seed=args.seed, dtype=dtype or torch.float64, device=args.device
        )
    if args.fd_step is None:
        args.fd_step = 1e-4 if oracle.dtype == torch.float64 else 1e-3
    systems = ("H3S", "MgB2") if args.system == "both" else (args.system,)
    report = {
        "version": __version__,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ase": ase.__version__,
            "platform": platform.platform(),
            "device": str(oracle.device),
            "threads": torch.get_num_threads(),
            "dtype": str(oracle.dtype),
        },
        "model": str(args.checkpoint) if args.checkpoint else "standalone",
        "seed": args.seed,
        "steps": args.steps,
        "ensemble": "nve",
        "initialization": "selected mode, unconstrained propagation",
        "hessian_method": args.hessian_method,
        "fd_step_A": args.fd_step,
        "omega_sq": args.omega_sq,
        "dissipative_order": args.dissipative_order,
        "systems": {name: _compare(oracle, name, args) for name in systems},
    }
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
