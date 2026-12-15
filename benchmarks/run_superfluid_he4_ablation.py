"""Milestone 2.5. Run once on an allocated L40 or use --fast-cpu in scratch."""

import argparse
import hashlib
import json
import os
import socket
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
STEM = "superfluid_he4_ablation"
M2 = ROOT / "benchmarks/superfluid_he4_cslwm_benchmark.json"
CHECKPOINTS = ROOT / "outputs/superfluid_he4_models"
V1 = "v1_baseline_cslwm"
A, B, C = "A_more_data_dt15", "B_more_data_dt8", "C_more_data_96_dt8"
sys.path[:0] = [
    str(ROOT / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    sources = [
        Path(__file__).resolve(),
        *ROOT.glob("benchmarks/ablation_*.py"),
        *ROOT.glob("benchmarks/he4_*.py"),
        *ROOT.glob("src/pxd_md_world/superfluid/*.py"),
        ROOT / "src/pxd_md_world/units.py",
        M2,
        ROOT / "benchmarks/superfluid_he4_snapshots.npz",
        CHECKPOINTS / "he4_2d.pt",
        CHECKPOINTS / "he4_3d.pt",
    ]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(sources)}


def load_v1(milestone, fast, device):
    import torch
    from pxd_md_world.superfluid import (
        LatentHamiltonian,
        UnitarySymplecticIntegrator,
        UVComplexAutoencoder,
    )

    cfg = milestone["training"]["2d"]
    ae = UVComplexAutoencoder(
        (48, 48) if fast else tuple(cfg["fine_shape"]), depth=1, device=device
    )
    h = LatentHamiltonian(
        ae.coarse_shape,
        cfg["dx_lat_A"],
        init_mode="uncalibrated",
        pair_depth=cfg["pair_depth"],
        pair_distance=cfg["pair_distance"],
        device=device,
    )
    ae_state, step_state, _ = torch.load(
        CHECKPOINTS / "he4_2d.pt", map_location=device, weights_only=True
    )
    ae.load_state_dict(ae_state)
    step = UnitarySymplecticIntegrator(h)
    if fast:
        # Grid-dependent buffers are recomputed for the reduced box only in smoke mode.
        step_state = {k: step_state[k] for k, _ in step.named_parameters()}
    step.load_state_dict(step_state, strict=not fast)
    for module, name in ((ae, "ae_parameters"), (h, "parameters")):
        module.requires_grad_(False).eval()
        for k, w in module.named_parameters():
            if not torch.equal(w, w.new_tensor(cfg[name][k])):
                raise ValueError(f"Milestone 2 weights disagree for {k}")
    return ae, h, milestone["dt_macro_fs"]


def contrasts(sweep):
    """Paired, signed and absolute errors, without counting speeds as replicates."""
    ref = sweep["oracle"]["rows"]
    late = "late_drag_eV_A"
    result = {}
    for name, prev in ((V1, None), (A, V1), (B, A), (C, B)):
        rows = sweep[name]["rows"]
        errors = [1e6 * (row[late] - target[late]) for row, target in zip(rows, ref, strict=True)]
        sub = [
            abs(x) for x, row in zip(errors, ref) if row["speed_m_s"] < sweep["oracle"]["v_L_m_s"]
        ]
        first = next((r["speed_m_s"] for r in rows if r["max_detached_pairs"]), None)
        item = dict(
            signed_errors_ueV_A=errors,
            subcritical_mae_ueV_A=sum(sub) / len(sub),
            first_sampled_detached_m_s=first,
        )
        if prev:
            prior = result[prev]["signed_errors_ueV_A"]
            item.update(
                previous=prev,
                delta_abs_error_ueV_A=[abs(x) - abs(y) for x, y in zip(errors, prior)],
            )
        result[name] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    fast = args.fast_cpu
    host = socket.gethostname()
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID") or os.getenv("JOB_ID")
    if host.startswith("login") or (not fast and not (job and host.startswith("node"))):
        raise SystemExit("Use jsub on hpc-cluster for production, or --fast-cpu locally.")
    directory = args.output_dir or ROOT / (".scratch/he4_ablation_cpu" if fast else "benchmarks")
    if fast and directory.resolve() == (ROOT / "benchmarks").resolve():
        raise SystemExit("CPU smoke tests cannot write into the production archive.")
    directory.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    from ablation_fit import fit
    from ablation_quadrupole import quadrupole
    from ablation_tow import sweep

    start = perf_counter()
    device = "cpu" if fast else "cuda"
    if fast:
        torch.set_num_threads(2)
    gpu = None if fast else torch.cuda.get_device_name()
    if not fast and gpu != "NVIDIA L40":
        raise SystemExit(f"Expected NVIDIA L40, allocated {gpu}")
    print("Running", host, job, gpu, torch.__version__, flush=True)
    milestone = json.loads(M2.read_text(encoding="utf8"))
    archive = dict(
        fast_cpu=fast,
        device=device,
        gpu=gpu,
        job_id=job,
        hostname=host,
        torch=torch.__version__,
        dtype="float64/complex128",
        milestone_2_job_id=milestone["job_id"],
        input_sha256=manifest(),
        training={},
        design="v1 to A changes the movie distribution, duration, AE training and "
        "rollout/force supervision. A and B use identical weights at different steps. "
        "C repeats fitting with the finer crop and nearly equal physical shell spacing. "
        "One realization per setting. Speeds are paired, not replicates.",
    )
    for path, digest in archive["input_sha256"].items():
        if milestone["source_sha256"].get(Path(path).name, digest) != digest:
            raise ValueError(f"M2 source changed: {path}")
    partial = directory / (STEM + ".partial.json")

    def progress():
        archive["elapsed_s"] = perf_counter() - start
        partial.write_text(json.dumps(archive, indent=2, allow_nan=False), encoding="utf8")

    v1 = load_v1(milestone, fast, device)
    snapshots = {}
    archive["quadrupole"] = quadrupole(fast, device, snapshots, milestone)
    path = directory / (STEM + "_snapshots.npz")
    np.savez_compressed(path, **snapshots)
    archive["snapshots_sha256"] = sha(path)
    print("Quadrupole", archive["quadrupole"]["summary"], flush=True)
    progress()
    fitted = fit(fast, device, archive["training"], progress)
    progress()
    models = {V1: v1, A: (*fitted[3], 15), B: (*fitted[3], 8), C: (*fitted[2], 8)}
    archive["sweep"] = sweep(fast, device, models, milestone)
    archive["contrasts"] = contrasts(archive["sweep"])
    progress()
    partial.replace(directory / (STEM + ".json"))
    print("Completed", archive["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
