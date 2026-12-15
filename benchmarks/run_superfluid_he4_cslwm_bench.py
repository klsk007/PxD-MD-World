"""Reproduce Milestone 2 on one scheduled GPU, or run a short local CPU check."""

import argparse
import hashlib
import json
import os
import socket
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if socket.gethostname().lower().startswith("login"):
    raise SystemExit("Submit via jsub. Do not run on login nodes.")
sys.path[:0] = [
    str(ROOT / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

STEM = "superfluid_he4_cslwm_benchmark"


def hashes():
    paths = [
        Path(__file__).resolve(),
        *ROOT.glob("benchmarks/he4_*.py"),
        *ROOT.glob("src/pxd_md_world/superfluid/*.py"),
        ROOT / "src/pxd_md_world/units.py",
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main():
    import numpy as np
    import torch
    from he4_assembly import assembly
    from he4_landau import landau
    from he4_run import DT
    from he4_train import train

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--fast-cpu", action="store_true")
    args.add_argument("--output-dir", type=Path)
    opts = args.parse_args()
    fast = opts.fast_cpu
    if not fast and not (socket.gethostname().startswith("node") and torch.cuda.is_available()):
        raise SystemExit("Production requires an allocated GPU node")
    device = "cpu" if fast else "cuda"
    if fast:
        torch.set_num_threads(2)
    directory = opts.output_dir or ROOT / (".scratch/he4_cpu" if fast else "benchmarks")
    if fast and directory.resolve() == (ROOT / "benchmarks").resolve():
        raise SystemExit("Keep CPU smoke tests outside the production archive")
    directory.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    archive = dict(
        fast_cpu=fast,
        device=device,
        hostname=socket.gethostname(),
        job_id=os.getenv("JH_JOBID") or os.getenv("LSB_JOBID") or os.getenv("JOB_ID"),
        gpu=None if fast else torch.cuda.get_device_name(),
        torch=torch.__version__,
        dtype="float64/complex128",
        dt_oracle_fs=1,
        dt_macro_fs=DT,
        source_sha256=hashes(),
        training={},
        timing="Propagation only, synchronized. "
        "CUDA graph replay on GPU, no training, encoding, decoding or diagnostics.",
        supervision="Short seeded movies only. Centered field rates, inferred kick, "
        "autoregressive field errors and interval-average forces from ΔP. "
        "Pair potential fixed. Analytical dispersion only evaluated after fitting.",
    )
    print("running on", archive["hostname"], archive["gpu"], torch.__version__, flush=True)
    partial = directory / (STEM + ".partial.json")

    def progress():
        partial.write_text(json.dumps(archive, indent=2, allow_nan=False), encoding="utf8")

    models, snapshots = {}, {}
    for dim in (2, 3):
        report, models[dim] = train(dim, fast, device)
        archive["training"][f"{dim}d"] = report
        if not fast:
            torch.save(
                [module.state_dict() for module in models[dim][1:]], directory / f"he4_{dim}d.pt"
            )
        progress()
    for dim in (3, 2):
        print("Running assembly", dim, "D", flush=True)
        report = assembly(*models[dim][:3], fast, snapshots)
        archive["assembly" if dim == 3 else "assembly_2d"] = report
        print(
            "prefix speedup",
            report["speedup"],
            "radial RMSE",
            report["radial_rmse_A"],
            "final radii",
            report["radii_A"][-1],
            flush=True,
        )
        progress()
    archive["landau"] = landau(*models[2], fast, snapshots)
    trajectory = directory / "superfluid_he4_snapshots.npz"
    np.savez_compressed(trajectory, **snapshots)
    archive["snapshots_sha256"] = hashlib.sha256(trajectory.read_bytes()).hexdigest()
    archive["elapsed_s"] = perf_counter() - start
    progress()
    partial.replace(directory / (STEM + ".json"))
    print("Completed", archive["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
