"""GPU-only production benchmark. Submit with hpc/ambient_nims_300k.sh."""

import json
import os
import socket
import sys
from dataclasses import asdict
from pathlib import Path

if socket.gethostname().split(".")[0].startswith("login") or (
    __name__ == "__main__" and not socket.gethostname().split(".")[0].startswith("node")
):
    raise SystemExit("Requires a scheduled GPU node via jsub")

import ase
import numpy as np
import torch
from ase.io import read
from run_hyd81_300k_gpu_bench import (
    CKPT,
    EDEN,
    EQV3,
    EXPECTED,
    ProductionOracle,
    dump_report,
    load_oracle,
    log,
    sha256,
)

DATA = Path("data/nims_phonondb")
CELLS = {"wurtzite-GaN": 72, "wurtzite-AlN": 72, "wurtzite-SiC": 72, "rocksalt-MgO": 64}
OUT = Path("outputs")
REPORT = Path("benchmarks/ambient_nims_300k_benchmark.json")
EXTRA = Path(".scratch/PxD-EPC-MultiSC.pt")
REF = Path(".scratch/ambient_reference.json")


def checkpoint(report):
    """Atomic, readable progress snapshots, including all completed materials."""
    pending = REPORT.with_suffix(".tmp")
    dump_report(report, pending)
    pending.replace(REPORT)


def force_metrics(prediction, target):
    pred, truth = (np.asarray(x, dtype=np.float64) for x in (prediction, target))
    if pred.shape != truth.shape or pred.ndim != 3 or pred.shape[2] != 3:
        raise ValueError("Expected matching frames of Cartesian forces")
    diff = (pred - truth) * 1000
    return dict(
        frames=len(pred),
        components=pred.size,
        rmse_meV_per_A=float(np.sqrt(np.mean(diff**2))),
        mae_meV_per_A=float(np.abs(diff).mean()),
        pearson_r=float(np.corrcoef(pred.ravel(), truth.ravel())[0, 1]),
        frame_rmse_meV_per_A=np.sqrt(np.mean(diff**2, axis=(1, 2))).tolist(),
    )


def zero_shot(oracle, frames, dest):
    truth = np.stack([a.get_forces() for a in frames])
    calls = oracle.force_calls
    pred = torch.stack([oracle.extract_state(a).forces for a in frames]).cpu().numpy()
    if oracle.force_calls - calls != 85:
        raise RuntimeError("Not all reference forces evaluated")
    np.savez_compressed(dest, reference=truth, predicted=pred)
    result = force_metrics(pred, truth)
    result["scores_sha256"] = sha256(dest)
    log(dest, {k: v for k, v in result.items() if not isinstance(v, list)})
    return result


def optional_epc(frames):
    """Use a fixed snapshot if staged. No overrides of upstream provenance checks."""
    if not EXTRA.is_file():
        return {"status": "no snapshot staged"}
    info = dict(sha256=sha256(EXTRA), materials={})
    try:
        oracle = ProductionOracle.from_checkpoint(
            EXTRA,
            kind="epc",
            eqv3_checkpoint=EQV3,
            eden_yaml_path=EDEN,
            strict_eqv3_sha256=True,
            device="cuda",
            dtype=torch.float32,
        )
        if oracle.training or any(p.requires_grad for p in oracle.parameters()):
            raise RuntimeError("EPC model is not frozen")
        for name, batch in frames.items():
            info["materials"][name] = zero_shot(oracle, batch, OUT / f"{name}_epc.npz")
        info.update(status="evaluated", n_oracle_calls=oracle.force_calls)
    except Exception as exc:
        info.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
        log("EPC audit unavailable", info["reason"])
    return info


def main():
    OUT.mkdir(exist_ok=True)
    oracle = load_oracle()
    report = dict(
        host=socket.gethostname(),
        gpu=torch.cuda.get_device_name(),
        job_id=os.getenv("LSB_JOBID") or os.getenv("JH_JOBID"),
        python=sys.executable,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        ase=ase.__version__,
        numpy=np.__version__,
        dtype="float32",
        checkpoint=str(CKPT),
        checkpoint_sha256=EXPECTED,
        eqv3_sha256=sha256(EQV3),
        eden_yaml_sha256=sha256(EDEN),
        eqv3_rng_seed_per_call=42,
        scf=asdict(oracle.model.scf_layer.config),
        materials={},
        complete=False,
    )
    frames = {}
    for name, n in CELLS.items():
        path = DATA / (name + ".extxyz")
        batch = read(path, index=":")
        if len(batch) != 85 or any(len(a) != n or not a.pbc.all() for a in batch):
            raise ValueError(f"Unexpected batch {name}")
        if batch[0].info["config_type"] != "phono3py_pbe_eq":
            raise ValueError("Missing equilibrium frame")
        frames[name] = batch
        log("Hyd81 zero shot", name)
        report["materials"][name] = dict(
            n_atoms=n,
            formula=batch[0].get_chemical_formula(),
            source_sha256=sha256(path),
            yaml_sha256=sha256(DATA / (name + "_phono3py_params.yaml.xz")),
            zero_shot=zero_shot(oracle, batch, OUT / f"{name}_hyd81.npz"),
        )
        checkpoint(report)

    from ambient_dynamics import run_crystal

    for name, batch in frames.items():
        rec = report["materials"][name]
        run_crystal(oracle, name, batch[0].copy(), rec, lambda: checkpoint(report))
        checkpoint(report)
    report["total_hyd81_oracle_calls"] = oracle.force_calls
    del oracle
    torch.cuda.empty_cache()
    report["multisc"] = optional_epc(frames)
    checkpoint(report)

    from ambient_spectra import compare_spectra

    refs = json.loads(REF.read_text(encoding="utf-8"))
    report["reference_sha256"] = sha256(REF)
    for name, rec in report["materials"].items():
        rec["spectra"] = compare_spectra(refs[name], rec["frequency_thz"], rec["power"])
    report["code_sha256"] = {
        str(p): sha256(p)
        for p in (
            Path(__file__).relative_to(Path.cwd()),
            Path("benchmarks/run_hyd81_300k_gpu_bench.py"),
            Path("benchmarks/hpc/ambient_nims_300k.sh"),
            *sorted(Path("benchmarks").glob("ambient_*.py")),
            *sorted(Path("src/pxd_md_world").glob("*.py")),
        )
    }
    report["complete"] = True
    checkpoint(report)
    log("Completed", REPORT, sha256(REPORT))


if __name__ == "__main__":
    main()
