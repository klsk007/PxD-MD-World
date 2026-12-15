"""L40 production workflow. Use benchmarks/hpc/paper_bench.sh via jsub."""

import argparse
import json
import os
import socket
import sys
from dataclasses import asdict
from pathlib import Path


if socket.gethostname().startswith("login") or (
    __name__ == "__main__" and not socket.gethostname().startswith("node")
):
    raise SystemExit("Only run on an allocated GPU node via jsub")

import ase
import numpy as np
import torch
from paper_reference import AMBIENT, SYSTEMS, references
from run_hyd81_300k_gpu_bench import CKPT, EDEN, EQV3, dump_report, load_oracle, log, sha256

REPORT = Path("benchmarks/paper_benchmark_summary.json")
AMBIENT_METRICS = Path("benchmarks/paper_ambient.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["all", "references", "ablation", "scaling", "recompute"], default="all"
    )
    stage = parser.parse_args().stage
    if torch.cuda.get_device_name() != "NVIDIA L40":
        raise RuntimeError("Requires NVIDIA L40")
    previous = json.loads(AMBIENT.read_text())
    hashes = {
        k: sha256(p)
        for k, p in [("checkpoint_sha256", CKPT), ("eqv3_sha256", EQV3), ("eden_yaml_sha256", EDEN)]
    }
    if not previous["complete"] or any(previous[k] != v for k, v in hashes.items()):
        raise RuntimeError("Checkpoint does not match the ambient archive")
    oracle = load_oracle()
    if stage in ("references", "all"):
        report = dict(
            references={},
            ablation={},
            scaling=[],
            runs=[],
            complete=False,
            ambient_archive_sha256=sha256(AMBIENT),
            **hashes,
        )
    else:
        report = json.loads(REPORT.read_text())
        if report["ambient_archive_sha256"] != sha256(AMBIENT):
            raise RuntimeError("Ambient input changed between stages")
    record = dict(
        stage=stage,
        job_id=os.getenv("LSB_JOBID") or os.getenv("JH_JOBID"),
        host=socket.gethostname(),
        gpu=torch.cuda.get_device_name(),
        python=sys.executable,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        ase=ase.__version__,
        numpy=np.__version__,
        dtype="float32",
        checkpoint=str(CKPT),
        eqv3=str(EQV3),
        eden_yaml=str(EDEN),
        eqv3_rng_seed_per_call=42,
        scf=asdict(oracle.model.scf_layer.config),
        code_sha256={
            str(p): sha256(p)
            for p in (
                Path("benchmarks/hpc/paper_bench.sh"),
                Path("benchmarks/run_paper_benchmarks.py"),
                *sorted(Path("benchmarks").glob("paper_*.py")),
                *sorted(Path("benchmarks").glob("ambient_*.py")),
                Path("benchmarks/run_hyd81_300k_gpu_bench.py"),
                *sorted(Path("src/pxd_md_world").glob("*.py")),
            )
        },
    )
    report["runs"].append(record)
    report["complete"] = False

    def save():
        record["oracle_calls"] = oracle.force_calls
        temp = REPORT.with_suffix(".tmp")
        dump_report(report, temp)
        temp.replace(REPORT)

    if stage in ("references", "all"):
        references(oracle, report, save)
    if stage in ("scaling", "all"):
        from paper_scaling import run_scaling

        report["scaling"] = []
        run_scaling(oracle, report["scaling"], save)
    if stage == "recompute" or (
        stage == "all" and any(row["status"] == "oom" for row in report["scaling"])
    ):
        from paper_recompute import repeat_scaling

        repeat_scaling(oracle, report, save)
    if stage in ("ablation", "all"):
        from paper_ablation import run_ablation

        run_ablation(oracle, report, save)
    if AMBIENT_METRICS.is_file():
        report["ambient"] = json.loads(AMBIENT_METRICS.read_text())
        report["ambient_metrics_sha256"] = sha256(AMBIENT_METRICS)
    report["complete"] = (
        "ambient" in report
        and len(report["scaling"]) == 3
        and all(len(report["ablation"].get(k, {}).get("temperatures", {})) == 3 for k in SYSTEMS)
    )
    save()
    log("Finished", stage, REPORT, sha256(REPORT))


if __name__ == "__main__":
    main()
