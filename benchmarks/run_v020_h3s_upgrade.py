"""Stage 2 of the serial L40 comparison. Run via benchmarks/hpc/v020_h3s.sh."""

import json
import os
import socket
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

if __name__ == "__main__" and not (
    (os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")) and socket.gethostname().startswith("node")
):
    raise SystemExit("Run via jsub on a compute node")

import numpy as np
import torch
from run_hyd81_300k_gpu_bench import (
    EXPECTED,
    OUT,
    dump_report,
    h3s,
    load_oracle,
    log,
    sha256,
    verify_disjoint,
)
from v020_baseline import BEFORE, JOB, REFERENCE, archive_run, audit, score, stress_probe

from pxd_md_world import (
    EquivariantAnharmonicResidual,
    LatentMDConfig,
    LatentMDResult,
    LatentVariationalMD,
    ShortRangeRepulsion,
    __version__,
    build_latent_anchor,
    sample_thermal_and_ood_displacements,
    train_anharmonic_residual,
    train_residual_stage2_rollout,
)

REPORT = Path("benchmarks/v020_h3s_upgrade_benchmark.json")
HEAD = OUT / "v020_residual.pt"
SAMPLES = OUT / "v020_training.npz"


def train(anchor, wall, hessian, info):
    """Use only independent mode draws for fitting, including Stage 2 starts."""
    sampling = dict(
        n_frames=256,
        temperatures_K=(150.0, 300.0, 450.0),
        ood_fraction=0.25,
        amplification=1.45,
        compression_ratio=0.82,
        seed=82026,
    )
    frames = sample_thermal_and_ood_displacements(anchor, hessian=hessian, **sampling)
    np.savez_compressed(
        SAMPLES,
        displacements_A=frames.cpu().numpy(),
        positions_A=(anchor.tau + frames).cpu().numpy(),
    )
    training = dict(
        epochs=8,
        lr=0.003,
        batch_size=16,
        seed=2028,
        val_fraction=0.2,
        energy_weight=100.0,
        force_weight=1.0,
    )
    rollout = dict(
        rollout_steps=4,
        dt_fs=0.5,
        temperature_K=300.0,
        seed=2029,
        epochs=5,
        lr=1e-4,
        energy_weight=100.0,
        force_weight=1.0,
        lambda_r=1e4,
        lambda_v=1e4,
        lambda_c=10.0,
        min_safe_dist=1.2,
    )
    torch.manual_seed(8101)
    params = dict(channels=32, cutoff=anchor.oracle.cutoff)
    head = EquivariantAnharmonicResidual(**params).to(anchor.tau)
    info.update(
        sampler=sampling,
        frames_sha256=sha256(SAMPLES),
        head_seed=8101,
        **params,
        optimizer="Adam",
        parameters=sum(p.numel() for p in head.parameters()),
        max_displacement_A=float(frames.norm(dim=2).max()),
        min_pair_dist_A=float(
            torch.stack([wall.pairs.min_distance(anchor.tau + u) for u in frames]).min()
        ),
        max_repulsion_eV=float(torch.stack([wall(anchor.tau + u) for u in frames]).max()),
        n_thermal=192,
        n_amplified=32,
        n_compressed=32,
    )
    calls = anchor.oracle.force_calls
    log("Stage 1", info)
    torch.cuda.synchronize()
    start = perf_counter()
    fit = train_anharmonic_residual(head, anchor, frames, repulsion=wall, **training)
    torch.cuda.synchronize()
    info["stage1"] = dict(
        config=training,
        metrics=fit.metrics,
        train_indices=fit.train_indices,
        val_indices=fit.val_indices,
        selected_epoch=fit.best_epoch,
        selection="minimum validation loss",
        seconds=perf_counter() - start,
        n_oracle_calls=anchor.oracle.force_calls - calls,
    )
    log("Stage 1 validation selection", fit.metrics[fit.best_epoch])
    # The sampler cycles temperatures in order before its two OOD groups.
    indices = [i for i in fit.train_indices if i < info["n_thermal"] and i % 3 == 1][:6]
    calls = anchor.oracle.force_calls
    start = perf_counter()
    fine = train_residual_stage2_rollout(head, anchor, frames[indices], repulsion=wall, **rollout)
    torch.cuda.synchronize()
    info["stage2"] = dict(
        config=rollout,
        metrics=fine.metrics,
        train_indices=indices,
        seconds=perf_counter() - start,
        n_oracle_calls=anchor.oracle.force_calls - calls,
    )
    log("Stage 2 initial and final", fine.metrics[0], fine.metrics[-1])
    head.eval().requires_grad_(False)
    torch.save(
        dict(params=params, state_dict={k: v.cpu() for k, v in head.state_dict().items()}), HEAD
    )
    info["weights_sha256"] = sha256(HEAD)
    return head, frames


def main():
    report = json.loads(BEFORE.read_text())
    if (
        __version__ != "0.2.0"
        or report["job_id"] != JOB
        or report["host"] != socket.gethostname()
        or report["gpu"] != torch.cuda.get_device_name()
        or report["checkpoint_sha256"] != EXPECTED
        or report["reference_sha256"] != sha256(REFERENCE)
    ):
        raise RuntimeError("Incompatible baseline or mismatched allocation")
    code = [
        Path("benchmarks") / f
        for f in (
            "hpc/v020_h3s.sh",
            "v020_baseline.py",
            "run_v020_h3s_upgrade.py",
            "run_hyd81_300k_gpu_bench.py",
            "hyd81_metrics.py",
        )
    ]
    code.extend(sorted(Path("src/pxd_md_world").glob("*.py")))
    report["code_sha256"] = {str(p): sha256(p) for p in code}
    report["protocol"] = dict(
        nvt="300 K BAOAB from equilibrium, matched initial velocities and noise seed",
        nve="21 nontranslational harmonic modes and COM-free Maxwell velocities, 300 K each",
        test="Matched 1001 oracle NVE frames. E/F scored at oracle positions with equilibrium "
        "anchor. Position, VDOS and drift from independent adaptive rollouts.",
        vdos="Pearson correlation over all positive unweighted velocity-power bins",
        nvt_audit="Full oracle every 100 fs and at maximum displacement, outside rollout time",
        work="Absolute potential energy increment plus trapezoidal force work, per atom",
        switches="Instantaneous same-position jump at activation. Force is max atom norm.",
        timing="Synchronized per rollout, including rebuilds, excluding setup, fitting and rescoring",
    )
    oracle = load_oracle()
    atoms = h3s(report["lattice_A"])
    atoms.positions[:] = report["relaxed_positions_A"]
    oracle.extract_state(atoms)
    torch.cuda.synchronize()
    start = perf_counter()
    anchor = build_latent_anchor(oracle, atoms, fd_step=report["anchor"]["fd_step_A"])
    torch.cuda.synchronize()
    settings = dict(alpha=0.85, strength_eV=40.0)
    wall = ShortRangeRepulsion(anchor, **settings)
    after = report["v0.2.0"] = dict(
        anchor_setup_ms=(perf_counter() - start) * 1000,
        anchor_oracle_calls=anchor.n_oracle_calls,
        repulsion=settings,
        training={},
    )
    head, frames = train(
        anchor, wall, report["anchor"]["full_hessian_eV_per_A2"], after["training"]
    )
    ref = LatentMDResult(**torch.load(REFERENCE, map_location=anchor.tau.device, weights_only=True))
    after["test_split"] = verify_disjoint(anchor.tau + frames, ref.positions)
    after["fixed_anchor_probe"] = stress_probe(anchor, head, wall)
    partial = Path("benchmarks/v020_partial.json")
    dump_report(report, partial)
    v = anchor.tau.new_tensor(report["thermal_start"]["velocities_A_fs"])
    u = anchor.tau.new_tensor(report["thermal_start"]["displacements_A"])
    for ensemble in ("nve", "nvt"):
        name = ensemble + "_config"
        cfg = LatentMDConfig(
            **report["v0.1.0"][name],
            monitor_stride=1,
            neighbor_skin_A=0.68,
            min_pair_ratio=0.78,
            anchor_cache_size=12,
            return_radius_A=0.30,
            blend_width_A=0.055,
        )
        after[name] = asdict(cfg)
        log("Running v0.2.0", cfg)
        md = LatentVariationalMD(anchor, cfg, residual=head, repulsion=wall)
        result = md.run(v, u0=u if ensemble == "nve" else None)
        events = result.reanchor_events
        if result.n_oracle_calls != anchor.n_oracle_calls * result.n_reanchors:
            raise RuntimeError("Oracle count mismatch")
        if not torch.equal(result.velocities[0], ref.velocities[0]):
            raise RuntimeError("Initial velocities differ")
        after[ensemble + "_sha256"] = archive_run(result, "after_" + ensemble)
        if ensemble == "nve":
            after[ensemble] = score(anchor, head, ref, result, events, wall)["latent"]
        else:
            after[ensemble] = audit(anchor, result, events)
            after["nvt_split"] = verify_disjoint(anchor.tau + frames, result.positions)
        log(ensemble, "complete", result.n_oracle_calls, "calls", len(events), "switches")
        dump_report(report, partial)
    report["after_total_oracle_calls"] = oracle.force_calls
    dump_report(report, REPORT)
    log("Completed", REPORT, sha256(REPORT))


if __name__ == "__main__":
    main()
