"""Re-run the archived 16-channel model and full Hyd81 in one GPU allocation.

This process deliberately imports the unmodified v0.1.0 checkout. The v0.2.0
process also imports the analysis functions below so both scores are identical
in definition. The archive supplies weights and a stress-test geometry only.
"""

import json
import math
import os
import socket
from dataclasses import asdict
from pathlib import Path

if __name__ == "__main__" and not (
    (os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")) and socket.gethostname().startswith("node")
):
    raise SystemExit("Run via jsub on a compute node")

import numpy as np
import torch
from hyd81_metrics import nve_metrics, nvt_metrics
from run_hyd81_300k_gpu_bench import OUT, dump_report, h3s, log, modes, setup, sha256, velocities

from pxd_md_world import (
    KB_EV_PER_K,
    EquivariantAnharmonicResidual,
    LatentMDConfig,
    XLBOMDState,
    __version__,
    build_latent_anchor,
    run_reference_oracle_md,
)
from pxd_md_world.integrator import _atoms, _Evaluation, _integrate

JOB = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
BASE = Path(os.environ.get("BASELINE", "."))
BEFORE = Path("benchmarks/v020_before.json")
REFERENCE = OUT / "v020_oracle_nve.pt"
WEIGHTS = BASE / "outputs/hyd81_residual.pt"
ARCHIVE = BASE / "benchmarks/hyd81_300k_gpu_benchmark.json"
PROBE = BASE / "outputs/fixed_anchor/hyd81_md.npz"


def thermal_start(anchor, report):
    """Populate all nontranslation modes, independently of training and BAOAB."""
    h = torch.tensor(report["anchor"]["full_hessian_eV_per_A2"], device="cuda", dtype=torch.double)
    values, vectors = modes(h, anchor.masses)
    gen = torch.Generator(device=h.device).manual_seed(1002026)
    noise = torch.randn(len(values), dtype=h.dtype, device=h.device, generator=gen)
    target = len(values) * KB_EV_PER_K * 300
    u = vectors @ (noise / values.sqrt() * (target**0.5 / noise.norm()))
    report["thermal_start"] = dict(
        displacement_seed=1002026,
        velocity_seed=2026,
        n_modes=len(values),
        harmonic_potential_eV=float(u @ h @ u / 2),
        target_per_half_eV=target / 2,
        displacements_A=u.reshape_as(anchor.tau).to(anchor.tau).tolist(),
        velocities_A_fs=velocities(anchor.masses).tolist(),
    )
    return u.reshape_as(anchor.tau).to(anchor.tau)


def hard_rollout(base, cfg, head, v, u0=None):
    """Original run_hyd81_reanchored_nvt policy with same-position jump probes.

    Keep the unwrapped integrator origin at equilibrium. The extra evaluation
    uses the outgoing XL history but never advances it or changes the state.
    """
    anchor = base
    seed, xl = anchor.delta_coeff_ref, None
    step, events = -1, []

    def evaluate(u):
        nonlocal anchor, seed, xl, step
        step += 1
        pos = base.tau + u
        d = u if anchor is base else pos - anchor.tau
        radius, r0 = float(d.norm(dim=1).max()), float(u.norm(dim=1).max())
        if step % 500 == 0:
            log("Hard switch", cfg.ensemble, step, r0)
        rebuild = False
        restore = anchor is not base and (
            r0 <= 0.30 or (radius > cfg.reanchor_radius and r0 <= cfg.reanchor_radius)
        )
        previous = None
        if restore or radius > cfg.reanchor_radius:
            previous = anchor.evaluate(d, seed, residual=head)
            if restore:
                anchor, d = base, u
            else:
                anchor = build_latent_anchor(
                    base.oracle,
                    _atoms(base.z, base.masses, base.cell, pos),
                    hessian_method=base.hessian_method,
                    fd_step=base.fd_step,
                )
                d = torch.zeros_like(u)
                rebuild = True
            xl, seed = None, anchor.delta_coeff_ref
        state = anchor.evaluate(d, seed, residual=head)
        if previous is not None:
            events.append(
                dict(
                    step=step,
                    action="restore" if restore else "rebuild",
                    max_disp_A=radius,
                    pre_energy_eV=float(previous.energy),
                    post_energy_eV=float(state.energy),
                    energy_jump_eV=float(state.energy - previous.energy),
                    force_jump_eV_A=float((state.forces - previous.forces).norm(dim=1).max()),
                )
            )
        if xl is None:
            xl = XLBOMDState(
                state.delta_coeff, omega_sq=cfg.omega_sq, dissipative_order=cfg.dissipative_order
            )
        seed = xl.advance(state.delta_coeff)
        return _Evaluation(
            u, pos, state.energy, state.forces, state.delta_coeff, state.scf_iters, rebuild
        )

    run = _integrate(
        base.oracle,
        cfg,
        evaluate,
        v,
        tau=base.tau,
        cell=base.cell,
        z=base.z,
        masses=base.masses,
        u0=u0,
    )
    return run, events


def diagnostics(anchor, run, events):
    """Separate instantaneous changes from integrated trapezoidal force-work error."""
    p, f = run.positions.double(), run.forces.double()
    residual = run.potential_energies_eV.double().diff() + (
        0.5 * (f[1:] + f[:-1]) * p.diff(dim=0)
    ).sum((1, 2))
    residual = residual.abs().cpu() * (1000 / len(anchor.z))
    # Minimum image in this cubic cell, excluding diagonal self distances.
    i, j = torch.triu_indices(len(anchor.z), len(anchor.z), 1)
    dr = p[:, j] - p[:, i]
    side = anchor.cell[0, 0]
    dist = (dr - side * (dr / side).round()).norm(dim=2)
    disp = (p - anchor.tau).norm(dim=2).amax(dim=1)
    return dict(
        reanchor_events=events,
        n_cache_hits=sum(e["action"] == "restore" for e in events),
        max_abs_switch_meV_atom=max((abs(e["energy_jump_eV"]) for e in events), default=0.0)
        * 1000
        / len(anchor.z),
        max_force_switch_eV_A=max((e["force_jump_eV_A"] for e in events), default=0.0),
        median_abs_work_error_meV_atom=float(residual.median()),
        max_abs_work_error_meV_atom=float(residual.max()),
        min_pair_dist_A=float(dist.min()),
        max_from_equilibrium_A=float(disp.max()),
        frames_beyond_035_A=int((disp > 0.35).sum()),
        initial_temperature_K=float(run.temperatures_K[0]),
        initial_kinetic_eV=float(run.kinetic_energies_eV[0]),
    )


def audit(anchor, run, events):
    stats = nvt_metrics(run)
    stats.pop("H_msd_A2")
    stats.update(diagnostics(anchor, run, events))
    atoms = h3s(float(anchor.cell[0, 0]))
    disp = (run.positions - anchor.tau).norm(dim=2).amax(dim=1)
    checks = []
    for step in sorted({*range(0, len(disp), 200), int(disp.argmax())}):
        atoms.positions[:] = run.positions[step].cpu().numpy()
        label = anchor.oracle.extract_state(atoms)
        checks.append(
            dict(
                step=step,
                max_disp_A=float(disp[step]),
                energy_error_meV_atom=float(run.potential_energies_eV[step] - label.energy) * 125,
                force_rmse_meV_A=float(
                    (run.forces[step] - label.forces).double().square().mean().sqrt()
                )
                * 1000,
            )
        )
    stats["oracle_audit"] = checks
    for name in ("energy_error_meV_atom", "force_rmse_meV_A"):
        stats["audit_rms_" + name] = math.sqrt(sum(s[name] ** 2 for s in checks) / len(checks))
    return stats


def score(anchor, head, reference, run, events, repulsion=None):
    """Evaluate static E/F on all oracle geometries and motion on free runs."""
    energies, forces = [], []
    for pos in reference.positions:
        opts = {} if repulsion is None else {"repulsion": repulsion}
        state = anchor.evaluate(pos - anchor.tau, residual=head, **opts)
        energies.append(state.energy)
        forces.append(state.forces)
    scores = nve_metrics(
        {"oracle": reference, "latent": run},
        {"latent": (torch.stack(energies), torch.stack(forces))},
    )
    for values in scores.values():
        values.pop("frequency_THz")
        values.pop("vdos_power")
    scores["latent"].update(diagnostics(anchor, run, events))
    scores["oracle"].update(diagnostics(anchor, reference, []))
    return scores


def stress_probe(anchor, head, repulsion=None):
    """Revisit the worst archived v0.1.0 fixed-anchor geometry without fitting it."""
    atoms = h3s(3.0)
    with np.load(PROBE) as data:
        atoms.positions[:] = data["positions"][3698]
    label = anchor.oracle.extract_state(atoms)
    opts = {} if repulsion is None else {"repulsion": repulsion}
    pred = anchor.evaluate(label.pos - anchor.tau, residual=head, **opts)
    return dict(
        step=3698,
        trajectory_sha256=sha256(PROBE),
        max_displacement_A=float((label.pos - anchor.tau).norm(dim=1).max()),
        oracle_eV=float(label.energy),
        fixed_anchor_eV=float(pred.energy),
        error_meV_atom=float(pred.energy - label.energy) * 125,
        wall_eV=0.0 if repulsion is None else float(repulsion(label.pos)),
    )


def archive_run(run, tag):
    path = OUT / f"v020_{tag}.npz"
    np.savez_compressed(
        path, **{k: v.cpu().numpy() for k, v in vars(run).items() if isinstance(v, torch.Tensor)}
    )
    return sha256(path)


def main():
    if __version__ != "0.1.0" or torch.cuda.get_device_name() != "NVIDIA L40":
        raise RuntimeError("Requires the original package and L40")
    original = json.loads(ARCHIVE.read_text())
    if sha256(WEIGHTS) != original["training"]["weights_sha256"]:
        raise RuntimeError("Baseline head checksum mismatch")
    report, atoms, anchor, _ = setup()
    report.update(job_id=JOB, system="Im-3m H3S", baseline_archive_sha256=sha256(ARCHIVE))
    report["baseline_source_sha256"] = {
        p.name: sha256(p) for p in (BASE / "src/pxd_md_world").glob("*.py")
    }
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    head = EquivariantAnharmonicResidual(**ckpt["params"]).to(anchor.tau)
    head.load_state_dict(ckpt["state_dict"])
    head.eval().requires_grad_(False)
    nvt = LatentMDConfig(**original["nvt_config"])
    nve = LatentMDConfig(steps=1000, mode="xl_bomd", seed=2026, reanchor_radius=0.35)
    before = report["v0.1.0"] = dict(
        training=original["training"],
        training_source="archived weights, no refit",
        parameters=sum(p.numel() for p in head.parameters()),
        repulsion=False,
        blend_width_A=0.0,
        return_radius_A=0.30,
        nvt_config=asdict(nvt),
        nve_config=asdict(nve),
        fixed_anchor_probe=stress_probe(anchor, head),
    )
    u = thermal_start(anchor, report)
    v = velocities(anchor.masses)
    run, events = hard_rollout(anchor, nvt, head, v)
    before["nvt"] = audit(anchor, run, events)
    before["nvt_sha256"] = archive_run(run, "before_nvt")
    log("Baseline NVT complete", run.n_oracle_calls, "calls")
    dump_report(report, BEFORE)
    test, events = hard_rollout(anchor, nve, head, v, u)
    before["nve_sha256"] = archive_run(test, "before_nve")
    atoms.positions[:] = (anchor.tau + u).cpu().numpy()
    log("Starting matched full-oracle NVE")
    ref = run_reference_oracle_md(anchor.oracle, atoms, nve, velocities=v)
    torch.save(vars(ref), REFERENCE)
    report["reference_sha256"] = sha256(REFERENCE)
    scores = score(anchor, head, ref, test, events)
    report["oracle_nve"], before["nve"] = scores["oracle"], scores["latent"]
    report["before_total_oracle_calls"] = anchor.oracle.force_calls
    dump_report(report, BEFORE)
    log("Completed v0.1.0 and oracle", BEFORE, sha256(BEFORE))


if __name__ == "__main__":
    main()
