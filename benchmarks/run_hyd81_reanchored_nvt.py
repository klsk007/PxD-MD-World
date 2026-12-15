"""Repeat only BAOAB with a 0.35 Å displacement trigger and a cached equilibrium anchor.

Run after the fixed-anchor benchmark and its audit, in the same GPU environment.
This reuses the frozen head and the original Maxwell draw. It never reads NVE
positions, forces or energies as training data. Keep the fixed run for comparison.
"""

import json
import shutil
import socket
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

if __name__ == "__main__" and not socket.gethostname().split(".")[0].startswith("node"):
    raise SystemExit("Only run on an allocated GPU node via jsub")

import torch
from audit_hyd81_nvt import audit
from hyd81_metrics import nvt_metrics
from run_hyd81_300k_gpu_bench import (
    EXPECTED,
    OUT,
    REPORT,
    archive,
    dump_report,
    h3s,
    load_oracle,
    log,
    sha256,
    velocities,
)

from pxd_md_world import (
    EquivariantAnharmonicResidual,
    LatentMDConfig,
    XLBOMDState,
    build_latent_anchor,
)
from pxd_md_world.integrator import _atoms, _Evaluation, _integrate

RETURN_RADIUS = 0.30


def adaptive_rollout(base, cfg, head, v):
    """Reuse the BAOAB integrator and switch the local expansion on excursions.

    Keep u relative to equilibrium in the nuclear integrator. Evaluate each local
    Taylor energy at displacement from its own origin. On the return to equilibrium
    reuse the original anchor instead of repeatedly building at opposite extrema.
    The two radii avoid rapid switching right at the boundary.
    """
    anchor = base
    seed = base.delta_coeff_ref
    xl = None
    step = -1
    events = []

    def evaluate(u):
        nonlocal anchor, seed, xl, step
        step += 1
        pos = base.tau + u
        d = u if anchor is base else pos - anchor.tau
        radius = float(d.norm(dim=1).max())
        r0 = radius if anchor is base else float(u.norm(dim=1).max())
        if step % 500 == 0:
            log("NVT step", step, "max displacement", r0)
        rebuild = False
        if anchor is not base and r0 <= RETURN_RADIUS:
            anchor = base
            d = u
            events.append(dict(step=step, action="restore", distance_A=radius, from_eq_A=r0))
        elif radius > cfg.reanchor_radius:
            if r0 <= cfg.reanchor_radius:
                anchor = base
                d = u
                events.append(dict(step=step, action="restore", distance_A=radius, from_eq_A=r0))
            else:
                log("Rebuilding at step", step, "displacement", r0)
                anchor = build_latent_anchor(
                    base.oracle,
                    _atoms(base.z, base.masses, base.cell, pos),
                    hessian_method=base.hessian_method,
                    fd_step=base.fd_step,
                )
                d = torch.zeros_like(u)
                rebuild = True
                events.append(dict(step=step, action="rebuild", distance_A=radius, from_eq_A=r0))
        if events and events[-1]["step"] == step:
            xl, seed = None, anchor.delta_coeff_ref
        state = anchor.evaluate(d, seed, residual=head)
        if xl is None:
            xl = XLBOMDState(
                state.delta_coeff, omega_sq=cfg.omega_sq, dissipative_order=cfg.dissipative_order
            )
        seed = xl.advance(state.delta_coeff)
        return _Evaluation(
            u, pos, state.energy, state.forces, state.delta_coeff, state.scf_iters, rebuild
        )

    run = _integrate(
        base.oracle, cfg, evaluate, v, tau=base.tau, cell=base.cell, z=base.z, masses=base.masses
    )
    return run, events


def main():
    fixed_dir = Path("benchmarks/fixed_anchor")
    fixed_outputs = OUT / "fixed_anchor"
    fixed_dir.mkdir(exist_ok=True)
    fixed_outputs.mkdir(exist_ok=True)
    original = fixed_dir / REPORT.name
    if not original.exists():
        shutil.copyfile(REPORT, original)
        shutil.copyfile("benchmarks/hyd81_nvt_audit.json", fixed_dir / "hyd81_nvt_audit.json")
        for name in ("hyd81_md.npz", "h3s_hyd81_300k_md.extxyz"):
            shutil.copyfile(OUT / name, fixed_outputs / name)
    report = json.loads(original.read_text())
    if report["checkpoint_sha256"] != EXPECTED:
        raise ValueError("Hyd81 checksum mismatch")
    weights = OUT / "hyd81_residual.pt"
    if sha256(weights) != report["training"]["weights_sha256"]:
        raise ValueError("Trained head checksum mismatch")
    oracle = load_oracle()
    atoms = h3s(report["lattice_A"])
    atoms.positions[:] = report["relaxed_positions_A"]
    oracle.extract_state(atoms)
    torch.cuda.synchronize()
    start = perf_counter()
    base = build_latent_anchor(
        oracle, atoms, hessian_method="fd", fd_step=report["anchor"]["fd_step_A"]
    )
    torch.cuda.synchronize()
    setup_ms = (perf_counter() - start) * 1000
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    head = EquivariantAnharmonicResidual(**ckpt["params"]).to(base.tau)
    head.load_state_dict(ckpt["state_dict"])
    head.eval().requires_grad_(False)
    cfg = LatentMDConfig(**{**report["nvt_config"], "reanchor_radius": 0.35})
    run, events = adaptive_rollout(base, cfg, head, velocities(base.masses))
    if not torch.equal(run.velocities[0], base.tau.new_tensor(report["initial_velocities_A_fs"])):
        raise RuntimeError("Different starting velocities")
    stats = nvt_metrics(run)
    stats["frames_exceeding_0.35_A"] = int(
        ((run.positions - base.tau).norm(dim=2).amax(dim=1) > 0.35).sum()
    )
    stats["cached_restores"] = sum(e["action"] == "restore" for e in events)
    if run.n_oracle_calls != 49 * run.n_reanchors:
        raise RuntimeError("Reanchor count mismatch")
    log("NVT finished", {k: v for k, v in stats.items() if isinstance(v, (float, int))})
    report["nvt_config"] = asdict(cfg)
    report["nvt"] = stats
    report["nvt_protocol"] = dict(
        gpu=torch.cuda.get_device_name(),
        host=socket.gethostname(),
        events=events,
        return_radius_A=RETURN_RADIUS,
        base_anchor_setup_ms=setup_ms,
        base_anchor_oracle_calls=base.n_oracle_calls,
        warmup_calls=1,
        original_report_sha256=sha256(original),
        residual_sha256=sha256(weights),
        note="Rebuild when farther than 0.35 A from both active and equilibrium anchors. "
        "Restore equilibrium within 0.30 A or when active radius is exceeded within 0.35 A of equilibrium. "
        "Times include all in-trajectory rebuilds. Reanchors count builds, not cached restores.",
    )
    report["total_oracle_calls"] += oracle.force_calls
    archive(run, "md")
    for name in ("hyd81_md.npz", "h3s_hyd81_300k_md.extxyz"):
        report["output_sha256"][name] = sha256(OUT / name)
    for name in ("benchmarks/run_hyd81_reanchored_nvt.py", "benchmarks/audit_hyd81_nvt.py"):
        report["code_sha256"][name] = sha256(Path(name))
    dump_report(report, REPORT)
    audit(oracle)
    log("Archive", sha256(REPORT))


if __name__ == "__main__":
    main()
