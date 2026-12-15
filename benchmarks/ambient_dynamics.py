"""Fixed-cell NIMS benchmark dynamics and accuracy measurements."""

import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ambient_anchor import prepare_anchor
from run_hyd81_300k_gpu_bench import (
    log,
    modes,
    predict,
    pressure,
    sha256,
    thermal_samples,
    velocities,
)
from scipy.optimize import brentq

from pxd_md_world import (
    EV_PER_AMU_A2_TO_A_PER_FS2,
    LatentMDConfig,
    LatentVariationalMD,
    compute_vdos,
    run_reference_oracle_md,
)

OUT = Path("outputs")
GAN = OUT / "gan_ambient_300k_md.extxyz"


def relax(oracle, atoms):
    """Relax the only symmetry-allowed internal parameter of wurtzite, at fixed cell."""
    before = oracle.force_calls
    ref = atoms.positions.copy()
    mask = atoms.numbers == atoms.numbers[0]
    shift = np.where(mask, 0.5, -0.5)

    def force(delta):
        atoms.positions[:, 2] = ref[:, 2] + shift * delta
        fz = oracle.extract_state(atoms).forces.cpu().numpy()[:, 2]
        return float(np.mean(shift * fz) * 2)

    f0 = force(0.0)
    delta = 0.0
    if "Mg" not in atoms.get_chemical_symbols() and abs(f0) > 1e-4:
        # Search along the downhill direction, preserving the cell centre.
        for width in [0.01, 0.03, 0.06, 0.12, 0.24]:
            end = math.copysign(width, f0)
            if f0 * force(end) <= 0:
                delta = brentq(force, min(0, end), max(0, end), xtol=1e-6)
                break
        else:
            raise ValueError("No stationary internal coordinate near PBE geometry")
    atoms.positions[:, 2] = ref[:, 2] + shift * delta
    s = oracle.extract_state(atoms, compute_stress=True)
    info = dict(
        initial_relative_force_eV_per_A=f0,
        sublattice_separation_change_A=delta,
        fmax_eV_per_A=float(s.forces.norm(dim=1).max()),
        pressure_GPa=pressure(s),
        oracle_calls=oracle.force_calls - before,
    )
    log("Fixed NIMS cell", info)
    return info


def initial_state(anchor, hessian):
    """Sample classical harmonic positions and Maxwell momenta independently."""
    values, vectors = modes(hessian, anchor.masses)
    u = thermal_samples(values, vectors, anchor.masses, n=1)[0]
    v = velocities(anchor.masses)
    # Round once to identical starting Cartesian positions in the two integrators.
    u = (anchor.tau + u) - anchor.tau
    freqs = (values * EV_PER_AMU_A2_TO_A_PER_FS2).sqrt() * 1000 / (2 * math.pi)
    return u, v, freqs


def validate(anchor, hessian):
    """Test off-representative columns and a collective direction at a distinct step."""
    gen = torch.Generator(device=anchor.tau.device).manual_seed(554)
    d = torch.randn(anchor.tau.shape, generator=gen, device=anchor.tau.device)
    d = (d - d.mean(0)) / d.norm()
    single = torch.zeros_like(d)
    single[-1, 1] = 1
    out = []
    for direction in [single, d]:
        step = 0.004
        expected = hessian @ direction.double().flatten()
        plus, minus = [
            anchor.oracle.extract_state(
                anchor.reference.graph_at(anchor.tau + sign * direction * step)
            ).forces
            for sign in (1, -1)
        ]
        actual = (minus - plus).double().flatten() / (2 * step)
        out.append(float((actual - expected).norm() / expected.norm()))
    log("Independent FD relative errors", out)
    return out


def summarize(run, stop=None):
    stop = len(run.positions) - 1 if stop is None else stop
    selected = slice(0, stop + 1)
    t = run.temperatures_K[selected].double()
    e = run.total_energies_eV[selected].double()
    drift = (e - e[0]) * (1000 / len(run.z))
    result = dict(
        steps=stop,
        dt_fs=run.dt_fs,
        frames=stop + 1,
        initial_K=float(t[0]),
        mean_K=float(t.mean()),
        std_K=float(t.std(correction=0)),
        final_drift_meV_atom=float(drift[-1]),
        max_abs_drift_meV_atom=float(drift.abs().max()),
        mean_scf_iters=float(run.scf_iters[1 : stop + 1].double().mean()),
    )
    if stop == len(run.positions) - 1:
        result.update(
            oracle_calls=run.n_oracle_calls,
            reanchors=run.n_reanchors,
            ms_per_step=run.ms_per_step,
            wall_ms=run.wall_time_ms,
        )
    return result


def rmse(a, b):
    if a.shape != b.shape:
        raise ValueError("Unmatched trajectory shapes")
    return float((a.double() - b.double()).square().mean().sqrt())


def run_crystal(oracle, name, atoms, record, save):
    log("Starting", name)
    before = oracle.force_calls
    record["relaxation"] = relax(oracle, atoms)
    torch.cuda.synchronize()
    start = perf_counter()
    anchor, hessian, audit = prepare_anchor(oracle, atoms)
    torch.cuda.synchronize()
    audit.update(
        setup_ms=(perf_counter() - start) * 1000,
        positions_A=anchor.tau.tolist(),
        cell_A=atoms.cell.array.tolist(),
        masses_amu=anchor.masses.tolist(),
        fmax_eV_per_A=float(anchor.reference.forces.norm(dim=1).max()),
    )
    record["anchor"] = audit
    log("Anchor", audit["setup_ms"], audit["total"])
    audit["independent_fd_relative_errors"] = validate(anchor, hessian)
    audit["validation_calls"] = 4
    save()
    u, v, freqs = initial_state(anchor, hessian)
    audit["nontranslational_frequencies_thz"] = freqs.tolist()
    log("Range (THz)", float(freqs.min()), float(freqs.max()))
    cfg = LatentMDConfig(
        steps=2000, dt_fs=1.0, seed=2026, temperature_K=300.0, ensemble="nve", mode="xl_bomd"
    )
    record["initial"] = dict(
        displacement_A=u.tolist(),
        velocity_A_fs=v.tolist(),
        harmonic_sample_seed=812026,
        maxwell_seed=2026,
        remove_com=True,
    )
    log("Starting latent NVE")
    latent = LatentVariationalMD(anchor, cfg).run(velocities=v, u0=u)
    if latent.n_oracle_calls or latent.n_reanchors:
        raise RuntimeError("Fixed anchor was not preserved")
    record["latent"] = summarize(latent)
    record["latent"]["max_displacement_A"] = float(
        (latent.positions - anchor.tau).norm(dim=2).max()
    )
    log("NVE", record["latent"])
    freq, power = compute_vdos(latent.velocities, dt_fs=1.0)
    record["frequency_thz"] = freq.tolist()
    record["power"] = power.tolist()
    if name == "wurtzite-GaN":
        latent.save_extxyz(GAN)
        record["trajectory_sha256"] = sha256(GAN)
    save()
    initial_atoms = atoms.copy()
    initial_atoms.positions[:] = (anchor.tau + u).cpu().numpy()
    log("Starting full oracle NVE")
    full = run_reference_oracle_md(oracle, initial_atoms, replace(cfg, steps=200), velocities=v)
    if full.n_oracle_calls != 201:
        raise RuntimeError("Expected full oracle at every step including zero")
    for key in ["positions", "velocities"]:
        if not torch.equal(getattr(latent, key)[0], getattr(full, key)[0]):
            raise RuntimeError(f"Unmatched starting {key}")
    record["oracle"] = summarize(full)
    log("Oracle", record["oracle"])
    _, on_reference = predict(anchor, None, full.positions)
    record["matched"] = dict(
        latent=summarize(latent, 200),
        position_rmse_A=rmse(latent.positions[:201], full.positions),
        force_rmse_meV_per_A=1000 * rmse(latent.forces[:201], full.forces),
        same_geometry_force_rmse_meV_per_A=1000 * rmse(on_reference, full.forces),
        speedup=full.ms_per_step / latent.ms_per_step,
    )
    record["md_and_setup_calls"] = oracle.force_calls - before
    log("Matched", name, record["matched"])
    path = OUT / f"{name}_ambient_nve.npz"
    arrays = {
        f"{label}_{key}": val.cpu().numpy()
        for label, run in [("oracle", full), ("latent", latent)]
        for key, val in vars(run).items()
        if isinstance(val, torch.Tensor)
    }
    np.savez_compressed(
        path,
        **arrays,
        total_hessian=hessian.cpu().numpy(),
        residual_hessian=anchor.residual_hessian.cpu().numpy(),
        forces_on_reference=on_reference.cpu().numpy(),
    )
    record["archive_sha256"] = sha256(path)
