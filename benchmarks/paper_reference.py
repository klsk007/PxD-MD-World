"""Fixed production inputs and labelled thermal frames for the NIMS ablation."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from run_hyd81_300k_gpu_bench import log, modes, sha256

from pxd_md_world import KB_EV_PER_K, LatentMDConfig, run_reference_oracle_md

OUT = Path("outputs")
AMBIENT = Path("benchmarks/ambient_nims_300k_benchmark.json")
SYSTEMS = ("rocksalt-MgO", "wurtzite-GaN")
TEMPS = (300, 600, 900)
TRAIN_SEED = 1001
N_PER_T = 20


def inputs(name):
    report = json.loads(AMBIENT.read_text())
    record = report["materials"][name]
    xyz = Path("data/nims_phonondb") / f"{name}.extxyz"
    path = OUT / f"{name}_ambient_nve.npz"
    if sha256(xyz) != record["source_sha256"] or sha256(path) != record["archive_sha256"]:
        raise ValueError(f"Inconsistent ambient inputs for {name}")
    atoms = read(xyz, index=0)
    atoms.calc = None
    a = record["anchor"]
    np.testing.assert_allclose(atoms.cell.array, a["cell_A"], rtol=0, atol=1e-10)
    shift = record["relaxation"]["sublattice_separation_change_A"]
    atoms.positions[:, 2] += np.where(atoms.numbers == atoms.numbers[0], 0.5, -0.5) * shift
    np.testing.assert_array_equal(atoms.positions.astype(np.float32), a["positions_A"])
    if record["initial"]["maxwell_seed"] != 2026:
        raise ValueError("Unexpected test seed")
    return atoms, record, path


def start(record, temp, device):
    # Retain the same normal-mode phases at all temperatures, including
    # exactly the archived draw at 300 K. COM is projected by the integrator.
    scale = math.sqrt(temp / 300)
    tau = torch.tensor(record["anchor"]["positions_A"], device=device, dtype=torch.float32)
    u, v = [
        torch.tensor(record["initial"][key], device=device, dtype=tau.dtype) * scale
        for key in ("displacement_A", "velocity_A_fs")
    ]
    return (tau + u) - tau, v


def thermal_draws(hessian, masses):
    vals, basis = modes(hessian, masses)
    generator = torch.Generator(device=masses.device).manual_seed(TRAIN_SEED)
    t = vals.new_tensor(TEMPS).repeat_interleave(N_PER_T)
    noise = torch.randn(
        len(t), basis.shape[0], device=vals.device, dtype=vals.dtype, generator=generator
    )
    # Rotate iid Cartesian noise into nontranslational normal modes so
    # arbitrary eigenvector signs or degenerate rotations cancel.
    coefficients = noise @ (basis * masses.double().sqrt().repeat_interleave(3)[:, None])
    amplitudes = coefficients * (t[:, None] * KB_EV_PER_K / vals).sqrt()
    return (amplitudes @ basis.T).reshape(len(t), -1, 3).to(masses), t


def label(oracle, name, atoms, path):
    with np.load(path) as data:
        hessian = torch.as_tensor(data["total_hessian"], device=oracle.device)
        masses = torch.as_tensor(data["latent_masses"], device=oracle.device)
    frames, temperatures = thermal_draws(hessian, masses)
    tau = masses.new_tensor(atoms.positions)
    positions = tau + frames
    energies, forces = [], []
    calls = oracle.force_calls
    snapshot = atoms.copy()
    for pos in positions:
        snapshot.positions[:] = pos.cpu().numpy()
        state = oracle.extract_state(snapshot)
        torch.testing.assert_close(state.pos, pos, rtol=0, atol=0)
        energies.append(state.energy)
        forces.append(state.forces)
    if oracle.force_calls - calls != len(frames):
        raise RuntimeError("Incorrect label count")
    dest = OUT / f"paper_{name}_train.npz"
    np.savez_compressed(
        dest,
        positions=positions.cpu().numpy(),
        temperatures_K=temperatures.cpu().numpy(),
        energy_eV=torch.stack(energies).cpu().numpy(),
        forces=torch.stack(forces).cpu().numpy(),
    )
    return dict(
        seed=TRAIN_SEED,
        frames_per_temperature=N_PER_T,
        n_frames=len(frames),
        n_oracle_calls=len(frames),
        labels_sha256=sha256(dest),
        distribution="independent mass-weighted harmonic Gaussian displacements",
        file=str(dest),
    )


def references(oracle, report, save):
    for name in SYSTEMS:
        atoms, record, path = inputs(name)
        info = report["references"].setdefault(name, {})
        log("Labelling independent thermal snapshots", name)
        info["training"] = label(oracle, name, atoms, path)
        info["300"] = dict(
            file=str(path),
            sha256=sha256(path),
            prefix="oracle_",
            reused=True,
            job_id=json.loads(AMBIENT.read_text())["job_id"],
        )
        save()
        for temp in TEMPS[1:]:
            log("Full oracle NVE", name, temp)
            cfg = LatentMDConfig(
                seed=2026, steps=200, dt_fs=1.0, temperature_K=temp, ensemble="nve"
            )
            u, v = start(record, temp, oracle.device)
            initial = atoms.copy()
            initial.positions[:] = (u.new_tensor(atoms.positions) + u).cpu().numpy()
            result = run_reference_oracle_md(oracle, initial, cfg, velocities=v)
            if result.n_oracle_calls != 201 or abs(float(result.temperatures_K[0]) - temp) > 0.001:
                raise RuntimeError("Invalid oracle trajectory")
            dest = OUT / f"paper_{name}_{temp}_oracle.npz"
            np.savez_compressed(
                dest,
                **{
                    k: value.cpu().numpy()
                    for k, value in vars(result).items()
                    if isinstance(value, torch.Tensor)
                },
            )
            info[str(temp)] = dict(
                file=str(dest),
                sha256=sha256(dest),
                prefix="",
                reused=False,
                ms_per_step=result.ms_per_step,
                n_oracle_calls=result.n_oracle_calls,
            )
            log("Finished", name, temp, result.ms_per_step, "ms/step")
            save()
