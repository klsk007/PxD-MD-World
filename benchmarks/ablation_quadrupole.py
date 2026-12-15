"""Checkpoint-only Ag control on a charge-neutral periodic vortex quadrupole."""

from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from he4_assembly import CAPTURE, CONTACT, COOLING, _image, _observables, _track
from he4_run import DT, MASS, Propagator

from pxd_md_world.superfluid import (
    LatentHamiltonian,
    OTGPEOracle,
    UnitarySymplecticIntegrator,
    UVComplexAutoencoder,
    mass_current,
    plaquette_winding,
)
from pxd_md_world.superfluid.oracle_ot_gpe import HBAR_EV_FS, HE4_MASS_AMU
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "outputs/superfluid_he4_models/he4_3d.pt"


def _models(config, device):
    pair = {k: config[k] for k in ("pair_depth", "pair_distance")}
    shape = tuple(config["fine_shape"])
    oracle = OTGPEOracle(
        shape, config["dx_fine_A"], impurity_width=config["impurity_width_A"], device=device, **pair
    )
    ae = UVComplexAutoencoder(shape, depth=1, device=device)
    h = LatentHamiltonian(
        ae.coarse_shape, config["dx_lat_A"], init_mode="uncalibrated", device=device, **pair
    )
    step = UnitarySymplecticIntegrator(h)
    ae_state, step_state, _ = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    for module, state in ((ae, ae_state), (step, step_state)):
        module.load_state_dict(state, strict=True)
        module.eval().requires_grad_(False)
    for module, name in ((ae, "ae_parameters"), (h, "parameters")):
        for key, weight in module.named_parameters():
            if not torch.equal(weight, weight.new_tensor(config[name][key])):
                raise ValueError(f"Checkpoint and Milestone 2 archive disagree on {name}.{key}")
    return oracle, ae, step


def _topology(edges, n):
    """Directed dual lattice graph. A +x crossing joins cube i−1 to cube i.

    Net signed steps divided by n give the homology of each periodic cycle.
    Multiple crossings at one cube leave the local connectivity ambiguous.
    """
    links = {}
    for x, y, z, axis, sign in edges.tolist():
        high = (x, y, z)
        low = list(high)
        low[axis] = (low[axis] - 1) % n
        a, b = (tuple(low), high) if sign > 0 else (high, tuple(low))
        if a in links or abs(sign) != 1:
            return None
        links[a] = (b, axis, sign)
    cycles = []
    while links:
        start = site = next(iter(links))
        delta = [0] * 3
        while site in links:
            site, axis, sign = links.pop(site)
            delta[axis] += sign
        if site != start:
            return None
        cycles.append([d // n for d in delta])
    return sorted(cycles)


def _axial_path(xyz, radii, box):
    """Longest captured subset satisfying the M2 chain criterion, in atoms."""
    ids = [i for i, r in enumerate(radii) if r is not None and r < CAPTURE]
    for size in range(len(ids), 1, -1):
        for group in combinations(ids, size):
            points = xyz[list(group)]
            dr = _image(points[:, None] - points[None], box)
            dist = np.linalg.norm(dr, axis=-1)
            bonds = np.triu(dist < CONTACT, k=1)
            if bonds.sum() != size - 1:
                continue
            adj = bonds | bonds.T
            if adj.sum(1).max() > 2 or not np.linalg.matrix_power(np.eye(size) + adj, size).all():
                continue
            if (np.abs(dr[bonds, 2]) / dist[bonds].clip(min=1e-12)).mean() > 0.8:
                return size
    return int(bool(ids))


def _summary(history):
    result = {}
    for key in ("captured_count", "largest_captured_cluster", "axial_path_atoms"):
        result["max_" + key] = max(history[key])
        result["final_" + key] = history[key][-1]
    for key in ("tracked_fraction", "target_tracked_fraction"):
        if key in history:
            result["min_" + key] = min(history[key])
            result["final_" + key] = history[key][-1]
            result["first_loss_" + key + "_ps"] = next(
                (t for t, f in zip(history["time_ps"], history[key]) if f < 1), None
            )
    result["final_z_alignment"] = history["z_alignment"][-1]
    result["any_six_atom_chain"] = any(history["six_atom_chain"])
    return result


@torch.no_grad()
def quadrupole(fast, device, snapshots, milestone):
    """One untethered 120 ps rollout. The CPU smoke uses the same checkpoint."""
    oracle, ae, step = _models(milestone["training"]["3d"], device)
    n, dx = oracle.shape[0], oracle.dx
    box = n * dx
    center = box / 4
    charges = [(1, 1, 1), (3, 1, -1), (1, 3, -1), (3, 3, 1)]
    vortices = [(x * center, y * center, q) for x, y, q in charges]
    # Keep the dipole azimuths and heights. Move the two outlying atoms inside 6 Å.
    radii = np.array([4.1, 5.8, 4.4, 5.3, 5.9, 4.8])
    theta = np.deg2rad([12, 70, 101, 205, 260, 286])
    heights = box * np.array([0.11, 0.28, 0.42, 0.56, 0.73, 0.87])
    xyz = np.stack((center + radii * np.cos(theta), center + radii * np.sin(theta), heights), -1)
    r = oracle.box.new_tensor(xyz)
    masses = r.new_full((6,), MASS)
    relax = 4 if fast else 560
    field = oracle.relax_ground_state(r, vortices=vortices, steps=relax, dt_fs=6.0)
    # Initial phase has no uniform twist. Localized Ag perturbations can
    # nevertheless bias the density-weighted mean flow and move the lines.
    flow = mass_current(field, dx).sum((0, 1, 2)) / field.abs().square().sum()
    flow = flow * (1e5 * ACCEL * HBAR_EV_FS / HE4_MASS_AMU)
    start = (ae.encode(field), r, torch.zeros_like(r))
    engine = Propagator(step, start, masses, drag_per_fs=COOLING)
    previous = r.new_full((n, 2), center)
    stop, stride = (4, 1) if fast else (8000, 80)
    gate = box / 8
    history, particles, cores, edges = {}, [], [], []
    for i in range(0, stop + 1, stride):
        latent, pos, _ = engine.advance(stride) if i else engine.state
        psi = ae.decode(latent)
        xyz = pos.remainder(box).cpu().numpy()
        candidate, core, _ = _track(psi, previous, dx)
        # M2 counted any positive crossing. In a quadrupole a second positive
        # line could silently replace missing slices of the target filament.
        fraction = float(np.isfinite(core[:, 0]).mean())
        jump = np.linalg.norm(_image(core - previous.cpu().numpy(), box), axis=1)
        valid = jump <= gate
        previous = torch.where(torch.as_tensor(valid[:, None], device=device), candidate, previous)
        core[~valid] = np.nan
        obs = _observables(xyz, core, dx, box)
        winding = torch.stack(
            [plaquette_winding(psi, axes) for axes in ((1, 2), (2, 0), (0, 1))], -1
        ).to(torch.int8)
        indices = winding.nonzero()
        rows = torch.cat([indices, winding[tuple(indices.T)][:, None]], dim=1).cpu().numpy()
        topology = _topology(rows, n)
        delta = _image(core[valid] - center, box)
        obs.update(
            time_ps=i * DT / 1000,
            tracked_fraction=fraction,
            target_tracked_fraction=float(valid.mean()),
            target_mean_displacement_xy_A=delta.mean(0).tolist() if len(delta) else None,
            target_bending_rms_A=float(np.linalg.norm(delta.std(0))) if len(delta) else None,
            axial_path_atoms=_axial_path(xyz, obs["radii_A"], box),
            cycle_windings_xyz=topology,
            four_axial_cycles=(
                None if topology is None else topology == [[0, 0, -1]] * 2 + [[0, 0, 1]] * 2
            ),
        )
        for key, value in obs.items():
            history.setdefault(key, []).append(value)
        edges.append(np.column_stack((np.full(len(rows), len(cores)), rows)).astype(np.int16))
        particles.append(xyz)
        cores.append(core)

    snapshots.update(
        q3_time_ps=np.asarray(history["time_ps"]),
        q3_xyz_A=np.asarray(particles),
        q3_core_xy_A=np.asarray(cores),
        q3_winding_edges=np.concatenate(edges, axis=0),
        q3_final_winding=winding.cpu().numpy(),
        q3_final_rho=(psi.abs().square() * (100 / oracle.rho0))
        .round()
        .clamp(0, 255)
        .byte()
        .cpu()
        .numpy(),
    )
    dipole = milestone["assembly"]
    saved = ROOT / "benchmarks/superfluid_he4_snapshots.npz"
    if hashlib.sha256(saved.read_bytes()).hexdigest() != milestone["snapshots_sha256"]:
        raise ValueError("Milestone 2 snapshots do not match the archive")
    with np.load(saved) as prior:
        paths = [
            _axial_path(x, rr, dipole["box_A"])
            for x, rr in zip(prior["ag3_xyz_A"], dipole["radii_A"], strict=True)
        ]
    return dict(
        **history,
        checkpoint=str(CHECKPOINT.relative_to(ROOT).as_posix()),
        checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        fine_shape=oracle.shape,
        latent_shape=ae.coarse_shape + (1,),
        box_A=box,
        dx_A=dx,
        dt_fs=DT,
        steps=stop,
        sample_stride_steps=stride,
        latent_full_s=engine.seconds,
        mass_amu=MASS,
        momentum_cooling_per_fs=COOLING,
        initial_speed_m_s=0.0,
        initial_mean_superflow_m_s=flow.tolist(),
        initial_xyz_A=particles[0].tolist(),
        final_xyz_A=particles[-1].tolist(),
        initial_radii_to_imprint_A=radii.tolist(),
        imprinted_vortices_xy_charge=vortices,
        kelvin_seed_A=0.0,
        preparation=f"{relax} fixed-phase imaginary-time steps of 6 fs with six Ag. "
        "No imposed drift or core restraints during propagation.",
        contact_cutoff_A=CONTACT,
        capture_cutoff_A=CAPTURE,
        chain_definition=dipole["chain_definition"],
        axial_path_definition="Largest captured subset forming an unbranched contact path "
        "with mean |dz|/r > 0.8. A lone captured atom counts as one.",
        core_tracking="M2 tracked_fraction counts slices with any positive winding. "
        "Target tracking and capture require the nearest bilinear zero within L/8 of the "
        "last accepted position per slice. Missing radii are null.",
        tracking_gate_A=gate,
        topology="Periodic directed dual lattice cycles at sampled frames. Null denotes "
        "ambiguous crossings. Preserved winding cannot exclude transient reconnections.",
        winding_edge_columns=["frame", "i", "j", "k", "normal_axis_0x_1y_2z", "charge"],
        snapshot_density=dipole["snapshot_density"],
        summary=_summary(history),
        dipole_summary=_summary(dict(dipole, axial_path_atoms=paths)),
        dipole_axial_path_atoms=paths,
        comparison="One trajectory per geometry. The quadrupole also removes the Kelvin seed, "
        "changes two initial radii and uses fixed phase throughout preparation.",
    )
