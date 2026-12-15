"""Pinning and aggregation of six Ag-like particles on a periodic vortex dipole."""

from __future__ import annotations

import math

import numpy as np
import torch
from he4_run import DT, MASS, Propagator

from pxd_md_world.superfluid import plaquette_winding, pseudo_vorticity

CAPTURE = 1.5
CONTACT = 3.5
COOLING = 1 / 20_000  # fs^-1, isotropic zero-temperature momentum damping


def _image(dr, box):
    return dr - box * np.rint(dr / box)


def _prepare(oracle, ae, hamiltonian, fast):
    """Equal-mass particles at rest, with no tethers or imposed inflow."""
    d = len(oracle.shape)
    box = oracle.dx * oracle.shape[0]
    mid = (box + oracle.dx) / 2
    vortices = [(mid, mid, 1), (oracle.dx / 2, mid, -1)]
    # Use a distinct azimuth and height for each particle. Scale down the
    # initial cloud only in the small CPU smoke-test boxes.
    radii = np.array([4.1, 6.7, 4.4, 5.3, 7.8, 4.8]) * min(1, box / 28.8)
    theta = np.deg2rad([12, 70, 101, 205, 260, 286] if d == 3 else [4, 65, 124, 180, 245, 304])
    coords = [mid + radii * np.cos(theta), mid + radii * np.sin(theta)]
    if d == 3:
        coords.append(box * np.array([0.11, 0.28, 0.42, 0.56, 0.73, 0.87]))
    r = oracle.box.new_tensor(np.stack(coords, -1))
    m = r.new_full((6,), MASS)
    opts = dict(vortices=vortices, steps=4 if fast else 320, dt_fs=6.0)

    # Compare one static particle on and far from the core at the same N
    # and fixed winding phase, independently of the mobile trajectories.
    def pinned_energy(y):
        probe = r.new_full((1, d), mid)
        probe[0, 1] = y
        field = oracle.relax_ground_state(probe, **opts)
        args = probe, torch.zeros_like(probe), m[:1]
        return torch.stack(
            [
                oracle.energy(field, *args),
                hamiltonian.energy(ae.encode(field), *args),
            ]
        )

    pinning = (pinned_energy(mid) - pinned_energy(mid + box / 4)).tolist()
    psi = oracle.relax_ground_state(**opts)
    if d == 3:
        # Seed a periodic Kelvin displacement by translating the transverse
        # slice spectrally. Relax again in the presence of all six atoms.
        angle = torch.arange(psi.shape[2], device=r.device, dtype=r.dtype) * (
            2 * math.pi / psi.shape[2]
        )
        phase = 0.30 * (oracle.k[..., 0] * angle.cos() + oracle.k[..., 1] * angle.sin())
        psi = torch.fft.ifft2(torch.fft.fft2(psi, dim=(0, 1)) * torch.exp(-1j * phase), dim=(0, 1))
    psi = oracle.relax_ground_state(r, psi=psi, steps=4 if fast else 240, dt_fs=6.0)
    return (psi, r, torch.zeros_like(r)), m, mid, pinning


def _track(psi, previous, dx):
    """Follow the nearest positive winding on each z plane, then refine its zero."""
    n = psi.shape[0]
    volume = psi if psi.ndim == 3 else psi[..., None]
    winding = plaquette_winding(volume)
    axis = torch.arange(n, dtype=psi.real.dtype, device=psi.device)
    offset = (axis[:, None, None] + 0.5) * dx - previous[None]
    offset = offset - (n * dx) * torch.round(offset / (n * dx))
    d2 = offset[:, None, :, 0].square() + offset[None, :, :, 1].square()
    d2 = d2.masked_fill(winding <= 0, torch.inf)
    best, idx = d2.flatten(0, 1).min(0)
    i, j = idx // n, idx % n
    k = torch.arange(len(i), device=i.device)
    ii, jj = (i + 1) % n, (j + 1) % n
    # Bilinear interpolation f(x,y) = a + bx + cy + dxy in the plaquette.
    a = volume[i, j, k]
    b, c = volume[ii, j, k] - a, volume[i, jj, k] - a
    d = volume[ii, jj, k] - a - b - c
    x = y = torch.full_like(best, 0.5)
    for _ in range(5):
        f = a + b * x + c * y + d * x * y
        fx, fy = b + d * y, c + d * x
        det = (fx.conj() * fy).imag
        det = torch.where(det.abs() > 1e-15, det, 1.0)
        x = (x - (f.conj() * fy).imag / det).clamp(0, 1)
        y = (y - (fx.conj() * f).imag / det).clamp(0, 1)
    xy = (torch.stack([i + x, j + y], -1) * dx) % (n * dx)
    # A missing line segment must not be replaced by a guessed center.
    valid = torch.isfinite(best)
    next_reference = torch.where(valid[:, None], xy, previous)
    curl = pseudo_vorticity(psi, dx)
    curl = curl[..., 2] if psi.ndim == 3 else curl[..., None]
    core = xy.masked_fill(~valid[:, None], torch.nan)
    stats = torch.stack([a.abs().square(), curl[i, j, k]], -1)
    stats = stats.masked_fill(~valid[:, None], torch.nan).nanmean(0)
    return next_reference, core.cpu().numpy(), stats.cpu().numpy()


def _observables(xyz, core, dx, box):
    """Transverse distances at the particles' heights and periodic contact graph."""
    z = xyz[:, 2] / dx if xyz.shape[1] == 3 else np.zeros(len(xyz))
    k = np.floor(z).astype(int) % len(core)
    xy = core[k] + _image(core[(k + 1) % len(core)] - core[k], box) * (z % 1)[:, None]
    radii = np.linalg.norm(_image(xyz[:, :2] - xy, box), axis=-1)
    dr = _image(xyz[:, None] - xyz[None], box)
    rr = np.linalg.norm(dr, axis=-1)
    pairs = np.triu(rr < CONTACT, k=1)
    captured = radii < CAPTURE
    bonds = pairs & captured[:, None] & captured[None]
    adj = bonds | bonds.T
    # A linear chain of six requires a single, unbranched path in the
    # captured subset. Report alignment separately from connectivity.
    connected = np.linalg.matrix_power(np.eye(len(xyz)) + adj, len(xyz)) > 0
    largest = int((connected.sum(1) * captured).max())
    alignment = None
    if pairs.any() and xyz.shape[1] == 3:
        alignment = float(np.mean(np.abs(dr[pairs, 2]) / rr[pairs].clip(min=1e-12)))
    chain = (
        largest == len(xyz)
        and bonds.sum() == len(xyz) - 1
        and adj.sum(1).max() <= 2
        and alignment is not None
        and alignment > 0.8
    )
    return {
        "radii_A": [float(rad) if np.isfinite(rad) else None for rad in radii],
        "captured_count": int(captured.sum()),
        "contacts": int(pairs.sum()),
        "closest_pair_A": float(rr[np.triu_indices(len(xyz), k=1)].min()),
        "largest_captured_cluster": largest,
        "z_alignment": alignment,
        "six_atom_chain": bool(chain),
    }


@torch.no_grad()
def assembly(oracle, ae, step, fast, snapshots):
    """Measure matched-prefix cost, trajectory error and long-horizon assembly."""
    d = len(oracle.shape)
    box = oracle.dx * oracle.shape[0]
    initial, masses, mid, pinning = _prepare(oracle, ae, step.hamiltonian, fast)
    dt_ps = DT / 1000
    stop = 12 if fast else (8000 if d == 3 else 2000)
    prefix = 4 if fast else 1000
    stride = 1 if fast else (80 if d == 3 else 20)
    common = set(range(0, prefix + 1, min(stride, 40)))
    frames = set(range(0, stop + 1, stride))
    shared, seconds, history, arrays = [], [], {}, {}
    for reference in (True, False):
        start = tuple(item.clone() for item in initial)
        if not reference:
            start = (ae.encode(start[0]), *start[1:])
        engine = Propagator(oracle if reference else step, start, masses, drag_per_fs=COOLING)
        previous = masses.new_full((oracle.shape[2] if d == 3 else 1, 2), mid)
        joint = {"xyz": [], "radii": []}
        last = 0
        for i in sorted(common if reference else common | frames):
            field, r, _ = engine.advance(i - last) if i else engine.state
            last = i
            if i == prefix:
                seconds.append(float(engine.seconds))
            psi = field if reference else ae.decode(field)
            previous, core, stats = _track(psi, previous, oracle.dx)
            xyz = r.remainder(box).cpu().numpy()
            obs = _observables(xyz, core, oracle.dx, box)
            if i in common:
                joint["xyz"].append(xyz)
                joint["radii"].append(obs["radii_A"])
            if not reference and i in frames:
                obs["time_ps"] = i * dt_ps
                obs["core_cell_rho_rel"] = (
                    float(stats[0] / oracle.rho0) if np.isfinite(stats[0]) else None
                )
                obs["core_cell_pseudo_vorticity"] = (
                    float(stats[1]) if np.isfinite(stats[1]) else None
                )
                obs["tracked_fraction"] = float(np.isfinite(core[:, 0]).mean())
                for key, value in obs.items():
                    history.setdefault(key, []).append(value)
                rho = (psi.abs().square() * (100 / oracle.rho0)).round().clamp(0, 255)
                for key, value in (
                    ("xyz_A", xyz),
                    ("core_xy_A", core),
                    ("rho", rho.byte().cpu().numpy()),
                ):
                    arrays.setdefault(key, []).append(value)
        shared.append(joint)
    prefix_ps = prefix * dt_ps
    arrays["time_ps"] = history["time_ps"]
    arrays["oracle_xyz_A"] = shared[0]["xyz"]
    if d == 3:
        heights = np.asarray(arrays["xyz_A"])[..., 2]
        travel = np.cumsum(_image(np.diff(heights, axis=0), box), axis=0)
        history["axial_rms_displacement_A"] = [0.0, *np.sqrt((travel**2).mean(1)).tolist()]
    for key, value in arrays.items():
        snapshots[f"ag{d}_{key}"] = np.asarray(value)
    dr = _image(np.subtract(shared[0]["xyz"], shared[1]["xyz"]), box)
    rr = np.asarray([s["radii"] for s in shared], dtype=float)
    diff = rr[0] - rr[1]
    return {
        **history,
        "box_A": box,
        "dx_A": oracle.dx,
        "mass_amu": MASS,
        "initial_speed_m_s": 0.0,
        "imprinted_vortices_xy_charge": [[mid, mid, 1], [oracle.dx / 2, mid, -1]],
        "kelvin_seed_A": 0.30 if d == 3 else 0.0,
        "momentum_cooling_per_fs": COOLING,
        "pinning_eV": pinning[0],
        "latent_pinning_eV": pinning[1],
        "pinning_definition": (
            "Single particle on axis minus L/4 off axis at fixed straight dipole phase. "
            "Oracle-relaxed fields evaluated directly and after encoding."
        ),
        "contact_cutoff_A": CONTACT,
        "capture_cutoff_A": CAPTURE,
        "chain_definition": "Six captured atoms in an unbranched contact path with mean |dz|/r > 0.8",
        "core_tracking": "Nearest positive winding on each transverse slice, bilinear zero",
        "snapshot_density": "Decoded rho/rho0 times 100 rounded to uint8, saturated at 255",
        "initial_xyz_A": arrays["xyz_A"][0].tolist(),
        "final_xyz_A": arrays["xyz_A"][-1].tolist(),
        "oracle_time_ps": [i * dt_ps for i in sorted(common)],
        "oracle_radii_A": shared[0]["radii"],
        "matched_radii_A": shared[1]["radii"],
        "radial_rmse_A": float(np.nanmean(diff**2) ** 0.5) if np.isfinite(diff).any() else None,
        "matched_radial_samples": int(np.isfinite(diff).sum()),
        "particle_rmse_A": float(np.mean(np.sum(dr**2, axis=-1)) ** 0.5),
        "oracle_prefix_s": seconds[0],
        "latent_prefix_s": seconds[1],
        "oracle_ms_per_ps": 1000 * seconds[0] / prefix_ps,
        "latent_ms_per_ps": 1000 * seconds[1] / prefix_ps,
        "speedup": seconds[0] / seconds[1],
        "latent_full_s": float(engine.seconds),
    }
