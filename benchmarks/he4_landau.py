"""Held-out tows, free silver trajectories and a thermal vortex dipole.

The critical speed inferred from a homogeneous dispersion is a separate
observable from the signed force on a finite obstacle started from rest.
"""

import copy
import math

import numpy as np
import torch
from he4_run import DT as DT_FS, MASS, Propagator

from pxd_md_world.superfluid import (
    ANGSTROM_PER_FS_TO_M_S,
    SPGPEThermostat,
    plaquette_winding,
)
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL

SPEEDS = (20, 35, 48, 55, 62, 75, 95, 120)
FREE_SPEEDS = (35, 120)


def _number(value):
    x = float(value)
    return x if math.isfinite(x) else None


def _initial(solver, oracle, ae, psi, r, masses, speed):
    field = psi.clone() if solver is oracle else ae.encode(psi)
    velocity = r.new_tensor([[speed / ANGSTROM_PER_FS_TO_M_S, 0.0]])
    return field, r.clone(), masses[:, None] * velocity


def _tow(oracle, ae, solvers, psi, r, masses, fast, snapshots):
    steps, stride = (5, 1) if fast else (2000, 20)
    # Exclude the initial acceleration transient from a second, independently
    # reported average. Keep the sign so fluctuations are not rectified.
    skip = 1 if fast else 320
    series = {
        name: {key: [] for key in solvers}
        for name in (
            "drag_eV_A",
            "late_drag_eV_A",
            "max_vortex_pairs",
            "max_detached_pairs",
            "late_roton_band_power",
        )
    }
    traces = {}
    radius = oracle.k.norm(dim=-1)
    shell = (radius >= 1.70) & (radius <= 2.15)
    grid = torch.stack(
        torch.meshgrid(*(torch.arange(n, device=r.device) for n in oracle.shape), indexing="ij"),
        dim=-1,
    )
    centers = (grid.to(r) + 0.5) * oracle.dx
    frames = {"wake_density": [], "wake_winding": [], "wake_position_A": []}
    snapshots["wake_speed_m_s"] = np.array(FREE_SPEEDS)
    snapshots["wake_time_ps"] = np.arange(0, steps + 1, stride) * DT_FS / 1000
    snapshots["wake_box_A"] = np.array(float(oracle.box[0]))

    for speed in SPEEDS:
        for key, solver in solvers.items():
            state = _initial(solver, oracle, ae, psi, r, masses, speed)
            engine = Propagator(solver, state, masses, tow=True)
            save = key == "cslwm" and speed in FREE_SPEEDS
            pairs, detached, power = [], [], []
            if save:
                for values in frames.values():
                    values.append([])
            for i in range(0, steps + 1, stride):
                if i:
                    engine.advance(stride)
                if i == skip:
                    startup = engine.impulse[0, 0].clone()
                field, position, _ = engine.state
                field = field if solver is oracle else ae.decode(field)
                density = field.abs().square() / oracle.rho0
                winding = plaquette_winding(field)
                delta = centers - position[0]
                delta -= oracle.box * (delta / oracle.box).round()
                outside = delta.square().sum(-1) > 3.0**2
                pairs.append(winding.abs().sum() // 2)
                detached.append(
                    torch.minimum(
                        ((winding == 1) & outside).sum(), ((winding == -1) & outside).sum()
                    )
                )
                if i == 0:
                    static = torch.fft.fftn(density - 1, norm="forward")
                elif i > skip:
                    # Subtract the static density depression translated with
                    # the obstacle. Otherwise it also contributes in the annulus.
                    shifted = static * torch.exp(-1j * (oracle.k @ (position[0] - r[0])))
                    residual = torch.fft.fftn(density - 1, norm="forward") - shifted
                    power.append((residual.abs().square() * shell).sum())
                if save:
                    frames["wake_density"][-1].append(density.half())
                    frames["wake_winding"][-1].append(winding.to(torch.int8))
                    frames["wake_position_A"][-1].append(position[0].clone())
            impulse = engine.impulse[0, 0]
            series["drag_eV_A"][key].append(_number(-impulse / (steps * DT_FS)))
            late = (startup - impulse) / ((steps - skip) * DT_FS)
            series["late_drag_eV_A"][key].append(_number(late))
            band_power = _number(torch.stack(power).mean())
            series["late_roton_band_power"][key].append(band_power)
            for metric, samples in (("max_vortex_pairs", pairs), ("max_detached_pairs", detached)):
                count = int(torch.stack(samples).max()) if band_power is not None else None
                series[metric][key].append(count)
            if speed in FREE_SPEEDS:
                traces.setdefault(key, {})[str(speed)] = {
                    "pairs": torch.stack(pairs).tolist() if band_power is not None else None,
                    "detached": torch.stack(detached).tolist() if band_power is not None else None,
                }
        print(
            f"Tow {speed} m/s, mean signed drag (eV/Å)",
            {k: v[-1] for k, v in series["drag_eV_A"].items()},
            flush=True,
        )
    for key, values in frames.items():
        snapshots[key] = torch.stack([torch.stack(row) for row in values]).cpu().numpy()
    return {
        **series,
        "speed_m_s": list(SPEEDS),
        "tow_ps": steps * DT_FS / 1000,
        "late_start_ps": skip * DT_FS / 1000,
        "wake_interval_ps": stride * DT_FS / 1000,
        "wake_pair_traces": traces,
        "drag_definition": "Minus time-averaged force on the particle along +x, from rest.",
        "detached_definition": "Both winding signs more than 3 Å from the towed center.",
        "power_definition": (
            "Late mean sum of squared Fourier-series amplitudes of the relative density "
            "minus translated initial profile at 1.70–2.15 Å^-1. Not a mode identification."
        ),
    }


def _free(oracle, ae, solvers, psi, r, masses, fast):
    steps, extended, stride = (6, 9, 1) if fast else (2000, 3000, 20)
    times = np.arange(0, extended + 1, stride) * DT_FS / 1000
    conservation = {
        "time_ps": times.tolist(),
        "steps": extended,
        "initial_speed_m_s": FREE_SPEEDS[-1],
        "energy_definition": (
            "Signed change divided by absolute initial total Hamiltonian. Oracle uses "
            "its own H. Both latent trajectories are evaluated with learned CS-LWM H."
        ),
    }
    elapsed = {key: 0.0 for key in solvers}
    kinetic = {key: [] for key in solvers}
    for speed in FREE_SPEEDS:
        for key, solver in solvers.items():
            state = _initial(solver, oracle, ae, psi, r, masses, speed)
            engine = Propagator(solver, state, masses, tow=False)
            monitor = speed == FREE_SPEEDS[-1]
            h = oracle if solver is oracle else solvers["cslwm"].hamiltonian
            ke, number, energy = [], [], []
            for i in range(0, (extended if monitor else steps) + 1, stride):
                if i:
                    engine.advance(stride)
                field, position, momentum = engine.state
                if i == steps:
                    elapsed[key] += engine.seconds
                if i <= steps:
                    ke.append((momentum.square() / masses[:, None]).sum() / (2 * ACCEL))
                if monitor:
                    number.append(field.abs().square().sum() * h.dv)
                    energy.append(h.energy(field, position, momentum, masses))
            ratio = (torch.stack(ke) / ke[0]).cpu().tolist()
            kinetic[key].append(
                {
                    "initial_speed_m_s": speed,
                    "initial_kinetic_eV": float(ke[0]),
                    "retention": _number(ratio[-1]),
                    "retention_trace": list(map(_number, ratio)),
                }
            )
            if monitor:
                dn = (torch.stack(number) - number[0]) / number[0]
                de = (torch.stack(energy) - energy[0]) / energy[0].abs()
                conservation[key] = {
                    "initial_number": float(number[0]),
                    "initial_energy_eV": float(energy[0]),
                    "norm_drift": list(map(_number, dn.cpu().tolist())),
                    "energy_drift": list(map(_number, de.cpu().tolist())),
                    "max_abs_norm_drift": _number(dn.abs().max()),
                    "max_abs_energy_drift": _number(de.abs().max()),
                    "energy_peak_to_peak": _number(de.max() - de.min()),
                }
    duration = len(FREE_SPEEDS) * steps * DT_FS / 1000
    return {
        "free": {
            "steps": steps,
            "time_ps": times[: steps // stride + 1].tolist(),
            "particle_kinetic_energy": kinetic,
        },
        "conservation": conservation,
        "timing_seconds": elapsed,
        "timing_description": (
            "Synchronized free propagation only, summed over the first "
            f"{steps} macrosteps for both speeds. Excludes setup, encoding and diagnostics."
        ),
        "ms_per_ps": {key: 1000 * value / duration for key, value in elapsed.items()},
        "speedup": elapsed["oracle"] / elapsed["cslwm"],
    }


def _friction(oracle, ae, step, fast):
    # Scale the fitted energy to a 128 Å slab. K*δρ and g3*δρ² stay
    # unchanged and the independent thermal noise averages along a line.
    slab = 128.0
    model = copy.deepcopy(step)
    h = model.hamiltonian
    h.rho0 *= slab
    h.reference.mul_(slab)
    h.kernel.div_(slab)
    h.density_weights.div_(slab)
    h.g3.div_(slab**2)
    assert h.init_mode == "uncalibrated"
    center = float(oracle.box[0]) * 0.5 + 0.5 * h.dx
    vortices = [(center + sign * 3 * h.dx, center, sign) for sign in (-1, 1)]
    field = oracle.relax_ground_state(vortices=vortices, steps=5 if fast else 250, dt_fs=8)
    initial = ae.encode(field) * math.sqrt(slab)
    r = h.q.new_empty(0, 2)
    masses = r.new_empty(0)
    steps, stride = (6, 1) if fast else (1000, 10)
    separations, counts = {}, {}
    for temperature in (0.0, 1.6, 1.95):
        bath = SPGPEThermostat(model, temperature, normal_velocity=r.new_zeros(2))
        engine = Propagator(bath, (initial.clone(), r, r.clone()), masses, tow=False)
        d, n = [], []
        for i in range(0, steps + 1, stride):
            if i:
                engine.advance(stride)
            decoded = ae.decode(engine.state[0] / math.sqrt(slab))
            winding = plaquette_winding(decoded)
            cores = torch.nonzero(winding)
            n.append(len(cores))
            if len(cores) == 2:
                delta = (cores[1] - cores[0]).abs().to(r) * oracle.dx
                d.append(float(torch.minimum(delta, oracle.box - delta).norm()))
            else:
                d.append(0.0 if len(cores) == 0 else None)
        separations[str(temperature)] = d
        counts[str(temperature)] = n
    return {
        "time_ps": (np.arange(0, steps + 1, stride) * DT_FS / 1000).tolist(),
        "separation_A": separations,
        "vortex_counts": counts,
        "slab_A": slab,
        "gamma0": 1.0,
        "definition": (
            "One realization per temperature. Minimum-image separation of two decoded "
            "winding plaquettes, zero when none remain and null for ambiguous counts."
        ),
    }


@torch.no_grad()
def landau(oracle, ae, step, baseline, fast, snapshots):
    """Run disjoint 2D tests without updating either fitted dynamics model."""
    solvers = {"oracle": oracle, "cslwm": step, "baseline": baseline}
    r = oracle.box.new_tensor([[0.225, 0.507]]) * oracle.box
    masses = r.new_tensor([MASS])
    psi = oracle.relax_ground_state(r, steps=6 if fast else 500, dt_fs=8)
    report = {
        "mass_amu": float(masses[0]),
        "initial_position_A": r[0].tolist(),
        "macro_dt_fs": DT_FS,
        **_tow(oracle, ae, solvers, psi, r, masses, fast, snapshots),
        **_free(oracle, ae, solvers, psi, r, masses, fast),
        "friction": _friction(oracle, ae, step, fast),
    }
    return report
