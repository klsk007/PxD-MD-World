"""Zero-shot FCC Al checks before pumping the frozen, fixed-volume anchor."""

import math
from time import perf_counter

import torch
from ambient_anchor import prepare_anchor
from ambient_dynamics import summarize, validate
from ase.build import bulk
from epc_ttm_common import initial
from run_hyd81_300k_gpu_bench import (
    log,
    modes,
    pressure,
)
from scipy.optimize import brentq

from pxd_md_world import (
    EV_PER_AMU_A2_TO_A_PER_FS2,
    LatentMDConfig,
    LatentVariationalMD,
    compute_vdos,
)

# Approximate ambient benchmarks specified in EPC_TTM_VALIDATION_SPEC.md §3.1.
REFERENCE_A = 4.05
REFERENCE_THz = 9.6


def _relax(oracle, report):
    """FCC has no internal parameter. Find the nearest zero of hydrostatic stress."""
    atoms = bulk("Al", "fcc", a=REFERENCE_A, cubic=True).repeat((2, 2, 2))
    scan = []

    def stress_at(a):
        atoms.set_cell([2 * a] * 3, scale_atoms=True)
        state = oracle.extract_state(atoms, compute_stress=True)
        p = pressure(state)
        scan.append([a, p])
        log("Al lattice (Å), pressure (GPa)", a, p)
        return state

    p0 = pressure(stress_at(REFERENCE_A))
    for width in (0.1, 0.2, 0.4, 0.6):
        end = REFERENCE_A + math.copysign(width, p0)
        if p0 * pressure(stress_at(end)) <= 0:
            lo, hi = sorted([REFERENCE_A, end])
            a = brentq(lambda x: pressure(stress_at(x)), lo, hi, xtol=1e-6)
            break
    else:
        raise RuntimeError(f"Could not bracket the Al equilibrium lattice constant: {scan}")
    state = stress_at(a)
    p = pressure(state)
    fmax = float(state.forces.norm(dim=-1).max())
    if not (abs(p) < 0.1 and fmax < 0.001):
        raise RuntimeError(f"Nonstationary Al reference: {p} GPa, {fmax} eV/Å")
    report.update(
        lattice_A=a,
        pressure_GPa=p,
        fmax_eV_per_A=fmax,
        relaxation=dict(
            reference_lattice_A=REFERENCE_A,
            lattice_error_percent=100 * (a / REFERENCE_A - 1),
            pressure_scan_A_GPa=scan,
            stress_eV_per_A3=state.stress.tolist(),
            reference="EPC_TTM_VALIDATION_SPEC.md §3.1",
        ),
    )
    return atoms


def _audit(oracle, atoms, run):
    """Compare raw potential energies and force components, with no fitted offset."""
    frame = atoms.copy()
    steps = [round(i * (len(run.positions) - 1) / 15) for i in range(16)]
    before = oracle.force_calls
    force_errors, energy_errors = [], []
    for i in steps:
        # Rebuild neighbors at the actual instantaneous coordinates.
        frame.positions[:] = run.positions[i].cpu().numpy()
        state = oracle.extract_state(frame)
        force_errors.append(1000 * (run.forces[i].double() - state.forces))
        energy_errors.append(
            1000 * (run.potential_energies_eV[i].double() - state.energy) / len(frame)
        )
    if oracle.force_calls - before != len(steps):
        raise RuntimeError("Incomplete Al audit")
    df, de = torch.stack(force_errors), torch.stack(energy_errors)
    return dict(
        steps=steps,
        oracle_calls=oracle.force_calls - before,
        force_rmse_meV_per_A=float(df.square().mean().sqrt()),
        energy_rmse_meV_per_atom=float(de.square().mean().sqrt()),
        frame_force_rmse_meV_per_A=df.square().mean((1, 2)).sqrt().tolist(),
        frame_energy_error_meV_per_atom=de.tolist(),
    )


def prepare_al(oracle, report):
    """Return a fixed FCC anchor and its 93 mass-normalized vibrational modes."""
    atoms = _relax(oracle, report)
    torch.cuda.synchronize()
    start = perf_counter()
    anchor, hessian, info = prepare_anchor(oracle, atoms, step=0.003)
    torch.cuda.synchronize()
    info["setup_ms"] = (perf_counter() - start) * 1000
    info["independent_fd_relative_errors"] = validate(anchor, hessian)
    info["validation_calls"] = 4
    values, vectors = modes(hessian, anchor.masses)
    if len(values) != 93 or not (values > 0).all():
        raise RuntimeError("Expected 93 stable Al modes")
    freq = (values * EV_PER_AMU_A2_TO_A_PER_FS2).sqrt() * (1000 / (2 * math.pi))
    info.update(
        mass_weighted_eigenvalues_eV_per_A2_amu=values.tolist(),
        frequencies_THz=freq.tolist(),
        positions_A=anchor.tau.tolist(),
    )
    report["anchor"] = info
    log("Al folded acoustic modes (THz)", float(freq.min()), float(freq.max()))

    cfg = LatentMDConfig(steps=1000, dt_fs=1.0, ensemble="nve", mode="xl_bomd", seed=2026)
    u, v = initial(anchor, values, vectors, cfg.seed)
    run = LatentVariationalMD(anchor, cfg).run(velocities=v, u0=u)
    if run.n_oracle_calls or run.n_reanchors:
        raise RuntimeError("Unexpected oracle call in fixed-anchor Al NVE")
    report["nve"] = dict(
        **summarize(run),
        max_displacement_A=float((run.positions - anchor.tau).norm(dim=2).max()),
        phase_space_seed=cfg.seed + 1000000,
    )
    log("Al NVE", report["nve"])
    # Window the finite VACF input to suppress leakage. The 99% quantile
    # characterizes the trajectory and is distinct from the largest eigenfrequency.
    v = run.velocities.double()
    window = torch.hann_window(len(v), periodic=False, device=v.device, dtype=v.dtype)
    bins, power = compute_vdos((v - v.mean(0)) * window[:, None, None], cfg.dt_fs)
    cumulative = power.cumsum(0)
    report["vdos"] = dict(
        frequency_THz=bins.tolist(),
        power=power.tolist(),
        window="demean velocities, symmetric Hann, zero-pad to twice the frame count",
        power_99pct_THz=float(bins[torch.searchsorted(cumulative, 0.99 * cumulative[-1])]),
        harmonic_cutoff_THz=float(freq.max()),
        reference_cutoff_THz=REFERENCE_THz,
        reference="EPC_TTM_VALIDATION_SPEC.md §3.1",
        harmonic_cutoff_error_percent=100 * (float(freq.max()) / REFERENCE_THz - 1),
    )
    report["oracle_audit"] = _audit(oracle, atoms, run)
    log("Al NVE oracle audit", report["oracle_audit"])
    return anchor, values, vectors
