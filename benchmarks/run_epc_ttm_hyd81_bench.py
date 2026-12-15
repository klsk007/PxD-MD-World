"""Paired Wannier and equal-trace TTM-MD. Submit via hpc/epc_ttm_validation.sh."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import torch
from ase.io import read
from ase.optimize import LBFGS
from epc_ttm_common import ensemble, save, setup, two_temperature
from epc_wannier import wannier
from run_hyd81_300k_gpu_bench import (
    R,
    FixedCellCalculator,
    full_hessian,
    log,
    modes,
    prepare,
    pressure,
    relax,
    sha256,
)
from scipy.optimize import brentq

from pxd_md_world import (
    EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL,
    KB_EV_PER_K,
    TTMConfig,
    build_isotropic_friction,
    build_latent_anchor,
)

SOURCE = R / "PxD_EPC/hydride_vasp_v1/groups/CaH6_185GPa/ref/POSCAR"


def relax_cah6(oracle, report):
    atoms = read(SOURCE, format="vasp")
    if sorted(atoms.numbers) != [1] * 12 + [20, 20]:
        raise ValueError("Expected two formula units of CaH6")
    a = 3.4276589176021077
    atoms.set_cell([a] * 3, scale_atoms=True)
    atoms.calc = FixedCellCalculator(oracle)
    opt = LBFGS(atoms, logfile="-")
    if not opt.run(fmax=1e-3, steps=200):
        raise RuntimeError("Fixed-cell LBFGS did not converge")
    atoms.calc = None
    state = oracle.extract_state(atoms, compute_stress=True)
    p = pressure(state)
    fmax = float(state.forces.norm(dim=-1).max())
    if abs(p - 185) > 0.1 or fmax >= 0.001:
        raise RuntimeError("Pressure or residual force out of range")
    report.update(
        lattice_A=a,
        pressure_GPa=p,
        fmax_eV_per_A=fmax,
        source=str(SOURCE),
        source_sha256=sha256(SOURCE),
        relaxed_positions_A=state.pos.tolist(),
        lbfgs_steps=opt.nsteps,
        stress_eV_per_A3=state.stress.tolist(),
        equilibrium_energy_eV=float(state.energy),
    )
    return atoms


def prepare_cah6(oracle, atoms, report):
    """Validate the 1 mÅ production Hessian against an independent 10 mÅ stencil.

    Half-step differences of the FP32 forces are noisy for CaH6. Measure that
    sensitivity explicitly, and check the full spectrum at a larger step.
    """
    oracle.capture = []
    torch.cuda.synchronize()
    start = perf_counter()
    anchor = build_latent_anchor(oracle, atoms, hessian_method="fd", fd_step=0.001)
    torch.cuda.synchronize()
    elapsed = 1000 * (perf_counter() - start)
    h, asym = full_hessian(oracle.capture, anchor.fd_step)
    oracle.capture = None
    values, vectors = modes(h, anchor.masses)
    calls = oracle.force_calls

    def at(u):
        return oracle.extract_state(anchor.reference.graph_at(anchor.tau + u.to(anchor.tau)))

    checks = []
    for step in (0.0005, 0.005, 0.01, 0.02):
        errors = []
        for index in (0, len(values) // 2, len(values) - 1):
            direction = vectors[:, index] / vectors[:, index].norm()
            u = step * direction.reshape_as(anchor.tau)
            measured = (at(-u).forces - at(u).forces).flatten().double() / (2 * step)
            expected = h @ direction
            errors.append(float((measured - expected).norm() / expected.norm()))
        log("CaH6 directional check", step, errors)
        checks.append(dict(step_A=step, relative_errors=errors))

    direction = vectors[:, -1].reshape_as(anchor.tau)
    direction = direction / direction.norm()
    minus, zero, plus = [at(t * direction) for t in (0.029, 0.03, 0.031)]
    force = float((zero.forces * direction).sum())
    numeric = float((minus.energy - plus.energy) / 0.002)
    step = 0.01
    samples = [(anchor.tau, anchor.reference.forces)]
    for offset in torch.eye(h.shape[0], device=h.device, dtype=h.dtype):
        for sign in (-1, 1):
            state = at((sign * step) * offset.reshape_as(anchor.tau))
            samples.append((state.pos, state.forces))
    coarse, coarse_asym = full_hessian(samples, step)
    coarse_values, _ = modes(coarse, anchor.masses)
    relative = float((h - coarse).norm() / coarse.norm())
    freq_error = float(((values / coarse_values).sqrt() - 1).abs().max())
    log(
        "CaH6 full Hessian and max frequency differences, force and FD",
        relative,
        freq_error,
        force,
        numeric,
    )
    # Both stencils must be stable (enforced by modes above). Report the
    # additional 5% sensitivity diagnostic separately from dynamical stability.
    if abs(force - numeric) > 0.02:
        raise RuntimeError("CaH6 projected force validation failed")
    insensitive = max(relative, freq_error) <= 0.05
    log("CaH6 curvature within 5% across stencils", insensitive)
    report["anchor"] = dict(
        hessian_method="fd",
        fd_step_A=anchor.fd_step,
        setup_ms=elapsed,
        n_oracle_calls=anchor.n_oracle_calls,
        validation_calls=oracle.force_calls - calls,
        mass_weighted_eigenvalues_eV_per_A2_amu=values.tolist(),
        frequencies_THz=((values * ACCEL).sqrt() * 1000 / (2 * np.pi)).tolist(),
        full_hessian_eV_per_A2=h.tolist(),
        relative_asymmetry=asym,
        directional_checks=checks,
        projected_force_eV_per_A=force,
        energy_fd_force_eV_per_A=numeric,
        comparison_step_A=step,
        comparison_relative_asymmetry=coarse_asym,
        comparison_hessian_eV_per_A2=coarse.tolist(),
        relative_hessian_change=relative,
        max_relative_frequency_change=freq_error,
        within_five_percent_across_stencils=insensitive,
    )
    return anchor, values, vectors


def protocol(epc, dof):
    """Calibrate before drawing seeds. Bound the dose by the 600 K energy budget."""
    ci = dof * KB_EV_PER_K
    gamma = epc["gamma_e_eV_per_K2"]
    g = epc["G_ep_eV_per_fs_K"]
    budget = ci * (600 - 300) + 0.5 * gamma * (600**2 - 300**2)
    pulse = TTMConfig(
        gamma_e_eV_per_K2=gamma,
        laser_t0_fs=50.0,
        laser_sigma_fs=15.0,
        laser_energy_eV=budget,
        depletion_policy="reject",
    )

    def mismatch(dose):
        te, _ = two_temperature(np.arange(0, 201, 0.5), ci, g, replace(pulse, laser_energy_eV=dose))
        return te.max() - 2650.0

    if mismatch(budget) > 0:
        pulse = replace(pulse, laser_energy_eV=brentq(mismatch, 0.0, budget))
    # Keep a full late-time window after the continuum temperature gap closes.
    steps = 4000
    while True:
        te, ti = two_temperature(np.arange(steps + 1) * 0.5, ci, g, pulse)
        if abs(te[-1001] - ti[-1001]) < 1:
            break
        steps *= 2
    log("Calibrated pulse, steps, peak Te, end Ti", pulse, steps, max(te), ti[-1])
    return pulse, steps


def main():
    oracle, report = setup("hyd81", ["epc_wannier.py"])
    systems = report["systems"]
    prepared = {}
    for name, relax_cell, build in (("cah6", relax_cah6, prepare_cah6), ("h3s", relax, prepare)):
        system = systems[name] = {}
        atoms = relax_cell(oracle, system)
        anchor, values, vectors = build(oracle, atoms, system)
        # The archive retains the Hessian for independent mode projection checks.
        friction = wannier(oracle, anchor, vectors, system)
        epc = system["epc"]
        control = build_isotropic_friction(
            friction.masses, gamma_inv_fs=epc["mean_rate_inv_fs"], dos_per_eV=friction.dos_per_eV
        )
        pulse, steps = protocol(epc, len(values))
        prepared[name] = (
            anchor,
            values,
            vectors,
            {"wannier": friction, "isotropic": control},
            pulse,
            steps,
        )
        save(report, "hyd81")
    for name, (anchor, values, vectors, pair, pulse, steps) in prepared.items():
        ensemble(
            name,
            systems[name],
            anchor,
            values,
            vectors,
            pair,
            pulse,
            list(range(8101, 8107)),
            0.5,
            steps,
        )
        save(report, "hyd81")


if __name__ == "__main__":
    main()
