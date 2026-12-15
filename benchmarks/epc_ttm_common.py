"""Shared fixed-anchor GPU protocol for the pulsed two-temperature benchmarks."""

import math
import os
import socket
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from pxd_epc.wannier_epw import E_CHARGE_C
from run_hyd81_300k_gpu_bench import (
    CKPT,
    EDEN,
    EQV3,
    EXPECTED,
    OUT,
    dump_report,
    load_oracle,
    log,
    sha256,
)
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter1d

from pxd_md_world import (
    EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL,
    KB_EV_PER_K as KB,
    LatentMDConfig,
    LatentVariationalMD,
)


def setup(name, extra_files):
    host = socket.gethostname()
    job = os.environ.get("JH_JOBID") or os.environ.get("LSB_JOBID")
    if not host.startswith("node") or not job:
        raise RuntimeError("Submit via jsub on hpc-cluster")
    OUT.mkdir(exist_ok=True)
    oracle = load_oracle()
    paths = [
        *Path("src/pxd_md_world").glob("*.py"),
        Path(__file__).resolve().relative_to(Path.cwd()),
    ]
    paths += [
        Path("benchmarks") / f
        for f in (
            "hpc/epc_ttm_validation.sh",
            "run_hyd81_300k_gpu_bench.py",
            "hyd81_metrics.py",
            f"run_epc_ttm_{name}_bench.py",
            *extra_files,
        )
    ]
    report = dict(
        schema_version=1,
        job_id=job,
        host=host,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        dtype="float32",
        checkpoint=str(CKPT),
        checkpoint_sha256=EXPECTED,
        eqv3_sha256=sha256(EQV3),
        eden_yaml_sha256=sha256(EDEN),
        scf=asdict(oracle.model.scf_layer.config),
        code_sha256={str(p): sha256(p) for p in sorted(paths)},
        systems={},
    )
    return oracle, report


def save(report, name):
    dest = Path(f"benchmarks/epc_ttm_{name}_validation.json")
    tmp = dest.with_suffix(".tmp")
    dump_report(report, tmp)
    tmp.replace(dest)
    log("Saved", dest)


def two_temperature(time, ci, g, pulse):
    """Integrate electron energy and ionic temperature with continuous Gaussian input."""
    gamma = pulse.gamma_e_eV_per_K2
    sigma = pulse.laser_sigma_fs
    peak = pulse.laser_energy_eV / (sigma * math.sqrt(2 * math.pi))

    def derivative(t, y):
        source = peak * math.exp(-0.5 * ((t - pulse.laser_t0_fs) / sigma) ** 2)
        power = g * (math.sqrt(2 * y[0] / gamma) - y[1])
        return [source - power, power / ci]

    y0 = [0.5 * gamma * pulse.initial_temperature_K**2, 300.0]
    sol = solve_ivp(
        derivative,
        (0.0, time[-1]),
        y0,
        t_eval=time,
        method="Radau",
        max_step=sigma / 2,
        rtol=1e-9,
        atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.sqrt(2 * sol.y[0] / gamma), sol.y[1]


def initial(anchor, values, vectors, seed):
    """Independent harmonic phase space draws conditioned on 300 K in each quadratic half."""
    gen = torch.Generator(device=values.device).manual_seed(seed + 1000000)
    noise = torch.randn(2, len(values), dtype=values.dtype, device=values.device, generator=gen)
    noise *= math.sqrt(len(values) * KB * 300.0) / noise.norm(dim=1, keepdim=True)
    u = vectors @ (noise[0] / values.sqrt())
    v = vectors @ (noise[1] * math.sqrt(ACCEL))
    return tuple(x.reshape_as(anchor.tau).to(anchor.tau) for x in (u, v))


def observables(run, anchor):
    u2 = (run.positions.double() - anchor.tau).square().sum(-1)
    obs = dict(
        Te_K=run.electronic_temperatures_K,
        Ti_K=run.temperatures_K,
        Eion_eV=run.total_energies_eV,
        Eel_eV=run.electronic_energies_eV,
        Elaser_eV=run.laser_energies_eV,
        transfer_eV=run.epc_energy_transfer_eV,
        max_u_A=u2.amax(1).sqrt(),
        msd_A2=u2.mean(1),
    )
    if (anchor.z == 1).any():
        mass = anchor.masses.double()
        mv2 = run.velocities.double().square().sum(2) * mass
        # With zero COM momentum each Cartesian component carries
        # (1 - m_i / M) k_B T in expectation. The two DOF counts sum to 3N-3.
        for label, mask in (("TH_K", anchor.z == 1), ("TX_K", anchor.z != 1)):
            dof = 3 * (1 - mass[mask] / mass.sum()).sum()
            obs[label] = mv2[:, mask].sum(1) / (ACCEL * KB * dof)
    return {k: v.cpu().numpy() for k, v in obs.items()}


def ued(time, obs, stats, a, t0):
    """Separate a phenomenological gap decay from a diffraction rise time."""
    msd = obs["msd_A2"].mean(0)
    delta = obs["delta_msd_A2"] = msd - msd[0]
    for hkl, n2 in (("200", 4), ("220", 8), ("311", 11)):
        obs["I" + hkl] = np.exp(-((2 * math.pi / a) ** 2) * n2 * delta / 3)
    gap = (obs["Te_K"].astype(float) - obs["Ti_K"]).mean(0)
    i = int(gap.argmax())

    def decay(t, amp, tau, offset):
        return offset + amp * np.exp(-t / tau)

    popt, _ = curve_fit(
        decay,
        (time[i:] - time[i]) / 1000,
        gap[i:],
        p0=[gap[i], 0.6, 0],
        bounds=([0, 0.001, -np.inf], [np.inf, np.inf, np.inf]),
    )
    stats.update(
        tau_ep_ps=popt[1],
        gap_amplitude_K=popt[0],
        gap_offset_K=popt[2],
        gap_fit_start_fs=float(time[i]),
        late_delta_msd_A2=float(delta[time >= time[-1] - 1000].mean()),
    )
    # Apply the same 150 fs FWHM instrument response to simulation and model.
    sigma = 150 / math.sqrt(8 * math.log(2)) / (time[1] - time[0])

    def broaden(x):
        return gaussian_filter1d(x, sigma, mode="constant", cval=0.0)

    def rise(t, amp, tau):
        return broaden(-amp * np.expm1(-np.maximum(t - t0, 0) / (1000 * tau)))

    fit, _ = curve_fit(
        rise, time, broaden(delta), p0=[delta.mean(), 0.5], bounds=([0, 0.001], [np.inf, np.inf])
    )
    stats.update(msd_rise_ps=fit[1], msd_amplitude_A2=fit[0], response_fwhm_fs=150.0)


def ensemble(name, report, anchor, values, vectors, frictions, pulse, seeds, dt, steps):
    n = len(anchor.z)
    volume = float(torch.linalg.det(anchor.cell.double()).abs())
    time = np.arange(steps + 1) * dt
    arrays = dict(time_fs=time, seeds=seeds, masses_amu=anchor.masses.tolist(), z=anchor.z.tolist())
    report.update(
        n_atoms=n,
        volume_A3=volume,
        seeds=seeds,
        phase_space_seeds=[s + 1000000 for s in seeds],
        dt_fs=dt,
        steps=steps,
        mode="xl_bomd",
        ttm=asdict(pulse),
        runs={},
    )
    for label, friction in frictions.items():
        trace = float(friction.Gamma.double().trace())
        g = KB * trace
        te_ref, ti_ref = two_temperature(time, len(values) * KB, g, pulse)
        log(
            name,
            label,
            "G (SI), ODE peak Te, end Ti",
            g * E_CHARGE_C * 1e45 / volume,
            max(te_ref),
            ti_ref[-1],
        )
        rows, diagnostics = [], []
        for seed in seeds:
            u, v = initial(anchor, values, vectors, seed)
            cfg = LatentMDConfig(ensemble="ttm", mode="xl_bomd", steps=steps, dt_fs=dt, seed=seed)
            run = LatentVariationalMD(anchor, cfg, friction=friction, ttm=pulse).run(v, u0=u)
            if run.n_oracle_calls or run.n_reanchors:
                raise RuntimeError("Unexpected oracle call in fixed-anchor rollout")
            rows.append(observables(run, anchor))
            diag = dict(
                seed=seed,
                wall_ms=run.wall_time_ms,
                oracle_calls=run.n_oracle_calls,
                reanchors=run.n_reanchors,
                rejected=run.rejected_epc_steps,
                max_scf_iters=int(run.scf_iters.max()),
            )
            diagnostics.append(diag)
            log(name, label, diag)
        obs = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        obs.update(ode_Te_K=te_ref, ode_Ti_K=ti_ref)
        te, ti = (obs[key].mean(0, dtype=float) for key in ("Te_K", "Ti_K"))
        e = obs["Eion_eV"].astype(float) + obs["Eel_eV"] - obs["Elaser_eV"]
        wall = sum(d["wall_ms"] for d in diagnostics)
        end = time >= time[-1] - min(1000, time[-1] / 4)
        stats = dict(
            G_ep_W_per_m3_K=g * E_CHARGE_C * 1e45 / volume,
            trace_inv_fs=trace,
            rmse_Te_K=float(np.sqrt(np.mean((te - te_ref) ** 2))),
            rmse_Ti_K=float(np.sqrt(np.mean((ti - ti_ref) ** 2))),
            peak_Te_K=float(te.max()),
            late_Te_K=float(te[end].mean()),
            late_Ti_K=float(ti[end].mean()),
            max_balance_meV_atom=float(abs(e - e[:, :1]).max() * 1000 / n),
            max_u_A=float(obs["max_u_A"].max()),
            wall_ms=wall,
            ms_per_step=wall / steps / len(seeds),
            diagnostics=diagnostics,
        )
        if name == "al_ued":
            ued(time, obs, stats, report["lattice_A"], pulse.laser_t0_fs)
        else:
            stats["peak_split_K"] = float((obs["TH_K"] - obs["TX_K"]).mean(0).max())
        report["runs"][label] = stats
        arrays.update({label + "_" + k: v for k, v in obs.items()})
        log(name, label, {k: v for k, v in stats.items() if k != "diagnostics"})
    path = OUT / f"epc_ttm_{name}.npz"
    np.savez_compressed(path, **arrays)
    report.update(archive=str(path), archive_sha256=sha256(path))
