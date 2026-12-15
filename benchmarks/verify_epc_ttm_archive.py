"""Offline audit of GPU TTM records. Uses NumPy/SciPy, no PyTorch or pickle."""

import hashlib
import json
import math
import tarfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "upstream/PxD-World/checkpoints"
SCF = "a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2"
WANNIER = "7b127f7f31fdfedc9135aac1da7cceefb8876396b417be5f7c6c697e62012524"
KB, E_CHARGE, ACCEL = 8.617333262e-5, 1.602176634e-19, 0.009648533212331001
SYSTEMS = {"hyd81": {"h3s": 8, "cah6": 14}, "al_ued": {"al_ued": 32}}
GPU_SOURCE = ROOT / "benchmarks/epc_ttm_gpu_sources.tar.gz"
GPU_SOURCE_SHA = "a3c0cb52822763052a1b2e8bedd1667498553a7e44359269f8e4da8305d2be39"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y, *, atol=1e-10, rtol=1e-8):
    np.testing.assert_allclose(x, y, atol=atol, rtol=rtol, equal_nan=False)


def check_hash(path, expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"SHA-256 mismatch {path}")


def finite_fields(obj):
    if isinstance(obj, dict):
        return all(finite_fields(value) for value in obj.values())
    if isinstance(obj, list):
        return all(finite_fields(value) for value in obj)
    return not isinstance(obj, float) or math.isfinite(obj)


def load_report(study):
    report = json.loads((ROOT / f"benchmarks/epc_ttm_{study}_validation.json").read_text("utf8"))
    require(
        finite_fields(report)
        and report["schema_version"] == 1
        and report["job_id"].isdigit()
        and report["host"].startswith("node")
        and report["gpu"]
        and report["cuda"]
        and report["dtype"] == "float32"
        and report["checkpoint_sha256"] == SCF
        and report["scf"]["require_convergence"] is True
        and report["scf"]["max_scf_iters"] == 60
        and report["scf"]["scf_tol"] == 2e-6
        and set(report["systems"]) == set(SYSTEMS[study]),
        "Missing GPU provenance or systems",
    )
    check_hash(CHECKPOINTS / "PxD-SCF-Hyd81-SADL.pt", SCF)
    extra = (
        ["epc_wannier.py"]
        if study == "hyd81"
        else ["epc_al_anchor.py", "ambient_anchor.py", "ambient_dynamics.py"]
    )
    # The checkout can advance while the jobs run. Audit each deployed module
    # against the job's manifest without extracting or executing archived code.
    check_hash(GPU_SOURCE, GPU_SOURCE_SHA)
    with tarfile.open(GPU_SOURCE, "r:gz") as snapshot:
        files = set(snapshot.getnames())
        for member in snapshot:
            require(member.isfile(), "Expected regular source files")
            code = snapshot.extractfile(member).read()
            require(
                hashlib.sha256(code).hexdigest() == report["code_sha256"][member.name],
                f"GPU source mismatch {member.name}",
            )
    drivers = set()
    drivers.update(
        "benchmarks/" + f
        for f in [
            f"run_epc_ttm_{study}_bench.py",
            "hpc/epc_ttm_validation.sh",
            "epc_ttm_common.py",
            "hyd81_metrics.py",
            "run_hyd81_300k_gpu_bench.py",
            *extra,
        ]
    )
    require(set(report["code_sha256"]) == files | drivers, "Incomplete source manifest")
    for file in drivers:
        check_hash(ROOT / file, report["code_sha256"][file])
    return report


def load_arrays(name, row):
    path = f"outputs/epc_ttm_{name}.npz"
    require(row["archive"] == path, "Wrong archive name")
    check_hash(ROOT / path, row["archive_sha256"])
    with np.load(ROOT / path, allow_pickle=False) as npz:
        data = {k: npz[k].astype(float) for k in npz.files}
    require(all(np.isfinite(a).all() for a in data.values()), "Nonfinite trajectory")
    return data


def verify_epc(name, row, mass):
    epc = row["epc"]
    require(epc["sha256"] == WANNIER, "Wrong Wannier digest")
    check_hash(CHECKPOINTS / "PxD-ERC-Wannier-Hyd81.pt", WANNIER)
    n = len(mass)
    dof = 3 * n - 3
    close(epc["masses_amu"], mass)
    require(
        epc["valence"] == ({"H": 1, "S": 6} if name == "h3s" else {"H": 1, "Ca": 2})
        and epc["nelect_wannier"] == (18 if name == "h3s" else 16)
        and epc["n_orbitals"] == (24 if name == "h3s" else 30)
        and epc["fermi_source"] == "default_valence_table"
        and epc["k_mesh"] == [22] * 3
        and epc["smearing_eV"] == 0.2
        and epc["n_feature_evaluations"] == 1 + 6 * n,
        "Wrong filling or electronic stencil",
    )
    mesh = {(tuple(c["k_mesh"]), c["smearing_eV"]) for c in epc["convergence"]}
    require(
        {((4,) * 3, 0.2), ((8,) * 3, 0.2), ((22,) * 3, 0.2), ((22,) * 3, 0.15)} <= mesh,
        "Incomplete convergence sweep",
    )
    for c in epc["convergence"]:
        require(
            c["dos_per_eV"] > 0 and c["trace_inv_fs"] > 0 and np.isfinite(c["fermi_eV"]),
            "Invalid Fermi surface",
        )
        close(c["G_ep_W_per_m3_K"], KB * c["trace_inv_fs"] * E_CHARGE * 1e45 / row["volume_A3"])
    for key, value in epc["convergence"][-1].items():
        require(epc[key] == value, "Production friction does not match selected mesh")
    volume = row["volume_A3"] * 1e-30
    gamma = math.pi**2 / 3 * KB**2 * epc["dos_per_eV"]
    close(epc["dos_per_eV_fu"] * 2, epc["dos_per_eV"])
    close(epc["gamma_e_J_per_m3_K2"], gamma * E_CHARGE / volume)
    close([row["ttm"]["gamma_e_eV_per_K2"], epc["gamma_e_eV_per_K2"]], gamma, atol=1e-18)
    root = np.repeat(np.sqrt(mass), 3)
    cart = np.array(epc["Lambda_amu_per_fs"])
    translations = np.tile(np.eye(3), (n, 1))
    rate = cart / np.outer(root, root)
    close(epc["Gamma_inv_fs"], rate, atol=1e-15)
    close(cart, cart.T, atol=1e-15, rtol=0)
    eig = np.linalg.eigvalsh(rate)
    asr = np.linalg.norm(cart @ translations, ord=np.inf)
    require(max(-eig[0], asr) <= 1e-12 * np.abs(cart).max(), "PSD or ASR violated")
    close(asr, epc["asr_inf_amu_per_fs"], atol=1e-15)
    close(epc["symmetry_max_amu_per_fs"], 0, atol=1e-15)
    close(epc["min_eig_Lambda_amu_per_fs"], np.linalg.eigvalsh(cart)[0], atol=1e-14)
    positive = epc["eigenvalues_inv_fs"]
    require(0 < len(positive) <= dof and min(positive) > 0, "Invalid friction rank")
    close(eig, np.pad(positive, (3 * n - len(positive), 0)), atol=1e-14)
    trace = np.trace(rate)
    close(trace, epc["trace_inv_fs"])
    close(epc["mean_rate_inv_fs"], trace / dof)
    close(epc["G_ep_eV_per_fs_K"], KB * trace, atol=1e-18)
    close(epc["tau_ep_300K_fs"], 1 / (KB * trace * (1 / (gamma * 300) + 1 / (dof * KB))))
    # Project the measured force Hessian independently of the driver's QR convention.
    h = np.array(row["anchor"]["full_hessian_eV_per_A2"])
    basis = np.linalg.qr(root[:, None] * translations, mode="complete")[0][:, 3:] / root[:, None]
    values, vec = np.linalg.eigh(basis.T @ h @ basis)
    close(values, row["anchor"]["mass_weighted_eigenvalues_eV_per_A2_amu"])
    anchor = row["anchor"]
    close(anchor["fd_step_A"], 0.001)
    require(
        abs(anchor["projected_force_eV_per_A"] - anchor["energy_fd_force_eV_per_A"]) <= 0.02,
        "Force/energy disagreement",
    )
    if name == "cah6":
        coarse = np.array(anchor["comparison_hessian_eV_per_A2"])
        close(anchor["comparison_step_A"], 0.01)
        independent = np.linalg.eigvalsh(basis.T @ coarse @ basis)
        require(independent.min() > 0, "Unstable CaH6 comparison modes")
        relative = np.linalg.norm(h - coarse) / np.linalg.norm(coarse)
        shift = abs(np.sqrt(values / independent) - 1).max()
        close(anchor["relative_hessian_change"], relative)
        close(anchor["max_relative_frequency_change"], shift)
        require(
            anchor["within_five_percent_across_stencils"] == (max(shift, relative) <= 0.05),
            "Incorrect CaH6 step sensitivity flag",
        )
        checks = anchor["directional_checks"]
        close([c["step_A"] for c in checks], [0.0005, 0.005, 0.01, 0.02])
        require(
            all(len(c["relative_errors"]) == 3 for c in checks), "Incomplete directional checks"
        )
    else:
        require(max(anchor["half_step_mode_relative_errors"]) <= 0.05, "Inconsistent H3S curvature")
    modes = basis @ vec
    projected = np.diag(modes.T @ cart @ modes)
    close(projected, epc["mode_linewidths_inv_fs"], atol=1e-10, rtol=1e-5)
    close(projected.sum(), trace)
    for run in row["runs"].values():
        close(run["trace_inv_fs"], trace, atol=1e-16)


def verify_al(row):
    close(row["relaxation"]["reference_lattice_A"], 4.05)
    require(abs(row["pressure_GPa"]) < 0.1, "Al is not stress relaxed")
    close(row["volume_A3"], (2 * row["lattice_A"]) ** 3, rtol=3e-7)
    nve = row["nve"]
    require(
        nve["steps"] >= 1000 and nve["oracle_calls"] == nve["reanchors"] == 0,
        "Missing Al fixed-anchor check",
    )
    close(nve["initial_K"], 300, atol=1e-3)
    audit = row["oracle_audit"]
    require(10 <= len(set(audit["steps"])) == audit["oracle_calls"] <= 20, "Incomplete force audit")
    for key, source in [
        ("energy_rmse_meV_per_atom", "frame_energy_error_meV_per_atom"),
        ("force_rmse_meV_per_A", "frame_force_rmse_meV_per_A"),
    ]:
        require(len(audit[source]) == audit["oracle_calls"], "Missing audit frame")
        close(audit[key], np.sqrt(np.mean(np.square(audit[source]))))
    vdos = row["vdos"]
    freq, power = np.array(vdos["frequency_THz"]), np.array(vdos["power"])
    close(freq, np.fft.rfftfreq(2 * nve["frames"], nve["dt_fs"] / 1000))
    require(
        freq.shape == power.shape and np.all(power >= 0) and power.sum() > 0, "Invalid spectrum"
    )
    close(vdos["power_99pct_THz"], freq[np.searchsorted(power.cumsum(), 0.99 * power.sum())])
    close(vdos["harmonic_cutoff_THz"], row["anchor"]["frequencies_THz"][-1])
    close(vdos["reference_cutoff_THz"], 9.6)
    pulse = row["ttm"]
    close(pulse["gamma_e_eV_per_K2"] * E_CHARGE * 1e30 / row["volume_A3"], 135.0)
    close(pulse["laser_energy_eV"] * E_CHARGE * 1e30 / row["volume_A3"], 440e6)
    close(row["gamma_e_J_per_m3_K2"], 135.0)
    close(row["absorbed_J_per_m3"], 440e6)
    for label, g in (("effective", 2.45e17), ("sensitivity", 3.1e17)):
        close(row["input_G_W_per_m3_K"][label], g)
        close(row["runs"][label]["G_ep_W_per_m3_K"], g, rtol=2e-7)


def verify_ode(time, pulse, ci, g, te, ti):
    """Cross-check the production Radau energy solution by integrating temperatures."""
    sigma = pulse["laser_sigma_fs"]
    t0 = pulse["laser_t0_fs"]
    gamma = pulse["gamma_e_eV_per_K2"]
    dose = pulse["laser_energy_eV"]

    def rhs(t, y):
        source = dose * math.exp(-0.5 * ((t - t0) / sigma) ** 2) / (math.sqrt(2 * math.pi) * sigma)
        flow = g * (y[0] - y[1])
        return [(source - flow) / (gamma * y[0]), flow / ci]

    sol = solve_ivp(
        rhs,
        (0, time[-1]),
        [300, 300],
        t_eval=time,
        method="LSODA",
        rtol=1e-10,
        atol=1e-10,
        max_step=sigma / 3,
    )
    require(sol.success, sol.message)
    close([te, ti], sol.y, atol=1e-4, rtol=1e-7)
    laser = (
        0.5 * dose * (erf((time - t0) / (math.sqrt(2) * sigma)) + erf(t0 / (math.sqrt(2) * sigma)))
    )
    close(0.5 * gamma * (te**2 - 300**2) + ci * (ti - 300), laser, atol=1e-8)
    return laser


def verify_ued(time, stats, x, a, t0):
    mean = x["msd_A2"].mean(0)
    delta = mean - mean[0]
    close(x["delta_msd_A2"], delta)
    close(stats["late_delta_msd_A2"], delta[time >= time[-1] - 1000].mean())
    for hkl in ("200", "220", "311"):
        q = 2 * np.pi * np.linalg.norm(list(map(int, hkl))) / a
        close(x["I" + hkl], np.exp(-(q**2) * delta / 3))
    # Independently solve the two one-dimensional fits by eliminating linear
    # coefficients with least squares, then varying only the lifetime.
    gap = (x["Te_K"] - x["Ti_K"]).mean(0)
    i = gap.argmax()
    close(stats["gap_fit_start_fs"], time[i])
    close(stats["response_fwhm_fs"], 150)

    def blur(v):
        return gaussian_filter1d(
            v, 150 / (math.sqrt(8 * math.log(2)) * (time[1] - time[0])), mode="constant"
        )

    def gap_design(tau):
        return np.column_stack(
            [np.exp(-(time[i:] - time[i]) / (1000 * tau)), np.ones(len(time) - i)]
        )

    def msd_design(tau):
        return blur(1 - np.exp(-np.maximum(time - t0, 0) / (1000 * tau)))[:, None]

    for y, design, lifetime, coeff in (
        (
            gap[i:],
            gap_design,
            stats["tau_ep_ps"],
            [stats["gap_amplitude_K"], stats["gap_offset_K"]],
        ),
        (blur(delta), msd_design, stats["msd_rise_ps"], [stats["msd_amplitude_A2"]]),
    ):

        def cost(tau):
            m = design(tau)
            return np.square(y - m @ np.linalg.lstsq(m, y, rcond=None)[0]).sum()

        result = minimize_scalar(cost, bounds=(0.001, time[-1] / 1000), method="bounded")
        require(result.success, "Failed lifetime check")
        close(lifetime, result.x, atol=3e-4)
        # Nonlinear fit termination and a linear refit at the saved lifetime
        # need only agree to 1 mK for the gap, 1e-7 Å² for diffraction.
        atol = 1e-3 if design is gap_design else 1e-7
        close(np.linalg.lstsq(design(lifetime), y, rcond=None)[0], coeff, rtol=1e-5, atol=atol)


def verify_run(name, row, label, data):
    steps, n = row["steps"], row["n_atoms"]
    stats, time, pulse = row["runs"][label], data["time_fs"], row["ttm"]
    x = {k.removeprefix(label + "_"): v for k, v in data.items() if k.startswith(label + "_")}
    keys = ["Te_K", "Ti_K", "Eion_eV", "Eel_eV", "Elaser_eV", "transfer_eV", "max_u_A", "msd_A2"]
    if name != "al_ued":
        keys.extend(["TH_K", "TX_K"])
    curves = ["ode_Te_K", "ode_Ti_K"]
    if name == "al_ued":
        curves.extend(["I200", "I220", "I311", "delta_msd_A2"])
    require(
        set(x) == set(keys + curves)
        and all(x[k].shape == (steps + 1,) for k in curves)
        and all(x[k].shape == (len(row["seeds"]), steps + 1) for k in keys),
        "Trajectory shape mismatch",
    )
    require(
        all(np.min(x[k]) > 0 for k in ("Te_K", "Ti_K", "Eel_eV")),
        "Invalid temperature or bath energy",
    )
    require(np.all((x["msd_A2"] >= 0) & (x["msd_A2"] <= x["max_u_A"] ** 2)), "MSD exceeds maximum")
    close(stats["max_u_A"], x["max_u_A"].max())
    close(x["Ti_K"][:, 0], 300.0, atol=1e-3)
    close(x["Te_K"][:, 0], 300.0)
    mass = data["masses_amu"]
    ci = (3 * n - 3) * KB
    g = stats["G_ep_W_per_m3_K"] * row["volume_A3"] * 1e-45 / E_CHARGE
    close(g, KB * stats["trace_inv_fs"], atol=1e-18)
    laser = verify_ode(time, pulse, ci, g, x["ode_Te_K"], x["ode_Ti_K"])
    close(x["Elaser_eV"], np.broadcast_to(laser, x["Elaser_eV"].shape), atol=1e-7, rtol=3e-6)
    close(x["Eel_eV"], 0.5 * pulse["gamma_e_eV_per_K2"] * x["Te_K"] ** 2, rtol=4e-7)
    close(x["Eel_eV"] - x["Eel_eV"][:, :1], x["Elaser_eV"] - x["transfer_eV"], atol=1e-5)
    e = x["Eion_eV"] + x["Eel_eV"] - x["Elaser_eV"]
    balance = abs(e - e[:, :1]).max() * 1000 / n
    close(stats["max_balance_meV_atom"], balance)
    require(balance < 1.0, "Energy error exceeds 1 meV/atom")
    end = time >= time[-1] - min(1000, time[-1] / 4)
    for key in ("Te_K", "Ti_K"):
        mean = x[key].mean(0)
        close(stats["rmse_" + key], np.sqrt(np.mean((mean - x["ode_" + key]) ** 2)))
        close(stats["late_" + key], mean[end].mean())
    close(stats["peak_Te_K"], x["Te_K"].mean(0).max())
    diagnostics = stats["diagnostics"]
    require([d["seed"] for d in diagnostics] == row["seeds"], "Unmatched seed diagnostics")
    for d in diagnostics:
        require(
            d["oracle_calls"] == d["reanchors"] == 0
            and d["wall_ms"] > 0
            and 0 <= d["rejected"] < steps
            and 0 <= d["max_scf_iters"] <= 60,
            "Invalid rollout",
        )
    close(stats["wall_ms"], sum(d["wall_ms"] for d in diagnostics))
    close(stats["ms_per_step"], stats["wall_ms"] / (steps * len(diagnostics)))
    if name == "al_ued":
        verify_ued(time, stats, x, row["lattice_A"], pulse["laser_t0_fs"])
    else:
        h = data["z"] == 1
        weights = 3 * (1 - mass / mass.sum())
        close(
            x["Ti_K"],
            (weights[h].sum() * x["TH_K"] + weights[~h].sum() * x["TX_K"]) / (3 * n - 3),
            atol=1e-4,
            rtol=5e-7,
        )
        close(stats["peak_split_K"], (x["TH_K"] - x["TX_K"]).mean(0).max())


def verify_system(name, row, data):
    al = name == "al_ued"
    n = SYSTEMS["al_ued" if al else "hyd81"][name]
    labels = ("effective", "sensitivity") if al else ("wannier", "isotropic")
    require(
        row["n_atoms"] == n
        and set(row["runs"]) == set(labels)
        and row["mode"] == "xl_bomd"
        and row["dt_fs"] == (1 if al else 0.5)
        and row["steps"] >= (5000 if al else 4000)
        and len(row["seeds"]) == len(set(row["seeds"])) >= (6 if al else 5),
        "Invalid protocol",
    )
    pulse = row["ttm"]
    require(
        pulse["initial_temperature_K"] == 300
        and pulse["heat_capacity_model"] == "sommerfeld"
        and pulse["depletion_policy"] == "reject"
        and pulse["laser_energy_eV"] > 0,
        "Invalid TTM setup",
    )
    close([pulse["laser_t0_fs"], pulse["laser_sigma_fs"]], [100, 25] if al else [50, 15])
    close(data["time_fs"], np.arange(row["steps"] + 1) * row["dt_fs"])
    close(data["seeds"], row["seeds"])
    close(row["phase_space_seeds"], data["seeds"] + 1000000)
    require(data["masses_amu"].shape == (n,) and np.all(data["masses_amu"] > 0), "Missing masses")
    close(np.sort(data["z"]), [13] * 32 if al else [1] * (n - 2) + [16 if n == 8 else 20] * 2)
    values = np.array(row["anchor"]["mass_weighted_eigenvalues_eV_per_A2_amu"])
    require(
        values.shape == (3 * n - 3,) and np.all(values > 0) and row["fmax_eV_per_A"] < 1e-3,
        "Unstable modes or unrelaxed geometry",
    )
    close(row["anchor"]["frequencies_THz"], np.sqrt(values * ACCEL) * 1000 / (2 * np.pi))
    if al:
        verify_al(row)
    else:
        close(row["lattice_A"], 3.0 if n == 8 else 3.4276589176021077)
        close(row["volume_A3"], row["lattice_A"] ** 3, rtol=2e-7)
        require(abs(row["pressure_GPa"] - (189 if n == 8 else 185)) < 2, "Unexpected pressure")
        verify_epc(name, row, data["masses_amu"])
    for key in ["Ti_K", "Eion_eV", "msd_A2", "max_u_A"] + ([] if al else ["TH_K", "TX_K"]):
        close(data[labels[0] + "_" + key][:, 0], data[labels[1] + "_" + key][:, 0], rtol=1e-6)
    for label in labels:
        verify_run(name, row, label, data)


def main():
    with tarfile.open(GPU_SOURCE, "r:gz") as snapshot:
        check_hash(GPU_SOURCE, GPU_SOURCE_SHA)
        for member in snapshot:
            path = ROOT / member.name
            if not path.is_file() or path.read_bytes() != snapshot.extractfile(member).read():
                print(f"Working tree differs from archived GPU source: {member.name}")
    for study in SYSTEMS:
        report = load_report(study)
        for name, row in report["systems"].items():
            verify_system(name, row, load_arrays(name, row))
            print(f"Verified {name} archive from jsub job {report['job_id']}")
            for label, stats in row["runs"].items():
                rejected = sum(d["rejected"] for d in stats["diagnostics"])
                fraction = rejected / (row["steps"] * len(row["seeds"]))
                gap = stats["late_Te_K"] - stats["late_Ti_K"]
                print(
                    f"  {label}  Te/Ti RMSE vs ODE {stats['rmse_Te_K']:.1f}/{stats['rmse_Ti_K']:.1f} K"
                    f"  late gap {gap:+.1f} K  rejected {fraction:.2%}"
                    f"  max balance {stats['max_balance_meV_atom']:.4f} meV/atom"
                )


if __name__ == "__main__":
    main()
