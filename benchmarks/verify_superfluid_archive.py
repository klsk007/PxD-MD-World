"""Audit the archived He-4 simulations from JSON and NPZ with NumPy alone.

This checks internal consistency, source hashes, and quantities recoverable
from saved samples. It cannot certify elapsed times or unsaved trajectories.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ACCEL, HBAR, KB, RHO = 0.009648533212331001, 0.6582119569, 8.617333262e-5, 0.021836
DT = 0.015  # ps
METHODS = ("oracle", "cslwm", "baseline")
SPEEDS = [20, 35, 48, 55, 62, 75, 95, 120]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check(record, **expected):
    for key, value in expected.items():
        actual = np.asarray(record[key], dtype=float)
        reference = np.asarray(value, dtype=float)
        require(actual.shape == reference.shape, f"Wrong dimensions for {key}")
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-13, err_msg=key)


def verify_files(report, snapshots):
    package = ROOT / "src/pxd_md_world"
    sources = [
        ROOT / "benchmarks/run_superfluid_he4_cslwm_bench.py",
        *ROOT.glob("benchmarks/he4_*.py"),
        *package.glob("superfluid/*.py"),
        package / "units.py",
    ]
    require(set(report["source_sha256"]) == {p.name for p in sources}, "Source manifest")
    for path in [snapshots, *sources]:
        key = (
            report["snapshots_sha256"] if path == snapshots else report["source_sha256"][path.name]
        )
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == key, f"SHA-256 mismatch for {path}"
        )


def check_curve(record, label, q, kinetic, interaction):
    energy2 = kinetic * (kinetic + 2 * RHO * interaction)
    require((energy2[1:] > 0).all(), f"Unstable {label} spectrum")
    energy = np.sqrt(energy2)
    velocity = 1e5 * energy[1:] / (HBAR * q[1:])
    i = 1 + np.argmin(velocity)
    check(
        record,
        **{
            label + "_k": energy[::8] / KB,
            label + "_landau_m_s": velocity.min(),
            label + "_landau_k_inv_a": q[i],
        },
    )
    for name, sign in (("peaks", 1), ("minima", -1)):
        slope = np.diff(energy) * sign
        indices = 1 + np.flatnonzero((slope[:-1] >= 0) & (slope[1:] < 0))
        points = record[label + "_" + name]
        require(len(points) == len(indices), f"{label} {name} count")
        for point, j in zip(points, indices):
            check(point, k_inv_a=q[j], energy_K=energy[j] / KB)


def audit_model(info, d, fast):
    n, dx = ((48 if fast else 192), 0.375) if d == 2 else ((36 if fast else 72), 0.4)
    check(
        info,
        fine_shape=[n] * d,
        latent_shape=[n // 3] * d + [1],
        dx_fine_A=dx,
        dx_lat_A=3 * dx,
        compression=3**d,
        train_movies=4 if fast else 16,
        held_out_movies=4 if fast else 8,
        steps_per_movie=2 if fast else 4,
    )
    require(info["init_mode"] == "uncalibrated", "Unexpected prior")
    require(info["train_seed"] != info["held_out_seed"], "Shared seed")
    check(info["held_out_ae"], frames=info["held_out_movies"] * (1 + info["steps_per_movie"]))
    for name, shape in [("ae_loss", (1 if fast else 3,)), ("epoch_mse", (1 if fast else 24, 4))]:
        losses = np.asarray(info[name])
        require(losses.shape == shape and np.isfinite(losses).all() and (losses >= 0).all(), name)
    # Rebuild the full radial grid. Only every eighth value is plotted.
    data = info["dispersion"]
    q = np.linspace(0, np.pi / (3 * dx), 4097)
    check(data, k_inv_a=q[::8])
    eps = (HBAR**2 * ACCEL / (2 * 4.002602)) * q**2
    check_curve(data, "prior", q, eps, 0.03)
    centers = np.arange(int(np.ceil(27 * np.sqrt(d))) + 1) * (q[-1] / 27)
    p = info["parameters"]
    check(info, learned_g3=p["g3"], radial_centers_inv_A=centers)
    for k, shape in [
        ("kinetic_weights", ()),
        ("density_weights", (1, 1)),
        ("impurity_weights", (1,)),
    ]:
        w = np.asarray(p[k], dtype=float)
        require(w.shape == (len(centers), *shape) and np.isfinite(w).all(), k)
    b = sum(np.exp(-0.5 * ((q[:, None] + s * centers) / (1.25 * centers[1])) ** 2) for s in (-1, 1))
    b /= b.sum(axis=1, keepdims=True)
    kinetic = eps * (1 + b @ p["kinetic_weights"])
    kernel = 0.03 + b @ np.ravel(p["density_weights"])
    check_curve(data, "learned", q, kinetic, kernel)

    # The analytic comparator is used only to audit its separate reference curve.
    def shell(c, w):
        return sum(np.exp(-0.5 * ((q + s * c) / w) ** 2) for s in (-1, 1))

    comparator = (
        KB
        / RHO
        * (
            26.352429429808424 * np.exp(-0.5 * (q / 0.6) ** 2)
            + 7.049778985991017 * shell(0.8183492291963493, 0.35)
            - 11.564351404341007 * shell(2.192797857928773, 0.46)
        )
    )
    check_curve(data, "oracle", q, eps, comparator)
    return n, dx


def image(delta, length):
    return (delta + length / 2) % length - length / 2


def audit_assembly(info, raw, d, n, dx, fast):
    box = dx * n
    time = np.arange(13) * DT if fast else np.linspace(0, 120 if d == 3 else 30, 101)
    ref = np.arange(5) * DT if fast else np.linspace(0, 15, 26 if d == 3 else 51)
    prefix = f"ag{d}_"
    xyz, core, rho, oracle = (
        raw[prefix + k] for k in ("xyz_A", "core_xy_A", "rho", "oracle_xyz_A")
    )
    require(rho.shape == (len(time),) + (n,) * d and rho.dtype == np.uint8, "Density frames")
    require(xyz.shape == (len(time), 6, d) and oracle.shape == (len(ref), 6, d), "Ag trajectory")
    require(core.shape == (len(time), n if d == 3 else 1, 2), "Core trajectory")
    check(raw, **{prefix + "time_ps": time})
    check(
        info,
        time_ps=time,
        oracle_time_ps=ref,
        box_A=box,
        dx_A=dx,
        mass_amu=107.87,
        initial_xyz_A=xyz[0],
        final_xyz_A=xyz[-1],
        contact_cutoff_A=3.5,
        capture_cutoff_A=1.5,
        tracked_fraction=np.isfinite(core).all(-1).mean(-1),
    )
    np.testing.assert_array_equal(xyz[0], oracle[0])
    z = xyz[..., 2] / dx if d == 3 else np.zeros(xyz.shape[:2])
    plane = np.floor(z).astype(int)
    i = np.arange(len(time))[:, None]
    a = core[i, plane % core.shape[1]]
    b = core[i, (plane + 1) % core.shape[1]]
    line = a + (z - plane)[..., None] * image(b - a, box)
    radii = np.linalg.norm(image(xyz[..., :2] - line, box), axis=-1)
    captured = radii < 1.5
    check(info, radii_A=radii, captured_count=captured.sum(1))
    dr = image(xyz[:, :, None] - xyz[:, None, :], box)
    rr = np.linalg.norm(dr, axis=-1)
    pairs = np.triu(rr < 3.5, k=1)
    u, v = np.triu_indices(6, k=1)
    check(info, contacts=pairs.sum((1, 2)), closest_pair_A=rr[:, u, v].min(1))
    alignment, sizes, chains = [], [], []
    for j, pair in enumerate(pairs):
        vertical = None
        if d == 3 and pair.any():
            vertical = np.mean(np.abs(dr[j, ..., 2][pair]) / rr[j][pair].clip(min=1e-12))
        alignment.append(vertical)
        bonds = (pair | pair.T) & np.outer(captured[j], captured[j])
        # Transitive closure of the captured contact graph, including isolated atoms.
        connected = bonds | np.diag(captured[j])
        for k in range(6):
            connected |= np.outer(connected[k], connected[k])
        largest = connected.sum(1).max()
        sizes.append(largest)
        chains.append(
            largest == 6
            and bonds.sum() == 10
            and bonds.sum(1).max() <= 2
            and vertical is not None
            and vertical > 0.8
        )
    check(info, z_alignment=alignment, largest_captured_cluster=sizes, six_atom_chain=chains)
    if d == 3:
        dz = image(np.diff(xyz[..., 2], axis=0), box).cumsum(0)
        check(info, axial_rms_displacement_A=np.r_[0, np.sqrt((dz**2).mean(1))])
    # Latent XYZ is saved at half the prefix cadence for production 3D.
    # Recompute radii at overlapping times and audit all reported radial errors.
    common, frame_ids, ref_ids = np.intersect1d(
        np.rint(time / DT), np.rint(ref / DT), return_indices=True
    )
    match, truth = (np.asarray(info[k], float) for k in ("matched_radii_A", "oracle_radii_A"))
    require(match.shape == truth.shape == (len(ref), 6), "Radial prefix")
    np.testing.assert_allclose(match[ref_ids], radii[frame_ids], atol=1e-12)
    diff = match - truth
    check(
        info,
        matched_radial_samples=np.isfinite(diff).sum(),
        radial_rmse_A=np.sqrt(np.nanmean(diff**2)) if np.isfinite(diff).any() else None,
    )
    err = image(xyz[frame_ids] - oracle[ref_ids], box)
    rms = np.sqrt((err**2).sum() / (6 * len(ref)))
    if len(common) == len(ref):
        check(info, particle_rmse_A=rms)
    else:
        require(rms <= info["particle_rmse_A"] + 1e-12, "Inconsistent XYZ RMSE lower bound")
    fine_s, latent_s = info["oracle_prefix_s"], info["latent_prefix_s"]
    require(fine_s > 0 and 0 < latent_s <= info["latent_full_s"], "Invalid prefix timing")
    check(
        info,
        speedup=fine_s / latent_s,
        oracle_ms_per_ps=1000 * fine_s / ref[-1],
        latent_ms_per_ps=1000 * latent_s / ref[-1],
    )


def check_band_power(rho, positions, dx, skip, reported):
    """Bound rounding uncertainty of a Fourier-shell norm from FP16 frames."""
    q = np.fft.fftfreq(rho.shape[-1], d=dx) * (2 * np.pi)
    qx, qy = np.meshgrid(q, q, indexing="ij")
    k = np.hypot(qx, qy)
    shell = (k >= 1.70) & (k <= 2.15)

    def band(frame):
        return np.fft.fft2(frame.astype(float) - 1, norm="forward")[shell]

    static = band(rho[0])
    qxy = np.column_stack((qx[shell], qy[shell]))
    powers = []
    for i in range(skip + 1, len(rho)):
        phase = qxy @ (positions[i] - positions[0])
        powers.append(np.linalg.norm(band(rho[i]) - static * np.exp(-1j * phase)) ** 2)
    # By Parseval, a shell norm error is bounded by the spatial RMS error.
    # Both the current frame and the shifted reference incur FP16 rounding.
    bound = 2 * (float(rho.max()) * 2**-11 + 2**-24)
    require(abs(np.sqrt(np.mean(powers)) - np.sqrt(reported)) <= bound, "Wake band power")


def audit_landau(info, raw, n, dx, fast):
    free, cons = info["free"], info["conservation"]
    steps, extended, stride = (6, 9, 1) if fast else (2000, 3000, 20)
    time = np.arange(0, extended + 1, stride) * DT
    check(free, steps=steps, time_ps=time[: steps // stride + 1])
    check(cons, steps=extended, time_ps=time, initial_speed_m_s=120)
    elapsed = info["timing_seconds"]
    check(
        info,
        speed_m_s=SPEEDS,
        mass_amu=107.87,
        macro_dt_fs=15,
        speedup=elapsed["oracle"] / elapsed["cslwm"],
    )
    for key in METHODS:
        require(elapsed[key] > 0, "Invalid timing")
        check(info["ms_per_ps"], **{key: 1000 * elapsed[key] / (2 * steps * DT)})
        for metric in (
            "drag_eV_A",
            "late_drag_eV_A",
            "late_roton_band_power",
            "max_vortex_pairs",
            "max_detached_pairs",
        ):
            series = np.asarray(info[metric][key], float)
            require(
                series.shape == (8,) and (key == "baseline" or np.isfinite(series).all()), metric
            )
        for speed, item in zip([35, 120], free["particle_kinetic_energy"][key], strict=True):
            trace = item["retention_trace"]
            require(len(trace) == len(free["time_ps"]) and trace[0] == 1, "Retention trace")
            check(
                item,
                initial_speed_m_s=speed,
                initial_kinetic_eV=107.87 * (speed / 1e5) ** 2 / (2 * ACCEL),
                retention=trace[-1],
            )
        rec = cons[key]
        check(rec, initial_number=RHO * (n * dx) ** 2)
        for metric in ("norm_drift", "energy_drift"):
            drift = np.asarray(rec[metric], float)
            require(drift.shape == time.shape and drift[0] == 0, metric)
            np.testing.assert_equal(
                np.asarray(rec["max_abs_" + metric], float), np.abs(drift).max()
            )
        check(rec, energy_peak_to_peak=np.ptp(drift))
    bath = info["friction"]
    check(bath, time_ps=np.arange(7) * DT if fast else np.linspace(0, 15, 101))
    for temp in ("0.0", "1.6", "1.95"):
        count = np.asarray(bath["vortex_counts"][temp])
        dist = np.asarray(bath["separation_A"][temp], float)
        require(count.shape == dist.shape == (len(bath["time_ps"]),), "Bath trace")
        require((dist[count == 0] == 0).all() and (dist[count == 2] > 0).all(), "Dipole separation")
        require(np.isnan(dist[(count != 0) & (count != 2)]).all(), "Ambiguous vortex count")
    wake = np.arange(6) * DT if fast else np.linspace(0, 30, 101)
    check(info, tow_ps=wake[-1], wake_interval_ps=wake[1], late_start_ps=(1 if fast else 320) * DT)
    check(raw, wake_time_ps=wake, wake_speed_m_s=[35, 120], wake_box_A=n * dx)
    rho, w, pos = (raw[k] for k in ("wake_density", "wake_winding", "wake_position_A"))
    require(rho.shape == w.shape == (2, len(wake), n, n) and np.isfinite(rho).all(), "Wake frames")
    grid = (np.moveaxis(np.indices((n, n)), 0, -1) + 0.5) * dx
    for j, speed in enumerate((35, 120)):
        expected = info["initial_position_A"] + wake[:, None] * [speed / 100, 0]
        np.testing.assert_allclose(pos[j], expected, atol=1e-10)
        outside = np.linalg.norm(image(grid - pos[j, :, None, None], n * dx), axis=-1) > 3
        pairs = (w[j] == 1).sum((1, 2))
        np.testing.assert_array_equal(pairs, (w[j] == -1).sum((1, 2)))
        detached = np.minimum(*[((w[j] == s) & outside).sum((1, 2)) for s in (-1, 1)])
        check(info["wake_pair_traces"]["cslwm"][str(speed)], pairs=pairs, detached=detached)
        for metric, values in (("max_vortex_pairs", pairs), ("max_detached_pairs", detached)):
            require(info[metric]["cslwm"][SPEEDS.index(speed)] == values.max(), metric)
        power = info["late_roton_band_power"]["cslwm"][SPEEDS.index(speed)]
        check_band_power(rho[j], pos[j], dx, 1 if fast else 16, power)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "benchmarks")
    folder = parser.parse_args().input_dir
    report = json.loads((folder / "superfluid_he4_cslwm_benchmark.json").read_text(encoding="utf8"))
    snapshots = folder / "superfluid_he4_snapshots.npz"
    verify_files(report, snapshots)
    fast = report["fast_cpu"]
    require(report["device"] == ("cpu" if fast else "cuda"), "Device")
    require(fast or (report["gpu"] and report["hostname"].startswith("node")), "GPU metadata")
    check(report, dt_oracle_fs=1, dt_macro_fs=15)
    with np.load(snapshots, allow_pickle=False) as raw:
        for d in (2, 3):
            n, dx = audit_model(report["training"][f"{d}d"], d, fast)
            audit_assembly(report["assembly" if d == 3 else "assembly_2d"], raw, d, n, dx, fast)
            if d == 2:
                audit_landau(report["landau"], raw, n, dx, fast)
    print("Verified", "CPU smoke test" if fast else "GPU archive", "at", folder)


if __name__ == "__main__":
    main()
