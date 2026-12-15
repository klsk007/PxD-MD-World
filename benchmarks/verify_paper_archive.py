"""Recompute paper metrics locally with NumPy, without loading models or running MD.

Wall times and CUDA allocations are observations. This audit checks their
consistency, units and projections, and recomputes physical observables from
the archived frames. SHA-256 checks cover the weights without unpickling them.
"""

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
ACCEL, KB = 0.009648533212331001, 8.617333262e-5
SYSTEMS = {"rocksalt-MgO": 64, "wurtzite-GaN": 72}
TEMPS = (300, 600, 900)
MODELS = ("oracle", "harmonic", "live", "residual")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, expected):
    path = ROOT / path
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Hash mismatch: {path}")
    return path


def load(record, digest="sha256"):
    with np.load(checked(record["file"], record[digest]), allow_pickle=False) as data:
        arrays = {k: data[k].astype(float) for k in data}
    require(all(np.isfinite(x).all() for x in arrays.values()), f"Nonfinite {record['file']}")
    return arrays


def fields(row, **expected):
    for k, v in expected.items():
        np.testing.assert_allclose(row[k], v, rtol=1e-9, atol=1e-11, equal_nan=False, err_msg=k)


def ambient(report, old):
    data = report["ambient"]
    require(
        data["mass_weighted"]
        and data["ambient_archive_sha256"] == report["ambient_archive_sha256"],
        "Invalid ambient source",
    )
    require(
        len(data["materials"]) == 4 and data["materials"].keys() == old["materials"].keys(),
        "Missing ambient crystals",
    )
    for name, row in data["materials"].items():
        source = old["materials"][name]
        require(row["archive_sha256"] == source["archive_sha256"], name)
        with np.load(checked(row["trajectory"], row["archive_sha256"])) as raw:
            v, mass = raw["latent_velocities"].astype(float), raw["latent_masses"].astype(float)
        fields(row, masses_amu=mass, frames=2001, n_atoms=len(mass), dt_fs=1)
        require(v.shape == (2001, len(mass), 3), name)
        s = row["spectra"]
        for file, sha in s["provenance"]["sha256"].items():
            checked(ROOT / "data/nims_phonondb" / file, sha)
        f = np.fft.rfftfreq(2 * len(v), d=0.001)
        fft = np.fft.rfft(v * np.sqrt(mass[:, None]), n=2 * len(v), axis=0)
        power = np.sum(np.abs(fft) ** 2, axis=(1, 2)) / (len(v) * len(mass))
        grid = np.arange(2001) / 50
        keep = (f > 0) & (f <= 45)
        y = np.exp(-2 * (grid[:, None] - f[keep]) ** 2) @ power[keep]
        y /= (y[1:] + y[:-1]).sum() / 100
        fields(
            s,
            frequency_thz=grid,
            raw_md_frequency_thz=f,
            raw_md_power=power,
            md_vdos=y,
            sigma_thz=0.5,
        )
        for kind in ("folded", "full_bz"):
            ref = np.asarray(source["spectra"][kind + "_dos"])
            np.testing.assert_allclose(s[kind + "_dos"], ref, atol=1e-10)
            fields(
                s[kind],
                cosine=y @ ref / (np.linalg.norm(y) * np.linalg.norm(ref)),
                pearson_r=np.corrcoef(y, ref)[0, 1],
            )
        idx = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
        for label, (lo, hi) in source["spectra"]["peak_windows_thz"].items():
            valid = idx[(lo < grid[idx]) & (grid[idx] <= hi) & (y[idx] >= 0.01 * y.max())]
            peak = grid[valid[y[valid].argmax()]]
            fields(s["md_peaks_thz"], **{label: peak})
            for kind in ("folded", "full_bz"):
                ref = source["spectra"][kind]["peaks_thz"][label]
                fields(s[kind]["shift_thz"], **{label: peak - ref})
                fields(s[kind]["shift_percent"], **{label: 100 * (peak - ref) / ref})
        print(name, "mass-weighted VDOS verified")


def training(source, fit, n):
    labels = load(source, "labels_sha256")
    fields(source, seed=1001, frames_per_temperature=20, n_frames=60, n_oracle_calls=60)
    fields(labels, temperatures_K=np.repeat(TEMPS, 20))
    train = labels["positions"]
    require(
        train.shape == labels["forces"].shape == (60, n, 3)
        and labels["energy_eV"].size == 60
        and len(np.unique(train, axis=0)) == 60,
        "Invalid or duplicate training labels",
    )
    checked(fit["file"], fit["weights_sha256"])
    loss = np.asarray(fit["training_loss"])
    require(
        fit["device"].startswith("cuda")
        and len(loss) == fit["epochs"] + 1
        and np.isfinite(loss).all()
        and fit["selected_epoch"] == loss.argmin() > 0,
        "Invalid training history",
    )
    return train


def optical(run, row, band):
    z, m = run["z"], run["masses"]
    binary = np.unique(z)
    require(len(binary) == 2, "Expected binary crystal")
    # The reduced-mass prefactor cancels in relative power.
    a, b = [
        np.average(run["velocities"][:, z == atom, :2], axis=1, weights=m[z == atom])
        for atom in binary
    ]
    signal = a - b
    signal -= signal.mean(axis=0)
    fft = np.fft.rfft(signal * np.hanning(1001)[:, None], n=50000, axis=0)
    freq = np.fft.rfftfreq(50000, d=0.001)
    keep = (freq >= band[0]) & (freq <= band[1])
    power = np.sum(np.abs(fft[keep]) ** 2, axis=1)
    j = power.argmax()
    require(0 < j < len(power) - 1, "Missing optical maximum")
    c2, c1, _ = np.polyfit([-1, 0, 1], power[j - 1 : j + 2] / power[j], 2)
    peak = freq[keep][j] - freq[1] * c1 / (2 * c2)
    fields(row, frequency_THz=freq[keep], relative_power=power / power[j], optical_peak_THz=peak)
    return peak


def trajectory(run, row, steps, n):
    stop = steps + 1
    temp = run["temperatures_K"][:stop]
    e = run["total_energies_eV"][:stop]
    drift = (e - e[0]) * 1000 / n
    fields(
        row,
        steps=steps,
        frames=stop,
        dt_fs=1,
        initial_K=temp[0],
        mean_K=temp.mean(),
        std_K=temp.std(),
        final_drift_meV_atom=drift[-1],
        max_abs_drift_meV_atom=abs(drift).max(),
        mean_scf_iters=run["scf_iters"][1:stop].mean(),
    )


def audit_run(run, row, model, ref, train, temp):
    n, count = len(ref["z"]), (201 if model == "oracle" else 1001)
    x, v, f = run["positions"], run["velocities"], run["forces"]
    require(x.shape == v.shape == f.shape == (count, n, 3), "Invalid trajectory shape")
    for key in ("cell", "z", "masses"):
        np.testing.assert_array_equal(run[key], ref[key])
    for key in ("positions", "velocities"):
        np.testing.assert_array_equal(run[key][0], ref[key][0])
    m = run["masses"][:, None]
    np.testing.assert_allclose((m * v[0]).sum(0), 0, atol=2e-6)
    kinetic = np.sum(m * v**2, axis=(1, 2)) / (2 * ACCEL)
    np.testing.assert_allclose(run["temperatures_K"], 2 * kinetic / (3 * (n - 1) * KB), rtol=1e-6)
    np.testing.assert_allclose(run["temperatures_K"][0], temp, rtol=0, atol=0.001)
    np.testing.assert_allclose(
        run["total_energies_eV"], run["potential_energies_eV"] + kinetic, rtol=2e-7, atol=3e-6
    )
    # NVE Verlet in unwrapped coordinates at dt=1 fs, allowing FP32 rounding.
    half = v[:-1] + (0.5 * ACCEL / m) * f[:-1]
    np.testing.assert_allclose(np.diff(x, axis=0), half, atol=2e-6, rtol=0)
    np.testing.assert_allclose(v[1:], half + (0.5 * ACCEL / m) * f[1:], atol=1e-8, rtol=0)
    trajectory(run, row, 200, n)
    full = row if model == "oracle" else row["long_nve"]
    if model != "oracle":
        trajectory(run, full, 1000, n)
    fields(
        full,
        reanchors=0,
        oracle_calls=201 if model == "oracle" else 0,
        ms_per_step=full["wall_ms"] / (count - 1),
    )
    if model == "harmonic":
        require(
            row["multipole_mean"] is None
            and row["multipole_std"] is None
            and not run["scf_iters"].any(),
            "Electronic output in pure harmonic model",
        )
    else:
        norms = run["multipole_norms"][:201]
        fields(row, multipole_mean=norms.mean(), multipole_std=norms.std())
    # Direct distances avoid subtracting large nearly equal squared norms.
    nearest = min(np.mean((x - frame) ** 2, axis=(1, 2)).min() for frame in train) ** 0.5
    require(nearest >= 1e-6, "Train/test overlap")
    fields(
        row["split"],
        n_train=len(train),
        n_test=count,
        overlapping_frames=0,
        min_cartesian_rms_A=nearest,
        threshold_A=1e-6,
    )
    e = run["potential_energies_eV"] if model == "oracle" else run["test_energy_eV"]
    pred = f if model == "oracle" else run["test_forces"]
    require(e.shape == (201,) and pred.shape == (201, n, 3), "Incomplete test labels")
    df = 1000 * (pred - ref["forces"])
    de = 1000 * (e - ref["potential_energies_eV"]) / n
    fields(
        row,
        force_rmse_meV_per_A=np.mean(df**2) ** 0.5,
        force_mae_meV_per_A=np.abs(df).mean(),
        energy_rmse_meV_atom=np.mean(de**2) ** 0.5,
    )


def subset(arrays, prefix):
    return {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}


def ablation(report, name, n, previous):
    info = report["ablation"][name]
    sources = report["references"][name]
    fields(
        info,
        n_atoms=n,
        dt_fs=1,
        test_seed=2026,
        displacement_seed=previous["initial"]["harmonic_sample_seed"],
    )
    train = training(sources["training"], info["training"], n)
    tau = np.asarray(previous["anchor"]["positions_A"])
    baseline = {}
    for temp in TEMPS:
        src = sources[str(temp)]
        require(src["reused"] == (temp == 300), "Unexpected oracle reuse")
        raw = load(src)
        if temp == 300:
            require(src["sha256"] == previous["archive_sha256"], "Incorrect ambient data")
            hessian = raw["total_hessian"]
        ref = subset(raw, src["prefix"])
        scale = np.sqrt(temp / 300)
        for key, start, origin, tol in (
            ("positions", "displacement_A", tau, 1e-6),
            ("velocities", "velocity_A_fs", 0, 1e-8),
        ):
            expected = origin + scale * np.asarray(previous["initial"][start])
            np.testing.assert_allclose(ref[key][0], expected, atol=tol, rtol=0)
        block = info["temperatures"][str(temp)]
        require(block["identical_initial_states"] and set(block["models"]) == set(MODELS), name)
        arrays = load(block)
        # Check that FC2 test predictions are on the actual oracle geometries.
        u = (ref["positions"] - tau).reshape(201, 3 * n)
        hu = u @ hessian.T
        np.testing.assert_allclose(
            arrays["harmonic_test_forces"], -hu.reshape(201, n, 3), atol=5e-6, rtol=2e-6
        )
        offset = arrays["harmonic_test_energy_eV"] - np.sum(u * hu, axis=1) / 2
        np.testing.assert_allclose(offset, offset.mean(), atol=5e-5, rtol=0)
        peaks = {}
        for model in MODELS:
            row = block["models"][model]
            run = ref if model == "oracle" else subset(arrays, model + "_")
            audit_run(run, row, model, ref, train, temp)
            if model != "oracle":
                peak = peaks[model] = optical(run, row, info["optical_band_THz"])
                fields(
                    row,
                    shift_from_300_THz=peak - baseline.setdefault(model, peak),
                    shift_from_harmonic_THz=peak - peaks["harmonic"],
                )
        print(name, temp, "K four-way ablation verified")


def scaling(rows):
    require(sorted(r["n_atoms"] for r in rows) == [64, 216, 512], "Incomplete scaling")
    for r in rows:
        n, anchor = r["n_atoms"], r["anchor"]
        require(n == 8 * r["conventional_repeats"] ** 3 and r["mode"] == "xl_bomd", "Invalid cell")
        fields(r, dt_fs=1, temperature_K=300, seed=2026)
        if anchor["status"] == "ok":
            fields(anchor, n_irreducible_displacements=2, n_oracle_calls=5, n_translations=n // 2)
            require(anchor["setup_s"] > 0 and anchor["peak_MiB"] > 0, "Invalid setup measurement")
        else:
            require(anchor["status"] == "oom" and anchor["attempts"], "Missing anchor OOM record")
        for model, lo, hi in (("oracle", 10, 20), ("latent", 50, 100)):
            a = r[model]
            if a["status"] != "ok":
                require(
                    all(a[k] is None for k in ("ms_per_step", "peak_MiB", "atom_steps_per_s")),
                    "Unmeasured scaling values must be null",
                )
                if a["status"] == "anchor_unavailable":
                    require(model == "latent" and anchor["status"] == "oom", "Missing latent run")
                else:
                    require(
                        a["status"] == "oom" and a["error"] and a["phase"], "Missing OOM record"
                    )
                continue
            ms = a["ms_per_step"]
            require(
                lo <= a["steps"] <= hi
                and a["ms_per_step_including_frame0"] >= ms > 0
                and a["peak_MiB"] >= a["baseline_MiB"] > 0,
                "Invalid timing or memory",
            )
            fields(
                a,
                atom_steps_per_s=1000 * n / ms,
                n_reanchors=0,
                n_oracle_calls=a["steps"] + 1 if model == "oracle" else 0,
            )
        full, latent = r["oracle"]["ms_per_step"], r["latent"]["ms_per_step"]
        projections = r["inclusive_speedup"]
        require(set(projections) == {"0.1", "1", "10", "50", "100"}, "Missing projection")
        if full is None or latent is None:
            require(
                r["status"] == "oom"
                and r["rollout_speedup"] is r["break_even_ps"] is None
                and all(v is None for v in projections.values()),
                "Invalid OOM projections",
            )
        else:
            require(r["status"] == "ok", "Missing scaling measurements")
            fields(r, rollout_speedup=full / latent)
            if full > latent:
                fields(r, break_even_ps=anchor["setup_s"] / (full - latent))
            else:
                require(r["break_even_ps"] is None, "No finite break-even")
            for t in projections:
                fields(projections, **{t: full / (latent + anchor["setup_s"] / float(t))})
        print(n, "atoms: scaling arithmetic verified")


def main():
    report = json.loads((BENCH / "paper_benchmark_summary.json").read_bytes())
    require(report["complete"] and report["runs"], "Incomplete benchmark")
    old = json.loads(
        checked(
            BENCH / "ambient_nims_300k_benchmark.json", report["ambient_archive_sha256"]
        ).read_bytes()
    )
    for key in ("checkpoint_sha256", "eqv3_sha256", "eden_yaml_sha256"):
        require(report[key] == old[key], f"Changed oracle input {key}")
    with tarfile.open(BENCH / "paper_run_sources.tar.gz") as sources:
        for job in report["runs"]:
            require(job["host"].startswith("node") and job["gpu"] == "NVIDIA L40", "Invalid host")
            for path, digest in job["code_sha256"].items():
                # A later retry may add an execution mode to the driver.
                version = f"versions/{digest}/{path}"
                data = sources.extractfile(version if version in sources.getnames() else path).read()
                require(hashlib.sha256(data).hexdigest() == digest, f"Code mismatch: {path}")
    metrics = checked(BENCH / "paper_ambient.json", report["ambient_metrics_sha256"])
    require(json.loads(metrics.read_bytes()) == report["ambient"], "Ambient metrics mismatch")
    ambient(report, old)
    for name, n in SYSTEMS.items():
        ablation(report, name, n, old["materials"][name])
    if "scaling_native" in report:
        print("Native execution")
        scaling(report["scaling_native"])
        checks = report["activation_checkpointing"]["comparisons"]
        require(len(checks) == 2, "Missing parity comparison")
        for check in checks:
            require(
                check["abs_energy_difference_eV"] < 1e-4
                and check["max_abs_force_difference_eV_per_A"] < 1e-3
                and check["max_abs_delta_coeff_difference"] < 1e-5,
                "Unexpected checkpointing discrepancy",
            )
        print("Activation checkpointing")
    scaling(report["scaling"])


if __name__ == "__main__":
    main()
