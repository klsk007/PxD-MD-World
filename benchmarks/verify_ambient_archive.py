"""Re-score all staged force labels, Hessians and NVE archives without model access."""

import hashlib
import json
from pathlib import Path

import numpy as np
from ambient_spectra import MATERIALS, compare_spectra
from ase.io import iread

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data/nims_phonondb"
ACCEL, KB = 0.009648533212331001, 8.617333262e-5


def verify_file(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def check(record, **expected):
    for key, value in expected.items():
        np.testing.assert_allclose(record[key], value, atol=1e-11, rtol=1e-9, err_msg=key)


def rms(array):
    return np.sqrt(np.mean(array**2))


def audit_forces(name, model, scores, truth):
    path = verify_file(OUT / f"{name}_{model}.npz", scores["scores_sha256"])
    with np.load(path, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["reference"], truth)
        pred = raw["predicted"].astype(float)
    assert pred.shape == truth.shape and np.isfinite(pred).all()
    diff = 1000 * (pred - truth)
    check(
        scores,
        frames=85,
        components=truth.size,
        rmse_meV_per_A=rms(diff),
        mae_meV_per_A=np.mean(np.abs(diff)),
        pearson_r=np.corrcoef(pred.ravel(), truth.ravel())[0, 1],
        frame_rmse_meV_per_A=np.sqrt(np.mean(diff**2, axis=(1, 2))),
    )


def audit_hessians(info, data):
    mass = np.asarray(info["masses_amu"])
    n = len(mass)
    check(info, n_oracle_calls=1 + 6 * len(info["representatives"]))
    assert len(info["representatives"]) * info["n_translations"] == n
    for key, report in [("total", "total"), ("residual", "stored_residual")]:
        h = data[key + "_hessian"]
        np.testing.assert_array_equal(h, h.T)
        assert h.shape == (3 * n, 3 * n)
        err = np.max(np.abs(h.reshape(3 * n, n, 3).sum(axis=1)))
        assert err <= info[report]["asr_tolerance_eV_per_A2"]
        check(info[report], asymmetry_max_eV_per_A2=0, asr_max_eV_per_A2=err)
    scale = np.repeat(mass**-0.5, 3)
    eigen = np.linalg.eigvalsh(data["total_hessian"] * np.outer(scale, scale))
    assert np.max(np.abs(eigen[:3])) < 1e-10 and eigen[3] > 0
    check(info, nontranslational_frequencies_thz=np.sqrt(eigen[3:] * ACCEL) * 1000 / (2 * np.pi))


def audit_nve(rec, data):
    n = rec["n_atoms"]
    for label, steps, calls in [("latent", 2000, 0), ("oracle", 200, 201)]:
        row = rec[label]
        check(
            row,
            steps=steps,
            frames=steps + 1,
            dt_fs=1,
            reanchors=0,
            oracle_calls=calls,
            ms_per_step=row["wall_ms"] / steps,
        )
        v = data[label + "_velocities"]
        assert v.shape == (steps + 1, n, 3)
        mass = data[label + "_masses"][:, None]
        ek = np.sum(v**2 * mass, axis=(1, 2)) / (2 * ACCEL)
        t = 2 * ek / (3 * (n - 1) * KB)
        np.testing.assert_allclose((v[0] * mass).sum(0), 0, atol=2e-6)
        np.testing.assert_allclose(t[0], 300, atol=2e-4)
        np.testing.assert_allclose(data[label + "_temperatures_K"], t, rtol=1e-6)
        e = data[label + "_total_energies_eV"]
        np.testing.assert_allclose(
            e, ek + data[label + "_potential_energies_eV"], rtol=2e-7, atol=3e-6
        )
        drift = (e - e[0]) * 1000 / n
        check(
            row,
            final_drift_meV_atom=drift[-1],
            max_abs_drift_meV_atom=np.abs(drift).max(),
            mean_K=data[label + "_temperatures_K"].mean(),
        )
        if label == "latent":
            check(
                rec["matched"]["latent"],
                final_drift_meV_atom=drift[200],
                max_abs_drift_meV_atom=np.abs(drift[:201]).max(),
            )
    for key in ("positions", "velocities"):
        np.testing.assert_array_equal(data["latent_" + key][0], data["oracle_" + key][0])
    check(
        rec["matched"],
        position_rmse_A=rms(data["latent_positions"][:201] - data["oracle_positions"]),
        force_rmse_meV_per_A=1000 * rms(data["latent_forces"][:201] - data["oracle_forces"]),
        same_geometry_force_rmse_meV_per_A=1000
        * rms(data["forces_on_reference"] - data["oracle_forces"]),
        speedup=rec["oracle"]["ms_per_step"] / rec["latent"]["ms_per_step"],
    )


def audit_spectra(rec, v):
    s = rec["spectra"]
    # Independent CPU FFT of the native velocities. The job used CUDA FP32.
    freq = np.fft.rfftfreq(2 * len(v), d=0.001)
    power = np.sum(np.abs(np.fft.rfft(v, n=2 * len(v), axis=0)) ** 2, axis=(1, 2))
    power /= len(v) * v.shape[1]
    np.testing.assert_allclose(rec["frequency_thz"], freq, rtol=2e-7)
    np.testing.assert_allclose(rec["power"], power, atol=power.max() * 2e-6)
    recalculated = compare_spectra(s, rec["frequency_thz"], rec["power"])
    check(s, md_vdos=recalculated["md_vdos"])
    assert s["md_peaks_thz"] == recalculated["md_peaks_thz"]
    for k in ("folded", "full_bz"):
        block = s[k]
        points = np.asarray(block["frequencies_thz"])
        weights = np.asarray(block["weights"])
        assert (np.abs(points) < 1e-4).sum(axis=1) @ weights == 3
        if k == "folded":
            assert points.size == 3 * rec["n_atoms"]
        else:
            assert weights.sum() == 24**3
        for field in ("shift_thz", "shift_percent"):
            assert block[field] == recalculated[k][field]
        check(block, pearson_r=recalculated[k]["pearson_r"], cosine=recalculated[k]["cosine"])


def audit_trajectory(rec, data):
    path = verify_file(OUT / "gan_ambient_300k_md.extxyz", rec["trajectory_sha256"])
    count = 0
    for i, atoms in enumerate(iread(path, index=":")):
        count += 1
        np.testing.assert_array_equal(atoms.numbers, data["latent_z"])
        np.testing.assert_allclose(atoms.positions, data["latent_positions"][i], rtol=0, atol=6e-9)
        np.testing.assert_allclose(atoms.get_forces(), data["latent_forces"][i], rtol=0, atol=6e-9)
        np.testing.assert_allclose(
            atoms.get_velocities() * np.sqrt(ACCEL), data["latent_velocities"][i], atol=4e-9
        )
        check(
            atoms.info,
            time_fs=i,
            temperature_K=data["latent_temperatures_K"][i],
            total_energy_eV=data["latent_total_energies_eV"][i],
            multipole_norm=data["latent_multipole_norms"][i],
        )
    assert count == 2001


def main():
    report = json.loads((ROOT / "benchmarks/ambient_nims_300k_benchmark.json").read_text())
    assert report["complete"] and set(report["materials"]) == set(MATERIALS)
    for path, digest in report["code_sha256"].items():
        verify_file(ROOT / path, digest)
    calls = 0
    for name, rec in report["materials"].items():
        xyz = verify_file(DATA / f"{name}.extxyz", rec["source_sha256"])
        verify_file(DATA / f"{name}_phono3py_params.yaml.xz", rec["yaml_sha256"])
        check(rec, n_atoms=64 if name == "rocksalt-MgO" else 72)
        for filename, digest in rec["spectra"]["provenance"]["sha256"].items():
            verify_file(DATA / filename, digest)
        truth = np.stack([a.get_forces() for a in iread(xyz, index=":")])
        assert truth.shape == (85, rec["n_atoms"], 3)
        audit_forces(name, "hyd81", rec["zero_shot"], truth)
        if report["multisc"]["status"] == "evaluated":
            audit_forces(name, "epc", report["multisc"]["materials"][name], truth)
        path = verify_file(OUT / f"{name}_ambient_nve.npz", rec["archive_sha256"])
        with np.load(path, allow_pickle=False) as raw:
            data = {k: raw[k].astype(float) for k in raw.files}
        assert all(np.isfinite(x).all() for x in data.values())
        audit_hessians(rec["anchor"], data)
        audit_nve(rec, data)
        audit_spectra(rec, data["latent_velocities"])
        if name == "wurtzite-GaN":
            audit_trajectory(rec, data)
        setup = rec["relaxation"]["oracle_calls"] + rec["anchor"]["n_oracle_calls"]
        check(rec, md_and_setup_calls=setup + rec["anchor"]["validation_calls"] + 201)
        calls += 85 + rec["md_and_setup_calls"]
        print(name, "verified")
    check(report, total_hyd81_oracle_calls=calls)


if __name__ == "__main__":
    main()
