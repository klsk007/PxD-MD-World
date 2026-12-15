"""Independent NumPy audit of the synchronized Hyd81 archives. No model imports."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ACCEL, KB = 0.009648533212331001, 8.617333262e-5
RUNS = dict(
    oracle="oracle_nve", harmonic_taylor="harmonic_nve", equivariant_residual="residual_nve"
)


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def load(suffix):
    with np.load(OUT / f"hyd81_{suffix}.npz", allow_pickle=False) as raw:
        arrays = {k: v.astype(float) for k, v in raw.items()}
    assert all(np.isfinite(v).all() for v in arrays.values()), suffix
    return arrays


def check(record, **values):
    for k, v in values.items():
        np.testing.assert_allclose(record[k], v, rtol=1e-10, atol=1e-12, err_msg=k)


def rms(x):
    return np.sqrt(np.mean(x**2))


def audit_hashes(r):
    paths = {
        "benchmarks/run_hyd81_300k_gpu_bench.py",
        "benchmarks/hyd81_metrics.py",
        "benchmarks/hpc/hyd81_300k.sh",
    }
    paths.update(f"src/pxd_md_world/{f.name}" for f in (ROOT / "src/pxd_md_world").glob("*.py"))
    if "nvt_protocol" in r:
        paths.update({"benchmarks/run_hyd81_reanchored_nvt.py", "benchmarks/audit_hyd81_nvt.py"})
        fixed = ROOT / "benchmarks/fixed_anchor/hyd81_300k_gpu_benchmark.json"
        assert sha(fixed) == r["nvt_protocol"]["original_report_sha256"]
        old = json.loads(fixed.read_text(encoding="utf8"))
        assert old["nve"] == r["nve"] and old["training"] == r["training"]
        for name in ("hyd81_md.npz", "h3s_hyd81_300k_md.extxyz"):
            assert sha(OUT / "fixed_anchor" / name) == old["output_sha256"][name]
    assert set(r["code_sha256"]) == paths
    for base, key in [(ROOT, "code_sha256"), (OUT, "output_sha256")]:
        for name, digest in r[key].items():
            assert sha(base / name) == digest, f"{name} SHA-256 mismatch"
    for suffix in [*RUNS.values(), "md"]:
        assert f"hyd81_{suffix}.npz" in r["output_sha256"]
        assert f"h3s_hyd81_300k_{suffix}.extxyz" in r["output_sha256"]
    assert "hyd81_reference_frame_scores.npz" in r["output_sha256"]
    assert r["training"]["weights_sha256"] == r["output_sha256"]["hyd81_residual.pt"]
    assert r["training"]["frames_sha256"] == r["output_sha256"]["hyd81_training.npz"]
    ckpt = ROOT / "upstream/PxD-World/checkpoints/PxD-SCF-Hyd81-SADL.pt"
    assert sha(ckpt) == r["checkpoint_sha256"]
    print("Matched checkpoint, code and output SHA-256 hashes")


def audit_setup(r, ref):
    p = -np.trace(r["stress_eV_per_A3"]) * 160.21766208 / 3
    np.testing.assert_allclose(p, r["pressure_GPa"], rtol=1e-6)
    assert 175 <= p <= 200 and r["fmax_eV_per_A"] < 0.001
    a = r["anchor"]
    m = np.repeat(ref["masses"], 3)
    dyn = a["full_hessian_eV_per_A2"] / np.sqrt(np.outer(m, m))
    eigen = np.linalg.eigvalsh(dyn)
    assert np.max(np.abs(eigen[:3])) < 1e-10 and eigen[3] > 0 and len(eigen) == 24
    check(
        a,
        mass_weighted_eigenvalues_eV_per_A2_amu=eigen[3:],
        frequencies_THz=np.sqrt(eigen[3:] * ACCEL) * 1000 / (2 * np.pi),
        n_oracle_calls=49,
    )
    assert max(a["half_step_mode_relative_errors"]) <= 0.05
    assert abs(a["projected_force_eV_per_A"] - a["energy_fd_force_eV_per_A"]) <= 0.02
    check(
        r,
        initial_temperature_K=ref["temperatures_K"][0],
        relaxed_positions_A=ref["positions"][0],
        initial_velocities_A_fs=ref["velocities"][0],
    )
    np.testing.assert_allclose(ref["temperatures_K"][0], 300, rtol=1e-6)
    np.testing.assert_allclose(ref["masses"] @ ref["velocities"][0], 0, atol=1e-7)
    tr = load("training")
    x = tr["positions_A"]
    assert 40 <= len(x) <= 60 and len(np.unique(x, axis=0)) == len(x)
    np.testing.assert_array_equal(x, (ref["positions"][0] + tr["displacements_A"]).astype("f4"))
    check(
        r["training"],
        n_frames=len(x),
        n_oracle_calls=len(x),
        selected_epoch=np.argmin(r["training"]["training_loss"]),
    )
    assert r["training"]["sample_seed"] != r["nve_config"]["seed"] == 2026
    d = np.sqrt(((x[:, None] - ref["positions"]) ** 2).mean(axis=(2, 3)))
    check(
        r["split"],
        min_cartesian_rms_A=d.min(),
        n_train=len(x),
        n_test=1001,
        threshold_A=1e-6,
        overlapping_frames=0,
    )
    assert d.min() >= 1e-6
    print("Verified pressure, 21 stable modes, initialization and disjoint sets, min RMS", d.min())


def audit_run(record, x, ref, steps, calls, rebuilds=0):
    pos, mass = x["positions"], x["masses"]
    assert pos.shape == (steps + 1, 8, 3) and x["dt_fs"] == 0.5
    assert x["n_oracle_calls"] == calls and x["n_reanchors"] == rebuilds
    for key in ("z", "cell", "masses"):
        np.testing.assert_array_equal(x[key], ref[key])
    for key in ("positions", "velocities"):
        np.testing.assert_array_equal(x[key][0], ref[key][0])
    kinetic = np.sum(mass[:, None] * x["velocities"] ** 2, axis=(1, 2)) / (2 * ACCEL)
    np.testing.assert_allclose(kinetic, x["kinetic_energies_eV"], rtol=1e-6)
    np.testing.assert_allclose(kinetic * 2 / (21 * KB), x["temperatures_K"], rtol=1e-6)
    total = x["potential_energies_eV"] + x["kinetic_energies_eV"]
    np.testing.assert_array_equal(total.astype("f4"), x["total_energies_eV"])
    disp = np.linalg.norm(pos - pos[0], axis=2)
    t, c = x["temperatures_K"], x["multipole_norms"]
    check(
        record,
        steps=steps,
        dt_fs=0.5,
        wall_time_ms=x["wall_time_ms"],
        ms_per_step=x["wall_time_ms"] / steps,
        n_oracle_calls=calls,
        n_reanchors=rebuilds,
        mean_scf_iters=x["scf_iters"][1:].mean(),
        max_displacement_A=disp.max(),
        max_H_displacement_A=disp[:, x["z"] == 1].max(),
        temperature_mean_K=t.mean(),
        temperature_std_K=t.std(),
        multipole_norm_mean=c.mean(),
        multipole_norm_std=c.std(),
        multipole_norm_max=c.max(),
        multipole_norm_min=c.min(),
    )


def audit_nve(r, ref):
    scores = load("reference_frame_scores")
    freq = np.fft.rfftfreq(2002, 0.0005)
    for name, suffix in RUNS.items():
        record = r["nve"][name]
        x = ref if name == "oracle" else load(suffix)
        audit_run(record, x, ref, 1000, 1001 if name == "oracle" else 0)
        df, de = np.zeros_like(ref["forces"]), np.zeros(1001)
        if name != "oracle":
            df = 1000 * (scores[name + "_forces_eV_per_A"] - ref["forces"])
            de = 125 * (scores[name + "_energy_eV"] - ref["potential_energies_eV"])
            assert df.shape == (1001, 8, 3) and de.shape == (1001,)
        drift = np.diff(x["total_energies_eV"], prepend=x["total_energies_eV"][0]).cumsum() * 125
        fft = np.fft.rfft(x["velocities"], n=2002, axis=0)
        power = np.square(np.abs(fft)).mean(axis=1).sum(axis=1) / 1001
        peak = freq[1:][power[1:].argmax()]
        if name == "oracle":
            base, f0 = power, peak
        check(
            record,
            force_rmse_meV_per_A=rms(df),
            force_mae_meV_per_A=np.abs(df).mean(),
            energy_rmse_meV_per_atom=rms(de),
            energy_drift_meV_per_atom=drift[-1],
            max_abs_drift_meV_per_atom=np.max(abs(drift)),
            frequency_THz=freq,
            vdos_power=power,
            vdos_pearson=np.corrcoef(power[1:], base[1:])[0, 1],
            peak_THz=peak,
            peak_error_THz=abs(peak - f0),
            speedup=ref["wall_time_ms"] / x["wall_time_ms"],
            position_rmse_A=rms(x["positions"] - ref["positions"]),
        )
        print(name, "verified NVE, force RMSE", rms(df), "energy RMSE", rms(de), "peak THz", peak)


def audit_nvt(record, ref, protocol=None):
    x = load("md")
    rebuilds = 0
    if protocol:
        origin = x["positions"][0]
        active = origin
        events = []
        for step, pos in enumerate(x["positions"]):
            d = np.linalg.norm(pos - active, axis=1).max()
            d0 = np.linalg.norm(pos - origin, axis=1).max()
            if active is not origin and d0 <= protocol["return_radius_A"]:
                active = origin
                events.append((step, "restore"))
            elif d > 0.35:
                if d0 <= 0.35:
                    active = origin
                    events.append((step, "restore"))
                else:
                    active = pos
                    events.append((step, "rebuild"))
                    rebuilds += 1
        assert events == [(e["step"], e["action"]) for e in protocol["events"]]
        assert record["cached_restores"] == len(events) - rebuilds
    audit_run(record, x, ref, 4000, 49 * rebuilds, rebuilds)
    pos = x["positions"]
    h, s = pos[:, x["z"] == 1], pos[:, x["z"] == 16]
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3))) @ x["cell"]
    images = (s[:, :, None] + shifts).reshape(len(h), -1, 3)
    lengths = np.linalg.norm(h[:, :, None] - images[:, None], axis=-1)
    bonds = np.sort(lengths, axis=-1)[:, :, :2].ravel()
    assert len(bonds) == 48012
    msd = np.sum((h - h[0]) ** 2, axis=2).mean(axis=1)
    check(
        record,
        H_msd_A2=msd,
        H_msd_mean_A2=msd.mean(),
        H_msd_final_A2=msd[-1],
        HS_bond_mean_A=bonds.mean(),
        HS_bond_std_A=bonds.std(),
        HS_bond_min_A=bonds.min(),
        HS_bond_max_A=bonds.max(),
    )
    assert record["frames_exceeding_0.35_A"] == np.sum(
        np.linalg.norm(pos - pos[0], axis=-1).max(1) > 0.35
    )
    counts, edges = np.histogram(bonds, bins=60)
    check(record["HS_bond_histogram"], counts=counts, edges_A=edges)
    print("Verified 4001 NVT frames and 48012 periodic bonds, mean A", bonds.mean())


def audit_samples(subdir=""):
    """Match post-run oracle checks to the exact trajectory they evaluated."""
    path = OUT / subdir / "hyd81_md.npz"
    record = json.loads((ROOT / "benchmarks" / subdir / "hyd81_nvt_audit.json").read_text())
    assert record["trajectory_sha256"] == sha(path)
    assert record["script_sha256"] == sha(ROOT / "benchmarks/audit_hyd81_nvt.py")
    with np.load(path) as raw:
        pos = raw["positions"].astype(float)
        energy = raw["potential_energies_eV"]
    d = np.linalg.norm(pos - pos[0], axis=2).max(axis=1)
    steps = sorted(set([*range(0, len(pos), 200), int(d.argmax())]))
    assert record["n_oracle_calls"] == len(steps) == len(record["samples"])
    for step, item in zip(steps, record["samples"]):
        check(
            item,
            step=step,
            time_fs=step / 2,
            max_displacement_A=d[step],
            latent_energy_eV=energy[step],
            energy_error_meV_per_atom=(float(energy[step]) - item["oracle_energy_eV"]) * 125,
        )
    print("Matched", len(steps), "oracle checks to", path.name, subdir)


if __name__ == "__main__":
    report = json.loads((ROOT / "benchmarks/hyd81_300k_gpu_benchmark.json").read_text("utf8"))
    audit_hashes(report)
    oracle = load("oracle_nve")
    audit_setup(report, oracle)
    audit_nve(report, oracle)
    audit_nvt(report["nvt"], oracle, report.get("nvt_protocol"))
    if "nvt_protocol" in report:
        audit_samples("fixed_anchor")
        audit_samples()
    print("Hyd81 archive checks passed")
