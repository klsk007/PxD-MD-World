"""Audit v0.2.0 Hyd81 outputs on CPU. Never reload the production model."""

import json

import numpy as np
import torch
from verify_hyd81_archive import ACCEL, KB, OUT, ROOT, check, rms, sha


def audit_trajectory(record, data, tau, ref):
    """Recover temperatures, work errors, distances and drift from native frames."""
    x, v, f = (data[k] for k in ("positions", "velocities", "forces"))
    n = len(x)
    assert x.shape == v.shape == f.shape == (record["steps"] + 1, 8, 3)
    assert all(np.isfinite(a).all() for a in data.values())
    np.testing.assert_array_equal(v[0], ref["velocities"][0])
    ke = (v**2 * data["masses"][:, None]).sum((1, 2)) / (2 * ACCEL)
    np.testing.assert_allclose(data["temperatures_K"], 2 * ke / (21 * KB), rtol=1e-6)
    temp = data["temperatures_K"]
    np.testing.assert_allclose(temp[0], 300, atol=1e-4)
    disp = np.linalg.norm(x - tau, axis=2)
    i, j = np.triu_indices(8, 1)
    dr = x[:, i] - x[:, j]
    closest = np.linalg.norm(dr - np.rint(dr / 3) * 3, axis=2).min()
    work = (0.5 * (f[1:] + f[:-1]) * np.diff(x, axis=0)).sum((1, 2))
    imbalance = abs(np.diff(data["potential_energies_eV"]) + work) * 125
    events = record["reanchor_events"]
    for event in events:
        index = event["step"]
        check(event, post_energy_eV=data["potential_energies_eV"][index])
        check(event, energy_jump_eV=event["post_energy_eV"] - event["pre_energy_eV"])
    check(
        record,
        temperature_mean_K=temp.mean(),
        temperature_std_K=temp.std(),
        max_from_equilibrium_A=disp.max(),
        min_pair_dist_A=closest,
        frames_beyond_035_A=(disp.max(1) > 0.35).sum(),
        max_abs_work_error_meV_atom=imbalance.max(),
        median_abs_work_error_meV_atom=np.sort(imbalance)[(n - 2) // 2],
        n_reanchors=sum(e["action"] == "rebuild" for e in events),
        n_cache_hits=sum(e["action"] == "restore" for e in events),
        max_abs_switch_meV_atom=max((abs(e["energy_jump_eV"]) for e in events), default=0) * 125,
        max_force_switch_eV_A=max((e["force_jump_eV_A"] for e in events), default=0),
    )
    if n == 4001:
        np.testing.assert_array_equal(x[0], tau)
        probes = record["oracle_audit"]
        assert {s["step"] for s in probes} == {*range(0, 4001, 200), int(disp.max(1).argmax())}
        for key in ("energy_error_meV_atom", "force_rmse_meV_A"):
            check(record, **{"audit_rms_" + key: rms(np.array([s[key] for s in probes]))})
    else:
        np.testing.assert_array_equal(x[0], ref["positions"][0])
        delta = (data["total_energies_eV"] - data["total_energies_eV"][0]) * 125
        spectra = [
            (abs(np.fft.rfft(vector, n=2 * n, axis=0)) ** 2).sum((1, 2))[1:]
            for vector in (v, ref["velocities"])
        ]
        check(
            record,
            energy_drift_meV_per_atom=delta[-1],
            max_abs_drift_meV_per_atom=abs(delta).max(),
            position_rmse_A=rms(x - ref["positions"]),
            vdos_pearson=np.corrcoef(spectra)[0, 1],
            peak_THz=(spectra[0].argmax() + 1) * 1000 / (2 * n * record["dt_fs"]),
        )


def main():
    report = json.loads((ROOT / "benchmarks/v020_h3s_upgrade_benchmark.json").read_text("utf8"))
    assert report["gpu"] == "NVIDIA L40" and report["job_id"]
    for path, digest in report["code_sha256"].items():
        assert sha(ROOT / path) == digest, path
    assert (
        sha(ROOT / "benchmarks/hyd81_300k_gpu_benchmark.json") == report["baseline_archive_sha256"]
    )
    assert (
        sha(ROOT / "upstream/PxD-World/checkpoints/PxD-SCF-Hyd81-SADL.pt")
        == report["checkpoint_sha256"]
    )
    np.testing.assert_allclose(
        report["pressure_GPa"], -np.trace(report["stress_eV_per_A3"]) * 160.21766208 / 3, rtol=1e-6
    )
    assert abs(report["pressure_GPa"] - 188.6) < 0.1
    oracle_path = OUT / "v020_oracle_nve.pt"
    assert sha(oracle_path) == report["reference_sha256"]
    raw = torch.load(oracle_path, map_location="cpu", weights_only=True)
    ref = {k: v.double().numpy() for k, v in raw.items() if torch.is_tensor(v)}
    tau = np.array(report["relaxed_positions_A"])
    u = np.array(report["thermal_start"]["displacements_A"]).flatten()
    h = np.array(report["anchor"]["full_hessian_eV_per_A2"])
    np.testing.assert_allclose(u @ h @ u / 2, 21 * KB * 300 / 2, rtol=1e-6)
    assert report["oracle_nve"]["n_oracle_calls"] == 1001
    audit_trajectory(report["oracle_nve"], ref, tau, ref)
    for version, prefix, head in (
        ("v0.1.0", "before", "hyd81_residual.pt"),
        ("v0.2.0", "after", "v020_residual.pt"),
    ):
        model = report[version]
        assert sha(OUT / head) == model["training"]["weights_sha256"]
        probe = model["fixed_anchor_probe"]
        assert sha(OUT / "fixed_anchor/hyd81_md.npz") == probe["trajectory_sha256"]
        check(probe, error_meV_atom=(probe["fixed_anchor_eV"] - probe["oracle_eV"]) * 125)
        for ensemble, steps in (("nve", 1000), ("nvt", 4000)):
            path = OUT / f"v020_{prefix}_{ensemble}.npz"
            assert sha(path) == model[ensemble + "_sha256"]
            record = model[ensemble]
            check(record, dt_fs=0.5, steps=steps, n_oracle_calls=49 * record["n_reanchors"])
            with np.load(path, allow_pickle=False) as archive:
                audit_trajectory(record, {k: v.astype(float) for k, v in archive.items()}, tau, ref)
            if version == "v0.2.0":
                check(record, max_abs_switch_meV_atom=0.0, max_force_switch_eV_A=0.0)
            print(version, ensemble, steps, "steps verified")
    training = report["v0.2.0"]["training"]
    samples = OUT / "v020_training.npz"
    assert sha(samples) == training["frames_sha256"]
    with np.load(samples, allow_pickle=False) as archive:
        frames = archive["positions_A"].astype(float)
        assert frames.shape == (training["sampler"]["n_frames"], 8, 3)
        assert len(np.unique(frames, axis=0)) == len(frames)
        np.testing.assert_array_equal(frames, (tau.astype("f4") + archive["displacements_A"]))
    # Compare raw FP32 geometries in double precision without building a
    # (training, trajectory, atoms, xyz) array for the entire 2 ps run.
    with np.load(OUT / "v020_after_nvt.npz", allow_pickle=False) as data:
        for key, pos in (("test_split", ref["positions"]), ("nvt_split", data["positions"])):
            minimum = min(
                np.sqrt(((frames[:, None] - block) ** 2).mean((2, 3))).min()
                for block in np.array_split(pos, 32)
            )
            assert minimum >= 1e-6
            check(report["v0.2.0"][key], min_cartesian_rms_A=minimum)
    fit, fine = training["stage1"], training["stage2"]
    assert fit["selected_epoch"] == np.argmin([row["val_loss"] for row in fit["metrics"]])
    assert sorted(fit["train_indices"] + fit["val_indices"]) == list(range(fit["n_oracle_calls"]))
    assert len(fit["train_indices"]) >= 200 and fit["val_indices"]
    assert set(fine["train_indices"]) <= set(fit["train_indices"])
    assert fine["n_oracle_calls"] == len(fine["train_indices"]) * (
        1 + fine["config"]["rollout_steps"]
    )
    assert all(report["v0.2.0"][k]["overlapping_frames"] == 0 for k in ("test_split", "nvt_split"))
    print("Verified archive hashes, common initial states, split and validation selection")


if __name__ == "__main__":
    main()
