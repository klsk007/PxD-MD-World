"""Audit the production ablation from saved measurements, independently of Torch.

Checks provenance and derived quantities. Timings and unsaved states cannot be
reproduced by this check. Run verify_superfluid_archive.py for the M2 audit.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from verify_superfluid_archive import ACCEL, HBAR, RHO, SPEEDS, check, image, require

DATA = Path(__file__).resolve().parent
METHODS = {
    "oracle": (192, 1),
    "v1_baseline_cslwm": (64, 15),
    "A_more_data_dt15": (64, 15),
    "B_more_data_dt8": (64, 8),
    "C_more_data_96_dt8": (96, 8),
}


def audit_training(training, m2):
    movies = training["movies"]
    held = training["held_out_movies"]
    seeds = {m["seed"] for m in movies + held}
    require(len(movies) == 48 and len(held) == 8 and len(seeds) == 56, "Movie split")
    for d in m2["training"].values():
        require(seeds.isdisjoint([d["train_seed"], d["held_out_seed"]]), "M2 seed overlap")
    check(training, fine_shape=[192, 192], oracle_dt_fs=1, fine_dx_A=0.375)
    for movie in movies + held:
        check(movie, duration_fs=1200)
        if "speed_m_s" in movie:
            require(min(abs(movie["speed_m_s"] - s) for s in SPEEDS) >= 1.5, "Tow leakage")
    for kind in ("subcritical", "supercritical"):
        clouds = [m for m in movies if m["kind"] == kind]
        require(len(clouds) == 12, "Dressed movies")
        for m in clouds:
            check(m, ramp_fs=1800, coast_fs=3000)
            require((m["speed_m_s"] < 58.1) == (kind == "subcritical"), "Cloud speed")
    require(training["windows_steps"] == {"15": 8, "8": 10}, "Rollouts")
    for n in (64, 96):
        model = training[str(n)]
        check(model, scale_uv=192 // n, dx_lat_A=72 / n, k_Nyq_inv_A=np.pi * n / 72)
        require(model["init_mode"] == "uncalibrated", "Prior")
        require(len(model["ae_loss"]) == 12 and len(model["epochs"]) == 10, "Epochs")
        require(max(model["native_flow_check"].values()) < 1e-11, "Training flow check")
        for epoch in model["epochs"]:
            for dt in (8, 15):
                check(epoch[str(dt)], field_steps=48 * 1200 // dt, force_steps=30 * 1200 // dt)


def audit_dispersion(row, model):
    q = np.linspace(0, row["spectrum_q_max_inv_A"], 1 + 64 * row["shape"][0])
    p, c = model["parameters"], np.array(model["radial_centers_inv_A"])
    b = sum(np.exp(-0.5 * ((q[:, None] + s * c) / (1.25 * c[1])) ** 2) for s in (-1, 1))
    b /= b.sum(1, keepdims=True)
    d = HBAR**2 * ACCEL / (2 * 4.002602) * q**2 * (1 + b @ p["kinetic_weights"])
    k = 0.03 + b @ np.ravel(p["density_weights"])
    v = 1e5 * np.sqrt(d[1:] * (d[1:] + 2 * RHO * k[1:])) / (HBAR * q[1:])
    check(row, v_L_m_s=v.min(), v_L_k_inv_A=q[1:][v.argmin()])


def audit_sweep(report, m2):
    runs = report["sweep"]
    ref = runs["oracle"]
    for name, (n, dt) in METHODS.items():
        run = runs[name]
        check(
            run,
            shape=[n, n],
            dt_fs=dt,
            late_start_ps=4.8,
            tow_ps=30,
            initial_position_A=m2["landau"]["initial_position_A"],
            speedup=ref["timing_seconds"] / run["timing_seconds"],
        )
        if name != "oracle":
            model = m2["training"]["2d"] if name.startswith("v1") else report["training"][str(n)]
            audit_dispersion(run, model)
        ripple = run["static_translation"]
        check(ripple, ripple_rms_eV_A=np.std(ripple["force_x_eV_A"]))
        timed = 0
        for i, (s, row) in enumerate(zip(SPEEDS, run["rows"], strict=True)):
            check(row, speed_m_s=s)
            if row["source"] == "milestone_2":
                require(name == "oracle" and s not in (35, 120), "Improper reuse")
                for speed in ("35", "120"):
                    comparison = ref["comparison_milestone_2"][speed]
                    require(comparison["drag_bitwise"] and comparison["counts_equal"], "Reuse gate")
            else:
                bins = np.asarray(row["drag_bins_eV_A"])
                require(len(bins) == 25, "Time bins")
                check(
                    row,
                    drag_eV_A=bins.mean(),
                    late_drag_eV_A=bins[4:].mean(),
                    max_detached_pairs=max(row["detached_pairs"]),
                    max_vortex_pairs=max(row["vortex_pairs"]),
                )
                if s in (35, 120):
                    timed += row["propagation_s"]
            if name == "oracle" or name.startswith("v1"):
                key = "oracle" if name == "oracle" else "cslwm"
                exact = True
                for metric in ("drag_eV_A", "late_drag_eV_A"):
                    expected = m2["landau"][metric][key][i]
                    exact &= row[metric].hex() == expected.hex()
                    np.testing.assert_allclose(row[metric], expected, rtol=0, atol=1e-16)
                for metric in ("max_vortex_pairs", "max_detached_pairs"):
                    require(row[metric] == m2["landau"][metric][key][i], "M2 pair count")
                if row["source"] == "milestone_2":
                    require(exact, "Archived reference")
                else:
                    comparison = run["comparison_milestone_2"][str(s)]
                    require(exact == comparison["drag_bitwise"], "M2 bit comparison")
        check(run, timing_seconds=timed)
        if name != "oracle":
            error = np.array(
                [
                    (r["late_drag_eV_A"] - t["late_drag_eV_A"]) * 1e6
                    for r, t in zip(run["rows"], ref["rows"], strict=True)
                ]
            )
            check(
                report["contrasts"][name],
                signed_errors_ueV_A=error,
                subcritical_mae_ueV_A=np.abs(error[:4]).mean(),
            )
    check(runs["A_more_data_dt15"], v_L_m_s=runs["B_more_data_dt8"]["v_L_m_s"])


def audit_cycles(edges, core):
    """Rebuild oriented periodic curves and locate the tracked line on the dual mesh."""
    links = {}
    for x, y, z, axis, sign in edges.tolist():
        low = [x, y, z]
        low[axis] = (low[axis] - 1) % 72
        a, b = tuple(low), (x, y, z)
        if sign < 0:
            a, b = b, a
        require(a not in links, "Ambiguous dual edge")
        links[a] = b
    require(set(links) == set(links.values()), "Open vortex")
    cycles, matched = [], []
    while links:
        path = [next(iter(links))]
        while path[-1] in links:
            path.append(links.pop(path[-1]))
        steps = (np.diff(path, axis=0) + 36) % 72 - 36
        winding = (steps.sum(0) // 72).tolist()
        cycles.append(winding)
        if winding == [0, 0, 1]:
            xyz = np.array(path[1:])[steps[:, 2] == 1]
            delta = image(core[xyz[:, 2]] - (xyz[:, :2] + 0.5) * 0.4, 28.8)
            matched.append(len(set(xyz[np.abs(delta).max(1) <= 0.20000001, 2])))
    require(max(matched, default=0) == np.isfinite(core[:, 0]).sum(), "Tracked line identity")
    return sorted(cycles)


def audit_control(control, raw):
    xyz = raw["q3_xyz_A"]
    core = raw["q3_core_xy_A"]
    edges = raw["q3_winding_edges"]
    check(
        control,
        time_ps=np.arange(101) * 1.2,
        steps=8000,
        dt_fs=15,
        imprinted_vortices_xy_charge=[
            [7.2, 7.2, 1],
            [21.6, 7.2, -1],
            [7.2, 21.6, -1],
            [21.6, 21.6, 1],
        ],
        initial_xyz_A=xyz[0],
        final_xyz_A=xyz[-1],
        target_tracked_fraction=np.isfinite(core).all(-1).mean(1),
    )
    require(len(np.unique(xyz[0, :, 2])) == 6, "Initial heights")
    initial = np.linalg.norm(xyz[0, :, :2] - 7.2, axis=1)
    require(np.all((initial >= 3) & (initial <= 6)), "Initial radii")
    z = xyz[:, :, 2] / 0.4
    j = np.arange(len(z))[:, None]
    a, b = (core[j, (np.floor(z).astype(int) + offset) % 72] for offset in (0, 1))
    target = a + (z % 1)[..., None] * image(b - a, 28.8)
    r = np.linalg.norm(image(xyz[..., :2] - target, 28.8), axis=2)
    captured = r < 1.5
    check(control, radii_A=r, captured_count=captured.sum(1))
    sizes, alignment, fractions, chains = [], [], [], []
    for i, frame in enumerate(xyz):
        rows = edges[edges[:, 0] == i, 1:]
        fractions.append(len(set(rows[(rows[:, 3] == 2) & (rows[:, 4] > 0), 2])) / 72)
        require(audit_cycles(rows, core[i]) == control["cycle_windings_xyz"][i], "Winding")
        dr = image(frame[:, None] - frame, 28.8)
        d = np.linalg.norm(dr, axis=2)
        contacts = np.triu(d < 3.5, 1)
        v = np.mean(np.abs(dr[contacts, 2]) / d[contacts]) if contacts.any() else None
        alignment.append(v)
        adj = (contacts | contacts.T) & np.outer(captured[i], captured[i])
        connected = adj | np.diag(captured[i])
        for k in range(6):
            connected |= np.outer(connected[:, k], connected[k])
        sizes.append(connected.sum(1).max())
        chains.append(sizes[-1] == 6 and adj.sum() == 10 and adj.sum(1).max() <= 2 and v > 0.8)
    check(
        control,
        tracked_fraction=fractions,
        largest_captured_cluster=sizes,
        z_alignment=alignment,
        six_atom_chain=chains,
    )


def main():
    report = json.loads((DATA / "superfluid_he4_ablation.json").read_text(encoding="utf8"))
    m2 = json.loads((DATA / "superfluid_he4_cslwm_benchmark.json").read_text(encoding="utf8"))
    require(not report["fast_cpu"] and report["gpu"] == "NVIDIA L40", "Production GPU")
    for path, digest in report["input_sha256"].items():
        require(hashlib.sha256((DATA.parent / path).read_bytes()).hexdigest() == digest, path)
    snapshots = DATA / "superfluid_he4_ablation_snapshots.npz"
    require(hashlib.sha256(snapshots.read_bytes()).hexdigest() == report["snapshots_sha256"], "NPZ")
    audit_training(report["training"], m2)
    audit_sweep(report, m2)
    with np.load(snapshots, allow_pickle=False) as raw:
        audit_control(report["quadrupole"], raw)
    print(
        "Verified training coverage, paired tows, winding and Ag capture for job", report["job_id"]
    )


if __name__ == "__main__":
    main()
