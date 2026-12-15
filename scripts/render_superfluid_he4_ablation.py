"""Plot the matched 2D tow sweep and Ag capture, including the archived dipole.

Run python scripts/render_superfluid_he4_ablation.py from the project directory.
Uses NumPy, SciPy, Pillow and Matplotlib. The comparison always uses the intact
Milestone 2 dipole archive, even for a short --input-dir smoke-test run.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from render_superfluid_he4_results import scene
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
STEM = "superfluid_he4_ablation"
INK, MUTED, GRID = "#12293D", "#4D6476", "#D8E2E8"
TEAL, RUST = "#00776B", "#B74412"
# Report key, legend label, line color, marker, dash pattern, marker size.
METHODS = (
    ("oracle", "Oracle", INK, "o", "-", 8),
    ("v1_baseline_cslwm", "v1", RUST, "^", "--", 7),
    ("A_more_data_dt15", "A", "#8048A4", "s", (0, (4, 2, 1, 2)), 8),
    ("B_more_data_dt8", "B", "#2265B4", "D", (0, (2, 2)), 5),
    ("C_more_data_96_dt8", "C", TEAL, "o", "-", 4),
)


def load_record(path, snapshots, keys):
    record = json.loads(path.read_text(encoding="utf8"))
    if hashlib.sha256(snapshots.read_bytes()).hexdigest() != record["snapshots_sha256"]:
        raise ValueError(f"Snapshot checksum mismatch for {path}")
    with np.load(snapshots, allow_pickle=False) as data:
        return record, {k: data[k] for k in keys}


def axes(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.7)
    return ax


def drag_panel(fig, report):
    sweep = report["sweep"]
    v_l = sweep["oracle"]["v_L_m_s"]
    speeds = np.array([r["speed_m_s"] for r in sweep["oracle"]["rows"]])
    vlow = speeds < v_l
    ax = axes(fig, [0.070, 0.506, 0.401, 0.344])
    ax.axvline(v_l, ls=":", lw=1.2, color=MUTED, ymax=0.31)
    ax.text(
        v_l - 1.5,
        0.265,
        rf"$v_{{\rm L}}$ = {v_l:.1f} m/s",
        color=MUTED,
        transform=ax.get_xaxis_transform(),
        fontsize=10,
        bbox=dict(fc="white", ec="none", pad=1),
        ha="right",
    )
    ax.set(xlabel="Tow speed (m/s)", ylabel="Late drag (μeV/Å)", xticks=speeds)
    zoom = axes(fig, [0.100, 0.654, 0.169, 0.159])
    zoom.set_facecolor("#F3F7F9")
    zoom.set_xticks(speeds[vlow])
    zoom.tick_params(labelsize=9)
    zoom.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    zoom.set_title("Subcritical speeds (m/s)", fontsize=10, pad=5)
    for panel in [ax, zoom]:
        panel.axhline(0, color=MUTED, lw=0.8)
        panel.margins(x=0.04, y=0.10)

    table = fig.add_axes([0.029, 0.111, 0.455, 0.286])
    table.set(xlim=(0, 1), ylim=(5.6, -0.6))
    table.axis("off")
    columns = (0.251, 0.353, 0.485, 0.612, 0.756, 0.868, 0.992)
    table.text(0.01, 0, "Method", weight="bold", va="center")
    rate = "CPU" if report["fast_cpu"] else "GPU"
    headings = ["Grid", "Step", "35 m/s", "48 m/s", r"$v_{\rm L}$ (m/s)", "Pairs", rate]
    for x, label in zip(columns, headings):
        table.text(x, 0, label, weight="bold", va="center", ha="right")
    for y in [0.48, 5.52]:
        table.axhline(y, color=GRID, lw=1.2)
    for i, (key, label, color, marker, style, ms) in enumerate(METHODS, 1):
        method = sweep[key]
        rows = method["rows"]
        np.testing.assert_array_equal(speeds, [r["speed_m_s"] for r in rows])
        late = np.array([r["late_drag_eV_A"] for r in rows]) * 1e6
        line = dict(
            color=color,
            marker=marker,
            ms=ms,
            ls=style,
            lw=2.1 if label == "A" else 1.7,
            mew=1.4,
            mfc=color if i == 5 else "white",
        )
        ax.plot(speeds, late, **line)
        zoom.plot(speeds[vlow], late[vlow], **line)
        table.plot([0.009, 0.039, 0.069], [i] * 3, markevery=[1], **line)
        table.text(0.088, i, label, color=color, va="center", weight="bold")
        forces = dict(zip(speeds, late))
        velocity = method["v_L_m_s"]
        metrics = (
            f"{method['shape'][0]}²",
            f"{method['dt_fs']:g} fs",
            f"{forces[35]:.2f}",
            f"{forces[48]:.2f}",
            "n/a" if velocity is None else f"{velocity:.2f}",
            str(rows[-1]["max_detached_pairs"]),
            f"{method['speedup']:.1f}×",
        )
        for x, value in zip(columns, metrics):
            table.text(x, i, value.replace("-", "−"), va="center", ha="right")
    fig.text(
        0.033,
        0.073,
        f"Pairs = peak detached pairs at 120 m/s. {rate} = propagation speedup.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.033,
        0.040,
        "A expands training. B changes only the step. C uses a finer grid.",
        color=MUTED,
        fontsize=10,
    )


def capture_panel(fig, runs):
    ax = axes(fig, [0.565, 0.557, 0.405, 0.293])
    cutoff = runs[0][1]["capture_cutoff_A"]
    end = max(run["time_ps"][-1] for _, run, *_ in runs)
    ax.axhspan(0, cutoff, color="#DBF2EA")
    ax.axhline(cutoff, color=TEAL, ls=":", lw=1.2)
    ax.set(xlabel="Time (ps)", ylabel="Distance to core (Å)", xlim=(0, end))
    for i, (label, ag, data, color, tracking, path) in enumerate(runs):
        np.testing.assert_allclose(data["ag3_xyz_A"][-1], ag["final_xyz_A"])
        np.testing.assert_allclose(data["ag3_time_ps"], ag["time_ps"])
        np.testing.assert_allclose(cutoff, ag["capture_cutoff_A"])
        t = np.asarray(ag["time_ps"])
        r = np.asarray(ag["radii_A"], dtype=float)
        # A missing filament is a gap. Do not silently average a changing subset.
        ax.plot(t, r, lw=0.8, color=color, alpha=0.35)
        ax.plot(t, r.mean(1), lw=2.4, color=color, label=label, ls="-" if i else "--")

        center = 0.645 + i * 0.216
        panel = fig.add_axes([center - 0.098, 0.125, 0.196, 0.325])
        panel.imshow(scene(data, -1, ag["box_A"], size=1100, angle=0.35, light=True))
        panel.axis("off")
        fig.text(
            center, 0.444, f"{label}  ·  {t[-1]:g} ps", color=color, ha="center", weight="bold"
        )
        fig.text(
            center,
            0.108,
            f"Peak capture {max(ag['captured_count'])}/6   ·   "
            f"Max cluster {max(ag['largest_captured_cluster'])}",
            ha="center",
            fontsize=10.5,
        )
        fig.text(
            center,
            0.073,
            f"Axial max {path}   ·   Min. tracking {min(ag[tracking]):.0%}",
            color=MUTED,
            ha="center",
            fontsize=10.5,
        )
    ax.set_ylim(0, ax.get_ylim()[1] * 1.19)
    dipole, quad = runs[0][1], runs[1][1]
    lost = np.flatnonzero(np.asarray(dipole["tracked_fraction"]) < 1)
    incomplete = np.flatnonzero(np.asarray(quad["captured_count"]) < 6)
    first = incomplete[-1] + 1 if len(incomplete) else 0
    if len(lost) and first < len(quad["time_ps"]):
        event = dipole["time_ps"][lost[0]]
        capture = quad["time_ps"][first]
        for time, text, color, side in [
            (capture, "All six captured", TEAL, -1),
            (event, "Tracking loss", RUST, 1),
        ]:
            ax.axvline(time, color=color, lw=0.9, alpha=0.72, ls=":", ymax=0.91)
            ax.text(
                time + 1.3 * side,
                0.93,
                f"{text}\n{time:g} ps",
                color=color,
                fontsize=9.5,
                transform=ax.get_xaxis_transform(),
                va="top",
                ha="left" if side == 1 else "right",
                bbox=dict(fc="white", ec="none", pad=0.7, alpha=0.92),
            )
    ax.legend(frameon=False, loc="upper left", handlelength=2, labelspacing=0.42)
    fig.text(
        0.753,
        0.040,
        "Cyan shows the 30% bulk density surface. Gold marks Ag.",
        color=MUTED,
        ha="center",
        fontsize=10,
    )


def render(report, snaps, dipole, original, output):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.linewidth": 0.9,
            "text.color": INK,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig = plt.figure(figsize=(14, 8.25))
    fig.text(0.029, 0.938, "a    Drag on a towed impurity in 2D", weight="bold", size=17)
    fig.text(0.523, 0.938, "b    Six Ag atoms near a vortex in 3D", weight="bold", size=17)
    oracle = report["sweep"]["oracle"]
    subtitle = (
        "CPU smoke test"
        if report["fast_cpu"]
        else f"Signed mean force opposing motion from {oracle['late_start_ps']:g} "
        f"to {oracle['tow_ps']:g} ps"
    )
    fig.text(0.033, 0.893, subtitle, color=MUTED, size=12)
    fig.text(
        0.527,
        0.893,
        "Bold curves average all six radii. Green marks capture below 1.5 Å.",
        color=MUTED,
        size=11.5,
    )
    drag_panel(fig, report)
    new = dict(
        ag3_xyz_A=snaps["q3_xyz_A"],
        ag3_time_ps=snaps["q3_time_ps"],
        ag3_rho=snaps["q3_final_rho"][None],
    )
    q = report["quadrupole"]
    capture_panel(
        fig,
        [
            (
                "Dipole",
                dipole,
                original,
                RUST,
                "tracked_fraction",
                max(q["dipole_axial_path_atoms"]),
            ),
            ("Quadrupole", q, new, TEAL, "target_tracked_fraction", max(q["axial_path_atoms"])),
        ],
    )
    caption = (
        "Superfluid helium-4. The inset expands the subcritical part of the signed drag "
        "in μeV/Å. The vertical mark indicates the oracle Landau speed. Lines join samples. "
        "The 3D plots compare individual trajectories with different starting radii and "
        "vortex preparations. Fine lines track each Ag radius. Bold means require all six "
        "radii. Coverage is the minimum fraction of z slices with a tracked positive core. "
        "The quadrupole tracker additionally rejects jumps above L/8 to avoid switching cores. "
        "A cluster connects captured atoms separated by less than 3.5 Å. Axial path length "
        "counts atoms in an unbranched captured chain with mean |Δz|/r > 0.8. The final decoded "
        "density includes impurity cavities. A ring-like depletion alone cannot establish "
        "reconnection. The views use the same periodic x offset and camera."
    )
    fig.savefig(output, dpi=360, metadata={"Description": caption})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report, snaps = load_record(
        args.input_dir / f"{STEM}.json",
        args.input_dir / f"{STEM}_snapshots.npz",
        ("q3_xyz_A", "q3_time_ps", "q3_final_rho"),
    )
    old, original = load_record(
        DATA / "superfluid_he4_cslwm_benchmark.json",
        DATA / "superfluid_he4_snapshots.npz",
        ("ag3_xyz_A", "ag3_time_ps", "ag3_rho"),
    )
    out = args.output_dir or (args.input_dir if report["fast_cpu"] else ROOT / "outputs")
    out.mkdir(parents=True, exist_ok=True)
    name = STEM + ("_smoke" if report["fast_cpu"] else "") + ".png"
    render(report, snaps, old["assembly"], original, out / name)


if __name__ == "__main__":
    main()
