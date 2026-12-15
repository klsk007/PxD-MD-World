"""Render the three double-column paper figures from the archived measurements.

Run `python scripts/plot_paper_figures.py` in the project directory. Each PNG
embeds a panel-by-panel caption and the SHA-256 of the source report.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "benchmarks/paper_benchmark_summary.json"
WIDTH = 17.78 / 2.54
INK, MUTED, GRID = "#152C44", "#4C6178", "#D9E1E9"
TEAL, BLUE, RUST, VIOLET = "#00786D", "#2D62A7", "#BD4D10", "#804088"
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.axisbelow": True,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
}


def heading(ax, letter, label, note=None):
    ax.set_title(f"({letter})  {label}", loc="left", weight="bold", pad=7)
    if note:
        ax.set_title(note, loc="right", color=MUTED, pad=7)
    ax.grid(axis="y")


def vdos(report):
    cells = report["ambient"]["materials"]
    names = ("wurtzite-GaN", "wurtzite-AlN", "wurtzite-SiC", "rocksalt-MgO")
    fig = Figure(figsize=(WIDTH, 5.1))
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.13, top=0.87, hspace=0.32, wspace=0.12)
    for ax, letter, name in zip(axes.flat, "abcd", names):
        material = cells[name]
        spectrum = material["spectra"]
        x = np.asarray(spectrum["frequency_thz"])
        if spectrum["sigma_thz"] != 0.5 or (x[0], x[-1]) != (0, 40):
            raise ValueError("The caption assumes Gaussian σ = 0.50 THz and a 0–40 THz grid")
        phase, formula = name.split("-")
        heading(ax, letter, formula, f"{phase}  ·  {material['n_atoms']} atoms")
        ax.fill_between(x, spectrum["full_bz_dos"], color="#DBE5F1", lw=0)
        (bz,) = ax.plot(x, spectrum["full_bz_dos"], lw=1, color=BLUE, ls=(0, (2, 1.6)))
        (folded,) = ax.plot(x, spectrum["folded_dos"], lw=1.2, color=RUST)
        (md,) = ax.plot(x, spectrum["md_vdos"], lw=1.45, color=TEAL)
        ax.set(xlim=(0, 30), xticks=np.arange(0, 31, 5))
        ax.text(0.025, 0.96, "Cosine", transform=ax.transAxes, va="top", color=MUTED)
        for pos, label, key, color in ((0.29, "Γ", "folded", RUST), (0.63, "BZ", "full_bz", BLUE)):
            ax.text(
                pos,
                0.96,
                f"{label}  {spectrum[key]['cosine']:.3f}",
                transform=ax.transAxes,
                va="top",
                color=color,
            )
    maximum = max(max(line.get_ydata()) for ax in axes.flat for line in ax.lines)
    axes[0, 0].set_ylim(0, np.ceil(maximum * 1.25 / 0.05) * 0.05)
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    fig.legend(
        [md, folded, bz],
        ["Mass-weighted MD (2 ps)", "VASP Γ-folded", "VASP full BZ"],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.54, 1.0),
    )
    fig.supxlabel("Frequency (THz)", fontsize=10, x=0.55, y=0.018)
    fig.supylabel("Normalized density (THz⁻¹)", fontsize=10, x=0.015)
    return fig, (
        "Mass-weighted vibrational spectra from 2 ps NVE runs initialized at 300 K. "
        "(a) GaN, (b) AlN, (c) SiC and (d) MgO. Teal shows latent MD. Orange shows "
        "the VASP PBE DOS folded to the MD cell at Γ. Blue dashes and shading show "
        "the full Brillouin zone DOS. Each spectrum excludes translations or DC and "
        "has Gaussian broadening σ = 0.50 THz and unit area over 0–40 THz. Cosine "
        "similarities compare MD to each reference over that full interval without "
        "alignment. Only the 0–30 THz range is displayed."
    )


def ablation(report):
    cells = report["ablation"]
    materials = (("rocksalt-MgO", "MgO", 64), ("wurtzite-GaN", "GaN", 72))
    models = {
        "harmonic": ("FC2", RUST, "s"),
        "live": ("FC2 + SCF", BLUE, "o"),
        "residual": ("FC2 + SCF + residual", TEAL, "D"),
        "oracle": ("Full oracle", INK, "^"),
    }
    rows = [
        ("force_rmse_meV_per_A", "Force RMSE\n(meV/Å)", ("harmonic", "live", "residual")),
        ("energy_rmse_meV_atom", "Energy RMSE\n(meV/atom)", ("harmonic", "live", "residual")),
        ("multipole_mean", "Multipole shift\n(mean norm)", ("live", "residual", "oracle")),
        (
            "shift_from_300_THz",
            "In-plane Γ shift\nvs 300 K (THz)",
            ("harmonic", "live", "residual"),
        ),
    ]
    temperatures = ["300", "600", "900"]
    fig = Figure(figsize=(WIDTH, 7.9))
    axes = fig.subplots(4, 2, sharex=True)
    fig.subplots_adjust(left=0.186, right=0.975, top=0.91, bottom=0.119, hspace=0.31, wspace=0.32)
    for column, (name, formula, count) in enumerate(materials):
        records = [cells[name]["temperatures"][temp]["models"] for temp in temperatures]
        for row, (key, ylabel, variants) in enumerate(rows):
            ax = axes[row, column]
            letter = "abcdefgh"[2 * row + column]
            label = f"{formula}  ·  {count} atoms" if row == 0 else ""
            heading(ax, letter, label)
            if column == 0:
                ax.set_ylabel(ylabel)
            ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
            ax.set(xlim=(-0.5, 2.5), xticks=range(3), xticklabels=temperatures)
            if row == 3:
                ax.axhline(0, zorder=1, lw=0.9, color=MUTED)
            for offset, model in zip((-1, 0, 1), variants):
                _, color, marker = models[model]
                x = np.arange(3) + offset * 0.22
                y = np.asarray([record[model][key] for record in records], dtype=float)
                if row < 2:
                    ax.bar(x, y, 0.19, color=color)
                elif row == 2:
                    sd = [record[model]["multipole_std"] for record in records]
                    ax.errorbar(x, y, yerr=sd, fmt=marker, color=color, ms=4, capsize=4, lw=1.1)
                else:
                    ax.vlines(x, 0, y, color=color, lw=1.4)
                    ax.plot(x, y, ls="none", color=color, marker=marker, ms=5)
            if row < 2:
                ax.set_ylim(0, ax.get_ylim()[1] * 1.07)
            else:
                ax.margins(y=0.13)
    # Compare materials on equal scales, except for their distinct SCF baselines.
    for row in (0, 1):
        a, b = axes[row]
        limits = np.array([a.get_ylim(), b.get_ylim()])
        for panel in (a, b):
            panel.set_ylim(limits[:, 0].min(), limits[:, 1].max())
    extent = np.ceil(np.abs([ax.get_ylim() for ax in axes[3]]).max() * 10) / 10
    for ax in axes[3]:
        ax.set_ylim(-extent, extent)
    fig.align_ylabels(axes[:, 0])
    fig.legend(
        [Line2D([], [], ls="", marker=marker, color=color) for _, color, marker in models.values()],
        [label for label, _, _ in models.values()],
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.51, 1),
        handletextpad=0.1,
        columnspacing=1.0,
    )
    fig.supxlabel("Initial temperature (K)", x=0.57, y=0.057, fontsize=10)
    fig.text(
        0.5,
        0.016,
        "Whiskers show ±1 SD. The 1 ps spectra have a nominal resolution of 1 THz.",
        ha="center",
        color=MUTED,
    )
    return fig, (
        "Thermal ablation in rocksalt MgO (left) and wurtzite GaN (right). "
        "Orange squares denote pure FC2, blue circles add live SCF, teal diamonds "
        "add the learned residual to the SCF model, and navy triangles mark the full "
        "oracle. (a) and (b) show force component RMSE. (c) and (d) show potential energy RMSE. "
        "The bars compare models on identical oracle frames over 200 steps. "
        "(e) and (f) show the mean Frobenius norm of each trajectory’s converged electronic "
        "shift with ±1 temporal standard deviation. FC2 has no electronic observable. "
        "(g) and (h) show the in-plane Γ optical peak change relative to the same model at "
        "300 K. Peaks use the mass-weighted relative velocity of the two sublattices with "
        "a Hann window over 1 ps and parabolic interpolation. Shifts below the nominal "
        "1 THz resolution are exploratory. Points within each temperature are offset for clarity."
    )


def scaling(report):
    data = sorted(report["scaling"], key=lambda d: d["n_atoms"])
    atoms = [d["n_atoms"] for d in data]
    if atoms != [64, 216, 512]:
        raise ValueError("Scaling needs a row for each size, even on OOM")
    checkpointed = "activation_checkpointing" in report
    native = report["scaling_native"] if checkpointed else data
    failed = [str(d["n_atoms"]) for d in native if d["oracle"]["status"] == "oom"]
    protocol = "Full oracle (EqV3 checkpointing)" if checkpointed else "Full oracle (native)"
    note = "MgO on NVIDIA L40"
    if failed:
        note += f"   ·   Native oracle ran out of memory at {' and '.join(failed)} atoms"
    fig = Figure(figsize=(WIDTH, 8.2))
    fig.text(0.52, 0.942, note, ha="center", color=MUTED)
    grid = fig.add_gridspec(
        3,
        2,
        left=0.125,
        right=0.965,
        top=0.883,
        bottom=0.09,
        hspace=0.61,
        wspace=0.36,
        height_ratios=(1, 1, 1.17),
    )
    metrics = (
        ("a", "Step time (ms)", "ms_per_step"),
        ("b", "Peak allocation (MiB)", "peak_MiB"),
        ("c", "Throughput (atom·steps/s)", "atom_steps_per_s"),
        ("d", "Anchor setup (s)", "setup_s"),
    )
    for i, (letter, label, metric) in enumerate(metrics):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        heading(ax, letter, label)
        ax.set(xlim=(20, 555), xticks=atoms, xlabel="Atoms")
        if metric == "setup_s":
            values = [d["anchor"].get(metric) for d in data]
            ax.bar(atoms, np.array(values, float), width=70, color=MUTED)
            for n, seconds in zip(atoms, values):
                if seconds is not None:
                    ax.annotate(
                        f"{seconds:.2f}",
                        (n, seconds),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        color=INK,
                    )
                else:
                    ax.text(n, 0.05, "OOM", transform=ax.get_xaxis_transform(), ha="center")
            ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
            ax.yaxis.set_major_locator(MaxNLocator(4))
        else:
            for model, color, marker in (("oracle", INK, "^"), ("latent", TEAL, "o")):
                values = [d[model][metric] if d[model]["status"] == "ok" else None for d in data]
                ax.plot(atoms, values, color=color, marker=marker, ms=5, lw=1.4)
                upper = (model == "oracle") != (metric == "atom_steps_per_s")
                for n, value in zip(atoms, values):
                    if value is not None:
                        precision = 2 if value < 100 else 1 if value < 1000 else 0
                        ax.annotate(
                            f"{value:.{precision}f}",
                            (n, value),
                            xytext=(2 if n == 64 else 0, -7 if upper else 7),
                            textcoords="offset points",
                            ha="center",
                            color=color,
                            va="top" if upper else "bottom",
                            bbox={"fc": "white", "ec": "none", "pad": 0.25},
                        )
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter("{x:g}")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.margins(y=0.18)
    fig.legend(
        [
            Line2D([], [], color=INK, marker="^"),
            Line2D([], [], color=TEAL, marker="o"),
            Patch(color=MUTED),
        ],
        [protocol, "Latent MD", "Anchor setup"],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.53, 1),
    )
    ax = fig.add_subplot(grid[2, :])
    heading(ax, "e", "Speedup including setup")
    # Leave the break-even table outside the plot, even for nearly coincident curves.
    box = ax.get_position()
    ax.set_position([box.x0, box.y0, box.width * 0.64, box.height])
    ax.set(xscale="log", xlim=(0.1, 100), xticks=[0.1, 1, 10, 100], xlabel="Simulated time (ps)")
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_formatter("{x:g}×")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    table = fig.add_axes([box.x0 + box.width * 0.705, box.y0, box.width * 0.295, box.height])
    table.set_axis_off()
    table.text(0, 0.94, "Atoms", weight="bold")
    table.text(1, 0.94, "Break-even", weight="bold", ha="right")
    styles = ((BLUE, "-"), (RUST, "--"), (VIOLET, "-."))
    ps = np.geomspace(0.1, 100, 401)
    for i, (row, (color, ls)) in enumerate(zip(data, styles)):
        y = 0.69 - i * 0.25
        table.axhline(y + 0.157, color=GRID, lw=0.8)
        table.text(0.18, y, str(row["n_atoms"]), va="center", color=color)
        if row["status"] == "ok":
            steps = ps * 1000 / row["dt_fs"]
            wall = 1000 * row["anchor"]["setup_s"] + steps * row["latent"]["ms_per_step"]
            speedup = steps * row["oracle"]["ms_per_step"] / wall
            ax.plot(ps, speedup, lw=1.6, ls=ls, color=color)
            table.plot([0, 0.14], [y, y], color=color, lw=1.6, ls=ls)
            crossing = row["break_even_ps"]
            note = f"{crossing:.3g} ps" if crossing is not None else "None"
        else:
            note = row["status"].upper()
        table.text(1, y, note, va="center", ha="right", color=color)
    table.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_ylim(bottom=0)
    caption = (
        f"MgO supercell scaling on one NVIDIA L40. Navy triangles show the {protocol} "
        "and teal circles show latent MD. (a) Step time, (b) peak allocated GPU memory, "
        "and (c) throughput use logarithmic vertical axes. (d) Gray bars show measured "
        "symmetry-reduced anchor construction times. (e) Projected total speedup for "
        "64 (solid blue), 216 (dashed orange) and 512 atoms (dash-dot purple). Oracle "
        "wall time divided by one anchor setup plus latent rollout assumes constant "
        "measured cost per step. The table gives the time at parity. Only completed "
        "measurements are shown."
    )
    if checkpointed:
        caption += " The oracle and anchor use GPU activation checkpointing in EqV3."
    if failed:
        caption += f" Native oracle evaluation ran out of memory at {' and '.join(failed)} atoms."
    for row in native:
        if row["anchor"]["status"] == "oom":
            caption += f" Native anchor setup also ran out of memory at {row['n_atoms']} atoms."
    return fig, caption


FIGURES = {
    "1": ("paper_fig1_vdos_4crystals.png", vdos),
    "2": ("paper_fig2_anharmonic_temp_ablation.png", ablation),
    "3": ("paper_fig3_scaling_breakeven.png", scaling),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--figure", choices=FIGURES)
    args = parser.parse_args()
    raw = args.report.read_bytes()
    report = json.loads(raw)
    source = f"{args.report.name}, SHA-256 {hashlib.sha256(raw).hexdigest()}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        for number in [args.figure] if args.figure else FIGURES:
            filename, render = FIGURES[number]
            fig, caption = render(report)
            output = args.output_dir / filename
            fig.savefig(output, dpi=600, metadata={"Description": caption, "Source": source})
            print(output)


if __name__ == "__main__":
    main()
