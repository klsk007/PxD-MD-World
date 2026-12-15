"""Plot the two pulsed TTM studies from their measured JSON and NPZ archives."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as effects
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
INK, GRID, MUTED = "#122D43", "#DCE5EB", "#486478"
TEAL, ORANGE, BLUE, PURPLE = "#007F73", "#C45313", "#2A62A5", "#943B78"
HYD = {"wannier": TEAL, "isotropic": ORANGE}
AL = {"effective": TEAL, "sensitivity": ORANGE}
HKL = {"200": BLUE, "220": PURPLE, "311": TEAL}
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.axisbelow": True,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
}


def load(name):
    path = ROOT / "benchmarks" / f"epc_ttm_{name}_validation.json"
    raw = path.read_bytes()
    report = json.loads(raw)["systems"]
    sources = [f"{path.name} {hashlib.sha256(raw).hexdigest()}"]
    data = {}
    for material, row in report.items():
        archive = ROOT / "outputs" / f"epc_ttm_{material}.npz"
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != row["archive_sha256"]:
            raise ValueError(f"NPZ checksum mismatch for {material}")
        sources.append(f"{archive.name} {digest}")
        with np.load(archive, allow_pickle=False) as arrays:
            data[material] = dict(arrays)
    return report, data, "\n".join(sources)


def panel(ax, letter, title, ylabel):
    ax.set_title(f"({letter})  {title}", loc="left", weight="bold", pad=6)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.grid(axis="y")


def legend(fig, labels, colors, y, ode=False):
    handles = [Line2D([], [], color=c, lw=2) for c in colors]
    if ode:
        handles.append(Line2D([], [], color=INK, ls="--", lw=1.3))
        labels.append("TTM ODE")
    fig.legend(
        handles,
        labels,
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=(0.5, y),
        handlelength=2.4,
        handletextpad=0.6,
        columnspacing=2.0,
    )


def series(ax, t, values, color, window_fs):
    """Keep the raw mean visible. Draw only complete, centered boxcar windows."""
    x = t / 1000
    half = round(window_fs / (2 * (t[1] - t[0])))
    n = 2 * half + 1
    ax.plot(x, values, lw=0.55, color=color, alpha=0.2)
    ax.plot(x[half:-half], np.convolve(values, np.ones(n) / n, "valid"), lw=1.3, color=color)
    ax.set_xlim(x[0], x[-1])


def temperatures(axes, data, runs):
    for ax, key, window in zip(axes, ("Te_K", "Ti_K"), (10, 60)):
        t = data["time_fs"]
        for label, color in runs.items():
            series(ax, t, data[f"{label}_{key}"].mean(0, dtype=float), color, window)
            # The trace-matched controls share one ODE to numerical precision.
            if label == "isotropic":
                continue
            ax.plot(
                t / 1000,
                data[f"{label}_ode_{key}"],
                lw=1.15,
                ls="--",
                zorder=5,
                color=INK if label == "wannier" else color,
                path_effects=[effects.withStroke(linewidth=2.2, foreground="white")],
            )


def hydrides(report, data):
    fig = Figure(figsize=(8.1, 9.2))
    axes = fig.subplots(4, 2)
    fig.subplots_adjust(left=0.116, right=0.97, top=0.85, bottom=0.106, wspace=0.36, hspace=0.65)
    fig.suptitle("Pulsed heating in high-pressure hydrides", y=0.98, weight="bold", size=14)
    legend(fig, ["Wannier EPC", "Trace-matched isotropic"], HYD.values(), 0.924, ode=True)
    for col, (name, formula, metal) in enumerate((("h3s", "H₃S", "S"), ("cah6", "CaH₆", "Ca"))):
        row, obs = report[name], data[name]
        te, ti, split, modes = axes[:, col]
        material = f"{formula}  ·  {row['pressure_GPa']:.1f} GPa"
        panel(te, "ab"[col], material, r"$T_\mathrm{e}$ (K)")
        panel(ti, "cd"[col], "Ionic heating", r"$T_\mathrm{i}$ (K)")
        panel(
            split, "ef"[col], "Sublattice difference", rf"$T_\mathrm{{H}}-T_\mathrm{{{metal}}}$ (K)"
        )
        temperatures((te, ti), obs, HYD)
        for label, color in HYD.items():
            diff = obs[f"{label}_TH_K"] - obs[f"{label}_TX_K"]
            series(split, obs["time_fs"], diff.mean(0, dtype=float), color, 60)
        split.axhline(0, color=MUTED, lw=0.8, zorder=1)
        split.set_xlabel("Time (ps)")
        panel(modes, "gh"[col], "Mode linewidths", r"$\Gamma_\nu\,/\,\bar{\gamma}$")
        nu = np.array(row["anchor"]["frequencies_THz"])
        epc = row["epc"]
        ratio = np.array(epc["mode_linewidths_inv_fs"]) / epc["mean_rate_inv_fs"]
        if ratio.min() > 0:
            modes.set_yscale("log")
        else:
            modes.set_ylim(bottom=0, top=1.12 * max(1, ratio.max()))
        modes.axhline(1, color=ORANGE, lw=1.4)
        modes.vlines(nu, 1, ratio, color=TEAL, alpha=0.35, lw=1)
        modes.scatter(nu, ratio, s=20, color=TEAL, edgecolor="white", linewidth=0.45, zorder=3)
        modes.set_xlabel("Mode frequency (THz)")
        modes.margins(x=0.08, y=0.13)
    for left, right in axes:
        # Use a common scale within each observable for direct column comparisons.
        bottom = min(left.get_ylim()[0], right.get_ylim()[0])
        top = max(left.get_ylim()[1], right.get_ylim()[1])
        left.set_ylim(bottom, top)
        right.set_ylim(bottom, top)
    fig.align_ylabels(axes[:, 0])
    fig.align_ylabels(axes[:, 1])
    fig.text(
        0.5,
        0.022,
        "Faint lines show ensemble means. Moving averages span 10 fs for electrons "
        "and 60 fs for ions.",
        ha="center",
        color=MUTED,
        size=8.5,
    )
    return fig


def spectrum(ax, record):
    vdos = record["vdos"]
    freq = np.array(vdos["frequency_THz"])
    power = np.array(vdos["power"])
    power /= power.max()
    ref, maximum = vdos["reference_cutoff_THz"], vdos["harmonic_cutoff_THz"]
    ax.fill_between(freq, 0, power, color="#D7E7F6", lw=0)
    ax.plot(freq, power, color=BLUE, lw=1.3)
    ax.axvline(maximum, lw=1.3, color=INK, label=f"Modes end at {maximum:.2f} THz")
    ax.axvline(ref, lw=1.3, ls="--", color=PURPLE, label=f"Reference ≈ {ref:.1f} THz")
    ax.set(xlabel="Frequency (THz)", xlim=(0, 1.28 * max(ref, maximum)), ylim=(0, 1.6))
    ax.set_yticks([0, 0.5, 1])
    ax.legend(loc="upper left", fontsize=8, frameon=True, edgecolor="none", framealpha=0.9)


def aluminum(report, data):
    record, obs = report["al_ued"], data["al_ued"]
    fig = Figure(figsize=(8.1, 8.0))
    axes = fig.subplots(3, 2)
    fig.subplots_adjust(left=0.116, right=0.97, top=0.844, bottom=0.17, wspace=0.36, hspace=0.74)
    fig.suptitle("Aluminum heating and simulated Bragg intensities", y=0.98, weight="bold", size=14)
    labels = [
        rf"$G = {record['runs'][label]['G_ep_W_per_m3_K'] / 1e17:.2f}\times 10^{{17}}$ W m⁻³ K⁻¹"
        for label in AL
    ]
    legend(fig, labels.copy(), AL.values(), 0.92, ode=True)
    (te, ti), (msd, vdos), bragg = axes
    panel(te, "a", "Electrons", r"$T_\mathrm{e}$ (K)")
    panel(ti, "b", "Ions", r"$T_\mathrm{i}$ (K)")
    temperatures((te, ti), obs, AL)
    for ax in (te, ti):
        ax.set_xlabel("Time (ps)")
    panel(msd, "c", "Mean-square displacement", r"$\Delta\langle u^2\rangle$ (Å²)")
    msd.axhline(0, color=MUTED, lw=0.8, zorder=1)
    msd.set_xlabel("Time (ps)")
    panel(vdos, "d", "300 K NVE spectrum", "Relative power")
    spectrum(vdos, record)
    bragg[1].sharey(bragg[0])
    for i, (key, color) in enumerate(AL.items()):
        series(msd, obs["time_fs"], obs[f"{key}_delta_msd_A2"], color, 60)
        ax = bragg[i]
        panel(ax, "ef"[i], labels[i], r"$I_{hkl}(t)\,/\,I_{hkl}(0)$")
        ax.axhline(1, color=MUTED, lw=0.8, zorder=1)
        for hkl, shade in HKL.items():
            series(ax, obs["time_fs"], obs[f"{key}_I{hkl}"], shade, 60)
        ax.set_xlabel("Time (ps)")
    legend(fig, [f"({hkl})" for hkl in HKL], HKL.values(), 0.068)
    fig.align_ylabels(axes[:, 0])
    fig.align_ylabels(axes[:, 1])
    fig.text(
        0.5,
        0.016,
        "Faint lines show ensemble results. Moving averages span 10 fs for electrons "
        "and 60 fs for ions and diffraction.",
        ha="center",
        color=MUTED,
        size=8.3,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["hyd81", "al_ued"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        for name, suffix, draw in (
            ("hyd81", "h3s_cah6", hydrides),
            ("al_ued", "al_ued", aluminum),
        ):
            if args.figure and name != args.figure:
                continue
            report, data, sources = load(name)
            dest = args.output_dir / f"epc_ttm_{suffix}_validation.png"
            draw(report, data).savefig(dest, dpi=450, metadata={"Source": sources})
            print(dest)


if __name__ == "__main__":
    main()
