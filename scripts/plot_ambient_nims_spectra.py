"""Plot all four measured overlays directly from the archived unit-area curves."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "benchmarks/ambient_nims_300k_benchmark.json"
PANELS = {
    "wurtzite-GaN": "(a)  GaN",
    "wurtzite-AlN": "(b)  AlN",
    "wurtzite-SiC": "(c)  SiC",
    "rocksalt-MgO": "(d)  MgO",
}


def plot(report, output):
    raw = report.read_bytes()
    cells = json.loads(raw)["materials"]
    ink = "#142B43"
    teal = "#00786F"
    style = {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.labelcolor": ink,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    }
    with mpl.rc_context(style):
        fig = Figure(figsize=(17.78 / 2.54, 12.7 / 2.54))
        axes = fig.subplots(2, 2, sharex=True, sharey=True)
        fig.subplots_adjust(left=0.13, bottom=0.14, right=0.973, top=0.87, hspace=0.16, wspace=0.1)
        for ax, (name, label) in zip(axes.flat, PANELS.items()):
            s = cells[name]["spectra"]
            x = np.array(s["frequency_thz"])
            if s["sigma_thz"] != 0.5:
                raise ValueError("The caption requires Gaussian sigma 0.50 THz")
            ax.set(
                xlim=(0, 30), ylim=(0, 0.3), xticks=np.arange(0, 31, 5), yticks=[0, 0.1, 0.2, 0.3]
            )
            ax.grid(axis="y", color="#DCE3EA", lw=0.6)
            ax.set_axisbelow(True)
            ax.text(0.026, 0.935, label, transform=ax.transAxes, va="top", weight="bold")
            ax.fill_between(x, s["full_bz_dos"], color="#DFE6F0", lw=0, label="VASP full BZ")
            ax.plot(x, s["full_bz_dos"], color="#596D89", lw=0.9, ls=(0, (3, 2)))
            ax.plot(x, s["folded_dos"], color="#C4590D", lw=1.2, label="VASP Γ-folded")
            ax.plot(x, s["md_vdos"], color=teal, lw=1.35, label="Latent MD")
            if name == "wurtzite-SiC":
                peaks = [p["thz"] for p in s["md_candidates"]["acoustic"][:2]]
                ax.plot(
                    peaks,
                    np.interp(peaks, x, s["md_vdos"]),
                    ls="none",
                    marker="o",
                    ms=4.2,
                    mfc="white",
                    mec=teal,
                )
        lines = axes[0, 0].get_lines()
        fig.legend(
            handles=lines[::-1],
            labels=["Latent MD", "VASP Γ-folded", "VASP full BZ"],
            loc="upper center",
            bbox_to_anchor=(0.54, 1),
            ncol=3,
            frameon=False,
        )
        fig.supxlabel("Frequency (THz)", x=0.55, y=0.025, fontsize=10)
        fig.supylabel("Normalized density (THz⁻¹)", x=0.02, fontsize=10)
        fig.savefig(
            output,
            dpi=600,
            metadata={
                "Description": f"{report.name}, SHA-256 {hashlib.sha256(raw).hexdigest()}. "
                "Unit-area curves over 0–40 THz, Gaussian sigma 0.50 THz. "
                "View restricted to 0–30 THz without alignment or renormalization."
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/ambient_nims_spectra.png")
    args = parser.parse_args()
    plot(args.report, args.output)
