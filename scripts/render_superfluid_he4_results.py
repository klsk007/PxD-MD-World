"""Render the He-4 benchmark directly from its JSON and synchronized NPZ snapshots.

Run python scripts/render_superfluid_he4_results.py from the project directory.
Requires NumPy, SciPy, Matplotlib and Pillow. The PNG embeds a caption and
source filenames. Each movie view uses its own clock and only saved states.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates, maximum_filter

mpl.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT = "superfluid_he4_cslwm_benchmark.json"
SNAPS = "superfluid_he4_snapshots.npz"
INK, TEAL, VIOLET, RED, GRAY = "#122637", "#007C80", "#7251B5", "#C34C18", "#788592"
BG, MUTED, WHITE, GOLD, MINT = "#081722", "#ABC2D4", "#F0F7FF", "#FFC16A", "#68ECD8"
ISO = 0.3
# Diverging relative-density scale with increased contrast near the bulk value.
STOPS = np.array([0, 0.55, 0.86, 0.95, 1, 1.05, 1.14, 1.45, 2])
COLORS = [
    "#FFF4C4",
    "#FC9858",
    "#C76658",
    "#643A58",
    "#11243B",
    "#13516C",
    "#15978E",
    "#71EBB4",
    "#E5FFF8",
]


def density_rgb(rho):
    rgb = np.array([ImageColor.getrgb(c) for c in COLORS])
    return np.stack([np.interp(rho, STOPS, c) for c in rgb.T], axis=-1).astype("uint8")


def surface(volume, basis, scale, size):
    """Trace the foremost ρ/ρ₀ = ISO crossing by trilinear interpolation.

    Project a conservative bounding region for each pixel using all voxels
    below the threshold. Sample rays only in that region. Coordinates in the
    renderer use voxel units relative to the center of the periodic cell.
    """
    n = len(volume)
    sites = (np.argwhere(volume < ISO) - n / 2) @ basis.T
    bounds = np.full((2, 2 * n, 2 * n), -np.inf)
    u, v = np.rint(sites[:, :2]).astype(int).T + n
    for b, sign in zip(bounds, (1, -1)):
        np.maximum.at(b, (u, v), sign * sites[:, 2])
    bounds = maximum_filter(bounds, size=(1, 5, 5)) + 1.8
    pix = (np.arange(size) - size / 2) / scale
    idx = np.rint(pix).astype(int) + n
    top, neg_bottom = bounds[:, idx[None, :], idx[:, None]]
    y, x = np.where(np.isfinite(top))
    origin = pix[x, None] * basis[0] + pix[y, None] * basis[1] + n / 2
    front = top[y, x]
    back = -neg_bottom[y, x]
    depth = np.full((size, size), -np.inf)
    prev = np.ones_like(front)
    rays = np.arange(len(front))
    stride = 0.33
    while len(rays):
        points = origin[rays] + front[rays, None] * basis[2]
        rho = map_coordinates(volume, points.T, order=1, cval=1)
        hit = rho < ISO
        i = rays[hit]
        depth[y[i], x[i]] = front[i] + stride * (ISO - rho[hit]) / (prev[i] - rho[hit])
        prev[rays] = rho
        front[rays] -= stride
        rays = rays[(~hit) & (front[rays] > back[rays])]
    found = np.isfinite(depth[y, x])
    x, y = x[found], y[found]
    points = origin[found] + depth[y, x, None] * basis[2]
    normals = (
        np.stack(
            [map_coordinates(g, points.T, order=1, mode="nearest") for g in np.gradient(volume)],
            axis=1,
        )
        @ basis.T
    )
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1e-9)
    # Cool diffuse light, oblique rim and a soft specular highlight.
    diffuse = (normals @ [-0.47, -0.66, 0.58]).clip(0, 1)
    rim = (1 - abs(normals[:, 2])) ** 2
    spec = (normals @ [-0.25, -0.38, 0.89]).clip(0, 1) ** 20
    rgb = (0.42 + diffuse[:, None] * 0.80) * [36, 178, 195]
    rgb += rim[:, None] * [70, 90, 108] + spec[:, None] * 78
    return depth, x, y, rgb


def scene(snap, frame, box, *, size=620, angle=0.43, light=False):
    """Orthographic box, isosurface and Ag markers at true projected coordinates."""
    volume = snap["ag3_rho"][frame].astype(np.float32) / 100
    n = len(volume)
    # Shift both field and particles by a fixed periodic offset so the
    # compensating vortex does not straddle the initial display boundary.
    offset = n // 8
    volume = np.roll(volume, offset, axis=0)
    a, b = np.cos(angle), np.sin(angle)
    c, s = np.cos(0.24), np.sin(0.24)
    basis = np.array([[a, b, 0], [s * b, -s * a, -c], [b * c, -a * c, s]])
    scale = size / (1.52 * n)
    background = Image.new("RGB", (size, size), "white" if light else BG)
    draw = ImageDraw.Draw(background)
    cell = (np.array(list(product([-0.5, 0.5], repeat=3))) @ basis.T) * n
    corners = cell[:, :2] * scale + size / 2
    for i, pt in enumerate(corners):
        for j in range(3):
            if (k := i ^ (1 << j)) > i:
                draw.line(
                    [tuple(pt), tuple(corners[k])],
                    "#C7D6DE" if light else "#335066",
                    width=max(1, size // 440),
                )
    depth, x, y, rgb = surface(volume, basis, scale, size)
    image = np.array(background, dtype=float)
    image[y, x] = rgb
    # Ag glyphs are schematic 1 Å radius balls. Show the interface as translucent
    # where it crosses an atom's line of sight. Do not draw inferred metal bonds.
    frac = (snap["ag3_xyz_A"][frame] / box + [offset / n, 0, 0]) % 1
    atoms = (frac - 0.5) @ basis.T * n
    radius = n / box
    for u, v, w in atoms[atoms[:, 2].argsort()]:
        i, j = np.array([u, v]) * scale + size / 2
        r = radius * scale
        ix = np.arange(int(i - r), int(i + r + 1))
        iy = np.arange(int(j - r), int(j + r + 1))
        x, y = np.meshgrid(ix[(ix >= 0) & (ix < size)], iy[(iy >= 0) & (iy < size)])
        p, q = (x - i) / r, (y - j) / r
        mask = p * p + q * q < 1
        p, q, x, y = (arr[mask] for arr in (p, q, x, y))
        z = np.sqrt(1 - p * p - q * q)
        diffuse = (-0.49 * p - 0.63 * q + 0.60 * z).clip(0, 1)
        spec = (-0.29 * p - 0.35 * q + 0.89 * z).clip(0, 1) ** 22
        atom = (0.47 + 0.81 * diffuse[:, None]) * [255, 167, 55]
        atom += spec[:, None] * 170 + (1 - z[:, None]) ** 2 * 40
        hidden = w + radius * z < depth[y, x]
        atom[hidden] = 0.62 * atom[hidden] + 0.38 * image[y[hidden], x[hidden]]
        image[y, x] = atom
    return Image.fromarray(image.clip(0, 255).astype("uint8"))


def wake(snap, row, frame, width, height):
    """Show one full periodic x interval, centered vertically on the tow."""
    rho = snap["wake_density"][row, frame].astype(float)
    winding = snap["wake_winding"][row, frame]
    box = float(snap["wake_box_A"])
    n = len(rho)
    center = snap["wake_position_A"][row, frame] / box * n
    xx = (np.arange(width) / width - 0.67) * n + center[0]
    yy = (0.5 * height - np.arange(height)) / width * n + center[1]
    field = map_coordinates(rho, np.meshgrid(xx, yy), order=1, mode="grid-wrap")
    image = Image.fromarray(density_rgb(field))
    draw = ImageDraw.Draw(image)
    x, y = width * 0.67, height * 0.5
    r = max(3, width * 0.016)
    thickness = max(1, width // 300)
    for offset, color in ((thickness, BG), (0, WHITE)):
        radius = r + offset
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline=color,
            width=thickness + 2 * offset,
        )
    # Plot only actual nonzero circulation plaquettes.
    for i, j in np.argwhere(winding):
        dx, dy = (np.array([i, j]) + 0.5 - center) / n
        x, y = (dx + 0.67) % 1 * width, (height / 2 - ((dy + 0.5) % 1 - 0.5) * width)
        arm = 0.65 * r
        for offset, color in ((thickness, BG), (0, WHITE)):
            stroke = thickness + 1 + 2 * offset
            draw.line((x - arm - offset, y, x + arm + offset, y), color, stroke)
            if winding[i, j] > 0:
                draw.line((x, y - arm - offset, x, y + arm + offset), color, stroke)
    return image


def _number(x):
    return "n/a" if x is None else f"{x:.1f}"


def figure(report, snap, out):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "text.color": INK,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )
    left_x, r, width = 0.105, 0.604, 0.366
    fig = plt.figure(figsize=(17.78 / 2.54, 8.45))
    landau, ag = report["landau"], report["assembly"]
    d2, d3 = [report["training"][dim]["dispersion"] for dim in ("2d", "3d")]
    colors = {"oracle": INK, "cslwm": TEAL, "baseline": RED}

    def axes(x, y, height, title=None):
        ax = fig.add_axes([x, y, width, height])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE5EA", lw=0.6)
        if title:
            ax.text(-0.22, 1.18, title, transform=ax.transAxes, weight="bold", va="bottom")
        return ax

    def label(x, y, text, **kw):
        fig.text(x, y, text, va="center", ha="center", **kw)

    handles = [
        mpl.lines.Line2D([], [], lw=2, color=c, label=name, ls=style)
        for c, name, style in (
            (GRAY, "Prior", "--"),
            (INK, "Oracle", "-"),
            (TEAL, "2D CS-LWM", "-"),
            (VIOLET, "3D CS-LWM", "-"),
            (RED, "Baseline", "-"),
        )
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.976),
        frameon=False,
        ncol=5,
        columnspacing=1.1,
        handlelength=1.3,
        handletextpad=0.45,
    )
    a = axes(left_x, 0.70, 0.17, "(a)  Excitation spectrum")
    k = np.array(d2["k_inv_a"])
    a.plot(k, d2["prior_k"], "--", color=GRAY, lw=1.2)
    a.plot(k, d2["oracle_k"], color=INK, lw=2.7)
    a.plot(k, d2["learned_k"], color=TEAL, lw=1.7)
    a.plot(
        d3["k_inv_a"],
        d3["learned_k"],
        color=VIOLET,
        lw=1.3,
        marker="o",
        ms=3.7,
        mfc="white",
        markevery=35,
        ls=(0, (3, 3)),
    )
    a.plot(k, k * (np.array(d2["oracle_k"])[1:] / k[1:]).min(), ":", lw=1, color=INK)
    a.set(xlabel="Wave number (Å⁻¹)", xlim=(0, k[-1]), ylim=(0, None))
    a.set_ylabel(r"$\hbar\omega/k_{\mathrm{B}}$ (K)")
    label(left_x + width / 2, 0.603, r"Landau speed  $v_{\mathrm{L}}$  (m/s)", weight="bold")
    for j, (c, name, v) in enumerate(
        [
            (INK, "Oracle", d2["oracle_landau_m_s"]),
            (TEAL, "2D", d2["learned_landau_m_s"]),
            (VIOLET, "3D", d3["learned_landau_m_s"]),
        ]
    ):
        label(left_x + width / 2 + (j - 1) * 0.138, 0.569, f"{name}  {_number(v)}", color=c)

    b = axes(r, 0.70, 0.17, f"(b)  Mean drag over {landau['tow_ps']:g} ps")
    v = np.asarray(landau["speed_m_s"])
    limits = []
    b.axvline(d2["oracle_landau_m_s"], ls=":", lw=1.2, color=INK)
    b.axhline(0, color=GRAY, lw=0.6)
    for (name, c), marker in zip(colors.items(), ("o", "s", "^")):
        force = np.array(landau["drag_eV_A"][name], dtype=float) * 1e6
        lim = abs(force[np.isfinite(force)]).max(initial=0)
        limits.append(lim)
        b.plot(v, force, color=c, marker=marker, lw=1.3, ms=4.5, mfc="white")
    if limits[-1] > 8 * max(limits[:2]) > 0:
        b.set_yscale("symlog", linthresh=max(limits[:2]))
    b.set(xlabel="Tow speed (m/s)", ylabel="Drag (μeV/Å)", xticks=[20, 45, 70, 95, 120])
    panel = fig.add_axes([r, 0.548, width, 0.074])
    panel.imshow(wake(snap, 1, -1, 1080, 264), aspect="auto")
    panel.axis("off")
    panel.text(
        0.025,
        0.82,
        "120 m/s",
        transform=panel.transAxes,
        va="center",
        color="white",
        bbox=dict(fc=BG, ec="none", alpha=0.85, pad=1.4),
    )

    cons = landau["conservation"]
    c = axes(left_x, 0.312, 0.145, f"(c)  {cons['steps']:,} free steps")
    for name, color in colors.items():
        drift = abs(np.asarray(cons[name]["norm_drift"], float))
        c.plot(
            cons["time_ps"],
            np.where(drift > 0, drift, np.nan),
            color=color,
            lw=1,
            marker=".",
            ms=1.8,
        )
    drift = abs(np.asarray(cons["cslwm"]["energy_drift"], float))
    c.plot(cons["time_ps"], np.where(drift > 0, drift, np.nan), color=TEAL, lw=1.2, ls="--")
    c.set(yscale="log", ylabel="Relative drift", xlim=(0, cons["time_ps"][-1]))
    c.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=5))
    c.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    label(left_x + width / 2, 0.264, "N solid,  H dashed    ·    Time (ps)")
    fr = landau["friction"]
    f = axes(left_x, 0.113, 0.107)
    for (temp, sep), color in zip(fr["separation_A"].items(), (INK, "#2874BE", "#B75B1E")):
        f.plot(fr["time_ps"], sep, color=color, lw=1.1, label=f"{float(temp):g} K")
    f.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.65,
        handletextpad=0.35,
        borderaxespad=0.2,
    )
    f.set(xlim=(0, fr["time_ps"][-1]), ylim=(0, None), ylabel="Dipole (Å)", xlabel="Bath time (ps)")

    d = axes(r, 0.312, 0.145, "(d)  Ag distance to core")
    d.axhline(ag["capture_cutoff_A"], ls=":", color=GRAY, lw=1)
    partial = np.asarray(ag["tracked_fraction"]) < 1
    d.fill_between(
        ag["time_ps"],
        0,
        1,
        where=partial,
        transform=d.get_xaxis_transform(),
        color="#EFF1F4",
        zorder=-1,
    )
    radii = np.asarray(ag["radii_A"], float)
    d.plot(ag["time_ps"], radii, lw=0.9, color=VIOLET, alpha=0.48)
    d.plot(ag["time_ps"], radii.mean(1), lw=1.8, color=VIOLET)
    d.plot(
        ag["oracle_time_ps"],
        np.asarray(ag["oracle_radii_A"], float).mean(1),
        lw=1.6,
        color=INK,
        marker=".",
        ms=3,
        markevery=4,
    )
    d.set(xlim=(0, ag["time_ps"][-1]), ylim=(0, None), ylabel="Radius (Å)", xlabel="Time (ps)")
    peak = max(
        range(len(radii)),
        key=lambda i: (ag["captured_count"][i], ag["largest_captured_cluster"][i]),
    )
    middle = peak if 0 < peak < len(radii) - 1 else len(radii) // 2
    for i, idx in enumerate((0, middle, -1)):
        left = r - 0.042 + i * 0.15
        view = fig.add_axes([left, 0.109, 0.15, 0.125])
        view.imshow(scene(snap, idx, ag["box_A"], size=700, light=True))
        view.axis("off")
        label(left + 0.075, 0.095, f"{ag['time_ps'][idx]:g} ps")
    if partial.any():
        label(r + width / 2, 0.06, "Shading marks partial core tracking", color=GRAY)
    label(
        r + width / 2,
        0.229,
        f"Peak capture  {ag['captured_count'][peak]}/6    ·    Largest group  {max(ag['largest_captured_cluster'])}",
    )
    run = "CPU smoke test" if report["fast_cpu"] else "GPU propagation speedup"
    label(
        0.5,
        0.021,
        f"{run}      2D  {landau['speedup']:.1f}×     |     3D  {ag['speedup']:.1f}×",
        weight="bold",
    )
    caption = (
        "Superfluid He-4 benchmark. (a) Excitation energies above the uniform bulk. "
        "The dashed gray prior starts with contact repulsion. The dotted line has "
        "the Oracle Landau slope. (b) Signed mean drag in the 2D tow. The dotted line "
        "marks the homogeneous Oracle threshold. The inset shows the final 120 m/s "
        "decoded 2D relative density in the tow frame, with a white ring around Ag. "
        "Warm colors indicate depletion and green indicates excess density. "
        "Plus and minus mark signed phase windings. "
        "(c) Absolute relative number drift and dashed 2D CS-LWM Hamiltonian drift. "
        "Log scale omits exact zeros. Below, one SPGPE trajectory per temperature. "
        "(d) Transverse distances to the tracked positive vortex, with bold means "
        "and a dotted capture threshold. Shading indicates missing winding on at least "
        "one slice. A group is a connected component of captured atoms in contact. "
        "Cyan is the decoded 0.30 bulk-density surface, "
        "including impurity cavities and the periodic partner. Amber markers denote Ag. "
        "Both surface and particles share a fixed periodic x offset of floor(N/8) voxels. "
        "Contacts use a 3.5 Å minimum-image cutoff. Speedups compare propagation alone."
    )
    fig.savefig(
        out / "superfluid_he4_cslwm_summary.png",
        dpi=600,
        metadata={"Description": caption, "Source": REPORT + " and " + SNAPS},
    )
    plt.close(fig)


@lru_cache
def font(size, bold):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(mpl.get_data_path()) / "fonts" / "ttf" / face), size)


def movie_frame(report, snap, i):
    """Dual clocks align relative progress while retaining exact snapshot times."""
    ag = report["assembly"]
    wake_times, times = snap["wake_time_ps"], snap["ag3_time_ps"]
    j = round(i * (len(wake_times) - 1) / (len(times) - 1))
    frame = Image.new("RGB", (1440, 862), BG)
    draw = ImageDraw.Draw(frame)

    def text(x, y, msg, size=20, fill=WHITE, bold=False, anchor="lm"):
        draw.text((x, y), msg, font=font(size, bold), fill=fill, anchor=anchor)

    def clock(x, t):
        text(x, 125, f"{t:6.2f} ps", 24, MINT, True, "rm")

    text(44, 46, "Superfluid ⁴He", 36, WHITE, True)
    text(368, 48, "Vortex dynamics with silver impurities", 26, MUTED)
    badge = "CPU SMOKE TEST" if report["fast_cpu"] else "CS-LWM   /   DECODED FIELDS"
    text(1396, 46, badge, 19, MINT, True, "rm")
    draw.line((44, 85, 1396, 85), "#36546B", 2)
    draw.line((733, 110, 733, 822), "#36546B", 2)
    text(44, 125, "2D   /   Towed impurity", 25, WHITE, True)
    clock(692, wake_times[j])
    text(775, 125, "3D   /   Six mobile Ag atoms", 25, WHITE, True)
    clock(1396, times[i])

    speed = report["training"]["2d"]["dispersion"]["oracle_landau_m_s"]
    for row, v in enumerate(snap["wake_speed_m_s"]):
        y = 186 + row * 273
        text(44, y, f"{v:g} m/s", 22, GOLD, True)
        text(181, y, "below" if v < speed else "above", 20, MUTED)
        text(253, y, "Landau speed", 20, MUTED)
        counts = int(abs(snap["wake_winding"][row, j]).sum() // 2)
        text(
            692, y, f"{counts} vortex {'pairs' if counts != 1 else 'pair'}", 20, WHITE, False, "rm"
        )
        frame.paste(wake(snap, row, j, 648, 211), (44, y + 26))
    text(44, 747, "ρ / ρ₀", 20, MUTED)
    bar = np.tile(np.linspace(0, 2, 546), (15, 1))
    frame.paste(Image.fromarray(density_rgb(bar)), (146, 739))
    for value in (0, 0.5, 1, 1.5, 2):
        text(int(146 + 273 * value), 775, f"{value:g}", 17, MUTED, False, "mm")
    text(
        44, 815, f"Tow frame   ·   {float(snap['wake_box_A']):g} Å wide   ·   white ring at Ag", 19
    )
    view = scene(snap, i, ag["box_A"], size=640)
    frame.paste(view, (764, 142))
    text(775, 184, "ρ / ρ₀ = 0.30", 19, MINT, True)
    text(1396, 184, f"{ag['box_A']:g} Å box", 19, MUTED, False, "rm")
    valid = sum(r is not None for r in ag["radii_A"][i])
    text(
        775, 775, f"{ag['captured_count'][i]} within 1.5 Å   ·   {valid}/6 measured", 20, GOLD, True
    )
    text(1396, 775, f"{ag['contacts'][i]} Ag–Ag contacts", 21, WHITE, True, "rm")
    coverage = ag["tracked_fraction"][i]
    text(775, 815, f"Core tracked on {coverage:.0%} of slices   ·   contact distance < 3.5 Å", 19)
    return frame


def movie(report, snap, out):
    n = len(snap["ag3_time_ps"])
    # Uniform palette avoids color flicker in the weak density perturbations.
    previews = [movie_frame(report, snap, i) for i in [0, n // 2, n - 1]]
    strip = np.concatenate([np.asarray(img) for img in previews])
    palette = Image.fromarray(strip).quantize(colors=245, method=Image.Quantize.MEDIANCUT)
    colors = palette.getpalette()[:735]
    for color in [BG, MUTED, WHITE, GOLD, MINT, "#36546B", "#335066", "#11243B"]:
        colors.extend(ImageColor.getrgb(color))
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors)

    def frames():
        for i in range(n):
            image = movie_frame(report, snap, i)
            yield image.quantize(palette=palette, dither=Image.Dither.NONE)

    images = frames()
    next(images).save(
        out / "superfluid_he4_vortex_pinning.gif",
        save_all=True,
        append_images=images,
        duration=[100] * (n - 1) + [1100],
        loop=0,
        disposal=1,
        optimize=True,
    )


def main():
    import hashlib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--figure-only", action="store_true")
    args = parser.parse_args()
    report = json.loads((args.input_dir / REPORT).read_text(encoding="utf-8"))
    path = args.input_dir / SNAPS
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["snapshots_sha256"]:
        raise ValueError("Snapshot checksum differs from the benchmark record")
    with np.load(path, allow_pickle=False) as arrays:
        snap = {key: arrays[key] for key in arrays if key.startswith(("wake_", "ag3_"))}
    np.testing.assert_allclose(report["assembly"]["time_ps"], snap["ag3_time_ps"])
    np.testing.assert_allclose(report["assembly"]["final_xyz_A"], snap["ag3_xyz_A"][-1])
    args.output_dir.mkdir(exist_ok=True, parents=True)
    figure(report, snap, args.output_dir)
    if not args.figure_only:
        movie(report, snap, args.output_dir)


if __name__ == "__main__":
    main()
