"""Run the H3S benchmark and render its latent and full-oracle trajectories.

Use the source paths in README.md, set PYTHONDONTWRITEBYTECODE=1 and run
python scripts/render_md_animation.py with Matplotlib and Pillow installed.
Keep h3s_viewer.html beside this script. The generated viewer works by itself.

The default performs fresh MD. Use --save-run PATH once and --load-run PATH
for subsequent visual edits. The random-weight standalone oracle exercises
the integrator and local approximation without predicting experimental H3S.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase.io import write
from matplotlib import get_data_path
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import Affine2D
from PIL import Image, ImageColor, ImageDraw, ImageFont, PngImagePlugin
from pxd_trans_jepa.oracle import FrozenPxDOracle

from pxd_md_world import (
    LatentMDConfig,
    LatentMDResult,
    LatentVariationalMD,
    build_latent_anchor,
    compute_vdos,
    run_reference_oracle_md,
)
from pxd_md_world.cli import _crystal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
STEPS = 500
MAG = 25
FRAMES = np.arange(0, STEPS + 1, 5)
WIDTH, HEIGHT = 1400, 800
BG, CARD, BORDER = "#091321", "#101e30", "#24384e"
WHITE, INK, MUTED = "#f1f7ff", "#c5d5e8", "#9db2cb"
CYAN, GOLD, MINT, LILAC = "#49dcff", "#ffbd58", "#56e5bb", "#c6acff"


def simulate() -> dict:
    """Use the benchmark's 3.10 Å cell and optical H excitation (±0.001 Å/fs)."""
    atoms, v0, dt = _crystal("H3S")
    config = LatentMDConfig(steps=STEPS, dt_fs=dt, seed=42, mode="xl_bomd", ensemble="nve")
    oracle = FrozenPxDOracle.standalone(seed=42, dtype=torch.float64)
    print("Building the fixed H3S anchor ...", flush=True)
    start = perf_counter()
    anchor = build_latent_anchor(oracle, atoms, hessian_method="fd", fd_step=1e-4)
    setup_ms = (perf_counter() - start) * 1000
    print(f"Anchor {setup_ms / 1000:.2f} s. Starting XL-BOMD ...", flush=True)
    latent = LatentVariationalMD(anchor, config).run(velocities=v0)
    if latent.n_oracle_calls or latent.n_reanchors:
        raise RuntimeError("Unexpected oracle evaluation during latent rollout")
    print(f"Latent {latent.ms_per_step:.3f} ms/step. Starting full oracle ...", flush=True)
    reference = run_reference_oracle_md(oracle, atoms, config, velocities=v0)
    print(f"Full oracle {reference.ms_per_step:.3f} ms/step.", flush=True)
    return dict(
        latent=asdict(latent),
        reference=asdict(reference),
        setup_ms=setup_ms,
        setup_calls=anchor.n_oracle_calls,
    )


class Trajectory:
    """Diagnostics always use the original 501 samples in physical units."""

    def __init__(self, data: dict):
        lat = LatentMDResult(**data["latent"])
        ref = LatentMDResult(**data["reference"])
        atoms, v0, dt = _crystal("H3S")
        for run in (lat, ref):
            if run.dt_fs != dt or run.positions.shape != (STEPS + 1, len(atoms), 3):
                raise ValueError("Incompatible cached trajectory")
            np.testing.assert_array_equal(run.positions[0], atoms.positions)
            np.testing.assert_allclose(run.velocities[0], v0, rtol=0, atol=1e-16)
        if lat.n_oracle_calls or lat.n_reanchors or ref.n_oracle_calls != STEPS + 1:
            raise ValueError("Unexpected oracle call counts")

        self.lat, self.ref = lat, ref
        self.setup_ms, self.setup_calls = data["setup_ms"], data["setup_calls"]
        self.speedup = ref.wall_time_ms / lat.wall_time_ms
        self.a = float(lat.cell[0, 0])
        self.time = np.arange(STEPS + 1) * dt
        self.pos = lat.positions.numpy()
        self.oracle = ref.positions.numpy()
        self.v = lat.velocities.numpy()
        self.rmse = np.sqrt(np.mean((self.pos - self.oracle) ** 2, axis=(1, 2)))
        self.norms = lat.multipole_norms.numpy()
        self.iters = lat.scf_iters.numpy()
        scale = 1e6 / len(atoms)
        self.kinetic = lat.kinetic_energies_eV.numpy() * scale
        u, total = lat.potential_energies_eV.numpy(), lat.total_energies_eV.numpy()
        self.potential = (u - u[0]) * scale
        self.drift = (total - total[0]) * scale
        freq, power = compute_vdos(lat.velocities, dt)
        self.freq = freq.numpy()
        self.power = power.numpy() / float(power[1:].max())
        self.peak = self.freq[1 + self.power[1:].argmax()]

    def export(self) -> None:
        frames = self.lat.to_ase_trajectory()
        # Store timings and call counts with the data used to produce the badge.
        frames[0].info.update(
            anchor_calls=self.setup_calls,
            anchor_ms=self.setup_ms,
            latent_rollout_calls=self.lat.n_oracle_calls,
            latent_rollout_ms=self.lat.wall_time_ms,
            reference_calls=self.ref.n_oracle_calls,
            reference_ms=self.ref.wall_time_ms,
            dt_fs=self.lat.dt_fs,
            vdos_peak_THz=self.peak,
        )
        for i, frame in enumerate(frames):
            frame.new_array("oracle_pos", self.oracle[i])
            frame.info.update(
                mode="xl_bomd",
                ensemble="nve",
                seed=42,
                oracle="standalone",
                oracle_total_energy_eV=float(self.ref.total_energies_eV[i]),
                oracle_scf_iters=int(self.ref.scf_iters[i]),
                position_rmse_A=self.rmse[i],
                energy_drift_ueV_per_atom=self.drift[i],
            )
        write(OUT / "h3s_latent_md.extxyz", frames, format="extxyz")
        viewer = Path(__file__).with_name("h3s_viewer.html").read_text(encoding="utf-8")
        payload = dict(
            positions=self.pos,
            reference=self.oracle,
            velocities=self.v,
            symbols=frames[0].get_chemical_symbols(),
            a=self.a,
            dt=self.lat.dt_fs,
            mag=MAG,
            speedup=self.speedup,
            calls=self.lat.n_oracle_calls,
            rmse=self.rmse,
            drift=self.drift,
            norms=self.norms,
            iters=self.iters,
            peak=self.peak,
            kinetic=self.kinetic,
            potential=self.potential,
        )
        blob = json.dumps(
            payload, default=np.ndarray.tolist, separators=(",", ":"), allow_nan=False
        )
        (OUT / "h3s_latent_md_interactive.html").write_text(
            viewer.replace("__DATA_JSON__", blob), encoding="utf-8"
        )
        print(f"Anchor: {self.setup_calls} calls, {self.setup_ms / 1000:.2f} s")
        for name, run in (("XL-BOMD", self.lat), ("Full oracle", self.ref)):
            print(f"{name}: {run.ms_per_step:.3f} ms/step, {run.n_oracle_calls} calls")
        print(
            f"Rollout: {self.speedup:.2f}x, including setup: "
            f"{self.ref.wall_time_ms / (self.lat.wall_time_ms + self.setup_ms):.2f}x"
        )
        print(
            f"Max |drift| {abs(self.drift).max():.6g} micro-eV/atom, "
            f"RMSE {np.sqrt(np.mean(self.rmse**2)):.6g} A, VDOS peak {self.peak:.4f} THz"
        )


@lru_cache(maxsize=32)
def sphere(radius: int, sulfur: bool) -> Image.Image:
    """Lit orthographic sphere with diffuse, specular and blue rim lighting."""
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1] / radius
    r2 = x * x + y * y
    z = np.sqrt((1 - r2).clip(0))
    light = (-0.47 * x - 0.64 * y + 0.61 * z).clip(0, 1)
    gloss = (-0.28 * x - 0.39 * y + 0.877 * z).clip(0, 1) ** 34
    base = np.array([255, 174, 39] if sulfur else [32, 205, 255])
    rgb = (0.31 + 0.84 * light[..., None]) * base
    rgb += (1 - z[..., None]) ** 2 * [84, 118, 147]
    rgb += (0.75 * x + 0.63 * y).clip(0)[..., None] ** 6 * [44, 36, 25]
    rgb += gloss[..., None] * [205, 188, 167]
    return Image.fromarray(np.dstack((rgb.clip(0, 255), (r2 <= 1) * 255)).astype("uint8"))


def arrow(draw, p, q, color, width):
    direction = (q - p) / np.linalg.norm(q - p)
    side = np.array([-direction[1], direction[0]]) * width * 1.65
    stem = q - direction * width * 3
    draw.line([tuple(p), tuple(stem)], color, width)
    draw.polygon([tuple(q), tuple(stem + side), tuple(stem - side)], color)


class Crystal:
    """Repeat sites on shared boundaries without wrapping vibrating H across the cell."""

    def __init__(self, tr: Trajectory, scale: int):
        self.s = scale
        self.a = tr.a
        a, e = np.deg2rad([28.5, 14.5])
        ca, sa, ce, se = np.cos(a), np.sin(a), np.cos(e), np.sin(e)
        # Screen right, screen down, toward viewer. Distances are in Å.
        self.basis = np.array([[ca, sa, 0], [sa * se, -ca * se, -ce], [sa * ce, -ca * ce, se]])
        ids, points = [], []
        for i, coord in enumerate(tr.pos[0]):
            for shift in product(*[(0, 1) if x == 0 else (0,) for x in coord]):
                ids.append(i)
                points.append(coord + tr.a * np.array(shift))
        xyz = np.array(points)
        self.sulfur = tr.lat.z.numpy()[ids] == 16
        pairs = list(combinations(range(len(ids)), 2))
        self.edges = [
            (i, j)
            for i, j in pairs
            if self.sulfur[i]
            and self.sulfur[j]
            and np.isclose(np.linalg.norm(xyz[i] - xyz[j]), tr.a)
        ]
        self.bonds = [
            (i, j)
            for i, j in pairs
            if self.sulfur[i] != self.sulfur[j]
            and np.isclose(np.linalg.norm(xyz[i] - xyz[j]), tr.a / 2)
        ]
        # Magnify the two displacement fields independently about the same sites.
        project = self.basis.T * (scale * 331 / tr.a)
        self.sites = (xyz - tr.a / 2) @ project + np.array([324, 435, 0]) * scale
        self.lat = self.sites + MAG * (tr.pos - tr.pos[0])[:, ids] @ project
        self.ref = self.sites + MAG * (tr.oracle - tr.pos[0])[:, ids] @ project
        self.vel = tr.v[:, ids] @ project
        self.vmax = np.linalg.norm(self.vel[:, :, :2], axis=2).max()

    def draw(self, image, i):
        s = self.s
        draw = ImageDraw.Draw(image, "RGBA")
        pos = self.lat[i]
        xy = pos[:, :2]
        for j, k in sorted(self.bonds, key=lambda b: pos[b[0], 2] + pos[b[1], 2]):
            depth = (pos[j, 2] + pos[k, 2]) / (500 * s)
            ends = [tuple(xy[j]), tuple(xy[k])]
            draw.line(ends, "#091626", 6 * s)
            draw.line(ends, "#53728c", 4 * s)
            draw.line(ends, (185, 221, 252, int(123 + 105 * depth)), s)

        for j in np.argsort(pos[:, 2]):
            sulfur = bool(self.sulfur[j])
            r = round((24 if sulfur else 15) * s * (1 + 0.10 * pos[j, 2] / (300 * s)))
            center = xy[j]
            v = self.vel[i, j, :2] / self.vmax
            speed = np.linalg.norm(v)
            if not sulfur:
                # Fade the previous 20 fs. No future data or periodic time extension.
                path = self.lat[max(0, i - 40) : i + 1, j, :2]
                for age, (x, y) in enumerate(path[::-1]):
                    if np.hypot(x - center[0], y - center[1]) < 0.8 * r:
                        continue
                    for radius, alpha in ((9, 6), (5, 18), (2, 65)):
                        d = s * radius
                        draw.ellipse(
                            (x - d, y - d, x + d, y + d),
                            (55, 204, 255, int(alpha * (1 - age / 41))),
                        )
                if speed > 0.15:
                    p = center + (r + 6 * s) * v / speed
                    arrow(draw, p, p + (6 + speed * 18) * s * v / speed, "#9cf3ff", round(2.4 * s))
            ball = sphere(r, sulfur)
            image.paste(ball, tuple(np.rint(center - r).astype(int)), ball)
            x, y = self.ref[i, j, :2]
            rr = r + 4 * s
            draw.ellipse(
                (x - rr, y - rr, x + rr, y + rr),
                outline=(209, 195, 255, 200),
                width=round(1.25 * s),
            )

    def legend(self, image):
        s = self.s
        draw = ImageDraw.Draw(image, "RGBA")
        # Very light face shading and dashed fixed edges distinguish the
        # undeformed cubic frame from bending S–H–S connections.
        for face, alpha in (((1, 3, 7, 5), 18), ((0, 1, 5, 4), 9), ((4, 5, 7, 6), 5)):
            draw.polygon([tuple(self.sites[j, :2]) for j in face], (96, 176, 237, alpha))
        for j, k in self.edges:
            u, v = self.sites[[j, k], :2]
            n = round(np.linalg.norm(v - u) / (9 * s))
            for dash in range(n):
                ends = [tuple(u + f * (v - u) / n) for f in (dash, dash + 0.56)]
                draw.line(ends, "#8aa8cb", s)
        for j, (x, r) in enumerate(((57, 10), (197, 8))):
            ball = sphere(r * s, j == 0)
            image.paste(ball, ((x - r) * s, (730 - r) * s), ball)
        draw.ellipse(tuple(s * k for k in (338, 721, 356, 739)), outline=LILAC, width=2 * s)
        arrow(draw, np.array([492, 730]) * s, np.array([520, 730]) * s, CYAN, 2 * s)
        origin = np.array([53, 663]) * s
        for axis in self.basis[:2].T:
            arrow(draw, origin, origin + axis * 42 * s, INK, 2 * s)
        x = 486
        length = 331 / self.a
        for xx in (x, x + length):
            draw.line([(xx * s, 667 * s), (xx * s, 676 * s)], INK, s)
        draw.line([(x * s, 672 * s), ((x + length) * s, 672 * s)], INK, s)


@lru_cache
def font(size: int):
    path = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
    return ImageFont.truetype(str(path), size)


class Dashboard:
    """Compose static Matplotlib traces once, then update the true sample markers."""

    def __init__(self, tr: Trajectory, scale: int):
        self.tr, self.s = tr, scale
        self.crystal = Crystal(tr, scale)
        self.fig = Figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=72 * scale, facecolor=BG)
        self.plots = []
        self.layout()
        self.traces()
        canvas = FigureCanvasAgg(self.fig)
        canvas.draw()
        self.base = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
        self.crystal.legend(self.base)
        self.fig.clear()

    def label(self, x, y, text, size=15, color=INK, bold=False, align="left"):
        self.fig.text(
            x / WIDTH,
            1 - y / HEIGHT,
            text,
            fontsize=size,
            color=color,
            va="center",
            ha=align,
            weight="bold" if bold else "normal",
            family="DejaVu Sans",
        )

    def box(self, x, y, w, h, color=CARD, edge=BORDER, radius=14):
        self.fig.add_artist(
            FancyBboxPatch(
                (x, HEIGHT - y - h),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                transform=Affine2D().scale(1 / 72) + self.fig.dpi_scale_trans,
                facecolor=color,
                edgecolor=edge,
                linewidth=1,
                zorder=-2,
            )
        )

    def layout(self):
        t, label = self.tr, self.label
        label(26, 37, "H₃S", 32, CYAN, True)
        label(114, 38, "Anchored latent variational MD", 28, WHITE, True)
        label(
            28, 74, "XL-BOMD    ·    NVE    ·    H-sublattice mode    ·    500 steps at 0.5 fs", 16
        )
        for x, title, subtitle, color, bg, edge in (
            (
                952,
                f"{t.lat.n_oracle_calls} Oracle Calls",
                "Latent rollout",
                MINT,
                "#0d292d",
                "#20504d",
            ),
            (
                1170,
                f"{t.speedup:.1f}× speedup",
                "Rollout vs full oracle",
                CYAN,
                "#10283b",
                "#204762",
            ),
        ):
            self.box(x, 20, 206, 65, bg, edge, 10)
            label(x + 103, 41, title, 20, color, True, "center")
            label(x + 103, 67, subtitle, 14, INK, False, "center")

        self.box(24, 100, 600, 658)
        label(47, 132, "(a)  Periodic crystal", 20, WHITE, True)
        self.box(351, 117, 251, 32, "#122f44", "#23506a", 7)
        label(476, 133, f"Visual displacement: {MAG}×", 16, CYAN, True, "center")
        label(
            48,
            166,
            r"$Im\bar{3}m$    ·    $a$ = 3.10 Å    ·    8 unique atoms with periodic images",
            15,
        )
        self.box(47, 702, 554, 1, BORDER, BORDER, 0)
        for x, name in zip(
            (76, 213, 365, 530), ("Sulfur (2)", "Hydrogen (6)", "Full oracle", "Velocity")
        ):
            label(x, 730, name, 15)
        for name, direction in zip("xyz", self.crystal.basis[:2].T):
            dx, dy = direction * 42 + direction / np.linalg.norm(direction) * 12
            label(53 + dx, 663 + dy, name, 14, INK, True, "center")
        label(539, 654, "1 Å", 14, INK, False, "center")

        for y in (100, 324, 548):
            self.box(640, y, 736, 210)
            self.box(1006, y + 19, 0.5, 172, BORDER, BORDER, 0)
        for y, left, right in (
            (128, "(b)  Energy drift", "Energy exchange"),
            (352, "(c)  Multipole shift", "Warm-start SCF"),
            (576, "(d)  Position RMSE", "VDOS"),
        ):
            label(661, y, left, 18, WHITE, True)
            label(1027, y, right, 18, WHITE, True)
        label(663, 154, r"$E_{\mathrm{tot}}(t) - E_{\mathrm{tot}}(0)$   ·   μeV/atom", 14)
        label(1354, 128, "μeV/atom", 14, INK, False, "right")
        label(1027, 154, "Kinetic", 14, CYAN)
        label(1185, 154, r"Potential  $\Delta U$", 14, GOLD)
        label(1027, 378, "XL-BOMD", 14, MINT, True)
        label(1132, 378, "– –  Full oracle", 14, MUTED)
        label(1354, 378, "Iterations", 14, INK, False, "right")
        label(663, 602, r"vs full oracle   ·   $10^{-4}$ Å", 14)
        label(1027, 602, "Full trajectory   ·   relative power", 14)
        label(
            26,
            780,
            "Frozen PxD   ·   Standalone random weights   ·   Seed 42   ·   Float64",
            14,
            MUTED,
        )
        label(
            1374,
            780,
            "Physical values at 1×   ·   Rollout timings exclude anchor setup",
            14,
            MUTED,
            False,
            "right",
        )

    def chart(self, col, row, ticks, ylim, series, spectrum=False):
        """Give each observable an independent, labeled scale and a common time base."""
        x, y, w, h = (719, 1075)[col], 179 + 224 * row, (255, 268)[col], 94
        ax = self.fig.add_axes(
            [x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT], facecolor="none"
        )
        right = 40 if spectrum else self.tr.time[-1]
        ax.set(xlim=(0, right), ylim=ylim)
        xticks = np.arange(0, right + 1, 10 if spectrum else 50)
        labels = [f"{tick:g}" for tick in xticks]
        labels[-1] += " THz" if spectrum else " fs"
        ax.set_xticks(xticks, labels)
        ax.set_yticks(ticks, [f"{num:g}" for num in ticks])
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=13)
        ax.spines[:].set_visible(False)
        ax.grid(True, color="#2b4057", linewidth=0.85)
        ax.set_axisbelow(True)
        if spectrum:
            t = self.tr
            ax.fill_between(t.freq, t.power, color=CYAN, alpha=0.14)
            ax.plot(t.freq, t.power, lw=2.2, color=CYAN)
            ax.vlines(t.peak, 0, 1, lw=1.4, color=GOLD, linestyle="--")
            ax.scatter([t.peak], [1], color=GOLD, s=65, edgecolors=CARD, zorder=4)
            return
        points = []
        for values, color in series:
            is_reference = color == MUTED
            ax.plot(
                self.tr.time,
                values,
                color=color,
                linewidth=1.7 if is_reference else 2.2,
                ls="--" if is_reference else "-",
                drawstyle="steps-post" if (row, col) == (1, 1) else "default",
                solid_capstyle="round",
                clip_on=False,
            )
            y_values = y + h * (ylim[1] - values) / (ylim[1] - ylim[0])
            points.append((y_values, color))
        self.plots.append((x + w * self.tr.time / right, y, h, points))

    def traces(self):
        t = self.tr
        self.chart(0, 0, [0, 0.005, 0.01], (-0.00035, 0.0103), [(t.drift, MINT)])
        self.chart(1, 0, [0, 15, 30], (-1, 30), [(t.kinetic, CYAN), (t.potential, GOLD)])
        # Retain the full norm in the live readout. Resolve its small variations
        # by plotting the difference from the initial converged shift norm.
        change = t.norms - t.norms[0]
        exponent = int(np.floor(np.log10(np.max(np.abs(change)))))
        diff = change / 10.0**exponent
        lo, hi = np.floor(diff.min()), np.ceil(diff.max())
        self.label(
            663,
            378,
            r"$\Vert\Delta\mathbf{c}^{*}_{\mathrm{SCF}}\Vert$"
            + rf"    ·    change from $t=0$  ($10^{{{exponent}}}$)",
            14,
        )
        self.chart(0, 1, [lo, (lo + hi) / 2, hi], (lo - 0.1, hi + 0.1), [(diff, LILAC)])
        self.chart(
            1, 1, [0, 2, 5], (-0.25, 5.25), [(t.ref.scf_iters.numpy(), MUTED), (t.iters, MINT)]
        )
        self.chart(0, 2, [0, 1.5, 3], (-0.1, 3.15), [(1e4 * t.rmse, CYAN)])
        self.chart(1, 2, [0, 0.5, 1], (0, 1.1), [], spectrum=True)
        self.label(1354, 576, f"Peak   {t.peak:.2f} THz", 17, GOLD, True, "right")

    def frame(self, frame_number: int) -> Image.Image:
        i, t, s = FRAMES[frame_number], self.tr, self.s
        image = self.base.copy()
        self.crystal.draw(image, i)
        draw = ImageDraw.Draw(image, "RGBA")

        def value(x, y, text, color, size=17, align="rm"):
            draw.text((x * s, y * s), text, fill=color, font=font(size * s), anchor=align)

        value(802, 37, f"t = {t.time[i]:.1f} fs", WHITE, 25, "mm")
        value(802, 72, f"Frame {frame_number + 1:03d} / {len(FRAMES)}", MUTED, 15, "mm")
        value(984, 128, f"{t.drift[i]:+.5f}", MINT)
        value(1158, 154, f"{t.kinetic[i]:.2f}", CYAN, 15)
        value(1354, 154, f"{t.potential[i]:.2f}", GOLD, 15)
        value(984, 352, f"{t.norms[i]:.9f}", LILAC, 16)
        value(1354, 352, f"{t.iters[i]} iter.", MINT)
        value(984, 576, f"{t.rmse[i]:.7f} Å", CYAN)
        for xs, top, h, points in self.plots:
            x = xs[i] * s
            draw.line(
                [(x, top * s), (x, (top + h) * s)], (241, 247, 255, 186), width=round(1.3 * s)
            )
            for ys, color in points:
                y, r = ys[i] * s, 5.5 * s
                draw.ellipse((x - r, y - r, x + r, y + r), color, CARD, width=round(1.5 * s))
        return image


def gif_palette(sample: Image.Image) -> Image.Image:
    """Preserve smooth sphere shading and reserve an index for unchanged pixels."""
    colors = sample.quantize(colors=170).getpalette()[: 170 * 3]
    for sulfur in (True, False):
        pixels = np.asarray(sphere(64, sulfur))
        lit = Image.fromarray(pixels[pixels[:, :, 3] > 0, :3].reshape(-1, 1, 3))
        colors.extend(lit.quantize(colors=40).getpalette()[: 40 * 3])
    for key in (CYAN, GOLD, MINT, LILAC, WHITE):
        colors.extend(ImageColor.getrgb(key))
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors)
    return palette


def render(t: Trajectory) -> None:
    mid = len(FRAMES) // 2
    info = PngImagePlugin.PngInfo()
    info.add_itxt(
        "Description",
        (
            f"H3S at {t.time[FRAMES[mid]]:.1f} fs under a standalone random-weight PxD model (seed 42). "
            "(a) Gold S and cyan H include periodic images. Lavender rings locate the full oracle. "
            f"Displacements are enlarged {MAG}× only for display. Arrows show H velocity direction. "
            "(b) Total drift and potential change are relative to t = 0. Kinetic energy is absolute. "
            "(c) The live norm is absolute and the curve shows its change from the initial value. "
            "(d) Cartesian position RMSE against the full oracle and the peak-normalized velocity "
            "spectrum from all 501 frames. The dashed line marks the strongest nonzero frequency bin."
        ),
    )
    still = Dashboard(t, 3).frame(mid)
    still.save(OUT / "h3s_latent_md_preview.png", dpi=(600, 600), pnginfo=info)
    del still

    # Supersample strokes and use one palette so stationary pixels never shimmer.
    dashboard = Dashboard(t, 2)

    def sample(k):
        return dashboard.frame(k).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

    palette = gif_palette(sample(mid))
    frames = []
    for k in range(len(FRAMES)):
        frames.append(sample(k).quantize(palette=palette, dither=Image.Dither.NONE))
    frames[0].save(
        OUT / "h3s_latent_md.gif",
        save_all=True,
        append_images=frames[1:],
        duration=50,
        loop=0,
        disposal=1,
        optimize=True,
    )
    print(f"Rendered {len(frames)} frames at 20 fps in {OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--save-run", type=Path, help="Keep full precision MD results and timings")
    cache.add_argument("--load-run", type=Path, help="Re-render results from --save-run")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.load_run:
        data = torch.load(args.load_run, weights_only=True, map_location="cpu")
    else:
        data = simulate()
        if args.save_run:
            args.save_run.parent.mkdir(exist_ok=True, parents=True)
            torch.save(data, args.save_run)
    OUT.mkdir(exist_ok=True)
    traj = Trajectory(data)
    traj.export()
    render(traj)


if __name__ == "__main__":
    main()
