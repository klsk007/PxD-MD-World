"""Render the synced Hyd81 run using ASE, NumPy, Pillow and Matplotlib's fonts.

The GIF samples the residual NVE run every 2 fs. Its observables use all
1,001 frames. The viewer includes all three NVE runs and the BAOAB NVT run.
No MD, model imports, interpolation or simulated data enter this renderer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np
from ase.io import iread
from matplotlib import get_data_path
from PIL import Image, ImageColor, ImageDraw, ImageFont, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
STEM = "h3s_hyd81_300k"
DT, MAG, STRIDE = 0.5, 2, 4
W, H = 1400, 800
BG, RULE = "#091421", "#294055"
WHITE, INK, MUTED = "#F1F7FC", "#CADEF0", "#94AFC5"
ICE, GOLD, LILAC, MINT = "#54DFFF", "#FFC267", "#C7ADFF", "#65ECC6"
RESIDUAL = "equivariant_residual"
METHODS = ("oracle", "harmonic_taylor", RESIDUAL)


def trajectory(path: Path, a: float, steps: int) -> dict:
    """Read unwrapped positions and scalar observables exported by LatentMDResult."""
    xyz, temperature, energy, norm = [], [], [], []
    for step, frame in enumerate(iread(path, index=":", format="extxyz")):
        symbols = frame.get_chemical_symbols()
        if step == 0:
            order = symbols
        if (
            sorted(symbols) != ["H"] * 6 + ["S"] * 2
            or symbols != order
            or not all(frame.pbc)
            or not np.allclose(frame.cell.array, a * np.eye(3), atol=1e-6, rtol=0)
            or frame.info["time_fs"] != step * DT
        ):
            raise ValueError(f"Inconsistent cell, atom order or time in {path} frame {step}")
        xyz.append(frame.positions)
        temperature.append(frame.info["temperature_K"])
        energy.append(frame.info["total_energy_eV"])
        norm.append(frame.info["multipole_norm"])
    if len(xyz) != steps + 1:
        raise ValueError(f"{path} requires {steps + 1} frames including the initial state")
    return dict(
        symbols=order,
        positions=np.array(xyz),
        temperature=np.array(temperature),
        drift=(np.array(energy) - energy[0]) * 1000 / len(order),
        norm=np.array(norm),
    )


def lattice(symbols: list[str], origin: np.ndarray, a: float) -> dict:
    """Assign periodic images once using ideal sites, retaining the relaxation offsets."""
    ids, points, ideal = [], [], []
    for i, pos in enumerate(origin / a):
        grid = np.rint(2 * pos) / 2
        for corner in product(*[(0, 1) if x % 1 == 0 else (0.5,) for x in grid]):
            ids.append(i)
            ideal.append(corner)
            points.append(pos - grid + corner - 0.5)
    if len(set(ideal)) != 27:
        raise ValueError("Expected an 8-atom conventional Im-3m cell")
    sulfur = [symbols[i] == "S" for i in ids]
    edges, bonds = [], []
    for i, j in combinations(range(len(ids)), 2):
        distance = np.linalg.norm(np.subtract(ideal[i], ideal[j]))
        if sulfur[i] and sulfur[j] and distance == 1:
            edges.append([i, j])
        if sulfur[i] != sulfur[j] and distance == 0.5:
            bonds.append([i, j])
    if len(edges) != 12 or len(bonds) != 30:
        raise ValueError("Unexpected S–H connectivity in the reference structure")
    return dict(ids=ids, sites=np.array(points), sulfur=sulfur, edges=edges, bonds=bonds)


def load(report: Path, directory: Path) -> dict:
    run = json.loads(report.read_text(encoding="utf-8"))
    a, metrics = run["lattice_A"], run["nve"]
    runs = {}
    for key, suffix in [
        ("nve", "residual_nve"),
        ("nvt", "md"),
        ("oracle", "oracle_nve"),
        ("harmonic", "harmonic_nve"),
    ]:
        path = directory / f"{STEM}_{suffix}.extxyz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != run["output_sha256"][path.name]:
            raise ValueError(f"Trajectory checksum mismatch in {path}")
        result = trajectory(path, a, 4000 if key == "nvt" else 1000)
        if runs and result["symbols"] != runs["nve"]["symbols"]:
            raise ValueError("Mismatched atom order")
        result["cell"] = lattice(result["symbols"], result["positions"][0], a)
        runs[key] = result
    if not np.isclose(
        metrics["oracle"]["ms_per_step"] / metrics[RESIDUAL]["ms_per_step"],
        metrics[RESIDUAL]["speedup"],
    ):
        raise ValueError("Inconsistent GPU timing data")
    freq = np.asarray(metrics["oracle"]["frequency_THz"])
    curves = []
    for method in METHODS:
        data = metrics[method]
        power = np.asarray(data["vdos_power"])
        if (
            power.shape != freq.shape
            or not np.allclose(data["frequency_THz"], freq)
            or not np.isclose(freq[1 + np.argmax(power[1:])], data["peak_THz"])
            or not (power[1:].max() > 0)
        ):
            raise ValueError(f"Invalid {method} spectrum")
        curves.append(power / power[1:].max())
    # Magnify the spectral region with appreciable power. Show the complete
    # Nyquist interval on a separate axis and compute no metrics on the zoom.
    end = freq[(np.max(curves, axis=0) >= 0.01)][-1]
    right = min(freq[-1], max(60, np.ceil((end + 5) / 20) * 20))
    return dict(
        a=a,
        gpu=run["gpu"],
        pressure=run["pressure_GPa"],
        speedup=metrics[RESIDUAL]["speedup"],
        dt=DT,
        anchor_events=run.get("nvt_protocol", {}).get("events", []),
        radius=run["nvt_config"]["reanchor_radius"],
        **runs,
        frequency=freq,
        power=curves,
        limit=right,
        correlation=metrics[RESIDUAL]["vdos_pearson"],
        peaks=[metrics[method]["peak_THz"] for method in METHODS],
    )


@lru_cache
def font(size: int, bold: bool):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / face), size)


@lru_cache(maxsize=96)
def sphere(r: int, sulfur: bool, layer: int) -> Image.Image:
    """Orthographic diffuse and glossy lighting, with atmospheric depth cueing."""
    y, x = np.mgrid[-r : r + 1, -r : r + 1] / r
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    diffuse = np.clip(-0.45 * x - 0.67 * y + 0.59 * z, 0, 1)
    gloss = np.clip(-0.27 * x - 0.40 * y + 0.876 * z, 0, 1)
    pigment = np.array([255, 161, 35] if sulfur else [29, 202, 252])
    rgb = (0.24 + 0.95 * diffuse[..., None]) * pigment
    rgb += ((1 - z) ** 2)[..., None] * [76, 112, 132]
    rgb += gloss[..., None] ** 22 * [135, 134, 121] + gloss[..., None] ** 95 * 105
    rgb += np.clip(0.66 * x + 0.67 * y, 0, 1)[..., None] ** 5 * [75, 71, 65]
    fog = 0.18 * (1 - layer / 4)
    rgb = rgb * (1 - fog) + fog * np.array([12, 32, 56])
    return Image.fromarray(np.dstack([rgb.clip(0, 255), (z > 0) * 255]).astype(np.uint8))


class Figure:
    """Prepare a fixed camera and chart axes, then advance the MD sample cursor."""

    def __init__(self, data: dict, scale: int):
        self.data, self.s = data, scale
        self.run = data["nve"]
        self.cell = self.run["cell"]
        self.image = Image.new("RGB", (W * scale, H * scale), BG)
        self.draw = ImageDraw.Draw(self.image, "RGBA")
        self.series = []
        self.layout()
        self.camera()
        self.traces()
        self.spectrum()
        self.base = self.image

    def label(self, x, y, text, size=16, color=INK, bold=False, anchor="lm"):
        self.draw.text(
            (x * self.s, y * self.s), text, color, font(size * self.s, bold), anchor=anchor
        )

    def line(self, p, q, color=RULE, width=1):
        self.draw.line(
            [tuple(np.multiply(v, self.s)) for v in (p, q)], color, max(1, round(width * self.s))
        )

    def dot(self, p, r, color):
        x, y = p
        self.draw.ellipse(tuple(np.multiply((x - r, y - r, x + r, y + r), self.s)), fill=color)

    def atom(self, center, r, sulfur, layer=4):
        radius = round(r * self.s)
        ball = sphere(radius, sulfur, layer)
        self.image.paste(
            ball, tuple(np.rint(np.multiply(center, self.s) - radius).astype(int)), ball
        )

    def layout(self):
        d = self.data
        self.label(36, 43, "H₃S", 40, ICE, True)
        self.label(144, 44, "Thermal lattice dynamics", 32, WHITE, True)
        self.label(
            39,
            81,
            f"300 K start   ·   {d['pressure']:.1f} GPa   ·   "
            f"a = {d['a']:.3f} Å   ·   NVE   ·   Δt = {DT:g} fs",
            17,
        )
        self.label(731, 42, "Equivariant residual", 23, WHITE, True)
        self.label(732, 80, "XL-BOMD    /    PxD-SCF-Hyd81-SADL", 16)
        self.draw.rounded_rectangle(
            tuple(np.multiply((1084, 20, 1364, 98), self.s)),
            11 * self.s,
            "#0D322F",
            "#216058",
            self.s,
        )
        self.label(1224, 44, f"{d['speedup']:.2f}× GPU speedup", 21, MINT, True, "mm")
        self.label(1224, 77, "NVE rollout vs full oracle", 15, WHITE, False, "mm")
        self.line((38, 118), (1362, 118))
        self.line((697, 140), (697, 727))
        self.line((38, 749), (1362, 749))
        self.label(
            38, 775, f"{d['gpu']}    ·    Rollout timings exclude setup and training", 14, MUTED
        )
        self.label(
            1362,
            775,
            "8 atoms plus periodic images    ·    Physical observables at 1×",
            14,
            MUTED,
            False,
            "rm",
        )
        for x, sulfur, name in ((52, False, "H"), (127, True, "S")):
            self.atom((x, 155), 9 if not sulfur else 12, sulfur)
            self.label(x + 20, 155, name, 17, WHITE, True)
        for j in range(25):
            self.line((193 + j, 155), (194 + j, 155), (106, 236, 255, j * 10), 3)
        self.label(230, 155, "H path over 10 fs", 15, INK)
        self.label(666, 155, f"{MAG}× displacements", 16, ICE, True, "rm")
        self.line((42, 726), (666, 726), RULE, 3)

    def camera(self):
        yaw, pitch = np.deg2rad([28.5, 12.5])
        c, s, u, v = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        basis = np.array([[c, s, 0], [s * v, -c * v, -u], [s * u, -c * u, v]])
        pos = self.run["positions"]
        cell = self.cell
        delta = (pos - pos[0])[:, cell["ids"]] / self.data["a"]
        screen = (cell["sites"] + MAG * delta) @ basis.T
        # Ensure no H crosses a panel boundary, even at the largest excursion.
        extent = np.abs(screen[..., :2]).max(axis=(0, 1))
        span = min(369, 290 / extent[0], 235 / extent[1])
        center = np.array([351, 424, 0])
        self.xyz = screen * span + center
        sites = cell["sites"] @ basis.T * span + center
        for j, k in cell["edges"]:
            a, b = sites[[j, k], :2]
            count = round(np.linalg.norm(b - a) / 10)
            for h in range(count):
                self.line(a + (b - a) * h / count, a + (b - a) * (h + 0.47) / count, "#54728E", 1)
        p = np.array([66, 622])
        for axis, vector in zip("xyz", basis[:2].T):
            end = p + 35 * vector
            self.line(p, end, MUTED, 1.5)
            q = end + 12 * vector / np.linalg.norm(vector)
            self.label(*q, axis, 14, INK, True, "mm")
        # The bar spans 0.5 Å on the undeformed lattice.
        x0, x1 = 660 - 0.5 * span / self.data["a"], 660
        self.line((x0, 655), (x1, 655), INK, 1.5)
        for x in [x0, x1]:
            self.line((x, 651), (x, 659), INK, 1.5)
        self.label((x0 + x1) / 2, 636, "0.5 Å", 14, INK, False, "mm")

    def crystal(self, i):
        xyz = self.xyz[i]
        # Fixed S-H neighbors, updated Cartesian endpoints. Back bonds are
        # dimmer and each segment is depth sorted together with the atoms.
        levels = np.clip(np.rint(2 + xyz[:, 2] / 135), 0, 4).astype(int)
        radii = np.where(self.cell["sulfur"], 26, 16) * (0.9 + 0.05 * levels)
        layers = [(p[2], j, None) for j, p in enumerate(xyz)]
        for j, k in self.cell["bonds"]:
            a, b = xyz[[j, k]]
            n = np.linalg.norm(b[:2] - a[:2])
            if n < 28:
                continue
            start, stop = (radii[j] - 0.6) / n, 1 - (radii[k] - 0.6) / n
            if stop <= start:
                continue
            pts = a + np.linspace(start, stop, 6)[:, None] * (b - a)
            layers.extend(((p[2] + q[2]) / 2, p, q) for p, q in zip(pts, pts[1:]))
        for z, p, q in sorted(layers, key=lambda layer: layer[0]):
            if q is not None:
                tone = np.clip(0.65 + z / 700, 0.25, 0.98)
                for width, rgb in [(7, (43, 79, 107)), (4, (107, 163, 192)), (1, (174, 222, 235))]:
                    self.line(p[:2], q[:2], tuple(int(k * tone) for k in rgb), width)
                continue
            j = p
            sulfur = self.cell["sulfur"][j]
            if not sulfur:
                # Fading history follows actual positions from the previous 10 fs.
                pts = self.xyz[max(0, i - 20) : i + 1, j, :2]
                for age, (a, b) in enumerate(zip(pts[-2::-1], pts[:0:-1])):
                    if np.linalg.norm(a - xyz[j, :2]) > 12:
                        self.line(a, b, (40, 207, 255, round(60 * (1 - age / 20))), 8)
                        self.line(a, b, (106, 236, 255, round(210 * (1 - age / 20))), 2)
            self.atom(xyz[j, :2], radii[j], sulfur, levels[j])

    def traces(self):
        for top, key, name, units, color in (
            (151, "temperature", "Temperature", "K", ICE),
            (264, "drift", "Total energy drift", "meV/atom", GOLD),
            (377, "norm", "Multipole shift", "‖Δc*‖  ·  SCF", LILAC),
        ):
            self.label(732, top + 6, name, 18, WHITE, True)
            self.label(732, top + 72, units, 15, MUTED)
            values = self.run[key]
            low, high = values.min(), values.max()
            w = max(high - low, 1e-12)
            x = np.linspace(984, 1340, len(values))
            y = top + 74 - 70 * (values - low) / w
            for y0 in [top + 4, top + 39, top + 74]:
                self.line((984, y0), (1340, y0), RULE, 0.65)
            for x0 in np.linspace(984, 1340, 6):
                self.line((x0, top + 4), (x0, top + 74), RULE, 0.65)
            digits = int(np.clip(1 - np.floor(np.log10(w)), 0, 7))
            for val, row in [(high, top + 4), (low, top + 74)]:
                self.label(975, row, f"{val:.{digits}f}", 12, MUTED, False, "rm")
            points = [(u * self.s, v * self.s) for u, v in zip(x, y)]
            self.draw.line(points, (*ImageColor.getrgb(color), 122), round(1.5 * self.s), "curve")
            self.series.append((top, key, color, points))
        for x, tick in zip(np.linspace(984, 1340, 6), range(0, 501, 100)):
            self.label(x, 471, str(tick) + (" fs" if tick == 500 else ""), 13, MUTED, False, "mm")
        self.line((732, 492), (1362, 492))

    def spectrum(self):
        d = self.data
        self.label(732, 521, "Thermal VDOS", 21, WHITE, True)
        self.label(
            1361, 521, f"Residual vs oracle    r = {d['correlation']:.4f}", 16, INK, False, "rm"
        )
        colors = [WHITE, GOLD, ICE]
        for x, name, color in zip(
            [732, 917, 1111], ["Full oracle", "Harmonic", "Residual"], colors
        ):
            self.line((x, 556), (x + 20, 556), color, 3)
            self.label(x + 28, 556, name, 15, color, True)
        self.label(1362, 556, "Peak scaled", 14, MUTED, False, "rm")
        x0, x1, y0, y1 = 763, 1156, 587, 698
        self.label(751, y0, "1", 13, MUTED, False, "rm")
        self.label(751, y1, "0", 13, MUTED, False, "rm")
        for y in [y0, (y0 + y1) / 2, y1]:
            self.line((x0, y), (x1, y))
        for x, f in zip(np.linspace(x0, x1, 5), np.linspace(0, d["limit"], 5)):
            self.line((x, y0), (x, y1))
            self.label(x, 720, f"{f:g}" + (" THz" if x == x1 else ""), 13, MUTED, False, "mm")
        self.label(1282, 596, "Full NVE spectrum", 14, INK, True, "mm")
        self.line((1208, 698), (1355, 698))
        self.label(1208, 720, "0", 13, MUTED, False, "mm")
        self.label(1355, 720, f"{d['frequency'][-1]:g} THz", 13, MUTED, False, "rm")
        for power, color in zip(d["power"], colors):
            for left, right, height, limit, width in [
                (x0, x1, y1 - y0, d["limit"], 2),
                (1208, 1355, 82, d["frequency"][-1], 1),
            ]:
                valid = d["frequency"] <= limit
                xs = left + (right - left) * d["frequency"][valid] / limit
                ys = y1 - height * power[valid]
                pts = list(zip(xs * self.s, ys * self.s))
                self.draw.line(pts, color, width * self.s, "curve")

    def frame(self, step: int):
        self.image = self.base.copy()
        self.draw = ImageDraw.Draw(self.image, "RGBA")
        self.crystal(step)
        self.label(42, 695, f"{DT * step:.1f} fs", 24, WHITE, True)
        self.label(666, 697, f"Step {step:,} / 1,000", 16, INK, False, "rm")
        x = 42 + 624 * step / 1000
        self.line((42, 726), (x, 726), ICE, 3)
        self.dot((x, 726), 5, ICE)
        for top, key, color, points in self.series:
            value = self.run[key][step]
            numeric = {
                "temperature": f"{value:.1f}",
                "drift": f"{value:+.4f}",
                "norm": f"{value:.7g}",
            }[key]
            self.label(731, top + 40, numeric, 23, color, True)
            if step:
                self.draw.line(points[: step + 1], color, round(1.5 * self.s), "curve")
            p = np.array(points[step]) / self.s
            self.line((p[0], top + 1), (p[0], top + 77), INK)
            self.dot(p, 6, BG)
            self.dot(p, 4.4, color)
        return self.image


def render(data: dict, directory: Path) -> None:
    meta = PngImagePlugin.PngInfo()
    meta.add_itxt(
        "Description",
        "Hyd81 H₃S residual NVE at 250 fs. H trails span up to 10 fs. "
        "Periodic sites include duplicate images. The lattice scale bar is physical. "
        "Displacements are magnified twice. Temperature, drift relative to frame zero, "
        "and SCF shift norms use all NVE samples. The three peak-normalized spectra "
        "use the full 500 fs record. Pearson correlation uses positive frequencies.",
    )
    Figure(data, 3).frame(500).save(directory / f"{STEM}_preview.png", dpi=(600, 600), pnginfo=meta)
    fig = Figure(data, 2)

    def sample(step):
        return fig.frame(step).resize((W, H), Image.Resampling.LANCZOS)

    # Reserve an index for transparency. One palette avoids temporal flicker.
    colors = sample(500).quantize(colors=168).getpalette()[:504]
    for sulfur in (True, False):
        sprite = np.asarray(sphere(64, sulfur, 4))
        pixels = Image.fromarray(sprite[sprite[:, :, 3] > 0, :3].reshape(-1, 1, 3))
        colors.extend(pixels.quantize(colors=40).getpalette()[:120])
    for color in (BG, ICE, GOLD, LILAC, WHITE, MINT, INK):
        colors.extend(ImageColor.getrgb(color))
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors)
    frames = (
        sample(i).quantize(palette=palette, dither=Image.Dither.NONE)
        for i in range(0, 1001, STRIDE)
    )
    next(frames).save(
        directory / f"{STEM}_md.gif",
        save_all=True,
        append_images=frames,
        duration=50,
        loop=0,
        disposal=1,
        optimize=True,
    )


# All data and drawing code are embedded. No external fonts, scripts, or URLs.
VIEWER = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hyd81 · H₃S dynamics at 300 K</title>
<style>
:root {
  color-scheme:dark; --bg:#091421; --line:#294055; --muted:#a4bfd3; --ice:#54dfff;
  --gold:#ffc267; --mint:#65ecc6; --lilac:#c7adff; --text:#f1f7fc;
  background:var(--bg); color:var(--text); font:15px/1.45 system-ui,sans-serif;
  font-variant-numeric:tabular-nums; accent-color:var(--ice);
}
* {box-sizing:border-box}
body {width:min(96%,1250px); margin:clamp(10px,2.6vh,40px) auto}
h1,h2,p {margin:0}
h1 {font-size:clamp(22px,2.45vw,32px); letter-spacing:-.03em}
h1 strong {color:var(--ice); margin-right:12px}
h2 {font-size:17px}
header,footer,.row,.legend,.controls,.group {display:flex; align-items:center; gap:12px}
header,footer,.row,.legend,.controls {justify-content:space-between}
header,footer,.legend,.controls {flex-wrap:wrap}
header {margin-bottom:20px}
footer,p,.legend,small,.hint {font-size:13px; color:var(--muted)}
footer {margin-top:12px}
#badge {padding:8px 16px; text-align:center; background:#0d322f; color:var(--mint);
  border-radius:10px; border:1px solid #216058; font-weight:650; font-size:18px}
#badge small {display:block; font-weight:400; color:var(--text)}
main {display:grid; grid-template-columns:minmax(0,1fr) 405px; gap:16px}
section,aside {background:#0d1c2b; border:1px solid var(--line); border-radius:14px; overflow:hidden}
section {display:flex; flex-direction:column}
.controls,.legend,.timeline {padding:12px 18px}
.controls {border-bottom:1px solid var(--line)}
.legend {border-block:1px solid var(--line)}
.legend b {color:var(--text)}
.legend span,.legend label {display:flex; align-items:center; gap:7px}
.dot {background:var(--ice); width:11px; height:11px; border-radius:50%}
.gold {background:var(--gold); width:14px; height:14px}
input,button,select {margin:0; cursor:pointer; font:inherit}
button,select {background:#172b40; color:var(--text); border:1px solid #36516b;
  padding:6px 12px; border-radius:7px; font-size:14px}
button:hover,select:hover {border-color:var(--ice)}
button[aria-pressed=true],#play {color:var(--bg); background:var(--ice); border-color:var(--ice);
  font-weight:650}
.stage {position:relative; min-height:clamp(380px,56vh,650px); flex:1;
  background:radial-gradient(ellipse at center,#17364c,#091421)}
#stage {position:absolute; inset:0; cursor:grab; touch-action:none; width:100%; height:100%}
#stage:active {cursor:grabbing}
#stage:focus-visible {outline-offset:-4px}
.hint {position:absolute; right:14px; bottom:10px; pointer-events:none}
#motion {position:absolute; left:15px; top:12px; right:15px; pointer-events:none;
  font-size:13px; color:var(--muted)}
#motion b {font-weight:600; color:var(--text)}
#motion .outside {color:var(--gold)}
#play {width:76px}
#frame {flex:1; min-width:0}
#time {min-width:81px; text-align:right}
aside {padding:14px 18px; display:flex; flex-direction:column}
#step {color:var(--ice); font-size:13px}
.trace {margin-top:12px; padding-top:12px; border-top:1px solid var(--line); flex:1;
  display:flex; flex-direction:column; gap:6px}
.trace output {color:var(--color); font-weight:650}
.trace .plot {min-height:57px; flex:1; position:relative}
.plot svg {width:100%; height:100%; position:absolute; inset:0; overflow:visible}
svg * {vector-effect:non-scaling-stroke; fill:none}
.ticks {color:var(--muted); font-size:11px}
.ticks span {white-space:nowrap}
#vdos {border-top:1px solid var(--line); margin-top:14px; padding-top:12px}
#vdos .plot {position:relative; height:99px; margin:8px 0 4px}
#vdos select {padding:4px 6px; font-size:12px}
#methods {font-size:13px; margin:6px 0}
#peak {margin-top:5px}
@media(max-width:950px) {
  main {grid-template-columns:1fr}
  .stage {min-height:clamp(315px,85vw,610px)}
  .trace .plot {min-height:77px}
}
@media(max-width:530px) {
  .controls,.legend,.timeline,aside {padding:10px 12px}
  .row,.group,.controls,.legend {gap:7px}
  .controls button,.controls select,.legend select {font-size:12px; padding:6px}
  .controls .group {width:100%}
  .controls button[aria-pressed] {flex:1}
  .legend {display:grid; grid-template-columns:auto auto}
  body {font-size:14px}
  #play {width:61px}
  .hint {font-size:11px}
}
</style>
<header>
  <div>
    <h1><strong>H₃S</strong>Thermal lattice dynamics</h1>
    <p id="meta"></p>
  </div>
  <div id="badge"><span id="speedup"></span><small>Residual NVE rollout vs full oracle</small></div>
</header>
<main>
  <section aria-label="H₃S trajectory">
    <div class="controls">
      <div class="group">
        <button id="nve" aria-pressed="true">NVE · 0.5 ps</button>
        <button id="nvt" aria-pressed="false">NVT · 2 ps</button>
      </div>
      <select id="model" aria-label="Trajectory model">
        <option value="nve">Equivariant residual</option>
        <option value="harmonic">Harmonic Taylor</option>
        <option value="oracle">Full oracle</option>
      </select>
      <button id="reset">Reset view</button>
    </div>
    <div class="stage">
      <canvas id="stage" tabindex="0" aria-label="3D crystal. Drag or use arrow keys to rotate."></canvas>
      <div id="motion"></div>
      <span class="hint">Drag to rotate · Scroll to zoom</span>
    </div>
    <div class="legend">
      <div class="group"><span><i class="dot"></i>Hydrogen</span><span><i class="dot gold"></i>Sulfur</span></div>
      <label><input type="checkbox" id="trails" checked>10 fs trails</label>
      <label>Displacements <select id="mag"><option value="1">1×</option><option value="2" selected>2×</option></select></label>
      <label>Speed <select id="rate"><option value=".25">0.25×</option><option value=".5">0.5×</option>
        <option selected value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
    </div>
    <div class="timeline row">
      <button id="play">Play</button>
      <input type="range" id="frame" value="0" aria-label="Simulation step">
      <output id="time" for="frame"></output>
    </div>
  </section>
  <aside aria-label="Physical observables">
    <div class="row"><h2 id="ensemble"></h2><span id="step"></span></div>
    <div class="trace" style="--color:var(--ice)">
      <div class="row"><span>Temperature <small>K</small></span><output id="temperature"></output></div>
      <div class="plot" id="temperaturePlot"></div>
    </div>
    <div class="trace" style="--color:var(--gold)">
      <div class="row"><span><span id="energyTitle"></span> <small>meV/atom</small></span><output id="drift"></output></div>
      <div class="plot" id="driftPlot"></div>
    </div>
    <div class="trace" style="--color:var(--lilac)">
      <div class="row"><span>Multipole shift <small>‖Δc*<sub>SCF</sub>‖</small></span><output id="norm"></output></div>
      <div class="plot" id="normPlot"></div>
    </div>
    <div class="row ticks"><span>0 fs</span><span id="half"></span><span id="end"></span></div>
    <div id="vdos">
      <div class="row"><h2>Thermal VDOS · NVE</h2>
        <select id="range" aria-label="Frequency range"><option>Peak region</option><option>Full spectrum</option></select></div>
      <div class="row" id="methods"><span>Full oracle</span><span style="color:var(--gold)">Harmonic</span><span style="color:var(--ice)">Residual</span></div>
      <div class="plot" id="power"></div>
      <div class="row ticks" id="frequency"></div>
      <p id="peak"></p><p id="correlation"></p>
    </div>
  </aside>
</main>
<footer>
  <span>8 atoms plus periodic images · XL-BOMD for both latent models · Δt = 0.5 fs</span>
  <span id="gpu"></span>
</footer>
<script>
"use strict";
const D = __HYD81__;
const $ = id => document.getElementById(id);
const text = (id,x) => $(id).textContent=x;
text("meta","PxD-SCF-Hyd81-SADL  ·  "+D.pressure.toFixed(1)+" GPa at equilibrium  ·  a = "+D.a.toFixed(3)+"\u00a0Å");
text("speedup",D.speedup.toFixed(2)+"× GPU speedup");
text("gpu",D.gpu+" · Setup and training excluded");
text("peak","Peaks in THz, left to right  ·  "+D.peaks.map(x=>x.toFixed(2)).join(" / "));
text("correlation","Peak normalized  ·  Residual vs oracle r = "+D.correlation.toFixed(4));
const canvas=$("stage"), ctx=canvas.getContext("2d");
let run, last, cursor, frame=0, playing=false, previous, timer, yaw, pitch, zoom;
function home() {
  yaw=28.5*Math.PI/180; pitch=12.5*Math.PI/180; zoom=1;
}
function render(t) {
  const w=canvas.clientWidth, h=canvas.clientHeight, ratio=window.devicePixelRatio||1;
  if (!w || !h) return;
  if (canvas.width!==Math.round(w*ratio) || canvas.height!==Math.round(h*ratio)) {
    canvas.width=Math.round(w*ratio); canvas.height=Math.round(h*ratio);
  }
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.clearRect(0,0,w,h);
  const scale=zoom*Math.min(w,h-50)/1.93, mag=+$("mag").value;
  const ca=Math.cos(yaw), sa=Math.sin(yaw), ce=Math.cos(pitch), se=Math.sin(pitch);
  const {sites,ids,edges,bonds,sulfur}=run.cell;
  function project([x,y,z],cx=w/2,cy=h/2-4,s=scale) {
    const d=sa*x-ca*y;
    return [cx+s*(ca*x+sa*y),cy+s*(se*d-ce*z),ce*d+se*z];
  }
  function point(i,j) {
    const index=ids[i];
    return project(sites[i].map((x,k)=>x+mag*(run.positions[j][index][k]-run.positions[0][index][k])/D.a));
  }
  function line(p,q,width,color) {
    ctx.strokeStyle=color; ctx.lineWidth=width;
    ctx.beginPath(); ctx.moveTo(p[0],p[1]); ctx.lineTo(q[0],q[1]); ctx.stroke();
  }
  ctx.setLineDash([4,4]);
  for (const [i,j] of edges) line(project(sites[i]),project(sites[j]),1,"#739db398");
  ctx.setLineDash([]);
  const pos=sites.map((s,i)=>point(i,t)), layers=[];
  const radii=pos.map((p,i)=>scale*(sulfur[i] ? .079 : .049)*(1+.1*p[2]));
  for (const [i,j] of bonds) {
    const a=pos[i],b=pos[j], length=Math.hypot(a[0]-b[0],a[1]-b[1]);
    if (length<=radii[i]+radii[j]) continue;
    const start=radii[i]/length, end=1-radii[j]/length;
    const at=u=>a.map((x,k)=>x+(b[k]-x)*(start+u*(end-start)/6));
    for (let n=0;n<6;n++) {
      const p=at(n),q=at(n+1), depth=(p[2]+q[2])/2;
      layers.push([depth,()=>{
        ctx.globalAlpha=.72+.3*depth;
        line(p,q,.021*scale,"#5684a1"); line(p,q,.009*scale,"#acd7eb");
      }]);
    }
  }
  pos.forEach(([x,y,z],i)=>{
    layers.push([z,()=>{
      ctx.globalAlpha=1;
      const r=radii[i];
      if (!sulfur[i] && $("trails").checked) {
        for (let j=Math.max(0,t-20);j<t;j++) {
          const a=point(i,j),b=point(i,j+1);
          ctx.globalAlpha=1-(t-j)/21;
          line(a,b,.027*scale,"#21c5ff70"); line(a,b,.008*scale,"#9efaff");
        }
      }
      ctx.globalAlpha=1;
      const g=ctx.createRadialGradient(x-.31*r,y-.42*r,0,x,y,r);
      const shades=sulfur[i]?["#fffceb","#ffda6a","#ffae2e","#9e5019","#ffce76"]
                            :["#ffffff","#82f1ff","#28d8f0","#086588","#65c9ea"];
      [0,.23,.55,.92,1].forEach((v,k)=>g.addColorStop(v,shades[k]));
      ctx.beginPath(); ctx.arc(x,y,r,0,2*Math.PI); ctx.fillStyle=g; ctx.fill();
      if (z<0) {
        ctx.globalAlpha=-.22*z; ctx.fillStyle="#081629"; ctx.fill();
      }
    }]);
  });
  ctx.lineCap="round";
  for(const [,paint] of layers.sort((a,b)=>a[0]-b[0])) paint();
  ctx.globalAlpha=1;
  ctx.font="12px system-ui"; ctx.textAlign="center"; ctx.textBaseline="middle";
  ["#ff9980","#65ecc6","#61cfff"].forEach((color,k)=>{
    const axis=[0,0,0], x=39, y=h-44; axis[k]=1;
    line([x,y],project(axis,x,y,23),1.75,color); ctx.fillStyle=color;
    const [tx,ty]=project(axis,x,y,34); ctx.fillText("xyz"[k],tx,ty);
  });
}
function polyline(xs,ys,color) {
  const points=xs.map((x,i)=>x.toFixed(3)+","+ys[i].toFixed(3)).join(" ");
  return '<polyline points="'+points+'" stroke="'+color+'" stroke-width="1.45"/>';
}
function chart(id,paths,marker=false) {
  $(id).innerHTML='<svg viewBox="0 0 360 60" preserveAspectRatio="none" aria-hidden="true">'+
    '<path d="M0 4H360M0 30H360M0 56H360M90 4V56M180 4V56M270 4V56" stroke="#294055"/>'+
    paths+(marker?'<line stroke="#f1f7fc" y1="0" y2="60"/>':"")+"</svg>";
}
function traces() {
  return ["temperature","drift","norm"].map(key=>{
    const vals=run[key], low=Math.min(...vals), high=Math.max(...vals);
    const xs=vals.map((v,i)=>360*i/last);
    const ys=vals.map(v=>56-52*(v-low)/(high-low||1));
    chart(key+"Plot",polyline(xs,ys,"var(--color)"),true);
    const marker=$(key+"Plot").querySelector("line");
    return i=>{
      marker.setAttribute("x1",xs[i]); marker.setAttribute("x2",xs[i]);
      text(key,key==="norm"?vals[i].toPrecision(7):vals[i].toFixed(key==="drift"?4:1));
    };
  });
}
function spectrum() {
  const end=$("range").selectedIndex?D.frequency[D.frequency.length-1]:D.limit;
  const xs=D.frequency.filter(f=>f<=end).map(f=>360*f/end);
  const paths=D.power.map((curve,i)=>polyline(xs,curve.map(x=>56-52*x),["#f1f7fc","#ffc267","#54dfff"][i]));
  chart("power",paths.join(""));
  $("frequency").innerHTML=[0,1,2,3,4].map(i=>"<span>"+(i*end/4).toFixed(0)+(i===4?" THz":"")+"</span>").join("");
}
function update() {
  const t=Math.floor(frame);
  const delta=Math.max(...run.positions[t].map((p,i)=>
    Math.hypot(...p.map((x,k)=>x-run.positions[0][i][k]))));
  let note="Max. displacement from equilibrium <b>"+delta.toFixed(3)+" Å</b>";
  if(run===D.nvt){
    if(D.radius){
      const builds=D.anchor_events.filter(e=>e.action==="rebuild" && e.step<=t).length;
      note+=" · "+builds+" rebuild"+(builds===1?"":"s")+" · "+D.radius+" Å trigger";
    }else if(delta>.35){
      note+=' · <span class="outside">Beyond the 0.35 Å fixed-anchor monitor</span>';
    }
  }
  $("motion").innerHTML=note;
  $("frame").value=t;
  text("time",(t*D.dt).toFixed(1)+" fs");
  text("step","Step "+t+" / "+last);
  cursor.forEach(move=>move(t)); render(t);
}
function choose(mode,keepTime=false) {
  $("model").disabled=mode==="nvt";
  if(mode==="nvt") $("model").value="nve";
  run=D[mode==="nvt" ? "nvt" : $("model").value]; last=run.positions.length-1;
  for (const id of ["nve","nvt"]) $(id).setAttribute("aria-pressed",id===mode);
  $("frame").max=last;
  text("ensemble",mode==="nve"?"NVE · 300 K start":"NVT · 300 K bath");
  text("energyTitle",mode==="nve"?"Total energy drift":"E − E₀ with bath");
  text("half",last*D.dt/2+" fs"); text("end",last*D.dt+" fs");
  cursor=traces(); if(!keepTime) frame=0; previous=undefined; update();
}
function tick(now) {
  if (previous!==undefined) frame=(frame+(now-previous)*.04*+$("rate").value/D.dt)%(last+1);
  previous=now; update(); timer=requestAnimationFrame(tick);
}
function play(on) {
  cancelAnimationFrame(timer); previous=undefined; playing=on;
  text("play",on?"Pause":"Play");
  if (on) timer=requestAnimationFrame(tick);
}
function rotate(dx,dy) {
  yaw-=dx; pitch=Math.max(-Math.PI/2,Math.min(Math.PI/2,pitch+dy)); update();
}
let drag;
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};
canvas.onpointermove=e=>{
  if(!drag||!canvas.hasPointerCapture(e.pointerId)) return;
  rotate(.009*(e.clientX-drag[0]),.009*(e.clientY-drag[1])); drag=[e.clientX,e.clientY];
};
canvas.onlostpointercapture=()=>{drag=null};
canvas.onkeydown=e=>{
  const d={ArrowRight:[1,0],ArrowLeft:[-1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
  if(d) {e.preventDefault();rotate(.1*d[0],.1*d[1])}
};
canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.45,Math.min(3,zoom*Math.exp(-.001*e.deltaY)));update()};
$("play").onclick=()=>play(!playing);
$("reset").onclick=()=>{home();update()};
$("frame").oninput=()=>{play(false);frame=+$("frame").value;update()};
for(const id of ["nve","nvt"]) $(id).onclick=()=>choose(id);
$("model").onchange=()=>choose("nve",true);
for(const id of ["trails","mag"]) $(id).oninput=update;
$("range").onchange=spectrum;
window.addEventListener("resize",update);
document.addEventListener("visibilitychange",()=>{previous=undefined});
home(); choose("nve"); spectrum(); play(!matchMedia("(prefers-reduced-motion: reduce)").matches);
</script>
</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "benchmarks" / "hyd81_300k_gpu_benchmark.json"
    )
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "outputs", help="Trajectory and output directory"
    )
    args = parser.parse_args()
    data = load(args.report, args.directory)
    payload = json.dumps(data, default=np.ndarray.tolist, separators=(",", ":"), allow_nan=False)
    viewer = VIEWER.replace("__HYD81__", payload.replace("<", r"\u003c"))
    (args.directory / f"{STEM}_interactive.html").write_text(viewer, encoding="utf-8")
    render(data, args.directory)
    print(f"Wrote GIF, PNG and HTML to {args.directory}")


if __name__ == "__main__":
    main()
