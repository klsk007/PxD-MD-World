"""Render the 2 ps GaN run and the paired VASP PBE spectra, entirely offline.

The GIF samples every fifth frame. The time traces and interactive viewer
retain the full 1 fs record. Only displayed displacements are magnified.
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
STEM = "gan_ambient_300k"
W, H = 1400, 800
MAG, STRIDE, LAST = 3, 5, 2000
BG, RULE, FAINT = "#09121E", "#30445A", "#213449"
WHITE, INK, MUTED = "#F5FAFF", "#D2DFEB", "#A2B7CA"
MINT, GOLD, BLUE, LILAC = "#4FF0C0", "#FFBB65", "#77CDFF", "#CBADFF"
TRACES = (
    ("temperature", "Temperature", "K", BLUE),
    ("drift", "Energy drift", "meV/atom", GOLD),
    ("norm", "Multipole shift", "SCF norm", LILAC),
)


def geometry(symbols, tau, cell):
    """Choose one image per atom and the nearest Ga–N links inside this cut."""
    ga = np.array(symbols) == "Ga"
    # Translate the displayed cell by a common offset to put its boundaries
    # midway between the outer layers. Keep all 72 sites and the original cell.
    sites = tau - tau.mean(axis=0)
    corners = np.array(list(product([-0.5, 0.5], repeat=3))) @ cell
    edges, bonds = [], []
    for i, j in combinations(range(8), 2):
        if i ^ j in (1, 2, 4):
            edges.append([i, j])
    for i, j in combinations(range(72), 2):
        if ga[i] != ga[j] and np.linalg.norm(sites[i] - sites[j]) < 2.3:
            bonds.append([i, j])
    if len(bonds) != 99:
        raise ValueError("Unexpected Ga–N connectivity in the 3 × 3 × 2 cell")
    return dict(ga=ga, sites=sites, corners=corners, edges=edges, bonds=bonds, cell=cell)


def load(report, directory):
    """Verify provenance and collect the exact archive data shown in both views."""
    record = json.loads(report.read_text(encoding="utf-8"))["materials"]["wurtzite-GaN"]
    path = directory / f"{STEM}_md.extxyz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["trajectory_sha256"]:
        raise ValueError("GaN trajectory checksum differs from the benchmark report")
    pos, temp, energy, norm = [], [], [], []
    for i, frame in enumerate(iread(path, index=":", format="extxyz")):
        if i == 0:
            cell = frame.cell.array
            symbols = frame.get_chemical_symbols()
            if sorted(symbols) != ["Ga"] * 36 + ["N"] * 36:
                raise ValueError("Expected Ga36N36")
        if (
            frame.info["time_fs"] != i
            or frame.get_chemical_symbols() != symbols
            or not frame.pbc.all()
            or not np.allclose(cell, frame.cell.array)
        ):
            raise ValueError(f"Unexpected trajectory metadata at step {i}")
        pos.append(frame.positions)
        temp.append(frame.info["temperature_K"])
        energy.append(frame.info["total_energy_eV"])
        norm.append(frame.info["multipole_norm"])
    if len(pos) != LAST + 1:
        raise ValueError("Expected 2,001 GaN frames")
    tau = np.array(record["anchor"]["positions_A"])
    if not np.allclose(cell, record["anchor"]["cell_A"], atol=1e-6, rtol=0):
        raise ValueError("GaN trajectory and anchor cells do not match")
    if not np.allclose(pos[0] - tau, record["initial"]["displacement_A"], atol=1e-6, rtol=0):
        raise ValueError("Initial GaN displacement differs from the benchmark record")
    spectra = record["spectra"]
    x = np.array(spectra["frequency_thz"])
    curves = np.array([spectra[k] for k in ("md_vdos", "folded_dos", "full_bz_dos")])
    if (
        curves.shape != (3, len(x))
        or x[0] != 0
        or np.any(np.diff(x) <= 0)
        or not np.isfinite(curves).all()
        or min(curves.max(axis=1)) <= 0
        or not np.allclose((curves[:, 1:] + curves[:, :-1]) @ np.diff(x) / 2, 1)
    ):
        raise ValueError("Invalid frequency axis or DOS")
    # All curves share one density scale. Focus the GIF on the active bands.
    end = x[(curves / curves.max(axis=1, keepdims=True) >= 0.005).any(axis=0)][-1]
    limit = min(x[-1], 5 * np.ceil((end + 1) / 5))
    return dict(
        **geometry(symbols, tau, cell),
        delta=(np.array(pos) - tau).round(8),
        temperature=np.array(temp),
        drift=(np.array(energy) - energy[0]) * 1000 / 72,
        norm=np.array(norm),
        spectra=spectra,
        limit=limit,
    )


@lru_cache
def font(size, bold):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / face), size)


@lru_cache(maxsize=128)
def sphere(r, gallium, depth):
    """Two lights, a specular highlight, rim light and depth-dependent haze."""
    y, x = np.mgrid[-r : r + 1, -r : r + 1] / r
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    diffuse = np.clip(-0.47 * x - 0.65 * y + 0.63 * z, 0, 1)
    spec = np.clip(-0.29 * x - 0.39 * y + 0.873 * z, 0, 1)
    rim = np.clip(0.66 * x + 0.74 * y, 0, 1) ** 6
    pigment = np.array([54, 166, 255] if gallium else [255, 134, 51])
    rgb = (0.26 + 0.91 * diffuse[..., None]) * pigment
    rgb += ((1 - z) ** 2)[..., None] * [72, 85, 94] + rim[..., None] * [79, 71, 65]
    rgb += spec[..., None] ** 14 * [96, 105, 119] + spec[..., None] ** 88 * 119
    fog = 0.51 * (1 - depth / 8)
    rgb = rgb * (1 - fog) + fog * np.array([15, 31, 54])
    return Image.fromarray(np.dstack([rgb.clip(0, 255), (z > 0) * 255]).astype(np.uint8))


class Panel:
    """Rasterize fixed labels and curves once, then draw live positions and markers."""

    def __init__(self, data, scale):
        self.d, self.s = data, scale
        self.picture = Image.new("RGB", (W * scale, H * scale), BG)
        self.draw = ImageDraw.Draw(self.picture, "RGBA")
        self.traces = []
        self.header()
        self.camera()
        self.spectrum()
        self.history()
        self.base = self.picture

    def text(self, x, y, value, size=16, color=INK, bold=False, anchor="lm"):
        self.draw.text(
            (x * self.s, y * self.s), value, color, font(size * self.s, bold), anchor=anchor
        )

    def line(self, a, b, color=RULE, width=1):
        self.draw.line(
            [(a[0] * self.s, a[1] * self.s), (b[0] * self.s, b[1] * self.s)],
            color,
            max(1, round(width * self.s)),
        )

    def dot(self, x, y, r, color):
        self.draw.ellipse(tuple(np.multiply((x - r, y - r, x + r, y + r), self.s)), fill=color)

    def atom(self, x, y, r, gallium, depth=8):
        radius = round(r * self.s)
        sprite = sphere(radius, gallium, depth)
        self.picture.paste(sprite, (round(x * self.s) - radius, round(y * self.s) - radius), sprite)

    def header(self):
        self.text(36, 42, "Wurtzite GaN", 37, WHITE, True)
        self.text(38, 84, "NIMS ambient cell    /    72 atoms    /    3 × 3 × 2 supercell", 17)
        self.text(1363, 44, "Latent variational MD", 26, MINT, True, "rm")
        self.text(
            1363,
            84,
            "300 K start    /    NVE    /    XL-BOMD    /    Δt = 1 fs",
            17,
            INK,
            False,
            "rm",
        )
        self.line((38, 112), (1362, 112))
        self.line((687, 134), (687, 763))
        self.atom(51, 151, 13, True)
        self.text(75, 151, "Ga", 18, WHITE, True)
        self.atom(139, 151, 10, False)
        self.text(160, 151, "N", 18, WHITE, True)
        self.text(648, 151, f"Displacements ×{MAG}", 16, INK, False, "rm")
        self.line((42, 758), (646, 758), RULE, 4)

    def camera(self):
        yaw, elev = np.deg2rad([-21, 17])
        c, s = np.cos(yaw), np.sin(yaw)
        u, v = np.cos(elev), np.sin(elev)
        basis = np.array([[c, s, 0], [s * v, -c * v, -u], [s * u, -c * u, v]])
        xyz = (self.d["sites"] + MAG * self.d["delta"]) @ basis.T
        corners = self.d["corners"] @ basis.T
        extent = np.maximum(
            np.abs(xyz[..., :2]).max(axis=(0, 1)) + 0.51, np.abs(corners[:, :2]).max(axis=0)
        )
        scale = min(303 / extent[0], 250 / extent[1])
        center = np.array([344, 435, 0])
        self.scale = scale
        self.xyz = xyz * scale + center
        box = corners * scale + center
        for i, j in self.d["edges"]:
            a, b = box[[i, j], :2]
            count = max(1, round(np.linalg.norm(b - a) / 10))
            for h in range(count):
                self.line(a + (b - a) * h / count, a + (b - a) * (h + 0.56) / count, "#50677D")
        base = np.array([84, 677])
        for label, axis in zip("abc", self.d["cell"]):
            vector = basis[:2] @ axis / np.linalg.norm(axis)
            self.line(base, base + 36 * vector, MUTED, 1.6)
            end = base + 36 * vector + 13 * vector / np.linalg.norm(vector)
            self.text(*end, label, 15, INK, True, "mm")
        a, b = 644 - 2 * scale, 644
        self.line((a, 678), (b, 678), INK, 2)
        for x in (a, b):
            self.line((x, 673), (x, 683), INK, 2)
        self.text((a + b) / 2, 657, "2 Å", 15, INK, False, "mm")

    def lattice(self, step):
        xyz, ga = self.xyz[step], self.d["ga"]
        levels = np.clip(np.rint(4 + xyz[:, 2] / (1.72 * self.scale)), 0, 8).astype(int)
        radii = np.where(ga, 0.49, 0.36) * self.scale
        layers = [(p[2], j, None) for j, p in enumerate(xyz)]
        # Split sticks for occlusion at crossings. Links use the equilibrium
        # neighbour list and follow the instantaneous positions at each end.
        for j, k in self.d["bonds"]:
            a, b = xyz[[j, k]]
            length = np.linalg.norm(b[:2] - a[:2])
            if length <= radii[j] + radii[k]:
                continue
            start, stop = (radii[j] - 0.5) / length, 1 - (radii[k] - 0.5) / length
            p = a + np.linspace(start, stop, 5)[:, None] * (b - a)
            layers.extend(((u[2] + v[2]) / 2, u, v) for u, v in zip(p, p[1:]))
        for z, a, b in sorted(layers, key=lambda x: x[0]):
            if b is None:
                self.atom(*xyz[a, :2], radii[a], ga[a], levels[a])
            else:
                tone = max(0.28, min(1, 0.70 + z / (18 * self.scale)))
                for width, rgb in (
                    (6, (76, 107, 135)),
                    (3.5, (148, 184, 214)),
                    (1, (214, 230, 244)),
                ):
                    self.line(a, b, tuple(int(v * tone) for v in rgb), width)

    def spectrum(self):
        data, end = self.d["spectra"], self.d["limit"]
        self.text(726, 148, "Vibrational spectrum", 23, WHITE, True)
        self.text(1363, 150, f"2 ps   ·   σ = {data['sigma_thz']:g} THz", 15, MUTED, False, "rm")
        for x, name, color in [
            (726, "300 K latent MD VDOS", MINT),
            (1000, "VASP PBE phonon DOS  ·  Γ-folded", GOLD),
        ]:
            self.line((x, 189), (x + 27, 189), color, 3)
            self.text(x + 37, 189, name, 16, color, True)
        left, right, top, bottom = 777, 1353, 226, 419
        freq = np.array(data["frequency_thz"])
        xs = left + (right - left) * freq[freq <= end] / end
        for f in np.arange(0, end + 1, 5):
            x = left + (right - left) * f / end
            self.line((x, top), (x, bottom), FAINT)
            self.text(x, bottom + 19, f"{f:g}", 14, MUTED, False, "mm")
        curves = [np.array(data[k])[: len(xs)] for k in ("folded_dos", "md_vdos")]
        ceiling = np.ceil(np.max(curves) * 10) / 10
        for a in (0, 0.5, 1):
            y = bottom - a * (bottom - top)
            self.line((left, y), (right, y), RULE)
            self.text(left - 12, y, f"{a * ceiling:.2f}", 14, MUTED, False, "rm")
        for curve, color in zip(curves, (GOLD, MINT)):
            ys = bottom - (bottom - top) * curve / ceiling
            path = list(zip(xs * self.s, ys * self.s))
            self.draw.polygon(
                path + [(xs[-1] * self.s, bottom * self.s), (left * self.s, bottom * self.s)],
                (*ImageColor.getrgb(color), 30),
            )
            self.draw.line(path, color, round(2.7 * self.s), "curve")
        self.text(726, 472, "Density (THz⁻¹)   ·   Frequency (THz)", 15, MUTED)
        score = data["folded"]
        self.text(
            1362,
            472,
            f"Cosine {score['cosine']:.3f}   ·   Pearson r {score['pearson_r']:.3f}",
            15,
            INK,
            False,
            "rm",
        )
        self.line((726, 498), (1363, 498))

    def history(self):
        for j, (key, label, units, color) in enumerate(TRACES):
            y = 549 + j * 80
            self.text(726, y - 16, label, 17, WHITE, True)
            vals = self.d[key]
            low, high = vals.min(), vals.max()
            x = np.linspace(935, 1290, len(vals))
            ys = y + 25 - 50 * (vals - low) / max(high - low, 1e-15)
            for k in (-1, 0, 1):
                self.line((935, y + 25 * k), (1290, y + 25 * k), FAINT)
            for u in np.linspace(935, 1290, 5):
                self.line((u, y - 25), (u, y + 25), RULE)
            digits = min(9, max(0, int(np.ceil(-np.log10(max(high - low, 1e-15)))) + 2))
            for height, val in ((y - 21, high), (y + 21, low)):
                self.text(1363, height, f"{val:.{digits}f}", 13, MUTED, False, "rm")
            pts = list(zip(x * self.s, ys * self.s))
            self.draw.line(pts, (*ImageColor.getrgb(color), 89), self.s)
            self.traces.append((key, y, pts, color, units, digits))
        for x, t in zip(np.linspace(935, 1290, 5), ["0", "0.5", "1", "1.5", "2 ps"]):
            self.text(x, 759, t, 14, MUTED, False, "mm")

    def frame(self, step):
        self.picture = self.base.copy()
        self.draw = ImageDraw.Draw(self.picture, "RGBA")
        self.lattice(step)
        self.text(40, 720, f"{step / 1000:.3f} ps", 25, WHITE, True)
        self.text(646, 721, f"Step {step:,} / 2,000", 17, INK, False, "rm")
        x = 42 + 604 * step / LAST
        self.line((42, 758), (x, 758), MINT, 4)
        self.dot(x, 758, 6, MINT)
        for key, y, pts, color, units, digits in self.traces:
            val = self.d[key][step]
            number = f"{val:+.{digits + 1}f}" if key == "drift" else f"{val:.{digits + 1}f}"
            self.text(726, y + 15, number, 20, color, True)
            x = 737 + self.draw.textlength(number, font=font(20 * self.s, True)) / self.s
            self.text(x, y + 15, units, 14, INK)
            if step:
                self.draw.line(pts[: step + 1], color, round(1.4 * self.s), "curve")
            cx, cy = np.array(pts[step]) / self.s
            self.line((cx, y - 28), (cx, y + 28), WHITE)
            self.dot(cx, cy, 6, BG)
            self.dot(cx, cy, 4.5, color)
        return self.picture


def render(data, directory):
    preview = PngImagePlugin.PngInfo()
    preview.add_itxt(
        "Description",
        "Wurtzite GaN at 1 ps. Displacements from equilibrium "
        "are magnified 3×. The two unit-area spectra share one frequency axis. "
        "Energy drift is relative to frame zero. The SCF norm is the Frobenius "
        "norm of the electronic multipole shift.",
    )
    Panel(data, 3).frame(1000).save(directory / f"{STEM}_preview.png", pnginfo=preview)
    panel = Panel(data, 2)

    def sample(i):
        return panel.frame(i).resize((W, H), Image.Resampling.LANCZOS)

    # A global palette suppresses temporal quantization flicker. Reserve
    # one index for transparent deltas in the looping GIF.
    colors = sample(1000).quantize(colors=176).getpalette()[:528]
    for ga in (True, False):
        ball = np.array(sphere(64, ga, 8))
        strip = Image.fromarray(ball[ball[:, :, 3] > 0, :3].reshape(-1, 1, 3))
        colors.extend(strip.quantize(colors=35).getpalette()[:105])
    for color in (BG, WHITE, INK, MUTED, MINT, GOLD, BLUE, LILAC, RULE):
        colors.extend(ImageColor.getrgb(color))
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors)
    frames = (
        sample(i).quantize(palette=palette, dither=Image.Dither.NONE)
        for i in range(0, LAST + 1, STRIDE)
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--report", type=Path, default=ROOT / "benchmarks" / "ambient_nims_300k_benchmark.json"
    )
    p.add_argument("--directory", type=Path, default=ROOT / "outputs")
    args = p.parse_args()
    data = load(args.report, args.directory)
    template = Path(__file__).with_name("gan_ambient_viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, default=np.ndarray.tolist, separators=(",", ":"), allow_nan=False)
    html = template.replace("__GAN_DATA__", payload.replace("<", r"\u003c"))
    (args.directory / f"{STEM}_interactive.html").write_text(html, encoding="utf-8")
    render(data, args.directory)


if __name__ == "__main__":
    main()
