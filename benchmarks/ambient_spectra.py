"""Build NIMS harmonic references locally, then score MD with NumPy alone.

The FC2 calculation uses the separate, larger phonon cell in each phono3py
file. The target MD cell determines the q grid for the folded spectrum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ("wurtzite-GaN", "wurtzite-AlN", "wurtzite-SiC", "rocksalt-MgO")
MESH = (24, 24, 24)
GRID = np.arange(2001) / 50
SIGMA = 0.5


def _broaden(grid, sigma, frequencies, weights):
    """Sum Gaussians at the original line positions without histogram binning."""
    freq, weight = np.broadcast_arrays(frequencies, weights)
    if not (np.isfinite(freq).all() and np.isfinite(weight).all() and (weight >= 0).all()):
        raise ValueError("Expected finite frequencies and nonnegative finite weights")
    # Exclude the three translations or the MD DC component. Only negligible
    # Gaussian tails from remote bins (> 10 sigma) can reach the chosen grid.
    keep = (freq > 1e-4) & (freq <= grid[-1] + 10 * sigma) & (weight > 0)
    freq, weight = freq[keep], weight[keep]
    dos = np.zeros_like(grid, dtype=float)
    for start in range(0, len(freq), 512):
        sl = slice(start, start + 512)
        z = (grid[:, None] - freq[sl]) / sigma
        dos += np.exp(-0.5 * z**2) @ weight[sl]
    area = np.dot(dos[1:] + dos[:-1], np.diff(grid)) / 2
    if not area > 0:
        raise ValueError("No positive spectral weight in the scoring window")
    return dos / area


def _peak_summary(grid, dos, windows):
    """Retain peak candidates so near-degenerate and absent peaks remain visible."""
    local = np.flatnonzero((dos[1:-1] > dos[:-2]) & (dos[1:-1] >= dos[2:])) + 1
    local = local[dos[local] >= 0.01 * dos.max()]
    local = local[np.argsort(-dos[local])]
    peaks, candidates = {}, {}
    for name, (lo, hi) in windows.items():
        indices = local[(grid[local] > lo) & (grid[local] <= hi)]
        peaks[name] = float(grid[indices[0]]) if len(indices) else None
        candidates[name] = [
            {"thz": float(grid[i]), "relative_height": float(dos[i] / dos.max())}
            for i in indices
        ]
    return {"peaks_thz": peaks, "candidates": candidates}


def compare_spectra(reference: dict, frequencies_thz, power) -> dict:
    """Score the unweighted velocity spectrum returned by compute_vdos."""
    grid = np.asarray(reference["frequency_thz"], dtype=float)
    freq, weights = np.asarray(frequencies_thz, dtype=float), np.asarray(power, dtype=float)
    if freq.ndim != 1 or weights.shape != freq.shape or not (np.diff(freq) > 0).all():
        raise ValueError("Expected aligned frequencies and power on an increasing axis")
    md = _broaden(grid, reference["sigma_thz"], freq, weights)
    summary = _peak_summary(grid, md, reference["peak_windows_thz"])
    result = {
        **reference,
        "md_vdos": md.tolist(),
        "md_peaks_thz": summary["peaks_thz"],
        "md_candidates": summary["candidates"],
        "raw_md_frequency_thz": freq.tolist(),
        "raw_md_power": weights.tolist(),
        "raw_md_positive_power_above_grid_fraction": float(
            weights[freq > grid[-1]].sum() / weights[freq > 0].sum()
        ),
    }
    for label in ("folded", "full_bz"):
        dos = np.asarray(reference[label + "_dos"])
        shifts, percent = {}, {}
        for band, harmonic in reference[label]["peaks_thz"].items():
            measured = summary["peaks_thz"][band]
            if harmonic is None or measured is None:
                shifts[band] = percent[band] = None
            else:
                shifts[band] = measured - harmonic
                percent[band] = 100 * shifts[band] / harmonic
        result[label] = {
            **reference[label],
            "shift_thz": shifts,
            "shift_percent": percent,
            "cosine": float(md @ dos / (np.linalg.norm(md) * np.linalg.norm(dos))),
            "pearson_r": float(np.corrcoef(md, dos)[0, 1]),
        }
    return result


def _phonon_model(data):
    import phonopy
    from phonopy.interface.phonopy_yaml import parse_cell_dict

    model = phonopy.Phonopy(
        parse_cell_dict(data["unit_cell"]),
        supercell_matrix=data["phonon_supercell_matrix"],
        primitive_matrix=data.get("primitive_matrix", "P"),
        symprec=data["phono3py"]["symmetry_tolerance"],
    )
    # Forces and Born tensors assume the original atom order.
    for generated, key in (
        (model.supercell, "phonon_supercell"),
        (model.primitive, "phonon_primitive_cell"),
    ):
        cell = parse_cell_dict(data[key])
        if generated.symbols != cell.symbols or not np.allclose(generated.cell, cell.cell):
            raise ValueError(f"Mismatch in {key}")
        delta = generated.scaled_positions - cell.scaled_positions
        if np.max(np.abs(delta - np.rint(delta))) > 1e-8:
            raise ValueError(f"Atom order mismatch in {key}")
    model.unit_conversion_factor = data["phono3py"]["frequency_unit_conversion_factor"]
    model.dataset = {
        "natom": len(model.supercell),
        "first_atoms": [
            {
                "number": d["atom"] - 1,
                "displacement": np.asarray(d["displacement"]),
                "forces": np.asarray(d["forces"]),
            }
            for d in data["phonon_displacements"]
        ],
    }
    model.produce_force_constants(fc_calculator="traditional", calculate_full_force_constants=False)
    model.symmetrize_force_constants(level=2)
    nac = data["nac"]
    model.nac_params = {
        "born": np.asarray(nac["born_effective_charge"]),
        "dielectric": np.asarray(nac["dielectric_constant"]),
        "factor": nac["unit_conversion_factor"],
        "method": "gonze",
    }
    return model


def _folded_points(model, data, xyz):
    from ase.io import read
    from phonopy.harmonic.dynmat_to_fc import get_commensurate_points
    from phonopy.interface.phonopy_yaml import parse_cell_dict

    target = parse_cell_dict(data["supercell"])
    equilibrium = read(xyz, index=0)
    delta = equilibrium.get_scaled_positions() - target.scaled_positions
    if (
        equilibrium.get_chemical_symbols() != target.symbols
        or not np.allclose(equilibrium.cell[:], target.cell, rtol=0, atol=1e-8)
        or np.max(np.abs(delta - np.rint(delta))) > 1e-8
    ):
        raise ValueError("MD equilibrium geometry differs from the NIMS supercell")
    # Phonopy takes the supercell transform in the primitive basis. In particular
    # MgO has four primitives per conventional cell, hence 32 q points, not 8.
    transform = np.linalg.solve(model.primitive.cell.T, target.cell.T)
    if not np.allclose(transform, np.rint(transform), rtol=0, atol=1e-8):
        raise ValueError("MD cell is not an integer supercell of the phonon primitive")
    matrix = np.rint(transform).astype(int)
    q = get_commensurate_points(matrix)
    q -= np.rint(q)
    if len(q) * len(model.primitive) != len(target) or not np.allclose(
        q @ matrix, np.rint(q @ matrix)
    ):
        raise ValueError("Incorrect number or periodicity of folded modes")
    return q, matrix


def build_reference(material: str, directory: Path) -> dict:
    import phonopy
    import yaml

    source = directory / f"{material}_phono3py_params.yaml.xz"
    xyz = directory / f"{material}.extxyz"
    # The remaining displacement_pairs block describes FC3, not FC2.
    raw = lzma.decompress(source.read_bytes()).split(b"\ndisplacement_pairs:", 1)[0]
    data = yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    model = _phonon_model(data)
    q, matrix = _folded_points(model, data, xyz)
    folded = model.run_qpoints(q).frequencies
    mesh = model.run_mesh(MESH, is_gamma_center=True)
    if mesh.weights.sum() != np.prod(MESH):
        raise ValueError("Inconsistent full-BZ mesh weights")

    # Define the windows before inspecting the MD spectrum. Use the folded
    # 3-lowest and remaining branch DOS maxima, since the bands can overlap.
    branch_peaks = [
        float(GRID[_broaden(GRID, SIGMA, a, 1).argmax()])
        for a in (folded[:, :3], folded[:, 3:])
    ]
    split = min(float(folded[:, 2].max()), sum(branch_peaks) / 2)
    windows = {"acoustic": [0.0, split], "optical": [split, float(GRID[-1])]}
    reference = {
        "frequency_thz": GRID.tolist(),
        "sigma_thz": SIGMA,
        "peak_windows_thz": windows,
        "folded_branch_peaks_thz": dict(zip(windows, branch_peaks)),
        "method": (
            "Unit-area spectra, same Gaussian sigma, no alignment. Remove translations "
            "and DC. Score all grid points. Take strongest interior total-spectrum local "
            "maximum >=1% of global height in each (lo,hi] band or null. Split at the "
            "midpoint of the folded three-lowest vs remaining branch DOS maxima, capped "
            "at the highest acoustic frequency. Labels are band proxies. MD minus VASP "
            "includes model bias, velocity weighting and finite sampling."
        ),
        "provenance": {
            "material": material,
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, xyz)},
            "phonopy_version": phonopy.__version__,
            "phono3py": data["phono3py"],
            "fc2": "phonon_displacements, traditional, symmetrize_force_constants(level=2)",
            "fc2_supercell_atoms": len(model.supercell),
            "fc2_displacements": len(data["phonon_displacements"]),
            "fc2_max_asr_eV_A2": float(np.abs(model.force_constants.sum(axis=1)).max()),
            "nac": "Gonze, YAML Born charges, dielectric and factor, no direction at Gamma",
            "md_supercell_matrix_primitive_basis": matrix.tolist(),
            "gamma_centered_mesh": list(MESH),
        },
    }
    for name, qpoints, frequencies, weights in (
        ("folded", q, folded, np.ones(len(q), dtype=int)),
        ("full_bz", mesh.qpoints, mesh.frequencies, mesh.weights),
    ):
        zero_modes = (np.abs(frequencies) <= 1e-4).sum(axis=1)
        if weights @ zero_modes != 3 or frequencies.min() < -1e-4:
            raise ValueError(f"{material} {name} needs three translations and stable modes")
        dos = _broaden(GRID, SIGMA, frequencies, weights[:, None])
        reference[name + "_dos"] = dos.tolist()
        reference[name] = {
            **_peak_summary(GRID, dos, windows),
            "qpoints": qpoints.tolist(),
            "weights": weights.tolist(),
            "frequencies_thz": frequencies.tolist(),
        }
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/nims_phonondb")
    parser.add_argument("--output", type=Path, default=ROOT / ".scratch/ambient_reference.json")
    args = parser.parse_args()
    results = {}
    for material in MATERIALS:
        ref = results[material] = build_reference(material, args.data)
        print(material, {k: ref[k]["peaks_thz"] for k in ("folded", "full_bz")}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
