"""Locally score the four archived 2 ps trajectories against NIMS PBE phonon DOS."""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
from pathlib import Path

import numpy as np
from ambient_spectra import MATERIALS, build_reference, compare_spectra

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/nims_phonondb"
ARCHIVE = ROOT / "benchmarks/ambient_nims_300k_benchmark.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(name, record):
    from pxd_md_world.integrator import compute_vdos

    trajectory = ROOT / "outputs" / f"{name}_ambient_nve.npz"
    if sha256(trajectory) != record["archive_sha256"]:
        raise ValueError(f"Trajectory hash mismatch for {name}")
    with np.load(trajectory, allow_pickle=False) as data:
        v = data["latent_velocities"].astype(np.float64)
        masses = data["latent_masses"].astype(np.float64)
        np.testing.assert_array_equal(masses, record["anchor"]["masses_amu"])
    row = record["latent"]
    dt = row["dt_fs"]
    if v.shape != (2001, record["n_atoms"], 3) or dt != 1 or row["steps"] != len(v) - 1:
        raise ValueError(f"Expected all 2001 samples of the 2 ps {name} trajectory")

    # Build both references anew from existing FC2 displacements, with the
    # same branch-derived peak windows and NAC settings as the ambient run.
    reference = build_reference(name, DATA)
    archived = record["spectra"]
    if reference["provenance"]["sha256"] != archived["provenance"]["sha256"]:
        raise ValueError(f"NIMS source hash mismatch for {name}")
    for key in ("frequency_thz", "folded_dos", "full_bz_dos"):
        np.testing.assert_allclose(reference[key], archived[key], atol=1e-10)
    freq, power = compute_vdos(v, dt, masses=masses)
    # Independent FFT of sqrt(m) v checks the power weights and normalization.
    transformed = np.fft.rfft(v * np.sqrt(masses[:, None]), n=2 * len(v), axis=0)
    check = (np.abs(transformed) ** 2).sum((1, 2)) / (len(v) * len(masses))
    np.testing.assert_allclose(power.numpy(), check, atol=1e-14, rtol=1e-10)
    spectra = compare_spectra(reference, freq.numpy(), power.numpy())
    grid = np.asarray(spectra["frequency_thz"])
    for key in ("md_vdos", "folded_dos", "full_bz_dos"):
        y = np.asarray(spectra[key])
        np.testing.assert_allclose(np.dot(y[1:] + y[:-1], np.diff(grid)) / 2, 1.0, rtol=1e-12)
    return {
        "n_atoms": len(masses),
        "trajectory": trajectory.relative_to(ROOT).as_posix(),
        "archive_sha256": record["archive_sha256"],
        "masses_amu": masses.tolist(),
        "frames": len(v),
        "dt_fs": dt,
        "initial_K": row["initial_K"],
        "mean_K": row["mean_K"],
        "spectra": spectra,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/paper_ambient.json")
    args = parser.parse_args()
    if socket.gethostname().split(".")[0].startswith("login"):
        raise SystemExit("Run the ambient postprocessing locally, outside cluster login nodes")
    sys.dont_write_bytecode = True
    sys.path[:0] = [
        str(ROOT / folder / "src")
        for folder in ("upstream/PxD-World", "upstream/PxD-TransJEPA", ".")
    ]
    import torch

    archived = json.loads(ARCHIVE.read_bytes())
    if not archived["complete"]:
        raise ValueError("Incomplete ambient archive")
    report = {
        "ambient_archive_sha256": sha256(ARCHIVE),
        "trajectory_gpu": archived["gpu"],
        "trajectory_job_id": archived["job_id"],
        "trajectory_checkpoint_sha256": archived["checkpoint_sha256"],
        "mass_weighted": True,
        "method": (
            "CPU float64, raw sum_i m_i |FFT(v_i)|^2 / (frames * atoms), "
            "masses in amu, velocities in angstrom/fs, FFT length 2 * frames. "
            "Use all 2001 latent NVE samples without demeaning. "
            "Drop DC before Gaussian broadening and unit-area normalization."
        ),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "materials": {},
    }
    for name in MATERIALS:
        record = score(name, archived["materials"][name])
        report["materials"][name] = record
        s = record["spectra"]
        print(name, s["md_peaks_thz"], {k: s[k]["cosine"] for k in ("folded", "full_bz")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")), "utf-8")


if __name__ == "__main__":
    main()
