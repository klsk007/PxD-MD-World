"""Post hoc full-oracle checks of the frozen, monitored NVT trajectory.

One frame every 100 fs plus the largest excursion. This never fits a model,
changes the test trajectory or contributes calls to the timed rollout.
"""

import json
import socket
from pathlib import Path

if __name__ == "__main__" and not socket.gethostname().split(".")[0].startswith("node"):
    raise SystemExit("Only run on an allocated GPU node via jsub")

import numpy as np
from run_hyd81_300k_gpu_bench import (
    EXPECTED,
    OUT,
    REPORT,
    dump_report,
    h3s,
    load_oracle,
    log,
    sha256,
)


def audit(oracle):
    path = OUT / "hyd81_md.npz"
    report = json.loads(REPORT.read_text())
    if sha256(path) != report["output_sha256"][path.name]:
        raise ValueError("NVT file mismatch")
    with np.load(path) as run:
        x = run["positions"].astype(float)
        ref = run["potential_energies_eV"].astype(float)
        forces = run["forces"].astype(float)
    u = np.linalg.norm(x - x[0], axis=2).max(axis=1)
    steps = sorted(set([*range(0, len(x), 200), int(u.argmax())]))
    atoms = h3s(report["lattice_A"])
    count = oracle.force_calls
    samples = []
    for i in steps:
        atoms.positions[:] = x[i]
        state = oracle.extract_state(atoms)
        df = forces[i] - state.forces.cpu().numpy()
        samples.append(
            dict(
                step=i,
                time_fs=i * 0.5,
                max_displacement_A=float(u[i]),
                oracle_energy_eV=float(state.energy),
                latent_energy_eV=float(ref[i]),
                energy_error_meV_per_atom=float(ref[i] - float(state.energy)) * 125,
                force_rmse_meV_per_A=float(np.sqrt(np.mean(df**2)) * 1000),
            )
        )
    result = dict(
        checkpoint_sha256=EXPECTED,
        trajectory_sha256=sha256(path),
        script_sha256=sha256(Path(__file__)),
        n_oracle_calls=oracle.force_calls - count,
        sampling="Every 100 fs including endpoints plus the maximum excursion",
        samples=samples,
    )
    dump_report(result, Path("benchmarks/hyd81_nvt_audit.json"))
    log("Independent NVT checks", samples[-1])


if __name__ == "__main__":
    audit(load_oracle())
