"""Optional 14-atom scaling check for the Hyd81 GPU workflow.

Use the same job wrapper, replacing run_hyd81_300k_gpu_bench.py with
run_hyd81_cah6_scaling.py in its final line. Submit only after H3S finishes.
"""

import socket
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

if __name__ == "__main__" and not socket.gethostname().split(".")[0].startswith("node"):
    raise SystemExit("Only run on an allocated GPU node via jsub")

import numpy as np
import torch
from ase.io import read
from ase.optimize import LBFGS
from audit_hyd81_nvt import audit
from hyd81_metrics import nve_metrics
from run_hyd81_300k_gpu_bench import (
    EXPECTED,
    OUT,
    FixedCellCalculator,
    R,
    dump_report,
    full_hessian,
    load_oracle,
    log,
    modes,
    predict,
    pressure,
    sha256,
    velocities,
)
from scipy.optimize import brentq

from pxd_md_world import (
    LatentMDConfig,
    LatentVariationalMD,
    build_latent_anchor,
    run_reference_oracle_md,
)

SOURCE = R / "PxD_EPC/hydride_vasp_v1/groups/CaH6_185GPa/ref/POSCAR"


def main():
    oracle = load_oracle()
    audit(oracle)
    atoms = read(SOURCE, format="vasp")
    if sorted(atoms.numbers) != [1] * 12 + [20, 20]:
        raise ValueError("Expected two formula units of CaH6")
    scan = []

    def mismatch(a):
        atoms.set_cell([a] * 3, scale_atoms=True)
        state = oracle.extract_state(atoms, compute_stress=True)
        p = pressure(state)
        scan.append([a, p])
        log("a, GPa", a, p)
        return p - 185.0

    # The pressure label of the source group is nominal. Solve for the actual
    # model pressure and check it again at the relaxed internal coordinates.
    a = brentq(mismatch, 3.25, 3.65, xtol=1e-5)
    atoms.set_cell([a] * 3, scale_atoms=True)
    atoms.calc = FixedCellCalculator(oracle)
    opt = LBFGS(atoms, logfile="-")
    if not opt.run(fmax=1e-3, steps=200):
        raise RuntimeError("LBFGS failed")
    atoms.calc = None
    state = oracle.extract_state(atoms, compute_stress=True)
    p, fmax = pressure(state), float(state.forces.norm(dim=-1).max())
    if abs(p - 185) > 0.1 or fmax >= 0.001:
        raise RuntimeError("Pressure or fmax out of range")
    log("Relaxed CaH6", a, p, fmax)
    oracle.capture = []
    torch.cuda.synchronize()
    start = perf_counter()
    anchor = build_latent_anchor(oracle, atoms, hessian_method="fd", fd_step=0.001)
    torch.cuda.synchronize()
    setup_ms = (perf_counter() - start) * 1000
    hessian, asym = full_hessian(oracle.capture, anchor.fd_step)
    oracle.capture = None
    eigen, _ = modes(hessian, anchor.masses)
    log("CaH6 anchor", setup_ms, "minimum eigenvalue", float(eigen[0]))
    cfg = LatentMDConfig(steps=200, dt_fs=0.5, mode="xl_bomd", seed=2026, temperature_K=300)
    v = velocities(anchor.masses)
    oracle_run = run_reference_oracle_md(oracle, atoms, cfg, velocities=v)
    harmonic = LatentVariationalMD(anchor, cfg).run(velocities=v)
    if oracle_run.n_oracle_calls != 201 or harmonic.n_oracle_calls != 0:
        raise RuntimeError("Unexpected force count")
    scores = predict(anchor, None, oracle_run.positions)
    results = nve_metrics(
        {"oracle": oracle_run, "harmonic_taylor": harmonic}, {"harmonic_taylor": scores}
    )
    OUT.mkdir(exist_ok=True)
    paths = []
    for key, run in [("oracle", oracle_run), ("harmonic", harmonic)]:
        dest = OUT / f"cah6_hyd81_300k_{key}_nve.npz"
        np.savez_compressed(
            dest,
            **{
                k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v
                for k, v in vars(run).items()
            },
        )
        paths.append(dest)
    dest = OUT / "cah6_hyd81_300k_scores.npz"
    np.savez_compressed(
        dest, energy_eV=scores[0].cpu().numpy(), forces_eV_per_A=scores[1].cpu().numpy()
    )
    paths.append(dest)
    report = dict(
        cell="Ca2H12",
        source=str(SOURCE),
        source_sha256=sha256(SOURCE),
        checkpoint_sha256=EXPECTED,
        script_sha256=sha256(Path(__file__)),
        host=socket.gethostname(),
        gpu=torch.cuda.get_device_name(),
        dtype="float32",
        lattice_A=a,
        pressure_GPa=p,
        pressure_scan_A_GPa=scan,
        fmax_eV_per_A=fmax,
        lbfgs_steps=opt.nsteps,
        relaxed_positions_A=anchor.tau.tolist(),
        anchor=dict(
            setup_ms=setup_ms,
            n_oracle_calls=anchor.n_oracle_calls,
            fd_step_A=anchor.fd_step,
            relative_asymmetry=asym,
            mass_weighted_eigenvalues_eV_per_A2_amu=eigen.tolist(),
        ),
        nve_config=asdict(cfg),
        nve=results,
        initial_temperature_K=float(oracle_run.temperatures_K[0]),
        output_sha256={file.name: sha256(file) for file in paths},
    )
    dump_report(report, Path("benchmarks/hyd81_cah6_scaling.json"))
    log(
        "Finished 14-atom NVE, oracle and harmonic ms/step",
        oracle_run.ms_per_step,
        harmonic.ms_per_step,
    )


if __name__ == "__main__":
    main()
