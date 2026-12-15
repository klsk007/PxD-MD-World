"""Production H3S benchmark. Launch via benchmarks/hpc/hyd81_300k.sh."""

import hashlib
import json
import math
import socket
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, strftime

if __name__ == "__main__" and not socket.gethostname().split(".")[0].startswith("node"):
    raise SystemExit("Only run on an allocated GPU node via jsub")

import ase
import numpy as np
import torch
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import LBFGS
from hyd81_metrics import nve_metrics, nvt_metrics
from pxd_trans_jepa.oracle import FrozenPxDOracle

from pxd_md_world import (
    EV_PER_AMU_A2_TO_A_PER_FS2,
    KB_EV_PER_K,
    EquivariantAnharmonicResidual,
    LatentMDConfig,
    LatentVariationalMD,
    build_latent_anchor,
    run_reference_oracle_md,
)

R = Path("/path/to/hpc_home/running")
CKPT = R / "PxD_EPC/runs/plan_b_scf_20261214/pxd_scf_sadl_fast/best_joint.pt"
EQV3 = R / "eqv3_nep_v1/omat24_gradient.pt"
EDEN = R / "PxD_EPC/repo_plan_b_scf_20261214/eden-readout.yaml"
EXPECTED = "a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2"


def h3s(a):
    return Atoms(
        "S2H6",
        scaled_positions=[
            (0, 0, 0),
            (0.5, 0.5, 0.5),
            (0.5, 0, 0),
            (0, 0.5, 0),
            (0, 0, 0.5),
            (0.5, 0.5, 0),
            (0, 0.5, 0.5),
            (0.5, 0, 0.5),
        ],
        cell=[a] * 3,
        pbc=True,
    )


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def load_oracle():
    if not torch.cuda.is_available() or sha256(CKPT) != EXPECTED:
        raise RuntimeError("CUDA availability or Hyd81 checksum check failed")
    print(torch.cuda.get_device_name(), EXPECTED)
    torch.manual_seed(42)
    oracle = ProductionOracle.from_checkpoint(
        CKPT,
        eqv3_checkpoint=EQV3,
        eden_yaml_path=EDEN,
        strict_eqv3_sha256=True,
        device="cuda",
        dtype=torch.float32,
    )
    print(oracle.model.config, oracle.model.scf_layer.config)
    if oracle.training or any(p.requires_grad for p in oracle.parameters()):
        raise RuntimeError("Hyd81 is not frozen")
    if oracle.device.type != "cuda" or oracle.dtype != torch.float32:
        raise RuntimeError("Hyd81 must run in FP32 on the GPU")
    return oracle


def pressure(state):
    return float(-state.stress.trace() / (3 * units.GPa))


OUT = Path("outputs")
REPORT = Path("benchmarks/hyd81_300k_gpu_benchmark.json")
A = 3.00
TEMPERATURE = 300.0
SAMPLE_SEED = 812026


def log(*args):
    print(strftime("%H:%M:%S"), *args, flush=True)


class ProductionOracle(FrozenPxDOracle):
    """Fix the EqV3 random edge-frame stream independently of all physical RNGs."""

    capture = None

    def extract_state(self, *args, **kwargs):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.random.default_generator.manual_seed(42)
            torch.cuda.manual_seed(42)
            state = super().extract_state(*args, **kwargs)
        if self.capture is not None:
            self.capture.append((state.pos, state.forces))
        if self.force_calls % 50 == 0 or self.force_calls <= 10:
            log("Full force calls", self.force_calls)
        return state


class FixedCellCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, oracle):
        super().__init__()
        self.oracle = oracle

    def calculate(self, atoms=None, properties=("forces",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        state = self.oracle.extract_state(self.atoms)
        self.results = dict(energy=float(state.energy), forces=state.forces.cpu().double().numpy())


def relax(oracle, report):
    atoms = h3s(A)
    atoms.calc = FixedCellCalculator(oracle)
    opt = LBFGS(atoms, logfile="-")
    if not opt.run(fmax=1e-3, steps=200):
        raise RuntimeError("Fixed-cell LBFGS did not converge")
    atoms.calc = None
    state = oracle.extract_state(atoms, compute_stress=True)
    fmax = float(state.forces.norm(dim=-1).max())
    p = pressure(state)
    report.update(
        lattice_A=A,
        pressure_GPa=p,
        stress_eV_per_A3=state.stress.tolist(),
        relaxed_positions_A=state.pos.tolist(),
        fmax_eV_per_A=fmax,
        lbfgs_steps=opt.nsteps,
        equilibrium_energy_eV=float(state.energy),
    )
    log("Pressure, fmax", p, fmax)
    if not (175 <= p <= 200 and fmax < 1e-3):
        raise RuntimeError("Unacceptable pressure or residual force")
    return atoms


def full_hessian(samples, step):
    """Reconstruct the full oracle matrix from the same ±FD calls as the anchor."""
    pos, forces = (torch.stack(values).double() for values in zip(*samples))
    offsets = (pos[2::2] - pos[1::2]).flatten(1)
    eye = torch.eye(offsets.shape[1], device=pos.device, dtype=pos.dtype)
    torch.testing.assert_close(offsets, 2 * step * eye, atol=2e-7, rtol=0)
    raw = (forces[1::2] - forces[2::2]).flatten(1).T / (2 * step)
    translation = torch.eye(3, device=pos.device, dtype=pos.dtype).repeat(len(pos[0]), 1)
    projector = eye - translation @ translation.T / len(pos[0])
    return projector @ ((raw + raw.T) / 2) @ projector, float((raw - raw.T).norm() / raw.norm())


def modes(hessian, masses):
    """Remove exactly the mass-weighted translation subspace by complete QR."""
    root_m = masses.double().sqrt()
    mw = root_m.repeat_interleave(3)
    translations = torch.eye(3, dtype=mw.dtype, device=mw.device).repeat(len(masses), 1)
    basis = torch.linalg.qr(translations * mw[:, None], mode="complete").Q[:, 3:]
    cart = basis / mw[:, None]
    values, vectors = torch.linalg.eigh(cart.T @ hessian @ cart)
    if not (values > 0).all():
        raise RuntimeError(f"Unstable H3S eigenvalues {values.tolist()}")
    return values, cart @ vectors


def prepare(oracle, atoms, report):
    oracle.capture = []
    torch.cuda.synchronize()
    start = perf_counter()
    anchor = build_latent_anchor(oracle, atoms, hessian_method="fd", fd_step=0.001)
    torch.cuda.synchronize()
    elapsed = (perf_counter() - start) * 1000
    hessian, asym = full_hessian(oracle.capture, anchor.fd_step)
    oracle.capture = None
    values, vectors = modes(hessian, anchor.masses)
    log("Mass-weighted eigenvalues", values.tolist(), "relative asymmetry", asym)
    # Repeat independent directions at half step to test curvature without a second anchor.
    checks = []
    for index in (0, len(values) // 2, len(values) - 1):
        d = vectors[:, index]
        d = d / d.norm()
        expected = hessian @ d
        u = d.reshape_as(anchor.tau).to(anchor.tau) * 0.0005
        minus, plus = [
            oracle.extract_state(anchor.reference.graph_at(anchor.tau + sign * u))
            for sign in (-1, 1)
        ]
        actual = (minus.forces - plus.forces).flatten().double() / 0.001
        checks.append(float((actual - expected).norm() / expected.norm()))
    # Check the force sign and size against energies away from the stationary point.
    direction = vectors[:, -1].reshape_as(anchor.tau).to(anchor.tau)
    direction = direction / direction.norm()
    e = [
        oracle.extract_state(anchor.reference.graph_at(anchor.tau + t * direction))
        for t in (0.029, 0.03, 0.031)
    ]
    analytic = float((e[1].forces * direction).sum())
    numeric = float((e[0].energy - e[2].energy) / 0.002)
    log("Half-step relative errors", checks, "projected force vs FD", analytic, numeric)
    if max(checks) > 0.05 or abs(analytic - numeric) > 0.02:
        raise RuntimeError("FP32 finite differences failed validation")
    report["anchor"] = dict(
        hessian_method="fd",
        fd_step_A=anchor.fd_step,
        setup_ms=elapsed,
        n_oracle_calls=anchor.n_oracle_calls,
        validation_calls=9,
        mass_weighted_eigenvalues_eV_per_A2_amu=values.tolist(),
        frequencies_THz=(
            torch.sqrt(values * EV_PER_AMU_A2_TO_A_PER_FS2) * (1000 / (2 * math.pi))
        ).tolist(),
        full_hessian_eV_per_A2=hessian.tolist(),
        relative_asymmetry=asym,
        half_step_mode_relative_errors=checks,
        projected_force_eV_per_A=analytic,
        energy_fd_force_eV_per_A=numeric,
    )
    return anchor, values, vectors


def thermal_samples(values, vectors, masses, n=50):
    """Classical canonical harmonic coordinates with independent Gaussian amplitudes."""
    generator = torch.Generator(device=vectors.device).manual_seed(SAMPLE_SEED)
    # Project isotropic Gaussian noise onto the modes. Mode signs and degenerate
    # eigenspace rotations then cancel when transforming back to Cartesian space.
    noise = torch.randn(
        n, vectors.shape[0], device=vectors.device, dtype=vectors.dtype, generator=generator
    )
    coefficients = noise @ (vectors * masses.double().sqrt().repeat_interleave(3)[:, None])
    amplitudes = coefficients * torch.sqrt(TEMPERATURE * KB_EV_PER_K / values)
    return (amplitudes @ vectors.T).reshape(n, len(masses), 3).to(masses)


def setup():
    OUT.mkdir(exist_ok=True)
    oracle = load_oracle()
    report = dict(
        gpu=torch.cuda.get_device_name(),
        host=socket.gethostname(),
        python=sys.executable,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        ase=ase.__version__,
        checkpoint_sha256=EXPECTED,
        checkpoint=str(CKPT),
        eqv3_sha256=sha256(EQV3),
        eden_yaml_sha256=sha256(EDEN),
        dtype="float32",
        scf=asdict(oracle.model.scf_layer.config),
        eqv3_rng_seed_per_call=42,
    )
    atoms = relax(oracle, report)
    anchor, values, vectors = prepare(oracle, atoms, report)
    return report, atoms, anchor, thermal_samples(values, vectors, anchor.masses)


def fit(anchor, frames, report):
    """Train only on independently generated modes. No trajectory exists yet."""
    oracle = anchor.oracle
    torch.cuda.synchronize()
    start = perf_counter()
    calls_before = oracle.force_calls
    log("Labelling", len(frames), "independent harmonic draws")
    energies, forces = [], []
    for u in frames:
        label = oracle.extract_state(anchor.reference.graph_at(anchor.tau + u))
        energies.append(label.energy)
        forces.append(label.forces)
    energies = torch.stack(energies)
    forces = torch.stack(forces)
    if oracle.force_calls - calls_before != len(frames):
        raise RuntimeError("Label count mismatch")
    positions = anchor.tau + frames
    np.savez_compressed(
        OUT / "hyd81_training.npz",
        positions_A=positions.cpu().numpy(),
        displacements_A=frames.cpu().numpy(),
        energy_eV=energies.cpu().numpy(),
        forces_eV_per_A=forces.cpu().numpy(),
    )
    torch.cuda.synchronize()
    label_time = perf_counter() - start

    start = perf_counter()
    torch.manual_seed(8101)
    params = dict(channels=16, cutoff=oracle.cutoff)
    head = EquivariantAnharmonicResidual(**params).to(anchor.tau)
    weights = list(head.parameters())
    optimizer = torch.optim.Adam(weights, lr=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    seeds = [anchor.delta_coeff_ref] * len(frames)
    history = []
    best = math.inf
    for epoch in range(51):
        optimizer.zero_grad(set_to_none=True)
        total = frames.new_zeros(())
        for i, u in enumerate(frames):
            state = anchor.evaluate(u, seeds[i], residual=head, create_graph=True)
            seeds[i] = state.delta_coeff.detach()
            loss = ((state.energy - energies[i]) / len(u)).square() * 100
            loss = loss + (state.forces - forces[i]).square().mean()
            (loss / len(frames)).backward(inputs=weights)
            total += loss.detach() / len(frames)
        value = float(total)
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite training loss")
        if value < best:
            best, best_epoch = value, epoch
            checkpoint = {k: v.detach().clone() for k, v in head.state_dict().items()}
        history.append(value)
        if epoch % 5 == 0:
            log("Epoch", epoch, "training loss", value)
        if epoch < 50:
            optimizer.step()
            schedule.step()
    if best_epoch == 0:
        raise RuntimeError("No improvement on training data")
    head.load_state_dict(checkpoint)
    head.eval().requires_grad_(False)
    torch.cuda.synchronize()
    train_time = perf_counter() - start
    torch.save(
        dict(params=params, state_dict={k: v.cpu() for k, v in checkpoint.items()}),
        OUT / "hyd81_residual.pt",
    )
    report["training"] = dict(
        distribution="independent classical harmonic Gaussian, 21 mass-weighted modes, 300 K",
        sample_seed=SAMPLE_SEED,
        n_frames=len(frames),
        n_oracle_calls=oracle.force_calls - calls_before,
        device=str(anchor.tau.device),
        label_seconds=label_time,
        training_seconds=train_time,
        head_seed=8101,
        **params,
        optimizer="Adam, cosine decay",
        initial_lr=0.02,
        epochs=50,
        selected_epoch=best_epoch,
        selection="minimum training loss before any NVE",
        energy_per_atom_weight=100,
        force_component_weight=1,
        training_loss=history,
        frames_sha256=sha256(OUT / "hyd81_training.npz"),
        weights_sha256=sha256(OUT / "hyd81_residual.pt"),
    )
    return head


def verify_disjoint(train, test):
    """Test the exact FP32 geometries used to label the training and reference frames."""
    a, b = train.double().flatten(1), test.double().flatten(1)
    if len(torch.unique(a, dim=0)) != len(a):
        raise ValueError("Duplicate training positions")
    if a.shape[1] != b.shape[1]:
        raise ValueError("Inconsistent atom counts")
    distances = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
    min_distance = float(distances.min() / math.sqrt(a.shape[1]))
    if min_distance < 1e-6:
        raise ValueError("Training/test overlap")
    return dict(
        n_train=len(a),
        n_test=len(b),
        overlapping_frames=0,
        min_cartesian_rms_A=min_distance,
        threshold_A=1e-6,
    )


def velocities(masses):
    """Condition one Maxwell draw on zero COM momentum and 300 K kinetic energy."""
    mass = masses.double()[:, None]
    generator = torch.Generator(device=mass.device).manual_seed(2026)
    thermal = TEMPERATURE * KB_EV_PER_K * EV_PER_AMU_A2_TO_A_PER_FS2
    v = torch.randn(len(masses), 3, dtype=mass.dtype, device=mass.device, generator=generator)
    v = v * (thermal / mass).sqrt()
    v -= (v * mass).sum(dim=0) / mass.sum()
    v *= (3 * (len(masses) - 1) * thermal / (v.square() * mass).sum()).sqrt()
    return v.to(masses)


def archive(run, suffix):
    """Keep the native tensors as well as decimal extxyz values for exact re-scoring."""
    run.save_extxyz(OUT / f"h3s_hyd81_300k_{suffix}.extxyz")
    np.savez_compressed(
        OUT / f"hyd81_{suffix}.npz",
        **{k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v for k, v in vars(run).items()},
    )


def predict(anchor, head, positions):
    """Evaluate each test geometry independently, without altering the rollout timings."""
    before = anchor.oracle.force_calls
    energies, forces = [], []
    for i, pos in enumerate(positions):
        state = anchor.evaluate(pos - anchor.tau, residual=head)
        energies.append(state.energy)
        forces.append(state.forces)
        if i and i % 250 == 0:
            log("Scored", i, "of", len(positions) - 1)
    if anchor.oracle.force_calls != before:
        raise RuntimeError("Unexpected oracle labels during scoring")
    return torch.stack(energies), torch.stack(forces)


def dump_report(report, path):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main():
    report, atoms, anchor, frames = setup()
    head = fit(anchor, frames, report)
    oracle = anchor.oracle
    cfg = LatentMDConfig(
        steps=1000, dt_fs=0.5, mode="xl_bomd", ensemble="nve", seed=2026, temperature_K=TEMPERATURE
    )
    v = velocities(anchor.masses)
    report["nve_config"] = asdict(cfg)
    log("Starting reference NVE")
    reference = run_reference_oracle_md(oracle, atoms, cfg, velocities=v)
    if reference.n_oracle_calls != 1001:
        raise RuntimeError("Incorrect oracle NVE call count")
    log("Reference NVE", reference.ms_per_step, "ms/step")
    report["initial_velocities_A_fs"] = reference.velocities[0].tolist()
    report["initial_temperature_K"] = float(reference.temperatures_K[0])
    report["split"] = verify_disjoint(anchor.tau + frames, reference.positions)
    log("Split verified", report["split"])
    runs = {"oracle": reference}
    labels = {"harmonic_taylor": "harmonic", "equivariant_residual": "residual"}
    archive(reference, "oracle_nve")
    predictions = {}
    for key, residual in [("harmonic_taylor", None), ("equivariant_residual", head)]:
        log("Starting", key, "NVE")
        result = LatentVariationalMD(anchor, cfg, residual=residual).run(velocities=v)
        log(key, result.ms_per_step, "ms/step")
        if result.n_oracle_calls or result.n_reanchors:
            raise RuntimeError("Latent NVE required oracle calls")
        runs[key] = result
        archive(result, labels[key] + "_nve")
        predictions[key] = predict(anchor, residual, reference.positions)
    report["nve"] = nve_metrics(runs, predictions)
    for key, result in report["nve"].items():
        log(key, {k: v for k, v in result.items() if not isinstance(v, list)})
    np.savez_compressed(
        OUT / "hyd81_reference_frame_scores.npz",
        **{key + "_energy_eV": energy.cpu().numpy() for key, (energy, _) in predictions.items()},
        **{
            key + "_forces_eV_per_A": forces.cpu().numpy()
            for key, (_, forces) in predictions.items()
        },
    )
    dump_report(report, Path("nve.json"))
    log("Starting BAOAB, monitoring max unwrapped displacement from the fixed anchor")
    config = LatentMDConfig(
        steps=4000,
        dt_fs=0.5,
        ensemble="nvt",
        seed=2027,
        mode="xl_bomd",
        temperature_K=TEMPERATURE,
        friction_inv_fs=0.05,
    )
    nvt = LatentVariationalMD(anchor, config, residual=head).run(velocities=v)
    report["nvt_config"] = asdict(config)
    report["nvt"] = nvt_metrics(nvt)
    report["nvt"]["frames_exceeding_0.35_A"] = int(
        ((nvt.positions - anchor.tau).norm(dim=2).amax(dim=1) > 0.35).sum()
    )
    log("NVT", {k: v for k, v in report["nvt"].items() if isinstance(v, (float, int))})
    archive(nvt, "md")
    report["total_oracle_calls"] = oracle.force_calls
    report["output_sha256"] = {
        file.name: sha256(file)
        for file in sorted(OUT.iterdir())
        if "hyd81" in file.name and file.suffix in {".extxyz", ".npz", ".pt"}
    }
    report["code_sha256"] = {
        str(file): sha256(file)
        for file in (
            Path("benchmarks/run_hyd81_300k_gpu_bench.py"),
            Path("benchmarks/hyd81_metrics.py"),
            Path("benchmarks/hpc/hyd81_300k.sh"),
            *sorted(Path("src/pxd_md_world").glob("*.py")),
        )
    }
    dump_report(report, REPORT)
    log("Completed", REPORT, sha256(REPORT))


if __name__ == "__main__":
    main()
