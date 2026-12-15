"""Thermal ablation with a shared reference, independent training and matched NVE."""

import math
import socket
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

if socket.gethostname().startswith("login"):
    raise SystemExit("Requires a scheduled GPU node via jsub")

import numpy as np
import torch
from ambient_dynamics import summarize
from paper_reference import N_PER_T, OUT, SYSTEMS, TEMPS, inputs, start
from pxd_epc.graph import build_crystal_graph
from run_hyd81_300k_gpu_bench import log, predict, sha256, verify_disjoint

from pxd_md_world import (
    AnchoredSCFFunctional,
    EquivariantAnharmonicResidual,
    LatentMDAnchor,
    LatentMDConfig,
    LatentVariationalMD,
)
from pxd_md_world.anchor import _evaluate
from pxd_md_world.integrator import _Evaluation, _integrate

BANDS = {"rocksalt-MgO": (8, 14), "wurtzite-GaN": (13, 19)}
FIELDS = (
    "positions",
    "velocities",
    "forces",
    "potential_energies_eV",
    "total_energies_eV",
    "temperatures_K",
    "scf_iters",
    "multipole_norms",
    "masses",
    "cell",
    "z",
)


def load_arrays(path, expected, device, fields, prefix=""):
    if sha256(Path(path)) != expected:
        raise ValueError(f"Archive hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return SimpleNamespace(
            **{key: torch.as_tensor(archive[prefix + key], device=device) for key in fields}
        )


def restore_anchor(oracle, atoms, path, record):
    """Rebuild the frozen electronic reference, retaining both original FD tensors."""
    graph = build_crystal_graph(atoms, oracle.cutoff, oracle.device, oracle.dtype)
    ref = oracle.extract_state(graph)
    ref = replace(ref, masses=ref.pos.new_tensor(atoms.get_masses()))
    scf = AnchoredSCFFunctional(oracle, ref, graph.cell_shifts)
    live = _evaluate(scf, torch.zeros_like(ref.pos), ref.delta_coeff_scf, False)
    f0 = ref.forces - live.forces
    data = load_arrays(
        path,
        record["archive_sha256"],
        oracle.device,
        ["total_hessian", "residual_hessian", "latent_masses", "latent_z"],
    )
    if not torch.equal(ref.masses, data.latent_masses) or not torch.equal(ref.z, data.latent_z):
        raise ValueError("Inconsistent stored reference")
    anchor = LatentMDAnchor(
        oracle,
        ref,
        scf,
        ref.energy - live.energy,
        f0 - f0.mean(0),
        data.residual_hessian,
        "fd",
        record["anchor"]["fd_step_A"],
        1,
    )
    return anchor, data.total_hessian.to(ref.pos)


def fc2(anchor, hessian, u):
    """Static quadratic model at the relaxed geometry. No electron or linear term."""
    d = u.flatten()
    hd = hessian @ d
    return anchor.reference.energy + 0.5 * (d @ hd), -hd.reshape_as(u)


def harmonic_run(anchor, hessian, config, u0, v):
    def evaluate(u):
        energy, forces = fc2(anchor, hessian, u)
        return _Evaluation(u, anchor.tau + u, energy, forces, u.new_empty(0), 0)

    return _integrate(
        anchor.oracle,
        config,
        evaluate,
        v,
        tau=anchor.tau,
        cell=anchor.cell,
        z=anchor.z,
        masses=anchor.masses,
        u0=u0,
    )


def fit(anchor, name, labels):
    """Full-batch supervised training. Select by training loss only."""
    positions = labels.positions
    if not anchor.tau.is_cuda or positions.shape != (len(TEMPS) * N_PER_T, *anchor.tau.shape):
        raise ValueError("Expected the complete GPU training split")
    torch.testing.assert_close(
        labels.temperatures_K, labels.temperatures_K.new_tensor(TEMPS).repeat_interleave(N_PER_T)
    )
    frames = positions - anchor.tau
    torch.cuda.synchronize()
    begin = perf_counter()
    torch.manual_seed(8101)
    params = dict(channels=16, cutoff=anchor.oracle.cutoff)
    head = EquivariantAnharmonicResidual(**params).to(anchor.tau)
    weights = list(head.parameters())
    optimizer = torch.optim.Adam(weights, lr=0.02)
    epochs = 50
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    seeds = [anchor.delta_coeff_ref] * len(frames)
    history = []
    best = math.inf
    for epoch in range(epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        total = frames.new_zeros(())
        for i, u in enumerate(frames):
            pred = anchor.evaluate(u, seeds[i], residual=head, create_graph=True)
            seeds[i] = pred.delta_coeff.detach()
            loss = 100 * ((pred.energy - labels.energy_eV[i]) / len(u)).square()
            loss = loss + (pred.forces - labels.forces[i]).square().mean()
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
            log(name, "epoch", epoch, "training loss", value)
        if epoch < epochs:
            optimizer.step()
            schedule.step()
    if best_epoch == 0:
        raise RuntimeError("No improvement in training loss")
    head.load_state_dict(checkpoint)
    head.eval().requires_grad_(False)
    torch.cuda.synchronize()
    seconds = perf_counter() - begin
    path = OUT / f"paper_{name}_residual.pt"
    torch.save(dict(params=params, state_dict={k: v.cpu() for k, v in checkpoint.items()}), path)
    return head, dict(
        **params,
        device=str(anchor.tau.device),
        epochs=epochs,
        head_seed=8101,
        optimizer="full batch Adam, cosine decay",
        initial_lr=0.02,
        training_seconds=seconds,
        training_loss=history,
        selected_epoch=best_epoch,
        selection="minimum training loss",
        energy_per_atom_weight=100,
        force_component_weight=1,
        file=str(path),
        weights_sha256=sha256(path),
    )


def optical_peak(velocities, masses, z, band):
    """In-plane Gamma optical power, from the relative sublattice COM velocity."""
    if velocities.shape != (1001, len(masses), 3) or len(torch.unique(z)) != 2:
        raise ValueError("Expected 1001 velocities for a binary crystal")
    # A unit vector in mass-weighted space, orthogonal to rigid translation.
    v, m = velocities.double(), masses.double()
    a = z == z[0]
    ma, mb = m[a].sum(), m[~a].sum()
    projection = torch.where(a, m / ma, -m / mb) * (ma * mb / (ma + mb)).sqrt()
    xy = (projection @ v[:, :, :2]).cpu().numpy()
    windowed = (xy - xy.mean(0)) * np.hanning(len(xy))[:, None]
    freq = np.fft.rfftfreq(50000, 0.001)
    power = (np.abs(np.fft.rfft(windowed, n=50000, axis=0)) ** 2).sum(1)
    mask = (freq >= band[0]) & (freq <= band[1])
    x, p = freq[mask], power[mask]
    i = int(p.argmax())
    if i in (0, len(p) - 1) or not np.isfinite(p).all() or p[i] <= 0:
        raise ValueError("No interior optical maximum")
    # Parabolic interpolation estimates the maximum of the broadened feature.
    offset = 0.5 * (p[i - 1] - p[i + 1]) / (p[i - 1] - 2 * p[i] + p[i + 1])
    return dict(
        optical_peak_THz=float(x[i] + offset * (x[1] - x[0])),
        frequency_THz=x.tolist(),
        relative_power=(p / p.max()).tolist(),
    )


def score(energy, forces, ref):
    if forces.shape != ref.forces.shape or energy.shape != ref.potential_energies_eV.shape:
        raise ValueError("Missing reference frames")
    df = (forces.double() - ref.forces.double()) * 1000
    de = (energy.double() - ref.potential_energies_eV.double()) * (1000 / len(ref.z))
    return dict(
        force_rmse_meV_per_A=float(df.square().mean().sqrt()),
        force_mae_meV_per_A=float(df.abs().mean()),
        energy_rmse_meV_atom=float(de.square().mean().sqrt()),
    )


def measure(anchor, hessian, head, name, temp, u, v, ref, train, baseline):
    config = LatentMDConfig(
        steps=1000, dt_fs=1, mode="xl_bomd", seed=2026, temperature_K=temp, ensemble="nve"
    )
    before = anchor.oracle.force_calls
    results, arrays = {}, {}
    for key in ("oracle", "harmonic", "live", "residual"):
        log(name, temp, key, "NVE and scoring")
        if key == "oracle":
            run = ref
            energy, forces = run.potential_energies_eV, run.forces
        elif key == "harmonic":
            run = harmonic_run(anchor, hessian, config, u, v)
            e, f = zip(*(fc2(anchor, hessian, pos - anchor.tau) for pos in ref.positions))
            energy, forces = torch.stack(e), torch.stack(f)
        else:
            residual = head if key == "residual" else None
            run = LatentVariationalMD(anchor, config, residual=residual).run(velocities=v, u0=u)
            energy, forces = predict(anchor, residual, ref.positions)
        for attr in ("positions", "velocities", "cell", "masses", "z"):
            x, y = getattr(run, attr), getattr(ref, attr)
            if attr in ("positions", "velocities"):
                x, y = x[0], y[0]
            if not torch.equal(x, y):
                raise ValueError(f"{key} mismatch in initial {attr}")
        row = summarize(run, 200)
        if abs(row["initial_K"] - temp) > 0.001:
            raise ValueError("Unexpected initial kinetic temperature")
        row.update(score(energy, forces, ref))
        row["split"] = verify_disjoint(train, run.positions)
        norms = run.multipole_norms[:201].double()
        row.update(
            multipole_mean=None if key == "harmonic" else float(norms.mean()),
            multipole_std=None if key == "harmonic" else float(norms.std(correction=0)),
        )
        if key != "oracle":
            if run.n_oracle_calls or run.n_reanchors:
                raise RuntimeError("Unexpected reanchor or oracle call")
            row["long_nve"] = summarize(run)
            row.update(optical_peak(run.velocities, run.masses, run.z, BANDS[name]))
            peak = row["optical_peak_THz"]
            row["shift_from_300_THz"] = peak - (
                peak if temp == 300 else baseline[key]["optical_peak_THz"]
            )
            row["shift_from_harmonic_THz"] = peak - (
                peak if key == "harmonic" else results["harmonic"]["optical_peak_THz"]
            )
            arrays.update(
                {
                    f"{key}_{field}": getattr(run, field).cpu().numpy()
                    for field in FIELDS
                    if not (key == "harmonic" and field == "multipole_norms")
                }
            )
            arrays[key + "_test_energy_eV"] = energy.cpu().numpy()
            arrays[key + "_test_forces"] = forces.cpu().numpy()
        results[key] = row
        log(
            key,
            row["force_rmse_meV_per_A"],
            row["energy_rmse_meV_atom"],
            row.get("optical_peak_THz"),
        )
    if before != anchor.oracle.force_calls:
        raise RuntimeError("Oracle used during latent evaluation")
    # Direct pair differences reveal whether a small change in the aggregate
    # error hides a sizeable change in the underlying forces.
    for model, parent in (("live", "harmonic"), ("residual", "live")):
        change = arrays[model + "_test_forces"].astype(float) - arrays[parent + "_test_forces"]
        results[model]["force_change_vs_" + parent + "_rms_meV_per_A"] = float(
            1000 * np.sqrt(np.mean(change**2))
        )
    dest = OUT / f"paper_{name}_{temp}_ablation.npz"
    np.savez_compressed(dest, **arrays)
    return dict(models=results, file=str(dest), sha256=sha256(dest), identical_initial_states=True)


def run_ablation(oracle, report, save):
    for name in SYSTEMS:
        atoms, record, path = inputs(name)
        sources = report["references"][name]
        anchor, hessian = restore_anchor(oracle, atoms, path, record)
        train = sources["training"]
        labels = load_arrays(
            train["file"],
            train["labels_sha256"],
            oracle.device,
            ["positions", "energy_eV", "forces", "temperatures_K"],
        )
        before = oracle.force_calls
        head, training = fit(anchor, name, labels)
        if oracle.force_calls != before:
            raise RuntimeError("Additional training labels used")
        info = report["ablation"][name] = dict(
            n_atoms=len(atoms),
            training=training,
            temperatures={},
            dt_fs=1.0,
            test_seed=2026,
            displacement_seed=record["initial"]["harmonic_sample_seed"],
            starting_state="ambient draw times sqrt(T/300), COM removed",
            anchor="archived total + residual FC2, restored live reference (one oracle call)",
            scoring="201 oracle frames including t=0, unshifted energies, force components",
            multipoles="Frobenius norm of converged SCF shift on own first 201 frames, population SD",
            optical="in-plane Gamma relative COM, reduced mass, demean, Hann, 50000 FFT, parabolic peak",
            optical_band_THz=BANDS[name],
            nominal_resolution_THz=1.0,
        )
        save()
        for temp in TEMPS:
            src = sources[str(temp)]
            ref = load_arrays(src["file"], src["sha256"], oracle.device, FIELDS, src["prefix"])
            ref.n_oracle_calls, ref.n_reanchors, ref.dt_fs = 201, 0, 1.0
            ref.ms_per_step = src.get("ms_per_step", record["oracle"]["ms_per_step"])
            ref.wall_time_ms = ref.ms_per_step * 200
            u, v = start(record, temp, oracle.device)
            table = info["temperatures"]
            table[str(temp)] = measure(
                anchor,
                hessian,
                head,
                name,
                temp,
                u,
                v,
                ref,
                labels.positions,
                table.get("300", {}).get("models"),
            )
            save()
