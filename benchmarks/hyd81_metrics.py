"""Postprocess the Hyd81 trajectories in float64, outside every rollout timer."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from pxd_md_world import LatentMDResult, compute_vdos


def _double(value: Tensor) -> Tensor:
    return value.detach().to(device="cpu", dtype=torch.float64)


def _rms(value: Tensor) -> float:
    return value.square().mean().sqrt().item()


def _summary(run: LatentMDResult) -> dict:
    positions = _double(run.positions)
    displacement = (positions - positions[0]).norm(dim=2)
    temperature = _double(run.temperatures_K)
    shift = _double(run.multipole_norms)
    return {
        "steps": len(positions) - 1,
        "dt_fs": run.dt_fs,
        "n_oracle_calls": run.n_oracle_calls,
        "n_reanchors": run.n_reanchors,
        "wall_time_ms": run.wall_time_ms,
        "ms_per_step": run.ms_per_step,
        "mean_scf_iters": _double(run.scf_iters[1:]).mean().item(),
        "max_displacement_A": displacement.max().item(),
        "max_H_displacement_A": displacement[:, run.z.cpu() == 1].max().item(),
        "temperature_mean_K": temperature.mean().item(),
        "temperature_std_K": temperature.std(unbiased=False).item(),
        "multipole_norm_mean": shift.mean().item(),
        "multipole_norm_std": shift.std(unbiased=False).item(),
        "multipole_norm_min": shift.min().item(),
        "multipole_norm_max": shift.max().item(),
    }


def nve_metrics(
    runs: Mapping[str, LatentMDResult], predictions: Mapping[str, tuple[Tensor, Tensor]]
) -> dict:
    """Score energies and forces at oracle geometries, motion on independent rollouts.

    Each prediction pair holds potential energies (T,) and forces (T,N,3) for
    every oracle frame, including frame zero. No offsets are fitted or removed.
    """
    ref = runs["oracle"]
    ref_positions = _double(ref.positions)
    ref_velocities = _double(ref.velocities)
    ref_energy = _double(ref.potential_energies_eV)
    ref_forces = _double(ref.forces)
    freq, ref_power = compute_vdos(ref_velocities, ref.dt_fs)
    ref_peak = freq[1:][ref_power[1:].argmax()]
    report = {}
    for name, run in runs.items():
        positions = _double(run.positions)
        velocities = _double(run.velocities)
        if (
            run.dt_fs != ref.dt_fs
            or positions.shape != ref_positions.shape
            or velocities.shape != ref_velocities.shape
            or not torch.equal(positions[0], ref_positions[0])
            or not torch.equal(velocities[0], ref_velocities[0])
            or not torch.equal(run.z.cpu(), ref.z.cpu())
            or not torch.equal(_double(run.cell), _double(ref.cell))
            or not torch.equal(_double(run.masses), _double(ref.masses))
        ):
            raise ValueError(f"{name}: different NVE initial state or time grid")
        if name == "oracle":
            energy, forces = ref_energy, ref_forces
            power = ref_power
        else:
            energy, forces = map(_double, predictions[name])
            _, power = compute_vdos(velocities, run.dt_fs)
        if energy.shape != ref_energy.shape or forces.shape != ref_forces.shape:
            raise ValueError(f"{name}: predictions must cover every oracle frame")
        force_error = (forces - ref_forces) * 1000
        energy_error = (energy - ref_energy) * (1000 / len(run.z))
        total = _double(run.total_energies_eV)
        drift = (total - total[0]) * (1000 / len(run.z))

        # Keep the entire spectrum for plotting. Score all positive bins as in the CLI.
        spectra = torch.stack((ref_power[1:], power[1:]))
        if not (spectra.std(dim=1, unbiased=False) > 0).all():
            raise ValueError("VDOS correlation requires two nonconstant spectra")
        peak = freq[1:][power[1:].argmax()]
        report[name] = {
            **_summary(run),
            "speedup": ref.ms_per_step / run.ms_per_step,
            "force_rmse_meV_per_A": _rms(force_error),
            "force_mae_meV_per_A": force_error.abs().mean().item(),
            "energy_rmse_meV_per_atom": _rms(energy_error),
            "energy_drift_meV_per_atom": drift[-1].item(),
            "max_abs_drift_meV_per_atom": drift.abs().max().item(),
            "position_rmse_A": _rms(positions - ref_positions),
            "frequency_THz": freq.tolist(),
            "vdos_power": power.tolist(),
            "vdos_pearson": torch.corrcoef(spectra)[0, 1].item(),
            "peak_THz": peak.item(),
            "peak_error_THz": (peak - ref_peak).abs().item(),
        }
    return report


def _bridging_bonds(hydrogen: Tensor, sulfur: Tensor, cell: Tensor) -> Tensor:
    """Two nearest S images per H in each frame of the cubic periodic cell."""
    offsets = hydrogen[:, :, None] - sulfur[:, None, :]
    fractional = offsets @ torch.linalg.inv(cell)
    centered = fractional - fractional.round()
    # Opposite ends of a bridge can be two images of the same S site.
    grid = torch.arange(-1, 2, dtype=cell.dtype)
    images = torch.cartesian_prod(grid, grid, grid)
    distances = ((centered[..., None, :] + images) @ cell).norm(dim=-1)
    return distances.flatten(start_dim=2).topk(2, largest=False).values


def nvt_metrics(run: LatentMDResult) -> dict:
    """Population statistics include frame zero. H MSD uses its unwrapped origin."""
    positions = _double(run.positions)
    hydrogen = positions[:, run.z.cpu() == 1]
    sulfur = positions[:, run.z.cpu() == 16]
    msd = (hydrogen - hydrogen[0]).square().sum(dim=2).mean(dim=1)
    bonds = _bridging_bonds(hydrogen, sulfur, _double(run.cell))
    counts, edges = torch.histogram(bonds.flatten(), bins=60)
    return {
        **_summary(run),
        "H_msd_A2": msd.tolist(),
        "H_msd_mean_A2": msd.mean().item(),
        "H_msd_final_A2": msd[-1].item(),
        "HS_bond_mean_A": bonds.mean().item(),
        "HS_bond_std_A": bonds.std(unbiased=False).item(),
        "HS_bond_min_A": bonds.min().item(),
        "HS_bond_max_A": bonds.max().item(),
        "HS_bond_histogram": {"edges_A": edges.tolist(), "counts": counts.long().tolist()},
    }
