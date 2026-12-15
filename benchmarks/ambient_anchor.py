"""Central differences with pure lattice translations in the actual MD supercell."""

from dataclasses import replace

import numpy as np
import torch
from pxd_epc.graph import build_crystal_graph

from pxd_md_world.anchor import LatentMDAnchor, _evaluate, _project_asr
from pxd_md_world.latent_functional import AnchoredSCFFunctional


def translation_permutations(atoms, tol=1e-5):
    """Map each atom to its image under each species-preserving translation.

    Every such translation must map site zero to a site of the same species.
    Confirm each candidate on all sites modulo the periodic lattice. No
    assumptions about atom ordering, primitive axes or point group are needed.
    """
    if not all(atoms.pbc) or not len(atoms):
        raise ValueError("Expected a nonempty 3D periodic cell")
    frac = atoms.get_scaled_positions(wrap=False)
    z = atoms.numbers
    same = z[:, None] == z[None, :]
    translations = []
    for shift in frac[same[0]] - frac[0]:
        delta = frac[:, None, :] + shift - frac[None, :, :]
        distances = np.linalg.norm((delta - np.rint(delta)) @ atoms.cell.array, axis=-1)
        match = same & (distances < tol)
        if (match.sum(1) == 1).all() and (match.sum(0) == 1).all():
            translations.append(match.argmax(1))
    if not translations:
        raise ValueError("No unique identity permutation")
    return np.stack(translations)


def _representatives(permutations):
    """Select one site per orbit, checking the translation group acts freely."""
    reps = []
    seen = set()
    for site, orbit in enumerate(permutations.T):
        if site in seen:
            continue
        images = set(orbit)
        if len(images) != len(orbit) or seen.intersection(images):
            raise ValueError("Inconsistent translation orbits")
        seen.update(images)
        reps.append(site)
    return reps


def _audit(h, raw=None):
    """Check both the pre-cast and stored matrices with double-precision sums."""
    def asr(x):
        return x.reshape(len(x), -1, 3).sum(1).abs().max()

    matrix = h.double()
    err = asr(matrix)
    limit = 8 * torch.finfo(h.dtype).eps * matrix.abs().sum(1).max().clamp_min(1)
    if not torch.equal(h, h.T) or not err <= limit or not torch.isfinite(h).all():
        raise ArithmeticError(f"Invalid symmetric ASR projection (ASR {err}, limit {limit})")
    details = dict(
        dtype=str(h.dtype),
        asymmetry_max_eV_per_A2=float((matrix - matrix.T).abs().max()),
        asr_max_eV_per_A2=float(err),
        asr_tolerance_eV_per_A2=float(limit),
    )
    if raw is not None:
        details.update(
            raw_asymmetry_max_eV_per_A2=float((raw - raw.T).abs().max()),
            raw_relative_asymmetry=float((raw - raw.T).norm() / raw.norm().clamp_min(1e-30)),
            raw_asr_max_eV_per_A2=float(asr(raw)),
        )
    return details


@torch.inference_mode(False)
@torch.enable_grad()
def prepare_anchor(oracle, atoms, step=0.003):
    """Return the latent anchor, total Hessian and verification diagnostics.

    The oracle and live SCF responses are evaluated at the same displacements.
    Only their difference goes in the Taylor term. The total curvature is
    retained separately for sampling initial coordinates.
    """
    if not 0 < step < float("inf"):
        raise ValueError("A positive finite FD step is required")
    before = oracle.force_calls
    permutations = translation_permutations(atoms)
    reps = _representatives(permutations)
    graph = build_crystal_graph(atoms, oracle.cutoff, oracle.device, oracle.dtype)
    ref = oracle.extract_state(graph)
    ref = replace(ref, masses=ref.pos.new_tensor(atoms.get_masses()))
    scf = AnchoredSCFFunctional(oracle, ref, graph.cell_shifts)
    zero = torch.zeros_like(ref.pos)
    live = _evaluate(scf, zero, ref.delta_coeff_scf, False)
    f0 = ref.forces - live.forces

    def forces(u):
        full = oracle.extract_state(ref.graph_at(ref.pos + u)).forces
        electronic = _evaluate(scf, u, ref.delta_coeff_scf, False).forces
        return torch.stack((full, electronic)).double()

    n = len(atoms)
    images = torch.as_tensor(permutations, device=ref.pos.device)
    columns = torch.empty((2, n, 3, n, 3), device=ref.pos.device, dtype=torch.float64)
    for site in reps:
        for axis in range(3):
            du = torch.zeros_like(ref.pos)
            du[site, axis] = step
            response = (forces(-du) - forces(du)) / (2 * step)
            # H[p(i), p(j)] = H[i, j]. Each p maps both the force receiver
            # and displaced atom, leaving the Cartesian components unchanged.
            columns[:, images, :, images[:, site, None], axis] = response.permute(1, 0, 2)
    raw_full, raw_live = columns.reshape(2, 3 * n, 3 * n)
    raw_residual = raw_full - raw_live
    total = _project_asr(raw_full)
    residual = _project_asr(raw_residual)
    calls = oracle.force_calls - before
    if calls != 1 + 6 * len(reps):
        raise RuntimeError("Unexpected FD oracle call count")
    anchor = LatentMDAnchor(
        oracle=oracle,
        reference=ref,
        scf=scf,
        residual_energy=ref.energy - live.energy,
        residual_forces=f0 - f0.mean(0),
        residual_hessian=residual.to(ref.pos),
        hessian_method="fd",
        fd_step=step,
        n_oracle_calls=calls,
    )
    audit = dict(
        hessian_method="central FD with pure translations",
        fd_step_A=step,
        n_oracle_calls=calls,
        n_translations=len(permutations),
        representatives=reps,
        total=_audit(total, raw_full),
        residual=_audit(residual, raw_residual),
        stored_residual=_audit(anchor.residual_hessian),
    )
    return anchor, total, audit
