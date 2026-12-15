"""Fermi-level observables on the frozen PxD-World oracle."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from pxd_epc import wannier_epw as epw

from .anchor import LatentMDAnchor
from .units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL

if TYPE_CHECKING:
    from .epc_friction import WannierEPCFriction


@torch.no_grad()
def extract_fermi_dos_from_anchor(anchor: LatentMDAnchor) -> float:
    """Return the DOS head's states/eV/cell using only cached reference features."""
    head = getattr(anchor.oracle.model, "dos_head", None)
    if head is None:
        raise ValueError("The anchor's model has no dos_head. Supply dos_per_eV explicitly.")
    dos = float(head(anchor.s_1_ref, anchor.coeff_ref, anchor.reference.k_tf, anchor.z))
    if not math.isfinite(dos) or dos < 0:
        raise ValueError("dos_head must return a finite nonnegative DOS")
    return dos


def _wannier_response(anchor, head, step):
    # As in upstream _displacement_response, use one lattice plan on both
    # sides of the stencil. Only H(R) is needed, so skip all force evaluations.
    r, deg = epw.enumerate_lattice_r_vectors(anchor.cell, head.tb_cutoff + step, anchor.tau)
    plan = head.prepare_r_plan(r, anchor.tau, anchor.cell)

    def hamiltonian(state):
        return head(state.h_1, state.s_1, state.z, state.pos, state.cell, r, r_plan=plan).double()

    def displaced(pos):
        graph = anchor.reference.graph_at(pos)
        return hamiltonian(anchor.oracle.extract_state(graph, compute_forces=False))

    hr = hamiltonian(anchor.reference)
    du = torch.zeros_like(anchor.tau)
    dh = hr.new_empty((len(r), du.numel(), *hr.shape[1:]), dtype=torch.complex128)
    for d in range(du.numel()):
        du.view(-1)[d] = step
        dh[:, d] = (displaced(anchor.tau + du) - displaced(anchor.tau - du)) / (2 * step)
        du.view(-1)[d] = 0
    # Enforce the co-moving orbital gauge before contracting the two vertices.
    blocks = dh.unflatten(1, (-1, 3))
    blocks -= blocks.mean(dim=1, keepdim=True)
    return r, deg, hr, dh


def _fermi_surface_gram(hr, dh, r, deg, grid, fermi, sigma):
    """Full same-k, all-band double delta, including complex interband terms."""
    dof = dh.shape[1]
    gram = hr.new_zeros((dof, dof))
    dos = hr.new_zeros(())
    # Bound temporary storage for the 3N band-space vertices on dense meshes.
    batch = max(1, 2_000_000 // (dof * hr.shape[-1] ** 2))
    for k in grid.split(batch):
        hk, phases, _ = epw._bloch_matrices(hr, r, deg, k)
        energies, u = torch.linalg.eigh(hk)
        delta = torch.exp(-((energies - fermi) / sigma).square()) / (math.sqrt(math.pi) * sigma)
        dos += delta.sum()
        d_hk = torch.einsum("kr,rdmn->dkmn", phases, dh)
        g = u.mH @ ((d_hk + d_hk.mH) * 0.5) @ u
        weight = delta.sqrt()
        amplitudes = (g * weight[:, :, None] * weight[:, None, :]).flatten(1)
        gram += (amplitudes @ amplitudes.mH).real

    # Each transition conserves spin, so both observables get one factor of
    # two. The double delta has just one BZ average. Convert eV fs/Å² to amu/fs.
    scale = 2.0 / len(grid)
    hbar_eV_fs = epw.HBAR_EV_S * 1e15
    return gram * (math.pi * hbar_eV_fs * scale * ACCEL), float(dos) * scale


@torch.inference_mode(False)
@torch.no_grad()
def build_wannier_epc_friction(
    anchor: LatentMDAnchor,
    *,
    wannier_head: epw.EquivariantWannierHead | None = None,
    k_mesh: tuple[int, int, int] = (4, 4, 4),
    smearing_eV: float = 0.20,
    disp_step_A: float = 0.008,
    nelect_wannier: float | None = None,
    fermi_eV: float | None = None,
    valence_override: dict[str, float] | str | None = None,
) -> WannierEPCFriction:
    """Build the equilibrium Cartesian friction from Wannier deformation potentials.

    Uses the model's head unless a separate upstream head is supplied. The
    reference Hamiltonian uses cached features. Central differences refresh
    electronic features at 6N displaced geometries once during construction.
    The Fermi level follows the active Wannier filling unless explicitly set.
    The filling solver and both delta functions use the same Gaussian width
    (VASP SIGMA), with two spin channels and a uniform Gamma-centered mesh.
    """
    from .epc_friction import WannierEPCFriction

    head = (
        wannier_head
        if wannier_head is not None
        else getattr(anchor.oracle.model, "wannier_head", None)
    )
    if head is None:
        raise ValueError("A wannier_head is required. Pass one or use empirical friction.")
    param = next(head.parameters())
    if param.device != anchor.tau.device or param.dtype != anchor.tau.dtype:
        raise ValueError("The wannier_head must match the anchor device and dtype")
    mesh = epw._mesh3(k_mesh, "k_mesh")
    if not 0 < smearing_eV < math.inf or not 0 < disp_step_A < math.inf:
        raise ValueError("smearing_eV and disp_step_A must be finite and positive")
    if sum(x is not None for x in (fermi_eV, nelect_wannier, valence_override)) > 1:
        raise ValueError("fermi_eV, nelect_wannier and valence_override are mutually exclusive")
    source = "explicit"
    if fermi_eV is None:
        if nelect_wannier is None:
            nelect_wannier, source = head.basis_spec.wannier_electrons_for_z(
                anchor.z, valence_override=valence_override
            )
        else:
            source = "nelect_wannier"
        _, nw = head.basis_spec.layout_for_z(anchor.z)
        if not 0 < nelect_wannier < 2 * nw:
            raise ValueError(f"nelect_wannier must lie strictly between 0 and {2 * nw}")
    elif not math.isfinite(fermi_eV):
        raise ValueError("fermi_eV must be finite")

    r, deg, hr, dh = _wannier_response(anchor, head, disp_step_A)
    grid = torch.cartesian_prod(
        *(torch.arange(n, device=hr.device, dtype=hr.dtype) / n for n in mesh)
    )
    if fermi_eV is None:
        batch = max(1, 2_000_000 // hr.shape[-1] ** 2)
        eig = torch.cat([epw.bloch_eigvalsh_fast(hr, r, deg, k) for k in grid.split(batch)])
        fermi_eV = epw.solve_fermi_level(eig, nelect_wannier, smearing_eV)["fermi_eV"]
    matrix, dos = _fermi_surface_gram(hr, dh, r, deg, grid, fermi_eV, smearing_eV)
    return WannierEPCFriction.from_cartesian(
        anchor.masses,
        matrix,
        dos_per_eV=dos,
        metadata={
            "provider": "wannier",
            "fermi_eV": fermi_eV,
            "fermi_source": source,
            "nelect_wannier": nelect_wannier,
            "k_mesh": mesh,
            "smearing_eV": smearing_eV,
            "disp_step_A": disp_step_A,
        },
    )
