"""Reference anchoring and the conservative residual Taylor expansion."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Literal

import torch
from ase import Atoms
from pxd_epc.graph import build_crystal_graph
from pxd_epc.variational_scf import ImplicitVariationalSCF, _StationaryEnergy
from pxd_trans_jepa.oracle import ElectroAtomicState, FrozenPxDOracle
from torch import Tensor, nn

from .latent_functional import AnchoredSCFFunctional, solve_variational_scf_warm

if TYPE_CHECKING:
    from .repulsion import ShortRangeRepulsion


@dataclass(frozen=True)
class LatentEvaluation:
    """One stationary evaluation in eV and eV/Å, with its next warm seed."""

    energy: Tensor
    forces: Tensor
    delta_coeff: Tensor
    scf_iters: int
    scf_residual_rms: Tensor


@dataclass(frozen=True)
class LatentMDAnchor:
    """Reusable fixed-cell reference with a symmetric ASR-projected residual Hessian."""

    oracle: FrozenPxDOracle
    reference: ElectroAtomicState
    scf: AnchoredSCFFunctional
    residual_energy: Tensor
    residual_forces: Tensor
    residual_hessian: Tensor
    hessian_method: Literal["fd", "autograd"]
    fd_step: float
    n_oracle_calls: int

    @property
    def tau(self) -> Tensor:
        return self.reference.pos

    @property
    def cell(self) -> Tensor:
        return self.reference.cell

    @property
    def z(self) -> Tensor:
        return self.reference.z

    @property
    def masses(self) -> Tensor:
        return self.reference.masses

    @property
    def h_1_ref(self) -> Tensor:
        return self.reference.h_1

    @property
    def s_1_ref(self) -> Tensor:
        return self.reference.s_1

    @property
    def coeff_ref(self) -> Tensor:
        return self.reference.coeff

    @property
    def delta_coeff_ref(self) -> Tensor:
        return self.reference.delta_coeff_scf

    @property
    def screening_ref(self) -> dict[str, Tensor]:
        return self.scf.screening_ref

    @property
    def edge_index(self) -> Tensor:
        return self.reference.edge_index

    @property
    def cell_shifts(self) -> Tensor:
        return self.scf.cell_shifts

    def harmonic_taylor(self, u: Tensor) -> Tensor:
        """Residual energy through second order, in unweighted Cartesian coordinates."""
        d = (u - u.mean(dim=0)).flatten()
        return self.residual_energy + d @ (
            0.5 * (self.residual_hessian @ d) - self.residual_forces.flatten()
        )

    @torch.inference_mode(False)
    @torch.enable_grad()
    def evaluate(
        self,
        u: Tensor,
        x_init: Tensor | None = None,
        *,
        residual: nn.Module | None = None,
        repulsion: ShortRangeRepulsion | None = None,
        create_graph: bool = False,
    ) -> LatentEvaluation:
        """Evaluate at displacement u. Pass a differentiable u and create_graph
        for force derivatives. The learned scalar uses local displacements.
        The optional repulsive wall always sees absolute Cartesian positions,
        so its calibration is unchanged when the Taylor origin changes.
        """
        if x_init is None:
            x_init = self.delta_coeff_ref
        return _evaluate(self.scf, u, x_init, create_graph, self, residual, repulsion)


def _evaluate(
    scf: AnchoredSCFFunctional,
    u: Tensor,
    seed: Tensor,
    create_graph: bool,
    anchor: LatentMDAnchor | None = None,
    residual: nn.Module | None = None,
    repulsion: ShortRangeRepulsion | None = None,
) -> LatentEvaluation:
    if not (create_graph and u.requires_grad):
        u = u.detach().clone().requires_grad_()
    if not torch.isfinite(u).all():
        raise ValueError("Displacements must be finite")
    f = scf.functional(u)
    root, info = solve_variational_scf_warm(f, scf.config, seed)
    rms = info["scf_residual_rms"]
    if not info["scf_converged"]:
        raise RuntimeError(f"SCF did not converge (RMS {float(rms):.3e}), refusing MD forces")

    # The detached envelope is sufficient for first derivatives. A Hessian
    # needs the root response in the *second* derivative. A learned energy
    # depending on that root also needs it in the first derivative.
    if create_graph or residual is not None:
        root = ImplicitVariationalSCF.apply(scf.config, root, *f)
    energy = _StationaryEnergy.apply(root, *f) if create_graph else f.energy(root.detach())
    if anchor is not None:
        energy = energy + anchor.harmonic_taylor(u)
    if repulsion is not None:
        energy = energy + repulsion(scf.tau + u)
    if residual is not None:
        energy = energy + residual(
            u, scf.h_1_ref, scf.s_1_ref, root, scf.edge_index, scf.edge_vectors(u)
        )
    # Keep a zero derivative defined even for an isolated site without edges.
    (grad,) = torch.autograd.grad(energy + 0.0 * u.sum(), u, create_graph=create_graph)
    if not create_graph:
        energy, root = energy.detach(), root.detach()
    return LatentEvaluation(energy, -grad, root, info["scf_iters"], rms)


class _Blend:
    """A fixed switching surface, independent of elapsed steps and velocities."""

    def __init__(self, a: LatentMDAnchor, b: LatentMDAnchor, start_positions: Tensor, width: float):
        if not 0 < width < math.inf:
            raise ValueError("blend_width_A must be finite and positive")
        if a.oracle is not b.oracle or not torch.equal(a.z, b.z) or not torch.equal(a.cell, b.cell):
            raise ValueError("Blending requires the same oracle, atom identities and cell")
        if start_positions.shape != a.tau.shape or not torch.isfinite(start_positions).all():
            raise ValueError("Expected one finite start position per atom")
        self.start = start_positions.detach().to(a.tau).clone()
        self.scale = len(self.start) * width**2
        # Pure rigid drift can trip the unwrapped radius monitor even with no
        # internal motion. In this degenerate case use Cartesian RMS instead.
        shift = b.tau - a.tau
        tol = 16 * torch.finfo(shift.dtype).eps * a.tau.abs().max().clamp_min(1)
        rigid = (shift - shift.mean(0)).abs().max() <= tol
        self.center = len(shift) > 1 and not bool(rigid & (shift.abs().max() > tol))

    def mix(
        self, a: LatentEvaluation, b: LatentEvaluation, positions: Tensor
    ) -> tuple[LatentEvaluation, bool]:
        d = positions - self.start
        if self.center:
            d = d - d.mean(0)
        s2 = d.square().sum() / self.scale
        done = bool(s2 >= 1)
        # Branch at the endpoints to preserve their exact values, including
        # the Hessian at zero where differentiating sqrt directly is singular.
        if done or bool(s2 == 0):
            energy, forces = (b.energy, b.forces) if done else (a.energy, a.forces)
        else:
            s = s2.sqrt()
            # Reflect about 1/2 to avoid catastrophic cancellation near 1.
            t = torch.where(s <= 0.5, s, 1 - s)
            p = t**3 * (10 - 15 * t + 6 * t**2)
            w = torch.where(s <= 0.5, p, 1 - p)
            # grad_R w = 30 s² (1-s)² grad_R s. Centering is a symmetric
            # projection, so the centered d already has its derivative applied.
            dw = (30 * s * (1 - s).square() / self.scale) * d
            energy = torch.lerp(a.energy, b.energy, w)
            forces = torch.lerp(a.forces, b.forces, w) - (b.energy - a.energy) * dw
        return LatentEvaluation(
            energy,
            forces,
            b.delta_coeff,
            a.scf_iters + b.scf_iters,
            torch.maximum(a.scf_residual_rms, b.scf_residual_rms),
        ), done


@torch.inference_mode(False)
@torch.enable_grad()
def evaluate_blend(
    anchor_a: LatentMDAnchor,
    anchor_b: LatentMDAnchor,
    positions: Tensor,
    *,
    start_positions: Tensor,
    blend_width_A: float,
    residual: nn.Module | None = None,
    repulsion: ShortRangeRepulsion | None = None,
    create_graph: bool = False,
) -> LatentEvaluation:
    """Evaluate a C² transition with its full product-rule force at fixed geometry.

    The switch runs from zero to one over blend_width_A of RMS atomic motion
    from the fixed trigger positions. Remove common translation unless the
    anchors differ only by rigid drift. Return the target's warm seed and the
    combined SCF iteration count. Pass differentiable positions and create_graph
    to retain force derivatives.
    """
    blend = _Blend(anchor_a, anchor_b, start_positions, blend_width_A)
    if not create_graph:
        positions = positions.detach()
    a, b = (
        anchor.evaluate(
            positions - anchor.tau,
            residual=residual,
            repulsion=repulsion,
            create_graph=create_graph,
        )
        for anchor in (anchor_a, anchor_b)
    )
    return blend.mix(a, b, positions)[0]


def _force_hessian(forces: Tensor, positions: Tensor) -> Tensor:
    """Compute -dF/dR a row at a time to bound intermediate response memory."""
    rows = []
    for k, component in enumerate(forces.flatten()):
        (derivative,) = torch.autograd.grad(
            component + 0.0 * positions.sum(), positions, retain_graph=k + 1 < forces.numel()
        )
        rows.append(-derivative.flatten())
    return torch.stack(rows)


def _fd_hessian(
    oracle: FrozenPxDOracle,
    reference: ElectroAtomicState,
    scf: AnchoredSCFFunctional,
    step: float,
) -> Tensor:
    def residual_force(u: Tensor) -> Tensor:
        full = oracle.extract_state(reference.graph_at(reference.pos + u))
        live = _evaluate(scf, u, reference.delta_coeff_scf, False)
        return (full.forces - live.forces).flatten()

    n = reference.pos.numel()
    hessian = reference.pos.new_empty(n, n)
    du = torch.zeros_like(reference.pos)
    for k in range(n):
        du.view(-1)[k] = step
        hessian[:, k] = (residual_force(-du) - residual_force(du)) / (2 * step)
        du.view(-1)[k] = 0
    return hessian


def _project_asr(hessian: Tensor) -> Tensor:
    # P H P with P = (I - 11ᵀ/N) ⊗ I₃. Centering avoids a dense cubic product.
    n = hessian.shape[0] // 3
    blocks = hessian.reshape(n, 3, n, 3)
    blocks = blocks - blocks.mean(dim=0, keepdim=True)
    blocks = blocks - blocks.mean(dim=2, keepdim=True)
    projected = blocks.reshape_as(hessian)
    return 0.5 * (projected + projected.T)


@torch.inference_mode(False)
@torch.enable_grad()
def build_latent_anchor(
    oracle: FrozenPxDOracle,
    atoms: Atoms,
    *,
    hessian_method: Literal["fd", "autograd"] = "fd",
    fd_step: float = 1e-3,
) -> LatentMDAnchor:
    """Build at the given unwrapped coordinates. Only FD needs displaced oracle calls.

    The one reference extraction is shared with the autograd Hessian. No
    derivative graph, discrete graph builder or ASE object is needed at rollout.
    """
    if not hasattr(oracle.model, "scf_layer"):
        raise TypeError("A variational PxD-World SCF oracle is required")
    if hessian_method not in ("fd", "autograd"):
        raise ValueError("hessian_method must be 'fd' or 'autograd'")
    if not 0 < fd_step < math.inf:
        raise ValueError("fd_step must be finite and positive")
    calls = oracle.force_calls
    graph = build_crystal_graph(atoms, oracle.cutoff, oracle.device, oracle.dtype)
    higher = hessian_method == "autograd"
    state = oracle.extract_state(graph, create_graph=higher)
    # A plain upstream graph carries only species. Restore user isotope masses.
    masses = state.pos.new_tensor(atoms.get_masses())
    if not torch.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError("Masses must be finite and positive")
    detached = {
        field.name: value.detach()
        for field in fields(state)
        if isinstance(value := getattr(state, field.name), Tensor)
    }
    detached["masses"] = masses
    ref = replace(state, **detached)
    scf = AnchoredSCFFunctional(oracle, ref, graph.cell_shifts)
    zero = torch.zeros_like(ref.pos, requires_grad=higher)
    live = _evaluate(scf, zero, ref.delta_coeff_scf, higher)
    e0 = ref.energy - live.energy.detach()
    f0 = ref.forces - live.forces.detach()
    f0 = f0 - f0.mean(dim=0)
    if higher:
        hessian = _force_hessian(state.forces, state.pos) - _force_hessian(live.forces, zero)
    else:
        hessian = _fd_hessian(oracle, ref, scf, fd_step)
    hessian = _project_asr(hessian)
    if not all(torch.isfinite(t).all() for t in (e0, f0, hessian)):
        raise FloatingPointError("Nonfinite reference Taylor coefficients")
    return LatentMDAnchor(
        oracle, ref, scf, e0, f0, hessian, hessian_method, fd_step, oracle.force_calls - calls
    )
