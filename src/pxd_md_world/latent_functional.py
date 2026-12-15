"""Geometry-dependent SCF on fixed periodic edges and electronic trial features."""

from __future__ import annotations

from collections import deque

import torch
from pxd_epc.variational_scf import (
    SCFFunctional,
    VariationalSCFConfig,
    _apply_blocks,
    _dot,
    solve_variational_scf,
)
from pxd_trans_jepa.oracle import ElectroAtomicState, FrozenPxDOracle
from torch import Tensor


class AnchoredSCFFunctional:
    """Freeze trial features, but keep both real and reciprocal geometry live.

    The reference state must come from the same frozen variational oracle.
    Cell shifts are the integer row-vectors of the original crystal graph.
    """

    @torch.no_grad()
    def __init__(self, oracle: FrozenPxDOracle, reference: ElectroAtomicState, cell_shifts: Tensor):
        self.layer = oracle.model.scf_layer
        self.hartree = oracle.model.bridge.flow_refiner.hartree
        self.config = self.layer.config
        self.tau = reference.pos.detach()
        self.cell = reference.cell.detach()
        self.z = reference.z
        self.edge_index = reference.edge_index
        self.cell_shifts = cell_shifts.detach()
        self._offsets = self.cell_shifts.to(self.cell) @ self.cell
        self.h_1_ref = reference.h_1.detach()
        self.s_1_ref = reference.s_1.detach()
        # extract_state exposes the *relaxed* field. Reconstruct the trial field
        # used by PxDSCFModel.forward_graph, or the shift would be counted twice.
        trial = self.hartree(self.h_1_ref, self.s_1_ref, self.tau, self.cell)
        self.screening_ref = {key: trial[key] for key in ("phi", "field_cart", "k_tf")}

    def edge_vectors(self, u: Tensor) -> Tensor:
        """Cartesian vectors from centers to their unwrapped periodic neighbors."""
        i, j = self.edge_index
        pos = self.tau + u
        return pos[j] - pos[i] + self._offsets

    def functional(self, u: Tensor) -> SCFFunctional:
        """Build the live energy functional without neighbors or backbone inference."""
        if u.shape != self.tau.shape or u.dtype != self.tau.dtype or u.device != self.tau.device:
            raise ValueError("Displacement must match reference shape, dtype and device")
        return self.layer.functional(
            self.h_1_ref,
            self.s_1_ref,
            self.z,
            self.edge_index,
            self.edge_vectors(u)[:, [1, 2, 0]],
            self.tau + u,
            self.cell,
            self.screening_ref,
            self.hartree,
        )

    __call__ = functional


# Warm solver adapted from pxd_epc.variational_scf.solve_variational_scf.
# MIT License
#
# Copyright (c) 2026 Xin Chen
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
@torch.no_grad()
def solve_variational_scf_warm(
    f: SCFFunctional, config: VariationalSCFConfig, x_init: Tensor | None = None
) -> tuple[Tensor, dict]:
    """Preconditioned Polak–Ribière+ with upstream diagnostics and absolute tolerance.

    Iterations never enter autograd. As in the upstream solver, inspect
    scf_converged before using the result for Hellmann–Feynman forces.
    """
    if x_init is None:
        return solve_variational_scf(f, config)
    if (
        x_init.shape != f.drive.shape
        or x_init.device != f.drive.device
        or x_init.dtype != f.drive.dtype
    ):
        raise ValueError("x_init must match the SCF drive shape, device and dtype")
    if not torch.isfinite(x_init).all():
        raise ValueError("x_init must be finite")

    tol = config.scf_tol or (1e-11 if f.drive.dtype == torch.float64 else 1e-7)
    x = x_init.clone()
    grad = f.gradient(x)
    energies = [f.energy(x)]
    for iteration in range(config.max_scf_iters):
        if grad.square().mean() <= tol**2:
            break
        if iteration == 0:
            inv = f.inverse_blocks()
            pre = _apply_blocks(inv, grad, f.ell)
            direction = -pre
        slope = _dot(grad, direction)
        if slope >= 0:
            direction = -pre
            slope = -_dot(grad, pre)
        curvature = _dot(direction, f._quadratic(direction))
        z, zz = f._power(x), f._power(direction)
        cross = 2 * ((x * direction) @ f.pool) / f.multiplicity
        root = (1 + z).sqrt()
        deriv = z / (root * (1 + root))
        quadratic = 0.5 * curvature + _dot(f.u * deriv, zz)
        step = -slope / (2 * quadratic + _dot(f.u, cross.square() / (2 * root.pow(3))))
        # Rationalize the change in sqrt(1+z). This exact remainder avoids
        # cancellation of two nearly equal energies close to stationarity.
        for _ in range(32):
            dz = step * (cross + step * zz)
            dr = dz / ((1 + z + dz).sqrt() + root)
            change = step * (slope + step * quadratic) + _dot(f.u, dr.square() / root)
            if change <= 1e-4 * step * slope:
                break
            step = 0.5 * step
        else:
            raise RuntimeError("SCF Armijo search failed to find a finite descent step")
        x = x + step * direction
        energies.append(energies[-1] + change)
        new_grad = f.gradient(x)
        new_pre = _apply_blocks(inv, new_grad, f.ell)
        beta = (_dot(new_pre, new_grad - grad) / _dot(grad, pre)).clamp_min(0)
        direction = -new_pre + beta * direction
        grad, pre = new_grad, new_pre
    rms = grad.square().mean().sqrt()
    return x, dict(
        scf_iters=len(energies) - 1,
        scf_residual_rms=rms,
        scf_residual_max=grad.abs().amax(),
        scf_converged=bool(rms <= tol),
        scf_energy_history=torch.stack(energies),
    )


# Niklasson et al., Phys. Rev. B 82, 075110 (2010), Table I.
# Each pair gives alpha and c_0,...,c_K, current auxiliary first.
_STENCILS = {
    0: (0.0, ()),
    3: (0.150, (-2, 3, 0, -1)),
    5: (0.018, (-6, 14, -8, -3, 4, -1)),
}


class XLBOMDState:
    """Bounded auxiliary history for extended-Lagrangian SCF prediction.

    omega_sq denotes the dimensionless (dt * omega_XL)^2. Constant prehistory
    starts the auxiliary coordinates at rest. Only order zero is reversible.
    """

    def __init__(self, x_init: Tensor, omega_sq: float = 1.8, dissipative_order: int = 0):
        if not 0 < omega_sq < 2:
            raise ValueError("omega_sq must lie strictly between 0 and 2")
        if dissipative_order not in _STENCILS or type(dissipative_order) is not int:
            raise ValueError("dissipative_order must be 0, 3 or 5")
        self.omega_sq = omega_sq
        self.dissipative_order = dissipative_order
        length = max(2, dissipative_order + 1)
        self._history = deque([x_init.detach().clone()] * length, maxlen=length)

    @torch.no_grad()
    def advance(self, x_star: Tensor) -> Tensor:
        """Consume the converged solution at t and return the SCF seed for t+1."""
        current, previous = self._history[0], self._history[1]
        if x_star.shape != current.shape:
            raise ValueError("SCF root and XL state must have matching shapes")
        predicted = 2 * current - previous + self.omega_sq * (x_star - current)
        scale, coefficients = _STENCILS[self.dissipative_order]
        for ck, past in zip(coefficients, self._history):
            predicted.add_(past - current, alpha=scale * ck)
        self._history.appendleft(predicted)
        return predicted
