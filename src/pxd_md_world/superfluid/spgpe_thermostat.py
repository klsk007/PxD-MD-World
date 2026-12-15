"""Projected complex Langevin half-steps for the superfluid Strang map."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from ..units import KB_EV_PER_K
from .oracle_ot_gpe import HBAR_EV_FS

if TYPE_CHECKING:
    from .integrator import UnitarySymplecticIntegrator

T_LAMBDA_K = 2.1768


class SPGPEThermostat:
    """O–S–O coupling to a bath moving at `normal_velocity` in Å/fs.

    O relaxes the grand potential H - v_n·P - μN. The cutoff selects
    physical wavevectors (including folded carriers) coupled to the bath.
    By default the finite grid itself supplies the projector. Modes outside
    the cutoff still evolve under S. The damping scale gamma0 is a model
    parameter, independent of the optional impurity momentum relaxation rate.
    """

    def __init__(
        self,
        integrator: UnitarySymplecticIntegrator,
        temperature_k: float,
        *,
        gamma0: float = 1.0,
        normal_velocity: Sequence[float] | Tensor | None = None,
        mu_ev: float = 0.0,
        cutoff_inv_a: float | None = None,
        impurity_drag_per_fs: float = 0.0,
    ):
        if not 0 <= temperature_k < T_LAMBDA_K:
            raise ValueError(f"temperature_k must be in [0, {T_LAMBDA_K})")
        if not 0 <= gamma0 < math.inf or not 0 <= impurity_drag_per_fs < math.inf:
            raise ValueError("Damping rates must be finite and nonnegative")
        if not math.isfinite(mu_ev):
            raise ValueError("mu_ev must be finite")
        if cutoff_inv_a is not None and not 0 <= cutoff_inv_a < math.inf:
            raise ValueError("cutoff_inv_a must be finite and nonnegative")
        dim = len(integrator.hamiltonian.shape)
        if normal_velocity is None:
            normal_velocity = (0.0,) * dim
        v = torch.as_tensor(normal_velocity, dtype=torch.float64)
        if v.shape != (dim,) or not torch.isfinite(v).all():
            raise ValueError(f"normal_velocity must have {dim} finite components")
        self.integrator = integrator
        self.temperature_k = temperature_k
        self.gamma = gamma0 * (temperature_k / T_LAMBDA_K) ** 4
        self.normal_velocity = v
        self.mu_ev = mu_ev
        self.cutoff_inv_a = cutoff_inv_a
        self.impurity_drag_per_fs = impurity_drag_per_fs

    def _field_operator(self, alpha: float, velocity: Tensor) -> tuple[Tensor, Tensor]:
        """Return B in the bath frame and the projected midpoint response."""
        h = self.integrator.hamiltonian
        shift = self.mu_ev + HBAR_EV_FS * (h.k @ velocity)
        b = h.dispersion() - torch.diag_embed(shift)
        if self.cutoff_inv_a is None:
            mask = torch.ones_like(shift)
        else:
            mask = (h.k.square().sum(-1) <= self.cutoff_inv_a**2).to(shift)
        # R = (I + α P B P / 2)^(-1) P. No eigenvector derivatives at degeneracies.
        if b.shape[-1] == 1:
            p = mask.unsqueeze(-1)
            response = p / (1 + (alpha / 2) * b * p)
        else:
            p = torch.diag_embed(mask).to(b)
            eye = torch.eye(b.shape[-1], device=b.device, dtype=b.dtype)
            block = b * mask.unsqueeze(-1) * mask.unsqueeze(-2)
            response = torch.linalg.solve(eye + (alpha / 2) * block, p)
        return b, response

    def step(
        self,
        z: Tensor,
        positions: Tensor,
        momenta: Tensor,
        masses: Tensor,
        dt_fs: float,
        *,
        generator: torch.Generator | None = None,
        wrap_positions: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Apply two independent noise increments around a single S step.

        The zero-temperature branch consumes no random numbers. As in S,
        momenta are stored as Mv in amu Å/fs.
        """
        if self.temperature_k == 0 or (self.gamma == 0 and self.impurity_drag_per_fs == 0):
            return self.integrator.step(
                z, positions, momenta, masses, dt_fs, wrap_positions=wrap_positions
            )
        if not 0 < dt_fs < math.inf:
            raise ValueError("Thermal evolution requires a finite positive dt_fs")
        h = self.integrator.hamiltonian
        axes = tuple(range(len(h.shape)))
        velocity = self.normal_velocity.to(z.real)
        kt = KB_EV_PER_K * self.temperature_k
        alpha = self.gamma * dt_fs / (2 * HBAR_EV_FS)
        if alpha:
            b, response = self._field_operator(alpha, velocity)

        def noise(x: Tensor) -> Tensor:
            return torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)

        def bath(field: Tensor, r: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
            if alpha:
                # Stochastic midpoint for the linear part preserves the exact
                # OU equilibrium covariance. For an orthonormal FFT and
                # E|complex randn|² = 1 the noise variance is 2α kBT / ΔV.
                fk = torch.fft.fftn(field, dim=axes, norm="ortho")
                rhs = math.sqrt(2 * alpha * kt / h.dv) * noise(fk)
                rhs = rhs - alpha * (b @ fk.unsqueeze(-1)).squeeze(-1)

                def increment(local: Tensor) -> Tensor:
                    df = rhs - alpha * torch.fft.fftn(local, dim=axes, norm="ortho")
                    df = (response @ df.unsqueeze(-1)).squeeze(-1)
                    return torch.fft.ifftn(df, dim=axes, norm="ortho")

                # Heun predictor/corrector for the nonlinear chemical potential.
                # Reuse the same Wiener increment in the two evaluations.
                local = h.mu_and_force(field.abs().square(), r)[0] * field
                trial = field + increment(local)
                updated = h.mu_and_force(trial.abs().square(), r)[0] * trial
                field = field + increment((local + updated) * 0.5)
            if self.impurity_drag_per_fs and p.numel():
                # Exact impurity OU flow with Var(P_i) = M_i A kBT per component.
                rate = self.impurity_drag_per_fs * dt_fs / 2
                mass = masses[:, None]
                sigma = (mass * ACCEL * kt * -math.expm1(-2 * rate)).sqrt()
                p = p + math.expm1(-rate) * (p - mass * velocity) + sigma * noise(p)
            return field, p

        z, momenta = bath(z, positions, momenta)
        z, positions, momenta = self.integrator.step(
            z, positions, momenta, masses, dt_fs, wrap_positions=wrap_positions
        )
        z, momenta = bath(z, positions, momenta)
        return z, positions, momenta
