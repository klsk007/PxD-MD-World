"""Explicit latent Strang flow and an unconstrained autoregressive control."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from ..units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from .hamiltonian import LatentHamiltonian
from .oracle_ot_gpe import HBAR_EV_FS, particle_velocity


def _unitary_increment(d: Tensor, time_fs: float) -> Tensor:
    """Compute exp(-i t D/ℏ) - I, once for both half steps."""
    factor = -1j * time_fs / HBAR_EV_FS
    if d.size(-1) == 1:
        return torch.expm1(factor * d)
    if d.requires_grad:
        # Derivatives of eigenvectors are undefined at repeated carrier
        # energies. Differentiate the entire matrix function during training.
        eye = torch.eye(d.size(-1), dtype=d.dtype, device=d.device)
        return torch.linalg.matrix_exp(factor * d) - eye
    energies, basis = torch.linalg.eigh(d)
    delta = torch.expm1(factor * energies)
    return (basis * delta.unsqueeze(-2)) @ basis.mH


class LatentTrajectory(NamedTuple):
    """States at times 0 through steps, including continuous particle paths."""

    z: Tensor
    positions: Tensor
    momenta: Tensor
    unwrapped_positions: Tensor


class UnitarySymplecticIntegrator(nn.Module):
    """Exact subflows of the separable latent Hamiltonian.

    Use torch.no_grad() for inference. Otherwise gradients propagate through
    both the unitary operator and the potential derivatives across steps.
    """

    def __init__(self, hamiltonian: LatentHamiltonian):
        super().__init__()
        self.hamiltonian = hamiltonian

    def kick(
        self, z: Tensor, positions: Tensor, momenta: Tensor, dt_fs: float
    ) -> tuple[Tensor, Tensor]:
        """The channel densities and R are constants of this subflow."""
        rho = z.real.square() + z.imag.square()
        mu, force = self.hamiltonian.mu_and_force(rho, positions)
        return z * torch.exp((-1j * dt_fs / HBAR_EV_FS) * mu), momenta + dt_fs * ACCEL * force

    def step(
        self,
        z: Tensor,
        positions: Tensor,
        momenta: Tensor,
        masses: Tensor,
        dt_fs: float,
        *,
        wrap_positions: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Advance (z, R, P=Mv) by signed dt_fs. Negative time inverts the map."""
        h = self.hamiltonian
        if not z.is_complex() or z.shape != (*h.shape, h.channels):
            raise ValueError("z must be a complex (*shape, channels) tensor")
        if not math.isfinite(dt_fs):
            raise ValueError("dt_fs must be finite")
        velocity = particle_velocity(positions, momenta, masses, len(h.shape))
        half = 0.5 * dt_fs
        delta = _unitary_increment(h.dispersion(), half)

        def kinetic(field: Tensor) -> Tensor:
            # Apply I + F^-1 (U-I) F. This avoids repeatedly round-tripping
            # the identity through two FFTs, without any norm correction.
            modes = torch.fft.fftn(field, dim=h.dims)
            change = (delta @ modes.unsqueeze(-1)).squeeze(-1)
            return field + torch.fft.ifftn(change, dim=h.dims)

        midpoint = positions + half * velocity
        z, momenta = self.kick(kinetic(z), midpoint, momenta, dt_fs)
        positions = midpoint + half * (momenta / masses[:, None])
        if wrap_positions:
            positions = positions.remainder(h.box)
        return kinetic(z), positions, momenta

    forward = step

    def rollout(
        self,
        z: Tensor,
        positions: Tensor,
        momenta: Tensor,
        masses: Tensor,
        dt_fs: float,
        steps: int,
        *,
        wrap_positions: bool = True,
    ) -> LatentTrajectory:
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        states = [(z, positions, momenta)]
        for _ in range(steps):
            states.append(self.step(*states[-1], masses, dt_fs, wrap_positions=False))
        fields, paths, momenta = (torch.stack(values) for values in zip(*states))
        wrapped = paths.remainder(self.hamiltonian.box) if wrap_positions else paths
        return LatentTrajectory(fields, wrapped, momenta, paths)


class DissipativeLatentBaseline(nn.Module):
    """Unconstrained real CNN residual on the same latent grid as the Strang map.

    Periodic particle features condition the rate on R and v. A separate
    real vector output predicts forces sampled at each particle. No norm,
    Hamiltonian or sign-of-damping constraint is applied to the predictions.
    """

    def __init__(self, hamiltonian: LatentHamiltonian, hidden: int = 32):
        super().__init__()
        h = hamiltonian
        self.ndim = d = len(h.shape)
        self.channels = c = h.channels
        self.register_buffer("box", h.box.clone())
        self.register_buffer("q", h.q.clone())
        self.register_buffer("core", h.core.clone())
        conv = nn.Conv2d if d == 2 else nn.Conv3d
        opts = dict(dtype=h.q.dtype, device=h.q.device)
        self.net = nn.Sequential(
            conv(2 * c + 1 + d, hidden, 3, padding=1, padding_mode="circular", **opts),
            nn.SiLU(),
            conv(hidden, hidden, 3, padding=1, padding_mode="circular", **opts),
            nn.SiLU(),
            conv(hidden, 2 * c + d, 1, **opts),
        )

    def step(
        self,
        z: Tensor,
        positions: Tensor,
        momenta: Tensor,
        masses: Tensor,
        dt_fs: float,
        *,
        wrap_positions: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Explicit residual update with rates in inverse ps and forces in meV/Å."""
        velocity = particle_velocity(positions, momenta, masses, self.ndim)
        features = torch.view_as_real(z.resolve_conj()).flatten(-2)
        if len(positions):
            phase = torch.exp(-1j * (self.q @ positions.T))
            kernels = torch.fft.ifftn(
                phase * self.core[..., None], dim=tuple(range(self.ndim))
            ).real
            kernels = kernels / kernels.sum(tuple(range(self.ndim))).clamp_min(1e-15)
            particles = torch.cat([kernels.sum(-1, keepdim=True), kernels @ (1000 * velocity)], -1)
        else:
            particles = features.new_zeros(*z.shape[:-1], 1 + self.ndim)
        x = torch.cat([features, particles], -1).movedim(-1, 0)
        rates = self.net(x.unsqueeze(0)).squeeze(0).movedim(0, -1)
        re, im, forces = rates.split([self.channels, self.channels, self.ndim], dim=-1)
        z = z + (dt_fs / 1000) * torch.complex(re, im)
        if len(positions):
            force = kernels.flatten(0, -2).T @ forces.flatten(0, -2)
            momenta = momenta + dt_fs * ACCEL * (force / 1000)
        positions = positions + dt_fs * velocity
        if wrap_positions:
            positions = positions.remainder(self.box)
        return z, positions, momenta

    forward = step

    def rollout_loss(
        self, targets: Tensor, positions: Tensor, momenta: Tensor, masses: Tensor, dt_fs: float
    ) -> Tensor:
        """Autoregressive complex MSE against a sequence including its initial field."""
        if len(targets) < 2:
            raise ValueError("Supply at least an initial field and one prediction target")
        z = targets[0]
        errors = []
        for target in targets[1:]:
            z, positions, momenta = self.step(z, positions, momenta, masses, dt_fs)
            errors.append((z - target).abs().square().mean())
        return torch.stack(errors).mean()
