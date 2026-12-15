"""Trainable Hamiltonian on periodic, channel-last superfluid fields.

Positions are in Å and mechanical momenta are M v in amu Å/fs. Fields
are number amplitudes, so only field terms carry the quadrature weight dv.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from .autoencoder import subband_wavevectors
from .oracle_ot_gpe import (
    KINETIC_EV_A2,
    RHO0,
    density_kernel,
    impurity_kernel,
    pair_energy_forces,
    particle_velocity,
    wavevectors,
)


class LatentHamiltonian(nn.Module):
    """Hermitian dispersion and a real functional of channel densities.

    shape and dx describe the coarse mesh. Use the encoder's scale for
    folded fields or 1 for the single-band limit. In 2D, density is per
    unit area for a slab of the given thickness in Å. Optional dimensionless
    species weights have shape (particles, channels), one row per impurity.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        dx: float,
        *,
        scale: int = 1,
        init_mode: str = "calibrated",
        radial_shells: int = 28,
        slab_thickness: float = 1.0,
        g3: float = 2.0,
        impurity_strength: float = 0.005,
        impurity_width: float = 1.0,
        species_weights: Tensor | None = None,
        pair_depth: float = 0.002,
        pair_distance: float = 3.0,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        if init_mode not in ("calibrated", "uncalibrated"):
            raise ValueError("Expected calibrated or uncalibrated initialization")
        if init_mode == "uncalibrated" and (scale != 1 or radial_shells < 2):
            raise ValueError("Uncalibrated isotropic dynamics require scale=1 and >=2 shells")
        self.init_mode = init_mode
        if scale not in (1, 2, 4) or dtype not in (torch.float32, torch.float64):
            raise ValueError("Use scale 1, 2 or 4 and float32 or float64")
        if not 0 < slab_thickness < math.inf or (len(shape) == 3 and slab_thickness != 1):
            raise ValueError("slab_thickness must be positive and applies only in 2D")
        if not 0 < impurity_width < math.inf or not 0 < pair_distance < math.inf:
            raise ValueError("impurity_width and pair_distance must be finite and positive")
        self.shape = tuple(shape)
        self.dx = dx
        self.dims = tuple(range(len(shape)))
        self.channels = c = scale ** len(shape)
        self.dv = dx ** len(shape)
        self.rho0 = RHO0 * slab_thickness
        self.pair_depth = pair_depth
        self.pair_distance = pair_distance
        q = wavevectors(shape, dx, dtype=dtype, device=device)
        k = subband_wavevectors(shape, scale, dx, dtype=dtype, device=device)
        self.register_buffer("box", q.new_tensor(shape) * dx)
        self.register_buffer("q", q)
        self.register_buffer("k", k)
        self.register_buffer("kinetic", KINETIC_EV_A2 * k.square().sum(-1))
        radius = q.norm(dim=-1)
        if init_mode == "uncalibrated":
            # No calls to the calibrated kernel. Share radial weights across
            # directions, with extra centers for the corners of the FFT box.
            spacing = math.pi / (dx * (radial_shells - 1))
            count = math.ceil(math.sqrt(len(shape)) * (radial_shells - 1)) + 1
            centers = torch.arange(count, dtype=dtype, device=q.device) * spacing
            self.register_buffer("centers", centers)
            basis = self.radial_basis(radius)
            self.kinetic_weights = nn.Parameter(q.new_zeros(count))
            self.register_buffer("kernel", torch.full_like(radius, 0.03 / slab_thickness))
            self.register_buffer("core", impurity_kernel(q, dx, 0.001, 1.65))
            # Additive corrections can learn a narrower repulsive core.
            self.register_buffer("core_mask", (self.core != 0).to(q))
            g3 = 0.0
        else:
            # Real storage allows .float() / .double() without discarding Im A.
            self.coupling = nn.Parameter(q.new_zeros(*shape, c, c, 2))
            self.register_buffer("kernel", density_kernel(radius, self.rho0))
            self.register_buffer("core", impurity_kernel(q, dx, impurity_strength, impurity_width))
            centers = torch.linspace(0, math.pi / dx, 6, dtype=dtype, device=q.device)
            basis = torch.exp(-0.5 * ((radius[..., None] - centers) / centers[1]).square())
        if species_weights is not None:
            species_weights = torch.as_tensor(species_weights, dtype=dtype, device=q.device)
            if species_weights.ndim != 2 or species_weights.shape[1] != c:
                raise ValueError("species_weights must have shape (particles, channels)")
        self.register_buffer("species_weights", species_weights)

        # The reference state occupies the baseband alone.
        self.register_buffer("basis", basis)
        self.register_buffer("reference", q.new_zeros(c))
        self.reference[0] = self.rho0
        self.density_weights = nn.Parameter(q.new_zeros(len(centers), c, c))
        self.impurity_weights = nn.Parameter(q.new_zeros(len(centers), c))
        self.g3 = nn.Parameter(q.new_tensor(g3 / slab_thickness**2))

    def radial_basis(self, q: Tensor) -> Tensor:
        """Even, normalized Gaussian shells for scalar wave numbers in Å⁻¹."""
        x, c = q[..., None], self.centers
        width = 1.25 * c[1]
        b = torch.exp(-0.5 * ((x - c) / width).square())
        b = b + torch.exp(-0.5 * ((x + c) / width).square())
        return b / b.sum(-1, keepdim=True)

    def learned_bogoliubov_dispersion(self, q: Tensor | float) -> Tensor:
        """Return ℏω in eV for scalar radii, preserving NaN for unstable modes.

        The uncalibrated model is radial by construction. A freely trained
        anisotropic coupling or a folded multiband model has no scalar D(q).
        """
        q = torch.as_tensor(q, dtype=self.q.dtype, device=self.q.device)
        eps = KINETIC_EV_A2 * q.square()
        if self.init_mode == "uncalibrated":
            b = self.radial_basis(q)
            eps = eps * (1 + b @ self.kinetic_weights)
            kernel = self.kernel.flatten()[0] + b @ self.density_weights[:, 0, 0]
        else:
            if self.channels != 1 or self.coupling.detach().any():
                raise ValueError("Scalar dispersion requires an isotropic single-band model")
            c = torch.linspace(0, math.pi / self.dx, 6, dtype=q.dtype, device=q.device)
            b = torch.exp(-0.5 * ((q[..., None] - c) / c[1]).square())
            kernel = density_kernel(q, self.rho0) + b @ self.density_weights[:, 0, 0]
        return (eps * (eps + 2 * self.rho0 * kernel)).sqrt()

    def dispersion(self) -> Tensor:
        """D(q) in eV, including the exact fine-grid kinetic carriers."""
        if self.init_mode == "uncalibrated":
            d = self.kinetic[..., 0] * (1 + self.basis @ self.kinetic_weights)
            return torch.complex(d, torch.zeros_like(d))[..., None, None]
        a = torch.view_as_complex(self.coupling)
        return torch.diag_embed(self.kinetic) + (a + a.mH)

    def impurity_form(self) -> Tensor:
        correction = self.basis @ self.impurity_weights
        if self.init_mode == "uncalibrated":
            return self.core[..., None] + self.core_mask[..., None] * correction
        return self.core[..., None] * (1 + correction)

    def impurity_potential(self, positions: Tensor) -> Tensor:
        """Evaluate all channel potentials at continuous particle positions.

        The core has no self-conjugate Nyquist planes. The interaction is
        linear in V, so learned radial filters cannot alias powers of V
        into a position-dependent DC term on a uniform condensate.
        """
        phase = torch.exp(-1j * (self.q @ positions.T))
        if self.species_weights is None:
            structure = phase.sum(-1, keepdim=True)
        else:
            structure = phase @ self.species_weights.to(phase.dtype)
        form = self.impurity_form()
        return torch.fft.ifftn(form * structure, dim=self.dims).real

    def potential(self, rho: Tensor, positions: Tensor) -> Tensor:
        """U(rho, R) in eV. Neither phases nor particle momenta enter."""
        if rho.is_complex() or rho.shape != (*self.shape, self.channels):
            raise ValueError("rho must be a real (*shape, channels) tensor")
        if positions.ndim != 2 or positions.shape[1] != len(self.shape):
            raise ValueError("positions must have shape (particles, dimensions)")
        delta = rho - self.reference
        modes = torch.fft.fftn(delta, dim=self.dims, norm="ortho")
        # Parseval form of 1/2 ∫ δρ (K * δρ). Only symmetric weights
        # contribute to this real quadratic form.
        correction = self.basis @ self.density_weights.flatten(1)
        correction = correction.unflatten(-1, (self.channels, self.channels))
        convolved = (correction.to(modes.dtype) @ modes.unsqueeze(-1)).squeeze(-1)
        total = modes.sum(-1)
        quadratic = (self.kernel * (total.real.square() + total.imag.square())).sum()
        quadratic = quadratic + (modes.conj() * convolved).real.sum()
        local = self.g3 / 6 * delta.sum(-1).pow(3).sum()
        energy = self.dv * (0.5 * quadratic + local)
        if not len(positions):
            return energy + positions.sum()
        energy = energy + self.dv * (rho * self.impurity_potential(positions)).sum()
        if len(positions) > 1:
            pair, _ = pair_energy_forces(positions, self.box, self.pair_depth, self.pair_distance)
            energy = energy + pair
        return energy

    def mu_and_force(self, rho: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Obtain both derivatives in one reverse pass, including in no_grad.

        Keep the graph for force matching and differentiable rollouts when
        gradients are enabled. Never change the caller's requires_grad flags.
        """
        training = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.enable_grad():
            if rho.is_inference():
                rho = rho.clone()
            if positions.is_inference():
                positions = positions.clone()
            if not rho.requires_grad:
                rho = rho.detach().requires_grad_()
            if not positions.requires_grad:
                positions = positions.detach().requires_grad_()
            energy = self.potential(rho, positions)
            drho, dr = torch.autograd.grad(energy, (rho, positions), create_graph=training)
        return drho / self.dv, -dr

    def energy(self, z: Tensor, positions: Tensor, momenta: Tensor, masses: Tensor) -> Tensor:
        """Total field and particle Hamiltonian in eV."""
        velocity = particle_velocity(positions, momenta, masses, len(self.shape))
        particles = (momenta * velocity).sum() / (2 * ACCEL)
        modes = torch.fft.fftn(z, dim=self.dims, norm="ortho")
        dz = (self.dispersion() @ modes.unsqueeze(-1)).squeeze(-1)
        field = self.dv * (modes.conj() * dz).real.sum()
        rho = z.real.square() + z.imag.square()
        return particles + field + self.potential(rho, positions)

    forward = energy
