"""Periodic nonlocal helium-4 oracle in Å, fs, eV and amu.

The order parameter is a number-density amplitude. In a 2D slab it is
integrated through the slab in the sense |psi_2D|² = Lz |psi_3D|².
Particle momenta are M v (amu Å/fs), hence a force kick includes ACCEL.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import torch
from torch import Tensor

from ..units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from ..units import KB_EV_PER_K

HBAR_EV_FS = 0.6582119569
HE4_MASS_AMU = 4.002602
KINETIC_EV_A2 = HBAR_EV_FS**2 * ACCEL / (2 * HE4_MASS_AMU)
ANGSTROM_PER_FS_TO_M_S = 1e5
RHO0 = 0.021836


def density_kernel(k: Tensor | float, rho0: float = RHO0) -> Tensor:
    """Calibrated radial K(k) in eV Å^d, with k in inverse Å.

    The three amplitudes (in K for rho0*K/kB) and two shell centers solve
    five constraints at fixed widths. At k=0 set rho0*K = m4*c_s²/ACCEL
    for c_s = 238 m/s. At (k,E/kB) = (1.1,13.8) and (1.93,8.65), impose
    2*rho0*K = E²/epsilon - epsilon and d(E²)/dk = 0. Mirrored Gaussians
    give a smooth even function through k=0 with a free-particle tail.
    For k <= 0.5 the central Gaussian dominates the negative shell. Above
    0.5 even epsilon alone exceeds twice the negative shell contribution
    (the minimum ratio is > 1.14 near 1.98 inverse Å). No clipping is used.
    """
    if not isinstance(k, Tensor):
        k = torch.as_tensor(k, dtype=torch.float64)

    def gaussian(x: Tensor, width: float) -> Tensor:
        return torch.exp(-0.5 * (x / width).square())

    def shell(center: float, width: float) -> Tensor:
        return gaussian(k - center, width) + gaussian(k + center, width)

    return (KB_EV_PER_K / rho0) * (
        26.352429429808424 * gaussian(k, 0.60)
        + 7.049778985991017 * shell(0.8183492291963493, 0.35)
        - 11.564351404341007 * shell(2.192797857928773, 0.46)
    )


def bogoliubov_energy(k: Tensor | float) -> Tensor:
    """Excitation energy hbar*omega in eV, evaluated from the actual kernel."""
    if not isinstance(k, Tensor):
        k = torch.as_tensor(k, dtype=torch.float64)
    epsilon = KINETIC_EV_A2 * k.square()
    return (epsilon * (epsilon + 2 * RHO0 * density_kernel(k))).sqrt()


def wavevectors(shape: Sequence[int], dx: float, *, dtype=torch.float64, device=None) -> Tensor:
    """Periodic reciprocal grid (*shape, d) in unshifted FFT order."""
    if len(shape) not in (2, 3) or any(n < 2 for n in shape):
        raise ValueError("Expected a 2D or 3D grid of at least two samples per axis")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Use float32 or float64 for the reciprocal grid")
    if not 0 < dx < math.inf:
        raise ValueError("dx must be finite and positive")
    axes = [torch.fft.fftfreq(n, d=dx, dtype=dtype, device=device) for n in shape]
    return 2 * math.pi * torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


def impurity_kernel(k: Tensor, dx: float, strength: float = 0.005, width: float = 1.0) -> Tensor:
    """Fourier coefficients for a periodic Gaussian of peak strength in eV.

    The continuum transform is divided by the voxel volume for the default
    inverse FFT normalization. Drop unpaired Nyquist planes so every translated
    mode has a conjugate partner even at arbitrary fractional coordinates.
    """
    if not 0 < width < math.inf:
        raise ValueError("Impurity width must be finite and positive")
    spectrum = strength * (math.sqrt(2 * math.pi) * width / dx) ** k.shape[-1]
    spectrum = spectrum * torch.exp(-0.5 * width**2 * k.square().sum(-1))
    for axis, n in enumerate(spectrum.shape):
        if n % 2 == 0:
            spectrum.select(axis, n // 2).zero_()
    return spectrum


def particle_velocity(positions: Tensor, momenta: Tensor, masses: Tensor, ndim: int) -> Tensor:
    """Convert M v in amu Å/fs to v in Å/fs, including the empty ensemble."""
    if positions.shape != (masses.numel(), ndim) or momenta.shape != positions.shape:
        raise ValueError("Expected one position and momentum vector per particle")
    # A host read of a scalar CUDA tensor would synchronize every time step
    # and prevent graph capture. Validate on the stream for fixed GPU masses.
    if masses.ndim != 1:
        raise ValueError("Expected a vector of positive masses")
    if masses.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async((masses > 0).all(), "Expected positive masses")
    elif not (masses > 0).all():
        raise ValueError("Expected a vector of positive masses")
    return momenta / masses[:, None]


def pair_energy_forces(
    positions: Tensor, box: Tensor, depth: float = 0.002, distance: float = 3.0
) -> tuple[Tensor, Tensor]:
    """Minimum-image double Gaussian with minimum -depth at r = distance.

    This illustrative impurity pair potential is finite even at coincidence.
    The two Gaussian terms represent short-range repulsion and attraction.
    """
    if not 0 < distance < math.inf:
        raise ValueError("Pair distance must be finite and positive")
    if len(positions) < 2:
        return 0 * positions.sum(), torch.zeros_like(positions)
    dr = positions[:, None] - positions[None, :]
    dr = dr - box * torch.round(dr / box)
    h = torch.exp(2 * (1 - dr.square().sum(-1) / distance**2))
    energy = torch.triu(depth * h * (h - 2), diagonal=1).sum()
    force = (8 * depth / distance**2) * ((h * (h - 1))[..., None] * dr).sum(1)
    return energy, force


class OTGPEOracle(torch.nn.Module):
    """Simplified Orsay–Trento functional on a fixed 2D or 3D periodic grid.

    The 2D slab thickness in Å scales the equilibrium density and couplings
    together to preserve the 3D bulk dispersion. The cubic coefficient g3
    (eV Å⁶) and impurity parameters (eV, Å) are configurable model choices.
    """

    def __init__(
        self,
        shape: Sequence[int],
        dx: float,
        *,
        slab_thickness: float = 1.0,
        g3: float = 2.0,
        impurity_strength: float = 0.005,
        impurity_width: float = 1.0,
        pair_depth: float = 0.002,
        pair_distance: float = 3.0,
        dtype=torch.float64,
        device=None,
    ):
        super().__init__()
        k = wavevectors(shape, dx, dtype=dtype, device=device)
        if not 0 < slab_thickness < math.inf or (len(shape) == 3 and slab_thickness != 1):
            raise ValueError("Only 2D grids admit a configurable positive slab thickness")
        if not 0 < pair_distance < math.inf:
            raise ValueError("Pair distance must be finite and positive")
        self.shape = tuple(shape)
        self.dx = dx
        self.dv = dx ** len(shape)
        self.rho0 = RHO0 * slab_thickness
        self.g3 = g3 / slab_thickness**2
        self.pair_depth = pair_depth
        self.pair_distance = pair_distance
        self.register_buffer("box", k.new_tensor(shape) * dx)
        self.register_buffer("k", k)
        self.register_buffer("kinetic", KINETIC_EV_A2 * k.square().sum(-1))
        self.register_buffer("kernel", density_kernel(k.norm(dim=-1), self.rho0))
        self.register_buffer("core", impurity_kernel(k, dx, impurity_strength, impurity_width))

    def _pairs(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        return pair_energy_forces(positions, self.box, self.pair_depth, self.pair_distance)

    def _spectrum(self, positions: Tensor) -> Tensor:
        if positions.ndim != 2 or positions.shape[-1] != len(self.shape):
            raise ValueError("Expected positions of shape (particles, dimensions)")
        return self.core[..., None] * torch.exp(-1j * (self.k @ positions.T))

    def impurity_potential(self, positions: Tensor) -> Tensor:
        """Total bandlimited potential at each voxel, in eV."""
        return torch.fft.ifftn(self._spectrum(positions).sum(-1)).real

    def _force(self, delta_hat: Tensor, spectrum: Tensor, positions: Tensor) -> Tensor:
        # F = Re sum_k i k rho_hat* V_hat times the discrete Parseval weight.
        # Using delta_rho is equivalent since k=0 carries no force.
        weight = -(delta_hat.conj()[..., None] * spectrum).imag
        field = weight.flatten(0, -2).T @ self.k.flatten(0, -2)
        return field * (self.dv / delta_hat.numel()) + self._pairs(positions)[1]

    def forces(self, psi: Tensor, positions: Tensor) -> Tensor:
        """Analytic field and pair forces on all impurities in eV/Å."""
        if psi.shape != self.shape:
            raise ValueError("Expected one field on the oracle grid")
        delta_hat = torch.fft.fftn(psi.abs().square() - self.rho0)
        return self._force(delta_hat, self._spectrum(positions), positions)

    def energy(self, psi: Tensor, positions: Tensor, momenta: Tensor, masses: Tensor) -> Tensor:
        """Total Hamiltonian in eV, with zero bulk chemical potential."""
        if psi.shape != self.shape:
            raise ValueError("Expected one field on the oracle grid")
        velocity = particle_velocity(positions, momenta, masses, len(self.shape))
        rho = psi.abs().square()
        delta = rho - self.rho0
        field = (
            self.kinetic * torch.fft.fftn(psi, norm="ortho").abs().square()
            + 0.5 * self.kernel * torch.fft.fftn(delta, norm="ortho").abs().square()
            + (self.g3 / 6) * delta**3
            + rho * self.impurity_potential(positions)
        )
        particle = (momenta * velocity).sum() / (2 * ACCEL) + self._pairs(positions)[0]
        return self.dv * field.sum() + particle

    def _chemical_potential(self, delta: Tensor, delta_hat: Tensor, potential: Tensor) -> Tensor:
        nonlocal_term = torch.fft.ifftn(self.kernel * delta_hat).real
        return nonlocal_term + (self.g3 / 2) * delta.square() + potential

    @staticmethod
    def _kinetic_step(psi: Tensor, increment: Tensor) -> Tensor:
        # Apply U as I + (U-I) to avoid repeatedly transforming the bulk
        # mode through a round trip FFT, especially on non-power-of-two grids.
        return psi + torch.fft.ifftn(increment * torch.fft.fftn(psi))

    def step(
        self,
        psi: Tensor,
        positions: Tensor,
        momenta: Tensor,
        masses: Tensor,
        dt_fs: float,
        *,
        wrap_positions: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Apply the exact kinetic–interaction–kinetic Strang subflows."""
        if psi.shape != self.shape:
            raise ValueError("Expected one field on the oracle grid")
        if not math.isfinite(dt_fs):
            raise ValueError("dt_fs must be finite")
        velocity = particle_velocity(positions, momenta, masses, len(self.shape))
        half = 0.5 * dt_fs
        increment = torch.expm1((-1j * half / HBAR_EV_FS) * self.kinetic)
        psi = self._kinetic_step(psi, increment)
        positions = positions + half * velocity

        delta = psi.abs().square() - self.rho0
        delta_hat = torch.fft.fftn(delta)
        potential = 0
        if len(positions):
            spectrum = self._spectrum(positions)
            potential = torch.fft.ifftn(spectrum.sum(-1)).real
            momenta = momenta + (dt_fs * ACCEL) * self._force(delta_hat, spectrum, positions)
        mu = self._chemical_potential(delta, delta_hat, potential)
        psi = psi * torch.exp((-1j * dt_fs / HBAR_EV_FS) * mu)

        psi = self._kinetic_step(psi, increment)
        positions = positions + half * momenta / masses[:, None]
        if wrap_positions:
            positions = positions.remainder(self.box)
        return psi, positions, momenta

    def imprint_vortices(
        self, vortices: Iterable[tuple[float, float, int]], *, core_radius: float = 1.0
    ) -> Tensor:
        """Bulk field with smooth cores at (x Å, y Å, charge ±1).

        In 3D the lines run parallel to z. Net-zero charge gives a periodic
        field. An isolated vortex can be imprinted locally but necessarily
        leaves a seam on a torus.
        """
        if not 0 < core_radius < math.inf:
            raise ValueError("core_radius must be finite and positive")
        nx, ny = self.shape[:2]
        lx, ly = nx * self.dx, ny * self.dx
        x, y = [
            torch.arange(n, dtype=self.k.dtype, device=self.k.device) * self.dx for n in (nx, ny)
        ]
        amplitude = self.k.new_full((nx, ny), math.sqrt(self.rho0))
        phase = torch.complex(torch.ones_like(amplitude), torch.zeros_like(amplitude))
        twist = 0.0
        # A row of periodic images has phase arg sin(pi*(x+i*y)/Lx).
        # Multiply rows in y until omitted pairs are below double precision.
        rows = math.ceil(6 * lx / ly)
        for x0, y0, sign in vortices:
            if sign not in (-1, 1):
                raise ValueError("Vortex charges must be +1 or -1")
            x0, y0 = x0 % lx, y0 % ly
            u = (math.pi / lx) * (x[:, None] - x0)
            v = y[None, :] - y0
            r = torch.hypot(lx * u.sin(), ly * torch.sin((math.pi / ly) * v)) / math.pi
            amplitude = amplitude * torch.tanh(r / core_radius)
            for j in range(-rows, rows + 1):
                # Divide sin(u+iw) by cosh(w) to avoid large image factors.
                t = torch.tanh((math.pi / lx) * (v + j * ly))
                row = u.sin() + 1j * sign * u.cos() * t
                phase = phase * row / row.abs().clamp_min(torch.finfo(row.real.dtype).tiny)
            twist += sign * x0 / lx
        # Cancel the phase picked up between y and y+Ly for a neutral array.
        twist -= round(twist)
        field = amplitude * phase * torch.exp((-2j * math.pi * twist / ly) * y)
        if len(self.shape) == 3:
            field = field[..., None].expand(self.shape).contiguous()
        return field

    @torch.no_grad()
    def relax_ground_state(
        self,
        positions: Tensor | None = None,
        *,
        psi: Tensor | None = None,
        vortices: Iterable[tuple[float, float, int]] = (),
        steps: int = 100,
        dt_fs: float = 2.0,
        particle_number: float | None = None,
    ) -> Tensor:
        """Normalized imaginary-time evolution at fixed impurity coordinates.

        With vortices, pin the imprinted phase while relaxing the amplitude.
        The default number is that of the supplied psi, or bulk filling.
        """
        if steps < 0 or not 0 < dt_fs < math.inf:
            raise ValueError("Expected nonnegative steps and a positive imaginary timestep")
        vortices = tuple(vortices)
        if particle_number is None:
            particle_number = self.rho0 * self.dv * math.prod(self.shape)
            if psi is not None:
                particle_number = self.dv * psi.abs().square().sum()
        if not 0 < particle_number < math.inf:
            raise ValueError("Particle number must be finite and positive")
        phase = None
        if psi is None or vortices:
            imprint = self.imprint_vortices(vortices)
            if vortices:
                phase = imprint / imprint.abs().clamp_min(torch.finfo(self.k.dtype).tiny)
            psi = imprint if psi is None else psi.abs() * imprint / math.sqrt(self.rho0)
        if psi.shape != self.shape or not psi.abs().any():
            raise ValueError("Expected a nonzero initial field on the oracle grid")

        def normalize(field: Tensor) -> Tensor:
            return field * (particle_number / (self.dv * field.abs().square().sum())).sqrt()

        potential = 0 if positions is None else self.impurity_potential(positions)
        half = torch.expm1((-0.5 * dt_fs / HBAR_EV_FS) * self.kinetic)
        psi = normalize(psi)
        for _ in range(steps):
            psi = self._kinetic_step(psi, half)
            delta = psi.abs().square() - self.rho0
            mu = self._chemical_potential(delta, torch.fft.fftn(delta), potential)
            psi = psi * torch.exp((-dt_fs / HBAR_EV_FS) * mu)
            psi = self._kinetic_step(psi, half)
            if phase is not None:
                psi = psi.abs() * phase
            psi = normalize(psi)
        return psi
