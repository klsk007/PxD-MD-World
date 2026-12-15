"""Phase-equivariant Fourier folding, UV compression and vortex-sensitive loss."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _band_indices(coarse_shape: tuple[int, ...], scale: int, device) -> Tensor:
    """Fine FFT indices for each coarse FFT bin and Cartesian carrier."""
    if len(coarse_shape) not in (2, 3) or min(coarse_shape) <= 0 or scale < 1:
        raise ValueError("Expected a positive 2D or 3D grid and scale")
    counts = torch.tensor(coarse_shape, device=device)
    axes = [torch.arange(n, device=device) for n in coarse_shape]
    bins = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    signed = (bins + counts // 2) % counts - counts // 2
    carriers = torch.cartesian_prod(*[torch.arange(scale, device=device)] * len(axes))
    return (signed[..., None, :] + carriers * counts) % (scale * counts)


def subband_wavevectors(
    coarse_shape: tuple[int, ...],
    scale: int,
    dx: float,
    *,
    dtype: torch.dtype = torch.float64,
    device=None,
) -> Tensor:
    """Physical fine-grid k in Å⁻¹, ordered as (*coarse_shape, channels, d).

    Here dx is the **coarse** grid spacing in Å. Fold carriers in the same order
    as the encoder, wrapping into the first Brillouin zone of the fine grid.
    """
    if not 0 < dx < math.inf:
        raise ValueError("dx must be finite and positive")
    indices = _band_indices(coarse_shape, scale, device)
    counts = torch.tensor(coarse_shape, device=device)
    fine = scale * counts
    signed = (indices + fine // 2) % fine - fine // 2
    return (2 * math.pi / dx) * signed.to(dtype) / counts


def _density(field: Tensor) -> Tensor:
    return field.real.square() + field.imag.square()


class _ComplexResidual(nn.Module):
    """Local channel mixing plus a depthwise Fourier convolution, then a real gate."""

    def __init__(self, shape, channels, *, dtype, device):
        super().__init__()
        # Store real/imaginary pairs so module.float() and .double() cast both parts.
        opts = dict(dtype=dtype, device=device)
        self.local = nn.Parameter(
            torch.randn(channels, channels, 2, **opts) / (2 * channels) ** 0.5
        )
        self.spectral = nn.Parameter(0.1 * torch.randn(*shape, channels, 2, **opts))
        self.gate = nn.Sequential(
            nn.Linear(channels, channels, bias=False, **opts),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=False, **opts),
        )
        self.axes = tuple(range(-len(shape) - 1, -1))

    def _gate(self, h: Tensor) -> Tensor:
        return h * self.gate((_density(h) + 1e-16).sqrt())

    def forward(self, z: Tensor, *, adjoint: bool = False) -> Tensor:
        local = torch.view_as_complex(self.local)
        spectral = torch.view_as_complex(self.spectral)
        # The decoder reverses the order and uses the adjoint of each linear map.
        if adjoint:
            local, spectral = local.mH, spectral.conj()
        h = self._gate(z) if adjoint else z
        modes = torch.fft.fftn(h, dim=self.axes)
        mixed = h @ local + torch.fft.ifftn(modes * spectral, dim=self.axes)
        return z + (mixed if adjoint else self._gate(mixed))


class RotonAutoencoder(nn.Module):
    """Fold all s**d alias classes, with channel zero the hydrodynamic baseband.

    The fine field has shape (..., *shape). The latent field has shape
    (..., *coarse_shape, channels). Optional leading batch axes are independent.
    The Fourier front end alone (depth=0) is invertible and isometric in physical
    volume. The learned residual layers are tied between encoder and decoder.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        scale: int,
        *,
        depth: int = 2,
        project_norm: bool = True,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        super().__init__()
        if (
            scale not in (2, 4)
            or len(shape) not in (2, 3)
            or any(n <= 0 or n % scale for n in shape)
        ):
            raise ValueError("Expected a 2D or 3D grid divisible by scale (2 or 4)")
        if depth < 0 or dtype not in (torch.float32, torch.float64):
            raise ValueError("Expected nonnegative depth and float32 or float64 parameters")
        self.shape = tuple(shape)
        self.coarse_shape = tuple(n // scale for n in shape)
        self.scale = scale
        self.channels = scale ** len(shape)
        self.project_norm = project_norm
        self.axes = tuple(range(-len(shape), 0))
        self.latent_axes = tuple(range(-len(shape) - 1, -1))

        indices = _band_indices(self.coarse_shape, scale, device)
        strides = [math.prod(shape[i + 1 :]) for i in range(len(shape))]
        order = (indices * indices.new_tensor(strides)).sum(-1).flatten()
        self.register_buffer("order", order, persistent=False)
        self.register_buffer("inverse_order", order.argsort(), persistent=False)
        self.layers = nn.ModuleList(
            _ComplexResidual(self.coarse_shape, self.channels, dtype=dtype, device=device)
            for _ in range(depth)
        )

    def fold(self, psi: Tensor) -> Tensor:
        """Permute Fourier coefficients, retaining all frequencies above coarse Nyquist."""
        batch = psi.shape[: -len(self.shape)]
        if not psi.is_complex() or psi.shape[len(batch) :] != self.shape:
            raise ValueError("Expected a complex field on the fine grid")
        # Fourier-series normalization gives a plane wave the same amplitude
        # on either grid, incorporating sqrt(ΔV_fine / ΔV_lat) in the isometry.
        modes = torch.fft.fftn(psi, dim=self.axes, norm="forward").flatten(len(batch))
        bands = modes.index_select(-1, self.order).reshape(
            *batch, *self.coarse_shape, self.channels
        )
        return torch.fft.ifftn(bands, dim=self.latent_axes, norm="forward")

    def unfold(self, z: Tensor) -> Tensor:
        """Inverse of fold, also its volume-weighted adjoint."""
        batch = z.shape[: -len(self.shape) - 1]
        if not z.is_complex() or z.shape[len(batch) :] != (*self.coarse_shape, self.channels):
            raise ValueError("Expected a complex field on the coarse grid with channels last")
        bands = torch.fft.fftn(z, dim=self.latent_axes, norm="forward").flatten(len(batch))
        modes = bands.index_select(-1, self.inverse_order).reshape(*batch, *self.shape)
        return torch.fft.ifftn(modes, dim=self.axes, norm="forward")

    def _transform(self, z: Tensor, *, adjoint: bool) -> Tensor:
        reference = z
        for layer in reversed(self.layers) if adjoint else self.layers:
            z = layer(z, adjoint=adjoint)
        if self.project_norm and self.layers:
            dims = (*self.latent_axes, -1)
            target = _density(reference).sum(dim=dims, keepdim=True)
            number = _density(z).sum(dim=dims, keepdim=True)
            # Keep both the ratio and its derivative finite on the vacuum.
            zero = number == 0
            ratio = torch.where(zero, 1.0, target) / torch.where(zero, 1.0, number)
            z = torch.where(zero, reference, ratio.sqrt() * z)
        return z

    def encode(self, psi: Tensor) -> Tensor:
        return self._transform(self.fold(psi), adjoint=False)

    def decode(self, z: Tensor) -> Tensor:
        return self.unfold(self._transform(z, adjoint=True))

    def forward(self, psi: Tensor) -> tuple[Tensor, Tensor]:
        """Return the latent field and the reconstructed fine field."""
        z = self.encode(psi)
        return z, self.decode(z)


class _RadialResidual(nn.Module):
    """Bias-free complex spectral convolution of a modulus-gated field."""

    def __init__(self, *, dtype, device):
        super().__init__()
        # Small residuals keep the initial latent field close to the low-pass
        # wavefunction. Real pairs allow .float() and .double() without loss.
        self.weights = nn.Parameter(1e-3 * torch.randn(3, 2, dtype=dtype, device=device))
        self.slope = nn.Parameter(torch.tensor(16.0, dtype=dtype, device=device))

    def forward(self, field: Tensor, radius2: Tensor) -> Tensor:
        axes = tuple(range(-radius2.ndim, 0))
        # Nonlinearity before convolution creates new frequencies even when
        # the input is the band-limited interpolant on the fine grid.
        gated = field * torch.tanh(self.slope * _density(field))
        a, b, c = torch.view_as_complex(self.weights).unbind()
        kernel = a + radius2 * (b + c * radius2)
        return field + torch.fft.ifftn(kernel * torch.fft.fftn(gated, dim=axes), dim=axes)


class UVComplexAutoencoder(nn.Module):
    """Compress a complex field to one coarse channel, discarding UV modes.

    The fine and latent layouts are (..., *shape) and (..., *coarse_shape, 1).
    Use scale=1 in LatentHamiltonian, with dx_lat = scale_uv * dx_fine.
    Depth zero gives Fourier restriction/interpolation with norm projection.
    Each residual stack otherwise has independent trainable parameters.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        scale_uv: int = 3,
        *,
        depth: int = 2,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        super().__init__()
        if (
            not isinstance(scale_uv, int)
            or scale_uv < 2
            or len(shape) not in (2, 3)
            or any(n <= 0 or n % scale_uv for n in shape)
        ):
            raise ValueError("Expected a 2D or 3D grid divisible by scale_uv >= 2")
        if depth < 0 or dtype not in (torch.float32, torch.float64):
            raise ValueError("Expected nonnegative depth and float32 or float64 parameters")
        self.shape = tuple(shape)
        self.scale_uv = self.scale = scale_uv
        self.coarse_shape = tuple(n // scale_uv for n in shape)
        self.channels = 1
        self.axes = tuple(range(-len(shape), 0))

        # Gather both signs of every even-grid Nyquist plane, combining
        # each pair as (a+b)/sqrt(2). The adjoint splits it symmetrically.
        # This respects conjugate symmetry even at plane intersections.
        axes = [torch.arange(-(n // 2), n // 2 + 1, device=device) for n in self.coarse_shape]
        bins = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, -2)
        pairs = (2 * bins.abs() == bins.new_tensor(self.coarse_shape)).sum(-1)
        self.register_buffer("weights", 2.0 ** (-0.5 * pairs.to(dtype)), persistent=False)
        for grid, sizes in (("fine", self.shape), ("coarse", self.coarse_shape)):
            strides = [math.prod(sizes[i + 1 :]) for i in range(len(shape))]
            order = ((bins % bins.new_tensor(sizes)) * bins.new_tensor(strides)).sum(-1)
            self.register_buffer(grid + "_bins", order, persistent=False)
            freq = [torch.fft.fftfreq(n, dtype=dtype, device=device) for n in sizes]
            radius2 = sum(k.square() for k in torch.meshgrid(*freq, indexing="ij"))
            self.register_buffer(grid + "_radius2", radius2 * (4 / len(shape)), persistent=False)

        def stack():
            return nn.ModuleList(_RadialResidual(dtype=dtype, device=device) for _ in range(depth))

        self.encoder = stack()
        self.decoder = stack()
        self.super_resolution = stack()

    def _project(self, field: Tensor, source: Tensor) -> Tensor:
        # Equal means imply equal particle numbers on the same physical box.
        rho = _density(source)
        target = rho.mean(dim=self.axes, keepdim=True)
        actual = _density(field).mean(dim=self.axes, keepdim=True)
        # A purely UV input can have zero projection. In this degenerate
        # case keep only the number and phase of the first significant
        # sample, instead of normalizing roundoff or inventing a phase.
        vanished = actual <= torch.finfo(rho.dtype).eps * target
        first = (rho > 0.5 * target).flatten(self.axes[0]).byte().argmax(-1, keepdim=True)
        anchor = source.flatten(self.axes[0]).gather(-1, first).reshape_as(target)
        field = torch.where(vanished, anchor, field)
        actual = torch.where(vanished, _density(anchor), actual)
        vacuum = target == 0
        ratio = torch.where(vacuum, 1.0, target) / torch.where(vacuum, 1.0, actual)
        return field * ratio.sqrt()

    def encode(self, psi: Tensor) -> Tensor:
        batch = psi.shape[: self.axes[0]]
        if not psi.is_complex() or psi.shape[len(batch) :] != self.shape:
            raise ValueError("Expected a complex field on the fine grid")
        # Fourier-series normalization preserves plane-wave amplitude.
        modes = torch.fft.fftn(psi, dim=self.axes, norm="forward").flatten(len(batch))
        crop = modes.index_select(-1, self.fine_bins) * self.weights
        bands = crop.new_zeros((*batch, math.prod(self.coarse_shape)))
        bands.index_add_(-1, self.coarse_bins, crop)
        field = torch.fft.ifftn(
            bands.reshape(*batch, *self.coarse_shape), dim=self.axes, norm="forward"
        )
        for layer in self.encoder:
            field = layer(field, self.coarse_radius2)
        return self._project(field, psi).unsqueeze(-1)

    def decode(self, z: Tensor) -> Tensor:
        batch = z.shape[: self.axes[0] - 1]
        if not z.is_complex() or z.shape[len(batch) :] != (*self.coarse_shape, 1):
            raise ValueError("Expected a complex field with one channel on the coarse grid")
        field = z[..., 0]
        for layer in self.decoder:
            field = layer(field, self.coarse_radius2)
        bands = torch.fft.fftn(field, dim=self.axes, norm="forward").flatten(len(batch))
        crop = bands.index_select(-1, self.coarse_bins) * self.weights
        modes = crop.new_zeros((*batch, math.prod(self.shape)))
        modes.index_copy_(-1, self.fine_bins, crop)
        field = torch.fft.ifftn(modes.reshape(*batch, *self.shape), dim=self.axes, norm="forward")
        for layer in self.super_resolution:
            field = layer(field, self.fine_radius2)
        return self._project(field, z[..., 0])

    def forward(self, psi: Tensor) -> tuple[Tensor, Tensor]:
        z = self.encode(psi)
        return z, self.decode(z)


def _gradient(psi: Tensor, dx: float) -> Tensor:
    if not psi.is_complex() or psi.ndim not in (2, 3) or not 0 < dx < math.inf:
        raise ValueError("Expected one complex 2D or 3D field and positive finite spacing")
    frequencies = []
    for n in psi.shape:
        freq = torch.fft.fftfreq(n, dx, dtype=psi.real.dtype, device=psi.device)
        if n % 2 == 0:
            # The real interpolant's Nyquist cosine has zero derivative at the nodes.
            freq[n // 2] = 0
        frequencies.append(freq)
    k = 2 * math.pi * torch.stack(torch.meshgrid(*frequencies, indexing="ij"), dim=-1)
    return torch.fft.ifftn(1j * k * torch.fft.fftn(psi)[..., None], dim=tuple(range(psi.ndim)))


def _vorticity(grad: Tensor) -> Tensor:
    if grad.size(-1) == 2:
        return (grad[..., 0].conj() * grad[..., 1]).imag
    return torch.linalg.cross(grad.real, grad.imag)


def mass_current(psi: Tensor, dx: float) -> Tensor:
    """Im(ψ* ∇ψ) on a periodic fine grid, Cartesian components last."""
    return (psi.conj()[..., None] * _gradient(psi, dx)).imag


def pseudo_vorticity(psi: Tensor, dx: float) -> Tensor:
    """Polynomial ∇Re(ψ) × ∇Im(ψ), a scalar in 2D or a vector in 3D."""
    return _vorticity(_gradient(psi, dx))


def plaquette_winding(psi: Tensor, axes: tuple[int, int] = (0, 1)) -> Tensor:
    """Integer circulation around each positive oriented plaquette, for diagnostics only."""
    a, b = axes
    da = torch.angle(psi.conj() * psi.roll(-1, a))
    db = torch.angle(psi.conj() * psi.roll(-1, b))
    loop = da + db.roll(-1, a) - da.roll(-1, b) - db
    return (loop / (2 * math.pi)).round().long()


def autoencoder_loss(
    psi: Tensor,
    psi_hat: Tensor,
    z: Tensor,
    dx: float,
    *,
    w_psi: float = 1.0,
    w_rho: float = 1.0,
    w_j: float = 1.0,
    w_omega: float = 1.0,
    w_iso: float = 1.0,
) -> Tensor:
    """Sum squared errors for one field with fine spacing dx, including number isometry."""
    if psi_hat.shape != psi.shape or z.ndim != psi.ndim + 1:
        raise ValueError("Expected matching fine fields and one channel-last latent field")
    grad = _gradient(psi, dx)
    grad_hat = _gradient(psi_hat, dx)
    dj = (psi.conj()[..., None] * grad - psi_hat.conj()[..., None] * grad_hat).imag
    domega = _vorticity(grad) - _vorticity(grad_hat)
    rho = _density(psi)
    fine_volume = dx**psi.ndim
    coarse_volume = fine_volume * psi.numel() / math.prod(z.shape[:-1])
    dn = _density(z).sum() * coarse_volume - rho.sum() * fine_volume
    return (
        w_psi * _density(psi - psi_hat).sum()
        + w_rho * (rho - _density(psi_hat)).square().sum()
        + w_j * dj.square().sum()
        + w_omega * domega.square().sum()
        + w_iso * dn.square()
    )
