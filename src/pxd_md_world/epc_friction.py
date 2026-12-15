"""Electronic friction at a fixed anchor and a finite electronic heat reservoir."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from pxd_epc.wannier_epw import E_CHARGE_C, HBAR_EV_S
from torch import Tensor

from ._wannier_friction import build_wannier_epc_friction, extract_fermi_dos_from_anchor
from .anchor import LatentMDAnchor, _force_hessian, _project_asr
from .units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from .units import KB_EV_PER_K


def _real(values, device=None) -> Tensor:
    """Preserve the source precision for roundoff checks and Python floats as doubles."""
    tensor = torch.as_tensor(values)
    if tensor.is_complex():
        raise ValueError("Friction inputs must be real")
    if not hasattr(values, "dtype") or tensor.dtype not in (torch.float32, torch.float64):
        tensor = torch.as_tensor(values, dtype=torch.float64)
    tensor = tensor.detach().to(device=device)
    if not torch.isfinite(tensor).all():
        raise ValueError("Friction inputs must be finite")
    return tensor


def _masses(values: Tensor) -> Tensor:
    masses = _real(values)
    if masses.ndim != 1 or not masses.numel() or (masses <= 0).any():
        raise ValueError("Expected a nonempty vector of finite positive atomic masses")
    return masses


def _basis(masses: Tensor) -> tuple[Tensor, Tensor]:
    """Separate the three exact null vectors before diagonalizing any rates."""
    axes = torch.eye(3, device=masses.device, dtype=torch.float64).repeat(len(masses), 1)
    translations = axes * masses.double().sqrt().repeat_interleave(3)[:, None]
    q = torch.linalg.qr(translations, mode="complete").Q
    return q[:, :3], q[:, 3:]


def _dos(anchor: LatentMDAnchor | None, dos_per_eV: float | None) -> float | None:
    if dos_per_eV is None and anchor is not None:
        if getattr(anchor.oracle.model, "dos_head", None) is not None:
            return extract_fermi_dos_from_anchor(anchor)
    return dos_per_eV


@dataclass(frozen=True)
class ElectronicFriction:
    """Cached Cartesian friction (amu/fs) and mass-weighted rates (1/fs).

    Use the builders or from_cartesian. Eigenvectors are columns in atom-major
    (x, y, z) order, orthonormal in mass-weighted coordinates. The DOS and
    Sommerfeld coefficient refer to the whole simulation cell.
    """

    masses: Tensor
    Lambda: Tensor
    Gamma: Tensor
    evals: Tensor
    evecs: Tensor
    dos_per_eV: float | None
    gamma_e_eV_per_K2: float | None
    metadata: dict

    @classmethod
    def _from_modes(cls, masses, translations, modes, rates, dos, metadata):
        if dos is not None:
            dos = float(dos)
            if not 0 <= dos < math.inf:
                raise ValueError("dos_per_eV must be finite and nonnegative")
        sommerfeld = None if dos is None else math.pi**2 / 3 * KB_EV_PER_K**2 * dos
        # Include translations in the cached basis with *exact* zero rates.
        values, order = rates.sort()
        vectors = torch.cat((translations, modes[:, order]), dim=1)
        values = torch.cat((rates.new_zeros(3), values))
        gamma = (vectors * values) @ vectors.T
        gamma = (gamma + gamma.T) * 0.5
        root = masses.double().sqrt().repeat_interleave(3)
        cart = gamma * torch.outer(root, root)
        cart, gamma, values = cart.to(masses), gamma.to(masses), values.to(masses)
        if not all(torch.isfinite(x).all() for x in (cart, gamma, values)):
            raise ValueError("Nonfinite electronic friction")
        return cls(
            masses.clone(), cart, gamma, values, vectors.to(masses), dos, sommerfeld, metadata
        )

    @classmethod
    def _from_matrix(cls, masses, gamma, dos, metadata, input_tol=0.0):
        translations, optical = _basis(masses)
        reduced = optical.T @ gamma @ optical
        values, vectors = torch.linalg.eigh((reduced + reduced.T) * 0.5)
        if values.numel():
            # A rank-deficient matrix may already contain roundoff at its
            # original precision, before the double-precision projection.
            tol = input_tol + 4 * torch.finfo(values.dtype).eps * len(gamma) * gamma.abs().amax()
            if values.min() < -tol:
                raise ValueError("Friction must be positive semidefinite")
            values = values.masked_fill(values <= tol, 0)
        return cls._from_modes(masses, translations, optical @ vectors, values, dos, metadata)

    @classmethod
    def from_cartesian(
        cls,
        masses: Tensor,
        matrix: Tensor,
        *,
        dos_per_eV: float | None = None,
        metadata: dict | None = None,
    ) -> ElectronicFriction:
        """Symmetrize a Cartesian Λ in amu/fs and enforce the acoustic sum rule."""
        masses = _masses(masses)
        cart = _real(matrix, masses.device)
        if cart.shape != (3 * len(masses),) * 2:
            raise ValueError("Expected a Cartesian friction matrix of shape (3N, 3N)")
        root = masses.double().sqrt().repeat_interleave(3)
        tol = 8 * torch.finfo(cart.dtype).eps * cart.double().abs().amax() / masses.min()
        gamma = _project_asr(cart.double()) / torch.outer(root, root)
        return cls._from_matrix(masses, gamma, dos_per_eV, dict(metadata or {}), tol)


class WannierEPCFriction(ElectronicFriction):
    """Fermi-surface friction from the full set of Cartesian Wannier vertices."""

    from_anchor = staticmethod(build_wannier_epc_friction)


def build_isotropic_friction(
    anchor_or_masses: LatentMDAnchor | Tensor,
    gamma_inv_fs: float | Tensor | None = None,
    *,
    dos_per_eV: float | None = None,
    G_ep_eV_per_fs_K: float | None = None,
    G_ep_W_per_m3_K: float | None = None,
    volume_A3: float | None = None,
) -> EmpiricalEPCFriction:
    """Project scalar, (N,) or symmetric PSD (N,3,3) rates onto internal motion.

    Alternatively supply G_ep per cell or per volume. The mean rate is
    G_ep / ((3N - 3) k_B), since rigid translations cannot exchange energy.
    An anchor supplies its volume and, when available, cached DOS features.
    """
    anchor = anchor_or_masses if isinstance(anchor_or_masses, LatentMDAnchor) else None
    masses = _masses(anchor.masses if anchor is not None else anchor_or_masses)
    n = len(masses)
    inputs = gamma_inv_fs, G_ep_eV_per_fs_K, G_ep_W_per_m3_K
    if sum(x is not None for x in inputs) != 1:
        raise ValueError("Supply exactly one of gamma_inv_fs, G_ep_eV_per_fs_K or G_ep_W_per_m3_K")
    metadata = {"provider": "empirical"}
    if G_ep_W_per_m3_K is not None:
        if volume_A3 is None and anchor is not None:
            volume_A3 = float(torch.linalg.det(anchor.cell.double()).abs())
        if volume_A3 is None or not 0 < volume_A3 < math.inf:
            raise ValueError("Volumetric G_ep requires a positive cell volume_A3 or anchor")
        # m³/Å³ × s/fs × eV/J
        G_ep_eV_per_fs_K = G_ep_W_per_m3_K * volume_A3 * 1e-45 / E_CHARGE_C
    if G_ep_eV_per_fs_K is not None:
        if n == 1:
            raise ValueError("G_ep requires at least one internal degree of freedom")
        metadata["G_ep_eV_per_fs_K"] = G_ep_eV_per_fs_K
        gamma_inv_fs = G_ep_eV_per_fs_K / ((3 * n - 3) * KB_EV_PER_K)

    raw = _real(gamma_inv_fs, masses.device)
    rates = raw.double()
    dos = _dos(anchor, dos_per_eV)
    if rates.ndim == 0 or rates.shape == (n,):
        if (rates < 0).any():
            raise ValueError("Friction rates must be nonnegative")
        if rates.ndim == 0:
            metadata["isotropic_rate_inv_fs"] = float(rates)
            translations, optical = _basis(masses)
            return EmpiricalEPCFriction._from_modes(
                masses, translations, optical, rates.expand(3 * n - 3), dos, metadata
            )
        return EmpiricalEPCFriction._from_matrix(
            masses, torch.diag(rates.repeat_interleave(3)), dos, metadata
        )
    if rates.shape != (n, 3, 3):
        raise ValueError("gamma_inv_fs must be scalar or have shape (N,) or (N,3,3)")
    tol = 8 * torch.finfo(raw.dtype).eps * rates.abs().amax(dim=(1, 2))
    if ((rates - rates.mT).abs().amax(dim=(1, 2)) > tol).any():
        raise ValueError("Per-atom rate tensors must be symmetric")
    rates = (rates + rates.mT) * 0.5
    if (torch.linalg.eigvalsh(rates)[:, 0] < -tol).any():
        raise ValueError("Per-atom rate tensors must be positive semidefinite")
    return EmpiricalEPCFriction._from_matrix(
        masses, torch.block_diag(*rates.unbind()), dos, metadata, tol.max()
    )


class EmpiricalEPCFriction(ElectronicFriction):
    """Atom-resolved rates or a bulk electron-phonon coupling."""

    from_rates = staticmethod(build_isotropic_friction)


@torch.inference_mode(False)
@torch.enable_grad()
def _optical_modes(anchor: LatentMDAnchor, optical: Tensor) -> tuple[Tensor, Tensor]:
    # The residual Hessian alone omits the relaxed multipole response.
    u = torch.zeros_like(anchor.tau, requires_grad=True)
    forces = anchor.evaluate(u, create_graph=True).forces
    hessian = _project_asr(_force_hessian(forces, u).double())
    cart = optical / anchor.masses.double().sqrt().repeat_interleave(3)[:, None]
    omega2, vectors = torch.linalg.eigh(ACCEL * (cart.T @ hessian @ cart))
    if omega2.numel():
        tol = torch.finfo(omega2.dtype).eps * len(hessian) * omega2.abs().amax()
        omega2 = omega2.masked_fill(omega2.abs() <= tol, 0)
    return omega2, optical @ vectors


def build_mode_friction(
    anchor: LatentMDAnchor,
    linewidths_inv_fs: Tensor | None = None,
    *,
    lambda_modes: Tensor | None = None,
    dos_per_eV: float | None = None,
) -> ModeProjectedEPCFriction:
    """Map 3N−3 internal or 3N full mode data ordered by increasing ω².

    In the full vector the three translations follow any imaginary modes.
    For dimensionless lambda_modes, use phonon energies ħω in eV and divide
    the energy linewidth by ħ to get a rate. Only real, positive frequencies
    contribute to this conversion. Direct linewidths are already in fs⁻¹.
    """
    if (linewidths_inv_fs is None) == (lambda_modes is None):
        raise ValueError("Supply exactly one of linewidths_inv_fs and lambda_modes")
    masses = _masses(anchor.masses)
    data = _real(lambda_modes if linewidths_inv_fs is None else linewidths_inv_fs, masses.device)
    data = data.double()
    size = 3 * len(masses)
    if data.shape not in ((size,), (size - 3,)) or (data < 0).any():
        raise ValueError("Expected 3N or 3N-3 nonnegative mode values")
    dos = _dos(anchor, dos_per_eV)
    if lambda_modes is not None and (dos is None or not 0 < dos < math.inf):
        raise ValueError("lambda_modes requires positive dos_per_eV or a DOS head")
    translations, optical = _basis(masses)
    omega2, modes = _optical_modes(anchor, optical)
    if len(data) == size:
        start = int((omega2 < 0).sum())
        data = torch.cat((data[:start], data[start + 3 :]))
    rates = data
    if lambda_modes is not None:
        rates = 2 * math.pi * data * (HBAR_EV_S * 1e15) * omega2.clamp_min(0) * dos
    return ModeProjectedEPCFriction._from_modes(
        masses,
        translations,
        modes,
        rates,
        dos,
        {"provider": "mode", "omega_sq_inv_fs2": omega2, "linewidths_inv_fs": rates},
    )


class ModeProjectedEPCFriction(ElectronicFriction):
    """Linewidths on the full anchored potential's normal modes."""

    from_anchor = staticmethod(build_mode_friction)


@dataclass(frozen=True)
class TTMConfig:
    """Finite electronic reservoir with per-cell capacities and Gaussian pulse.

    By default an overdraft raises. With depletion_policy="reject", a proposed
    O-step that would exhaust the bath is a self-transition of the velocities.
    The pulse still deposits its full energy. This finite-cell boundary changes
    the transition kernel, so check the rejection count before interpreting rates.
    """

    initial_temperature_K: float = 300.0
    heat_capacity_model: Literal["sommerfeld", "constant"] = "sommerfeld"
    gamma_e_eV_per_K2: float | None = None
    heat_capacity_eV_per_K: float | None = None
    laser_energy_eV: float = 0.0
    laser_t0_fs: float = 0.0
    laser_sigma_fs: float = 1.0
    depletion_policy: Literal["error", "reject"] = "error"

    def __post_init__(self):
        if self.depletion_policy not in ("error", "reject"):
            raise ValueError("Expected depletion_policy='error' or 'reject'")
        if not 0 < self.initial_temperature_K < math.inf:
            raise ValueError("initial_temperature_K must be finite and positive")
        if self.heat_capacity_model == "constant":
            if self.heat_capacity_eV_per_K is None or self.gamma_e_eV_per_K2 is not None:
                raise ValueError("Constant heat capacity requires only heat_capacity_eV_per_K")
        elif self.heat_capacity_model == "sommerfeld":
            if self.heat_capacity_eV_per_K is not None:
                raise ValueError("Use gamma_e_eV_per_K2 for Sommerfeld heat capacity")
        else:
            raise ValueError("heat_capacity_model must be 'sommerfeld' or 'constant'")
        for value in (self.heat_capacity_eV_per_K, self.gamma_e_eV_per_K2):
            if value is not None and not 0 < value < math.inf:
                raise ValueError("Heat capacity coefficients must be finite and positive")
        if not 0 <= self.laser_energy_eV < math.inf or not math.isfinite(self.laser_t0_fs):
            raise ValueError("Expected nonnegative laser_energy_eV and finite pulse parameters")
        if not 0 < self.laser_sigma_fs < math.inf:
            raise ValueError("laser_sigma_fs must be finite and positive")

    def _gamma(self, friction: ElectronicFriction) -> float:
        gamma = self.gamma_e_eV_per_K2 or friction.gamma_e_eV_per_K2
        if gamma is None or not 0 < gamma < math.inf:
            raise ValueError("Sommerfeld TTM requires gamma_e_eV_per_K2 or a positive DOS")
        return gamma

    def initial_energy_eV(self, friction: ElectronicFriction) -> float:
        """Electronic energy measured from the zero-temperature state."""
        if self.heat_capacity_model == "constant":
            return self.heat_capacity_eV_per_K * self.initial_temperature_K
        return 0.5 * self._gamma(friction) * self.initial_temperature_K**2

    def temperature_K(self, energy_eV: Tensor, friction: ElectronicFriction) -> Tensor:
        """Invert the heat-capacity integral without silently adding energy."""
        if not ((energy_eV > 0) & torch.isfinite(energy_eV)).all():
            raise FloatingPointError(
                "Nonpositive or nonfinite electronic energy in TTM. Check the heat capacity "
                "and reduce dt_fs if a single O-step exhausts the reservoir."
            )
        if self.heat_capacity_model == "constant":
            return energy_eV / self.heat_capacity_eV_per_K
        return (2 * energy_eV / self._gamma(friction)).sqrt()

    def laser_deposition_eV(self, start_fs: float, end_fs: float) -> float:
        """Integral of the normalized Gaussian over this time interval."""
        if self.laser_energy_eV == 0:
            return 0.0
        width = math.sqrt(2) * self.laser_sigma_fs
        a, b = (start_fs - self.laser_t0_fs) / width, (end_fs - self.laser_t0_fs) / width
        return 0.5 * self.laser_energy_eV * (math.erf(b) - math.erf(a))
