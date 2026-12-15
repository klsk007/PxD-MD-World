"""Conservative, O(3)-invariant anharmonic corrections to the anchored potential."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import torch
from pxd_epc.flow_epc import GROUPS, NATURAL_GROUP_FOR_ELL, angular_slice, project_channels
from pxd_trans_jepa.alignment import strain_to_irreps
from pxd_trans_jepa.intent_operator import INTACTCoupler
from torch import Tensor, nn

from .units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from .units import KB_EV_PER_K

if TYPE_CHECKING:
    from .anchor import LatentMDAnchor
    from .repulsion import ShortRangeRepulsion


def _pack(s: Tensor, v: Tensor, q: Tensor) -> Tensor:
    """Channel-major 0e + 1o + 2e layout expected by INTACTCoupler."""
    return torch.cat((s, v.flatten(1), q.flatten(1)), dim=1)


def _multipoles(h: Tensor, delta: Tensor, ell: int) -> Tensor:
    channels, _, _, sl = GROUPS[NATURAL_GROUP_FOR_ELL[ell]]
    block = h[:, sl].reshape(len(h), channels, 2 * ell + 1)
    return torch.cat((block, delta[:, :, angular_slice(ell)]), dim=1)


class EquivariantAnharmonicResidual(nn.Module):
    """Predict a scalar energy in eV from the two ends of each directed bond.

    Give the module the same dtype, device and cutoff (Å) as the oracle. Inputs
    are Cartesian displacements and live periodic vectors, PxD's cyclic h_1
    and multipole shift, invariant s_1 and the fixed (2, E) edge indices.
    The learned coefficients multiply cubic and quartic relative displacements.
    Thus even after fitting, the correction preserves the energy, force and
    Hessian at the reference geometry.
    """

    def __init__(self, channels: int = 32, cutoff: float = 4.0):
        super().__init__()
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        if not 0 < cutoff < math.inf:
            raise ValueError("cutoff must be finite and positive")
        self.cutoff = cutoff
        c = self.channels = channels
        self.scalar = nn.Sequential(nn.Linear(64 + 3 + 18, c), nn.SiLU(), nn.Linear(c, c))
        self.polar = nn.Linear(20 + 3, c, bias=False)
        self.shear = nn.Linear(16 + 3, c, bias=False)
        self.radial = nn.Sequential(nn.Linear(1, c), nn.SiLU(), nn.Linear(c, 3 * c))
        self.coupler = INTACTCoupler(c)
        self.readout = nn.Linear(3 * c, 3, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(
        self,
        u: Tensor,
        h_1_ref: Tensor,
        s_1_ref: Tensor,
        delta_coeff: Tensor,
        edge_index: Tensor,
        edge_vec_live: Tensor,
    ) -> Tensor:
        powers = [delta_coeff[:, :, angular_slice(ell)].square().sum(-1) for ell in range(1, 7)]
        s = self.scalar(torch.cat((s_1_ref, delta_coeff[:, :, 0], *powers), dim=1))
        v = project_channels(self.polar, _multipoles(h_1_ref, delta_coeff, 1))
        q = project_channels(self.shear, _multipoles(h_1_ref, delta_coeff, 2))

        # Couple the central site to the neighbor dressed by live Y_1 and Y_2.
        # All angular products, including history, use PxD's (y,z,x) frame.
        i, j = edge_index
        d = (u[j] - u[i])[:, [1, 2, 0]]
        r = (edge_vec_live.square().sum(-1, keepdim=True) + 1e-16).sqrt()
        axis = edge_vec_live[:, [1, 2, 0]] / r
        y2 = math.sqrt(1.5) * strain_to_irreps(axis[:, :, None] * axis[:, None, :])[:, 1:]
        t = (r / self.cutoff).clamp(max=1)
        w0, w1, w2 = self.radial(t).chunk(3, dim=1)
        neighbor = _pack(
            s[j] + w0,
            v[j] + w1[..., None] * axis[:, None],
            q[j] + w2[..., None] * y2[:, None],
        )
        h, polar, shear = self.coupler(_pack(s, v, q)[i], neighbor, d)
        invariants = torch.cat(
            (h, (polar * axis[:, None]).sum(-1), (shear * y2[:, None]).sum(-1)), dim=1
        )
        longitudinal = (d * axis).sum(-1)
        d2 = d.square().sum(-1)
        basis = torch.stack((longitudinal**3, longitudinal * d2, d2.square()), dim=1)
        envelope = (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())
        return 0.5 * (envelope * self.readout(invariants) * basis).sum()


class TrainingHistory(list[float]):
    """Pre-update losses for compatibility, plus diagnostics including the final epoch.

    RMSE units are eV/atom, eV/Å per force component, Å and Å/fs. The indices
    refer to the input frames (train followed by validation for explicit splits).
    best_epoch indexes metrics, with 0 denoting the initial parameters. Stage 2
    uses the requested number of updates without training-loss selection.
    """

    def __init__(self):
        super().__init__()
        self.metrics: list[dict[str, float]] = []
        self.train_indices: list[int] = []
        self.val_indices: list[int] = []
        self.best_epoch: int | None = None


@torch.inference_mode(False)
@torch.enable_grad()
def sample_thermal_and_ood_displacements(
    anchor: LatentMDAnchor,
    n_frames: int = 256,
    *,
    temperatures_K: Sequence[float] = (150.0, 300.0, 600.0),
    seed: int = 0,
    hessian: Tensor | None = None,
    ood_fraction: float = 0.25,
    amplification: float = 1.8,
    compression_ratio: float = 0.82,
) -> Tensor:
    """Seeded, zero-COM displacements in Å, cycling through temperatures.

    Supply a full Cartesian Hessian (eV/Å²), or differentiate the anchored force.
    Positive spectra give classical harmonic draws. For an unstable test system
    regularize soft modes to at least 1 eV/Å² per Cartesian mode displacement.
    The last OOD fraction consists of amplified draws and first-shell pairs
    compressed to compression_ratio times their periodic reference distance.
    """
    from .anchor import _force_hessian

    if type(n_frames) is not int or n_frames < 1 or len(anchor.tau) < 2:
        raise ValueError("Sampling requires positive n_frames and at least two atoms")
    if not len(temperatures_K) or not all(0 < t < math.inf for t in temperatures_K):
        raise ValueError("temperatures_K must be nonempty, positive and finite")
    if not (0 <= ood_fraction < 1 and 1 < amplification < math.inf and 0 < compression_ratio < 1):
        raise ValueError("Invalid OOD fraction, amplification or compression ratio")
    n_ood = min(n_frames - 1, round(n_frames * ood_fraction))
    n_compressed = (n_ood + 1) // 2
    n_thermal = n_frames - n_ood

    if hessian is None:
        u = torch.zeros_like(anchor.tau, requires_grad=True)
        hessian = _force_hessian(anchor.evaluate(u, create_graph=True).forces, u)
    device = anchor.tau.device
    dim = anchor.tau.numel()
    hessian = torch.as_tensor(hessian, device=device, dtype=torch.float64).detach()
    if hessian.shape != (dim, dim) or not torch.isfinite(hessian).all():
        raise ValueError("Expected a finite Cartesian (3N, 3N) Hessian")
    # Eliminate only the three acoustic translations. Projection of Cartesian
    # Gaussian noise also removes dependence on eigenvector signs and rotations.
    mass = anchor.masses.double()[:, None]
    sqrt_m = mass.sqrt().repeat_interleave(3, dim=0)
    translations = torch.eye(3, device=device, dtype=hessian.dtype).repeat(len(mass), 1)
    basis = torch.linalg.qr(sqrt_m * translations, mode="complete").Q[:, 3:]
    cart = basis / sqrt_m
    values, modes = torch.linalg.eigh(cart.T @ ((hessian + hessian.T) / 2) @ cart)
    vectors = cart @ modes
    if (values <= 0).any():
        values = values.maximum(vectors.square().sum(dim=0))
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(n_frames, dim, device=device, dtype=hessian.dtype, generator=generator)
    temperature = mass.new_tensor(temperatures_K)[
        torch.arange(n_frames, device=device) % len(temperatures_K)
    ]
    amplitude = (noise @ (sqrt_m * vectors)) * (temperature[:, None] * KB_EV_PER_K / values).sqrt()
    frames = (amplitude @ vectors.T).reshape(n_frames, len(mass), 3)

    if n_compressed:
        i, j = anchor.edge_index
        lengths = anchor.reference.edge_vec.norm(dim=1)
        if not (i != j).any():
            raise ValueError("No distinct-atom neighbor pair within the cutoff to compress")
        nearest = lengths[i != j].min()
        candidates = torch.where((i != j) & (lengths <= 1.1 * nearest))[0]
        chosen = candidates[
            torch.randint(len(candidates), (n_compressed,), device=device, generator=generator)
        ]
        a, b = i[chosen], j[chosen]
        # Apply a bounded thermal background, then set the selected periodic
        # vector exactly. The final uniform COM shift preserves this separation.
        compressed = frames[-n_compressed:]
        compressed.mul_(0.25)
        row = torch.arange(n_compressed, device=device)
        delta = (compression_ratio - 1) * anchor.reference.edge_vec[chosen].double() - (
            compressed[row, b] - compressed[row, a]
        )
        compressed[row, b] += delta / 2
        compressed[row, a] -= delta / 2
        amplified = frames[n_thermal:-n_compressed]
        amplified.mul_(amplification)
    return (frames - (frames * mass).sum(1, keepdim=True) / mass.sum()).to(anchor.tau)


def _frames(data: Tensor, anchor: LatentMDAnchor) -> Tensor:
    frames = data.detach().to(anchor.tau)
    if frames.ndim != 3 or frames.shape[1:] != anchor.tau.shape or not len(frames):
        raise ValueError("Expected a nonempty (frames, N, 3) tensor")
    if not torch.isfinite(frames).all():
        raise ValueError("All frames must be finite")
    return frames


def _trainable(
    residual: nn.Module, anchor: LatentMDAnchor, epochs: int, lr: float, weights: Sequence[float]
) -> list[nn.Parameter]:
    if type(epochs) is not int or epochs < 1 or not 0 < lr < math.inf:
        raise ValueError("epochs and lr must be positive and finite")
    if not (all(w >= 0 for w in weights) and 0 < sum(weights) < math.inf):
        raise ValueError("Loss weights must be finite, nonnegative and not all zero")
    parameters = [p for p in residual.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("The residual has no trainable parameters")
    if any(
        p.dtype != anchor.tau.dtype or p.device != anchor.tau.device for p in residual.parameters()
    ):
        raise ValueError("Use residual.to(anchor.tau) to match the oracle's dtype and device")
    return parameters


def _label(anchor: LatentMDAnchor, u: Tensor) -> tuple[Tensor, Tensor]:
    state = anchor.oracle.extract_state(anchor.reference.graph_at(anchor.tau + u))
    return state.energy.detach(), state.forces.detach()


def _ef_errors(energy: Tensor, forces: Tensor, target_e: Tensor, target_f: Tensor) -> Tensor:
    return torch.stack(
        (((energy - target_e) / len(forces)).square(), (forces - target_f).square().mean())
    )


@torch.inference_mode(False)
@torch.enable_grad()
def train_anharmonic_residual(
    residual: EquivariantAnharmonicResidual,
    anchor: LatentMDAnchor,
    displacements: Tensor,
    *,
    epochs: int = 20,
    lr: float = 1e-3,
    energy_weight: float = 1.0,
    force_weight: float = 1.0,
    val_fraction: float = 0.2,
    val_displacements: Tensor | None = None,
    seed: int = 0,
    batch_size: int | None = None,
    repulsion: ShortRangeRepulsion | None = None,
) -> TrainingHistory:
    """Fit by Adam and restore the minimum validation-loss checkpoint in place.

    Label each geometry once. Split by seeded permutation, or supply a separate
    validation set. Both RMSEs and both losses refer to identical weights at
    each epoch, including when using minibatches. Defaults to full-batch Adam.
    """
    parameters = _trainable(residual, anchor, epochs, lr, (energy_weight, force_weight))
    frames = _frames(displacements, anchor)
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")
    history = TrainingHistory()
    generator = torch.Generator().manual_seed(seed)
    if val_displacements is None:
        if not 0 < val_fraction < 1 or len(frames) < 2:
            raise ValueError(
                "Need at least two frames and 0 < val_fraction < 1, or val_displacements"
            )
        n_val = min(len(frames) - 1, max(1, round(val_fraction * len(frames))))
        permutation = torch.randperm(len(frames), generator=generator).tolist()
        history.train_indices, history.val_indices = permutation[:-n_val], permutation[-n_val:]
    else:
        history.train_indices = list(range(len(frames)))
        frames = torch.cat((frames, _frames(val_displacements, anchor)))
        history.val_indices = list(range(len(history.train_indices), len(frames)))
    train, val = history.train_indices, history.val_indices
    _, groups = torch.unique(anchor.tau + frames, dim=0, return_inverse=True)
    if torch.isin(groups[train], groups[val]).any():
        raise ValueError("Training and validation frames must be disjoint")

    targets = [_label(anchor, u) for u in frames]
    optimizer = torch.optim.Adam(parameters, lr=lr)
    weights = frames.new_tensor([energy_weight, force_weight])
    seeds = [anchor.delta_coeff_ref] * len(frames)

    def evaluate(indices: list[int], backward: bool) -> Tensor:
        errors = []
        for k in indices:
            pred = anchor.evaluate(
                frames[k], seeds[k], residual=residual, repulsion=repulsion, create_graph=backward
            )
            # The head cannot change the SCF optimum. Cache roots across epochs.
            seeds[k] = pred.delta_coeff.detach()
            error = _ef_errors(pred.energy, pred.forces, *targets[k])
            if backward:
                ((error @ weights) / len(indices)).backward(inputs=parameters)
            errors.append(error.detach())
        result = torch.stack(errors).mean(0)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite residual loss")
        return result

    size = batch_size or len(train)
    best = math.inf
    for epoch in range(epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        train_error = evaluate(train, epoch < epochs and size >= len(train))
        val_error = evaluate(val, False)
        metrics = {"epoch": epoch}
        for label, error in (("train", train_error), ("val", val_error)):
            metrics[label + "_loss"] = float(error @ weights)
            metrics[label + "_energy_rmse"], metrics[label + "_force_rmse"] = error.sqrt().tolist()
        history.metrics.append(metrics)
        if metrics["val_loss"] < best:
            best, history.best_epoch = metrics["val_loss"], epoch
            checkpoint = {k: v.detach().clone() for k, v in residual.state_dict().items()}
        if epoch == epochs:
            break
        history.append(metrics["train_loss"])
        if size >= len(train):
            optimizer.step()
        else:
            order = [train[i] for i in torch.randperm(len(train), generator=generator).tolist()]
            for start in range(0, len(order), size):
                optimizer.zero_grad(set_to_none=True)
                evaluate(order[start : start + size], True)
                optimizer.step()
    residual.load_state_dict(checkpoint)
    return history


train_residual = train_anharmonic_residual


def _verlet(
    anchor: LatentMDAnchor,
    u: Tensor,
    v: Tensor,
    dt: float,
    steps: int,
    *,
    residual: EquivariantAnharmonicResidual | None = None,
    repulsion: ShortRangeRepulsion | None = None,
    create_graph: bool = False,
) -> Iterator[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Yield (u, v, energy, forces) from the same VV scheme for target and learner."""
    kick = (0.5 * dt * ACCEL) / anchor.masses[:, None]
    seed = anchor.delta_coeff_ref
    for t in range(steps + 1):
        if residual is None:
            energy, forces = _label(anchor, u)
        else:
            state = anchor.evaluate(
                u, seed, residual=residual, repulsion=repulsion, create_graph=create_graph
            )
            energy, forces = state.energy, state.forces
            # Detach only the numerical solver seed. Geometry and velocities
            # retain the complete response of all earlier kicks and drifts.
            seed = state.delta_coeff.detach()
        if t:
            v = v + kick * forces
        yield u, v, energy, forces
        if t < steps:
            v = v + kick * forces
            u = u + dt * v


@torch.inference_mode(False)
@torch.enable_grad()
def train_residual_stage2_rollout(
    residual: EquivariantAnharmonicResidual,
    anchor: LatentMDAnchor,
    initial_displacements: Tensor,
    initial_velocities: Tensor | None = None,
    *,
    rollout_steps: int = 4,
    dt_fs: float = 0.5,
    epochs: int = 5,
    lr: float = 1e-4,
    seed: int = 0,
    temperature_K: float = 300.0,
    min_safe_dist: float = 0.8,
    energy_weight: float = 1.0,
    force_weight: float = 1.0,
    lambda_r: float = 1.0,
    lambda_v: float = 1.0,
    lambda_c: float = 1.0,
    repulsion: ShortRangeRepulsion | None = None,
) -> TrainingHistory:
    """Fine-tune on short, fully differentiable NVE trajectories.

    Supply training starts only, shaped (frames, N, 3) in Å and Å/fs. Missing
    velocities use Maxwell draws conditioned on zero COM momentum. Oracle
    trajectories are generated once. Average E/F MSE over every frame, and
    position/velocity MSE and squared pair penetrations over future steps.
    """
    from .repulsion import PeriodicPairs

    coefficients = (energy_weight, force_weight, lambda_r, lambda_v, lambda_c)
    parameters = _trainable(residual, anchor, epochs, lr, coefficients)
    if type(rollout_steps) is not int or not 4 <= rollout_steps <= 16:
        raise ValueError("Require 4 <= rollout_steps <= 16")
    if not (
        0 < dt_fs < math.inf and 0 <= min_safe_dist < math.inf and 0 <= temperature_K < math.inf
    ):
        raise ValueError(
            "Expected positive dt_fs and nonnegative finite min_safe_dist, temperature_K"
        )
    starts = _frames(initial_displacements, anchor)
    weights = starts.new_tensor(coefficients)
    if initial_velocities is None:
        mass = anchor.masses[:, None]
        generator = torch.Generator(device=starts.device).manual_seed(seed)
        velocities = torch.randn(
            starts.shape, device=starts.device, dtype=starts.dtype, generator=generator
        )
        velocities *= (ACCEL * KB_EV_PER_K * temperature_K / mass).sqrt()
        velocities -= (velocities * mass).sum(1, keepdim=True) / mass.sum()
    else:
        velocities = _frames(initial_velocities, anchor)
        if velocities.shape != starts.shape:
            raise ValueError("Velocities must match initial displacements")
    pairs = PeriodicPairs(anchor, cutoff=min_safe_dist)
    targets = [
        list(_verlet(anchor, u, v, dt_fs, rollout_steps)) for u, v in zip(starts, velocities)
    ]
    history = TrainingHistory()
    history.train_indices = list(range(len(starts)))
    optimizer = torch.optim.Adam(parameters, lr=lr)

    for epoch in range(epochs + 1):
        backward = epoch < epochs
        if backward:
            optimizer.zero_grad(set_to_none=True)
        total = torch.zeros_like(weights)
        for target in targets:
            rollout = _verlet(
                anchor,
                *target[0][:2],
                dt_fs,
                rollout_steps,
                residual=residual,
                repulsion=repulsion,
                create_graph=backward,
            )
            ef, trajectory = [], []
            for t, (u, v, energy, forces) in enumerate(rollout):
                u_ref, v_ref, e_ref, f_ref = target[t]
                ef.append(_ef_errors(energy, forces, e_ref, f_ref))
                if t:
                    penetration = (min_safe_dist - pairs(anchor.tau + u)).relu()
                    trajectory.append(
                        torch.stack(
                            (
                                (u - u_ref).square().mean(),
                                (v - v_ref).square().mean(),
                                penetration.square().sum() / len(u),
                            )
                        )
                    )
            errors = torch.cat((torch.stack(ef).mean(0), torch.stack(trajectory).mean(0)))
            if backward:
                ((errors @ weights) / len(targets)).backward(inputs=parameters)
            total += errors.detach() / len(targets)
        if not torch.isfinite(total).all():
            raise FloatingPointError("Nonfinite rollout loss")
        loss = float(total @ weights)
        e, f, r, v = total[:4].sqrt().tolist()
        history.metrics.append(
            dict(
                epoch=epoch,
                loss=loss,
                energy_rmse=e,
                force_rmse=f,
                position_rmse=r,
                velocity_rmse=v,
                collision_loss=float(total[4]),
            )
        )
        if backward:
            history.append(loss)
            optimizer.step()
    return history
