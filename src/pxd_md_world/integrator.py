"""Fixed-cell velocity Verlet and BAOAB with a shared full-oracle reference."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Literal, NamedTuple

import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from pxd_epc.graph import find_periodic_neighbors, validate_periodic_atoms
from pxd_trans_jepa.alignment import remove_acoustic_translation as mass_weighted_com_project
from pxd_trans_jepa.oracle import FrozenPxDOracle
from torch import Tensor, nn

from .anchor import LatentEvaluation, LatentMDAnchor, _Blend, build_latent_anchor
from .epc_friction import ElectronicFriction, TTMConfig
from .latent_functional import XLBOMDState
from .repulsion import PeriodicPairs, ShortRangeRepulsion
from .units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from .units import FS_TO_ASE_TIME, KB_EV_PER_K


@dataclass(frozen=True)
class LatentMDConfig:
    """Rollout controls. The three re-anchoring triggers are independent.

    A zero or absent radius disables displacement checks. Enable compression
    by setting min_pair_ratio above zero, or topology with neighbor_skin_A.
    Checks include step zero. A positive blend width uses RMS atomic motion
    in Å from the trigger frame. Zero preserves the legacy hard switch.
    return_radius_A optionally restores the starting anchor on a return to
    its basin, with hysteresis relative to reanchor_radius.

    With remove_com, project the initial velocity and NVT noise onto the
    zero-total-momentum subspace. Electronic friction preserves COM momentum
    even when remove_com is false. temperature_K sets initial ionic velocities
    and defaults the MDEF bath temperature. TTM uses its own initial temperature.
    """

    steps: int = 100
    dt_fs: float = 0.5
    mode: Literal["warm_scf", "xl_bomd"] = "warm_scf"
    ensemble: Literal["nve", "nvt", "mdef", "ttm"] = "nve"
    temperature_K: float = 300.0
    friction_inv_fs: float = 0.01
    seed: int = 0
    remove_com: bool = True
    reanchor_radius: float | None = None
    omega_sq: float = 1.8
    dissipative_order: Literal[0, 3, 5] = 0
    electronic_temperature_K: float | None = None
    monitor_stride: int = 1
    min_pair_ratio: float = 0.0
    neighbor_skin_A: float | None = None
    anchor_cache_size: int = 8
    blend_width_A: float = 0.0
    return_radius_A: float | None = None

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        if not 0 < self.dt_fs < math.inf:
            raise ValueError("dt_fs must be finite and positive")
        if self.mode not in ("warm_scf", "xl_bomd"):
            raise ValueError("Use warm_scf or xl_bomd")
        if self.ensemble not in ("nve", "nvt", "mdef", "ttm"):
            raise ValueError("Use an nve, nvt, mdef or ttm ensemble")
        if self.electronic_temperature_K is not None:
            if self.ensemble != "mdef":
                raise ValueError("electronic_temperature_K is only for a fixed mdef bath")
            if not 0 <= self.electronic_temperature_K < math.inf:
                raise ValueError("electronic_temperature_K must be finite and nonnegative")
        for name in ("temperature_K", "friction_inv_fs", "reanchor_radius"):
            value = getattr(self, name)
            if name == "reanchor_radius" and value is None:
                continue
            if not 0 <= value < math.inf:
                raise ValueError(f"{name} must be finite and nonnegative")
        if type(self.seed) is not int or not -(2**63) <= self.seed < 2**64:
            raise ValueError("seed must be a valid torch.Generator integer seed")
        if type(self.remove_com) is not bool:
            raise ValueError("remove_com must be a boolean")
        if not 0 < self.omega_sq < 2:
            raise ValueError("omega_sq must lie strictly between 0 and 2")
        if type(self.dissipative_order) is not int or self.dissipative_order not in (0, 3, 5):
            raise ValueError("dissipative_order must be 0, 3 or 5")
        if type(self.monitor_stride) is not int or self.monitor_stride < 1:
            raise ValueError("monitor_stride must be a positive integer")
        if not 0 <= self.min_pair_ratio <= 1:
            raise ValueError("min_pair_ratio must lie in [0, 1]")
        if self.neighbor_skin_A is not None and not 0 < self.neighbor_skin_A < math.inf:
            raise ValueError("neighbor_skin_A must be finite and positive")
        if type(self.anchor_cache_size) is not int or self.anchor_cache_size < 0:
            raise ValueError("anchor_cache_size must be a nonnegative integer")
        if not 0 <= self.blend_width_A < math.inf:
            raise ValueError("blend_width_A must be finite and nonnegative")
        if self.return_radius_A is not None and not (
            self.reanchor_radius and 0 <= self.return_radius_A < self.reanchor_radius
        ):
            raise ValueError("return_radius_A must lie in [0, reanchor_radius)")


def _atoms(z: Tensor, masses: Tensor, cell: Tensor, positions: Tensor) -> Atoms:
    return Atoms(
        numbers=z.cpu().numpy(),
        positions=positions.cpu().numpy(),
        masses=masses.cpu().numpy(),
        cell=cell.cpu().numpy(),
        pbc=True,
    )


@dataclass(frozen=True)
class LatentMDResult:
    """Unwrapped trajectory, with the initial state at index 0.

    Positions, velocities and forces are in Å, Å/fs and eV/Å. Multipole
    norms are Frobenius norms of the SCF shift. Time and oracle counts
    include the initial evaluation and any rebuilds during the run.

    total_energies_eV always describes the ions. For TTM, add electronic
    energies and subtract cumulative laser deposition to check conservation.
    Positive cumulative EPC transfer denotes energy delivered to the ions.

    n_reanchors counts builds, n_cache_hits counts restores. reanchor_events
    compares energies and forces at the same positions immediately before and
    after activating each switch. Raw jumps are for an instantaneous swap.
    Force jumps are maximum atomwise norms. blend_end_step is None for an
    transition that never reached unit weight. superseded_step records when
    a newer completed blend retired it. These diagnostics exclude physical motion.
    """

    positions: Tensor
    velocities: Tensor
    forces: Tensor
    potential_energies_eV: Tensor
    kinetic_energies_eV: Tensor
    total_energies_eV: Tensor
    temperatures_K: Tensor
    scf_iters: Tensor
    multipole_norms: Tensor
    n_oracle_calls: int
    n_reanchors: int
    wall_time_ms: float
    dt_fs: float
    z: Tensor
    masses: Tensor
    cell: Tensor
    electronic_temperatures_K: Tensor | None = None
    electronic_energies_eV: Tensor | None = None
    laser_energies_eV: Tensor | None = None
    epc_energy_transfer_eV: Tensor | None = None
    rejected_epc_steps: int = 0
    reanchor_events: tuple[dict, ...] = ()
    n_cache_hits: int = 0

    @property
    def ms_per_step(self) -> float:
        return self.wall_time_ms / max(1, len(self.positions) - 1)

    def to_ase_trajectory(self) -> list[Atoms]:
        """Export independent ASE frames with masses, momenta, energies and forces."""
        frames = []
        for i, positions in enumerate(self.positions):
            atoms = _atoms(self.z, self.masses, self.cell, positions)
            atoms.set_velocities(self.velocities[i].cpu().numpy() / FS_TO_ASE_TIME)
            atoms.info.update(
                time_fs=i * self.dt_fs,
                temperature_K=float(self.temperatures_K[i]),
                kinetic_energy_eV=float(self.kinetic_energies_eV[i]),
                total_energy_eV=float(self.total_energies_eV[i]),
                scf_iters=int(self.scf_iters[i]),
                multipole_norm=float(self.multipole_norms[i]),
            )
            for name, values in (
                ("electronic_temperature_K", self.electronic_temperatures_K),
                ("electronic_energy_eV", self.electronic_energies_eV),
                ("laser_energy_eV", self.laser_energies_eV),
                ("epc_energy_transfer_eV", self.epc_energy_transfer_eV),
            ):
                if values is not None:
                    atoms.info[name] = float(values[i])
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=float(self.potential_energies_eV[i]),
                forces=self.forces[i].cpu().numpy(),
            )
            frames.append(atoms)
        return frames

    def save_extxyz(self, path: str | Path) -> None:
        """Write an extended XYZ trajectory readable by ASE."""
        write(path, self.to_ase_trajectory(), format="extxyz")


class _Evaluation(NamedTuple):
    u: Tensor
    positions: Tensor
    energy: Tensor
    forces: Tensor
    delta_coeff: Tensor
    scf_iters: int
    reanchored: bool = False


def _initial_tensor(values: Tensor, like: Tensor, name: str) -> Tensor:
    tensor = torch.as_tensor(values, device=like.device, dtype=like.dtype).detach()
    if tensor.shape != like.shape or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain one finite Cartesian vector per atom")
    return tensor.clone()


def _validate_bath(
    config: LatentMDConfig, friction: ElectronicFriction | None, ttm: TTMConfig | None
) -> None:
    if (config.ensemble in ("mdef", "ttm")) != (friction is not None):
        raise ValueError("friction is required for mdef and ttm and unused in nve and nvt")
    if (config.ensemble == "ttm") != (ttm is not None):
        raise ValueError("Supply a ttm configuration exactly for ensemble='ttm'")


class _ElectronicBath:
    """Matrix Ornstein–Uhlenbeck propagator and per-run energy history."""

    def __init__(
        self,
        config: LatentMDConfig,
        masses: Tensor,
        friction: ElectronicFriction,
        ttm: TTMConfig | None,
    ):
        if not torch.equal(friction.masses.to(masses), masses):
            raise ValueError("Electronic friction must use the same masses as the MD system")
        self.friction = friction
        self.ttm = ttm
        self.dt = config.dt_fs
        self.mass = masses[:, None]
        self.sqrt_mass = self.mass.sqrt()
        self.q = friction.evecs.to(masses)
        rates_dt = friction.evals.to(masses) * self.dt
        self.decay_change = torch.expm1(-rates_dt)
        self.noise = (-torch.expm1(-2 * rates_dt)).sqrt()

        n = config.steps + 1
        self.transfer = masses.new_zeros(n)
        self.rejected = 0
        self.energy = self.laser = None
        if ttm is None:
            te = config.electronic_temperature_K
            self.temperature = masses.new_full((n,), config.temperature_K if te is None else te)
        else:
            self.temperature = masses.new_empty(n)
            self.temperature[0] = ttm.initial_temperature_K
            self.energy = masses.new_empty(n)
            self.energy[0] = ttm.initial_energy_eV(friction)
            self.laser = masses.new_zeros(n)

    def step(self, v: Tensor, i: int, generator: torch.Generator) -> Tensor:
        # Apply only the increment, so zero-rate modes receive neither a
        # random kick nor roundoff from a full Q @ Q.T transform of v.
        modal_v = self.q.T @ (self.sqrt_mass * v).flatten()
        xi = torch.randn(v.shape, device=v.device, dtype=v.dtype, generator=generator).flatten()
        if "isotropic_rate_inv_fs" in self.friction.metadata:
            # Rotate the same Cartesian draw as scalar BAOAB into the mode
            # basis. Orthogonality preserves independent unit normals.
            xi = self.q.T @ xi
        sigma = (ACCEL * KB_EV_PER_K * self.temperature[i - 1]).sqrt()
        change = self.q @ (self.decay_change * modal_v + sigma * self.noise * xi)
        updated = v + change.reshape_as(v) / self.sqrt_mass

        # Factor the difference of squares to resolve small energy exchanges.
        delta_k = (self.mass * (updated - v) * (updated + v)).sum() / (2 * ACCEL)
        if self.ttm is not None:
            pulse = self.ttm.laser_deposition_eV((i - 1) * self.dt, i * self.dt)
            self.laser[i] = self.laser[i - 1] + pulse
            proposed = self.energy[i - 1] - delta_k + pulse
            if self.ttm.depletion_policy == "reject" and (proposed <= 0) & proposed.isfinite():
                # Reject the whole kick. Never floor electronic energy, redraw
                # noise, or discard a seed that touched the boundary.
                updated = v
                delta_k = 0.0
                proposed = self.energy[i - 1] + pulse
                self.rejected += 1
            self.energy[i] = proposed
            self.temperature[i] = self.ttm.temperature_K(self.energy[i], self.friction)
        self.transfer[i] = self.transfer[i - 1] + delta_k
        return updated


@torch.inference_mode(False)
@torch.no_grad()
def _integrate(
    oracle: FrozenPxDOracle,
    config: LatentMDConfig,
    evaluate: Callable[[Tensor], _Evaluation],
    velocities: Tensor | None,
    *,
    tau: Tensor,
    cell: Tensor,
    z: Tensor,
    masses: Tensor,
    u0: Tensor | None = None,
    friction: ElectronicFriction | None = None,
    ttm: TTMConfig | None = None,
) -> LatentMDResult:
    _validate_bath(config, friction, ttm)
    if tau.is_cuda:
        torch.cuda.synchronize(tau.device)
    start = perf_counter()
    calls_before = oracle.force_calls
    u = torch.zeros_like(tau) if u0 is None else _initial_tensor(u0, tau, "u0")
    generator = torch.Generator(device=tau.device).manual_seed(config.seed)
    dt = config.dt_fs
    mass = masses[:, None]
    kick = 0.5 * dt * ACCEL / mass
    sigma = (KB_EV_PER_K * config.temperature_K * ACCEL / mass).sqrt()

    def maxwell() -> Tensor:
        return sigma * torch.randn(
            tau.shape, device=tau.device, dtype=tau.dtype, generator=generator
        )

    v = maxwell() if velocities is None else _initial_tensor(velocities, tau, "velocities")
    if config.remove_com:
        v = mass_weighted_com_project(v, masses)
    gamma_dt = config.friction_inv_fs * dt if config.ensemble == "nvt" else 0.0
    damping = math.exp(-gamma_dt)
    noise = math.sqrt(-math.expm1(-2 * gamma_dt))
    electrons = _ElectronicBath(config, masses, friction, ttm) if friction is not None else None

    n = config.steps + 1
    positions = tau.new_empty((n, *tau.shape))
    speeds = torch.empty_like(positions)
    forces = torch.empty_like(positions)
    potential = tau.new_empty(n)
    iters = torch.empty(n, dtype=torch.long, device=tau.device)
    norms = tau.new_empty(n)
    rebuilds = 0
    for i in range(n):
        if i:
            v = v + kick * forces[i - 1]
            if gamma_dt or electrons is not None:
                u = u + (0.5 * dt) * v
                if electrons is not None:
                    v = electrons.step(v, i, generator)
                else:
                    bath = maxwell()
                    if config.remove_com:
                        bath = mass_weighted_com_project(bath, masses)
                    v = damping * v + noise * bath
                u = u + (0.5 * dt) * v
            else:
                u = u + dt * v

        state = evaluate(u)
        u = state.u
        rebuilds += state.reanchored
        if i:
            v = v + kick * state.forces
        positions[i], speeds[i], forces[i] = state.positions, v, state.forces
        potential[i] = state.energy
        iters[i] = state.scf_iters
        norms[i] = state.delta_coeff.norm()

    kinetic = (mass * speeds.square()).sum((1, 2)) / (2 * ACCEL)
    total = potential + kinetic
    dof = 3 * (len(masses) - int(config.remove_com))
    temperatures = 2 * kinetic / (dof * KB_EV_PER_K) if dof else torch.zeros_like(kinetic)
    outputs = (positions, forces, norms, total, temperatures)
    if electrons is not None:
        outputs += (electrons.temperature, electrons.energy, electrons.laser, electrons.transfer)
    if not all(torch.isfinite(t).all() for t in outputs if t is not None):
        raise FloatingPointError("Nonfinite MD trajectory")
    if tau.is_cuda:
        torch.cuda.synchronize(tau.device)
    return LatentMDResult(
        positions=positions,
        velocities=speeds,
        forces=forces,
        potential_energies_eV=potential,
        kinetic_energies_eV=kinetic,
        total_energies_eV=total,
        temperatures_K=temperatures,
        scf_iters=iters,
        multipole_norms=norms,
        n_oracle_calls=oracle.force_calls - calls_before,
        n_reanchors=rebuilds,
        wall_time_ms=1000 * (perf_counter() - start),
        dt_fs=dt,
        z=z.clone(),
        masses=masses.clone(),
        cell=cell.clone(),
        electronic_temperatures_K=electrons.temperature if electrons else None,
        electronic_energies_eV=electrons.energy if electrons else None,
        laser_energies_eV=electrons.laser if electrons else None,
        epc_energy_transfer_eV=electrons.transfer if electrons else None,
        rejected_epc_steps=electrons.rejected if electrons else 0,
    )


class AnchorPool:
    """Bounded cache for one fixed system. Capacity includes the pinned base.

    Pass the same pool to successive runs to reuse their anchors. Only the
    immutable expansions are shared, never warm seeds or XL history.
    """

    def __init__(self, anchor: LatentMDAnchor, capacity: int = 8):
        if type(capacity) is not int or capacity < 0:
            raise ValueError("capacity must be a nonnegative integer")
        self.base = anchor
        self.capacity = capacity
        self._anchors = [anchor] if capacity else []

    def __len__(self):
        return len(self._anchors)

    def _remember(self, anchor: LatentMDAnchor) -> None:
        if self.capacity <= 1 or anchor is self.base:
            return
        self._anchors = [a for a in self._anchors if a is not anchor]
        if len(self) == self.capacity:
            self._anchors.pop(1)
        self._anchors.append(anchor)


def _max_norm(d: Tensor) -> float:
    return float(d.norm(dim=1).amax())


class _Monitor:
    def __init__(self, config: LatentMDConfig, pool: AnchorPool):
        self.config = config
        self.pool = pool
        self.enabled = bool(
            config.reanchor_radius or config.min_pair_ratio or config.neighbor_skin_A
        )
        self.pairs = PeriodicPairs(pool.base) if config.min_pair_ratio else None
        self.min_distance = self._threshold(pool.base)

    def _threshold(self, anchor: LatentMDAnchor) -> float:
        if not self.config.min_pair_ratio:
            return 0.0
        return self.config.min_pair_ratio * float(self.pairs.min_distance(anchor.tau))

    def check(self, active: LatentMDAnchor, pos: Tensor, step: int, *, allow_return: bool):
        """Return a target and event, or None. No full oracle calls on a hit."""
        cfg = self.config
        disp = _max_norm(pos - active.tau)
        pair = float(self.pairs.min_distance(pos)) if cfg.min_pair_ratio else None
        skin = cfg.neighbor_skin_A
        base = self.pool.base
        graph = None

        def changed(anchor):
            nonlocal graph
            if graph is None:
                graph = find_periodic_neighbors(
                    pos.cpu().numpy(), anchor.cell.cpu().numpy(), anchor.oracle.cutoff
                )
            # The upstream builder sorts by (i, j, sx, sy, sz). Equal edge
            # counts or even identical atom pairs can hide an image crossing.
            return not (
                np.array_equal(graph[0], anchor.edge_index.cpu().numpy())
                and np.array_equal(graph[1], anchor.cell_shifts.cpu().numpy())
            )

        topology = bool(skin and disp > 0.5 * skin and changed(active))
        if pair is not None and pair < self.min_distance:
            reason = "min_pair"
        elif cfg.reanchor_radius and disp > cfg.reanchor_radius:
            reason = "radius"
        elif topology:
            reason = "topology"
        elif (
            allow_return
            and cfg.return_radius_A is not None
            and active is not base
            and self.pool.capacity
            and _max_norm(pos - base.tau) <= cfg.return_radius_A
        ):
            reason = "return"
        else:
            return None

        target = None
        best = cfg.reanchor_radius or (0.5 * skin if skin else 0.5 * disp)
        for candidate in self.pool._anchors:
            if candidate is active:
                continue
            distance = _max_norm(pos - candidate.tau)
            if distance > best or (pair is not None and pair < self._threshold(candidate)):
                continue
            if (reason == "topology" or (skin and distance > 0.5 * skin)) and changed(candidate):
                continue
            target, best = candidate, distance
            if candidate is base and cfg.return_radius_A is not None:
                break
        if reason == "return" and target is not base:
            return None
        build = target is None
        if build:
            target = build_latent_anchor(
                active.oracle,
                _atoms(active.z, active.masses, active.cell, pos),
                hessian_method=active.hessian_method,
                fd_step=active.fd_step,
            )
        self.pool._remember(target)
        self.min_distance = self._threshold(target)
        if pair is None:
            if self.pairs is None:
                self.pairs = PeriodicPairs(base)
            pair = float(self.pairs.min_distance(pos))
        return target, dict(
            step=step,
            action="rebuild" if build else "restore",
            reason=reason,
            max_disp_A=disp,
            min_pair_dist_A=pair,
            blend_end_step=None,
        )


class _LiveAnchor:
    """Independent SCF history on each side of a transition."""

    def __init__(self, anchor: LatentMDAnchor):
        self.anchor = anchor
        self.seed = anchor.delta_coeff_ref
        self.xl = None

    def evaluate(self, md: LatentVariationalMD, u: Tensor, pos: Tensor) -> LatentEvaluation:
        local = u if self.anchor is md.anchor else pos - self.anchor.tau
        # Preserve the call signature of existing analytic anchor adapters.
        options = {} if md.repulsion is None else {"repulsion": md.repulsion}
        state = self.anchor.evaluate(local, self.seed, residual=md.residual, **options)
        self.seed = state.delta_coeff
        if md.config.mode == "xl_bomd":
            if self.xl is None:
                self.xl = XLBOMDState(
                    self.seed,
                    omega_sq=md.config.omega_sq,
                    dissipative_order=md.config.dissipative_order,
                )
            self.seed = self.xl.advance(state.delta_coeff)
        return state


class _Transition(NamedTuple):
    target: _LiveAnchor
    blend: _Blend
    event: dict


class LatentVariationalMD:
    """Reuse one anchor across independent runs, with local electronic history."""

    def __init__(
        self,
        anchor: LatentMDAnchor,
        config: LatentMDConfig | None = None,
        *,
        residual: nn.Module | None = None,
        repulsion: ShortRangeRepulsion | None = None,
        anchor_pool: AnchorPool | None = None,
        friction: ElectronicFriction | None = None,
        ttm: TTMConfig | None = None,
    ):
        self.anchor = anchor
        self.config = config or LatentMDConfig()
        _validate_bath(self.config, friction, ttm)
        if anchor_pool is not None and anchor_pool.base is not anchor:
            raise ValueError("anchor_pool must be initialized with this anchor")
        self.residual = residual
        self.repulsion = repulsion
        self.anchor_pool = anchor_pool
        self.friction = friction
        self.ttm = ttm

    def run(
        self,
        velocities: Tensor | None = None,
        *,
        u0: Tensor | None = None,
        steps: int | None = None,
    ) -> LatentMDResult:
        """Start at tau + u0 with velocities in Å/fs or a seeded Maxwell draw."""
        config = self.config if steps is None else replace(self.config, steps=steps)
        anchor = self.anchor
        pool = self.anchor_pool
        if pool is None:
            pool = AnchorPool(anchor, config.anchor_cache_size)
        monitor = _Monitor(config, pool)
        source = _LiveAnchor(anchor)
        transitions: list[_Transition] = []
        step = -1
        events = []

        def evaluate(u: Tensor) -> _Evaluation:
            nonlocal step, source
            step += 1
            # Keep Verlet coordinates relative to the original reference. Each
            # branch forms its own local displacement from the same positions.
            pos = anchor.tau + u
            switch = None
            active = transitions[-1].target if transitions else source
            if monitor.enabled and step % config.monitor_stride == 0:
                switch = monitor.check(active.anchor, pos, step, allow_return=not transitions)

            # A second safety trigger must start from the entire current
            # potential. Compose the scalar blends in chronological order.
            state = source.evaluate(self, u, pos)
            completed = 0
            for index, transition in enumerate(transitions):
                target_state = transition.target.evaluate(self, u, pos)
                state, done = transition.blend.mix(state, target_state, pos)
                if done:
                    transition.event["blend_end_step"] = step
                    source = transition.target
                    completed = index + 1
            if completed:
                # Once a weight reaches one, every older branch and its
                # first two derivatives have zero weight and can be retired.
                for earlier in transitions[:completed]:
                    if earlier.event["blend_end_step"] is None:
                        earlier.event["superseded_step"] = step
                del transitions[:completed]

            rebuild = False
            if switch is not None:
                target, event = switch
                incoming = _LiveAnchor(target)
                old, new = state, incoming.evaluate(self, u, pos)
                if config.blend_width_A:
                    blend = _Blend(active.anchor, target, pos, config.blend_width_A)
                    transitions.append(_Transition(incoming, blend, event))
                    state, _ = blend.mix(old, new, pos)
                else:
                    source = incoming
                    state = replace(new, scf_iters=old.scf_iters + new.scf_iters)
                    event["blend_end_step"] = step
                rebuild = event["action"] == "rebuild"
                event.update(
                    pre_energy_eV=float(old.energy),
                    post_energy_eV=float(state.energy),
                    energy_jump_eV=float(state.energy - old.energy),
                    force_jump_eV_A=_max_norm(state.forces - old.forces),
                    raw_energy_jump_eV=float(new.energy - old.energy),
                    raw_force_jump_eV_A=_max_norm(new.forces - old.forces),
                )
                events.append(event)
            return _Evaluation(
                u, pos, state.energy, state.forces, state.delta_coeff, state.scf_iters, rebuild
            )

        result = _integrate(
            anchor.oracle,
            config,
            evaluate,
            velocities,
            tau=anchor.tau,
            z=anchor.z,
            masses=anchor.masses,
            cell=anchor.cell,
            u0=u0,
            friction=self.friction,
            ttm=self.ttm,
        )
        return replace(
            result,
            reanchor_events=tuple(events),
            n_cache_hits=sum(event["action"] == "restore" for event in events),
        )


def run_reference_oracle_md(
    oracle: FrozenPxDOracle,
    atoms: Atoms,
    config: LatentMDConfig,
    velocities: Tensor | None = None,
    *,
    friction: ElectronicFriction | None = None,
    ttm: TTMConfig | None = None,
) -> LatentMDResult:
    """Same nuclear updates with one full force call per frame, including frame 0."""
    frame = validate_periodic_atoms(atoms).copy()
    tau = torch.tensor(frame.positions, dtype=oracle.dtype, device=oracle.device)
    masses = tau.new_tensor(frame.get_masses())
    if not torch.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError("Masses must be finite and positive")

    def evaluate(u: Tensor) -> _Evaluation:
        pos = tau + u
        frame.positions[:] = pos.cpu().numpy()
        state = oracle.extract_state(frame)
        return _Evaluation(
            u, pos, state.energy, state.forces, state.delta_coeff_scf, state.scf_iters or 0
        )

    return _integrate(
        oracle,
        config,
        evaluate,
        velocities,
        tau=tau,
        z=torch.tensor(frame.numbers, dtype=torch.long, device=tau.device),
        masses=masses,
        cell=tau.new_tensor(frame.cell.array),
        friction=friction,
        ttm=ttm,
    )


def compute_vdos(
    velocities: Tensor,
    dt_fs: float,
    remove_mean: bool = False,
    masses: Tensor | np.ndarray | None = None,
) -> tuple[Tensor, Tensor]:
    """Return frequencies (THz) and the nonnegative spectrum of the velocity VACF.

    For T frames and N atoms, power is sum_i m_i |FFT(v_i)|² / (T N),
    summed over Cartesian components. Supply one positive mass per atom
    for a kinetic-energy spectrum, or omit masses for equal unit weights.
    The raw power retains its scale. Normalize the area separately for DOS
    comparisons. Zero-padding to 2T gives a linear (non-wrapping) correlation
    with a common denominator at every lag. Set remove_mean to subtract the
    time-average velocity of each atom before the FFT.
    """
    if not 0 < dt_fs < math.inf:
        raise ValueError("dt_fs must be finite and positive")
    v = torch.as_tensor(velocities)
    if v.ndim != 3 or v.size(0) < 2 or not v.size(1) or v.size(2) != 3:
        raise ValueError("Expected velocities with shape (T, N, 3) and T >= 2")
    if not v.is_floating_point() or not torch.isfinite(v).all():
        raise ValueError("Expected finite, real floating-point velocities")
    if v.dtype not in (torch.float32, torch.float64):
        v = v.float()
    if remove_mean:
        v = v - v.mean(dim=0)
    n = 2 * len(v)
    # Wiener–Khinchin gives the FFT of the even VACF directly, avoiding an
    # inverse/forward FFT pair and preserving positivity up to roundoff.
    spectrum = torch.fft.rfft(v, n=n, dim=0)
    channels = spectrum.abs().square()
    if masses is not None:
        m = torch.as_tensor(masses, device=v.device)
        if m.shape != (v.size(1),) or m.is_complex() or m.dtype == torch.bool:
            raise ValueError("Expected real masses with shape (N,)")
        m = m.to(v.dtype)
        if not (torch.isfinite(m) & (m > 0)).all():
            raise ValueError("Expected finite, positive masses")
        channels = channels * m[None, :, None]
    power = channels.sum((1, 2)) / (len(v) * v.size(1))
    frequencies = torch.fft.rfftfreq(n, d=dt_fs / 1000, device=v.device, dtype=v.dtype)
    return frequencies, power
