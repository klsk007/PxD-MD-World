"""Disjoint 2D movies and paired, multi-rate system identification for the drag study."""

import math
import random
from typing import NamedTuple

import torch
from he4_landau import SPEEDS
from he4_run import MASS, Propagator
from he4_train import Movie, identify, reconstruction

from pxd_md_world.superfluid import (
    HBAR_EV_FS,
    LatentHamiltonian,
    OTGPEOracle,
    UnitarySymplecticIntegrator,
    UVComplexAutoencoder,
    autoencoder_loss,
)
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL

DX = 0.375
PAIR = dict(pair_depth=0.003, pair_distance=2.9)
WINDOWS = {15: 8, 8: 10}
SEED = 250_710


class Record(NamedTuple):
    kind: str
    field: torch.Tensor
    position: torch.Tensor
    velocity: torch.Tensor
    impulse: torch.Tensor
    meta: dict


def times(duration):
    return sorted(set().union(*(range(0, duration + 1, step) for step in WINDOWS)))


def noise_packet(o, kind, generator, index):
    """Weak broadband packets, smooth nonlinear waves or a nonlinear roton annulus."""
    x = torch.randn(*o.shape, 2, generator=generator, dtype=o.k.dtype, device=o.k.device)
    modes = torch.fft.fft2(torch.view_as_complex(x))
    radius = o.k.norm(dim=-1)
    if kind == "linear":
        # Include the corners of both latent FFT boxes without populating the
        # self-conjugate planes of the smaller crop.
        cut = math.pi / (DX * (2 if index % 2 else 3))
        mask = o.k.abs().amax(-1) < cut - 1e-8
        mask &= (o.k.abs() - math.pi / (3 * DX)).abs().amin(-1) > 1e-8
        grid = torch.arange(o.shape[0], device=x.device, dtype=x.dtype) / o.shape[0]
        center = torch.rand(2, generator=generator, dtype=x.dtype, device=x.device)
        s = torch.sin(math.pi * (grid[:, None] - center)).square()
        envelope = 0.18 + torch.exp(-4 * (s[:, 0, None] + s[None, :, 1]))
        modes = torch.fft.fft2(torch.fft.ifft2(modes) * envelope)
        amplitude = 0.0006
    elif kind == "roton":
        mask = (radius >= 1.65) & (radius <= 2.15)
        amplitude = 0.075
    else:
        mask = radius < 1.28
        amplitude = 0.14 if kind == "nonlinear" else 0.04
    wave = torch.fft.ifft2(modes * mask)
    return math.sqrt(o.rho0) * (1 + amplitude * wave / wave.abs().square().mean().sqrt())


@torch.no_grad()
def record(o, kind, index, seed, fast):
    rng = random.Random(seed)
    gen = torch.Generator(device=o.k.device).manual_seed(seed)
    length = o.dx * o.shape[0]
    duration = 240 if fast else 1200
    cloud = kind in ("subcritical", "supercritical")
    with_atom = cloud or kind == "scattering"
    r = o.k.new_empty(int(with_atom), 2).uniform_(0, length, generator=gen)
    masses = r.new_full((len(r),), MASS)
    velocity = torch.zeros_like(r)
    meta = dict(kind=kind, seed=seed, duration_fs=duration)
    if with_atom:
        bounds = {"subcritical": (10, 57), "supercritical": (60, 145), "scattering": (10, 145)}
        speed = rng.uniform(*bounds[kind])
        while min(abs(speed - test) for test in SPEEDS) < 1.5:
            speed = rng.uniform(*bounds[kind])
        angle = rng.uniform(0, 2 * math.pi)
        velocity[0] = r.new_tensor([math.cos(angle), math.sin(angle)]) * (speed / 1e5)
        meta.update(speed_m_s=speed, angle_rad=angle)
    if cloud:
        field = o.relax_ground_state(r, steps=6 if fast else 500, dt_fs=8)
    elif kind == "vortex":
        x, y = rng.random() * length, rng.random() * length
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0.12, 0.22) * length
        vortices = [(x + s * d * math.cos(a), y + s * d * math.sin(a), s) for s in (-1, 1)]
        field = o.relax_ground_state(vortices=vortices, steps=5 if fast else 200, dt_fs=6)
        meta["vortices"] = vortices
    else:
        field = noise_packet(o, kind, gen, index)
    if with_atom or kind == "vortex":
        field *= torch.exp(1j * r.new_tensor(rng.uniform(0, 2 * math.pi)))
    p = velocity * MASS
    run = Propagator(o, (field, r, p), masses, tow=with_atom)
    # The M2 graph replays ONE 1 fs oracle substep. During the launch use the
    # midpoint velocity of a raised cosine, then discard an entire coast period.
    if cloud:
        ramp, coast = (30, 30) if fast else (1800, 3000)
        phase = (torch.arange(ramp, dtype=r.dtype, device=r.device) + 0.5) * (math.pi / ramp)
        ramp_p = 0.5 * (1 - phase.cos())[:, None, None] * p
        for mom in ramp_p:
            run.state[2].copy_(mom)
            run._advance()
        run.state[2].copy_(p)
        run.advance(coast // 15)
        run.impulse.zero_()
        meta.update(ramp_fs=ramp, coast_fs=coast)
    samples = times(duration)
    fields = field.new_empty(len(samples), *field.shape)
    positions = r.new_zeros(len(samples), 2)
    impulse = torch.zeros_like(positions)
    now = 0
    for j, t in enumerate(samples):
        for _ in range(t - now):
            run._advance()
        now = t
        fields[j].copy_(run.state[0])
        if with_atom:
            positions[j].copy_(run.state[1][0])
            impulse[j].copy_(run.impulse[0])
    if with_atom:
        meta["initial_position_A"] = positions[0].tolist()
    return Record(kind, fields, positions, velocity.sum(0), impulse, meta)


def dataset(o, fast, validation=False):
    # Each block has four dressed clouds plus one of each other family.
    count = 1 if fast or validation else 6
    seed = SEED + (1000 if validation else 0)
    result = []
    for i in range(count):
        kinds = ["linear", "nonlinear" if i % 2 == 0 else "roton", "scattering", "vortex"]
        kinds.extend(["subcritical", "supercritical"] * 2)
        for kind in kinds:
            result.append(record(o, kind, i, seed + len(result), fast))
        print("Validation" if validation else "Training", len(result), "movies", flush=True)
    return result


def fit_encoder(ae, records, fast):
    """M2 loss on an evenly spaced subset, including both endpoints of every movie."""
    opt = torch.optim.Adam(ae.parameters(), lr=0.002)
    duration = records[0].meta["duration_fs"]
    frames = [times(duration).index(t) for t in range(0, duration + 1, 120)]
    fields = [movie.field[t] for movie in records for t in frames]
    history = []
    for epoch in range(1 if fast else 12):
        losses = []
        if epoch in (6, 9):
            opt.param_groups[0]["lr"] *= 0.35
        order = torch.randperm(len(fields)).tolist()
        for start in range(0, len(order), 8):
            x = torch.stack([fields[j] for j in order[start : start + 8]])
            z, y = ae(x)
            loss = (
                sum(
                    autoencoder_loss(a, b, c, DX, w_rho=8, w_j=12, w_omega=24)
                    for a, b, c in zip(x, y, z)
                )
                / x.numel()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
        if epoch % 3 == 2 or fast:
            print("AE", ae.coarse_shape, epoch + 1, history[-1], flush=True)
    ae.requires_grad_(False).eval()
    return history


def initial_fit(h, data):
    """Use the unmodified 15 fs M2 rate and kick regressions on training prefixes."""
    select = [times(data[0].meta["duration_fs"]).index(i * 15) for i in range(5)]
    movies = []
    for m in data:
        if m.kind in ("linear", "nonlinear", "scattering"):
            r = m.position[select, None]
            p = MASS * m.velocity.expand_as(r)
            movies.append(Movie(m.kind, m.field[select], r, p, r.new_tensor([MASS])))
    identify(h, movies)


def flow(h, z, midpoints, present, dt):
    """Batched single-channel Strang map for prescribed paths, no free particles.

    Use the analytic derivative of the *learned* potential with respect to
    the midpoint. This keeps force supervision differentiable through the
    entire field trajectory. Audited against the native integrator below.
    """
    phase = torch.expm1((-0.5j * dt / HBAR_EV_FS) * h.dispersion()[..., 0, 0])
    kernel = h.kernel + h.basis @ h.density_weights[:, 0, 0]
    core = h.impurity_form()[..., 0] * present[:, None, None]

    def half(x):
        return x + torch.fft.ifft2(phase * torch.fft.fft2(x))

    for r in midpoints:
        z = half(z)
        diff = z.abs().square() - h.rho0
        modes = torch.fft.fft2(diff)
        potential = core * torch.exp(-1j * torch.einsum("ijd,bd->bij", h.q, r))
        mu = torch.fft.ifft2(kernel * modes + potential).real + 0.5 * h.g3 * diff.square()
        scale = h.dv / math.prod(h.shape)
        force = -scale * ((modes.conj() * potential).imag.flatten(1) @ h.q.flatten(0, 1))
        z = half(z * torch.exp((-1j * dt / HBAR_EV_FS) * mu))
        yield z, force


@torch.no_grad()
def audit_flow(h, movie):
    native = UnitarySymplecticIntegrator(h)
    errors = []
    for dt, steps in WINDOWS.items():
        z = movie.field[0]
        r = movie.position[:1]
        v = movie.velocity[None]
        mid = torch.stack([r + (j + 0.5) * dt * v for j in range(steps)])
        for pred, force in flow(h, z[..., 0][None], mid, r.new_ones(1), dt):
            z, _, p = native(z, r, MASS * v, r.new_tensor([MASS]), dt)
            r = r + v * dt
            ref = (p - MASS * v) / (ACCEL * dt)
            errors.append(
                torch.stack([(pred[0] - z[..., 0]).abs().max(), (force - ref).abs().max()])
            )
    error = torch.stack(errors).amax(0).tolist()
    if max(error) > 1e-11:
        raise ValueError(f"Training flow disagrees with native flow: {error}")
    return dict(max_abs_field=error[0], max_abs_force_eV_A=error[1])


def minibatches(encoded, dt, shuffle):
    steps = WINDOWS[dt]
    duration = encoded[0].meta["duration_fs"]
    indices = [times(duration).index(t) for t in range(0, duration + 1, dt)]
    windows = [(m, j) for m in encoded for j in range(0, len(indices) - 1, steps)]
    if shuffle:
        shuffle.shuffle(windows)
    for i in range(0, len(windows), 16):
        batch = windows[i : i + 16]
        x, impulse, path, active, scale = [], [], [], [], []
        for m, j in batch:
            idx = indices[j : j + steps + 1]
            x.append(m.field[idx, ..., 0])
            impulse.append(m.impulse[idx])
            path.append(m.position[idx[:-1]] + (dt / 2) * m.velocity)
            active.append("speed_m_s" in m.meta)
            scale.append(1e4 if m.kind == "linear" else 1)
        yield (
            torch.stack(x, 1),
            torch.stack(impulse, 1).diff(dim=0) / dt,
            torch.stack(path, 1),
            path[0].new_tensor(active),
            path[0].new_tensor(scale),
        )


def objective(h, dt, batch):
    x, target, path, active, scale = batch
    field, forces = [], []
    for j, (pred, f) in enumerate(flow(h, x[0], path, active, dt)):
        res = (pred - x[j + 1]) * (1000 / ((j + 1) * dt))
        field.append(res.abs().square().mean((-2, -1)))
        forces.append(((f - target[j]) * 1000).square().mean(-1))
    field, forces = torch.stack(field), torch.stack(forces)
    # Match both the vector impulse in each macrostep and the field.
    loss = (scale * field + 0.04 * forces).mean()
    stats = torch.stack(
        [field.sum(), forces.sum(), active.sum() * len(field), active.new_tensor(field.numel())]
    )
    return loss, stats.detach()


def summarize(stats):
    field, force, atoms, samples = torch.stack(stats).sum(0).tolist()
    return dict(
        field_rate_rmse=math.sqrt(field / samples),
        force_rmse_meV_A=math.sqrt(force / atoms),
        field_steps=int(samples),
        force_steps=int(atoms),
    )


def fit_dynamics(h, encoded, fast):
    initial_fit(h, encoded)
    opt = torch.optim.Adam(
        [
            dict(params=[h.kinetic_weights], lr=0.00012),
            dict(params=[h.density_weights], lr=0.000015),
            dict(params=[h.g3], lr=0.002),
            dict(params=[h.impurity_weights], lr=0.000025),
        ]
    )
    history = []
    rng = random.Random(SEED + 3000)
    for epoch in range(1 if fast else 10):
        if epoch in (5, 8):
            for group in opt.param_groups:
                group["lr"] *= 0.35
        # Stratified interleaving with every interval represented once per
        # rate, every epoch. No teacher forcing inside a window.
        batches = {dt: iter(minibatches(encoded, dt, rng)) for dt in WINDOWS}
        order = [
            dt
            for dt, n in WINDOWS.items()
            for _ in range(math.ceil(len(encoded) * encoded[0].meta["duration_fs"] / (dt * n * 16)))
        ]
        rng.shuffle(order)
        stats = {dt: [] for dt in WINDOWS}
        for dt in order:
            opt.zero_grad(set_to_none=True)
            loss, values = objective(h, dt, next(batches[dt]))
            loss.backward()
            opt.step()
            stats[dt].append(values)
        history.append({dt: summarize(values) for dt, values in stats.items()})
        print("Dynamics", h.shape, epoch + 1, history[-1], flush=True)
    h.requires_grad_(False).eval()
    return history


def fit(fast, device, report, progress):
    n = 48 if fast else 192
    o = OTGPEOracle((n, n), DX, device=device, **PAIR)
    data = dataset(o, fast)
    report.update(
        movies=[m.meta for m in data],
        oracle_dt_fs=1,
        fine_dx_A=DX,
        fine_shape=o.shape,
        windows_steps=WINDOWS,
        ae_sample_interval_fs=120,
        seed=SEED,
        protocol="One fit per crop at both rates. Same fields, fixed Ag trajectories, "
        "integrated 1 fs reaction forces, nonoverlapping windows within each rate. "
        "Relax 500 imaginary steps of 8 fs (6 in smoke), ramp, coast, then sample. "
        "Steady driving does not imply a stationary supercritical wake.",
    )
    progress()
    models = {}
    for scale, shells in ((3, 28), (2, 42)):
        torch.manual_seed(SEED + 2000)
        ae = UVComplexAutoencoder(o.shape, scale_uv=scale, depth=1, device=device)
        h = LatentHamiltonian(
            ae.coarse_shape,
            DX * scale,
            radial_shells=shells,
            init_mode="uncalibrated",
            device=device,
            **PAIR,
        )
        ae_history = fit_encoder(ae, data, fast)
        encoded = [m._replace(field=ae.encode(m.field)) for m in data]
        history = fit_dynamics(h, encoded, fast)
        del encoded
        result = dict(
            scale_uv=scale,
            dx_lat_A=h.dx,
            latent_shape=h.shape,
            k_Nyq_inv_A=math.pi / h.dx,
            radial_shells=shells,
            init_mode=h.init_mode,
            ae_loss=ae_history,
            epochs=history,
            radial_centers_inv_A=h.centers.tolist(),
            parameters={k: v.tolist() for k, v in h.named_parameters()},
            ae_parameters={k: v.tolist() for k, v in ae.named_parameters()},
        )
        report[str(h.shape[0])] = result
        models[scale] = (ae, h)
        progress()
    del data
    # No validation movies or benchmark values enter either optimization.
    validation = dataset(o, fast, validation=True)
    report["held_out_movies"] = [m.meta for m in validation]
    for ae, h in models.values():
        result = report[str(h.shape[0])]
        encoded = [m._replace(field=ae.encode(m.field)) for m in validation]
        result["native_flow_check"] = audit_flow(h, encoded[-1])
        result["validation"] = {
            dt: summarize([objective(h, dt, batch)[1] for batch in minibatches(encoded, dt, None)])
            for dt in WINDOWS
        }
        for label, kinds in [("vortex", ("vortex",)), ("cloud", ("subcritical", "supercritical"))]:
            subset = [m._replace(field=m.field[::11]) for m in validation if m.kind in kinds]
            result[label + "_reconstruction"] = reconstruction(ae, subset, DX)
        print("Validation", h.shape, result["validation"], flush=True)
    return models
