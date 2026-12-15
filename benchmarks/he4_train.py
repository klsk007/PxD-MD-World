"""Fit both dynamical models from disjoint, short oracle movies.

The fit functions only receive fields, trajectories and a generic radial
Hamiltonian. Neither the oracle kernels nor reference energies are labels.
"""

import math
from typing import NamedTuple

import torch
from he4_run import DT, MASS, Propagator

from pxd_md_world.superfluid import (
    HBAR_EV_FS,
    DissipativeLatentBaseline,
    LatentHamiltonian,
    OTGPEOracle,
    UnitarySymplecticIntegrator,
    UVComplexAutoencoder,
    autoencoder_loss,
    bogoliubov_energy,
    mass_current,
    plaquette_winding,
)
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from pxd_md_world.units import KB_EV_PER_K as KB


class Movie(NamedTuple):
    kind: str
    field: torch.Tensor
    r: torch.Tensor
    p: torch.Tensor
    m: torch.Tensor


@torch.no_grad()
def movies(o, seed, fast, test=False):
    """Sample independent initial conditions, never windows of the benchmarks."""
    rng = torch.Generator(device=o.k.device).manual_seed(seed)
    opts = dict(dtype=o.k.dtype, device=o.k.device, generator=rng)
    d = len(o.shape)
    n = 1 if fast else (2 if test else 4)
    out = []
    for i in range(n):
        for kind in ("linear", "nonlinear", "scattering", "vortex"):
            count = {"linear": 0, "nonlinear": 0, "scattering": 1, "vortex": 2}[kind]
            r = torch.rand(count, d, **opts) * o.box
            m = r.new_full((count,), MASS)
            p = m[:, None] * 0.00075 * torch.randn(count, d, **opts)
            x = torch.randn(*o.shape, 2, **opts)
            # Excite *all* signed wave numbers inside the crop, even the corners.
            bound = math.pi / (3 * o.dx)
            cutoff = bound * (0.46 if kind == "nonlinear" else 1.0)
            mask = o.k.abs().amax(-1) < cutoff * (1 - 1e-8)
            noise = torch.fft.ifftn(torch.fft.fftn(torch.view_as_complex(x)) * mask)
            noise /= noise.abs().square().mean().sqrt()
            amplitude = {"linear": 0.001, "nonlinear": 0.14, "scattering": 0.04, "vortex": 0.02}
            psi = math.sqrt(o.rho0) * (1 + amplitude[kind] * noise)
            if kind == "vortex":
                center = torch.rand(2, **opts) * o.box[:2]
                shift = (0.15 + 0.15 * torch.rand((), **opts)) * o.box[0]
                vortices = [(float(center[0] + s * shift), float(center[1]), s) for s in (-1, 1)]
                relaxed = o.relax_ground_state(
                    r, vortices=vortices, steps=5 if fast else 100, dt_fs=6
                )
                psi = relaxed * psi / math.sqrt(o.rho0)
            if kind in ("scattering", "vortex"):
                psi = psi * torch.exp(2j * math.pi * torch.rand((), **opts))
            run = Propagator(o, (psi, r, p), m)
            states = [(psi, r, p)]
            for _ in range(2 if fast else 4):
                states.append(tuple(x.clone() for x in run.advance(1)))
            fields, paths, momenta = (torch.stack(part) for part in zip(*states))
            out.append(Movie(kind, fields, paths, momenta, m))
    return out


def train_ae(ae, data, dx, fast):
    opt = torch.optim.Adam(ae.parameters(), lr=0.002)
    fields = [field for movie in data for field in movie.field]
    losses = []
    for _ in range(1 if fast else 3):
        order = torch.randperm(len(fields)).tolist()
        errors = []
        for index in order:
            x = fields[index]
            z, y = ae(x)
            loss = autoencoder_loss(x, y, z, dx, w_rho=8, w_j=12, w_omega=24) / x.numel()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            errors.append(loss.detach())
        losses.append(float(torch.stack(errors).mean()))
    ae.requires_grad_(False).eval()
    return losses


@torch.no_grad()
def reconstruction(ae, data, dx):
    errors = []
    distances = []
    missed = extra = 0
    for movie in data:
        for x in movie.field:
            _, y = ae(x)
            j, jj = mass_current(x, dx), mass_current(y, dx)
            rho, rhoy = x.abs().square(), y.abs().square()
            errors.append(
                torch.stack(
                    [
                        (j - jj).square().sum(),
                        j.square().sum(),
                        (rho - rhoy).square().sum(),
                        rho.square().sum(),
                    ]
                )
            )
            a, b = plaquette_winding(x), plaquette_winding(y)
            box = rho.new_tensor(x.shape[:2])
            # Match charge within each transverse plane. Report unmatched counts
            # separately so that losing a core cannot register as zero error.
            for u, v in zip(
                a.reshape(*a.shape[:2], -1).unbind(-1), b.reshape(*b.shape[:2], -1).unbind(-1)
            ):
                for sign in (-1, 1):
                    i, j = (torch.nonzero(w == sign).to(box) for w in (u, v))
                    missed += max(len(i) - len(j), 0)
                    extra += max(len(j) - len(i), 0)
                    if len(i) and len(j):
                        dr = (i[:, None] - j).abs()
                        distances.extend(torch.minimum(dr, box - dr).norm(dim=-1).amin(1).tolist())
    dj, j2, dr, r2 = torch.stack(errors).sum(0).tolist()
    return dict(
        density_relative_l2=math.sqrt(dr / r2),
        current_relative_l2=math.sqrt(dj / j2),
        vortex_core_mae_A=dx * sum(distances) / len(distances) if distances else None,
        winding_matches=len(distances),
        missing=missed,
        extra=extra,
        frames=len(errors),
    )


def smooth_fit(design, rhs, prior, smooth=0.001):
    """Ridge regression with a discrete curvature penalty on radial coefficients."""
    a = design.flatten(0, -2)
    b = rhs.flatten()
    gram = a.T @ a
    eye = torch.eye(len(gram), device=a.device, dtype=a.dtype)
    curvature = eye.diff(n=2, dim=0)
    weight = gram.diag().mean()
    reg = weight * (smooth * curvature.T @ curvature + 1e-7 * eye)
    return torch.linalg.solve(gram + reg, a.T @ b + reg @ prior)


@torch.no_grad()
def identify(h, data):
    """Recover a starting point by system identification, without spectrum targets.

    Around a real uniform state, hbar*d(Re z)/dt = D Im z and
    -hbar*d(Im z)/dt = (D+2 rho0 K) Re dz. Fit these two independent rates
    using centered differences. Then invert the two kinetic half-steps of
    observed movies to regress the local cubic and single-particle kick.
    """

    def fft(x):
        return torch.fft.fftn(x, dim=h.dims)

    b = h.basis
    eps = h.kinetic[..., 0]
    kinetic, density, real_rate, imag_rate = [], [], [], []
    for movie in data:
        if movie.kind != "linear":
            continue
        z = movie.field[..., 0]
        for t in range(1, len(z) - 1):
            dz = HBAR_EV_FS * (z[t + 1] - z[t - 1]) / (2 * DT)
            u = fft(z[t].real - math.sqrt(h.rho0))
            v = fft(z[t].imag)
            kinetic.append(v.abs() * eps)
            density.append(u.abs())
            real_rate.append((v.conj() * fft(dz.real)).real / v.abs().clamp_min(1e-14))
            imag_rate.append(-(u.conj() * fft(dz.imag)).real / u.abs().clamp_min(1e-14))

    # Pool sufficient statistics rather than constructing a large block matrix.
    def pool(xs, ys):
        x = torch.stack(xs)
        norm = x.norm(dim=0)
        return norm, (x * torch.stack(ys)).sum(0) / norm.clamp_min(1e-14)

    x, y = pool(kinetic, real_rate)
    h.kinetic_weights.copy_(smooth_fit(b * x[..., None], y - x, h.kinetic_weights))
    d = h.dispersion()[..., 0, 0].real
    x, y = pool(density, imag_rate)
    rhs = (y - d * x) / (2 * h.rho0) - h.kernel * x
    coeff = smooth_fit(b * x[..., None], rhs, h.density_weights[:, 0, 0])
    h.density_weights[:, 0, 0].copy_(coeff)
    kernel = h.kernel + b @ coeff
    half = torch.exp((-0.5j * DT / HBAR_EV_FS) * d)

    def kick(movie):
        z = movie.field[..., 0]
        before = torch.fft.ifftn(half * fft(z[0]))
        after = torch.fft.ifftn(half.conj() * fft(z[1]))
        delta = before.abs().square() - h.rho0
        mu = -HBAR_EV_FS / DT * torch.angle(after * before.conj())
        return 0.5 * delta.square(), mu - torch.fft.ifftn(kernel * fft(delta)).real

    x, y = (torch.stack(g) for g in zip(*(kick(m) for m in data if m.kind == "nonlinear")))
    h.g3.copy_((x * y).sum() / x.square().sum())
    samples = []
    for movie in data:
        if movie.kind == "scattering":
            x, y = kick(movie)
            midpoint = movie.r[0, 0] + 0.5 * DT * movie.p[0, 0] / movie.m[0]
            samples.append((fft(y - h.g3 * x) * torch.exp(1j * (h.q @ midpoint))).real)
    rhs = torch.stack(samples).mean(0) - h.core
    form = smooth_fit(b * h.core_mask[..., None], rhs, h.impurity_weights[:, 0])
    h.impurity_weights[:, 0].copy_(form)


def rollout_error(model, movie):
    """Field error per ps and error in interval-average impurity force in meV/Å."""
    field, r, p, m = movie.field, movie.r, movie.p, movie.m
    state = (field[0], r[0], p[0])
    residuals, forces = [], []
    for t in range(1, len(field)):
        prev = state[2]
        state = model(*state, m, DT)
        residuals.append(((state[0] - field[t]) * (1000 / (t * DT))).abs().square().mean())
        if len(m):
            diff = (state[2] - prev) - (p[t] - p[t - 1])
            forces.append((diff * (1000 / (DT * ACCEL))).square().mean())
    field_error = torch.stack(residuals).mean()
    return field_error, torch.stack(forces).mean() if forces else field_error * 0


def fit_dynamics(step, net, data, fast):
    h = step.hamiltonian
    identify(h, data)
    # Keep the radial rate fit well resolved even for rarely excited shells.
    opt = torch.optim.Adam(
        [
            dict(params=[h.kinetic_weights], lr=0.00012),
            dict(params=[h.density_weights], lr=0.000015),
            dict(params=[h.g3], lr=0.002),
            dict(params=[h.impurity_weights], lr=0.000025),
        ]
    )
    control = torch.optim.Adam(net.parameters(), lr=0.002)
    history = []
    epochs = 1 if fast else 24
    for epoch in range(epochs):
        losses = []
        if epoch in (epochs // 2, epochs * 3 // 4) and not fast:
            for optimizer in (opt, control):
                for group in optimizer.param_groups:
                    group["lr"] *= 0.35
        for idx in torch.randperm(len(data)).tolist():
            movie = data[idx]
            row = []
            for model, optimizer in ((step, opt), (net, control)):
                optimizer.zero_grad(set_to_none=True)
                mse, force = rollout_error(model, movie)
                weight = 1e4 if movie.kind == "linear" else 1.0
                # Both models see the same unscaled errors. Only condition the
                # Hamiltonian optimizer on the amplitude of linear-response data.
                objective = (weight if model is step else 1) * mse + 0.04 * force
                objective.backward()
                optimizer.step()
                row.extend((mse.detach(), force.detach()))
            losses.append(torch.stack(row))
        history.append(torch.stack(losses).mean(0).tolist())
        if epoch % 6 == 0:
            print("epoch", epoch, history[-1], flush=True)
    step.requires_grad_(False).eval()
    net.requires_grad_(False).eval()
    return history


def metrics(q, energy):
    e = energy / KB
    delta = e.diff()
    extrema = []
    for sign in (1, -1):
        idx = torch.where((sign * delta[1:] < 0) & (sign * delta[:-1] >= 0))[0] + 1
        extrema.append([dict(k_inv_a=float(q[i]), energy_K=float(e[i])) for i in idx])
    speed = 1e5 * energy[1:] / (HBAR_EV_FS * q[1:])
    return dict(
        peaks=extrema[0],
        minima=extrema[1],
        landau_m_s=float(speed.min()),
        landau_k_inv_a=float(q[1:][speed.argmin()]),
    )


def train(dim, fast, device):
    n, dx, width = {2: (48 if fast else 192, 0.375, 1.0), 3: (36 if fast else 72, 0.4, 1.25)}[dim]
    seed = 90400 + dim
    torch.manual_seed(seed)
    ae = UVComplexAutoencoder((n,) * dim, depth=1, device=device)
    pair = dict(pair_depth=0.003, pair_distance=2.9)
    o = OTGPEOracle(ae.shape, dx, device=device, impurity_width=width, **pair)
    h = LatentHamiltonian(ae.coarse_shape, dx * 3, device=device, init_mode="uncalibrated", **pair)
    net = DissipativeLatentBaseline(h, hidden=16)
    step = UnitarySymplecticIntegrator(h)
    q = torch.linspace(0, math.pi / h.dx, 4097, dtype=o.k.dtype, device=device)
    prior = h.learned_bogoliubov_dispersion(q).detach()
    print(dim, "D generating train movies", flush=True)
    train_set = movies(o, seed, fast)
    ae_losses = train_ae(ae, train_set, dx, fast)
    print("AE", ae_losses, flush=True)

    def encode(movie):
        return movie._replace(field=ae.encode(movie.field))

    encoded = [encode(movie) for movie in train_set]
    del train_set
    history = fit_dynamics(step, net, encoded, fast)
    # The independent test movies and the analytical comparator are created
    # only after the last optimizer step.
    test = movies(o, seed + 100, fast, test=True)
    obs = reconstruction(ae, test, dx)
    held_out = [encode(movie) for movie in test]
    validation = {}
    with torch.no_grad():
        for name, model in (("cslwm", step), ("baseline", net)):
            errs = [rollout_error(model, movie) for movie in held_out]
            validation[name] = dict(
                field_rate_rmse=float(torch.stack([e[0] for e in errs]).mean().sqrt()),
                force_rmse_meV_A=float(
                    torch.stack([e[1] for e, m in zip(errs, held_out) if len(m.m)]).mean().sqrt()
                ),
            )
    learned = h.learned_bogoliubov_dispersion(q)
    oracle = bogoliubov_energy(q)
    curves = dict(k_inv_a=q[::8].tolist())
    for name, e in (("prior", prior), ("learned", learned), ("oracle", oracle)):
        curves[name + "_k"] = (e[::8] / KB).tolist()
        curves.update({name + "_" + key: v for key, v in metrics(q, e).items()})
    print(
        dim,
        "D validation",
        obs,
        validation,
        "velocity",
        curves["learned_landau_m_s"],
        "extrema",
        curves["learned_peaks"],
        curves["learned_minima"],
        flush=True,
    )
    result = dict(
        train_seed=seed,
        held_out_seed=seed + 100,
        train_movies=len(encoded),
        held_out_movies=len(test),
        steps_per_movie=len(encoded[0].field) - 1,
        initial_states=["linear", "nonlinear", "scattering", "vortex"],
        fine_shape=ae.shape,
        dx_fine_A=dx,
        latent_shape=(*h.shape, 1),
        dx_lat_A=h.dx,
        compression=3**dim,
        init_mode=h.init_mode,
        impurity_peak_eV=0.005,
        impurity_width_A=width,
        **pair,
        ae_loss=ae_losses,
        held_out_ae=obs,
        held_out_rollout=validation,
        epoch_mse_columns=[
            "cslwm_field_rate",
            "cslwm_force",
            "baseline_field_rate",
            "baseline_force",
        ],
        epoch_mse=history,
        dispersion=curves,
        learned_g3=float(h.g3),
        radial_centers_inv_A=h.centers.tolist(),
        parameters={k: v.tolist() for k, v in h.named_parameters()},
        ae_parameters={k: v.tolist() for k, v in ae.named_parameters()},
    )
    return result, (o, ae, step, net)
