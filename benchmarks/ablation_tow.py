"""Matched constant-velocity tows, independent of the training data and optimizer."""

import math
from time import perf_counter

import torch
from he4_landau import SPEEDS, _initial
from he4_run import MASS
from he4_train import metrics

from pxd_md_world.superfluid import (
    HBAR_EV_FS,
    KINETIC_EV_A2,
    OTGPEOracle,
    UnitarySymplecticIntegrator,
    bogoliubov_energy,
    density_kernel,
    plaquette_winding,
)
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL

TIMED = (35, 120)
V1 = "v1_baseline_cslwm"
MEASURES = ("drag_eV_A", "late_drag_eV_A", "max_vortex_pairs", "max_detached_pairs")


def _spectrum(oracle, h, dt):
    """M2 energy minimum and a separate finite-step homogeneous linearization."""
    # Use the same q spacing as M2. Extend past the original latent cutoff for C.
    dx = h.dx if h is not oracle else 3 * h.dx
    q = torch.linspace(
        0, math.pi / dx, 1 + round(4096 * 1.125 / dx), dtype=oracle.k.dtype, device=oracle.k.device
    )
    d = KINETIC_EV_A2 * q.square()
    if h is oracle:
        energy = bogoliubov_energy(q)
        k = density_kernel(q)
    else:
        energy = h.learned_bogoliubov_dispersion(q)
        basis = h.radial_basis(q)
        d *= 1 + basis @ h.kinetic_weights
        k = h.kernel.flatten()[0] + basis @ h.density_weights[:, 0, 0]
    # In (Re, Im), kinetic rotation by -D*tau sandwiches a shear
    # Im -= 2*rho0*K*tau*Re. Half the trace gives cos(omega*dt).
    tau = dt / HBAR_EV_FS
    cosine = torch.cos(d * tau) - h.rho0 * k * tau * torch.sin(d * tau)
    split = torch.acos(cosine) / tau
    out = {"spectrum_q_max_inv_A": float(q[-1])}
    for prefix, values in (("", energy), ("strang_", split)):
        stable = bool(torch.isfinite(values).all())
        result = metrics(q, values) if stable else {}
        out[prefix + "stable"] = stable
        out[prefix + "v_L_m_s"] = result.get("landau_m_s")
        out[prefix + "v_L_k_inv_A"] = result.get("landau_k_inv_a")
        out[prefix + "minima"] = result.get("minima")
    if h is not oracle:
        # Power in the bare gradient of the impurity potential. The retained
        # square omits both Nyquist planes, exactly as in h.core_mask.
        k2 = oracle.k.square().sum(-1)
        power = k2 * oracle.core.square()
        outside = oracle.k.abs().amax(-1) >= (math.pi / h.dx) * (1 - 1e-12)
        out["omitted_bare_gradient_power_fraction"] = float(power[outside].sum() / power.sum())
        scale = oracle.dv / h.dv
        target = oracle.core[~outside] * scale
        form = h.impurity_form()[..., 0][h.core_mask.bool()]
        out["retained_core_relative_l2"] = float((target - form).norm() / target.norm())
    return out


def _grid_force(oracle, h, ae, psi, r, n_samples):
    # Displace a *static* profile by Fourier translation through an integer
    # number of lattice periods (6 fine, 2 scale-three or 3 scale-two cells).
    # The real projection interpolates the unpaired fine-grid Nyquist plane.
    spectrum = torch.fft.fftn(psi)
    span = 6 * oracle.dx
    forces = []
    for i in range(n_samples):
        shift = span * i / n_samples
        phase = torch.exp(-1j * shift * oracle.k[..., 0])
        cloud = torch.fft.ifftn(phase * spectrum).real.to(psi.dtype)
        center = r + r.new_tensor([[shift, 0.0]])
        if h is oracle:
            force = h.forces(cloud, center)
        else:
            density = ae.encode(cloud).abs().square()
            _, force = h.mu_and_force(density, center)
        forces.append(force[0, 0])
    values = torch.stack(forces)
    return dict(
        definition="Unrelaxed Fourier shifts of the same equilibrium field and potential "
        "along x. Uniform offsets [0, span_A), no time integration. This is not drag.",
        span_A=span,
        force_x_eV_A=values.tolist(),
        ripple_rms_eV_A=float((values - values.mean()).square().mean().sqrt()),
        peak_to_peak_eV_A=float(values.max() - values.min()),
        mean_eV_A=float(values.mean()),
    )


def _tow(solver, state, masses, dt, times, skip, centers, box, ae):
    """As in he4_run.Propagator(tow=True), with a per-method dt instead of global DT."""
    z, r, p = (x.detach().contiguous().clone() for x in state)
    impulse = torch.zeros_like(p)
    dt = float(dt)

    def update():
        field, _, mom = solver.step(z, r, p, masses, dt)
        z.copy_(field)
        impulse.add_((mom - p) / ACCEL)
        r.add_(dt * p / masses[:, None])

    def sync():
        if z.is_cuda:
            torch.cuda.synchronize(z.device)

    advance = update
    if z.is_cuda:
        sync()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):
                update()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            update()
        advance = graph.replay
        for buf, start in zip((z, r, p), state):
            buf.copy_(start)
        impulse.zero_()

    elapsed = 0.0
    previous = 0
    impulses, pairs, detached = [], [], []
    for t in times:
        if t:
            steps = round((t - previous) / dt)
            sync()
            start = perf_counter()
            for _ in range(steps):
                advance()
            sync()
            elapsed += perf_counter() - start
        previous = t
        impulses.append(impulse[0, 0].clone())
        field = z if ae is None else ae.decode(z)
        winding = plaquette_winding(field)
        delta = centers - r[0]
        delta -= box * (delta / box).round()
        outside = delta.square().sum(-1) > 3.0**2
        pairs.append(winding.abs().sum() // 2)
        detached.append(
            torch.minimum(((winding == 1) & outside).sum(), ((winding == -1) & outside).sum())
        )
    total = times[-1]
    impulse_x = torch.stack(impulses)
    late = (impulse_x[times.index(skip)] - impulse_x[-1]) / (total - skip)
    counts = torch.stack(pairs).tolist()
    shed = torch.stack(detached).tolist()
    # Production 4 x 300 fs bins. Even-indexed observations coincide exactly.
    stride = 4 if total >= 1200 else 2
    bin_fs = times[stride]
    return dict(
        source="rerun",
        drag_eV_A=float(-impulse_x[-1] / total),
        late_drag_eV_A=float(late),
        drag_bin_ps=bin_fs / 1000,
        drag_bins_eV_A=(-impulse_x[::stride].diff() / bin_fs).tolist(),
        max_vortex_pairs=max(counts),
        max_detached_pairs=max(shed),
        max_vortex_pairs_common=max(counts[::2]),
        max_detached_pairs_common=max(shed[::2]),
        vortex_pairs=counts,
        detached_pairs=shed,
        propagation_s=elapsed,
    )


def _reference(landau, name, speed):
    index = landau["speed_m_s"].index(speed)
    key = "oracle" if name == "oracle" else "cslwm"
    return {k: landau[k][key][index] for k in MEASURES}


def _comparison(row, reference):
    return {
        "drag_bitwise": all(row[k].hex() == reference[k].hex() for k in MEASURES[:2]),
        "counts_equal": all(row[k] == reference[k] for k in MEASURES[2:]),
        "delta_drag_eV_A": row["drag_eV_A"] - reference["drag_eV_A"],
        "delta_late_drag_eV_A": row["late_drag_eV_A"] - reference["late_drag_eV_A"],
    }


@torch.no_grad()
def sweep(fast, device, models, milestone):
    """Evaluate frozen (encoder, Hamiltonian, dt_fs) tuples against one dressed initial state."""
    n = 48 if fast else 192
    oracle = OTGPEOracle((n, n), 0.375, device=device, pair_depth=0.003, pair_distance=2.9)
    r = oracle.box.new_tensor([[0.225, 0.507]]) * oracle.box
    masses = r.new_tensor([MASS])
    psi = oracle.relax_ground_state(r, steps=6 if fast else 500, dt_fs=8)
    grid = torch.stack(
        torch.meshgrid(*(torch.arange(n, device=device) for n in oracle.shape), indexing="ij"),
        dim=-1,
    )
    centers = (grid.to(r) + 0.5) * oracle.dx
    total, skip, cadence = (240, 120, 60) if fast else (30000, 4800, 300)
    archive = milestone["landau"]
    matched = (
        not fast
        and list(SPEEDS) == archive["speed_m_s"]
        and total / 1000 == archive["tow_ps"]
        and skip / 1000 == archive["late_start_ps"]
        and cadence / 1000 == archive["wake_interval_ps"]
        and MASS == archive["mass_amu"]
        and r[0].tolist() == archive["initial_position_A"]
        and milestone["dt_oracle_fs"] == 1
        and milestone["training"]["2d"]["fine_shape"] == list(oracle.shape)
        and milestone["training"]["2d"]["dx_fine_A"] == oracle.dx
    )
    report = {}
    for name, (ae, h, dt) in {"oracle": (None, oracle, 1), **models}.items():
        solver = oracle if h is oracle else UnitarySymplecticIntegrator(h)
        # The 8 fs grid misses odd 300 fs samples by 4 fs. Round ties up.
        # Drag, late windows and even-indexed winding times are all exact.
        times = [((t + dt // 2) // dt) * dt for t in range(0, total + 1, cadence)]
        assert times[-1] == total and skip in times
        rows, checks = {}, {}
        for speed in (*TIMED, *(s for s in SPEEDS if s not in TIMED)):
            if name == "oracle" and speed not in TIMED and matched:
                row = dict(source="milestone_2", **_reference(archive, name, speed))
            else:
                state = _initial(solver, oracle, ae, psi, r, masses, speed)
                row = _tow(solver, state, masses, dt, times, skip, centers, oracle.box, ae)
                if not fast and name in ("oracle", V1):
                    check = _comparison(row, _reference(archive, name, speed))
                    checks[str(speed)] = check
                    if name == "oracle":
                        matched = matched and check["drag_bitwise"] and check["counts_equal"]
                    print("M2 comparison", name, speed, check, flush=True)
            rows[speed] = dict(speed_m_s=speed, **row)
            print(
                "Tow",
                name,
                speed,
                row["source"],
                "late uev/A",
                1e6 * row["late_drag_eV_A"],
                "detached",
                row["max_detached_pairs"],
                "s",
                row.get("propagation_s"),
                flush=True,
            )
        elapsed = sum(rows[s]["propagation_s"] for s in TIMED)
        report[name] = dict(
            rows=[rows[s] for s in SPEEDS],
            dt_fs=dt,
            shape=list(h.shape),
            dx_A=h.dx,
            k_nyquist_inv_A=math.pi / h.dx,
            mass_amu=MASS,
            initial_position_A=r[0].tolist(),
            tow_ps=total / 1000,
            late_start_ps=skip / 1000,
            wake_time_fs=times,
            common_index_stride=2,
            drag_definition=archive["drag_definition"],
            detached_definition=archive["detached_definition"],
            comparison_milestone_2=checks,
            timed_speeds_m_s=list(TIMED),
            timing_seconds=elapsed,
            timing="Synchronized tow propagation only, excluding warmup, setup and diagnostics.",
            ms_per_ps=1e6 * elapsed / (total * len(TIMED)),
            speedup=1.0 if h is oracle else report["oracle"]["timing_seconds"] / elapsed,
            static_translation=_grid_force(oracle, h, ae, psi, r, 12 if fast else 36),
            **_spectrum(oracle, h, dt),
        )
    return report
