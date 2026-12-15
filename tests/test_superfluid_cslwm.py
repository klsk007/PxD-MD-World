"""Deterministic CPU verification of the superfluid model, in Å, fs, eV and amu."""

import math

import pytest
import torch

from pxd_md_world.superfluid import (
    ANGSTROM_PER_FS_TO_M_S,
    HBAR_EV_FS,
    HE4_MASS_AMU,
    KINETIC_EV_A2,
    RHO0,
    T_LAMBDA_K,
    DissipativeLatentBaseline,
    LatentHamiltonian,
    OTGPEOracle,
    RotonAutoencoder,
    SPGPEThermostat,
    UVComplexAutoencoder,
    UnitarySymplecticIntegrator,
    autoencoder_loss,
    bogoliubov_energy,
    density_kernel,
    mass_current,
    plaquette_winding,
    pseudo_vorticity,
)
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from pxd_md_world.units import KB_EV_PER_K as KB

F64 = torch.float64
C128 = torch.complex128


@pytest.fixture(autouse=True)
def seeded_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(51)
        yield


def test_he4_constants_and_bogoliubov_calibration():
    assert (HBAR_EV_FS, HE4_MASS_AMU, RHO0) == (0.6582119569, 4.002602, 0.021836)
    assert (ACCEL, KB, ANGSTROM_PER_FS_TO_M_S) == (0.009648533212331001, 8.617333262e-5, 1e5)
    assert KINETIC_EV_A2 == HBAR_EV_FS**2 * ACCEL / (2 * HE4_MASS_AMU)
    assert KINETIC_EV_A2 / KB == pytest.approx(6.0596, abs=0.001)
    k = torch.linspace(0, 12, 120001, dtype=F64)
    eps = KINETIC_EV_A2 * k.square()
    kernel = density_kernel(k)
    assert (eps + 2 * RHO0 * kernel > 0).all() and kernel[-1].abs() < 1e-40
    assert torch.allclose(12 * density_kernel(k, RHO0 * 12), kernel)
    e = bogoliubov_energy(k)
    torch.testing.assert_close(e.square(), eps * (eps + 2 * RHO0 * kernel), atol=1e-17, rtol=0)
    speed = e[1:] / (HBAR_EV_FS * k[1:]) * ANGSTROM_PER_FS_TO_M_S
    assert speed[0].item() == pytest.approx(238.0, abs=0.001)
    assert 58 <= speed.min() <= 60
    slope = e.diff()
    peaks = torch.where((slope[:-1] > 0) & (slope[1:] < 0))[0] + 1
    dips = torch.where((slope[:-1] < 0) & (slope[1:] > 0))[0] + 1
    assert k[peaks].item() == pytest.approx(1.1, abs=0.001)
    assert k[dips].item() == pytest.approx(1.93, abs=0.001)
    assert (e[peaks] / KB).item() == pytest.approx(13.8, abs=0.01)
    assert (e[dips] / KB).item() == pytest.approx(8.65, abs=0.01)


@pytest.mark.parametrize("shape", [(24, 20), (12, 10, 8)])
def test_oracle_relaxation_force_and_single_band_limit(shape):
    options = {"slab_thickness": 7.0} if len(shape) == 2 else {}
    oracle = OTGPEOracle(shape, 0.75, **options)
    h = LatentHamiltonian(shape, 0.75, **options)
    r = torch.tensor([[0.4, 3.2, 1.9], [6.2, 2.6, 2.7]], dtype=F64)[:, : len(shape)]
    m = torch.tensor([107.87, 90.0], dtype=F64)
    p = 0.04 * torch.randn_like(r)
    vortices = [(1.1, 3.2, 1), (5.1, 3.2, -1)]
    initial = oracle.relax_ground_state(r, vortices=vortices, steps=0)
    psi = oracle.relax_ground_state(r, vortices=vortices, steps=40)
    assert oracle.energy(psi, r, p, m) < oracle.energy(initial, r, p, m)
    assert psi.abs().square().mean().item() == pytest.approx(oracle.rho0, rel=1e-14)
    assert torch.equal(plaquette_winding(psi), plaquette_winding(initial))
    # Non-vortex relaxation and a prescribed particle number.
    bulk = oracle.relax_ground_state(steps=3, particle_number=5.0)
    assert (bulk.abs().square().sum() * oracle.dv).item() == pytest.approx(5, abs=1e-13)
    r.requires_grad_()
    energy = oracle.energy(psi, r, p, m)
    force = -torch.autograd.grad(energy, r)[0]
    torch.testing.assert_close(oracle.forces(psi, r), force, rtol=0, atol=1e-14)
    with torch.no_grad():
        z = psi[..., None]
        torch.testing.assert_close(h.energy(z, r, p, m), energy, atol=1e-14, rtol=0)
        next_psi, rn, pn = oracle.step(psi, r, p, m, 3.5)
        step = UnitarySymplecticIntegrator(h)
        result = step(z, r, p, m, 3.5)
        torch.testing.assert_close(result, (next_psi[..., None], rn, pn), atol=1e-14, rtol=0)
        back = oracle.step(next_psi, rn, pn, m, -3.5)
        torch.testing.assert_close(back, (psi, r, p), atol=1e-14, rtol=0)


@pytest.mark.parametrize("shape,scale", [((32, 24), 4), ((12, 10, 8), 2), ((12, 8, 8), 4)])
def test_equivariant_autoencoder_and_isometry(shape, scale):
    ae = RotonAutoencoder(shape, scale)
    psi = torch.randn(shape, dtype=C128)
    psi[0] = 0
    folded = ae.fold(psi)
    torch.testing.assert_close(ae.unfold(folded), psi, atol=1e-13, rtol=0)
    z, reconstructed = ae(psi)
    assert z.shape == (*ae.coarse_shape, scale ** len(shape))
    for field in (z, folded):
        torch.testing.assert_close(
            field.abs().square().sum() * ae.channels, psi.abs().square().sum(), rtol=1e-14, atol=0
        )
    for alpha in (0.131, 1.732, 4.693):
        phase = complex(math.cos(alpha), math.sin(alpha))
        assert (ae.encode(phase * psi) - phase * z).abs().max() < 1e-12
        assert (ae.decode(phase * z) - phase * reconstructed).abs().max() < 1e-12
    loss = autoencoder_loss(psi, reconstructed, z, 0.5)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in ae.parameters())
    assert autoencoder_loss(psi, psi, folded, 0.5) < 1e-22


def test_roton_above_coarse_nyquist_and_current():
    # k = 2π*8/26 ≈ 1.933 Å⁻¹. The coarse baseband alone would alias this wave.
    ae = RotonAutoencoder((52, 16), 4)
    h = LatentHamiltonian(ae.coarse_shape, 2.0, scale=4)
    k = 2 * math.pi * 8 / 26
    psi = torch.exp(0.5j * k * torch.arange(52, dtype=F64))[:, None].expand(52, 16).clone()
    z = ae.fold(psi)
    assert z[..., 0].abs().max() < 1e-13
    modes = torch.fft.fftn(z, dim=(0, 1), norm="forward")
    index = torch.where(modes.abs() > 1e-12)
    assert h.k[index][0, 0].item() == pytest.approx(k)
    assert h.kinetic[index].item() == pytest.approx(KINETIC_EV_A2 * k**2)
    assert (mass_current(psi, 0.5)[..., 0] - k).abs().max() < 1e-13
    assert (ae.unfold(z) - psi).abs().max() < 1e-13


def test_polynomial_vorticity_and_plaquette_winding():
    # Exactly periodic analytic dipole. The two simple zeros are a quarter
    # voxel inside their plaquettes, avoiding phase ambiguity at a node.
    axis = 2 * math.pi * (torch.arange(32, dtype=F64) - 0.25) / 32
    x, y = torch.meshgrid(axis, axis - math.pi, indexing="ij")
    f = x.cos() + y.cos() - 1 - 1j * y.sin()
    psi = f / (0.1 + f.abs().square()).sqrt()
    w = pseudo_vorticity(psi, 1.0)
    winding = plaquette_winding(psi)
    assert torch.isfinite(w).all() and winding.abs().sum() == 2
    for i, sign in [(8, 1), (24, -1)]:
        assert winding[i, 16] == sign
        extrema = (sign * w).flatten().topk(2).values
        assert sign * w[i, 16] == extrema[0] > extrema[1] > 0
    line = psi[..., None].expand(-1, -1, 6).clone()
    curl = pseudo_vorticity(line, 1.0)
    assert curl[..., :2].abs().max() < 1e-13
    torch.testing.assert_close(curl[..., 2], w[..., None].expand_as(line.real))
    # Even exactly at vacuum nodes, differentiation needs neither angle nor 1/rho.
    psi[8, 16] = 0
    psi.requires_grad_()
    pseudo_vorticity(psi, 1.0).square().sum().backward()
    assert torch.isfinite(psi.grad).all()


@pytest.mark.parametrize("shape", [(13, 10), (6, 7, 8)])
@torch.no_grad()
def test_37_subvoxel_offsets_no_egg_box(shape):
    h = LatentHamiltonian(shape, 1.3, scale=2)
    h.impurity_weights.normal_(0, 0.2)
    oracle = OTGPEOracle(shape, h.dx)
    psi = torch.full(shape, math.sqrt(RHO0), dtype=C128)
    rho = (RHO0 * torch.rand(h.channels, dtype=F64)).expand(*shape, -1)
    energies = []
    for r in (1.0 + torch.rand(37, 1, len(shape), dtype=F64)) * h.dx:
        energies.append(h.potential(rho, r))
        _, force = h.mu_and_force(rho, r)
        assert force.norm() < 1e-13
        assert oracle.forces(psi, r).norm() < 1e-13
    assert max(energies) - min(energies) < 1e-13


def test_joint_continuous_translation_and_action_reaction():
    weights = torch.tensor([[1.0, 0.5, 1.2, 1.6], [0.8, 0.6, 1.0, 1.0]], dtype=F64)
    h = LatentHamiltonian((12, 10), 1.2, scale=2, species_weights=weights)
    with torch.no_grad():
        h.density_weights.normal_(0, 0.01)
        h.impurity_weights.normal_(0, 0.1)
    x = torch.arange(12, dtype=F64)[:, None] * h.dx
    y = torch.arange(10, dtype=F64)[None, :] * h.dx
    # Minimum-image pair across the boundary. The bandlimited density and
    # its cubic have no aliases, even at arbitrary fractional translations.
    r = torch.tensor([[0.5, 3.2], [12.0, 2.4]], dtype=F64)
    energies = []
    for offset in [[0.0, 0.0], [0.17, 0.53], [3.25, -4.07]]:
        shift = torch.tensor(offset, dtype=F64, requires_grad=True)
        positions = (r + shift.detach()).remainder(h.box).requires_grad_()
        wave = ((x - shift[0]) * h.q[1, 0, 0]).cos() + ((y - shift[1]) * h.q[0, 1, 1]).sin()
        rho = RHO0 * (1 + 0.2 * wave[..., None]) / h.channels
        rho = rho.expand(*h.shape, h.channels)
        energy = h.potential(rho, positions)
        energies.append(energy.detach())
        field, particle = torch.autograd.grad(energy, (shift, positions))
        assert particle.sum(0).norm() > 1e-7
        assert (field + particle.sum(0)).norm() < 1e-13
    assert max(energies) - min(energies) < 1e-13


def _mobile_dipole():
    h = LatentHamiltonian((12, 12), 1.6, scale=2)
    with torch.no_grad():
        h.coupling.normal_(0, 1e-5)
        h.density_weights.normal_(0, 0.001)
        h.impurity_weights.normal_(0, 0.08)
    ae = RotonAutoencoder((24, 24), 2)
    oracle = OTGPEOracle((24, 24), 0.8)
    r = torch.tensor([[1.4, 2.2], [5.2, 4.5], [12.0, 7.6]], dtype=F64)
    m = torch.tensor([107.87, 87.9, 93.0], dtype=F64)
    velocities = torch.tensor([[42, -19], [-16, 35], [37, 19]], dtype=F64) / ANGSTROM_PER_FS_TO_M_S
    psi = oracle.relax_ground_state(
        r, vortices=[(6.1, 10.1, -1), (13.2, 10.1, 1)], steps=60, dt_fs=6.0
    )
    return UnitarySymplecticIntegrator(h), (ae.encode(psi), r, m[:, None] * velocities), m


@torch.no_grad()
def test_500_step_conservation_reversal_and_shadow_energy():
    step, initial, m = _mobile_dipole()
    h = step.hamiltonian
    d = h.dispersion()
    assert torch.equal(d, d.mH) and d.imag.norm() > 0
    n0 = initial[0].abs().square().sum()
    e0 = h.energy(*initial, m)
    assert torch.count_nonzero(plaquette_winding(initial[0][..., 0])) >= 2
    # Exercise the zero-temperature bypass with all three particles and a
    # nonzero drag coefficient, as well as the field-only trajectory below.
    cold = SPGPEThermostat(step, 0.0, impurity_drag_per_fs=0.01)
    via_bath = cold.step(*initial, m, 20.0)
    assert all(torch.equal(a, b) for a, b in zip(via_bath, step(*initial, m, 20.0)))

    def oscillation(dt, steps):
        state = initial
        energies = [e0]
        for i in range(steps):
            state = step(*state, m, dt)
            energies.append(h.energy(*state, m))
            assert (state[0].abs().square().sum() / n0 - 1).abs() < 1e-13
            if i == 49 and dt == 20:
                back = state
                for _ in range(50):
                    back = step(*back, m, -dt)
                torch.testing.assert_close(back, initial, rtol=0, atol=1e-12)
                assert ((back[2] - initial[2]) / m[:, None]).abs().max() < 1e-12
        assert (state[1] - initial[1]).norm() > 0.1
        assert (state[2] - initial[2]).norm() > 1e-6
        errors = (torch.stack(energies) - e0) / e0.abs()
        spread = errors.max() - errors.min()
        assert 0 < spread < 1e-4
        assert errors.min() < 0 < errors.max()
        # Bound the change predicted by a least-squares linear trend over
        # the entire 10 ps relative to the peak-to-peak oscillation.
        time = torch.linspace(-0.5, 0.5, steps + 1, dtype=F64)
        trend = (time @ errors) / (time @ time)
        assert trend.abs() < 0.1 * spread
        return spread

    full = oscillation(20.0, 500)
    half = oscillation(10.0, 1000)
    assert 3.8 < full / half < 4.2


@torch.no_grad()
def test_physical_reversal_and_unwrapped_particle_paths():
    # For real, even single-band dispersion, conjugation and momentum
    # reversal with positive dt are equivalent to signed-time inversion.
    h = LatentHamiltonian((12, 12), 1.0)
    step = UnitarySymplecticIntegrator(h)
    z = torch.randn(12, 12, 1, dtype=C128) * 0.1
    r = torch.tensor([[11.99, 4.1]], dtype=F64)
    m = torch.tensor([50.0], dtype=F64)
    p = torch.tensor([[0.08, 0.03]], dtype=F64)
    traj = step.rollout(z, r, p, m, 5.0, 50)
    assert traj.unwrapped_positions[-1, 0, 0] > 12 > traj.positions[-1, 0, 0]
    state = (traj.z[-1].conj(), traj.positions[-1], -traj.momenta[-1])
    for _ in range(50):
        state = step(*state, m, 5.0)
    torch.testing.assert_close(state, (z.conj(), r, -p), atol=1e-12, rtol=0)


def test_single_autograd_kick_and_differentiable_rollouts(monkeypatch):
    h = LatentHamiltonian((6, 6, 4), 1.2, scale=2)
    step = UnitarySymplecticIntegrator(h)
    z = 0.05 * torch.randn(*h.shape, h.channels, dtype=C128)
    r = torch.rand(2, 3, dtype=F64)
    m = torch.tensor([60.0, 70.0], dtype=F64)
    p = 0.02 * torch.randn_like(r)
    calls = []
    grad = torch.autograd.grad

    def counted(*args, **kwargs):
        calls.append(1)
        return grad(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.autograd, "grad", counted)
        kicked, _ = step.kick(z, r, p, 5.0)
        torch.testing.assert_close(kicked.abs(), z.abs(), rtol=0, atol=1e-15)
        assert len(calls) == 1
        trajectory = step.rollout(z, r, p, m, 5.0, 2)
        assert len(calls) == 3
    # Repeated eigenvalues at initialization must admit finite gradients.
    (trajectory.z[-1] - z).abs().square().mean().backward()
    assert all(torch.isfinite(w.grad).all() and w.grad.norm() > 0 for w in h.parameters())
    with torch.inference_mode():
        out = step(z, r, p, m, 5.0)
        torch.testing.assert_close(out[0], trajectory.z[1], atol=1e-13, rtol=0)
    baseline = DissipativeLatentBaseline(h)
    loss = baseline.rollout_loss(trajectory.z.detach(), r, p, m, 5.0)
    loss.backward()
    assert loss > 0 and all(torch.isfinite(w.grad).all() for w in baseline.parameters())


@torch.no_grad()
def test_spgpe_zero_temperature_identity_and_dipole_mutual_friction():
    # A slab averages the bath noise over the length of each vortex line.
    oracle = OTGPEOracle((32, 32), 1.0, slab_thickness=128.0)
    psi = oracle.relax_ground_state(
        vortices=[(13.5, 15.5, -1), (18.5, 15.5, 1)], steps=100, dt_fs=12.0
    )
    h = LatentHamiltonian(oracle.shape, oracle.dx, slab_thickness=128.0)
    step = UnitarySymplecticIntegrator(h)
    cold = SPGPEThermostat(step, 0.0)
    warm = SPGPEThermostat(step, 1.6)
    r = torch.empty(0, 2, dtype=F64)
    m = torch.empty(0, dtype=F64)
    initial = (psi[..., None], r, r)

    def separation(z):
        winding = plaquette_winding(z[..., 0])
        assert winding.abs().sum() == 2
        a, b = (torch.nonzero(winding == sign).squeeze(0) for sign in (-1, 1))
        delta = (a - b).abs()
        return torch.minimum(delta, h.box - delta).norm().item()

    rng = torch.Generator().manual_seed(10)
    before = rng.get_state()
    reference = state = initial
    for _ in range(100):
        reference = step(*reference, m, 40.0)
        state = cold.step(*state, m, 40.0, generator=rng)
        assert all(torch.equal(a, b) for a, b in zip(reference, state))
    assert torch.equal(before, rng.get_state())
    assert separation(initial[0]) == separation(state[0]) == 5.0
    assert not torch.equal(initial[0], state[0])
    for seed in (10, 11):
        rng.manual_seed(seed)
        thermal = initial
        for _ in range(100):
            thermal = warm.step(*thermal, m, 40.0, generator=rng)
        assert 0 < separation(thermal[0]) < separation(state[0])


@torch.no_grad()
def test_projected_noise_drag_and_bath_limits():
    h = LatentHamiltonian((6, 6, 6), 1.0)
    step = UnitarySymplecticIntegrator(h)
    for invalid in (-0.1, T_LAMBDA_K, float("nan")):
        with pytest.raises(ValueError):
            SPGPEThermostat(step, invalid)
    z = torch.zeros(*h.shape, 1, dtype=C128)
    r = torch.empty(0, 3, dtype=F64)
    m = torch.empty(0, dtype=F64)
    bath = SPGPEThermostat(step, 1.6, cutoff_inv_a=0.0)

    def sample(seed):
        return bath.step(z, r, r, m, 5.0, generator=torch.Generator().manual_seed(seed))[0]

    noisy = sample(7)
    assert torch.equal(noisy, sample(7)) and not torch.equal(noisy, sample(8))
    assert (noisy - noisy.mean()).abs().max() < 1e-15
    assert noisy.abs().mean() > 0
    bath = SPGPEThermostat(
        step, 1.6, gamma0=0.0, normal_velocity=[0.001, 0.0, 0.0], impurity_drag_per_fs=1.0
    )
    m = torch.tensor([100.0], dtype=F64)
    r = torch.ones(1, 3, dtype=F64)
    p = torch.zeros_like(r)
    _, _, final = bath.step(z, r, p, m, 10.0, generator=torch.Generator().manual_seed(8))
    assert 0.06 < final[0, 0] < 0.14


@pytest.mark.parametrize("shape", [(36, 30), (18, 12, 15)])
def test_uv_compression_phase_norm_and_training(shape):
    ae = UVComplexAutoencoder(shape, scale_uv=3)
    psi = torch.randn(2, *shape, dtype=C128)
    z, rec = ae(psi)
    assert z.shape == (2, *(n // 3 for n in shape), 1)
    assert z.numel() * 3 ** len(shape) == psi.numel()
    for field in (z, rec):
        n = field.abs().square().flatten(1).mean(1)
        assert (n / psi.abs().square().flatten(1).mean(1) - 1).abs().max() < 1e-13
    phase = torch.exp(1j * torch.tensor([1.34, -0.977], dtype=F64))
    phase = phase.view(2, *[1] * len(shape))
    assert (ae.encode(phase * psi) - phase[..., None] * z).abs().max() < 1e-12
    assert (ae.decode(phase[..., None] * z) - phase * rec).abs().max() < 1e-12
    autoencoder_loss(psi[0], rec[0], z[0], 0.4).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ae.parameters())
    assert all(torch.count_nonzero(x) == 0 for x in ae(0 * psi))


def test_uv_baseband_and_nyquist():
    ae = UVComplexAutoencoder((54, 36), depth=0)
    x = torch.arange(54, dtype=F64)[:, None] * (2 * math.pi / 54)
    wave = torch.exp(6j * x).expand(54, 36).clone()
    z, rec = ae(wave)
    torch.testing.assert_close(z[..., 0], wave[::3, ::3], atol=1e-13, rtol=0)
    torch.testing.assert_close(rec, wave, atol=1e-13, rtol=0)
    mixed = wave + 0.25 * torch.exp(9j * x) + 0.5 * torch.exp(-13j * x)
    # Each signed Nyquist mode enters the shared bin with weight 1/sqrt(2).
    expected = z + (0.25 / math.sqrt(2)) * torch.exp(9j * x[::3])[..., None]
    expected = expected * math.sqrt(1.3125 / 1.03125)
    torch.testing.assert_close(ae.encode(mixed), expected, atol=1e-13, rtol=0)
    torch.testing.assert_close(ae.encode(mixed.conj()), expected.conj(), atol=1e-13, rtol=0)


@pytest.mark.parametrize("shape", [(16, 16), (9, 9, 9)])
def test_uncalibrated_prior_and_learned_dispersion(monkeypatch, shape):
    def forbidden(*args):
        pytest.fail("uncalibrated model must not use oracle density_kernel")

    monkeypatch.setattr("pxd_md_world.superfluid.hamiltonian.density_kernel", forbidden)
    h = LatentHamiltonian(shape, 1.125, init_mode="uncalibrated")
    q = torch.linspace(0, math.pi / h.dx, 512, dtype=F64)
    assert h.kernel.min() == h.kernel.max() > 0 and h.g3 == 0
    assert h.basis.shape[-1] >= 24
    assert (h.learned_bogoliubov_dispersion(q).diff() > 0).all()
    with torch.no_grad():
        h.kinetic_weights.normal_(0, 0.1)
        h.density_weights.normal_(0, 0.005)
        h.impurity_weights.normal_(0, 0.005)
    d = h.dispersion()[..., 0, 0].real
    kernel = h.kernel + h.basis @ h.density_weights[:, 0, 0]
    e = h.learned_bogoliubov_dispersion(h.q.norm(dim=-1))
    torch.testing.assert_close(e.square(), d * (d + 2 * h.rho0 * kernel), atol=1e-17, rtol=0)
    r = torch.rand(1, len(shape), dtype=F64)
    rho = h.rho0 * torch.ones(*shape, 1, dtype=F64)
    assert h.mu_and_force(rho, r)[1].norm() < 1e-13
    state = (0.1 * torch.randn(*rho.shape, dtype=C128), r, torch.zeros_like(r))
    end = UnitarySymplecticIntegrator(h).rollout(*state, torch.ones(1, dtype=F64), 12.0, 2)
    (end.z[-1] - end.z[0]).abs().square().mean().backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in h.parameters())


def test_identification_negative_control(monkeypatch):
    """A contact-only oracle should still have no roton *after* fitting."""
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from he4_train import identify, movies

    oracle = OTGPEOracle((48, 48), 0.375, g3=1.3, impurity_width=1.22, impurity_strength=0.002)
    oracle.kernel.fill_(0.05)
    ae = UVComplexAutoencoder(oracle.shape, depth=0)
    data = [m._replace(field=ae.encode(m.field)) for m in movies(oracle, 21, True)]
    h = LatentHamiltonian(ae.coarse_shape, 1.125, init_mode="uncalibrated")
    identify(h, data)
    q = torch.linspace(0.4, 2.5, 256, dtype=F64)
    fitted = h.kernel[0, 0] + h.radial_basis(q) @ h.density_weights[:, 0, 0]
    torch.testing.assert_close(fitted, torch.full_like(q, 0.05), rtol=0.01, atol=0)
    assert (h.learned_bogoliubov_dispersion(q).diff() > 0).all()
    assert h.g3.item() == pytest.approx(1.3, rel=0.05)
    assert h.impurity_form()[0, 0].item() == pytest.approx(oracle.core[0, 0].item() / 9, rel=0.05)


@torch.no_grad()
def test_towed_impulse_and_free_macrostep(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from he4_run import DT, Propagator

    o = OTGPEOracle((18, 18), 0.375)
    r = torch.tensor([[2.3, 3.4]], dtype=F64)
    m = torch.tensor([107.87], dtype=F64)
    p = torch.tensor([[0.13, 0]], dtype=F64)
    z = o.relax_ground_state(r, steps=8)
    run = Propagator(o, (z, r, p), m, tow=True)
    free = Propagator(o, (z, r, p), m)
    expectation = (z, r, p)
    impulse = torch.zeros_like(p)
    for _ in range(DT):
        expectation = o.step(*expectation, m, 1.0)
        z, _, updated = o.step(z, r, p, m, 1.0)
        impulse += (updated - p) / ACCEL
        r = r + p / m[:, None]
    torch.testing.assert_close(run.advance(1), (z, r, p))
    torch.testing.assert_close(run.impulse, impulse)
    torch.testing.assert_close(free.advance(1), expectation)
