"""Compare the frozen electronic trial, forces and phonons to the live oracle."""

from dataclasses import replace

import pytest
import torch
from pxd_epc.variational_scf import solve_variational_scf

from pxd_md_world import XLBOMDState, build_latent_anchor, solve_variational_scf_warm


def _displacement(anchor, scale):
    return scale * torch.randn(
        anchor.tau.shape, dtype=anchor.tau.dtype, generator=torch.Generator().manual_seed(10)
    )


def test_anchor_matches_oracle_and_caches_integer_images(oracle, atoms, anchor):
    assert anchor.n_oracle_calls == 1 + 6 * len(atoms)
    full = oracle.extract_state(atoms)
    for name in ("pos", "cell", "masses", "z", "coeff", "delta_coeff_scf", "edge_index"):
        torch.testing.assert_close(getattr(anchor.reference, name), getattr(full, name))
    assert torch.equal(anchor.cell_shifts, anchor.cell_shifts.round())
    assert anchor.cell_shifts.abs().max() > 0
    zero = torch.zeros_like(anchor.tau)
    torch.testing.assert_close(anchor.scf.edge_vectors(zero), full.edge_vec)
    # Using the final relaxed electrostatics as the trial field double counts
    # multipoles. The true anchored reference shift is already stationary.
    assert not torch.equal(anchor.screening_ref["phi"], full.phi)
    ref = anchor.evaluate(zero)
    assert ref.scf_iters == 0
    torch.testing.assert_close(ref.delta_coeff, full.delta_coeff_scf, rtol=0, atol=0)
    torch.testing.assert_close(ref.energy, full.energy, rtol=0, atol=1e-14)
    torch.testing.assert_close(ref.forces, full.forces, rtol=0, atol=1e-13)


def test_asr_translation_and_live_geometry(anchor):
    h = anchor.residual_hessian
    assert torch.equal(h, h.T)
    assert h.reshape(3 * len(anchor.z), -1, 3).sum(1).abs().max() < 1e-14
    assert anchor.residual_forces.sum(0).abs().max() < 1e-14
    u = _displacement(anchor, 0.02)
    f0 = anchor.scf(torch.zeros_like(u))
    f = anchor.scf(u)
    assert not torch.equal(f.kappa, f0.kappa)
    assert not torch.equal(f.y, f0.y)
    assert not torch.equal(f.drive, f0.drive)
    assert not torch.equal(f.sine, f0.sine)
    torch.testing.assert_close(f.cosine, (f.g @ (anchor.tau + u).T).cos())
    i, j = anchor.edge_index
    torch.testing.assert_close(anchor.scf.edge_vectors(u), anchor.reference.edge_vec + u[j] - u[i])
    for displacement in (u, torch.zeros_like(u)):
        a = anchor.evaluate(displacement)
        b = anchor.evaluate(displacement + u.new_tensor([4.2, -0.8, 1.3]))
        torch.testing.assert_close(b.energy, a.energy, atol=1e-14, rtol=0)
        torch.testing.assert_close(b.forces, a.forces, atol=1e-13, rtol=0)
        assert b.forces.sum(0).abs().max() < 1e-13


def test_warm_convergence_and_exact_energy_history(anchor):
    f = anchor.scf(_displacement(anchor, 1e-3))
    cfg = anchor.scf.config
    cold, info = solve_variational_scf(f, cfg)
    unseeded, diagnostics = solve_variational_scf_warm(f, cfg)
    torch.testing.assert_close(unseeded, cold, rtol=0, atol=0)
    assert diagnostics["scf_iters"] == info["scf_iters"]
    seed = anchor.delta_coeff_ref.clone()
    warm, diag = solve_variational_scf_warm(f, cfg, seed)
    assert torch.equal(seed, anchor.delta_coeff_ref)
    assert diag["scf_converged"] and diag["scf_residual_rms"] <= 1e-11
    assert 0 < diag["scf_iters"] <= 2 < info["scf_iters"]
    torch.testing.assert_close(warm, cold, rtol=0, atol=1e-10)
    history = diag["scf_energy_history"]
    assert len(history) == diag["scf_iters"] + 1
    assert (history.diff() <= 0).all()
    torch.testing.assert_close(history[0], f.energy(seed), rtol=0, atol=1e-19)
    torch.testing.assert_close(history[-1], f.energy(warm), rtol=0, atol=1e-19)
    cached, diag = solve_variational_scf_warm(f, cfg, warm)
    assert diag["scf_iters"] == 0 and cached.data_ptr() != warm.data_ptr()
    # A large, nonstationary seed exercises the nonlinear XC remainder.
    displaced, diag = solve_variational_scf_warm(f, cfg, seed + 0.25)
    assert diag["scf_converged"] and (diag["scf_energy_history"].diff() <= 0).all()
    torch.testing.assert_close(displaced, cold, rtol=0, atol=2e-10)


def test_hellmann_feynman_without_pcg(anchor, monkeypatch):
    def no_response(*args, **kwargs):
        pytest.fail("The stationary SCF energy should not require PCG for first derivatives")

    monkeypatch.setattr("pxd_epc.variational_scf._pcg_solve", no_response)
    u = _displacement(anchor, 0.03)
    direction = u / u.norm()
    step = 1e-4

    def relaxation(d):
        f = anchor.scf(d)
        x, info = solve_variational_scf_warm(f, anchor.scf.config, anchor.delta_coeff_ref)
        assert info["scf_converged"]
        return f.energy(x)

    # Compare the small SCF contribution itself, independent of the much
    # larger residual Taylor terms.
    live = u.requires_grad_()
    (force,) = torch.autograd.grad(-relaxation(live), live)
    fd = (relaxation(u - step * direction) - relaxation(u + step * direction)) / (2 * step)
    assert fd.abs() > 1e-12
    torch.testing.assert_close((force * direction).sum(), fd, rtol=1e-4, atol=2e-15)
    with torch.inference_mode():
        pred = anchor.evaluate(u)
    plus = anchor.evaluate(u + step * direction)
    minus = anchor.evaluate(u - step * direction)
    fd = (minus.energy - plus.energy) / (2 * step)
    torch.testing.assert_close((pred.forces * direction).sum(), fd, rtol=0, atol=2e-11)


def test_autograd_anchor_full_force_jacobian(oracle, atoms, anchor):
    before = oracle.force_calls
    exact = build_latent_anchor(oracle, atoms, hessian_method="autograd")
    assert oracle.force_calls - before == exact.n_oracle_calls == 1
    assert not any(
        item.requires_grad
        for item in vars(exact.reference).values()
        if isinstance(item, torch.Tensor)
    )
    torch.testing.assert_close(exact.residual_hessian, anchor.residual_hessian, rtol=0, atol=3e-6)
    zero = torch.zeros_like(exact.tau)
    # Compare every matrix element, including the electronic response, to
    # an independent full PxD calculation with live caller coordinates.
    full = torch.autograd.functional.jacobian(
        lambda pos: -oracle.extract_state(exact.reference.graph_at(pos), create_graph=True).forces,
        exact.tau,
    )
    latent = torch.autograd.functional.jacobian(
        lambda u: -exact.evaluate(u, create_graph=True).forces, zero
    )
    torch.testing.assert_close(latent, full, rtol=0, atol=1e-10)
    fixed = torch.autograd.functional.hessian(
        lambda u: exact.scf(u).energy(exact.delta_coeff_ref), zero
    )
    assert (full - fixed - exact.residual_hessian.view_as(full)).abs().max() > 1e-11


def test_nonstationary_forces_rejected(anchor, monkeypatch):
    f = anchor.scf(_displacement(anchor, 0.02))
    config = replace(anchor.scf.config, max_scf_iters=0)
    seed = torch.zeros_like(f.drive)
    _, diag = solve_variational_scf_warm(f, config, seed)
    assert not diag["scf_converged"]
    with pytest.raises(ValueError, match="x_init"):
        solve_variational_scf_warm(f, config, seed[:, 0])
    with pytest.raises(ValueError, match="finite"):
        solve_variational_scf_warm(f, config, torch.full_like(seed, torch.nan))
    monkeypatch.setattr(anchor.scf, "config", config)
    with pytest.raises(RuntimeError, match="did not converge"):
        anchor.evaluate(torch.zeros_like(anchor.tau), seed)


@pytest.mark.parametrize(
    "order,scale,weights",
    [(0, 0.0, []), (3, 0.150, [-2, 3, 0, -1]), (5, 0.018, [-6, 14, -8, -3, 4, -1])],
)
def test_xl_verlet_stencils(order, scale, weights):
    seed = torch.tensor([0.2, 0.1], dtype=torch.float64, requires_grad=True)
    xl = XLBOMDState(seed, omega_sq=1.7, dissipative_order=order)
    history = [seed.detach()] * 6
    for k in range(10):
        root = torch.sin(seed + k)
        update = 2 * history[0] - history[1] + 1.7 * (root.detach() - history[0])
        update += scale * sum(w * x for w, x in zip(weights, history))
        history.insert(0, update)
        pred = xl.advance(root)
        assert not pred.requires_grad
        torch.testing.assert_close(pred, update, atol=1e-14, rtol=0)
