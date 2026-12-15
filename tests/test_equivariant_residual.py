"""Exercise the anharmonic head away from its zero-initialized limit."""

import pytest
import torch

from pxd_md_world.residual import EquivariantAnharmonicResidual, train_anharmonic_residual


@pytest.fixture
def head(oracle):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(59)
        return EquivariantAnharmonicResidual(channels=6, cutoff=oracle.cutoff).double()


@pytest.fixture
def motion():
    return torch.tensor(
        [[0.12, 0.03, -0.05], [-0.04, -0.05, 0.02], [0.02, -0.08, 0.07]],
        dtype=torch.float64,
    )


def _activate(head):
    torch.nn.init.normal_(head.readout.weight, std=0.4, generator=torch.Generator().manual_seed(6))


def _energy(head, state, u):
    i, j = state.edge_index
    vec = state.edge_vec + (u[j] - u[i])
    return head(u, state.h_1, state.s_1, state.delta_coeff_scf, state.edge_index, vec)


def test_zero_readout_and_harmonic_limit(head, oracle, atoms, motion):
    state = oracle.extract_state(atoms)
    u = motion.requires_grad_()
    energy = _energy(head, state, u)
    assert energy.item() == 0
    assert torch.count_nonzero(torch.autograd.grad(energy, u)[0]) == 0

    _activate(head)
    zero = torch.zeros_like(u, requires_grad=True)
    energy = _energy(head, state, zero)
    assert energy.item() == 0
    assert torch.count_nonzero(torch.autograd.grad(energy, zero)[0]) == 0
    hessian = torch.autograd.functional.hessian(lambda x: _energy(head, state, x), zero)
    assert torch.count_nonzero(hessian) == 0


def test_o3_permutation_and_translation(head, oracle, atoms, motion):
    _activate(head)

    def evaluate(structure, u):
        state = oracle.extract_state(structure)
        u = u.detach().requires_grad_()
        energy = _energy(head, state, u)
        return energy, -torch.autograd.grad(energy, u)[0]

    energy, forces = evaluate(atoms, motion)
    assert energy.abs() > 1e-8
    assert forces.norm() > 1e-6
    assert forces.sum(0).norm() < 1e-13
    rotation, _ = torch.linalg.qr(
        torch.randn(3, 3, dtype=motion.dtype, generator=torch.Generator())
    )
    order = [1, 2, 0]
    for r in (rotation, -rotation):
        transformed = atoms[order]
        transformed.positions[:] = transformed.positions @ r.numpy().T
        transformed.set_cell(transformed.cell.array @ r.numpy().T)
        e, f = evaluate(transformed, motion[order] @ r.T + 0.37)
        torch.testing.assert_close(e, energy, rtol=0, atol=1e-12)
        torch.testing.assert_close(f, forces[order] @ r.T, rtol=0, atol=1e-11)


def test_coupled_force_matches_energy_difference(anchor, head, motion):
    base = anchor.evaluate(motion)
    initial = anchor.evaluate(motion, residual=head)
    torch.testing.assert_close(initial.energy, base.energy, atol=1e-13, rtol=0)
    torch.testing.assert_close(initial.forces, base.forces, atol=1e-12, rtol=0)
    _activate(head)
    # Increase the sensitivity to the 1e-4-scale shifts so detaching the
    # electronic root in the learned correction would fail this check.
    with torch.no_grad():
        head.polar.weight[:, -3:].mul_(1000)
        head.shear.weight[:, -3:].mul_(1000)
    pred = anchor.evaluate(motion, residual=head)
    assert (pred.forces - base.forces).norm() > 1e-6
    assert pred.forces.sum(0).norm() < 1e-12
    direction = motion / motion.norm()
    step = 1e-5
    plus = anchor.evaluate(motion + step * direction, residual=head)
    minus = anchor.evaluate(motion - step * direction, residual=head)
    fd = (minus.energy - plus.energy) / (2 * step)
    torch.testing.assert_close((pred.forces * direction).sum(), fd, rtol=1e-8, atol=1e-10)


def test_training_reuses_oracle_labels_and_freezes_oracle(anchor, head, motion):
    frames = torch.stack((motion, -motion))
    before = anchor.oracle.force_calls
    history = train_anharmonic_residual(head, anchor, frames, epochs=5)
    assert anchor.oracle.force_calls - before == len(frames)
    assert len(history) == 5 and history[-1] < history[0]
    assert head.readout.weight.norm() > 0
    assert all(not p.requires_grad and p.grad is None for p in anchor.oracle.parameters())


def test_bad_training_data_is_rejected_before_labelling(anchor, head, motion):
    before = anchor.oracle.force_calls
    with pytest.raises(ValueError, match="frames"):
        train_anharmonic_residual(head, anchor, motion)
    with pytest.raises(ValueError, match="weights"):
        train_anharmonic_residual(head, anchor, motion[None], energy_weight=0, force_weight=0)
    assert anchor.oracle.force_calls == before
