"""v0.2.0 reliability checks on FP64 standalone PxD and the archived small head."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pxd_epc.graph import find_periodic_neighbors

from pxd_md_world import (
    AnchorPool,
    EquivariantAnharmonicResidual,
    LatentMDConfig,
    LatentVariationalMD,
    ShortRangeRepulsion,
    evaluate_blend,
    sample_thermal_and_ood_displacements,
    train_anharmonic_residual,
    train_residual_stage2_rollout,
)
from pxd_md_world.repulsion import PeriodicPairs
from pxd_md_world.residual import _verlet


def _wall_value_and_force(wall, positions):
    x = positions.detach().requires_grad_()
    value = wall(x)
    return value.detach(), -torch.autograd.grad(value, x)[0]


def test_repulsion_exact_harmonic_limit_and_anchor_coupling(anchor):
    wall = ShortRangeRepulsion(anchor)
    with pytest.raises(ValueError, match="reference site"):
        wall(torch.cat((anchor.tau, anchor.tau)))
    value, force = _wall_value_and_force(wall, anchor.tau)
    assert value == 0
    assert torch.count_nonzero(force) == 0
    assert torch.count_nonzero(torch.autograd.functional.hessian(wall, anchor.tau)) == 0

    u = torch.zeros_like(anchor.tau)
    u[1] = 0.3 * (anchor.tau[2] - anchor.tau[1])
    value, force = _wall_value_and_force(wall, anchor.tau + u)
    assert value > 0 and force.norm() > 0
    base = anchor.evaluate(u)
    guarded = anchor.evaluate(u, repulsion=wall)
    torch.testing.assert_close(guarded.energy - base.energy, value, atol=1e-12, rtol=0)
    torch.testing.assert_close(guarded.forces - base.forces, force, atol=1e-12, rtol=0)


def test_repulsion_periodicity_o3_translation_and_finite_difference(anchor):
    wall = ShortRangeRepulsion(anchor)
    x = anchor.tau.clone()
    x[1] += 0.3 * (x[2] - x[1])
    value, force = _wall_value_and_force(wall, x)
    assert value > 0 and force.sum(0).norm() < 1e-13
    axes = torch.eye(x.numel(), dtype=x.dtype).reshape(-1, *x.shape)
    h = 1e-6
    fd = torch.stack([(wall(x - h * d) - wall(x + h * d)) / (2 * h) for d in axes])
    assert (force.flatten() - fd).abs().max() < 1e-7

    x[1] += 4 * anchor.cell[0] - 5 * anchor.cell[2]
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=x.dtype, generator=torch.Generator()))
    for rotation in (q, -q):
        ref = SimpleNamespace(tau=anchor.tau @ rotation, cell=anchor.cell @ rotation, z=anchor.z)
        transformed = ShortRangeRepulsion(ref)
        e, f = _wall_value_and_force(transformed, x @ rotation + 0.729)
        torch.testing.assert_close(e, value, atol=1e-12, rtol=0)
        torch.testing.assert_close(f, force @ rotation, atol=1e-11, rtol=0)


def test_repulsion_species_cutoffs_and_monotonic_compression():
    # The nearest H-S pair starts outside a 4 Å oracle graph. Its 6 Å
    # reference minimum sets a different switch than the 2 Å H-H minimum.
    ref = SimpleNamespace(
        tau=torch.tensor([[0, 0, 0], [2, 0, 0], [8, 0, 0]], dtype=torch.float64),
        cell=30 * torch.eye(3, dtype=torch.float64),
        z=torch.tensor([1, 1, 16]),
    )
    wall = ShortRangeRepulsion(ref)
    x = ref.tau.clone()
    x[2, 0] = 7
    torch.testing.assert_close(wall(x), x.new_tensor(10 * (5.1 / 5 - 1) ** 3))
    x = ref.tau.clone()
    x[1, 0] = 1.7
    assert wall(x) == 0
    assert torch.count_nonzero(torch.autograd.functional.hessian(wall, x)) == 0
    previous = 0.0
    for distance in (1.699, 1.5, 1.0, 0.5, 0.1, 0.01, 0.001):
        x[1, 0] = distance
        energy, force = _wall_value_and_force(wall, x)
        assert energy > previous and force[1, 0] > 0
        previous = energy
    assert previous > 1e10


def test_periodic_pairs_skew_cell_and_multiple_images():
    # The nearest image requires a nontrivial integer combination of the
    # original basis. Both opposite images of the live pair enter the wall.
    ref = SimpleNamespace(
        tau=torch.tensor([[0, 0, 0], [0, 4, 0]], dtype=torch.float64),
        cell=torch.tensor([[2, 0, 0], [18, 10, 0], [0, 0, 10]], dtype=torch.float64),
        z=torch.tensor([1, 16]),
    )
    x = ref.tau.clone()
    x[1] = x.new_tensor([1, 10, 0])
    pairs = PeriodicPairs(ref)
    assert pairs.r_min_ref == 2
    assert pairs.min_distance(x) == 1
    expected = 2 * 10 * ((3.4 / 1 - 1) ** 3 + (3.4 / 3 - 1) ** 3)
    torch.testing.assert_close(ShortRangeRepulsion(ref)(x), x.new_tensor(expected))


@pytest.mark.parametrize("width,count", [(16, 11632), (32, 41696), (64, 157120), (128, 609152)])
def test_scalable_residual_and_legacy_checkpoint(width, count):
    head = EquivariantAnharmonicResidual() if width == 32 else EquivariantAnharmonicResidual(width)
    assert head.channels == width and sum(p.numel() for p in head.parameters()) == count
    if width == 16:
        path = Path(__file__).resolve().parents[1] / "outputs/hyd81_residual.pt"
        old = torch.load(path, map_location="cpu", weights_only=True)
        head.load_state_dict(old["state_dict"], strict=True)
        assert head.readout.weight.norm() > 0


def test_ood_sampler_seed_com_and_periodic_compression(anchor):
    h = torch.eye(anchor.tau.numel(), dtype=anchor.tau.dtype) * 12

    def draw(ood, temp=(150.0, 300.0, 600.0)):
        return sample_thermal_and_ood_displacements(
            anchor,
            16,
            temperatures_K=temp,
            seed=41,
            hessian=h,
            ood_fraction=ood,
            compression_ratio=0.81,
            amplification=1.7,
        )

    rng = torch.random.get_rng_state()
    samples = draw(0.5)
    torch.testing.assert_close(samples, draw(0.5), atol=0, rtol=0)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert (samples * anchor.masses[:, None]).sum(dim=1).abs().max() < 1e-13
    thermal = draw(0)
    torch.testing.assert_close(samples[:8], thermal[:8])
    torch.testing.assert_close(samples[8:12], thermal[8:12] * 1.7)
    torch.testing.assert_close(draw(0, (600.0,)), 2 * draw(0, (150.0,)))
    r0 = anchor.reference.edge_vec.norm(dim=1)
    for u in samples[12:]:
        ratios = anchor.scf.edge_vectors(u).norm(dim=1) / r0
        assert (ratios - 0.81).abs().min() < 1e-12


@pytest.fixture
def fit_inputs(anchor):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(59)
        head = EquivariantAnharmonicResidual(6, anchor.oracle.cutoff).double()
    motion = anchor.tau.new_tensor([[0.12, 0.03, -0.05], [-0.04, -0.05, 0.02], [0.02, -0.08, 0.07]])
    return head, torch.stack([motion * r for r in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2)])


def test_validation_checkpoint_and_label_reuse(anchor, fit_inputs):
    head, frames = fit_inputs
    calls = anchor.oracle.force_calls
    history = train_anharmonic_residual(head, anchor, frames, epochs=3, batch_size=2)
    assert anchor.oracle.force_calls == calls + len(frames)
    assert sorted(history.train_indices + history.val_indices) == list(range(len(frames)))
    assert len(history.val_indices) == 1
    assert len(history.metrics) == 4
    for m in history.metrics:
        for split in ("train", "val"):
            assert m[split + "_loss"] == pytest.approx(
                m[split + "_energy_rmse"] ** 2 + m[split + "_force_rmse"] ** 2
            )
    best = min(history.metrics, key=lambda row: row["val_loss"])
    assert best["val_loss"] < history.metrics[0]["val_loss"]
    assert history.best_epoch == best["epoch"]
    u = frames[history.val_indices[0]]
    ref = anchor.oracle.extract_state(anchor.reference.graph_at(anchor.tau + u))
    pred = anchor.evaluate(u, residual=head)
    assert abs(float(pred.energy - ref.energy)) / len(u) == pytest.approx(best["val_energy_rmse"])
    assert (pred.forces - ref.forces).square().mean().sqrt().item() == pytest.approx(
        best["val_force_rmse"]
    )


def test_explicit_validation_is_held_out_even_when_train_loss_falls(anchor, fit_inputs):
    head, frames = fit_inputs
    with pytest.raises(ValueError, match="disjoint"):
        train_anharmonic_residual(head, anchor, frames, val_displacements=frames[:1])
    # Validation at the reference has exactly zero error for every readout.
    # An optimizer selecting by training loss would keep the later nonzero weights.
    val = torch.zeros_like(frames[:1])
    history = train_anharmonic_residual(head, anchor, frames[:2], val_displacements=val, epochs=2)
    assert history.metrics[-1]["train_loss"] < history.metrics[0]["train_loss"]
    assert history.val_indices == [2] and history.best_epoch == 0
    assert torch.count_nonzero(head.readout.weight) == 0


def test_stage2_gradients_from_future_positions_and_velocities_alone(anchor, fit_inputs):
    head, frames = fit_inputs
    calls = anchor.oracle.force_calls
    # Turn off all single-frame supervision. Only integration can update the head.
    history = train_residual_stage2_rollout(
        head,
        anchor,
        frames[3:4],
        epochs=3,
        lr=0.001,
        rollout_steps=4,
        dt_fs=0.5,
        energy_weight=0,
        force_weight=0,
        lambda_r=1e4,
        lambda_v=1e4,
        lambda_c=0,
        repulsion=ShortRangeRepulsion(anchor),
    )
    assert anchor.oracle.force_calls == calls + 5
    for metric in ("position_rmse", "velocity_rmse", "loss"):
        assert 0 < history.metrics[-1][metric] < history.metrics[0][metric]
    grad = head.readout.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    assert all(p.grad is None for p in anchor.oracle.parameters())


def test_stage2_combined_loss_includes_positive_collision_term(anchor, fit_inputs):
    head, frames = fit_inputs
    kwargs = dict(energy_weight=2.0, force_weight=3.0, lambda_r=4.0, lambda_v=5.0, lambda_c=6.0)
    hist = train_residual_stage2_rollout(
        head,
        anchor,
        frames[:1],
        torch.zeros_like(frames[:1]),
        epochs=1,
        min_safe_dist=2.0,
        **kwargs,
    )
    for m in hist.metrics:
        assert m["collision_loss"] > 0
        assert m["loss"] == pytest.approx(
            2 * m["energy_rmse"] ** 2
            + 3 * m["force_rmse"] ** 2
            + 4 * m["position_rmse"] ** 2
            + 5 * m["velocity_rmse"] ** 2
            + 6 * m["collision_loss"]
        )
    with pytest.raises(ValueError, match="rollout_steps"):
        train_residual_stage2_rollout(head, anchor, frames, rollout_steps=3)


def test_rollout_endpoint_parameter_derivative_matches_fd(anchor, fit_inputs):
    """All four drifts and eight half-kicks contribute to this derivative."""
    head, frames = fit_inputs
    weight = head.readout.weight
    with torch.no_grad():
        weight.fill_(0.03)

    def endpoint(graph):
        u, v, _, _ = list(
            _verlet(anchor, frames[-1], frames[0] / 10, 0.5, 4, residual=head, create_graph=graph)
        )[-1]
        return (u + v).square().sum()

    (gradient,) = torch.autograd.grad(endpoint(True), weight)
    assert gradient.norm() > 1e-8
    direction = gradient / gradient.norm()
    h = 1e-5
    with torch.no_grad():
        weight.add_(h * direction)
        plus = endpoint(False)
        weight.sub_(2 * h * direction)
        minus = endpoint(False)
    torch.testing.assert_close(gradient.norm(), (plus - minus) / (2 * h), atol=1e-10, rtol=1e-6)


def test_blend_quintic_product_rule_and_endpoints(anchor):
    # A known constant energy offset makes the entire extra force come from
    # the weight derivative. A force-only interpolation would fail this test.
    b = replace(anchor, residual_energy=anchor.residual_energy + 0.03)
    direction = torch.zeros_like(anchor.tau)
    direction[0, 0], direction[1, 0] = 1.0, -1.0
    width = 0.08
    direction *= width * len(direction) ** 0.5 / direction.norm()

    def evaluate(pos, create_graph=False):
        return evaluate_blend(
            anchor,
            b,
            pos,
            start_positions=anchor.tau,
            blend_width_A=width,
            create_graph=create_graph,
        )

    for t, endpoint in ((0, anchor), (1.05, b)):
        pos = anchor.tau + t * direction
        state = evaluate(pos)
        reference = endpoint.evaluate(pos - endpoint.tau)
        torch.testing.assert_close(state.energy, reference.energy)
        torch.testing.assert_close(state.forces, reference.forces)

    s = 0.38
    pos = (anchor.tau + s * direction).requires_grad_()
    state = evaluate(pos, create_graph=True)
    weight = 10 * s**3 - 15 * s**4 + 6 * s**5
    first = anchor.evaluate(pos - anchor.tau)
    torch.testing.assert_close(state.energy, first.energy + 0.03 * weight, rtol=0, atol=1e-12)
    assert (state.forces - first.forces).abs().max() > 0.01
    (gradient,) = torch.autograd.grad(state.energy, pos)
    torch.testing.assert_close(state.forces, -gradient, rtol=0, atol=1e-12)
    assert state.forces.sum(0).abs().max() < 1e-12

    h = 1e-5
    basis = torch.eye(pos.numel(), dtype=pos.dtype).reshape(-1, *pos.shape)
    fd = torch.stack(
        [(evaluate(pos - h * e).energy - evaluate(pos + h * e).energy) / (2 * h) for e in basis]
    )
    torch.testing.assert_close(state.forces.flatten(), fd, rtol=0, atol=1e-7)


def test_skin_and_stride_skip_graph_below_threshold(anchor, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Rebuilt graph inside skin or outside monitor stride")

    monkeypatch.setattr("pxd_md_world.integrator.find_periodic_neighbors", unexpected)
    # At step 0 the graph is inside the skin. At step 1 the geometry leaves
    # both thresholds, but the next scheduled check is step 2.
    cfg = LatentMDConfig(
        steps=1,
        dt_fs=0.5,
        reanchor_radius=0.01,
        neighbor_skin_A=0.02,
        monitor_stride=2,
        remove_com=False,
    )
    v = torch.zeros_like(anchor.tau)
    v[0, 0] = 0.06
    result = LatentVariationalMD(anchor, cfg).run(v)
    assert (result.positions[1] - anchor.tau).norm(dim=1).max() > cfg.reanchor_radius
    assert not result.reanchor_events and not result.n_oracle_calls


def test_topology_change_blended_switch_and_cache_return(anchor):
    u = torch.zeros_like(anchor.tau)
    u[0, 0] = 0.36
    v = torch.zeros_like(u)
    v[0, 0] = -0.06
    edges, shifts = find_periodic_neighbors(
        (anchor.tau + u).numpy(), anchor.cell.numpy(), anchor.oracle.cutoff
    )
    assert not (
        torch.equal(anchor.edge_index, torch.from_numpy(edges))
        and torch.equal(anchor.cell_shifts, torch.from_numpy(shifts))
    )
    pool = AnchorPool(anchor, capacity=2)
    cfg = LatentMDConfig(steps=0, neighbor_skin_A=0.5)
    hard = LatentVariationalMD(anchor, cfg, anchor_pool=pool).run(v, u0=u)
    assert hard.n_reanchors == 1 and hard.n_oracle_calls == anchor.n_oracle_calls
    assert len(pool) == 2
    (jump,) = hard.reanchor_events
    assert jump["reason"] == "topology" and jump["action"] == "rebuild"
    assert abs(jump["energy_jump_eV"]) > 1e-4
    assert jump["force_jump_eV_A"] > 1e-3

    cfg = LatentMDConfig(
        steps=10, dt_fs=0.5, reanchor_radius=0.35, return_radius_A=0.30, blend_width_A=0.05
    )
    smooth = LatentVariationalMD(anchor, cfg, anchor_pool=pool).run(v, u0=u)
    assert smooth.n_reanchors == smooth.n_oracle_calls == 0
    assert smooth.n_cache_hits == 2
    entry, back = smooth.reanchor_events
    assert entry["step"] == 0 < entry["blend_end_step"] < back["step"]
    assert back["reason"] == "return" and back["action"] == "restore"
    assert back["blend_end_step"] <= cfg.steps
    for name in ("energy_jump_eV", "force_jump_eV_A"):
        assert entry[f"raw_{name}"] == pytest.approx(jump[name], abs=1e-12)
        assert entry[name] == back[name] == 0.0
    # Check the completed transition against the original expansion at the
    # actual final coordinates, independently of the diagnostic counters.
    final = anchor.evaluate(smooth.positions[-1] - anchor.tau)
    torch.testing.assert_close(smooth.forces[-1], final.forces, atol=1e-12, rtol=0)


def test_consecutive_triggers_preserve_the_full_blended_potential(anchor):
    # Three consecutive triggers, each before the preceding weight reaches 1.
    pool = AnchorPool(anchor)
    cfg = LatentMDConfig(
        steps=2, dt_fs=0.5, reanchor_radius=0.02, blend_width_A=0.05, remove_com=False
    )
    v = torch.zeros_like(anchor.tau)
    v[0, 0] = 0.06
    run = LatentVariationalMD(anchor, cfg, anchor_pool=pool).run(v, u0=v)
    events = run.reanchor_events
    assert [e["step"] for e in events] == [0, 1, 2]
    assert all(e["blend_end_step"] is None for e in events)
    assert all(e["energy_jump_eV"] == e["force_jump_eV_A"] == 0 for e in events)

    # Independent scalar composition at step 2. The newest branch has zero
    # weight and slope, but both previous switches have nonzero gradients.
    x = run.positions[-1].detach().requires_grad_()
    energy = anchor.evaluate(x - anchor.tau, create_graph=True).energy
    for origin, target in zip(run.positions[:2], pool._anchors[1:3]):
        delta = x - origin
        s = (delta - delta.mean(0)).norm() / (len(x) ** 0.5 * cfg.blend_width_A)
        assert 0 < s < 1
        w = 10 * s**3 - 15 * s**4 + 6 * s**5
        new = target.evaluate(x - target.tau, create_graph=True).energy
        energy = (1 - w) * energy + w * new
    torch.testing.assert_close(energy, run.potential_energies_eV[-1], atol=1e-11, rtol=0)
    expected = -torch.autograd.grad(energy, x)[0]
    torch.testing.assert_close(expected, run.forces[-1], atol=1e-10, rtol=0)


def test_periodic_min_pair_trigger_preserves_original_wall(anchor):
    edge = anchor.reference.edge_vec
    k = edge.norm(dim=1).argmin()
    i, j = anchor.edge_index[:, k]
    assert i != j
    u = torch.zeros_like(anchor.tau)
    u[i] = 0.20 * edge[k]
    wall = ShortRangeRepulsion(anchor)
    cfg = LatentMDConfig(steps=0, min_pair_ratio=0.85)
    pool = AnchorPool(anchor)
    guarded = LatentVariationalMD(anchor, cfg, anchor_pool=pool, repulsion=wall).run(u0=u)
    (event,) = guarded.reanchor_events
    assert event["reason"] == "min_pair"
    assert event["min_pair_dist_A"] < cfg.min_pair_ratio * edge[k].norm()
    assert guarded.n_reanchors == 1
    plain = LatentVariationalMD(anchor, cfg, anchor_pool=pool).run(u0=u)
    assert plain.n_cache_hits == 1 and plain.n_oracle_calls == 0
    pos = (anchor.tau + u).requires_grad_()
    energy = wall(pos)
    assert energy > 0
    (force,) = torch.autograd.grad(-energy, pos)
    torch.testing.assert_close(
        guarded.potential_energies_eV[0] - plain.potential_energies_eV[0], energy
    )
    torch.testing.assert_close(guarded.forces[0] - plain.forces[0], force)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"monitor_stride": 0},
        {"min_pair_ratio": 1.1},
        {"neighbor_skin_A": -1},
        {"blend_width_A": float("nan")},
        {"anchor_cache_size": -1},
        {"return_radius_A": 0.4, "reanchor_radius": 0.3},
    ],
)
def test_invalid_monitor_config(kwargs):
    with pytest.raises(ValueError):
        LatentMDConfig(**kwargs)
