"""Repeat the complete scaling measurement with GPU activation checkpointing.

Retain both the native result (including the exception texts) and this second
protocol. No model weights, neighbors, precision, or solver settings change.
"""

import socket
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

if socket.gethostname().startswith("login"):
    raise SystemExit("Requires a scheduled GPU node via jsub")

import numpy as np
import torch
from paper_scaling import _reset, mgo_supercell, run_scaling
from run_hyd81_300k_gpu_bench import log
from torch.utils.checkpoint import checkpoint


def _checkpointed(forward, rotation):
    def wrapped(*args, **kwargs):
        # The two parity forwards mutate the SAME rotation cache. Replaying
        # the first with the second's Wigner matrices would corrupt forces.
        matrices = rotation.wigner, rotation.wigner_inv

        def replay(*values):
            previous = rotation.wigner, rotation.wigner_inv
            try:
                rotation.wigner, rotation.wigner_inv = matrices
                return forward(*values, **kwargs)
            finally:
                rotation.wigner, rotation.wigner_inv = previous

        return checkpoint(replay, *args, use_reentrant=False)

    return wrapped


@contextmanager
def recompute_blocks(model):
    """Keep the normal module output hooks. Replay only block internals."""
    if model.training or any(model.gradient_checkpointing_block_list):
        raise ValueError("Expected the native frozen EqV3 inference configuration")
    with ExitStack() as stack:
        for block in model.blocks:
            stack.enter_context(
                patch.object(block, "forward", _checkpointed(block.forward, model.so3_rotation))
            )
        yield


def validate(oracle, model, seed):
    """Test a non-centrosymmetric displaced frame before collecting timings."""
    atoms = mgo_supercell(2)
    atoms.positions += np.random.default_rng(seed).normal(0, 0.055, atoms.positions.shape)
    native = oracle.extract_state(atoms)
    with recompute_blocks(model):
        replay = oracle.extract_state(atoms)
    e = float((replay.energy - native.energy).abs())
    f = replay.forces.double() - native.forces.double()
    info = dict(
        n_atoms=len(atoms),
        seed=seed,
        displacement_sigma_A=0.055,
        abs_energy_difference_eV=e,
        max_abs_force_difference_eV_per_A=float(f.abs().max()),
        force_rmse_meV_per_A=float(f.square().mean().sqrt() * 1000),
        max_abs_delta_coeff_difference=float(
            (replay.delta_coeff_scf - native.delta_coeff_scf).abs().max()
        ),
    )
    log("EqV3 activation checkpoint comparison", info)
    torch.testing.assert_close(replay.energy, native.energy, rtol=0, atol=1e-4)
    torch.testing.assert_close(replay.forces, native.forces, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(replay.delta_coeff_scf, native.delta_coeff_scf, rtol=1e-4, atol=1e-6)
    return info


def repeat_scaling(oracle, report, save):
    model = oracle.model.backbone.model
    if len(report["scaling"]) != 3:
        raise RuntimeError("Keep the complete set of native scaling attempts")
    _reset()
    report["activation_checkpointing"] = dict(
        method="Non-reentrant GPU recomputation of every EqV3 block, parity-specific rotations",
        blocks=len(model.blocks),
        comparisons=[validate(oracle, model, seed) for seed in (1729, 1730)],
        native_results_key="scaling_native",
        recomputed_results_key="scaling",
    )
    report["scaling_native"] = report["scaling"]
    report["scaling"] = []
    save()
    with recompute_blocks(model):
        run_scaling(oracle, report["scaling"], save)
