"""Check pure translation reduction on the NIMS cells and against full FD."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import read

from pxd_md_world import build_latent_anchor
from pxd_md_world.anchor import _project_asr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from ambient_anchor import prepare_anchor, translation_permutations  # noqa: E402


@pytest.mark.parametrize(
    "material,count",
    [("wurtzite-GaN", 18), ("wurtzite-AlN", 18), ("wurtzite-SiC", 18), ("rocksalt-MgO", 32)],
)
def test_pure_translations(material, count):
    atoms = read(ROOT / "data/nims_phonondb" / f"{material}.extxyz", index=0)
    # Change ordering and unwrap an atom to exclude reliance on file conventions.
    atoms = atoms[np.random.default_rng(17).permutation(len(atoms))]
    atoms.positions[0] -= atoms.cell[1]
    permutations = translation_permutations(atoms)
    assert permutations.shape == (count, len(atoms))
    assert (atoms.numbers[permutations] == atoms.numbers).all()
    assert (np.sort(permutations, axis=1) == np.arange(len(atoms))).all()
    assert all(len(set(images)) == count for images in permutations.T)
    atoms.positions[1, 2] += 0.003
    assert len(translation_permutations(atoms)) == 1


def test_reduced_and_unreduced_cartesian_fd(oracle, monkeypatch):
    cell = Atoms(
        "HS",
        scaled_positions=[[0.16, 0.14, 0.07], [0.37, 0.42, 0.31]],
        cell=[[4, 0, 0], [0, 4, 0], [-0.2, 0.2, 4]],
        pbc=True,
    )
    atoms = cell.repeat((3, 1, 1))[[0, 4, 1, 3, 2, 5]]
    anchor, hessian, audit = prepare_anchor(oracle, atoms)
    assert audit["representatives"] == [0, 2]
    assert anchor.n_oracle_calls == audit["n_oracle_calls"] == 13
    assert torch.equal(hessian, hessian.T)
    assert hessian.reshape(18, 6, 3).sum(1).abs().max() < 1e-14
    assert torch.equal(anchor.residual_hessian, anchor.residual_hessian.T)
    assert anchor.residual_hessian.reshape(18, 6, 3).sum(1).abs().max() < 1e-14

    calls = []
    original = oracle.extract_state

    def capture(*args, **kwargs):
        state = original(*args, **kwargs)
        calls.append(state.forces.flatten())
        return state

    monkeypatch.setattr(oracle, "extract_state", capture)
    direct = build_latent_anchor(oracle, atoms, fd_step=anchor.fd_step)
    assert direct.n_oracle_calls == len(calls) == 37
    samples = torch.stack(calls[1:])
    full = _project_asr((samples[::2] - samples[1::2]).T / (2 * anchor.fd_step))
    torch.testing.assert_close(hessian, full, atol=1e-10, rtol=0)
    torch.testing.assert_close(
        anchor.residual_hessian, direct.residual_hessian, atol=1e-10, rtol=0
    )
    torch.testing.assert_close(anchor.residual_forces, direct.residual_forces)
    torch.testing.assert_close(anchor.residual_energy, direct.residual_energy)
