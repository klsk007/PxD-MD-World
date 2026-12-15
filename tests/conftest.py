"""Run directly from a source checkout without installing either dependency."""

import sys
from pathlib import Path

import pytest
import torch
from ase import Atoms

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / folder / "src") for folder in ("upstream/PxD-World", "upstream/PxD-TransJEPA", ".")
]


@pytest.fixture(scope="session", autouse=True)
def small_tensor_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="session")
def oracle():
    from pxd_trans_jepa.oracle import FrozenPxDOracle

    return FrozenPxDOracle.standalone(seed=42, dtype=torch.float64)


@pytest.fixture(scope="session")
def atoms():
    # No symmetry-enforced zero forces. Includes a nonorthogonal cell,
    # an unwrapped coordinate, and an isotope absent from the element table.
    return Atoms(
        "H2S",
        scaled_positions=[[1.07, 0.15, 0.23], [0.46, 0.37, 0.51], [0.28, 0.19, 0.72]],
        cell=[[4.3, 0, 0], [0.2, 4.7, 0], [0.3, -0.2, 4.5]],
        masses=[2.014, 1.008, 32.06],
        pbc=True,
    )


@pytest.fixture(scope="session")
def anchor(oracle, atoms):
    from pxd_md_world.anchor import build_latent_anchor

    return build_latent_anchor(oracle, atoms)
