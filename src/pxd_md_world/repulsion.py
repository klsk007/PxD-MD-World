"""Periodic short-range guards independent of the frozen oracle graph."""

from __future__ import annotations

import math
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
import torch
from ase.geometry import find_mic, minkowski_reduce
from torch import Tensor, nn

if TYPE_CHECKING:
    from .anchor import LatentMDAnchor


class PeriodicPairs(nn.Module):
    """Unique site pairs with periodic images for a fixed, possibly skew cell.

    Distances cover at least the requested cutoff and the shortest reference
    distance for each species pair. Candidates outside those radii are retained
    to avoid data-dependent shapes on the GPU. Self-images have constant length
    and only enter the reference and global minima.
    """

    def __init__(self, anchor: LatentMDAnchor, cutoff: float = 0.0):
        super().__init__()
        if not 0 <= cutoff < math.inf:
            raise ValueError("cutoff must be finite and nonnegative")
        tau = anchor.tau.detach()
        self.n_sites = len(tau)
        xyz = tau.double().cpu().numpy()
        z = anchor.z.detach().cpu().numpy()
        cell, _ = minkowski_reduce(anchor.cell.detach().double().cpu().numpy())
        cell = np.asarray(cell)
        lattice_min = np.linalg.norm(cell, axis=1).min()
        i, j = np.triu_indices(len(xyz), 1)
        _, r = find_mic(xyz[j] - xyz[i], cell)
        self.r_min_ref = float(r.min(initial=lattice_min))
        if not 0 < self.r_min_ref < math.inf:
            raise ValueError("Reference sites must be finite and distinct modulo the cell")

        # A single radius for each unordered species pair, including pairs
        # missing from the reference cutoff graph.
        types = np.sort(np.stack((z[i], z[j]), axis=1), axis=1)
        unique, ids = np.unique(types, axis=0, return_inverse=True)
        limits = np.where(unique[:, 0] == unique[:, 1], lattice_min, np.inf)
        np.minimum.at(limits, ids.ravel(), r)
        r_min_pair = limits[ids.ravel()]

        # Center the fractional separation in [-1/2, 1/2]^3. Any image with
        # |d| <= R then has |shift_k| <= 1/2 + R * |inverse_cell[:, k]|.
        inverse = np.linalg.inv(cell)
        radius = max(cutoff, r_min_pair.max(initial=lattice_min))
        extent = np.floor(0.5 + radius * np.linalg.norm(inverse, axis=0)).astype(int)
        images = list(product(*(range(-m, m + 1) for m in extent)))
        self.register_buffer("i", torch.as_tensor(i, device=tau.device, dtype=torch.long))
        self.register_buffer("j", torch.as_tensor(j, device=tau.device, dtype=torch.long))
        self.register_buffer("cell", tau.new_tensor(cell))
        self.register_buffer("inverse", tau.new_tensor(inverse))
        self.register_buffer("offsets", tau.new_tensor(images @ cell))
        self.register_buffer("r_min_pair", tau.new_tensor(r_min_pair))
        self.register_buffer("lattice_min", tau.new_tensor(lattice_min))

    def distances(self, positions: Tensor) -> Tensor:
        """Return (site pair, image) distances for unwrapped Cartesian positions."""
        if positions.shape != (self.n_sites, 3):
            raise ValueError("Expected one Cartesian position per reference site")
        d = positions[self.j] - positions[self.i]
        centered = d - (d.detach() @ self.inverse).round() @ self.cell
        return (centered[:, None, :] + self.offsets).norm(dim=-1)

    def forward(self, positions: Tensor) -> Tensor:
        return self.distances(positions).flatten()

    def min_distance(self, positions: Tensor) -> Tensor:
        """Minimum over all pairs and images, including the closest self-image."""
        distances = self.distances(positions)
        if not distances.numel():
            return self.lattice_min
        return torch.minimum(distances.amin(), self.lattice_min)


class ShortRangeRepulsion(nn.Module):
    """Element-pair wall in eV, calibrated once at the original reference.

    For each image closer than s = alpha * r_min_pair, add
    strength_eV * ((s - r) / r)^3. This function is C² at s, strictly
    decreasing in r below s and singular at coincidence. Keep this module
    fixed across re-anchoring so compression cannot shrink the barrier.
    """

    def __init__(self, anchor: LatentMDAnchor, alpha: float = 0.85, strength_eV: float = 10.0):
        super().__init__()
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie strictly between zero and one")
        if not 0 < strength_eV < math.inf:
            raise ValueError("strength_eV must be finite and positive")
        self.pairs = PeriodicPairs(anchor)
        self.alpha = alpha
        self.strength_eV = strength_eV

    def forward(self, positions: Tensor) -> Tensor:
        """Total cell energy at absolute unwrapped Cartesian positions in Å."""
        r = self.pairs.distances(positions)
        switch = self.alpha * self.pairs.r_min_pair[:, None]
        return self.strength_eV * ((switch - r).clamp_min(0) / r).pow(3).sum()
