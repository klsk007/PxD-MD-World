"""Common stepper for matched, synchronized wall-clock measurements."""

from math import exp
from time import perf_counter

import torch

from pxd_md_world.superfluid import OTGPEOracle
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL

DT = 15
MASS = 107.87


class Propagator:
    """Fixed-state buffer with optional CUDA Graph replay of *one* solver step.

    Warmup and capture use scratch states. They never advance the measured
    trajectory. Returned tensors alias live state, so clone saved snapshots.
    """

    @torch.no_grad()
    def __init__(self, solver, state, masses, *, tow=False, drag_per_fs=0.0):
        self.state = tuple(x.detach().contiguous().clone() for x in state)
        self.impulse = torch.zeros_like(state[2])
        self.seconds = 0.0
        self.device = state[0].device
        self.solver, self.masses = solver, masses  # Keep graph inputs alive.
        self.substeps = DT if isinstance(solver, OTGPEOracle) else 1
        dt = DT / self.substeps
        decay = exp(-dt * drag_per_fs / 2)

        def update():
            z, r, p = self.state
            field, pos, mom = solver.step(z, r, p * decay if drag_per_fs else p, masses, dt)
            z.copy_(field)
            if tow:
                self.impulse.add_((mom - p) / ACCEL)
                r.add_(dt * p / masses[:, None])
            else:
                r.copy_(pos)
                p.copy_(mom * decay if drag_per_fs else mom)

        self._advance = update
        self.graph = None
        if self.device.type == "cuda":
            self._sync()
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    update()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                update()
            self.graph = graph
            self._advance = graph.replay
            for buf, initial in zip(self.state, state):
                buf.copy_(initial)
            self.impulse.zero_()

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def advance(self, n_macro_steps):
        self._sync()
        start = perf_counter()
        for _ in range(n_macro_steps * self.substeps):
            self._advance()
        self._sync()
        self.seconds += perf_counter() - start
        return self.state
