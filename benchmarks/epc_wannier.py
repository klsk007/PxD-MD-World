"""Wannier friction at an SCF reference geometry, with a separate frozen feature model."""

from dataclasses import replace
from pathlib import Path

import torch
from ase.data import chemical_symbols
from pxd_epc.wannier_epw import E_CHARGE_C
from pxd_trans_jepa.oracle import FrozenPxDOracle
from run_hyd81_300k_gpu_bench import EDEN, EQV3, sha256

from pxd_md_world import KB_EV_PER_K, build_wannier_epc_friction

CHECKPOINT = Path("deps/PxD-World/checkpoints/PxD-ERC-Wannier-Hyd81.pt")
EXPECTED = "7b127f7f31fdfedc9135aac1da7cceefb8876396b417be5f7c6c697e62012524"


class _FeatureStencil(FrozenPxDOracle):
    """Cache only electronic states for one fixed cell and displacement stencil."""

    def __init__(self, model):
        super().__init__(model)
        self.states = {}

    def extract_state(self, graph, *, compute_forces=False):
        if compute_forces:
            raise ValueError("The Wannier model is only used for electronic features")
        key = graph.pos.cpu().numpy().tobytes()
        if key not in self.states:
            # As in ProductionOracle, use identical EqV3 edge-frame RNG for +/- displacements.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.random.default_generator.manual_seed(42)
                torch.cuda.manual_seed(42)
                self.states[key] = super().extract_state(graph, compute_forces=False)
        return self.states[key]


def _audit(friction, vectors):
    """Project onto mass-normalized Cartesian eigenvectors in ascending frequency order."""
    cart = friction.Lambda
    gamma = friction.Gamma
    axes = torch.eye(3, device=cart.device, dtype=cart.dtype).repeat(len(friction.masses), 1)
    linewidths = (vectors.T @ cart @ vectors).diag()
    torch.testing.assert_close(linewidths.sum(), gamma.trace(), rtol=1e-10, atol=1e-14)
    asr = float((cart @ axes).abs().sum(dim=1).max())
    symmetry = float((cart - cart.T).abs().max())
    minimum = float(torch.linalg.eigvalsh(cart).min())
    tolerance = 1e-12 * float(cart.abs().max())
    if max(asr, symmetry, -minimum) > tolerance or not gamma.trace() > 0:
        raise ValueError("Invalid Wannier friction tensor")
    return dict(
        Lambda_amu_per_fs=cart.tolist(),
        Gamma_inv_fs=gamma.tolist(),
        masses_amu=friction.masses.tolist(),
        eigenvalues_inv_fs=friction.evals[friction.evals > 0].tolist(),
        mode_linewidths_inv_fs=linewidths.tolist(),
        asr_inf_amu_per_fs=asr,
        symmetry_max_amu_per_fs=symmetry,
        min_eig_Lambda_amu_per_fs=minimum,
    )


def wannier(oracle, anchor, vectors, report):
    """Use the legacy model's own bridge and head together, leaving MD on the SCF model."""
    digest = sha256(CHECKPOINT)
    if digest != EXPECTED:
        raise ValueError("Incorrect Wannier checkpoint")
    features = _FeatureStencil.from_checkpoint(
        CHECKPOINT,
        kind="epc",
        eqv3_checkpoint=EQV3,
        eden_yaml_path=EDEN,
        strict_eqv3_sha256=True,
        device=oracle.device,
        dtype=oracle.dtype,
    )
    head = features.model.wannier_head
    if features.cutoff != oracle.cutoff or head is None or head.training:
        raise ValueError("Incompatible Wannier feature oracle")
    ref = features.extract_state(anchor.reference.graph_at(anchor.tau))
    # Retain the FP64 Fermi-surface Gram matrix precision through mass weighting and ASR.
    electronic = replace(
        anchor, oracle=features, reference=replace(ref, masses=anchor.masses.double())
    )
    basis = head.basis_spec
    valence = {
        chemical_symbols[z]: basis.wannier_electrons_for_z([z])[0]
        for z in anchor.z.unique().tolist()
    }
    units = int((anchor.z != 1).sum())  # one S or Ca per formula unit
    volume_m3 = float(torch.linalg.det(anchor.cell.double()).abs()) * 1e-30
    checks = []
    # Vary the mesh at fixed Gaussian width and the width at fixed fine mesh.
    for n, sigma in ((4, 0.2), (8, 0.2), (18, 0.2), (22, 0.15), (22, 0.2)):
        friction = build_wannier_epc_friction(
            electronic, wannier_head=head, k_mesh=(n,) * 3, smearing_eV=sigma
        )
        trace = float(friction.Gamma.trace())
        coupling = KB_EV_PER_K * trace
        if not (friction.dos_per_eV > 0 and coupling > 0):
            raise ValueError("No resolved metallic Fermi surface or friction")
        row = dict(
            **friction.metadata,
            dos_per_eV=friction.dos_per_eV,
            trace_inv_fs=trace,
            G_ep_W_per_m3_K=coupling * E_CHARGE_C * 1e15 / volume_m3,
        )
        checks.append(row)
        print("Wannier convergence", row, flush=True)

    # Linearize the temperature *difference* at 300 K with both reservoirs mobile.
    ce = friction.gamma_e_eV_per_K2 * 300
    ci = KB_EV_PER_K * vectors.shape[1]
    report["epc"] = dict(
        **row,
        **_audit(friction, vectors),
        sha256=digest,
        checkpoint=str(CHECKPOINT),
        basis_spec=basis.to_dict(),
        valence=valence,
        n_orbitals=basis.layout_for_z(anchor.z)[1],
        n_feature_evaluations=len(features.states),
        convergence=checks,
        dos_per_eV_fu=friction.dos_per_eV / units,
        gamma_e_eV_per_K2=friction.gamma_e_eV_per_K2,
        gamma_e_J_per_m3_K2=friction.gamma_e_eV_per_K2 * E_CHARGE_C / volume_m3,
        G_ep_eV_per_fs_K=coupling,
        mean_rate_inv_fs=trace / vectors.shape[1],
        tau_ep_300K_fs=1 / (coupling * (1 / ce + 1 / ci)),
    )
    return friction
