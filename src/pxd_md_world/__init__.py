"""Fixed-cell latent variational MD driven by a frozen PxD-World oracle."""

from .anchor import LatentEvaluation, LatentMDAnchor, build_latent_anchor, evaluate_blend
from .epc_friction import (
    ElectronicFriction,
    EmpiricalEPCFriction,
    ModeProjectedEPCFriction,
    TTMConfig,
    WannierEPCFriction,
    build_isotropic_friction,
    build_mode_friction,
    build_wannier_epc_friction,
    extract_fermi_dos_from_anchor,
)
from .integrator import (
    AnchorPool,
    LatentMDConfig,
    LatentMDResult,
    LatentVariationalMD,
    compute_vdos,
    run_reference_oracle_md,
)
from .latent_functional import AnchoredSCFFunctional, XLBOMDState, solve_variational_scf_warm
from .repulsion import ShortRangeRepulsion
from .residual import (
    EquivariantAnharmonicResidual,
    TrainingHistory,
    sample_thermal_and_ood_displacements,
    train_anharmonic_residual,
    train_residual,
    train_residual_stage2_rollout,
)
from .units import EV_PER_AMU_A2_TO_A_PER_FS2, FS_TO_ASE_TIME, KB_EV_PER_K

__version__ = "0.2.0"

__all__ = [
    "AnchorPool",
    "AnchoredSCFFunctional",
    "EV_PER_AMU_A2_TO_A_PER_FS2",
    "ElectronicFriction",
    "EmpiricalEPCFriction",
    "EquivariantAnharmonicResidual",
    "FS_TO_ASE_TIME",
    "KB_EV_PER_K",
    "LatentEvaluation",
    "LatentMDAnchor",
    "LatentMDConfig",
    "LatentMDResult",
    "LatentVariationalMD",
    "ModeProjectedEPCFriction",
    "ShortRangeRepulsion",
    "TTMConfig",
    "TrainingHistory",
    "WannierEPCFriction",
    "XLBOMDState",
    "build_isotropic_friction",
    "build_latent_anchor",
    "build_mode_friction",
    "build_wannier_epc_friction",
    "compute_vdos",
    "evaluate_blend",
    "extract_fermi_dos_from_anchor",
    "run_reference_oracle_md",
    "sample_thermal_and_ood_displacements",
    "solve_variational_scf_warm",
    "train_anharmonic_residual",
    "train_residual",
    "train_residual_stage2_rollout",
]
