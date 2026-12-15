"""Zero-shot Al UED validation. Submit with hpc/epc_ttm_validation.sh."""

import torch
from epc_al_anchor import prepare_al
from epc_ttm_common import ensemble, save, setup
from pxd_epc.wannier_epw import E_CHARGE_C

from pxd_md_world import TTMConfig, build_isotropic_friction


def main():
    oracle, report = setup(
        "al_ued", ["ambient_anchor.py", "ambient_dynamics.py", "epc_al_anchor.py"]
    )
    al = report["systems"]["al_ued"] = {}
    anchor, values, vectors = prepare_al(oracle, al)
    volume_m3 = float(torch.linalg.det(anchor.cell.double()).abs()) * 1e-30
    # Fig. 2 dose. Constant couplings and Sommerfeld coefficient are specified
    # benchmark inputs, not a refit of the fluence-dependent published data.
    inputs = {"effective": 2.45e17, "sensitivity": 3.10e17}
    al.update(
        gamma_e_J_per_m3_K2=135.0,
        input_G_W_per_m3_K=inputs,
        absorbed_J_per_m3=440e6,
        dose_source="10.1103/PhysRevX.6.021003 Fig. 2",
        parameter_source="EPC_TTM_VALIDATION_SPEC.md §3.2",
    )
    pulse = TTMConfig(
        gamma_e_eV_per_K2=135 * volume_m3 / E_CHARGE_C,
        laser_energy_eV=440e6 * volume_m3 / E_CHARGE_C,
        laser_t0_fs=100,
        laser_sigma_fs=25,
        depletion_policy="reject",
    )
    frictions = {
        label: build_isotropic_friction(anchor, G_ep_W_per_m3_K=g) for label, g in inputs.items()
    }
    ensemble(
        "al_ued", al, anchor, values, vectors, frictions, pulse, list(range(1301, 1307)), 1.0, 5000
    )
    save(report, "al_ued")


if __name__ == "__main__":
    main()
