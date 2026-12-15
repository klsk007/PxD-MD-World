"""Offline regression checks for the measured pulsed TTM studies."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from pxd_md_world import LatentMDConfig, LatentVariationalMD, TTMConfig, build_isotropic_friction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import verify_epc_ttm_archive as audit  # noqa: E402
from epc_ttm_common import two_temperature  # noqa: E402


@pytest.mark.parametrize("study", ["hyd81", "al_ued"])
def test_gpu_provenance_and_measurements(study):
    report = audit.load_report(study)
    for name, row in report["systems"].items():
        data = audit.load_arrays(name, row)
        audit.verify_system(name, row, data)
        # Identical initial conditions across each pair, independent thermal draws across seeds.
        for label in row["runs"]:
            msd0 = data[label + "_msd_A2"][:, 0]
            assert len(np.unique(msd0)) == len(row["seeds"])
            assert row["runs"][label]["peak_Te_K"] > 300


@pytest.mark.parametrize(
    ("name", "label", "key"),
    [
        ("al_ued", "sensitivity", "I311"),
        ("h3s", "wannier", "TH_K"),
        ("cah6", "isotropic", "Eion_eV"),
        ("al_ued", "effective", "ode_Ti_K"),
    ],
)
def test_reject_inconsistent_observables(name, label, key):
    # Inject a fault in memory only, downstream of the byte-level hash check.
    study = "al_ued" if name == "al_ued" else "hyd81"
    row = audit.load_report(study)["systems"][name]
    data = audit.load_arrays(name, row)
    data[label + "_" + key].flat[-1] += 1
    with pytest.raises((AssertionError, ValueError)):
        audit.verify_run(name, row, label, data)


def test_uncoupled_gaussian_energy_integral():
    time = np.arange(0.0, 250.0, 0.5)
    pulse = TTMConfig(
        gamma_e_eV_per_K2=2e-7, laser_t0_fs=50.0, laser_sigma_fs=15.0, laser_energy_eV=0.2
    )
    te, ti = two_temperature(time, 21 * audit.KB, 0.0, pulse)
    expected = [pulse.laser_deposition_eV(0.0, t) for t in time]
    np.testing.assert_allclose(ti, 300.0, atol=1e-8)
    np.testing.assert_allclose(
        0.5 * pulse.gamma_e_eV_per_K2 * (te**2 - 300**2), expected, atol=1e-9
    )


def test_rejected_step_is_a_self_transition_with_full_pulse(anchor):
    cfg = LatentMDConfig(ensemble="ttm", steps=1, dt_fs=0.1, seed=27)
    f = build_isotropic_friction(anchor, 0.25)
    pulse = TTMConfig(
        gamma_e_eV_per_K2=1e-15, laser_energy_eV=1e-10, laser_t0_fs=0.05, laser_sigma_fs=0.02
    )
    v = torch.zeros_like(anchor.tau)
    with pytest.raises(FloatingPointError, match="electronic energy"):
        LatentVariationalMD(anchor, cfg, friction=f, ttm=pulse).run(v)
    with pytest.raises(ValueError, match="depletion_policy"):
        replace(pulse, depletion_policy="clip")
    run = LatentVariationalMD(
        anchor, cfg, friction=f, ttm=replace(pulse, depletion_policy="reject")
    ).run(v)
    ref = LatentVariationalMD(anchor, replace(cfg, ensemble="nve")).run(v)
    assert run.rejected_epc_steps == 1 and not run.epc_energy_transfer_eV.any()
    torch.testing.assert_close(run.positions, ref.positions)
    torch.testing.assert_close(run.velocities, ref.velocities)
    deposited = pulse.laser_deposition_eV(0.0, cfg.dt_fs)
    assert float(run.laser_energies_eV[-1]) == pytest.approx(deposited, abs=1e-22)
    assert float(run.electronic_energies_eV[-1]) == pytest.approx(
        pulse.initial_energy_eV(f) + deposited, abs=1e-22
    )
