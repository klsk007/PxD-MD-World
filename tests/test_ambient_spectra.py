"""Check the harmonic cell transform and matched-broadening and shift conventions."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import ambient_spectra as spectra  # noqa: E402


@pytest.fixture
def reference():
    grid = spectra.GRID
    windows = {"acoustic": [0, 10], "optical": [10, 40]}
    result = {
        "frequency_thz": grid.tolist(),
        "sigma_thz": 0.5,
        "peak_windows_thz": windows,
    }
    for label, freq in (("folded", [5, 20]), ("full_bz", [6, 18])):
        dos = spectra._broaden(grid, 0.5, freq, [1, 2])
        result[label + "_dos"] = dos.tolist()
        result[label] = spectra._peak_summary(grid, dos, windows)
    return result


def test_gaussian_broadening_and_signed_shifts(reference):
    # A large DC component must not displace or rescale the positive modes.
    result = spectra.compare_spectra(reference, [0, 5, 20], [1000, 2, 4])
    json.dumps(result, allow_nan=False)
    np.testing.assert_allclose(result["md_vdos"], result["folded_dos"])
    assert result["folded"]["cosine"] == pytest.approx(1)
    assert result["folded"]["pearson_r"] == pytest.approx(1)
    assert result["folded"]["shift_thz"] == {"acoustic": 0, "optical": 0}
    assert result["full_bz"]["shift_thz"] == {"acoustic": -1, "optical": 2}
    assert result["full_bz"]["shift_percent"] == pytest.approx(
        {"acoustic": -100 / 6, "optical": 200 / 18}
    )
    assert "cosine" not in reference["folded"]


def test_missing_band_has_no_artificial_edge_peak(reference):
    result = spectra.compare_spectra(reference, [0, 5, 6], [0, 2, 0])
    assert result["md_peaks_thz"]["optical"] is None
    assert result["folded"]["shift_percent"]["optical"] is None
    with pytest.raises(ValueError, match="positive spectral weight"):
        spectra.compare_spectra(reference, [0, 5], [5, 0])
    with pytest.raises(ValueError, match="nonnegative"):
        spectra.compare_spectra(reference, [0, 5], [1, -1])


@pytest.mark.parametrize(
    ("material", "n_q", "n_fc2", "n_md"),
    [("wurtzite-GaN", 18, 300, 72), ("rocksalt-MgO", 32, 512, 64)],
)
def test_harmonic_references_use_larger_cell_and_fold_to_md_cell(
    material, n_q, n_fc2, n_md, monkeypatch
):
    pytest.importorskip("phonopy", minversion="4.14")
    monkeypatch.setattr(spectra, "MESH", (6, 6, 6))
    reference = spectra.build_reference(material, ROOT / "data/nims_phonondb")
    metadata = reference["provenance"]
    assert metadata["fc2_supercell_atoms"] == n_fc2
    assert metadata["fc2_max_asr_eV_A2"] < 1e-9
    assert sum(reference["full_bz"]["weights"]) == 6**3
    folded = reference["folded"]
    assert len(folded["qpoints"]) == n_q
    freq = np.array(folded["frequencies_thz"])
    assert freq.size == 3 * n_md
    assert (np.abs(freq) < 1e-4).sum() == 3
    assert folded["peaks_thz"]["acoustic"] < folded["peaks_thz"]["optical"]
    transform = np.array(metadata["md_supercell_matrix_primitive_basis"])
    phases = np.array(folded["qpoints"]) @ transform
    np.testing.assert_allclose(phases, np.rint(phases), atol=1e-10)
    unique, counts = np.unique(freq, return_counts=True)
    identity = spectra.compare_spectra(reference, unique, counts)
    assert identity["folded"]["cosine"] == pytest.approx(1)
