"""The Wannier90 interface and the source level checks."""
import numpy as np
import pytest

from ultrafastq.solids import read_wannier90_hr, rice_mele, write_wannier90_hr
from ultrafastq.solids.wannier import BOHR_ANGSTROM, HARTREE_EV


def test_wannier90_round_trip_with_degeneracies(tmp_path):
    m = rice_mele(a=8.0, separation=2.0)
    path = str(tmp_path / "rm_hr.dat")
    write_wannier90_hr(m, path, degeneracies={(1,): 2, (-1,): 2})
    back = read_wannier90_hr(path, [[8.0 * BOHR_ANGSTROM]], centres_angstrom=[[0.0], [2.0 * BOHR_ANGSTROM]])
    k = np.linspace(-0.4, 0.4, 17)[:, None]
    assert np.max(np.abs(back.H(k) - m.H(k))) < 1e-13 and np.allclose(back.lattice, m.lattice)
    assert np.allclose(back.positions, m.positions)


def test_wannier90_units_and_three_dimensional_padding(tmp_path):
    """A 1 eV on-site energy and a -0.5 eV hopping along a_1 of a 3 angstrom cubic lattice."""
    path = str(tmp_path / "x_hr.dat")
    lines = ["test", "1", "3", "    1    1    1",
             "    0    0    0    1    1    1.0 0.0", "    1    0    0    1    1   -0.5 0.0", "   -1    0    0    1    1   -0.5 0.0"]
    open(path, "w").write("\n".join(lines) + "\n")
    m = read_wannier90_hr(path, 3.0 * np.eye(3))
    k = np.array([[0.3 * BOHR_ANGSTROM, 0.0, 0.0]])
    expect = (1.0 - 1.0 * np.cos(0.3 * BOHR_ANGSTROM * 3.0 / BOHR_ANGSTROM)) / HARTREE_EV
    assert m.H(k)[0, 0, 0].real == pytest.approx(expect, rel=1e-12)
    m1 = read_wannier90_hr(path, 3.0 * np.eye(3)[:1, :1], dim=1)
    assert m1.dim == 1 and m1.H(np.array([[0.0]]))[0, 0, 0].real == pytest.approx(0.0, abs=1e-15)
    lines[5] = "    1    1    0    1    1   -0.5 0.0"
    open(path, "w").write("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        read_wannier90_hr(path, [[3.0]], dim=1)


def test_pdc_pump_depletion_conserves_photon_number():
    """With mean-field pump depletion every generated pair removes one pump photon: depletion fraction times
    the pump photons equals half the generated photons."""
    from ultrafastq.bsv_source.gain_dependent import double_gaussian_jsa
    from ultrafastq.bsv_source.high_gain import high_gain_pdc
    om = np.linspace(-3, 3, 24)
    jsa = double_gaussian_jsa(om, 1.0, 0.4)
    r = high_gain_pdc(jsa, gain=2.0, pump_depletion=True, pump_photons=50.0, n_z=60)
    assert r["photons"] > 1 and abs(r["pump_depletion_fraction"] * 50.0 - r["photons"] / 2) / (r["photons"] / 2) < 0.05


def test_source_level_registered():
    from ultrafastq.hierarchy import get_level
    lv = get_level("source/pdc")
    assert callable(lv.resolve()) and "source/gamma" in lv.parents


def test_bright_intensity_correlations_closed_forms():
    from ultrafastq.bsv_source.source import bright_intensity_correlations
    assert bright_intensity_correlations([2.5], (2, 3, 4, 5)) == {2: 3.0, 3: 15.0, 4: 105.0, 5: 945.0}
    two = bright_intensity_correlations([1.0, 1.0], (2, 3, 4))
    assert all(abs(two[n] - f) < 1e-12 for n, f in ((2, 2.0), (3, 6.0), (4, 24.0)))      # chi^2_2: n!
    rng = np.random.default_rng(1)
    nk = np.array([1.0, 0.3, 0.05])
    X = sum(n * rng.normal(size=2_000_000) ** 2 for n in nk)
    g = bright_intensity_correlations(nk)
    assert abs(g[2] / (np.mean(X**2) / np.mean(X) ** 2) - 1) < 0.01


def test_spasibko_statistics_through_the_source_model():
    """RD: fitted to the measured g2 = 2.97, the PDC source predicts g3 and g4 within the published errors, for any
    gain from 5 to 15."""
    from ultrafastq.bsv_source.source import fit_source_to_g2
    for G in (5.0, 15.0):
        f = fit_source_to_g2(2.97, G)
        assert abs(f["g"][2] - 2.97) < 1e-9
        assert abs(f["g"][3] - 14.8) < 2 * 0.6 and abs(f["g"][4] - 108) < 2 * 9


def test_duration_calibration_finds_both_branches():
    """Duration statistics are reached on a few-mode and a many-mode branch; both reproduce the targets (common random
    numbers), so the durations alone do not identify the source."""
    from ultrafastq.bsv_source.source import calibrate_to_duration_statistics
    c = calibrate_to_duration_statistics(27.2, 5.5, gain=1.6, n_shots=300, n_scan=16, n_boot=50)
    assert not c["identifiable"] and len(c["branches"]) == 2
    many, few = c["branches"]
    assert few["m_eff"] < 2.0 < many["m_eff"] and c["m_eff"] == few["m_eff"]
    for b in c["branches"]:
        assert abs(b["mean_fs"] / 27.2 - 1) < 1e-6 and abs(b["std_fs"] / 5.5 - 1) < 1e-3
        lo, hi = b["phasematch_sigma_interval"]
        assert lo < b["phasematch_sigma"] < hi


def test_duration_calibration_with_the_single_beam_law():
    """The amplitude law is passed to the simulated shots: with the real amplitudes of single-beam BSV the branches
    of 27.2 / 5.5 fs are a nearly single-mode source and one of about eight modes, not the twin-beam pair."""
    from ultrafastq.bsv_source.source import calibrate_to_duration_statistics
    deg = calibrate_to_duration_statistics(27.2, 5.5, n_shots=1000, n_boot=20, statistics="degenerate")
    twin = calibrate_to_duration_statistics(27.2, 5.5, n_shots=1000, n_boot=20)
    many, few = deg["branches"]
    assert len(deg["branches"]) == 2 and 1.05 < few["m_eff"] < 1.16 and 7.0 < many["m_eff"] < 9.0
    assert 1.25 < twin["branches"][1]["m_eff"] < 1.5 and 3.0 < twin["branches"][0]["m_eff"] < 4.2
    assert all(b["truncated_weight"] < 0.01 for b in deg["branches"])
    for b in deg["branches"]:
        assert abs(b["mean_fs"] / 27.2 - 1) < 1e-6 and abs(b["std_fs"] / 5.5 - 1) < 1e-3
