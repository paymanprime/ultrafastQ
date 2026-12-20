"""The scaling-law registry (CF limits) and the orbit-level clamp theory."""
import json
import math
import os

import numpy as np
import pytest

from ultrafastq.theory.laws import get_law, list_laws


def test_registry_holds_the_laws_of_the_paper():
    assert {"three_step_cutoff", "quantum_cutoff", "saturation_rate", "depletion_time_clamp", "ordering_error",
            "collective_share", "certification_ratio", "clamp_level"} <= set(list_laws())


def test_cutoff_laws():
    tsc, qc = get_law("three_step_cutoff"), get_law("quantum_cutoff")
    a = tsc.evaluate(Ip=0.5, omega=0.057, intensity_wcm2=2e14)
    up = 2e14 / 3.50944758e16 / (4 * 0.057**2)
    assert abs(a - (0.5 + 3.17 * up) / 0.057) < 1e-12
    assert abs(qc.evaluate(Ip=0.5, omega=0.057, intensity_wcm2=2e14) - a - 0.32 * 0.5 / 0.057) < 1e-12
    with pytest.raises(ValueError):
        tsc.evaluate(Ip=0.5, omega=0.057, intensity_wcm2=1e12)                  # Keldysh parameter above 1


def test_saturation_and_depletion_laws():
    from ultrafastq.casestudies import depletion_time_clamp_estimate
    assert get_law("saturation_rate").evaluate(slope=8.0, tau=500.0) == pytest.approx(math.log(10) * math.sqrt(8 * math.pi) / 500)
    for s in (4.0, 8.0, 12.0):
        assert get_law("depletion_time_clamp").evaluate(slope=s, field_ratio=1.2) == pytest.approx(depletion_time_clamp_estimate(s, 1.0, 1.2), rel=1e-12)


def test_ordering_error_law_matches_the_library():
    from ultrafastq.ensembles.ordering import ordering_error
    for k in (1, 2, 3):
        for nbar in (1e2, 1e3):
            lib = ordering_error(k, nbar, "bsv")
            assert get_law("ordering_error").evaluate(k=k, nbar=nbar, state="bsv") == pytest.approx(lib["leading"], rel=1e-9)


def test_collective_and_certification_laws():
    cs = get_law("collective_share")
    assert cs.evaluate(s1=0.3, n_emitters=1, F=1.0) == pytest.approx(0.3)
    assert cs.evaluate(s1=0.3, n_emitters=1000, F=0.0) == pytest.approx(1.0)
    assert cs.evaluate(s1=0.3, n_emitters=1e6, F=1.0) < 1e-6
    cr = get_law("certification_ratio")
    assert cr.evaluate(rho=1e9) == pytest.approx(1.0, abs=1e-8) and cr.evaluate(rho=1.0) == pytest.approx(4.0)
    from ultrafastq.casestudies import certification_criterion
    assert cr.evaluate(rho=2.0, kappa_s=0.5, kappa_n=1.0) == pytest.approx(float(certification_criterion(2.0, signal_kurtosis=0.5, noise_kurtosis=1.0)["asymptote_general"][0]))


def test_clamp_level_law_has_a_model_range_and_a_domain():
    law = get_law("clamp_level")
    uv = law(Ip=0.5, omega=0.057, i_sat_wcm2=3.3e14, mean_over_isat=0.5, c=1.4)
    assert uv.budget.ranges() and uv.value > 0
    with pytest.raises(ValueError):
        law.evaluate(Ip=0.5, omega=0.057, i_sat_wcm2=3.3e14, mean_over_isat=0.1, c=1.4)


def test_classical_return_curve():
    from ultrafastq.semiclassical.clamp_theory import return_curve
    rc = return_curve()
    assert abs(rc["E_max_over_Up"] - 3.173) < 2e-3
    assert 16.0 < math.degrees(rc["phi_birth"]) < 19.5 and 248.0 < math.degrees(rc["phi_return"]) < 256.0
    assert rc["c1"] > 0


@pytest.mark.crosscheck
def test_half_cycle_table_and_orbit_clamp_factor():
    from ultrafastq.semiclassical.clamp_theory import clamp_factor_orbit, half_cycle_emission
    lo = half_cycle_emission(1e14, 0.5, 0.057, 8.0, "adk")
    hi = half_cycle_emission(3e14, 0.5, 0.057, 8.0, "adk")
    assert lo["N"].max() < hi["N"].max() and np.all(lo["s"] >= 0) and np.all(hi["dq"] > 0)
    r = clamp_factor_orbit(0.5, 0.057, 8.0, "adk", i_sat_wcm2=3.311e14, n_grid=60, n_quantiles=200)
    assert 1.0 < r["c"] < 1.5 and r["value"].value == r["c"]


def test_stored_validation_of_the_orbit_theory():
    """The stored validation (docs/clamp_theory.py): the action-phase model reproduces the point-to-point variation
    of c (relative spread below 0.08) with a systematic offset; the incoherent model has no offset but a spread of 0.17."""
    p = os.path.join(os.path.dirname(__file__), "..", "docs", "data", "clamp_theory.json")
    s = json.load(open(p))["summary"]
    assert len(json.load(open(p))["points"]) == 18
    assert s["action-phase"]["rms_after_offset"] < 0.08 and 0.75 < s["action-phase"]["mean_ratio"] < 0.9
    assert s["incoherent"]["spread"] > s["action-phase"]["spread"]


def test_peak_envelope_cutoff_on_a_synthetic_comb():
    """CF: odd-harmonic peaks on a flat plateau to H41 falling 5 dB per order beyond, with deep valleys between: the
    peak-envelope end is where the peaks cross -25 dB (H46), independent of the valley depth, while the dense-median
    measure moves with the valleys."""
    from ultrafastq.semiclassical.sfa import peak_envelope_cutoff, spectrum_cutoff
    h = np.arange(0.05, 80, 0.05)
    env_db = np.where(h <= 41, 0.0, -5.0 * (h - 41))
    ends_pe, ends_med = [], []
    for valley_db in (-20.0, -60.0):
        comb = np.where(np.abs(((h + 1) % 2) - 1) < 0.15, 0.0, valley_db)
        S = 10 ** ((env_db + comb) / 10)
        ends_pe.append(peak_envelope_cutoff(h, S, plateau_band=(11.0, 41.0)))
        ends_med.append(spectrum_cutoff(h, S, plateau_band=(11.0, 41.0)))
    assert abs(ends_pe[0] - 46.0) < 0.6 and abs(ends_pe[0] - ends_pe[1]) < 1e-9
    assert ends_med[1] > ends_med[0]


def test_orbit_model_measures():
    from ultrafastq.semiclassical.clamp_theory import _end
    q = np.arange(1.0, 81.0, 2.0)
    S = np.where(q <= 41, 1.0, 10 ** (-0.5 * (q - 41)))
    assert abs(_end(S, q, 41.0, "peak-envelope") - 46.0) < 1e-9 and _end(S, q, 41.0, "mean") == 45.0
    with pytest.raises(ValueError):
        _end(S, q, 41.0, "other")


@pytest.mark.crosscheck
def test_clamp_factor_end_measure_option():
    """The default end measure is unchanged (stored c = 1.332 at H, 800 nm, 8 cycles, ADK); the peak-envelope measure
    gives 1.299 there."""
    from ultrafastq.casestudies import clamp_factor
    assert abs(clamp_factor(Ip=0.5, omega=0.057, n_cycles=8.0, rate_model="adk", n_samples=24)["c"] - 1.332) < 2e-3
    pe = clamp_factor(Ip=0.5, omega=0.057, n_cycles=8.0, rate_model="adk", n_samples=24, end_measure="peak-envelope")["c"]
    assert abs(pe - 1.299) < 5e-3


def test_dense_orbit_spectrum_has_the_odd_harmonic_comb():
    """CF: half-cycles of alternating sign at spacing T/2 add constructively at odd orders and cancel at even ones."""
    from ultrafastq.semiclassical.clamp_theory import orbit_spectrum_dense
    w, n = 0.057, 16
    T = 2 * np.pi / w
    hc = {"N": np.full(n, 60.0), "s": np.ones(n), "Up": np.full(n, 1.0), "dq": np.full(n, 1.0),
          "t_peak": np.arange(n) * T / 2}
    S = orbit_spectrum_dense(hc, 0.5, w, np.array([20.0, 21.0, 22.0, 23.0]), beta_cutoff=0.0)
    assert S[1] > 1e6 * S[0] and S[3] > 1e6 * S[2] and abs(S[1] / n**2 - 1) < 1e-9


def test_half_cycle_table_carries_the_extremum_times():
    from ultrafastq.semiclassical.clamp_theory import half_cycle_emission
    hc = half_cycle_emission(2e14, 0.5, 0.057, 4.0, "adk")
    assert hc["t_peak"].size == hc["N"].size and np.all(np.diff(hc["t_peak"]) > 0)


def test_stored_sfa_measure_validation():
    """The stored record of the clamp theory: with the SFA's own end measure on dense comb spectra the 8-cycle points agree with the
    stored c to better than 8 % rms, while 16-32 cycles overshoot (mean ratio above 1.2)."""
    p = os.path.join(os.path.dirname(__file__), "..", "docs", "data", "clamp_theory.json")
    s = json.load(open(p))["sfa_measure"]
    assert s["8_cycles"]["n"] == 8 and s["8_cycles"]["rms"] < 0.08 and 0.9 < s["8_cycles"]["mean_ratio"] < 1.05
    assert s["16_32_cycles"]["mean_ratio"] > 1.2
