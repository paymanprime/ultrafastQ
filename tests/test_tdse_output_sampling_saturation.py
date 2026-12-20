""""""
import warnings

import numpy as np
import pytest

from ultrafastq.benchmarks import certificate_policy as P

AU_I = 3.50944758e16


def test_tdse3d_samples_its_output_by_the_headroom_of_the_cutoff():
    from ultrafastq.media.tdse3d import OutputSamplingWarning, TDSEAtom3D
    from ultrafastq.semiclassical.sfa import headroom_pts_per_cycle
    m = TDSEAtom3D()
    assert m.pts_per_cycle == "auto"
    weak = m.output_samples(np.sqrt(1e14 / AU_I), 0.057)
    assert weak[0] == 400 and weak[1]["ok"]                      # the floor: Nyquist H200 for every run below about 1e15
    E0 = np.sqrt(2.5e15 / AU_I)
    ppc, h = m.output_samples(E0, 0.057)
    n_c = (0.5 + 3.17 * E0**2 / (4 * 0.057**2)) / 0.057
    assert h["ok"] and ppc == int(headroom_pts_per_cycle(n_c, minimum=2)) and 0.5 * ppc >= 1.3 * (n_c + 30) - 1
    with pytest.warns(OutputSamplingWarning):                     # the native 3D TDSE runs' 220 samples per cycle: Nyquist H110
        ppc, h = m.output_samples(E0, 0.057, pts_per_cycle=220)
    assert ppc == 220 and not h["ok"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert TDSEAtom3D(pts_per_cycle=1000).output_samples(E0, 0.057)[1]["ok"]


def test_rzt_shot_below_the_threshold_radiates_nothing():
    from ultrafastq.propagation.rzt import macroscopic_hhg_rzt
    r = macroscopic_hhg_rzt(I_peak_wcm2=1e12, w0=50e-6, jet_length=1e-3, pressure_bar=0.01, n_r=12, n_z=6, n_t=33)
    assert r["below_threshold"] and r["n_sfa_runs"] == 0 and np.all(r["yield"] == 0.0) and len(r["orders"]) > 0
    assert r["pts_per_cycle"] == 160                              # "auto" at a weak shot: the floor
    assert macroscopic_hhg_rzt(I_peak_wcm2=1e12, w0=50e-6, jet_length=1e-3, n_r=12, n_z=6, n_t=33, pts_per_cycle=300)["pts_per_cycle"] == 300


def test_stored_tdse_points_get_their_medium():
    from ultrafastq.casestudies import SFA_RATE_MODELS, clamp_factor, medium_for_point
    from ultrafastq.media import GasJet, TDSEAtom1D
    from ultrafastq.media.tdse3d import TDSEAtom3D
    assert isinstance(medium_for_point({"rate_model": "exact (1D)", "Ip": 0.5}), TDSEAtom1D)
    assert isinstance(medium_for_point({"rate_model": "exact (3D TDSE)", "Ip": 0.5}), TDSEAtom3D)
    g = medium_for_point({"rate_model": "ppt_p", "Ip": 0.5792})
    assert isinstance(g, GasJet) and "ppt_p" in SFA_RATE_MODELS
    with pytest.raises(ValueError, match="medium_for_point"):     # the native 3D TDSE runs failed inside the SFA instead
        clamp_factor(rate_model="exact (1D)")


def test_saturation_from_a_coarse_curve():
    """D = 1 - exp(-(I/I0)^k): ln(-ln(1 - D)) is linear in ln I, so the interpolation is exact; the linear interpolation
    of D on a grid 26 % apart (the scans of the native 3D TDSE runs) lies above it."""
    from ultrafastq.strong_field.calibration import saturation_from_curve
    I0, k = 2e14, 6.0
    exact = I0 * (-np.log(0.1)) ** (1 / k)
    I = np.geomspace(3e13, 1.5e15, 18)
    D = 1 - np.exp(-((I / I0) ** k))
    assert saturation_from_curve(I, D) == pytest.approx(exact, rel=1e-6)
    j = int(np.argmax(D >= 0.9))
    lin = np.exp(np.interp(0.9, D[j - 1:j + 1], np.log(I[j - 1:j + 1])))
    assert lin / exact - 1 > 0.01
    with pytest.raises(ValueError):
        saturation_from_curve(I[:5], D[:5])                       # never reaches 90 %


def test_the_maps_of_the_native_3d_runs_are_packaged_with_their_provenance():
    from ultrafastq.strong_field.calibration import list_rate_calibrations, load_rate_calibration, pulse_depletion
    names = {m["name"] for m in list_rate_calibrations()}
    new = {"hydrogen_800nm_4c_ppt_exact", "hydrogen_800nm_16c_ppt_exact", "hydrogen_800nm_32c_ppt_exact",
           "hydrogen_1600nm_8c_ppt_exact", "ar_800nm_8c_ppt_p_3d", "xe_800nm_8c_ppt_p_3d"}
    assert new <= names
    for n in new:
        cal = load_rate_calibration(n)
        assert cal.parent == "atoms/3d-sae" and "the native 3D TDSE runs" in cal.provenance["source"] and cal.provenance["sha256"]
        assert abs(cal.metrics["I_sat_rel_error"]) < 0.025 and cal.metrics["max_rel_depletion_error_0p5_2_Isat"] < 0.05
    ar = load_rate_calibration("ar_800nm_8c_ppt_p_3d")
    I = ar.metrics["I_sat_parent"]
    assert pulse_depletion(I, 0.5792, 0.057, 8.0, "calibrated:ar_800nm_8c_ppt_p_3d")[0] == pytest.approx(0.9, abs=0.01)
    assert pulse_depletion(I, 0.5792, 0.057, 8.0, "ppt_p")[0] > 0.95             # PPT saturates below the 3D atom


def test_emission_intensity_saturates_and_leaves_weak_shots_alone():
    from ultrafastq.propagation.harmonic_rz import emission_intensity
    I = np.array([1e13, 1e14, 1e15, 3e15])
    e = emission_intensity(I, 7.8e-15, rate_model="ppt_p")
    assert e[0] == pytest.approx(1e13, rel=1e-6) and e[1] == pytest.approx(1e14, rel=1e-6)
    assert np.all(e <= I) and 2.5e14 < e[2] < e[3] < 6e14                     # near I_sat (3.1e14) however bright


def test_the_checks_of_the_native_3d_runs():
    from ultrafastq.benchmarks.long_runs import set_checks
    res = {r.check: r for r in set_checks("native_tdse3d")}
    must_pass = ("native_saturation_matches_qprop", "native_rows_match_qprop_at_220_samples", "native_node_ensembles_match_qprop",
                 "native_photoelectrons_match_qprop", "capped_ends_lie_beyond_the_output_headroom", "ppt_p_saturates_below_the_3d_noble_gases",
                 "argon_length_gauge_saturation_confirms_the_velocity_gauge", "calibrated_maps_reproduce_their_3d_curves", "the_8_cycle_map_predicts_other_pulses",
                 "p_shell_correction_moves_c_within_the_uncertainty", "peak_envelope_c_lies_below_the_median_c",
                 "stratified_and_qmc_intervals_cover_the_reference", "trajectory_importance_sampling_is_unbiased",
                 "windowed_kernel_is_certified_for_long_pulses",
                 "propagated_driver_keeps_the_ends", "rzt_reproduces_the_peak_model_for_coherent_drivers",
                 "expansion_converges_at_low_orders_with_109_photons", "cep_moves_c_at_1600nm_by_at_most_0p05")
    for name in must_pass:
        assert res[name].passed, (name, res[name].detail)
    # recorded outcomes (validation.RECORD_KNOWN_FAILURES); the native 3D TDSE runs' grid certificate ran the two-mode
    # engine from the finite-difference ground state and is superseded by the local series from the stationary one
    for name in ("node_quadrature_bias_of_c_within_the_uncertainty", "trajectory_estimators_reach_half_an_order_cheaply",
                 "rzt_bsv_end_with_the_output_at_220_samples", "seven_quanta_ratio_grid_certificate_converges"):
        assert not res[name].passed
    assert P.check_status(res["xenon_c_in_the_band_from_one_replica_of_48_shots"])[0] == "unconverged"     # one replica
    assert P.check_status(res["seven_quanta_ratio_grid_certificate_converges"])[0] == "failed"


def test_the_gas_jet_carries_the_excursion_window():
    from ultrafastq.media import GasJet
    from ultrafastq.semiclassical.sfa import sfa_dipole_response
    E0 = np.sqrt(2e14 / AU_I)
    a = GasJet(Ip=0.5, excursion_max=1.5).response(E0, 0.057, n_cycles=8.0, pts_per_cycle=120)
    b = sfa_dipole_response(E0, 0.057, 0.5, n_cycles=8.0, pts_per_cycle=120, depletion=True, rate_model="adk", excursion_max=1.5)
    assert np.allclose(a["spectrum"], b["spectrum"], rtol=1e-12, atol=0)
    full = GasJet(Ip=0.5).response(E0, 0.057, n_cycles=8.0, pts_per_cycle=120)
    assert not np.allclose(a["spectrum"], full["spectrum"])
    two = GasJet(Ip=0.5, excursion_max=1.5).response_batch([E0, 1.2 * E0], 0.057, n_cycles=8.0, pts_per_cycle=120)
    assert np.allclose(two[0]["spectrum"], a["spectrum"], rtol=1e-12, atol=0)
