"""Cutoff fluctuations as a self-calibrating sub-shot-noise witness."""

import numpy as np
import pytest

from ultrafastq.drivers import AmplitudeSqueezedDriver, BSVDriver, CoherentDriver, PhaseSqueezedDriver, ThermalDriver
from ultrafastq.media import GasJet
from ultrafastq.qhhg import (
    cutoff_slope,
    cutoff_variance,
    driver_fano,
    fano_reference,
    shots_to_certify_sub_sql,
    sub_sql_witness,
)
from ultrafastq.results import DesignEstimate
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.0e14)


def test_fano_closed_forms_for_every_driver():
    n = 1e3
    assert np.isclose(driver_fano(CoherentDriver(), n)["fano"], 1.0)
    assert np.isclose(driver_fano(ThermalDriver(), n)["fano"], 1.0 + n)
    assert np.isclose(driver_fano(BSVDriver(4), n)["fano"], 2.0 + 2 * n / 4)
    amp = np.exp(-1.6) * (1 - np.sinh(0.8) ** 2 / n) + 2 * np.sinh(0.8) ** 2 * np.cosh(0.8) ** 2 / n
    assert np.isclose(driver_fano(AmplitudeSqueezedDriver(0.8), n)["fano"], amp, rtol=1e-12)
    phase = np.exp(1.0) * (1 - np.sinh(0.5) ** 2 / n) + 2 * np.sinh(0.5) ** 2 * np.cosh(0.5) ** 2 / n
    assert np.isclose(driver_fano(PhaseSqueezedDriver(0.5), n)["fano"], phase, rtol=1e-12)
    assert np.isclose(driver_fano(AmplitudeSqueezedDriver(0.8), 1e12)["fano"], np.exp(-1.6), rtol=1e-9)      # the bright limit
    assert driver_fano(AmplitudeSqueezedDriver(0.8), n)["sub_poissonian"]
    assert not driver_fano(BSVDriver(4), n)["sub_poissonian"]
    for kind in ("coherent", "thermal", "bsv", "amplitude_squeezed"):
        assert fano_reference(kind, n_photons=n, n_modes=4, squeezing=0.8)["ratio"] > 0
    with pytest.raises(ValueError):
        fano_reference("nope")


def test_cutoff_slope_stays_below_the_ponderomotive_bound():
    for I in (3.0e13, 1.0e14):
        sl = cutoff_slope(GasJet(0.5), intensity_wcm2_to_E0_au(I), W, n_cycles=6, pts_per_cycle=120)
        assert sl["within_bound"] and 0.0 < sl["depletion_factor"] < 1.0     # depletion pulls it below
        assert sl["slope_orders_per_relative_intensity"] > 0
        assert sl["n_points"] == 5 and sl["rel_step"] == 0.2 and sl["slope_stderr"] > 0


def test_cutoff_slope_is_a_least_squares_fit_over_a_range():
    """Before, the default was the two-point derivative over +-5 %, which reads one step of the knee: for argon at
    1.5e14 W/cm^2 it returned 20.6 orders per unit relative intensity, above the ponderomotive bound 18.3. n_points=2 is
    that two-point form exactly."""
    ar, E = GasJet(Ip=0.579), intensity_wcm2_to_E0_au(1.5e14)
    kw = dict(n_cycles=8, pts_per_cycle=200)
    old = cutoff_slope(ar, E, W, rel_step=0.05, n_points=2, **kw)
    k = old["knees"]
    assert old["slope_orders_per_relative_intensity"] == pytest.approx((k[1] - k[0]) / 0.1, rel=1e-12)
    assert old["slope_orders_per_relative_intensity"] > 1.1 * old["ponderomotive_bound"]        # 20.6 > 18.3
    assert not old["within_bound"] and np.isnan(old["slope_stderr"])
    new = cutoff_slope(ar, E, W, **kw)
    s, se, b = new["slope_orders_per_relative_intensity"], new["slope_stderr"], new["ponderomotive_bound"]
    assert len(new["knees"]) == len(new["relative_intensities"]) == 5 and 0 < se < 0.05 * s
    assert abs(s / b - 1.0) < 0.02                       # at this intensity the slope sits on the bound
    assert new["within_bound"] == (s <= b * (1.0 + 1e-9) + 2.0 * se) and new["within_bound"]
    assert new["below_bound_strictly"] == (s <= b * (1.0 + 1e-9))
    with pytest.raises(ValueError, match="n_points"):
        cutoff_slope(ar, E, W, n_points=1, **kw)
    with pytest.raises(ValueError, match="rel_step"):
        cutoff_slope(ar, E, W, rel_step=1.0, **kw)


def test_the_fano_factor_of_a_squeezed_driver_is_exact_at_any_brightness():
    """D(alpha) S(r)|0> with n photons has F = e^{-2r} (1 - sinh^2 r / n) + 2 sinh^2 r cosh^2 r / n: e^{-2r} only for a
    bright driver, and above one once the photons of the squeezing weigh in; against the photon-number variance of
    the state in Fock space."""
    import qutip as qt

    from ultrafastq.qhhg.cutoff_fluctuations import squeezed_fano

    r, n, dim = 1.2, 30.0, 400
    alpha = np.sqrt(n - np.sinh(r) ** 2)
    N = qt.num(dim)
    for sign, quadrature in ((1.0, "amplitude"), (-1.0, "phase")):
        psi = qt.displace(dim, alpha) * qt.squeeze(dim, sign * r) * qt.basis(dim, 0)
        assert np.isclose(qt.expect(N, psi), n, rtol=1e-9)
        assert np.isclose(squeezed_fano(r, n, quadrature), qt.variance(N, psi) / n, rtol=1e-8)
    assert np.isclose(driver_fano(AmplitudeSqueezedDriver(1.2), 30.0)["fano"], squeezed_fano(1.2, 30.0), rtol=1e-12)
    strong = driver_fano(AmplitudeSqueezedDriver(2.5), 1e3)
    assert np.isclose(strong["fano"], 2.7595, atol=1e-3) and not strong["sub_poissonian"]     # e^{-5} = 0.0067 is the bright limit
    assert driver_fano(AmplitudeSqueezedDriver(4.0), 1e6)["fano"] > 1.0
    assert np.isclose(fano_reference("amplitude_squeezed", 30.0, squeezing=1.2)["ratio"], squeezed_fano(1.2, 30.0))
    with pytest.raises(ValueError, match="photons"):
        driver_fano(AmplitudeSqueezedDriver(3.0), 50.0)                       # sinh^2 3 = 100 photons of squeezing


def test_the_witness_measures_a_resolved_driver_and_restates_an_unresolved_one():
    """A thermal driver spans many knee steps: the ratio is measured on the sampled cutoffs, depends on the medium and
    comes out below the Fano factor by the quadrature error of the nodes.  A coherent or squeezed driver of bright
    light lies below one knee step: the ratio is the driver's Fano factor, named as an input, without a significance."""
    sl = cutoff_slope(GasJet(0.5), E0, W, n_cycles=6, pts_per_cycle=120)["slope_orders_per_relative_intensity"]
    kw = dict(n_photons=1e3, n_samples=8, slope=sl, n_cycles=6, pts_per_cycle=120)
    coh = sub_sql_witness(CoherentDriver(), GasJet(0.5), E0, W, **kw)
    assert np.isclose(coh["ratio"], 1.0, atol=1e-9) and not coh["sub_sql"] and not coh["p_function_negative"]
    sq = sub_sql_witness(AmplitudeSqueezedDriver(0.8), GasJet(0.5), E0, W, **kw)
    assert np.isclose(sq["ratio"], driver_fano(AmplitudeSqueezedDriver(0.8), 1e3)["fano"]) and sq["sub_sql"] and sq["p_function_negative"]
    ph = sub_sql_witness(PhaseSqueezedDriver(0.5), GasJet(0.5), E0, W, **kw)
    assert ph["ratio"] > 1.0 and not ph["sub_sql"]                            # the conjugate quadrature is anti-squeezed
    for w in (coh, sq, ph):
        assert w["ratio_source"] == "driver's Fano factor (input)" and not w["knee_resolved"]
        assert w["significance"] is None and w["stderr"] is None and np.isnan(w["ratio_sampled"])
    kw = dict(n_photons=1e3, n_samples=8, n_cycles=6, pts_per_cycle=120)
    th = sub_sql_witness(ThermalDriver(), GasJet(0.5), E0, W, **kw)
    assert th["ratio_source"] == "sampled cutoffs" and th["knee_resolved"] and th["significance"] == 0.0
    assert th["ratio"] == th["ratio_sampled"] != th["fano_input"] and np.isclose(th["fano_input"], 1001.0)
    assert 0.6 < th["ratio"] / th["fano_input"] < 0.85 and not th["sub_sql"]   # 8 stratified nodes: 0.71 of the variance
    other = sub_sql_witness(ThermalDriver(), GasJet(0.579), E0, W, **kw)       # another medium, another measured ratio
    assert other["fano_input"] == th["fano_input"] and abs(other["ratio"] / th["ratio"] - 1.0) > 1e-3


def test_linearity_flag_and_shot_budget():
    """Each driver takes the cutoff slope over its own intensity range (slope=None). A thermal driver spans many knee
    steps and its sampled cutoff variance follows the linear transduction (ratio 0.999 at 1e14 W/cm^2; 1.065 if the
    thermal law loses the mass below its first grid point); a coherent driver of 1e3 photons
    spreads less than one knee step, which the knee cannot resolve."""
    kw = dict(n_photons=1e3, n_samples=8, n_cycles=6, pts_per_cycle=120)
    narrow = cutoff_variance(CoherentDriver(), GasJet(0.5), E0, W, **kw)
    broad = cutoff_variance(ThermalDriver(), GasJet(0.5), E0, W, **kw)
    assert broad["knee_resolved"] and broad["linear_response_valid"] and abs(broad["linearity_ratio"] - 1.0) < 0.25
    assert broad["slope_rel_step"] == 0.9 and not broad["slope_range_floored"]
    assert not narrow["knee_resolved"] and not narrow["linear_response_valid"] and narrow["slope_range_floored"]
    assert "knee step" in narrow["linear_response_reason"]
    assert 2.0 * narrow["intensity_spread"] < narrow["knee_step"]             # shot noise 1/sqrt(n) = 0.03 < 0.16
    assert broad["variance"] > narrow["variance"] and narrow["variance_sql"] > 0
    est = shots_to_certify_sub_sql(0.5)
    assert isinstance(est, DesignEstimate) and est.value > 1 and est.band[1] == 4 * est.band[0]
    assert shots_to_certify_sub_sql(0.9).value > est.value                    # a shallower dip costs more shots


def test_the_shot_budget_follows_the_chi_square_law():
    """The budget is the smallest number of shots at which the chi-square upper bound of the variance ratio, at the
    expected estimate, lies below one: 14 shots at R = 1/e (the normal approximation gives 3.6, where it does not
    hold) and 174 at R = 0.8 (124); the two meet for a shallow dip."""
    from scipy.stats import chi2

    for R, shots, normal in ((float(np.exp(-1.0)), 14, 3.6), (0.5, 24, 8.7), (0.8, 174, 123.9)):
        est = shots_to_certify_sub_sql(R)
        assert est.value == shots and abs(est.extra["normal_approximation"] - normal) < 0.06
        M = int(est.value)
        assert (M - 1) * R <= chi2.ppf(0.025, M - 1) and (M - 2) * R > chi2.ppf(0.025, M - 2)
    shallow = shots_to_certify_sub_sql(0.98)
    assert abs(shallow.value / shallow.extra["normal_approximation"] - 1.0) < 0.1
    assert shots_to_certify_sub_sql(0.8, confidence=0.90).value < shots_to_certify_sub_sql(0.8).value
    with pytest.raises(ValueError):
        shots_to_certify_sub_sql(1.2)
