"""Gain-dependent Schmidt modes: closed-form limits, the separable-source
identity, the gain dependence and the driver factory."""

import numpy as np
import pytest

from ultrafastq.bsv_source import (
    double_gaussian_jsa,
    driver_from_source,
    fixed_shape_error,
    gain_dependent_modes,
    gaussian_jsa,
    mode_number_vs_gain_dynamic,
    schmidt_spectrum,
)
from ultrafastq.results import ModeSpectrum

OM = np.linspace(-4, 4, 48)


def _separable():
    g = np.exp(-OM**2 / 2)
    sep = np.outer(g, g) / np.linalg.norm(np.outer(g, g))

    def F(z):
        return sep.astype(complex)
    F.grid = OM
    return F


def test_lowgain_limit_reproduces_the_geometric_closed_form():
    F = double_gaussian_jsa(OM, pump_sigma=1.0, phasematch_sigma=0.25)
    out = gain_dependent_modes(F, 1e-4, n_z=8)
    an = schmidt_spectrum(1e-4, pump_sigma=1.0, phasematch_sigma=0.25)
    assert np.isclose(out["mode_number_lowgain"], an["schmidt_K"], rtol=1e-7)
    assert np.isclose(out["mode_number"][-1], an["schmidt_K"], rtol=1e-6)
    assert np.allclose(out["schmidt_weights_lowgain"][:5], an["lambdas"][:5], rtol=1e-6)
    assert out["bogoliubov_residual"] < 1e-12


def test_separable_source_is_one_gain_independent_mode():
    for gain in (0.5, 3.0):
        o = gain_dependent_modes(_separable(), gain, n_z=30)
        assert np.isclose(o["mode_number"][-1], 1.0, atol=1e-6)
        assert np.isclose(o["r_k"][-1][0], gain, rtol=1e-3)                       # library gain normalization
        assert np.isclose(o["mode_shape_overlap"][0], 1.0, atol=1e-8)
        assert np.isclose(o["broadening"], 1.0, atol=1e-6)
        assert np.isclose(o["photons"], np.sinh(gain) ** 2, rtol=1e-3)
        assert np.isclose(o["photons_both_arms"], 2 * o["photons"])


def test_gain_dependence_of_mode_number_shape_and_marginal():
    F = gaussian_jsa(OM, pump_width=1.0, gvm=3.0)
    ref = gain_dependent_modes(F, 1e-3, n_z=30)
    hi = gain_dependent_modes(F, 2.1, n_z=30, typed=True)        # a high gain on this grid (photons sinh^2(2.1) per mode)
    assert isinstance(hi, ModeSpectrum) and hi.bogoliubov_residual < 1e-10
    assert np.isclose(ref["mode_number"][-1], ref["mode_number_lowgain"], rtol=2e-3)   # low-gain identity
    assert hi.mode_number[-1] < 0.9 * ref["mode_number"][-1]                            # fewer modes at high gain
    assert hi.mode_shape_overlap[0] < 0.9                                               # shapes reshape
    assert hi.broadening > 1.0                                                          # marginal broadens (z-dependent Δk)
    flat = gain_dependent_modes(gaussian_jsa(OM, pump_width=1.0, gvm=0.0), 6.0, n_z=30)
    assert np.isclose(flat["mode_shape_overlap"][0], 1.0, atol=1e-6) and flat["broadening"] < 1.0   # no Δk(z): narrows instead
    assert flat["mode_number"][-1] < flat["mode_number_lowgain"]


def test_fixed_shape_error_flag_and_scan_and_driver():
    F = gaussian_jsa(OM, pump_width=1.0, gvm=3.0)
    assert fixed_shape_error(F, 1e-3, n_z=20)["fixed_shape_valid"]
    bad = fixed_shape_error(F, 6.0, n_z=30)
    assert not bad["fixed_shape_valid"] and bad["mode_number_ratio"] < 1.0
    scan = mode_number_vs_gain_dynamic(F, (0.5, 3.0, 6.0), n_z=20)
    assert len(scan["rows"]) == 3 and scan["mode_number"][-1] < scan["mode_number"][0]
    lo = driver_from_source(F, 1e-3, n_z=20)
    hi = driver_from_source(F, 6.0, n_z=20)
    assert hi.n_modes < lo.n_modes and 1 + 2 / hi.n_modes > 1 + 2 / lo.n_modes          # g² rises with gain
    fixed = driver_from_source(F, 6.0, mode_shapes="fixed", n_z=20)
    assert np.isclose(fixed.n_modes, lo.n_modes, rtol=2e-3)
    with pytest.raises(ValueError):
        gain_dependent_modes(F, 1.0, omega=np.linspace(-1, 1, 7), n_z=4)


def test_gain_is_the_dominant_mode_squeezing_on_any_window():
    """``gain`` is the squeezing parameter of the dominant mode of the first-order solution, so a phase-mismatched
    source does not depend on the frequency window (the normalization "local" does: gain 5 gives 24.7, 7.25 and 3.77
    photons on windows of +-4, +-6 and +-8)."""
    from ultrafastq.bsv_source import high_gain_pdc
    photons, old = [], []
    for half, n in ((4.0, 41), (6.0, 61), (8.0, 81)):
        F = gaussian_jsa(np.linspace(-half, half, n), pump_width=1.0, gvm=3.0)
        photons.append(gain_dependent_modes(F, 1.5, n_z=30, stride=30)["photons"])
        old.append(gain_dependent_modes(F, 5.0, n_z=30, stride=30, gain_normalization="local")["photons"])
        assert np.isclose(gain_dependent_modes(F, 1.5, n_z=30, time_ordering=False)["r_k"][-1].max(), 1.5, rtol=1e-10)
        assert np.isclose(high_gain_pdc(F, 1.5, n_z=30, time_ordering=False)["r_k"][0], 1.5, rtol=1e-6)
    assert max(photons) / min(photons) - 1 < 0.01
    assert np.allclose(old, [24.70, 7.25, 3.77], rtol=2e-3)
    with pytest.raises(ValueError):
        gain_dependent_modes(F, 1.0, n_z=4, gain_normalization="frobenius")


def test_z_independent_source_is_the_fixed_shape_schmidt_spectrum():
    """A z-independent JSA has r_k = gain sqrt(lambda_k / lambda_0) at every gain, the convention of schmidt_spectrum."""
    from ultrafastq.bsv_source import high_gain_pdc
    F = double_gaussian_jsa(OM, pump_sigma=1.0, phasematch_sigma=0.25)
    an = schmidt_spectrum(1.5, pump_sigma=1.0, phasematch_sigma=0.25, n_modes=OM.size)
    o = gain_dependent_modes(F, 1.5, n_z=4)
    assert np.allclose(np.sort(o["r_k"][-1])[::-1][:8], an["r_k"][:8], atol=1e-10)
    assert np.isclose(high_gain_pdc(F, 1.5, n_z=4)["photons"], 2 * np.sum(an["n_k"]), rtol=1e-8)


def test_marginal_width_is_insensitive_to_the_sinc_tails():
    """The marginal width is the half-width of its central 68.3 %; the RMS width of a sinc marginal grows with the
    window and is kept as marginal_width_rms."""
    core, rms = [], []
    for half, n in ((4.0, 41), (8.0, 81), (12.0, 121)):
        o = gain_dependent_modes(gaussian_jsa(np.linspace(-half, half, n), pump_width=1.0, gvm=3.0), 1e-3, n_z=30, stride=30)
        core.append(o["marginal_width_lowgain"])
        rms.append(o["marginal_width_rms_lowgain"])
    assert max(core) / min(core) - 1 < 0.05 and rms[-1] / rms[0] > 1.5
    g = gain_dependent_modes(double_gaussian_jsa(OM, 1.0, 0.25), 1e-3, n_z=4)        # a Gaussian marginal: they agree
    assert np.isclose(g["marginal_width_lowgain"], g["marginal_width_rms_lowgain"], rtol=0.01)


def test_fixed_shape_flag_judges_the_shapes():
    """"""
    F = double_gaussian_jsa(np.linspace(-4, 4, 60), 1.0, 0.25)
    for gain in (0.5, 1.0, 2.0):
        fe = fixed_shape_error(F, gain, n_z=4)
        assert fe["fixed_shape_valid"] and abs(fe["mode_number_ratio_fixed_shape"] - 1) < 1e-9
        assert abs(fe["dominant_mode_overlap"] - 1) < 1e-9
    assert fixed_shape_error(F, 1.0, n_z=4)["mode_number_ratio"] < 0.95             # against the low-gain number
    bad = fixed_shape_error(gaussian_jsa(OM, pump_width=1.0, gvm=3.0), 2.1, n_z=30)
    assert not bad["fixed_shape_valid"] and bad["dominant_mode_overlap"] < 0.9 and bad["mode_number_ratio_fixed_shape"] < 1


def test_driver_keeps_the_fractional_mode_number_of_the_source():
    """"""
    F = gaussian_jsa(np.linspace(-6, 6, 61), pump_width=1.0, gvm=3.0)
    g2s = []
    for gain in (0.05, 0.5, 1.0, 1.5):
        d = driver_from_source(F, gain, n_z=30)
        E, P = d.amplitude_distribution(1.0)
        intensity = E**2
        g2 = np.trapezoid(intensity**2 * P, E) / np.trapezoid(intensity * P, E) ** 2
        assert 1 < d.n_modes < 2 and abs(g2 / (1 + 2 / d.n_modes) - 1) < 5e-3
        assert abs(1 / np.sum(d.schmidt_weights**2) / d.n_modes - 1) < 1e-3 and d.schmidt_weights_dropped < 1e-5
        g2s.append(g2)
    assert np.all(np.diff(g2s) > 0) and g2s[0] < 2.6
    fns = d.sample_waveforms(20000, 1.0, 0.057, 800.0, rng=np.random.default_rng(3), stratified=False)
    W = np.array([f.relative_energy for f in fns])
    assert len(fns[0].coefficients) == d.schmidt_weights.size
    assert abs(np.mean(W**2) / W.mean() ** 2 - (1 + 2 * np.sum(d.schmidt_weights**2))) < 0.08
