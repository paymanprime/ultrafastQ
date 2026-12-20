"""Heavy-tailed photon statistics: closed forms, existence flags, the Hill
estimator, the sample-mean divergence and the quadrature guard."""

import numpy as np
import pytest

from ultrafastq.bsv_source import (
    empirical_mean_instability,
    fit_tail_exponent,
    moment_existence,
    pareto_photon_distribution,
    sample_pareto_photons,
)
from ultrafastq.drivers import BSVDriver, HeavyTailDriver
from ultrafastq.experiment import _stratified_nodes, ensemble_node_statistics_error


def test_closed_form_moments_and_normalization():
    for beta in (1.31, 2.5, 4.0):
        o = pareto_photon_distribution(beta, 1.0, 1e6, n_points=100000)
        assert np.isclose(np.trapezoid(o["pdf"], o["N"]), 1.0, rtol=1e-5)
        assert np.isclose(np.trapezoid(o["pdf"] * o["N"], o["N"]), o["truncated_mean"], rtol=1e-4)
        assert np.isclose(o["tail_index"], beta - 1.0)
    tight = pareto_photon_distribution(30.0, 1.0, 1e6)                       # beta -> infinity: mass at n_min
    assert tight["truncated_mean"] < 1.05 and tight["moments_finite"]
    with pytest.raises(ValueError):
        pareto_photon_distribution(1.31, 10.0, 1.0)
    with pytest.raises(ValueError):
        pareto_photon_distribution(1.0)


def test_moment_existence_convention():
    assert not moment_existence(1.31, 1)["exists"] and not moment_existence(1.31, 2)["exists"]
    assert moment_existence(2.5, 1)["exists"] and not moment_existence(2.5, 2)["exists"]      # beta > m+1
    assert moment_existence(4.0, 2)["exists"]
    assert "diverges" in moment_existence(1.31, 1)["reason"] and np.isclose(moment_existence(1.31, 1)["tail_index"], 0.31)


def test_hill_estimator_and_sample_mean_divergence():
    rng = np.random.default_rng(1)
    h = fit_tail_exponent(sample_pareto_photons(1.31, 1.0, 1e14, 100000, rng))
    assert abs(h["exponent"] - 1.31) < 0.05 and not h["mean_exists"] and h["exponent_ci95"][0] < 1.31 < h["exponent_ci95"][1]
    bad = empirical_mean_instability(1.31, (10**3, 10**5), n_repeats=8, rng=rng)
    good = empirical_mean_instability(4.0, (10**3, 10**5), n_repeats=8, rng=rng)
    assert bad["growth"] > 10 and abs(good["growth"] - 1) < 0.1
    with pytest.raises(ValueError):
        fit_tail_exponent(np.ones(5))


def test_driver_median_normalization_and_quadrature_guard():
    d = HeavyTailDriver(1.31)
    E, P = d.amplitude_distribution(0.05)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(E))])
    assert np.isclose(np.interp(0.5, cdf / cdf[-1], E), 0.05, rtol=1e-3)      # median, not mean
    assert d.heavy_tail and not d.moments_finite
    with pytest.raises(ValueError, match="quadrature"):
        _stratified_nodes(d, 0.05, 8)
    with pytest.raises(ValueError):
        ensemble_node_statistics_error(d, n_samples_list=(16,))
    ok = HeavyTailDriver(4.0)
    assert ok.moments_finite and len(_stratified_nodes(ok, 0.05, 6)[0]) == 6
    assert len(_stratified_nodes(BSVDriver(1), 0.05, 6)[0]) == 6             # unaffected


def test_heavy_tail_driver_is_single_color_and_every_mode_applies_the_finite_moment_guard():
    """``field_fn`` is the medium's default waveform (no custom helper), and a
    law without a finite mean is refused in every ensemble mode with the same
    message (the trajectory path once bypassed the guard)."""
    import pytest

    from ultrafastq.drivers import HeavyTailDriver
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import GasJet
    d = HeavyTailDriver(1.31)
    assert d.field_fn(0.05, 0.057, 300.0) is None
    for mode in ("intensity", "amplitude", "trajectory"):
        with pytest.raises(ValueError, match="explicitly"):
            run_experiment(d, GasJet(Ip=0.5), 0.05, 0.057, n_samples=3, n_cycles=2, pts_per_cycle=40, mode=mode)


def test_heavy_tail_driver_with_finite_moments_samples_its_own_law():
    """For β > 3 the trajectory and amplitude samplers draw from the driver's
    power law (median 1, random sign), not from the degenerate-BSV fallback."""
    import numpy as np

    from ultrafastq.drivers import HeavyTailDriver
    from ultrafastq.drivers.ensemble_sampling import sample_amplitudes, sample_mode_coefficients
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import GasJet
    d = HeavyTailDriver(4.0)
    rng = np.random.default_rng(3)
    c = sample_mode_coefficients(d, 4001, 1, rng)[:, 0]
    assert np.isclose(np.median(np.abs(c)), 1.0, rtol=0.02) and abs(np.mean(np.sign(c.real))) < 0.01
    E, P = d.amplitude_distribution(1.0)
    m2 = np.trapezoid(E**2 * P, E)                                  # second moment of the field law (finite at β = 4)
    assert np.isclose(np.mean(np.abs(c) ** 2), m2, rtol=0.05)
    assert np.isclose(np.median(np.abs(sample_amplitudes(d, 2001, 0.05, rng))), 0.05, rtol=0.03)
    out = run_experiment(d, GasJet(Ip=0.5), 0.05, 0.057, n_samples=3, n_cycles=2, pts_per_cycle=40, mode="trajectory")
    assert out["spectrum"].shape[0] > 0 and len(out["relative_energies"]) == 3
