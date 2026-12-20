"""Gonzalez-Monge, Reibnitz Willemann & Feist 2025: when the Husimi average of semiclassical responses is exact."""
import numpy as np

from ultrafastq.qhhg import (
    coherent_husimi,
    diagonal_approximation_error,
    diagonal_marginal,
    husimi_average,
    jc_excited_population_exact,
    jc_excited_population_propagated,
    jc_husimi_average,
    jc_semiclassical,
    photon_number_for_intensity,
    photons_for_field,
    positive_p_weight,
    revival_time,
    single_photon_field,
)


def test_positive_p_and_husimi():
    assert abs(diagonal_marginal() - 1) < 1e-10
    q = lambda a: coherent_husimi(a, 2.0)  # noqa: E731
    assert abs(positive_p_weight(2.0, 2.0, q) - float(q(2.0)) / (4 * np.pi)) < 1e-15   # diagonal: Q / 4 pi
    assert positive_p_weight(2.0, 4.0, q) < positive_p_weight(3.0, 3.0, q)             # off-diagonal suppressed
    assert abs(float(np.real(husimi_average(lambda a: np.abs(a) ** 2, 5.0))) - 26.0) < 1e-6   # antinormal order


def test_driven_emitter_routes_agree():
    t = np.linspace(0, 20, 30)
    assert np.max(np.abs(jc_excited_population_exact(9.0, 0.3, t) - jc_excited_population_propagated(9.0, 0.3, t))) < 1e-9
    assert np.allclose(jc_semiclassical(9.0, 0.3, np.array([0.0])), 0.0)
    hu = jc_husimi_average(9.0, 0.3, t)
    assert np.all((hu >= -1e-12) & (hu <= 1 + 1e-12))


def test_diagonal_error_scaling_and_limits():
    om, tmax = 1.0, 3 * 2 * np.pi
    errs = [diagonal_approximation_error(nb, om, t_max=tmax, n_t=300)["husimi_error"] for nb in (256, 1024, 4096)]
    slope = np.polyfit(np.log([256, 1024, 4096]), np.log(errs), 1)[0]
    assert -1.2 < slope < -0.8
    assert diagonal_approximation_error(4096, om, t_max=tmax, n_t=300)["semiclassical_error"] < 0.01
    longe = diagonal_approximation_error(1024, om, t_max=12 * 32.0, n_t=600)["husimi_error"]
    assert longe > 0.1                                             # past the collapse the approximation fails


def test_few_photon_revival():
    few = diagonal_approximation_error(4, 1.0, t_max=80.0, n_t=800)
    w = (few["t"] > 0.8 * few["revival_time"]) & (few["t"] < 1.2 * few["revival_time"])
    assert few["revival_in_window"] and np.ptp(few["exact"][w]) > 0.3 and np.ptp(few["husimi"][w]) < 0.05
    g = 1.0 / (2 * np.sqrt(64.0))
    assert abs(revival_time(64.0, g) - 4 * np.pi * 64.0) < 1e-9


def test_free_space_photon_budget():
    n = photon_number_for_intensity(1e14)
    assert 5e10 < n < 3e11
    assert abs(photons_for_field(0.05, 800e-9, 1e-18) / photons_for_field(0.05, 800e-9, 1e-21) - 1000) < 1e-6
    assert single_photon_field(800e-9, 1e-21) > single_photon_field(800e-9, 1e-18)
