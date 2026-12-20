"""Frontier watch-list machinery: free-electron tomography, local chirality, X-ray pair covariance, Ramsey control."""
import numpy as np
import pytest

from ultrafastq.dynamics import (
    coherence_profile,
    fringe_visibility,
    jittered_fringe,
    measure,
    pinem_reconstruct,
    pinem_spectrograms,
    pinem_stability,
    psd_projection,
    qubit_leakage,
    reconstruct,
    sheared_spectrum,
    zero_loss_probability,
)
from ultrafastq.dynamics.free_electron_ramsey import fringe_closed_form
from ultrafastq.structured_light import (
    dissymmetry,
    enantiosensitive_report,
    field_pseudoscalar,
    magnetic_dipole_dissymmetry,
    mirror_image,
    molecular_pseudoscalar,
    rotational_average,
)
from ultrafastq.xray_qo import (
    accidental_limited_product,
    certification_time,
    detected_widths,
    double_gaussian_pair,
    epr_product,
    measurement_time,
)


def _pure(n):
    psi = np.exp(-0.5 * ((np.arange(n) - (n - 1) / 2) / 1.3) ** 2) * np.exp(1j * 0.4 * np.arange(n))
    psi = psi / np.linalg.norm(psi)
    return np.outer(psi, psi.conj())


def test_shearing_tomography():
    rho = _pure(5)
    rec = reconstruct(measure(rho))
    assert np.max(np.abs(rec["raw"] - rho)) < 1e-12
    mixed = np.diag(np.real(np.diag(rho))).astype(complex)
    assert np.allclose(sheared_spectrum(rho, 0, 0.0), sheared_spectrum(mixed, 0, 0.0))
    assert coherence_profile(rho)[1] > 0.1 and coherence_profile(mixed)[1] < 1e-12
    w = np.linalg.eigvalsh(psd_projection(rho - 0.05 * np.eye(5)))
    assert np.min(w) > -1e-12


def test_pinem_problem():
    couplings = [0.2, 0.4j, 0.6, 0.8j]
    st5, st7 = pinem_stability(5, couplings), pinem_stability(7, couplings)
    assert not st5["informationally_complete"] and st7["condition_number"] > st5["condition_number"]
    rho = _pure(7)
    data = pinem_spectrograms(rho, couplings)
    assert np.all(data > -1e-12)
    rec = pinem_reconstruct(data, 7, couplings, constrain=True)
    assert np.min(np.real(np.linalg.eigvalsh(rec))) > -1e-9 and abs(np.trace(rec) - 1) < 1e-9


def _equally_spaced(d, modulus):
    """2d - 1 couplings of one modulus and equally spaced phases."""
    m = 2 * d - 1
    return [modulus * np.exp(2j * np.pi * k / m) for k in range(m)]


def test_pinem_spectrograms_read_the_window_of_the_state_or_the_whole_output_spectrum():
    from ultrafastq.dynamics.electron_tomography import pinem_operator
    rho = _pure(7)
    for g in (0.3, 0.6j, 2.0 * np.exp(0.7j)):                    # the window is the truncated ladder operator's
        u = pinem_operator(g, 3)
        assert np.allclose(pinem_spectrograms(rho, [g])[0], np.real(np.diag(u @ rho @ u.conj().T)), atol=1e-14)
    window, whole = pinem_spectrograms(rho, [2.0]), pinem_spectrograms(rho, [2.0], pad="whole")
    assert window.shape == (1, 7) and whole.shape[1] > 7 + 2 * 10 and (whole.shape[1] - 7) % 2 == 0
    assert abs(whole.sum() - 1) < 1e-12 and window.sum() < 0.9   # a strong coupling carries the electron out of the window
    pad = (whole.shape[1] - 7) // 2
    assert np.allclose(whole[0, pad:pad + 7], window[0], atol=1e-14)
    assert np.allclose(pinem_spectrograms(rho, [2.0], pad=pad), whole, atol=0)
    with pytest.raises(ValueError):
        pinem_spectrograms(rho, [2.0], pad="all")
    with pytest.raises(ValueError):
        pinem_spectrograms(rho, [2.0], pad=-1)


def test_the_condition_number_of_the_pinem_map_is_that_of_the_data_read():
    """Read on the d energies of the state a strong coupling loses most of the output, and the condition number
    measures the window; on the whole output spectrum the strong couplings condition the map best."""
    weak = [pinem_stability(d, _equally_spaced(d, 0.6), pad="whole")["condition_number"] for d in (3, 5, 7)]
    strong = [pinem_stability(d, _equally_spaced(d, 2.0), pad="whole")["condition_number"] for d in (3, 5, 7)]
    assert np.allclose(strong, [2.367, 3.017, 4.977], rtol=2e-3) and np.allclose(weak, [4.623, 18.75, 414.7], rtol=2e-3)
    assert strong[0] < strong[1] < strong[2] and all(s < w for s, w in zip(strong, weak))
    windowed = pinem_stability(3, _equally_spaced(3, 2.0))
    assert windowed["condition_number"] > 30 * strong[0] and windowed["energies_read"] == 3
    st = pinem_stability(5, _equally_spaced(5, 2.0), pad="whole")
    more = pinem_stability(5, _equally_spaced(5, 2.0), pad=(st["energies_read"] - 5) // 2 + 8)
    assert st["informationally_complete"] and st["null_dimension"] == 0
    assert abs(more["condition_number"] / st["condition_number"] - 1) < 1e-9     # the padding holds the spectrum
    # couplings of phases 0 and pi/2 miss the imaginary parts of the coherences of even order, on any readout
    two = pinem_stability(5, [0.2, 0.4j, 0.6, 0.8j], pad="whole")
    assert two["rank"] == 21 and two["null_dimension"] == 4 and not two["informationally_complete"]
    assert pinem_stability(5, [0.2, 0.4j, 0.6, 0.8j])["rank"] == 20             # four rows of five numbers


def test_the_pinem_functions_take_a_ladder_of_an_even_number_of_levels():
    rho = _pure(6)
    cps = _equally_spaced(6, 0.6)
    data = pinem_spectrograms(rho, cps)
    assert data.shape == (11, 6) and np.all(data > -1e-14)
    st = pinem_stability(6, cps)
    assert st["rank"] == 36 and st["informationally_complete"]
    assert np.linalg.norm(pinem_reconstruct(data, 6, cps, constrain=False) - rho) < 1e-9
    whole = pinem_spectrograms(rho, cps, pad="whole")
    assert np.allclose(whole.sum(axis=1), 1.0, atol=1e-12)
    rec = pinem_reconstruct(whole, 6, cps)                                    # the padded rows say how they were read
    assert np.linalg.norm(rec - rho) < 1e-8
    with pytest.raises(ValueError, match="energies"):
        pinem_reconstruct(whole[:, :-1], 6, cps)


def test_pinem_reconstruct_converges_to_the_constrained_optimum():
    """Regression: the constrained iteration took its gradient on the parameter vector and clipped eigenvalues, so it
    ended farther from the state than plain least squares (0.044 against 0.015 below) and drifted away with more
    iterations. Projected gradient in the Frobenius metric with the step 1/L converges."""
    from ultrafastq.dynamics.cv_electron_tomography import _parameters_from_hermitian, fidelity, pinem_forward_operator
    n = 7
    psi = np.exp(-0.5 * ((np.arange(n) - 3) / 1.2) ** 2) * np.exp(0.5j * np.arange(n))
    rho = np.outer(psi, psi.conj()) / np.vdot(psi, psi).real
    rich = [a * np.exp(1j * p) for a in (0.3, 0.6, 0.9) for p in np.linspace(0, np.pi, 8, endpoint=False)]
    four = [0.2, 0.4j, 0.6, 0.8j]
    for cps in (rich, four):                                                  # exact data: the state itself
        rec, info = pinem_reconstruct(pinem_spectrograms(rho, cps), n, cps, full_output=True)
        assert info["converged"] and fidelity(rho, rec) > 0.99 and np.linalg.norm(rec - rho) < 1e-8
    noisy = pinem_spectrograms(rho, rich) + np.random.default_rng(0).normal(0, 1e-4, (24, 7))
    errs = [np.linalg.norm(pinem_reconstruct(noisy, n, rich, constrain=c) - rho) for c in (False, True)]
    assert errs[1] < 0.005 < errs[0]                                          # 0.0008 and 0.015; was 0.044 constrained
    longer = pinem_reconstruct(noisy, n, rich, iterations=50000)
    assert np.linalg.norm(longer - pinem_reconstruct(noisy, n, rich)) < 1e-10   # no drift with more iterations
    for cps in (rich, four):                                                  # never worse than least squares
        a = pinem_forward_operator(n, cps)
        clean = pinem_spectrograms(rho, cps)
        for k, sigma in enumerate((1e-4, 1e-3, 1e-2)):
            d = clean + np.random.default_rng(10 + k).normal(0, sigma, clean.shape)
            c, u = pinem_reconstruct(d, n, cps), pinem_reconstruct(d, n, cps, constrain=False)
            assert np.linalg.norm(c - rho) <= np.linalg.norm(u - rho)
            assert np.linalg.norm(a @ _parameters_from_hermitian(c - rho)) <= np.linalg.norm(a @ _parameters_from_hermitian(u - rho)) + 1e-12
            assert np.min(np.linalg.eigvalsh(c)) > -1e-12 and abs(np.trace(c).real - 1) < 1e-12
    with pytest.warns(RuntimeWarning, match="not converged"):
        pinem_reconstruct(pinem_spectrograms(rho, four), n, four, iterations=5)


def test_psd_projection_is_the_nearest_state():
    """Regression: eigenvalues (0.9, 0.3, -0.2) were clipped and rescaled to (0.75, 0.25, 0); the nearest unit-trace
    state has (0.8, 0.2, 0)."""
    m = np.diag([0.9, 0.3, -0.2]).astype(complex)
    p = psd_projection(m)
    assert np.allclose(p, np.diag([0.8, 0.2, 0.0]), atol=1e-14)
    assert np.linalg.norm(p - m) < np.linalg.norm(np.diag([0.75, 0.25, 0.0]) - m)
    rng = np.random.default_rng(1)
    h = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    h = h + h.conj().T
    p = psd_projection(h)
    for _ in range(200):                                                      # variational inequality of the projection
        g = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
        s = g @ g.conj().T / np.trace(g @ g.conj().T).real
        assert np.real(np.trace((h - p).conj().T @ (s - p))) <= 1e-12
    with pytest.raises(ValueError):
        psd_projection(h, trace=0.0)


def test_local_chirality():
    d1, d2, d3 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0.1, 0.2, 0.8])
    chi = molecular_pseudoscalar(d1, d2, d3)
    assert abs(chi + molecular_pseudoscalar(mirror_image(d1), mirror_image(d2), mirror_image(d3))) < 1e-15
    assert abs(rotational_average(d1, d2, d3)["closed_form"] - chi / 6) < 1e-15
    # the antisymmetrized estimator returns chi/6 like the closed form and the raw average
    ra = rotational_average(d1, d2, d3, n_samples=200000, seed=1)
    assert abs(ra["monte_carlo"] / ra["closed_form"] - 1) < 0.02 and abs(ra["monte_carlo_raw"] / ra["closed_form"] - 1) < 0.02
    assert abs(ra["monte_carlo"] - ra["monte_carlo_raw"]) < 0.02 * abs(chi / 6)
    # h5 of the synthetic chiral field: the two-colour phase turns it, the mirror image (phi + pi) flips it, and one
    # colour or a planar (linear omega) or circular omega field carries none
    h = field_pseudoscalar(1, 1, np.pi / 2)
    assert abs(abs(field_pseudoscalar(1, 1, 0.0)) - abs(h)) < 1e-15 and abs(field_pseudoscalar(1, 1, 3 * np.pi / 2) + h) < 1e-15
    assert abs(abs(h) - 4 / (3 * np.sqrt(3))) < 1e-15
    assert field_pseudoscalar(1, 0, 1.0) == 0 and field_pseudoscalar(1, 1, 1.0, ellipticity=0.0) == 0
    assert field_pseudoscalar(1, 1, 1.0, ellipticity=1.0) == 0
    assert abs(dissymmetry(1.0, 1.0)["percent"] - 100) < 1e-9 and abs(dissymmetry(1.0, 1j)["g"]) < 1e-15
    assert magnetic_dipole_dissymmetry(800, 0.5)["g"] < 0.05
    assert enantiosensitive_report(d1, d2, d3, achiral_amplitude=abs(chi / 6 * h))["percent"] > 99
    assert enantiosensitive_report(d1, d2, d3, phase=0.0, achiral_amplitude=abs(chi / 6 * h))["percent"] < 1e-9


def _double_gaussian_on_a_grid(sigma_p, sigma_s, n=480):
    """The Schmidt number (singular values) and the conditional width of x1 given x2 of the double Gaussian with
    Delta(k1 + k2) = sigma_p and Delta(x1 - x2) = sigma_s, from its wavefunction on a grid.  In the wavenumbers the
    state is the double Gaussian with Delta(k1 + k2) = sigma_p and Delta(k1 - k2) = 1/sigma_s."""
    s_plus, s_minus = 1.0 / sigma_p, sigma_s                  # Delta(x1 + x2) and Delta(x1 - x2)
    half = 6.0 * max(s_plus, s_minus)
    x = np.linspace(-half, half, n)
    x1, x2 = np.meshgrid(x, x, indexing="ij")
    psi = np.exp(-(x1 + x2) ** 2 / (4 * s_plus**2) - (x1 - x2) ** 2 / (4 * s_minus**2))
    psi /= np.linalg.norm(psi)
    lam = np.linalg.svd(psi, compute_uv=False) ** 2
    prob = psi**2
    v11, v12 = np.sum(prob * x1**2), np.sum(prob * x1 * x2)
    return 1.0 / np.sum(lam**2), np.sqrt(v11 - v12**2 / v11)


def test_the_schmidt_number_of_a_double_gaussian_pair_is_that_of_its_wavefunction():
    """K = (P + 1/P)/2 for P = sigma_p sigma_s, at least one, and the product of the conditional widths is 1/(2K)."""
    for sp, ss in ((0.05, 1.0), (0.2, 0.5), (0.5, 0.9), (0.5, 1.0), (1.0, 1.0), (2.0, 1.5)):
        pair = double_gaussian_pair(sp, ss)
        k_grid, x_cond = _double_gaussian_on_a_grid(sp, ss)
        _, k_cond = _double_gaussian_on_a_grid(1.0 / sp, 1.0 / ss)       # the same state in the wavenumbers
        assert abs(pair["schmidt_number"] / k_grid - 1.0) < 1e-6
        assert abs(pair["conditional_product"] / (x_cond * k_cond) - 1.0) < 1e-6
        assert abs(2 * pair["schmidt_number"] * pair["conditional_product"] - 1.0) < 1e-12
        assert pair["schmidt_number"] >= 1.0 and pair["conditional_product"] <= pair["epr_product"] + 1e-15
        assert pair["entangled"] == (abs(sp * ss - 1.0) > 1e-9)
        assert pair["widths_below_reid_bound"] == (sp * ss < 0.5)
    half = double_gaussian_pair(0.5, 1.0)                     # at Reid's bound the pair is entangled, K = 5/4
    assert half["entangled"] and not half["widths_below_reid_bound"] and abs(half["schmidt_number"] - 1.25) < 1e-12
    assert not double_gaussian_pair(1.0, 1.0)["entangled"]
    with pytest.raises(ValueError):
        double_gaussian_pair(0.0, 1.0)


def test_a_far_field_pixel_widens_the_wavenumber_by_its_angle_times_the_photon_wavenumber():
    pair = double_gaussian_pair(0.05, 1.0)
    k0, pitch, dist = 40.0, 0.5, 10.0
    w = detected_widths(pair, pixel=pitch, distance=dist, wavenumber=k0)
    assert abs(w["sigma_sum_k"] ** 2 - (0.05**2 + 2 * (k0 * pitch / dist) ** 2 / 12)) < 1e-15
    assert abs(w["sigma_diff_x"] ** 2 - (1.0 + 2 * pitch**2 / 12)) < 1e-15
    # the detected product does not depend on the unit of length: lengths times s, wavenumbers over s
    s = 7.0
    scaled = detected_widths(double_gaussian_pair(0.05 / s, 1.0 * s), pixel=pitch * s, distance=dist * s, wavenumber=k0 / s)
    assert abs(scaled["product"] / w["product"] - 1.0) < 1e-12
    # lengths in units of lambda/2pi: the wavenumber is one and the angle is the wavenumber
    unit = detected_widths(pair, pixel=pitch, distance=dist)
    assert abs(unit["sigma_sum_k"] ** 2 - (0.05**2 + 2 * (pitch / dist) ** 2 / 12)) < 1e-15


def test_xray_pair_covariance():
    pair = double_gaussian_pair(0.1, 0.5)
    assert abs(pair["schmidt_number"] - 0.5 * (0.05 + 1 / 0.05)) < 1e-12 and pair["entangled"]
    assert epr_product(1.0, 0.6)["violated"] is False
    assert detected_widths(pair, pixel=1.0, distance=5.0)["product"] > pair["epr_product"]
    formal = accidental_limited_product(pair, 0.1, extent_x=40.0, extent_k=2.0, method="formal")["product"]
    fitted = accidental_limited_product(pair, 0.1, extent_x=40.0, extent_k=2.0, method="fit")["product"]
    assert formal > fitted
    assert abs(measurement_time(0.05, 4145)["pairs"] - 200) < 1e-9
    assert certification_time(pair, 1000.0)["certifiable"]


def test_free_electron_ramsey():
    assert abs(zero_loss_probability(0.7, 0.7, np.pi) - 1) < 1e-12
    ph = np.linspace(0, 2 * np.pi, 9)
    num = np.array([zero_loss_probability(0.5, 0.5, p) for p in ph])
    assert np.max(np.abs(num - fringe_closed_form(0.5, ph))) < 1e-12
    grid = np.linspace(-np.pi, np.pi, 41)
    assert fringe_visibility(jittered_fringe(0.4, grid, jitter=1.5)) < fringe_visibility(jittered_fringe(0.4, grid, jitter=0.0))
    assert abs(zero_loss_probability(0.4, 0.4, 0.3, drift=4 * np.pi) - zero_loss_probability(0.4, 0.4, 0.3)) < 1e-12
    assert qubit_leakage(0.1)["leakage"] < qubit_leakage(0.5)["leakage"]
