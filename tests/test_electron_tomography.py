"""Jeng & Ropers 2025: tomography of free-electron states on the PINEM ladder."""
import warnings

import numpy as np
import pytest

from ultrafastq.dynamics import (
    coupling_from_pulse_duration,
    density_matrix,
    dispersion_operator,
    duration_from_fraction,
    electron_wigner,
    measured_spectra,
    optimal_compression,
    pinem_amplitudes,
    pinem_operator,
    pulse_fwhm_fraction,
    reconstruct_density_matrix,
    state_fidelity,
)


def test_comb_and_operator():
    c = pinem_amplitudes(2.0, 20)
    assert abs(np.sum(np.abs(c) ** 2) - 1) < 1e-9
    U = pinem_operator(2.0, 20)
    assert np.max(np.abs(U[:, 20] - c)) < 1e-12                       # the operator on the zero-loss electron
    dev = np.abs(U @ U.conj().T - np.eye(41))
    assert dev[8:33, 8:33].max() < 1e-5                                # unitary away from the truncation edge
    d = np.diag(dispersion_operator(0.3, 20))
    assert np.allclose(np.abs(d), 1.0) and abs(d[20] - 1) < 1e-12


def test_wigner_marginals_and_ridge():
    w = electron_wigner(density_matrix(pinem_amplitudes(2.0, 20)), n_theta=361)
    assert abs(w["norm"] - 1) < 1e-6
    assert np.max(np.abs(w["energy_marginal"] - w["populations"])) < 1e-9
    fit = np.polyfit(np.cos(w["theta"]), w["ridge"], 1)
    assert abs(fit[0] - 4.0) < 1e-6 and abs(fit[1]) < 1e-6            # ridge = 2|g| cos(theta)
    assert np.std(w["ridge"] - fit[0] * np.cos(w["theta"])) < 1e-6


def test_pure_phase_before_dispersion():
    w = electron_wigner(density_matrix(pinem_amplitudes(3.0, 24)), n_theta=241)
    f = pulse_fwhm_fraction(w["theta"], w["intensity"])
    assert f["fraction"] != f["fraction"] and f["modulation"] < 1e-9   # flat profile: no width to report
    y = np.linspace(0, 2 * np.pi, 101)
    peaked = np.exp(-((y - np.pi) ** 2) / 0.02)
    assert 0 < pulse_fwhm_fraction(y, peaked)["fraction"] < 0.2


def test_dispersive_compression():
    ocs = [optimal_compression(g, n_max=30, n_beta=81) for g in (2.0, 4.0, 6.0)]
    for o in ocs:
        assert 0.5 < o["beta"] / o["beta_estimate"] < 2.0
        assert 0 < o["fwhm_fraction"] < 0.3
    widths = [o["fwhm_fraction"] for o in ocs]
    assert all(b < a for a, b in zip(widths, widths[1:]))
    assert abs(duration_from_fraction(0.086, 800.0) - 224.0) / 224.0 < 0.03
    inv = coupling_from_pulse_duration(0.086, n_max=30)
    assert 1.0 < inv["coupling"] < 3.0
    # the width is read on 361 phases, so the tightest width steps from 32/361 to 31/361 of the period at
    # |g| = 1.70938, and the root finder returns that step to its tolerance of 1e-3; the Wigner marginal at the optimum
    assert abs(inv["coupling"] - 1.70938) < 1e-3
    for o in ocs:
        w = o["wigner"]
        assert pulse_fwhm_fraction(w["theta"], w["intensity"])["fraction"] == o["fwhm_fraction"]


def test_the_tightest_train_has_one_peak_above_half_maximum_per_period():
    """Past the classical focus the profile splits into caustic fringes, each narrower than the focused bunch: the
    compression returns the narrowest profile with a single peak, and counts the peaks of every shear."""
    g = 6.0
    oc = optimal_compression(g, n_max=30, n_beta=81)
    w = oc["wigner"]
    theta, profile = w["theta"], w["intensity"]
    y = (profile - profile.min()) / (profile.max() - profile.min())
    above = y >= 0.5
    assert int(np.sum(above & ~np.roll(above, 1))) == 1 and oc["n_peaks"] == 1
    assert abs(oc["beta"] / oc["beta_estimate"] - 1.30) < 0.02 and abs(oc["fwhm_fraction"] - 10 / 361) < 1e-12
    half = int(round(oc["fwhm_fraction"] * theta.size / 2))
    window = (int(np.argmax(profile)) + np.arange(-half, half + 1)) % theta.size
    assert profile[window].sum() * (theta[1] - theta[0]) > 0.3            # the bunch holds a third of the electron
    several = oc["peaks"] > 1
    assert several.any() and np.nanmin(oc["fractions"][several]) < oc["fwhm_fraction"]   # the fringes are narrower
    assert oc["peaks"].shape == oc["betas"].shape == oc["fractions"].shape
    # a profile of two equal peaks reports two, a flat one none
    x = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    two = np.exp(-((x - 1.0) ** 2) / 0.01) + np.exp(-((x - 4.0) ** 2) / 0.01)
    assert pulse_fwhm_fraction(x, two)["n_peaks"] == 2 and pulse_fwhm_fraction(x, np.ones_like(x))["n_peaks"] == 0


def test_a_ladder_of_an_even_number_of_levels_has_a_wigner_function_and_spectra():
    psi = np.exp(-0.5 * ((np.arange(6) - 2.5) / 1.5) ** 2) * np.exp(1j * 0.4 * np.arange(6))
    rho = density_matrix(psi)
    w = electron_wigner(rho, n_theta=181)
    assert w["W"].shape == (181, 11) and w["m"][0] == -2.0 and w["m"][-1] == 3.0
    assert abs(w["norm"] - 1) < 1e-12 and np.max(np.abs(w["energy_marginal"] - w["populations"])) < 1e-12
    amplitude = np.exp(-1j * np.outer(w["theta"], np.arange(6) - 2)) @ (psi / np.linalg.norm(psi))
    assert np.max(np.abs(w["intensity"] - np.abs(amplitude) ** 2 / (2 * np.pi))) < 1e-12   # the temporal profile
    m = measured_spectra(rho, 0.7, [0.0, 1.0])
    assert m["spectra"].shape == (2, 6) and abs(m["probabilities"].sum() - 1) < 1e-12
    with pytest.raises(ValueError, match="half-width"):
        measured_spectra(rho, 0.7, [0.0], n_max=3)
    # an odd ladder is labelled symmetrically about its zero-loss level
    w5 = electron_wigner(density_matrix(pinem_amplitudes(1.0, 2)), n_theta=61)
    assert w5["m"][0] == -2.0 and w5["m"][-1] == 2.0 and w5["W"].shape == (61, 9)


def test_the_two_fidelity_conventions_are_named_and_agree():
    from ultrafastq.dynamics.cv_electron_tomography import fidelity
    rng = np.random.default_rng(3)
    psi = rng.normal(size=5) + 1j * rng.normal(size=5)
    pure = density_matrix(psi)
    a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    sigma = a @ a.conj().T
    sigma /= np.trace(sigma).real
    overlap = float(np.real(np.vdot(psi, sigma @ psi)) / np.vdot(psi, psi).real)
    assert abs(state_fidelity(pure, sigma) - overlap) < 1e-6                 # the squared convention: <psi|sigma|psi>
    assert abs(fidelity(pure, sigma, squared=True) - overlap) < 1e-6
    assert abs(fidelity(pure, sigma) - np.sqrt(overlap)) < 1e-6              # the root convention, the default
    b = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    tau = b @ b.conj().T
    tau /= np.trace(tau).real
    assert abs(fidelity(sigma, tau, squared=True) - state_fidelity(sigma, tau)) < 1e-9
    assert abs(fidelity(sigma, tau) ** 2 - state_fidelity(sigma, tau)) < 1e-9


def _reconstruct(*args, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rec = reconstruct_density_matrix(*args, **kw)
    return rec, [(w.category, str(w.message)) for w in caught]


def test_tomographic_completeness():
    nm = 6
    rho = density_matrix(pinem_amplitudes(1.2, nm))
    many = measured_spectra(rho, 1.0, np.linspace(0, np.pi, 6), n_max=nm)
    assert abs(many["probabilities"].sum() - 1) < 1e-12 and many["spectra"].shape == (6, 2 * nm + 1)
    rec, caught = _reconstruct(many["probabilities"], many["povms"])
    assert state_fidelity(rho, rec["rho"]) > 0.99 and np.all(rec["eigenvalues"] > -1e-10)
    assert rec["povm_rank"] == 78 and [c for c, _ in caught] == [UserWarning]     # six phases: positivity does the rest
    one = measured_spectra(rho, 1.0, [0.0], n_max=nm)
    assert state_fidelity(rho, _reconstruct(one["probabilities"], one["povms"])[0]["rho"]) < 0.5
    assert abs(state_fidelity(rho, rho) - 1) < 1e-6      # square-root accumulation on a near-singular state


def test_reconstruction_reproduces_its_data_and_says_when_they_leave_the_state_open():
    """Regression: on the spectrum of one probe phase the RρR iteration fell into a two-step cycle, so its stopping rule
    never fired and it returned a state 0.056 away from its own data (0.045 after 401 iterations), silently; its
    objective also ignored the normalisation by the truncated ladder (Σ E_k ≠ 1)."""
    nm = 6
    rho = density_matrix(pinem_amplitudes(1.2, nm))
    one = measured_spectra(rho, 1.0, [0.0], n_max=nm)
    rec, caught = _reconstruct(one["probabilities"], one["povms"])
    assert rec["converged"] and rec["misfit"] <= 1e-8                         # was 0.056 after 400 iterations
    assert rec["povm_rank"] == 13 and not rec["informationally_complete"]
    assert [c for c, _ in caught] == [UserWarning] and "spans 13 of the 169" in caught[0][1]
    assert state_fidelity(rho, rec["rho"]) < 0.5                              # reproduced, not determined
    six = measured_spectra(rho, 1.0, np.linspace(0, np.pi, 6), n_max=nm)
    rec, _ = _reconstruct(six["probabilities"], six["povms"])
    assert rec["converged"] and rec["misfit"] <= 1e-8 and state_fidelity(rho, rec["rho"]) > 1 - 1e-6   # was 0.99838
    mixed = 0.7 * rho + 0.3 * np.eye(2 * nm + 1) / (2 * nm + 1)               # six phases do not single out a mixed state
    m = measured_spectra(mixed, 1.0, np.linspace(0, np.pi, 6), n_max=nm)
    rec, _ = _reconstruct(m["probabilities"], m["povms"])
    assert rec["converged"] and rec["misfit"] < 2e-8 and state_fidelity(mixed, rec["rho"]) < 0.99
    full = measured_spectra(rho, 1.0, np.linspace(0, np.pi, 25), n_max=nm)
    rec, caught = _reconstruct(full["probabilities"], full["povms"])
    assert rec["informationally_complete"] and not caught and rec["misfit"] <= 1e-8
    assert state_fidelity(rho, rec["rho"]) > 1 - 1e-6
    rng = np.random.default_rng(42)                                           # counts: the certified maximum
    counts = np.concatenate([rng.multinomial(10**4, row / row.sum()) for row in six["spectra"]]).astype(float)
    rec, _ = _reconstruct(counts, six["povms"])
    assert rec["converged"] and rec["likelihood_gap"] <= 1e-8 and rec["misfit"] > 1e-4
    assert state_fidelity(rho, rec["rho"]) > 0.99 and rec["eigenvalues"].min() > -1e-12
    rec, caught = _reconstruct(six["probabilities"], six["povms"], iterations=20)
    assert not rec["converged"] and RuntimeWarning in [c for c, _ in caught]
    with pytest.raises(ValueError, match="eigenvalue"):                       # a level that never gives a count
        reconstruct_density_matrix([1.0, 0.0], [np.diag([1.0, 0.0]), np.diag([0.0, 0.0])])
