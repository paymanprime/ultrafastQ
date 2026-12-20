"""Imai 2026: quadrature-heralded macroscopic quantum states of matter driven by BSV."""
import numpy as np
from scipy.linalg import expm

from ultrafastq.theory import (
    collective_spin,
    effective_field_strength,
    heralded_matter_state,
    preparation_time,
    quantum_fisher_information,
    resolution_crossover_time,
    stroboscopic_cat_state,
    tc_dicke_overlap,
    tc_heralded_coefficients,
    tc_qfi,
    tc_success_probability,
    tc_unconditional_density_matrix,
    tc_unconditional_qfi,
    tc_weighted_qfi_scaling,
    unconditional_matter_state,
)

N = 16


def _ground(n):
    psi = np.zeros(n + 1, complex)
    psi[-1] = 1.0
    return psi


def test_effective_field_strength_tracks_sqrt_photon_number():
    e = effective_field_strength(0.005, r=5.0)
    assert abs(e["F_c"] - 0.005 * np.exp(5.0)) < 1e-12
    assert abs(e["F_c_over_sqrt_n"] / (2 * 0.005) - 1) < 1e-3          # e^r -> 2 sqrt(n) for bright squeezing
    assert abs(effective_field_strength(0.01, mean_photons=np.sinh(2.0) ** 2)["r"] - 2.0) < 1e-9


def test_unconditional_state_stays_classical():
    dens = [tc_unconditional_qfi(N, t)["qfi_density"] for t in (0.0, 0.3, 1.0, 3.0, 8.0)]
    assert abs(dens[0] - 1.0) < 1e-9 and max(dens) <= 1.0 + 1e-9        # convexity: a mixture cannot exceed a branch
    assert all(b <= a + 1e-12 for a, b in zip(dens, dens[1:]))
    assert abs(dens[-1] - (N - 1) / (2 * (N + 1))) < 1e-3
    assert tc_unconditional_qfi(N, 3.0)["purity"] < 0.5


def test_unconditional_closed_form_matches_the_branch_mixture():
    sp = collective_spin(N)
    for tau in (0.0, 0.7, 1.5):
        ex = unconditional_matter_state(lambda F, t=tau: expm(-2j * F * t * sp["Jx"]) @ _ground(N), 1.0, n_nodes=400)
        assert np.max(np.abs(ex["rho"] - tc_unconditional_density_matrix(N, tau))) < 1e-6
        assert ex["purity"] <= 1 + 1e-12


def test_heralded_state_is_the_gaussian_polarization_filter():
    sp = collective_spin(N)
    for tau, q in ((1.0, 0.0), (2.0, 4.0)):
        h = heralded_matter_state(lambda F: expm(-2j * F * tau * sp["Jx"]) @ _ground(N), 1.0, q_tilde=q, n_nodes=300)
        mu = q / (np.sqrt(2) * tau)
        filt = sp["x_basis"] @ np.diag(np.exp(-(tau**2) * (sp["x_eigenvalues"] - mu) ** 2)) @ sp["x_basis"].conj().T
        v = filt @ _ground(N)
        v = v / np.linalg.norm(v)
        assert abs(abs(np.vdot(v, h["state"])) ** 2 - 1) < 1e-9
        assert h["success_density"] > 0


def test_heralded_qfi_and_dicke_preparation():
    q = tc_qfi(N, 6.0)
    assert abs(q["qfi_density"] - (N / 2 + 1)) < 1e-6 and q["saturation_density"] == N / 2 + 1
    assert abs(tc_qfi(N, 0.0)["qfi_density"] - 1.0) < 1e-9
    for tau in (0.3, 1.0, 3.0):
        assert abs(tc_qfi(N, tau)["qfi_density"] / tc_qfi(N, tau)["qfi_density_large_n"] - 1) < 5e-3
    pops = [tc_dicke_overlap(N, t) for t in (0.3, 1.0, 3.0)]
    assert all(b > a for a, b in zip(pops, pops[1:])) and pops[-1] > 0.999
    c = tc_heralded_coefficients(N, 1.0)
    assert abs(c["probabilities"].sum() - 1) < 1e-12 and c["c"].size == N + 1


def test_rates_and_scalings():
    t = [preparation_time(N, F_c=2e-6 * np.sqrt(nb))["time"] for nb in (1e4, 1e6, 1e8)]
    assert abs(t[0] / t[1] - 10) < 1e-6 and abs(t[1] / t[2] - 10) < 1e-6      # time ~ 1/sqrt(photon number)
    ps = [tc_success_probability(n, 3.0)["probability_density"] * np.sqrt(n) for n in (16, 64, 256)]
    assert max(ps) / min(ps) - 1 < 0.02
    sp = tc_success_probability(64, 3.0)
    assert abs(sp["probability_density"] / sp["large_tau_limit"] - 1) < 0.01
    assert abs(tc_weighted_qfi_scaling([16, 32, 64, 128, 256], tau=3.0)["exponent"] - 1.5) < 0.05
    assert abs(resolution_crossover_time(40.0) - 40.0 / (2 * np.sqrt(2))) < 1e-12


def test_counter_rotating_terms_make_a_cat():
    assert stroboscopic_cat_state(N, N**-0.5)["ghz_fidelity"] > 0.99
    assert stroboscopic_cat_state(N, 0.01)["ghz_fidelity"] < 0.5
    c = stroboscopic_cat_state(N, N**-0.5)
    assert c["z_extremal_weight"] > 0.99 and abs(np.sum(c["populations_z"]) - 1) < 1e-9


def test_quantum_fisher_information_helper():
    sp = collective_spin(N)
    pure = np.outer(_ground(N), _ground(N).conj())
    assert abs(quantum_fisher_information(pure, sp["Jy"]) - N) < 1e-9       # spin coherent state: QFI = N
    mixed = np.eye(N + 1) / (N + 1)
    assert quantum_fisher_information(mixed, sp["Jy"]) < 1e-9               # maximally mixed: no information


def test_generic_matter_states_refine_the_quadrature_until_it_has_converged():
    """The Gauss-Hermite sum over the Janszky Gaussian is doubled until two rules agree: at F_c t = 5 (N = 8), where
    96 nodes give a density matrix wrong by 0.08, the generic entry points reproduce the Tavis-Cummings closed forms,
    report their error estimate, and refuse a sum that cannot converge within the node budget."""
    import numpy as np
    import pytest
    from scipy.linalg import expm

    from ultrafastq.theory import bsv_matter as B
    N, tau = 8, 5.0
    sp = B.collective_spin(N)
    Jx = sp["Jx"]
    psi0 = np.zeros(N + 1, complex)
    psi0[-1] = 1.0

    def evolve(F):
        return expm(-2j * F * Jx)

    exact = B.tc_unconditional_density_matrix(N, tau)
    un = B.unconditional_matter_state(evolve, tau, psi0=psi0)
    assert np.abs(un["rho"] - exact).max() < 1e-10 and un["quadrature_error"] < 1e-8 and un["n_nodes"] > 96
    one_rule = B.unconditional_matter_state(evolve, tau, psi0=psi0, tol=None)
    assert one_rule["n_nodes"] == 96 and one_rule["quadrature_error"] is None
    assert np.abs(one_rule["rho"] - exact).max() > 1e-2                    # the single rule of 96 nodes is not enough
    lam, v = np.linalg.eigh(Jx)
    psi = v @ (np.exp(-tau**2 * lam**2) * (v.conj().T @ psi0))
    psi /= np.linalg.norm(psi)
    h = B.heralded_matter_state(evolve, tau, q_tilde=0.0, psi0=psi0)
    assert abs(abs(np.vdot(h["state"], psi)) ** 2 - 1) < 1e-10 and h["quadrature_error"] < 1e-8
    with pytest.raises(ValueError, match="has not converged"):
        B.unconditional_matter_state(evolve, 20.0, psi0=psi0, max_nodes=400)
