# SPDX-License-Identifier: MIT
"""The noise models of ``propagation.maxwell_bloch.simulate``. Without a field the per-emitter polarization variance
obeys dV/dtau = -Gamma_2 V + xi^2/N: the Hermitian multiplier (the default) keeps V = rho_uu (exact), the
phenomenological one gives V = e^{-G2 t} + G2 (e^{-Gu t} - e^{-G2 t}) / (G2 - Gu), (1 + G t) e^{-G t} for G2 = Gu, and
doubles the photons of one emitter."""
import inspect

import numpy as np

from ultrafastq.propagation import maxwell_bloch as MB


def _photons(r, ex, tau):
    n_ex = np.trapezoid(ex["flux"], tau)
    return np.trapezoid(r["flux"], tau) / n_ex, np.sqrt(np.trapezoid(np.asarray(r["flux_err"]) ** 2, tau)) / n_ex


def test_default_variant_is_exact_for_one_emitter():
    assert inspect.signature(MB.simulate).parameters["variant"].default == "hermitian"
    assert inspect.signature(MB.linear_closure).parameters["variant"].default == "hermitian"
    tau = np.linspace(0.0, 4.0, 41)
    ex = MB.cascaded_exact(1, 0.6, 1.0, tau)
    med = MB.MaxwellBlochMedium(atoms=1.0, gamma=0.6, gamma_u=1.0, n_slices=1)
    ph, se = _photons(MB.simulate(med, tau, 20000, seed=7), ex, tau)
    assert abs(ph - 1.0) < 3 * se + 2e-3                                 # 0.9915 +- 0.0051


def test_phenomenological_variant_doubles_one_emitter_as_its_closed_form():
    tau = np.linspace(0.0, 4.0, 41)
    ex = MB.cascaded_exact(1, 0.6, 1.0, tau)
    med = MB.MaxwellBlochMedium(atoms=1.0, gamma=0.6, gamma_u=1.0, n_slices=1)
    ph, se = _photons(MB.simulate(med, tau, 20000, variant="phenomenological", seed=7, substeps=4), ex, tau)
    closed = (2.0 - 6.0 * np.exp(-4.0)) / (1.0 - np.exp(-4.0))          # int_0^4 (1 + t) e^{-t} / int_0^4 e^{-t} = 1.925
    assert ph > 1.85 and abs(ph - closed) < 4 * se + 0.02               # 1.937 +- 0.008 at 4 steps per interval
    assert abs(ph - 1.0) > 50 * se


def test_closure_without_gain_is_the_docstring_variance_of_each_variant():
    """With no gain (gamma -> 0) the closure is gamma n V(tau): rho_uu for the Hermitian multiplier, the closed form above
    for the phenomenological one (Gamma_2 = 6, Gamma_u = 1: 6/5 rho_uu at late times)."""
    tau = np.linspace(0.0, 3.0, 7)
    med = MB.MaxwellBlochMedium(atoms=10.0, gamma=1e-9, gamma_u=1.0, gamma_l=5.0, n_slices=10)
    g2, gu, n = med.Gamma_2, 1.0, 100.0
    v_ph = np.exp(-g2 * tau) + g2 * (np.exp(-gu * tau) - np.exp(-g2 * tau)) / (g2 - gu)
    assert np.allclose(MB.linear_closure(med, tau), 1e-9 * n * np.exp(-tau), rtol=1e-6)
    assert np.allclose(MB.linear_closure(med, tau, variant="phenomenological"), 1e-9 * n * v_ph, rtol=1e-5)
