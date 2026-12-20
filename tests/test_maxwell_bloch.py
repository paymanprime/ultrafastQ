# SPDX-License-Identifier: MIT
"""Stochastic Maxwell-Bloch: one emitter against the exact cascaded master equation, the linear regime against the
two-point closure with g2 = 2, a few emitters against the exact cascade, the field object of the output."""
import numpy as np
import pytest

from ultrafastq.propagation import maxwell_bloch as MB


def test_one_emitter_hermitian_variant_is_exact_and_the_phenomenological_overshoots():
    tau = np.linspace(0.0, 2.0, 21)
    ex = MB.cascaded_exact(1, 0.3, 1.0, tau)
    assert np.allclose(ex["flux"], 0.3 * np.exp(-tau), rtol=1e-8)
    med = MB.MaxwellBlochMedium(atoms=1.0, gamma=0.3, gamma_u=1.0, n_slices=1)
    h = MB.simulate(med, tau, 20000, variant="hermitian", seed=1, substeps=4)
    assert np.all(np.abs(h["flux"] - ex["flux"]) < 4 * h["flux_err"] + 1e-3 * ex["flux"])
    p = MB.simulate(med, tau, 4000, variant="phenomenological", seed=1, substeps=4)
    assert p["flux"][10] > 1.5 * ex["flux"][10]                  # (1 + Gamma tau) e^{-Gamma tau} against e^{-Gamma tau}


@pytest.mark.parametrize("variant", MB.VARIANTS)
def test_linear_regime_against_the_two_point_closure(variant):
    tau = np.linspace(0.0, 2.0, 11)
    med = MB.MaxwellBlochMedium(atoms=200.0, gamma=8.0 / 8000.0, gamma_u=1.0, gamma_l=5.0, n_slices=40)
    r = MB.simulate(med, tau, 4000, variant=variant, seed=13, substeps=8)
    cl = MB.linear_closure(med, tau, variant=variant)
    z = (r["flux"] - cl) / r["flux_err"]
    assert np.max(np.abs(z)) < 3.5 and abs(np.mean(r["flux"][1:] / cl[1:] - 1)) < 0.03
    assert np.max(np.abs(r["pop_u"][:, -1] / np.exp(-tau) - 1)) < 0.01           # the linear regime: no depletion
    g2_err = 2 * r["flux2_err"] / r["flux"] ** 2 + 4 * r["flux_err"] / r["flux"]
    assert np.all(np.abs(r["g2"] - 2.0) < 3 * g2_err + 0.02)


def test_closure_reduces_to_spontaneous_emission_without_gain():
    tau = np.linspace(0.0, 2.0, 5)
    med = MB.MaxwellBlochMedium(atoms=10.0, gamma=1e-9, gamma_u=1.0, gamma_l=0.0, n_slices=10)
    cl = MB.linear_closure(med, tau, variant="hermitian")
    assert np.allclose(cl, 1e-9 * 100.0 * np.exp(-tau), rtol=1e-6)


@pytest.mark.parametrize("variant", MB.VARIANTS)
def test_strong_coupling_takes_the_substeps_of_the_stability_bound(variant):
    # 64 times the coupling of cell maxwell-bloch-linear-closure (gamma n = 512): with the 8 substeps asked for (gamma
    # n h = 6.4) the explicit Heun step diverges in the burst, so the integrator takes ceil(0.1 rate / 2) = 29
    tau = np.linspace(0.0, 2.0, 21)
    med = MB.MaxwellBlochMedium(atoms=200.0, gamma=64 * 8.0 / 8000.0, gamma_u=1.0, gamma_l=5.0, n_slices=40)
    r = MB.simulate(med, tau, 200, variant=variant, seed=84, substeps=8)
    assert all(np.all(np.isfinite(r[k])) for k in ("flux", "flux2", "g2", "pop_u", "photons"))
    assert np.all((r["pop_u"] >= 0.0) & (r["pop_u"] <= 1.0))
    depletion = 1.0 - np.mean(r["pop_u"][-1]) / np.exp(-tau[-1])
    assert 0.8 < depletion < 1.0
    assert r["diagnostics"]["substeps"] == 29
    weak = MB.MaxwellBlochMedium(atoms=200.0, gamma=16 * 8.0 / 8000.0, gamma_u=1.0, gamma_l=5.0, n_slices=40)
    r = MB.simulate(weak, tau, 20, variant=variant, seed=84, substeps=8)
    assert r["diagnostics"]["substeps"] == 8                         # the bound met: the steps asked for


def test_few_emitters_against_the_exact_cascade_and_field_object():
    tau = np.linspace(0.0, 4.0, 41)
    ex = MB.cascaded_exact(3, 0.6, 1.0, tau)
    med = MB.MaxwellBlochMedium(atoms=1.0, gamma=0.6, gamma_u=1.0, n_slices=3)
    r = MB.simulate(med, tau, 8000, variant="hermitian", seed=3, substeps=4, keep_fields=True)
    n_ex, n_sim = np.trapezoid(ex["flux"], tau), np.trapezoid(r["flux"], tau)
    assert abs(n_sim / n_ex - 1) < 0.08
    fo = MB.to_field_object(r)
    assert fo.n_modes == tau.size and fo.nongaussian.representation == "P"
    m = fo.nongaussian.moments()
    assert np.allclose(np.diag(m["N"]).real + np.abs(m["mu"]) ** 2, r["flux"], rtol=1e-10)
