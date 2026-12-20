# SPDX-License-Identifier: MIT
"""``propagation.thin_slab_propagator`` is a trapezoid sum over the slabs (second order), checked against the closed
form ``constant_yield`` and a fine-grid reference; a rectangle sum, which gives every slab the full weight dz, puts
|E(z)|^2 ((k + 1)/k)^2 - 1 high at z = k dz on any grid (+21 % at z = 10 dz)."""
import numpy as np

from ultrafastq.propagation import constant_yield, thin_slab_propagator


def _run(z, L_coh, L_abs):
    dk = 0.0 if np.isinf(L_coh) else np.pi / L_coh
    kap = None if np.isinf(L_abs) else (lambda zz: np.full_like(zz, 1.0 / L_abs))
    return thin_slab_propagator(z, lambda zz: np.ones_like(zz), lambda zz: np.full_like(zz, dk), kap)


def test_entrance_error_is_gone_on_any_grid():
    for n in (101, 1001, 10001):
        z = np.linspace(0.0, 1e-3, n)
        out = _run(z, np.inf, np.inf)                          # lossless, phase-matched: |E(z)|^2 = z^2
        assert out["field_at_z"][0] == 0.0
        assert np.isclose(abs(out["field_at_z"][10]) ** 2, z[10] ** 2, rtol=1e-12)     # was 1.21 z^2
        assert np.isclose(out["intensity"], z[-1] ** 2, rtol=1e-12)
        absorbing = _run(z, 5e-4, 2e-4)
        e10 = abs(absorbing["field_at_z"][10]) ** 2 / constant_yield(z[10], 2e-4, 5e-4) - 1
        assert abs(e10) < 1e-3


def test_second_order_against_the_closed_form_and_a_fine_grid():
    L_coh, L_abs, L = 1.0e-3, 0.4e-3, 3.0e-3
    exact = constant_yield(L, L_abs, L_coh)
    err = [abs(_run(np.linspace(0.0, L, n), L_coh, L_abs)["intensity"] / exact - 1) for n in (301, 601, 1201)]
    assert err[0] < 2e-4 and 3.5 < err[0] / err[1] < 4.5 and 3.5 < err[1] / err[2] < 4.5   # 1.4e-4, 3.5e-5, 8.7e-6
    fine = _run(np.linspace(0.0, L, 30001), L_coh, L_abs)["field_at_z"]
    coarse = _run(np.linspace(0.0, L, 301), L_coh, L_abs)["field_at_z"]
    assert np.max(np.abs(coarse - fine[::100])) < 1e-4 * np.max(np.abs(fine))


def test_thick_absorber_recurrence_is_the_same_trapezoid():
    z = np.linspace(0.0, 2e-3, 2001)
    args = (lambda zz: np.ones_like(zz), lambda zz: np.full_like(zz, np.pi / 5e-4), lambda zz: np.full_like(zz, 5e6))
    out = thin_slab_propagator(z, *args)                       # kappa L / 2 = 5000: the recurrence branch
    for k in (5, 700, 2000):
        assert np.isclose(thin_slab_propagator(z[: k + 1], *args)["field"], out["field_at_z"][k], rtol=1e-10)
    kappa = 5e6                                                # the saturated level 1/(dk^2 + kappa^2/4) of the closed form
    assert np.isclose(abs(out["field"]) ** 2, constant_yield(z[-1], 1 / kappa, 5e-4), rtol=1e-3)
