# SPDX-License-Identifier: MIT
"""The XUV index of the Henke tables and the capillary modes of the UPPE."""
import numpy as np
import pytest
from scipy.special import j0

from ultrafastq.propagation import phasematching as pm
from ultrafastq.propagation import uppe
from ultrafastq.propagation import xuv_optics as xo
from ultrafastq.propagation.driver_rzt import Gas
from ultrafastq.propagation.hankel import QDHT

C = 2.99792458e8
EV = 1.0 / 6.582119569e-16          # rad/s per eV


@pytest.mark.parametrize("element", ["He", "N", "Ne", "Ar"])
def test_henke_f1_from_f2_by_kramers_kronig(element):
    energies = [60.0, 100.0, 200.0, 500.0, 1000.0]
    f1_kk = xo.kramers_kronig_f1(element, energies)
    f1, _ = xo.scattering_factors(element, energies)
    assert np.max(np.abs(f1_kk - f1)) < 0.02


def test_henke_index_definitions():
    w = np.array([40.0, 60.0, 100.0]) * EV
    rho = 1e24
    k = xo.xuv_wavenumber(w, "Ar", rho)
    sigma = xo.henke_cross_section("Ar", w / EV)
    assert np.allclose(2 * np.imag(k), rho * sigma, rtol=1e-8)        # Im k > 0 absorbs, as N sigma / 2
    assert np.all(np.real(xo.xuv_index(w, "Ar", rho)) < 1.0)            # f1 > 0: the XUV phase velocity exceeds c
    assert np.allclose(xo.xuv_index(w, "N2", rho) - 1, 2 * (xo.xuv_index(w, "N", rho) - 1), rtol=1e-12)
    assert xo.composition("CO2") == {"C": 1.0, "O": 2.0}
    f1, _ = xo.scattering_factors("He", 30000.0)
    assert abs(f1 - (2 - (2 / 82.5) ** 2.37)) < 1e-3                     # f1 -> Z* far above the edges
    with pytest.raises(ValueError):
        xo.xuv_index(20.0 * EV, "Ar", rho)                                 # f1 is tabulated from 29.3 eV
    n_al = xo.number_density(*xo.FILTER_DENSITIES["Al"])
    assert abs(n_al / 6.02e28 - 1) < 0.01


def test_phase_matching_with_the_xuv_index():
    q = 21
    base = pm.delta_k_budget(q, "Ar", pressure_bar=0.05)
    hen = pm.delta_k_budget(q, "Ar", pressure_bar=0.05, xuv_index="henke")
    assert base["xuv"] == 0.0 and hen["xuv"] > 0.0
    assert np.isclose(hen["neutral"] - base["neutral"], hen["xuv"], rtol=1e-12)
    d = xo.neutral_index_difference(q, "Ar", uppe.BORZSONYI_DENSITY, 800e-9)
    assert 0.55 < d["xuv"] / d["infrared"] < 0.7
    assert pm.critical_ionization("Ar", q=q, xuv_index="henke") > pm.critical_ionization("Ar")


def test_xuv_pulse_through_argon_in_the_uppe():
    w0 = 60 * EV
    dt, N = 4e-18, 4096
    t = (np.arange(N) - N // 2) * dt
    tau = 1e-15 / (2 * np.sqrt(np.log(2)))
    E0 = 1e8 * np.exp(-t**2 / (2 * tau**2)) * np.cos(w0 * t)
    rho, L = 2.5e24, 5e-3
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], Gas(n2=0.0, rho_nt=rho, plasma=False, losses=False),
                            wavelength=2 * np.pi * C / w0, species=None,
                            dispersion=lambda w: xo.xuv_wavenumber(w, "Ar", rho), kerr=False, ionization=False,
                            omega_window=(40 * EV, 90 * EV))
    S0, S1 = r["spectrum"]
    sel = S0 > 1e-6 * S0.max()
    T = S1[sel] / S0[sel]
    assert np.max(np.abs(T / xo.henke_transmission("Ar", rho, L, r["omega"][sel] / EV) - 1)) < 1e-8
    assert abs(r["energy"][0] - r["energy"][1] - r["linear_loss"][1]) < 1e-12 * r["energy"][0]


def _eh11_pulse(a, n_points=48, N=1024, dt=0.25e-15, amplitude=1e9):
    q = QDHT(n_points, a)
    w0 = 2 * np.pi * C / 800e-9
    t = (np.arange(N) - N // 2) * dt
    tau = 30e-15 / (2 * np.sqrt(np.log(2)))
    u1 = xo.capillary_zeros(1)[0]
    E0 = amplitude * j0(u1 * q.r / a)[:, None] * (np.exp(-t**2 / (2 * tau**2)) * np.cos(w0 * t))[None, :]
    return q, t, E0, w0, u1


def test_eh11_losses_and_group_delay_in_an_empty_capillary():
    a = 50e-6
    q, t, E0, w0, u1 = _eh11_pulse(a)
    zs = [0.0, 0.25, 0.5]
    r = uppe.propagate_uppe(E0, t, q, zs, Gas(n2=0.0, rho_nt=0.0, plasma=False, losses=False), species=None,
                            kerr=False, ionization=False, waveguide=xo.Capillary(a))
    om = r["omega"]
    nu = xo.fused_silica_index(om)
    lam = 2 * np.pi * C / om
    alpha = (u1 / (2 * np.pi)) ** 2 * lam**2 * (nu**2 + 1) / (2 * a**3 * np.sqrt(nu**2 - 1))   # Marcatili-Schmeltzer
    S0 = r["spectrum"][0]
    for i, z in enumerate(zs):
        assert abs(r["energy"][i] / r["energy"][0] - np.sum(S0 * np.exp(-2 * alpha * z)) / np.sum(S0)) < 1e-10
        assert abs(r["energy"][0] - r["energy"][i] - r["linear_loss"][i]) < 1e-12 * r["energy"][0]
    ph = np.unwrap(np.angle(r["axis_amplitude"][2] / r["axis_amplitude"][0]))
    i0 = int(np.argmin(np.abs(om - w0)))
    gd = (ph[i0 + 1] - ph[i0 - 1]) / (om[i0 + 1] - om[i0 - 1])
    wi = om[i0]
    closed = ((wi / C**2) / np.sqrt(wi**2 / C**2 - (u1 / a) ** 2) - 1 / C) * zs[-1]
    assert abs(gd / closed - 1) < 1e-3
    assert abs(xo.Capillary(125e-6).attenuation(w0) - 0.0708) < 5e-4


def test_gaussian_coupling_into_eh11():
    a = 50e-6
    cap = xo.Capillary(a)
    assert abs(cap.coupling(0.6435 * a) - 0.981) < 1e-3                  # Abrams (1972): 98 % at w0 = 0.64 a
    q = QDHT(48, a)
    w0 = 0.6435 * a
    F = q.forward(np.exp(-q.r**2 / w0**2))
    W = 4 * np.pi * q.V**2 / (q.S**2 * q._J1**2)
    assert abs(np.abs(F[0]) ** 2 * W[0] / (np.pi * w0**2 / 2) - cap.coupling(w0)) < 2e-4


def test_kerr_in_a_capillary_keeps_the_energy_theorem():
    a = 50e-6
    q, t, E0, w0, u1 = _eh11_pulse(a, n_points=32, amplitude=6e9)
    r = uppe.propagate_uppe(E0, t, q, [0.0, 0.05, 0.1], Gas(n2=1e-23, rho_nt=0.0, plasma=False, losses=False),
                            species=None, ionization=False, waveguide=xo.Capillary(a), rtol=1e-9)
    U = r["energy"]
    books = r["kerr_work"] + r["linear_loss"]
    assert np.max(np.abs(U[0] - U - books)) < 1e-7 * U[0]
    assert r["linear_loss"][-1] > 0.0
    with pytest.raises(ValueError):
        uppe.propagate_uppe(E0, t, QDHT(32, 2 * a), [0.0, 0.1], Gas(n2=0.0, rho_nt=0.0, plasma=False, losses=False),
                            species=None, kerr=False, ionization=False, waveguide=xo.Capillary(a))
