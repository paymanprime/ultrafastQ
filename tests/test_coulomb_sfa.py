# SPDX-License-Identifier: MIT
"""The Coulomb-corrected SFA of hydrogen-like 1s states."""
import mpmath as mp
import numpy as np
import pytest

from ultrafastq.semiclassical.coulomb_sfa import (
    FINE_STRUCTURE,
    coulomb_corrected_response,
    coulomb_ionization_factor,
    peak_height_rms,
    photoionization_cross_sections,
    recombination_correction,
)
from ultrafastq.semiclassical.sfa import sfa_dipole_response


@pytest.mark.parametrize("Z,k", [(1.0, 0.5), (2.0, 1.2)])
def test_stobbe_cross_section_is_the_coulomb_wave_dipole(Z, k):
    def f(r):
        return mp.sqrt(2 / (mp.pi * k)) * mp.coulombf(1, -Z / k, k * r) * r * (2 * Z**1.5 * r * mp.e ** (-Z * r))
    integral = float(mp.quad(f, [0, 5 / Z, 20 / Z, 60 / Z, mp.inf]))
    sig = 4 * np.pi**2 * FINE_STRUCTURE * 0.5 * (Z**2 + k**2) / 3 * integral**2
    assert abs(sig / float(photoionization_cross_sections(k, Z)["exact"]) - 1) < 1e-10


def test_limits_and_scaling():
    c = photoionization_cross_sections(np.array([1e-5, 0.7, 3000.0]))
    assert abs(c["exact"][0] - 2**9 * np.pi**2 * FINE_STRUCTURE / 3 * np.exp(-4)) < 1e-9          # 6.3 Mb at threshold
    assert abs(c["ratio"][2] - 0.25) < 1e-3                                                        # the length form's factor 4
    assert np.allclose(c["plane_wave_length"], 4 * c["plane_wave_velocity"])
    # the ratio depends on k / Z alone; the cross-sections scale as 1 / Z^2
    a, b = photoionization_cross_sections(0.6, 1.0), photoionization_cross_sections(1.8, 3.0)
    assert np.isclose(a["ratio"], b["ratio"]) and np.isclose(a["exact"], 9 * b["exact"])


def test_recombination_correction_threshold_and_hydrogenic_guard():
    R = recombination_correction([5, 7, 9, 11, 25], 0.057, 0.5)
    assert np.all(np.isnan(R[:2])) and np.all(np.isfinite(R[2:])) and R[2] > R[3] > R[4]
    with pytest.raises(ValueError):
        recombination_correction([11], 0.057, 0.5792)                  # argon is not hydrogen-like
    assert np.isnan(recombination_correction([31], 0.057, 2.0, Z=2.0)[0]) and np.isfinite(recombination_correction([41], 0.057, 2.0, Z=2.0)[0])


def test_ionization_factor_is_finite_and_hydrogenic():
    t = np.linspace(0, 8 * 2 * np.pi / 0.057, 4001)
    E = 0.05 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(0.057 * t)
    C = coulomb_ionization_factor(t, E)
    mid = slice(1500, 2500)
    env = np.abs(0.05 * np.sin(np.pi * t[mid] / t[-1]) ** 2)
    assert np.all(np.isfinite(C)) and np.allclose(C[mid], 2.0 / env, rtol=0.02)     # (2 kappa^3 / F)^(Z/kappa) = 2/F for H


def test_corrected_response_reduces_to_the_sfa_and_applies_r():
    kw = dict(n_cycles=4, pts_per_cycle=200, depletion=True, rate_model="ppt_exact")
    base = sfa_dipole_response(0.06, 0.057, 0.5, **kw)
    off = coulomb_corrected_response(0.06, 0.057, 0.5, ionization=False, recombination=False, **kw)
    assert np.array_equal(base["spectrum"], off["spectrum"])
    rec = coulomb_corrected_response(0.06, 0.057, 0.5, ionization=False, **kw)
    R = recombination_correction(rec["harmonics"], 0.057, 0.5)
    above = np.isfinite(R)
    assert np.allclose(rec["spectrum"][above], base["spectrum"][above] * R[above], rtol=1e-12)
    assert np.array_equal(rec["spectrum"][~above], base["spectrum"][~above])
    full = coulomb_corrected_response(0.06, 0.057, 0.5, **kw)
    assert np.array_equal(full["spectrum_plane_wave"] * full["recombination_factor"], full["spectrum"]) or \
        np.allclose(full["spectrum_plane_wave"] * full["recombination_factor"], full["spectrum"], rtol=1e-12)


def test_peak_height_rms_measure():
    q = np.linspace(0, 30, 3001)
    S = sum(np.exp(-((q - h) / 0.1) ** 2) * 10 ** (-h / 20) for h in range(1, 30, 2)) + 1e-12
    orders = np.arange(9, 26, 2)
    assert peak_height_rms(q, S, q, S, orders)["rms_db"] < 1e-12
    assert peak_height_rms(q, 7.3 * S, q, S, orders)["rms_db"] < 1e-12            # the absolute level is removed
    S2 = S * np.where(np.abs(q - 15) < 0.5, 10 ** 0.6, 1.0)                        # one peak raised by 6 dB
    m = peak_height_rms(q, S2, q, S, orders)
    n = len(orders)
    expect = np.sqrt(((6 - 6 / n) ** 2 + (n - 1) * (6 / n) ** 2) / n)
    assert abs(m["rms_db"] - expect) < 1e-9
