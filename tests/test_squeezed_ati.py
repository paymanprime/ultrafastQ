"""Rivera-Dean, Stammer, Figueira de Morisson Faria & Lewenstein, Phys. Rev. A 112, 063101 (2025): ATI under squeezed light."""
import numpy as np

from ultrafastq.strong_field import (
    continuum_displacement,
    ionization_purity,
    ionization_purity_numerical,
    mean_field_displacement,
    squeezed_frame_coupling,
    strong_squeezing_vector_potential,
)

W = 0.057
T = 2 * np.pi / W


def test_coupling_and_limits():
    t = np.linspace(0, T, 1001)
    c = squeezed_frame_coupling(t, g=1.0, r=0.0)
    assert np.allclose(np.abs(c["f"]), 1.0) and np.allclose(np.abs(c["F"]), 1.0 / W)
    f = np.abs(squeezed_frame_coupling(t, g=1.0, r=2.0)["f"])
    assert abs(f.max() - np.exp(2.0)) < 1e-9 and abs(f.min() - np.exp(-2.0)) < 1e-9
    for sq, th in (("phase", 0.0), ("amplitude", np.pi)):
        ex = squeezed_frame_coupling(t, g=1e-8, r=10.0, theta=th)["F"]
        lim = strong_squeezing_vector_potential(t, np.exp(10.0) * 1e-8, squeezing=sq)
        assert np.max(np.abs(ex - lim)) < 1e-7 * np.max(np.abs(lim))


def test_ionization_purity():
    assert abs(float(ionization_purity(3.0, 0.0)) - 1) < 1e-15
    for eps in (1e-3, 0.05):
        for t1 in (0.0, 7.0, 20.0):
            assert abs(float(ionization_purity(t1, eps)) - ionization_purity_numerical(t1, eps)) < 1e-9
    tt = np.linspace(0, T, 200, endpoint=False)
    p = ionization_purity(tt, 0.01)
    assert np.allclose(p[:100], p[100:], atol=1e-14) and np.all(p <= 1 + 1e-15)
    pa = ionization_purity(tt, 0.01, squeezing="amplitude")
    assert np.allclose(np.roll(p, 50), pa, atol=1e-12)          # a quarter cycle apart


def test_continuum_displacements():
    t2 = 5 * np.pi / W
    d = continuum_displacement(0.2, t2, -3.0, 0.01)
    assert abs(continuum_displacement(0.2, t2, -3.0, 0.02) - 2 * d) < 1e-12 * abs(d)     # linear in epsilon
    a0 = abs(continuum_displacement(0.0, t2, 0.0, 1.0, squeezing="amplitude"))
    assert a0 < 1e-9
    assert abs(mean_field_displacement(0.0, t2, -5.0)) > 0
