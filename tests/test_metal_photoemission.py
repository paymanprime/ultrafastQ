"""Photoemission from a metal surface (Yalunin, Gulde & Ropers, PRB 84, 195426 (2011))."""
import math

import pytest

from ultrafastq.strong_field.metal_emission import (
    channel_probabilities,
    emission_current,
    keldysh_gamma,
    static_wkb_probability,
    transmission_probability,
    tunneling_limit_probability,
)

EV, VNM = 1 / 27.211386, 1 / 514.22067
W, EF, OM = 5.5 * EV, 4.5 * EV, 0.057
KF = math.sqrt(2 * EF)


def test_crossover_and_the_multiphoton_limit():
    assert abs(OM * math.sqrt(2 * W) / VNM - 18.6) < 0.2                          # gamma = 1 near 18 V/nm (YGR Sec. VII)
    assert channel_probabilities(KF, 1.0 * VNM, OM, W, EF)["N"] == 4
    for F1 in (0.5, 1.0, 2.0):
        a = transmission_probability(KF, F1 * VNM, OM, W, EF, reflection=False)
        b = transmission_probability(KF, 1.2 * F1 * VNM, OM, W, EF, reflection=False)
        assert abs(math.log(b / a) / math.log(1.2) / 2 - 4) < 0.02               # w ~ I^N
    s = []
    for F1 in (0.5, 4.0):                                                       # reflection raises the nonlinearity (YGR Fig. 9d)
        a = transmission_probability(KF, F1 * VNM, OM, W, EF)
        b = transmission_probability(KF, 1.2 * F1 * VNM, OM, W, EF)
        s.append(math.log(b / a) / math.log(1.2) / 2)
    assert 4.0 < s[0] < 4.1 and s[1] > 4.3


def test_strong_field_limit():
    for Fv in (40.0, 60.0, 90.0):
        F = Fv * VNM
        assert keldysh_gamma(F, OM, W) < 0.5
        w = transmission_probability(KF, F, OM, W, EF, reflection=False, n_extra=200)
        w42 = tunneling_limit_probability(KF, F, W, EF)
        assert 0.95 < w / w42 < 1.3                                              # Eq. 42 (saddle point and Eq. 40's Im S)
        assert abs(w / w42 - 1) < abs(w / (2 * w42) - 1)                          # not the cycle average of Eq. 43 (twice Eq. 42)
    assert static_wkb_probability(KF, 40 * VNM, W, EF) > tunneling_limit_probability(KF, 40 * VNM, W, EF)


def test_current_and_refusals():
    j1, j2 = emission_current(1.0 * VNM, OM, W, EF, n_k=24), emission_current(1.2 * VNM, OM, W, EF, n_k=24)
    assert j2 > j1 > 0 and 3.9 < math.log(j2 / j1) / math.log(1.2) / 2 < 4.3      # the Fermi-sea current follows the channel law
    with pytest.raises(ValueError):
        channel_probabilities(math.sqrt(2 * (EF + W)) * 1.01, 1.0 * VNM, OM, W, EF)   # an unbound initial state
