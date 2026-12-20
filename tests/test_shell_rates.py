"""Rates for any shell (CF limits) and the calibrated hydrogen rates (IC against the stored 3D curve)."""
import math

import numpy as np
import pytest

from ultrafastq.strong_field.ionization_rates import adk_rate, instantaneous_rate, p_state_static_rate, ppt_rate
from ultrafastq.strong_field.shells import (
    adk_coefficient,
    angular_factor,
    shell_adk_rate,
    shell_occupation,
    shell_ppt_rate,
    shell_static_rate,
)

F = np.linspace(0.04, 0.12, 9)


def test_angular_factor_and_hydrogenic_coefficient():
    assert [angular_factor(1, m) for m in (0, 1)] == [3.0, 3.0]
    assert [angular_factor(2, m) for m in (0, 1, 2)] == [5.0, 15.0, 15.0]
    for n, l in ((2, 1), (3, 2), (4, 1)):
        Z = float(n)                                             # I_p = Z^2 / 2n^2 makes n* = n
        assert adk_coefficient(Z**2 / (2 * n**2), Z, l, "hydrogenic") == pytest.approx(
            2 ** (2 * n) / (n * math.factorial(n + l) * math.factorial(n - l - 1)), rel=1e-12)


def test_s_and_p_limits():
    assert np.allclose(shell_static_rate(F, 0.5, 0, occupation={0: 1}), 4 / F * np.exp(-2 / (3 * F)), rtol=1e-13)
    assert np.allclose(shell_static_rate(F, 0.5, 0, occupation={0: 1}), instantaneous_rate(F, model="adk"), rtol=1e-13)
    # the closed p shell against the ADK formula written out with f(1, 0) = f(1, +-1) = 3
    ip = 0.5792
    k = math.sqrt(2 * ip)
    ns = 1 / k
    c2 = 2 ** (2 * ns) / (ns * math.gamma(2 * ns) * math.gamma(1.0))
    x = 2 * k**3 / F
    ref = 2 * c2 * 3 * ip * np.exp(-x / 3) * (x ** (2 * ns - 1) + 2 * x ** (2 * ns - 2))
    assert np.allclose(shell_static_rate(F, ip, 1), ref, rtol=1e-13)
    assert np.allclose(p_state_static_rate(F, ip), ref, rtol=1e-13)


def test_m_components_differ_only_by_the_field_factor():
    """For a p shell f(1, +-1) = f(1, 0), so w(m = 1)/w(m = 0) = F / (2 kappa^3)."""
    ip = 0.5792
    per = shell_static_rate(F, ip, 1, occupation={0: 1, 1: 1}, per_m=True)
    assert np.allclose(per[1] / per[0], F / (2 * (2 * ip) ** 1.5), rtol=1e-13)


@pytest.mark.parametrize("l,m", [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)])
def test_cycle_averaged_components_equal_adk_rate(l, m):
    assert np.allclose(shell_adk_rate(F, 0.5792, l, occupation={m: 1}), adk_rate(F, 0.5792, l=l, m=m), rtol=1e-13)


def test_cycle_average_of_the_static_rate_tends_to_the_adk_form():
    """CF (asymptotic): the average of w(F|cos phi|) over a cycle approaches sqrt(3F/pi kappa^3) w(F) as F -> 0."""
    ip, phi = 0.5, np.linspace(0, 2 * np.pi, 200001)
    errs = []
    for F0 in (0.02, 0.01, 0.005):
        num = np.trapezoid(shell_static_rate(F0 * np.abs(np.cos(phi)), ip, 0, occupation={0: 1}), phi) / (2 * np.pi)
        errs.append(abs(num / float(shell_adk_rate(F0, ip, 0, occupation={0: 1})) - 1))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.01


def test_ppt_per_m():
    assert np.allclose(shell_ppt_rate(F, 0.057, 0.5, 0, occupation={0: 1}), ppt_rate(F, 0.057, 0.5), rtol=1e-12)
    p = shell_ppt_rate(np.array([0.05]), 0.057, 0.5792, 1, occupation={0: 1, 1: 1}, per_m=True)
    a = shell_adk_rate(np.array([0.05]), 0.5792, 1, occupation={0: 1, 1: 1}, per_m=True)
    # the nonadiabatic factors of m = 1 and m = 0 differ by the power of 1 + gamma^2 alone (one channel sum for both)
    gam = 0.057 * np.sqrt(2 * 0.5792) / 0.05
    assert (p[1][0] / a[1][0]) / (p[0][0] / a[0][0]) == pytest.approx(np.sqrt(1 + gam**2), rel=1e-12)


def test_occupations():
    assert shell_occupation(1) == {0: 2, 1: 2, -1: 2}
    assert shell_occupation(1, 4) == {0: 2, 1: 1, -1: 1}
    assert sum(shell_occupation(2, 7).values()) == 7
    with pytest.raises(ValueError):
        shell_occupation(1, 7)


def test_calibrated_hydrogen_rates_against_3d():
    """IC (3D): the calibrated rate reproduces the stored 3D depletion curve within 5 % over 0.5-2 I_sat, also out of
    sample (two-fold cross-validation), and the 3D saturation intensity within 2 %, through the library's survival."""
    from ultrafastq.semiclassical.clamp_theory import saturation_intensity
    from ultrafastq.strong_field.calibration import hydrogen_3d_depletion_curve, load_rate_calibration
    cal = load_rate_calibration("hydrogen_800nm_8c_ppt_exact")
    m = cal.metrics
    assert m["max_rel_depletion_error_0p5_2_Isat"] < 0.05 and m["cv_max_rel_depletion_error_0p5_2_Isat"] < 0.05
    c = hydrogen_3d_depletion_curve()
    assert cal.provenance["sha256"] == c["sha256"]
    isat = saturation_intensity(0.5, 0.057, 8.0, "calibrated:hydrogen_800nm_8c_ppt_exact")
    assert abs(isat / c["I_sat"] - 1) < 0.02
    assert abs(saturation_intensity(0.5, 0.057, 8.0, "ppt_exact") / c["I_sat"] - 1) > 0.03        # what the map corrects
    lo, hi = cal.domain["F_env_au"]
    assert cal.K(lo / 10) == pytest.approx(cal.K(lo)) and cal.K(hi * 10) == pytest.approx(cal.K(hi))   # held outside
