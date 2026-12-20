"""The reference static-field rates of hydrogen are the widths of its 1s Stark resonance, and the rate models
interpolate the rounded table of their source.

The reference of this test is a complex-scaling computation in parabolic coordinates that uses no library code. For
H = p^2/2 - 1/r + F z and psi = f(xi) g(eta), xi = r + z, eta = r - z, m = 0,

    -(xi f')' - (E/2) xi f + (F/4) xi^2 f = beta_1 f,     -(eta g')' - (E/2) eta g - (F/4) eta^2 g = beta_2 g,

with beta_1 + beta_2 = 1. Each equation is rotated, x -> x exp(i theta), and expanded in the orthogonal Laguerre
functions exp(-x/2) L_n(x); the resonance E = E_R - i Gamma/2 is the root of beta_1(E) + beta_2(E) = 1 (secant
iteration, the separation constants continued from 1/2). The width does not depend on the rotation angle."""
import numpy as np
import pytest
from scipy.linalg import eigvals
from scipy.special import eval_laguerre, roots_laguerre

from ultrafastq.benchmarks.external import HYDROGEN_STATIC_RATES, compare_static_rates
from ultrafastq.strong_field.ionization_rates import (
    HYDROGEN_EXACT_STATIC_RATES,
    hydrogen_static_correction,
    instantaneous_rate,
)


def _matrices(n):
    """int x f'g', int x f g and int x^2 f g for f_n = exp(-x/2) L_n(x) (Gauss-Laguerre quadrature, exact here)."""
    x, w = roots_laguerre(n + 8)
    L = eval_laguerre(np.arange(n)[:, None], x[None, :])
    dL = np.zeros_like(L)
    dL[1:] = -np.cumsum(L[:-1], axis=0)                          # L_n' = -(L_0 + ... + L_{n-1})
    df = dL - 0.5 * L
    return (df * w * x) @ df.T, (L * w * x) @ L.T, (L * w * x**2) @ L.T


def _stark_resonance(F, theta, n=90, start=None, guess=(0.5, 0.5)):
    K, M1, M2 = _matrices(n)
    g = list(guess)

    def defect(E):
        for i, sign in enumerate((+1.0, -1.0)):
            A = K - 0.5 * E * np.exp(2j * theta) * M1 + sign * 0.25 * F * np.exp(3j * theta) * M2
            ev = eigvals(A * np.exp(-1j * theta))
            g[i] = ev[np.argmin(np.abs(ev - g[i]))]
        return g[0] + g[1] - 1.0
    e0 = complex(-0.5 - 2.25 * F**2) if start is None else complex(start)
    e1 = e0 + (1e-4 - 1e-4j)
    f0, f1 = defect(e0), defect(e1)
    for _ in range(40):
        e0, f0, e1 = e1, f1, e1 - f1 * (e1 - e0) / (f1 - f0)
        f1 = defect(e1)
        if abs(e1 - e0) < 1e-14:
            break
    return e1, tuple(g)


def _width(F, theta):
    """Gamma = -2 Im E of the 1s resonance; beyond F = 0.1 the root is continued in the field."""
    E, g = None, (0.5, 0.5)
    for f in ([F] if F <= 0.1 else list(np.arange(0.1, F - 1e-9, 0.08)) + [F]):
        E, g = _stark_resonance(float(f), theta, start=E, guess=g)
    return -2.0 * E.imag, E.real


@pytest.mark.parametrize("F", sorted(HYDROGEN_STATIC_RATES))
def test_the_tabulated_rates_are_the_complex_scaling_widths(F):
    """Each reference rate of the benchmark layer equals the width of the Stark resonance within the rounding of its
    five digits, at two rotation angles."""
    angles = (0.3, 0.4) if F <= 0.1 else (0.5, 0.65)
    widths = [_width(F, th)[0] for th in angles]
    assert abs(widths[0] / widths[1] - 1) < 1e-6, widths
    assert abs(HYDROGEN_STATIC_RATES[F] / widths[0] - 1) < 5e-5, (F, widths[0])


def test_the_resonance_energy_has_the_quadratic_stark_shift():
    """In a weak field the real part of the resonance is -1/2 - (9/4) F^2 - (3555/64) F^4 - (2512779/512) F^6, the
    perturbation series of the Stark effect of the ground state."""
    F = 0.02
    series = -0.5 - 2.25 * F**2 - 3555.0 / 64.0 * F**4 - 2512779.0 / 512.0 * F**6
    assert abs(_width(F, 0.3)[1] - series) < 1e-7


def test_the_rate_models_interpolate_the_rounded_table_of_their_source():
    """The table of the rate models holds the source's rounded widths, within 0.7 % of the five-digit widths that the
    benchmark layer compares with; the correction returns it at its fields, and ``exact_static`` is ADK times it."""
    assert HYDROGEN_EXACT_STATIC_RATES == {0.04: 3.92e-6, 0.06: 5.1508e-4, 0.08: 4.5397e-3, 0.10: 1.45e-2, 0.50: 5.60e-1}
    assert sorted(HYDROGEN_STATIC_RATES) == sorted(HYDROGEN_EXACT_STATIC_RATES)
    offsets = {F: HYDROGEN_EXACT_STATIC_RATES[F] / HYDROGEN_STATIC_RATES[F] - 1 for F in HYDROGEN_STATIC_RATES}
    assert max(abs(x) for x in offsets.values()) < 7.1e-3
    assert abs(offsets[0.04] - 7.0e-3) < 1e-4 and abs(offsets[0.10] + 2.6e-3) < 1e-4 and abs(offsets[0.50] - 9e-4) < 1e-4
    rows = {r["field"]: r for r in compare_static_rates()["rows"]}
    assert rows[0.04]["exact"] == HYDROGEN_STATIC_RATES[0.04]
    for F, rate in HYDROGEN_EXACT_STATIC_RATES.items():
        adk = 4.0 / F * np.exp(-2.0 / (3.0 * F))
        assert abs(float(hydrogen_static_correction(F)) * adk / rate - 1) < 1e-12
        assert abs(float(instantaneous_rate(np.array([F]), ionization_potential=0.5, model="exact_static")[0]) / rate - 1) < 1e-12
