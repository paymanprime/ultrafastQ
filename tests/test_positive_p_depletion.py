"""The cycle-averaged ADK rate in the envelope intensity, its
continuation to complex (positive-P) fields, and where the positive-P average with it does not exist."""
import numpy as np

from ultrafastq.semiclassical.sfa import (
    adk_rate_absolute,
    adk_rate_cycle_averaged_continued,
    envelope_intensity,
    ground_state_survival,
)
from ultrafastq.semiclassical.sfa_complex import continued_survival

W0, IP = 0.057, 0.5


def _pulse(F0=0.08, n_cycles=4.0, n=4801):
    T = n_cycles * 2 * np.pi / W0
    t = np.linspace(0.0, T, n)
    env = np.sin(np.pi * t / T) ** 2
    return t, env, F0 * env * np.cos(W0 * t)


def test_envelope_intensity_is_the_square_of_the_envelope():
    t, env, E = _pulse()
    F2 = envelope_intensity(E)
    inner = slice(400, -400)
    assert np.abs(F2[inner] - (0.08 * env[inner]) ** 2).max() < 2e-4 * 0.08 ** 2
    assert F2.min() >= -1e-15 and np.isrealobj(F2)


def test_the_continued_rate_is_the_cycle_average_on_the_real_axis():
    F = np.array([0.04, 0.06, 0.1])
    w = adk_rate_cycle_averaged_continued(F ** 2, IP)
    # the linearly polarized cycle average of the instantaneous rate, by quadrature
    ph = np.linspace(0.0, 2 * np.pi, 20001)
    avg = np.array([np.trapezoid(adk_rate_absolute(f * np.cos(ph), IP), ph) / (2 * np.pi) for f in F])
    assert np.abs(w / avg - 1).max() < 0.03          # the ADK cycle-average formula's own accuracy (2 kappa^3 / 3F >> 1)
    assert adk_rate_cycle_averaged_continued(np.array([0.0]), IP)[0] == 0.0


def test_cycle_averaged_depletion_ionizes_like_the_instantaneous_rate():
    for F0 in (0.05, 0.08, 0.12):
        t, _, E = _pulse(F0)
        a = ground_state_survival(t, E, IP, "adk", W0)["ionization_fraction"]
        b = ground_state_survival(t, E, IP, "adk_cycle", W0)["ionization_fraction"]
        assert abs(b / a - 1) < 0.02


def test_the_continued_survival_equals_the_real_one_on_the_real_section():
    t, _, E = _pulse(0.08, n=960)
    real = ground_state_survival(t, E, IP, "adk_cycle", W0)["amplitude"]
    cont = continued_survival(t, E.astype(complex), IP)
    assert np.abs(cont - real).max() < 1e-12


def test_a_negative_envelope_intensity_meets_the_singularity():
    """alpha beta on the negative real axis: F is imaginary, exp(-2 kappa^3 / 3F) has modulus one, and the continued rate
    is large and complex instead of exponentially small (the reason the positive-P average with depletion does not
    exist for squeezed vacuum)."""
    w_pos = adk_rate_cycle_averaged_continued(np.array([1e-4 + 0j]), IP)
    w_neg = adk_rate_cycle_averaged_continued(np.array([-1e-4 + 0j]), IP)
    assert abs(w_pos[0]) < 1e-20 and abs(w_neg[0]) > 1.0
