# SPDX-License-Identifier: MIT
"""The SFA streaking spectrogram streaks the momentum with the sign of the linear model, and its delays share one
delay-free integrand per sample.

Both use an electron of charge -1, A = -int E dt (final momentum p0 - A(tau)) and the XUV arrival time as the delay;
the vector potential of the mode is A = +kappa X_{omega t} in ``quantum_streaking`` (and in ``strong_field``'s
A_1 (a e^{-i omega t} + h.c.)) and -kappa X_{omega t} in ``measure.sample_vector_potentials``, and the SFA
follows the linear model."""
import numpy as np

from ultrafastq.measure import sfa_streaking_spectrogram
from ultrafastq.measure import xuv_tomography as xt
from ultrafastq.quantum_streaking import blur_factor, first_moment_displacement, streaking_trace
from ultrafastq.states import GaussianState

W = 0.057
T = 2 * np.pi / W


def _retrieve(delays, mean_p):
    return first_moment_displacement({"delays": delays, "envelope": np.ones_like(delays), "omega": W, "coupling": 0.08,
                                      "mean_p": mean_p})


def test_sfa_mean_momentum_has_the_sign_of_the_linear_model():
    alpha = 2.0 * np.exp(0.7j)
    st = GaussianState.vacuum().displaced(alpha)
    delays = np.linspace(0.0, T, 8, endpoint=False)
    p = np.linspace(1.2, 2.8, 81)
    spec = sfa_streaking_spectrogram(st, delays, p, omega=W, xuv_duration=4.0, n_samples=1)
    S = spec["classical_spectrogram"]                       # the mean field: no sampling noise
    mean_cl = np.trapezoid(S * p, p, axis=1) / np.trapezoid(S, p, axis=1)
    lin = _retrieve(delays, streaking_trace(st, delays, omega=W)["mean_p"])
    sfa = _retrieve(delays, mean_cl)
    assert abs(lin["coherent_phase"] - 0.7) < 1e-12
    # p0 - kappa B <X_{omega tau}>: the phase of the linear model and the blurred amplitude
    assert abs(sfa["coherent_phase"] - 0.7) < 0.03
    assert abs(sfa["alpha_abs"] / (abs(alpha) * blur_factor(W, 4.0)) - 1.0) < 0.01
    # the mean momentum oscillates in phase with the linear model's: p0 - A(tau)
    assert np.corrcoef(mean_cl - mean_cl.mean(), streaking_trace(st, delays, omega=W)["mean_p"] - 2.0)[0, 1] > 0.99


def test_sampled_vector_potential_is_plus_kappa_x_theta():
    """A(t) = kappa (x cos wt + p sin wt) for a sharp state: the vector potential of A_1 (a e^{-iwt} + h.c.)."""
    mean = np.array([1.3, -0.4])
    st = GaussianState(mean=mean, cov=1e-16 * np.eye(2))
    t = np.linspace(-T, T, 401)
    A = xt.sample_vector_potentials(st, W, t, 0.08, 3, np.random.default_rng(0))
    assert np.allclose(A, 0.08 * (mean[0] * np.cos(W * t) + mean[1] * np.sin(W * t)), atol=1e-9)


def test_delays_share_one_integrand_per_sample(monkeypatch):
    """The integrand is evaluated once per Wigner sample (plus the mean field), not once per delay, and the matrix
    product over the delays equals the per-delay sums."""
    st = GaussianState.squeezed_vacuum(0.3).displaced(1.5)
    delays = np.linspace(0.0, T, 6, endpoint=False)
    p = np.linspace(1.3, 2.7, 41)
    calls = []
    real = xt._sfa_integrand

    def counting(*args):
        calls.append(1)
        return real(*args)
    monkeypatch.setattr(xt, "_sfa_integrand", counting)
    spec = xt.sfa_streaking_spectrogram(st, delays, p, omega=W, xuv_duration=4.0, n_samples=4,
                                        rng=np.random.default_rng(3))
    assert len(calls) == 4 + 1
    monkeypatch.setattr(xt, "_sfa_integrand", real)
    t = np.linspace(-1.5 * T, 1.5 * T, 1200)
    A = xt.sample_vector_potentials(st, W, t, 0.08, 4, np.random.default_rng(3))
    ref = np.zeros((len(delays), len(p)))
    for i, tau in enumerate(delays):
        E_x = np.exp(-((t - tau) ** 2) / (4 * 4.0**2)) * np.cos(2.5 * (t - tau))
        ref[i] = np.mean([np.abs(xt.sfa_streaking_amplitude(p, t, E_x, A[k], 0.5)) ** 2 for k in range(4)], axis=0)
    assert np.allclose(spec["spectrogram"], ref, rtol=1e-12, atol=1e-14 * ref.max())


def test_the_width_does_not_depend_on_the_sign():
    """The variance of the momentum is that of the linear model's blur and quantum term whatever the sign: a squeezed
    vacuum (zero mean field) has the flat classical width and a 2 omega modulated sampled width."""
    st = GaussianState.squeezed_vacuum(0.5)
    delays = np.linspace(0.0, T, 8, endpoint=False)
    p = np.linspace(1.4, 2.6, 61)
    spec = sfa_streaking_spectrogram(st, delays, p, omega=W, xuv_duration=4.0, n_samples=30,
                                     rng=np.random.default_rng(1))
    S = spec["classical_spectrogram"]
    m = np.trapezoid(S * p, p, axis=1) / np.trapezoid(S, p, axis=1)
    assert np.ptp(m) < 1e-10                                 # no mean field, no streaking of the mean
    assert np.ptp(spec["var_p"]) > 0.5 * 0.08**2 * np.sinh(1.0)  # the 2 omega modulation of Var X (sinh 2r, sampled)
