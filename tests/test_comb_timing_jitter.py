"""comb_timing_jitter: the composite pulse mode is b = sum_k u_k^* a_k (before, sum_k u_k a_k, which is wrong for
complex amplitudes), and the time-resolved intensity is that of the field E^(+)(t) = sum_q a_q exp(-i q omega t)
(before, of a mode built from the amplitudes, which doubled the spectral phases)."""
import numpy as np
import pytest

from ultrafastq.atto_interferometry import comb_timing_jitter
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.gaussian_multimode.core import beamsplitter_symplectic, phase_symplectic
from ultrafastq.states import GaussianState

W = 0.057
ORDERS = np.array([11, 13, 15, 17, 19])


def _mode(alpha, r=0.0, phi=0.0):
    return GaussianState.squeezed_vacuum(r, phi=phi).displaced(complex(alpha))


def _classical_photons(alphas, orders, t):
    """|E(t)|^2 / K of the mean field E(t) = sum_q alpha_q exp(-i q omega t): photons of the field mode at time t."""
    E = (np.asarray(alphas)[None, :] * np.exp(-1j * np.outer(t, np.asarray(orders, float) * W))).sum(axis=1)
    return np.abs(E) ** 2 / len(orders)


@pytest.mark.parametrize("theta", [0.0, np.pi / 4, np.pi / 2])
def test_phase_squeezing_lowers_the_jitter_by_e_minus_r_at_every_carrier_phase(theta):
    """A mode squeezed perpendicular to its amplitude (phase squeezed) has the jitter ratio e^-r, one squeezed along it
    e^+r, at every arg alpha."""
    r, a = 0.5, 3.0 * np.exp(1j * theta)
    single = MultimodeGaussianState.from_single_modes
    j0 = comb_timing_jitter(single([_mode(a)]), W, [17])["timing_jitter"]
    jp = comb_timing_jitter(single([_mode(a, r, theta + np.pi / 2)]), W, [17])["timing_jitter"]
    ja = comb_timing_jitter(single([_mode(a, r, theta)]), W, [17])["timing_jitter"]
    assert np.isclose(j0, 1.0 / (2 * 3.0 * 17 * W), rtol=1e-10)          # the number-phase limit at every carrier phase
    assert np.isclose(jp / j0, np.exp(-r), rtol=1e-10)                    # 0.607
    assert np.isclose(ja / j0, np.exp(r), rtol=1e-10)


def test_spectral_phases_leave_the_composite_mode_unchanged():
    """Per-mode phase shifts of a comb (correlated, squeezed modes) move the composite mode with the amplitudes: its
    phase-quadrature variance, the jitter, omega_eff and |beta| are unchanged."""
    st = MultimodeGaussianState.from_single_modes([_mode(a, 0.4, np.pi / 2) for a in (2.0, 3.0, 1.5)])
    st = st.apply_symplectic(beamsplitter_symplectic(3, 0, 1, 0.3))
    ref = comb_timing_jitter(st, W, [13, 15, 17])
    rot = comb_timing_jitter(st.apply_symplectic(phase_symplectic([0.3, -1.1, 2.0])), W, [13, 15, 17])
    for key in ("timing_jitter", "var_phase_quadrature", "omega_eff", "mean_amplitude"):
        assert np.isclose(rot[key], ref[key], rtol=1e-10), key


def test_time_resolved_intensity_carries_the_spectral_phase_once():
    """The time-resolved intensity carries each spectral phase once: the spectral phase q omega tau of a delay tau delays
    the intensity by tau (a mode sum_q alpha_q e^{i q omega t} a_q / |alpha| would have the mean
    sum_q alpha_q^2 e^{i q omega t} / |alpha|, and a train delayed by tau would come out advanced by 2 tau)."""
    tau = 5.0
    flat = np.full(5, 2.0)
    t = np.linspace(-0.5 * np.pi / W, 0.5 * np.pi / W, 401)
    st0 = MultimodeGaussianState.vacuum(5).displace(flat)
    st1 = MultimodeGaussianState.vacuum(5).displace(flat * np.exp(1j * ORDERS * W * tau))
    n0 = comb_timing_jitter(st0, W, ORDERS, times=t - tau)["intensity_mean"]
    n1 = comb_timing_jitter(st1, W, ORDERS, times=t)["intensity_mean"]
    assert np.allclose(n1, n0, rtol=1e-10, atol=1e-12)
    assert abs(t[np.argmax(n1)] - tau) <= 0.5 * (t[1] - t[0])            # the burst at t = tau, not -2 tau


def test_coherent_comb_intensity_is_the_classical_train_and_poissonian():
    """A chirped comb of unequal coherent harmonics: n(t) = |sum_q alpha_q e^{-i q omega t}|^2 / K, the classical
    intensity in photons of the field mode at time t, and Var n(t) = n(t) at every time."""
    alphas = np.array([3.0, 4.0, 4.0, 3.0, 2.0]) * np.exp(1j * 0.4 * (ORDERS - 15.0) ** 2)
    st = MultimodeGaussianState.vacuum(5).displace(alphas)
    t = np.linspace(-np.pi / W, np.pi / W, 301)
    out = comb_timing_jitter(st, W, ORDERS, times=t)
    assert np.allclose(out["intensity_mean"], _classical_photons(alphas, ORDERS, t), rtol=1e-10, atol=1e-10)
    assert np.allclose(out["intensity_var"], out["intensity_mean"], rtol=1e-10, atol=1e-10)


def test_every_mode_of_the_field_contributes_its_photons():
    """A squeezed-vacuum harmonic (no mean amplitude) adds its sinh^2 r photons over K to the field at every time; the
    mode built from the amplitudes left them out."""
    r = 0.8
    alphas = [2.0, 3.0, 0.0, 1.0, 2.5]
    st = MultimodeGaussianState.from_single_modes([_mode(a, r if a == 0.0 else 0.0) for a in alphas])
    t = np.linspace(-np.pi / W, np.pi / W, 101)
    out = comb_timing_jitter(st, W, ORDERS, times=t)
    assert np.allclose(out["intensity_mean"], _classical_photons(alphas, ORDERS, t) + np.sinh(r) ** 2 / 5, rtol=1e-10)
