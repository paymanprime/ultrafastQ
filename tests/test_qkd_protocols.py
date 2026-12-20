"""One explicit protocol vocabulary for every
CV-QKD key rate, consistent across the asymptotic, finite-size and comb
modules (Laudenbach et al., Adv. Quantum Technol. 1, 1800011 (2018))."""

import numpy as np
import pytest

from ultrafastq.applications import (
    PROTOCOLS,
    comb_demultiplexing_rate,
    discrete_modulation_rate,
    finite_size_key_rate,
    gaussian_key_rate,
    key_rate_from_state,
    protocol_comparison,
    protocol_terms,
    trusted_noise_rate,
)
from ultrafastq.applications.qkd_finite_size import _holevo_and_mi
from ultrafastq.casestudies import supermode_extraction_key_rate
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic

V_A, T, XI = 4.0, 0.5, 0.01
V = V_A + 1
C = np.sqrt(T * (V**2 - 1))
B = T * (V + XI) + 1 - T
COV = np.array([[V, 0, C, 0], [0, V, 0, -C], [C, 0, B, 0], [0, -C, 0, B]])


def test_holevo_shared_by_homodyne_protocols_and_mutual_information_ordering():
    cmp = protocol_comparison(COV)
    assert np.isclose(cmp["squeezed_homodyne"]["holevo_bound"], cmp["coherent_homodyne"]["holevo_bound"])
    assert cmp["coherent_heterodyne"]["holevo_bound"] != pytest.approx(cmp["coherent_homodyne"]["holevo_bound"])
    i_sq, i_coh, i_het = (cmp[p]["mutual_information"] for p in PROTOCOLS)
    assert i_sq > i_het > i_coh
    # closed forms (Laudenbach 2018)
    chi_line = (1 - T) / T + XI
    assert np.isclose(i_coh, 0.5 * np.log2((V + chi_line) / (1 + chi_line)), rtol=1e-9)
    assert np.isclose(i_sq, 0.5 * np.log2(V / (V - C**2 / B)), rtol=1e-9)
    assert np.isclose(i_het, np.log2((B + 1) / (B + 1 - C**2 / (V + 1))), rtol=1e-9)
    with pytest.raises(ValueError):
        gaussian_key_rate(COV, protocol="nope")


def test_modules_agree_for_every_protocol_and_default_is_unchanged():
    cmp = protocol_comparison(COV)
    for p in PROTOCOLS:
        fs = finite_size_key_rate(V_A, T, XI, 10**10, beta=1.0, protocol=p)
        assert np.isclose(fs["asymptotic_rate"], cmp[p]["key_rate"], atol=1e-9) and fs["protocol"] == p
        assert np.isclose(_holevo_and_mi(V, T, XI, 1.0, 0.0, 1.0, p)["I_AB"], cmp[p]["mutual_information"])
    assert np.isclose(gaussian_key_rate(COV)["key_rate"], 0.6768, atol=1e-3)          # squeezed_homodyne
    assert gaussian_key_rate(COV)["protocol"] == "squeezed_homodyne"
    assert comb_demultiplexing_rate(4, 1.0, 0.3, 1.0, V_A, T, XI)["protocol"] == "coherent_homodyne"
    assert trusted_noise_rate(V_A, 0.3, XI, 0.6, 0.05)["protocol"] == "coherent_homodyne"
    with pytest.raises(NotImplementedError):
        trusted_noise_rate(V_A, 0.3, XI, 0.6, 0.05, protocol="coherent_heterodyne")


def test_asymmetric_correlations_and_case_study_labels():
    """A split single-mode squeezed supermode has c_p != -c_x; the shared
    formulas must use both invariants (Table S13 regression)."""
    st = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.5))
    assert key_rate_from_state(st, 0, 1, protocol="squeezed_homodyne")["key_rate"] > 0.5
    smsv = supermode_extraction_key_rate(0.5, 1.0, kind="split_smsv", protocol="squeezed_homodyne")
    tmsv = supermode_extraction_key_rate(0.5, 1.0, kind="tmsv", protocol="squeezed_homodyne")
    assert np.isclose(smsv["key_rate"], 0.030, atol=0.01) and np.isclose(tmsv["key_rate"], 0.626, atol=0.01)
    assert supermode_extraction_key_rate(0.5, 1.0, kind="split_smsv", protocol="coherent_homodyne")["key_rate"] == 0.0
    assert smsv["protocol"] == "squeezed_homodyne"
    a, b, cx, cp = 3.0, 2.0, 1.2, -0.4
    sym = protocol_terms(a, b, cx, None, "coherent_heterodyne")
    asym = protocol_terms(a, b, cx, cp, "coherent_heterodyne")
    assert asym["mutual_information"] < sym["mutual_information"]


# --- Eve's entropies from her own modes -------------------------------------------------------------------------
# The channel is an entangling cloner: Eve mixes one half of a two-mode squeezed vacuum of variance W with the signal
# on a beam splitter of transmission T and keeps both of her modes. Bob's detector mixes the channel output with one
# half of a second two-mode squeezed vacuum (its thermal noise) on a beam splitter eta. The Holevo bound is the entropy
# of Eve's two modes minus their entropy given the reference outcome, with no use of a closed form.

def _g(nu):
    nu = max(nu, 1 + 1e-13)
    return (nu + 1) / 2 * np.log2((nu + 1) / 2) - (nu - 1) / 2 * np.log2((nu - 1) / 2)


def _entropy(sig):
    n = sig.shape[0] // 2
    om = np.kron(np.eye(n), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    return sum(_g(nu) for nu in np.sort(np.abs(np.linalg.eigvals(1j * om @ sig)))[::2])


def _tmsv(v):
    c = np.sqrt(v**2 - 1)
    return np.array([[v, 0, c, 0], [0, v, 0, -c], [c, 0, v, 0], [0, -c, 0, v]])


def _beam_splitter(n, i, j, t):
    m = np.eye(2 * n)
    for k in range(2):
        m[2 * i + k, 2 * i + k] = m[2 * j + k, 2 * j + k] = np.sqrt(t)
        m[2 * i + k, 2 * j + k] = np.sqrt(1 - t)
        m[2 * j + k, 2 * i + k] = -np.sqrt(1 - t)
    return m


def _global_state(v, t, xi, eta=1.0, v_el=0.0):
    """Covariance of the modes (Alice, Bob, Eve 1, Eve 2, detector, detector's twin) in shot-noise units."""
    sig = np.zeros((12, 12))
    sig[:4, :4] = _tmsv(v)
    sig[4:8, 4:8] = _tmsv(1 + t * xi / (1 - t))
    sig[8:, 8:] = _tmsv(1 + v_el / (1 - eta) if eta < 1 else 1.0)
    m = _beam_splitter(6, 1, 2, t)
    sig = m @ sig @ m.T
    if eta < 1:
        m = _beam_splitter(6, 1, 4, eta)
        sig = m @ sig @ m.T
    return sig


def _given(sig, keep, measured, kind):
    """Covariance of the modes ``keep`` given a homodyne (x) or heterodyne outcome on the mode ``measured``."""
    ik = [2 * m + k for m in keep for k in range(2)]
    im = [2 * measured, 2 * measured + 1]
    a, c, b = sig[np.ix_(ik, ik)], sig[np.ix_(ik, im)], sig[np.ix_(im, im)]
    if kind == "homodyne":
        return a - np.outer(c[:, 0], c[:, 0]) / b[0, 0]
    return a - c @ np.linalg.inv(b + np.eye(2)) @ c.T


def _eve_terms(v, t, xi, eta=1.0, v_el=0.0, alice="heterodyne", bob="homodyne", reconciliation="reverse"):
    sig = _global_state(v, t, xi, eta, v_el)
    eve = sig[4:8, 4:8]
    reference = _given(sig, [2, 3], 1, bob) if reconciliation == "reverse" else _given(sig, [2, 3], 0, alice)
    bob_alone, bob_given_alice = sig[2:4, 2:4], _given(sig, [1], 0, alice)
    if bob == "homodyne":
        i_ab = 0.5 * np.log2(bob_alone[0, 0] / bob_given_alice[0, 0])
    else:
        i_ab = sum(0.5 * np.log2((bob_alone[k, k] + 1) / (bob_given_alice[k, k] + 1)) for k in range(2))
    return i_ab, _entropy(eve) - _entropy(reference)


MEASUREMENTS = {"squeezed_homodyne": ("homodyne", "homodyne"), "coherent_homodyne": ("heterodyne", "homodyne"),
                "coherent_heterodyne": ("heterodyne", "heterodyne")}


@pytest.mark.parametrize("v_a, t, xi", [(4.0, 0.5, 0.01), (4.0, 0.8, 0.01), (10.0, 0.3, 0.05)])
def test_protocol_terms_equal_the_entropies_of_eves_modes_in_both_directions(v_a, t, xi):
    """For each protocol and each reconciliation direction the mutual information and the Holevo bound are those of
    the explicit three-party Gaussian state; the mutual information is the same in the two directions."""
    v = v_a + 1
    b, c = t * (v + xi) + 1 - t, np.sqrt(t * (v**2 - 1))
    for protocol, (alice, bob) in MEASUREMENTS.items():
        info = {}
        for direction in ("reverse", "direct"):
            i_ab, chi = _eve_terms(v, t, xi, alice=alice, bob=bob, reconciliation=direction)
            lib = protocol_terms(v, b, c, -c, protocol, direction)
            assert np.isclose(lib["mutual_information"], i_ab, rtol=1e-9), (protocol, direction)
            assert np.isclose(lib["holevo_bound"], chi, rtol=1e-7, atol=1e-9), (protocol, direction)
            info[direction] = lib["mutual_information"]
        assert info["reverse"] == info["direct"]


@pytest.mark.parametrize("v_a, t, xi, eta, v_el", [(4.0, 0.5, 0.01, 0.6, 0.1), (4.0, 0.3, 0.01, 0.6, 0.05),
                                                    (10.0, 0.1, 0.02, 0.6, 0.05), (20.0, 0.3, 0.05, 0.5, 0.2)])
def test_trusted_detector_holevo_bound_equals_the_entropies_of_eves_modes(v_a, t, xi, eta, v_el):
    """With a trusted detector (efficiency eta, electronic noise v_el) Eve's information on Bob's detected quadrature
    is S(E) - S(E | x_B) of the explicit state with the detector's modes out of her reach."""
    v = v_a + 1
    for protocol, (alice, _) in list(MEASUREMENTS.items())[:2]:
        i_ab, chi = _eve_terms(v, t, xi, eta, v_el, alice=alice)
        lib = _holevo_and_mi(v, t, xi, eta, v_el, 0.95, protocol)
        assert np.isclose(lib["I_AB"], i_ab, rtol=1e-9) and np.isclose(lib["chi_BE"], chi, rtol=1e-7)
        assert np.isclose(lib["rate"], 0.95 * i_ab - chi, atol=1e-8)
    # a perfect, noiseless detector is the untrusted formula, and a lossy detector lowers Eve's information on Bob
    ideal = _holevo_and_mi(v, t, xi, 1.0, 0.0, 0.95)
    assert _holevo_and_mi(v, t, xi, eta, v_el, 0.95)["chi_BE"] < ideal["chi_BE"]
    assert np.isclose(_holevo_and_mi(v, t, xi, 1.0 - 1e-9, 1e-12, 0.95)["chi_BE"], ideal["chi_BE"], atol=1e-6)


@pytest.mark.parametrize("v_a, t, xi, eta, v_el", [(4.0, 0.5, 0.01, 0.6, 0.1), (4.0, 0.3, 0.01, 0.6, 0.05)])
def test_untrusted_detector_is_the_channel_with_bobs_detected_covariance(v_a, t, xi, eta, v_el):
    """Giving the detector to Eve leaves Bob's data as they are: the untrusted rate is the rate of the covariance that
    Bob detects, variance eta [T (V + xi) + 1 - T] + 1 - eta + v_el and correlation sqrt(eta T (V^2 - 1))."""
    v = v_a + 1
    b_detected = eta * (t * (v + xi) + 1 - t) + 1 - eta + v_el
    c_detected = np.sqrt(eta * t * (v**2 - 1))
    terms = protocol_terms(v, b_detected, c_detected, -c_detected, "coherent_homodyne")
    tn = trusted_noise_rate(v_a, t, xi, eta, v_el, beta=0.95)
    assert np.isclose(tn["secret_fraction_signed_untrusted"], 0.95 * terms["mutual_information"] - terms["holevo_bound"], atol=1e-9)
    assert tn["secret_fraction_signed_trusted"] > tn["secret_fraction_signed_untrusted"]


def _binary_input_information(snr):
    """Mutual information of a binary input +-sqrt(snr) in Gaussian noise of unit variance (bits)."""
    m = np.sqrt(snr)
    y = np.linspace(m - 12.0, m + 12.0, 4001)
    return 1 - np.trapezoid(np.exp(-(y - m) ** 2 / 2) / np.sqrt(2 * np.pi) * np.logaddexp(0.0, -2 * m * y), y) / np.log(2)


@pytest.mark.parametrize("alpha, t, xi", [(0.3, 0.5, 0.005), (0.5, 0.5, 0.005), (0.4, 0.8, 0.01), (0.5, 1.0, 0.0)])
def test_four_state_protocol_uses_the_information_of_coherent_states_and_homodyne(alpha, t, xi):
    """The Gaussian comparison of the four-state protocol is the coherent-state homodyne protocol of the same
    covariance; the four-state rate differs from it by the Holevo bound of the Z4 covariance only; and the mutual
    information is that of the binary-input channel within 0.7 %."""
    dm = discrete_modulation_rate(alpha, t, xi, beta=0.95)
    v = 2 * alpha**2 + 1
    b = t * (v + xi) + 1 - t
    gauss = protocol_terms(v, b, np.sqrt(t * (v**2 - 1)), None, "coherent_homodyne")
    assert np.isclose(dm["mutual_information"], gauss["mutual_information"], rtol=1e-12)
    assert np.isclose(dm["secret_fraction_signed_gaussian"], 0.95 * gauss["mutual_information"] - gauss["holevo_bound"], atol=1e-10)
    c4 = np.sqrt(t) * dm["Z4"]
    chi4 = _entropy(np.array([[v, 0, c4, 0], [0, v, 0, -c4], [c4, 0, b, 0], [0, -c4, 0, b]])) \
        - _g(np.sqrt(v * (v - c4**2 / b)))
    assert np.isclose(dm["secret_fraction_signed"], 0.95 * dm["mutual_information"] - chi4, atol=1e-9)
    exact = _binary_input_information(t * 2 * alpha**2 / (1 + t * xi))
    assert 0.993 < exact / dm["mutual_information"] <= 1.0
    # coherent states carry half the signal-to-noise ratio of squeezed states of the same covariance
    assert dm["mutual_information"] < protocol_terms(v, b, np.sqrt(t * (v**2 - 1)), None, "squeezed_homodyne")["mutual_information"]
