# SPDX-License-Identifier: MIT
"""``structured_light.harmonic_oam_spectrum(..., ordering="normal")``: the partitions of harmonic q weighed with the
normally ordered moments of a q-photon process, exactly (Wick's theorem for Gaussian states), against closed forms; the
Wigner ensemble (the default) puts weight in an empty mode."""

from math import comb

import numpy as np
import pytest

from ultrafastq.gaussian_multimode import MultimodeGaussianState, squeezer_symplectic, two_mode_squeezer_symplectic
from ultrafastq.structured_light import coherent_vortex_state, harmonic_oam_spectrum


def _sq_vac_moments(s):
    """⟨a†^k a^k⟩ of squeezed vacuum (n̄ = s = sinh²r), k = 0..3, from its pairings: s, 3s² + s, 15s³ + 9s²."""
    return [1.0, s, 3 * s * s + s, 15 * s**3 + 9 * s * s]


def test_coherent_times_squeezed_vacuum_is_the_closed_form():
    n1, n2, q = 36.0, 9.0, 3
    st = MultimodeGaussianState.vacuum(2).apply_symplectic(
        squeezer_symplectic([0.0, float(np.arcsinh(np.sqrt(n2)))])).displace([np.sqrt(n1), 0.0])
    out = harmonic_oam_spectrum(st, [1, -1], q, ordering="normal")
    g = _sq_vac_moments(n2)
    assert g == [1.0, 9.0, 252.0, 11664.0]
    w = np.array([comb(q, k) ** 2 * n1 ** (q - k) * g[k] for k in range(q + 1)])[::-1]   # L = q - 2k, ascending
    assert np.max(np.abs(out["P"] - w / w.sum())) < 1e-13
    assert np.allclose(out["P"], np.array([1, 7, 9, 4]) / 21, atol=1e-13)                # (1, 7, 9, 4)/21


def test_correlated_modes_two_mode_squeezed_vacuum():
    s = np.sinh(0.5) ** 2
    st = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.5))
    out = harmonic_oam_spectrum(st, [1, -1], 2, ordering="normal")
    w = np.array([2 * s * s, 4 * (2 * s * s + s), 2 * s * s])                               # ⟨a†²a²⟩, 4⟨n₁n₂⟩, ⟨b†²b²⟩
    assert np.max(np.abs(out["P"] - w / w.sum())) < 1e-13


def test_an_empty_mode_takes_no_share_unlike_the_wigner_ensemble():
    st = coherent_vortex_state([6.0, 0.0])
    exact = harmonic_oam_spectrum(st, [1, -1], 3, ordering="normal")
    assert exact["P"][-1] == 1.0 and np.all(exact["P"][:-1] == 0.0)
    wig = harmonic_oam_spectrum(st, [1, -1], 3, n_samples=200_000, rng=np.random.default_rng(1))
    assert wig["ordering"] == "wigner" and 0.09 < wig["P"][2] < 0.12                     # ½ vacuum photon: 10 %
    with pytest.raises(ValueError, match="ordering"):
        harmonic_oam_spectrum(st, [1, -1], 3, ordering="antinormal")


def test_bright_balanced_pair_is_binomial_in_both_orderings():
    q = 5
    st = coherent_vortex_state([30.0, 30.0])
    ex = np.array([comb(q, k) ** 2 for k in range(q + 1)])[::-1] / comb(2 * q, q)
    assert np.max(np.abs(harmonic_oam_spectrum(st, [1, -1], q, ordering="normal")["P"] - ex)) < 1e-14
    assert np.allclose(harmonic_oam_spectrum(st, [1, -1], q, n_samples=4000)["P"], ex, atol=0.01)


def _azimuthal_powers(alphas, l_modes, q, n_r=20001, n_phi=96, r_max=9.0):
    """The power of (sum_m alpha_m u_m)^q in each azimuthal order L, integrated over the beam (not normalized):
    the phi-Fourier transform of the field on a polar grid."""
    from ultrafastq.structured_light import lg_mode
    r = np.linspace(0.0, r_max, n_r)
    phi = np.linspace(0.0, 2 * np.pi, n_phi, endpoint=False)
    R, PHI = np.meshgrid(r, phi, indexing="ij")
    field = sum(a * lg_mode(R, PHI, 0, int(l)) for a, l in zip(alphas, l_modes)) ** q
    c = np.fft.fft(field, axis=1) / n_phi                              # the coefficient of e^{iL phi}
    power = np.sum(np.abs(c) ** 2 * r[:, None], axis=0) * (r[1] - r[0])
    orders = np.fft.fftfreq(n_phi, 1.0 / n_phi).astype(int)
    return dict(zip(orders.tolist(), power.tolist()))


def test_the_spectrum_is_the_azimuthal_decomposition_of_the_harmonic_field():
    """Coherent modes: P(L) is the power of (sum_m alpha_m u_m)^q in the azimuthal order L, integrated over the beam,
    for modes of unequal |l| (the norms of the partitions' radial profiles differ) and for three modes (partitions of
    equal L interfere: u_0 u_2 is proportional to u_1^2, so amplitudes 4, 4i, 4 nearly cancel at L = 2)."""
    cases = [((1, -1), (6.0, 3.0), 3), ((0, 1), (5.0, 5.0), 2), ((1, 2), (5.0, 3.0), 3), ((0, 1, 2), (4.0, 4.0, 4.0), 2),
             ((0, 1, 2), (4.0, 4.0j, 4.0), 2), ((2, -1, 0), (3.0, 2.0 - 1.0j, 1.5j), 3), ((3, -1), (2.0, 4.0), 4)]
    for l_modes, alphas, q in cases:
        lib = harmonic_oam_spectrum(coherent_vortex_state(alphas), l_modes, q, ordering="normal")
        direct = _azimuthal_powers(alphas, l_modes, q)
        tot = sum(direct.values())
        assert np.isclose(lib["P"].sum(), 1.0)
        assert np.allclose(lib["P"], [direct[int(L)] / tot for L in lib["L"]], rtol=0, atol=2e-7), (l_modes, alphas)
        assert sum(v for L, v in direct.items() if L not in lib["L"].tolist()) < 1e-9 * tot
    two = harmonic_oam_spectrum(coherent_vortex_state((5.0, 5.0)), (0, 1), 2, ordering="normal")
    assert np.allclose(two["P"], np.array([2.0, 4.0, 1.0]) / 7.0, rtol=1e-12)          # not the weights 1 : 4 : 1 of equal |l|
    three = harmonic_oam_spectrum(coherent_vortex_state((4.0, 4.0j, 4.0)), (0, 1, 2), 2, ordering="normal")
    assert three["P"][2] < 0.02 < 0.3 < harmonic_oam_spectrum(coherent_vortex_state((4.0, 4.0, 4.0)), (0, 1, 2), 2, ordering="normal")["P"][2]


def test_unequal_charges_with_a_squeezed_mode_follow_the_closed_form():
    """A coherent l = 0 mode (n1) and squeezed vacuum in l = 1 (n2), q = 2: the weights n1^2, 2 n1 n2 and
    (3 n2^2 + n2)/2 at L = 0, 1, 2 (the radial overlaps 1, 1/2 and 1/2 times the squared multinomials and moments)."""
    n1, s = 16.0, 2.5
    st = MultimodeGaussianState.vacuum(2).apply_symplectic(squeezer_symplectic([0.0, np.arcsinh(np.sqrt(s))])).displace([4.0, 0.0])
    out = harmonic_oam_spectrum(st, [0, 1], 2, ordering="normal")
    w = np.array([n1**2, 2 * n1 * s, (3 * s * s + s) / 2])
    assert out["L"].tolist() == [0, 1, 2] and np.allclose(out["P"], w / w.sum(), rtol=1e-12)


def test_the_wigner_ensemble_averages_the_decomposition_of_its_samples():
    """With the same random numbers, the default ordering is the average over the Wigner samples of the azimuthal
    powers of each sample's field (three modes, one of them squeezed)."""
    st = MultimodeGaussianState.vacuum(3).apply_symplectic(squeezer_symplectic([0.0, 0.6, 0.0])).displace([3.0, 1.0 + 1.0j, 2.0j])
    lib = harmonic_oam_spectrum(st, [0, 1, 2], 2, n_samples=40, rng=np.random.default_rng(5))
    xp = np.random.default_rng(5).multivariate_normal(st.mean, st.cov, size=40)
    alphas = (xp[:, 0::2] + 1j * xp[:, 1::2]) / np.sqrt(2)
    total: dict = {}
    for a in alphas:
        for L, v in _azimuthal_powers(a, (0, 1, 2), 2, n_r=1501, n_phi=32).items():
            total[L] = total.get(L, 0.0) + v
    tot = sum(total.values())
    assert np.allclose(lib["P"], [total[int(L)] / tot for L in lib["L"]], rtol=0, atol=1e-5)


def test_repeated_or_fractional_charges_are_refused():
    with pytest.raises(ValueError, match="distinct modes"):
        harmonic_oam_spectrum(coherent_vortex_state((2.0, 1.0)), [1, 1], 2, ordering="normal")
    with pytest.raises(ValueError, match="integer charges"):
        harmonic_oam_spectrum(coherent_vortex_state((2.0, 1.0)), [1, 0.5], 2)
