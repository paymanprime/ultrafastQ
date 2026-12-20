# SPDX-License-Identifier: MIT
"""CV-QKD beyond the asymptotic Gaussian rate (G.3).

* :func:`finite_size_key_rate` — Leverrier–Grosshans–Grangier finite-size
  rate ``K = (n/N)[β I_AB − χ_BE(T_min, ξ_max) − Δ(n)]`` with the parameter-
  estimation worst case from ``m = N − n`` samples (confidence ε_PE) and
  ``Δ(n) = 7√(log₂(2/ε̄)/n) + (2/n)log₂(1/ε_PA)``; the composable
  security parameter is the sum of the ε's.
* :func:`trusted_noise_rate` — Bob's detector efficiency and electronic
  noise treated as trusted (not controlled by Eve): the Holevo bound is
  computed on the channel-output state and Bob's mutual information on
  the detected state.
* :func:`discrete_modulation_rate` — four-state (QPSK) protocol with the
  Leverrier–Grangier correlation term ``Z₄`` in place of the Gaussian
  ``√(T(V²−1))``, valid for small modulation (α ≤ 0.5; larger α is
  refused).
* :func:`comb_demultiplexing_rate` — frequency-comb QKD design: per-line
  rate with filter crosstalk from adjacent lines as excess noise and the
  filter's insertion loss, summed over lines.

Key rates are never negative.  Where the Devetak-Winter
difference is negative no key can be distilled: the rate is 0 and a
``positive_key`` flag is False.  The signed difference is kept under a key
named ``secret_fraction_signed`` (with a suffix where a function reports
several rates).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .communication import bosonic_entropy


def _holevo_and_mi(V: float, T: float, xi: float, eta: float = 1.0, v_el: float = 0.0, beta: float = 0.95,
                   protocol: str = "coherent_homodyne") -> dict:
    """Mutual information, Holevo bound and rate for the EB covariance of a
    Gaussian-modulated protocol (``V = V_A + 1``, channel ``T``, excess
    noise ``ξ`` referred to the input): untrusted detection goes through
    :func:`.communication.protocol_terms` (shared with the asymptotic and
    comb modules); trusted detector efficiency ``η`` and electronic noise
    ``v_el`` follow Fossier *et al.* (2009) for the homodyne protocols."""
    from .communication import protocol_terms
    a = V
    b = T * (V + xi) + 1 - T
    c = np.sqrt(T * (V**2 - 1))
    if eta >= 1.0 and v_el <= 0.0:
        terms = protocol_terms(a, b, c, -c, protocol)
        return {"I_AB": terms["mutual_information"], "chi_BE": terms["holevo_bound"],
                "rate": float(beta * terms["mutual_information"] - terms["holevo_bound"]), "protocol": protocol}
    if protocol == "coherent_heterodyne":
        raise NotImplementedError("trusted detector noise is implemented for the homodyne protocols only")
    chi_line = (1 - T) / T + xi
    chi_hom = (1 - eta) / eta + v_el / eta
    chi_tot = chi_line + chi_hom / T
    if protocol == "coherent_homodyne":
        I_AB = 0.5 * np.log2((V + chi_tot) / (1 + chi_tot))
    else:  # squeezed_homodyne: Alice homodyne conditioning, detected variance
        b_det = eta * b + (1 - eta) + v_el
        c_det = np.sqrt(eta) * c
        I_AB = 0.5 * np.log2(a * b_det / (a * b_det - c_det**2))
    A = V**2 * (1 - 2 * T) + 2 * T + T**2 * (V + chi_line) ** 2
    B = T**2 * (V * chi_line + 1) ** 2
    l1 = np.sqrt(0.5 * (A + np.sqrt(max(A**2 - 4 * B, 0))))
    l2 = np.sqrt(0.5 * (A - np.sqrt(max(A**2 - 4 * B, 0))))
    C = (V * np.sqrt(B) + T * (V + chi_line) + A * chi_hom) / (T * (V + chi_tot))
    D = np.sqrt(B) * (V + np.sqrt(B) * chi_hom) / (T * (V + chi_tot))
    l3 = np.sqrt(0.5 * (C + np.sqrt(max(C**2 - 4 * D, 0))))
    l4 = np.sqrt(0.5 * (C - np.sqrt(max(C**2 - 4 * D, 0))))
    def g(x):
        return bosonic_entropy(x) if x > 1 else 0.0
    chi_BE = g(l1) + g(l2) - g(l3) - g(l4)
    return {"I_AB": float(I_AB), "chi_BE": float(chi_BE), "rate": float(beta * I_AB - chi_BE), "protocol": protocol}


def finite_size_key_rate(V_A: float, T: float, xi: float, N_total: int, n_key_fraction: float = 0.5,
                         eps_pe: float = 1e-10, eps_bar: float = 1e-10, eps_pa: float = 1e-10, eps_smooth: float = 1e-10,
                         beta: float = 0.95, eta: float = 1.0, v_el: float = 0.0,
                         protocol: str = "coherent_homodyne") -> dict:
    """Finite-size rate with worst-case parameter estimation.

    ``finite_size_rate`` and ``asymptotic_rate`` are never negative. ``positive_key`` and ``positive_key_asymptotic``
    say whether a key is possible. The signed values are ``secret_fraction_signed`` (also kept as
    ``raw_finite_size_rate``) and ``asymptotic_secret_fraction_signed``."""
    V = V_A + 1.0
    n = int(n_key_fraction * N_total)
    m = N_total - n
    z = norm.ppf(1 - eps_pe / 2)
    sigma2 = 1 + T * xi                                  # noise variance on Bob's side (SNU)
    # worst-case estimates (Leverrier 2010): T_min from the covariance estimator, ξ_max from the variance estimator
    T_min = (np.sqrt(T) - z * np.sqrt(sigma2 / (m * V_A))) ** 2
    xi_max = (sigma2 + z * sigma2 * np.sqrt(2 / m) - 1) / max(T_min, 1e-12)
    delta = 7 * np.sqrt(np.log2(2 / eps_bar) / n) + (2 / n) * np.log2(1 / eps_pa)
    asym = _holevo_and_mi(V, T, xi, eta, v_el, beta, protocol)
    worst = _holevo_and_mi(V, T_min, max(xi_max, 0.0), eta, v_el, beta, protocol)
    K = (n / N_total) * (beta * worst["I_AB"] - worst["chi_BE"] - delta)
    return {"asymptotic_rate": float(max(asym["rate"], 0.0)), "finite_size_rate": float(max(K, 0.0)),
            "positive_key": bool(K > 0.0), "positive_key_asymptotic": bool(asym["rate"] > 0.0),
            "secret_fraction_signed": float(K), "asymptotic_secret_fraction_signed": float(asym["rate"]),
            "raw_finite_size_rate": float(K),
            "T_min": float(T_min), "xi_max": float(xi_max), "delta_n": float(delta), "n": n, "m": m,
            "composable_epsilon": float(eps_pe + eps_bar + eps_pa + eps_smooth), "protocol": protocol}


def trusted_noise_rate(V_A: float, T: float, xi: float, eta: float, v_el: float, beta: float = 0.95,
                       protocol: str = "coherent_homodyne") -> dict:
    """Asymptotic rate with trusted detector noise versus the same noise
    attributed to Eve (untrusted); homodyne protocols.

    The rates are never negative. ``positive_key_trusted`` and ``positive_key_untrusted`` say whether a key is possible.
    The signed Devetak-Winter differences are ``secret_fraction_signed_trusted`` and
    ``secret_fraction_signed_untrusted``. ``advantage_bits`` is the key that trusting the detector gains, the difference
    of the two rates.

    The trusted rate takes Eve's Holevo bound on the channel output with the detector's loss and noise out of her reach
    (Lodewyck *et al.* 2007, Fossier *et al.* 2009: ``χ_hom = (1 − η + v_el)/η``). The untrusted rate gives her the
    detector: the channel is ``T η`` with excess noise ``ξ + v_el/(T η)`` referred to the input, which reproduces Bob's
    detected variance. For example, at V_A = 4, T = 0.5, ξ = 0.01, η = 0.6 and v_el = 0.1 the trusted rate is 0.16 bits
    per use; the untrusted difference is −0.18, so no key, and the advantage is the 0.16 bits of the trusted rate."""
    trusted = _holevo_and_mi(V_A + 1, T, xi, eta, v_el, beta, protocol)
    # untrusted: the detector is part of Eve's channel; its loss multiplies T and its electronic noise, referred to
    # the input, adds to the excess noise, so that Bob's variance T_u (V + xi_u) + 1 - T_u is the detected one
    T_u = T * eta
    xi_u = xi + v_el / (T * eta)
    untrusted = _holevo_and_mi(V_A + 1, T_u, xi_u, 1.0, 0.0, beta, protocol)
    k_t, k_u = float(trusted["rate"]), float(untrusted["rate"])
    return {"rate_trusted": max(k_t, 0.0), "rate_untrusted": max(k_u, 0.0),
            "positive_key_trusted": bool(k_t > 0.0), "positive_key_untrusted": bool(k_u > 0.0),
            "secret_fraction_signed_trusted": k_t, "secret_fraction_signed_untrusted": k_u,
            "advantage_bits": float(max(k_t, 0.0) - max(k_u, 0.0)), "protocol": protocol}


#: The largest coherent amplitude of :func:`discrete_modulation_rate`: the small-modulation regime of the Z₄ bound
#: (Z₄ within 2 % of the Gaussian correlation √(V²−1) up to α = 0.5).
ALPHA_MAX_FOUR_STATE = 0.5


def discrete_modulation_rate(alpha: float, T: float, xi: float, beta: float = 0.95) -> dict:
    """Four-state protocol (Leverrier & Grangier 2009): V_A = 2α², the
    correlation term Z₄ replaces √(T(V²−1)) in the covariance.

    Alice sends coherent states and Bob measures one quadrature, a binary-input Gaussian channel of signal-to-noise
    ratio ``T V_A/(1 + Tξ)``. Its mutual information is taken as that of the Gaussian channel,
    ``I_AB = ½log₂[1 + T V_A/(1 + Tξ)]`` (the binary input reaches it within 0.7 % for α ≤ 0.5), for the four-state
    protocol and for the Gaussian modulation of the same variance alike; the two rates differ by the Holevo bound, which
    is that of the covariance with Z₄ or with the Gaussian correlation √(V²−1). ``rate_gaussian`` is therefore the
    ``coherent_homodyne`` rate of :func:`.communication.protocol_terms`.

    The Z₄ bound is the protocol's key rate for small modulation only, ``α ≤ ALPHA_MAX_FOUR_STATE = 0.5`` (Z₄ within 2 %
    of the Gaussian correlation there); a larger α is refused (``ValueError``). A key rate is never negative: where the
    Devetak-Winter bound is negative no key can be distilled, so the rate is 0 and ``positive_key`` is False (likewise
    for the Gaussian-modulation comparison, ``rate_gaussian`` and ``positive_key_gaussian``); the signed differences are
    ``secret_fraction_signed`` and ``secret_fraction_signed_gaussian``."""
    if not 0.0 < float(alpha) <= ALPHA_MAX_FOUR_STATE:
        raise ValueError(f"alpha = {alpha} is outside the small-modulation regime of the four-state Z4 bound "
                         f"(0 < alpha <= {ALPHA_MAX_FOUR_STATE})")
    a2 = alpha**2
    lam = [0.5 * np.exp(-a2) * (np.cosh(a2) + np.cos(a2)), 0.5 * np.exp(-a2) * (np.sinh(a2) + np.sin(a2)),
           0.5 * np.exp(-a2) * (np.cosh(a2) - np.cos(a2)), 0.5 * np.exp(-a2) * (np.sinh(a2) - np.sin(a2))]
    Z4 = 2 * a2 * sum(lam[(k - 1) % 4] ** 1.5 / max(lam[k], 1e-300) ** 0.5 for k in range(4))
    V_A = 2 * a2
    V = V_A + 1
    # covariance: [[V, √T Z], [√T Z, T(V + ξ) + 1 − T]]
    Zg = np.sqrt(V**2 - 1)
    I_AB = 0.5 * np.log2(1 + T * V_A / (1 + T * xi))             # coherent states sent, one quadrature measured
    def rate_from_Z(Z):
        b = T * (V + xi) + 1 - T
        c = np.sqrt(T) * Z
        det = V * b - c**2
        Dl = V**2 + b**2 - 2 * c**2
        l1 = np.sqrt(0.5 * (Dl + np.sqrt(max(Dl**2 - 4 * det**2, 0))))
        l2 = np.sqrt(0.5 * (Dl - np.sqrt(max(Dl**2 - 4 * det**2, 0))))
        l3 = np.sqrt(V * (V - c**2 / b))                          # conditional (homodyne) symplectic eigenvalue
        def g(x):
            return bosonic_entropy(x) if x > 1 else 0.0
        return float(beta * I_AB - (g(l1) + g(l2) - g(l3)))
    k4, kg = rate_from_Z(Z4), rate_from_Z(Zg)
    return {"Z4": float(Z4), "Z_gaussian": float(Zg), "rate_four_state": max(k4, 0.0), "rate_gaussian": max(kg, 0.0),
            "positive_key": bool(k4 > 0.0), "positive_key_gaussian": bool(kg > 0.0),
            "secret_fraction_signed": k4, "secret_fraction_signed_gaussian": kg, "mutual_information": float(I_AB),
            "V_A": float(V_A), "protocol": "coherent_homodyne (four-state modulation)",
            "note": f"small-modulation regime (alpha <= {ALPHA_MAX_FOUR_STATE}); the four-state rate approaches the "
                    "Gaussian one as Z4 -> sqrt(V^2 - 1); a rate of 0 means no key"}


def comb_demultiplexing_rate(n_lines: int, line_spacing: float, filter_width: float, insertion_loss_db: float,
                             V_A: float, T: float, xi: float, beta: float = 0.95,
                             protocol: str = "coherent_homodyne") -> dict:
    """Per-line rate of a frequency-comb CV-QKD link after demultiplexing
    with Gaussian filters: adjacent-line leakage ``e^{−Δ²/(2σ²)}`` (power
    fraction) enters as extra excess noise ``V_A·leak`` on the line and the
    insertion loss multiplies T."""
    leak = 2 * np.exp(-line_spacing**2 / (2 * filter_width**2))       # two neighbours
    T_eff = T * 10 ** (-insertion_loss_db / 10)
    xi_eff = xi + V_A * leak
    per_line = _holevo_and_mi(V_A + 1, T_eff, xi_eff, 1.0, 0.0, beta, protocol)["rate"]
    ideal = _holevo_and_mi(V_A + 1, T, xi, 1.0, 0.0, beta, protocol)["rate"]
    return {"leakage_fraction": float(leak), "T_effective": float(T_eff), "xi_effective": float(xi_eff),
            "rate_per_line": float(max(per_line, 0.0)), "total_rate": float(max(per_line, 0.0) * n_lines),
            "positive_key": bool(per_line > 0.0), "secret_fraction_signed_per_line": float(per_line),
            "ideal_total_rate": float(max(ideal, 0.0) * n_lines), "n_lines": int(n_lines), "protocol": protocol}
