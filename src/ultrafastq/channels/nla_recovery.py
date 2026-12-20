# SPDX-License-Identifier: MIT
"""Undoing loss with a noiseless linear amplifier (Ulanov, Fedorov, Pushkina, Kurochkin, Ralph & Lvovsky, 'Undoing the
effect of loss on quantum entanglement', Nat. Photon. 9, 764 (2015); theory of Ralph & Lund and Blandino et al.).

A two-mode squeezed vacuum of parameter λ = tanh r loses entanglement when one arm passes a lossy channel of
transmission η.  An ideal noiseless linear amplifier g^{n̂} applied to that arm afterwards — probabilistic, heralded —
maps the state onto a two-mode squeezed state sent through an effective channel,

    λ′ = λ√(1 + (g² − 1)η),      η′ = g²η / (1 + (g² − 1)η),

so the amplifier raises both the squeezing and the effective transmission, provided λ′ < 1.  The logarithmic
negativity rises above that of the lossy state and can exceed what the unamplified source had at the same effective
transmission; the price is the success probability, which falls roughly as 1/g².  This module gives the closed form,
the entanglement before and after, and an explicit Fock-space construction of the amplified state that checks it."""

from __future__ import annotations

import numpy as np


def effective_parameters(squeezing_lambda: float, transmission: float, gain: float) -> dict:
    """The TMSV parameter and transmission the amplified lossy state is equivalent to."""
    lam, eta, g = float(squeezing_lambda), float(transmission), float(gain)
    factor = 1 + (g**2 - 1) * eta
    lam2 = lam * np.sqrt(factor)
    eta2 = g**2 * eta / factor
    return {"lambda": float(lam2), "transmission": float(eta2), "valid": bool(lam2 < 1)}


def lossy_tmsv_covariance(squeezing_lambda: float, transmission: float) -> np.ndarray:
    """Covariance (xpxp, vacuum ½) of a TMSV with one arm through a pure-loss channel."""
    lam, eta = float(squeezing_lambda), float(transmission)
    r = np.arctanh(lam)
    a, c = 0.5 * np.cosh(2 * r), 0.5 * np.sinh(2 * r)
    b = eta * a + (1 - eta) * 0.5
    cc = np.sqrt(eta) * c
    return np.array([[a, 0, cc, 0], [0, a, 0, -cc], [cc, 0, b, 0], [0, -cc, 0, b]], float)


def log_negativity(cov: np.ndarray) -> float:
    """Logarithmic negativity of a two-mode Gaussian covariance (xpxp, vacuum ½), from the smallest symplectic
    eigenvalue of the partial transpose in closed form: ν̃₋² = [Δ̃ − √(Δ̃² − 4 det σ)]/2 with
    Δ̃ = det A + det B − 2 det C, and E_N = max(0, −ln 2ν̃₋)."""
    v = np.asarray(cov, float)
    a, b, c = v[:2, :2], v[2:, 2:], v[:2, 2:]
    delta = np.linalg.det(a) + np.linalg.det(b) - 2 * np.linalg.det(c)
    disc = max(delta**2 - 4 * np.linalg.det(v), 0.0)
    nu = np.sqrt(max((delta - np.sqrt(disc)) / 2, 0.0))
    return float(max(0.0, -np.log(2 * nu))) if nu > 0 else float("inf")


def recovery(squeezing_lambda: float, transmission: float, gain: float) -> dict:
    """Entanglement of the lossy state and of the amplified one, with the effective parameters."""
    eff = effective_parameters(squeezing_lambda, transmission, gain)
    before = log_negativity(lossy_tmsv_covariance(squeezing_lambda, transmission))
    after = log_negativity(lossy_tmsv_covariance(eff["lambda"], eff["transmission"])) if eff["valid"] else float("nan")
    return {"before": float(before), "after": float(after), **eff}


def fock_amplified_negativity(squeezing_lambda: float, transmission: float, gain: float, *, cutoff: int = 30) -> dict:
    """Explicit construction: build the TMSV in Fock space, send arm B through the loss channel (Kraus operators),
    apply g^{n̂} to arm B, renormalize, and compute the logarithmic negativity from the partial transpose — the route
    that does not use the closed form.  Also returns the success probability of the truncated amplifier g^{n̂}/g^N."""
    from scipy.special import comb
    lam, eta, g, n = float(squeezing_lambda), float(transmission), float(gain), int(cutoff)
    amp = np.sqrt(1 - lam**2) * lam ** np.arange(n)
    rho = np.zeros((n, n, n, n), complex)                      # rho[a, b, a', b']
    for k in range(n):                                         # photons lost from arm B
        kraus = np.zeros((n, n))
        for m in range(k, n):
            kraus[m - k, m] = np.sqrt(comb(m, k) * eta ** (m - k) * (1 - eta) ** k)
        psi = np.zeros((n, n))
        for m in range(n):
            psi[m, :] += amp[m] * kraus[:, m]
        rho += np.einsum("ab,cd->abcd", psi, psi)
    gb = g ** np.arange(n)
    rho = rho * gb[None, :, None, None] * gb[None, None, None, :]
    p_success = float(np.real(np.einsum("abab->", rho))) / float(g ** (2 * (n - 1)))
    rho = rho / np.real(np.einsum("abab->", rho))
    pt = np.transpose(rho, (0, 3, 2, 1)).reshape(n * n, n * n)
    w = np.linalg.eigvalsh(0.5 * (pt + pt.conj().T))
    en = float(np.log2(np.sum(np.abs(w))))
    return {"log_negativity_log2": en, "log_negativity": float(np.log(np.sum(np.abs(w)))), "success": p_success}


__all__ = ["effective_parameters", "fock_amplified_negativity", "log_negativity", "lossy_tmsv_covariance",
           "recovery"]
