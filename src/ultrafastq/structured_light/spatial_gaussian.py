# SPDX-License-Identifier: MIT
"""Spatial-mode Gaussian states: OAM spectra of harmonics from structured quantum drivers, quantum-polarization vector
beams and spin–orbit entanglement.

A structured driver occupies Laguerre–Gauss modes ``LG_{p,l}``; its
quantum state over a set of such modes is a multimode Gaussian state.
For a harmonic of order q generated perturbatively, the classical field
``(Σ_m α_m u_m)^q`` distributes the OAM ``Σ_m n_m l_m`` over the photon
partitions ``Σ n_m = q`` with multinomial amplitudes on the products of
the mode profiles; :func:`harmonic_oam_spectrum` gives the power of that
field in each azimuthal order, averaged over Wigner samples of the
driver's Gaussian state (the ensemble picture of the paper, accurate for
bright modes), so that quantum amplitude fluctuations broaden the OAM
spectrum as they broaden the intensity statistics, or, with
``ordering="normal"``, with the normally ordered moments of a q-photon
process exactly (anchors: a single-mode coherent vortex gives the single
value q·l; a balanced coherent superposition of ℓ = ±1 gives the
squared-binomial spectrum ``P ∝ C(q, k)²``).  :func:`vector_beam_stokes`
gives the Stokes-parameter means and variances of a two-mode Gaussian
state on the (H,l₊),(V,l₋) modes of a vector beam, and
:func:`spin_orbit_entanglement` its polarization–OAM log-negativity.
"""

from __future__ import annotations

from math import factorial
from typing import Optional, Sequence

import numpy as np
from scipy.special import genlaguerre

from ..gaussian_multimode import MultimodeGaussianState


def lg_mode(r: np.ndarray, phi: np.ndarray, p: int, l: int, w0: float = 1.0) -> np.ndarray:
    """Normalized Laguerre–Gauss mode LG_{p,l} at z = 0."""
    x = 2 * r**2 / w0**2
    norm = np.sqrt(2 * factorial(p) / (np.pi * factorial(p + abs(l)))) / w0
    return norm * (np.sqrt(2) * r / w0) ** abs(l) * np.exp(-r**2 / w0**2) * genlaguerre(p, abs(l))(x) * np.exp(1j * l * phi)


def harmonic_oam_spectrum(state: MultimodeGaussianState, l_modes: Sequence[int], q: int, n_samples: int = 4000,
                          rng: Optional[np.random.Generator] = None, *, ordering: str = "wigner") -> dict:
    """OAM distribution P(L) of harmonic q for a driver in the Gaussian
    state over the Laguerre–Gauss modes ``LG_{0,l}`` of one waist with the
    charges ``l_modes`` (each charge once): the power of the harmonic field
    ``(Σ_m a_m u_m)^q`` in each azimuthal order L, integrated over the beam
    and normalized to one.

    A photon partition ``n`` (Σ n_m = q) contributes the amplitude ``multinomial(q; n) Π a_m^{n_m}`` to the order
    L = Σ n_m l_m, on the radial profile ``Π u_m^{n_m} ∝ r^{S_n} e^{−q r²/w²}`` with S_n = Σ n_m |l_m|. Partitions
    of the same L are the same azimuthal mode and add coherently, with the overlap of their radial profiles:

        P(L) ∝ Σ_{n, n' → L} c_n c_{n'} ⟨Π_m (a_m†)^{n'_m} Π_m a_m^{n_m}⟩ Γ((S_n + S_{n'})/2 + 1) / q^{(S_n + S_{n'})/2},
        c_n = multinomial(q; n) / Π_m (|l_m|!)^{n_m/2}.

    For two modes of equal |l| every partition has its own L and the same profile, and P(L) is ``multinomial(q; n)²``
    times the moment of the amplitudes (l = ±1: the squared-binomial comb). For modes of unequal |l| the norms of the
    profiles differ, and with three or more modes partitions of equal L interfere (u₀u₂ ∝ u₁²).

    ``ordering="wigner"`` (the default; the ensemble picture) averages the classical moments ``Π (α_m*)^{n'_m} α_m^{n_m}``
    over ``n_samples`` Wigner samples: symmetric order, with half a vacuum photon per mode, which is accurate for
    bright modes (n̄ ≫ q) only; an empty mode still takes a share. ``ordering="normal"`` uses the normally ordered
    moments of a lowest-order q-photon process, computed exactly for the Gaussian state (Wick's
    theorem: every partition of the operators into its means and its normally ordered pair contractions) with no
    sampling: a vacuum mode takes no share, and a coherent mode times squeezed vacuum gives ``n̄₁^{n₁}
    ⟨a†^{n₂}a^{n₂}⟩``."""
    if ordering not in ("wigner", "normal"):
        raise ValueError(f"ordering is 'wigner' or 'normal', not {ordering!r}")
    M = len(l_modes)
    if int(state.n_modes) != M:
        raise ValueError(f"the state has {int(state.n_modes)} modes and l_modes names {M} charges")
    charges = [int(l) for l in l_modes]
    if len(set(charges)) != M or any(c != l for c, l in zip(charges, l_modes)):
        raise ValueError(f"l_modes names the integer charges of distinct modes LG_(0,l), each once, not {list(l_modes)!r}")
    from itertools import product
    from math import lgamma, log
    partitions = [n for n in product(range(q + 1), repeat=M) if sum(n) == q]
    if ordering == "normal":
        moment = _normal_moment_function(state)
    else:
        rng = np.random.default_rng(0) if rng is None else rng
        xp = rng.multivariate_normal(state.mean, state.cov, size=int(n_samples))
        alphas = (xp[:, 0::2] + 1j * xp[:, 1::2]) / np.sqrt(2)
        samples = {n: np.prod(alphas ** np.array(n)[None, :], axis=1) for n in partitions}

        def moment(n, n_dagger):
            return np.mean(np.conj(samples[n_dagger]) * samples[n])
    groups: dict = {}
    for n in partitions:
        L = int(sum(nm * lm for nm, lm in zip(n, charges)))
        S = int(sum(nm * abs(lm) for nm, lm in zip(n, charges)))
        log_c = lgamma(q + 1) - sum(lgamma(nm + 1) for nm in n) - 0.5 * sum(nm * lgamma(abs(lm) + 1) for nm, lm in zip(n, charges))
        groups.setdefault(L, []).append((n, S, log_c))
    Ls = {}
    for L, members in groups.items():
        w = 0.0
        for n, S, log_c in members:
            for n2, S2, log_c2 in members:
                h = (S + S2) // 2                               # S ≡ L (mod 2) for both, so the sum is even
                w += np.exp(log_c + log_c2 + lgamma(h + 1) - h * log(q)) * complex(moment(n, n2))
        Ls[L] = max(float(np.real(w)), 0.0)
    tot = sum(Ls.values())
    Lvals = np.array(sorted(Ls))
    P = np.array([Ls[L] / tot for L in Lvals])
    mean = float((Lvals * P).sum())
    var = float((Lvals**2 * P).sum() - mean**2)
    return {"L": Lvals, "P": P, "mean_L": mean, "var_L": var, "q": int(q), "l_modes": list(l_modes),
            "ordering": ordering}


def _normal_moment_function(state: MultimodeGaussianState):
    """``(n, n') ↦ ⟨Π_m (a_m†)^{n'_m} Π_m a_m^{n_m}⟩`` of a Gaussian state (covariance of vacuum ½; n' = n when it is
    left out), exactly: Wick's theorem over the means α_m and the normally ordered contractions ⟨a_i†a_j⟩ − α_i*α_j and
    ⟨a_i a_j⟩ − α_iα_j (a loop hafnian), memoized over the counts of each operator."""
    from functools import lru_cache
    mu, V = np.asarray(state.mean, float), np.asarray(state.cov, float)
    alpha = (mu[0::2] + 1j * mu[1::2]) / np.sqrt(2)
    m = alpha.size
    Vxx, Vpp, Vxp, Vpx = V[0::2, 0::2], V[1::2, 1::2], V[0::2, 1::2], V[1::2, 0::2]
    Nc = 0.5 * (Vxx + Vpp + 1j * (Vxp - Vpx)) - 0.5 * np.eye(m)             # ⟨a_i† a_j⟩ − α_i* α_j
    Mc = 0.5 * (Vxx - Vpp + 1j * (Vxp + Vpx))                               # ⟨a_i a_j⟩ − α_i α_j

    @lru_cache(maxsize=None)
    def f(d: tuple, a: tuple) -> complex:
        for i in range(m):                                  # the first creation operator left in normal order
            if d[i]:
                d1 = d[:i] + (d[i] - 1,) + d[i + 1:]
                tot = np.conj(alpha[i]) * f(d1, a)
                for j in range(m):
                    if d1[j]:
                        tot += d1[j] * np.conj(Mc[i, j]) * f(d1[:j] + (d1[j] - 1,) + d1[j + 1:], a)
                    if a[j]:
                        tot += a[j] * Nc[i, j] * f(d1, a[:j] + (a[j] - 1,) + a[j + 1:])
                return complex(tot)
        for i in range(m):                                  # then the annihilation operators
            if a[i]:
                a1 = a[:i] + (a[i] - 1,) + a[i + 1:]
                tot = alpha[i] * f(d, a1)
                for j in range(m):
                    if a1[j]:
                        tot += a1[j] * Mc[i, j] * f(d, a1[:j] + (a1[j] - 1,) + a1[j + 1:])
                return complex(tot)
        return 1.0 + 0.0j

    return lambda n, n_dagger=None: f(tuple(int(v) for v in (n if n_dagger is None else n_dagger)), tuple(int(v) for v in n))


def coherent_vortex_state(alphas: Sequence[complex]) -> MultimodeGaussianState:
    n = len(alphas)
    st = MultimodeGaussianState.vacuum(n)
    return st.displace([complex(a) for a in alphas])


def vector_beam_stokes(state: MultimodeGaussianState) -> dict:
    """Stokes means and variances of a two-mode Gaussian state on the (H, l₊) and (V, l₋) modes: S₀ = n_H + n_V, S₁ =
    n_H − n_V, S₂ = a_H†a_V + h.c., S₃ = i(a_V†a_H − a_H†a_V) = 2 Im a_H†a_V (the convention of Korolkova et al., PRA
    65, 052306 (2002)); Gaussian moments (Isserlis)."""
    from ..gaussian_multimode.mixture import _gaussian_nn, gaussian_mode_moments
    mH, mV = state.reduced_single(0), state.reduced_single(1)
    nH, nV = gaussian_mode_moments(mH)["mean_n"], gaussian_mode_moments(mV)["mean_n"]
    varH, varV = gaussian_mode_moments(mH)["var_n"], gaussian_mode_moments(mV)["var_n"]
    nHnV = _gaussian_nn(state, 0, 1)
    covHV = nHnV - nH * nV
    mu, S = state.mean, state.cov
    # S2 = x_H x_V + p_H p_V ; S3 = x_H p_V − p_H x_V (quadrature forms)
    def e2(a, b):
        return S[a, b] + mu[a] * mu[b]
    S2 = e2(0, 2) + e2(1, 3)
    S3 = e2(0, 3) - e2(1, 2)
    return {"S0": float(nH + nV), "S1": float(nH - nV), "S2": float(S2), "S3": float(S3),
            "var_S0": float(varH + varV + 2 * covHV), "var_S1": float(varH + varV - 2 * covHV),
            "degree_of_polarization": float(np.sqrt((nH - nV) ** 2 + S2**2 + S3**2) / max(nH + nV, 1e-12)),
            "polarization_squeezed_S1": bool(varH + varV - 2 * covHV < nH + nV - 1e-9)}


def stokes_map(state: Optional[MultimodeGaussianState] = None, l_modes: Sequence[int] = (1, -1), *,
               kind: Optional[str] = None, extent: float = 2.0, n: int = 41, w0: float = 1.0) -> dict:
    """The local Stokes parameters across a vector beam, on a square grid of half-width ``extent`` (in units of the
    waist ``w0``) with ``n`` points per axis.

    * ``state``: a two-mode Gaussian state on the (H, l₊) and (V, l₋) modes of :func:`vector_beam_stokes`, whose
      transverse profiles are the Laguerre-Gauss modes LG₀,l₊ and LG₀,l₋ (:func:`lg_mode`). With
      c(x, y) = ⟨a_H†a_V⟩ u₊*(x, y) u₋(x, y): s₀ = n_H|u₊|² + n_V|u₋|², s₁ = n_H|u₊|² − n_V|u₋|², s₂ = 2 Re c,
      s₃ = 2 Im c, the densities of :func:`vector_beam_stokes`'s S₀…S₃ in its convention. They integrate to S₀ and
      S₁; S₂ and S₃ integrate to the state's values times the modes' overlap ∫u₊*u₋, which vanishes for l₊ ≠ l₋
      (a vector beam has no net S₂, S₃ however coherent its modes).
    * ``kind``: ``"radial"`` or ``"azimuthal"``, the classical cylindrical vector beam of
      :func:`~ultrafastq.structured_light.vector_beam_decomposition` at unit power: its circular components
      (σ, ℓ, weight, phase) on LG₀,ℓ with ê_σ = (ê_H + iσ ê_V)/√2.

    Returns the axes ``"x"`` and ``"y"`` (units of w0), the maps ``"s0"``…``"s3"`` (rows = y), the local orientation
    ``"psi"`` = ½ atan2(s₂, s₁) and ellipticity angle ``"chi"`` = ½ asin(s₃/√(s₁² + s₂² + s₃²)) of the polarized
    part, the degree of polarization ``"dop"`` (NaN where s₀ vanishes), and ``"integral"``, the grid's sums times the
    cell area for S₀…S₃."""
    if (state is None) == (kind is None):
        raise ValueError("stokes_map draws a state on the (H, l+), (V, l-) modes or a classical vector beam of kind "
                         "'radial' or 'azimuthal': give one of state= and kind=")
    ax = np.linspace(-float(extent), float(extent), int(n))
    X, Y = np.meshgrid(ax, ax)                            # rows = y
    R, PHI = np.hypot(X, Y), np.arctan2(Y, X)
    if state is not None:
        from ..gaussian_multimode.mixture import gaussian_mode_moments
        lp, lm = (int(v) for v in l_modes)
        up, um = lg_mode(R, PHI, 0, lp, w0), lg_mode(R, PHI, 0, lm, w0)
        nH = gaussian_mode_moments(state.reduced_single(0))["mean_n"]
        nV = gaussian_mode_moments(state.reduced_single(1))["mean_n"]
        mu, S = state.mean, state.cov
        re = 0.5 * ((S[0, 2] + mu[0] * mu[2]) + (S[1, 3] + mu[1] * mu[3]))      # Re⟨a_H†a_V⟩
        im = 0.5 * ((S[0, 3] + mu[0] * mu[3]) - (S[1, 2] + mu[1] * mu[2]))      # Im⟨a_H†a_V⟩
        c = (re + 1j * im) * np.conj(up) * um
        s0 = nH * np.abs(up) ** 2 + nV * np.abs(um) ** 2
        s1 = nH * np.abs(up) ** 2 - nV * np.abs(um) ** 2
        s2, s3 = 2.0 * c.real, 2.0 * c.imag
    else:
        from .selection_rules import vector_beam_decomposition
        comps = vector_beam_decomposition(kind)["components"]
        EH = np.zeros_like(X, dtype=complex)
        EV = np.zeros_like(X, dtype=complex)
        for comp in comps:
            amp = np.sqrt(comp["weight"]) * np.exp(1j * comp["phase"]) * lg_mode(R, PHI, 0, int(comp["l"]), w0)
            EH += amp / np.sqrt(2.0)
            EV += 1j * comp["sigma"] * amp / np.sqrt(2.0)
        c = np.conj(EH) * EV
        s0 = np.abs(EH) ** 2 + np.abs(EV) ** 2
        s1 = np.abs(EH) ** 2 - np.abs(EV) ** 2
        s2, s3 = 2.0 * c.real, 2.0 * c.imag
    pol = np.sqrt(s1**2 + s2**2 + s3**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        dop = np.where(s0 > 1e-300, pol / s0, np.nan)
        chi = 0.5 * np.arcsin(np.clip(np.where(pol > 1e-300, s3 / pol, 0.0), -1.0, 1.0))
    psi = 0.5 * np.arctan2(s2, s1)
    dA = float((ax[1] - ax[0]) ** 2) if ax.size > 1 else 0.0
    return {"x": ax, "y": ax, "s0": s0, "s1": s1, "s2": s2, "s3": s3, "psi": psi, "chi": chi, "dop": dop,
            "integral": {k: float(v.sum() * dA) for k, v in (("S0", s0), ("S1", s1), ("S2", s2), ("S3", s3))},
            "l_modes": tuple(int(v) for v in l_modes) if state is not None else None, "kind": kind, "w0": float(w0)}


def spin_orbit_entanglement(state: MultimodeGaussianState) -> dict:
    """Log-negativity between the (H,l₊) and (V,l₋) modes: entanglement of
    polarization with orbital angular momentum for a Gaussian vector beam;
    the classical nonseparability of the vector beam is the concurrence of
    its mean field √n_H ê_H u₊ + √n_V ê_V u₋ between polarization and
    spatial mode, 2√(n_H n_V)/(n_H + n_V): 1 for a balanced beam, 0 for one
    mode alone."""
    en = float(state.log_negativity([0]))
    from ..gaussian_multimode.mixture import gaussian_mode_moments
    nH = gaussian_mode_moments(state.reduced_single(0))["mean_n"]
    nV = gaussian_mode_moments(state.reduced_single(1))["mean_n"]
    tot = nH + nV
    classical = float(2.0 * np.sqrt(max(nH, 0.0) * max(nV, 0.0)) / tot) if tot > 0 else 0.0
    return {"log_negativity": en, "quantum_entangled": bool(en > 1e-9), "classical_nonseparability": classical}
