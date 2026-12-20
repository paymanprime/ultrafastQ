# SPDX-License-Identifier: MIT
"""Fluctuation-operator HHG: harmonic spectra and photon statistics from
the dipole-correlation operator of a quantum driver written as mean field
plus fluctuation.

The emitted spectrum of harmonic q is the expectation of the dipole
correlation, ``S_q = ⟨d̂_q† d̂_q⟩``, over the driver state.  Writing the
driver field as ``E₀(1 + δq) cos(ωt + δp)`` with quadrature fluctuation
operators ``δq, δp`` (relative amplitude and phase, ``δq = δx/√(2n̄)``,
``δp = δp̂/√(2n̄)`` in vacuum units, ``n̄ = |ᾱ|²`` the photon number of the
mean field), the harmonic amplitude expands as
``α_q = ᾱ_q + α_i δ_i + ½ α_ij δ_i δ_j + …`` with response derivatives
obtained from the medium (finite differences of the SFA amplitude in the
driver's amplitude and phase), and the spectrum is a sum of symmetrically
ordered moments of the fluctuation operators.  For a Gaussian driver all
moments follow from the covariance ``C`` (Wick).  To first order in ``C``,

  ``S_q = |ᾱ_q|² + Re(ᾱ_q* Σ α_ij C_ij) + Σ α_i α_j* C_ij``

— the mean-field part with its vacuum-induced shift and the linear
fluctuation part (which for a coherent driver is the vacuum contribution
of order 1/n̄).  This is what the expansion returns as the spectrum: it is
complete to first order in the covariance.  The second order has three
terms, of which the amplitude cut at second derivatives gives one,

  ``¼ Σ α_ij α_kl* (C_ij C_kl + C_ik C_jl + C_il C_jk)``     (the mean of ``|½ α_ij δ_i δ_j|²``),

while ``Re(α_i* α_jkl) C_ij C_kl`` and ``¼ Re(ᾱ* α_ijkl) C_ij C_kl`` need the
third and fourth derivatives.  The first is therefore reported as an
estimate of the neglected order, not added to the spectrum, and the
validity verdict compares it with the spectrum.  (A pure phase
fluctuation shows why: it multiplies ``α_q`` by a phase and leaves the
yield unchanged, which the first order reproduces exactly, whereas the
single second-order term alone would add ``¾ q⁴ Var(δp)²``.)  The
linearized Gaussian fluctuation of the harmonic amplitudes also gives the
intra- and inter-harmonic intensity correlations ``g⁽²⁾(q,q′)`` and the
harmonic–driver correlation.

Routes: ``"gaussian_expansion"`` (this operator expansion, with the
symmetric (Wigner) covariance of the driver, which is why a coherent
driver carries a vacuum term), ``"ensemble"`` (the Husimi
sampling of :mod:`ultrafastq.experiment`, anti-normally ordered) and the
comparison :func:`ordering_comparison`: for a squeezed vacuum the exact
``g⁽²⁾ = 3 + 1/n̄`` against the Husimi ``(3n̄ + 2)/(n̄ + 1)``.  The
expansion is valid for fluctuations small on the scale of the response
nonlinearity (checked by the estimate of the neglected order against the
spectrum), which excludes zero-mean bright squeezed vacuum; the
ensemble route remains the tool there, for traced observables only
(Liu, Zhang, Wang, Yuan, Phys. Rev. Research 8, 023326 (2026)).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _harmonic_amplitudes(medium, E: float, phi: float, omega: float, orders: Sequence[int], t_total: float, coupling: float, medium_kwargs: dict) -> np.ndarray:
    def fn(t):
        return E * np.sin(np.pi * np.clip(t / t_total, 0, 1)) ** 2 * np.cos(omega * t + phi)
    kw = dict(medium_kwargs)
    kw["field_fn"] = fn
    out = medium.response(float(E), omega, **kw)
    om = np.asarray(orders, float) * omega
    return 1j * coupling * np.array([np.trapezoid(out["dipole"] * np.exp(-1j * w * out["t"]), out["t"]) for w in om])


def response_derivatives(medium, E0: float, omega: float, orders: Sequence[int], coupling: float = 1.0, n_cycles: float = 6.0,
                         pts_per_cycle: int = 100, rel_step: float = 5e-3, phase_step: float = 5e-3, **medium_kwargs) -> dict:
    """Harmonic amplitudes ᾱ_q and their first and second derivatives with
    respect to the relative amplitude δq (E → E₀(1+δq)) and the phase δp
    of the driver, by central differences."""
    T = 2 * np.pi / omega
    t_total = n_cycles * T
    kw = {"n_cycles": n_cycles, "pts_per_cycle": pts_per_cycle, **medium_kwargs}
    def f(dq, dp):
        return _harmonic_amplitudes(medium, E0 * (1 + dq), dp, omega, orders, t_total, coupling, kw)
    # the derivative engine's fixed two-variable stencil (theory.expansion.central_2d), bit-identical to in-line
    # differences
    from ..theory.expansion import central_2d
    a0, d1, d2 = central_2d(f, rel_step, phase_step)
    return {"orders": [int(q) for q in orders], "alpha0": a0, "d1": d1, "d2": d2, "E0": E0, "omega": omega, "coupling": coupling}


def driver_covariance(state, nbar: Optional[float] = None) -> dict:
    """Covariance of the relative amplitude and phase fluctuations (δq, δp)
    of a bright Gaussian driver from its symmetric (Wigner) quadrature
    covariance (vacuum variance ½) and the photon number of its mean field:
    C = R Σ_quad Rᵀ/(2 n̄) in the frame of the mean amplitude, n̄ = |ᾱ|².

    The field is E₀(1 + δq) cos(ωt + δp) with E₀ the mean amplitude, so the quadrature fluctuations are referred to
    the coherent photon number |ᾱ|² = |mean|²/2 and not to the total one (which also counts the photons of the
    noise, sinh²r for a squeezed state).  ``nbar`` overrides it (the photon number of the mean field when the state
    carries no mean, as for a bare covariance matrix).  The expansion is around a mean field: a state whose mean does
    not exceed its noise (|ᾱ|² ≤ λ_max(Σ)/2, a zero-mean squeezed vacuum in particular) raises ``ValueError``.
    Returns ``C``, ``nbar`` (the normalization |ᾱ|²), ``nbar_total`` and ``theta``."""
    cov = np.asarray(state.cov, float)[:2, :2] if hasattr(state, "cov") else np.asarray(state, float)
    mean = np.asarray(getattr(state, "mean", [0.0, 0.0]), float)[:2]
    n = float(nbar) if nbar is not None else float(0.5 * (mean @ mean))
    noise = float(np.max(np.linalg.eigvalsh(0.5 * (cov + cov.T))))
    if n <= 0 or 2.0 * n <= noise:
        raise ValueError("the expansion is around a mean field: this driver's mean amplitude does not exceed its "
                         f"quadrature noise (|alpha|^2 = {n:g}, largest quadrature variance {noise:g}); use the "
                         "ensemble route for a zero-mean driver such as bright squeezed vacuum")
    theta = np.arctan2(mean[1], mean[0]) if mean @ mean > 0 else 0.0
    R = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    C = R @ cov @ R.T / (2.0 * n)                     # δq along the mean amplitude, δp transverse
    return {"C": C, "nbar": n, "nbar_total": float(n + 0.5 * np.trace(cov) - 0.5), "theta": theta}


def hhg_spectrum_fluctuation(deriv: dict, C: np.ndarray) -> dict:
    """Spectrum from the operator expansion for a Gaussian driver with
    fluctuation covariance ``C`` (2×2, relative amplitude and phase), complete to first order in ``C``.

    With α = α₀ + α_i δ_i + ½ α_ij δ_i δ_j + … and δ ~ N(0, C) (Wick's theorem):

    * ``"mean_field_part"``: |α₀|² + Re(α₀* α_ij C_ij), the mean field with its fluctuation-induced shift;
    * ``"fluctuation_linear"``: α_i α_j* C_ij;
    * ``"spectrum"``: their sum, every term of first order in ``C``;
    * ``"fluctuation_quadratic"``: ¼ α_ij α_kl* (C_ij C_kl + C_ik C_jl + C_il C_jk), the mean of |½ α_ij δ_i δ_j|².
      It is one of the three terms of order C²; the other two need the third and fourth derivatives of the response,
      which ``deriv`` does not hold.  It is not added to the spectrum: it is the estimate of the neglected order
      (also under ``"neglected_order_estimate"``).  For an amplitude that is exactly quadratic in δ the sum
      ``spectrum + fluctuation_quadratic`` is the exact Gaussian average.
    * ``"expansion_ratio"``: the largest ratio over the orders of that estimate to the spectrum, and ``"valid"``:
      whether it is below 0.3, beyond which the second order is no longer a correction.  The estimate has the size of
      the neglected terms, not their value: it is no bound on the error."""
    a0, d1, d2 = deriv["alpha0"], deriv["d1"], deriv["d2"]
    C = np.asarray(C, float)
    shift = np.einsum("ijq,ij->q", d2, C)                                     # α_ij C_ij
    mean_part = np.abs(a0) ** 2 + np.real(np.conj(a0) * shift)
    lin = np.real(np.einsum("iq,jq,ij->q", d1, np.conj(d1), C))
    quad = 0.25 * (np.abs(shift) ** 2 + np.real(np.einsum("ijq,klq,ik,jl->q", d2, np.conj(d2), C, C)
                                                + np.einsum("ijq,klq,il,jk->q", d2, np.conj(d2), C, C)))
    total = mean_part + lin
    ratio = float(np.max(quad / np.maximum(np.abs(total), 1e-300)))
    return {"orders": deriv["orders"], "spectrum": total, "mean_field_part": mean_part, "fluctuation_linear": lin,
            "fluctuation_quadratic": quad, "neglected_order_estimate": quad, "coherent_only": np.abs(a0) ** 2,
            "expansion_ratio": ratio, "valid": bool(ratio < 0.3), "order": 1}


def harmonic_correlations(deriv: dict, C: np.ndarray, n_samples: int = 200000, rng: Optional[np.random.Generator] = None,
                          method: str = "exact") -> dict:
    """Intra- and inter-harmonic intensity correlations g⁽²⁾(q,q′) and the
    harmonic–driver intensity correlation from the linearized Gaussian
    fluctuation of the harmonic amplitudes (α_q = ᾱ_q + α_i δ_i).

    ``method="exact"`` (default) is a view of :class:`ultrafastq.qhhg.harmonic_state.HarmonicState`: the linearized
    amplitudes with Gaussian δ have a Gaussian P function, whose normally ordered moments give g⁽²⁾ in closed form.
    ``method="sampled"`` keeps the Monte Carlo estimate (``n_samples`` draws of δ)."""
    if method == "exact":
        from .harmonic_state import HarmonicState
        hs = HarmonicState.from_linearized(deriv, C, include_driver=True)
        g2 = hs.g2_matrix()
        return {"orders": deriv["orders"], "g2_matrix": g2[1:, 1:], "g2_intra": np.diag(g2)[1:].copy(), "g2_harmonic_driver": g2[0, 1:].copy(),
                "method": "exact"}
    if method != "sampled":
        raise ValueError("method must be 'exact' or 'sampled'")
    rng = np.random.default_rng(0) if rng is None else rng
    a0, d1 = deriv["alpha0"], deriv["d1"]
    delta = rng.multivariate_normal(np.zeros(2), np.asarray(C, float), size=n_samples)          # (n, 2)
    amp = a0[None, :] + delta @ d1                                                             # (n, n_orders)
    I = np.abs(amp) ** 2
    Id = (1 + delta[:, 0]) ** 2                                                                 # driver intensity
    m1 = I.mean(axis=0)
    m2 = (I[:, :, None] * I[:, None, :]).mean(axis=0)
    g2 = m2 / np.outer(m1, m1)
    gd = (I * Id[:, None]).mean(axis=0) / (m1 * Id.mean())
    return {"orders": deriv["orders"], "g2_matrix": g2, "g2_intra": np.diag(g2), "g2_harmonic_driver": gd, "method": "sampled"}


def inheritance_closed_form(deriv: dict, variance: float) -> np.ndarray:
    """Exact intra-harmonic g⁽²⁾ of the linearized amplitude α_q = ᾱ_q + α_q′ δq
    with Gaussian amplitude fluctuations of variance V (Isserlis): with
    a = |ᾱ|², b = 2 Re(ᾱ* α′), c = |α′|²,
    ``g⁽²⁾ = [a² + (b² + 2ac) V + 3c² V²] / (a + cV)²`` (its leading term is
    1 + (2p)² V with the amplitude exponent p)."""
    a = np.abs(deriv["alpha0"]) ** 2
    b = 2 * np.real(np.conj(deriv["alpha0"]) * deriv["d1"][0])
    c = np.abs(deriv["d1"][0]) ** 2
    V = float(variance)
    return (a**2 + (b**2 + 2 * a * c) * V + 3 * c**2 * V**2) / (a + c * V) ** 2


def ordering_comparison(nbar: float, kind: str = "squeezed_vacuum") -> dict:
    """Exact (normally ordered) versus Husimi (anti-normally ordered) driver
    intensity correlation: squeezed vacuum ``3 + 1/n̄`` against
    ``(3n̄ + 2)/(n̄ + 1)``; thermal ``2`` against ``2`` (positive P function,
    no discrepancy at the level of g⁽²⁾ beyond the vacuum term)."""
    n = float(nbar)
    if kind == "squeezed_vacuum":
        return {"g2_exact": 3.0 + 1.0 / n, "g2_husimi": (3 * n + 2) / (n + 1), "difference": 3.0 + 1.0 / n - (3 * n + 2) / (n + 1), "nbar": n}
    if kind == "thermal":   # positive P function: the Husimi moment ratio ⟨a a a† a†⟩/⟨a a†⟩² = (2n̄²+4n̄+2)/(n̄+1)² = 2
        return {"g2_exact": 2.0, "g2_husimi": 2.0, "difference": 0.0, "nbar": n}
    raise ValueError("kind must be 'squeezed_vacuum' or 'thermal'")


def fluctuation_hhg(medium, driver_state, omega: float, orders: Sequence[int], nbar: Optional[float] = None, route: str = "gaussian_expansion",
                    coupling: float = 1.0, n_samples: int = 16, **kw) -> dict:
    """Harmonic spectrum of a Gaussian driver by the operator expansion
    (``route="gaussian_expansion"``) or by Husimi sampling
    (``route="ensemble"``); both return the same keys for comparison."""
    E0 = kw.pop("E0")
    if route == "gaussian_expansion":
        cov = driver_covariance(driver_state, nbar)
        d = response_derivatives(medium, E0, omega, orders, coupling=coupling, **kw)
        s = hhg_spectrum_fluctuation(d, cov["C"])
        corr = harmonic_correlations(d, cov["C"])
        return {**s, "g2_intra": corr["g2_intra"], "g2_matrix": corr["g2_matrix"], "g2_harmonic_driver": corr["g2_harmonic_driver"],
                "nbar": cov["nbar"], "C": cov["C"], "route": route,
                "scope": ("operator expansion complete to first order in the driver's symmetric (Wigner) covariance; the "
                          "squared second-order amplitude estimates the neglected order (expansion_ratio, valid below "
                          "0.3); bright drivers with a mean field; no propagation")}
    if route == "fock_exact":
        from .fock_sfa import driver_fock_vector, fock_sfa_state
        nbar = float(kw.pop("nbar", 25.0))
        n_max = int(kw.pop("n_max", 140))
        kind = kw.pop("driver_kind", "coherent")
        d = response_derivatives(medium, E0, omega, orders, coupling=1.0, **{k: v for k, v in kw.items() if k in ("n_cycles", "pts_per_cycle")})
        drv = driver_fock_vector(kind, nbar, n_max)
        states = [fock_sfa_state(d, drv, i, coupling=coupling) for i in range(len(list(orders)))]
        return {"orders": [int(q) for q in orders], "spectrum": np.array([s["photons"] for s in states]),
                "g2_intra": np.array([1.0 + s["mandel_q"] / max(s["photons"], 1e-300) for s in states]),
                "mandel_q": np.array([s["mandel_q"] for s in states]),
                "mutual_information_bits": np.array([s["mutual_information_bits"] for s in states]),
                "truncation_residual": float(max(s["truncation_residual"] for s in states)),
                "states": states, "route": route, "nbar": nbar,
                "scope": ("exact conditional-displacement solution in a truncated Fock space; traced observables and the "
                          "joint driver-harmonic distribution, no driver depletion")}
    if route == "ensemble":
        cov = driver_covariance(driver_state, nbar)
        C = cov["C"]
        rng = np.random.default_rng(0)
        T = 2 * np.pi / omega
        t_total = kw.get("n_cycles", 6.0) * T
        kw2 = {"n_cycles": kw.get("n_cycles", 6.0), "pts_per_cycle": kw.get("pts_per_cycle", 100)}
        # Husimi widths: anti-normal ordering adds half a vacuum unit to each quadrature
        Ch = C + 0.5 / (2.0 * cov["nbar"]) * np.eye(2)
        deltas = rng.multivariate_normal(np.zeros(2), Ch, size=n_samples)
        amps = np.array([_harmonic_amplitudes(medium, E0 * (1 + dq), dp, omega, orders, t_total, coupling, kw2) for dq, dp in deltas])
        I = np.abs(amps) ** 2
        return {"orders": [int(q) for q in orders], "spectrum": I.mean(axis=0), "mean_field_part": np.abs(amps.mean(axis=0)) ** 2,
                "g2_intra": (I**2).mean(axis=0) / I.mean(axis=0) ** 2, "nbar": cov["nbar"], "C": C, "route": route, "n_samples": n_samples,
                "scope": "Husimi sampling of the driver's relative amplitude and phase (anti-normally ordered); traced observables only"}
    raise ValueError("route must be 'gaussian_expansion', 'ensemble' or 'fock_exact'")
