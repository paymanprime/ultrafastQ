# SPDX-License-Identifier: MIT
"""Quantum-path selection in high-harmonic generation driven by squeezed light (Wang, Yang, Cui, He, Ou, Jin, Liao,
Lan & Lu, Phys. Rev. A 112, 043119 (2025); arXiv:2509.20876).

In the reference's quantum-optical strong-field approximation the harmonic dipole under a squeezed coherent state is
the coherent average z(t) = ∫ P(α) z_α(t) d²α of the coherent-state dipoles (its Eq. 15), weighted by the marginal of
the positive-P representation P(α, β*) = (1/4π) e^{−|α−β|²/4} Q((α+β)/2).  Integrating β out of the Gaussian Q of a
squeezed coherent state gives independent Gaussians along the two quadratures,

    σ_r² = (3 + e^{−2r})/4,        σ_i² = (3 + e^{2r})/4        (reference Eq. 18, normalization 2e^{r}/π√(3+10e^{2r}+3e^{4r})),

with the field E_α(t) ∝ α_r cos ωt + α_i sin ωt and the mean amplitude along α_i: r > 0 spreads the amplitude
(phase-squeezed light) and r < 0 the phase (amplitude-squeezed light).  Because the average is taken over complex
amplitudes, a quantum path whose phase varies strongly across the field distribution is washed out.

Here each path's contribution is the quantum-orbit (simple-man) amplitude of harmonic Ω for field amplitude |α| and
carrier phase θ = arg(α_r + iα_i): the phase Ω t_r − ∫_{t_i}^{t_r}[v²/2 + I_p]dt from the universal return curves of
the three-step model, and a magnitude from the tunnelling rate at birth and wave-packet spreading.  Two results
follow and are kept distinct.  (i) Spreading the amplitude dephases the long path far more than the short one, whose
intensity-dependent phase is several times smaller: phase-squeezed light selects the short path, as the reference
finds.  (ii) Spreading the carrier phase multiplies every path at harmonic q by the same factor e^{iqθ} — a time shift
of the whole field — so it cannot select a path by itself; the second-order increase of |α| that accompanies a phase
spread, and the field dependence of the tunnelling weights, change the balance by about one per cent.  The reference's
selection of the long path by amplitude-squeezed light is therefore not obtained in this model; see
:func:`phase_jitter_is_path_blind` and :func:`phase_and_amplitude_spread_coherence`."""

from __future__ import annotations

import numpy as np

AU_INTENSITY_W_CM2 = 3.50944758e16


# ------------------------------------------------------------------ the field distribution of the reference

def p_marginal_widths(r: float) -> dict:
    """Standard deviations of the marginal P(α) along α_r and α_i for squeezing parameter r (reference Eq. 18)."""
    r = float(r)
    return {"sigma_r": float(np.sqrt((3 + np.exp(-2 * r)) / 4)), "sigma_i": float(np.sqrt((3 + np.exp(2 * r)) / 4)),
            "normalization": float(2 * np.exp(r) / (np.pi * np.sqrt(3 + 10 * np.exp(2 * r) + 3 * np.exp(4 * r))))}


def p_marginal_numerical(r: float, alpha_r: float, alpha_i: float, *, alpha0: complex = 11.5j, n: int = 161) -> float:
    """∫ P(α, β*) d²β by quadrature over β, with P(α, β*) = (1/4π) e^{−|α−β|²/4} Q((α+β)/2) and the Husimi function of
    the squeezed coherent state (reference Eqs. 16–17): the independent check of the closed form."""
    r = float(r)
    b = np.linspace(-12, 12, int(n))
    br, bi = np.meshgrid(b + alpha0.real, b + alpha0.imag, indexing="ij")
    gr, gi = (alpha_r + br) / 2, (alpha_i + bi) / 2
    Q = np.exp(-2 * (gi - alpha0.imag) ** 2 / (1 + np.exp(2 * r)) - 2 * (gr - alpha0.real) ** 2 / (1 + np.exp(-2 * r))) / (np.pi * np.cosh(r))
    P = np.exp(-((alpha_r - br) ** 2 + (alpha_i - bi) ** 2) / 4) * Q / (4 * np.pi)
    db = b[1] - b[0]
    return float(np.sum(P) * db * db)


def p_marginal(r: float, alpha_r, alpha_i, *, alpha0: complex = 11.5j):
    w = p_marginal_widths(r)
    return w["normalization"] * np.exp(-2 * (np.asarray(alpha_i) - alpha0.imag) ** 2 / (3 + np.exp(2 * r))
                                       - 2 * (np.asarray(alpha_r) - alpha0.real) ** 2 / (3 + np.exp(-2 * r)))


# ------------------------------------------------------------------ quantum orbits of the three-step model

def _universal_returns(n: int = 20001) -> dict:
    """Return energy e(φ) in units of U_p, flight time ωτ(φ) and kinetic action (in units of U_p/ω) for birth phases
    φ ∈ (0, π/2) of the field cos(ωt), electrons born at rest (first return)."""
    from scipy.optimize import brentq
    phis = np.linspace(1e-3, np.pi / 2 - 1e-3, int(n) // 20)

    def x(u, p):                                            # dimensionless position, field cos
        return np.cos(u) - np.cos(p) + np.sin(p) * (u - p)

    E, W, K = [], [], []
    for p in phis:
        us = np.linspace(p + 1e-6, p + 2 * np.pi, 4001)
        xs = x(us, p)
        k = np.where(np.sign(xs[1:]) != np.sign(xs[:-1]))[0]
        if k.size == 0:
            E.append(np.nan); W.append(np.nan); K.append(np.nan)  # noqa: E702
            continue
        u = brentq(x, us[k[0]], us[k[0] + 1], args=(p,))
        v = np.sin(u) - np.sin(p)                            # v in units of E0/ω
        uu = np.linspace(p, u, 801)
        vv = np.sin(uu) - np.sin(p)
        E.append(2.0 * v**2)                                 # (E0/ω)² v²/2 = U_p · 2v²
        W.append(u - p)
        K.append(np.trapezoid(2.0 * vv**2, uu))             # ∫ v²/2 dt in units of U_p/ω
    return {"phi": phis, "energy": np.array(E), "flight": np.array(W), "action": np.array(K)}


_RET = None


def _returns() -> dict:
    global _RET
    if _RET is None:
        _RET = _universal_returns()
    return _RET


def path_amplitudes(omega_q: float, E0: float, omega: float, ip: float, carrier_phase: float = 0.0) -> dict:
    """Complex short- and long-path amplitudes of the harmonic of photon energy omega_q for a field of amplitude E0 and
    carrier phase θ (field E0 cos(ωt − θ)): phase Ω t_r − Ip τ − (U_p/ω)s(φ) + Ωθ/ω and magnitude
    √w(E0 cos φ) τ^{−3/2} with the tunnelling rate w ∝ exp(−2κ³/3|E|)."""
    ret = _returns()
    up = E0**2 / (4 * omega**2)
    target = (omega_q - ip) / up
    e, phi = ret["energy"], ret["phi"]
    ok = np.isfinite(e)
    e, phi, fl, ac = e[ok], phi[ok], ret["flight"][ok], ret["action"][ok]
    kmax = int(np.argmax(e))
    if target <= 0 or target >= e[kmax]:
        return {"short": 0.0 + 0.0j, "long": 0.0 + 0.0j, "above_cutoff": target >= e[kmax] if target > 0 else False}
    out = {}
    kappa3 = (2 * ip) ** 1.5
    # long trajectories are born before the cutoff phase, short ones after it
    for name, sl in (("long", slice(0, kmax + 1)), ("short", slice(kmax, None))):
        ee, pp, ff, aa = e[sl], phi[sl], fl[sl], ac[sl]
        order = np.argsort(ee)
        p_n = float(np.interp(target, ee[order], pp[order]))
        f_n = float(np.interp(target, ee[order], ff[order]))
        a_n = float(np.interp(target, ee[order], aa[order]))
        tau = f_n / omega
        t_r = (p_n + f_n) / omega
        phase = omega_q * t_r - ip * tau - up / omega * a_n + omega_q * carrier_phase / omega
        field = abs(E0 * np.cos(p_n))
        mag = np.exp(-kappa3 / (3 * max(field, 1e-12))) * tau ** (-1.5)
        out[name] = complex(mag * np.exp(1j * phase))
    out["above_cutoff"] = False
    return out


def intensity_phase_coefficients(order: int, *, wavelength_nm: float = 1600.0, intensity_w_cm2: float = 1e14,
                                 ip: float = 0.5, step: float = 1e-3) -> dict:
    """dΦ_n/d ln I for the short and long paths of harmonic q — the intensity-dependent phase that decides which path an
    amplitude spread washes out."""
    omega = 45.56335 / float(wavelength_nm)
    E0 = np.sqrt(float(intensity_w_cm2) / AU_INTENSITY_W_CM2)
    lo = path_amplitudes(order * omega, E0 * np.sqrt(1 - step), omega, ip)
    hi = path_amplitudes(order * omega, E0 * np.sqrt(1 + step), omega, ip)
    return {n: float(np.angle(hi[n] / lo[n]) / (2 * step)) for n in ("short", "long")}


def amplitude_spread_coherence(order: int, relative_intensity_spread: float, *, wavelength_nm: float = 1600.0,
                               intensity_w_cm2: float = 1e14, ip: float = 0.5, n_grid: int = 6001) -> dict:
    """Coherence |⟨d_n⟩|/⟨|d_n|⟩ of each path when the field amplitude (not its phase) is spread with a Gaussian of the
    given relative intensity width, on a grid fine enough to resolve the path phases."""
    omega = 45.56335 / float(wavelength_nm)
    E0 = np.sqrt(float(intensity_w_cm2) / AU_INTENSITY_W_CM2)
    s = 0.5 * float(relative_intensity_spread)                 # field spread = half the intensity spread
    u = np.linspace(-6, 6, int(n_grid))
    w = np.exp(-u**2 / 2)
    num = {"short": 0.0 + 0.0j, "long": 0.0 + 0.0j}
    mag = {"short": 0.0, "long": 0.0}
    for uu, ww in zip(u, w):
        pa = path_amplitudes(order * omega, E0 * (1 + s * uu), omega, ip)
        for n in num:
            num[n] += ww * pa[n]
            mag[n] += ww * abs(pa[n])
    c = {n: float(abs(num[n]) / max(mag[n], 1e-300)) for n in num}
    return {"coherence": c, "long_over_short": c["long"] / max(c["short"], 1e-300)}


def squeezed_quadrature_spreads(r: float, *, alpha0: complex = 11.5j) -> dict:
    """Relative intensity spread (from σ_i) and carrier-phase spread (from σ_r) of the reference's marginal P(α)."""
    w = p_marginal_widths(r)
    return {"relative_intensity": float(2 * w["sigma_i"] / abs(alpha0)), "phase": float(w["sigma_r"] / abs(alpha0))}


def phase_jitter_factor(order: int, spread: float) -> float:
    """The characteristic function of a Gaussian carrier-phase spread at harmonic q, exp(−q²σ²/2): the factor by which
    such a spread multiplies every path."""
    return float(np.exp(-(int(order) * float(spread)) ** 2 / 2))


def phase_jitter_is_path_blind(order: int, spread: float = 0.1, *, wavelength_nm: float = 1600.0,
                               intensity_w_cm2: float = 1e14, ip: float = 0.5, n_nodes: int = 41) -> dict:
    """Average the two paths over a Gaussian carrier-phase spread at fixed |α|: both are multiplied by the same factor
    ⟨e^{iqθ}⟩ = e^{−q²σ²/2}, so the ratio of their coherences is one — a pure phase spread selects no path."""
    omega = 45.56335 / float(wavelength_nm)
    E0 = np.sqrt(float(intensity_w_cm2) / AU_INTENSITY_W_CM2)
    x, wx = np.polynomial.hermite_e.hermegauss(int(n_nodes))
    wx = wx / wx.sum()
    num = {"short": 0.0 + 0.0j, "long": 0.0 + 0.0j}
    for xx, ww in zip(x, wx):
        pa = path_amplitudes(order * omega, E0, omega, ip, spread * xx)
        for n in num:
            num[n] += ww * pa[n]
    ref = path_amplitudes(order * omega, E0, omega, ip, 0.0)
    c = {n: float(abs(num[n]) / abs(ref[n])) for n in num}
    return {"coherence": c, "expected": float(np.exp(-(order * spread) ** 2 / 2)), "ratio": c["long"] / c["short"]}


__all__ = ["amplitude_spread_coherence", "phase_and_amplitude_spread_coherence", "phase_jitter_factor", "intensity_phase_coefficients", "p_marginal", "p_marginal_numerical",
           "p_marginal_widths", "path_amplitudes", "phase_jitter_is_path_blind", "squeezed_quadrature_spreads"]


def phase_and_amplitude_spread_coherence(order: int, phase_spread: float, *, wavelength_nm: float = 1600.0,
                                         intensity_w_cm2: float = 1e14, ip: float = 0.5, n_nodes: int = 161) -> dict:
    """Coherence of each path when only the component in quadrature with the mean field is spread (α_r with σ): the
    carrier phase moves by θ = arctan(α_r/|α₀|) and the amplitude rises to √(|α₀|² + α_r²) — the fluctuation of
    amplitude-squeezed light, including the second-order amplitude change that accompanies it."""
    omega = 45.56335 / float(wavelength_nm)
    E0 = np.sqrt(float(intensity_w_cm2) / AU_INTENSITY_W_CM2)
    x = np.linspace(-6, 6, int(n_nodes))
    wx = np.exp(-x**2 / 2)
    num = {"short": 0.0 + 0.0j, "long": 0.0 + 0.0j}
    mag = {"short": 0.0, "long": 0.0}
    for xx, ww in zip(x, wx):
        t = float(phase_spread) * xx                                       # α_r/|α₀|
        pa = path_amplitudes(order * omega, E0 * np.sqrt(1 + t * t), omega, ip, np.arctan(t))
        for n in num:
            num[n] += ww * pa[n]
            mag[n] += ww * abs(pa[n])
    c = {n: float(abs(num[n]) / max(mag[n], 1e-300)) for n in num}
    return {"coherence": c, "long_over_short": c["long"] / max(c["short"], 1e-300)}
