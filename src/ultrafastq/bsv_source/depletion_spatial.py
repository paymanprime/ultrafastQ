# SPDX-License-Identifier: MIT
"""Stochastic pump depletion and the transverse modes of a high-gain PDC source.

**Pump depletion, shot by shot** (:func:`depleted_pdc_shots`).  In degenerate high-gain PDC the Schmidt modes k are
single-mode squeezers of rates gamma_k sharing one pump.  In the truncated Wigner representation (classical equations,
vacuum noise in the initial quadratures, exact for the undepleted, quadratic problem and a large-photon-number
approximation otherwise) the amplified and de-amplified quadratures of mode k obey

    dx_k/dz = gamma_k rho(z) x_k,    dp_k/dz = -gamma_k rho(z) p_k,    rho = A_p(z)/A_p(0),

and each pair of signal photons takes one pump photon, N_p(z) = N_p(0) - (1/2) sum_k N_k(z) with
N_k = (x_k^2 + p_k^2 - 1)/2 (the symmetric-order photon number).  With tau(z) = int_0^z rho the modes are known in
closed form, x_k = x_k(0) e^{gamma_k tau}, p_k = p_k(0) e^{-gamma_k tau}, and every shot reduces to one equation,

    dtau/dz = rho = sqrt(1 - sum_k N_k(tau) / (2 N_p(0))),

integrated from 0 to L.  The photon budget is exact in every shot by construction.  Undepleted (N_p(0) -> infinity)
the mean photon number of mode k is sinh^2(gamma_k L) exactly; depleted, the strongest shots stop growing when the pump
runs out, which shortens the tail of the photon-number distribution and lowers g2 below its undepleted value (the
saturation that ``statistics.saturate`` models with a stated scale, here derived from the pump).

**The transverse modes** (:func:`spatial_jsa`, :func:`spatial_schmidt`).  The two-photon amplitude of collinear
degenerate PDC in the transverse wave vectors (Law and Eberly, Phys. Rev. Lett. 92, 127903 (2004)) is

    psi(q_s, q_i) = exp(-|q_s + q_i|^2 w_p^2 / 4) sinc(L |q_s - q_i|^2 / (4 k_p)),

with the pump's waist w_p (its transverse profile) and the crystal length L.  It is invariant under a common rotation,
so it splits into orbital-angular-momentum sectors l, psi = sum_l c_l(q_s, q_i) e^{i l (phi_s - phi_i)} / (2 pi),
and the Schmidt decomposition is that of each radial kernel sqrt(q_s q_i) c_l(q_s, q_i) (radial measure q dq).  The
Schmidt number of the double-Gaussian approximation (sinc(b x^2) ~ exp(-alpha b x^2), alpha = 0.193) is
K = (1/4)(w_p / s + s / w_p)^2 per transverse plane with s^2 = alpha L / k_p (:func:`law_eberly_schmidt_number`).
The exact sinc kernel depends on w_p / s only and departs from the closed form in both directions: below w_p ~ 1.85 s its slowly decaying tails add modes
(K = 17.9 against 3.2 at w_p = 0.31 s), above it the exact kernel has fewer (8.1 against 17.1 at w_p = 8.1 s), and its
minimum, about 1.43 modes, lies near w_p = 2 s instead of K = 1 at w_p = s.  The closed form gives the scaling, not the
number.  At high gain the shapes of the spatial modes change along the crystal
as the spectral ones do (``gain_dependent.gain_dependent_modes``, applied in every OAM sector with a common coupling:
:func:`spatial_modes_vs_gain`).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["depleted_pdc_shots", "spatial_jsa", "spatial_schmidt", "law_eberly_schmidt_number", "spatial_modes_vs_gain"]

_SINC_ALPHA = 0.193


def depleted_pdc_shots(r_k, pump_photons: float, *, n_shots: int = 4000, rng=None, n_z: int = 400, length: float = 1.0) -> dict:
    """Shots of degenerate high-gain PDC with a depleted pump (module docstring): ``r_k`` the undepleted squeezing of the
    Schmidt modes (gamma_k L), ``pump_photons`` N_p(0).  Returns per shot the photon number of the modes and in total,
    the pump left, tau(L)/L, and the statistics (mean, g2 = <N^2>/<N>^2 of the total from the symmetric moments with
    the ordering corrections, the undepleted closed forms)."""
    rng = np.random.default_rng() if rng is None else rng
    r = np.asarray(r_k, float).reshape(-1)
    g = r / float(length)
    n = int(n_shots)
    x0 = rng.normal(scale=np.sqrt(0.5), size=(n, r.size))
    p0 = rng.normal(scale=np.sqrt(0.5), size=(n, r.size))
    Np0 = float(pump_photons)

    def total(tau):
        x = x0 * np.exp(g[None, :] * tau[:, None])
        p = p0 * np.exp(-g[None, :] * tau[:, None])
        return 0.5 * (x**2 + p**2 - 1.0).sum(axis=1)

    def rho(tau):
        return np.sqrt(np.clip(1.0 - total(tau) / (2.0 * Np0), 0.0, None)) if np.isfinite(Np0) else np.ones_like(tau)
    tau = np.zeros(n)
    dz = float(length) / int(n_z)
    for _ in range(int(n_z)):                                   # RK4 in z for dtau/dz = rho(tau), all shots at once
        k1 = rho(tau)
        k2 = rho(tau + 0.5 * dz * k1)
        k3 = rho(tau + 0.5 * dz * k2)
        k4 = rho(tau + dz * k3)
        tau = tau + dz * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    x = x0 * np.exp(g[None, :] * tau[:, None])
    p = p0 * np.exp(-g[None, :] * tau[:, None])
    Nk = 0.5 * (x**2 + p**2 - 1.0)                              # symmetric order minus 1/2: unbiased for <a^dag a>
    N = Nk.sum(axis=1)
    pump_left = Np0 - 0.5 * N if np.isfinite(Np0) else np.full(n, np.inf)
    # <N^2> from the symmetric (Wigner) moments: for one mode <(a^dag a)^2> = <W^2> - <W> with W = |alpha|^2 = (x^2+p^2)/2;
    # for two modes n_k n_l is symmetric as (W_k - 1/2)(W_l - 1/2); summed, <N^2> = <N_W^2> - M/4 with the shot's photon
    # number N_W = sum_k (W_k - 1/2) (vacuum: 0); g2 = <N(N - 1)>/<N>^2, the normally ordered convention of the library
    M = r.size
    meanN = float(N.mean())
    N2 = float(np.mean(N**2)) - 0.25 * M
    s2 = np.sinh(r) ** 2
    out = {"photons": N, "mode_photons": Nk, "pump_left": pump_left, "tau_over_length": tau / float(length), "mean_photons": meanN,
           "g2": float((N2 - meanN) / meanN**2) if meanN > 0 else float("nan"),
           "undepleted_mean": float(s2.sum()),
           "undepleted_g2": float(1.0 + np.sum(2 * s2**2 + s2) / s2.sum() ** 2) if s2.sum() > 0 else float("nan"),
           "depletion_fraction_mean": float(0.5 * meanN / Np0) if np.isfinite(Np0) else 0.0}
    return out


def spatial_jsa(q: np.ndarray, pump_waist: float, crystal_length: float, k_pump: float):
    """The two-photon amplitude in one transverse dimension (a cut of the module's formula) on the grid ``q``, as a JSA
    of ``gain_dependent`` (a callable of z with ``grid``; normalized)."""
    Qs, Qi = np.meshgrid(np.asarray(q, float), np.asarray(q, float), indexing="ij")
    env = np.exp(-((Qs + Qi) ** 2) * pump_waist**2 / 4.0) * np.sinc(crystal_length * (Qs - Qi) ** 2 / (4.0 * k_pump) / np.pi)
    env = env / np.linalg.norm(env)

    def F(z):
        return env.astype(complex)
    F.grid = np.asarray(q, float)
    F.envelope = env
    return F


def _sector_kernels(q: np.ndarray, pump_waist: float, crystal_length: float, k_pump: float, l_max: int, n_phi: int, kernel: str,
                    z: float | None = None, dz: float = 0.0) -> dict:
    """The radial kernels sqrt(q_s q_i dq dq) c_l(q_s, q_i) for l = 0..l_max (l and -l are equal), with the angular
    harmonics by FFT over phi = phi_s - phi_i.  ``kernel`` "phase" with ``z`` is the generator at the depth z of the
    crystal, the pump times exp(i dk (z - L/2)), dk = |q_s - q_i|^2 / (2 k_p), averaged in closed form over
    [z - dz/2, z + dz/2] (so that steps of any length add up to the crystal average, the sinc)."""
    qs, qi = np.meshgrid(q, q, indexing="ij")
    phi = 2 * np.pi * np.arange(int(n_phi)) / int(n_phi)
    c = np.cos(phi)
    plus = qs[..., None] ** 2 + qi[..., None] ** 2 + 2 * qs[..., None] * qi[..., None] * c
    minus = qs[..., None] ** 2 + qi[..., None] ** 2 - 2 * qs[..., None] * qi[..., None] * c
    pump = np.exp(-plus * pump_waist**2 / 4.0)
    if kernel == "sinc":
        pm = np.sinc(crystal_length * minus / (4.0 * k_pump) / np.pi)
    elif kernel == "gauss":
        pm = np.exp(-_SINC_ALPHA * crystal_length * minus / (4.0 * k_pump))
    elif kernel == "phase":
        dk = minus / (2.0 * k_pump)
        pm = np.exp(1j * dk * (float(z) - 0.5 * crystal_length)) * np.sinc(dk * float(dz) / (2 * np.pi))
    else:
        raise ValueError("kernel is 'sinc', 'gauss' or 'phase'")
    psi = pump * pm
    cl = np.fft.fft(psi, axis=-1) * (2 * np.pi / int(n_phi))  # c_l = int psi e^{-i l phi} dphi
    dq = float(q[1] - q[0])
    wq = np.sqrt(q * dq)
    return {l: (wq[:, None] * cl[..., l] * wq[None, :]) for l in range(int(l_max) + 1)}


def spatial_schmidt(pump_waist: float, crystal_length: float, k_pump: float, *, q_max: Optional[float] = None, n_q: int = 160,
                    l_max: int = 40, n_phi: int = 128, kernel: str = "sinc") -> dict:
    """The transverse Schmidt decomposition of the two-photon amplitude (module docstring) over OAM sectors
    l = -l_max..l_max: the weights lambda (normalized over all sectors), the Schmidt number K = 1/sum lambda^2, the
    weight of every sector, and the closed form of the double-Gaussian approximation.  ``kernel`` "gauss" replaces the
    sinc by its Gaussian approximation (then K is the closed form up to the grid)."""
    s2 = _SINC_ALPHA * crystal_length / k_pump
    if q_max is None:
        q_max = 6.0 * max(1.0 / pump_waist, 1.0 / np.sqrt(s2)) * (2.0 if kernel == "sinc" else 1.0)
    q = (np.arange(int(n_q)) + 0.5) * (float(q_max) / int(n_q))
    kern = _sector_kernels(q, pump_waist, crystal_length, k_pump, l_max, n_phi, kernel)
    lam, sector = [], {}
    for l, Kl in kern.items():
        s = np.linalg.svd(Kl, compute_uv=False) ** 2
        mult = 1 if l == 0 else 2
        lam.extend(list(s) * mult)
        sector[l] = float(s.sum() * mult)
    lam = np.sort(np.asarray(lam))[::-1]
    tot = lam.sum()
    lam = lam / tot
    sector = {l: v / tot for l, v in sector.items()}
    return {"weights": lam, "schmidt_number": float(1.0 / np.sum(lam**2)), "sector_weights": sector,
            "law_eberly": law_eberly_schmidt_number(pump_waist, crystal_length, k_pump), "q_max": float(q_max), "kernel": kernel,
            "edge_sector_weight": sector[int(l_max)]}


def law_eberly_schmidt_number(pump_waist: float, crystal_length: float, k_pump: float) -> float:
    """K = (1/4)(w_p/s + s/w_p)^2 per transverse plane, s^2 = alpha L / k_p (the double-Gaussian approximation)."""
    s = np.sqrt(_SINC_ALPHA * crystal_length / k_pump)
    return float(0.25 * (pump_waist / s + s / pump_waist) ** 2)


def spatial_modes_vs_gain(gain: float, pump_waist: float, crystal_length: float, k_pump: float, *, q_max: Optional[float] = None,
                          n_q: int = 80, l_max: int = 12, n_phi: int = 64, n_z: int = 40) -> dict:
    """The transverse modes at high gain: ``gain_dependent_modes`` in every OAM sector, with the generator of each depth
    of the crystal (the pump times the phase exp(i dk (z - L/2)), whose crystal average is the sinc) and one coupling
    for all sectors, the gain over the Frobenius norm of the crystal-averaged amplitude of all sectors (``gain`` gives r
    = gain to a rank-one amplitude, and sum_k r_k^2 = gain^2 at low gain; not the dominant-mode normalization that
    ``gain_dependent_modes`` takes by default, which this function does not use); the effective mode number (sum n)^2 /
    sum n^2 over all sectors against the low-gain Schmidt number."""
    from .gain_dependent import gain_dependent_modes
    s2 = _SINC_ALPHA * crystal_length / k_pump
    if q_max is None:
        q_max = 12.0 * max(1.0 / pump_waist, 1.0 / np.sqrt(s2))
    q = (np.arange(int(n_q)) + 0.5) * (float(q_max) / int(n_q))
    kern = _sector_kernels(q, pump_waist, crystal_length, k_pump, l_max, n_phi, "sinc")    # the crystal average
    norms = {l: float(np.linalg.norm(K)) for l, K in kern.items()}
    total = np.sqrt(norms[0] ** 2 + 2 * sum(v**2 for l, v in norms.items() if l > 0))
    cache: dict = {}

    def at(z):                                       # the generator of the step centred at z (normalized depth)
        key = round(float(z), 12)
        if key not in cache:
            cache.clear()
            cache[key] = _sector_kernels(q, pump_waist, crystal_length, k_pump, l_max, n_phi, "phase", z=float(z) * crystal_length,
                                         dz=crystal_length / int(n_z))
        return cache[key]
    n_all, lam_low = [], []
    for l, K in kern.items():
        mult = 1 if l == 0 else 2
        lam_low.extend(list(np.linalg.svd(K, compute_uv=False) ** 2) * mult)
        if norms[l] < 1e-12 * total:
            continue

        def F(z, l=l):
            return at(z)[l]
        F.grid = q
        # with the "local" normalization gain_dependent_modes takes the coupling gain / (length |F(0)|): passing
        # gain |F_l(0)| / |<F>| makes it gain / |<F>| in every sector, <F> the crystal-averaged amplitude of all sectors
        res = gain_dependent_modes(F, float(gain) * float(np.linalg.norm(at(0.0)[l])) / total, n_z=n_z, stride=int(n_z),
                                   gain_normalization="local")
        n_all.extend(list(np.asarray(res["n_k"], float)[-1]) * mult)            # the exit of the crystal
    n_all = np.asarray(n_all)
    lam_low = np.asarray(lam_low) / np.sum(lam_low)
    return {"mode_number": float(n_all.sum() ** 2 / np.sum(n_all**2)), "low_gain_schmidt_number": float(1.0 / np.sum(lam_low**2)),
            "total_photons": float(n_all.sum()), "gain": float(gain)}
