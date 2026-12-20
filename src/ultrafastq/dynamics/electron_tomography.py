# SPDX-License-Identifier: MIT
"""Quantum tomography of free electrons on the PINEM energy ladder (Jeng & Ropers, arXiv:2508.17594; Fang,
Kuttruff, Zhao, Moehrle, Hommelhoff & Baum, arXiv:2606.25397).

A photon-induced near-field interaction of coupling g turns a monochromatic electron into the comb
c_n = J_n(2|g|) e^{inφ}, so the electron's state lives on a ladder of energy sidebands spaced by ℏω, and its
conjugate variable is the optical phase θ.  On that cylinder the Wigner function is

    W(θ, m) = (1/2π) Σ_d ρ_{m+d/2, m−d/2} e^{−i d θ},     m on the half-integer lattice,

with ∫dθ W(θ, m) = ρ_{mm} on integers (the energy spectrum) and Σ_m W(θ, m) = |ψ(θ)|²/2π (the temporal profile).

Three things follow and are checked here.  Straight after the interaction the electron carries *pure phase*:
ψ(θ) = exp[2i|g| sin(φ − θ)] by the Jacobi--Anger identity, so the temporal profile is flat while the Wigner
function's ridge follows n(θ) = 2|g| cos(φ − θ) — the sinusoidal acceleration and deceleration of the electron by
the field.  Free-space dispersion adds a quadratic phase in n, which is a *shear* of that cylinder, θ → θ + βn; at
β ≈ 1/(2|g|) the sinusoid is straightened about its zero crossing and the profile collapses into an attosecond
pulse train, which is how :func:`optimal_compression` finds the shortest pulse.  Jeng and Ropers reconstruct
exactly this from archival data and quote a train of 8.6 % of the optical period, 224 as at 800 nm;
:func:`coupling_from_pulse_duration` inverts that number into the coupling it implies.

Tomography itself reuses the library's electron homodyne: a second PINEM interaction of known coupling and variable
phase mixes the sidebands before the spectrometer (`povm.from_electron_homodyne`), and
:func:`reconstruct_density_matrix` inverts the resulting spectra by maximum likelihood.  Several probe phases are
needed: one phase records d of the d² real numbers of ρ, and with a probe of non-zero strength its spectrum mixes
populations and coherences, so it fixes neither (for the |g| = 1.2 comb on 13 levels and a probe of strength 1, a state
that reproduces the spectrum to 7e-10 has fidelity 0.12 and a population error of 0.18; only the spectrum without a
probe gives the populations), which the checks make explicit.  Six phases record 78 of the 169 numbers: not a complete
tomography, yet enough for positivity to single out the pure comb (fidelity 0.9999999), though not a mixed state (0.96
for the comb mixed with 30 % of the maximally mixed state, its spectra reproduced to 1e-8); about 25 phases record all
169.  :func:`reconstruct_density_matrix` warns when its POVM spans fewer than d² numbers.

Fang et al. propose instead a continuous-variable scheme with two spectrally shifted laser waves, aimed at
electrons *without* discrete sidebands.  It is in :mod:`ultrafastq.dynamics.cv_electron_tomography`, with the explicit
four-phase inversion map from the measured pattern to the density matrix and the stability analysis of the PINEM
alternative (records ``fang2026cvtomography`` and ``oberender2026``)."""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
from scipy.special import jv


def pinem_amplitudes(coupling: complex, n_max: int = 20) -> np.ndarray:
    """c_n = J_n(2|g|) e^{inφ} for an electron entering a PINEM interaction in a single energy state."""
    g = complex(coupling)
    n = np.arange(-int(n_max), int(n_max) + 1)
    return jv(n, 2.0 * abs(g)) * np.exp(1j * n * np.angle(g))


def _ladder_operator(coupling: complex, size: int) -> np.ndarray:
    """U_{mn} = J_{m−n}(2|g|) e^{i(m−n)φ} on a ladder of ``size`` levels; it depends on m − n only, so a ladder of any
    length, odd or even, has one."""
    g = complex(coupling)
    n = np.arange(int(size))
    d = n[:, None] - n[None, :]
    return jv(d, 2.0 * abs(g)) * np.exp(1j * d * np.angle(g))


def pinem_operator(coupling: complex, n_max: int = 20) -> np.ndarray:
    """The PINEM scattering matrix on the ladder, U_{mn} = J_{m−n}(2|g|) e^{i(m−n)φ}; unitary up to the truncation."""
    return _ladder_operator(coupling, 2 * int(n_max) + 1)


def dispersion_operator(beta: float, n_max: int = 20) -> np.ndarray:
    """Free-space propagation on the ladder: the quadratic phase exp(i β n²/2), a shear of the (θ, n) cylinder."""
    n = np.arange(-int(n_max), int(n_max) + 1)
    return np.diag(np.exp(1j * float(beta) * n**2 / 2.0))


def density_matrix(amplitudes: Sequence[complex]) -> np.ndarray:
    c = np.asarray(amplitudes, complex)
    c = c / np.linalg.norm(c)
    return np.outer(c, c.conj())


def electron_wigner(rho: np.ndarray, *, n_theta: int = 241) -> dict:
    """W(θ, m) on the half-integer lattice, with the energy and temporal marginals.

    The d levels of ρ are labelled n = −⌊(d−1)/2⌋, ..., ⌈(d−1)/2⌉: symmetric about the zero-loss level for an odd d (the
    ladder of :func:`pinem_amplitudes`), with one more level above than below for an even d.  ``m`` holds the 2d − 1
    centres (n + n′)/2 of the lattice."""
    rho = np.asarray(rho, complex)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError(f"rho must be a square matrix, got shape {rho.shape}")
    size = rho.shape[0]
    n0 = (size - 1) // 2                                   # the index of the level labelled 0
    idx = np.arange(size)
    n = idx - n0
    theta = np.linspace(0.0, 2 * np.pi, int(n_theta), endpoint=False)
    m_grid = np.arange(2 * size - 1) / 2.0 - n0            # the centres (n[a] + n[b])/2, at the column a + b
    W = np.zeros((theta.size, m_grid.size))
    for a in idx:
        for b in idx:
            W[:, a + b] += np.real(rho[a, b] * np.exp(-1j * (n[a] - n[b]) * theta))
    W /= 2 * np.pi
    dtheta = float(theta[1] - theta[0])
    intensity = W.sum(axis=1)
    populations = np.real(np.diag(rho))
    # the ridge is the first moment of the (quasi-)distribution at each phase: for a phase-modulated comb this is
    # the instantaneous energy, and it is far steadier than the arg-max of an oscillatory Wigner function
    weight = np.maximum(intensity, 1e-300)
    ridge = (W @ m_grid) / weight
    return {"theta": theta, "m": m_grid, "W": W, "intensity": intensity,
            "energy_marginal": np.array([W[:, 2 * a].sum() * dtheta for a in idx]),
            "populations": populations, "norm": float(W.sum() * dtheta),
            "ridge": ridge, "ridge_argmax": m_grid[np.argmax(W, axis=1)]}


def pulse_fwhm_fraction(theta: np.ndarray, intensity: np.ndarray, *, min_modulation: float = 1e-3) -> dict:
    """Full width at half maximum of the temporal profile within one optical cycle, as a fraction of the period
    (the baseline is the profile's own minimum, as in the reconstruction papers).  A profile with no modulation —
    which is what a PINEM comb has before any dispersion, since the interaction imprints pure phase — has no width
    to report, so the fraction is returned as NaN rather than as a number read off numerical noise.

    The width is that of the tallest peak: the contiguous run of samples above half maximum around the largest one.
    ``n_peaks`` counts the separate runs above half maximum in the period.  One run is a single bunch per cycle; past
    the classical focus the profile splits into caustic fringes, each narrower than the focused bunch, and the width
    of the tallest of several then says little about where the electron is."""
    y = np.asarray(intensity, float)
    span = float(y.max() - y.min())
    if y.max() <= 0 or span / max(abs(float(y.max())), 1e-300) < float(min_modulation):
        return {"fraction": float("nan"), "contrast": float(y.max() / max(y.min(), 1e-300)), "modulation": span,
                "n_peaks": 0}
    y = y - y.min()
    y = y / y.max()
    peak = int(np.argmax(y))
    above = y >= 0.5
    n_peaks = int(np.sum(above & ~np.roll(above, 1))) if not above.all() else 1
    n = y.size
    left = peak
    while above[(left - 1) % n] and (peak - left) < n:
        left -= 1
    right = peak
    while above[(right + 1) % n] and (right - peak) < n:
        right += 1
    width = (right - left + 1) / n
    return {"fraction": float(width), "contrast": float(np.asarray(intensity).max() / max(np.asarray(intensity).min(), 1e-300)),
            "modulation": span, "peak_theta": float(theta[peak]), "n_peaks": n_peaks}


def optimal_compression(coupling: complex, *, n_max: int = 30, n_beta: int = 241, beta_max: Optional[float] = None,
                        n_theta: int = 361) -> dict:
    """Dispersion that shortens the PINEM comb into the tightest attosecond train, by scanning the shear.  The
    optimum sits near β ≈ 1/(2|g|), where the shear straightens the sinusoidal energy--time correlation.

    The temporal profile at each shear is the Wigner function's phase marginal, which for the pure dispersed comb c′ is
    exactly |Σ_n c′_n e^{−inθ}|²/2π, so the scan evaluates that sum and builds the full Wigner function only for the
    best shear.

    The tightest train is the narrowest profile with one peak above half maximum per period.  Beyond the classical
    focus the profile splits into caustic fringes (several runs above half maximum), each narrower than the focused
    bunch and holding a small part of the electron; those shears are not candidates.  ``fractions`` and ``peaks`` give
    the width of the tallest peak and the number of peaks above half maximum at every shear of the scan, ``n_peaks``
    that of the returned shear (1, unless no shear of the scan has a single peak, in which case the narrowest profile
    of all is returned)."""
    g = abs(complex(coupling))
    beta_max = 3.0 / max(2 * g, 1e-9) if beta_max is None else float(beta_max)
    betas = np.linspace(beta_max / int(n_beta), beta_max, int(n_beta))
    c = pinem_amplitudes(coupling, n_max)
    n = np.arange(-int(n_max), int(n_max) + 1)
    theta = np.linspace(0.0, 2 * np.pi, int(n_theta), endpoint=False)
    phases = np.exp(-1j * np.outer(theta, n))
    fractions, peaks = [], []
    for b in betas:
        cd = np.exp(1j * float(b) * n**2 / 2.0) * c
        cd = cd / np.linalg.norm(cd)
        intensity = np.abs(phases @ cd) ** 2 / (2 * np.pi)
        w = pulse_fwhm_fraction(theta, intensity)
        fractions.append(w["fraction"])
        peaks.append(w["n_peaks"])
    fractions, peaks = np.array(fractions), np.array(peaks)
    measured = fractions == fractions                        # a width was measured (the profile is modulated)
    single = measured & (peaks == 1)
    candidates = single if single.any() else measured
    best = (np.inf, 0.0, 0)
    if candidates.any():
        k = int(np.flatnonzero(candidates)[np.argmin(fractions[candidates])])
        best = (float(fractions[k]), float(betas[k]), int(peaks[k]))
    wigner = electron_wigner(density_matrix(np.diag(dispersion_operator(best[1], n_max)) * c), n_theta=n_theta) \
        if best[0] < np.inf else None
    return {"beta": best[1], "fwhm_fraction": best[0], "n_peaks": best[2], "betas": betas, "fractions": fractions,
            "peaks": peaks, "wigner": wigner, "beta_estimate": float(1.0 / (2 * g)) if g else np.inf, "coupling": g}


def duration_from_fraction(fraction: float, wavelength_nm: float = 800.0) -> float:
    """Pulse duration in attoseconds for a train occupying ``fraction`` of the optical period."""
    period_as = float(wavelength_nm) * 1e-9 / 2.99792458e8 * 1e18
    return float(fraction) * period_as


def coupling_from_pulse_duration(fraction: float, *, bracket=(0.5, 20.0), n_max: int = 30) -> dict:
    """Invert a measured compressed-pulse width into the PINEM coupling that produces it — the number Jeng and
    Ropers quote (8.6 % of the optical period, 224 as at 800 nm) read as a measurement of the interaction."""
    from scipy.optimize import brentq

    def f(g):
        return optimal_compression(g, n_max=n_max, n_beta=81)["fwhm_fraction"] - float(fraction)

    lo, hi = bracket
    if f(lo) * f(hi) > 0:
        return {"coupling": float("nan"), "fraction": float(fraction), "note": "outside the bracket"}
    g = float(brentq(f, lo, hi, xtol=1e-3))
    return {"coupling": g, "fraction": float(fraction), "duration_as": duration_from_fraction(fraction)}


# ------------------------------------------------------------------ tomography

def measured_spectra(rho: np.ndarray, probe_coupling: float, phases: Sequence[float], *,
                     n_max: Optional[int] = None) -> dict:
    """Sideband spectra P_n(φ) after a probe PINEM interaction of fixed strength and variable phase — the electron
    homodyne of `povm.from_electron_homodyne`, written here as the POVM elements the reconstruction needs.

    The spectra are read on the levels of ρ (any number of them, odd or even); ``n_max``, when given, must be the
    half-width of that ladder, 2·n_max + 1 levels."""
    rho = np.asarray(rho, complex)
    size = rho.shape[0]
    if n_max is not None and 2 * int(n_max) + 1 != size:
        raise ValueError(f"n_max = {n_max} is the half-width of a ladder of {2 * int(n_max) + 1} levels, and rho has "
                         f"{size}; leave n_max out to use the ladder of rho")
    povms, probs = [], []
    for phi in phases:
        U = _ladder_operator(abs(probe_coupling) * np.exp(1j * float(phi)), size)
        for k in range(size):
            E = np.outer(U[k].conj(), U[k])
            povms.append(E)
            probs.append(float(np.real(np.trace(E @ rho))))
    p = np.asarray(probs)
    return {"povms": povms, "probabilities": p / p.sum(), "phases": np.asarray(phases, float),
            "spectra": (p / p.sum()).reshape(len(phases), size)}


class _Reproduced(Exception):
    """Raised inside the L-BFGS run of :func:`reconstruct_density_matrix` once its stopping rule is met."""


def _span_rank(E: np.ndarray) -> int:
    """Number of the d² real parameters of a d-level density matrix that the POVM elements ``E`` record (singular values
    of their real coordinates above 1e-10 of the largest)."""
    d = E.shape[1]
    iu, iu1 = np.triu_indices(d), np.triu_indices(d, 1)
    M = np.concatenate([E[:, iu[0], iu[1]].real, E[:, iu1[0], iu1[1]].imag], axis=1)
    sv = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(sv > 1e-10 * sv[0])) if sv.size and sv[0] > 0 else 0


def reconstruct_density_matrix(probabilities: Sequence[float], povms: Sequence[np.ndarray], *,
                               iterations: int = 5000, tol: float = 1e-8) -> dict:
    """Maximum-likelihood density matrix of the outcome frequencies ``probabilities`` of the POVM elements ``povms``.

    The frequencies are normalised over all outcomes, so the model probabilities are q_k = tr(E_k ρ)/tr(G ρ) with
    G = Σ_k E_k (a truncated ladder detects less than all of a state, G ≠ 1; ``ValueError`` if G is singular).  In the
    frame σ = G^½ ρ G^½/tr(Gρ) the elements Ẽ_k = G^−½ E_k G^−½ sum to one, and σ = AA†/tr(AA†) keeps the state
    positive: L-BFGS maximises the log-likelihood over the factor A, and where it stalls on the boundary of the state
    space a Frank–Wolfe step towards the top eigenvector of R = Σ_k (f_k/q_k) Ẽ_k moves it on.  The likelihood gap
    λ_max(R) − 1 bounds how far the log-likelihood per count is below its maximum (Glancy, Knill & Girard, New J. Phys.
    14, 095017 (2012)).  The iteration stops as soon as the data are reproduced, max_k |q_k − f_k| ≤ ``tol``; or once the
    gap is ≤ ``tol`` and below the Kullback–Leibler deficit Σ_k f_k ln(f_k/q_k), which proves that no state reproduces
    the data (counts with noise) and that the result is their maximum-likelihood state to ``tol``; or when the optimiser
    can go no further with a gap ≤ ``tol``, which bounds the misfit of data that a state does reproduce by √(gap/2).
    ``iterations`` caps the L-BFGS iterations, and a ``RuntimeWarning`` says when no criterion was met.

    A POVM whose elements span fewer than the d² real parameters of ρ (``povm_rank``, ``informationally_complete``)
    leaves states undetermined: the returned state fits the data, but so do others, and a ``UserWarning`` says so
    (positivity can still single out a pure state, as six probe phases do for the PINEM comb).

    Returns ``rho``, ``iterations``, ``log_likelihood`` (Σ_k f_k ln q_k), ``eigenvalues``, ``misfit``,
    ``likelihood_gap``, ``converged``, ``povm_rank`` and ``informationally_complete``.

    On the spectrum of one probe phase (the |g| = 1.2 comb on 13 levels, probe strength 1) it fell into a two-step cycle
    whose log-likelihood alternates by 0.025 (−2.322 after 400 iterations, −2.347 after 401), so the stopping rule never
    fired and it returned the branch the budget ended on, 0.05 away from its own data (0.056 after 400 iterations, 0.045
    after 401); and it maximised Σ_k f_k ln tr(E_k ρ), which rewards the weight the truncated ladder detects, so even at
    its maximum it misses the data (by 8e-5 at six phases, fidelity 0.99936; the 400 iterations of the jeng2025 check
    gave 0.99838)."""
    f = np.asarray(probabilities, float).ravel()
    if np.any(f < 0) or not f.sum() > 0:
        raise ValueError("probabilities must be non-negative with a positive sum")
    f = f / f.sum()
    E = np.array([np.asarray(e, complex) for e in povms])
    if E.ndim != 3 or E.shape[0] != f.size or E.shape[1] != E.shape[2]:
        raise ValueError(f"need one d x d POVM element per probability, got {E.shape} for {f.size} probabilities")
    k_out, d = E.shape[0], E.shape[1]
    G = E.sum(axis=0)
    w, v = np.linalg.eigh(0.5 * (G + G.conj().T))
    if not w[0] > 1e-12 * w[-1]:
        raise ValueError(f"the POVM elements sum to an operator with eigenvalue {w[0]:.1e} (largest {w[-1]:.1e}): some "
                         "states give no counts at all, so the data cannot fix them; drop those levels or add outcomes")
    g_inv_half = (v / np.sqrt(w)) @ v.conj().T
    Et = g_inv_half @ E @ g_inv_half
    Ef = Et.reshape(k_out, d * d)
    keep = f > 0
    fk = f[keep]
    if np.any(np.real(np.einsum("kii->k", Et))[keep] <= 0):
        raise ValueError("an outcome with counts has a zero POVM element")
    eye = np.eye(d)

    def probs(sig):
        return np.real(Ef @ sig.T.ravel())

    def r_op(q):
        c = np.zeros(k_out)
        c[keep] = fk / np.maximum(q[keep], 1e-300)
        R = (c @ Ef).reshape(d, d)
        return 0.5 * (R + R.conj().T)

    def deficit(q):
        # Σ_k f_k ln(f_k/q_k) − f_k + q_k: each term ≥ 0 and free of cancellation, so the line search sees small misfits
        qk = np.maximum(q[keep], 1e-300)
        u = (fk - qk) / qk
        x = fk / qk
        near = u > -0.5
        terms = np.where(near, qk * ((1 + u) * np.log1p(np.where(near, u, 0.0)) - u),
                         qk * (x * np.log(np.where(near, 1.0, x)) - x + 1))
        return float(np.sum(terms) + np.sum(np.maximum(q[~keep], 0.0)))

    def unpack(x):
        return (x[:d * d] + 1j * x[d * d:]).reshape(d, d)

    hit, count = {}, [0]

    def objective(x):
        A = unpack(x)
        S = A @ A.conj().T
        t = np.trace(S).real
        q = probs(S / t)
        if np.max(np.abs(q - f)) <= tol:
            hit["sigma"] = S / t
            raise _Reproduced
        grad = (2.0 / t) * (eye - r_op(q)) @ A
        return deficit(q), np.concatenate([grad.real.ravel(), grad.imag.ravel()])

    def count_iteration(xk):
        count[0] += 1
        if count[0] % 10 == 0:                              # noisy data: stop at the certified maximum
            A = unpack(xk)
            S = A @ A.conj().T
            sig = S / np.trace(S).real
            q = probs(sig)
            gap = float(np.linalg.eigvalsh(r_op(q))[-1]) - 1.0
            if gap <= tol and deficit(q) > gap:
                hit["sigma"] = sig
                raise _Reproduced

    def factor(sig):
        lam, vec = np.linalg.eigh(0.5 * (sig + sig.conj().T))
        return vec * np.sqrt(np.clip(lam, 0.0, None))

    def frank_wolfe(sig):
        q = probs(sig)
        top = np.linalg.eigh(r_op(q))[1][:, -1]
        a = np.real(Ef @ np.outer(top, top.conj()).T.ravel())
        dq = a - q

        def slope(t):                                       # d/dt of Σ f ln(q + t dq), decreasing (concave)
            return float(np.sum(fk * dq[keep] / np.maximum(q[keep] + t * dq[keep], 1e-300)))

        if slope(0.0) <= 0:
            return sig, 0.0
        if slope(1.0) >= 0:
            t = 1.0
        else:
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if slope(mid) > 0 else (lo, mid)
            t = lo
        return (1 - t) * sig + t * np.outer(top, top.conj()), t

    from scipy.optimize import minimize

    sigma = G / np.trace(G).real
    A = factor(sigma)
    while count[0] < int(iterations):
        try:
            res = minimize(objective, np.concatenate([A.real.ravel(), A.imag.ravel()]), jac=True, method="L-BFGS-B",
                           callback=count_iteration,
                           options={"maxiter": int(iterations) - count[0], "gtol": 0.0, "ftol": 0.0, "maxcor": 30,
                                    "maxls": 40})
        except _Reproduced:
            sigma = hit["sigma"]
            break
        A = unpack(res.x)
        S = A @ A.conj().T
        sigma = S / np.trace(S).real
        if float(np.linalg.eigvalsh(r_op(probs(sigma)))[-1]) - 1.0 <= tol:
            break
        sigma, step = frank_wolfe(sigma)                    # L-BFGS stalled short of the maximum: step off the boundary
        if step <= 1e-15:
            break
        A = factor(sigma)
        count[0] += 1
    q = probs(sigma)
    gap = float(np.linalg.eigvalsh(r_op(q))[-1]) - 1.0
    misfit = float(np.max(np.abs(q - f)))
    converged = bool(misfit <= tol or gap <= tol)
    rho = g_inv_half @ sigma @ g_inv_half
    rho = 0.5 * (rho + rho.conj().T)
    rho = rho / np.trace(rho).real
    rank = _span_rank(E)
    if not converged:
        warnings.warn(f"reconstruct_density_matrix did not converge in {count[0]} iterations: misfit {misfit:.1e} and "
                      f"likelihood gap {gap:.1e} both above tol = {tol:.0e}; raise iterations or tol",
                      RuntimeWarning, stacklevel=2)
    if rank < d * d:
        off = E - np.einsum("kii->ki", E)[:, :, None] * np.eye(d)
        diagonal = "" if np.any(np.abs(off) > 0) else f" (its elements are diagonal: {rank} of the {d} populations)"
        warnings.warn(f"the POVM spans {rank} of the {d * d} real parameters of a {d}-level density matrix{diagonal}: "
                      "the data do not determine a general state, and the returned one is one of several that fit them "
                      "(positivity can still single out a pure state); measure more settings, e.g. more probe phases",
                      UserWarning, stacklevel=2)
    return {"rho": rho, "iterations": int(count[0]), "log_likelihood": float(fk @ np.log(np.maximum(q[keep], 1e-300))),
            "eigenvalues": np.linalg.eigvalsh(rho), "misfit": misfit, "likelihood_gap": gap, "converged": converged,
            "povm_rank": rank, "informationally_complete": rank == d * d}


def state_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """The Uhlmann–Jozsa fidelity F = (Tr √(√ρ σ √ρ))², the squared convention: for a pure ρ this is the overlap
    ⟨ψ|σ|ψ⟩.  (:func:`ultrafastq.dynamics.cv_electron_tomography.fidelity` returns its square root by default and
    this value with ``squared=True``.)"""
    a, b = np.asarray(rho, complex), np.asarray(sigma, complex)
    w, v = np.linalg.eigh(a)
    w = np.clip(w, 0, None)
    s = v @ np.diag(np.sqrt(w)) @ v.conj().T
    m = s @ b @ s
    ev = np.clip(np.linalg.eigvalsh(m), 0, None)
    return float(np.sum(np.sqrt(ev)) ** 2)


__all__ = ["coupling_from_pulse_duration", "density_matrix", "dispersion_operator", "duration_from_fraction",
           "electron_wigner", "measured_spectra", "optimal_compression", "pinem_amplitudes", "pinem_operator",
           "pulse_fwhm_fraction", "reconstruct_density_matrix", "state_fidelity"]
