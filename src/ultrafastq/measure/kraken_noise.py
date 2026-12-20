# SPDX-License-Identifier: MIT
"""KRAKEN with realistic measurement (D.5) and interferometric confounders (D.2).

**KRAKEN.** The library's ideal forward model (:func:`.tomography.kraken_signal`)
is extended by a finite spectrometer resolution (Gaussian blur along the
photoelectron energy), multiplicative shot noise (Poisson, ``n_shots`` per
delay bin) and two inversions: a Tikhonov-regularized linear least-squares
fit of the density-matrix elements with a positivity projection, and a
PSD-constrained maximum-likelihood refinement (projected gradient on the
Gaussian log-likelihood).  Uncertainty is obtained by a parametric
bootstrap of the noise.  From the reconstruction the purity and the
photoelectron entropy follow; for a pure ion–electron state the latter is
the entanglement entropy, and the ion's reduced state (channel
populations and coherences) is returned alongside.

**RABBITT confounders.** Classical delay jitter, CEP jitter and
intensity jitter of the IR field reduce the sideband oscillation contrast
by Gaussian factors ``e^{−(2ω)²σ_τ²/2}`` (jitter of the two-photon
delay), ``e^{−2σ_φ²}`` (CEP), and a small intensity-dependent phase term,
which is indistinguishable from a reduced first-order cross-coherence
``|g¹_{q,q+2}|`` of the harmonics in a single contrast measurement
(:func:`rabbitt_classical_contrast`).  :func:`rabbitt_contrast_discrimination`
states what does separate them: jitter reduces the contrast of *all*
sidebands by the same factor for a given delay jitter (order-independent
for CEP, growing as ``(2ω)²`` for delay jitter), whereas quantum
decoherence of the harmonic comb depends on the mode pair, and the
classical alternative has an order-independent CEP term.

**Systematic propagation** (:func:`propagate_systematics`) for the
streaking retrieval: Monte-Carlo propagation of systematic offsets of κ
and σ₀² (Gaussian priors) into the retrieved minimum variance.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .tomography import kraken_signal

# ---------------------------------------------------------------------------
# D.5 KRAKEN with resolution and noise
# ---------------------------------------------------------------------------

def blur_energy(S: np.ndarray, energies: np.ndarray, resolution_sigma: float) -> np.ndarray:
    """Gaussian blur of a (n_E × n_delay) signal along the energy axis
    (σ in energy units; reflecting boundaries)."""
    if resolution_sigma <= 0:
        return S
    from scipy.ndimage import gaussian_filter1d
    de = energies[1] - energies[0]
    return gaussian_filter1d(S, sigma=resolution_sigma / de, axis=0, mode="nearest")


def kraken_measurement(rho: np.ndarray, energies: np.ndarray, delta_omegas: Sequence[float], delays: np.ndarray,
                       resolution_sigma: float = 0.0, n_shots: Optional[int] = None,
                       rng: Optional[np.random.Generator] = None) -> dict:
    """Forward model with instrument resolution and shot noise: for each
    δω the ideal signal is blurred along energy and, if ``n_shots`` is
    given, replaced by Poisson counts scaled so that the total signal per
    delay bin corresponds to ``n_shots`` electrons."""
    rng = np.random.default_rng(0) if rng is None else rng
    signals, ideal = [], []
    for dw in delta_omegas:
        S = kraken_signal(rho, energies, dw, delays)
        ideal.append(S)
        Sb = blur_energy(S, energies, resolution_sigma)
        if n_shots is not None:
            scale = n_shots / max(Sb.sum(axis=0).mean(), 1e-300)
            Sb = rng.poisson(np.maximum(Sb * scale, 0.0)) / scale
        signals.append(Sb)
    return {"signals": signals, "ideal": ideal, "delta_omegas": list(delta_omegas), "delays": np.asarray(delays, float),
            "energies": np.asarray(energies, float), "resolution_sigma": float(resolution_sigma), "n_shots": n_shots}


def _design_matrices(energies, delta_omegas, delays, resolution_sigma):
    """Linear map from the real parameter vector θ = (diag, Re coh_k, Im coh_k) to the
    stacked blurred signals, built column by column from the forward model."""
    n = len(energies)
    de = energies[1] - energies[0]
    shifts = [int(round(dw / de)) for dw in delta_omegas]
    n_par = n + sum(2 * (n - s) for s in shifts)
    cols = []

    def forward(theta):
        rho = np.zeros((n, n), complex)
        rho[np.arange(n), np.arange(n)] = theta[:n]
        pos = n
        for s in shifts:
            m = n - s
            coh = theta[pos:pos + m] + 1j * theta[pos + m:pos + 2 * m]
            pos += 2 * m
            for i in range(m):
                rho[i, i + s] = coh[i]
                rho[i + s, i] = np.conj(coh[i])
        outs = []
        for dw in delta_omegas:
            outs.append(blur_energy(kraken_signal(rho, energies, dw, delays), energies, resolution_sigma).ravel())
        return np.concatenate(outs)

    for k in range(n_par):
        e = np.zeros(n_par)
        e[k] = 1.0
        cols.append(forward(e) - forward(np.zeros(n_par)))
    A = np.column_stack(cols)
    return A, shifts, forward


def _theta_to_rho(theta, n, shifts):
    rho = np.zeros((n, n), complex)
    rho[np.arange(n), np.arange(n)] = theta[:n]
    pos = n
    for s in shifts:
        m = n - s
        coh = theta[pos:pos + m] + 1j * theta[pos + m:pos + 2 * m]
        pos += 2 * m
        for i in range(m):
            rho[i, i + s] = coh[i]
            rho[i + s, i] = np.conj(coh[i])
    return rho


def _project_psd(rho):
    rho = 0.5 * (rho + rho.conj().T)
    w, V = np.linalg.eigh(rho)
    w = np.clip(w, 0.0, None)
    rho = V @ np.diag(w) @ V.conj().T
    tr = np.real(np.trace(rho))
    return rho / tr if tr > 0 else rho


def kraken_invert(meas: dict, regularization: float = 1e-3, mle_iterations: int = 200,
                  n_boot: int = 20, rng: Optional[np.random.Generator] = None) -> dict:
    """Regularized least squares with PSD projection, followed by a
    PSD-constrained MLE refinement (projected gradient on the Gaussian
    log-likelihood with the design matrix of the blurred forward model),
    and a parametric bootstrap for the uncertainty of purity and entropy.

    Returns ``rho`` (reconstruction), ``rho_ls`` (regularized LS), purity
    and entropy with bootstrap standard errors, the residual, and the
    fidelity to a supplied ``meas["rho_true"]`` if present.

    ``purity_se`` and ``entropy_se`` are the bootstrap spread, not the bias. The purity is quadratic in ρ, and the
    positivity-constrained estimate from noisy counts is biased low by more than that spread (argon's two-channel state
    on 21 points with all 20 subdiagonals, 10 meV resolution, 2e4 electrons per delay bin: 0.609-0.629 against the true
    0.652, spread 0.007-0.010). The same bootstrap estimates the bias: ``purity_bias`` = mean of the bootstrap purities
    − ``purity`` (and ``entropy_bias`` likewise), and ``purity_bias_corrected`` = ``purity`` − ``purity_bias``
    (0.645-0.662 in that case; 0.650-0.657 at 2e5 electrons). Use ``n_boot`` of about 10 or more for the correction."""
    rng = np.random.default_rng(0) if rng is None else rng
    E, delays, dws = meas["energies"], meas["delays"], meas["delta_omegas"]
    n = len(E)
    A, shifts, forward = _design_matrices(E, dws, delays, meas["resolution_sigma"])
    y = np.concatenate([s.ravel() for s in meas["signals"]])
    # Tikhonov on the coherence parameters only
    reg = np.zeros(A.shape[1])
    reg[n:] = regularization
    theta_ls = np.linalg.solve(A.T @ A + np.diag(reg) * np.trace(A.T @ A) / A.shape[1], A.T @ y)
    rho_ls = _project_psd(_theta_to_rho(theta_ls, n, shifts))

    def fit_from(y_obs, theta0):
        theta = theta0.copy()
        rho = _project_psd(_theta_to_rho(theta, n, shifts))
        lr = 1.0 / (np.linalg.norm(A, 2) ** 2)
        for _ in range(mle_iterations):
            theta = _rho_to_theta(rho, n, shifts)
            grad = A.T @ (A @ theta - y_obs)
            theta = theta - lr * grad
            rho = _project_psd(_theta_to_rho(theta, n, shifts))
        return rho
    rho_mle = fit_from(y, theta_ls)
    resid = float(np.linalg.norm(A @ _rho_to_theta(rho_mle, n, shifts) - y) / max(np.linalg.norm(y), 1e-300))
    # bootstrap: resample noise around the fitted model
    yfit = A @ _rho_to_theta(rho_mle, n, shifts)
    sigma = float(np.std(y - yfit))
    purs, ents = [], []
    for _ in range(int(n_boot)):
        yb = yfit + rng.normal(0.0, sigma, size=y.shape)
        rb = fit_from(yb, _rho_to_theta(rho_mle, n, shifts))
        purs.append(np.real(np.trace(rb @ rb)))
        ents.append(_vn_entropy(rb))
    pur, ent = float(np.real(np.trace(rho_mle @ rho_mle))), _vn_entropy(rho_mle)
    pur_bias = float(np.mean(purs) - pur) if purs else float("nan")
    ent_bias = float(np.mean(ents) - ent) if ents else float("nan")
    out = {"rho": rho_mle, "rho_ls": rho_ls, "purity": pur,
           "purity_se": float(np.std(purs)), "entropy": ent, "entropy_se": float(np.std(ents)),
           "purity_bias": pur_bias, "purity_bias_corrected": pur - pur_bias,
           "entropy_bias": ent_bias, "entropy_bias_corrected": ent - ent_bias,
           "relative_residual": resid, "n_parameters": int(A.shape[1])}
    if "rho_true" in meas:
        rt = meas["rho_true"]
        out["fidelity"] = _fidelity(rho_mle, rt)
        out["true_purity"] = float(np.real(np.trace(rt @ rt)))
    return out


def _rho_to_theta(rho, n, shifts):
    th = [np.real(np.diag(rho))]
    for s in shifts:
        coh = np.diagonal(rho, offset=s)
        th += [np.real(coh), np.imag(coh)]
    return np.concatenate(th)


def _vn_entropy(rho):
    w = np.clip(np.real(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))), 1e-15, None)
    w = w / w.sum()
    return float(-np.sum(w * np.log(w)))


def _fidelity(a, b):
    wa, Va = np.linalg.eigh(a)
    wa = np.clip(wa, 0, None)
    sa = Va @ np.diag(np.sqrt(wa)) @ Va.conj().T
    m = sa @ b @ sa
    wm = np.clip(np.real(np.linalg.eigvals(m)), 0, None)
    return float(np.sum(np.sqrt(wm)) ** 2)


def ion_electron_state(energies: np.ndarray, channel_amplitudes: Sequence[np.ndarray],
                       channel_weights: Optional[Sequence[float]] = None) -> dict:
    """Joint pure ion–photoelectron state ``Σ_c √w_c |c⟩_ion ⊗ |ψ_c⟩_e``
    (orthogonal ionic channels): the electron's reduced density matrix,
    the ion's reduced state (populations w_c and coherences from the
    electron overlaps), the entanglement entropy and its linear version."""
    amps = [np.asarray(a, complex) for a in channel_amplitudes]
    de = energies[1] - energies[0]
    amps = [a / np.sqrt(np.sum(np.abs(a) ** 2) * de) for a in amps]
    nc = len(amps)
    w = np.ones(nc) / nc if channel_weights is None else np.asarray(channel_weights, float) / np.sum(channel_weights)
    rho_e = sum(w[c] * np.outer(amps[c], np.conj(amps[c])) * de for c in range(nc))
    G = np.array([[np.sum(np.conj(amps[i]) * amps[j]) * de for j in range(nc)] for i in range(nc)])
    rho_ion = np.sqrt(np.outer(w, w)) * G.T          # ⟨c|ρ_ion|c'⟩ = √(w_c w_c') ⟨ψ_c'|ψ_c⟩
    rho_ion = 0.5 * (rho_ion + rho_ion.conj().T)
    ent = _vn_entropy(rho_e)
    return {"rho_electron": rho_e, "rho_ion": rho_ion, "entanglement_entropy": ent,
            "linear_entropy": float(1.0 - np.real(np.trace(rho_e @ rho_e))),
            "ion_populations": np.real(np.diag(rho_ion)), "channel_overlaps": G}


# ---------------------------------------------------------------------------
# D.2 RABBITT confounders and systematic propagation
# ---------------------------------------------------------------------------

def rabbitt_classical_contrast(omega: float, delay_jitter: float = 0.0, cep_jitter: float = 0.0,
                               intensity_jitter_rel: float = 0.0, phase_intensity_slope: float = 0.0) -> dict:
    """Sideband-contrast reduction factors of classical IR noise: delay
    jitter σ_τ → e^{−(2ω)²σ_τ²/2}; CEP jitter σ_φ → e^{−2σ_φ²}; intensity
    jitter with a phase slope ∂φ/∂(I/I₀) → e^{−(slope σ_I)²/2}."""
    f_tau = np.exp(-0.5 * (2 * omega * delay_jitter) ** 2)
    f_cep = np.exp(-2.0 * cep_jitter**2)
    f_int = np.exp(-0.5 * (phase_intensity_slope * intensity_jitter_rel) ** 2)
    return {"factor_delay": float(f_tau), "factor_cep": float(f_cep), "factor_intensity": float(f_int),
            "total_factor": float(f_tau * f_cep * f_int)}


def rabbitt_contrast_discrimination(observed_contrasts: dict, g1_quantum: dict, omega: float,
                                    n_delay_jitter: int = 101) -> dict:
    """Given observed sideband contrasts (keyed by sideband order) and the
    quantum prediction per sideband (``|g¹_{q,q+2}|`` for harmonics of equal
    intensity; in general the contrast of
    :func:`ultrafastq.atto_interferometry.quantum_rabbitt_sidebands`, ``|g¹|``
    times the two-path factor of the intensities), find the best
    single-parameter classical jitter model (delay jitter, common to all
    sidebands) and report whether the order dependence of the observed
    contrast is explained by it: the residual of the classical fit versus
    the residual of the quantum g¹ model."""
    orders = sorted(observed_contrasts)
    obs = np.array([observed_contrasts[q] for q in orders])
    g1 = np.array([abs(g1_quantum[q]) for q in orders])
    best = None
    for st in np.linspace(0.0, 3.0 / (2 * omega), n_delay_jitter):
        f = rabbitt_classical_contrast(omega, delay_jitter=st)["total_factor"]
        res = float(np.sum((obs - f) ** 2))
        if best is None or res < best[1]:
            best = (st, res)
    res_q = float(np.sum((obs - g1) ** 2))
    return {"best_delay_jitter": best[0], "classical_residual": best[1], "quantum_residual": res_q,
            "classical_preferred": bool(best[1] < res_q),
            "note": "classical jitter multiplies every sideband by the same factor (CEP) or by a smooth "
                    "(2ω)² law; a pair-dependent contrast pattern points to the harmonics' cross-coherence"}


def propagate_systematics(trace: dict, kappa_rel_sigma: float = 0.02, sigma0_abs_sigma: float = 0.0,
                          n_samples: int = 400, rng: Optional[np.random.Generator] = None) -> dict:
    """Monte-Carlo propagation of systematic uncertainties of κ (relative)
    and σ₀² (absolute) into the vacuum-units retrieval of a streaking
    trace: the spread of the retrieved minimum quadrature variance."""
    from ..quantum_streaking import second_moment_2omega
    rng = np.random.default_rng(0) if rng is None else rng
    base = second_moment_2omega(trace)["var_min"]
    vals = []
    for _ in range(int(n_samples)):
        tr = dict(trace)
        tr["coupling"] = trace["coupling"] * (1.0 + kappa_rel_sigma * rng.normal())
        tr["sigma0_sq"] = trace["sigma0_sq"] + sigma0_abs_sigma * rng.normal()
        vals.append(second_moment_2omega(tr)["var_min"])
    vals = np.array(vals)
    return {"var_min": float(base), "systematic_sigma": float(np.std(vals)),
            "var_min_interval_95": (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))),
            "vacuum_excluded_at_95": bool(np.percentile(vals, 97.5) < 0.5)}
