# SPDX-License-Identifier: MIT
"""Measurement schemes: a unified toolbox of quantum-optical detection models.

Each function consumes the state representations produced by the drivers
and the :mod:`ultrafastq.states` / :mod:`ultrafastq.qed` layers:

* **Quadrature schemes** act on :class:`~ultrafastq.states.GaussianState`
  or :class:`~ultrafastq.qed.CoherentSuperposition`:
  :func:`homodyne_distribution`, :func:`quadrature_variance`,
  :func:`heterodyne_covariance`, :func:`squeezing_measurement`.
* **Photon-counting schemes** act on photon-number distributions ``P(n)``:
  :func:`g2_inequality`, :func:`emccd_detection`, :func:`hom_coincidence`,
  :func:`condition_on_click`.

All detection models include the standard imperfections (efficiency, dark
counts) where they matter, and every scheme is anchored to an analytic
identity in the test suite (e.g. homodyne variance ``e^{−2r}/2`` for
squeezed vacuum; heterodyne = homodyne + one unit of vacuum; perfect HOM
dip for indistinguishable single photons; Poisson→Poisson under loss).
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
from scipy.special import gammaln

from ..qed.conditioning import CoherentSuperposition
from ..states.core import GaussianState, g2_from_pn, mean_n

# ---------------------------------------------------------------------------
# Quadrature measurements
# ---------------------------------------------------------------------------

def quadrature_variance(state: GaussianState, theta: float = 0.0) -> float:
    """Variance of the rotated quadrature ``x_θ = x cosθ + p sinθ``.

    For squeezed vacuum with squeezing ``r`` along θ = 0 this returns
    ``e^{−2r}/2`` at θ = 0 and ``e^{+2r}/2`` at θ = π/2 — the anchor
    identities of homodyne tomography.
    """
    v = np.array([np.cos(theta), np.sin(theta)])
    return float(v @ state.cov @ v)


def homodyne_distribution(
    state: Union[GaussianState, CoherentSuperposition],
    theta: float = 0.0,
    x_grid: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Homodyne outcome distribution ``P(x_θ)`` at local-oscillator phase θ.

    For Gaussian states the marginal is computed analytically; for coherent
    superpositions it is the numerical marginal of the (exact) Wigner
    function — which for cat states shows the interference oscillations
    that no classical mixture reproduces.

    Returns
    -------
    (x, P) : tuple of numpy.ndarray
        Quadrature axis and normalized distribution.
    """
    if x_grid is None:
        x_grid = np.linspace(-12.0, 12.0, 601)
    if isinstance(state, GaussianState):
        v = np.array([np.cos(theta), np.sin(theta)])
        mu = float(v @ state.mean)
        var = float(v @ state.cov @ v)
        P = np.exp(-((x_grid - mu) ** 2) / (2 * var)) / np.sqrt(
            2 * np.pi * var
        )
        return x_grid, P
    # CoherentSuperposition: rotate the state by −θ (equivalently rotate
    # amplitudes by e^{−iθ}) and marginalize the Wigner over p.
    rot = CoherentSuperposition(
        [a * np.exp(-1j * theta) for a in state.amplitudes],
        list(state.coeffs),
    )
    p_grid = np.linspace(-12.0, 12.0, 601)
    W = rot.wigner(x_grid, p_grid)
    P = np.trapezoid(W, p_grid, axis=0)
    norm = np.trapezoid(P, x_grid)
    return x_grid, P / norm


def heterodyne_covariance(state: GaussianState) -> np.ndarray:
    """Covariance of heterodyne (double-homodyne / Husimi-Q) outcomes.

    Simultaneous measurement of both quadratures adds exactly one unit of
    vacuum noise: ``Σ_het = Σ + ½ I`` — the analytic anchor.  Outcome mean
    equals the state's mean vector.
    """
    return state.cov + 0.5 * np.eye(2)


def mode_resolved_squeezing(cov: np.ndarray, *, threshold: float = 1e-6) -> dict:
    """Per-supermode squeezing (dB) extracted from a measured multimode covariance matrix: the squeezed directions
    of the covariance (``gaussian_multimode.squeezed_supermodes``), the LO combination that measures each, and the
    total noise power the measurement would see in the wrong basis."""
    from ..gaussian_multimode import MultimodeGaussianState
    from ..gaussian_multimode.multipartite import squeezed_supermodes
    st = MultimodeGaussianState(np.zeros(np.asarray(cov).shape[0]), np.asarray(cov, float))
    sm = squeezed_supermodes(st, threshold=threshold)
    rs = np.asarray(sm.get("r", sm.get("squeezings", [])), float)
    return {"squeezing_db": (-20 * np.log10(np.e) * rs).tolist(), "supermodes": sm,
            "n_squeezed": int(rs.size), "note": "each entry is the squeezing a homodyne with the matching LO combination would report"}


def squeezing_measurement(state: GaussianState, *, lo_overlap: float = 1.0, efficiency: float = 1.0,
                          mode_overlap: Optional[float] = None) -> dict:
    """Squeezing and anti-squeezing levels relative to vacuum, in dB.

    The mismatch of the local oscillator with the signal mode is given in one of two ways. ``mode_overlap`` is the
    amplitude overlap xi = |<u_LO|u>|, the definition of ``povm.from_homodyne`` and of the other homodyne functions
    of the library: a loss xi^2. ``lo_overlap`` is the same mismatch as the power overlap |<u_LO|u>|^2 = xi^2, the
    loss itself. An overlap of 0.8 is therefore a transmission of 0.64 as ``mode_overlap`` and of 0.8 as
    ``lo_overlap``; giving both with different losses is refused. ``efficiency`` is the detection efficiency. Both
    act as loss channels on the measured state (``modes.mode_filter`` and ``channels.GaussianChannel.loss``), so a
    mismatched LO reports less squeezing than the source has.

    Diagonalizes the covariance matrix; for pure squeezed vacuum with
    parameter ``r`` this yields ``squeezing_db = −anti_squeezing_db
    = −(20 log₁₀ e) r ≈ −8.686 r`` dB.

    Returns
    -------
    dict
        ``"squeezing_db"`` (negative = below shot noise),
        ``"anti_squeezing_db"``, ``"angle"`` (radians of the squeezed
        principal axis), and ``"purity"``.
    """
    if mode_overlap is not None:
        if not 0.0 < float(mode_overlap) <= 1.0:
            raise ValueError("mode_overlap lies in (0, 1]")
        if lo_overlap < 1.0 and abs(float(lo_overlap) - float(mode_overlap) ** 2) > 1e-12:
            raise ValueError("lo_overlap is mode_overlap**2: give one of the two")
        lo_overlap = float(mode_overlap) ** 2
    if lo_overlap < 1.0 or efficiency < 1.0:
        from ..channels import GaussianChannel
        from ..modes import mode_filter
        eta_total = float(lo_overlap) * float(efficiency)
        ch = mode_filter(float(lo_overlap)).compose(GaussianChannel.loss([float(efficiency)])) if lo_overlap < 1.0 else GaussianChannel.loss([float(efficiency)])
        state = ch.on(state)
        _ = eta_total
    evals, evecs = np.linalg.eigh(state.cov)
    lo, hi = float(evals[0]), float(evals[-1])
    ang = float(np.arctan2(evecs[1, 0], evecs[0, 0]))
    return {
        "squeezing_db": 10.0 * np.log10(lo / 0.5),
        "anti_squeezing_db": 10.0 * np.log10(hi / 0.5),
        "angle": ang,
        "purity": state.purity,
    }


# ---------------------------------------------------------------------------
# Photon-counting measurements
# ---------------------------------------------------------------------------

def g2_inequality(pn: np.ndarray) -> dict:
    """Second-order coherence and the classical inequality ``g⁽²⁾(0) ≥ 1``.

    For classical (P-positive) single-mode light ``g⁽²⁾(0) ≥ 1``;
    sub-Poissonian statistics (``g⁽²⁾ < 1``) certify non-classicality.
    Superbunching beyond thermal (``g⁽²⁾ > 2``) flags squeezed-vacuum-like
    heavy-tailed statistics (BSV: g² → 3).

    Both verdicts need the bound to be crossed by more than the precision of
    the moments, ``tolerance``:

    * round-off: the moments are sums of ``N = len(pn)`` non-negative terms,
      so ``g⁽²⁾`` carries a relative error of order ``N`` machine epsilons;
      the tolerance is ``4 (N + 2) ε g⁽²⁾``;
    * truncation: a distribution cut at ``n_max = N − 1`` misses the mass
      ``δ = |1 − Σ P(n)|`` at ``n ≥ N``; moved there, it changes the moments
      by ``δ N(N−1)`` and ``δ N``, so ``g⁽²⁾`` is uncertain by at least
      ``δ [N(N−1)/⟨n⟩² + 2 g⁽²⁾ N/⟨n⟩]``, which is added.  A distribution
      renormalized after truncation hides its missing mass: pass it
      unnormalized.



    Returns
    -------
    dict
        ``"g2"``, ``"nonclassical"`` (bool, g² < 1 − tolerance),
        ``"superbunched"`` (bool, g² > 2 + tolerance), ``"mean_n"``,
        ``"tolerance"`` and ``"norm_deficit"`` (δ).
    """
    p = np.asarray(pn, dtype=float)
    g2 = g2_from_pn(p)
    nbar = mean_n(p)
    n_terms = p.size
    deficit = abs(1.0 - float(np.sum(p)))
    if not np.isfinite(g2):
        return {"g2": g2, "nonclassical": False, "superbunched": False, "mean_n": nbar, "tolerance": float("nan"),
                "norm_deficit": deficit}
    tol = 4.0 * (n_terms + 2) * np.finfo(float).eps * max(abs(g2), 1.0)
    tol += deficit * (n_terms * (n_terms - 1) / nbar**2 + 2.0 * abs(g2) * n_terms / nbar)
    return {
        "g2": g2,
        "nonclassical": bool(g2 < 1.0 - tol),
        "superbunched": bool(g2 > 2.0 + tol),
        "mean_n": nbar,
        "tolerance": float(tol),
        "norm_deficit": deficit,
    }


def loss_channel(pn: np.ndarray, efficiency: float) -> np.ndarray:
    """Photon-number distribution after a beamsplitter loss ``η``.

    ``P_out(m) = Σ_{n≥m} P(n) C(n, m) η^m (1−η)^{n−m}`` — Bernoulli
    thinning.  Poissonian input stays Poissonian with mean ``η n̄`` (an
    analytic anchor); thermal stays thermal.
    """
    if not 0.0 <= efficiency <= 1.0:
        raise ValueError("efficiency must be in [0, 1]")
    N = len(pn)
    out = np.zeros(N)
    logeta = np.log(efficiency) if efficiency > 0 else -np.inf
    log1m = np.log1p(-efficiency) if efficiency < 1 else -np.inf
    for m in range(N):
        ns = np.arange(m, N)
        if efficiency == 0:
            out[0] = 1.0
            break
        if efficiency == 1:
            out[m] = pn[m]
            continue
        logC = gammaln(ns + 1) - gammaln(m + 1) - gammaln(ns - m + 1)
        out[m] = np.sum(pn[m:] * np.exp(logC + m * logeta + (ns - m) * log1m))
    return out


def emccd_detection(
    pn: np.ndarray,
    efficiency: float = 0.9,
    dark_counts: float = 0.0,
    threshold: int = 1,
) -> dict:
    """EMCCD-style thresholded detection of a photon-number distribution.

    Models the camera pixel as a lossy channel (quantum efficiency)
    followed by Poissonian dark counts and a click threshold — the
    detection chain used in BSV photon-statistics measurements
    (Spasibko et al. 2017) and EMCCD imaging of squeezed light.

    Returns
    -------
    dict
        ``"click_probability"``, ``"detected_pn"`` (post-loss+dark
        distribution), ``"detected_mean"``, ``"detected_g2"``.
    """
    det = loss_channel(pn, efficiency)
    if dark_counts > 0:
        # convolve with Poisson dark distribution
        N = len(det)
        k = np.arange(N)
        dark = np.exp(-dark_counts + k * np.log(dark_counts + 1e-300)
                      - gammaln(k + 1))
        dark /= dark.sum()
        det = np.convolve(det, dark)[:N]
    click = float(det[threshold:].sum())
    return {
        "click_probability": click,
        "detected_pn": det,
        "detected_mean": mean_n(det),
        "detected_g2": g2_from_pn(det),
    }


def condition_on_click(
    pn: np.ndarray, efficiency: float = 1.0
) -> np.ndarray:
    """Posterior photon distribution given a click in a tapped detector.

    ``P(n | click) ∝ P(n) [1 − (1−η)ⁿ]`` — heralding raises the mean photon
    number (analytic anchor: for a small tap, η → 0, the posterior is the
    size-biased law n P(n)/⟨n⟩ with mean ⟨n²⟩/⟨n⟩, which is 2n̄ + 1 for
    thermal light of mean n̄ and n̄ + 1 for Poissonian light; a larger tap
    raises it less).  This is the photon-counting analog of the
    HHG-conditioning operation in :mod:`ultrafastq.qed`.
    """
    n = np.arange(len(pn))
    weight = 1.0 - (1.0 - efficiency) ** n
    post = pn * weight
    s = post.sum()
    if s <= 0:
        raise ValueError("state has zero click probability")
    return post / s


# ---------------------------------------------------------------------------
# Hong–Ou–Mandel interferometry
# ---------------------------------------------------------------------------

def _bs_fock_probs(n: int, m: int, N_out: int) -> np.ndarray:
    """Output distribution P(j photons in port 1) for Fock |n, m⟩ on 50:50 BS."""
    total = n + m
    amps = np.zeros(total + 1, dtype=complex)
    for p in range(n + 1):
        for q in range(m + 1):
            j = p + q
            logmag = (
                0.5 * (gammaln(j + 1) + gammaln(total - j + 1)
                       - gammaln(n + 1) - gammaln(m + 1))
                + gammaln(n + 1) - gammaln(p + 1) - gammaln(n - p + 1)
                + gammaln(m + 1) - gammaln(q + 1) - gammaln(m - q + 1)
                - 0.5 * total * np.log(2.0)
            )
            amps[j] += (-1.0) ** (m - q) * np.exp(logmag)
    probs = np.abs(amps) ** 2
    out = np.zeros(N_out)
    out[: len(probs)] = probs[:N_out]
    return out


def _split_dist_probs(n: int, m: int, N_out: int) -> np.ndarray:
    """Distinguishable photons: independent binomial 50/50 splitting."""
    from scipy.stats import binom

    j1 = binom.pmf(np.arange(n + 1), n, 0.5)
    j2 = binom.pmf(np.arange(m + 1), m, 0.5)
    conv = np.convolve(j1, j2)
    out = np.zeros(N_out)
    out[: len(conv)] = conv[:N_out]
    return out


def hom_coincidence(
    pn_a: np.ndarray,
    pn_b: np.ndarray,
    indistinguishability: float = 1.0,
) -> dict:
    """Hong–Ou–Mandel coincidence statistics for two independent sources.

    The two (phase-averaged, Fock-diagonal) inputs interfere on a 50:50
    beamsplitter; threshold detectors on both outputs register a
    coincidence when each receives at least one photon.  Partial mode
    overlap is modeled by mixing the interfering and distinguishable
    channels with weight ``indistinguishability``.

    Analytic anchors (in the test suite): for single photons ``|1,1⟩`` the
    coincidence probability is 0 at unit indistinguishability (the HOM dip)
    and 1/2 for distinguishable photons; for phase-averaged coherent states
    of n̄ photons each the dip visibility with threshold detectors is
    ``1 − [1 − 2e^(−n̄) I₀(n̄) + e^(−2n̄)]/(1 − e^(−n̄))²``: 1/2 for weak
    light, 0.497 at n̄ = 0.5 and 0.463 at n̄ = 2.

    Returns
    -------
    dict
        ``"p_coincidence"`` (at the stated indistinguishability),
        ``"p_coincidence_distinguishable"`` (baseline far from the dip),
        ``"visibility"`` = 1 − p_c/p_dist.
    """
    if not 0.0 <= indistinguishability <= 1.0:
        raise ValueError("indistinguishability must be in [0, 1]")
    Na, Nb = len(pn_a), len(pn_b)
    N_out = Na + Nb
    p_int, p_dist = 0.0, 0.0
    for n in range(Na):
        if pn_a[n] < 1e-15:
            continue
        for m in range(Nb):
            w = pn_a[n] * pn_b[m]
            if w < 1e-15 or n + m == 0:
                continue
            pj_i = _bs_fock_probs(n, m, N_out)
            pj_d = _split_dist_probs(n, m, N_out)
            # coincidence: 1 ≤ j ≤ n+m−1 (both ports occupied)
            tot = n + m
            p_int += w * pj_i[1:tot].sum()
            p_dist += w * pj_d[1:tot].sum()
    v = indistinguishability
    p_c = v * p_int + (1.0 - v) * p_dist
    vis = 1.0 - p_c / p_dist if p_dist > 0 else 0.0
    return {
        "p_coincidence": float(p_c),
        "p_coincidence_distinguishable": float(p_dist),
        "visibility": float(vis),
    }
