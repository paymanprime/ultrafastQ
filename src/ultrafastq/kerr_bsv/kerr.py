# SPDX-License-Identifier: MIT
"""Kerr-induced deterministic non-Gaussianity of bright squeezed vacuum.

After Rasputnyi, Karuseichyk, Leuchs, Tani, Seletskiy & Chekhova,
"Kerr-induced non-Gaussianity of a bright ultrafast quantum state",
Optica 13, 1232 (2026), doi:10.1364/OPTICA.599324 (preprint
arXiv:2512.17797, "Kerr-induced non-Gaussianity of ultrafast bright
squeezed vacuum") — PEER-REVIEWED, status verified 2026-09-02:
a Kerr medium writes each shot's own intensity onto its phase,
``α → α e^{iγ|α|²}`` (Δφ = 2π n₂ I L / λ), shearing the BSV Gaussian
into the characteristic 'S'-shaped Husimi — DETERMINISTIC
non-Gaussianity (no post-selection), sampled shot-by-shot with an
f-2f interferometer. Paper metadata: 25-fs BSV pulses, N ~ 10¹²
photons.

Exact structural facts implemented and tested:

* The Kerr unitary commutes with n̂: |α′|² = |α|² IDENTICALLY —
  photon statistics (P(n), g², mode number) are exactly invariant;
  only the phase-space SHAPE changes.
* Small-γ analytics for the antisqueezed quadrature x ~ N(0, v):
  ``⟨x p′⟩ = 3γv²`` (the leading odd cross-moment) and the conditional
  mean ``⟨p′|x⟩ = γx³ + γv_⊥ x`` — the cubic coefficient of the S IS γ.
* Multimode structure (regime-dependent): the Kerr phase of a shot
  is γ I_tot, so the other modes add the phase γ I_rest to the observed
  mode.  At small γ this leaves the cubic coefficient at c₃ = γ and adds
  γ⟨I_rest⟩ to the linear one, c₁ = γ(v_⊥ + ⟨I_rest⟩) (a rotation by
  the mean extra phase); beyond that the random phase γ I_rest rotates
  and smears the S, and the fitted cubic of one mode falls below the
  single-mode one (at r = 1.5, γ = 0.02, three extra modes: 0.3 of it,
  where the coherence factor |⟨e^{iγ I_rest}⟩| =
  Π[(1+4γ²v²)(1+4γ²v_⊥²)]^{−1/4} is 0.97, so that factor is no law for
  the fitted cubic; corrected).  At FIXED nonlinear
  phase γ⟨I_tot⟩ (the experiment's knob), more modes REDUCE the relative
  intensity noise (Var I/⟨I⟩² = 2/M-like), so the S is STABILIZED
  against phase wrapping — single-mode BSV at S-onset wraps hardest.
* Loss honesty (the paper's theory core): lossy BSV is NOT classically
  modulated light but a rigorous MIXTURE OF PURE SQUEEZED COHERENT
  STATES — :func:`squeezed_coherent_mixture_decomposition` gives the
  component squeezing (equal to the propagation module's
  absorption-channel r_eff = −½ln(ηe^{−2r}+1−η), a cross-module
  identity) and the displacement spread along the antisqueezed axis;
  Wigner negativity is NOT observable for the mixture (flagged), while
  the pure components carry loss-tolerant Kerr-induced negativity.

Reuses: the α-unit Husimi sampler convention of
:mod:`ultrafastq.chiral_qhhg`, `bsv_source` mode structure,
`analysis` estimators, and the `propagation` loss algebra.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# physical Kerr phase
# ---------------------------------------------------------------------------

def kerr_phase(intensity_w_m2: float, n2_m2_w: float, length_m: float,
               wavelength_m: float) -> float:
    """Self-phase-modulation phase Δφ = 2π n₂ I L / λ."""
    return float(2.0 * np.pi * n2_m2_w * intensity_w_m2 * length_m
                 / wavelength_m)


# ---------------------------------------------------------------------------
# BSV Husimi ensemble and the Kerr map
# ---------------------------------------------------------------------------

def sample_bsv_husimi(r: float, n_modes: int = 1,
                      n_samples: int = 200000,
                      rng: Optional[np.random.Generator] = None
                      ) -> np.ndarray:
    """Husimi samples of (multimode) BSV in α units, ANTISQUEEZED
    along x: per-axis variances ((e^{+2r}+1)/4, (e^{−2r}+1)/4);
    vacuum floor ½ per axis. Shape (n_modes, n_samples)."""
    rng = rng or np.random.default_rng(0)
    sx = np.sqrt(0.25 * (np.exp(+2 * r) + 1.0))
    sy = np.sqrt(0.25 * (np.exp(-2 * r) + 1.0))
    return (rng.normal(0.0, sx, (n_modes, n_samples))
            + 1j * rng.normal(0.0, sy, (n_modes, n_samples)))


def kerr_map_ensemble(samples: np.ndarray,
                      kerr_gamma: float) -> dict:
    """Apply the mean-field Kerr map: common SPM phase from the TOTAL
    shot intensity, ``c_k → c_k e^{iγ I_tot}``. Valid for bright light
    (quantum Kerr corrections O(1/n̄)). Intensities are returned
    unchanged — the exact invariance anchor."""
    samples = np.atleast_2d(samples)
    I_tot = np.sum(np.abs(samples) ** 2, axis=0)
    out = samples * np.exp(1j * kerr_gamma * I_tot)[None, :]
    return {
        "samples": out,
        "intensity": I_tot,
        "kerr_gamma": float(kerr_gamma),
    }


# ---------------------------------------------------------------------------
# the S-shaped Husimi and its witnesses
# ---------------------------------------------------------------------------

def husimi_s_shape(samples: np.ndarray, n_bins: int = 40,
                   grid_extent: Optional[float] = None, r2_min: float = 0.9) -> dict:
    """Husimi histogram + conditional-mean shape analysis of one mode.

    The S is quantified by the cubic fit of ⟨p|x⟩ = c₁x + c₃x³: for a single Kerr-sheared mode ``c₃ = γ`` exactly (small
    phase) and ``c₁ = γ v_⊥``. Returns the 2D histogram, the fitted (c₁, c₃), the fit R², and an ``s_shaped`` flag: the
    cubic term is visible (its contribution at 3σ_x exceeds 5 % of 3σ_p) AND the cubic fit explains the conditional mean
    (R² ≥ ``r2_min``, default 0.9). For r = 1.5 the cubic explains the conditional mean (R² > 0.99) up to γ⟨I⟩ ≈ 0.1,
    with c₃ = γ to 5 % up to about 0.03 (the phase of the brightest shots then raises it, to 1.4γ at 0.1), and fails
    from about 0.2 (R² 0.65), where that phase wraps.
    """
    s = np.asarray(samples).ravel()
    x, p = np.real(s), np.imag(s)
    ext = grid_extent or 3.5 * x.std()
    edges = np.linspace(-ext, ext, n_bins + 1)
    H, xe, pe = np.histogram2d(x, p, bins=[edges,
                                           np.linspace(-ext, ext,
                                                       n_bins + 1)])
    centers, means, counts = [], [], []
    for i in range(n_bins):
        m = (x >= edges[i]) & (x < edges[i + 1])
        if m.sum() > 50:
            centers.append(0.5 * (edges[i] + edges[i + 1]))
            means.append(p[m].mean())
            counts.append(m.sum())
    xc = np.array(centers)
    pm = np.array(means)
    w = np.sqrt(np.array(counts, dtype=float))
    # count-weighted lstsq: unweighted bin means give the sparse
    # high-leverage tail bins outsized influence on the cubic term
    M = np.column_stack([xc, xc**3])
    coef, res, _, _ = np.linalg.lstsq(M * w[:, None], pm * w,
                                      rcond=None)
    fit = M @ coef
    ss_tot = float(np.sum((pm - pm.mean()) ** 2))
    r2 = float(1.0 - np.sum((pm - fit) ** 2) / ss_tot) if ss_tot > 0 \
        else 0.0
    return {
        "histogram": H,
        "x_edges": xe,
        "p_edges": pe,
        "linear_coeff": float(coef[0]),
        "cubic_coeff": float(coef[1]),
        "fit_r2": r2,
        "r2_min": float(r2_min),
        "s_shaped": bool(abs(coef[1]) * (3.0 * x.std()) ** 3
                         > 3.0 * p.std() * 0.05 and r2 >= float(r2_min)),
    }


def nongaussianity_measures(samples: np.ndarray) -> dict:
    """Deterministic non-Gaussianity witnesses of one mode: the odd
    cross-moment ⟨xp⟩ (small-γ law 3γv²), the third cross-cumulant
    ⟨x³p⟩ − 3v⟨xp⟩, and the excess kurtosis of p. All vanish for any
    Gaussian state (γ = 0 null)."""
    s = np.asarray(samples).ravel()
    x, p = np.real(s), np.imag(s)
    x = x - x.mean()
    p = p - p.mean()
    v = float(np.var(x))
    xp = float(np.mean(x * p))
    x3p = float(np.mean(x**3 * p) - 3.0 * v * xp)
    kurt = float(np.mean(p**4) / np.var(p) ** 2 - 3.0)
    return {
        "xp_moment": xp,
        "cubic_cross_cumulant": x3p,
        "excess_kurtosis_p": kurt,
        "x_variance": v,
    }


# ---------------------------------------------------------------------------
# f-2f single-shot sampling and retrieval
# ---------------------------------------------------------------------------

def f2f_single_shot(samples: np.ndarray, kerr_gamma: float,
                    phase_noise: float = 0.0,
                    rng: Optional[np.random.Generator] = None) -> dict:
    """Simulated f-2f records: per shot (I_k, φ_k = γI_k + noise).
    The intensity-dependent nonlinear phase is the paper's direct
    statistical observable."""
    rng = rng or np.random.default_rng(1)
    samples = np.atleast_2d(samples)
    I = np.sum(np.abs(samples) ** 2, axis=0)
    phi = kerr_gamma * I + rng.normal(0.0, phase_noise, len(I))
    return {"intensity": I, "phase": phi}


def retrieve_kerr_constant(records: dict) -> dict:
    """Regress φ vs I → γ (with intercept), plus correlation and R²."""
    I, phi = records["intensity"], records["phase"]
    M = np.column_stack([I, np.ones_like(I)])
    (g, b), res, _, _ = np.linalg.lstsq(M, phi, rcond=None)
    corr = float(np.corrcoef(I, phi)[0, 1])
    return {"gamma": float(g), "offset": float(b),
            "correlation": corr}


# ---------------------------------------------------------------------------
# the mixture-of-squeezed-coherent-states decomposition
# ---------------------------------------------------------------------------

def squeezed_coherent_mixture_decomposition(r: float,
                                            eta: float = 1.0) -> dict:
    """Lossy BSV as a mixture of PURE squeezed coherent states.

    Lossy-BSV covariance diag(v_min, v_max) with
    v_min = (ηe^{−2r} + 1 − η)/2: take the component squeezing to
    absorb ALL of v_min — ``r_c = −½ ln(ηe^{−2r} + 1 − η)`` (EXACTLY
    the propagation module's absorption-channel effective squeezing) —
    and spread the component displacements along the antisqueezed axis
    with variance ``V_spread = v_max − e^{+2r_c}/2 ≥ 0``. η = 1 → a
    single pure component (BSV itself). The MIXTURE's Wigner
    negativity is not observable (flagged); the pure components carry
    the loss-tolerant Kerr-induced negativity (the paper's theory
    core).
    """
    eta = float(eta)
    v_min = 0.5 * (eta * np.exp(-2 * r) + 1.0 - eta)
    v_max = 0.5 * (eta * np.exp(+2 * r) + 1.0 - eta)
    r_c = -0.5 * np.log(2.0 * v_min)
    spread = v_max - 0.5 * np.exp(+2.0 * r_c)
    return {
        "component_squeezing": float(r_c),
        "displacement_variance": float(max(spread, 0.0)),
        "valid": bool(spread >= -1e-12),
        "pure_single_component": bool(abs(spread) < 1e-12),
        "wigner_negativity_observable_mixture": False,
        "negativity_carrier": "pure squeezed-coherent components "
                              "(Kerr-induced, loss-tolerant)",
    }


def rasputnyi2026_preset() -> dict:
    """Demo parameters in the regime of arXiv:2512.17797 (Optica 13, 1232 (2026)):
    25-fs BSV, N ~ 10¹² photons (r_phys ≈ arcsinh(√N) ≈ 14.5), the paper's.
    Sampling uses a scaled ensemble (r_sample = 1.5) and a chosen Kerr
    constant, γ⟨I⟩ = 1 (a mean nonlinear phase of 1 rad; the records give
    the photon number and the duration, not the phase).

    Where the S of this mean-field model appears: the cubic conditional mean that defines the S explains the sampled
    Husimi (R² > 0.99) for γ⟨I⟩ ≲ 0.1, with c₃ = γ to 5 % up to about 0.03; by γ⟨I⟩ ≈ 0.2 the phase γI of the brightest
    shots wraps (R² 0.65), and at the preset's γ⟨I⟩ = 1 the Husimi is a wrapped spiral, not an S (R² = −0.44,
    ``husimi_s_shape`` gives ``s_shaped`` False). The S is at ``0.02 * kerr_gamma`` (the onset the record
    ``rasputnyi2026/deterministic_s_shape`` tests) up to about ``0.1 * kerr_gamma``."""
    r_s = 1.5
    mean_I = 0.25 * (np.exp(3.0) + np.exp(-3.0) + 2.0)
    return {
        "r_sample": r_s,
        "kerr_gamma": float(1.0 / mean_I),
        "pulse_duration_fs": 25.0,
        "photons_per_pulse": 1e12,
        "r_physical": float(np.arcsinh(np.sqrt(1e12))),
        "reference": "Optica 13, 1232 (2026); arXiv:2512.17797 -- PEER-REVIEWED",
    }
