# SPDX-License-Identifier: MIT
"""Chaotic (thermal-like) multimode source statistics: FEL/SASE pulses as M modes, HBT contrast and its inversion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln


@dataclass(frozen=True)
class ChaoticSource:
    """M equally weighted chaotic modes with total mean photon number ``mean_photons``."""

    n_modes: float
    mean_photons: float

    def photon_distribution(self, n_max: int, *, truncate: bool = False) -> np.ndarray:
        """Negative binomial with M 'cells' on 0..n_max: P(n) = Γ(n+M)/(Γ(M) n!) (n̄/M)^n / (1 + n̄/M)^(n+M).

        The probabilities are the source's: they are not renormalized on the window.  A cutoff that leaves out more
        than 10⁻⁶ of the probability is refused (``ValueError``, naming the cutoff that is needed), as
        :func:`ultrafastq.xray_qo.fel_photon_statistics` refuses it, because the mean and the g⁽²⁾ of a truncated law are
        not the source's (one mode of 50 photons cut at 100 and renormalized has a mean of 34 and g⁽²⁾ = 1.57, against
        50 and 2).  ``truncate=True`` returns the window as it is, for a plot of the head of the law; its sum is the
        probability the window holds."""
        from .nuclear import FEL_TRUNCATION, _fel_cutoff
        n = np.arange(int(n_max) + 1)
        M, nb = float(self.n_modes), float(self.mean_photons)
        logp = gammaln(n + M) - gammaln(M) - gammaln(n + 1) + n * np.log(nb / M) - (n + M) * np.log1p(nb / M)
        p = np.exp(logp)
        kept = float(p.sum())
        if not truncate and not kept >= 1.0 - FEL_TRUNCATION:
            need = _fel_cutoff("sase", nb, M, int(n_max))
            raise ValueError(f"n_max = {n_max} leaves out {1.0 - kept:.2g} of the probability of this chaotic source "
                             f"(M = {M:g}, mean {nb:g} photons): its mean and g2 would be those of a truncated law. "
                             f"Pass n_max >= {need}, or truncate=True for the window as it is.")
        return p

    def intensity_distribution(self, grid: np.ndarray) -> np.ndarray:
        """Gamma law of shape M for the pulse energy, normalized on the grid."""
        x = np.asarray(grid, float)
        M = float(self.n_modes)
        mean = float(self.mean_photons)
        p = np.exp((M - 1) * np.log(np.maximum(x, 1e-300)) - M * x / mean + M * np.log(M / mean) - gammaln(M))
        return p / np.trapezoid(p, x)

    def g2(self) -> float:
        return 1.0 + 1.0 / float(self.n_modes)

    def ensemble(self, n_nodes: int = 24):
        """The intensity ensemble of the source on the generalized-ensemble core (Gauss–gamma nodes).

        n Gauss–Laguerre nodes average every polynomial in the intensity of degree up to 2n − 1 exactly, so with the
        default 24 the moments ⟨Iᵏ⟩ (g⁽ᵏ⁾, the multiphoton boosts Γ(M + k)/(Γ(M)Mᵏ)) are exact for k ≤ 47.  A count
        distribution averaged over the ensemble, P(k) = ⟨Poisson(k; λ(I))⟩ (`strong_field.compound_electron_distribution`),
        is not a polynomial average, and its tail converges far more slowly in n, the more so for few modes and a
        nonlinear λ(I).  For M = 1 and λ = 2I² (mean 4 counts), 24 nodes give P(k) to 3 % at k = 5, 16 % at k = 12 and
        36 % at k = 25; 96 nodes reach 0.2 % at k = 25 and 2 % at k = 50, 160 nodes 1e-5 at k = 25 and 6e-4 at k = 50,
        320 nodes 2e-7 at k = 50.  For M = 8 the same law needs only 24 nodes for 2e-6 at k = 25 (1e-3 at k = 50), and
        a linear λ = 2I at M = 1 gives 4e-7 with 24.  Check a tail by doubling ``n_nodes``."""
        from ..ensembles import gauss_gamma_nodes
        return gauss_gamma_nodes(float(self.n_modes), float(self.mean_photons), n_nodes)

    def degeneracy(self, bandwidth: float, duration: float, transverse_modes: float = 1.0) -> float:
        """Photons per coherence cell: n̄ / (M_longitudinal · M_transverse) with M_longitudinal ≈ bandwidth · duration."""
        m_long = max(float(bandwidth) * float(duration), 1.0)
        return float(self.mean_photons) / (m_long * float(transverse_modes))


def hbt_contrast(source: ChaoticSource, *, resolution_modes: float = 1.0) -> dict:
    """Measured intensity-correlation contrast g⁽²⁾(0) − 1 = 1/M, reduced by the detector's finite resolution
    (which integrates over ``resolution_modes`` further modes)."""
    m_eff = float(source.n_modes) * float(resolution_modes)
    return {"contrast": 1.0 / m_eff, "ideal_contrast": 1.0 / float(source.n_modes), "resolution_factor": 1.0 / float(resolution_modes)}


def mode_number_from_contrast(contrast: float, *, resolution_modes: float = 1.0) -> dict:
    """Invert the measured contrast to the mode number, stating the resolution bias that the inversion removes."""
    m_measured = 1.0 / float(contrast)
    m_true = m_measured / float(resolution_modes)
    return {"n_modes": m_true, "apparent_n_modes": m_measured, "resolution_bias": m_measured - m_true}


def seeded_vs_sase(seeded: ChaoticSource, sase: ChaoticSource) -> dict:
    """Intensity-correlation (HBT) contrast g⁽²⁾(0) − 1 of seeded and SASE pulses (Gorobtsov et al., Nat. Commun. 9,
    4498 (2018)).  SASE pulses are chaotic, contrast 1/M for M modes.  A seeded FEL approaches laser statistics
    (g⁽²⁾(0) → 1), so its contrast is lower than SASE's; written as a ``ChaoticSource``, its residual contrast is an
    apparent mode number 1/contrast larger than SASE's, a measure of its residual intensity fluctuations and not a count
    of longitudinal modes (a seeded pulse is close to one).  Returns both contrasts, ``contrast_ratio`` = seeded / SASE
    (below one when the seeded light is closer to a laser) and ``seeded_closer_to_laser``.

"""
    c_seeded, c_sase = 1.0 / float(seeded.n_modes), 1.0 / float(sase.n_modes)
    return {"contrast_seeded": c_seeded, "contrast_sase": c_sase, "contrast_ratio": float(sase.n_modes) / float(seeded.n_modes),
            "seeded_closer_to_laser": bool(c_seeded < c_sase),
            "note": "a seeded FEL approaches laser statistics (g2(0) -> 1), so its intensity-correlation contrast is lower than SASE's; "
                    "its apparent chaotic mode number 1/contrast is not a count of longitudinal modes"}


def xray_pair_source(gain: float, *, phase_mismatch: float = 0.0, length: float = 1.0, efficiency: float = 1.0) -> dict:
    """X-ray parametric down-conversion as a two-mode squeezed vacuum whose effective gain carries the sinc² phase
    matching of the crystal (Shwartz 2012; Sofer 2019): the pair rate |M|², the heralded signal state on an idler
    click (a signed sum of Gaussians) and its sub-Poissonian signature (Fano factor of the heralded photon number
    below one; Sofer, Strizhevsky, Schori, Tamasaku & Shwartz, Phys. Rev. X 9, 031033 (2019)).

    The idler detector clicks with probability 1 − (1 − η)ⁿ on n photons (η = ``efficiency``), so the heralded signal
    law is p_n ∝ λⁿ − μⁿ with λ = tanh²r_eff and μ = λ(1 − η): mean (1 − λμ)/((1 − λ)(1 − μ)) and Fano factor
    ``heralded_fano`` = (λ + μ − 4λμ + λ²μ + λμ²)/((1 − λ)(1 − μ)(1 − λμ)), which is λ/(1 − λ) = sinh²r_eff for η = 1
    and tends to 2λ/(1 − λ²) as η → 0."""
    from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
    from ..nongaussian import herald_click
    r_eff = float(gain) * float(np.sinc(phase_mismatch * length / (2 * np.pi)))
    tm = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r_eff))
    pairs = float(np.sinh(r_eff) ** 2)
    h = herald_click(tm, [0], [1], efficiency=efficiency)
    st = h["state"]
    # heralded photon statistics from the signed mixture: <n> and <n^2> from the two Gaussian components
    n_mean = float(st.mean_photon_number())
    x = np.linspace(-6, 6, 241)
    W = st.wigner(x, x)
    w0 = float(W[120, 120])
    # Fano factor of the heralded state in closed form: p_n ∝ λ^n - μ^n with μ = λ(1 - η), the idler click thinning
    # (the moment differences factored by λ - μ, so a small efficiency does not cancel digits)
    lam = float(np.tanh(r_eff) ** 2)
    mu = lam * (1.0 - float(efficiency))
    if lam > 0 and lam > mu:
        fano = float((lam + mu - 4 * lam * mu + lam**2 * mu + lam * mu**2) / ((1 - lam) * (1 - mu) * (1 - lam * mu)))
    else:
        fano = float("nan")
    return {"effective_gain": r_eff, "pairs_per_shot": pairs, "herald_probability": h["herald_probability"], "heralded_state": st,
            "heralded_mean_photons": n_mean, "heralded_fano": fano, "wigner_origin": w0, "sub_poissonian": bool(fano < 1.0),
            "photon_like": bool(w0 < 0.0)}


__all__ = ["ChaoticSource", "hbt_contrast", "mode_number_from_contrast", "seeded_vs_sase", "xray_pair_source"]
