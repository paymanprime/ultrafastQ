# SPDX-License-Identifier: MIT
"""Electron-heralded non-classical light (Arend, Huang, Feist, Yang, Henke, Qiu, Jeng, Raja, Haindl, Wang, Kippenberg
& Ropers, 'Electrons herald non-classical light', Nat. Phys. 21, 1855 (2025); arXiv:2409.11300).

A free electron passing a dielectric waveguide exchanges energy with it in quanta of ħω.  The Q-PINEM scattering
operator S = exp(g b†a − g* b a†), with b the unitary shift of the electron's energy ladder, displaces the optical mode
by an amount conditioned on the electron's energy; when the mode starts in vacuum the joint state of one electron and
the mode is exactly

    |Ψ⟩ = e^{−|g|²/2} Σ_n gⁿ/√(n!) |n⟩_photon ⊗ |E₀ − nħω⟩_electron,       ⟨n⟩ = |g|²,

with g the single-electron coupling.  (The phase of g is a convention: `dynamics.QPinemInteraction` gives the
amplitudes of −g* and `hybrid.PINEMSource` those of −ig*; the probabilities are the same.)  Each quantum the electron
loses appears as one photon, so the joint electron-loss / photon-number distribution is diagonal.  Three things follow,
and they are what the reference measures.  The electron's energy-loss spectrum and the unheralded light are Poissonian,
P(n) = e^{−|g|²}|g|^{2n}/n!, with g⁽²⁾(0) = 1: the photon mode alone is a phase-randomised coherent state, since the
electron keeps the phase.  Conditioning on a loss of n quanta leaves the photon mode in the Fock state |n⟩, whose
g⁽²⁾(0) is 1 − 1/n: zero for a single-quantum loss, the antibunching the reference reports in its Hanbury Brown–Twiss
measurement, and ½ for a two-quantum loss, the "pronounced two-photon coincidences".  The electron–photon cross
correlation is 1 + 1/⟨n⟩ against the classical (Cauchy–Schwarz) bound √(g⁽²⁾_e g⁽²⁾_γ) = 1.  Detection loss cannot
spoil the heralded g⁽²⁾, since a lossy Fock state keeps its g⁽²⁾; only uncorrelated background can, and the module
gives the measured value as a function of that background.

For contrast the same electron in a *driven* mode shows the familiar photon-induced near-field (PINEM) ladder, with
gain and loss sidebands of weight |J_n(2|g|)|², which carries no such correlation.

The photon number is truncated at ``n_max``; every function of the joint state refuses (``ValueError``) a truncation
that drops more than 1e-9 of the Poisson weight, P(n > n_max) > 1e-9, and names the n_max that is enough.  The
functions that return moments (``unheralded_statistics``, ``electron_photon_correlation``) also refuse a truncation that
drops more than 1e-10 of the second factorial moment ⟨n(n−1)⟩ (its share beyond n_max is P(n > n_max − 2)), so the
moments they return hold to that precision: a moment weighs the tail more than a probability does.

The library's exact engines (`hybrid.PINEMSource`, `dynamics.QPinemInteraction`) and the reference's own model give the
Poisson state; the heralded Fock states and the detection functions (`photon_statistics`, `measured_g2`,
`hbt_simulation`, `klyshko_efficiency`) are unchanged."""

from __future__ import annotations

import numpy as np

_TRUNCATION_TOLERANCE = 1e-9            # probability dropped by the truncation
_MOMENT_TOLERANCE = 1e-10               # share of <n(n-1)> dropped, for the functions that return moments
_FLAG_TOLERANCE = 1e-9                  # a non-classicality flag needs a margin above the precision of the moments


def _dropped_weight(mean_photons: float, n_max: int, order: int = 0) -> float:
    """Share of the factorial moment ⟨n(n−1)…(n−order+1)⟩ of a Poisson law beyond n_max, P(n > n_max − order)
    (regularised lower incomplete gamma function; order 0 is the probability P(n > n_max))."""
    from scipy.special import gammainc
    k = int(n_max) - int(order)
    if mean_photons <= 0:
        return 0.0
    return 1.0 if k < 0 else float(gammainc(k + 1, float(mean_photons)))


def _required_n_max(mean_photons: float, order: int = 0, tol: float = _TRUNCATION_TOLERANCE) -> int:
    n = int(order)
    while _dropped_weight(mean_photons, n, order) > tol:
        n += 1
    return n


def _poisson_amplitudes(coupling: complex, n_max: int, phase: float = 0.0, *, moments: bool = False) -> np.ndarray:
    """c_n = e^{−|g|²/2} (g e^{iφ})ⁿ/√(n!) for n = 0..n_max, renormalised after the truncation guard (with ``moments``
    also the guard on the dropped share of ⟨n(n−1)⟩)."""
    from scipy.special import gammaln
    n_max = int(n_max)
    if n_max < 0:
        raise ValueError(f"n_max must be >= 0, got {n_max}")
    g = complex(coupling) * np.exp(1j * float(phase))
    mean = abs(g) ** 2
    dropped = _dropped_weight(mean, n_max)
    if dropped > _TRUNCATION_TOLERANCE:
        raise ValueError(f"n_max = {n_max} drops a Poisson weight P(n > n_max) = {dropped:.2e} > "
                         f"{_TRUNCATION_TOLERANCE:.0e} at <n> = |g|^2 = {mean:.4g}; use n_max >= {_required_n_max(mean)}")
    if moments:
        share = _dropped_weight(mean, n_max, 2)
        if share > _MOMENT_TOLERANCE:
            need = _required_n_max(mean, 2, _MOMENT_TOLERANCE)
            raise ValueError(f"n_max = {n_max} drops {share:.2e} of the second factorial moment <n(n-1)> > "
                             f"{_MOMENT_TOLERANCE:.0e} at <n> = |g|^2 = {mean:.4g}, so the returned moments would be off by "
                             f"about as much; use n_max >= {need}")
    n = np.arange(n_max + 1)
    c = np.zeros(n_max + 1, dtype=complex)
    if mean == 0.0:
        c[0] = 1.0
        return c
    log_mag = -0.5 * mean + n * np.log(abs(g)) - 0.5 * gammaln(n + 1.0)
    c = np.exp(log_mag) * np.exp(1j * n * np.angle(g))
    return c / np.linalg.norm(c)


def coupling_from_mean_photons(mean_photons: float) -> float:
    """|g| = √⟨n⟩: the single-electron coupling that makes ⟨n⟩ photons on average from vacuum (Poisson, ⟨n⟩ = |g|²).

"""
    m = float(mean_photons)
    if m < 0:
        raise ValueError(f"mean_photons must be >= 0, got {m}")
    return float(np.sqrt(m))


def joint_amplitudes(coupling: complex, n_max: int = 12, phase: float = 0.0) -> np.ndarray:
    """ψ(n_loss, n_photon) of one electron after crossing an empty mode, e^{−|g|²/2} (g e^{iφ})ⁿ/√(n!) on the diagonal
    n_loss = n_photon = n (rows: quanta lost by the electron; columns: photon number); diagonal by energy conservation.

    ``coupling`` is the single-electron coupling g (complex allowed); ``n_max`` truncates the photon number (refused
    when it drops more than 1e-9 of the Poisson weight)."""
    return np.diag(_poisson_amplitudes(coupling, n_max, phase))


def electron_photon_joint(coupling: complex, n_max: int = 12) -> np.ndarray:
    """|ψ|² of the same state: the electron-loss / photon-number joint histogram, Poisson(|g|²) on the diagonal."""
    return np.abs(joint_amplitudes(coupling, n_max)) ** 2


def loss_distribution(coupling: complex, n_max: int = 12, *, driven: bool = False) -> np.ndarray:
    """Electron energy-loss spectrum.

    Spontaneous (vacuum) interaction: the Poisson law e^{−|g|²}|g|^{2n}/n! over losses n = 0..n_max. ``driven=True``:
    the PINEM ladder |J_k(2|g|)|² over gain and loss orders k = −n_max..n_max with ``coupling`` the classical PINEM
    coupling, normalised over the orders kept."""
    if not driven:
        return np.diag(electron_photon_joint(coupling, n_max))
    from scipy.special import jv
    orders = np.arange(-int(n_max), int(n_max) + 1)
    p = np.abs(jv(orders, 2 * abs(complex(coupling)))) ** 2
    return p / p.sum()


def heralded_distribution(coupling: complex, n_loss: int, n_max: int = 12) -> np.ndarray:
    """Photon-number distribution conditioned on an electron loss of ``n_loss`` quanta: the Fock state |n_loss⟩."""
    j = electron_photon_joint(coupling, n_max)
    row = j[int(n_loss)]
    return row / max(row.sum(), 1e-300)


def photon_statistics(distribution, *, tol: float = _FLAG_TOLERANCE) -> dict:
    """Mean, g⁽²⁾(0) and Mandel Q of a photon-number distribution, and whether it is antibunched.

    ``antibunched`` needs g⁽²⁾(0) < 1 − ``tol`` (default 1e-9), a margin above the precision of the computed moments
    (round-off for an exact distribution, the truncation bound of this module's states), so Poisson light computed with
    round-off is not called antibunched."""
    p = np.asarray(distribution, float)
    n = np.arange(p.size)
    mean = float(p @ n)
    second = float(p @ (n * (n - 1)))
    g2 = second / mean**2 if mean > 0 else float("nan")
    return {"mean": mean, "g2": g2, "mandel_q": float(mean * (g2 - 1)) if mean > 0 else float("nan"),
            "antibunched": bool(mean > 0 and g2 < 1 - float(tol))}


def measured_g2(distribution, *, efficiency: float = 1.0, background: float = 0.0) -> float:
    """g⁽²⁾(0) of a heralded state seen through a detector of the given efficiency with an uncorrelated Poisson
    background of mean ``background`` counts per herald: loss alone leaves g⁽²⁾ unchanged, background lifts it."""
    p = np.asarray(distribution, float)
    n = np.arange(p.size)
    eta, b = float(efficiency), float(background)
    mean = eta * float(p @ n) + b
    second = eta**2 * float(p @ (n * (n - 1))) + 2 * eta * float(p @ n) * b + b**2
    return float(second / mean**2) if mean > 0 else float("nan")


def hbt_simulation(distribution, *, efficiency: float = 1.0, background: float = 0.0, n_shots: int = 400000,
                   seed: int = 0) -> dict:
    """Monte-Carlo Hanbury Brown–Twiss experiment on a heralded state: each herald draws a photon number, the photons
    are split on a balanced beam splitter, detected with the given efficiency and joined by a Poisson background;
    g⁽²⁾(0) is the coincidence rate over the product of the singles, as the reference measures it."""
    rng = np.random.default_rng(int(seed))
    p = np.asarray(distribution, float)
    p = p / p.sum()
    n = rng.choice(np.arange(p.size), size=int(n_shots), p=p)
    kept = rng.binomial(n, float(efficiency))
    arm_a = rng.binomial(kept, 0.5)
    arm_b = kept - arm_a
    arm_a = arm_a + rng.poisson(float(background) / 2, size=int(n_shots))
    arm_b = arm_b + rng.poisson(float(background) / 2, size=int(n_shots))
    da, db = (arm_a > 0).mean(), (arm_b > 0).mean()
    coinc = ((arm_a > 0) & (arm_b > 0)).mean()
    return {"g2": float(coinc / (da * db)) if da > 0 and db > 0 else float("nan"),
            "singles_a": float(da), "singles_b": float(db), "coincidence": float(coinc)}


def unheralded_statistics(coupling: complex, n_max: int = 12) -> dict:
    """The light without heralding: the marginal of the joint state, Poissonian with g⁽²⁾(0) = 1 (a phase-randomised
    coherent state).

    The moment guard (module docstring) refuses an ``n_max`` that drops more than 1e-10 of ⟨n(n−1)⟩; before release
    2.29.0 only the probability guard applied, and n_max = 6 at |g|² = 0.09 returned g⁽²⁾ = 1 − 4.4e-8."""
    p = np.abs(_poisson_amplitudes(coupling, n_max, moments=True)) ** 2
    return photon_statistics(p / p.sum())


def coincidence_to_accidental(coupling: complex, n_loss: int = 1, n_max: int = 12) -> float:
    """Ratio of the true electron–photon coincidence to the product of the marginals at the same pair of outcomes,
    1/P(n_loss) = e^{|g|²} n_loss!/|g|^{2 n_loss} for the Poisson state (e^{|g|²}/|g|² for a one-quantum herald). The
    reference's CAR, (R_signal − R_accidental)/R_accidental, is this ratio minus one."""
    j = electron_photon_joint(coupling, n_max)
    k = int(n_loss)
    accidental = float(j.sum(axis=1)[k] * j.sum(axis=0)[k])
    return float(j[k, k] / accidental) if accidental > 0 else float("inf")


def klyshko_efficiency(n_loss: int, efficiency: float) -> float:
    """Heralded (Klyshko) efficiency: the chance of detecting at least one photon given an n-quantum herald,
    1 − (1 − η)ⁿ, which for the single-quantum herald of a perfectly number-correlated source is the detector's own
    efficiency."""
    return float(1 - (1 - float(efficiency)) ** int(n_loss))


def electron_photon_correlation(coupling: complex, n_max: int = 12, *, tol: float = _FLAG_TOLERANCE) -> dict:
    """Second-order cross correlation between the electron's loss and the photon number,
    g⁽²⁾_{e,γ} = ⟨n_e n_γ⟩/(⟨n_e⟩⟨n_γ⟩) = 1 + 1/⟨n⟩ for the Poisson state, against the classical Cauchy–Schwarz bound
    √(g⁽²⁾_e g⁽²⁾_γ) computed from the two marginals (1 for Poisson marginals).

    Returns ``g2_cross``, ``mean`` (photons), ``expected`` (1 + 1/⟨n⟩), ``g2_electron``, ``g2_photon``,
    ``classical_bound`` and ``cauchy_schwarz_violation`` (g⁽²⁾²_{e,γ} > (1 + ``tol``) g⁽²⁾_e g⁽²⁾_γ, a margin above the
    precision of the moments, which the moment guard of the module docstring keeps below 1e-10)."""
    j = np.diag(np.abs(_poisson_amplitudes(coupling, n_max, moments=True)) ** 2)
    n = np.arange(j.shape[0])
    pe, pg = j.sum(axis=1), j.sum(axis=0)
    mean_e, mean_g = float(pe @ n), float(pg @ n)
    if not (mean_e > 0 and mean_g > 0):
        nan = float("nan")
        return {"g2_cross": nan, "mean": mean_g, "expected": float("inf"), "g2_electron": nan, "g2_photon": nan,
                "classical_bound": nan, "cauchy_schwarz_violation": False}
    cross = float(np.sum(j * np.outer(n, n)))
    g2_cross = cross / (mean_e * mean_g)
    g2_e = float(pe @ (n * (n - 1))) / mean_e**2
    g2_g = float(pg @ (n * (n - 1))) / mean_g**2
    return {"g2_cross": g2_cross, "mean": mean_g, "expected": 1 + 1 / mean_g, "g2_electron": g2_e, "g2_photon": g2_g,
            "classical_bound": float(np.sqrt(g2_e * g2_g)),
            "cauchy_schwarz_violation": bool(g2_cross**2 > (1 + float(tol)) * g2_e * g2_g)}


__all__ = ["coincidence_to_accidental", "coupling_from_mean_photons", "electron_photon_correlation", "hbt_simulation",
           "heralded_distribution", "electron_photon_joint", "joint_amplitudes", "klyshko_efficiency",
           "loss_distribution", "measured_g2", "photon_statistics", "unheralded_statistics"]
