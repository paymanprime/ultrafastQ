# SPDX-License-Identifier: MIT
"""Conditioned harmonic–harmonic covariances, entanglement witnesses and their shot budgets (watch-list item
``attosecond_entangled_xuv``).

Two harmonic modes emitted by the same strong-field source share a Gaussian covariance, either directly — parametric
pair generation produces a two-mode squeezed state of the two sidebands — or through a third mode, typically the
driving field, whose fluctuations they both follow.  This module works with the covariance itself, in the xpxp
convention of the rest of the library (vacuum variance ½):

* :func:`two_mode_squeezed_covariance` and :func:`three_mode_shared_drive` build the two cases;
* :func:`condition_on_homodyne` conditions on a homodyne measurement of any mode, which for Gaussian states is the
  Schur complement of its block and is independent of the outcome, so the conditioned pair is again Gaussian;
* :func:`entanglement_witnesses` evaluates the Duan–Simon quantity (through the library's existing implementation),
  the smallest symplectic eigenvalue of the partial transpose and the logarithmic negativity;
* :func:`witness_shot_budget` turns a violation into the number of shots needed to certify it, and
  :func:`certification_rate` measures that budget by sampling.

The watch-list item asks for a published conditioned covariance or witness with its shot budget before it becomes a
benchmark record.  The machinery is here; the measured covariance is what is still missing."""

from __future__ import annotations

import numpy as np

from ..gaussian_multimode.core import symplectic_eigenvalues
from ..hhg_click_statistics.qng import duan_simon_criterion

VACUUM = 0.5


def two_mode_squeezed_covariance(squeezing: float, *, transmission: float = 1.0, thermal: float = 0.0) -> np.ndarray:
    """Covariance of a two-mode squeezed vacuum of parameter r after symmetric loss and added thermal noise, in the
    xpxp convention with vacuum ½."""
    r, eta, nbar = float(squeezing), float(transmission), float(thermal)
    c, s = np.cosh(2 * r), np.sinh(2 * r)
    a = VACUUM * c
    b = VACUUM * s
    cov = np.array([[a, 0, b, 0], [0, a, 0, -b], [b, 0, a, 0], [0, -b, 0, a]], float)
    return eta * cov + (1 - eta) * VACUUM * np.eye(4) + nbar * VACUUM * 2 * np.eye(4)


def three_mode_shared_drive(gain_a: float, gain_b: float, drive_variance: float = 1.0,
                            *, mode_noise: float = 1.0) -> np.ndarray:
    """Two harmonics whose x quadratures both follow a common driving fluctuation: x_i = g_i x_d + n_i.  The pair is
    classically correlated, and conditioning on the driver removes that shared part."""
    ga, gb, vd = float(gain_a), float(gain_b), float(drive_variance)
    cov = np.diag([ga**2 * vd + mode_noise * VACUUM, VACUUM,
                   gb**2 * vd + mode_noise * VACUUM, VACUUM,
                   vd, VACUUM]).astype(float)
    cov[0, 2] = cov[2, 0] = ga * gb * vd
    cov[0, 4] = cov[4, 0] = ga * vd
    cov[2, 4] = cov[4, 2] = gb * vd
    return cov


def three_mode_squeezed_chain(squeezing_a: float, squeezing_b: float) -> np.ndarray:
    """Driver mode entangled with each harmonic in turn (two two-mode squeezers sharing the driver, applied in
    sequence).  The harmonics are separable while the driver is untouched; conditioning on it swaps the entanglement
    onto the pair, which is the conditioned harmonic-harmonic covariance the watch-list item asks for.  Mode order:
    harmonic A, harmonic B, driver."""
    from ..gaussian_multimode.core import two_mode_squeezer_symplectic
    s1 = two_mode_squeezer_symplectic(3, 0, 2, float(squeezing_a))
    s2 = two_mode_squeezer_symplectic(3, 1, 2, float(squeezing_b))
    total = s2 @ s1
    return total @ (VACUUM * np.eye(6)) @ total.T


def condition_on_homodyne(cov: np.ndarray, mode: int, *, quadrature: str = "x", resolution: float = 0.0) -> np.ndarray:
    """Covariance of the remaining modes after a homodyne measurement of one quadrature of ``mode``: the Schur
    complement σ_A − σ_AB σ_B⁻¹ σ_BA, with ``resolution`` an optional added detector variance."""
    v = np.asarray(cov, float)
    idx = 2 * int(mode) + (0 if quadrature == "x" else 1)
    keep = [i for i in range(v.shape[0]) if i // 2 != int(mode)]
    sigma_a = v[np.ix_(keep, keep)]
    sigma_ab = v[np.ix_(keep, [idx])]
    var_b = float(v[idx, idx]) + float(resolution)
    return sigma_a - sigma_ab @ sigma_ab.T / var_b


def partial_transpose(cov: np.ndarray, mode: int = 1) -> np.ndarray:
    """Covariance with the momentum of one mode flipped — the partial transposition of the state."""
    v = np.array(cov, float, copy=True)
    j = 2 * int(mode) + 1
    v[j, :] *= -1
    v[:, j] *= -1
    return v


def ppt_symplectic_eigenvalue(cov: np.ndarray, mode: int = 1) -> float:
    """Smallest symplectic eigenvalue of the partial transpose; below ½ the state is entangled."""
    return float(np.min(symplectic_eigenvalues(partial_transpose(cov, mode))))


def logarithmic_negativity(cov: np.ndarray, mode: int = 1) -> float:
    """E_N = max(0, −ln 2ν̃₋): zero for separable Gaussian states, 2r for a pure two-mode squeezed vacuum."""
    nu = ppt_symplectic_eigenvalue(cov, mode)
    return float(max(0.0, -np.log(2 * nu)))


def purity(cov: np.ndarray) -> float:
    """Purity of a Gaussian state, (2^n √det σ)⁻¹ with vacuum ½."""
    v = np.asarray(cov, float)
    n = v.shape[0] // 2
    return float(1.0 / (2**n * np.sqrt(np.linalg.det(v))))


def entanglement_witnesses(cov: np.ndarray) -> dict:
    """Duan–Simon quantity, PPT eigenvalue, logarithmic negativity and purity of a two-mode covariance."""
    duan = duan_simon_criterion(np.asarray(cov, float))
    nu = ppt_symplectic_eigenvalue(cov)
    return {"duan": duan["value"], "duan_bound": duan["bound"], "duan_violated": duan["violated"],
            "ppt_eigenvalue": nu, "log_negativity": logarithmic_negativity(cov), "purity": purity(cov),
            "entangled": bool(nu < VACUUM - 1e-12)}


def duan_variances(cov: np.ndarray) -> dict:
    """The two combination variances the Duan quantity is built from, and the pairing that minimises it."""
    v = np.asarray(cov, float)

    def comb(i, j, sign):
        return float(v[i, i] + v[j, j] + 2 * sign * v[i, j])
    plus = (comb(0, 2, +1), comb(1, 3, -1))
    minus = (comb(0, 2, -1), comb(1, 3, +1))
    use = plus if sum(plus) <= sum(minus) else minus
    return {"var_x": use[0], "var_p": use[1], "sum": float(sum(use)), "pairing": "plus" if use is plus else "minus"}


def witness_shot_budget(cov: np.ndarray, *, n_sigma: float = 5.0) -> dict:
    """Shots needed to certify the Duan violation at ``n_sigma``.  A sample variance of N Gaussian shots has variance
    2σ⁴/(N−1), and the two quadrature combinations are measured in separate settings, so

        N ≥ n_sigma² · 2(σ_x⁴ + σ_p⁴)/(bound − S)²     per setting,

    with the total number of shots twice that."""
    d = duan_variances(cov)
    margin = 2.0 - d["sum"]
    if margin <= 0:
        return {"violation": float(margin), "shots_per_setting": float("inf"), "total_shots": float("inf"),
                "certifiable": False}
    per = float(n_sigma**2 * 2 * (d["var_x"] ** 2 + d["var_p"] ** 2) / margin**2)
    return {"violation": float(margin), "shots_per_setting": per, "total_shots": 2 * per, "certifiable": True,
            "n_sigma": float(n_sigma), "var_x": d["var_x"], "var_p": d["var_p"]}


def certification_rate(cov: np.ndarray, n_shots: int, *, n_trials: int = 400, seed: int = 0) -> float:
    """Fraction of simulated experiments of ``n_shots`` per setting whose estimated Duan quantity falls below the
    separability bound — the measured counterpart of :func:`witness_shot_budget`."""
    rng = np.random.default_rng(int(seed))
    d = duan_variances(cov)
    hits = 0
    for _ in range(int(n_trials)):
        sx = rng.normal(0.0, np.sqrt(d["var_x"]), int(n_shots))
        sp = rng.normal(0.0, np.sqrt(d["var_p"]), int(n_shots))
        if float(np.var(sx, ddof=1) + np.var(sp, ddof=1)) < 2.0:
            hits += 1
    return hits / float(n_trials)


__all__ = ["VACUUM", "certification_rate", "condition_on_homodyne", "duan_variances", "entanglement_witnesses",
           "logarithmic_negativity", "partial_transpose", "ppt_symplectic_eigenvalue", "purity",
           "three_mode_shared_drive", "three_mode_squeezed_chain", "two_mode_squeezed_covariance",
           "witness_shot_budget"]
