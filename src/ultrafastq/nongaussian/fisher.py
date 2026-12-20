# SPDX-License-Identifier: MIT
"""Non-Gaussian metrology: phase-estimation Fisher information for
cat and kitten states, with loss robustness.

For a PURE state the phase QFI (generator n̂) is 4 Var(n̂).  The variance
is a closed form — the fourth phase-space moments of the components
(``PolyGaussianState.photon_statistics``) or, for the conditioned cat, the
expression below — so no photon-number cut enters and the result holds at
any brightness.  Exact anchors: coherent → 4|α|²; Fock |1⟩ → 0 (a number
eigenstate carries no phase information — the cleanest possible sanity
anchor); the KITTEN D(α)|1⟩ has Var(n) = |α|²(2·1+1) = 3|α|² exactly,
hence QFI = 12|α|² and an advantage 3|α|²/(|α|²+1) over the same-⟨n⟩
coherent state (→ 3 at bright α).

The HHG-conditioned cat |α+δα⟩ − ζ|α⟩ is D(α) acting on the coherent state
|δα⟩ with its vacuum component removed, which gives its photon statistics
in closed form: with s = |δα|² and b = 1/(e^s − 1),

    ⟨n⟩ = |α+δα|² + s b,      Var n = ⟨n⟩ + 2 s b |α|² − s² b (1 + b),

so the advantage over the coherent state of the same mean photon number is

    Var n / ⟨n⟩ = 1 + s b [2|α|² − s (1 + b)] / (|α+δα|² + s b).

The cat beats that coherent state exactly when 2|α|²(1 − e^{−s}) > s.  In
the bright limit |α| ≫ |δα| the advantage is 1 + 2s/(e^s − 1) for any
direction of δα: 3 as δα → 0 (the kitten), 2.16 at |δα| = 1, 1.15 at
|δα| = 2, and 1 for a large separation, where the removed vacuum component
is negligible and the state is the coherent state |α+δα⟩.  The advantage is
below one only for a dim state whose separation exceeds about √2 |α|
(0.988 at α = 0.9, δα = 1.1).  Stammer, Fernández Martos, Lewenstein and
Rajchel-Mieldzioć, Quantum Sci. Technol. 9, 045047 (2024)
(arXiv:2311.01371) show that the QFI of these cats is robust against photon
loss, where even and odd cats of the same size decohere, and conclude that
HHG cats of high photon number serve phase estimation;
:func:`qfi_under_loss` gives the QFI of the lossy cat.  The
``anchored_to`` label of every result follows the provenance registry.

Under loss the state is mixed and the QFI comes from the exact
symmetric-logarithmic-derivative eigen formula in Fock space,

    F = 2 Σ_{i,j: λ_i+λ_j>0} (λ_i − λ_j)² / (λ_i + λ_j) |⟨i|n̂|j⟩|²,

which reduces to 4 Var(n̂) at η = 1 (test-enforced) and decreases
monotonically with loss — the robustness curve of the cat resource.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import gammaln

from .hhg_cat import conditioned_cat_state
from .polynomial import PolyGaussianState
from .states import SumOfGaussians
from .witnesses import photon_number_distribution

#: the weight a photon-number cut must hold for a quantity computed inside it
RETAINED_WEIGHT = 1.0 - 1e-6


def _anchor_label(arxiv_id: str) -> str:
    """The anchor of a criterion from the provenance registry: the journal and the arXiv identifier once the paper
    is published, the arXiv identifier and its status otherwise."""
    from ..provenance import PREPRINTS

    e = PREPRINTS.get(arxiv_id)
    if e and e.get("status") == "published" and e.get("journal"):
        return f"{e['journal']}; arXiv:{arxiv_id} (published)"
    return f"arXiv:{arxiv_id} ({e['status'] if e else 'unregistered'})"


ANCHOR_LABEL = _anchor_label("2311.01371")        # the label follows the provenance registry


def phase_qfi_pure(state: SumOfGaussians, n_max: Optional[int] = None,
                   n_grid: int = 801) -> dict:
    """Phase QFI of a pure SumOfGaussians: 4 Var(n̂), with the mean and the variance of the photon number in closed
    form (the fourth phase-space moments of the components, relative to the origin: no photon-number cut, any
    brightness).

    With ``n_max`` given, the photon-number distribution up to ``n_max`` (Laguerre–Wigner overlaps on ``n_grid``
    points per axis, for |origin| ≲ 30) is evaluated as a second route and returned as ``"retained_weight"`` and
    ``"var_n_distribution"``.  The cut must hold the state: ``ValueError`` when its weight is below 1 − 10⁻⁶,
    because a cut and renormalized law gives neither the mean nor the variance."""
    ps = PolyGaussianState.from_lcog(state).photon_statistics()
    out = {"qfi": 4.0 * ps["var_n"], "mean_n": ps["mean_n"], "var_n": ps["var_n"]}
    if n_max is not None:
        pn = photon_number_distribution(state, int(n_max), n_grid)
        weight = float(pn.sum())
        if weight < RETAINED_WEIGHT:
            raise ValueError(f"the photon-number law up to n_max = {int(n_max)} holds {weight:.6f} of the state "
                             f"(mean photon number {ps['mean_n']:.3g}): raise n_max, or leave it out for the closed form")
        n = np.arange(len(pn))
        mean = float(np.sum(n * pn) / weight)
        out["retained_weight"] = weight
        out["var_n_distribution"] = float(np.sum((n - mean) ** 2 * pn) / weight)
    return out


def cat_photon_moments(alpha: complex, delta_alpha: complex) -> dict:
    """⟨n⟩ and Var n of the conditioned cat |α+δα⟩ − ζ|α⟩ in closed form (module docstring), exact at any |α| and
    for any separation δα ≠ 0, with the advantage Var n/⟨n⟩ over the coherent state of the same mean photon number
    and its bright limit 1 + 2s/(e^s − 1), s = |δα|²."""
    a, da = complex(alpha), complex(delta_alpha)
    s = abs(da) ** 2
    if s == 0:
        raise ValueError("delta_alpha = 0 leaves no state (the projection removes |alpha>); the limit is the kitten, "
                         "kitten_phase_qfi")
    sb = s / np.expm1(s)                       # s b, between 1 (s -> 0) and 0
    b = 1.0 / np.expm1(s)
    mean = abs(a + da) ** 2 + sb
    var = mean + 2.0 * sb * abs(a) ** 2 - s * sb * (1.0 + b)
    return {"mean_n": float(mean), "var_n": float(var), "advantage_vs_coherent": float(var / mean),
            "advantage_bright_limit": float(1.0 + 2.0 * sb),
            "beats_coherent": bool(2.0 * abs(a) ** 2 * (-np.expm1(-s)) > s)}


def cat_phase_qfi(alpha: complex, delta_alpha: complex,
                  n_max: Optional[int] = None, n_grid: int = 801) -> dict:
    """Phase QFI 4 Var(n̂) of the HHG-conditioned cat and its advantage Var n/⟨n⟩ over the coherent state of the SAME
    mean photon number (QFI_coh = 4⟨n⟩), from the closed form of the module docstring (:func:`cat_photon_moments`):
    above one when 2|α|²(1 − e^{−|δα|²}) > |δα|², up to the kitten's 3|α|²/(|α|²+1) at small separation, and
    1 + 2s/(e^s − 1) (``"advantage_bright_limit"``) for |α| ≫ |δα|.

    With ``n_max`` given, the photon-number distribution of the state's Wigner function is evaluated as a second
    route (:func:`phase_qfi_pure`: ``"retained_weight"``, ``"var_n_distribution"``; ``ValueError`` when the cut does
    not hold the state)."""
    a, da = complex(alpha), complex(delta_alpha)
    m = cat_photon_moments(a, da)
    q = {"qfi": 4.0 * m["var_n"], "mean_n": m["mean_n"], "var_n": m["var_n"]}
    if n_max is not None:
        second = phase_qfi_pure(conditioned_cat_state(a, da)["state"], n_max, n_grid)
        q["retained_weight"] = second["retained_weight"]
        q["var_n_distribution"] = second["var_n_distribution"]
    return {
        **q,
        "advantage_vs_coherent": m["advantage_vs_coherent"],
        "advantage_bright_limit": m["advantage_bright_limit"],
        "beats_coherent": m["beats_coherent"],
        "zeta": complex(np.exp(-abs(da) ** 2 / 2 + 1j * np.imag(np.conj(a) * da))),      # <alpha|alpha + dalpha>
        "anchored_to": ANCHOR_LABEL,
    }


def _log_poisson(n: np.ndarray, lam: float) -> np.ndarray:
    """log of the Poisson law λ^n e^{−λ}/n! in the saddle-point form −½ log(2πn) − δ(n) − D(n, λ), with the Stirling
    error δ(n) = log n! − [(n + ½) log n − n + ½ log 2π] and the deviance D = n log(n/λ) + λ − n = n [x − log(1 + x)],
    x = (λ − n)/n.  Each term is evaluated without cancellation, so the law keeps its digits at any n; the direct sum
    of n log λ, −λ and −log n! loses them from n ~ 10⁹."""
    n = np.asarray(n, float)
    out = np.full(n.shape, -float(lam))                              # n = 0
    pos = n > 0
    m = n[pos]
    x = (lam - m) / m
    stirling = np.where(m > 15.0, 1.0 / (12.0 * m) - 1.0 / (360.0 * m**3) + 1.0 / (1260.0 * m**5) - 1.0 / (1680.0 * m**7),
                        gammaln(m + 1.0) - (m + 0.5) * np.log(m) + m - 0.5 * np.log(2.0 * np.pi))
    out[pos] = -0.5 * np.log(2.0 * np.pi * m) - stirling - m * (x - np.log1p(x))
    return out


def _coherent_window(beta: complex, n: np.ndarray) -> np.ndarray:
    """⟨n|β⟩ on the photon numbers ``n``, in logarithms (no overflow of β^n, no cut renormalization)."""
    if beta == 0:
        return (n == 0).astype(complex)
    return np.exp(0.5 * _log_poisson(n, abs(beta) ** 2)) * np.exp(1j * n * np.angle(beta))


def qfi_under_loss(alpha: complex, delta_alpha: complex, eta: float,
                   dim: Optional[int] = None) -> dict:
    """Exact mixed-state phase QFI of the lossy HHG cat by the SLD eigen formula in Fock space.

    Loss maps the superposition Σ c_i|α_i⟩ to Σ_ij c_i c_j* ⟨√(1−η)α_j|√(1−η)α_i⟩ |√η α_i⟩⟨√η α_j|, a state of
    rank two at most.  In the orthonormal basis e₂ = |β₂⟩, e₁ ∝ |β₁⟩ − ⟨β₂|β₁⟩|β₂⟩ (β₁ = √η(α+δα), β₂ = √η α) it is
    the 2×2 matrix [[A, √A o* B], [√A o B, (1−A) B]]/N with A = 1 − e^{−ηs}, B = 1 − e^{−(1−η)s}, N = 1 − e^{−s},
    s = |δα|² and o = ⟨β₂|β₁⟩, and the basis vectors are built on a window of photon numbers from coherent
    amplitudes in logarithms (for a small separation the difference of the two coherent vectors is formed from the
    difference of their exponents, so that it keeps its digits).  The eigen formula is summed over the support
    exactly, and over the complement of the support through
    Σ_{j∉supp} |⟨i|n̂|j⟩|² = ⟨i|n̂²|i⟩ − Σ_{k∈supp} |⟨k|n̂|i⟩|², with n̂ counted from the mean photon number.

    ``dim=None`` takes the window from the closed-form mean and variance of the lossy state (ten standard
    deviations on either side, at most 2×10⁶ photon numbers, which holds amplitudes up to |α| ~ 5×10⁴); an integer
    ``dim`` is the Fock space 0..dim−1.  The weight of the state inside the window is returned as
    ``"retained_weight"``; below 1 − 10⁻⁶ the function raises ``ValueError`` instead of returning the QFI of a cut
    state."""
    a, da = complex(alpha), complex(delta_alpha)
    eta = float(eta)
    if not 0.0 <= eta <= 1.0:
        raise ValueError("the transmission of a loss channel lies in [0, 1]")
    m = cat_photon_moments(a, da)
    s = abs(da) ** 2
    # binomial thinning of the photon number: mean eta <n>, variance eta^2 Var n + eta (1 - eta) <n>
    mean = eta * m["mean_n"]
    sd = float(np.sqrt(max(eta**2 * m["var_n"] + eta * (1.0 - eta) * m["mean_n"], 0.0)))
    if dim is None:
        lo = max(0, int(np.floor(mean - 10.0 * sd - 24.0)))
        hi = int(np.ceil(mean + 10.0 * sd + 24.0))
        if hi - lo + 1 > 2_000_000:
            raise ValueError(f"the lossy cat spreads over {hi - lo + 1} photon numbers: beyond the Fock-space route "
                             "(2e6 photon numbers)")
    else:
        lo, hi = 0, int(dim) - 1
    n = np.arange(lo, hi + 1, dtype=float)
    b1, b2 = np.sqrt(eta) * (a + da), np.sqrt(eta) * a
    db = b1 - b2
    A, B, N = -np.expm1(-eta * s), -np.expm1(-(1.0 - eta) * s), -np.expm1(-s)
    o = np.exp(-abs(db) ** 2 / 2 + 1j * np.imag(np.conj(b2) * db))                  # <beta_2|beta_1>
    e2 = _coherent_window(b2, n)
    if A <= 0.0:                                                                    # eta = 0: the vacuum
        E = e2[:, None]
        core = np.ones((1, 1), complex)
    else:
        if b2 == 0:
            w = _coherent_window(b1, n)
            w[n == 0] = 0.0
        elif abs(db) < 0.5:
            w = o * e2 * np.expm1(n * np.log1p(db / b2) - np.conj(b2) * db)         # |beta_1> - o |beta_2>, no cancellation
        else:
            w = _coherent_window(b1, n) - o * e2
        E = np.stack([w / np.sqrt(A), e2], axis=1)
        core = np.array([[A, np.sqrt(A) * np.conj(o) * B], [np.sqrt(A) * o * B, (1.0 - A) * B]]) / N
    weight = float(np.real(np.sum(core * (E.conj().T @ E).T)))                      # the trace inside the window
    if weight < RETAINED_WEIGHT:
        raise ValueError(f"the Fock space {lo}..{hi} holds {weight:.6f} of the lossy cat (mean photon number {mean:.3g}, "
                         f"standard deviation {sd:.3g}): raise dim, or leave it out for the automatic window")
    lam, W = np.linalg.eigh(core)
    keep = lam > 1e-14
    lam, U = lam[keep], (E @ W)[:, keep]                                            # eigenvectors in the window
    nU = (n - np.round(mean))[:, None] * U
    N1 = U.conj().T @ nU                                                            # <k|n - c|i> on the support
    n2 = np.real(np.sum(np.abs(nU) ** 2, axis=0))                                   # <i|(n - c)^2|i>
    F = 0.0
    for i in range(len(lam)):
        F += 4.0 * lam[i] * (n2[i] - float(np.sum(np.abs(N1[:, i]) ** 2)))          # the support against its complement
        for k in range(len(lam)):
            if k != i:
                F += 2.0 * (lam[i] - lam[k]) ** 2 / (lam[i] + lam[k]) * abs(N1[i, k]) ** 2   # within the support
    return {"qfi": float(F), "eta": eta, "retained_weight": weight,
            "anchored_to": ANCHOR_LABEL}


def kitten_phase_qfi(alpha: complex, n_max: Optional[int] = None,
                     n_grid: int = 801) -> dict:
    """Phase QFI of the kitten D(α)|1⟩: Var(n) = 3|α|² exactly, so
    QFI = 12|α|² with advantage 3|α|²/(|α|²+1) over the same-⟨n⟩
    coherent state.  ``"qfi"`` is 4 Var(n̂) from the closed-form moments of the state's components
    (:func:`phase_qfi_pure`, with its optional second route through ``n_max``), ``"qfi_closed_form"`` the
    expression above."""
    from .hhg_cat import kitten_state

    q = phase_qfi_pure(kitten_state(alpha), n_max, n_grid)
    a2 = abs(complex(alpha))**2
    return {
        **q,
        "qfi_closed_form": 12.0 * a2,
        "advantage_vs_coherent": q["qfi"] / (4.0 * q["mean_n"]),
        "advantage_closed_form": 3.0 * a2 / (a2 + 1.0),
        "anchored_to": ANCHOR_LABEL,
    }
