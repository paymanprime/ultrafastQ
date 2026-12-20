# SPDX-License-Identifier: MIT
"""Where the nonclassicality of high-harmonic light comes from (Gonoskov, Hünecke & Gräfe, arXiv:2512.23156).

The paper's parametric factorization splits the coupled electron-field problem into an electron driven by the
*value* of the light-mode coordinate and a light state that picks up the electron's action as a coordinate-dependent
phase.  Writing the light mode in its q representation, the vacuum comes out of the interaction as

    ψ(q) ∝ π^{-1/4} e^{-q²/2} exp[−i S(q)],      S(q) = Σ_k c_k q^k / k!,      d(q) = ∂S/∂q,

and the whole quantum-optical character of the emission follows from how the dipole response d depends on q:

  * **d ≈ constant** (S linear in q) — the phase is a displacement in p, so the light stays **coherent**;
  * **d linear in q** (S quadratic) — a chirp in q, i.e. a symplectic shear: the state is **squeezed**, exactly and
    with no loss of purity (det V stays at 1/4);
  * **higher-order nonlinearity** (S cubic and beyond) — the phase can no longer be absorbed by any symplectic map,
    and the Wigner function develops **negativity**.

That ladder is the paper's predictive mechanism, and it is exactly checkable here: :func:`classify_response` reads
it off the expansion coefficients, and the moments, Wigner function and negativity are computed from ψ(q) directly.

Multi-emitter scaling: N emitters radiating into the same mode add their actions, S → N S, so every coefficient
scales with N — the displacement grows as N (photon number as N²), the shear as N, and the cubic term as N, which
is the route the paper points at for high-photon-number nonclassical light (:func:`emitter_scaling`).  The opposite
arrangement is the useful control: *independent* emitters add their cumulants instead of their amplitudes, so the
normalized bunching falls as 1/N and the ensemble looks classical (:func:`independent_emitter_bunching`).

The framework here is the single driving/emission mode of the paper's analytic model; the harmonic comb, the
continuum coupling and propagation are carried elsewhere in the library."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.special import gammaln


def action_coefficients(dipole_coefficients: Sequence[float]) -> np.ndarray:
    """Action coefficients c_k of S(q) = Σ_k c_k q^k / k! from the dipole expansion d(q) = Σ_j d_j q^j / j!:
    since d = ∂S/∂q, c_{j+1} = d_j."""
    d = np.asarray(dipole_coefficients, float)
    c = np.zeros(d.size + 1)
    c[1:] = d
    return c


def phase_state(coefficients: Sequence[float], q: Optional[np.ndarray] = None, *, half_width: float = 8.0,
                n: int = 1201) -> dict:
    """The light state after the interaction in its q representation, ψ(q) ∝ e^{−q²/2} exp[−i Σ_k c_k q^k / k!].

    ``coefficients`` is indexed from k = 0, so ``[0, c1]`` is a pure displacement, ``[0, 0, c2]`` a pure shear and
    ``[0, 0, 0, c3]`` the first genuinely non-Gaussian phase."""
    q = np.linspace(-half_width, half_width, int(n)) if q is None else np.asarray(q, float)
    c = np.asarray(coefficients, float)
    k = np.arange(c.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        powers = np.where(k[:, None] == 0, 1.0, q[None, :] ** k[:, None])
    S = np.einsum("k,kq->q", c * np.exp(-gammaln(k + 1)), powers)
    psi = np.pi ** -0.25 * np.exp(-q**2 / 2) * np.exp(-1j * S)
    dq = q[1] - q[0]
    psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * dq)
    return {"q": q, "psi": psi, "action": S, "coefficients": c, "dq": float(dq)}


def state_moments(state: dict) -> dict:
    """Means and covariance matrix of (q, p) for the wavefunction, with p̂ = −i ∂_q; ``det_v`` is 1/4 for a pure
    state and ``min_variance`` below 1/2 signals squeezing."""
    q, psi, dq = state["q"], state["psi"], state["dq"]
    dpsi = np.gradient(psi, dq)
    rho = np.abs(psi) ** 2
    mean_q = float(np.sum(q * rho) * dq)
    p_psi = -1j * dpsi
    mean_p = float(np.real(np.sum(np.conj(psi) * p_psi) * dq))
    qq = float(np.sum(q**2 * rho) * dq) - mean_q**2
    pp = float(np.real(np.sum(np.conj(p_psi) * p_psi) * dq)) - mean_p**2
    qp = float(np.real(np.sum(np.conj(psi) * (q * p_psi)) * dq)) - mean_q * mean_p
    V = np.array([[qq, qp], [qp, pp]])
    lam = np.linalg.eigvalsh(V)
    return {"mean": np.array([mean_q, mean_p]), "covariance": V, "det_v": float(np.linalg.det(V)),
            "min_variance": float(lam.min()), "max_variance": float(lam.max()),
            "squeezing_db": float(-10 * np.log10(2 * max(lam.min(), 1e-300))),
            "mean_photons": float(0.5 * (qq + pp + mean_q**2 + mean_p**2) - 0.5)}


def wigner_from_wavefunction(state: dict, p: Optional[np.ndarray] = None) -> dict:
    """W(q, p) = (1/π) ∫ dy ψ*(q+y) ψ(q−y) e^{2ipy} on the state's own q lattice, with the negativity volume
    V₋ = −∫_{W<0} W and the integrated absolute Wigner function ∫|W| = 1 + 2V₋."""
    q, psi, dq = state["q"], state["psi"], state["dq"]
    p = np.linspace(-6.0, 6.0, 241) if p is None else np.asarray(p, float)
    n = q.size
    W = np.zeros((n, p.size))
    for i in range(n):
        m = min(i, n - 1 - i)
        ys = np.arange(-m, m + 1)
        vals = np.conj(psi[i + ys]) * psi[i - ys]
        W[i] = np.real(np.exp(2j * np.outer(p, ys * dq)) @ vals) * dq / np.pi
    dp = float(p[1] - p[0])
    neg = float(-np.sum(W[W < 0]) * dq * dp)
    return {"q": q, "p": p, "W": W, "norm": float(np.sum(W) * dq * dp), "negativity_volume": neg,
            "integrated_absolute": float(np.sum(np.abs(W)) * dq * dp)}


def classify_response(coefficients: Sequence[float], *, tol: float = 1e-9) -> dict:
    """Read the paper's ladder off the action expansion: a phase at most linear in q is a displacement (coherent
    light), a quadratic phase is a symplectic shear (squeezing), and any term of order three or more puts the state
    outside the Gaussian family, where Wigner negativity becomes possible."""
    c = np.asarray(coefficients, float)
    order = int(np.max(np.nonzero(np.abs(c) > tol)[0])) if np.any(np.abs(c) > tol) else 0
    kind = "coherent" if order <= 1 else ("squeezed" if order == 2 else "non_gaussian")
    return {"highest_order": order, "kind": kind, "gaussian": bool(order <= 2),
            "dipole_dependence": {"coherent": "approximately constant", "squeezed": "linear in the mode coordinate",
                                  "non_gaussian": "nonlinear in the mode coordinate"}[kind]}


def shear_symplectic(c2: float) -> np.ndarray:
    """The symplectic map of a quadratic phase exp(−i c₂ q²/2): p → p − c₂ q, q unchanged."""
    return np.array([[1.0, 0.0], [-float(c2), 1.0]])


def multi_emitter(coefficients: Sequence[float], n_emitters: int) -> np.ndarray:
    """N emitters radiating into the same mode add their actions, so every coefficient scales with N."""
    return int(n_emitters) * np.asarray(coefficients, float)


def emitter_scaling(coefficients: Sequence[float], n_emitters: Sequence[int], **state_kwargs) -> dict:
    """Squeezing, negativity and photon number against the number of co-radiating emitters: the route to
    high-photon-number nonclassical light."""
    rows = []
    for n in n_emitters:
        st = phase_state(multi_emitter(coefficients, n), **state_kwargs)
        mom = state_moments(st)
        wig = wigner_from_wavefunction(st)
        rows.append((float(n), mom["squeezing_db"], wig["negativity_volume"], mom["mean_photons"]))
    arr = np.array(rows)
    return {"n_emitters": arr[:, 0], "squeezing_db": arr[:, 1], "negativity_volume": arr[:, 2],
            "mean_photons": arr[:, 3]}


def independent_emitter_bunching(kappa2: float, mean_photons: float, n_emitters: int) -> dict:
    """The opposite arrangement: N *independent* emitters add cumulants rather than amplitudes, so the second
    cumulant and the mean both grow as N and the normalized bunching falls as 1/N —
    g⁽²⁾ − 1 = κ₂/(N ⟨n⟩₁²) — which is why a large incoherent ensemble looks classical."""
    n = int(n_emitters)
    return {"n_emitters": n, "g2_minus_one": float(kappa2) / (n * float(mean_photons) ** 2),
            "mean_photons": n * float(mean_photons), "kappa2": n * float(kappa2),
            "note": "co-radiating emitters instead multiply every action coefficient by N"}


__all__ = ["action_coefficients", "classify_response", "emitter_scaling", "independent_emitter_bunching",
           "multi_emitter", "phase_state", "shear_symplectic", "state_moments", "wigner_from_wavefunction"]
