# SPDX-License-Identifier: MIT
"""Photonic-time-crystal vacuum amplification and CV cluster states.

After Lyubarov, Gorlach, Segal, Birk, Nemirovsky-Levy, Plotnik & Segev, Optica Quantum 3, 366 (2025) (peer-reviewed per
the survey; lineage: Lyubarov et al., Science 377, 425 (2022)): time-periodic refractive-index modulation ``n(t) = n₀(1
+ 2δ cos Ωt)`` opens a MOMENTUM BAND GAP around ω_k = Ω/2 — inside it the Floquet exponent is imaginary and VACUUM IS
PARAMETRICALLY AMPLIFIED: each (k, −k) pair of counter-propagating modes becomes two-mode squeezed, and multi-frequency
modulation wires the pairs into continuous-variable cluster states.

Closed forms (first Mathieu tongue, weak modulation). The growth rate is
cross-checked against the Floquet monodromy of the exact Mathieu ODE
(:func:`floquet_monodromy`, the module's beyond-RWA escape hatch), the
photon spectrum against the exact Gaussian evolution of the mode equation
(:func:`.general_floquet.ptc_lossy_output` without loss):

* gap half-width ``κ = δΩ/2`` (edges at ω = (Ω/2)(1 ± δ)),
* growth rate ``g(Δ) = √(κ² − Δ²)`` inside, 0 outside
  (Δ = ω_k − Ω/2), maximal κ at gap center,
* after interaction time T each (k, −k) pair is the two-mode squeezed
  vacuum of a parametric amplifier detuned by Δ, with photon spectrum
  ``⟨n_k⟩ = (κ/g)² sinh²(gT)`` inside the gap, ``κ²T²`` at its edges and
  ``(κ/|g|)² sin²(|g|T)`` outside, ``|g| = √(Δ² − κ²)``: exponential
  growth inside, a bounded oscillation outside, the peak ``sinh²(κT)``
  at the gap center. The per-pair squeezing parameter is
  ``r_k = asinh √⟨n_k⟩`` (``κT`` at the center) — broadband twin-beam
  BSV: the output state IS
  :func:`ultrafastq.bsv_source.bogoliubov_evolve` (tested as an exact
  cross-module identity), with pair entanglement E_N = 2r_k/ln 2.
* CV cluster layer: momentum-squeezed inputs + CZ gates
  (``p_i += g x_j``, symmetric) per graph adjacency; the nullifiers
  ``δ_i = p_i − Σ_j A_ij x_j`` obey the EXACT finite-squeezing law
  ``Var(δ_i) = ½ e^{−2r}`` for ANY graph (→ ½ at r = 0, → 0 ideal).

Caveats: the closed forms are the weak-modulation first-tongue RWA —
use :func:`floquet_monodromy` directly for strong modulation. The gap
of the exact mode equation is displaced from Ω/2 by a fraction of order
δ of its half-width, so off the gap center the photon spectrum is
accurate while ``δ·κT`` is small (to 0.5 % at δ = 0.005, κT = π/2 for
|Δ| ≤ 1.3κ; :func:`.general_floquet.ptc_lossy_output` is exact). Optical-
frequency PTCs need modulation rates beyond current experiments, so
this is a theory-forward module with formula-level (not
measurement-level) anchors; the paper's specific multi-frequency →
graph-edge recipe is left as the general CZ-network construction.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from ..gaussian_multimode import MultimodeGaussianState, squeezer_symplectic

# ---------------------------------------------------------------------------
# Floquet band structure
# ---------------------------------------------------------------------------

def floquet_band_structure(mod_depth: float, mod_freq: float,
                           omega_grid: np.ndarray) -> dict:
    """First-tongue momentum band gap of the PTC (closed form).

    ``κ = δΩ/2``; growth ``g(ω) = √(κ² − (ω − Ω/2)²)`` inside the gap,
    0 outside; edges at (Ω/2)(1 ± δ).
    """
    om = np.asarray(omega_grid, dtype=float)
    kappa = 0.5 * mod_depth * mod_freq
    delta = om - 0.5 * mod_freq
    g = np.sqrt(np.clip(kappa**2 - delta**2, 0.0, None))
    return {
        "omega": om,
        "growth": g,
        "kappa": float(kappa),
        "gap_edges": (0.5 * mod_freq * (1 - mod_depth),
                      0.5 * mod_freq * (1 + mod_depth)),
        "in_gap": np.abs(delta) < kappa,
    }


def floquet_monodromy(a: float, q: float) -> dict:
    """Exact Floquet exponent of the Mathieu ODE
    ``y'' + [a − 2q cos 2τ] y = 0`` from the one-period monodromy
    matrix (numeric; the beyond-RWA reference). Growth per unit τ:
    ``μ = max ln|eig| / π``; first-order theory inside the tongue:
    μ = ½√(q² − (a−1)²).

    PTC mapping: a = (2ω_k/Ω)², q = −2δ·(ω_k/(Ω/2))² (≈ −2δ at the gap
    center); growth in physical time g = μ·Ω/2.
    """
    def rhs(tau, y):
        return [y[1], -(a - 2 * q * np.cos(2 * tau)) * y[0]]

    cols = []
    for y0 in ([1.0, 0.0], [0.0, 1.0]):
        sol = solve_ivp(rhs, (0.0, np.pi), y0, rtol=1e-11, atol=1e-12,
                        dense_output=False)
        cols.append(sol.y[:, -1])
    M = np.array(cols).T
    lam = np.linalg.eigvals(M)
    mu = float(np.log(np.max(np.abs(lam))) / np.pi)
    return {
        "monodromy": M,
        "eig_abs": np.sort(np.abs(lam)),
        "mu": mu,
        "unstable": bool(mu > 1e-9),
        "mu_first_order": float(0.5 * np.sqrt(max(q**2 - (a - 1) ** 2,
                                                  0.0))),
    }


# ---------------------------------------------------------------------------
# vacuum amplification and the output state
# ---------------------------------------------------------------------------

def vacuum_amplification(mod_depth: float, mod_freq: float,
                         duration: float,
                         omega_grid: Optional[np.ndarray] = None
                         ) -> dict:
    """Photon spectrum of PTC vacuum amplification.

    Each (k, −k) pair is a parametric amplifier of coupling κ detuned by
    ``Δ = ω − Ω/2``: ``⟨n(ω)⟩ = κ²T² [sinh(gT)/(gT)]²`` with
    ``g = √(κ² − Δ²)``, which is ``(κ/g)² sinh²(gT)`` inside the gap,
    ``κ²T²`` at its edges and ``(κ/|g|)² sin²(|g|T)`` outside (g
    imaginary). The spectrum is symmetric in the detuning and peaked at
    the gap center with ``n_max = sinh²(κT)`` exactly; outside the gap
    it oscillates below ``κ²/(Δ² − κ²)`` instead of growing. ``r`` is
    the two-mode squeezing parameter of the pair, ``sinh²r = ⟨n⟩``
    (``κT`` at the center), the argument of :func:`ptc_output_state`.
    """
    kappa = 0.5 * mod_depth * mod_freq
    if omega_grid is None:
        omega_grid = 0.5 * mod_freq \
            + np.linspace(-2 * kappa, 2 * kappa, 201)
    band = floquet_band_structure(mod_depth, mod_freq, omega_grid)
    delta = band["omega"] - 0.5 * mod_freq
    z2 = np.atleast_1d((kappa**2 - delta**2) * duration**2)
    z = np.sqrt(np.abs(z2))
    small = z < 1e-4
    inside = (z2 > 0) & ~small
    outside = (z2 < 0) & ~small
    sinhc = 1.0 + z2 / 6.0                       # sinh(z)/z for z → 0
    sinhc[inside] = np.sinh(z[inside]) / z[inside]
    sinhc[outside] = np.sin(z[outside]) / z[outside]
    r = np.arcsinh(np.abs(kappa * duration * sinhc)).reshape(np.shape(delta))
    return {
        "omega": band["omega"],
        "r": r,
        "n_photons": np.sinh(r) ** 2,
        "n_max": float(np.sinh(kappa * duration) ** 2),
        "kappa": band["kappa"],
        "in_gap": band["in_gap"],
    }


def ptc_output_state(r_k: Sequence[float]) -> MultimodeGaussianState:
    """The PTC output IS broadband twin-beam BSV: (k, −k) pairs
    two-mode squeezed at r_k — delegates to
    :func:`ultrafastq.bsv_source.bogoliubov_evolve` (exact identity)."""
    from ..bsv_source import bogoliubov_evolve

    return bogoliubov_evolve(np.asarray(r_k, dtype=float),
                             kind="twin_beam")


def entanglement_spectrum(r_k: Sequence[float]) -> dict:
    """Per-pair entanglement of the PTC output: E_N = 2r_k/ln2 exact,
    Duan–Simon per pair (violated wherever r_k > 0)."""
    from ..hhg_click_statistics import duan_simon_criterion

    r_k = np.asarray(r_k, dtype=float)
    st = ptc_output_state(r_k)
    en, ds = [], []
    for k, r in enumerate(r_k):
        pair = st.reduced([2 * k, 2 * k + 1])
        en.append(pair.log_negativity([0]))
        ds.append(duan_simon_criterion(pair.cov))
    return {
        "r_k": r_k,
        "log_negativity": np.array(en),
        "log_negativity_exact": 2.0 * r_k / np.log(2.0),
        "duan_simon": ds,
    }


# ---------------------------------------------------------------------------
# CV cluster states
# ---------------------------------------------------------------------------

def _cz_symplectic(n: int, i: int, j: int, g: float) -> np.ndarray:
    """CZ gate: p_i += g x_j, p_j += g x_i (xpxp ordering)."""
    S = np.eye(2 * n)
    S[2 * i + 1, 2 * j] += g
    S[2 * j + 1, 2 * i] += g
    return S


def cluster_state_synthesis(adjacency: np.ndarray,
                            r: float) -> MultimodeGaussianState:
    """CV cluster state on the graph ``adjacency`` (symmetric, zero
    diagonal): momentum-squeezed inputs (Var p = ½e^{−2r}) + CZ gates
    per edge weight."""
    A = np.asarray(adjacency, dtype=float)
    n = A.shape[0]
    if not np.allclose(A, A.T) or np.any(np.diag(A) != 0):
        raise ValueError("adjacency must be symmetric with zero "
                         "diagonal")
    st = MultimodeGaussianState.vacuum(n).apply_symplectic(
        squeezer_symplectic([r] * n, [np.pi / 2] * n))
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] != 0.0:
                st = st.apply_symplectic(_cz_symplectic(n, i, j,
                                                        A[i, j]))
    return st


def nullifier_variances(state: MultimodeGaussianState,
                        adjacency: np.ndarray) -> dict:
    """Nullifiers ``δ_i = p_i − Σ_j A_ij x_j``: for the canonical
    cluster ``Var(δ_i) = ½e^{−2r}`` EXACTLY, for any graph."""
    A = np.asarray(adjacency, dtype=float)
    n = A.shape[0]
    out = []
    for i in range(n):
        v = np.zeros(2 * n)
        v[2 * i + 1] = 1.0
        for j in range(n):
            v[2 * j] -= A[i, j]
        out.append(float(v @ state.cov @ v))
    return {
        "variances": np.array(out),
        "max_variance": float(np.max(out)),
        "cluster_certified": bool(np.max(out) < 0.5 - 1e-9),
    }
