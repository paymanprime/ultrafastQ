# SPDX-License-Identifier: MIT
"""Quantum states of light: photon statistics and phase-space representations.

This module provides the shared state layer used by both the quantum-driver
HHG subpackage (:mod:`ultrafastq.qhhg`) and the QED conditioning subpackage
(:mod:`ultrafastq.qed`).  States are represented in two complementary ways:

1. **Photon-number distributions** ``P(n)`` on a truncated Fock basis, used
   for ensemble averaging of strong-field observables over driver photon
   statistics (the Gorlach et al. 2023 picture).
2. **Gaussian phase-space data** (mean vector, covariance matrix) and Wigner
   functions on a quadrature grid, used for state visualization, squeezing
   analysis, and conditioning calculations.

All formulas are standard quantum optics; see e.g. Walls & Milburn,
*Quantum Optics* (2008), and Chekhova & Banzer, *Polarization of Light in
Classical, Quantum, and Nonlinear Optics* for BSV specifics.

Conventions
-----------
Quadratures are defined as ``x = (a + a†)/√2``, ``p = (a - a†)/(i√2)`` so the
vacuum variance is ``Var(x) = Var(p) = 1/2`` and the Wigner function of the
vacuum is ``W(x, p) = exp(-(x² + p²)) / π``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.special import gammaln

from .protocol import Moments, StateMethods

# ---------------------------------------------------------------------------
# Photon-number distributions
# ---------------------------------------------------------------------------

def coherent_pn(alpha: complex, n_max: int) -> np.ndarray:
    """Photon-number distribution of a coherent state ``|α⟩``.

    Parameters
    ----------
    alpha : complex
        Coherent amplitude. Mean photon number is ``|α|²``.
    n_max : int
        Highest Fock level included; returned array has length ``n_max + 1``.

    Returns
    -------
    numpy.ndarray
        ``P(n) = e^{-|α|²} |α|^{2n} / n!`` for ``n = 0..n_max``.

    Notes
    -----
    Uses log-space evaluation for numerical stability at large ``|α|²``.
    """
    nbar = abs(alpha) ** 2
    n = np.arange(n_max + 1)
    if nbar == 0:
        p = np.zeros(n_max + 1)
        p[0] = 1.0
        return p
    logp = -nbar + n * np.log(nbar) - gammaln(n + 1)
    return np.exp(logp)


def thermal_pn(nbar: float, n_max: int) -> np.ndarray:
    """Photon-number distribution of a single-mode thermal state.

    ``P(n) = nbar^n / (1 + nbar)^{n+1}`` — geometric (Bose-Einstein)
    statistics with ``g⁽²⁾(0) = 2``.

    Parameters
    ----------
    nbar : float
        Mean photon number (``nbar >= 0``).
    n_max : int
        Highest Fock level included.
    """
    if nbar < 0:
        raise ValueError("thermal nbar must be non-negative")
    n = np.arange(n_max + 1)
    if nbar == 0:
        p = np.zeros(n_max + 1)
        p[0] = 1.0
        return p
    logp = n * np.log(nbar) - (n + 1) * np.log(1.0 + nbar)
    return np.exp(logp)


def squeezed_vacuum_pn(r: float, n_max: int) -> np.ndarray:
    """Photon-number distribution of single-mode squeezed vacuum (BSV mode).

    Only even Fock states are populated:

    ``P(2m) = (2m)! / (2^m m!)² · tanh(r)^{2m} / cosh(r)``,  ``P(2m+1) = 0``.

    The mean photon number is ``sinh²(r)`` and the distribution is
    *superbunched*: ``g⁽²⁾(0) = 3 + 1/sinh²(r) > 3``.  A single mode of
    bright squeezed vacuum (BSV) as used in the Rasputnyi et al. (2024)
    HHG experiment has exactly these statistics.

    Parameters
    ----------
    r : float
        Squeezing parameter (``r >= 0``).  ``r = 0`` returns the vacuum.
    n_max : int
        Highest Fock level included.
    """
    if r < 0:
        raise ValueError("squeezing parameter r must be non-negative")
    p = np.zeros(n_max + 1)
    if r == 0:
        p[0] = 1.0
        return p
    m = np.arange(0, n_max // 2 + 1)
    # log P(2m) = log((2m)!) - 2 log(2^m m!) + 2m log(tanh r) - log(cosh r)
    logp = (
        gammaln(2 * m + 1)
        - 2 * (m * np.log(2.0) + gammaln(m + 1))
        + 2 * m * np.log(np.tanh(r))
        - np.log(np.cosh(r))
    )
    even = 2 * m
    valid = even <= n_max
    p[even[valid]] = np.exp(logp[valid])
    return p


def multimode_bsv_pn(nbar_total: float, n_modes: int, n_max: int, *, exact: bool = False) -> np.ndarray:
    """Photon-number distribution of multimode bright squeezed vacuum.

    **Default (bright limit).**  The photon counting of a classical intensity
    with the bright-limit law of ``M`` identical squeezed-vacuum modes, the
    gamma law of shape ``k = M/2`` (each squeezed mode fluctuates along one
    quadrature: a χ² of one degree of freedom, half the two of a thermal
    mode), is the negative binomial

    ``P(n) = Γ(n + M/2) / (n! Γ(M/2)) · (nbar/(nbar + M/2))^n
    · (M/2/(nbar + M/2))^{M/2}``

    where ``nbar`` is the *total* mean photon number: g² = 1 + 2/M (3 for M = 1, → 1 as M → ∞), the model used for the
    measured BSV statistics of Spasibko et al., PRL 119, 223603 (2017). It is the bright limit only: the exact law has
    ``g² = 1 + 2/M + 1/nbar`` (1.75 at nbar = 4, M = 4, against 1.5 here), and squeezed vacuum populates only even total
    photon numbers, where this law puts 38 % of the weight of M = 1, nbar = 4 on odd n.

    **Exact** (``exact=True``). The total of ``M`` independent squeezed vacua of ``sinh²r = nbar/M`` each, the M-fold
    convolution of :func:`squeezed_vacuum_pn`: its generating function ``[cosh r]^{-M} (1 − s² tanh²r)^{-M/2}`` gives
    only even ``n = 2j`` with

    ``P(2j) = Γ(j + M/2) / (j! Γ(M/2)) · tanh^{2j} r · cosh^{−M} r``,

    a negative binomial in ``j = n/2`` (mean ``nbar``, g² = 1 + 2/M + 1/nbar; M = 1 is :func:`squeezed_vacuum_pn`).

    Parameters
    ----------
    nbar_total : float
        Total mean photon number across all modes.
    n_modes : int
        Number of (identical) Schmidt modes ``M >= 1``.
    n_max : int
        Highest total photon number included.
    exact : bool
        The exact law instead of the bright-limit negative binomial.
    """
    if n_modes < 1:
        raise ValueError("n_modes must be >= 1")
    if nbar_total < 0:
        raise ValueError("nbar_total must be non-negative")
    n = np.arange(n_max + 1)
    if nbar_total == 0:
        p = np.zeros(n_max + 1)
        p[0] = 1.0
        return p
    if exact:
        kk = n_modes / 2.0
        r = float(np.arcsinh(np.sqrt(nbar_total / n_modes)))
        j = np.arange(n_max // 2 + 1)
        logp = (gammaln(j + kk) - gammaln(j + 1) - gammaln(kk)
                + 2 * j * np.log(np.tanh(r)) - n_modes * np.log(np.cosh(r)))
        p = np.zeros(n_max + 1)
        p[2 * j] = np.exp(logp)
        return p
    k = n_modes / 2.0  # effective cell number for squeezed vacuum
    q = nbar_total / (nbar_total + k)
    logp = (
        gammaln(n + k)
        - gammaln(n + 1)
        - gammaln(k)
        + n * np.log(q)
        + k * np.log(1.0 - q)
    )
    return np.exp(logp)


def g2_from_pn(pn: np.ndarray) -> float:
    """Second-order correlation ``g⁽²⁾(0)`` from a photon-number distribution.

    ``g⁽²⁾(0) = ⟨n(n-1)⟩ / ⟨n⟩²``.

    Returns ``nan`` for the vacuum (undefined).
    """
    n = np.arange(len(pn))
    nbar = float(np.sum(pn * n))
    if nbar == 0:
        return float("nan")
    nn1 = float(np.sum(pn * n * (n - 1)))
    return nn1 / nbar**2


def mandel_q(pn: np.ndarray) -> float:
    """Mandel Q parameter, ``Q = (Var(n) - ⟨n⟩)/⟨n⟩``.

    ``Q = 0`` for Poissonian (coherent) light, ``Q > 0`` super-Poissonian,
    ``-1 <= Q < 0`` sub-Poissonian (non-classical).
    """
    n = np.arange(len(pn))
    nbar = float(np.sum(pn * n))
    if nbar == 0:
        return float("nan")
    var = float(np.sum(pn * n**2)) - nbar**2
    return (var - nbar) / nbar


def mean_n(pn: np.ndarray) -> float:
    """Mean photon number of a distribution."""
    return float(np.sum(pn * np.arange(len(pn))))


# ---------------------------------------------------------------------------
# Field-amplitude (P-like) distributions for ensemble-averaged strong-field
# calculations.  For a driver with slowly varying photon statistics the
# harmonic yield is averaged over the distribution of *cycle-averaged field
# amplitudes* (equivalently intensities), which for Gaussian states follows
# from the Husimi/positive-P marginal.
# ---------------------------------------------------------------------------

def intensity_correlation_orders(orders, n_modes: int = 1, nbar: Optional[float] = None,
                                 statistics: str = "degenerate") -> np.ndarray:
    """Normalized intensity moments ``g^(n) = <I^n>/<I>^n`` of the cycle-averaged
    intensity law used by the BSV and thermal driver models.

    Degenerate single-beam BSV with ``M`` real-coefficient modes has the
    gamma law of shape ``k = M/2`` (``statistics="degenerate"``), one arm of
    a twin beam or thermal light shape ``k = M`` (``"twin_beam"``), so
    ``g^(n) = Gamma(k + n) / (Gamma(k) k^n)``; for ``M = 1`` this is
    ``(2n - 1)!!`` (``3, 15, 105, ...``).  That is the bright limit.

    With ``nbar`` (the *total* mean photon number) the exact normally ordered
    moments of the photon-number law are returned instead.  For ``M`` equally
    populated squeezed-vacuum modes the normally ordered generating function
    factorizes over the modes,

    ``<:exp(xi n):> = [1 - 2 xi nbar/M - xi^2 nbar/M]^(-M/2)``

    (a single mode contributes ``[(1 - xi n)^2 - xi^2 n(n+1)]^(-1/2)`` with
    ``n = nbar/M``), and ``g^(n) = n! [xi^n] <:exp(xi n):> / nbar^n``.  At
    ``M = 1`` this gives ``g^(2) = 3 + 1/nbar``, ``g^(3) = 15 + 9/nbar`` and
    ``g^(4) = 105 + 90/nbar + 9/nbar^2``, and for any ``M`` the second order
    reduces to the library's convention ``g^(2) = 1 + 2/M + 1/nbar``.  Thermal
    modes (``statistics="twin_beam"``) have no such correction: their
    normally ordered moments are the gamma-law ones exactly, so ``nbar`` is
    ignored.  Integer orders are required when ``nbar`` is given.

    This is the public route the Spasibko et al. comparison of the validation
    suite is driven through (in its bright limit, at 10^5-10^6 photons per
    pulse), and the exact values are the reference against which
    :func:`ultrafastq.experiment.ensemble_node_statistics_error` states the
    model error of the classical-field mixture picture.
    """
    from scipy.special import gammaln
    orders = np.atleast_1d(np.asarray(orders, dtype=float))
    k = 0.5 * n_modes if statistics == "degenerate" else float(n_modes)
    g = np.exp(gammaln(k + orders) - gammaln(k) - orders * np.log(k))
    if nbar is None or nbar <= 0 or statistics != "degenerate":
        return g
    if not np.allclose(orders, np.round(orders)):
        raise ValueError("integer orders are required for the finite-nbar (exact) moments")
    n_max = int(np.max(orders))
    a = 2.0 * float(nbar) / n_modes
    b = float(nbar) / n_modes                        # u = a xi + b xi^2
    coef = np.zeros(n_max + 1)                       # coefficients of xi^0 ... xi^n_max of <:exp(xi n):>
    u_pow = np.zeros(n_max + 1)
    u_pow[0] = 1.0
    for j in range(n_max + 1):
        coef += np.exp(gammaln(k + j) - gammaln(k) - gammaln(j + 1)) * u_pow   # (1 - u)^{-k} = sum_j C(k+j-1, j) u^j
        nxt = np.zeros(n_max + 1)                    # u^{j+1} = u^j (a xi + b xi^2), truncated
        nxt[1:] += a * u_pow[:-1]
        nxt[2:] += b * u_pow[:-2]
        u_pow = nxt
    return np.array([np.exp(gammaln(o + 1)) * coef[int(o)] / float(nbar) ** o for o in orders])


def intensity_distribution(
    kind: str,
    mean_intensity: float,
    n_modes: float = 1,
    n_points: int = 400,
    i_max_factor: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized distribution of instantaneous (cycle-averaged) intensity.

    This is the central object of the quantum-driver ensemble picture
    (Gorlach et al., Nat. Phys. 2023): observables like the HHG spectrum are
    computed classically at fixed intensity ``I`` and then averaged over
    ``P(I)`` of the driving state.

    Parameters
    ----------
    kind : {"coherent", "thermal", "bsv"}
        Driver photon statistics. ``coherent`` → delta-like (a narrow
        distribution is returned for numerical convenience); ``thermal`` →
        exponential; ``bsv`` → single- or multimode squeezed vacuum,
        chi-square-like with ``n_modes/2`` degrees of freedom (Pareto-like
        heavy tail at high gain for M = 1).
    mean_intensity : float
        Mean intensity in arbitrary (user) units; the returned axis carries
        the same units.
    n_modes : float
        Mode number for BSV: the gamma law of shape ``n_modes/2``, so an effective (real) mode number is allowed.
    n_points : int
        Grid size.
    i_max_factor : float
        Upper edge of the grid in units of the mean intensity.

    Returns
    -------
    (I, P) : tuple of numpy.ndarray
        Intensity grid and probability density normalized to ``∫P dI = 1``.
    """
    if mean_intensity <= 0:
        raise ValueError("mean_intensity must be positive")
    if kind == "bsv" and n_modes < 2:
        # k = 1/2 gamma distribution: integrable 1/√I singularity at 0 and a
        # heavy tail.  A sqrt-spaced grid resolves both, and the domain is
        # widened so the clipped tail carries negligible mean.
        u = np.linspace(0.0, 1.0, n_points)
        I = (u**2) * max(i_max_factor, 30.0) * mean_intensity
    else:
        I = np.linspace(0.0, i_max_factor * mean_intensity, n_points)
    if kind == "coherent":
        # Narrow Gaussian standing in for δ(I - Ī): relative width 1%.
        sigma = 0.01 * mean_intensity
        P = np.exp(-((I - mean_intensity) ** 2) / (2 * sigma**2))
    elif kind == "thermal":
        P = np.exp(-I / mean_intensity) / mean_intensity
    elif kind == "bsv":
        # Gamma distribution with shape k = M/2, mean Ī:
        # P(I) ∝ I^{k-1} exp(-k I / Ī).  M=1 → 1/√I divergence and heavy
        # tail — the "superbunched" intensity statistics of single-mode BSV.
        k = n_modes / 2.0
        theta = mean_intensity / k
        # evaluated in log space; for k < 1 the density diverges as I → 0
        # (integrably), so the exponent is capped at the largest finite double
        # instead of overflowing to inf on a grid point at I ≈ 0
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = ((k - 1) * np.log(np.where(I > 0, I, 1.0)) - I / theta
                    - gammaln(k) - k * np.log(theta))
            P = np.where(I > 0, np.exp(np.minimum(logp, 709.0)), 0.0)
        if k == 1:
            P = np.where(I > 0, P, 1.0 / theta)  # the exponential law (two modes): finite at I = 0
        if k < 1:
            P[0] = 0.0  # integrable singularity; drop the I=0 point
    else:
        raise ValueError(f"unknown driver kind: {kind!r}")
    norm = np.trapezoid(P, I)
    return I, P / norm


# ---------------------------------------------------------------------------
# Gaussian phase-space layer and Wigner functions
# ---------------------------------------------------------------------------

@dataclass
class GaussianState(StateMethods):
    """Single-mode Gaussian state: mean quadrature vector and covariance.

    It implements :class:`ultrafastq.states.protocol.StateProtocol` (``moments``, ``reduced``, ``apply``,
    ``probability``, ``to``).

    Attributes
    ----------
    mean : numpy.ndarray, shape (2,)
        ``(⟨x⟩, ⟨p⟩)`` with ``x = (a + a†)/√2``.
    cov : numpy.ndarray, shape (2, 2)
        Quadrature covariance matrix. Vacuum: ``cov = I/2``.
    """

    mean: np.ndarray = field(default_factory=lambda: np.zeros(2))
    cov: np.ndarray = field(default_factory=lambda: 0.5 * np.eye(2))

    @classmethod
    def vacuum(cls) -> "GaussianState":
        """The vacuum state."""
        return cls()

    @classmethod
    def coherent(cls, alpha: complex) -> "GaussianState":
        """Coherent state ``|α⟩``: displaced vacuum."""
        mean = np.array([np.sqrt(2) * alpha.real, np.sqrt(2) * alpha.imag])
        return cls(mean=mean, cov=0.5 * np.eye(2))

    @classmethod
    def squeezed_vacuum(cls, r: float, phi: float = 0.0) -> "GaussianState":
        """Squeezed vacuum with squeezing ``r`` along angle ``phi``.

        Quadrature variances along the principal axes are ``e^{∓2r}/2``; with ``phi = 0`` the x quadrature is
        squeezed, whereas ``phasespace.squeezed_vacuum(r)`` follows the drivers and by default anti-squeezes x
        (``phi = π/2`` here gives that state).
        """
        c, s = np.cos(phi), np.sin(phi)
        R = np.array([[c, -s], [s, c]])
        D = 0.5 * np.diag([np.exp(-2 * r), np.exp(2 * r)])
        return cls(mean=np.zeros(2), cov=R @ D @ R.T)

    def displaced(self, alpha: complex) -> "GaussianState":
        """Return the state displaced by ``D(α)`` (mean shifts, cov fixed)."""
        shift = np.array([np.sqrt(2) * alpha.real, np.sqrt(2) * alpha.imag])
        return GaussianState(mean=self.mean + shift, cov=self.cov.copy())

    @property
    def mean_photon_number(self) -> float:
        """``⟨n⟩ = (⟨x⟩² + ⟨p⟩² + Tr cov)/2 - 1/2``."""
        return 0.5 * (self.mean @ self.mean + np.trace(self.cov)) - 0.5

    @property
    def purity(self) -> float:
        """``Tr ρ² = 1 / (2 √det cov)`` for a single-mode Gaussian state."""
        return 1.0 / (2.0 * np.sqrt(np.linalg.det(self.cov)))

    def moments(self, order: int = 2) -> Moments:
        """The moment record: ``<a>``, ``<δa†δa>`` and ``<δaδa>``, complete at second order (the higher cumulants of a
        Gaussian state vanish); the same record as the multimode state's, computed here from the mean and the
        covariance so that ``states`` imports nothing from the layer above it."""
        m = np.asarray(self.mean, float)
        V = np.asarray(self.cov, float)
        alpha = np.array([(m[0] + 1j * m[1]) / np.sqrt(2.0)])
        normal = np.array([[0.5 * (V[0, 0] + V[1, 1] + 1j * (V[0, 1] - V[1, 0])) - 0.5]])
        pair = np.array([[0.5 * (V[0, 0] - V[1, 1] + 1j * (V[0, 1] + V[1, 0]))]])
        return Moments(alpha, normal, pair, 2, None)

    def reduced(self, keep) -> "GaussianState":
        """The state itself for ``keep`` = 0 (or ``[0]``): a single mode has no other subsystem."""
        if [int(k) for k in np.atleast_1d(keep)] != [0]:
            raise ValueError(f"a single-mode state has only mode 0, not {keep!r}")
        return GaussianState(mean=np.array(self.mean, dtype=float), cov=np.array(self.cov, dtype=float))

    def wigner(
        self, x: np.ndarray, p: np.ndarray, *, indexing: str = "xy"
    ) -> np.ndarray:
        """Wigner function on a quadrature grid.

        Parameters
        ----------
        x, p : numpy.ndarray
            1D quadrature axes.
        indexing : {"xy", "ij"}
            Orientation of the returned array, as in ``numpy.meshgrid``:
            ``"xy"`` (the default of the Gaussian core) has rows p and
            columns x, shape ``(len(p), len(x))``, the orientation that
            ``matplotlib`` draws; ``"ij"`` has rows x and columns p, shape
            ``(len(x), len(p))``, the default of the non-Gaussian core
            (``nongaussian``). The same keyword selects either on every
            ``wigner`` of the two cores.
        """
        X, P = np.meshgrid(x, p, indexing=indexing)
        d = np.stack([X - self.mean[0], P - self.mean[1]], axis=-1)
        cinv = np.linalg.inv(self.cov)
        expo = -0.5 * np.einsum("...i,ij,...j->...", d, cinv, d)
        return np.exp(expo) / (2 * np.pi * np.sqrt(np.linalg.det(self.cov)))


def cat_state_wigner(
    alpha: complex,
    x: np.ndarray,
    p: np.ndarray,
    parity: str = "even",
    *,
    indexing: str = "xy",
) -> np.ndarray:
    """Wigner function of a Schrödinger cat state ``|α⟩ ± |−α⟩`` (normalized).

    The interference fringes at the phase-space origin are the hallmark of
    the optical cat states produced by HHG conditioning (Lewenstein et al.,
    Nat. Phys. 2021).

    Parameters
    ----------
    alpha : complex
        Cat amplitude.
    x, p : numpy.ndarray
        Quadrature axes.
    parity : {"even", "odd"}
        Sign of the superposition: even → ``+``, odd → ``−``.
    indexing : {"xy", "ij"}
        Orientation of the returned array, as in :meth:`GaussianState.wigner`:
        ``"xy"`` (default) has rows p and columns x, ``"ij"`` rows x and
        columns p.

    Returns
    -------
    numpy.ndarray
        Wigner function; integrates to 1 and takes negative values (the
        non-classicality witness) for any ``α ≠ 0`` (odd) or ``|α| > 0``
        (even, away from the trivial limit).
    """
    sign = +1.0 if parity == "even" else -1.0
    X, P = np.meshgrid(x, p, indexing=indexing)
    ax, ap = np.sqrt(2) * alpha.real, np.sqrt(2) * alpha.imag
    g_plus = np.exp(-((X - ax) ** 2 + (P - ap) ** 2))
    g_minus = np.exp(-((X + ax) ** 2 + (P + ap) ** 2))
    fringe = (
        2.0
        * np.exp(-(X**2 + P**2))
        * np.cos(2.0 * (ap * X - ax * P))
    )
    norm = 2.0 * (1.0 + sign * np.exp(-2.0 * abs(alpha) ** 2))
    return (g_plus + g_minus + sign * fringe) / (np.pi * norm)


def wigner_negativity(W: np.ndarray, x: np.ndarray, p: np.ndarray, *, indexing: str = "xy") -> float:
    """Integrated Wigner negativity ``∫ |W| dx dp − 1`` (0 for classicalish states).

    ``indexing`` is the orientation of ``W``, the keyword of the ``wigner``
    that computed it: ``"xy"`` (default, the Gaussian core's) rows p and
    columns x, shape ``(len(p), len(x))``; ``"ij"`` (the non-Gaussian core's
    default) rows x and columns p. An array whose shape does not fit the
    grids in the stated orientation is refused."""
    if indexing not in ("xy", "ij"):
        raise ValueError(f"indexing is 'xy' (rows p, columns x) or 'ij' (rows x, columns p), not {indexing!r}")
    W = np.asarray(W)
    rows, cols = (p, x) if indexing == "xy" else (x, p)
    if W.shape != (np.size(rows), np.size(cols)):
        raise ValueError(f"W has shape {W.shape}; with indexing={indexing!r} these grids need "
                         f"{(np.size(rows), np.size(cols))}")
    absint = np.trapezoid(np.trapezoid(np.abs(W), cols, axis=1), rows)
    return float(absint - 1.0)
