# SPDX-License-Identifier: MIT
"""N-mode Gaussian states: the joint formalism for the harmonic comb.

Conventions (consistent with the single-mode :class:`GaussianState`):
quadrature ordering ``(x₁, p₁, x₂, p₂, …)`` ("xpxp"), vacuum covariance
``I/2`` (Var x = 1/2), symplectic form ``Ω = ⊕ₖ [[0, 1], [−1, 0]]``, and
``aₖ = (xₖ + i pₖ)/√2``.

Provides
--------
* :class:`MultimodeGaussianState` — mean vector + covariance matrix with
  symplectic evolution, reduction, photon numbers, purity.
* :func:`williamson` — σ = S D Sᵀ with D = diag(ν₁, ν₁, …), the
  symplectic eigenvalues ν ≥ 1/2 (thermal decomposition of any state).
* :func:`bloch_messiah` — Euler decomposition of a symplectic matrix
  S = O₁ D O₂ into passive · squeeze · passive (the supermode structure
  of any Gaussian unitary).
* Entanglement: :meth:`log_negativity` for arbitrary bipartitions
  (PPT symplectic eigenvalues), :meth:`entanglement_entropy` of any mode
  subset, both with closed-form TMSV anchors.
* Builders: beamsplitters, phase rotations, single/two-mode squeezers,
  per-mode loss channels.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union, cast

import numpy as np
import numpy.typing as npt
from scipy.linalg import schur, sqrtm

from ..states.core import GaussianState
from ..states.protocol import Moments, StateMethods


def symplectic_form(n_modes: int) -> np.ndarray:
    """Ω = ⊕ [[0, 1], [−1, 0]] in xpxp ordering."""
    w = np.array([[0.0, 1.0], [-1.0, 0.0]])
    O = np.zeros((2 * n_modes, 2 * n_modes))
    for k in range(n_modes):
        O[2 * k:2 * k + 2, 2 * k:2 * k + 2] = w
    return O


def is_symplectic(S: np.ndarray, tol: float = 1e-8) -> bool:
    n = S.shape[0] // 2
    O = symplectic_form(n)
    return bool(np.allclose(S @ O @ S.T, O, atol=tol))


# ---------------------------------------------------------------------------
# decompositions
# ---------------------------------------------------------------------------

def williamson(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Williamson decomposition σ = S D Sᵀ, D = diag(ν₁, ν₁, ν₂, ν₂, …).

    ν ≥ 1/2 are the symplectic eigenvalues (thermal occupations
    n̄ₖ = νₖ − 1/2); S is symplectic. Algorithm: M = σ^{1/2},
    K = M Ω M (antisymmetric), real Schur K = O T Oᵀ with 2×2 blocks
    [[0, ν], [−ν, 0]], then S = M O D^{−1/2}.
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0] // 2
    Om = symplectic_form(n)
    M = np.real(sqrtm(cov))
    K = M @ Om @ M
    T, O = schur(K, output="real")
    # normalize block signs/order: enforce T[2k, 2k+1] > 0 by swapping
    for k in range(n):
        i = 2 * k
        if T[i, i + 1] < 0:
            O[:, [i, i + 1]] = O[:, [i + 1, i]]
            T[[i, i + 1], :] = T[[i + 1, i], :]
            T[:, [i, i + 1]] = T[:, [i + 1, i]]
    nus = np.array([T[2 * k, 2 * k + 1] for k in range(n)])
    D = np.diag(np.repeat(nus, 2))
    S = M @ O @ np.diag(np.repeat(1.0 / np.sqrt(nus), 2))
    return S, D


def symplectic_eigenvalues(cov: np.ndarray) -> np.ndarray:
    """|eigenvalues| of iΩσ, one per mode, sorted ascending (ν ≥ 1/2)."""
    n = cov.shape[0] // 2
    ev = np.linalg.eigvals(1j * symplectic_form(n) @ cov)
    nus = np.sort(np.abs(np.real_if_close(ev)))
    return nus[::2]  # pairs ±ν


def bloch_messiah(S: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Euler/Bloch–Messiah decomposition S = O₁ · diag(e^{r},e^{−r},…) · O₂.

    O₁, O₂ orthogonal AND symplectic (passive: beamsplitters + phases);
    the middle factor is a direct sum of single-mode squeezers — the
    supermode squeezing structure of any Gaussian unitary.

    Algorithm: the singular triplets of a symplectic S come in pairs,
    (σ, u, v) with σ ≥ 1 and its partner (1/σ, Ωᵀu, Ωᵀv). Each left
    singular vector u with σ > 1 gives one plane (u, Ωᵀu) of O₁, with
    r = ln σ, and the plane (v, Ωᵀv), v = Sᵀu/σ, of O₂. The singular
    space of σ = 1 (unsqueezed modes, of even dimension; all of it for a
    passive S) is Ω-invariant and holds its own partners, so its planes
    are built one at a time: the vector of the space least spanned by
    the planes already chosen, orthogonalized against them, and its
    partner. The squeezing parameters are sorted in decreasing order.
    The factors are verified before they are returned (O₁ and O₂
    orthogonal, O₁ D O₂ = S): a matrix that is not symplectic raises
    ``ValueError``.
    """
    S = np.asarray(S, dtype=float)
    n = S.shape[0] // 2
    Om = symplectic_form(n)
    U, sv, _ = np.linalg.svd(S)
    unit = 1e3 * np.finfo(float).eps * max(1.0, float(sv[0]))    # singular values this close to one are unsqueezed
    W = np.zeros((2 * n, 2 * n))
    O2 = np.zeros((2 * n, 2 * n))
    rs = np.zeros(n)
    used = np.zeros((2 * n, 0))

    def add_plane(v: np.ndarray, used: np.ndarray) -> np.ndarray:
        k = used.shape[1] // 2
        right = S.T @ v
        sigma = float(np.linalg.norm(right))
        right = right / sigma
        W[:, 2 * k], W[:, 2 * k + 1] = v, Om.T @ v
        O2[2 * k], O2[2 * k + 1] = right, Om.T @ right
        rs[k] = np.log(sigma)
        return np.column_stack([used, v, Om.T @ v])

    def residual(v: np.ndarray, used: np.ndarray) -> np.ndarray:
        for _ in range(2):                                       # twice: the second pass removes the rounding
            v = v - used @ (used.T @ v)
        return v

    refusal = ("bloch_messiah: the matrix is not symplectic (no decomposition into passive, squeezing and passive "
               "factors reproduces it)")
    for j in np.nonzero(sv > 1.0 + unit)[0]:                     # squeezed planes, in decreasing order of σ
        v = residual(U[:, j], used)
        if used.shape[1] == 2 * n or np.linalg.norm(v) < 1e-6:   # more stretched directions than planes
            raise ValueError(refusal)
        used = add_plane(v / np.linalg.norm(v), used)
    idle = U[:, np.abs(sv - 1.0) <= unit]                        # the singular space of σ = 1
    while used.shape[1] < 2 * n and idle.shape[1]:
        R = np.column_stack([residual(idle[:, k], used) for k in range(idle.shape[1])])
        norms = np.linalg.norm(R, axis=0)
        k = int(np.argmax(norms))
        if norms[k] < 1e-6:
            break
        used = add_plane(R[:, k] / norms[k], used)
    D = np.diag(np.concatenate([[np.exp(r), np.exp(-r)] for r in rs]))
    eye = np.eye(2 * n)
    scale = max(1.0, float(sv[0]))
    if not (used.shape[1] == 2 * n and np.max(np.abs(W @ W.T - eye)) <= 1e-8
            and np.max(np.abs(O2 @ O2.T - eye)) <= 1e-8 and np.max(np.abs(W @ D @ O2 - S)) <= 1e-8 * scale):
        raise ValueError(refusal)
    return W, D, O2


# ---------------------------------------------------------------------------
# symplectic builders
# ---------------------------------------------------------------------------

def squeezer_symplectic(rs: Sequence[float],
                        phis: Optional[Sequence[float]] = None) -> np.ndarray:
    """Direct sum of single-mode squeezers S(r, φ) (φ = squeeze angle)."""
    n = len(rs)
    phis = phis if phis is not None else [0.0] * n
    S = np.zeros((2 * n, 2 * n))
    for k, (r, ph) in enumerate(zip(rs, phis)):
        c, s = np.cos(ph), np.sin(ph)
        R = np.array([[c, -s], [s, c]])
        S[2 * k:2 * k + 2, 2 * k:2 * k + 2] = R @ np.diag(
            [np.exp(-r), np.exp(r)]) @ R.T
    return S


def beamsplitter_symplectic(n_modes: int, i: int, j: int,
                            theta: float) -> np.ndarray:
    """Beamsplitter between modes i, j (cos θ transmission amplitude)."""
    S = np.eye(2 * n_modes)
    c, s = np.cos(theta), np.sin(theta)
    for q in range(2):
        S[2 * i + q, 2 * i + q] = c
        S[2 * j + q, 2 * j + q] = c
        S[2 * i + q, 2 * j + q] = s
        S[2 * j + q, 2 * i + q] = -s
    return S


def phase_symplectic(thetas: Sequence[float]) -> np.ndarray:
    """Per-mode phase rotations."""
    n = len(thetas)
    S = np.zeros((2 * n, 2 * n))
    for k, th in enumerate(thetas):
        c, s = np.cos(th), np.sin(th)
        S[2 * k:2 * k + 2, 2 * k:2 * k + 2] = [[c, -s], [s, c]]
    return S


def two_mode_squeezer_symplectic(n_modes: int, i: int, j: int,
                                 r: float) -> np.ndarray:
    """Two-mode squeezer exp[r(aᵢ†aⱼ† − aᵢaⱼ)] between modes i and j.

    In the Heisenberg picture aᵢ → aᵢ cosh r + aⱼ† sinh r, so xᵢ gains +xⱼ sinh r and pᵢ gains −pⱼ sinh r (the matrix
    below).
    """
    S = np.eye(2 * n_modes)
    ch, sh = np.cosh(r), np.sinh(r)
    for (q, sgn) in ((0, +1.0), (1, -1.0)):  # x couples +, p couples −
        S[2 * i + q, 2 * i + q] = ch
        S[2 * j + q, 2 * j + q] = ch
        S[2 * i + q, 2 * j + q] = sgn * sh
        S[2 * j + q, 2 * i + q] = sgn * sh
    return S


# ---------------------------------------------------------------------------
# the state class
# ---------------------------------------------------------------------------

class MultimodeGaussianState(StateMethods):
    """N-mode Gaussian state: mean vector (2N) + covariance (2N × 2N).

    It implements :class:`ultrafastq.states.protocol.StateProtocol` (``moments``, ``reduced``, ``apply``,
    ``probability``, ``to``).
    """

    added_noise: float                                           # set by from_moments only

    def __init__(self, mean: np.ndarray, cov: np.ndarray, modes: Optional[Sequence[Any]] = None) -> None:
        self.mean = np.asarray(mean, dtype=float)
        self.cov = np.asarray(cov, dtype=float)
        if self.cov.shape[0] != self.mean.shape[0] or \
                self.cov.shape[0] % 2 != 0:
            raise ValueError("cov must be 2N x 2N matching mean length 2N")
        self.n_modes = self.mean.shape[0] // 2
        self.modes = modes                                       # optional ModeSpec (ultrafastq.modes), validated below

    @property
    def modes(self) -> Optional[tuple[Any, ...]]:
        return self._modes

    @modes.setter
    def modes(self, spec: Optional[Sequence[Any]]) -> None:
        if spec is not None and len(spec) != self.n_modes:
            raise ValueError(f"mode spec has {len(spec)} modes, state has {self.n_modes}")
        self._modes = None if spec is None else tuple(spec)

    # ---- constructors -----------------------------------------------------
    @classmethod
    def vacuum(cls, n_modes: int) -> "MultimodeGaussianState":
        return cls(np.zeros(2 * n_modes), 0.5 * np.eye(2 * n_modes))

    @classmethod
    def from_single_modes(cls, states: Sequence[GaussianState]
                          ) -> "MultimodeGaussianState":
        """Direct sum (product state) of library single-mode states."""
        n = len(states)
        mean = np.concatenate([s.mean for s in states])
        cov = np.zeros((2 * n, 2 * n))
        for k, s in enumerate(states):
            cov[2 * k:2 * k + 2, 2 * k:2 * k + 2] = s.cov
        return cls(mean, cov)

    @classmethod
    def two_mode_squeezed(cls, r: float) -> "MultimodeGaussianState":
        S = two_mode_squeezer_symplectic(2, 0, 1, r)
        return cls.vacuum(2).apply_symplectic(S)

    # ---- evolution and channels -------------------------------------------
    @classmethod
    def from_moments(cls, alpha: npt.ArrayLike, N: npt.ArrayLike, M: npt.ArrayLike,
                     restore_physicality: bool = True) -> "MultimodeGaussianState":
        """Build the state from its normally ordered moments.

        ``alpha_i = <a_i>``, ``N_ij = <da_i^dag da_j>`` (Hermitian) and
        ``M_ij = <da_i da_j>`` (symmetric) with ``a = (x + ip)/sqrt2`` give
        ``mean = sqrt2 (Re alpha, Im alpha)`` and, per mode pair,
        ``sigma_xx = Re N + Re M + delta/2``, ``sigma_pp = Re N - Re M + delta/2``,
        ``sigma_xp = Im M + Im N``.  This is the one covariance convention shared by
        every route that produces a Gaussian state from second-order emission
        (rank-one ansatz, connected-kernel route, Slater-determinant and
        exact-diagonalization current correlations).  When the moments of a
        linearized (second-order) emission violate the uncertainty principle,
        ``restore_physicality`` adds the minimal isotropic noise that restores
        ``sigma + i Omega/2 >= 0``; the amount is stored in ``added_noise``.
        """
        alpha = np.atleast_1d(np.asarray(alpha, dtype=complex))
        N = np.atleast_2d(np.asarray(N, dtype=complex))
        M = np.atleast_2d(np.asarray(M, dtype=complex))
        n = len(alpha)
        mean = np.zeros(2 * n)
        cov = np.zeros((2 * n, 2 * n))
        for i in range(n):
            mean[2 * i] = np.sqrt(2.0) * alpha[i].real
            mean[2 * i + 1] = np.sqrt(2.0) * alpha[i].imag
            for j in range(n):
                d = 0.5 if i == j else 0.0
                cov[2 * i, 2 * j] = N[i, j].real + M[i, j].real + d
                cov[2 * i + 1, 2 * j + 1] = N[i, j].real - M[i, j].real + d
                cov[2 * i, 2 * j + 1] = M[i, j].imag + N[i, j].imag
                cov[2 * i + 1, 2 * j] = M[i, j].imag - N[i, j].imag
        cov = 0.5 * (cov + cov.T)
        added = 0.0
        if restore_physicality:
            lam = np.linalg.eigvalsh(cov + 0.5j * symplectic_form(n))
            if lam[0] < -1e-12:
                added = float(-lam[0])
                cov = cov + added * np.eye(2 * n)
        st = cls(mean, cov)
        st.added_noise = added
        return st

    def apply_symplectic(self, S: np.ndarray) -> "MultimodeGaussianState":
        """Apply a symplectic matrix. ``S`` must satisfy ``SΩSᵀ = Ω`` to ``1e-9`` times the largest squared row norm of
        ``S`` (at least 1): the round-off of ``SΩSᵀ`` grows with the square of the entries of ``S``, so the limit is
        relative to them, at the round-off level of the analytic and matrix-exponential builders of this module at any
        squeezing (an absolute 1e-9, refused a two-mode squeezer at r = 10). A matrix that fails the guard is rejected
        with its residual rather than propagated."""
        O = symplectic_form(S.shape[0] // 2)
        resid = float(np.abs(S @ O @ S.T - O).max())
        limit = 1e-9 * max(1.0, float(np.max(np.sum(S * S, axis=1))))
        if resid > limit:
            raise ValueError(f"matrix is not symplectic: max |SΩSᵀ − Ω| = {resid:.2e} (limit {limit:.1e}: 1e-9 times "
                             "the largest squared row norm of S)")
        return MultimodeGaussianState(S @ self.mean, S @ self.cov @ S.T, modes=self.modes)

    def displace(self, alphas: Union[Sequence[complex], np.ndarray]) -> "MultimodeGaussianState":
        d = np.zeros(2 * self.n_modes)
        for k, a in enumerate(alphas):
            d[2 * k] = np.sqrt(2.0) * np.real(a)
            d[2 * k + 1] = np.sqrt(2.0) * np.imag(a)
        return MultimodeGaussianState(self.mean + d, self.cov.copy(), modes=self.modes)

    def loss(self, etas: Sequence[float]) -> "MultimodeGaussianState":
        """Per-mode transmissivities: σ → GσG + (I−G²)/2, μ → Gμ (the loss channel of the channel algebra)."""
        from ..channels import GaussianChannel
        return cast(MultimodeGaussianState, GaussianChannel.loss(list(etas), modes=self.modes).on(self))

    def reduced(self, modes: Sequence[int]) -> "MultimodeGaussianState":
        idx = np.concatenate([[2 * m, 2 * m + 1] for m in modes]).astype(int)
        spec = None if self.modes is None else tuple(self.modes[m] for m in modes)
        return MultimodeGaussianState(self.mean[idx],
                                      self.cov[np.ix_(idx, idx)], modes=spec)

    def reduced_single(self, mode: int) -> GaussianState:
        """Interop: one mode as the library's single-mode GaussianState."""
        r = self.reduced([mode])
        return GaussianState(mean=r.mean, cov=r.cov)

    def moments(self, order: int = 2) -> Moments:
        """The moment record of all modes: ``<a_i>``, ``<δa_i†δa_j>`` and ``<δa_iδa_j>``, complete at second order (the
        higher cumulants of a Gaussian state vanish)."""
        from .harmonics import _complex_moments
        alpha, normal, pair = _complex_moments(self)
        return Moments(alpha, normal, pair, 2, self.modes)

    # ---- diagnostics -------------------------------------------------------
    def mean_photon_numbers(self) -> np.ndarray:
        out = np.zeros(self.n_modes)
        for k in range(self.n_modes):
            i = 2 * k
            out[k] = 0.5 * (self.cov[i, i] + self.cov[i + 1, i + 1] - 1.0) \
                + 0.5 * (self.mean[i] ** 2 + self.mean[i + 1] ** 2)
        return out

    @property
    def purity(self) -> float:
        return float(1.0 / (2 ** self.n_modes
                            * np.sqrt(np.linalg.det(self.cov))))

    def symplectic_eigenvalues(self) -> np.ndarray:
        return symplectic_eigenvalues(self.cov)

    def is_physical(self, tol: float = 1e-8) -> bool:
        return bool(self.symplectic_eigenvalues().min() >= 0.5 - tol)

    def williamson(self) -> tuple[np.ndarray, np.ndarray]:
        return williamson(self.cov)

    # ---- entanglement ------------------------------------------------------
    def log_negativity(self, partition: Sequence[int], base: float = 2.0) -> float:
        """Logarithmic negativity across (partition | rest), in units of log ``base`` (ebits for base 2, the default;
        nats for base e, the unit of The Walrus and of the two-mode functions in ``channels`` and ``qhhg``).

        Partial transpose flips the p quadratures of the partition; the
        PPT symplectic eigenvalues ν̃ < 1/2 contribute −log₂(2ν̃).
        Anchor: TMSV → E_N = 2r/ln 2 ebits = 2r nats.
        """
        P = np.ones(2 * self.n_modes)
        for m in partition:
            P[2 * m + 1] = -1.0
        cov_pt = np.diag(P) @ self.cov @ np.diag(P)
        nus = symplectic_eigenvalues(cov_pt)
        value = float(np.sum([-np.log2(2 * v) for v in nus if v < 0.5]))
        return float(value) if float(base) == 2.0 else float(value) * np.log(2) / np.log(float(base))

    def entanglement_entropy(self, modes: Sequence[int]) -> float:
        """Von Neumann entropy (bits) of the reduced state of ``modes``.

        S = Σ [(ν+½)log₂(ν+½) − (ν−½)log₂(ν−½)]; 0 for pure reductions.
        """
        nus = self.reduced(modes).symplectic_eigenvalues()

        def g(v: float) -> float:
            if v <= 0.5 + 1e-12:
                return 0.0
            return cast(float, (v + 0.5) * np.log2(v + 0.5)
                        - (v - 0.5) * np.log2(v - 0.5))

        return float(sum(g(v) for v in nus))

    # ---- multimode squeezing spectrum ---------------------------------------
    def squeezing_spectrum(self) -> dict[str, Any]:
        """Local and joint (supermode) squeezing diagnostics.

        Returns per-mode minimum variances, the JOINT minimum variance
        (smallest eigenvalue of σ — the optimally mode-matched LO), the
        corresponding supermode vector, and everything in dB.
        """
        local = np.array([np.linalg.eigvalsh(
            self.cov[2 * k:2 * k + 2, 2 * k:2 * k + 2])[0]
            for k in range(self.n_modes)])
        ev, vec = np.linalg.eigh(self.cov)
        return {
            "local_min_variance": local,
            "local_squeezing_db": -10 * np.log10(2 * local),
            "joint_min_variance": float(ev[0]),
            "joint_squeezing_db": float(-10 * np.log10(2 * ev[0])),
            "joint_supermode": vec[:, 0],
        }


def bloch_messiah_degeneracy(S: np.ndarray, tol: float = 1e-6) -> dict[str, Any]:
    """Multiplicity structure of the Bloch–Messiah squeezing spectrum.

    For a non-degenerate (two-arm) parametric process every squeezing
    eigenvalue comes with multiplicity at least two, so the supermodes
    inside each degenerate subspace are fixed only up to an arbitrary
    rotation and any per-mode quantity read off a bare decomposition is
    basis dependent (Horoshko, La Volpe, Arzani, Treps, Fabre, Kolobov,
    Phys. Rev. A 100, 013837 (2019)).

    Returns the squeezing parameters, the multiplicity pattern of their
    magnitudes, ``basis_unique`` (all multiplicities one) and
    ``pairwise_degenerate`` (every magnitude appears an even number of
    times, the twin-beam signature)."""
    W, D, V = bloch_messiah(np.asarray(S, float))
    D = np.asarray(D, float)
    n = D.shape[0] // 2
    r = np.array([np.log(D[2 * j, 2 * j]) for j in range(n)])      # D = diag(e^{r}, e^{-r}, ...)
    mags = np.sort(np.abs(r))[::-1]
    groups, cur = [], [mags[0]]
    for x in mags[1:]:
        if abs(x - cur[-1]) <= tol * max(1.0, abs(cur[-1])):
            cur.append(x)
        else:
            groups.append(cur)
            cur = [x]
    groups.append(cur)
    mult = [len(g) for g in groups]
    return {"r": np.asarray(r, float), "magnitudes": mags, "groups": [float(np.mean(g)) for g in groups],
            "multiplicities": mult, "max_multiplicity": int(max(mult)), "n_degenerate_groups": int(sum(m > 1 for m in mult)),
            "basis_unique": bool(max(mult) == 1), "pairwise_degenerate": bool(all(m % 2 == 0 for m in mult)),
            "tol": float(tol),
            "scope": "multiplicity of the Bloch-Messiah squeezing spectrum; a multiplicity above one means the supermodes in that subspace are not determined by the decomposition alone"}


def resolve_twin_beam_basis(S: np.ndarray, n_signal: int, tol: float = 1e-6) -> dict[str, Any]:
    """Resolve the degenerate supermodes of a two-arm Gaussian unitary
    into its Schmidt (arm) modes.

    Inside each group of supermodes of equal squeezing magnitude the
    projector onto the signal arm is diagonalized on the span of the
    group's quadrature planes, which returns arm-localized vectors: the
    quadrature planes of the signal and of the idler Schmidt modes of the
    twin beam. Each plane is fixed; the two vectors that span it are
    fixed only up to a rotation or reflection of the plane, that is up to
    the phase of the mode. The vectors mix the squeezed and anti-squeezed
    quadratures of the group, so ``supermodes`` is an orthogonal basis of
    arm modes, not a Bloch–Messiah factor: it is not symplectic in
    general and does not reproduce the squeezing (``r`` repeats the
    parameters of :func:`bloch_messiah`). ``arm_weights`` is the
    signal-arm weight of each resolved mode (near one for signal modes,
    near zero for idler modes), ``arm_localized`` says that every weight
    is, and ``orthogonality_error`` is the residual of the basis."""
    S = np.asarray(S, float)
    n = S.shape[0] // 2
    W, D, V = bloch_messiah(S)
    D = np.asarray(D, float)
    r = np.array([np.log(D[2 * j, 2 * j]) for j in range(n)])
    proj = np.zeros(2 * n)
    proj[: 2 * n_signal] = 1.0                       # quadratures of the signal arm
    mags = np.abs(r)
    order = np.argsort(mags)[::-1]
    W_new = W.copy()
    r_new = r.copy()
    weights = np.zeros(n)
    used = np.zeros(n, bool)
    for i in order:
        if used[i]:
            continue
        grp = [j for j in range(n) if not used[j] and abs(mags[j] - mags[i]) <= tol * max(1.0, mags[i])]
        cols = np.concatenate([[2 * j, 2 * j + 1] for j in grp])
        B = W[:, cols]                                # basis of the degenerate subspace
        M = B.T @ (proj[:, None] * B)                 # signal-arm projector restricted to it
        ev, ovec = np.linalg.eigh(M)
        idx = np.argsort(ev)[::-1]
        B_new = B @ ovec[:, idx]
        W_new[:, cols] = B_new
        for k, j in enumerate(grp):
            w = float(np.mean(ev[idx][2 * k: 2 * k + 2]))
            weights[j] = w
            used[j] = True
    err = float(np.max(np.abs(W_new @ W_new.T - np.eye(2 * n))))
    return {"supermodes": W_new, "r": r_new, "arm_weights": weights, "n_signal": int(n_signal),
            "arm_localized": bool(np.all((weights > 0.9) | (weights < 0.1))),
            "orthogonality_error": err,
            "scope": ("arm (Schmidt) modes from the signal-arm projector inside each degenerate subspace; each mode's "
                      "quadrature plane is fixed, its basis up to the phase of the mode")}
