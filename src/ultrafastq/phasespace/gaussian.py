# SPDX-License-Identifier: MIT
"""Multimode Gaussian states over complex mode amplitudes, with their P, Wigner, Husimi and canonical positive-P
representations.

A Gaussian state of M modes is fixed by the mean mu_k = <a_k> and the normally ordered second moments
N_kl = <a_k^dag a_l> - mu_k^* mu_l (Hermitian) and Mm_kl = <a_k a_l> - mu_k mu_l (symmetric).  With alpha_k = x_k + i y_k
(photon units: the normally ordered <|alpha|^2> counts photons), the P-representation, when it exists as a function,
is the Gaussian with real covariance (blocks over x and y)

    <x x^T>_P = 1/2 Re(N + Mm),   <y y^T>_P = 1/2 Re(N - Mm),   <x y^T>_P = 1/2 Im(N + Mm),

and W = P * G_{1/2}, Q = P * G_1 add 1/4 and 1/2 to every real variance (vacuum: W variance 1/4 per real component,
i.e. 1/2 for x = sqrt(2) Re alpha in the library's quadrature convention).  So int P f = <:f:>, int W f = <f>_sym and
int Q f = <f>_anti.  The P function is a positive Gaussian only when its covariance is positive semidefinite
(coherent and thermal states); squeezed states have none.

The canonical positive-P (Drummond and Gardiner 1980), P+(alpha, beta) = (4 pi^2)^{-1} exp(-|alpha - beta^*|^2/4)
Q((alpha + beta^*)/2), exists for every state; it is sampled as gamma ~ Q, delta ~ CN(0, 1) (real variance 1/2 each),
alpha = gamma + delta, beta = (gamma - delta)^*, and <a^dag^m a^n> = E[beta^m alpha^n] exactly.

The positive-P is not unique: any Gaussian pair Z = (alpha - mu, beta - mu^*) = L xi, xi real standard normal, with L
L^T = C = [[Mm, N^T], [N, Mm^*]] reproduces every normally ordered moment (Isserlis), and L -> L O for any complex
orthogonal O (O O^T = 1) keeps L L^T: the diffusion gauge of Deuar and Drummond (2002) for a static state. The gauge
sets the spread of the samples, Tr(L L^dag) = E|Z|^2, and so how far the continued fields leave the real section. Since
||C||_* = ||L L^T||_* <= ||L||_F ||L^T||_F = Tr(L L^dag), the Takagi factorization C = W diag(s) W^T, L = W s^{1/2},
attains the minimum Tr(L L^dag) = sum of the singular values of C (:meth:`GaussianState.positive_p_factor`, gauge
"minimal"). For single-mode squeezed vacuum (theta = pi) it is real: alpha = a xi_1 + b xi_2, beta = a xi_1 - b xi_2
with a^2 = (|Mm| + N)/2, b^2 = (|Mm| - N)/2. The field's quadratures are then x = (alpha + beta)/2 = a xi_1, real with
exactly the normally ordered variance of the anti-squeezed quadrature, and y = (alpha - beta)/(2i) = -i b xi_2,
imaginary with variance b^2 <= 1/4 (the squeezed quadrature's normally ordered variance is negative); the canonical
gauge gives both quadratures an imaginary part of variance 1/2 and the real parts the Husimi variance.

Squeezed vacuum S(xi)|0>, xi = r e^{i theta}: N = sinh^2 r, Mm = -e^{i theta} sinh r cosh r.  With theta = pi the
anti-squeezed quadrature is x (the cosine carrier of ``qo_core.FieldMap`` at CEP 0), as in the library's intensity
level for bright squeezed vacuum.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = ["GaussianState", "coherent", "squeezed_vacuum", "displaced_squeezed", "thermal", "product",
           "squeezing_for_nbar", "from_quadratures", "REPRESENTATIONS", "POSITIVE_P_GAUGES", "QUADRATURE_RULES", "takagi",
           "rule_nodes"]

REPRESENTATIONS = ("P", "W", "Q", "P+")
POSITIVE_P_GAUGES = ("canonical", "minimal")
QUADRATURE_RULES = ("gauss-hermite", "trapezoid")
_ADD = {"P": 0.0, "W": 0.25, "Q": 0.5}


def rule_nodes(count: int, rule: str = "gauss-hermite", span: float = 8.0) -> tuple:
    """Nodes and weights (summing to one) of a standard normal variable in one dimension.

    "gauss-hermite": exact for polynomials of degree < 2 ``count``; its nodes spread to about +-sqrt(4 count), with a
    spacing near the centre of about pi / sqrt(count), so a response that oscillates on a finer scale of the noise (the
    harmonic intensity of a long pulse against its peak field: the phase U_p tau grows as the square of the field) needs
    far more nodes than its width suggests.  "trapezoid": ``count`` equally spaced nodes on [-span, span] with the
    weights h phi(x); for an analytic integrand the error falls exponentially once the spacing resolves its
    oscillation, the truncation at +-span costs about the normal tail beyond it (6e-16 at 8), and every other node of an
    odd ``count`` is the rule of (count + 1) / 2 nodes (nested refinement)."""
    count = int(count)
    if rule == "gauss-hermite":
        x, w = np.polynomial.hermite_e.hermegauss(count)
        return x, w / w.sum()
    if rule == "trapezoid":
        if count < 2:
            return np.zeros(1), np.ones(1)
        x = np.linspace(-float(span), float(span), count)
        w = np.exp(-0.5 * x * x)
        return x, w / w.sum()
    raise ValueError(f"rule must be one of {QUADRATURE_RULES}")


def _per_direction(value, k: int, name: str) -> list:
    """One entry of ``value`` per direction: a scalar (or a string) repeated, or a sequence of k entries."""
    if isinstance(value, str) or np.ndim(value) == 0:
        return [value] * k
    vals = list(value)
    if len(vals) != k:
        raise ValueError(f"{name} has {len(vals)} entries for {k} directions")
    return vals


def takagi(C, rtol: float = 1e-12) -> tuple:
    """Takagi factorization of a complex symmetric matrix: C = W diag(s) W^T with orthonormal columns W and s > 0
    (descending); singular values below ``rtol`` times the largest are dropped (they contribute nothing to C).

    For w = x + i y the condition C w^* = s w reads Re C x + Im C y = s x and Im C x - Re C y = s y, an eigenproblem of
    the real symmetric matrix R = [[Re C, Im C], [Im C, -Re C]] whose eigenvalues come in pairs +-s; the eigenvectors of
    the positive ones give W (any orthonormal basis of a degenerate eigenspace does: its image under
    (x, y) -> (-y, x) lies in the eigenspace of -s, so the complex inner products have no imaginary part)."""
    C = np.asarray(C, complex)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("C must be square")
    if not np.allclose(C, C.T, atol=1e-12 * max(1.0, float(np.abs(C).max()))):
        raise ValueError("C must be symmetric (C = C^T)")
    n = C.shape[0]
    R = np.block([[C.real, C.imag], [C.imag, -C.real]])
    lam, V = np.linalg.eigh(0.5 * (R + R.T))
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    smax = float(lam[0]) if lam.size else 0.0
    keep = lam > rtol * max(smax, 1e-300)
    keep[n:] = False                                       # at most n positive eigenvalues (the +-s pairs)
    W = V[:n, keep] + 1j * V[n:, keep]
    return W, lam[keep]


def squeezing_for_nbar(nbar: float) -> float:
    """r with sinh^2 r = nbar."""
    return float(np.arcsinh(np.sqrt(max(float(nbar), 0.0))))


@dataclass(frozen=True)
class GaussianState:
    mu: np.ndarray
    N: np.ndarray
    Mm: np.ndarray
    field_map: object = None
    label: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "mu", np.atleast_1d(np.asarray(self.mu, complex)))
        M = self.mu.size
        object.__setattr__(self, "N", np.asarray(self.N, complex).reshape(M, M))
        object.__setattr__(self, "Mm", np.asarray(self.Mm, complex).reshape(M, M))
        if not np.allclose(self.N, self.N.conj().T, atol=1e-12):
            raise ValueError("N must be Hermitian")
        if not np.allclose(self.Mm, self.Mm.T, atol=1e-12):
            raise ValueError("Mm must be symmetric")
        lam = np.linalg.eigvalsh(self.cov_real("Q"))
        if lam.min() < -1e-9 * max(1.0, lam.max()):
            raise ValueError("not a physical Gaussian state (the Husimi covariance is not positive)")

    # ------------------------------------------------------------------ moments and covariances
    @property
    def n_modes(self) -> int:
        return self.mu.size

    @property
    def nbar(self) -> np.ndarray:
        """Mean photon number per mode, <a_k^dag a_k>."""
        return np.real(np.diag(self.N)) + np.abs(self.mu) ** 2

    def mean_real(self) -> np.ndarray:
        return np.concatenate([self.mu.real, self.mu.imag])

    def cov_real(self, representation: str = "W") -> np.ndarray:
        """2M x 2M covariance of (x_1..x_M, y_1..y_M) in representation P, W or Q."""
        if representation not in _ADD:
            raise ValueError(f"representation must be one of {tuple(_ADD)}")
        N, Mm = self.N, self.Mm
        xx = 0.5 * np.real(N + Mm)
        yy = 0.5 * np.real(N - Mm)
        xy = 0.5 * np.imag(N + Mm)
        C = np.block([[xx, xy], [xy.T, yy]])
        C = 0.5 * (C + C.T)
        return C + _ADD[representation] * np.eye(2 * self.n_modes)

    def is_positive(self, representation: str) -> bool:
        """Whether the representation is a positive (sampleable) density: W, Q and P+ always for Gaussian states; P when
        its covariance is positive semidefinite."""
        if representation in ("W", "Q", "P+"):
            return True
        if representation == "P":
            lam = np.linalg.eigvalsh(self.cov_real("P"))
            return bool(lam.min() >= -1e-12 * max(1.0, abs(lam).max()))
        raise ValueError(f"representation must be one of {REPRESENTATIONS}")

    def gaussian(self) -> dict:
        return {"mu": self.mu, "N": self.N, "Mm": self.Mm, "cov_P": self.cov_real("P"), "cov_W": self.cov_real("W"),
                "cov_Q": self.cov_real("Q")}

    # ------------------------------------------------------------------ sampling and quadrature
    def _factor(self, representation: str) -> np.ndarray:
        C = self.cov_real(representation)
        lam, V = np.linalg.eigh(C)
        if lam.min() < -1e-12 * max(1.0, abs(lam).max()):
            raise ValueError(f"the {representation} representation of {self.label or 'this state'} is not a positive density")
        return V * np.sqrt(np.clip(lam, 0.0, None))

    def _to_complex(self, xy: np.ndarray) -> np.ndarray:
        M = self.n_modes
        return xy[..., :M] + 1j * xy[..., M:]

    def normal_pair_covariance(self) -> np.ndarray:
        """C = E[Z Z^T] for Z = (alpha - mu, beta - mu^*) of any positive-P of the state: [[Mm, N^T], [N, Mm^*]]
        (E[alpha_k alpha_l] = Mm_kl, E[beta_k alpha_l] = <a_k^dag a_l> - mu_k^* mu_l = N_kl); complex symmetric."""
        return np.block([[self.Mm, self.N.T], [self.N, np.conj(self.Mm)]])

    def positive_p_factor(self, gauge: str = "minimal") -> tuple:
        """(mean, L): positive-P pairs Z = (alpha, beta) = mean + L xi for real standard normal xi, with
        L L^T = :meth:`normal_pair_covariance`.  ``gauge`` "minimal" is the Takagi factor (the least spread
        Tr(L L^dag), the nuclear norm of C; at most 2M noise dimensions); "canonical" is the Drummond-Gardiner form
        (gamma from the Husimi function, delta ~ CN(0, 1); 4M dimensions, ordered as the draws of :meth:`sample`)."""
        M = self.n_modes
        mean = np.concatenate([self.mu, np.conj(self.mu)])
        if gauge == "minimal":
            W, s = takagi(self.normal_pair_covariance())
            return mean, W * np.sqrt(s)
        if gauge == "canonical":
            Lq = self._factor("Q")
            Lc = Lq[:M] + 1j * Lq[M:]                      # gamma - mu = Lc z
            h = np.sqrt(0.5) * np.eye(M)
            L = np.block([[Lc, h, 1j * h], [np.conj(Lc), -h, 1j * h]])
            return mean, L
        raise ValueError(f"gauge must be one of {POSITIVE_P_GAUGES}")

    def sample_positive_p(self, n: int, rng=None, gauge: str = "minimal") -> tuple:
        """``n`` positive-P pairs in ``gauge`` with their real noise: (alpha (n, M), beta (n, M), xi (n, K)).  The
        canonical gauge draws exactly as ``sample("P+")`` (the Husimi noise, then the real and imaginary parts of
        delta), so its pairs are those of the same generator state."""
        rng = np.random.default_rng() if rng is None else rng
        mean, L = self.positive_p_factor(gauge)
        M = self.n_modes
        n = int(n)
        if gauge == "canonical":
            z = rng.normal(size=(n, 2 * M))
            u = rng.normal(size=(n, M))
            v = rng.normal(size=(n, M))
            xi = np.concatenate([z, u, v], axis=1)
        else:
            xi = rng.normal(size=(n, L.shape[1]))
        Z = mean + xi @ L.T
        return Z[:, :M], Z[:, M:], xi

    def positive_p_quadrature(self, n_per_dim=16, gauge: str = "minimal", rule="gauss-hermite", span: float = 8.0) -> tuple:
        """Tensor-product nodes of the positive-P Gaussian in ``gauge``: (alpha, beta, weights, xi), the weights summing
        to one. ``n_per_dim`` is one count or one per noise dimension (the columns of the factor, largest singular value
        first for the minimal gauge); ``rule`` one of :data:`QUADRATURE_RULES` or one per dimension
        (:func:`rule_nodes`). Gauss-Hermite is exact for every polynomial of degree < 2 n in each noise dimension, so
        for every normally ordered moment of total order < 2 n. A factor without columns (a coherent state in the
        minimal gauge: no noise) gives the one node (mu, mu^*) with weight one."""
        mean, L = self.positive_p_factor(gauge)
        K = L.shape[1]
        if K == 0:
            M = self.n_modes
            return mean[None, :M], mean[None, M:], np.ones(1), np.zeros((1, 0))
        counts = [int(c) for c in _per_direction(n_per_dim, K, "n_per_dim")]
        rules = _per_direction(rule, K, "rule")
        axes, wts = [], []
        for c, r in zip(counts, rules):
            x, w = rule_nodes(c, r, span)
            axes.append(x)
            wts.append(w)
        grids = np.meshgrid(*axes, indexing="ij")
        xi = np.stack([g.reshape(-1) for g in grids], axis=1)
        weights = np.ones(xi.shape[0])
        for wd in np.meshgrid(*wts, indexing="ij"):
            weights = weights * wd.reshape(-1)
        Z = mean + xi @ L.T
        M = self.n_modes
        return Z[:, :M], Z[:, M:], weights, xi

    def sample(self, representation: str, n: int, rng=None, gauge: str = "canonical"):
        """``n`` samples: complex array (n, M) for P, W, Q; a pair (alpha, beta) of such arrays for P+ (in ``gauge``:
        "canonical", the default, or "minimal")."""
        rng = np.random.default_rng() if rng is None else rng
        if representation == "P+":
            if gauge != "canonical":
                a, b, _ = self.sample_positive_p(n, rng, gauge)
                return a, b
            g = self.sample("Q", n, rng)
            d = (rng.normal(size=g.shape) + 1j * rng.normal(size=g.shape)) * np.sqrt(0.5)
            return g + d, np.conj(g - d)
        L = self._factor(representation)
        z = rng.normal(size=(int(n), 2 * self.n_modes))
        return self._to_complex(self.mean_real() + z @ L.T)

    def stratified_sample(self, representation: str, n: int, rng=None) -> np.ndarray:
        """``n`` Latin-hypercube samples in whitened coordinates: every real dimension of the representation's Gaussian
        is stratified into n equal-probability strata (one point each, uniformly inside the stratum, strata randomly
        paired across dimensions).  Unbiased; the variance never exceeds that of plain Monte Carlo by more than
        n/(n-1) (Owen 1997) and falls by orders of magnitude for observables dominated by one quadrature (the intensity
        of single-mode BSV), so the plain-Monte-Carlo error formula is a conservative estimate."""
        from scipy.special import ndtri
        rng = np.random.default_rng() if rng is None else rng
        n = int(n)
        d = 2 * self.n_modes
        u = np.empty((n, d))
        for k in range(d):
            u[:, k] = (rng.permutation(n) + rng.uniform(size=n)) / n
        z = ndtri(u)
        L = self._factor(representation)
        return self._to_complex(self.mean_real() + z @ L.T)

    def importance_sample(self, representation: str, n: int, scale: float = 1.5, rng=None) -> tuple:
        """``n`` samples from the same Gaussian widened by ``scale`` (heavier tails), with self-normalized importance
        weights p/q and the effective sample size: (samples, weights, n_eff).  For tail-dominated observables such as
        the -25 dB end of a BSV ensemble."""
        rng = np.random.default_rng() if rng is None else rng
        L = self._factor(representation)
        d = 2 * self.n_modes
        z = rng.normal(size=(int(n), d)) * float(scale)
        logw = -0.5 * np.sum(z**2, axis=1) * (1.0 - 1.0 / float(scale) ** 2) + d * np.log(float(scale))
        w = np.exp(logw - logw.max())
        w /= w.sum()
        return self._to_complex(self.mean_real() + z @ L.T), w, float(1.0 / np.sum(w**2))

    def quadrature(self, representation: str, n_per_dim=24, rule="gauss-hermite", span: float = 8.0) -> tuple:
        """Tensor-product nodes and weights (summing to one) for the Gaussian density of ``representation`` (P only when
        positive). Gauss-Hermite is exact for polynomials of degree < 2 n_per_dim in each eigen-direction; directions of
        zero variance (for example a coherent state's P) collapse to one node. ``n_per_dim`` is one count, or one per
        eigen-direction in order of decreasing variance; ``rule`` likewise (:func:`rule_nodes`)."""
        if representation not in _ADD:
            raise ValueError("quadrature is defined for P, W and Q")
        C = self.cov_real(representation)
        lam, V = np.linalg.eigh(C)
        if lam.min() < -1e-12 * max(1.0, abs(lam).max()):
            raise ValueError(f"the {representation} representation is not a positive density")
        order = np.argsort(lam)[::-1]                             # eigh orders ascending; the counts are by descending variance
        counts = np.empty(lam.size, int)
        counts[order] = [int(c) for c in _per_direction(n_per_dim, lam.size, "n_per_dim")]
        rules = np.empty(lam.size, object)
        rules[order] = _per_direction(rule, lam.size, "rule")
        axes, wts = [], []
        for lk, cnt, rl in zip(lam, counts, rules):
            if lk <= 1e-14 * max(1.0, abs(lam).max()):
                axes.append(np.array([0.0]))
                wts.append(np.array([1.0]))
            else:
                x, w = rule_nodes(int(cnt), rl, span)
                axes.append(np.sqrt(lk) * x)
                wts.append(w)
        grids = np.meshgrid(*axes, indexing="ij")
        pts = np.stack([g.reshape(-1) for g in grids], axis=1)                 # coordinates in the eigenbasis
        W = np.ones(pts.shape[0])
        for d, wd in enumerate(np.meshgrid(*wts, indexing="ij")):
            W = W * wd.reshape(-1)
        xy = self.mean_real() + pts @ V.T
        return self._to_complex(xy), W

    # ------------------------------------------------------------------ exact moments (single mode)
    def normal_moment(self, m: int, n: int, mode: int = 0) -> complex:
        """<a^dag^m a^n> of one mode, exactly, by the Gaussian (Isserlis-Wick) expansion of the displaced moments:
        a = mu + b with <b^dag b> = N, <b b> = Mm, and normally ordered products of b factorize into pairings."""
        from math import comb
        mu = self.mu[mode]
        Nkk, Mkk = self.N[mode, mode], self.Mm[mode, mode]

        def central(p, q):          # <b^dag^p b^q>, normally ordered, zero-mean Gaussian
            if (p + q) % 2:
                return 0.0
            total = 0.0
            # choose k pairs (b^dag, b) contracted with N; the remaining b^dag pair among themselves (conj Mm),
            # the remaining b pair among themselves (Mm)
            for k in range(min(p, q) + 1):
                pp, qq = p - k, q - k
                if pp % 2 or qq % 2:
                    continue
                ways = comb(p, k) * comb(q, k) * _factorial(k) * _double_fact(pp - 1) * _double_fact(qq - 1)
                total += ways * Nkk**k * np.conj(Mkk) ** (pp // 2) * Mkk ** (qq // 2)
            return total
        out = 0.0
        for i in range(m + 1):
            for j in range(n + 1):
                out += comb(m, i) * comb(n, j) * np.conj(mu) ** (m - i) * mu ** (n - j) * central(i, j)
        return complex(out)


def _factorial(k):
    from math import factorial
    return factorial(k)


def _double_fact(k):
    if k <= 0:
        return 1
    out = 1
    while k > 1:
        out *= k
        k -= 2
    return out


# ---------------------------------------------------------------------- constructors
def coherent(alpha0, field_map=None, label: str = "coherent") -> GaussianState:
    a = np.atleast_1d(np.asarray(alpha0, complex))
    z = np.zeros((a.size, a.size), complex)
    return GaussianState(a, z, z, field_map, label)


def displaced_squeezed(alpha0, r: float, theta: float = np.pi, field_map=None, label: str = "displaced squeezed") -> GaussianState:
    s, c = np.sinh(r), np.cosh(r)
    return GaussianState([alpha0], [[s * s]], [[-np.exp(1j * theta) * s * c]], field_map, label, {"r": r, "theta": theta})


def squeezed_vacuum(r: float, theta: float = np.pi, field_map=None, label: str = "squeezed vacuum") -> GaussianState:
    """Squeezed vacuum with ``N = sinh² r`` and ``M = −e^{iθ} sinh r cosh r``: with the default ``θ = π`` (the
    convention of the drivers) the real quadrature is anti-squeezed and the imaginary one squeezed, whereas
    ``states.GaussianState.squeezed_vacuum(r)`` squeezes x, the real quadrature (``θ = 0`` here gives that state)."""
    return displaced_squeezed(0.0, r, theta, field_map, label)


def thermal(nbar, field_map=None, label: str = "thermal") -> GaussianState:
    nb = np.atleast_1d(np.asarray(nbar, float))
    return GaussianState(np.zeros(nb.size), np.diag(nb).astype(complex), np.zeros((nb.size, nb.size)), field_map, label)


def product(states: Sequence[GaussianState], field_map=None, label: str = "product") -> GaussianState:
    """Block-diagonal product of independent Gaussian states (modes concatenated in order)."""
    mus = np.concatenate([s.mu for s in states])
    M = mus.size
    N = np.zeros((M, M), complex)
    Mm = np.zeros((M, M), complex)
    i = 0
    for s in states:
        k = s.n_modes
        N[i:i + k, i:i + k] = s.N
        Mm[i:i + k, i:i + k] = s.Mm
        i += k
    return GaussianState(mus, N, Mm, field_map, label)


def from_quadratures(mean, cov, field_map=None, label: str = "from quadratures") -> GaussianState:
    """The Gaussian state of the library's quadrature convention (``gaussian_multimode.MultimodeGaussianState``:
    interleaved (x_1, p_1, x_2, p_2, ...), a = (x + i p)/sqrt2, symmetrized covariance with vacuum 1/2) over complex
    amplitudes: mu = (x + i p)/sqrt2 and the normally ordered moments

        N_kl = (V_xx + V_pp + i (V_xp - V_px))_kl / 2 - delta_kl / 2,     Mm_kl = (V_xx - V_pp + i (V_xp + V_px))_kl / 2,

    with V_xp(k, l) = V[2k, 2l+1]."""
    m = np.asarray(mean, float).reshape(-1)
    V = np.asarray(cov, float)
    if m.size % 2 or V.shape != (m.size, m.size):
        raise ValueError("mean has 2M entries and cov is 2M x 2M (interleaved x, p)")
    xx, pp = V[0::2, 0::2], V[1::2, 1::2]
    xp, px = V[0::2, 1::2], V[1::2, 0::2]
    M = m.size // 2
    N = 0.5 * (xx + pp + 1j * (xp - px)) - 0.5 * np.eye(M)
    Mm = 0.5 * (xx - pp + 1j * (xp + px))
    mu = (m[0::2] + 1j * m[1::2]) / np.sqrt(2.0)
    return GaussianState(mu, 0.5 * (N + N.conj().T), 0.5 * (Mm + Mm.T), field_map, label)
