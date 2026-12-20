# SPDX-License-Identifier: MIT
"""Phase-space (Moyal) expansion engine.

Let F(alpha) be a classical functional of the driver's mode amplitudes alpha = (alpha_1 .. alpha_M) (photon units), for
example the harmonic intensity of an electron model driven by the field ``FieldMap.field_fn(alpha)``.  For a driver
state with P, Wigner and Husimi functions, int P F = <:F:> (normal order: photon and electron counting), int W F =
<F>_sym and int Q F = <F>_anti.  Since W = P * G_{1/2} and Q = P * G_1 (Gaussian convolutions of variance 1/2 and 1 per
mode in |alpha|^2), the exact conversion to normal order is

    <:F:> = int W exp(-Delta/2) F = int Q exp(-Delta) F,      Delta = sum_k d^2/(d alpha_k d alpha_k^*)
                                                                 = 1/4 sum_k (d^2/dx_k^2 + d^2/dy_k^2),

so <:F:> = sum_m (c^m/m!) <Delta^m F>_rep with c = -1/2 (W) or -1 (Q).  The series terminates for polynomials (for
|alpha|^{2k}, Delta^m |alpha|^{2k} = (k!/(k-m)!)^2 |alpha|^{2(k-m)}), which reproduces the ordering-error formula of
``ensembles.ordering`` exactly; for other functionals the first omitted term is the truncation estimate.

Derivatives are central differences in the real coordinates (x_k, y_k) with Richardson extrapolation over the steps
h, h/2, h/4 (``levels``); every derivative comes with an error estimate (the change between the last two extrapolation
levels).  Evaluations are batched: F receives all stencil points of all samples in one call.

With many modes the full stencil costs 4 M ``levels`` evaluations of F per sample;
``DerivativeSpec(hutchinson_probes=K)`` replaces the first Laplacian by Hutchinson's trace estimator: K random
Rademacher directions z, each a second directional derivative, E[z^T H z] = tr H, at 2 K ``levels`` evaluations, with
the spread over the probes added to the derivative error.

The cost of the first correction: the stencils reuse the classical average's values at the samples (``f0``), so the
first Laplacian costs 4 M ``levels`` evaluations of F per sample beyond the classical average, which costs one.
``DerivativeSpec(richardson_fraction=f)`` takes the first level at every sample and the finer levels on a fraction f of
the samples only, where they measure the error of the first level: 4 M (1 + f (levels - 1)) evaluations, 4.5 for one
mode at f = 1/8 against 8 at the default two levels. The values are then the first level's (error O(h^2), at the default
relative step 10^-2 far below the sampling error of a Monte Carlo average) and the finite-difference error is the
subset's.

The module also provides ``central_2d``, the fixed two-variable stencil of ``qhhg.fluctuation_operator``, to which
``response_derivatives`` delegates with bit-identical results, and ``local_jacobians`` for the local linearization of
complex harmonic amplitudes around each sample.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import factorial
from typing import Callable, Optional

import numpy as np

from ..uq import Budget, Contribution, UncertainValue

__all__ = ["DerivativeSpec", "MOYAL_COEFF", "second_derivatives", "mode_laplacian", "hutchinson_laplacian", "laplacian_power",
           "OrderedAverage", "normal_order_average", "local_jacobians", "central_2d", "noise_level", "balanced_step"]

#: Moyal coefficient c of <:F:> = sum_m c^m/m! <Delta^m F>_rep
MOYAL_COEFF = {"W": -0.5, "Q": -1.0, "P": 0.0}


@dataclass(frozen=True)
class DerivativeSpec:
    """Steps and extrapolation for the finite differences. The step for a sample alpha is ``h = abs_step`` if given,
    else ``rel_step * max(|alpha|, scale)`` (``scale`` defaults to sqrt(nbar + 1/2) of the state), so that the relative
    change of a bright field is ``rel_step``. ``levels`` = 1 (h), 2 (h, h/2) or 3 (h, h/2, h/4) Richardson levels for
    the second derivative (errors O(h^2), O(h^4), O(h^6)). ``hutchinson_probes`` : the first Laplacian of the Moyal
    series by Hutchinson's estimator with that many probes per sample instead of the full stencil; ``hutchinson_seed``
    fixes the probes. ``richardson_fraction``: the first Laplacian at one level on every sample and at all ``levels`` on
    this fraction of the samples (at least 8), which give the error of the first level (see :func:`second_derivatives`).
    ``autodiff``: exact derivatives by JAX for a functional that carries ``jax_fn`` (``theory.autodiff.JaxFunctional``);
    the derivative error is then zero."""
    rel_step: float = 1e-2
    abs_step: Optional[float] = None
    levels: int = 2
    scale: Optional[float] = None
    hutchinson_probes: Optional[int] = None
    hutchinson_seed: int = 0
    richardson_fraction: Optional[float] = None
    autodiff: bool = False

    def richardson_subset(self, n: int) -> Optional[np.ndarray]:
        """The samples that take every Richardson level when ``richardson_fraction`` is set (None: all of them)."""
        f = self.richardson_fraction
        if f is None or self.levels < 2 or not (0.0 < float(f) < 1.0):
            return None
        k = min(n, max(8, int(np.ceil(float(f) * n))))
        return None if k >= n else np.sort(np.random.default_rng(2).choice(n, size=k, replace=False))

    def steps(self, alpha: np.ndarray, default_scale: float) -> np.ndarray:
        if self.abs_step is not None:
            return np.full(alpha.shape[0], float(self.abs_step))
        sc = float(self.scale if self.scale is not None else default_scale)
        mag = np.sqrt(np.sum(np.abs(alpha) ** 2, axis=1))
        return float(self.rel_step) * np.maximum(mag, sc)


def _as2d(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y)
    return y.reshape(n, -1)


def _stencil(alpha: np.ndarray, hl: np.ndarray) -> list:
    """The 4 M points alpha +- hl e_d of the central differences, e_d = 1 on x_k and i on y_k (d = 0 .. 2M - 1)."""
    M = alpha.shape[1]
    pts = []
    for d in range(2 * M):
        e = np.zeros(M, complex)
        e[d % M] = 1.0 if d < M else 1j
        pts.append(alpha + hl[:, None] * e)
        pts.append(alpha - hl[:, None] * e)
    return pts


def _richardson(D: list) -> tuple:
    """Richardson extrapolation of second differences at h, h/2, h/4: (value, |value - last level|)."""
    if len(D) == 1:
        return D[0], None
    R1 = (4 * D[1] - D[0]) / 3.0
    if len(D) == 2:
        return R1, np.abs(R1 - D[1])
    R2 = (4 * D[2] - D[1]) / 3.0
    R = (16 * R2 - R1) / 15.0
    return R, np.abs(R - R2)


def second_derivatives(F: Callable, alpha: np.ndarray, h: np.ndarray, levels: int = 2, f0: Optional[np.ndarray] = None,
                       subset: Optional[np.ndarray] = None) -> tuple:
    """d^2F/dx_d^2 for every real coordinate d (x_1..x_M, y_1..y_M) at every sample, by central differences with
    Richardson extrapolation.  ``F`` maps (n, M) complex -> (n,) or (n, n_out) real.  Returns (values, errors, f0) with
    values and errors of shape (n, 2M, n_out) and f0 = F(alpha) of shape (n, n_out).

    ``f0``: F(alpha) when the caller has it, as the classical average does; the centre is then not evaluated again.
    ``subset`` (indices): the finer levels only at these samples. The values are then the first level's at every sample,
    and the errors are |first level - extrapolation| on the subset and the subset's root mean square at the other
    samples. F is called once, with every stencil point of every sample."""
    alpha = np.asarray(alpha, complex)
    n, M = alpha.shape
    if levels not in (1, 2, 3):
        raise ValueError("levels must be 1, 2 or 3")
    h = np.asarray(h, float)
    sub = None if subset is None else np.asarray(subset, int)
    pts = [alpha] if f0 is None else []
    pts += _stencil(alpha, h)
    for lv in range(1, levels):
        pts += _stencil(alpha if sub is None else alpha[sub], (h if sub is None else h[sub]) / (2**lv))
    allpts = np.concatenate(pts, axis=0)
    vals = _as2d(F(allpts), allpts.shape[0])
    n_out = vals.shape[1]
    if f0 is None:
        f0, vals = vals[:n], vals[n:]
    else:
        f0 = _as2d(np.asarray(f0, float), n)

    def second(block, centre, hl):
        r = block.reshape(2 * M, 2, centre.shape[0], n_out)
        return np.transpose((r[:, 0] - 2 * centre[None] + r[:, 1]) / (hl[None, :, None] ** 2), (1, 0, 2))
    D0 = second(vals[:4 * M * n], f0, h)
    off = 4 * M * n
    if sub is None:
        D = [D0]
        for lv in range(1, levels):
            D.append(second(vals[off:off + 4 * M * n], f0, h / (2**lv)))
            off += 4 * M * n
        R, E = _richardson(D)
        return R, (np.full_like(R, np.nan) if E is None else E), f0
    k = sub.size
    D = [D0[sub]]
    for lv in range(1, levels):
        D.append(second(vals[off:off + 4 * M * k], f0[sub], h[sub] / (2**lv)))
        off += 4 * M * k
    R, _ = _richardson(D)
    e_sub = np.abs(D[0] - R)                                           # the error of the first level on the subset
    E = np.broadcast_to(np.sqrt(np.mean(e_sub**2, axis=0)), D0.shape).copy()
    E[sub] = e_sub
    return D0, E, f0


def mode_laplacian(F: Callable, alpha: np.ndarray, h: np.ndarray, levels: int = 2, f0: Optional[np.ndarray] = None,
                   subset: Optional[np.ndarray] = None) -> tuple:
    """Delta F = 1/4 sum_d d^2F/dx_d^2 at every sample; returns (DeltaF, error, f0), each (n, n_out).  ``f0`` and
    ``subset`` as in :func:`second_derivatives`."""
    D, E, f0 = second_derivatives(F, alpha, h, levels, f0=f0, subset=subset)
    err = 0.25 * np.sqrt(np.nansum(E**2, axis=1)) if np.all(np.isfinite(E)) else np.full(f0.shape, np.nan)
    return 0.25 * D.sum(axis=1), err, f0


def hutchinson_laplacian(F: Callable, alpha: np.ndarray, h: np.ndarray, n_probes: int = 8, levels: int = 2, rng=None,
                         f0: Optional[np.ndarray] = None) -> tuple:
    """Delta F = 1/4 tr(Hess F) by Hutchinson's trace estimator: for each sample, ``n_probes`` Rademacher vectors z over
    the 2M real coordinates, the second directional derivative z^T H z along the complex direction sum_d z_d e_d (e_d = 1
    on x_k, i on y_k) by central differences with Richardson extrapolation, averaged over the probes (E[z^T H z] = tr H).
    Returns (DeltaF, error, f0) like :func:`mode_laplacian`; the error combines the standard error over the probes (the
    estimator's variance, 2 sum_{d != d'} H_dd'^2 per probe) with the finite-difference error.  Exact (zero variance) for a
    Hessian that is diagonal in (x, y).  ``f0``: F(alpha) when the caller has it (not evaluated again)."""
    alpha = np.asarray(alpha, complex)
    n, M = alpha.shape
    K = int(n_probes)
    if K < 2:
        raise ValueError("n_probes must be at least 2 (the standard error needs two)")
    if levels not in (1, 2, 3):
        raise ValueError("levels must be 1, 2 or 3")
    rng = np.random.default_rng(0) if rng is None else rng
    z = rng.choice(np.array([-1.0, 1.0]), size=(K, n, 2 * M))
    e = z[..., :M] + 1j * z[..., M:]                                  # (K, n, M) complex directions
    hs = [h / (2**l) for l in range(levels)]
    pts = [alpha] if f0 is None else []
    for hl in hs:
        for k in range(K):
            pts.append(alpha + hl[:, None] * e[k])
            pts.append(alpha - hl[:, None] * e[k])
    allpts = np.concatenate(pts, axis=0)
    vals = _as2d(F(allpts), allpts.shape[0])
    n_out = vals.shape[1]
    if f0 is None:
        f0, vals = vals[:n], vals[n:]
    else:
        f0 = _as2d(np.asarray(f0, float), n)
    rest = vals.reshape(levels, K, 2, n, n_out)
    D = np.empty((levels, K, n, n_out))
    for l, hl in enumerate(hs):
        D[l] = (rest[l, :, 0] - 2 * f0[None] + rest[l, :, 1]) / (hl[None, :, None] ** 2)
    if levels == 1:
        R, fd = D[0], np.zeros_like(D[0])
    elif levels == 2:
        R = (4 * D[1] - D[0]) / 3.0
        fd = np.abs(R - D[1])
    else:
        R1 = (4 * D[1] - D[0]) / 3.0
        R2 = (4 * D[2] - D[1]) / 3.0
        R = (16 * R2 - R1) / 15.0
        fd = np.abs(R - R2)
    est = R.mean(axis=0)                                              # (n, n_out): tr H
    se = R.std(axis=0, ddof=1) / np.sqrt(K)
    fd_err = np.sqrt(np.mean(fd**2, axis=0))
    return 0.25 * est, 0.25 * np.sqrt(se**2 + fd_err**2), f0


def laplacian_power(F: Callable, alpha: np.ndarray, m: int, h: np.ndarray, levels: int = 2) -> np.ndarray:
    """Delta^m F at every sample, by nesting the Laplacian stencil (the inner Laplacians use the same step)."""
    if m == 0:
        alpha = np.asarray(alpha, complex)
        return _as2d(F(alpha), alpha.shape[0])
    if m == 1:
        return mode_laplacian(F, alpha, h, levels)[0]
    # Delta^m F(alpha) = Delta (Delta^{m-1} F)(alpha): the inner function evaluates Delta^{m-1} F at arbitrary points,
    # with the step of the sample each point belongs to
    alpha = np.asarray(alpha, complex)
    n = alpha.shape[0]

    def inner(pts):
        k = pts.shape[0] // n                                          # stencil points per sample
        hh = np.tile(h, k)
        return laplacian_power(F, pts, m - 1, hh, levels)
    return mode_laplacian(inner, alpha, h, levels)[0]


@dataclass
class OrderedAverage:
    """Normally ordered average of F from a Wigner or Husimi average and its Moyal series.

    ``value``: sum of the retained terms (n_out,); ``terms``: [c^m/m! <Delta^m F>] for m = 0..order; ``next_term``: the
    first omitted term (truncation estimate); ``ratio``: |next_term| / |value|; ``stat_error``: Monte Carlo or
    quadrature error of the value; ``deriv_error``: propagated finite-difference error; ``valid``: ratio <= tol."""
    representation: str
    order: int
    value: np.ndarray
    terms: list
    next_term: np.ndarray
    ratio: np.ndarray
    stat_error: np.ndarray
    deriv_error: np.ndarray
    valid: np.ndarray
    method: str
    n_points: int
    meta: dict = field(default_factory=dict)

    def uncertain(self, index: int = 0, label: str = "") -> UncertainValue:
        """The value of output ``index`` with its budget (statistical, finite-difference, truncation)."""
        b = Budget((Contribution.symmetric("sampling" if self.method == "mc" else "quadrature", "statistical" if self.method == "mc" else "numerical",
                                           float(self.stat_error[index])),
                    Contribution.symmetric("finite differences", "numerical", float(np.nan_to_num(self.deriv_error[index]))),
                    Contribution.symmetric(f"Moyal truncation (order {self.order})", "numerical", float(abs(self.next_term[index])))))
        return UncertainValue(float(self.value[index]), b, (), label)


def _state_scale(state) -> float:
    return float(np.sqrt(np.mean(state.nbar) + 0.5))


def _points(state, representation, method, n, rng, n_per_dim, importance_scale=1.5):
    if method == "quadrature":
        return state.quadrature(representation, n_per_dim)
    if method == "stratified":
        pts = state.stratified_sample(representation, n, rng)
        return pts, np.full(pts.shape[0], 1.0 / pts.shape[0])
    if method == "importance":
        pts, w, _ = state.importance_sample(representation, n, importance_scale, rng)
        return pts, w
    pts = state.sample(representation, n, rng)
    return pts, np.full(pts.shape[0], 1.0 / pts.shape[0])


def _coarser(n_per_dim, rule="gauss-hermite"):
    """The coarser grid of the quadrature error estimate: 3/4 of the nodes per Gauss-Hermite direction, at least 4 (or
    all of a direction given fewer than 4), and every other node, (n + 1) // 2, of a trapezoid direction (nested: for
    odd n the coarse nodes are fine nodes)."""
    def one(c, r):
        c = int(c)
        if r == "trapezoid":
            return max(2, (c + 1) // 2) if c > 2 else c
        return max(min(c, 4), (3 * c) // 4)
    if np.ndim(n_per_dim) == 0 and isinstance(rule, str):
        c = int(n_per_dim)
        return max(2, (c + 1) // 2) if (rule == "trapezoid" and c > 2) else (max(4, (3 * c) // 4) if rule != "trapezoid" else c)
    counts = np.asarray(n_per_dim).reshape(-1)
    rules = [rule] * counts.size if isinstance(rule, str) else list(rule)
    if counts.size == 1 and len(rules) > 1:
        counts = np.full(len(rules), int(counts[0]))
    return tuple(one(c, r) for c, r in zip(counts, rules))


def _sampling_error(fm: np.ndarray, w: np.ndarray, method: str) -> np.ndarray:
    """Standard error of the weighted mean by the (self-normalized) delta method; for Latin-hypercube samples this is
    the plain-Monte-Carlo value, a conservative bound."""
    mean = np.tensordot(w, fm, axes=1)
    return np.sqrt(np.tensordot(w**2, (fm - mean) ** 2, axes=1))


def _lap_power(F: Callable, pts: np.ndarray, m: int, h: np.ndarray, spec: "DerivativeSpec") -> np.ndarray:
    """Delta^m F: exact by JAX with ``spec.autodiff`` (F must carry ``jax_fn``), else central differences."""
    if spec.autodiff:
        from .autodiff import jax_laplacian_power
        return _as2d(jax_laplacian_power(F, pts, m), pts.shape[0])
    return laplacian_power(F, pts, m, h, spec.levels)


def normal_order_average(F: Callable, state, representation: str = "W", order: int = 1, *, method: str = "mc",
                         n: int = 2000, n_per_dim=24, rng=None, spec: DerivativeSpec = DerivativeSpec(),
                         n_truncation: Optional[int] = None, tol: float = 0.1, importance_scale: float = 1.5) -> OrderedAverage:
    """<:F:> from ``representation`` ("W" or "Q") and the Moyal series to ``order``; the term ``order + 1`` is computed
    on a subset (``n_truncation`` samples, or a coarser quadrature) as the truncation estimate.  ``representation="P"``
    (for states whose P is positive) returns the exact average with no series.

    ``method="mc"``: Monte Carlo over ``n`` samples; ``"stratified"``: Latin-hypercube samples in whitened coordinates;
    ``"importance"``: a widened Gaussian (``importance_scale``) with self-normalized weights, for tail observables;
    ``method="quadrature"``: Gauss-Hermite tensor quadrature with ``n_per_dim`` nodes per real dimension (exact for
    polynomials), whose error is estimated against a grid with 3/4 of the nodes."""
    rng = np.random.default_rng(0) if rng is None else rng
    if representation not in MOYAL_COEFF:
        raise ValueError("representation must be W, Q or P")
    if representation == "P" and not state.is_positive("P"):
        raise ValueError("the P function of this state is not a positive density; use W or Q with the Moyal series")
    c = MOYAL_COEFF[representation]
    pts, w = _points(state, representation, method, n, rng, n_per_dim, importance_scale)
    h = spec.steps(pts, _state_scale(state))
    terms, derr = [], None
    for m in range(order + 1):
        if m == 0:
            fm = _as2d(F(pts), pts.shape[0])
            terms.append(np.tensordot(w, fm, axes=1))
            if method != "quadrature":
                stat = _sampling_error(fm, w, method)
            continue
        if c == 0.0:
            break
        if m == 1 and spec.autodiff:                  # exact derivatives
            if not hasattr(F, "jax_fn"):
                raise ValueError("DerivativeSpec(autodiff=True) needs a functional written in JAX (theory.autodiff.JaxFunctional)")
            dF = _lap_power(F, pts, 1, h, spec)
            derr = np.zeros(dF.shape[1:])
        elif m == 1:                                  # the stencils reuse the classical values at the samples
            if spec.hutchinson_probes:
                dF, eF, _ = hutchinson_laplacian(F, pts, h, int(spec.hutchinson_probes), spec.levels,
                                                 np.random.default_rng(int(spec.hutchinson_seed)), f0=fm)
            else:
                dF, eF, _ = mode_laplacian(F, pts, h, spec.levels, f0=fm, subset=spec.richardson_subset(pts.shape[0]))
            derr = abs(c) * np.sqrt(np.tensordot(w, np.nan_to_num(eF) ** 2, axes=1))
        else:
            dF = _lap_power(F, pts, m, h, spec)
        terms.append((c**m / factorial(m)) * np.tensordot(w, dF, axes=1))
    value = np.sum(terms, axis=0)
    # truncation estimate: the next term on a reduced point set
    if c != 0.0:
        mt = order + 1
        if method != "quadrature":
            k = min(int(n_truncation or max(50, pts.shape[0] // 8)), pts.shape[0])
            idx = np.random.default_rng(1).choice(pts.shape[0], size=k, replace=False, p=w / w.sum())
            sub = pts[idx]
            wt = np.full(k, 1.0 / k)
        else:
            sub, wt = state.quadrature(representation, _coarser(n_per_dim))
        hs = spec.steps(sub, _state_scale(state))
        nxt = (c**mt / factorial(mt)) * np.tensordot(wt, _lap_power(F, sub, mt, hs, spec), axes=1)
    else:
        nxt = np.zeros_like(value)
    if method == "quadrature":
        p2, w2 = state.quadrature(representation, _coarser(n_per_dim))
        h2 = spec.steps(p2, _state_scale(state))
        v2 = np.tensordot(w2, _as2d(F(p2), p2.shape[0]), axes=1)
        for m in range(1, order + 1):
            if c == 0.0:
                break
            v2 = v2 + (c**m / factorial(m)) * np.tensordot(w2, _lap_power(F, p2, m, h2, spec), axes=1)
        stat = np.abs(value - v2)
    if derr is None:
        derr = np.zeros_like(value)
    ratio = np.abs(nxt) / np.maximum(np.abs(value), 1e-300)
    return OrderedAverage(representation, order, np.atleast_1d(value), terms, np.atleast_1d(nxt), np.atleast_1d(ratio),
                          np.atleast_1d(stat), np.atleast_1d(derr), np.atleast_1d(ratio <= tol), method, int(pts.shape[0]),
                          {"spec": spec, "levels": spec.levels})


def local_jacobians(G: Callable, alpha: np.ndarray, h: np.ndarray, levels: int = 2) -> tuple:
    """J_qk = dG_q/d alpha_k and L_qk = dG_q/d alpha_k^* of a complex vector functional G (n, M) -> (n, n_q) at every
    sample, from first central differences along x_k and y_k with Richardson extrapolation (d/d alpha = (d_x - i d_y)/2,
    d/d alpha^* = (d_x + i d_y)/2). Returns (J, L, G(alpha), error), with J and L of shape (n, n_q, M)."""
    alpha = np.asarray(alpha, complex)
    n, M = alpha.shape
    hs = [h / (2**l) for l in range(levels)]
    pts = [alpha]
    for hl in hs:
        for d in range(2 * M):
            e = np.zeros(M, complex)
            e[d % M] = 1.0 if d < M else 1j
            pts.append(alpha + hl[:, None] * e)
            pts.append(alpha - hl[:, None] * e)
    allpts = np.concatenate(pts, axis=0)
    vals = np.asarray(G(allpts), complex).reshape(allpts.shape[0], -1)
    nq = vals.shape[1]
    g0 = vals[:n]
    rest = vals[n:].reshape(levels, 2 * M, 2, n, nq)
    D = np.empty((levels, n, 2 * M, nq), complex)
    for l, hl in enumerate(hs):
        D[l] = np.transpose((rest[l, :, 0] - rest[l, :, 1]) / (2 * hl[None, :, None]), (1, 0, 2))
    if levels == 1:
        Dx, err = D[0], np.full(D[0].shape, np.nan)
    elif levels == 2:
        Dx = (4 * D[1] - D[0]) / 3.0
        err = np.abs(Dx - D[1])
    else:
        R1, R2 = (4 * D[1] - D[0]) / 3.0, (4 * D[2] - D[1]) / 3.0
        Dx = (16 * R2 - R1) / 15.0
        err = np.abs(Dx - R2)
    dx, dy = Dx[:, :M, :], Dx[:, M:, :]                                # (n, M, nq)
    J = np.transpose(0.5 * (dx - 1j * dy), (0, 2, 1))
    L = np.transpose(0.5 * (dx + 1j * dy), (0, 2, 1))
    return J, L, g0, err


def central_2d(f: Callable, hq: float, hp: float) -> tuple:
    """The fixed second-order central stencil in two variables used by ``qhhg.fluctuation_operator``: returns
    (f(0,0), d1 (2, n), d2 (2, 2, n)) with exactly the arithmetic of ``response_derivatives`` (bit-identical)."""
    a0 = f(0, 0)
    a_qp, a_qm, a_pp, a_pm = f(hq, 0), f(-hq, 0), f(0, hp), f(0, -hp)
    a_pp_pp, a_pm_pm = f(hq, hp), f(-hq, -hp)
    a_pp_pm, a_pm_pp = f(hq, -hp), f(-hq, hp)
    d1 = np.stack([(a_qp - a_qm) / (2 * hq), (a_pp - a_pm) / (2 * hp)])
    d2 = np.zeros((2, 2, len(np.atleast_1d(a0))), complex)
    d2[0, 0] = (a_qp - 2 * a0 + a_qm) / hq**2
    d2[1, 1] = (a_pp - 2 * a0 + a_pm) / hp**2
    d2[0, 1] = d2[1, 0] = (a_pp_pp - a_pp_pm - a_pm_pp + a_pm_pm) / (4 * hq * hp)
    return a0, d1, d2

def noise_level(f: Callable, x0: float, h0: float, k: int = 6) -> float:
    """Noise level of a scalar function of one variable near x0 from its finite-difference table (Hamming): for a
    smooth function the k-th differences at a small spacing h0 vanish, while for independent noise of standard
    deviation sigma they have standard deviation sigma sqrt(C(2k, k)).  Uses 2k + 1 points; median-based estimate."""
    from math import comb
    xs = x0 + h0 * np.arange(-k, k + 1)
    fx = np.array([float(f(x)) for x in xs])
    d = np.diff(fx, n=k)
    return float(np.median(np.abs(d)) / 0.6745 / np.sqrt(comb(2 * k, k)))


def balanced_step(noise: float, f4: float, floor: float = 1e-300) -> float:
    """The step that minimizes the total error of the central second difference, h^2 |f^(4)| / 12 + 4 noise / h^2:
    h = (48 noise / |f^(4)|)^(1/4)."""
    return float((48.0 * max(noise, floor) / max(abs(f4), floor)) ** 0.25)
