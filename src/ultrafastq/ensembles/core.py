# SPDX-License-Identifier: MIT
"""The generalized ensemble: weighted members that are states, channels or parameters.

One object serves the intensity ensemble, the Husimi sampler, the
focal-volume average, the fluctuating channel and shot-to-shot jitter, with
the two things those pictures need and rarely get: ``bias_report`` (the
difference between averaging an observable and evaluating it on the
averaged member — the quantity every focal-averaging dispute turns on) and
``validity`` (finite moments, representation flags).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from ..capability import RegimeViolation
from ..numerics import ConvergenceReport


@dataclass(frozen=True)
class Ensemble:
    weights: np.ndarray
    members: tuple
    kind: str                        # "state" | "channel" | "parameter"
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=float)
        if w.ndim != 1 or w.size != len(self.members):
            raise ValueError("weights must be one per member")
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative with positive total")
        object.__setattr__(self, "weights", w / w.sum())
        object.__setattr__(self, "members", tuple(self.members))
        if self.kind not in ("state", "channel", "parameter"):
            raise ValueError("kind must be 'state', 'channel' or 'parameter'")

    @property
    def n_members(self) -> int:
        return len(self.members)

    def average(self, observable: Callable[[Any], Any]) -> Any:
        """Σ w_k O(member_k)."""
        vals = [np.asarray(observable(m), dtype=float) for m in self.members]
        return sum(w * v for w, v in zip(self.weights, vals))

    def mean_member(self) -> Any:
        """The averaged member: a Gaussian mixture's mean and covariance for states, the mean parameters otherwise."""
        if self.kind == "parameter":
            keys = self.members[0].keys()
            return {k: float(sum(w * float(m[k]) for w, m in zip(self.weights, self.members))) for k in keys}
        if self.kind == "state":
            from ..gaussian_multimode import MultimodeGaussianState
            means = np.array([np.asarray(m.mean, float) for m in self.members])
            covs = np.array([np.asarray(m.cov, float) for m in self.members])
            mu = np.einsum("k,ki->i", self.weights, means)
            cov = np.einsum("k,kij->ij", self.weights, covs) + np.einsum("k,ki,kj->ij", self.weights, means, means) \
                - np.outer(mu, mu)
            out = MultimodeGaussianState(mu, cov)
            out.modes = getattr(self.members[0], "modes", None)
            return out
        raise RegimeViolation("a channel ensemble has no single mean channel: apply it to a state and average the outputs")

    def bias_report(self, observable: Callable[[Any], Any]) -> dict:
        """⟨O(member)⟩ against O(⟨member⟩): the bias an ensemble average carries relative to the averaged object."""
        avg = self.average(observable)
        on_mean = np.asarray(observable(self.mean_member()), dtype=float)
        return {"ensemble_average": avg, "observable_of_mean": on_mean, "bias": avg - on_mean,
                "relative_bias": float(np.max(np.abs(avg - on_mean)) / max(np.max(np.abs(on_mean)), 1e-300))}

    def convergence(self, observable: Callable[[Any], Any], node_counts: Sequence[int], builder: Callable[[int], "Ensemble"],
                    tol: float = 1e-3) -> ConvergenceReport:
        """Refine the node count with ``builder(n)`` until the ensemble average of ``observable`` is stable."""
        from ..numerics import refine
        return refine(lambda n: float(np.max(np.abs(builder(int(n)).average(observable)))), "nodes", list(node_counts), tol)

    def validity(self) -> dict:
        out = {"n_members": self.n_members, "weights_normalized": bool(abs(self.weights.sum() - 1.0) < 1e-12),
               "kind": self.kind}
        if self.kind == "parameter" and self.members:
            first = self.members[0]
            if isinstance(first, Mapping):
                for k in first.keys():
                    vals = np.array([float(m[k]) for m in self.members])
                    out[f"{k}_mean"] = float(self.weights @ vals)
                    out[f"{k}_finite"] = bool(np.all(np.isfinite(vals)))
            elif all(np.isscalar(m) and np.isrealobj(m) for m in self.members):
                # plain numbers as the members
                vals = np.array([float(m) for m in self.members])
                out["value_mean"] = float(self.weights @ vals)
                out["value_finite"] = bool(np.all(np.isfinite(vals)))
        out["representation_flags"] = ("classical_mixture", "no_sub_poissonian_from_positive_p_members")
        return out

    def sample(self, rng: np.random.Generator, n: int = 1):
        idx = rng.choice(self.n_members, size=int(n), p=self.weights)
        return [self.members[i] for i in idx]


# ---- node schemes ----------------------------------------------------------------------------------------------

def stratified_nodes(grid: np.ndarray, density: np.ndarray, n: int, *, key: str = "value") -> Ensemble:
    """CDF-midpoint (stratified) nodes of a density sampled on a grid, as a parameter ensemble."""
    from ..numerics import cdf_midpoint_nodes
    nodes, weights, (x, cdf) = cdf_midpoint_nodes(grid, density, n)
    return Ensemble(weights, tuple({key: float(v)} for v in nodes), "parameter", {"scheme": "stratified", "cdf": (x, cdf)})


def gauss_gamma_nodes(shape: float, mean: float, n: int, *, key: str = "intensity") -> Ensemble:
    """Gauss--generalized-Laguerre nodes of a gamma law with the given shape and mean: exact for polynomial moments.

    Built by Golub--Welsch on the recurrence of the *normalized* weight x^{k-1} e^{-x} / Γ(k) (diagonal 2i + k,
    off-diagonal √(i(i+k−1))), which stays finite for every shape; taking the weights from SciPy's raw
    generalized-Laguerre rule and dividing by Γ(k) overflowed above shape ≈ 170, so many-mode ensembles came back
    as NaN instead of a narrow distribution.
    """
    k = float(shape)
    i = np.arange(int(n))
    diag = 2.0 * i + k
    off = np.sqrt(i[1:] * (i[1:] + k - 1.0))
    vals, vecs = np.linalg.eigh(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1))
    w = vecs[0] ** 2
    nodes = vals * mean / k
    return Ensemble(w, tuple({key: float(v)} for v in nodes), "parameter", {"scheme": "gauss_gamma", "shape": k})


def focal_volume(n: int, *, peak: float = 1.0, geometry: str = "thin", i_min_fraction: float = 1e-3,
                 key: str = "intensity", n_samples: int = 200000, rng: Optional[np.random.Generator] = None) -> Ensemble:
    """Intensity ensemble of a Gaussian focus: the fraction of the interaction volume at each intensity.

    ``geometry="thin"``: a thin target in the focal plane, where the area above
    intensity I is (πw²/2) ln(I₀/I) and the density is ∝ 1/I on
    [I_min, I₀] (closed form).  ``"gaussian_beam"``: the full focal volume of a
    Gaussian beam, sampled numerically over the Rayleigh range.
    """
    lo = float(peak) * float(i_min_fraction)
    if geometry == "thin":
        edges = np.geomspace(lo, float(peak), n + 1)
        nodes = np.sqrt(edges[:-1] * edges[1:])
        w = np.log(edges[1:] / edges[:-1])                    # ∫ dI / I over each shell
        return Ensemble(w, tuple({key: float(v)} for v in nodes), "parameter", {"scheme": "focal_thin", "peak": peak})
    if geometry == "gaussian_beam":
        rng = np.random.default_rng(0) if rng is None else rng
        zr, w0 = 1.0, 1.0
        z_max = np.sqrt(peak / lo - 1.0) * zr
        r_max = w0 * np.sqrt(1 + z_max**2 / zr**2) * np.sqrt(np.log(peak / lo) / 2.0)
        z = rng.uniform(-z_max, z_max, n_samples)
        r = r_max * np.sqrt(rng.uniform(0.0, 1.0, n_samples))      # uniform over area
        wz = w0 * np.sqrt(1 + z**2 / zr**2)
        I = peak / (1 + z**2 / zr**2) * np.exp(-2 * r**2 / wz**2)
        keep = I >= lo
        edges = np.geomspace(lo, float(peak), n + 1)
        counts, _ = np.histogram(I[keep], bins=edges)
        nodes = np.sqrt(edges[:-1] * edges[1:])
        w = counts.astype(float)
        if w.sum() <= 0:
            raise ValueError("no volume above the minimum intensity")
        return Ensemble(w, tuple({key: float(v)} for v in nodes), "parameter",
                        {"scheme": "focal_gaussian_beam", "peak": peak, "samples": int(keep.sum())})
    raise ValueError("geometry must be 'thin' or 'gaussian_beam'")


def gauss_nodes(grid: np.ndarray, density: np.ndarray, n: int, *, key: str = "value") -> Ensemble:
    """Gauss nodes of a density sampled on a grid, as a parameter ensemble.

    This is the n-point Gauss rule of the density interpolated linearly between the grid points, the density that
    :func:`stratified_nodes` integrates. It is exact for that density's moments <x^k> up to k = 2n - 1, so averages of
    smooth functions of x converge exponentially in n. The nodes lie inside the grid's range and the weights are
    positive.

    The rule comes from the Lanczos (Stieltjes) procedure, with full reorthogonalization, applied to n + 1
    Gauss-Legendre points per grid interval; that discretization is exact for those moments. Fewer than three nodes
    raise ``ValueError``, as for :func:`ultrafastq.numerics.gaussian_phase_nodes`, and so does a negative density.
    """
    n = int(n)
    if n < 3:
        raise ValueError(f"Gauss nodes of a density need at least 3 nodes, got {n}")
    x = np.asarray(grid, float)
    p = np.asarray(density, float)
    if x.ndim != 1 or x.shape != p.shape or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("grid must be increasing and density sampled on it")
    if np.any(p < 0) or not np.any(p > 0):
        raise ValueError("the density must be non-negative with positive total")
    t, g = np.polynomial.legendre.leggauss(n + 1)
    h = np.diff(x)[:, None] / 2.0
    xs = (x[:-1, None] + h * (t[None, :] + 1.0)).ravel()
    ws = (h * g[None, :] * (p[:-1, None] + (p[1:] - p[:-1])[:, None] * (t[None, :] + 1.0) / 2.0)).ravel()
    keep = ws > 0
    xs, ws = xs[keep], ws[keep]
    if xs.size < n:
        raise ValueError(f"the density has fewer support points than the {n} nodes asked for")
    c, s = 0.5 * (x[0] + x[-1]), 0.5 * (x[-1] - x[0])           # Lanczos on [-1, 1]
    u = (xs - c) / s
    Q = np.zeros((n, u.size))
    Q[0] = np.sqrt(ws / ws.sum())
    alpha, beta = np.zeros(n), np.zeros(n - 1)
    for k in range(n):
        v = u * Q[k]
        alpha[k] = Q[k] @ v
        v -= alpha[k] * Q[k] + (beta[k - 1] * Q[k - 1] if k else 0.0)
        for _ in range(2):                                     # full reorthogonalization
            v -= Q[: k + 1].T @ (Q[: k + 1] @ v)
        if k < n - 1:
            beta[k] = np.linalg.norm(v)
            if beta[k] < 1e-13:
                raise ValueError(f"the density has fewer distinct support points than the {n} nodes asked for")
            Q[k + 1] = v / beta[k]
    nodes, vec = np.linalg.eigh(np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1))
    nodes = np.clip(c + s * nodes, x[0], x[-1])
    return Ensemble(vec[0] ** 2, tuple({key: float(v)} for v in nodes), "parameter", {"scheme": "gauss"})


def fluctuating_channel(channel_family: Callable[[float], Any], grid: np.ndarray, density: np.ndarray, n: int, *,
                        scheme: str = "gauss") -> Any:
    """A stochastic channel from a family ``channel_family(x)`` and a density of ``x`` (e.g. a fluctuating transmission).

    The members sit at :func:`gauss_nodes` of the density (``scheme="gauss"``). For a smooth family the mixture's
    moments then equal the average over the density to rounding: for a loss, the mean carries <sqrt eta> and the
    covariance <eta>, with the excess noise Var(sqrt eta) |mu|^2 of a fluctuating transmission. ``scheme="stratified"``
    keeps the CDF-midpoint nodes. For a transmission uniform on [0.3, 0.9] those
    put <sqrt eta> 2e-4 high at 8 nodes and the excess noise 2 % low. The squeezed variance of a displaced squeezed
    state (r = 0.8, |alpha|^2 = 2.5) came out 0.3 % low.
    """
    from ..channels import StochasticChannel
    if scheme not in ("gauss", "stratified"):
        raise ValueError("scheme must be 'gauss' or 'stratified'")
    nodes = (gauss_nodes if scheme == "gauss" else stratified_nodes)(grid, density, n, key="x")
    members = tuple(channel_family(m["x"]) for m in nodes.members)
    return StochasticChannel(members, tuple(nodes.weights))


__all__ = ["Ensemble", "stratified_nodes", "gauss_gamma_nodes", "gauss_nodes", "focal_volume", "fluctuating_channel"]
