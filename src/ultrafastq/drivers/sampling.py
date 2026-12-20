# SPDX-License-Identifier: MIT
"""One sampler for the driver's phase-space representations.

:func:`sample_drive` draws a driver in any of five representations behind one call and returns a :class:`DriveSamples`
(points, weights summing to one, shot intensities, metadata); :func:`estimate` is the weighted mean of an observable
over the draws with its standard error (analytic or bootstrap, optionally with a control variate of known mean);
:func:`normal_order_moment` is <a^dag^p a^q> from any representation.  The samplers this collects
(``drivers.ensemble_sampling``, ``ensembles.estimators``, ``phasespace.GaussianState``) are used as they are.

Representations.  Amplitudes are in photon units, alpha_k = x_k + i y_k with <|alpha|^2> counting photons
(:mod:`ultrafastq.phasespace`).  The Wigner and Husimi functions are the P function convolved with the vacuum,
W = P * G_{1/2} and Q = P * G_1: every real variance is that of P plus 1/4 (W) or 1/2 (Q), which is 1/2 or 1 for the
quadrature x = sqrt(2) Re alpha of :mod:`ultrafastq.states` (vacuum variance 1/2).

* ``"P"`` -- the Glauber-Sudarshan P function, a positive density for coherent and thermal states and their mixtures
  (refused otherwise); averages are normally ordered.
* ``"wigner"`` -- symmetric order; ``"husimi"`` -- antinormal order.
* ``"positive-p"`` -- pairs (alpha, beta) of the positive-P representation (Drummond and Gardiner, J. Phys. A 13, 2353
  (1980)) in the gauge of the positive-P route of :mod:`ultrafastq.qhhg.routes`: ``"minimal"`` (the Takagi factor of
  the normally ordered covariance) or ``"canonical"`` (Deuar and Drummond, Phys. Rev. A 66, 033812 (2002) for the
  gauge freedom); <a^dag^p a^q> = E[beta^p alpha^q] exactly.
* ``"temporal-mode"`` -- the classical stochastic waveforms of :mod:`ultrafastq.drivers.ensemble_sampling`: relative
  mode coefficients c on its envelope-weighted temporal modes u_k, <sum_k |c_k|^2> = 1, real for degenerate BSV
  (relative pulse energy X = sum_k c_k^2 ~ Gamma(M/2, 2/M) for M equal modes) and complex for thermal light and one
  arm of a twin beam (Gamma(M, 1/M)); the waveform is E(t) = mean_E0 Re[sum_k c_k u_k(t) e^{i omega t}].  Its moments
  are those of the bright limit (classical order, no vacuum correction).

States: ``phasespace.GaussianState``; the quadrature-convention states ``states.GaussianState`` and
``gaussian_multimode.MultimodeGaussianState`` (through ``phasespace.from_quadratures``); an ``ensembles.Ensemble`` of
kind "state" of these (a mixture: every draw picks a member by its weight); and the drivers of
:mod:`ultrafastq.drivers.sources`, put in phase space by ``Driver.phase_space`` with ``nbar`` photons (default 1e12, as
there) and native in the temporal-mode representation (a ``PumpProbeDriver`` draws the statistics of its ``base``; its classical probe is not part of the waveforms).

Designs.  A Gaussian draw is mean + L z with z real standard normal in K noise directions.  The designs act on the
radial variable S = sum_{j in D} z_j^2 ~ Gamma(d/2, 2) of the group D of the d directions of largest variance (all of
equal variance), z_D = sqrt(S) u with u uniform on the unit sphere; the other directions are plain.  For thermal light,
degenerate BSV of equal modes and the temporal-mode drives the shot intensity is proportional to S, so strata of S are
strata of the shot intensity; for squeezed states in W or Q it is so up to the variance of the squeezed quadrature.

* ``plain`` -- independent draws; for one Gaussian state the draws of ``GaussianState.sample`` (P, W, Q),
  ``GaussianState.sample_positive_p`` and ``ensemble_sampling.sample_mode_coefficients(stratified=False)`` from the
  same generator, bit for bit.
* ``stratified`` -- H = n // ``per_stratum`` strata of equal probability in the CDF of S, ``per_stratum`` (default 2)
  independent points in each (a uniform probability inside the stratum, then the inverse CDF).
* ``log-strata`` -- strata uniform in ln S between the quantiles of two end strata (probability 1/H below, ``tails``
  = (1/H, 1e-12) by default): as many strata per e-fold of the shot intensity in the tail as in the bulk, for
  heavy-tailed laws such as single-mode BSV (k = 1/2).  Each point weighs its stratum's probability over its points.
  The heavy-tailed driver (a tabulated power law on a bounded range) takes strata uniform in the logarithm of its
  amplitude across the range.
* ``importance`` -- S from Gamma(d/2, 2 kappa), the exponential tilt of ``ensembles.estimators.sample_intensities``
  (called for it), weights kappa^{d/2} exp[-S (1 - 1/kappa)/2] normalized to one; their unnormalized sum, whose
  expectation is one, is ``meta["weight_scale"]``.
* ``quadrature`` -- tensor Gauss-Hermite nodes, ``n`` per noise direction (``phasespace.gaussian.rule_nodes`` and the
  state's own quadratures), exact for polynomial moments of degree < 2n in every direction.

Estimates.  With weights w_i (sum one) the estimate is sum_i w_i f_i.  Its standard error is, for independent draws,
SE^2 = n/(n-1) sum_i w_i^2 (f_i - fbar)^2 (the delta-method error of the self-normalized mean), and for strata
SE^2 = sum_h n_h/(n_h - 1) sum_{i in h} w_i^2 (f_i - fbar_h)^2, unbiased for the variance of the stratified mean when
every stratum holds two or more independent points (Cochran, Sampling Techniques, 3rd ed., Wiley (1977), ch. 5; one
point per stratum gives NaN).  The bootstrap resamples all draws (independent designs) or draws n_h - 1 of the n_h points
of each stratum with replacement (the rescaling bootstrap of Rao and Wu, J. Am. Stat. Assoc. 83, 231 (1988), unbiased
for linear estimates).  A control variate g of known mean goes through ``ensembles.estimators.control_variate``:
E[f] = E[f - beta g] + beta E[g], the variance falling by 1 - rho^2.  Strata of equal probability (and plain draws)
leave the tail beyond the last quantile to a few points: for an observable dominated by it (a high power of the shot
intensity) the estimate stays unbiased but its error is skewed, and the analytic or bootstrap error is too small in most
runs, with nothing in the draws to show it.  For <a^dag^4 a^4> of squeezed vacuum (nbar = 3) from Wigner draws at
n = 2000 (100 seeded runs; record engines_sampling, check tail_moment_coverage) the median standard error of equal-
probability strata is 0.24 of the true spread and 58 % of the runs fall within two of it; log-strata resolve the tail
(median error 1.02 of the spread, 96 % of the runs within two), as do importance draws with kappa = 1 + p/a.

Orderings.  With alpha_X = alpha_P + delta and E[delta^* delta] = sigma per mode (sigma = 1/2 for W, 1 for Q,
independent between modes), the normally ordered moments follow from the representation's exactly,

    <a^dag^p a^q> = sum_j (-sigma)^j j! C(p, j) C(q, j) < alpha^*^(p-j) alpha^(q-j) >_X

(Cahill and Glauber, Phys. Rev. 177, 1857 (1969); the terminating Moyal series of ``theory.expansion`` for a
monomial), per mode for a multimode monomial; :func:`normal_order_values` applies it to every draw.

Closed-form checks (``tests/test_driver_sampling.py``): every representation and design reproduces the first and second
moments of coherent, thermal and squeezed-vacuum states (the W covariance with its vacuum 1/4 per real component, Q with
1/2) within the stated statistical error, and the quadrature design to round-off, where ``normal_order_moment`` gives
<a^dag a> = nbar and <a^dag^2 a^2> exactly; plain draws are those of the library's samplers; the temporal-mode energies
follow the k = M/2 Gamma law (KS for plain draws, the deterministic bound |F_hat - F| <= max_h W_h for strata); the
log-strata estimate of <X^p> under the k = 1/2 law is unbiased and its variance equals the design's closed form
(incomplete Gamma functions): at n = 400 it is 1.0e3 (p = 1, 2), 3.3e3 (p = 4) and 1.9e4 (p = 6) times below plain
Monte Carlo, where strata of equal probability gain 109, 9.9, 1.5 and 1.05; for a tail-dominated moment log-strata keep
the nominal coverage of their error and strata of equal probability do not; a control of correlation rho reduces the
variance by 1 - rho^2; the stratified standard error and bootstrap are unbiased; seeded runs are reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb, factorial
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
from scipy import special

__all__ = ["REPRESENTATIONS", "METHODS", "ORDERINGS", "VACUUM_NOISE", "DriveSamples", "DriveEstimate", "sample_drive",
           "estimate", "normal_order_values", "normal_order_moment"]

REPRESENTATIONS = ("P", "husimi", "wigner", "positive-p", "temporal-mode")
METHODS = ("plain", "stratified", "log-strata", "importance", "quadrature")
#: the operator ordering that an average over each representation reproduces
ORDERINGS = {"P": "normal", "husimi": "antinormal", "wigner": "symmetric", "positive-p": "normal", "temporal-mode": "classical"}
#: E[delta^* delta] per mode of the vacuum noise that each representation adds to the P function
VACUUM_NOISE = {"P": 0.0, "husimi": 1.0, "wigner": 0.5, "positive-p": 0.0, "temporal-mode": 0.0}
_ALIASES = {"p": "P", "q": "husimi", "husimi": "husimi", "w": "wigner", "wigner": "wigner", "p+": "positive-p",
            "positive-p": "positive-p", "positive_p": "positive-p", "temporal-mode": "temporal-mode",
            "temporal_mode": "temporal-mode"}
_CODE = {"P": "P", "husimi": "Q", "wigner": "W"}
_GROUP_RTOL = 1e-6                     # directions whose variance is within this of the largest form the stratified group
_MAX_NODES = 2_000_000


@dataclass(frozen=True, eq=False)
class DriveSamples:
    """Draws of a driver in one representation (module docstring).

    ``points``: complex amplitudes (n, M) in photon units (P, husimi, wigner; alpha of the positive-P pairs) or relative
    mode coefficients (temporal-mode, <sum_k |c_k|^2> = 1); ``conjugate``: beta of the positive-P pairs; ``weights``:
    (n,), summing to one; ``intensities``: the shot intensity of each draw, sum_k |alpha_k|^2 (photons), sum_k
    beta_k alpha_k (positive-P, complex) or the relative pulse energy sum_k |c_k|^2 (temporal-mode); ``strata``: the
    stratum of each draw (stratified designs); ``noise``: the real standard-normal noise behind each draw where one is
    drawn; ``meta``: the design (``"iid"``, ``"strata"`` or ``"quadrature"``), the ordering and the parameters."""
    representation: str
    method: str
    points: np.ndarray
    weights: np.ndarray
    intensities: np.ndarray
    conjugate: Optional[np.ndarray] = None
    strata: Optional[np.ndarray] = None
    noise: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_modes(self) -> int:
        return int(self.points.shape[1])

    @property
    def ordering(self) -> str:
        return ORDERINGS[self.representation]

    @property
    def design(self) -> str:
        return str(self.meta.get("design", "iid"))

    @property
    def ess(self) -> float:
        """Kish's effective sample size 1 / sum w_i^2."""
        return float(1.0 / np.sum(np.asarray(self.weights, float) ** 2))

    def waveforms(self, t: Any) -> np.ndarray:
        """The field of every draw on the times ``t`` (a.u.), shape (n, len(t)): mean_E0 Re[sum_k c_k u_k e^{i w t}]
        (temporal-mode, as ``ensemble_sampling.sample_waveforms``) or the field map's sum_k eps_k u_k (alpha_k e^{-i ph}
        + beta_k e^{i ph}), ph = w t + cep, with beta = alpha^* (real) or the positive-P partner (complex)."""
        t = np.asarray(t, float).reshape(-1)
        m = self.meta
        if self.representation == "temporal-mode":
            if m.get("omega") is None:
                raise ValueError("no carrier: sample the temporal-mode drive with omega=...")
            from .ensemble_sampling import temporal_modes
            U = np.asarray(temporal_modes(m["t_total"], self.n_modes, m["envelope"])(t))
            return float(m["mean_E0"]) * np.real((self.points @ U) * np.exp(1j * float(m["omega"]) * t)[None, :])
        fm = m.get("field_map")
        if fm is None:
            raise ValueError("no field map: sample a driver with omega=..., or a state that carries a FieldMap")
        em = np.exp(-1j * (float(fm.omega) * t + float(fm.cep)))
        env = np.array([float(fm.eps[k]) * np.asarray(fm.envelopes[k](t), float) for k in range(self.n_modes)])
        b = np.conj(self.points) if self.conjugate is None else self.conjugate
        out = (self.points @ env) * em[None, :] + (b @ env) / em[None, :]
        return np.real(out) if self.conjugate is None else out

    def field_fns(self) -> list:
        """One waveform callable per draw: the factories of ``ensemble_sampling.sample_waveforms`` (with
        ``.coefficients`` and ``.relative_energy``) for temporal-mode, ``FieldMap.field_fn`` or
        ``FieldMap.complex_field_fn`` (positive-P) otherwise."""
        m = self.meta
        if self.representation == "temporal-mode":
            if m.get("omega") is None:
                raise ValueError("no carrier: sample the temporal-mode drive with omega=...")
            from .ensemble_sampling import temporal_modes
            modes = temporal_modes(m["t_total"], self.n_modes, m["envelope"])
            E0, w = float(m["mean_E0"]), float(m["omega"])
            fns = []
            for c in self.points:
                def fn(t: Any, c: np.ndarray = c) -> np.ndarray:
                    tt = np.asarray(t, float)
                    return E0 * np.real((c @ modes(tt)) * np.exp(1j * w * tt))
                fn.coefficients = c                                       # type: ignore[attr-defined]
                fn.relative_energy = float(np.sum(np.abs(c) ** 2))        # type: ignore[attr-defined]
                fns.append(fn)
            return fns
        fm = m.get("field_map")
        if fm is None:
            raise ValueError("no field map: sample a driver with omega=..., or a state that carries a FieldMap")
        if self.conjugate is None:
            return [fm.field_fn(a) for a in self.points]
        return [fm.complex_field_fn(a, b) for a, b in zip(self.points, self.conjugate)]


@dataclass(frozen=True, eq=False)
class DriveEstimate:
    """A weighted mean over draws.  ``standard_error`` is sqrt(SE_re^2 + SE_im^2) (the real SE for a real
    observable; NaN for a quadrature design or one point per stratum); ``error_method`` is ``"analytic"``,
    ``"bootstrap"`` or ``"none"``; ``n_eff`` the Kish size of the weights; ``meta`` the parts of the error, the design and
    the control variate (beta, rho, variance_reduction)."""
    value: Any
    standard_error: Any
    error_method: str
    n_eff: float
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------ one-dimensional laws
class _ChiSquareLaw:
    """chi^2_d = Gamma(d/2, 2), the law of the radial variable S of the designs: closed forms for d = 1
    (S = 2 erfinv(p)^2 = 2 erfcinv(q)^2) and d = 2 (S = -2 ln q), the inverse incomplete Gamma functions otherwise."""

    def __init__(self, d: int) -> None:
        self.d, self.a = int(d), 0.5 * int(d)
        self.support = (0.0, np.inf)

    def cdf(self, x: Any) -> np.ndarray:
        x = np.asarray(x, float)
        if self.d == 1:
            return np.asarray(special.erf(np.sqrt(0.5 * x)), float)
        if self.d == 2:
            return np.asarray(-np.expm1(-0.5 * x), float)
        return np.asarray(special.gammainc(self.a, 0.5 * x), float)

    def sf(self, x: Any) -> np.ndarray:
        x = np.asarray(x, float)
        if self.d == 1:
            return np.asarray(special.erfc(np.sqrt(0.5 * x)), float)
        if self.d == 2:
            return np.asarray(np.exp(-0.5 * x), float)
        return np.asarray(special.gammaincc(self.a, 0.5 * x), float)

    def ppf(self, p: Any) -> np.ndarray:
        p = np.asarray(p, float)
        if self.d == 1:
            return np.asarray(2.0 * special.erfinv(p) ** 2, float)
        if self.d == 2:
            return np.asarray(-2.0 * np.log1p(-p), float)
        return np.asarray(2.0 * special.gammaincinv(self.a, p), float)

    def isf(self, q: Any) -> np.ndarray:
        q = np.asarray(q, float)
        if self.d == 1:
            return np.asarray(2.0 * special.erfcinv(q) ** 2, float)
        if self.d == 2:
            return np.asarray(-2.0 * np.log(q), float)
        return np.asarray(2.0 * special.gammainccinv(self.a, q), float)


class _TableLaw:
    """A tabulated law on [x_0, x_last] with a piecewise-linear CDF (the inverse transform of
    ``ensemble_sampling.sample_mode_coefficients`` for the heavy-tailed driver)."""

    def __init__(self, x: np.ndarray, cdf: np.ndarray) -> None:
        self.x, self.F = np.asarray(x, float), np.asarray(cdf, float)
        self.support = (float(self.x[0]), float(self.x[-1]))

    def cdf(self, v: Any) -> np.ndarray:
        return np.interp(v, self.x, self.F, left=0.0, right=1.0)

    def sf(self, v: Any) -> np.ndarray:
        return 1.0 - self.cdf(v)

    def ppf(self, p: Any) -> np.ndarray:
        return np.interp(p, self.F, self.x)

    def isf(self, q: Any) -> np.ndarray:
        return self.ppf(1.0 - np.asarray(q, float))


def _strata(law: Any, n: int, method: str, rng: np.random.Generator, per_stratum: int,
            tails: Optional[Sequence[float]]) -> tuple:
    """Paired-strata draws of a one-dimensional law: (values, weights summing to one, stratum of each draw, meta).
    ``stratified``: H = n // per_stratum strata of equal probability; ``log-strata``: strata uniform in the logarithm,
    across a bounded support, or between ppf(tails[0]) and isf(tails[1]) with two end strata."""
    per = int(per_stratum)
    if per < 1:
        raise ValueError("per_stratum must be at least 1")
    H = n // per
    if H < 1:
        raise ValueError(f"n = {n} is below per_stratum = {per}")
    sizes = np.full(H, per)
    sizes[: n - H * per] += 1                                     # the remainder goes to the first strata
    lo, hi = law.support
    used_tails = None
    if method == "stratified":
        k = np.arange(H + 1, dtype=float)
        cdf_e, sf_e, edges = k / H, (H - k) / H, None
    else:
        if np.isfinite(hi) and lo > 0:                           # bounded support: logarithmic strata across it
            edges = np.geomspace(lo, hi, H + 1)
        else:
            if H < 3:
                raise ValueError("log-strata need at least three strata (n >= 3 per_stratum)")
            q_bot, q_top = (1.0 / H, 1e-12) if tails is None else (float(tails[0]), float(tails[1]))
            if not (0.0 < q_bot < 1.0 - q_top < 1.0):
                raise ValueError("tails must be two probabilities with tails[0] + tails[1] < 1")
            s_lo, s_hi = float(law.ppf(q_bot)), float(law.isf(q_top))
            if not (0.0 < s_lo < s_hi < np.inf):
                raise ValueError("the end strata leave no logarithmic range")
            edges = np.concatenate([[lo], np.geomspace(s_lo, s_hi, H - 1), [hi]])
            used_tails = (q_bot, q_top)
        cdf_e, sf_e = law.cdf(edges), law.sf(edges)
    upper = cdf_e[:-1] >= 0.5                                     # survival probabilities are the accurate ones there
    W = np.where(upper, sf_e[:-1] - sf_e[1:], cdf_e[1:] - cdf_e[:-1])
    W = np.clip(W, 0.0, None)
    h = np.repeat(np.arange(H), sizes)
    v = 1.0 - rng.random(n)                                       # in (0, 1]: never the open end of a stratum
    S = np.empty(n)
    up = upper[h]
    if up.any():
        S[up] = law.isf(sf_e[1:][h[up]] + v[up] * W[h[up]])
    if (~up).any():
        S[~up] = law.ppf(cdf_e[:-1][h[~up]] + v[~up] * W[h[~up]])
    w = W[h] / sizes[h]
    w = w / w.sum()
    meta = {"design": "strata", "n_strata": int(H), "per_stratum": per, "stratum_probabilities": W / W.sum(),
            "strata_edges": edges, "tails": used_tails}
    return S, w, h, meta


# ------------------------------------------------------------------------------------------------ Gaussian draws
def _generator(rng: Any) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(0 if rng is None else rng)


def _representation(name: str) -> str:
    rep = _ALIASES.get(str(name).lower(), str(name))
    if rep not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {REPRESENTATIONS}")
    return rep


def _group(Ls: list, mw: np.ndarray, strata_dims: Optional[int]) -> np.ndarray:
    """The stratified directions: the columns of largest mean square (weighted over the members), all of those
    within _GROUP_RTOL of the largest, or the ``strata_dims`` largest."""
    K = Ls[0].shape[1]
    if K == 0:
        return np.zeros(0, int)
    norms = sum(float(w) * np.sum(np.abs(L) ** 2, axis=0) for w, L in zip(mw, Ls))
    top = float(np.max(norms))
    if top <= 0.0:
        return np.zeros(0, int)
    order = np.argsort(-norms, kind="stable")
    if strata_dims is None:
        d = int(np.sum(norms >= (1.0 - _GROUP_RTOL) * top))
    else:
        d = int(strata_dims)
        if not 1 <= d <= int(np.sum(norms > 0)):
            raise ValueError(f"strata_dims must lie in [1, {int(np.sum(norms > 0))}]")
    return np.sort(order[:d])


def _design_noise(K: int, group: np.ndarray, n: int, method: str, rng: np.random.Generator, kappa: float,
                  per_stratum: int, tails: Optional[Sequence[float]]) -> tuple:
    """Standard-normal noise z (n, K) of a design on the radial variable of ``group``: (z, weights, strata, meta)."""
    d = int(group.size)
    if d == 0:                                                    # no noise: every draw is the mean
        return np.zeros((n, K)), np.full(n, 1.0 / n), None, {"design": "iid"}
    if method == "importance":
        from ..ensembles.estimators import GammaIntensityLaw, sample_intensities
        shots = sample_intensities(GammaIntensityLaw(float(d), float(d)), n, "importance", rng=rng, kappa=kappa)
        S, raw = np.asarray(shots.intensities, float), np.asarray(shots.weights, float)
        w, h, meta = raw / raw.sum(), None, {"design": "iid", "kappa": float(kappa), "weight_scale": float(raw.sum())}
    elif method in ("stratified", "log-strata"):
        S, w, h, meta = _strata(_ChiSquareLaw(d), n, method, rng, per_stratum, tails)
    else:
        raise ValueError(f"no design {method!r}")
    g = rng.normal(size=(n, d))
    z = np.empty((n, K))
    z[:, group] = np.sqrt(S)[:, None] * g / np.linalg.norm(g, axis=1, keepdims=True)
    rest = np.setdiff1d(np.arange(K), group)
    if rest.size:
        z[:, rest] = rng.normal(size=(n, rest.size))
    meta.update({"stratified_directions": tuple(int(j) for j in group), "radial_law": ("gamma", 0.5 * d, 2.0)})
    return z, w, h, meta


def _as_gaussian(state: Any) -> Any:
    from ..phasespace.gaussian import GaussianState, from_quadratures
    if isinstance(state, GaussianState):
        return state
    if hasattr(state, "mean") and hasattr(state, "cov"):          # states.GaussianState, MultimodeGaussianState
        return from_quadratures(state.mean, state.cov)
    raise TypeError(f"cannot read {type(state).__name__} as a Gaussian state")


def _phase_space_members(state: Any, nbar: Optional[float], mean_E0: float, omega: Optional[float], n_cycles: float,
                         cep: float, mode_weights: Optional[Sequence[float]]) -> tuple:
    """(members, member weights, field map, label) of a state, a mixture or a driver."""
    from ..ensembles.core import Ensemble
    from .sources import Driver
    if isinstance(state, Ensemble):
        if state.kind != "state":
            raise ValueError("a mixture is an ensembles.Ensemble of kind 'state'")
        members = [_as_gaussian(m) for m in state.members]
        if len({m.n_modes for m in members}) != 1:
            raise ValueError("the members of a mixture must have the same number of modes")
        return members, np.asarray(state.weights, float), members[0].field_map, "mixture"
    if isinstance(state, Driver):
        st = state.phase_space(float(mean_E0), 1.0 if omega is None else float(omega), n_cycles=float(n_cycles),
                               nbar=1e12 if nbar is None else float(nbar), cep=float(cep), mode_weights=mode_weights)
        return [st], np.ones(1), (None if omega is None else st.field_map), type(state).__name__
    st = _as_gaussian(state)
    return [st], np.ones(1), st.field_map, str(getattr(st, "label", ""))


def _factors(members: list, rep: str, gauge: str) -> list:
    """(mean, L) per member, the draw being mean + z @ L.T: real (x, y) of P, W, Q (L from ``GaussianState._factor``,
    as ``GaussianState.sample``), complex (alpha, beta) pairs of the positive-P gauge; L padded to a common K."""
    out = []
    for st in members:
        if rep == "positive-p":
            mean, L = st.positive_p_factor(gauge)
        else:
            if rep == "P" and not st.is_positive("P"):
                raise ValueError(f"{st.label or 'this state'} has no positive P function (a squeezed state): use "
                                 "wigner, husimi or positive-p")
            mean, L = st.mean_real(), st._factor(_CODE[rep])
        out.append((np.asarray(mean), np.asarray(L)))
    K = max(L.shape[1] for _, L in out)
    return [(m, np.pad(L, ((0, 0), (0, K - L.shape[1])))) for m, L in out]


def _assemble(facs: list, rep: str, M: int, z: np.ndarray, J: Optional[np.ndarray]) -> tuple:
    """Points (and positive-P partners) of the noise ``z`` drawn for members ``J``."""
    if J is None:                                                  # one member: the arithmetic of GaussianState.sample
        full = facs[0][0] + z @ facs[0][1].T
    else:
        full = np.empty((z.shape[0], 2 * M), complex if rep == "positive-p" else float)
        for j, (mean, L) in enumerate(facs):
            sel = J == j
            if sel.any():
                full[sel] = mean + z[sel] @ L.T
    if rep == "positive-p":
        return full[:, :M], full[:, M:]
    return full[..., :M] + 1j * full[..., M:], None


def _gh_nodes(n_per_dim: int, K: int) -> tuple:
    """Tensor Gauss-Hermite nodes of K standard normal directions: (z, weights summing to one)."""
    from ..phasespace.gaussian import rule_nodes
    if K == 0:
        return np.zeros((1, 0)), np.ones(1)
    if float(n_per_dim) ** K > _MAX_NODES:
        raise ValueError(f"{n_per_dim}^{K} quadrature nodes exceed {_MAX_NODES}")
    x, w = rule_nodes(int(n_per_dim), "gauss-hermite")
    grids = np.meshgrid(*([x] * K), indexing="ij")
    z = np.stack([g.reshape(-1) for g in grids], axis=1)
    wt = np.ones(z.shape[0])
    for g in np.meshgrid(*([w] * K), indexing="ij"):
        wt = wt * g.reshape(-1)
    return z, wt


def _sample_phase_space(state: Any, rep: str, n: int, method: str, rng: np.random.Generator, gauge: str,
                        dkw: dict, nbar: Optional[float], mean_E0: float, omega: Optional[float], n_cycles: float,
                        cep: float, mode_weights: Optional[Sequence[float]]) -> DriveSamples:
    members, mw, field_map, label = _phase_space_members(state, nbar, mean_E0, omega, n_cycles, cep, mode_weights)
    M = members[0].n_modes
    facs = _factors(members, rep, gauge)
    K = facs[0][1].shape[1]
    meta: dict = {"ordering": ORDERINGS[rep], "vacuum_noise": VACUUM_NOISE[rep], "field_map": field_map, "label": label,
                  "weight_scale": 1.0, "noise_dimensions": int(K)}
    if rep == "positive-p":
        meta["gauge"] = gauge
    meta["state"] = members[0] if len(members) == 1 else members
    noise: Optional[np.ndarray]
    if method == "quadrature":
        pts, conj, wts, xs = [], [], [], []
        for st, wm in zip(members, mw):
            if rep == "positive-p":
                a, b, w, x = st.positive_p_quadrature(int(n), gauge)
            else:
                a, w = st.quadrature(_CODE[rep], int(n))
                b, x = None, None
            pts.append(a)
            conj.append(b)
            wts.append(float(wm) * np.asarray(w, float))
            xs.append(x)
        points = np.concatenate(pts)
        conjugate = np.concatenate(conj) if rep == "positive-p" else None
        weights = np.concatenate(wts)
        weights = weights / weights.sum()
        same = rep == "positive-p" and len({x.shape[1] for x in xs}) == 1
        noise, strata = (np.concatenate(xs) if same else None), None
        meta.update({"design": "quadrature", "nodes_per_dimension": int(n)})
    else:
        J = rng.choice(len(members), size=n, p=mw) if len(members) > 1 else None
        if method == "plain":
            weights, strata = np.full(n, 1.0 / n), None
            meta["design"] = "iid"
            if J is None and rep == "positive-p":                # the draws of the positive-P route, bit for bit
                points, conjugate, noise = members[0].sample_positive_p(n, rng, gauge)
            else:
                noise = rng.normal(size=(n, K))
                points, conjugate = _assemble(facs, rep, M, noise, J)
        else:
            group = _group([L for _, L in facs], mw, dkw["strata_dims"])
            noise, weights, strata, dmeta = _design_noise(K, group, n, method, rng, dkw["kappa"], dkw["per_stratum"],
                                                          dkw["tails"])
            meta.update(dmeta)
            points, conjugate = _assemble(facs, rep, M, noise, J)
        if J is not None:
            meta["member"] = J
    if rep == "positive-p":
        assert conjugate is not None
        intensities = np.sum(conjugate * points, axis=1)
    else:
        intensities = np.sum(np.abs(points) ** 2, axis=1)
    return DriveSamples(rep, method, np.asarray(points, complex), np.asarray(weights, float), intensities,
                        None if conjugate is None else np.asarray(conjugate, complex), strata, noise, meta)


# ------------------------------------------------------------------------------------------------ temporal modes
def _temporal_factor(base: Any, M: int, mode_weights: Optional[Sequence[float]]) -> tuple:
    """(mean, L) of the relative mode coefficients c = mean + z @ L.T of ``ensemble_sampling.sample_mode_coefficients``:
    coherent c = e_0; amplitude-/phase-squeezed c_0 = 1 + s_amp z_1 + i s_ph z_2, s = e^{-+r}/(2 sqrt(nbar)); thermal and
    twin-beam c_k = sqrt(w_k/2)(z_k + i z_{M+k}); degenerate BSV c_k = sqrt(w_k) z_k."""
    from .phase_space import schmidt_weights
    name = getattr(base, "name", "driver")
    w = schmidt_weights(mode_weights, M)
    mean = np.zeros(M, complex)
    if name == "coherent":
        mean[0] = 1.0
        return mean, np.zeros((M, 0), complex)
    if name in ("amplitude-squeezed", "phase-squeezed"):
        r, nb = float(base.r), float(base.nbar)
        sign = -1.0 if name == "amplitude-squeezed" else 1.0
        L = np.zeros((M, 2), complex)
        L[0, 0] = np.exp(sign * r) / (2.0 * np.sqrt(nb))
        L[0, 1] = 1j * np.exp(-sign * r) / (2.0 * np.sqrt(nb))
        mean[0] = 1.0
        return mean, L
    if name == "thermal" or getattr(base, "statistics", "degenerate") == "twin_beam":
        h = np.sqrt(w / 2.0)
        return mean, np.concatenate([np.diag(h), 1j * np.diag(h)], axis=1)
    return mean, np.diag(np.sqrt(w)).astype(complex)


def _sample_temporal(driver: Any, n: int, method: str, rng: np.random.Generator, dkw: dict, mean_E0: float,
                     omega: Optional[float], n_cycles: float, n_modes: Optional[int],
                     mode_weights: Optional[Sequence[float]], envelope: str) -> DriveSamples:
    from .ensemble_sampling import sample_mode_coefficients
    from .sources import Driver, PumpProbeDriver
    if not isinstance(driver, Driver):
        raise TypeError("the temporal-mode representation samples a driver of drivers.sources; for a Gaussian state "
                        "use P, wigner, husimi or positive-p (with its field map)")
    from .sources import temporal_mode_layout
    base: Any = driver.base if isinstance(driver, PumpProbeDriver) else driver
    M, mode_weights = temporal_mode_layout(base, n_modes, mode_weights)   # a fractional mode number needs weights
    heavy = bool(getattr(base, "heavy_tail", False))
    meta: dict = {"ordering": "classical", "vacuum_noise": 0.0, "weight_scale": 1.0, "driver": getattr(base, "name", ""),
                  "statistics": getattr(base, "statistics", None), "mean_E0": float(mean_E0),
                  "omega": None if omega is None else float(omega), "envelope": envelope, "n_modes": M,
                  "t_total": None if omega is None else float(n_cycles) * 2 * np.pi / float(omega),
                  "units": "relative mode coefficients, <sum_k |c_k|^2> = 1"}
    noise: Optional[np.ndarray] = None
    strata: Optional[np.ndarray] = None
    if method == "plain":                                         # the draws of ensemble_sampling, bit for bit
        c = sample_mode_coefficients(base, n, M, rng, stratified=False,
                                     mode_weights=None if mode_weights is None else np.asarray(mode_weights, float))
        weights = np.full(n, 1.0 / n)
        meta["design"] = "iid"
    elif heavy:
        if method not in ("stratified", "log-strata"):
            raise ValueError("the heavy-tailed driver has no Gamma law and no Gaussian noise: plain, stratified or log-strata")
        if not getattr(base, "moments_finite", True):
            raise ValueError(f"{base.name} has a power-law intensity law without a finite mean: it has no waveform "
                             "representation (as ensemble_sampling.sample_mode_coefficients)")
        if M != 1:
            raise ValueError("a heavy-tailed driver is a single temporal mode")
        E, P = base.amplitude_distribution(1.0)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(E))])
        amp, weights, strata, dmeta = _strata(_TableLaw(E, cdf / cdf[-1]), n, method, rng, dkw["per_stratum"], dkw["tails"])
        meta.update(dmeta)
        c = (amp * rng.choice([-1.0, 1.0], size=n))[:, None].astype(complex)
    else:
        mean, L = _temporal_factor(base, M, mode_weights)
        K = L.shape[1]
        if method == "quadrature":
            noise, weights = _gh_nodes(int(n), K)
            meta.update({"design": "quadrature", "nodes_per_dimension": int(n)})
        else:
            group = _group([L], np.ones(1), dkw["strata_dims"])
            noise, weights, strata, dmeta = _design_noise(K, group, n, method, rng, dkw["kappa"], dkw["per_stratum"],
                                                          dkw["tails"])
            meta.update(dmeta)
        c = mean[None, :] + noise @ L.T
    meta["mode_weights"] = None if mode_weights is None else np.asarray(mode_weights, float) / np.sum(mode_weights)
    c = np.asarray(c, complex)
    return DriveSamples("temporal-mode", method, c, np.asarray(weights, float), np.sum(np.abs(c) ** 2, axis=1),
                        None, strata, noise, meta)


# ------------------------------------------------------------------------------------------------ public API
def sample_drive(state: Any, representation: str, n: int, *, method: str = "plain", rng: Any = None,
                 gauge: str = "minimal", kappa: float = 2.0, per_stratum: int = 2, tails: Optional[Sequence[float]] = None,
                 strata_dims: Optional[int] = None, nbar: Optional[float] = None, mean_E0: float = 1.0,
                 omega: Optional[float] = None, n_cycles: float = 8.0, cep: float = 0.0, n_modes: Optional[int] = None,
                 mode_weights: Optional[Sequence[float]] = None, envelope: str = "sin2") -> DriveSamples:
    """``n`` draws of ``state`` in ``representation`` ("P", "husimi", "wigner", "positive-p", "temporal-mode"; also
    "Q", "W", "P+") by ``method`` (plain, stratified, log-strata, importance; quadrature with ``n`` nodes per noise
    direction).  ``rng``: a Generator, a seed, or None (seed 0, as the drivers' samplers).

    Design options: ``gauge`` of the positive-P pairs ("minimal" or "canonical"); ``kappa`` > 1, the scale ratio of the
    importance law (``ensembles.estimators.optimal_kappa`` gives 1 + p/a for <I^p>); ``per_stratum`` points per stratum
    (two or more for a standard error); ``tails`` = (probability of the lowest, of the highest stratum) of log-strata;
    ``strata_dims``, the number of noise directions in the stratified group (default: all of the largest variance).

    Driver options: ``nbar`` photons of a driver put in phase space (default 1e12); ``mean_E0`` (a.u.), ``omega``
    (a.u.; without it the draws carry no waveform), ``n_cycles``, ``cep``; ``n_modes``, ``mode_weights`` (Schmidt
    weights) and ``envelope`` of the temporal modes.  Returns a :class:`DriveSamples`."""
    rep = _representation(representation)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    n = int(n)
    if n < 1:
        raise ValueError("n must be positive")
    if method == "importance" and not float(kappa) > 1.0:
        raise ValueError("kappa must exceed 1 (a heavier tail than the target)")
    if rep == "positive-p" and gauge not in ("minimal", "canonical"):
        raise ValueError("gauge must be 'minimal' or 'canonical'")
    gen = _generator(rng)
    dkw = {"kappa": float(kappa), "per_stratum": int(per_stratum), "tails": tails, "strata_dims": strata_dims}
    if rep == "temporal-mode":
        return _sample_temporal(state, n, method, gen, dkw, mean_E0, omega, n_cycles, n_modes, mode_weights, envelope)
    return _sample_phase_space(state, rep, n, method, gen, gauge, dkw, nbar, mean_E0, omega, n_cycles, cep, mode_weights)


def _evaluate(samples: DriveSamples, f: Any) -> tuple:
    """Per-draw values of ``f`` (a callable of the points, or of the pair for positive-P; or an array) as (n, k), and
    the trailing shape."""
    if callable(f):
        out = f(samples.points, samples.conjugate) if samples.representation == "positive-p" else f(samples.points)
    else:
        out = f
    arr = np.asarray(out)
    if arr.ndim == 0 or arr.shape[0] != samples.n:
        raise ValueError(f"the observable must give one value (or row) per draw: {samples.n} rows")
    return arr.reshape(samples.n, -1), arr.shape[1:]


def _point(X: np.ndarray, G: Optional[np.ndarray], Gm: Optional[np.ndarray], w: np.ndarray) -> tuple:
    """The weighted mean of the columns of X, with the control variate G of mean Gm when given: (value, cv dict)."""
    if G is None or Gm is None:
        return (w @ X) / np.sum(w), None
    from ..ensembles.estimators import control_variate
    cv = control_variate(X, G, Gm, weights=w)
    return np.asarray(cv["estimate"], float), cv


def _groups(n: int, strata: Optional[np.ndarray]) -> tuple:
    """(order, starts, counts): the draws sorted by stratum (one group for independent draws)."""
    if strata is None:
        return np.arange(n), np.zeros(1, int), np.array([n])
    s = np.asarray(strata, int)
    order = np.argsort(s, kind="stable")
    so = s[order]
    starts = np.flatnonzero(np.concatenate([[True], so[1:] != so[:-1]]))
    return order, starts, np.diff(np.concatenate([starts, [n]]))


def _standard_error(X: np.ndarray, w: np.ndarray, strata: Optional[np.ndarray]) -> np.ndarray:
    """sqrt(sum_h n_h/(n_h - 1) sum_{i in h} w_i^2 (x_i - xbar_h)^2) per column (one stratum for independent draws)."""
    n, k = X.shape
    order, starts, cnt = _groups(n, strata)
    if np.any(cnt < 2):
        return np.full(k, np.nan)
    Xo, wo = X[order], w[order]
    Wh = np.add.reduceat(wo, starts)
    mh = np.add.reduceat(wo[:, None] * Xo, starts, axis=0) / np.where(Wh > 0, Wh, 1.0)[:, None]
    vh = np.add.reduceat((wo**2)[:, None] * (Xo - np.repeat(mh, cnt, axis=0)) ** 2, starts, axis=0)
    return np.sqrt(np.sum((cnt / (cnt - 1))[:, None] * vh, axis=0))


def _replica_weights(n: int, w: np.ndarray, strata: Optional[np.ndarray], n_rep: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap weights (n_rep, n), each row summing to one: multinomial counts of n draws times w (independent
    designs), or counts of n_h - 1 draws in each stratum times W_h/(n_h - 1) (Rao and Wu 1988)."""
    order, starts, cnt = _groups(n, strata)
    rows = np.arange(n_rep)[:, None] * n
    if strata is None:
        idx = rng.integers(0, n, size=(n_rep, n))
        counts = np.bincount((idx + rows).ravel(), minlength=n_rep * n).reshape(n_rep, n)
        om = counts * w[None, :]
    else:
        Wh = np.add.reduceat(w[order], starts)
        sd = np.repeat(np.arange(cnt.size), cnt - 1)                      # the stratum of each draw
        idx = order[starts[sd][None, :] + (rng.random((n_rep, sd.size)) * cnt[sd][None, :]).astype(int)]
        counts = np.bincount((idx + rows).ravel(), minlength=n_rep * n).reshape(n_rep, n)
        per = np.empty(n)
        per[order] = np.repeat(Wh / (cnt - 1), cnt)
        om = counts * per[None, :]
    return om / om.sum(axis=1, keepdims=True)


def _bootstrap_se(X: np.ndarray, G: Optional[np.ndarray], Gm: Optional[np.ndarray], w: np.ndarray,
                  strata: Optional[np.ndarray], n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """The standard deviation of ``n_boot`` replicas of the estimate (the control variate refitted in each replica by
    the weighted moments of ``control_variate``)."""
    n, k = X.shape
    if strata is not None and np.any(_groups(n, strata)[2] < 2):
        return np.full(k, np.nan)
    reps = []
    chunk = int(max(1, min(256, 2_000_000 // n)))                          # chunks keep the weight matrix small
    for lo in range(0, int(n_boot), chunk):
        om = _replica_weights(n, w, strata, min(chunk, int(n_boot) - lo), rng)
        fm = om @ X
        if G is None or Gm is None:
            reps.append(fm)
            continue
        gm, fg, gg = om @ G, om @ (X * G), om @ (G * G)
        var_g = gg - gm**2
        beta = np.where(var_g > 0, (fg - fm * gm) / np.where(var_g > 0, var_g, 1.0), 0.0)
        reps.append(fm - beta * (gm - Gm[None, :]))
    return np.asarray(np.concatenate(reps).std(axis=0, ddof=1), float)


def estimate(samples: DriveSamples, f: Union[Callable[..., Any], np.ndarray], *, control: Optional[tuple] = None,
             n_boot: int = 0, rng: Any = None) -> DriveEstimate:
    """The weighted mean of the observable ``f`` over ``samples`` with its standard error (module docstring).

    ``f``: an array of one value (or row) per draw, or a callable of the points (of the pair (alpha, beta) for
    positive-P); real or complex.  ``control``: (g, g_mean), a real control of the same kinds with its exact mean, used
    through ``ensembles.estimators.control_variate``.  ``n_boot`` > 0: the bootstrap standard error (``rng`` for its
    draws, default seed 0) instead of the analytic one.  Returns a :class:`DriveEstimate`."""
    x, shape = _evaluate(samples, f)
    w = np.asarray(samples.weights, float)
    cplx = bool(np.iscomplexobj(x))
    X = np.concatenate([x.real, x.imag], axis=1) if cplx else np.asarray(x, float)
    G = Gm = None
    if control is not None:
        g_obs, g_mean = control
        gx, _ = _evaluate(samples, g_obs)
        if np.iscomplexobj(gx):
            if np.any(np.imag(gx) != 0):
                raise ValueError("the control variate must be real")
            gx = np.real(gx)
        gx = np.asarray(gx, float)
        if gx.shape[1] not in (1, x.shape[1]):
            raise ValueError("the control must have one column or as many as the observable")
        gx = np.broadcast_to(gx, x.shape)
        gm = np.broadcast_to(np.asarray(g_mean, float).reshape(-1), (x.shape[1],))
        G = np.concatenate([gx, gx], axis=1) if cplx else np.array(gx)
        Gm = np.concatenate([gm, gm]) if cplx else np.array(gm)
    value, cv = _point(X, G, Gm, w)
    meta: dict = {"design": samples.design, "ordering": samples.ordering, "n": samples.n,
                  "representation": samples.representation}
    if samples.design == "quadrature":
        se, how = np.full(X.shape[1], np.nan), "none"
    elif int(n_boot) > 0:
        se, how = _bootstrap_se(X, G, Gm, w, samples.strata, int(n_boot), _generator(rng)), "bootstrap"
        meta["n_boot"] = int(n_boot)
    else:
        resid = X if cv is None else X - np.asarray(cv["beta"], float)[None, :] * G
        se, how = _standard_error(resid, w, samples.strata), "analytic"
    if cv is not None:
        meta["control"] = {"beta": cv["beta"], "rho": cv["rho"], "variance_reduction": cv["variance_reduction"]}
    k = x.shape[1]
    if cplx:
        val = value[:k] + 1j * value[k:]
        se_re, se_im = se[:k], se[k:]
    else:
        val, se_re, se_im = value, se, np.zeros(k)
    total = np.sqrt(se_re**2 + se_im**2)

    def shaped(a: np.ndarray) -> Any:
        return a.reshape(shape) if shape else a.reshape(-1)[0]
    meta.update({"standard_error_real": shaped(np.asarray(se_re)), "standard_error_imag": shaped(np.asarray(se_im))})
    return DriveEstimate(shaped(np.asarray(val)), shaped(total), how, float(1.0 / np.sum(w**2)), meta)


def _ordered_monomial(a: np.ndarray, p: int, q: int, sigma: float) -> np.ndarray:
    """sum_j (-sigma)^j j! C(p, j) C(q, j) a^*^(p-j) a^(q-j): the normally ordered value of a^*^p a^q under a
    representation whose vacuum noise has E[delta^* delta] = sigma."""
    out = np.zeros(a.shape, complex)
    ac = np.conj(a)
    for j in range(min(p, q) + 1):
        out = out + (-sigma) ** j * factorial(j) * comb(p, j) * comb(q, j) * ac ** (p - j) * a ** (q - j)
    return out


def normal_order_values(samples: DriveSamples, p: Union[int, Sequence[int]], q: Union[int, Sequence[int]], *,
                        mode: int = 0) -> np.ndarray:
    """Per-draw values whose weighted mean is <a^dag^p a^q>: beta^p alpha^q for positive-P pairs, the monomial with the
    ordering correction of the module docstring for W and Q, the monomial itself for P and temporal-mode (classical).
    ``p``, ``q``: powers of mode ``mode``, or one power per mode (a multimode monomial)."""
    M = samples.n_modes
    if np.ndim(p) == 0 and np.ndim(q) == 0:
        P, Q = np.zeros(M, int), np.zeros(M, int)
        P[int(mode)], Q[int(mode)] = np.asarray(p, int), np.asarray(q, int)
    else:
        P, Q = np.asarray(p, int).reshape(-1), np.asarray(q, int).reshape(-1)
        if P.size != M or Q.size != M:
            raise ValueError(f"one power of a^dag and of a per mode ({M} modes)")
    if np.any(P < 0) or np.any(Q < 0):
        raise ValueError("powers must be non-negative")
    a = samples.points
    vals = np.ones(samples.n, complex)
    for k in range(M):
        if P[k] == 0 and Q[k] == 0:
            continue
        if samples.representation == "positive-p":
            assert samples.conjugate is not None
            vals = vals * samples.conjugate[:, k] ** int(P[k]) * a[:, k] ** int(Q[k])
        else:
            vals = vals * _ordered_monomial(a[:, k], int(P[k]), int(Q[k]), VACUUM_NOISE[samples.representation])
    return vals


def normal_order_moment(samples: DriveSamples, p: Union[int, Sequence[int]], q: Union[int, Sequence[int]], *,
                        mode: int = 0, n_boot: int = 0, rng: Any = None) -> DriveEstimate:
    """<a^dag^p a^q> (photon units; relative units for temporal-mode) from any representation, with the ordering
    corrections of the Wigner and Husimi functions applied exactly (:func:`normal_order_values`), and its standard error
    (:func:`estimate`). The estimate's ``meta["moment"]`` records which moment it is (``p``, ``q``, ``mode`` and the
    ordering "normal"), beside ``meta["ordering"]``, the ordering of the draws."""
    est = estimate(samples, normal_order_values(samples, p, q, mode=mode), n_boot=n_boot, rng=rng)
    est.meta["moment"] = {"p": p if np.ndim(p) else int(p), "q": q if np.ndim(q) else int(q), "mode": int(mode),
                          "ordering": "normal"}
    return est
