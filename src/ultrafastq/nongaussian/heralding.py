# SPDX-License-Identifier: MIT
"""Heralding: states conditioned on a measurement of another mode.

* :func:`herald_click`: the signal of a two-mode Gaussian state conditioned on an idler click, a signed
  linear combination of two Gaussians (the unconditioned signal minus the signal conditioned on idler vacuum).
* :func:`condition_mixture`: the harmonic mixture of ``theory.harmonic_state`` (or any
  sum of Gaussians over several modes) conditioned on a measurement of one of its modes: a photon count (``"pnr"``,
  with the detector's efficiency and response matrix), a click (``"click"``) or a quadrature (``"homodyne"``,
  with efficiency and excess noise).  The conditioning is linear in the Wigner function, so it is applied component
  by component and is exact for the state the mixture represents: a Gaussian component conditioned on a photon count
  n is one polynomial x Gaussian component of degree 2n (``nongaussian.polynomial``), conditioned on a quadrature it
  stays Gaussian (the Schur complement), conditioned on a click it is the marginal minus the vacuum-conditioned part.
  A count on a mode in a product with the rest reweights the components by their photon-number probabilities, which
  are evaluated without Fock polynomials at any count; a count on a correlated mode leaves the polynomial component,
  whose monomial coefficients hold counts up to ``polynomial.FOCK_DEGREE_LIMIT`` (16) and are refused above.
* :func:`condition_on_driver`: the harmonic mixture conditioned on a measurement of the driver (a photon count, an
  energy with a resolution, or a quadrature).  The mixture's components are the driver's phase-space samples; the
  measurement reweights them by its likelihood for each sample.  For the P decomposition the samples are coherent
  states and the likelihood is exact (coherent, thermal and twin-beam drivers); for W or Q samples of a bright driver
  the likelihood of the coherent state at the sample is used, an approximation of relative order 1/|alpha|^2 that the
  result reports.

Probabilities follow Tr(rho sigma) = 2 pi int W_rho W_sigma (vacuum variance 1/2); the Fock state |n> has
W_n = (-1)^n L_n(2|z|^2) N(z; 0, 1/2) (``PolyGaussianState.fock``)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .states import SumOfGaussians, _Component


def _vacuum_overlap(mean: np.ndarray, cov: np.ndarray) -> float:
    """P(no photon) = <0|rho|0> of a Gaussian state (any number of modes)."""
    n = cov.shape[0] // 2
    A = np.asarray(cov, float) + 0.5 * np.eye(2 * n)
    return float(np.exp(-0.5 * mean @ np.linalg.solve(A, mean)) / np.sqrt(np.linalg.det(A)))


def herald_click(state, signal: Sequence[int], idler: Sequence[int], *, efficiency: float = 1.0) -> dict:
    """Signal state conditioned on a click (one or more photons) in the idler modes of a Gaussian state.

    P_click = 1 − P₀ with P₀ the idler's vacuum probability; the conditional signal state is
    [ρ_s − P₀ ρ_s|vac] / (1 − P₀), where ρ_s|vac is the Gaussian conditioning on the vacuum projection of the idler
    (a Gaussian measurement of covariance ½I).  Detector efficiency acts as a loss on the idler before the click.
    """
    from ..gaussian_multimode import MultimodeGaussianState
    st = state if isinstance(state, MultimodeGaussianState) else MultimodeGaussianState(state.mean, state.cov)
    if efficiency < 1.0:
        etas = [1.0] * st.n_modes
        for k in idler:
            etas[k] = float(efficiency)
        st = st.loss(etas)
    mean, cov = np.asarray(st.mean, float), np.asarray(st.cov, float)
    s_idx = [q for m in signal for q in (2 * m, 2 * m + 1)]
    i_idx = [q for m in idler for q in (2 * m, 2 * m + 1)]
    mu_s, mu_i = mean[s_idx], mean[i_idx]
    S_ss, S_si, S_ii = cov[np.ix_(s_idx, s_idx)], cov[np.ix_(s_idx, i_idx)], cov[np.ix_(i_idx, i_idx)]
    p0 = _vacuum_overlap(mu_i, S_ii)
    A = S_ii + 0.5 * np.eye(len(i_idx))
    gain = S_si @ np.linalg.inv(A)
    mu_vac = mu_s - gain @ mu_i
    S_vac = S_ss - gain @ S_si.T
    p_click = 1.0 - p0
    if p_click <= 1e-15:
        raise ValueError("the idler never clicks: no heralded state")
    if len(s_idx) != 2:
        raise NotImplementedError("the sum-of-Gaussians type holds one signal mode; reduce first")
    origin = mu_s.copy()
    comps = [_Component(1.0 / p_click, mu_s - origin, S_ss), _Component(-p0 / p_click, mu_vac - origin, S_vac)]
    heralded = SumOfGaussians(comps, origin=origin)
    return {"state": heralded, "herald_probability": float(p_click), "vacuum_probability": float(p0),
            "unconditioned": MultimodeGaussianState(mu_s, S_ss), "conditioned_on_vacuum": MultimodeGaussianState(mu_vac, S_vac)}


def heralded_tmsv_reference(r: float) -> dict:
    """Closed form for a two-mode squeezed vacuum heralded by an ideal click: the signal is the thermal mixture with
    the vacuum removed, Σ_{n≥1} (1 − t²) t^{2n} |n><n| / t², t = tanh r: mean photon number cosh²r, W(0) = Σ p_n (−1)^n / π."""
    t2 = np.tanh(float(r)) ** 2
    n = np.arange(1, 400)
    p = (1 - t2) * t2**n / t2
    p = p / p.sum()
    return {"mean_photon_number": float(np.cosh(r) ** 2), "wigner_origin": float(np.sum(p * (-1.0) ** n) / np.pi),
            "herald_probability": float(1 - (1 - t2)), "populations": p}


# ------------------------------------------------------------------------------------------- conditioning of mixtures

_V = 0.5 * np.eye(2)


def _idx(mode: int) -> list:
    return [2 * mode, 2 * mode + 1]


def _lossy(mean: np.ndarray, cov: np.ndarray, mode: int, eta: float) -> tuple:
    """A pure-loss channel of transmission ``eta`` on ``mode`` of a Gaussian (mean, cov) in interleaved quadratures."""
    if eta >= 1.0:
        return mean, cov
    if not 0.0 < eta <= 1.0:
        raise ValueError("the efficiency must lie in (0, 1]")
    g = np.ones(mean.size)
    g[_idx(mode)] = np.sqrt(eta)
    cov2 = cov * np.outer(g, g)
    i = _idx(mode)
    cov2[np.ix_(i, i)] += (1.0 - eta) * _V
    return mean * g, cov2


def _fock_q(n: int) -> np.ndarray:
    from .polynomial import PolyGaussianState, _trim
    return _trim(PolyGaussianState.fock(int(n)).components[0].q)


def _pnr_kept_component(mu: np.ndarray, S: np.ndarray, q: np.ndarray, c: complex):
    """2 pi int c N(z; mu, S) q(z_m) N(z_m; 0, 1/2) dz_m for z = (z_k, z_m) (the kept mode first; mu complex (4,), S real
    (4, 4)): one polynomial x Gaussian component in z_k."""
    from .polynomial import PolyComponent, _smooth, _subst
    mk, mm = mu[:2], mu[2:]
    Skk, Skm, Smm = S[:2, :2], S[:2, 2:], S[2:, 2:]
    Skk_inv = np.linalg.inv(Skk)
    Gm = Skm.T @ Skk_inv                                   # E[z_m | z_k] = mm + Gm (z_k - mk)
    Sc = Smm - Gm @ Skm
    Sc = 0.5 * (Sc + Sc.T)
    Sp = np.linalg.inv(np.linalg.inv(Sc) + np.linalg.inv(_V))
    K = Sp @ np.linalg.inv(Sc)
    g0 = mm - Gm @ mk
    Wi = np.linalg.inv(Sc + _V)
    P1 = Skk_inv + Gm.T @ Wi @ Gm
    h = Skk_inv @ mk - Gm.T @ Wi @ g0
    A_new = np.linalg.inv(P1)
    A_new = 0.5 * (A_new + A_new.T)
    mu_new = A_new @ h
    const = (np.exp(-0.5 * (mk @ Skk_inv @ mk + g0 @ Wi @ g0 - h @ A_new @ h))
             * np.sqrt(np.linalg.det(A_new) / (np.linalg.det(Skk) * np.linalg.det(2 * np.pi * (Sc + _V)))))
    qz = _subst(_smooth(q, 0.5 * (Sp + Sp.T)), K @ Gm, K @ g0)
    return PolyComponent(complex(c * 2 * np.pi * const), np.asarray(mu_new, complex), A_new, qz)


def _pnr_marginal(mm: np.ndarray, Smm: np.ndarray, k_max: int) -> tuple:
    """(<k| A |k> for k = 0..k_max, the absolute rounding error) of the single-mode Gaussian component N(z; mm, Smm)
    (complex mean for a cross term): the probabilities of the counts, from the characteristic function of the photon
    number (``polynomial.fock_diagonal``) at any count and displacement; a coherent component gives its Poisson law
    in closed form."""
    from .polynomial import PolyComponent, fock_diagonal
    cp = PolyComponent(1.0, np.asarray(mm, complex), 0.5 * (np.asarray(Smm, float) + np.asarray(Smm, float).T))
    pk, rounding = fock_diagonal([cp], np.zeros(2), int(k_max))
    return (pk if np.any(np.imag(mm) != 0) else np.real(pk).astype(complex)), rounding  # a real mean: Hermitian


def _components(state) -> tuple:
    """(weights, means, covs, orders, kind) of a HarmonicMixture or a MultimodeLCoG."""
    from ..theory.harmonic_state import HarmonicMixture
    from .multimode_lcog import MultimodeLCoG
    if isinstance(state, HarmonicMixture):
        return (np.asarray(state.weights, complex), np.asarray(state.means, complex), np.asarray(state.covs, float),
                tuple(state.orders), "mixture")
    if isinstance(state, MultimodeLCoG):
        w = np.array([cp.c for cp in state.components], complex)
        mu = np.stack([np.asarray(cp.mu, complex) for cp in state.components])
        S = np.stack([np.asarray(cp.sigma, float) for cp in state.components])
        return w, mu, S, tuple(range(state.n_modes)), "lcog"
    raise TypeError("condition_mixture takes a theory.harmonic_state.HarmonicMixture or a nongaussian.MultimodeLCoG")


def _rebuild(kind: str, orders: tuple, w: np.ndarray, mu: np.ndarray, S: np.ndarray, meta: dict):
    from ..theory.harmonic_state import HarmonicMixture
    from .multimode_lcog import MultimodeLCoG, _MComponent
    if kind == "mixture" and np.allclose(np.imag(w), 0.0) and np.allclose(np.imag(mu), 0.0) and np.all(np.real(w) >= -1e-15):
        return HarmonicMixture(tuple(orders), np.real(w), np.real(mu), S, meta)
    return MultimodeLCoG([_MComponent(complex(a), np.asarray(m, complex), np.asarray(s, float)) for a, m, s in zip(w, mu, S)],
                         len(orders))


def condition_mixture(state, measured: int, kind: str = "pnr", outcome=1, *, efficiency: float = 1.0,
                      response: Optional[np.ndarray] = None, excess_noise: float = 0.0, angle: float = 0.0,
                      mode_overlap: float = 1.0) -> dict:
    """``state`` (a :class:`~ultrafastq.theory.harmonic_state.HarmonicMixture` or a
    :class:`~ultrafastq.nongaussian.MultimodeLCoG`) conditioned on a measurement of its mode ``measured`` (an index into
    its modes).  The measured mode passes a loss of transmission ``efficiency`` first.

    * ``kind="pnr"``, ``outcome`` = the count n: each component's conditional is one polynomial x Gaussian component of
      degree 2n.  When no component correlates the measured mode with the rest (product components, as in the P
      decomposition) the components stay Gaussian and are reweighted by their probabilities of the count, at any
      count (a mixture of the same type); otherwise, with one mode left, the state is a
      :class:`~ultrafastq.nongaussian.PolyGaussianState` for counts up to ``polynomial.FOCK_DEGREE_LIMIT``
      (``ValueError`` above: the monomial coefficients of the degree-2n polynomial cancel), and with several
      ``NotImplementedError`` (marginalize to two modes first).  ``response`` (a column-
      stochastic matrix R[observed, true], e.g. from ``detectors``) maps true counts to recorded ones: the state given
      the recorded count n is sum_k R[n, k] times the state given k.
    * ``kind="click"``: the on/off detector (I - |0><0|): the marginal minus the vacuum-conditioned part, a signed sum
      of Gaussians (a ``PolyGaussianState`` of degree 0 for one mode left, a ``MultimodeLCoG`` otherwise).
    * ``kind="homodyne"``, ``outcome`` = the quadrature x_theta = x cos(angle) + p sin(angle): each component stays
      Gaussian (the Schur complement) and is reweighted by its density at the outcome; ``excess_noise`` is the
      detector's added noise in units of the vacuum variance, and a local oscillator of amplitude overlap
      ``mode_overlap`` with the mode is a loss ``mode_overlap**2`` (as ``povm.from_homodyne``).  The probability
      returned is then a density.

    Returns ``{"state", "probability", "weights", "kind", "outcome", "measured", "kept"}``; ``weights`` are the
    components' posterior weights (summing to one)."""
    w, mu, S, orders, skind = _components(state)
    nq = len(orders)
    if not 0 <= measured < nq:
        raise ValueError(f"measured must index one of the {nq} modes")
    lam_min = min(float(np.linalg.eigvalsh(0.5 * (c + c.T)).min()) for c in S)
    if lam_min < -1e-12:
        raise ValueError("a component's covariance is not positive (the Q decomposition's local correction, or a "
                         "failed linearization): such a mixture carries the state's moments, not its Wigner function, "
                         "and cannot be conditioned; use the P or the W decomposition")
    kept = [m for m in range(nq) if m != measured]
    if not kept:
        raise ValueError("nothing is left after measuring the only mode")
    if kind == "homodyne" and not 0.0 < mode_overlap <= 1.0:
        raise ValueError("mode_overlap lies in (0, 1]")
    eff = float(efficiency) * (float(mode_overlap) ** 2 if kind == "homodyne" else 1.0)
    lossy = [_lossy(mu[s], S[s], measured, eff) for s in range(len(w))]
    mu = np.stack([a for a, _ in lossy])
    S = np.stack([b for _, b in lossy])
    im = _idx(measured)
    ik = [q for m in kept for q in _idx(m)]
    orders_k = tuple(orders[m] for m in kept)
    meta = {"conditioned_on": {"kind": kind, "outcome": outcome, "mode": orders[measured], "efficiency": float(efficiency)}}

    if kind == "homodyne":
        x = float(outcome)
        u = np.zeros(2 * nq)
        u[im] = [np.cos(angle), np.sin(angle)]
        dens = np.zeros(len(w), complex)
        mu_k = np.zeros((len(w), len(ik)), complex)
        S_k = np.zeros((len(w), len(ik), len(ik)))
        for s in range(len(w)):
            # the loss is already applied: X = u.z + excess noise
            mX = u @ mu[s]
            vX = u @ S[s] @ u + 0.5 * float(excess_noise)
            C = S[s][ik, :] @ u
            dens[s] = np.exp(-0.5 * (x - mX) ** 2 / vX) / np.sqrt(2 * np.pi * vX)
            mu_k[s] = mu[s][ik] + C * (x - mX) / vX
            S_k[s] = S[s][np.ix_(ik, ik)] - np.outer(C, C) / vX
        joint = w * dens
        p = complex(np.sum(joint))
        post = joint / p
        st = _rebuild(skind, orders_k, post, mu_k, S_k, meta)
        return {"state": st, "probability": float(np.real(p)), "weights": post, "kind": kind, "outcome": x,
                "measured": orders[measured], "kept": orders_k}

    if kind == "click":
        from .multimode_lcog import MultimodeLCoG, _MComponent
        terms_w, terms_mu, terms_S = [], [], []
        p0_tot = 0j
        for s in range(len(w)):
            mm, Smm = mu[s][im], S[s][np.ix_(im, im)]
            A = Smm + _V
            p0 = np.exp(-0.5 * mm @ np.linalg.solve(A, mm)) / np.sqrt(np.linalg.det(A))
            gain = S[s][np.ix_(ik, im)] @ np.linalg.inv(A)
            mu_vac = mu[s][ik] - gain @ mm
            S_vac = S[s][np.ix_(ik, ik)] - gain @ S[s][np.ix_(ik, im)].T
            terms_w += [w[s], -w[s] * p0]
            terms_mu += [mu[s][ik], mu_vac]
            terms_S += [S[s][np.ix_(ik, ik)], S_vac]
            p0_tot += w[s] * p0
        p = complex(np.sum(w) - p0_tot)
        if abs(p) <= 1e-15:
            raise ValueError("the detector never clicks: no heralded state")
        tw = np.asarray(terms_w, complex) / p
        if len(kept) == 1:
            from .polynomial import PolyComponent, PolyGaussianState
            comps = [PolyComponent(complex(a), np.asarray(m, complex), np.asarray(c, float)) for a, m, c in zip(tw, terms_mu, terms_S)]
            st = PolyGaussianState(comps)
        else:
            st = MultimodeLCoG([_MComponent(complex(a), np.asarray(m, complex), np.asarray(c, float))
                                for a, m, c in zip(tw, terms_mu, terms_S)], len(kept))
        return {"state": st, "probability": float(np.real(p)), "weights": tw, "kind": kind, "outcome": "click",
                "measured": orders[measured], "kept": orders_k}

    if kind != "pnr":
        raise ValueError("kind must be 'pnr', 'click' or 'homodyne'")
    n_obs = int(outcome)
    if n_obs < 0:
        raise ValueError("a photon count is not negative")
    if response is None:
        mix_k = {n_obs: 1.0}
    else:
        R = np.asarray(response, float)
        if n_obs >= R.shape[0]:
            raise ValueError("the response matrix has no row for this count")
        mix_k = {k: float(R[n_obs, k]) for k in range(R.shape[1]) if R[n_obs, k] > 0}
    product = all(np.allclose(S[s][np.ix_(ik, im)], 0.0, atol=1e-14) for s in range(len(w)))
    if len(kept) == 1 and not product:
        from .polynomial import FOCK_DEGREE_LIMIT, PolyGaussianState, _expect
        if max(mix_k) > FOCK_DEGREE_LIMIT:
            raise ValueError(f"a count of {max(mix_k)} on a mode correlated with the kept one leaves a polynomial component "
                             f"of degree {2 * max(mix_k)}, whose monomial coefficients cancel beyond double precision: "
                             f"counts up to {FOCK_DEGREE_LIMIT} are held (a response matrix must vanish above)")
        qs = {k: _fock_q(k) for k in mix_k}
        comps, probs = [], np.zeros(len(w), complex)
        order = ik + im
        for s in range(len(w)):
            m4, S4 = mu[s][order], S[s][np.ix_(order, order)]
            for k, rk in mix_k.items():
                cp = _pnr_kept_component(m4, S4, qs[k], w[s] * rk)
                comps.append(cp)
                probs[s] += cp.c * _expect(cp.q, cp.mu, cp.sigma)
        ptot = float(np.real(np.sum(probs)))
        if ptot <= 1e-300:
            raise ValueError(f"the count {n_obs} has zero probability")
        st = PolyGaussianState(comps).normalized()
        return {"state": st, "probability": ptot, "weights": probs / np.sum(probs), "kind": kind, "outcome": n_obs,
                "measured": orders[measured], "kept": orders_k}
    if not product:
        raise NotImplementedError("a photon count on a mode correlated with several remaining modes needs multimode "
                                  "polynomial components: keep one mode (marginalize the others first)")
    k_top = max(mix_k)
    lik = np.zeros(len(w), complex)
    resolution = 0.0
    for s in range(len(w)):
        pk, rounding = _pnr_marginal(mu[s][im], S[s][np.ix_(im, im)], k_top)
        lik[s] = sum(rk * pk[k] for k, rk in mix_k.items())
        resolution += abs(w[s]) * rounding * sum(mix_k.values())
    joint = w * lik
    p = complex(np.sum(joint))
    if abs(p) <= 1e-300:
        raise ValueError(f"the count {n_obs} has zero probability")
    if abs(p) < 1e3 * resolution:
        raise ValueError(f"the count {n_obs} has a probability of {abs(p):.1e}, which the Fourier evaluation of the "
                         f"photon-number law (absolute accuracy {resolution:.1e}) does not resolve to three digits")
    post = joint / p
    st = _rebuild(skind, orders_k, post, mu[:, ik], S[:, ik][:, :, ik], meta)
    return {"state": st, "probability": float(np.real(p)), "weights": post, "kind": kind, "outcome": n_obs,
            "measured": orders[measured], "kept": orders_k}


def marginalize(state, keep: Sequence[int]):
    """The reduced state of the modes ``keep`` (indices into the modes) of a HarmonicMixture or MultimodeLCoG: the
    marginal of every component (exact)."""
    w, mu, S, orders, skind = _components(state)
    ik = [q for m in keep for q in _idx(m)]
    return _rebuild(skind, tuple(orders[m] for m in keep), w, mu[:, ik], S[:, ik][:, :, ik],
                    dict(getattr(state, "meta", {}) or {}))


def coherent_likelihood(alpha: np.ndarray, kind: str, outcome, *, efficiency: float = 1.0, angle: float = 0.0,
                        excess_noise: float = 0.0, resolution: float = 0.0,
                        response: Optional[np.ndarray] = None) -> np.ndarray:
    """The probability (density) of a driver measurement for coherent states |alpha> (array): ``"pnr"`` (Poisson of
    mean efficiency |alpha|^2, through ``response`` when given), ``"energy"`` (a photon number measured with relative
    ``resolution``: the Poisson count as a Gaussian of variance eta|alpha|^2 + (resolution x outcome)^2) and
    ``"homodyne"`` (x_theta of mean sqrt(2 eta) Re(alpha e^{-i angle}), variance (1 + excess_noise)/2)."""
    a = np.asarray(alpha, complex)
    lam = float(efficiency) * np.abs(a) ** 2
    if kind == "pnr":
        from scipy.stats import poisson
        n = int(outcome)
        if response is None:
            return poisson.pmf(n, lam)
        R = np.asarray(response, float)
        return sum(R[n, k] * poisson.pmf(k, lam) for k in range(R.shape[1]) if R[n, k] > 0)
    if kind == "energy":
        E = float(outcome)
        var = lam + (float(resolution) * E) ** 2
        return np.exp(-0.5 * (E - lam) ** 2 / var) / np.sqrt(2 * np.pi * var)
    if kind == "homodyne":
        m = np.sqrt(2.0 * float(efficiency)) * np.real(a * np.exp(-1j * float(angle)))
        v = 0.5 * (1.0 + float(excess_noise))
        return np.exp(-0.5 * (float(outcome) - m) ** 2 / v) / np.sqrt(2 * np.pi * v)
    raise ValueError("kind must be 'pnr', 'energy' or 'homodyne'")


def condition_on_driver(G, state, kind: str = "pnr", outcome=0, *, driver_mode: int = 0, decomposition: str = "P",
                        n: int = 256, method: str = "stratified", n_per_dim: int = 16, rng=None, efficiency: float = 1.0,
                        angle: float = 0.0, excess_noise: float = 0.0, resolution: float = 0.0,
                        response: Optional[np.ndarray] = None, **mixture_kw) -> dict:
    """The harmonic mixture of ``G`` driven by ``state`` (as ``theory.harmonic_state.harmonic_mixture``) conditioned
    on a measurement of the driver's mode ``driver_mode`` (:func:`coherent_likelihood` gives the kinds).  The driver
    samples are reweighted by the measurement's likelihood; exact for the P decomposition (coherent samples, at first
    order in the electron-harmonic coupling, where the driver is not depleted).  For W or Q samples the coherent
    likelihood at the sample is an approximation; ``meta["likelihood_relative_error"]`` is the largest 1/|alpha|^2 of
    the samples that carry 99 % of the posterior weight."""
    from ..theory.expansion import _points
    from ..theory.harmonic_state import harmonic_mixture
    rng = np.random.default_rng(0) if rng is None else rng
    if decomposition == "P" and not state.is_positive("P"):
        raise ValueError("this driver has no positive P function: use decomposition='W' or 'Q' for a bright driver")
    pts, w = _points(state, decomposition, method, n, rng, int(n_per_dim))
    pts = np.asarray(pts, complex).reshape(len(pts), -1)
    lik = coherent_likelihood(pts[:, driver_mode], kind, outcome, efficiency=efficiency, angle=angle,
                              excess_noise=excess_noise, resolution=resolution, response=response)
    joint = np.asarray(w, float) * np.asarray(lik, float)
    p = float(np.sum(joint))
    if p <= 0:
        raise ValueError("the outcome has zero probability for every driver sample")
    post = joint / p
    mix = harmonic_mixture(G, state, decomposition=decomposition, points=pts, weights=post, **mixture_kw)
    err = 0.0
    if decomposition != "P":
        order = np.argsort(-post)
        keep = order[: int(np.searchsorted(np.cumsum(post[order]), 0.99)) + 1]
        err = float(np.max(1.0 / np.maximum(np.abs(pts[keep, driver_mode]) ** 2, 1e-300)))
    mix.meta.update({"conditioned_on_driver": {"kind": kind, "outcome": outcome, "mode": int(driver_mode),
                                               "decomposition": decomposition},
                     "likelihood_relative_error": err})
    return {"state": mix, "probability": p, "weights": post, "points": pts, "likelihood_relative_error": err}


__all__ = ["herald_click", "heralded_tmsv_reference", "condition_mixture", "condition_on_driver", "coherent_likelihood",
           "marginalize"]
