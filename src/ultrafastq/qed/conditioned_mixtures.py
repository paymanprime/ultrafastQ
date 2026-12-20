# SPDX-License-Identifier: MIT
"""Conditioning a fluctuating driver on harmonic emission: kittens and their washout.

**A coherent driver** |alpha>, conditioned on harmonic emission, leaves the medium in the kitten
|alpha + d> - <alpha|alpha + d>|alpha> (``qed.conditioning.conditioned_cat``; Lewenstein et al., Nat. Phys. 17, 1104
(2021)). Its Wigner function is negative where the interference fringes between the two lobes are.

**A fluctuating driver** (each shot coherent with its own amplitude alpha_k, a classical mixture over the driver's law
-- for BSV this is an approximation) leaves a mixture of kittens, conditioned on emission with the weights
w_k P(click | k). Two frames:
* ``"fixed"``: the kittens sit at their shots' amplitudes. With d real (a radial, depletion-like shift) the lobes
  are separated along x and the fringes oscillate in p. The shot average convolves W in x with the amplitude
  distribution. Once its width sigma >> |d|, the lobes and the interference term share one broad x-profile F(x) and
  W -> F(x) P_cat(p), where P_cat is the kitten's p-marginal: a probability density, never negative. The negativity
  vanishes. The p-marginal itself is invariant under the shifts: the check of :func:`washout_curve`.
* ``"shot"``: each kitten referred to its own shot's unconditioned amplitude (a measurement locked to the shot). Only
  the spread of d across the shots remains.

A bright driver has an amplitude spread far beyond one vacuum unit, so in a fixed frame the conditioned driver carries
no Wigner negativity, whatever the conditioning did to each shot.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .conditioning import conditioned_cat

__all__ = ["wigner_negativity", "conditioned_driver_wigner", "washout_curve", "p_marginal"]


def wigner_negativity(W: np.ndarray, x: np.ndarray, p: np.ndarray) -> float:
    """The negativity volume int (|W| - W)/2 dx dp on the grid (rows p, columns x)."""
    dx, dp = float(x[1] - x[0]), float(p[1] - p[0])
    return float(np.sum(np.abs(W) - W) / 2.0 * dx * dp)


def p_marginal(W: np.ndarray, x: np.ndarray) -> np.ndarray:
    return W.sum(axis=1) * float(x[1] - x[0])


def conditioned_driver_wigner(alphas: Sequence[complex], weights: Sequence[float], deltas: Sequence[complex], x: np.ndarray, p: np.ndarray,
                              *, click_probabilities=None, frame: str = "fixed", indexing: str = "xy") -> np.ndarray:
    """W of the conditioned driver: the mixture of the shots' kittens with weights w_k P(click|k), on the quadrature grid
    (x = sqrt2 Re beta, p = sqrt2 Im beta; ``indexing="xy"``, the default: rows p, columns x; ``"ij"``: rows x, columns
    p)."""
    a = np.asarray(alphas, complex)
    w = np.asarray(weights, float) * (np.ones(a.size) if click_probabilities is None else np.asarray(click_probabilities, float))
    w = w / w.sum()
    d = np.broadcast_to(np.asarray(deltas, complex), a.shape)
    W = 0.0
    for ak, dk, wk in zip(a, d, w):
        if wk <= 0:
            continue
        centre = ak if frame == "fixed" else 0.0
        W = W + wk * conditioned_cat(centre, dk).wigner(x, p, indexing=indexing)
    return np.asarray(W)


def washout_curve(delta: float, sigmas: Sequence[float], *, n_shots: int = 121, half_width: float = 7.0, n_grid: int = 241) -> dict:
    """The negativity of the conditioned driver against the spread sigma of real shot amplitudes (Gaussian, in units of
    the coherent amplitude) for a real shift ``delta``, in the fixed frame; with the p-marginal of each mixture for the
    invariance check."""
    out = {"sigma": [], "negativity": [], "marginal_deviation": []}
    for s in sigmas:
        L = half_width + 4.0 * np.sqrt(2.0) * float(s) + abs(delta) * np.sqrt(2.0)
        x = np.linspace(-L, L, int(n_grid) + 2 * int(4 * s))
        p = np.linspace(-half_width, half_width, int(n_grid))
        if s == 0:
            al, wt = np.zeros(1), np.ones(1)
        else:
            al = np.linspace(-5 * s, 5 * s, int(n_shots))
            wt = np.exp(-0.5 * (al / s) ** 2)
        W = conditioned_driver_wigner(al, wt, delta, x, p)
        W0 = conditioned_cat(0.0, delta).wigner(x, p)
        out["sigma"].append(float(s))
        out["negativity"].append(wigner_negativity(W, x, p))
        out["marginal_deviation"].append(float(np.max(np.abs(p_marginal(W, x) - p_marginal(W0, x)))))
    out = {k: np.asarray(v) for k, v in out.items()}
    out["kitten_negativity"] = float(out["negativity"][0]) if out["sigma"][0] == 0 else float("nan")
    return out
