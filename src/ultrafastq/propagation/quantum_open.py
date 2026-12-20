# SPDX-License-Identifier: MIT
"""Dissipative propagation: ionization-gated loss and phase diffusion as channels, and the non-classicality length."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..channels import GaussianChannel, MixtureMoments, StochasticChannel
from ..numerics import gaussian_phase_nodes


def ionization_gated_channel(ionization_fraction: float, *, loss_per_fraction: float = 1.0,
                             dephasing_per_fraction: float = 0.0, n_phase_nodes: int = 16,
                             modes: Optional[tuple] = None) -> Any:
    """One propagation slab whose loss and phase diffusion grow with the ionization fraction.

    Loss: η = exp(−loss_per_fraction · f).  Phase diffusion: a random phase of variance
    dephasing_per_fraction · f, represented as a stochastic mixture of rotations (a mixture of
    Gaussian channels, not a Gaussian channel: the pair moment decays as e^{−2σ²} while the
    normal moment survives, which is what makes phase diffusion destroy squeezing before photons).

    The ``n_phase_nodes`` rotation angles are :func:`ultrafastq.numerics.gaussian_phase_nodes`.
    These are Gauss–Hermite nodes, or the Gauss rule of the wrapped normal distribution for a phase
    too broad for them, so the mixture's moments carry the exact factors e^{−σ²/2} (mean) and
    e^{−2σ²} (pair moment). A node count that cannot reproduce both (fewer than three) raises
    ``ValueError``.
    """
    f = float(ionization_fraction)
    eta = float(np.exp(-loss_per_fraction * f))
    loss = GaussianChannel.loss([eta], modes=modes)
    var = dephasing_per_fraction * f
    if var <= 0.0:
        return loss
    phis, weights, _ = gaussian_phase_nodes(var, n_phase_nodes)
    members = tuple(GaussianChannel.rotation([float(phi)], modes=modes).compose(loss) for phi in phis)
    return StochasticChannel(members, tuple(weights), modes=modes, name="ionization_gated")


def propagate_open(state: Any, layout: Sequence[Any]) -> MixtureMoments:
    """Apply a layout of channels in order; stochastic channels turn the state into a mixture whose first and
    second moments are carried exactly (no member explosion)."""
    mm = MixtureMoments.from_state(state)
    for ch in layout:
        mm = mm.through(ch)
    return mm


def mixture_moments(mm: MixtureMoments) -> tuple:
    """Mean and covariance the measurement sees."""
    return mm.mean, mm.cov


def nonclassicality_length(state: Any, slab: Callable[[int], Any], n_slabs: int, *, witness: str = "squeezing",
                           threshold: float = 0.5) -> dict:
    """Number of slabs after which the witness is lost: ``"squeezing"`` (min mixture variance < threshold)."""
    layout = []
    history = []
    for k in range(int(n_slabs)):
        layout.append(slab(k))
        mu, cov = mixture_moments(propagate_open(state, layout))
        vmin = float(np.linalg.eigvalsh(cov[:2, :2]).min())
        history.append(vmin)
        if witness == "squeezing" and vmin >= threshold:
            return {"length_slabs": k + 1, "min_variance_history": history, "witness": witness, "lost": True}
    return {"length_slabs": None, "min_variance_history": history, "witness": witness, "lost": False}


__all__ = ["ionization_gated_channel", "MixtureMoments", "propagate_open", "mixture_moments", "nonclassicality_length"]
