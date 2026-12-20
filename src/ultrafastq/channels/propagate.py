# SPDX-License-Identifier: MIT
"""The one propagator: a layout of sources and channels applied in order, with a record of what was composed."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .gaussian import GaussianChannel
from .other import StochasticChannel


@dataclass(frozen=True)
class PropagationResult:
    state: Any                                   # a Gaussian state, or a MixtureMoments after a stochastic channel
    record: tuple                                # (kind, name, classification | None) per layout item
    bounds: dict = field(default_factory=dict)   # channel-theory bounds of the composed layout (GaussianChannel.bounds:
    #                                             mode 0, with ``per_mode`` for several modes) when every channel of it
    #                                             is a Gaussian channel of the state's modes; else a ``note`` and the
    #                                             names of the channels the composition leaves out (``excluded``)
    n_sources: int = 0
    n_channels: int = 0

    @property
    def is_mixture(self) -> bool:
        return hasattr(self.state, "internal")


@dataclass(frozen=True)
class MixtureMoments:
    """First and second moments of a weighted Gaussian mixture, propagated exactly and in O(1) memory.

    ``mean`` is the mixture mean, ``internal`` the mixture-averaged covariance E[σ_j], ``second`` the second moment
    of the member means E[μ_j μ_jᵀ]; the covariance a measurement sees is ``internal + second − mean meanᵀ``.
    Both averages are linear under a channel, so a stochastic channel with K members costs K products instead of
    multiplying the number of members.
    """

    mean: np.ndarray
    internal: np.ndarray
    second: np.ndarray

    @classmethod
    def from_state(cls, state: Any) -> "MixtureMoments":
        mu = np.asarray(state.mean, float)
        return cls(mu, np.asarray(state.cov, float), np.outer(mu, mu))

    @property
    def cov(self) -> np.ndarray:
        return self.internal + self.second - np.outer(self.mean, self.mean)

    def through(self, channel: Any) -> "MixtureMoments":
        if isinstance(channel, StochasticChannel):
            parts = [(w, m) for w, m in zip(channel.weights, channel.members)]
        else:
            parts = [(1.0, channel)]
        mean = sum(w * (ch.X @ self.mean + ch.d) for w, ch in parts)
        internal = sum(w * (ch.X @ self.internal @ ch.X.T + ch.Y) for w, ch in parts)
        second = sum(w * (ch.X @ self.second @ ch.X.T + np.outer(ch.X @ self.mean, ch.d) + np.outer(ch.d, ch.X @ self.mean)
                          + np.outer(ch.d, ch.d)) for w, ch in parts)
        return MixtureMoments(mean, internal, second)


def _is_source(item: Any) -> bool:
    return hasattr(item, "cumulants") and hasattr(item, "capability")


def propagate(state: Any, layout: Sequence[Any], *, record: bool = True) -> PropagationResult:
    """Apply a layout in order.  A source item emits into the current state by adding its Gaussian moments (the
    slab-by-slab build-up of a harmonic field); channels act by ``on``; a stochastic channel turns the state into
    a mixture carried by its exact first and second moments from then on.

    The result's ``bounds`` are those of the composed Gaussian channels.  They describe the layout only when every
    channel of it enters the composition: a stochastic channel, a channel that is not Gaussian or a Gaussian channel
    of another mode count does not, and the bounds of the rest would overstate what the layout transmits (a loss
    inside a stochastic channel would be missing).  Such a layout gets no bounds but a ``note`` with the names of the
    channels left out (``excluded``)."""
    from ..gaussian_multimode import MultimodeGaussianState

    cur = state
    rec = []
    composed = None
    excluded: list = []                                # channels that the composition of the bounds cannot include
    n_s = n_c = 0
    for item in layout:
        if _is_source(item):
            emitted = item.cumulants(2).to_state("G")
            if isinstance(cur, MixtureMoments):
                raise ValueError("a source cannot emit into a mixture carrier; place stochastic channels after the sources")
            cur = MultimodeGaussianState(np.asarray(cur.mean, float) + emitted.mean, np.asarray(cur.cov, float) + emitted.cov - 0.5 * np.eye(len(emitted.mean)),
                                         modes=getattr(cur, "modes", None))
            rec.append(("source", getattr(item, "name", type(item).__name__), None))
            n_s += 1
            continue
        if isinstance(item, StochasticChannel):
            cur = (cur if isinstance(cur, MixtureMoments) else MixtureMoments.from_state(cur)).through(item)
            rec.append(("stochastic_channel", item.name, "mixture"))
            excluded.append(item.name)
        elif isinstance(item, GaussianChannel):
            cur = cur.through(item) if isinstance(cur, MixtureMoments) else item.on(cur)
            if composed is None:
                composed = item
            elif item.X.shape == composed.X.shape:
                composed = item.compose(composed)
            else:
                excluded.append(item.name)
            rec.append(("channel", item.name, item.classify()))
        else:
            cur = item.on(cur)
            rec.append(("channel", getattr(item, "name", type(item).__name__), None))
            excluded.append(getattr(item, "name", type(item).__name__))
        n_c += 1
    bounds = composed.bounds() if (composed is not None and record and not excluded) else {}
    if bounds and composed.n_modes > 1:                # every mode's |det X_k| and bounds
        bounds["per_mode"] = [composed.bounds(k) for k in range(composed.n_modes)]
    if excluded and record:
        bounds = {"note": "no bounds: the composition of the layout's Gaussian channels leaves out " + ", ".join(excluded)
                          + ", so its bounds would not be those of the layout",
                  "excluded": tuple(excluded)}
    return PropagationResult(cur, tuple(rec) if record else (), bounds, n_s, n_c)


def absorption(transmissivity: float, *, modes: tuple | None = None) -> GaussianChannel:
    """The absorption channel of ``propagation.quantum.absorption_channel`` as a channel object."""
    ch = GaussianChannel.loss([float(transmissivity)], modes=modes)
    return GaussianChannel(ch.X, ch.Y, ch.d, modes=modes, name="absorption")


def slab_layout(source: Any, n_slabs: int, *, loss_per_slab: float = 1.0, rotation: float = 0.0) -> list:
    """The harmonic build-up layout ``[Source, Rotate, Loss] * n_slabs`` of the slab-by-slab propagator."""
    n = len(source.modes)
    out = []
    for _ in range(int(n_slabs)):
        out.append(source)
        if rotation:
            out.append(GaussianChannel.rotation([rotation] * n))
        if loss_per_slab < 1.0:
            out.append(GaussianChannel.loss([loss_per_slab] * n))
    return out


def fibre(length: float, *, loss_per_length: float = 0.0, gawbs_phase_variance_per_length: float = 0.0,
          n_phase_nodes: int = 16, modes: tuple | None = None) -> Any:
    """Guided propagation of a bright quantum state: loss plus guided-acoustic-wave Brillouin phase noise (GAWBS,
    Shelby 1986) as a stochastic mixture of rotations with a phase variance growing linearly with length (thermal
    phonons); the Kerr nonlinearity is not included at this rung (a component channel on LCoG).

    The rotation angles are :func:`ultrafastq.numerics.gaussian_phase_nodes` of the phase variance
    ``gawbs_phase_variance_per_length · length``. These are Gauss–Hermite nodes, or the Gauss rule of the wrapped
    normal distribution for a phase too broad for them. Either way the mixture's first and second moments equal the
    exact average over a Gaussian phase: the mean shrinks by e^{−σ²/2} and the anisotropic part of the covariance by
    e^{−2σ²}. A node count that cannot reproduce both (fewer than three) raises ``ValueError``.
    """
    eta = float(np.exp(-loss_per_length * length))
    loss = GaussianChannel.loss([eta], modes=modes)
    var = float(gawbs_phase_variance_per_length * length)
    if var <= 0.0:
        return GaussianChannel(loss.X, loss.Y, loss.d, modes=modes, name="fibre")
    from ..numerics import gaussian_phase_nodes
    phis, weights, _ = gaussian_phase_nodes(var, n_phase_nodes)
    members = tuple(GaussianChannel.rotation([float(phi)], modes=modes).compose(loss) for phi in phis)
    return StochasticChannel(members, tuple(weights), modes=modes, name="fibre_gawbs")


def filter_cavity(detuning: float, linewidth: float, *, modes: tuple | None = None) -> GaussianChannel:
    """Frequency-dependent squeezing: a detuned filter cavity rotates the squeezing ellipse by the squeeze-angle
    θ(Δ) = arctan(2Δ/γ) at a sideband frequency Δ from its detuned resonance, so the ellipse turns by 90 degrees
    between frequencies far below and far above the detuning (Kimble et al. 2001; McCuller 2020) — a rotation
    channel per sideband frequency."""
    theta = np.arctan(2.0 * float(detuning) / float(linewidth))
    ch = GaussianChannel.rotation([theta], modes=modes)
    return GaussianChannel(ch.X, ch.Y, ch.d, modes=modes, name="filter_cavity")


def noiseless_amplifier(gain: float, cutoff: int, *, modes: tuple | None = None) -> Any:
    """Noiseless linear amplification as a probabilistic map (Ralph & Lund): on the photon-number ladder the map
    |n> -> g^n |n> up to the cutoff N, with the success probability g^{-2N} that makes it trace-non-increasing; the
    Gaussian approximation of its action on a weak coherent state is the displacement amplification alpha -> g alpha
    with the stated success probability."""
    from .other import ProbabilisticMap
    g = float(gain)
    N = int(cutoff)
    p_success = g ** (-2 * N)

    def apply(state):
        from ..gaussian_multimode import MultimodeGaussianState
        mean = np.asarray(state.mean, float) * g
        return MultimodeGaussianState(mean, np.asarray(state.cov, float), modes=getattr(state, "modes", None))

    return ProbabilisticMap(apply, p_success, name="noiseless_amplifier")


__all__ = ["MixtureMoments", "PropagationResult", "propagate", "absorption", "slab_layout", "fibre", "filter_cavity", "noiseless_amplifier"]

