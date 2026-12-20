# SPDX-License-Identifier: MIT
"""Gaussian channels: σ → XσXᵀ + Y, μ → Xμ + d, with composition, classification and bounds."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from ..conventions import omega as _omega
from ..modes import require_compatible


@dataclass(frozen=True)
class ChannelClass:
    kind: str                       # "unitary" | "attenuator" | "amplifier" | "additive_noise" | "general"
    entanglement_breaking: bool
    physical: bool
    added_noise: float              # trace of Y per mode
    note: str = ""


@dataclass(frozen=True)
class GaussianChannel:
    X: np.ndarray
    Y: np.ndarray
    d: np.ndarray = field(default=None)
    modes: Optional[tuple] = None
    name: str = "gaussian"

    def __post_init__(self) -> None:
        X = np.asarray(self.X, dtype=float)
        Y = np.asarray(self.Y, dtype=float)
        if X.shape != Y.shape or X.shape[0] != X.shape[1] or X.shape[0] % 2:
            raise ValueError("X and Y must be square 2N x 2N")
        object.__setattr__(self, "X", X)
        object.__setattr__(self, "Y", 0.5 * (Y + Y.T))
        d = np.zeros(X.shape[0]) if self.d is None else np.asarray(self.d, dtype=float)
        object.__setattr__(self, "d", d)

    # ---- constructors --------------------------------------------------------------------------------------
    @classmethod
    def loss(cls, etas: Sequence[float], *, modes: Optional[tuple] = None, thermal: float = 0.0) -> "GaussianChannel":
        """Per-mode loss (thermal environment with mean photon number ``thermal``): transmissivities in [0, 1] and a
        non-negative ``thermal``, outside which the map is not a channel (``ValueError``)."""
        e = np.asarray(etas, dtype=float)
        if np.any(~np.isfinite(e)) or np.any(e < -1e-12) or np.any(e > 1.0 + 1e-12):
            raise ValueError(f"the transmissivities of a loss lie in [0, 1]: {e.tolist()} (a gain is GaussianChannel.amplifier)")
        if not np.all(np.asarray(thermal, dtype=float) >= 0.0):
            raise ValueError(f"the thermal occupation of the environment is non-negative: {thermal}")
        e = np.clip(e, 0.0, 1.0)
        g = np.repeat(np.sqrt(e), 2)
        X = np.diag(g)
        Y = np.diag(np.repeat((1.0 - e) * (0.5 + thermal), 2))
        return cls(X, Y, modes=modes, name="loss")

    @classmethod
    def amplifier(cls, gains: Sequence[float], *, modes: Optional[tuple] = None) -> "GaussianChannel":
        """Phase-insensitive amplifier with the minimal added noise (G−1)/2 per quadrature; gains G ≥ 1 (a gain below
        one is a loss, ``GaussianChannel.loss``; ``ValueError``)."""
        G = np.asarray(gains, dtype=float)
        if np.any(~np.isfinite(G)) or np.any(G < 1.0 - 1e-12):
            raise ValueError(f"the gains of an amplifier are at least 1: {G.tolist()} (a loss is GaussianChannel.loss)")
        G = np.maximum(G, 1.0)
        X = np.diag(np.repeat(np.sqrt(G), 2))
        Y = np.diag(np.repeat(0.5 * (G - 1.0), 2))
        return cls(X, Y, modes=modes, name="amplifier")

    @classmethod
    def rotation(cls, phases: Sequence[float], *, modes: Optional[tuple] = None) -> "GaussianChannel":
        blocks = [np.array([[np.cos(p), -np.sin(p)], [np.sin(p), np.cos(p)]]) for p in np.asarray(phases, float)]
        X = _block_diag(blocks)
        return cls(X, np.zeros_like(X), modes=modes, name="rotation")

    @classmethod
    def squeezer(cls, r: Sequence[float], phi: Sequence[float] | None = None, *,
                 modes: Optional[tuple] = None) -> "GaussianChannel":
        r = np.asarray(r, dtype=float)
        phi = np.zeros_like(r) if phi is None else np.asarray(phi, dtype=float)
        blocks = []
        for rk, pk in zip(r, phi):
            R = np.array([[np.cos(pk), -np.sin(pk)], [np.sin(pk), np.cos(pk)]])
            blocks.append(R @ np.diag([np.exp(-rk), np.exp(rk)]) @ R.T)
        X = _block_diag(blocks)
        return cls(X, np.zeros_like(X), modes=modes, name="squeezer")

    @classmethod
    def identity(cls, n_modes: int, *, modes: Optional[tuple] = None) -> "GaussianChannel":
        return cls(np.eye(2 * n_modes), np.zeros((2 * n_modes, 2 * n_modes)), modes=modes, name="identity")

    # ---- algebra --------------------------------------------------------------------------------------------
    @property
    def n_modes(self) -> int:
        return self.X.shape[0] // 2

    def compose(self, other: "GaussianChannel") -> "GaussianChannel":
        """``self ∘ other``: apply ``other`` first, then ``self``."""
        require_compatible(self.modes, other.modes, what="channel modes")
        X = self.X @ other.X
        Y = self.X @ other.Y @ self.X.T + self.Y
        d = self.X @ other.d + self.d
        return GaussianChannel(X, Y, d, modes=self.modes or other.modes, name=f"{self.name}∘{other.name}")

    def on(self, state: Any) -> Any:
        """Apply to a Gaussian state (single- or multimode). A state without a mean and a covariance is refused with the
        route that applies a loss to it."""
        if not (hasattr(state, "mean") and hasattr(state, "cov")):
            raise TypeError(
                f"GaussianChannel.on takes a Gaussian state (a mean and a covariance), not a {type(state).__name__}: for "
                "a sum of Gaussians use its own loss (nongaussian.SumOfGaussians.loss), convert a qed.CoherentSuperposition "
                "with nongaussian.SumOfGaussians.coherent_superposition first, and apply a loss to a Fock-space state "
                "with its own method (qhhg.HarmonicState.apply_loss) or a channels.KrausChannel")
        require_compatible(self.modes, getattr(state, "modes", None), what="channel and state modes")
        mean = np.asarray(state.mean, dtype=float)
        cov = np.asarray(state.cov, dtype=float)
        if mean.size != self.X.shape[0]:
            raise ValueError(f"channel acts on {self.n_modes} modes, state has {mean.size // 2}")
        new_mean = self.X @ mean + self.d
        new_cov = self.X @ cov @ self.X.T + self.Y
        if type(state).__name__ == "GaussianState":
            return type(state)(mean=new_mean, cov=new_cov)
        out = type(state)(new_mean, new_cov)
        if getattr(state, "modes", None) is not None:
            out.modes = state.modes
        return out

    # ---- physics ---------------------------------------------------------------------------------------------
    def physicality_margin(self) -> float:
        """Smallest eigenvalue of Y + i(Ω − XΩXᵀ)/2; a valid channel has it ≥ 0."""
        Om = _omega(self.n_modes)
        H = self.Y + 0.5j * (Om - self.X @ Om @ self.X.T)
        return float(np.linalg.eigvalsh(H).min())

    def classify(self, tol: float = 1e-10) -> ChannelClass:
        """The kind of channel: ``unitary`` (symplectic X, no noise), ``additive_noise`` (X = 1), ``attenuator`` or
        ``amplifier`` (every mode's transmissivity |det X_k| at most or at least one) or ``general``."""
        n = self.n_modes
        physical = self.physicality_margin() >= -tol
        added = float(np.trace(self.Y) / n)
        Om = _omega(n)
        symplectic = np.allclose(self.X @ Om @ self.X.T, Om, atol=1e-10)
        if symplectic and np.allclose(self.Y, 0.0, atol=tol):
            kind = "unitary"
        elif np.allclose(self.X, np.eye(2 * n), atol=tol):
            kind = "additive_noise"
        else:
            tau = np.array([abs(np.linalg.det(self.X[2 * k:2 * k + 2, 2 * k:2 * k + 2])) for k in range(n)])
            kind = "attenuator" if np.all(tau <= 1.0 + tol) else ("amplifier" if np.all(tau >= 1.0 - tol) else "general")
        eb = self.is_entanglement_breaking(tol)
        blocks = np.kron(np.eye(n), np.ones((2, 2))).astype(bool)             # the modes' own 2 x 2 blocks
        mixes = bool(np.abs(self.X[~blocks]).max(initial=0.0) > tol or np.abs(self.Y[~blocks]).max(initial=0.0) > tol)
        note = ("entanglement_breaking is the positive-partial-transpose condition, necessary only for a channel that "
                "mixes modes") if (eb and mixes) else ""
        return ChannelClass(kind, eb, physical, added, note)

    def is_entanglement_breaking(self, tol: float = 1e-10) -> bool:
        """Whether Y − iΩ/2 − iXΩXᵀ/2 ⪰ 0: the channel followed by a transposition is completely positive, so every
        output of the channel acting on one part of a state has a positive partial transpose.

        The condition is necessary for the channel to be entanglement breaking (Holevo, Probl. Inf. Transm. 44, 171
        (2008), Eq. (35)); the criterion itself is a decomposition Y = ν + μ with ν ⪰ iΩ/2 and μ ⪰ iXΩXᵀ/2 (his
        Theorem 2). The two coincide for one-mode channels and for products of them (no mode mixing), where a positive
        partial transpose decides separability; for a channel that mixes two or more modes the condition is only
        necessary, since bound-entangled Gaussian states exist (Werner and Wolf, Phys. Rev. Lett. 86, 3658 (2001)):
        ``False`` then decides, ``True`` does not (:meth:`classify` says so in its ``note``)."""
        Om = _omega(self.n_modes)
        H = self.Y - 0.5j * Om - 0.5j * self.X @ Om @ self.X.T
        return bool(np.linalg.eigvalsh(H).min() >= -tol)

    def bounds(self, mode: int = 0, tol: float = 1e-10) -> dict:
        """Channel-theory bounds of one mode (mode 0 by default).

        ``transmissivity_or_gain`` is |det X_k| of the mode's 2 x 2 block (for a composed layout too), ``kind`` the
        mode's nature and ``phase_insensitive`` whether X_k is a transmissivity or gain times a rotation and Y_k is
        proportional to the identity. The capacity bounds hold for phase-insensitive channels only: an attenuator (|det
        X_k| < 1) carries the repeaterless (PLOB) ceiling -log2(1 - eta) bits per use (that of pure loss; thermal noise
        only lowers the capacity) and the entanglement-breaking thermal occupation eta/(1 - eta), an amplifier Caves'
        noise floor (G - 1)/2. A unitary (a rotation or a squeezer) reports its nature with transmissivity 1 and no
        capacity bound, and so does a phase-sensitive or mode-mixing channel (with a ``note``; a mode mixed with others
        is ``kind`` "general").
        """
        n = self.n_modes
        if not 0 <= int(mode) < n:
            raise ValueError(f"mode {mode} of a {n}-mode channel")
        k = 2 * int(mode)
        X, Y = self.X[k:k + 2, k:k + 2], self.Y[k:k + 2, k:k + 2]
        coupled = bool(np.abs(np.delete(self.X[k:k + 2], [k, k + 1], axis=1)).max(initial=0.0) > tol
                       or np.abs(np.delete(self.X[:, k:k + 2], [k, k + 1], axis=0)).max(initial=0.0) > tol)
        tau = float(abs(np.linalg.det(X)))
        XtX = X.T @ X
        phase_insensitive = (not coupled and np.allclose(XtX, 0.5 * np.trace(XtX) * np.eye(2), atol=1e-9)
                             and np.allclose(Y, 0.5 * np.trace(Y) * np.eye(2), atol=1e-9) and np.linalg.det(X) >= 0.0)
        Om = _omega(1)
        if coupled:
            kind = "general"
        elif np.allclose(X @ Om @ X.T, Om, atol=1e-10) and np.allclose(Y, 0.0, atol=tol):
            kind = "unitary"
        else:
            kind = "attenuator" if tau < 1.0 - tol else ("amplifier" if tau > 1.0 + tol else "additive_noise")
        out = {"kind": kind, "transmissivity_or_gain": tau, "added_noise_per_quadrature": float(0.5 * np.trace(Y)),
               "phase_insensitive": bool(phase_insensitive), "entanglement_breaking": self.is_entanglement_breaking()}
        if kind == "unitary":
            out["note"] = "a unitary transmits everything: no capacity bound"
        elif not phase_insensitive:
            out["note"] = ("the capacity bounds of the attenuator and the amplifier hold for phase-insensitive channels "
                           "only" + ("; this mode is mixed with others" if coupled else ""))
        elif kind == "attenuator":
            out["plob_ceiling_bits"] = float(-np.log2(1.0 - tau))
            out["eb_threshold_thermal_photons"] = float(tau / (1.0 - tau))
        elif kind == "amplifier":
            out["caves_noise_floor"] = float(0.5 * (tau - 1.0))
        return out


def _block_diag(blocks: Sequence[np.ndarray]) -> np.ndarray:
    n = sum(b.shape[0] for b in blocks)
    out = np.zeros((n, n))
    k = 0
    for b in blocks:
        m = b.shape[0]
        out[k:k + m, k:k + m] = b
        k += m
    return out


__all__ = ["GaussianChannel", "ChannelClass"]
