# SPDX-License-Identifier: MIT
"""Photoelectron chiral dichroism from light without helicity (Bouskila, Fleischer & Neufeld, Phys. Rev. Lett. (2026),
doi:10.1103/jxjx-c8r1; arXiv:2512.12412), and the orientation-averaged pump–probe machinery behind it.

A train of phase-coherent, linearly polarized pulses whose polarization axis turns from pulse to pulse is linearly
polarized at every instant, so its optical chirality — for a plane wave along z, C ∝ ẑ·(E × dE/dt) — vanishes at all
times; its handedness exists only across the delay, in the antisymmetric correlation ∫[E_x(t)E_y(t+τ) − E_y(t)E_x(t+τ)]dt.
The reference predicts photoelectron circular dichroism from such light in a randomly oriented chiral molecule, with
the definition PECD = 2(PES_R − PES_S)/(PES_R + PES_S): the first pulse launches a chiral electronic wave packet (the
arXiv title calls it a hole wave packet, the journal version an excited electronic wave packet) and the later,
rotated pulses probe it; the signal is tuned from about 2% to 8% by the inter-pulse delay.

The mechanism is reduced here to its symmetry content in a perturbative, orientation-resolved model: the pump
amplitude into state k is c_k = μ_k·e₁, the probe amplitude for emission along n is (h_k + G_k n)·e₂ (an s-like and a
p-like part), and the photoelectron distribution P(n) = |Σ_k c_k e^{−iE_kτ}(h_k + G_k n)·e₂|² is averaged over all
proper rotations of the molecule with a quadrature that is exact for the polynomial degree involved.  The
forward–backward asymmetry along the propagation axis is then a rank-5 isotropic average of e₁e₁e₂e₂n, whose only
invariant surviving for transverse polarizations is (e₁·e₂)((e₁×e₂)·ẑ): the asymmetry follows sin 2θ in the angle θ
between the pulses, vanishes for a single pulse and for parallel or perpendicular pulses, changes sign with the
enantiomer and with the sense of rotation, and oscillates with the delay at the Bohr frequencies of the wave packet.
Terms odd in a single pulse's field — possible for few-cycle pulses whose carrier-envelope phase matters, as in the
reference's one-cycle pulses — add a sin θ component, which is why the reference also finds a signal at 90°; the
model keeps the even-order (multi-cycle) limit.  The molecular response is an input: the reference's TDDFT spectra
of CBrClFH are not reproduced."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# ------------------------------------------------------------------ the non-helical pulse train

def pulse_train(t: np.ndarray, *, omega: float = 0.057, n_pulses: int = 3, theta: float = 2 * np.pi / 3,
                delays: Optional[Sequence[float]] = None, cep: float = np.pi, amplitude: float = 1.0) -> tuple:
    """(E_x, E_y) of the reference's train (its supplemental Eq. 3): one-cycle pulses E₀cos(ωt+φ)sin²(πt/T), the
    j-th polarized along (cos jθ, sin jθ), separated by the delays Δt_j, with phase corrections that keep the train
    phase-coherent with the first pulse."""
    t = np.asarray(t, float)
    T = 2 * np.pi / float(omega)
    delays = [T / 2] * (int(n_pulses) - 1) if delays is None else list(delays)
    Ex, Ey = np.zeros_like(t), np.zeros_like(t)
    start = 0.0
    for j in range(int(n_pulses)):
        phase = float(cep) - float(omega) * start                       # φ_j = φ₁ − ω(Σ Δt + (j)T)
        s = t - start
        inside = (s >= 0) & (s <= T)
        f = np.where(inside, amplitude * np.cos(omega * s + phase + omega * start) * np.sin(np.pi * s / T) ** 2, 0.0)
        Ex += f * np.cos(j * theta)
        Ey += f * np.sin(j * theta)
        if j < int(n_pulses) - 1:
            start += T + float(delays[j])
    return Ex, Ey


def instantaneous_optical_chirality(t: np.ndarray, Ex: np.ndarray, Ey: np.ndarray, *, c: float = 137.035999) -> np.ndarray:
    """C(t) = ẑ·(E × dE/dt)/c, the optical chirality density of a plane wave along z (ε₀ = 1): zero whenever the
    field is linearly polarized, even if its axis turns between pulses."""
    t = np.asarray(t, float)
    dEx, dEy = np.gradient(Ex, t), np.gradient(Ey, t)
    return (Ex * dEy - Ey * dEx) / c


def delayed_handedness(t: np.ndarray, Ex: np.ndarray, Ey: np.ndarray, tau: float) -> float:
    """∫[E_x(t)E_y(t+τ) − E_y(t)E_x(t+τ)]dt: the handedness a pulse train carries across the delay τ — a pseudoscalar
    that changes sign with the sense of rotation of the polarization axis."""
    t = np.asarray(t, float)
    dt = t[1] - t[0]
    Ex2 = np.interp(t + tau, t, Ex, left=0.0, right=0.0)
    Ey2 = np.interp(t + tau, t, Ey, left=0.0, right=0.0)
    return float(np.sum(Ex * Ey2 - Ey * Ex2) * dt)


def pecd(pes_r: np.ndarray, pes_s: np.ndarray) -> np.ndarray:
    """The reference's Eq. 1, 2(PES_R − PES_S)/(PES_R + PES_S)."""
    r, s = np.asarray(pes_r, float), np.asarray(pes_s, float)
    return 2.0 * (r - s) / np.maximum(r + s, 1e-300)


# ------------------------------------------------------------------ a chiral wave packet probed by a rotated pulse

@dataclass(frozen=True)
class ChiralWavePacketModel:
    """Molecular-frame inputs: state energies E_k, pump dipoles μ_k (K×3), and the probe's emission amplitude
    (h_k + G_k n)·e₂ with h_k (K×3) and G_k (K×3×3)."""
    energies: np.ndarray
    mu: np.ndarray
    h: np.ndarray
    G: np.ndarray

    def mirror(self) -> "ChiralWavePacketModel":
        """The other enantiomer: inversion flips polar vectors (μ, h) and leaves G, which maps n to the emission
        amplitude, unchanged."""
        return ChiralWavePacketModel(self.energies, -self.mu, -self.h, self.G)

    @classmethod
    def random(cls, n_states: int = 2, seed: int = 7, gap: float = 0.1) -> "ChiralWavePacketModel":
        rng = np.random.default_rng(int(seed))
        c = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)  # noqa: E731
        E = gap * np.arange(int(n_states), dtype=float)
        return cls(E, c(n_states, 3), c(n_states, 3), c(n_states, 3, 3))


def rotation_quadrature(n_alpha: int = 8, n_beta: int = 6, n_gamma: int = 8) -> tuple:
    """Proper rotations R(α, β, γ) (z-y-z) with weights: uniform in α and γ, Gauss–Legendre in cos β; exact for the
    orientation average of polynomials of degree below min(n_alpha, n_gamma, 2 n_beta) in the entries of R."""
    xb, wb = np.polynomial.legendre.leggauss(int(n_beta))
    al = 2 * np.pi * np.arange(int(n_alpha)) / int(n_alpha)
    ga = 2 * np.pi * np.arange(int(n_gamma)) / int(n_gamma)

    def rz(a):
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])

    def ry(b):
        return np.array([[np.cos(b), 0, np.sin(b)], [0, 1.0, 0], [-np.sin(b), 0, np.cos(b)]])
    Rs, ws = [], []
    for a in al:
        for cb, w in zip(xb, wb):
            for g in ga:
                Rs.append(rz(a) @ ry(np.arccos(cb)) @ rz(g))
                ws.append(w)
    ws = np.asarray(ws)
    return np.asarray(Rs), ws / ws.sum()


def _distribution_moments(model: ChiralWavePacketModel, R: np.ndarray, e1: np.ndarray, e2: np.ndarray, tau: float) -> tuple:
    """P(n) = c₀ + L·n + n·Q·n for one orientation."""
    mu = model.mu @ R.T
    h = model.h @ R.T
    Glab = np.einsum("ab,kbc,dc->kad", R, model.G, R)
    w = (mu @ e1) * np.exp(-1j * model.energies * tau)
    a = np.sum(w * (h @ e2))
    b = np.einsum("k,kab,a->b", w, Glab, e2)
    return abs(a) ** 2, 2.0 * np.real(np.conj(a) * b), np.real(np.outer(np.conj(b), b))


def orientation_averaged_asymmetry(model: ChiralWavePacketModel, theta: float, tau: float, *,
                                   quadrature: Optional[tuple] = None) -> dict:
    """Forward–backward asymmetry along the propagation axis ẑ for an isotropic ensemble: pump along x, probe at
    angle θ in the xy plane, delay τ.  Hemisphere integrals: ∫n_z over the forward half is π, ∫n n is 4π/3."""
    Rs, ws = rotation_quadrature() if quadrature is None else quadrature
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([np.cos(theta), np.sin(theta), 0.0])
    num, den = 0.0, 0.0
    for R, w in zip(Rs, ws):
        c0, L, Q = _distribution_moments(model, R, e1, e2, tau)
        num += w * 2 * np.pi * L[2]
        den += w * (4 * np.pi * c0 + 4 * np.pi / 3 * np.trace(Q))
    fwd, bwd = 0.5 * (den + num), 0.5 * (den - num)                      # hemisphere yields
    return {"asymmetry": float(num / den), "forward": float(fwd), "backward": float(bwd), "difference": float(num)}


def haar_rotations(n: int, seed: int = 11) -> tuple:
    """Uniformly random proper rotations (QR of Gaussian matrices with the sign fixed), equal weights."""
    rng = np.random.default_rng(int(seed))
    out = np.empty((int(n), 3, 3))
    for i in range(int(n)):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        out[i] = q
    return out, np.full(int(n), 1.0 / int(n))


def angular_law(model: ChiralWavePacketModel, thetas: Sequence[float], tau: float) -> dict:
    """The asymmetry against the inter-pulse angle and its least-squares amplitudes on sin θ and sin 2θ."""
    th = np.asarray(thetas, float)
    q = rotation_quadrature()
    A = np.array([orientation_averaged_asymmetry(model, x, tau, quadrature=q)["asymmetry"] for x in th])
    basis = np.stack([np.sin(th), np.sin(2 * th)], 1)
    coef, *_ = np.linalg.lstsq(basis, A, rcond=None)
    return {"theta": th, "asymmetry": A, "sin_theta": float(coef[0]), "sin_2theta": float(coef[1]),
            "residual": float(np.max(np.abs(basis @ coef - A)))}


def delay_scan(model: ChiralWavePacketModel, taus: Sequence[float], theta: float = np.pi / 4) -> dict:
    """The asymmetry against the pump–probe delay and the frequency of its strongest oscillation."""
    q = rotation_quadrature()
    tau = np.asarray(taus, float)
    A = np.array([orientation_averaged_asymmetry(model, theta, x, quadrature=q)["asymmetry"] for x in tau])
    spec = np.abs(np.fft.rfft(A - A.mean()))
    freqs = 2 * np.pi * np.fft.rfftfreq(tau.size, tau[1] - tau[0])
    return {"tau": tau, "asymmetry": A, "dominant_frequency": float(freqs[int(np.argmax(spec[1:])) + 1])}


__all__ = ["ChiralWavePacketModel", "angular_law", "delay_scan", "delayed_handedness", "haar_rotations", "instantaneous_optical_chirality",
           "orientation_averaged_asymmetry", "pecd", "pulse_train", "rotation_quadrature"]
