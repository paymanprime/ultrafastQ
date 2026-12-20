# SPDX-License-Identifier: MIT
"""Quantum materials under structured quantum light: vector-field drivers
and helicity-resolved harmonic spectra of two-dimensional tight-binding
media.

A :class:`BicircularDriver` combines a counter-rotating ω and 2ω field
whose components may be classical or quantum modes.  The classical
bicircular field has a dynamical symmetry (rotation by 2π/3 with a time
shift by T/3) which, for a C₃-symmetric crystal, forbids the harmonic
orders 3n and fixes the helicity of the allowed ones (σ₊ for 3n+1, σ₋ for
3n−1).  A quantum component is sampled from its Husimi distribution in
field units: each sample is a classical vector field with a slightly
different amplitude and phase of that component, so that the dynamical
symmetry is broken shot by shot while the crystal symmetry is intact.
The forbidden orders then appear in the photon-counting (ensemble-
averaged) spectrum and vanish in the mean-field spectrum, and they
inherit the quantum statistics of the component that activated them
(Prabhu and Dixit, Phys. Rev. B, 2026, doi:10.1103/v886-ypf7).

:func:`vector_response` runs the semiconductor-Bloch engine with the
vector field and returns both current components and the helicity-
resolved spectra ``S_±(Ω) = |FT[J_x + iJ_y](±Ω)|²``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .sbe_multiband import SBEMedium


@dataclass
class BicircularDriver:
    """Counter-rotating ω (helicity +) and 2ω (helicity −) classical
    components plus, optionally, a quantum mode whose fluctuations are added
    to the field.

    Parameters
    ----------
    E1, E2 : peak field amplitudes (a.u.) of the classical ω and 2ω components.
    omega : fundamental angular frequency (a.u.).
    phi_rel : relative phase of the 2ω component (orientation of the trefoil).
    quantum_frequency : 1 or 2 — the harmonic of ω carried by the quantum mode
        (``None`` for a purely classical driver).
    quantum_polarization : Jones vector of the quantum mode, in the convention
        ``E = Re[(e_x, e_y) a e^{−imωt}]``: ``"linear_x"``, ``"linear_y"``,
        ``"circular+"`` = (1, i)/√2, ``"circular-"`` = (1, −i)/√2 or a complex
        pair ``(e_x, e_y)``.  A label names one helicity at both frequencies,
        that of :func:`helicity_spectrum`: ``"circular+"`` is σ₊
        (E_x + iE_y ∝ e^{+imωt}, the sense of the classical ω component) and
        ``"circular-"`` is σ₋ (the sense of the classical 2ω component).  A
        mode with the polarization of the classical component of the same
        frequency (``"circular+"`` at ω, ``"circular-"`` at 2ω) only rescales
        and rotates the trefoil and cannot break the dynamical symmetry; a mode
        with a different profile (linear, or the opposite helicity) breaks it
        shot by shot.
    state : ``"squeezed_vacuum"`` (zero-mean fluctuations of the quantum mode
        added to the classical field) or ``"coherent"`` (no fluctuations).
    sigma_max, sigma_min : rms field amplitudes (a.u.) of the anti-squeezed
        and squeezed quadratures of the quantum mode (Husimi widths); ``theta``
        orients the squeezing axis.
    envelope : ``"flat"`` (flat top with ``ramp_cycles`` sin² ramps) or ``"sin2"``.
    """

    E1: float
    E2: float
    omega: float
    phi_rel: float = 0.0
    quantum_frequency: Optional[int] = None
    quantum_polarization: object = "linear_x"
    state: str = "squeezed_vacuum"
    sigma_max: float = 0.0
    sigma_min: float = 0.0
    theta: float = 0.0
    envelope: str = "flat"
    ramp_cycles: float = 2.0
    helicity: tuple = (+1, -1)
    name: str = "bicircular"

    @property
    def quantum_component(self) -> Optional[str]:
        return None if self.quantum_frequency is None or self.state == "coherent" else f"{self.quantum_frequency}w"

    def jones(self) -> np.ndarray:
        p = self.quantum_polarization
        if isinstance(p, str):
            return {"linear_x": np.array([1.0, 0.0]), "linear_y": np.array([0.0, 1.0]),
                    "circular+": np.array([1.0, 1j]) / np.sqrt(2), "circular-": np.array([1.0, -1j]) / np.sqrt(2)}[p]
        v = np.asarray(p, complex)
        return v / np.linalg.norm(v)

    def _env(self, t: np.ndarray, n_cycles: float) -> np.ndarray:
        T = 2 * np.pi / self.omega
        if self.envelope == "sin2":
            return np.sin(np.pi * t / (n_cycles * T)) ** 2
        r = self.ramp_cycles * T
        env = np.ones_like(t)
        if r <= 0.0:                      # rectangular pulse: np.where would still evaluate sin(pi t / 0) in both branches
            return env
        rise = np.sin(np.pi * np.clip(t, 0.0, r) / (2 * r)) ** 2
        fall = np.sin(np.pi * np.clip(n_cycles * T - t, 0.0, r) / (2 * r)) ** 2
        env = np.where(t < r, rise, env)
        env = np.where(t > n_cycles * T - r, fall, env)
        return env

    def classical_field(self, t: np.ndarray, n_cycles: float) -> np.ndarray:
        """Vector field (n_t, 2) of the classical bicircular components."""
        w = self.omega
        h1, h2 = self.helicity
        f1 = self.E1 * np.exp(1j * h1 * w * t)
        f2 = self.E2 * np.exp(1j * (h2 * 2 * w * t + self.phi_rel))
        Ex = np.real(f1) + np.real(f2)
        Ey = np.imag(f1) + np.imag(f2)
        env = self._env(t, n_cycles)
        return np.column_stack([env * Ex, env * Ey])

    def field(self, t: np.ndarray, n_cycles: float, delta: complex = 0.0) -> np.ndarray:
        """Classical field plus the quantum mode's fluctuation sample ``delta``
        (complex field amplitude) in its polarization profile.

        The sample multiplies the carrier of the classical component of the
        mode's frequency (e^{+iωt} at ω and e^{−2iωt} at 2ω for the default
        ``helicity``), so that a sample in that component's own profile adds to
        its amplitude.  The Jones vector keeps its sense of rotation whatever
        the carrier: the mode's field is ``Re[(e_x, e_y) a e^{−imωt}]`` with
        a = δ* on a carrier e^{+imωt} and a = δ on a carrier e^{−imωt}."""
        E = self.classical_field(t, n_cycles)
        if self.quantum_frequency and delta != 0.0:
            w = self.omega
            m = int(self.quantum_frequency)
            h = self.helicity[m - 1] if m in (1, 2) else 1
            e = self.jones()
            if h > 0:                         # carrier e^{+imωt}: Re[e* δ e^{+imωt}] = Re[e δ* e^{−imωt}]
                e = np.conj(e)
            f = delta * np.exp(1j * h * m * w * t)
            fluct = np.column_stack([np.real(f * e[0]), np.real(f * e[1])])
            E = E + self._env(t, n_cycles)[:, None] * fluct
        return E

    def sample_amplitudes(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Husimi samples of the quantum mode's complex field amplitude."""
        rng = np.random.default_rng() if rng is None else rng
        if self.quantum_component is None:
            return np.zeros(n, complex)
        q = rng.normal(0.0, self.sigma_max, n)
        p = rng.normal(0.0, self.sigma_min, n)
        return (q + 1j * p) * np.exp(1j * self.theta)

    def sample_fields(self, n: int, t: np.ndarray, n_cycles: float, rng: Optional[np.random.Generator] = None):
        """List of vector fields, one per Husimi sample, and the sample amplitudes."""
        amps = self.sample_amplitudes(n, rng)
        return [self.field(t, n_cycles, delta=a) for a in amps], amps


def helicity_spectrum(Jx: np.ndarray, Jy: np.ndarray, t: np.ndarray, omega: float, orders: Sequence[int],
                      half_width: float = 0.3) -> dict:
    """Helicity-resolved spectrum of a planar current: ``S(Ω) = |FT[(J_x + iJ_y) w(t)]|²``
    with σ₊ at +qω and σ₋ at −qω; returns per-order yields and contrasts."""
    win = np.hanning(len(t))
    dt = float(t[1] - t[0])
    F = np.fft.fftfreq(len(t), dt) * 2 * np.pi
    S = np.abs(np.fft.fft((Jx + 1j * Jy) * win) * dt) ** 2
    plus, minus = {}, {}
    for q in orders:
        plus[int(q)] = float(S[np.abs(F / omega - q) < half_width].sum())
        minus[int(q)] = float(S[np.abs(F / omega + q) < half_width].sum())
    total = {q: plus[q] + minus[q] for q in plus}
    contrast = {q: (plus[q] - minus[q]) / max(total[q], 1e-300) for q in plus}
    return {"frequency": F, "spectrum": S, "convention": "current", "yield_plus": plus, "yield_minus": minus, "yield": total, "helicity_contrast": contrast,
            "spectrum_x": np.abs(np.fft.fft(Jx * win) * dt) ** 2, "spectrum_y": np.abs(np.fft.fft(Jy * win) * dt) ** 2}


def vector_response(medium: SBEMedium, field_xy: np.ndarray, t: np.ndarray, omega: float, orders: Sequence[int]) -> dict:
    """Run the semiconductor-Bloch engine with a vector field and return the
    currents and the helicity-resolved spectrum."""
    out = medium.propagate_vector(field_xy, t)
    spec = helicity_spectrum(out["current_x"], out["current_y"], t, omega, orders)
    return {"current_x": out["current_x"], "current_y": out["current_y"], "t": t, **spec}
