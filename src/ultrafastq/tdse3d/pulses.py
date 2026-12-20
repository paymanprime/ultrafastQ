# SPDX-License-Identifier: MIT
"""Pulses and gauge bookkeeping of the 3D solver.

The library's pulse is defined by its field, E(t) = E0 sin^2(pi t/tau) cos(omega t + phi), 0 <= t <= tau = 2 pi N_c/omega.
The velocity gauge needs A(t) = -int_0^t E dt'; with sin^2 = (1 - cos w1 t)/2, w1 = 2 pi/tau, and
int_0^t cos(a t' + phi) dt' = (sin(a t + phi) - sin phi)/a,

    A(t) = -E0 [ S(omega)/2 - S(omega + w1)/4 - S(omega - w1)/4 ],   S(a) = (sin(a t + phi) - sin phi)/a,

for 0 <= t <= tau, constant outside (t clamped to [0, tau]).  At phi = 0 this is the closed form of the Qprop driver and
of the cluster bridge (``docs/long_runs/qprop/uq/potentials_uq.hh``).  For an integer N_c >= 2 every S(a) vanishes at tau
(a tau is a multiple of 2 pi for a = omega and omega +- w1), so A(tau) = 0 for every carrier-envelope phase.  For N_c = 1,
omega - w1 = 0 and S(0) = t cos(phi) (the limit is taken explicitly), so A(tau) = E0 tau cos(phi) / 4; a non-integer N_c
also leaves a residual.  ``residual_vector_potential`` reports it.  The alternative vector-potential-defined pulse
A(t) = -(E0/omega) sin^2(pi t/tau) sin(omega t + phi) has A(tau) = 0 for every phase; its field is -dA/dt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt

__all__ = ["LibraryPulse", "VectorPotentialPulse", "FlatTopPulse"]


@dataclass(frozen=True)
class LibraryPulse:
    """The field-defined pulse of the library (default)."""
    E0: float
    omega: float
    n_cycles: float = 8.0
    cep: float = 0.0
    definition: str = "field"

    @property
    def tau(self) -> float:
        return 2 * np.pi * self.n_cycles / self.omega

    def field(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t)
        inside = (np.real(t) >= 0) & (np.real(t) <= self.tau)
        return np.where(inside, self.E0 * np.sin(np.pi * t / self.tau) ** 2 * np.cos(self.omega * t + self.cep), 0.0)

    def vector_potential(self, t: npt.ArrayLike) -> np.ndarray:
        tt = np.clip(np.real(np.asarray(t)), 0.0, self.tau) + 1j * np.imag(np.asarray(t, dtype=complex))
        tt = tt if np.iscomplexobj(t) else np.real(tt)
        w1 = 2 * np.pi / self.tau
        ph = self.cep

        def S(a: float) -> np.ndarray:
            if abs(a) < 1e-12 * self.omega:          # N_c = 1 makes omega - w1 = 0: the limit t cos(phi)
                return cast(np.ndarray, tt * np.cos(ph))
            return cast(np.ndarray, (np.sin(a * tt + ph) - np.sin(ph)) / a)
        return cast(np.ndarray, -self.E0 * (0.5 * S(self.omega) - 0.25 * S(self.omega + w1) - 0.25 * S(self.omega - w1)))

    def residual_vector_potential(self) -> float:
        """A(tau): zero for an integer number of cycles at phi = 0; reported as a momentum shift otherwise."""
        return float(self.vector_potential(np.array([self.tau]))[0])


@dataclass(frozen=True)
class VectorPotentialPulse:
    """The vector-potential-defined pulse A(t) = -(E0/omega) sin^2(pi t/tau) sin(omega t + phi): A(tau) = 0 for every phase."""
    E0: float
    omega: float
    n_cycles: float = 8.0
    cep: float = 0.0
    definition: str = "vector potential"

    @property
    def tau(self) -> float:
        return 2 * np.pi * self.n_cycles / self.omega

    def vector_potential(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t)
        inside = (np.real(t) >= 0) & (np.real(t) <= self.tau)
        return np.where(inside, -(self.E0 / self.omega) * np.sin(np.pi * t / self.tau) ** 2 * np.sin(self.omega * t + self.cep), 0.0)

    def field(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t)
        inside = (np.real(t) >= 0) & (np.real(t) <= self.tau)
        s, c = np.sin(np.pi * t / self.tau), np.cos(np.pi * t / self.tau)
        dA = -(self.E0 / self.omega) * (2 * s * c * np.pi / self.tau * np.sin(self.omega * t + self.cep)
                                         + s**2 * self.omega * np.cos(self.omega * t + self.cep))
        return np.where(inside, -dA, 0.0)

    def residual_vector_potential(self) -> float:
        return 0.0


@dataclass(frozen=True)
class FlatTopPulse:
    """A field F0 sin^2-ramped over ``ramp`` (a.u.), then constant in amplitude until ``duration``, times cos(omega t)
    (omega = 0: a static field).  For validation (static rates, one-photon cross-sections); the length gauge needs only
    the field.  ``n_cycles`` is duration * omega / (2 pi) for the solver's time grid (or ``duration`` / 2 pi for a static
    field, with omega taken as 1)."""
    F0: float
    omega: float
    ramp: float
    duration: float
    definition: str = "flat top"
    ramp_down: bool = False

    @property
    def tau(self) -> float:
        return float(self.duration)

    @property
    def n_cycles(self) -> float:
        w = self.omega if self.omega > 0 else 1.0
        return self.duration * w / (2 * np.pi)

    def field(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t, float)
        env = np.where(t < self.ramp, np.sin(0.5 * np.pi * np.clip(t, 0, None) / self.ramp) ** 2, 1.0)
        if self.ramp_down:
            env = np.where(t > self.duration - self.ramp,
                           np.sin(0.5 * np.pi * np.clip(self.duration - t, 0, None) / self.ramp) ** 2, env)
        env = np.where((t >= 0) & (t <= self.duration), env, 0.0)
        return self.F0 * env * (np.cos(self.omega * t) if self.omega > 0 else 1.0)

    def vector_potential(self, t: npt.ArrayLike) -> np.ndarray:
        """A(t) = -int_0^t E dt' (tabulated once on a fine grid; constant after the pulse)."""
        if not hasattr(self, "_tab"):
            tt = np.linspace(0.0, self.duration, 200001)
            E = self.field(tt)
            A = -np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * np.diff(tt))])
            object.__setattr__(self, "_tab", (tt, A))
        tt, A = self._tab  # type: ignore[attr-defined]  # a cache set on the frozen instance, not a dataclass field
        return cast(np.ndarray, np.interp(np.asarray(t, float), tt, A))


@dataclass(frozen=True)
class TwoColourPulse:
    """E0 env(t) [cos(omega t) + eps cos(2 omega t + phi)]: a flat top with sin^2 ramps of ``ramp_cycles`` (a weak
    second harmonic that breaks the inversion symmetry). ``n_cycles`` is the total duration in cycles of omega, for the
    solver's time grid. The length gauge needs only the field."""
    E0: float
    omega: float
    n_cycles: float
    eps: float = 0.0
    phi: float = 0.0
    ramp_cycles: float = 2.0
    definition: str = "two-colour flat top"

    @property
    def tau(self) -> float:
        return 2 * np.pi * self.n_cycles / self.omega

    def envelope(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t, float)
        tr = 2 * np.pi * self.ramp_cycles / self.omega
        up = np.sin(0.5 * np.pi * np.clip(t / tr, 0, 1)) ** 2
        down = np.sin(0.5 * np.pi * np.clip((self.tau - t) / tr, 0, 1)) ** 2
        return np.where((t >= 0) & (t <= self.tau), up * down, 0.0)

    def field(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t, float)
        return self.E0 * self.envelope(t) * (np.cos(self.omega * t) + self.eps * np.cos(2 * self.omega * t + self.phi))
