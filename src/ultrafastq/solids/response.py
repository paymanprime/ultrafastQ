# SPDX-License-Identifier: MIT
"""Crystals as response models of the theory core.

:class:`SolidResponse` implements ``qo_core.ResponseModel`` for a :class:`solids.medium.Material`, so that crystals go
through the same routes and ensemble levels as atoms (Gaussian and phase-space routes, the unbiased BSV estimators).

**The engine.** The band-basis SBE (``solids.sbe_bands``) for a material with a band model, or with a one-dimensional
tight-binding model without off-diagonal Wannier positions, which is converted by ``BandModel.from_tight_binding``.
Two- and three-dimensional models (Haldane, Kane-Mele) and models with Wannier position elements use the
velocity-gauge Wannier solver (``solids.sbe``) on the full k grid. It gives the total current and, for
two-dimensional models without position elements, the perpendicular (Hall) current, ``perpendicular_intensities``.
The time step must resolve the bandwidth: the Hall response of the Haldane model is 2.3 % off at bandwidth x dt = 1.9
and 0.3 % at 0.9.

**Observables:**
* ``harmonic_amplitudes``: i * coupling * P(q omega), the Fourier transform of the polarization P = int j dt of the
  physical current j = -j_total (electron charge -1); the definition used for atoms, with P as the dipole. It is
  computed from the current, as the radiated field (proportional to dj/dt) requires: P(Omega) = int j(t)
  exp(-i Omega t) dt / (i Omega). A polarization that the pulse leaves static (carriers displaced in the bands:
  P(end) != 0 while j(end) = 0) radiates nothing and adds nothing. No window function is applied (as for atoms, these
  are the amplitudes of the whole emission), and the propagation continues without field for ``decay_time`` after the
  window, so that the coherences left by the pulse radiate their free-induction decay inside the integral:
  ``free_decay`` (a.u.), by default ln(1e6) T2 of the material, at most one window, and none without dephasing (then
  the coherences ring without end and the amplitudes are those of the window). For ZnO (T2 = 1 fs) the default is
  571 a.u., 1.27 cycles at 3.25 um: the above-gap intensities of 8-cycle sin^2 shots at 0.13-0.65 V/A then agree
  within 1e-6 with the emission over four further cycles (within 1.4e-5 at orders 12-14 decades below the strongest
  above-gap order), while the window alone (``free_decay=0``), at whose end the
  current still rings at 1e-5 to 4e-5 of its peak, misses 0.01-0.3 % of them at 0.45-0.65 V/A, 3-9 % at 0.29 V/A
  and up to a factor 2 at 0.13-0.2 V/A.

The batch's ``meta`` holds ``free_decay`` (the decay time used) and ``end_current_fraction``, the largest |j(end)| /
max |j| over the fields at the end of the propagation: the ringing that the amplitudes leave out.

**Fields** are callables E(t) on the window [0, n_cycles * 2 pi / omega], evaluated only there (the field-free decay
sets them to zero after it). A pulse should have zero area, A(end) = 0 (a sin^2 envelope over an integer number of
cycles, at least two). A truncated pulse with a residual area changes the intraband current at the per-cent level: a
Gaussian truncated at 1.8 FWHM gives 3 % with ZnO's parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from ..qo_core.types import ResponseBatch

__all__ = ["SolidResponse", "SOLID_OBSERVABLES"]

SOLID_OBSERVABLES = ("harmonic_amplitudes", "harmonic_intensities", "intraband_intensities", "interband_intensities",
                     "perpendicular_intensities", "spectrum", "ionization")


@dataclass
class SolidResponse:
    material: object
    omega: float
    n_cycles: float = 8.0
    pts_per_cycle: int = 400
    orders: Sequence[int] = ()
    coupling: float = 1.0
    n_k: int = 128
    name: str = ""
    capabilities: frozenset = frozenset({"solid"})
    free_decay: Optional[float] = None

    def __post_init__(self):
        from .band_models import BandModel
        m = self.material
        self._band = getattr(m, "band_model", None)
        if self._band is None and m.model is not None and not getattr(m.model, "has_connection", False) and m.model.dim == 1:
            self._band = BandModel.from_tight_binding(m.model, getattr(m, "direction", None), n_occupied=m.n_occupied, name=m.name)
        if not self.name:
            self.name = f"solid:{m.name}" + (":band-basis" if self._band is not None else ":velocity-gauge")

    @property
    def t_grid(self) -> np.ndarray:
        T = self.n_cycles * 2 * np.pi / self.omega
        return np.linspace(0.0, T, int(round(self.n_cycles * self.pts_per_cycle)) + 1)

    @property
    def decay_time(self) -> float:
        """The field-free propagation after the window (a.u.): ``free_decay`` when given; by default ln(1e6) T2 of the
        material (the coherences left by the pulse decay a millionfold), at most one window length, and none without
        dephasing (module docstring)."""
        if self.free_decay is not None:
            return max(float(self.free_decay), 0.0)
        T2 = getattr(self.material, "T2", None)
        if T2 is None or not np.isfinite(float(T2)) or float(T2) <= 0:
            return 0.0
        return float(min(np.log(1e6) * float(T2), self.n_cycles * 2 * np.pi / self.omega))

    def _run(self, fn: Callable) -> dict:
        t = self.t_grid
        nw = t.size
        T, dt = float(t[-1]), float(t[1] - t[0])
        n_ext = int(np.ceil(self.decay_time / dt - 1e-9)) if self.decay_time > 0 else 0
        field = fn
        if n_ext:                                       # the field-free decay after the window
            t = np.concatenate([t, T + dt * np.arange(1, n_ext + 1)])
            field = _switched_off(fn, T)
        m = self.material
        if self._band is not None:
            from .sbe_bands import sbe_band_basis
            r = sbe_band_basis(self._band, field, t, n_k=self.n_k, T2=m.T2, T1=m.T1)
            per = self._band.period
            return {"t": r["t"], "j": -r["j_total"] / per, "j_intra": -r["j_intra"] / per, "j_inter": -r["j_inter"] / per,
                    "ionization": float(np.asarray(r["conduction"])[nw - 1]), "n_window": nw}
        from .sbe import sbe_velocity_gauge
        r = sbe_velocity_gauge(m.model, field, t, direction=m.direction, n_k=self.n_k, n_occupied=m.n_occupied, T2=m.T2, T1=m.T1)
        jperp = None
        if "current_vector" in r and m.model.dim == 2:
            e = np.array([1.0, 0.0]) if m.direction is None else np.asarray(m.direction, float) / np.linalg.norm(m.direction)
            jperp = np.asarray(r["current_vector"]) @ np.array([-e[1], e[0]])
        return {"t": np.asarray(r["t"]), "j": np.asarray(r["current"]), "j_intra": None, "j_inter": None, "j_perp": jperp,
                "ionization": float(np.asarray(r["conduction_population"])[nw - 1]), "n_window": nw}

    def _amplitudes(self, t, j) -> np.ndarray:
        """i * coupling * P(q omega) from the current (module docstring)."""
        q = np.asarray(self.orders, float)
        if np.any(q <= 0):
            raise ValueError("harmonic orders must be positive: the amplitude is the radiated field j(Omega) / (i Omega)")
        om = q * self.omega
        t = np.asarray(t, float)
        jt = np.asarray(j, float)
        return self.coupling * np.trapezoid(jt[None, :] * np.exp(-1j * np.outer(om, t)), t, axis=1) / om

    def response(self, fields: Sequence[Callable], observables: Sequence[str] = ("harmonic_intensities",)) -> ResponseBatch:
        for o in observables:
            if o not in SOLID_OBSERVABLES:
                raise ValueError(f"unknown observable {o!r}; available: {SOLID_OBSERVABLES}")
        if any(o.endswith(("amplitudes", "intensities")) for o in observables) and not len(self.orders):
            raise ValueError("harmonic amplitudes need `orders`")
        if any(o in ("intraband_intensities", "interband_intensities") for o in observables) and self._band is None:
            raise ValueError("the intraband/interband split needs the band-basis engine (no Wannier position elements)")
        rows = {o: [] for o in observables}
        axis = None
        end_current = 0.0
        for fn in fields:
            out = self._run(fn)
            t, j = out["t"], out["j"]
            end_current = max(end_current, float(abs(j[-1]) / max(np.max(np.abs(j)), 1e-300)))
            if "harmonic_amplitudes" in rows or "harmonic_intensities" in rows:
                amp = self._amplitudes(t, j)
                if "harmonic_amplitudes" in rows:
                    rows["harmonic_amplitudes"].append(amp)
                if "harmonic_intensities" in rows:
                    rows["harmonic_intensities"].append(np.abs(amp) ** 2)
            if "perpendicular_intensities" in rows:
                if out.get("j_perp") is None:
                    raise ValueError("the perpendicular current needs a two-dimensional model without Wannier position elements")
                rows["perpendicular_intensities"].append(np.abs(self._amplitudes(t, out["j_perp"])) ** 2)
            for part in ("intra", "inter"):
                key = f"{part}band_intensities"
                if key in rows:
                    rows[key].append(np.abs(self._amplitudes(t, out[f"j_{part}"])) ** 2)
            if "spectrum" in rows:
                from .sbe import harmonic_spectrum
                nw = out["n_window"]
                h, spec = harmonic_spectrum(t[:nw], j[:nw], self.omega)[:2]
                axis = np.asarray(h) if axis is None else axis
                rows["spectrum"].append(np.asarray(spec))
            if "ionization" in rows:
                rows["ionization"].append(float(out["ionization"]))
        return ResponseBatch({k: np.asarray(v) for k, v in rows.items()},
                             {"harmonics": axis, "orders": list(self.orders), "model": self.name, "free_decay": self.decay_time,
                              "end_current_fraction": end_current})


def _switched_off(fn: Callable, T: float) -> Callable:
    """The field ``fn`` on [0, T] and zero after it."""
    def f(t):
        t = np.asarray(t, float)
        return np.where(t <= T, np.asarray(fn(np.minimum(t, T)), float), 0.0)
    return f
