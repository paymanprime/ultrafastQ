# SPDX-License-Identifier: MIT
"""Crystals as media of the ensemble layer: a :class:`Material` and its :class:`CrystalMedium`.

``CrystalMedium.response(E0, omega, ...)`` drives the material's multi-band SBE (velocity gauge) with a sin^2 pulse of
peak field E0 (or the waveform ``field_fn``) along the material's polarization direction, and returns the emitted
spectrum |omega j(omega)|^2 against harmonic order, with the final conduction population as ``ionization_fraction``.
A field above the material's damage threshold is not extrapolated silently: the result carries
``validity = "beyond damage threshold"``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .sbe import harmonic_spectrum, sbe_velocity_gauge
from .tight_binding import TightBinding

__all__ = ["Material", "CrystalMedium"]

AU_INTENSITY = 3.50944758e16


@dataclass
class Material:
    name: str
    model: Optional[TightBinding]
    n_occupied: int = 1
    T2: Optional[float] = None                 # a.u. (interband dephasing)
    T1: Optional[float] = None                 # a.u. (population relaxation)
    damage_threshold_wcm2: Optional[float] = None
    direction: Optional[tuple] = None
    references: tuple = ()
    meta: dict = field(default_factory=dict)
    band_model: Optional[object] = None        # a solids.band_models.BandModel (band-basis SBE), e.g. a k.p model


@dataclass
class CrystalMedium:
    material: Material
    n_k: int = 96
    name: str = "crystal"

    def max_field_amplitude(self):
        """The damage field (ensembles clip or exclude shots beyond it, ``damage_policy`` of run_experiment)."""
        t = self.material.damage_threshold_wcm2
        return None if t is None else float(np.sqrt(t / AU_INTENSITY))

    def response(self, E0: float, omega: float, *, n_cycles: float = 8.0, pts_per_cycle: int = 200, field_fn=None,
                 cep: float = 0.0, **kw) -> dict:
        T = n_cycles * 2 * np.pi / omega
        t = np.linspace(0.0, T, int(n_cycles * pts_per_cycle) + 1)
        if field_fn is None:
            def field_fn(tt):
                tt = np.asarray(tt, float)
                return E0 * np.sin(np.pi * tt / T) ** 2 * np.cos(omega * tt + cep)
        m = self.material
        r = sbe_velocity_gauge(m.model, field_fn, t, direction=m.direction, n_k=self.n_k, n_occupied=m.n_occupied, T2=m.T2, T1=m.T1)
        h, s = harmonic_spectrum(r["t"], r["current"], omega)
        thr = m.damage_threshold_wcm2
        validity = "beyond damage threshold" if (thr is not None and E0**2 * AU_INTENSITY > thr) else "ok"
        return {"harmonics": h, "spectrum": s, "amplitude": None, "ionization_fraction": float(r["conduction_population"][-1]),
                "current": r["current"], "t": r["t"], "validity": validity, "material": m.name, "convention": "current_derivative"}
