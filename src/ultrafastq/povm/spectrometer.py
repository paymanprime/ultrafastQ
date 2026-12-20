# SPDX-License-Identifier: MIT
"""XUV spectrometer response for recorded high-harmonic spectra.

A recorded spectrum is the emitted one times the transmission of the metal filters, the grating efficiency and the
detector quantum efficiency, all functions of photon energy.  The recorded end is the highest harmonic order whose
signal lies above the noise floor, set by the dynamic range below the brightest recorded harmonic.  It can differ from
the source-side end (the -25 dB end of the emitted spectrum) when a filter edge or the grating cuts the spectrum.

The curves here are *representative*, smooth analytic forms with the edges that decide which orders pass:

* filters: aluminium (window from its plasma edge near 17 eV to the L2,3 edge at 72.7 eV), zirconium (about 60 eV to
  its M4,5 edge near 180 eV), carbon (about 110 eV to the K edge at 284 eV); in-band transmission ``exp(-d/l_in)`` and
  a floor ``exp(-d/l_out)`` beyond the edges, for a thickness ``d`` (for 200 nm of aluminium about -35 dB just above
  the edge, so a spectrometer with more dynamic range still registers orders beyond it; real filters become more
  transparent again far above an edge, which this form does not follow);
* a flat-field grating whose first-order efficiency peaks at ``e_peak``;
* a back-illuminated CCD without coating.

Measured curves (for example from the CXRO tables and the manufacturers' data) should replace them for a given
apparatus: :class:`SpectrometerResponse` accepts any callables of photon energy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

__all__ = ["FILTER_WINDOWS", "filter_transmission", "grating_efficiency", "ccd_quantum_efficiency",
           "SpectrometerResponse", "recorded_end", "SpectrometerDetector", "from_spectrometer",
           "recorded_end_uncertain"]

HBAR_OMEGA_800_EV = 1.5498

#: representative filter windows: (low edge eV, absorption edge eV, in-band 1/e length nm, out-of-band 1/e length nm)
FILTER_WINDOWS = {"Al": (17.0, 72.7, 290.0, 25.0), "Zr": (60.0, 180.0, 220.0, 40.0), "C": (110.0, 284.0, 150.0, 20.0)}


def _window(e, lo, hi, w_lo=0.03, w_hi=0.005):
    """Smooth box in log photon energy: a gradual low-energy onset (relative width ``w_lo``) and a sharp absorption
    edge (``w_hi``, a few tenths of an eV, as for the aluminium L2,3 edge)."""
    from scipy.special import expit
    x = np.log(np.maximum(np.asarray(e, float), 1e-6))
    return expit((x - np.log(lo)) / w_lo) * expit(-(x - np.log(hi)) / w_hi)


def filter_transmission(material: str, thickness_nm: float, photon_ev) -> np.ndarray:
    """Representative transmission of a metal filter of ``thickness_nm`` at ``photon_ev`` (see :data:`FILTER_WINDOWS`).

    The model holds inside a filter's window and up to a little above its absorption edge: above the edge it keeps the
    out-of-band attenuation length, whereas a real filter transmits again further up as its absorption falls (a
    200-nm aluminium filter passes tens of per cent near 200 eV). Use tabulated attenuation lengths (CXRO) there."""
    lo, hi, l_in, l_out = FILTER_WINDOWS[material]
    w = _window(photon_ev, lo, hi)
    t_in, t_out = np.exp(-thickness_nm / l_in), np.exp(-thickness_nm / l_out)
    return t_out + (t_in - t_out) * w


def grating_efficiency(photon_ev, e_peak: float = 60.0, peak: float = 0.12, width: float = 0.8) -> np.ndarray:
    """Representative first-order efficiency of a flat-field grating, log-normal in photon energy around ``e_peak``."""
    x = np.log(np.maximum(np.asarray(photon_ev, float), 1e-6) / e_peak)
    return peak * np.exp(-(x / width) ** 2)


def ccd_quantum_efficiency(photon_ev) -> np.ndarray:
    """Representative quantum efficiency of a back-illuminated CCD without coating (about 0.3 at 20 eV, 0.7 at 300 eV)."""
    e = np.asarray(photon_ev, float)
    return 0.25 + 0.5 * (1.0 - np.exp(-e / 120.0))


@dataclass
class SpectrometerResponse:
    """Product of filter transmissions, grating efficiency and detector quantum efficiency (callables of photon energy).
    ``filters``: sequence of (material, thickness_nm); ``grating``/``detector``: callables or None (unity)."""
    filters: Sequence[tuple] = field(default_factory=lambda: (("Al", 200.0),))
    grating: Callable | None = grating_efficiency
    detector: Callable | None = ccd_quantum_efficiency

    @property
    def name(self) -> str:
        """What the response multiplies, as a card prints it: its filters (material and thickness), then the grating
        and the detector's quantum efficiency when they are set ("Al 200 nm, grating, detector QE")."""
        parts = [f"{mat} {float(d):g} nm" for mat, d in self.filters]
        parts += [p for p, f in (("grating", self.grating), ("detector QE", self.detector)) if f is not None]
        return ", ".join(parts) or "unity"

    def __call__(self, photon_ev) -> np.ndarray:
        e = np.asarray(photon_ev, float)
        r = np.ones_like(e)
        for mat, d in self.filters:
            r = r * filter_transmission(mat, d, e)
        if self.grating is not None:
            r = r * self.grating(e)
        if self.detector is not None:
            r = r * self.detector(e)
        return r


def recorded_end(harmonics, spectrum, *, photon_ev_per_order: float = HBAR_OMEGA_800_EV,
                 response: Callable | None = None, dynamic_range_db: float = 30.0, q_min: float = 3.0) -> dict:
    """Highest harmonic order whose recorded signal (``spectrum x response``, maximized over each order's width) lies
    within ``dynamic_range_db`` of the brightest recorded order.  Returns the order, the photon energy, and the
    recorded spectrum's envelope; ``response=None`` gives the flat (ideal) spectrometer."""
    h = np.asarray(harmonics, float)
    s = np.asarray(spectrum, float)
    e = h * photon_ev_per_order
    rec = s * (response(e) if response is not None else 1.0)
    orders = np.arange(int(np.ceil(q_min)), int(np.floor(h.max())) + 1)
    env = np.array([rec[(h >= q - 0.5) & (h < q + 0.5)].max() if np.any((h >= q - 0.5) & (h < q + 0.5)) else 0.0 for q in orders])
    if not np.any(env > 0):
        return {"order": None, "photon_ev": None, "orders": orders, "envelope": env}
    floor = env.max() * 10 ** (-dynamic_range_db / 10.0)
    above = np.nonzero(env >= floor)[0]
    q_end = float(orders[above[-1]])
    return {"order": q_end, "photon_ev": q_end * photon_ev_per_order, "orders": orders, "envelope": env}


@dataclass
class SpectrometerDetector:
    """A spectrometer acting on an emitted harmonic spectrum: response (filters, grating, detector), Gaussian resolution
    of ``resolution_orders`` FWHM in harmonic order, optional saturation of the detector at ``saturation`` (in units of
    the brightest recorded order), and a noise floor ``dynamic_range_db`` below the brightest recorded order at or above
    ``q_min``. ``record`` returns the recorded spectrum and its end."""
    photon_ev_per_order: float = HBAR_OMEGA_800_EV
    response: Callable | None = None
    resolution_orders: float = 0.0
    dynamic_range_db: float = 30.0
    saturation: float | None = None
    q_min: float = 11.0

    def record(self, harmonics, spectrum) -> dict:
        h = np.asarray(harmonics, float)
        s = np.asarray(spectrum, float)
        rec = s * (self.response(h * self.photon_ev_per_order) if self.response is not None else 1.0)
        if self.resolution_orders > 0:
            dh = float(np.median(np.diff(h)))
            sig = self.resolution_orders / 2.3548200450309493 / dh
            half = int(np.ceil(5 * sig))
            k = np.exp(-0.5 * (np.arange(-half, half + 1) / sig) ** 2)
            rec = np.convolve(rec, k / k.sum(), mode="same")
        sel = h >= self.q_min
        top = float(rec[sel].max()) if np.any(sel) else float(rec.max())
        if self.saturation is not None:
            rec = np.minimum(rec, float(self.saturation) * top)
            top = float(rec[sel].max()) if np.any(sel) else float(rec.max())
        floor = top * 10 ** (-self.dynamic_range_db / 10.0)
        end = recorded_end(h, rec, photon_ev_per_order=self.photon_ev_per_order, response=None,
                           dynamic_range_db=self.dynamic_range_db, q_min=self.q_min)
        return {"harmonics": h, "recorded": np.maximum(rec, floor), "floor": floor, "end_order": end["order"],
                "end_ev": end["photon_ev"]}


def from_spectrometer(photon_ev_per_order: float = HBAR_OMEGA_800_EV, *, response: Callable | None = None,
                      resolution_orders: float = 0.0, dynamic_range_db: float = 30.0, saturation: float | None = None,
                      q_min: float = 11.0) -> SpectrometerDetector:
    """A spectrometer detector for emitted spectra (see :class:`SpectrometerDetector`)."""
    return SpectrometerDetector(photon_ev_per_order, response, resolution_orders, dynamic_range_db, saturation, q_min)


def recorded_end_uncertain(harmonics, spectrum, *, photon_ev_per_order: float = HBAR_OMEGA_800_EV,
                           response: Callable | None = None, dynamic_range_db: float = 30.0,
                           dynamic_range_span: tuple = (20.0, 40.0), resolution_orders: float = 0.0,
                           resolution_span: tuple = (0.0, 1.0), q_min: float = 11.0, label: str = ""):
    """The recorded end through ``from_spectrometer`` as an ``uq.UncertainValue``: the value at the nominal dynamic
    range and resolution, with two contributions kept as ranges: the dynamic range over ``dynamic_range_span`` (a
    definition: what the detector can record) and the spectral resolution over ``resolution_span`` (FWHM in orders; a
    model contribution)."""
    from ..uq import Budget, Contribution, UncertainValue

    def end(dr, res):
        return float(from_spectrometer(photon_ev_per_order, response=response, resolution_orders=res, dynamic_range_db=dr,
                                       q_min=q_min).record(harmonics, spectrum)["end_order"])
    v = end(dynamic_range_db, resolution_orders)
    dr = [end(d, resolution_orders) for d in dynamic_range_span]
    rs = [end(dynamic_range_db, r) for r in resolution_span]
    contribs = (Contribution(f"dynamic range {dynamic_range_span[0]:g}-{dynamic_range_span[1]:g} dB", "definition",
                             max(v - min(dr + [v]), 0.0), max(max(dr + [v]) - v, 0.0)),
                Contribution(f"resolution {resolution_span[0]:g}-{resolution_span[1]:g} orders", "model",
                             max(v - min(rs + [v]), 0.0), max(max(rs + [v]) - v, 0.0)))
    return UncertainValue(v, Budget(contribs), (), label or "recorded end")
