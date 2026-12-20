# SPDX-License-Identifier: MIT
"""Single-shot saturation of a crystal, with validity.

**Breakdown.** Carriers excited by a shot screen the field once their density reaches the critical plasma density, at
which the plasma frequency of carriers of mass m* equals the driver's frequency,

    n_c = eps0 m* omega^2 / e^2 = m* omega^2 / (4 pi) in atomic units = 1.1149e21 (m*/m_e) / lambda[um]^2 cm^-3.

The SBE omit this back-reaction, so beyond n_c a shot is outside the model. The effective mass m* is the conduction
band's curvature at its minimum, from the material's band model. The carrier density is the excited fraction times
the density of valence states, ``electrons_per_cell_per_band`` / ``cell_volume_A3`` (material meta).

**The excited fraction that counts.** It must be the zone average without phenomenological dephasing.
* A one-dimensional cut through the minimum gap overstates it for ZnO. Its transverse average uses the
  Gamma-K and Gamma-A bands as gap offsets and recomputes the k.p dipole: a line at the transverse momentum k_perp is
  the line through Gamma with the gap raised by the offset of k_perp, so the zone average is a quadrature over the
  gap offset (``theory.bloch_quantum_optics.transverse_gap_quadrature``: the offsets of a periodic grid of the
  transverse zone, grouped into classes of equal width, one line per class).
* Without dephasing the excited fraction of a line oscillates with its gap offset (multiphoton resonances), so the
  quadrature needs classes finer than that period; ``population_estimate`` propagates 256 lines by default, drawn
  from 256 x 256 transverse momenta.
* A dephasing time of 1 fs turns virtual into real population (the check
  ``solids/zone_average_and_dephasing_set_the_carrier_density`` gives the factor at 0.3 V/A). It belongs to the
  spectra, not to the carrier density.
``population_estimate`` therefore propagates the zone-averaged lines without dephasing.

**The verdict** (``single_shot_validity``):
* ``"valid"`` below 0.1 n_c;
* ``"marginal"`` up to n_c;
* ``"breakdown"`` beyond n_c, or beyond the material's damage threshold when one is stated.

**The end of a solid spectrum** (``solid_harmonic_end``): the highest harmonic order whose intensity lies within 2.5
decades of the largest intensity above the gap order. This is the clamp's measure, with the plateau taken above the gap,
because below the gap the spectrum falls through its perturbative orders.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

__all__ = ["effective_mass", "critical_fraction", "kp_transverse_lines", "population_estimate", "single_shot_validity",
           "solid_harmonic_end", "single_shot_scan"]

_VPA = 1 / 51.422067


def effective_mass(band_model, band: Optional[int] = None) -> float:
    """m* of the band ``band`` (default: the lowest conduction band) at its minimum, from the tabulated energies."""
    b = band_model.n_occupied if band is None else int(band)
    e = band_model.energies[:, b]
    i = int(np.argmin(e))
    n = e.size
    dk = band_model.k[1] - band_model.k[0]
    curv = (e[(i + 1) % n] - 2 * e[i] + e[(i - 1) % n]) / dk**2
    return float(1.0 / curv)


def critical_fraction(material, omega: float) -> dict:
    """The excited fraction at which the carrier density reaches the critical plasma density n_c = m* omega^2 / (4 pi)
    (atomic units), the density at which the plasma frequency sqrt(4 pi n / m*) of the carriers equals omega."""
    meta = material.meta
    if "cell_volume_A3" not in meta:
        raise ValueError(f"{material.name}: no cell volume in the material data; the breakdown criterion needs it")
    m = effective_mass(material.band_model)
    lam_um = 2 * math.pi * 137.035999 / omega * 0.0529177210903e-3       # wavelength in um
    n_c = m * omega**2 / (4 * math.pi) / (0.529177210903e-8) ** 3         # bohr^-3 -> cm^-3
    rho = meta.get("electrons_per_cell_per_band", 2.0) / (meta["cell_volume_A3"] * 1e-24)
    return {"fraction": n_c / rho, "critical_density_cm3": n_c, "effective_mass": m, "states_per_cm3": rho, "wavelength_um": lam_um}


def _kp_zone_quadrature(material, n_points: int, n_lines: int, endpoint: bool = False) -> tuple:
    """(the bands of the line through Gamma, gap offsets, weights) of a k.p material's transverse zone average."""
    from ..theory.bloch_quantum_optics import transverse_gap_offsets, transverse_gap_quadrature, zno_bands
    d, others = material.meta["kp_bands"]
    transverse = tuple(zno_bands(o) for o in others)
    if not n_points:
        return zno_bands(d), np.zeros(1), np.ones(1)
    if endpoint:
        offs = transverse_gap_offsets(transverse, int(n_points), endpoint=True)
        return zno_bands(d), offs, np.full(offs.size, 1.0 / offs.size)
    offs, wts = transverse_gap_quadrature(transverse, int(n_points), int(n_lines))
    return zno_bands(d), offs, wts


def kp_transverse_lines(material, n_points: int = 256, n_lines: int = 64, *, endpoint: bool = False) -> list:
    """The zone average of a k.p material as weighted lines ``[(band model, weight), ...]``: two-band lines with the
    gap raised by the transverse offsets and the k.p dipole recomputed.

    The transverse zone is sampled on the periodic grid of ``n_points`` momenta per direction, whose gap offsets are
    grouped into ``n_lines`` classes of equal width, one line per class at the mean offset of its momenta, weighted
    by their share of the zone (``theory.bloch_quantum_optics.transverse_gap_quadrature``). The default suits
    spectra with dephasing, which vary smoothly with the gap offset; the dephasing-free carrier density needs finer
    classes (``population_estimate``). ``n_points=0`` keeps the line through Gamma alone.

    ``endpoint=True`` returns instead the ``n_points`` x ``n_points`` lines of the closed grid that holds both zone
    edges, with equal weights: the 25 lines (``n_points=5``) of the stored zone-averaged spectra of ZnO
    (docs/long_runs/2026-10-10_bunching_photoelectrons), whose average counts the zone edge twice."""
    from ..theory.bloch_quantum_optics import TightBindingBands
    from .band_models import BandModel
    base, offs, wts = _kp_zone_quadrature(material, n_points, n_lines, endpoint)
    lines = []
    for off, wt in zip(offs, wts):
        b = TightBindingBands(base.alpha_v, base.alpha_c, base.lattice, base.kane, base.gap + float(off), name=f"{base.name} +{off:.3g}")
        lines.append((BandModel.from_kp_two_band(b), float(wt)))
    return lines


def population_estimate(material, omega: float, peak_field: float, *, n_cycles: float = 8.0, pts_per_cycle: int = 200, n_k: int = 96,
                        n_points: int = 256, n_lines: int = 256) -> float:
    """The zone-averaged excited fraction at the end of a sin^2 shot of local peak field ``peak_field`` (a.u.),
    without dephasing (see the module docstring).

    For a k.p material the transverse zone is averaged by the quadrature over the gap offset: ``n_lines`` classes of
    the offsets of ``n_points`` x ``n_points`` transverse momenta, all propagated together
    (``theory.bloch_quantum_optics.bloch_lines``). Any other material is its one line."""
    T = n_cycles * 2 * np.pi / omega
    t = np.linspace(0.0, T, int(round(n_cycles * pts_per_cycle)) + 1)

    def f(tt):
        return peak_field * np.sin(np.pi * np.asarray(tt) / T) ** 2 * np.cos(omega * np.asarray(tt))
    if "kp_bands" not in material.meta:
        from .sbe_bands import sbe_band_basis
        return float(sbe_band_basis(material.band_model, f, t, n_k=n_k, T2=None)["excited_fraction"])
    from ..theory.bloch_quantum_optics import bloch_lines
    base, offs, wts = _kp_zone_quadrature(material, n_points, n_lines)
    E = f(t)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * (t[1] - t[0]))])
    return float(bloch_lines(base, t, E, A, offsets=offs, weights=wts, t2=None, n_k=n_k)["excited_fraction"])


def single_shot_validity(material, omega: float, peak_field: float, intensity_wcm2: Optional[float] = None, **kw) -> dict:
    cf = critical_fraction(material, omega)
    frac = population_estimate(material, omega, peak_field, **kw)
    ratio = frac / cf["fraction"]
    verdict = "valid" if ratio < 0.1 else ("marginal" if ratio < 1.0 else "breakdown")
    thr = material.damage_threshold_wcm2
    if thr is not None and intensity_wcm2 is not None and intensity_wcm2 > thr:
        verdict = "breakdown"
    return {"verdict": verdict, "excited_fraction": frac, "critical_fraction": cf["fraction"], "ratio_to_critical": ratio,
            "critical_density_cm3": cf["critical_density_cm3"], "effective_mass": cf["effective_mass"]}


def solid_harmonic_end(orders: Sequence[float], intensities: Sequence[float], q_gap: float, decades: float = 2.5) -> float:
    """The highest order within ``decades`` of the largest intensity above the gap order (log-linear interpolation to
    the crossing); nan if no order lies above the gap."""
    q = np.asarray(orders, float)
    y = np.log10(np.maximum(np.asarray(intensities, float), 1e-300))
    above = q > q_gap
    if not np.any(above):
        return float("nan")
    top = float(np.max(y[above]))
    ok = np.nonzero(above & (y >= top - decades))[0]
    k = int(ok[-1])
    if k + 1 < q.size and y[k + 1] < top - decades:
        return float(np.interp(top - decades, [y[k + 1], y[k]], [q[k + 1], q[k]]))
    return float(q[k])


def single_shot_scan(material, omega: float, fields_vpa: Sequence[float], orders: Sequence[int], *, n_cycles: float = 8.0,
                     pts_per_cycle: int = 300, n_k: int = 128, validity: bool = True) -> list:
    """Per local peak field (V/A): the harmonic intensities (total, intraband, interband) with the material's T2,
    their ends above the gap, the excited fraction of the spectral run, and the validity verdict from the
    zone-averaged, dephasing-free population."""
    from .response import SolidResponse
    sr = SolidResponse(material, omega, n_cycles=n_cycles, pts_per_cycle=pts_per_cycle, orders=list(orders), n_k=n_k)
    T = n_cycles * 2 * np.pi / omega
    q_gap = material.band_model.gap_range()[0] / omega
    out = []
    for F in fields_vpa:
        def f(t, F=F):
            return F * _VPA * np.sin(np.pi * np.asarray(t) / T) ** 2 * np.cos(omega * np.asarray(t))
        b = sr.response([f], ("harmonic_intensities", "intraband_intensities", "interband_intensities", "ionization"))
        row = {"field_vpa": float(F), "orders": list(orders), "intensities": b["harmonic_intensities"][0],
               "intraband": b["intraband_intensities"][0], "interband": b["interband_intensities"][0],
               "excited_fraction_spectral_run": float(b["ionization"][0]),
               "end": solid_harmonic_end(orders, b["harmonic_intensities"][0], q_gap),
               "end_intraband": solid_harmonic_end(orders, b["intraband_intensities"][0], q_gap),
               "end_interband": solid_harmonic_end(orders, b["interband_intensities"][0], q_gap)}
        if validity:
            row["validity"] = single_shot_validity(material, omega, F * _VPA, n_cycles=n_cycles)
        out.append(row)
    return out
