# SPDX-License-Identifier: MIT
"""Quantitative rescattering from the FE-DVR continuum.

The strong-field approximation gets the returning electron wave packet right and its last step wrong: it recombines (or
rescatters) the electron as a plane wave.  Quantitative rescattering (QRS; Morishita, Le, Chen and Lin, PRL 100, 013903
(2008); Le, Lucchese, Tonzani, Morishita and Lin, PRA 80, 013401 (2009)) keeps the SFA's wave packet and replaces the
last step by the exact one of the target:

* **harmonics** -- D(omega) = W(E) d(E), E = omega - I_p: the SFA's amplitude divided by its own recombination dipole is
  the wave packet W, and the exact dipole of the target multiplies it back.  :func:`qrs_factor` returns
  C = d_exact / d_SFA with d_exact = <psi_0|z|psi_k^(+)> from the continuum states of
  :mod:`ultrafastq.tdse3d.continuum` (the electron arrives along the field with momentum k = sqrt(2E)), and
  :func:`qrs_response` applies it to an SFA spectrum (amplitudes times C, intensities times |C|^2; below the threshold
  the harmonics are left as the SFA gives them).  For hydrogen with the SFA's hydrogenic dipole, |C|^2 is the ratio of
  Stobbe's cross-section to the plane-wave one that :mod:`~ultrafastq.semiclassical.coulomb_sfa` applies, and the phase
  of C is the Coulomb phase of the p wave; with the plane-wave continuum on the same quadrature C = 1 identically
  (consistency cell qrs-sfa-identity).
* **photoelectrons** -- the back-rescattered plateau is the returning flux times the elastic differential cross-section
  at the return energy.  :func:`backscatter_map` gives the classical return energies of the electrons that leave along
  the axis with a given final energy (2 U_p (sin phi_b - sin phi_r)^2 and 2 U_p (2 sin phi_r - sin phi_b)^2), and
  :func:`plateau_factor` the ratio of the exact backscattering cross-section of the potential
  (:func:`~ultrafastq.tdse3d.continuum.elastic_amplitude`) to the first-Born one that the SFA of
  :mod:`~ultrafastq.semiclassical.sfa_photoelectrons` uses, averaged over the final-energy window with the tunnelling
  weight of each birth.

Molecular targets (several channels with Dyson orbitals and channel phases) need a multichannel extension;
here the target is a central potential and one bound orbital (for a p shell, its m = 0 member, the only one that
recombines with an electron returning along the axis).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

__all__ = ["qrs_factor", "qrs_response", "backscatter_map", "born_backscattering", "plateau_factor"]


def _sfa_dipole(model: Union[str, Callable], Ip: float) -> Callable:
    from .saddlepoint import GaussianBound, Hydrogenic1s
    if callable(model):
        return model
    if model == "hydrogenic":
        return Hydrogenic1s(Ip).dipole
    if model == "gaussian":
        return GaussianBound(Ip).dipole
    raise ValueError("sfa_dipole: 'hydrogenic', 'gaussian', 'plane_wave' or a function of the momentum")


def qrs_factor(potential: Any, n: int, l: int, harmonics: Sequence[float], omega: float, *, Ip: Optional[float] = None,
               sfa_dipole: Union[str, Callable] = "hydrogenic", continuum_potential: Any = None, grid=None,
               n_ground: Optional[int] = None, form: str = "length") -> dict:
    """The recombination factor C(q) = d_exact(k) / d_SFA(k) at the harmonic orders ``harmonics`` of ``omega``, with
    k = sqrt(2 (q omega - I_p)) and I_p the SFA's ionization potential (default: the binding energy of the (n, l) state of
    ``potential``).  ``d_exact`` is <psi_0|z|psi_k^(+)> of the (n, l, m = 0) state of ``potential`` with the scattering
    states of ``continuum_potential`` (default the same potential; a potential without any interaction gives the plane
    waves); ``sfa_dipole`` is the SFA's recombination dipole: ``"hydrogenic"`` (the default of
    ``semiclassical.sfa``), ``"gaussian"``, ``"plane_wave"`` (the plane-wave dipole of the same bound state) or a function
    of k.  Returns ``C`` (zero below the threshold, where ``above`` is False), ``d_exact``, ``d_sfa``, ``d_plane_wave``,
    the photoelectron energies and the bound energy."""
    from ..tdse3d.continuum import continuum_grid, recombination_dipole
    q = np.asarray(harmonics, float)
    Eg = None
    if Ip is None:
        from ..tdse3d.continuum import _bound
        g0 = grid if grid is not None else continuum_grid(potential, [1.0], lmax=l + 1)
        Eg, _ = _bound(potential, g0, n, l, n_ground)
        Ip = -Eg
    E = q * omega - float(Ip)
    above = E > 1e-6
    out = {"C": np.zeros(q.size, complex), "d_exact": np.full(q.size, np.nan + 0j), "d_sfa": np.full(q.size, np.nan + 0j),
           "d_plane_wave": np.full(q.size, np.nan + 0j), "E": E, "above": above, "Ip": float(Ip)}
    if not above.any():
        return out
    Ea = E[above]
    cp = potential if continuum_potential is None else continuum_potential
    gr = grid if grid is not None else continuum_grid(cp, Ea, lmax=l + 1)
    if cp is not potential:
        # the bound state of the target on the continuum's grid, the continuum of the other potential
        from ..tdse3d.continuum import _bound, _cos_coupling, radial_dipole, scattering_state
        Eb, cb = _bound(potential, gr, n, l, n_ground)
        pref = (2 * np.pi) ** -1.5 * 4 * np.pi
        dx = np.zeros(Ea.size, complex)
        for lp in (l - 1, l + 1):
            if lp < 0:
                continue
            ang = math.sqrt((2 * lp + 1) / (4 * np.pi)) * _cos_coupling(l, lp, 0)
            for i, e in enumerate(Ea):
                st = scattering_state(cp, float(e), lp, grid=gr)
                R = radial_dipole(cb, st) / math.sqrt(2.0 / (np.pi * st.k))
                dx[i] += pref * (1j**lp) * np.exp(1j * st.total_phase) * ang * R / st.k
        out["bound_energy"] = Eb
    else:
        rd = recombination_dipole(potential, n, l, Ea, grid=gr, n_ground=n_ground, form=form)
        dx = rd["d"]
        out["bound_energy"] = rd["bound_energy"]
    pw = recombination_dipole(potential, n, l, Ea, grid=gr, n_ground=n_ground, plane_wave=True)["d"]
    ds = pw if (isinstance(sfa_dipole, str) and sfa_dipole == "plane_wave") else _sfa_dipole(sfa_dipole, float(Ip))(np.sqrt(2 * Ea))
    out["d_exact"][above], out["d_plane_wave"][above], out["d_sfa"][above] = dx, pw, ds
    out["C"][above] = dx / ds
    return out


def qrs_response(harmonics: Sequence[float], spectrum: Sequence[complex], omega: float, potential: Any, n: int, l: int, *,
                 intensity: bool = False, **kw) -> dict:
    """An SFA spectrum (complex amplitudes, or intensities with ``intensity=True``) at the orders ``harmonics``
    corrected by quantitative rescattering: times C (|C|^2 for intensities) above the threshold, unchanged below.
    Keyword arguments go to :func:`qrs_factor`.  Returns the corrected ``spectrum`` and the factor."""
    q = np.asarray(harmonics, float)
    s = np.asarray(spectrum)
    f = qrs_factor(potential, n, l, q, omega, **kw)
    mult = np.where(f["above"], np.abs(f["C"]) ** 2 if intensity else f["C"], 1.0)
    return {"spectrum": s * mult, "factor": f}


# ------------------------------------------------------------------------------------------------ photoelectrons
def backscatter_map(n_phase: int = 4001) -> dict:
    """The classical rescattering map of a monochromatic field E0 cos(phi): for births phi_b in (0, pi/2) with a first
    return phi_r, the return energy E_r / U_p = 2 (sin phi_b - sin phi_r)^2 and the final energy of the electron
    backscattered along the axis, E_f / U_p = 2 (2 sin phi_r - sin phi_b)^2 (its maximum is 10.007), and the field at
    birth |cos phi_b|."""
    from scipy.optimize import brentq
    pb = np.linspace(1e-3, np.pi / 2 - 1e-3, int(n_phase))

    def x(pr, b):
        return math.cos(pr) - math.cos(b) + (pr - b) * math.sin(b)
    rows = []
    for b in pb:
        grid = np.linspace(b + 1e-6, b + 2 * np.pi, 400)
        vals = np.array([x(g, b) for g in grid])
        s = np.nonzero(np.sign(vals[1:]) != np.sign(vals[:-1]))[0]
        if not s.size:
            continue
        pr = brentq(x, grid[s[0]], grid[s[0] + 1], args=(b,), xtol=1e-13)
        rows.append((b, pr))
    b, r = np.array(rows).T
    return {"phi_b": b, "phi_r": r, "E_return": 2 * (np.sin(b) - np.sin(r)) ** 2, "E_final": 2 * (2 * np.sin(r) - np.sin(b)) ** 2,
            "field": np.abs(np.cos(b))}


def born_backscattering(k: Any, params: Sequence[float], screening: float = 1.0) -> np.ndarray:
    """The first-Born backscattering cross-section |f_B(pi)|^2 = |4 pi^2 V(q = 2k)|^2 of the Tong-Lin potential with its
    Coulomb tail screened at ``screening``: the rescattering of :func:`semiclassical.sfa_photoelectrons` with
    ``core`` = that potential."""
    from .sfa_photoelectrons import tong_lin_form_factor
    q2 = 4.0 * np.asarray(k, float) ** 2
    return (4 * np.pi**2 * np.abs(tong_lin_form_factor(q2, params, screening))) ** 2


def plateau_factor(potential: Any, Up: float, Ip: float, E0: float, *, final_range: tuple = (4.0, 8.0), screening: float = 1.0,
                   n_energies: int = 24) -> dict:
    """The quantitative-rescattering factor of the back-rescattered plateau of photoelectrons along the axis: the exact
    backscattering cross-section of ``potential`` over the first-Born one of the SFA (Tong-Lin form factor, Coulomb tail
    screened at ``screening``), averaged over the births whose backscattered electrons end with final energies in
    ``final_range`` (units of U_p), each weighted by its tunnelling exponent exp(-2 (2 I_p)^{3/2} / (3 E0 |cos phi_b|))
    and its density of final energies.  Returns the average ``factor``, its range over the window, and the return
    energies (a.u.)."""
    from ..tdse3d.continuum import continuum_grid, elastic_amplitude
    m = backscatter_map()
    lo, hi = final_range
    sel = (m["E_final"] >= lo) & (m["E_final"] <= hi)
    if not sel.any():
        raise ValueError("no backscattered electrons end in the final-energy window")
    Er = m["E_return"][sel] * Up
    # weights per birth phase: tunnelling exponent; uniform in phi_b (the map is sampled uniformly in phi_b)
    kappa3 = (2.0 * Ip) ** 1.5
    w = np.exp(-2.0 * kappa3 / (3.0 * E0 * np.maximum(m["field"][sel], 1e-6)))
    Eg = np.linspace(Er.min(), Er.max(), int(n_energies))
    gr = continuum_grid(potential, Eg, lmax=40)
    ex = np.array([float(elastic_amplitude(potential, e, np.pi, grid=gr)["dcs"][0]) for e in Eg])
    born = born_backscattering(np.sqrt(2 * Eg), potential.params, screening)
    ratio_g = ex / born
    ratio = np.interp(Er, Eg, ratio_g)
    fac = float(np.sum(w * ratio) / np.sum(w))
    return {"factor": fac, "min": float(ratio.min()), "max": float(ratio.max()), "E_return": Eg, "exact_dcs": ex,
            "born_dcs": born, "ratio": ratio_g}
