# SPDX-License-Identifier: MIT
"""The single short trajectory of an aligned linear molecule and its two-centre minimum.

A constant-amplitude sine E0 sin(omega t) starting at E(0) = 0 drives one ionization half-cycle; the dipole is gated in
over 0.40-0.50 T and out around ``gate`` T (0.95 T: the return of the most energetic trajectory), after the adiabatic
polarization alpha E(t) (fitted before the first return) is removed. The ratio of the molecule's burst spectrum to that
of a one-centre reference with the same Ip then shows the structural minimum without short-long trajectory interference
(van der Zwan and Lein, arXiv:1006.1824). Used by the question ``two_centre_minimum``, the record ``molecules`` and the
merge of the photoelectron and bunching runs.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import numpy.typing as npt

__all__ = ["gated_burst", "single_trajectory_minimum", "single_trajectory_spectra", "minimum_of_spectra"]

_AU_I = 3.50944758e16


def gated_burst(t: npt.ArrayLike, dipole: np.ndarray, omega: float, E0: float, gate: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """(omega grid, complex spectrum) of the gated, polarization-subtracted dipole."""
    t = np.asarray(t, float)
    T = 2 * np.pi / omega
    Ef = E0 * np.sin(omega * t)
    s_in = np.clip((t - 0.40 * T) / (0.10 * T), 0, 1)
    s_out = np.clip((t - (gate - 0.05) * T) / (0.10 * T), 0, 1)
    G = np.sin(s_in * np.pi / 2) ** 2 * np.cos(s_out * np.pi / 2) ** 2
    early = (t > 0.05 * T) & (t < 0.45 * T)
    a_ = float(np.dot(dipole[early], Ef[early]) / np.dot(Ef[early], Ef[early]))
    pad = 8 * t.size
    return 2 * np.pi * np.fft.rfftfreq(pad, t[1] - t[0]), np.fft.rfft((np.asarray(dipole) - a_ * Ef) * G, n=pad)


class _Sine:
    def __init__(self, E0: float, omega: float, n_cycles: float) -> None:
        self.E0, self.omega, self.n_cycles = E0, omega, n_cycles

    def field(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t, float)
        return np.where((t >= 0) & (t <= 2 * np.pi * self.n_cycles / self.omega), self.E0 * np.sin(self.omega * t), 0.0)


def single_trajectory_spectra(centres: Sequence[tuple[float, float]], intensity_wcm2: float, omega: float, *, l_max: int = 50,
                              dr: float = 0.05, r_abs: float = 45.0, width: float = 25.0, dt: float = 0.025,
                              pts_per_cycle: int = 400, gate: float = 0.95, sigma: float = -1.3) -> dict[str, Any]:
    """The burst spectra of :func:`single_trajectory_minimum`: the molecule's and the same-Ip hydrogenic reference's
    |B(Ω)|² on the photon-energy grid ``omega`` (a.u.), the log of their ratio and its running mean over 0.05 a.u.
    (``smoothed``), the molecule's Ip and the (first) internuclear distance R."""
    from .molecular import molecular_tdse_run
    from .potentials import Coulomb
    from .solver import TDSE3D
    E0 = float(np.sqrt(intensity_wcm2 / _AU_I))
    p = _Sine(E0, omega, 1.25)
    kw: dict[str, Any] = dict(l_max=int(l_max), dr=float(dr), r_abs=float(r_abs), width=float(width))
    mol = molecular_tdse_run(centres, p, dt=dt, pts_per_cycle=pts_per_cycle, sigma=sigma, **kw)
    Ip = -float(mol["energy"])
    atom = TDSE3D(Coulomb(float(np.sqrt(2 * Ip))), **kw).run(p, dt=dt, pts_per_cycle=pts_per_cycle)
    om, Bm = gated_burst(mol["t"], mol["dipole"], omega, E0, gate)
    _, Ba = gated_burst(atom["t"], atom["dipole"], omega, E0, gate)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(np.abs(Bm) ** 2 / np.abs(Ba) ** 2)
    k = max(1, int(0.05 / (om[1] - om[0])))
    sm = np.convolve(lr, np.ones(k) / k, mode="same")
    R = abs(float(centres[0][0]) - float(centres[1][0]))
    return {"omega": om, "molecule": np.abs(Bm) ** 2, "atom": np.abs(Ba) ** 2, "log_ratio": lr, "smoothed": sm, "Ip": Ip,
            "R": R, "E0": E0}


def single_trajectory_minimum(centres: Sequence[tuple[float, float]], intensity_wcm2: float, omega: float, *, l_max: int = 50, dr: float = 0.05,
                              r_abs: float = 45.0, width: float = 25.0, dt: float = 0.025, pts_per_cycle: int = 400, gate: float = 0.95,
                              band: tuple[float, float] = (1.0, 2.6), sigma: float = -1.3) -> dict[str, Any]:
    """Run the molecule and the same-Ip hydrogenic reference under the single-trajectory drive and locate the minimum of
    their burst ratio in ``band`` (a.u.): position, depth against the band's median, and the Ip-corrected and SFA
    predictions of k R = pi for the (first) internuclear distance (the spectra: :func:`single_trajectory_spectra`)."""
    r = single_trajectory_spectra(centres, intensity_wcm2, omega, l_max=l_max, dr=dr, r_abs=r_abs, width=width, dt=dt,
                                  pts_per_cycle=pts_per_cycle, gate=gate, sigma=sigma)
    return minimum_of_spectra(r, band)


def minimum_of_spectra(r: dict[str, Any], band: tuple[float, float] = (1.0, 2.6)) -> dict[str, Any]:
    """The minimum of :func:`single_trajectory_spectra`'s smoothed log ratio in ``band`` (a.u.): its position, its depth
    against the band's median, and where it lies in the k R = pi bracket [pi²/2R², pi²/2R² + Ip]."""
    om, sm, Ip, R = r["omega"], r["smoothed"], float(r["Ip"]), float(r["R"])
    sel = (om >= band[0]) & (om <= band[1])
    i = np.flatnonzero(sel)[np.argmin(sm[sel])]
    lo = np.pi**2 / (2 * R**2)
    return {"minimum_au": float(om[i]), "depth": float(np.exp(np.median(sm[sel]) - sm[i])), "Ip": Ip, "bracket": (lo, lo + Ip),
            "fraction_of_bracket": float((om[i] - lo) / Ip)}
