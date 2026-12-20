# SPDX-License-Identifier: MIT
"""Macroscopic phase matching for strong-field parametric generation of XUV pairs (watch-list item
``sfpg_phase_matched_yield``; Sloan, Gorlach, Even Tzur, Rivera, Cohen, Kaminer & Soljačić, arXiv:2309.16466).

The single-emitter pair machinery — the pair map, the cutoffs, the Cherenkov angle and the biphoton state — is in
:mod:`ultrafastq.qhhg.strong_field_pairs`; what was missing was the medium.  A pair of XUV photons at ω and
ω′ = qω₀ − ω is born from q driver photons, so the wavevector that must be matched is the sum of the two daughters
against q driver photons,

    Δk_pair(ω, ω′) = k(ω) + k(ω′) − q k(ω₀) + Δk_plasma + Δk_geometric,

with the neutral and plasma terms of :mod:`ultrafastq.propagation.phasematching` evaluated at each daughter frequency
rather than at a single harmonic.  Three things follow, and they are what a gas-filled-waveguide experiment sees: a
coherence length for every split of the energy between the two photons; an absorption-limited yield, since both
photons must leave the medium, so the pair absorption length is the harmonic mean of the two; and an emission angle,
because when the collinear mismatch cannot be closed the pair is emitted off axis at the angle that closes it, which
moves with pressure and ionization.

The yield uses the Constant absorption-limited formula on the pair absorption length, which makes the optimum
pressure and the saturation with medium length fall out rather than being assumed."""

from __future__ import annotations

import numpy as np

EV_PER_HARTREE = 27.211386245988


DRIVE_EV_800 = 1239.841984 / 800.0


def daughter_energies(order: int, split: float, drive_ev: float = DRIVE_EV_800) -> tuple:
    """Photon energies of the two daughters for a total of q driver photons and an energy split s ∈ (0, 1)."""
    total = float(order) * float(drive_ev)
    return float(split * total), float((1 - split) * total)


def _k_xuv(photon_ev: float, density: float, ionization: float, wavelength_nm: float = 800.0) -> float:
    """Wavevector of an XUV photon in the gas: vacuum term, the neutral refractive index scaled from the 800 nm
    value (the XUV index of a dilute gas is below one only through the plasma term at this level of modelling), and
    the free-electron term."""
    from ..propagation.phasematching import R_E
    lam = 1239.841984 / float(photon_ev) * 1e-9
    k0 = 2 * np.pi / lam
    n_e = float(ionization) * float(density)
    return float(k0 - R_E * lam * n_e)


def pair_mismatch(order: int, split: float = 0.5, *, gas: str = "Ar", pressure_bar: float = 0.03,
                  ionization: float = 0.0, wavelength_nm: float = 800.0, w0_um: float | None = None,
                  z_position: float = 0.0) -> dict:
    """Δk for a pair whose energies share the q driver photons, with the neutral, plasma and geometric terms."""
    from ..propagation.phasematching import GAS_DELTA_N_800, R_E, RHO_ATM
    rho = float(pressure_bar) * RHO_ATM
    lam = float(wavelength_nm) * 1e-9
    k1 = 2 * np.pi / lam
    eta = float(ionization)
    drive_ev = 1239.841984 / float(wavelength_nm)
    e1, e2 = daughter_energies(order, split, drive_ev)
    dn = GAS_DELTA_N_800[gas] * (rho / RHO_ATM)
    neutral = float(order) * k1 * dn * (1 - eta)
    n_e = eta * rho
    plasma = -(R_E * lam * n_e) * (float(order) - (1239.841984 / e1) / float(wavelength_nm)
                                   - (1239.841984 / e2) / float(wavelength_nm))
    geometric = 0.0
    if w0_um is not None:
        z_r = np.pi * (w0_um * 1e-6) ** 2 / lam
        geometric = -float(order) * z_r / (z_r**2 + z_position**2)
    vacuum = _k_xuv(e1, 0.0, 0.0) + _k_xuv(e2, 0.0, 0.0) - float(order) * k1
    total = vacuum + neutral + plasma + geometric
    return {"vacuum": float(vacuum), "neutral": float(neutral), "plasma": float(plasma), "geometric": float(geometric),
            "total": float(total), "coherence_length": float(np.pi / abs(total)) if total != 0 else float("inf"),
            "energies_ev": (e1, e2)}


def pair_absorption_length(order: int, split: float = 0.5, *, gas: str = "Ar", pressure_bar: float = 0.03,
                           wavelength_nm: float = 800.0) -> dict:
    """Both photons must leave the medium, so the pair decays at the sum of the two absorption rates and its
    absorption length is the harmonic mean of the single-photon ones."""
    from ..propagation.phasematching import RHO_ATM, absorption_length, xuv_cross_section
    rho = float(pressure_bar) * RHO_ATM
    drive_ev = 1239.841984 / float(wavelength_nm)
    e1, e2 = daughter_energies(order, split, drive_ev)
    l1 = absorption_length(rho, xuv_cross_section(gas, e1))        # infinite for a daughter below the ionization threshold
    l2 = absorption_length(rho, xuv_cross_section(gas, e2))
    rate = 1.0 / l1 + 1.0 / l2
    return {"single": (float(l1), float(l2)), "pair": float(1.0 / rate) if rate > 0 else float("inf")}


def pair_yield(length_m: float, order: int, split: float = 0.5, *, gas: str = "Ar", pressure_bar: float = 0.03,
               ionization: float = 0.0, wavelength_nm: float = 800.0, **kw) -> dict:
    """Absorption-limited pair yield: the Constant formula evaluated with the pair coherence and absorption lengths,
    times the density squared, since two photons are born from one nonlinear polarization per atom pair."""
    from ..propagation.phasematching import RHO_ATM, constant_yield
    mism = pair_mismatch(order, split, gas=gas, pressure_bar=pressure_bar, ionization=ionization,
                         wavelength_nm=wavelength_nm, **kw)
    labs = pair_absorption_length(order, split, gas=gas, pressure_bar=pressure_bar, wavelength_nm=wavelength_nm)
    rho = float(pressure_bar) * RHO_ATM
    f = constant_yield(float(length_m), labs["pair"], mism["coherence_length"])
    return {"yield": float(rho**2 * f), "shape_factor": float(f), "coherence_length": mism["coherence_length"],
            "absorption_length": labs["pair"], "mismatch": mism["total"],
            "absorption_limited": bool(float(length_m) > 3 * labs["pair"] and mism["coherence_length"] > 5 * labs["pair"])}


def optimal_pressure(length_m: float, order: int, split: float = 0.5, *, gas: str = "Ar", ionization: float = 0.0,
                     wavelength_nm: float = 800.0, pressures=None, **kw) -> dict:
    """Pressure that maximizes the pair yield for a given medium length, and the lengths at that optimum."""
    p = np.geomspace(1e-3, 1.0, 200) if pressures is None else np.asarray(pressures, float)
    ys = np.array([pair_yield(length_m, order, split, gas=gas, pressure_bar=float(x), ionization=ionization,
                              wavelength_nm=wavelength_nm, **kw)["yield"] for x in p])
    i = int(np.argmax(ys))
    best = pair_yield(length_m, order, split, gas=gas, pressure_bar=float(p[i]), ionization=ionization,
                      wavelength_nm=wavelength_nm, **kw)
    return {"pressure_bar": float(p[i]), "yield": float(ys[i]), "pressures": p, "yields": ys,
            "coherence_length": best["coherence_length"], "absorption_length": best["absorption_length"]}


def emission_angle(order: int, split: float = 0.5, *, gas: str = "Ar", pressure_bar: float = 0.03,
                   ionization: float = 0.0, wavelength_nm: float = 800.0) -> dict:
    """When the collinear mismatch cannot be closed, the pair leaves off axis at the angle that does close it:
    cos θ ≈ 1 − Δk/(k₁ + k₂) for a symmetric split, which moves with pressure and ionization."""
    from ..propagation.phasematching import RHO_ATM
    mism = pair_mismatch(order, split, gas=gas, pressure_bar=pressure_bar, ionization=ionization,
                         wavelength_nm=wavelength_nm)
    e1, e2 = mism["energies_ev"]
    rho = float(pressure_bar) * RHO_ATM
    k1 = _k_xuv(e1, rho, ionization)
    k2 = _k_xuv(e2, rho, ionization)
    x = 1.0 - mism["total"] / (k1 + k2)
    if not -1.0 <= x <= 1.0:
        return {"angle_rad": float("nan"), "closable": False, "mismatch": mism["total"]}
    return {"angle_rad": float(np.arccos(x)), "angle_mrad": float(1e3 * np.arccos(x)), "closable": True,
            "mismatch": mism["total"]}


def critical_ionization(order: int, split: float = 0.5, *, gas: str = "Ar", pressure_bar: float = 0.03,
                        wavelength_nm: float = 800.0) -> float:
    """Ionization fraction at which the plasma term cancels the neutral one, above which collinear pair matching is
    impossible at any pressure (the pressure cancels, as for harmonics)."""
    from scipy.optimize import brentq

    def f(eta):
        return pair_mismatch(order, split, gas=gas, pressure_bar=pressure_bar, ionization=float(eta),
                             wavelength_nm=wavelength_nm)["total"]
    a, b = 1e-9, 0.999
    if f(a) * f(b) > 0:
        return float("nan")
    return float(brentq(f, a, b))


__all__ = ["DRIVE_EV_800", "EV_PER_HARTREE", "critical_ionization", "daughter_energies", "emission_angle", "optimal_pressure",
           "pair_absorption_length", "pair_mismatch", "pair_yield"]
