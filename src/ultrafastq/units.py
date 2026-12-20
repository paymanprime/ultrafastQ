# SPDX-License-Identifier: MIT
"""Typed units at the lab interface.

Lab quantities are entered as strings or ``(value, unit)`` pairs and
converted to atomic units through ``pint`` when it is installed
(``pip install 'ultrafastq[lab]'``); without pint a small built-in table
covers the units the library's interfaces use (W/cm², V/m and V/cm, eV and
nm for photon energies, nm/µm/mm/cm/m, fs/as/ps, bar/mbar/Torr with a
temperature for number densities).  Every conversion returns a float in
atomic units together with the unit it was parsed from, so recipes and
typed results can record them.

Atomic units used: field 5.14220675e11 V/m, intensity 3.50944758e16 W/cm²,
energy 27.211386 eV, length 5.29177211e-11 m, time 2.41888433e-17 s.

The intensity unit is the library's convention, used by every stored result: c eps0 E_au^2 / 2 with the CODATA 2018
constants is 3.5094455e16 W/cm², 5.9e-7 lower, so a field amplitude E0 = sqrt(I / I_au) is 2.9e-7 below the SI value
(far below every stated precision; changing it would change the stored outputs in the seventh digit).

Conversions read the built-in table first, so a unit it knows converts the same with or without pint; pint (one
registry, built once) handles the units outside the table, with the compact powers of the table (``cm2``) spelled out.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Tuple, Union

import numpy as np

AU_FIELD_V_PER_M = 5.14220675e11
AU_INTENSITY_W_PER_CM2 = 3.50944758e16
AU_ENERGY_EV = 27.211386245988
AU_LENGTH_M = 5.29177210903e-11
AU_TIME_S = 2.4188843265857e-17
K_BOLTZMANN_J_PER_K = 1.380649e-23

_FACTORS = {  # multiply value in unit -> SI base of its dimension
    "intensity": {"W/cm^2": 1.0, "W/cm2": 1.0, "W cm^-2": 1.0, "TW/cm^2": 1e12, "TW/cm2": 1e12, "GW/cm^2": 1e9, "W/m^2": 1e-4, "PW/cm^2": 1e15},
    "field": {"V/m": 1.0, "V/cm": 100.0, "kV/cm": 1e5, "MV/cm": 1e8, "GV/m": 1e9},
    "energy": {"eV": 1.0, "meV": 1e-3, "keV": 1e3, "hartree": AU_ENERGY_EV, "Ha": AU_ENERGY_EV, "J": 1.0 / 1.602176634e-19},
    "length": {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "µm": 1e-6, "nm": 1e-9, "pm": 1e-12, "bohr": AU_LENGTH_M, "a0": AU_LENGTH_M},
    "time": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9, "ps": 1e-12, "fs": 1e-15, "as": 1e-18},
    "pressure": {"Pa": 1.0, "kPa": 1e3, "bar": 1e5, "mbar": 100.0, "Torr": 101325.0 / 760.0, "torr": 101325.0 / 760.0, "atm": 101325.0},
}
_AU = {"intensity": AU_INTENSITY_W_PER_CM2, "field": AU_FIELD_V_PER_M, "energy": AU_ENERGY_EV, "length": AU_LENGTH_M, "time": AU_TIME_S}


def _have_pint() -> bool:
    try:
        import pint  # noqa: F401
        return True
    except ImportError:
        return False


#: A lab quantity: ``"VALUE UNIT"``, ``(value, unit)`` or a number in the converter's default unit.
Quantity = Union[str, Tuple[float, str], float]


def parse(q: Quantity, default_unit: str = "") -> Tuple[float, str]:
    """``"1.5e14 W/cm^2"`` or ``(1.5e14, "W/cm^2")`` -> (1.5e14, "W/cm^2").

    Parameters
    ----------
    q : str, tuple or float
        The quantity: ``"VALUE UNIT"``, ``(value, unit)``, or a number.
    default_unit : str, optional
        The unit of a bare number, or of a string without a unit.

    Returns
    -------
    tuple of (float, str)
        The value and its unit.

    Examples
    --------
    >>> from ultrafastq.units import parse
    >>> parse("1.5e14 W/cm^2")
    (150000000000000.0, 'W/cm^2')
    >>> parse(3.2, "eV")
    (3.2, 'eV')
    """
    if isinstance(q, (tuple, list)) and len(q) == 2:
        return float(q[0]), str(q[1])
    if isinstance(q, (int, float, np.floating)):
        return float(q), default_unit
    m = re.match(r"\s*([-+]?[0-9.]+(?:[eE][-+]?\d+)?)\s*(.*)$", str(q))
    if not m:
        raise ValueError(f"cannot parse quantity {q!r}")
    return float(m.group(1)), (m.group(2).strip() or default_unit)


_UREG: Any = None


def _registry() -> Any:
    """pint's unit registry, built once (building one takes a tenth of a second)."""
    global _UREG
    if _UREG is None:
        import pint
        _UREG = pint.UnitRegistry()
    return _UREG


def _convert(value: float, unit: str, dimension: str) -> float:
    table = _FACTORS[dimension]
    if unit in table:                                                  # the table first: the same result with or without pint
        return value * table[unit]
    if not _have_pint():
        raise ValueError(f"unknown {dimension} unit {unit!r} (install pint for general units)")
    ureg = _registry()
    target = {"intensity": "W/cm**2", "field": "V/m", "energy": "eV", "length": "m", "time": "s", "pressure": "Pa"}[dimension]
    u = unit.replace("^", "**").replace("µ", "u").replace("a0", "bohr").replace("Ha", "hartree").replace("Torr", "torr")
    u = re.sub(r"(?<=[A-Za-z])([23])(?![\d*])", r"**\1", u)          # cm2 -> cm**2 (the table's compact powers)
    try:
        return float((value * ureg(u)).to(target).magnitude)
    except Exception as exc:                                           # pint's errors are AttributeError/TypeError subclasses
        raise ValueError(f"unknown {dimension} unit {unit!r} ({type(exc).__name__}: {exc})") from exc


def intensity_to_au(q: Quantity) -> Tuple[float, str]:
    """W/cm² (or TW/cm², W/m², ...) -> atomic units of intensity (E₀² in a.u. = I/I_au).

    Parameters
    ----------
    q : str, tuple or float
        The quantity: ``"VALUE UNIT"``, ``(value, unit)``, or a number in the default unit (W/cm^2).

    Returns
    -------
    tuple of (float, str)
        The value in atomic units and the unit it was given in.

    Examples
    --------
    >>> from ultrafastq.units import intensity_to_au
    >>> intensity_to_au("3.50944758e16 W/cm^2")
    (1.0, 'W/cm^2')

    A negative intensity is refused (``ValueError``).
    """
    v, u = parse(q, "W/cm^2")
    if not v >= 0:
        raise ValueError(f"the intensity must be non-negative, not {v!r} {u}")
    return _convert(v, u, "intensity") / AU_INTENSITY_W_PER_CM2, u


def intensity_to_field_au(q: Quantity) -> Tuple[float, str]:
    """Intensity -> peak field amplitude E₀ in a.u. (E₀ = √(I/I_au)).

    Parameters
    ----------
    q : str, tuple or float
        The quantity: ``"VALUE UNIT"``, ``(value, unit)``, or a number in the default unit (W/cm^2).

    Returns
    -------
    tuple of (float, str)
        The value in atomic units and the unit it was given in.

    Examples
    --------
    >>> from ultrafastq.units import intensity_to_field_au
    >>> e0, unit = intensity_to_field_au("1.5e14 W/cm^2")
    >>> round(e0, 4), unit
    (0.0654, 'W/cm^2')
    """
    i_au, u = intensity_to_au(q)
    return float(np.sqrt(i_au)), u


def field_to_au(q: Quantity) -> Tuple[float, str]:
    """Electric field (V/m, V/cm, kV/cm, MV/cm, GV/m) -> atomic units of field.

    Parameters
    ----------
    q : str, tuple or float
        The quantity: ``"VALUE UNIT"``, ``(value, unit)``, or a number in the default unit (V/m).

    Returns
    -------
    tuple of (float, str)
        The value in atomic units and the unit it was given in.

    Examples
    --------
    >>> from ultrafastq.units import field_to_au
    >>> field_to_au("5.14220675e11 V/m")
    (1.0, 'V/m')
    """
    v, u = parse(q, "V/m")
    return _convert(v, u, "field") / AU_FIELD_V_PER_M, u


def energy_to_au(q: Quantity) -> Tuple[float, str]:
    """Energy (eV, meV, keV, hartree, J) -> atomic units of energy (hartree); a photon energy gives the angular
    frequency in atomic units.

    Parameters
    ----------
    q : str, tuple or float
        The quantity: ``"VALUE UNIT"``, ``(value, unit)``, or a number in the default unit (eV).

    Returns
    -------
    tuple of (float, str)
        The value in atomic units and the unit it was given in.

    Examples
    --------
    >>> from ultrafastq.units import energy_to_au
    >>> energy_to_au("27.211386245988 eV")
    (1.0, 'eV')
    """
    v, u = parse(q, "eV")
    return _convert(v, u, "energy") / AU_ENERGY_EV, u


def wavelength_to_omega_au(q: Quantity) -> Tuple[float, str]:
    """Wavelength (nm, µm, ...) -> angular frequency in a.u. (ħω = hc/λ).

    Parameters
    ----------
    q : str, tuple or float
        The quantity: ``"VALUE UNIT"``, ``(value, unit)``, or a number in the default unit (nm).

    Returns
    -------
    tuple of (float, str)
        The value in atomic units and the unit it was given in.

    Examples
    --------
    >>> from ultrafastq.units import wavelength_to_omega_au
    >>> w, unit = wavelength_to_omega_au("800 nm")
    >>> round(w, 4), unit
    (0.057, 'nm')

    A wavelength that is not positive is refused (``ValueError``).
    """
    v, u = parse(q, "nm")
    if not v > 0:
        raise ValueError(f"the wavelength must be positive, not {v!r} {u}")
    lam_m = _convert(v, u, "length")
    return 1239.841984e-9 / lam_m / AU_ENERGY_EV, u          # hc = 1239.84 eV nm


def length_to_au(q: Quantity) -> Tuple[float, str]:
    """Length (m, cm, mm, µm, nm, pm, bohr) -> atomic units of length (bohr).

    Parameters
    ----------
    q : str, tuple or float
        The quantity: ``"VALUE UNIT"``, ``(value, unit)``, or a number in the default unit (m).

    Returns
    -------
    tuple of (float, str)
        The value in atomic units and the unit it was given in.

    Examples
    --------
    >>> from ultrafastq.units import length_to_au
    >>> x, unit = length_to_au("1 nm")
    >>> round(x, 3), unit
    (18.897, 'nm')
    """
    v, u = parse(q, "m")
    return _convert(v, u, "length") / AU_LENGTH_M, u


def time_to_au(q: Quantity) -> Tuple[float, str]:
    """Time (s, ms, µs, ns, ps, fs, as) -> atomic units of time.

    Parameters
    ----------
    q : str, tuple or float
        The quantity: ``"VALUE UNIT"``, ``(value, unit)``, or a number in the default unit (s).

    Returns
    -------
    tuple of (float, str)
        The value in atomic units and the unit it was given in.

    Examples
    --------
    >>> from ultrafastq.units import time_to_au
    >>> t, unit = time_to_au("1 fs")
    >>> round(t, 3), unit
    (41.341, 'fs')
    """
    v, u = parse(q, "s")
    return _convert(v, u, "time") / AU_TIME_S, u


def pressure_to_density_au(q: Quantity, temperature_K: float = 293.15) -> Tuple[float, str]:
    """Ideal-gas number density n = p/(k_B T) in atoms per a.u.³.

    Parameters
    ----------
    q : str, tuple or float
        The pressure: ``"VALUE UNIT"`` (Pa, kPa, bar, mbar, Torr, atm), ``(value, unit)``, or a number in bar.
    temperature_K : float, optional
        The temperature of the gas in kelvin.

    Returns
    -------
    tuple of (float, str)
        The number density in atoms per bohr³ and the unit of the pressure.

    Examples
    --------
    >>> from ultrafastq.units import pressure_to_density_au
    >>> n, unit = pressure_to_density_au("1 bar")
    >>> f"{n:.4e}", unit
    ('3.6613e-06', 'bar')
    """
    v, u = parse(q, "bar")
    if not temperature_K > 0:
        raise ValueError(f"the temperature must be positive, not {temperature_K!r} K")
    if not v >= 0:
        raise ValueError(f"the pressure must be non-negative, not {v!r} {u}")
    p_pa = _convert(v, u, "pressure")
    n_m3 = p_pa / (K_BOLTZMANN_J_PER_K * temperature_K)
    return n_m3 * AU_LENGTH_M**3, u


def lab_to_au(**quantities: Any) -> Dict[str, Any]:
    """Convert a set of lab quantities at once, e.g.
    ``lab_to_au(intensity="1.5e14 W/cm^2", wavelength="800 nm", length="1 mm", pressure="10 mbar")``
    -> {"E0": ..., "omega": ..., "length": ..., "density": ..., "units": {...}}.

    Parameters
    ----------
    **quantities
        Any of ``intensity`` (to the peak field ``E0``), ``wavelength`` or ``photon_energy`` (to ``omega``),
        ``length``, ``duration``, and ``pressure`` (to the number ``density``, at ``temperature_K``, 293.15 K by
        default), each as ``"VALUE UNIT"`` or ``(value, unit)``. ``wavelength`` and ``photon_energy`` both define
        ``omega``: giving both is refused (``ValueError``), as is a photon energy that is not positive.

    Returns
    -------
    dict
        The values in atomic units, ``units`` (the unit each quantity was given in) and ``backend`` (pint or the
        built-in table).

    Examples
    --------
    >>> from ultrafastq.units import lab_to_au
    >>> r = lab_to_au(intensity="1.5e14 W/cm^2", wavelength="800 nm")
    >>> round(r["E0"], 4), round(r["omega"], 4), r["units"]
    (0.0654, 0.057, {'intensity': 'W/cm^2', 'wavelength': 'nm'})
    """
    out: Dict[str, Any] = {}
    units: Dict[str, str] = {}
    if "wavelength" in quantities and "photon_energy" in quantities:
        raise ValueError("wavelength and photon_energy both define omega: give one of them")
    if "intensity" in quantities:
        out["E0"], units["intensity"] = intensity_to_field_au(quantities["intensity"])
    if "wavelength" in quantities:
        out["omega"], units["wavelength"] = wavelength_to_omega_au(quantities["wavelength"])
    if "photon_energy" in quantities:
        out["omega"], units["photon_energy"] = energy_to_au(quantities["photon_energy"])
        if not out["omega"] > 0:
            raise ValueError(f"the photon energy must be positive, not {quantities['photon_energy']!r}")
    if "length" in quantities:
        out["length"], units["length"] = length_to_au(quantities["length"])
    if "duration" in quantities:
        out["duration"], units["duration"] = time_to_au(quantities["duration"])
    if "pressure" in quantities:
        out["density"], units["pressure"] = pressure_to_density_au(quantities["pressure"], quantities.get("temperature_K", 293.15))
    out["units"] = units
    out["backend"] = "pint" if _have_pint() else "builtin table"
    return out
