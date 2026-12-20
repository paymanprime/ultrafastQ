"""Lab units (``ultrafastq.units``): every conversion against the closed forms of the SI/CODATA constants, the
default units of bare numbers, round trips between the converters, agreement of the two backends (pint when it is
installed, the built-in table otherwise) on every tabulated unit, and the refusals."""
from __future__ import annotations

import math
import re
import sys

import numpy as np
import pytest

from ultrafastq import units as U

# exact SI constants and the CODATA 2018 values of the module's atomic units
C_LIGHT = 299792458.0                                   # m/s
EPS0 = 8.8541878128e-12                                 # F/m
E_CHARGE = 1.602176634e-19                              # C
H_PLANCK = 6.62607015e-34                               # J s
K_B = 1.380649e-23                                      # J/K
HC_EV_NM = H_PLANCK * C_LIGHT / E_CHARGE * 1e9          # 1239.84198... eV nm
E_H_EV = 27.211386245988                                # hartree in eV
A0_M = 5.29177210903e-11                                # bohr in m
TORR_PA = 101325.0 / 760.0                              # torr = atm/760 by definition

#: One of each tabulated unit in the SI base of its dimension (W/cm^2, V/m, eV, m, s, Pa), written independently of
#: the module's table.
SI_PER_UNIT = {
    "intensity": {"W/cm^2": 1.0, "W/cm2": 1.0, "W cm^-2": 1.0, "TW/cm^2": 1e12, "TW/cm2": 1e12, "GW/cm^2": 1e9,
                  "W/m^2": 1e-4, "PW/cm^2": 1e15},
    "field": {"V/m": 1.0, "V/cm": 1e2, "kV/cm": 1e5, "MV/cm": 1e8, "GV/m": 1e9},
    "energy": {"eV": 1.0, "meV": 1e-3, "keV": 1e3, "hartree": E_H_EV, "Ha": E_H_EV, "J": 1.0 / E_CHARGE},
    "length": {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "µm": 1e-6, "nm": 1e-9, "pm": 1e-12, "bohr": A0_M,
               "a0": A0_M},
    "time": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9, "ps": 1e-12, "fs": 1e-15, "as": 1e-18},
    "pressure": {"Pa": 1.0, "kPa": 1e3, "bar": 1e5, "mbar": 1e2, "Torr": TORR_PA, "torr": TORR_PA, "atm": 101325.0},
}
CONVERTER = {"intensity": U.intensity_to_au, "field": U.field_to_au, "energy": U.energy_to_au,
             "length": U.length_to_au, "time": U.time_to_au, "pressure": U.pressure_to_density_au}
AU = {"intensity": U.AU_INTENSITY_W_PER_CM2, "field": U.AU_FIELD_V_PER_M, "energy": U.AU_ENERGY_EV,
      "length": U.AU_LENGTH_M, "time": U.AU_TIME_S}
ALL_UNITS = [(dim, unit) for dim, table in SI_PER_UNIT.items() for unit in table]


def _expected_au(dim: str, value: float, unit: str, temperature_K: float = 293.15) -> float:
    si = value * SI_PER_UNIT[dim][unit]
    if dim == "pressure":
        return si / (K_B * temperature_K) * A0_M**3          # ideal gas n = p / (k_B T), per bohr^3
    return si / AU[dim]


@pytest.fixture
def table(monkeypatch):
    """The built-in table backend, whether or not pint is installed."""
    monkeypatch.setattr(U, "_have_pint", lambda: False)
    return U


@pytest.fixture(scope="module")
def pint_registry():
    pint = pytest.importorskip("pint")
    return pint, pint.UnitRegistry()


@pytest.fixture
def fast_pint(pint_registry, monkeypatch):
    """The pint backend with one registry for the whole test (the module builds a new one per conversion, ~0.1 s)."""
    pint, reg = pint_registry
    monkeypatch.setattr(pint, "UnitRegistry", lambda *a, **k: reg)
    assert U._have_pint()
    return U


# ------------------------------------------------------------------ the constants and the parser
def test_the_atomic_units_satisfy_their_defining_relations():
    """E_au = E_h/(e a0), t_au = hbar/E_h and I_au = c eps0 E_au^2 / 2 (the intensity of a field of 1 a.u.), with
    the CODATA 2018 values; the intensity unit only to 1e-6 (see the next test)."""
    assert U.AU_ENERGY_EV == E_H_EV and U.AU_LENGTH_M == A0_M and U.K_BOLTZMANN_J_PER_K == K_B
    assert math.isclose(U.AU_FIELD_V_PER_M, U.AU_ENERGY_EV / U.AU_LENGTH_M, rel_tol=1e-9)
    assert math.isclose(U.AU_TIME_S, H_PLANCK / (2 * math.pi) / E_CHARGE / U.AU_ENERGY_EV, rel_tol=1e-11)
    assert math.isclose(U.AU_INTENSITY_W_PER_CM2, 0.5 * C_LIGHT * EPS0 * U.AU_FIELD_V_PER_M**2 * 1e-4, rel_tol=1e-6)


def test_the_intensity_unit_is_the_documented_convention():
    """The library's intensity unit is 5.9e-7 above c eps0 E_au^2 / 2 of CODATA 2018 (the convention of the stored
    results), and the module says so."""
    si = 0.5 * C_LIGHT * EPS0 * U.AU_FIELD_V_PER_M**2 * 1e-4
    assert math.isclose(U.AU_INTENSITY_W_PER_CM2 / si - 1, 5.9e-7, abs_tol=5e-8)
    assert "5.9e-7" in U.__doc__ and "3.5094455e16" in U.__doc__


@pytest.mark.parametrize("q, default, expected", [
    ("1.5e14 W/cm^2", "", (1.5e14, "W/cm^2")),
    ("  -2.5e-3   fs ", "", (-2.5e-3, "fs")),                 # sign, exponent and surrounding blanks
    ("1E+2keV", "", (100.0, "keV")),                          # no blank between value and unit
    (".5", "eV", (0.5, "eV")),                                # a string without a unit takes the default unit
    ("+3", "nm", (3.0, "nm")),
    ((2, "eV"), "nm", (2.0, "eV")),                           # an explicit pair wins over the default unit
    ([7.5, "fs"], "s", (7.5, "fs")),
    (3, "nm", (3.0, "nm")),
    (np.float32(2.5), "fs", (2.5, "fs")),
    (np.int64(7), "s", (7.0, "s")),                           # NumPy integers go through the string route
])
def test_parse_reads_strings_pairs_and_numbers(q, default, expected):
    v, u = U.parse(q, default)
    assert (v, u) == expected and type(v) is float and type(u) is str


@pytest.mark.parametrize("q, match", [("eV", "cannot parse quantity 'eV'"), ((1, 2, 3), r"cannot parse quantity \(1, 2, 3\)"),
                                      ("1.2.3 eV", "could not convert")])
def test_parse_refuses_what_it_cannot_read(q, match):
    with pytest.raises(ValueError, match=match):
        U.parse(q, "eV")


# ------------------------------------------------------------------ the built-in table
def test_the_table_covers_exactly_the_documented_units():
    assert {dim: set(t) for dim, t in U._FACTORS.items()} == {dim: set(t) for dim, t in SI_PER_UNIT.items()}


@pytest.mark.parametrize("dim, unit", ALL_UNITS)
def test_every_tabulated_unit_converts_to_its_closed_form(table, dim, unit):
    au, given = CONVERTER[dim](f"2.5 {unit}")
    assert given == unit
    # the table's torr is 133.322368 Pa, the definition 101325/760 = 133.32236842... (3e-9 apart)
    assert math.isclose(au, _expected_au(dim, 2.5, unit), rel_tol=1e-8 if unit in ("Torr", "torr") else 1e-13)


def test_bare_numbers_take_each_converters_default_unit(table):
    assert U.intensity_to_au(U.AU_INTENSITY_W_PER_CM2) == (1.0, "W/cm^2")
    assert U.field_to_au(U.AU_FIELD_V_PER_M) == (1.0, "V/m")
    assert U.energy_to_au(U.AU_ENERGY_EV) == (1.0, "eV")
    assert U.length_to_au(U.AU_LENGTH_M) == (1.0, "m")
    assert U.time_to_au(U.AU_TIME_S) == (1.0, "s")
    assert U.wavelength_to_omega_au(800.0) == U.wavelength_to_omega_au("800 nm")
    assert U.pressure_to_density_au(1.0) == U.pressure_to_density_au("1 bar")
    assert U.intensity_to_field_au(1e14) == U.intensity_to_field_au("1e14 W/cm^2")


def test_intensity_and_field_are_one_closed_form_apart(table):
    """E0 = sqrt(I/I_au) in a.u., i.e. E0 = sqrt(2 I / (c eps0)) in SI; the field converter takes it back (to the
    3e-7 by which the module's intensity unit misses c eps0 E_au^2 / 2, the documented convention)."""
    for i_wcm2 in (1e12, 1.5e14, 3.3e15):
        e0, unit = U.intensity_to_field_au(f"{i_wcm2} W/cm^2")
        assert unit == "W/cm^2" and math.isclose(e0**2, U.intensity_to_au(f"{i_wcm2} W/cm^2")[0], rel_tol=1e-14)
        e_si = math.sqrt(2 * i_wcm2 * 1e4 / (C_LIGHT * EPS0))
        assert math.isclose(e0, e_si / U.AU_FIELD_V_PER_M, rel_tol=1e-6)
        assert math.isclose(U.field_to_au(f"{e_si / 1e2} V/cm")[0], e0, rel_tol=1e-6)
    assert round(U.intensity_to_field_au("1.5e14 W/cm^2")[0], 4) == 0.0654


def test_wavelength_and_photon_energy_are_one_closed_form_apart(table):
    """hbar omega = h c / lambda: the same omega from any length unit, from the photon energy, and omega ~ 1/lambda."""
    w800, unit = U.wavelength_to_omega_au("800 nm")
    assert unit == "nm" and math.isclose(w800, HC_EV_NM / 800.0 / E_H_EV, rel_tol=1e-9)
    for q in ("0.8 um", "0.8 µm", "8e-4 mm", "8e-5 cm", "8e-7 m", "8e5 pm", (800, "nm")):
        assert math.isclose(U.wavelength_to_omega_au(q)[0], w800, rel_tol=1e-12), q
    assert math.isclose(U.energy_to_au(f"{HC_EV_NM / 800.0} eV")[0], w800, rel_tol=1e-9)
    assert math.isclose(U.wavelength_to_omega_au("400 nm")[0], 2 * w800, rel_tol=1e-14)
    assert math.isclose(U.energy_to_au("1 J")[0] * E_CHARGE * E_H_EV, 1.0, rel_tol=1e-14)


def test_lengths_times_and_pressures_round_trip(table):
    for x_nm in (0.05, 1.0, 800.0):
        assert math.isclose(U.length_to_au(f"{x_nm} nm")[0] * U.AU_LENGTH_M * 1e9, x_nm, rel_tol=1e-14)
    assert math.isclose(U.time_to_au("1 fs")[0], 41.341373335, rel_tol=1e-10)
    assert math.isclose(U.time_to_au("1000 as")[0], U.time_to_au("1 fs")[0], rel_tol=1e-14)
    assert math.isclose(U.time_to_au("1 ps")[0], U.time_to_au("1000 fs")[0], rel_tol=1e-14)
    # the Loschmidt number n0 = p0/(k_B T0) at 101.325 kPa and 273.15 K (CODATA: 2.686780111e25 m^-3)
    for q in ("1 atm", "1013.25 mbar", "101.325 kPa", "101325 Pa", "1.01325 bar"):
        n, _ = U.pressure_to_density_au(q, temperature_K=273.15)
        assert math.isclose(n / A0_M**3, 2.686780111e25, rel_tol=1e-9), q
    n_torr, unit = U.pressure_to_density_au("760 Torr", temperature_K=273.15)
    assert unit == "Torr" and math.isclose(n_torr / A0_M**3, 2.686780111e25, rel_tol=1e-8)
    # n ~ p / T
    n1 = U.pressure_to_density_au("10 mbar", temperature_K=300.0)[0]
    assert math.isclose(U.pressure_to_density_au("20 mbar", temperature_K=600.0)[0], n1, rel_tol=1e-14)
    assert math.isclose(U.pressure_to_density_au("10 mbar", temperature_K=150.0)[0], 2 * n1, rel_tol=1e-14)


@pytest.mark.parametrize("fn, q, dim", [
    (U.intensity_to_au, "1 W/mm^2", "intensity"), (U.field_to_au, "1 V/nm", "field"), (U.energy_to_au, "1 Ry", "energy"),
    (U.energy_to_au, "1 nm", "energy"), (U.length_to_au, "1 angstrom", "length"), (U.time_to_au, "1 min", "time"),
    (U.wavelength_to_omega_au, "8000 angstrom", "length"), (U.pressure_to_density_au, "1 psi", "pressure"),
])
def test_the_table_refuses_unknown_units_and_points_to_pint(table, fn, q, dim):
    unit = q.split(" ", 1)[1]
    with pytest.raises(ValueError, match=re.escape(f"unknown {dim} unit '{unit}' (install pint for general units)")):
        fn(q)


def test_lab_to_au_converts_every_quantity_and_records_its_unit(table):
    r = U.lab_to_au(intensity="1.5e14 W/cm^2", wavelength="800 nm", length="1 mm", duration="25 fs", pressure="10 mbar",
                    temperature_K=300.0)
    assert r["backend"] == "builtin table"
    assert r["units"] == {"intensity": "W/cm^2", "wavelength": "nm", "length": "mm", "duration": "fs", "pressure": "mbar"}
    assert math.isclose(r["E0"], math.sqrt(1.5e14 / U.AU_INTENSITY_W_PER_CM2), rel_tol=1e-14)
    assert math.isclose(r["omega"], HC_EV_NM / 800.0 / E_H_EV, rel_tol=1e-9)
    assert math.isclose(r["length"], 1e-3 / A0_M, rel_tol=1e-14)
    assert math.isclose(r["duration"], 25e-15 / U.AU_TIME_S, rel_tol=1e-14)
    assert math.isclose(r["density"], 1e3 / (K_B * 300.0) * A0_M**3, rel_tol=1e-14)
    # a photon energy gives omega directly; the default temperature is 293.15 K
    r = U.lab_to_au(photon_energy=(1.55, "eV"), pressure=(1.0, "bar"))
    assert r["units"] == {"photon_energy": "eV", "pressure": "bar"} and set(r) == {"omega", "density", "units", "backend"}
    assert math.isclose(r["omega"], 1.55 / E_H_EV, rel_tol=1e-14)
    assert math.isclose(r["density"], 1e5 / (K_B * 293.15) * A0_M**3, rel_tol=1e-14)
    assert U.lab_to_au() == {"units": {}, "backend": "builtin table"}


def test_without_pint_the_table_is_the_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "pint", None)                  # ``import pint`` raises ImportError
    assert U._have_pint() is False
    r = U.lab_to_au(intensity="1e14 W/cm^2", duration="5 fs")
    assert r["backend"] == "builtin table" and math.isclose(r["duration"], 5e-15 / U.AU_TIME_S, rel_tol=1e-14)
    with pytest.raises(ValueError, match="install pint"):
        U.length_to_au("1 angstrom")


# ------------------------------------------------------------------ the pint backend
@pytest.mark.parametrize("dim, unit", [du for du in ALL_UNITS if du[1] not in ("W/cm2", "TW/cm2")])
def test_pint_agrees_with_the_table_on_every_tabulated_unit(fast_pint, monkeypatch, dim, unit):
    au_pint, given = CONVERTER[dim](f"2.5 {unit}")
    monkeypatch.setattr(U, "_have_pint", lambda: False)
    au_table, _ = CONVERTER[dim](f"2.5 {unit}")
    assert given == unit
    # pint carries the CODATA 2022 bohr and hartree (7e-10 and 3e-13 from the module's 2018 values) and the exact torr
    assert math.isclose(au_pint, au_table, rel_tol=1e-8)


def test_pint_converts_units_outside_the_table(fast_pint):
    w800 = HC_EV_NM / 800.0 / E_H_EV
    assert math.isclose(U.wavelength_to_omega_au((8000, "angstrom"))[0], w800, rel_tol=1e-9)
    assert math.isclose(U.energy_to_au("1 Ry")[0], 0.5, rel_tol=1e-9)                   # a rydberg is half a hartree
    assert math.isclose(U.time_to_au("1 minute")[0], 60.0 / U.AU_TIME_S, rel_tol=1e-12)
    assert math.isclose(U.intensity_to_au("1 W/mm^2")[0], 100.0 / U.AU_INTENSITY_W_PER_CM2, rel_tol=1e-12)
    # a quantity of the wrong dimension is refused (pint: DimensionalityError, a TypeError; the table: ValueError)
    with pytest.raises((TypeError, ValueError)):
        U.energy_to_au("1 nm")


def test_lab_to_au_through_pint_reports_the_pint_backend(pint_registry):
    r = U.lab_to_au(intensity="1.5e14 W/cm^2", wavelength="0.8 µm", pressure="760 Torr", temperature_K=273.15)
    assert r["backend"] == "pint" and r["units"] == {"intensity": "W/cm^2", "wavelength": "µm", "pressure": "Torr"}
    assert math.isclose(r["E0"], math.sqrt(1.5e14 / U.AU_INTENSITY_W_PER_CM2), rel_tol=1e-12)
    assert math.isclose(r["omega"], HC_EV_NM / 800.0 / E_H_EV, rel_tol=1e-9)
    assert math.isclose(r["density"] / A0_M**3, 2.686780111e25, rel_tol=1e-9)


def test_pint_accepts_the_compact_cm2_spellings_of_the_table(fast_pint):
    assert U.intensity_to_au("1e14 W/cm2") == (U.intensity_to_au("1e14 W/cm^2")[0], "W/cm2")
    assert U.intensity_to_au("100 TW/cm2")[0] == U.intensity_to_au("1e14 W/cm^2")[0]


def test_unphysical_and_conflicting_lab_quantities_are_refused():
    """A negative intensity or pressure, a wavelength or photon energy that is not positive, and two inputs that
    define the same quantity raise ValueError; the limits that are physical convert."""
    for call, arg in ((U.intensity_to_au, "-1e14 W/cm^2"), (U.intensity_to_field_au, "-1e14 W/cm^2"),
                      (U.intensity_to_field_au, (-2.0, "TW/cm^2")), (U.wavelength_to_omega_au, "-800 nm"),
                      (U.wavelength_to_omega_au, "0 nm"), (U.wavelength_to_omega_au, 0.0),
                      (U.pressure_to_density_au, "-1 bar")):
        with pytest.raises(ValueError):
            call(arg)
    with pytest.raises(ValueError, match="both define omega"):
        U.lab_to_au(intensity="1.5e14 W/cm^2", wavelength="800 nm", photon_energy="3 eV")
    with pytest.raises(ValueError):
        U.lab_to_au(photon_energy="-1.55 eV")
    with pytest.raises(ValueError):
        U.lab_to_au(wavelength="-800 nm")
    assert U.intensity_to_field_au("0 W/cm^2")[0] == 0.0 and U.pressure_to_density_au("0 bar")[0] == 0.0
    assert U.energy_to_au("-2 eV")[0] < 0                      # an energy may be negative; a photon energy may not
    r = U.lab_to_au(intensity="1.5e14 W/cm^2", photon_energy="1.5498 eV")
    assert abs(r["omega"] - U.wavelength_to_omega_au("800 nm")[0]) < 1e-5 and set(r["units"]) == {"intensity", "photon_energy"}
