# SPDX-License-Identifier: MIT
"""Readers of the time-dependent density-functional codes Octopus and SALMON, with converters to the library's
conventions. TDDFT enters the library through these adapters as independent-code data (the pattern of
:mod:`~ultrafastq.benchmarks.independent.external_outputs`), not as a native TDDFT: cell tddft-tdcis compares the dipole
response of an atom from Octopus or SALMON with the 3D single-active-electron TDSE and TDCIS of the same atom
(documented: the exchange-correlation difference). Only what was read in a code's documentation is implemented; what
could not be read is an explicit argument of the conversion.

**Library conventions** (those of ``external_outputs``): the dipole is the electron coordinate <Z> = <sum_i z_i>
(the dipole moment is -<Z> plus the nuclei's), atomic units, the field entering as +E(t) z; the absorption cross
section sigma(omega) = -4 pi alpha_fs omega Im[<Z>(omega)/E(omega)] (:func:`~ultrafastq.manybody.tdcis.
absorption_cross_section`).

**Octopus** (N. Tancogne-Dejean et al., J. Chem. Phys. 152, 124119 (2020)).  Read: the tutorial "Time-dependent
propagation" (octopus-code.org, main/tutorials/1-basics/6-td_propagation): the file ``td.general/multipoles`` has
the iteration number in its first column, the time in the second, then "Electronic charge(1)", "<x>(1)", "<y>(1)",
"<z>(1)" (the (1) the spin channel), and <x> = <Phi(t)|x|Phi(t)> = int x n(r) d^3r, the dipole of the electronic
system (the library's electron coordinate); ``UnitsOutput = eV_Angstrom`` gives times in hbar/eV and lengths in
angstrom; the variable reference (``TDOutput``, ``TDMultipoleLmax`` default 1; the laser field in
``td.general/laser``).  Not read: the raw header lines written by ``td_write.F90`` (the source page could not be
read past its initialization part) and the columns of ``td.general/laser``.  Hence :func:`read_octopus_table` takes
the comment lines ('#') as the header, labels separated by two or more spaces on the header line that names "Iter"
and units in brackets on a following header line where present, and otherwise the labels and units as arguments;
the laser file's field column is an argument.

**SALMON** (M. Noda et al., Comput. Phys. Commun. 235, 356 (2019); SALMON 2 web manual, Exercises 2 and 3).  Read:
``SYSname_rt.data`` of an isolated system holds 19 columns: the time (column 1, fs in the A_eV_fs units), the external
and total vector potentials (2-4, 8-10) and electric fields (5-7, 11-13), "ddm_e: Change of dipole moment
(electrons/plus definition)" (14-16) and "dm: Total dipole moment (electrons/minus + ions/plus)" (17-19); the header
begins "Real time calculation" and names the columns as ``n:name[unit]``.  The change of the electron coordinate is
ddm_e (electrons counted positive); dm is the dipole moment (-<Z> plus the ions').  :func:`read_salmon_rt` reads the
``n:name[unit]`` tokens; the units fs, angstrom, V/angstrom, fs*V/angstrom and a.u. are converted.

:func:`format_checks` writes synthetic files in both formats, reads them back and checks the conversions against
closed forms (record ``tddft_adapters``).

**Acceptance of a run.**  A response is compared only when the run behind it is sound, and the two codes' own outputs
say whether it is: the ground state's self-consistency converged (:func:`scf_convergence`), the ground state of a
closed-shell atom has a degenerate outer p shell
(:func:`ground_state_checks`, from Octopus's ``static/info`` and SALMON's ``SYSname_eigen.data``), two codes that
compute the same atom place that shell at the same energy (:func:`ground_states_agree`), and a kicked run conserves
its energy after the kick (:func:`energy_conservation`, from SALMON's ``SYSname_rt_energy.data``).  The runs of neon
and argon with the runner's first inputs (``docs/long_runs/2026-11-29_convergence_partners``) show what the checks
catch: SALMON's argon ground state had its 3p shell split by 6e-3 hartree and 0.04 hartree above Octopus's, its
energy grew to eighteen times what the kick gave, and its cross-section differed from Octopus's by a factor of
twenty, while the two codes' dipoles agreed within 1 % over the first two atomic units of time.  The ground states at
four grid spacings (``docs/long_runs/2026-12-13_ladder_and_tddft_ground_states``) traced the difference of the levels
to SALMON 2.2.2's local potential of a psp8 file, which is zero beyond the file's table in an isolated system
(:func:`~.runners.extend_psp8`).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

__all__ = ["BOHR_ANGSTROM", "HARTREE_EV", "AU_TIME_FS", "AU_FIELD_V_PER_ANGSTROM", "read_octopus_table",
           "octopus_dipole_series", "octopus_field_series", "read_salmon_rt", "salmon_series", "format_checks",
           "read_octopus_eigenvalues", "read_salmon_eigenvalues", "read_salmon_energy", "ground_state_checks",
           "ground_states_agree", "energy_conservation", "scf_convergence"]

PathLike = Union[str, Path]

BOHR_ANGSTROM = 0.529177210903          # CODATA 2018
HARTREE_EV = 27.211386245988
AU_TIME_FS = 2.4188843265857e-2
AU_FIELD_V_PER_ANGSTROM = HARTREE_EV / BOHR_ANGSTROM          # 51.422067476

#: Conversion factors to atomic units of the unit names read here
_TIME = {"hbar/h": 1.0, "hbar/ha": 1.0, "hbar/hartree": 1.0, "a.u.": 1.0, "au": 1.0, "hbar/ev": HARTREE_EV,
         "fs": 1.0 / AU_TIME_FS}
_LENGTH = {"b": 1.0, "bohr": 1.0, "a.u.": 1.0, "au": 1.0, "a": 1.0 / BOHR_ANGSTROM, "angstrom": 1.0 / BOHR_ANGSTROM,
           "ang": 1.0 / BOHR_ANGSTROM}
_FIELD = {"a.u.": 1.0, "au": 1.0, "v/angstrom": 1.0 / AU_FIELD_V_PER_ANGSTROM, "v/a": 1.0 / AU_FIELD_V_PER_ANGSTROM,
          "ev/angstrom": 1.0 / AU_FIELD_V_PER_ANGSTROM, "ev/a": 1.0 / AU_FIELD_V_PER_ANGSTROM, "h/b": 1.0}
_VECPOT = {"a.u.": 1.0, "au": 1.0, "fs*v/angstrom": 1.0 / (AU_TIME_FS * AU_FIELD_V_PER_ANGSTROM)}


def _factor(table: Mapping[str, float], unit: Optional[str], what: str) -> float:
    if unit is None:
        raise ValueError(f"the {what} unit is not in the file: pass it")
    key = unit.strip().strip("[]").lower().replace(" ", "")
    if key not in table:
        raise ValueError(f"unknown {what} unit {unit!r} (known: {sorted(table)})")
    return table[key]


def _floats(line: str) -> Optional[list[float]]:
    try:
        return [float(x.replace("D", "E").replace("d", "e")) for x in line.split()]
    except ValueError:
        return None


# ----------------------------------------------------------------------------------------------------------- Octopus
def read_octopus_table(path: PathLike, *, labels: Optional[Sequence[str]] = None,
                       units: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """An Octopus ``td.general`` file (``multipoles``, ``laser``, ...): the data columns, their labels (from the
    header line that names "Iter", split at runs of two or more spaces, or ``labels``) and units (bracketed tokens of
    the next header line, or that line split as the labels where a unit stands without brackets, as Octopus 15 writes
    ``Electrons``; or ``units``)."""
    p = Path(path)
    header: list[str] = []
    rows: list[list[float]] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            header.append(s.lstrip("#").strip())
            continue
        v = _floats(s)
        if v is None:
            raise ValueError(f"{p}: a data line does not parse: {s[:60]!r}")
        rows.append(v)
    data = np.array(rows, float)
    lab = list(labels) if labels is not None else None
    uni = list(units) if units is not None else None
    if lab is None:
        for i, h in enumerate(header):
            toks = [t for t in re.split(r"\s{2,}", h) if t]
            if toks and toks[0].lower().startswith("iter"):
                lab = toks
                if uni is None and i + 1 < len(header):
                    nxt = re.findall(r"\[([^\]]*)\]", header[i + 1])
                    if len(nxt) != len(toks):       # Octopus 15 leaves a unit unbracketed ("Electrons"): split as the labels
                        cols = [t for t in re.split(r"\s{2,}", header[i + 1]) if t]
                        nxt = [t.strip().strip("[]") for t in cols] if len(cols) == len(toks) and "[" in header[i + 1] else nxt
                    if len(nxt) == len(toks):
                        uni = nxt
                break
    if lab is None or len(lab) != data.shape[1]:
        raise ValueError(f"{p}: {data.shape[1]} columns; the labels {lab} do not match (pass labels=...)")
    return {"path": str(p), "header": header, "labels": lab, "units": uni, "data": data}


def _octopus_column(table: Mapping[str, Any], name: str) -> int:
    labs = [str(x) for x in table["labels"]]
    if name in labs:
        return labs.index(name)
    low = [x.lower() for x in labs]
    if name.lower() in low:
        return low.index(name.lower())
    raise KeyError(f"column {name!r} not among {labs}")


def octopus_dipole_series(table: Mapping[str, Any], *, component: str = "z", spin: int = 1,
                          time_unit: Optional[str] = None, length_unit: Optional[str] = None) -> dict[str, np.ndarray]:
    """The electron coordinate <Z>(t) in atomic units from ``td.general/multipoles`` (<x>, <y>, <z> of spin channel
    ``spin``, the library's convention as read; the units from the file's units line unless given)."""
    ct = _octopus_column(table, "t")
    cd = _octopus_column(table, f"<{component}>({int(spin)})")
    units = table.get("units")
    tu = time_unit if time_unit is not None else (units[ct] if units else None)
    lu = length_unit if length_unit is not None else (units[cd] if units else None)
    d = np.asarray(table["data"], float)
    return {"t": d[:, ct] * _factor(_TIME, tu, "time"), "dipole": d[:, cd] * _factor(_LENGTH, lu, "length"),
            "iteration": d[:, 0].astype(int)}


def octopus_field_series(table: Mapping[str, Any], *, column: str, time_unit: Optional[str] = None,
                         field_unit: Optional[str] = None) -> dict[str, np.ndarray]:
    """A field column of ``td.general/laser`` (its name is an argument: the file's columns were not read) in atomic
    units."""
    ct = _octopus_column(table, "t")
    cf = _octopus_column(table, column)
    units = table.get("units")
    tu = time_unit if time_unit is not None else (units[ct] if units else None)
    fu = field_unit if field_unit is not None else (units[cf] if units else None)
    d = np.asarray(table["data"], float)
    return {"t": d[:, ct] * _factor(_TIME, tu, "time"), "field": d[:, cf] * _factor(_FIELD, fu, "field")}


# ----------------------------------------------------------------------------------------------------------- SALMON
_SALMON_TOKEN = re.compile(r"(\d+):([A-Za-z_0-9]+)\[([^\]]*)\]")


def read_salmon_rt(path: PathLike) -> dict[str, Any]:
    """SALMON's ``SYSname_rt.data``: the description lines, the columns named ``n:name[unit]`` and the data."""
    p = Path(path)
    header: list[str] = []
    rows: list[list[float]] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            header.append(s.lstrip("#").strip())
            continue
        v = _floats(s)
        if v is None:
            raise ValueError(f"{p}: a data line does not parse: {s[:60]!r}")
        rows.append(v)
    cols: dict[str, tuple[int, str]] = {}
    for h in header:
        for num, name, unit in _SALMON_TOKEN.findall(h):
            cols[name] = (int(num) - 1, unit)
    data = np.array(rows, float)
    if not cols:
        raise ValueError(f"{p}: no column names n:name[unit] in the header")
    if max(c for c, _ in cols.values()) >= data.shape[1]:
        raise ValueError(f"{p}: the header names more columns than the data hold")
    return {"path": str(p), "header": header, "columns": cols, "data": data}


def salmon_series(run: Mapping[str, Any], quantity: str, component: str = "z") -> dict[str, np.ndarray]:
    """A column of :func:`read_salmon_rt` in atomic units against the time (a.u.): ``quantity`` "ddm_e" (the change of
    the electron coordinate, electrons counted positive: the library's convention), "dm" (the total dipole moment),
    "E_ext", "E_tot", "Ac_ext" or "Ac_tot"."""
    cols = run["columns"]
    it, tu = cols["Time"]
    ic, unit = cols[f"{quantity}_{component}"]
    d = np.asarray(run["data"], float)
    if quantity in ("ddm_e", "dm"):
        f = _factor(_LENGTH, unit, "length")
    elif quantity.startswith("E_"):
        f = _factor(_FIELD, unit, "field")
    elif quantity.startswith("Ac_"):
        f = _factor(_VECPOT, unit, "vector potential")
    else:
        raise KeyError(quantity)
    return {"t": d[:, it] * _factor(_TIME, tu, "time"), "value": d[:, ic] * f}


# --------------------------------------------------------------------------- the acceptance of a code's own run
def read_octopus_eigenvalues(path: PathLike) -> dict[str, np.ndarray]:
    """The occupied Kohn-Sham eigenvalues of Octopus's ``static/info`` (the table under "Eigenvalues [H]"; hartree) and
    their occupations."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    start = next((i for i, s in enumerate(lines) if s.strip().startswith("Eigenvalues [")), None)
    if start is None:
        raise ValueError(f"{path}: no eigenvalue table")
    unit = lines[start].split("[", 1)[1].split("]", 1)[0].strip().lower()
    factor = {"h": 1.0, "ev": 1.0 / HARTREE_EV}.get(unit)
    if factor is None:
        raise ValueError(f"{path}: eigenvalues in the unit {unit!r}")
    eig, occ = [], []
    for s in lines[start + 2:]:
        tok = s.split()
        if len(tok) < 4 or not tok[0].isdigit():
            break
        eig.append(float(tok[2]) * factor)
        occ.append(float(tok[3]))
    if not eig:
        raise ValueError(f"{path}: the eigenvalue table is empty")
    return {"eigenvalues": np.array(eig), "occupations": np.array(occ)}


def read_salmon_eigenvalues(path: PathLike) -> dict[str, np.ndarray]:
    """The single-particle energies of SALMON's ``SYSname_eigen.data`` (columns io, esp[a.u.], occ) and their
    occupations."""
    eig, occ = [], []
    for s in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if s.strip().startswith("#") or not s.strip():
            continue
        v = _floats(s)
        if v is None or len(v) < 3:
            continue
        eig.append(v[1])
        occ.append(v[2])
    if not eig:
        raise ValueError(f"{path}: no single-particle energies")
    return {"eigenvalues": np.array(eig), "occupations": np.array(occ)}


def read_salmon_energy(path: PathLike) -> dict[str, np.ndarray]:
    """SALMON's ``SYSname_rt_energy.data``: the time (a.u.), the total energy and its change from the initial one
    (hartree)."""
    run_ = read_salmon_rt(path)
    cols, d = run_["columns"], np.asarray(run_["data"], float)
    it, tu = cols["Time"]
    ie, eu = cols["Eall"]
    f = {"a.u.": 1.0, "au": 1.0, "ev": 1.0 / HARTREE_EV}[eu.strip().lower()]
    e = d[:, ie] * f
    return {"t": d[:, it] * _factor(_TIME, tu, "time"), "energy": e, "change": e - e[0]}


def ground_state_checks(eigenvalues: Sequence[float], occupations: Optional[Sequence[float]] = None, *,
                        degeneracy_tol: float = 1e-4) -> dict[str, Any]:
    """What a closed-shell atom's ground state must show before its response is compared: the occupied levels of the
    outer shell are an s level below a p level whose three orbitals are degenerate within ``degeneracy_tol`` hartree.
    Returns the s and p levels (``s``, ``p``: the mean of the three), the splitting of the p shell and ``accepted``."""
    e = np.asarray(eigenvalues, float)
    if occupations is not None:
        e = e[np.asarray(occupations, float) > 0.0]
    e = np.sort(e)
    if e.size < 4:
        return {"accepted": False, "why": f"{e.size} occupied levels: no closed s and p shell"}
    p = e[-3:]
    split = float(p.max() - p.min())
    ok = split <= degeneracy_tol and e[-4] < p.min() - degeneracy_tol
    out = {"s": float(e[-4]), "p": float(p.mean()), "p_splitting": split, "accepted": bool(ok)}
    if not ok:
        out["why"] = (f"the p shell is split by {split:.1e} hartree (tolerance {degeneracy_tol:.0e}): the ground state is not the "
                      "spherical atom's")
    return out


_OCTOPUS_SCF = re.compile(r"SCF\s+(\*not\*\s+)?converged(?:\s+in\s+(\d+)\s+iterations)?", re.IGNORECASE)
_SALMON_SCF_YES = re.compile(r"#GS converged at\s+(\d+)\s*:\s*([-+0-9.EeDd]+)")
_SALMON_SCF_NO = re.compile(r"#GS does not converged?\s*:\s*([-+0-9.EeDd]+)")


def scf_convergence(code: str, path: PathLike) -> dict[str, Any]:
    """Whether a ground state's self-consistency converged, as the code itself reports it: Octopus's ``static/info``
    ("SCF converged in N iterations", or "SCF not converged" between asterisks), the log of SALMON's DFT stage ("#GS converged at
    N : residual", or "#GS does not converged : residual").  Returns ``converged`` (None when the file holds neither
    line), and where given the ``iterations`` and the ``residual``.  A ground state whose iterations ran out is no
    reference: SALMON's argon at a spacing of 0.2 bohr ended at 2.1e-9 against the 1e-9 asked for."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    out: dict[str, Any] = {"converged": None}
    if code == "octopus":
        m = _OCTOPUS_SCF.search(text)
        if m:
            out["converged"] = m.group(1) is None
            if m.group(2):
                out["iterations"] = int(m.group(2))
    elif code == "salmon":
        yes, no = _SALMON_SCF_YES.search(text), _SALMON_SCF_NO.search(text)
        if no:
            out.update(converged=False, residual=float(no.group(1).replace("D", "E").replace("d", "e")))
        elif yes:
            out.update(converged=True, iterations=int(yes.group(1)), residual=float(yes.group(2).replace("D", "E").replace("d", "e")))
    else:
        raise ValueError("scf_convergence reads 'octopus' and 'salmon'")
    return out


def ground_states_agree(a: Mapping[str, Any], b: Mapping[str, Any], *, tol: float = 5e-3) -> dict[str, Any]:
    """Two codes' ground states of the same atom (:func:`ground_state_checks`): their outer p levels, the ionization
    thresholds of the response, within ``tol`` hartree of each other (5e-3: a tenth of an eV is 3.7e-3)."""
    d = abs(float(a["p"]) - float(b["p"]))
    return {"p_difference": d, "tolerance": tol, "agree": bool(d <= tol)}


def energy_conservation(t: Sequence[float], energy: Sequence[float], *, after: float = 1.0, tol: float = 0.01) -> dict[str, Any]:
    """Whether a kicked run conserves its energy once the kick is over: the largest change of the total energy after
    the time ``after`` (a.u.), relative to the energy the kick gave (the energy at ``after`` minus the initial one),
    at most ``tol``.  A propagation whose step is too long for its scheme gains energy steadily."""
    t, e = np.asarray(t, float), np.asarray(energy, float)
    i = int(np.searchsorted(t, after))
    if i >= t.size - 1:
        raise ValueError("the run is shorter than the time after which its energy is judged")
    given = float(e[i] - e[0])
    drift = float(np.max(np.abs(e[i:] - e[i])))
    rel = drift / abs(given) if given != 0.0 else float("inf")
    return {"energy_given": given, "drift": drift, "relative_drift": rel, "tolerance": tol, "conserved": bool(rel <= tol)}


# ------------------------------------------------------------------------------------------------- format self-checks
def format_checks() -> dict[str, Any]:
    """Synthetic Octopus and SALMON files (a damped dipole oscillation in a kick, in the eV-angstrom and A_eV_fs units),
    read back and converted: the largest relative deviation of the times, dipoles and fields from the values written
    in atomic units (round trip), and of the absorption cross section of the damped oscillator from its closed form."""
    import tempfile

    from ...manybody.tdcis import absorption_cross_section
    out: dict[str, Any] = {}
    n, dt = 6001, 0.05
    t = dt * np.arange(n)
    w0, g, f0, kick = 0.8, 0.05, 0.6, 1e-3
    d_au = -kick * f0 / w0 * np.sin(w0 * t) * np.exp(-g * t)         # <Z>(t) = -kick alpha(t) after E = kick delta(t)
    E_au = 0.002 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(0.3 * t)
    with tempfile.TemporaryDirectory(prefix="uq_c17_") as tmp:
        root = Path(tmp)
        oc = root / "multipoles"
        lines = ["#" * 60, "# HEADER", "# nspin        =     1", "# lmax         =     1", "#" * 60,
                 "#  Iter  t  Electronic charge(1)  <x>(1)  <y>(1)  <z>(1)",
                 "#  [Iter n.]  [hbar/eV]  [-]  [A]  [A]  [A]"]
        for i in range(n):
            lines.append(f"{i:8d} {t[i] / HARTREE_EV: .12E} {2.0: .12E} {0.0: .12E} {0.0: .12E} {d_au[i] * BOHR_ANGSTROM: .12E}")
        oc.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tab = read_octopus_table(oc)
        s = octopus_dipole_series(tab)
        out["octopus_round_trip"] = float(max(np.max(np.abs(s["t"] - t)) / t[-1], np.max(np.abs(s["dipole"] - d_au)) / np.max(np.abs(d_au))))
        sa = root / "He_rt.data"
        hl = ["# Real time calculation:", "# Ac_ext: External vector potential field", "# E_ext: External electric field",
              "# Ac_tot: Total vector potential field", "# E_tot: Total electric field",
              "# ddm_e: Change of dipole moment (electrons/plus definition)",
              "# dm: Total dipole moment (electrons/minus + ions/plus)",
              "# 1:Time[fs] 2:Ac_ext_x[fs*V/Angstrom] 3:Ac_ext_y[fs*V/Angstrom] 4:Ac_ext_z[fs*V/Angstrom] "
              "5:E_ext_x[V/Angstrom] 6:E_ext_y[V/Angstrom] 7:E_ext_z[V/Angstrom] 8:Ac_tot_x[fs*V/Angstrom] "
              "9:Ac_tot_y[fs*V/Angstrom] 10:Ac_tot_z[fs*V/Angstrom] 11:E_tot_x[V/Angstrom] 12:E_tot_y[V/Angstrom] "
              "13:E_tot_z[V/Angstrom] 14:ddm_e_x[Angstrom] 15:ddm_e_y[Angstrom] 16:ddm_e_z[Angstrom] 17:dm_x[Angstrom] "
              "18:dm_y[Angstrom] 19:dm_z[Angstrom]"]
        A_au = -np.concatenate([[0.0], np.cumsum(0.5 * (E_au[1:] + E_au[:-1]) * dt)])
        rows = []
        for i in range(n):
            v = np.zeros(19)
            v[0] = t[i] * AU_TIME_FS
            v[3] = A_au[i] * AU_TIME_FS * AU_FIELD_V_PER_ANGSTROM
            v[6] = E_au[i] * AU_FIELD_V_PER_ANGSTROM
            v[9], v[12] = v[3], v[6]
            v[15] = d_au[i] * BOHR_ANGSTROM
            v[18] = -d_au[i] * BOHR_ANGSTROM
            rows.append(" ".join(f"{x: .12E}" for x in v))
        sa.write_text("\n".join(hl + rows) + "\n", encoding="utf-8")
        run = read_salmon_rt(sa)
        dd = salmon_series(run, "ddm_e")
        ee = salmon_series(run, "E_ext")
        aa = salmon_series(run, "Ac_ext")
        out["salmon_round_trip"] = float(max(np.max(np.abs(dd["t"] - t)) / t[-1], np.max(np.abs(dd["value"] - d_au)) / np.max(np.abs(d_au)),
                                             np.max(np.abs(ee["value"] - E_au)) / np.max(np.abs(E_au)),
                                             np.max(np.abs(aa["value"] - A_au)) / np.max(np.abs(A_au))))
        out["salmon_dm_is_minus_ddm_e"] = float(np.max(np.abs(salmon_series(run, "dm")["value"] + dd["value"])))
    # the kicked damped oscillator: alpha(w) = f0/(w0^2 - (w + i g)^2) exactly for the continuous transform; the
    # trapezoid rule on the samples deviates at the order (w dt)^2/12
    om = np.linspace(0.6, 1.0, 9)
    Ek = np.zeros(n)
    Ek[0] = 2.0 * kick / dt                                               # the kick: one sample of trapezoid weight dt/2
    sig = np.asarray(absorption_cross_section(t, d_au, Ek, om)["sigma"], float)
    alpha = f0 / (w0**2 - (om + 1j * g) ** 2)
    sig_cf = 4 * math.pi / 137.035999084 * om * np.imag(alpha)
    out["kick_cross_section_closed_form"] = float(np.max(np.abs(sig - sig_cf)) / np.max(np.abs(sig_cf)))
    out["kick_cross_section_quadrature_order"] = float((om.max() * dt) ** 2 / 12)
    return out
