# SPDX-License-Identifier: MIT
"""Runners for the independent codes, where they install.

A runner turns a case of the library (an atom, a kick or the library's sin^2 pulse, a box) into the input of an
independent code, runs the code when its executable is found (``shutil.which``, or the ``executable`` given), and reads
its outputs with the library's adapters (:mod:`.tddft_outputs` for Octopus and SALMON, :mod:`.external_outputs` for
tRecX). Without the executable, :func:`prepare` writes the input, the command and ``run_meta.json`` (the case, the
code's units, the file to read) for a run elsewhere: the long runs take them from there.

* **Octopus** (TDDFT on real-space grids; N. Tancogne-Dejean et al., J. Chem. Phys. 152, 124119 (2020)): ``inp`` of the
  ground state, then of the time propagation, in Octopus's atomic units (Octopus 14 and later reject the obsolete
  ``Units`` variable), a sphere of radius ``box_radius`` with the grid ``spacing``, the pseudopotential set
  :data:`OCTOPUS_PSEUDOPOTENTIAL_SET` (the default set of Octopus 15 holds neither neon nor argon);
  the propagation takes a delta kick (``TDDeltaStrength``, linear response) or the library's pulse
  E(t) = E0 sin^2(pi t / tau) cos(omega t) as ``TDExternalFields`` with a ``tdf_from_expr`` envelope, ``aetrs``
  steps of ``dt``, ``td.general/multipoles`` written (:func:`~.tddft_outputs.read_octopus_table`).
* **SALMON** (M. Noda et al., Comput. Phys. Commun. 235, 356 (2019)): the namelist ``<sysname>.inp`` of an isolated atom
  (``theory = 'dft'``, then ``'tddft_response'`` with an impulse or ``'tddft_pulse'`` with the field above), its
  ``<sysname>_rt.data`` read by :func:`~.tddft_outputs.read_salmon_rt`; the pseudopotential file is the operator's.  The
  box is a whole number of grid steps (``al`` = n ``dl``, n the smallest at least 2 ``box_radius``/``dl``: SALMON stops
  otherwise), and ``nelec`` is the pseudopotential's valence (its ``zion``), not the atomic number.  The TDDFT stage
  reads the ground state from ``restart/`` while the DFT stage writes ``data_for_restart/``:
  :func:`salmon_restart_directory` links the two before the second stage.
* **tRecX** (A. Scrinzi, Comput. Phys. Commun. 270, 108146 (2022); haCC: V. P. Majety and A. Scrinzi, and Chundayil,
  Majety and Scrinzi, Comput. Phys. Commun. 303, 109279 (2024)): no input writer, since its grammar could not be read
  here; :func:`run_trecx` takes the operator's ``.inp``, runs ``tRecX <inp>`` in its directory and reads the run
  directory with :func:`~.external_outputs.read_trecx`.

The inputs use the codes' documented variables (Octopus 14-15, SALMON 2.x); the operator checks them against the
installed versions, and a run the code rejects is reported (``status="failed"`` with its output), not repaired here. The
The independent-code runs (Octopus 15.1, SALMON 2.2.2; ``docs/long_runs/2026-11-03_independent_codes/specification.md``)
found three such rejections in the inputs, since corrected: Octopus's obsolete ``Units``, SALMON's box of 2
x 20 bohr that is no multiple of its 0.3-bohr step, and SALMON's ``nelec`` set to Z for pseudopotentials of eight
valence electrons.  The convergence-partner runs (``docs/long_runs/2026-11-29_convergence_partners``) ran the six lines
with two settings from their environment that the runner now writes itself: Octopus's pseudopotential set and
SALMON's restart directory.

The ground states of neon and argon at four grid spacings
(``docs/long_runs/2026-12-13_ladder_and_tddft_ground_states``) showed what SALMON 2.2.2 needs beyond that:

* In an isolated system SALMON 2.2.2 continues a pseudopotential as -Z_ion/r beyond its table only in the columns of
  the angular channels (``input_pp.f90``, "outside mr"); a psp8 file's local potential is kept in another column and
  stays zero beyond the file's last radius (3.99 bohr in the PseudoDojo files).  The outer s and p levels of neon and
  argon then lie 1.0e-2 and 4.3e-2 hartree above the pseudopotential's own (a radial solution of the pseudo-atom with
  the potential cut there gives SALMON's levels, and with the Coulomb tail Octopus's).  :func:`prepare` therefore gives
  SALMON a copy of the file whose table reaches the corner of the box (:func:`extend_psp8`: the local potential
  continued as -Z_ion/r, the projectors and the densities as zero).
* Its restart writer stops for an isolated box with an odd number of grid points per edge
  (``MPI_Type_create_subarray``, a start of -1): :func:`salmon_box` gives an even number.
* Its ground state needs more than 300 self-consistency iterations at spacings of 0.2 bohr and below (the runner
  asks for up to 1,000), and about 5 GB of memory per process on eight processes at 0.15 bohr; :func:`acceptance`
  reads whether the self-consistency converged (:func:`~.tddft_outputs.scf_convergence`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

__all__ = ["TDDFTCase", "EXECUTABLES", "OCTOPUS_PSEUDOPOTENTIAL_SET", "find_executable", "octopus_inputs", "salmon_input",
           "salmon_box", "salmon_restart_directory", "salmon_time_step", "taylor_step_bound", "pseudo_valence", "read_psp8",
           "extend_psp8", "prepare", "acceptance", "run", "kick_cross_section", "compare_kicks", "run_trecx"]

PathLike = Union[str, Path]

#: the executables searched on the PATH for each code
EXECUTABLES: dict[str, tuple[str, ...]] = {"octopus": ("octopus",), "salmon": ("salmon", "salmon.cpu", "salmon.mpi"),
                                           "trecx": ("tRecX", "trecx")}

_ELEMENTS = {"H": 1, "He": 2, "Li": 3, "Be": 4, "Ne": 10, "Na": 11, "Mg": 12, "Ar": 18, "Kr": 36, "Xe": 54}
#: the valence of the norm-conserving pseudopotentials the cluster used (PseudoDojo ONCVPSP-LDA-PDv0.4: Ne and Ar
#: zion 8), and the all-electron light atoms; other elements need ``valence`` or a pseudopotential file to read
_VALENCE = {"H": 1, "He": 2, "Ne": 8, "Ar": 8}


@dataclass(frozen=True)
class TDDFTCase:
    """An atom in a box for a TDDFT code: ``element``, the box radius and grid spacing (bohr), the functional
    (``"lda"``: Perdew-Zunger LDA, Octopus ``lda_x + lda_c_pz``, SALMON ``PZ``), and either a kick of strength ``kick``
    (a.u. of momentum along z) or the library's sin^2 pulse (``E0``, ``omega``, ``n_cycles``); the step ``dt`` and the
    end ``t_end`` (a.u.)."""
    element: str = "He"
    box_radius: float = 20.0
    spacing: float = 0.3
    functional: str = "lda"
    kind: str = "kick"
    kick: float = 0.01
    E0: float = 0.0
    omega: float = 0.057
    n_cycles: float = 4.0
    dt: float = 0.02
    t_end: float = 400.0
    label: str = "case"

    @property
    def Z(self) -> int:
        if self.element not in _ELEMENTS:
            raise KeyError(f"unknown element {self.element!r}")
        return _ELEMENTS[self.element]

    @property
    def tau(self) -> float:
        return 2 * math.pi * self.n_cycles / self.omega

    def steps(self) -> int:
        return int(math.ceil(self.t_end / self.dt - 1e-9))

    def check(self) -> None:
        if self.kind not in ("kick", "pulse"):
            raise ValueError("kind must be 'kick' or 'pulse'")
        if self.functional != "lda":
            raise ValueError("the runners write the LDA (Perdew-Zunger) only")
        if self.kind == "pulse" and self.E0 <= 0:
            raise ValueError("a pulse needs E0 > 0")


def find_executable(code: str, executable: Optional[PathLike] = None) -> Optional[str]:
    """The executable of ``code`` (``executable`` if it exists, else the first of :data:`EXECUTABLES` on the PATH)."""
    if executable is not None:
        p = Path(executable)
        return str(p) if p.exists() else shutil.which(str(executable))
    for name in EXECUTABLES[code]:
        w = shutil.which(name)
        if w:
            return w
    return None


# -------------------------------------------------------------------------------------------------------- Octopus
#: The pseudopotential set of the Octopus inputs: the default set of Octopus 15 holds neither neon nor argon, and this
#: LDA set holds the noble gases and matches the inputs' exchange-correlation functional.
OCTOPUS_PSEUDOPOTENTIAL_SET = "pseudodojo_lda"


def octopus_inputs(case: TDDFTCase) -> dict[str, str]:
    """The ``inp`` texts of the ground state (``"gs"``) and of the propagation (``"td"``) for Octopus."""
    case.check()
    system = "\n".join([
        "Dimensions = 3",
        "BoxShape = sphere",
        f"Radius = {case.box_radius:.6g}",
        f"Spacing = {case.spacing:.6g}",
        "%Coordinates",
        f'  "{case.element}" | 0.0 | 0.0 | 0.0',
        "%",
        f"PseudopotentialSet = {OCTOPUS_PSEUDOPOTENTIAL_SET}",
        "XCFunctional = lda_x + lda_c_pz",
        "SpinComponents = unpolarized",
    ])
    gs = "\n".join(["# ultrafastQ runner: ground state", "CalculationMode = gs", "FromScratch = yes", system,
                    "ConvRelDens = 1e-9", "MaximumIter = 300", ""])
    td = ["# ultrafastQ runner: time propagation", "CalculationMode = td", "FromScratch = yes", system,
          "TDPropagator = aetrs", f"TDTimeStep = {case.dt:.6g}", f"TDMaxSteps = {case.steps()}"]
    if case.kind == "kick":
        td += [f"TDDeltaStrength = {case.kick:.6g}", "TDPolarizationDirection = 3"]
    else:
        td += [f"omega = {case.omega:.10g}", f"E0 = {case.E0:.10g}", f"T_pulse = {case.tau:.10g}",
               "%TDExternalFields", '  electric_field | 0 | 0 | 1 | omega | "envelope"', "%",
               "%TDFunctions",
               '  "envelope" | tdf_from_expr | "E0*(sin(pi*t/T_pulse))^2*step(T_pulse-t)"', "%"]
    td += ["%TDOutput", "  multipoles", "  laser", "%", ""]
    return {"gs": gs, "td": "\n".join(td)}


# --------------------------------------------------------------------------------------------------------- SALMON
def pseudo_valence(path: PathLike) -> int:
    """The valence (``zion``) of a pseudopotential file in ABINIT's psp8 or psp format: the second number of its second
    line (``zatom, zion, pspd``)."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path}: not a pseudopotential file")
    z = float(lines[1].replace("d", "e").replace("D", "E").split()[1])
    if z <= 0 or abs(z - round(z)) > 1e-6:
        raise ValueError(f"{path}: zion {z} is not a positive whole number")
    return int(round(z))


def salmon_box(case: TDDFTCase) -> tuple[int, float]:
    """SALMON's grid of the case: (n, al) with al = n dl the box's edge, n the smallest even number with n dl at least
    twice ``box_radius``.  SALMON stops when al/dl is not a whole number ("abs((rsize/dl)-dble(lg%num)) is too large"),
    and SALMON 2.2.2 cannot write the ground state of an isolated box with an odd number of points per edge (its
    restart writer passes a start of -1 to ``MPI_Type_create_subarray``: the ground states at 0.15 bohr, 267 points)."""
    n = int(math.ceil(2 * case.box_radius / case.spacing - 1e-9))
    n += n % 2
    return n, n * case.spacing


def _psp8_numbers(line: str) -> list[float]:
    return [float(x.replace("D", "E").replace("d", "e")) for x in line.split()]


def read_psp8(path: PathLike) -> dict[str, Any]:
    """A norm-conserving pseudopotential in ABINIT's psp8 format, as ONCVPSP writes it (the PseudoDojo tables): the
    header (``zatom``, ``zion``, ``pspxc``, ``lmax``, ``lloc``, ``mmax``, ``rchrg``, ``fchrg``, ``nproj``), the radial
    grid ``r`` (uniform), per angular momentum the projectors r beta(r) (``projectors[l]``, one column each) with their
    energies (``ekb[l]``), the local potential ``vloc``, the model core density ``core`` (None without a nonlinear core
    correction) and the valence density ``valence`` (None when the file holds none), both as densities (the file's
    4 pi rho divided by 4 pi); ``blocks`` names the rows of each table for :func:`extend_psp8`.  Files with the local
    potential in an angular channel (``lloc <= lmax``) or with spin-orbit projectors are not read (ValueError)."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").split("\n")
    try:
        zatom, zion = _psp8_numbers(" ".join(lines[1].split()[:2]))
        pspcod, pspxc, lmax, lloc, mmax = (int(round(x)) for x in _psp8_numbers(" ".join(lines[2].split()[:5])))
        rchrg, fchrg = _psp8_numbers(" ".join(lines[3].split()[:2]))
        nproj = [int(x) for x in lines[4].split()[: lmax + 1]]
        extension = int(lines[5].split()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"{path}: not a psp8 pseudopotential file ({exc})") from exc
    if pspcod != 8:
        raise ValueError(f"{path}: pspcod {pspcod}, not the psp8 format")
    if lloc <= lmax or extension not in (0, 1) or any(n < 1 for n in nproj):
        raise ValueError(f"{path}: a psp8 file with lloc {lloc} <= lmax {lmax}, spin-orbit projectors or a channel without "
                         "projectors is not read here")

    def table(start: int, what: str) -> np.ndarray:
        rows = np.array([_psp8_numbers(lines[start + i]) for i in range(mmax)])
        if not np.array_equal(rows[:, 0], np.arange(1, mmax + 1)):
            raise ValueError(f"{path}: the rows of {what} are not numbered 1 to {mmax}")
        return rows

    k = 6
    blocks: list[dict[str, Any]] = []
    proj, ekb = {}, {}
    r = None
    for ll in range(lmax + 1):
        head = lines[k].split()
        if int(head[0]) != ll:
            raise ValueError(f"{path}: the block of l = {ll} begins with {lines[k]!r}")
        ekb[ll] = _psp8_numbers(" ".join(head[1: 1 + nproj[ll]]))
        rows = table(k + 1, f"the projectors of l = {ll}")
        r = rows[:, 1]
        proj[ll] = rows[:, 2: 2 + nproj[ll]]
        blocks.append({"what": f"projectors l={ll}", "first": k + 1, "columns": rows.shape[1]})
        k += 1 + mmax
    if int(lines[k].split()[0]) != lloc:
        raise ValueError(f"{path}: the local potential's block begins with {lines[k]!r}, not lloc = {lloc}")
    rows = table(k + 1, "the local potential")
    vloc = rows[:, 2]
    blocks.append({"what": "vloc", "first": k + 1, "columns": rows.shape[1]})
    k += 1 + mmax
    core = None
    if fchrg > 0.0:
        rows = table(k, "the model core density")
        core = rows[:, 2] / (4.0 * math.pi)
        blocks.append({"what": "core", "first": k, "columns": rows.shape[1]})
        k += mmax
    valence = None
    if extension == 1:
        rows = table(k, "the valence density")
        valence = rows[:, 2] / (4.0 * math.pi)
        blocks.append({"what": "valence", "first": k, "columns": rows.shape[1]})
        k += mmax
    assert r is not None
    step = float(r[1] - r[0])
    if not np.allclose(np.diff(r), step, rtol=0.0, atol=1e-9):
        raise ValueError(f"{path}: the radial grid is not uniform")
    return {"zatom": zatom, "zion": zion, "pspxc": pspxc, "lmax": lmax, "lloc": lloc, "mmax": mmax, "rchrg": rchrg, "fchrg": fchrg,
            "nproj": nproj, "r": r, "step": step, "projectors": proj, "ekb": ekb, "vloc": vloc, "core": core, "valence": valence,
            "blocks": blocks, "rest": k, "lines": lines}


def extend_psp8(path: PathLike, out: PathLike, r_max: float) -> dict[str, Any]:
    """Write ``out``, the psp8 pseudopotential ``path`` with its tables continued on the same uniform grid to at least
    ``r_max`` bohr: the local potential as -Z_ion/r (what it is beyond the core; within 1.4e-5 hartree bohr of it at the
    end of the PseudoDojo tables), the projectors, the model core density and the valence density as zero.  The
    pseudopotential is the same; a code that takes the local potential from the table alone (SALMON 2.2.2 in an
    isolated system) then finds the Coulomb tail there.  Returns the file's SHA-256, the radius its table ended at, the
    radius the new one reaches, the numbers of rows and the largest |r V_loc + Z_ion| over the last tenth of the old
    table (how close to the Coulomb tail the table ends)."""
    src = Path(path)
    p = read_psp8(src)
    lines, mmax, step = list(p["lines"]), int(p["mmax"]), float(p["step"])
    r_last = float(p["r"][-1])
    rows_new = max(mmax, int(math.ceil(float(r_max) / step - 1e-9)) + 1)
    tail = slice(int(0.9 * mmax), mmax)
    info = {"sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "table_ended_at": r_last, "extended_to": (rows_new - 1) * step,
            "rows": mmax, "rows_written": rows_new, "zion": float(p["zion"]),
            "coulomb_tail_at_the_end": float(np.max(np.abs(p["r"][tail] * p["vloc"][tail] + p["zion"])))}

    def number(x: float) -> str:
        return f"{x:21.13E}".replace("E", "D")

    for blk in reversed(p["blocks"]):                         # from the last block on, so that the earlier rows keep their lines
        extra = []
        for i in range(mmax + 1, rows_new + 1):
            r = (i - 1) * step
            values = [0.0] * (blk["columns"] - 2)
            if blk["what"] == "vloc":
                values[0] = -float(p["zion"]) / r
            extra.append(f"{i:6d}" + number(r) + "".join(number(v) for v in values))
        at = blk["first"] + mmax
        lines[at:at] = extra
    head = lines[2].split()
    note = " ".join(head[6:]) if len(head) > 6 else "pspcod,pspxc,lmax,lloc,mmax,r2well"
    lines[2] = f"{head[0]}   {head[1]}   {head[2]}     {head[3]}   {rows_new}     {head[5]}    {note}"
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    return info


#: the largest eigenvalue of -d^2/dx^2 on a grid of spacing 1 with the nine-point (eighth-order) central stencil, the
#: default of SALMON and Octopus: 205/72 + 2 (8/5 + 1/5 + 8/315 + 1/560)
_STENCIL_MAX = 205.0 / 72.0 + 2.0 * (8.0 / 5.0 + 1.0 / 5.0 + 8.0 / 315.0 + 1.0 / 560.0)


def taylor_step_bound(spacing: float, order: int = 4) -> float:
    """The largest step (a.u.) at which a Taylor expansion of exp(-i H dt) of ``order`` 4 is stable for the kinetic
    energy of a cubic grid of this spacing (the nine-point stencil in each direction): 2 sqrt(2) over the largest
    kinetic eigenvalue, 3 x 3.2508 / spacing^2 (0.026 a.u. at 0.3 bohr).  The potential and the pseudopotential's
    projectors raise the largest eigenvalue of H, so a propagator needs a margin below this bound."""
    if int(order) != 4:
        raise ValueError("the bound is that of the fourth-order expansion (stable on the imaginary axis up to 2 sqrt(2))")
    return float(2.0 * math.sqrt(2.0) / (3.0 * 0.5 * _STENCIL_MAX / float(spacing) ** 2))


def salmon_time_step(case: TDDFTCase, *, margin: float = 0.5) -> tuple[float, int]:
    """The step SALMON runs for the case, (dt, n): the case's step divided by the smallest whole number n for which
    it is at most ``margin`` times :func:`taylor_step_bound`.  SALMON's default propagator applies the fourth-order
    expansion over the whole step, so it needs the margin itself (Octopus's default applies it over half steps, twice
    the bound).  At 0.3 bohr a step of 0.025 a.u. is 0.96 of the bound: SALMON's runs of neon and argon at that step
    gained energy steadily after the kick, by 12 % and 17 times the energy the kick gave."""
    limit = float(margin) * taylor_step_bound(case.spacing)
    n = max(1, int(math.ceil(case.dt / limit - 1e-9)))
    return case.dt / n, n


def salmon_input(case: TDDFTCase, *, stage: str = "tddft", pseudo_file: str = "./pseudo.psp8",
                 lloc: int = 1, valence: Optional[int] = None) -> str:
    """The SALMON namelist of the case: ``stage="dft"`` (the ground state) or ``"tddft"`` (``tddft_response`` with an
    impulse, or ``tddft_pulse`` with the Acos2 vector potential of the case's peak field and duration), at the step of
    :func:`salmon_time_step` (the case's step divided so that SALMON's propagator is stable on the grid).  ``nelec`` is
    ``valence``, else the pseudopotential file's ``zion`` when it can be read, else the valence of the cluster's
    pseudopotentials (:data:`_VALENCE`); the box is :func:`salmon_box`; the self-consistency may take up to 1,000
    iterations to a density change of 1e-9 (300 did not suffice at spacings of 0.2 bohr and below)."""
    case.check()
    if valence is None:
        pf = Path(pseudo_file)
        if pf.is_file():
            valence = pseudo_valence(pf)
        elif case.element in _VALENCE:
            valence = _VALENCE[case.element]
        else:
            raise ValueError(f"the valence of {case.element}'s pseudopotential is not known: give valence= or the file")
    nelec = int(valence)
    if not 0 < nelec <= case.Z:
        raise ValueError(f"valence {nelec} for {case.element} (Z = {case.Z})")
    nstate = max(1, int(math.ceil(nelec / 2)))
    if stage not in ("dft", "tddft"):
        raise ValueError("stage must be 'dft' or 'tddft'")
    theory = "dft" if stage == "dft" else ("tddft_response" if case.kind == "kick" else "tddft_pulse")
    _, L = salmon_box(case)
    out = ["&calculation", f"  theory = '{theory}'", "/",
           "&control", f"  sysname = '{case.label}'", "/",
           "&units", "  unit_system = 'a.u.'", "/",
           "&system", "  yn_periodic = 'n'", f"  al = {L:.6f}d0, {L:.6f}d0, {L:.6f}d0", "  nelem = 1", "  natom = 1",
           f"  nelec = {nelec}", f"  nstate = {nstate}", "/",
           "&pseudo", f"  file_pseudo(1) = '{pseudo_file}'", f"  izatom(1) = {case.Z}", f"  lloc_ps(1) = {int(lloc)}", "/",
           "&functional", "  xc = 'PZ'", "/",
           "&rgrid", f"  dl = {case.spacing:.6f}d0, {case.spacing:.6f}d0, {case.spacing:.6f}d0", "/",
           "&scf", "  nscf = 1000", "  threshold = 1.0d-9", "/"]
    if stage == "tddft":
        dt, n_sub = salmon_time_step(case)
        out += ["&tgrid", f"  dt = {dt:.6f}d0", f"  nt = {case.steps() * n_sub}", "/"]
        if case.kind == "kick":
            out += ["&emfield", "  ae_shape1 = 'impulse'", f"  e_impulse = {case.kick:.6e}", "  epdir_re1 = 0.0d0, 0.0d0, 1.0d0", "/"]
        else:
            I = case.E0**2 * 3.50944758e16
            out += ["&emfield", "  ae_shape1 = 'Acos2'", f"  I_wcm2_1 = {I:.6e}", f"  omega1 = {case.omega:.8f}d0",
                    f"  tw1 = {case.tau:.6f}d0", "  phi_cep1 = 0.25d0", "  epdir_re1 = 0.0d0, 0.0d0, 1.0d0", "/"]
    out += ["&atomic_coor", f"  '{case.element}' 0.0d0 0.0d0 0.0d0 1", "/", ""]
    return "\n".join(out)


def salmon_restart_directory(directory: PathLike) -> bool:
    """Give SALMON's TDDFT stage the ground state of its DFT stage: the DFT stage writes ``data_for_restart/`` and the
    TDDFT stage reads ``restart/``, so ``restart`` is made a link to ``data_for_restart`` where the first exists and the
    second does not.  Returns whether the link was made."""
    d = Path(directory)
    src, dst = d / "data_for_restart", d / "restart"
    if src.is_dir() and not dst.exists() and not dst.is_symlink():
        os.symlink("data_for_restart", dst, target_is_directory=True)
        return True
    return False


# ----------------------------------------------------------------------------------------------- prepare and run
def _coulomb_tail_copy(pf: Path, d: Path, al: float, spacing: float) -> tuple[Optional[str], dict[str, Any]]:
    """The copy of a psp8 file that SALMON reads for an isolated atom (:func:`extend_psp8` to the corner of the box
    and two bohr beyond), written into ``d``: (its name, what was done).  A file that is not there or is not a psp8
    file with a separate local potential is left as it is, with the reason."""
    if not pf.is_file():
        return None, {"extended": False, "why": f"{pf.name} was not there when the inputs were written: SALMON 2.2.2 then "
                                                 "takes a psp8 file's local potential as zero beyond its table"}
    if pf.suffix != ".psp8":
        return None, {"extended": False, "why": f"{pf.name} is not a psp8 file"}
    name = pf.stem + "_coulomb_tail.psp8"
    try:
        info = extend_psp8(pf, d / name, 0.5 * math.sqrt(3.0) * (al + 2.0 * spacing) + 2.0)
    except ValueError as exc:
        return None, {"extended": False, "why": str(exc)}
    return name, {"extended": True, "file": name, "source": pf.name, **info}


def prepare(case: TDDFTCase, code: str, directory: PathLike, *, pseudo_file: str = "./pseudo.psp8",
            valence: Optional[int] = None, coulomb_tail: bool = True) -> dict[str, Any]:
    """Write the inputs of ``code`` (``"octopus"`` or ``"salmon"``) for ``case`` into ``directory``, with
    ``run_meta.json`` (the case, the stages, the commands, the output to read; for SALMON the box, the valence and
    the pseudopotential file); returns the meta.  A relative ``pseudo_file`` is read from ``directory`` for its
    valence.  With ``coulomb_tail`` (the default) SALMON's inputs name a copy of a psp8 file whose table carries the
    local potential's Coulomb tail to the corner of the box (:func:`extend_psp8`; ``meta["pseudopotential"]`` records
    the source's SHA-256 and the radii), since SALMON 2.2.2 takes the potential as zero beyond the table."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    extra: dict[str, Any] = {}
    if code == "octopus":
        texts = octopus_inputs(case)
        stages = []
        for stage in ("gs", "td"):
            (d / f"inp.{stage}").write_text(texts[stage], encoding="utf-8")
            stages.append({"stage": stage, "input": f"inp.{stage}", "command": "cp inp.%s inp && octopus" % stage})
        output = "td.general/multipoles"
    elif code == "salmon":
        stages = []
        pf = Path(pseudo_file) if Path(pseudo_file).is_absolute() else d / pseudo_file
        if valence is None and pf.is_file():
            valence = pseudo_valence(pf)
        elif valence is None:
            valence = _VALENCE.get(case.element)
        n, al = salmon_box(case)
        dt_run, n_sub = salmon_time_step(case)
        extra = {"valence": valence, "grid": {"n": n, "al": al, "dl": case.spacing},
                 "time_step": {"dt": dt_run, "steps_per_case_step": n_sub, "taylor_bound": taylor_step_bound(case.spacing)}}
        named = pseudo_file
        if coulomb_tail:
            copy, extra["pseudopotential"] = _coulomb_tail_copy(pf, d, al, case.spacing)
            if copy is not None:
                named = "./" + copy
        else:
            extra["pseudopotential"] = {"extended": False, "why": "coulomb_tail=False"}
        for stage in ("dft", "tddft"):
            name = f"{case.label}_{stage}.inp"
            (d / name).write_text(salmon_input(case, stage=stage, pseudo_file=named, valence=valence), encoding="utf-8")
            stages.append({"stage": stage, "input": name, "command": (f"salmon < {name}" if stage == "dft" else
                                                                   f"ln -s data_for_restart restart && salmon < {name}")})
        output = f"{case.label}_rt.data"
    else:
        raise ValueError("prepare writes inputs for 'octopus' and 'salmon' (tRecX: run_trecx with the operator's input)")
    meta = {"code": code, "case": asdict(case), "stages": stages, "output": output, "units": "atomic",
            "dipole": "the electron coordinate <Z> (Octopus <z>(1); SALMON ddm_e_z)", "writer": "ultrafastq.benchmarks.independent.runners",
            **extra}
    (d / "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def _read(code: str, d: Path, meta: dict[str, Any]) -> dict[str, np.ndarray]:
    from .tddft_outputs import octopus_dipole_series, read_octopus_table, read_salmon_rt, salmon_series
    if code == "octopus":
        s = octopus_dipole_series(read_octopus_table(d / meta["output"]))
        return {"t": np.asarray(s["t"], float), "dipole": np.asarray(s["dipole"], float)}
    run_ = read_salmon_rt(d / meta["output"])
    s = salmon_series(run_, "ddm_e")
    return {"t": np.asarray(s["t"], float), "dipole": np.asarray(s["value"], float)}


def acceptance(code: str, directory: PathLike, meta: dict[str, Any]) -> dict[str, Any]:
    """Whether the run in ``directory`` is sound, from the code's own outputs (:mod:`.tddft_outputs`): the ground
    state's self-consistency converged (``scf``: Octopus's ``static/info``, the log of SALMON's DFT stage), its outer
    p shell degenerate (``ground_state``), and for SALMON's kick the energy conserved after the kick (``energy``).
    ``accepted`` is False when a check fails and None when no output for a check was written (a code version that
    names its files otherwise: the checks are then not made, and the comparison says so)."""
    from .tddft_outputs import (
        energy_conservation,
        ground_state_checks,
        read_octopus_eigenvalues,
        read_salmon_eigenvalues,
        read_salmon_energy,
        scf_convergence,
    )
    d = Path(directory)
    label = meta["case"]["label"]
    out: dict[str, Any] = {}
    eig = d / "static" / "info" if code == "octopus" else d / f"{label}_eigen.data"
    if eig.is_file():
        e = read_octopus_eigenvalues(eig) if code == "octopus" else read_salmon_eigenvalues(eig)
        out["ground_state"] = ground_state_checks(e["eigenvalues"], e["occupations"])
    log = d / "static" / "info" if code == "octopus" else d / "dft.log"
    if log.is_file():
        scf = scf_convergence(code, log)
        if scf["converged"] is not None:
            out["scf"] = scf
    en = d / f"{label}_rt_energy.data"
    if code == "salmon" and meta["case"]["kind"] == "kick" and en.is_file():
        r = read_salmon_energy(en)
        if r["t"].size > 2 and r["t"][-1] > 2.0:
            out["energy"] = energy_conservation(r["t"], r["energy"])
    verdicts = [out[k][key] for k, key in (("scf", "converged"), ("ground_state", "accepted"), ("energy", "conserved")) if k in out]
    out["accepted"] = None if not verdicts else bool(all(verdicts))
    return out


def run(case: TDDFTCase, code: str, directory: PathLike, *, executable: Optional[PathLike] = None,
        timeout: Optional[float] = None, pseudo_file: str = "./pseudo.psp8", valence: Optional[int] = None,
        coulomb_tail: bool = True) -> dict[str, Any]:
    """Prepare the case and, where the code's executable is found, run its stages in ``directory`` and read the dipole
    series (atomic units).  Returns ``status`` ("prepared": no executable; "ran"; "failed": a stage's exit code or a
    missing output, with its output kept), the meta and, after a run, ``t``, ``dipole`` and ``acceptance``
    (:func:`acceptance`: whether the code's own outputs show a sound run; a run that is not accepted is no reference)."""
    d = Path(directory)
    meta = prepare(case, code, d, pseudo_file=pseudo_file, valence=valence, coulomb_tail=coulomb_tail)
    exe = find_executable(code, executable)
    if exe is None:
        return {"status": "prepared", "meta": meta, "directory": str(d)}
    logs = []
    for st in meta["stages"]:
        if code == "octopus":
            shutil.copyfile(d / st["input"], d / "inp")
            proc = subprocess.run([exe], cwd=d, capture_output=True, text=True, timeout=timeout)
        else:
            salmon_restart_directory(d)
            with open(d / st["input"], encoding="utf-8") as fh:
                proc = subprocess.run([exe], cwd=d, stdin=fh, capture_output=True, text=True, timeout=timeout)
        (d / f"{st['stage']}.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        logs.append({"stage": st["stage"], "returncode": proc.returncode})
        if proc.returncode != 0:
            return {"status": "failed", "meta": meta, "directory": str(d), "logs": logs}
    if not (d / meta["output"]).exists():
        return {"status": "failed", "meta": meta, "directory": str(d), "logs": logs, "missing": meta["output"]}
    out = {"status": "ran", "meta": meta, "directory": str(d), "logs": logs, "executable": exe}
    out.update(_read(code, d, meta))
    out["acceptance"] = acceptance(code, d, meta)
    return out


def kick_cross_section(t: Any, dipole: Any, kick: float, omega: Any, *, damping: float = 0.005) -> np.ndarray:
    """The absorption cross section (a.u.) of a kicked run: sigma(w) = 4 pi w / c Im alpha(w) with alpha(w) =
    -(1/kick) int <Z>(t) e^(i w t - damping t) dt (the dipole after E = kick delta(t) is -kick alpha(t)), by the
    trapezoid rule on the run's samples."""
    t, d = np.asarray(t, float), np.asarray(dipole, float)
    w = np.atleast_1d(np.asarray(omega, float))
    f = (d - d[0]) * np.exp(-float(damping) * (t - t[0]))
    alpha = -np.trapezoid(f[None, :] * np.exp(1j * w[:, None] * (t - t[0])[None, :]), t, axis=1) / float(kick)
    return np.asarray(4.0 * math.pi / 137.035999084 * w * np.imag(alpha))


def compare_kicks(a: dict[str, Any], b: dict[str, Any], *, band: tuple[float, float] = (1.0, 3.0), points: int = 201,
                  damping: float = 0.005, tol: float = 0.10) -> dict[str, Any]:
    """Two codes' kicked runs of one case (the returns of :func:`run`): the relative rms difference of their absorption
    cross sections (:func:`kick_cross_section`) over the photon energies ``band`` (hartree), against ``tol``.  The runs
    are compared only when both ran and neither failed its acceptance (:func:`acceptance`; a run without acceptance
    outputs counts as not refused) and their ground states agree (:func:`.tddft_outputs.ground_states_agree`, where
    both wrote one): otherwise ``compared`` is False and ``why`` says which run is no reference."""
    from .tddft_outputs import ground_states_agree
    why = []
    for name, r in (("the first run", a), ("the second run", b)):
        if r.get("status") != "ran":
            why.append(f"{name} has the status {r.get('status')!r}")
        elif (r.get("acceptance") or {}).get("accepted") is False:
            acc = r["acceptance"]
            parts = [acc[k].get("why", k) for k in ("ground_state",) if k in acc and not acc[k]["accepted"]]
            if "energy" in acc and not acc["energy"]["conserved"]:
                parts.append(f"its energy drifts by {acc['energy']['relative_drift']:.2g} of what the kick gave")
            why.append(f"{name} is not accepted: " + "; ".join(parts))
    out: dict[str, Any] = {"band": [float(band[0]), float(band[1])], "tolerance": float(tol)}
    ga, gb = (a.get("acceptance") or {}).get("ground_state"), (b.get("acceptance") or {}).get("ground_state")
    if not why and ga and gb and "p" in ga and "p" in gb:
        out["ground_states"] = ground_states_agree(ga, gb)
        if not out["ground_states"]["agree"]:
            why.append(f"the two ground states differ: their outer p levels are {out['ground_states']['p_difference']:.2g} "
                       "hartree apart")
    if why:
        out.update({"compared": False, "why": "; ".join(why)})
        return out
    ka, kb = float(a["meta"]["case"]["kick"]), float(b["meta"]["case"]["kick"])
    w = np.linspace(float(band[0]), float(band[1]), int(points))
    sa = kick_cross_section(a["t"], a["dipole"], ka, w, damping=damping)
    sb = kick_cross_section(b["t"], b["dipole"], kb, w, damping=damping)
    rel = float(np.sqrt(np.mean(((sa - sb) / np.maximum(np.abs(sb), 1e-12)) ** 2)))
    out.update({"compared": True, "relative_rms": rel, "agree": bool(rel <= tol)})
    return out


def run_trecx(inp: PathLike, *, executable: Optional[PathLike] = None, timeout: Optional[float] = None) -> dict[str, Any]:
    """Run tRecX on the operator's input ``inp`` (in its directory) where it is installed, and read the newest run
    directory with :func:`~.external_outputs.read_trecx`; ``status`` "prepared" without the executable."""
    from .external_outputs import read_trecx, trecx_run_directories
    p = Path(inp)
    exe = find_executable("trecx", executable)
    if exe is None:
        return {"status": "prepared", "input": str(p)}
    proc = subprocess.run([exe, p.name], cwd=p.parent, capture_output=True, text=True, timeout=timeout)
    (p.parent / (p.stem + ".log")).write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        return {"status": "failed", "input": str(p), "returncode": proc.returncode}
    dirs = trecx_run_directories(p)
    if not dirs:
        return {"status": "failed", "input": str(p), "missing": "run directory"}
    return {"status": "ran", "input": str(p), "run": read_trecx(dirs[-1]), "directory": str(dirs[-1])}
