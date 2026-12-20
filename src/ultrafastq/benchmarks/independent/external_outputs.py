# SPDX-License-Identifier: MIT
"""Readers of the stored outputs of four independent codes, with converters to the library's conventions.

The library's model levels are compared with independent codes run on the cluster: RMT and tRecX
for the TDCIS cells tdcis-single-orbital and tdcis-xenon-giant-resonance, eTraj.jl for the momentum maps of cell coulomb-orbits-sfa-identity, and Luna.jl, the open code chosen for the
slot of a multimode propagation code, for cell uppe-envelope-limit.  Each reader returns a plain dict (atomic units unless stated; SI for
Luna.jl, as :mod:`propagation.uppe`), each converter brings the outputs to the conventions of the matching level, and
:func:`register_external_run` records a run directory as a stored reference in the format of
``benchmarks/data/external/references.json`` (SHA-256 of every file), which
:func:`~ultrafastq.benchmarks.independent_codes.verify_reference` checks.  :func:`format_checks` writes synthetic
files in every format read here, reads them back and checks the conversions against closed forms (record
``engines_adapters``).  Only what was read in a code's sources or documentation is implemented; what could not be
read raises NotImplementedError or is an explicit argument of the conversion.

**Library conventions.**  A dipole is the electron coordinate <Z> (:mod:`manybody.tdcis`, :class:`tdse3d.TDSE3D`; the
dipole moment is -<Z>), the field enters as +E(t) z.  A harmonic spectrum is |A(Omega)|^2 with the acceleration
amplitude A = dt sum_n a(t_n) w_n exp(-i Omega (t_n - t_0)), w = sin^2(pi (t - t_0)/(t_last - t_0)), over the positive
frequencies against Omega / omega_0 (:func:`numerics.spectra.spectrum_from_acceleration`); from a dipole
A = -Omega^2 d(Omega), from a velocity A = i Omega v(Omega) (the spectral route of :mod:`semiclassical.sfa`).
Photoelectron spectra are dP/dE and dP/dE dOmega with E = k^2/2, |b(k)|^2 being the momentum density
(:func:`tdse3d.tsurff.tsurff_spectrum`).  Fields of :mod:`propagation.uppe` are real (V/m) on a uniform time grid (s),
with E^(omega_m) = sum_n E(t_n) exp(+i omega_m (t_n - t_0)) (the complex conjugate of numpy's rfft), the energy
eps0 c int int E^2 dt dA and the spectral density dU/d omega (J s/rad).

**RMT** (Brown et al., Comput. Phys. Commun. 250, 107062 (2020)).  Read: the paper (arXiv:1905.06156, v2), Sec. 5:
``EField.<version>`` "the electric field strength (in a.u.) in component form (separate columns for the x, y, z
components)", ``expec_z_all.<version>`` and ``expec_v_all.<version>`` the expectation values of the dipole length and
velocity operators at every time step "in component form", ``pop_all``, ``pop_inn``, ``pop_out`` the total, inner and
outer populations; Sec. 6.1: S(omega) = omega^4 |d(omega)|^2 = omega^2 |d'(omega)|^2.  The documentation at
uk-amor.gitlab.io/RMT/rmt: ``inputs.html`` (``input.conf``: name = value, '#' comments), ``comp_output1.html`` and
``comp_output2.html`` (the files above, the ``data`` directory), ``group__io__params.html`` (``version_root``,
``dipole_output_desired``, ``dipole_velocity_output``, ``dipole_dimensions_desired``, ``timesteps_per_output``),
``group__laser__params.html`` (``intensity`` in 1e14 W/cm^2 and ``frequency`` in a.u., one value per solution,
``no_of_field_confs``; ``EField.inp`` "in the same format as the EField.XXX output files": 3N + 1 columns, time in a.u.
and then x, y, z of each solution).  The Python package of the repository, rmt_utilities (highlighted sources
``html/_modules/rmt_utilities/dataobjects.html`` and ``rmtutil.html``): ``DataFile._harvest`` (a first line whose first
token is not a number is the header; whitespace columns; headings such as ``0001_x``), ``RMTCalc`` (the files
``expec_v_all.``, ``expec_z_all.``, ``EField.`` plus the suffix ``version_root + str(int(1000 * intensity)).zfill(8)``,
the first intensity; ``input.conf`` as the namelist ``inputdata``; HHG |FFT|^2 times omega^4 (length) or omega^2
(velocity); ATAS 4 pi omega Im[d(omega)/E(omega)]/c), ``popdata`` (the binary ``popchn`` layout; text headers "Time"
and four-digit solutions).  Not read (gitlab.com refused the fetch by its robots rules): the Fortran writers.  Hence
not implemented: the sign of RMT's dipole operator (sum of electron coordinates or the dipole moment; the converters
take it as ``sign``), the assignment of the population columns to solutions without a header, the binary ``popchn``
file.

**tRecX** (Scrinzi, Comput. Phys. Commun. 270, 108146 (2022); arXiv:2101.08171, which describes no file). Read:
Chundayil, Majety and Scrinzi, Comput. Phys. Commun. 303, 109279 (2024) (arXiv:2403.11918, v2): a run with input
``SomeName.inp`` writes the run directory ``SomeName/xxxx``, xxxx the first free four-digit number from 0000, holding a
copy of the input and all outputs; inputs in a.u. except names with units such as ``I(W/cm2)`` and ``lambda(nm)``;
"OptCyc" as a time unit; tRecX ships python scripts (plot.py) for its outputs. Their copies in the AMP gateway's Django
app for tRecX (github.com/SciGaP/amp-gateway-django-app: ``amp_gateway/tools.py``, ``DataFile`` and ``RunParameters``,
which read tRecX's data files and "linp"; ``plot.py``, the ``trecx-plot`` view of ``spec_total``; ``plotTools.py``, E =
k^2/2): the grammar of the data files (the leading lines starting with '#' are the header; its last line names the axes
before ':' and the data columns after the last '='; comma or whitespace columns; blocks separated by blank lines make
two axis columns) and of ``linp`` ("echos all inputs as actually read": ``name = value [= short name]``). Not read
(gitlab.physik.uni-muenchen.de, gitlab.physik.lmu.de and gitlab.wavestoweather.de refused the fetch by their robots
rules): the writers and the repository's own scripts. Hence the columns of ``expec`` and the axis and normalisation of
``spec_total`` and ``spec_partial`` are arguments of the converters, not defaults.

**eTraj.jl** (Zhu, Ni and Wu, Comput. Phys. Commun. 311, 109549 (2025); arXiv:2411.02133). Read:
github.com/TheStarAlight/eTraj.jl (master): ``src/eTraj.jl``, ``src/TrajectorySimulation.jl`` (``output_fmt`` :jld2 or
:h5, ``output_compress``, ``output_path``; datasets ``info`` ("... generated by eTraj @ <version>"), ``params_text``
(YAML), ``params`` (JLD2 only), ``px``, ``py``, ``pz`` (3D), ``momentum_spec``, ``ion_prob``, ``ion_prob_uncollected``,
``num_effective_traj``; px = range(-p_max, p_max, length = N); the bin of an electron round(Int, (p +
p_max)/(p_max/N*2)) with bounds 1..N; CTMC adds the probability, QTMC and SCTS add sqrt(prob) exp(i phase) and store
abs2), the README and the manual pages ``manual3_sampling_traj_simu`` (2D runs in the xy plane; a count of 1 collects
every momentum on that axis) and ``manual1_lasers`` (propagation along z, x the principal axis of polarization). JLD2.jl
(``src/file_header.jl``: a 512-byte header "HDF5-based Julia Data Format, version ..." before the HDF5 superblock; ``src/dataspaces.jl``: dimensions reversed; documentation pages ``compression`` (Deflate is HDF5 filter 1) and
``hdf5compat``) and HDF5.jl (documentation: complex numbers as compound (r, i) after h5py; issue 785: dimensions
reversed). Finding: the stored axis is not the bin centre; bin i collects the momenta within half a bin of -p_max + i D,
D = 2 p_max / N, a centre up to one bin above px[i] (one bin at -p_max, none at +p_max), so that the collected range is
[-p_max + D/2, p_max + D/2); the readers use the centres.

**Luna.jl** (C. Brahms and J. C. Travers, Luna.jl, software, Zenodo 10.5281/zenodo.18326014). Read:
github.com/LupoLab/Luna.jl (master): ``src/Output.jl`` (HDF5Output: ``Eω`` ComplexF64 of size (size(Eω)..., N_z), ``z``,
groups ``stats`` (appended along the last axis), ``meta`` (``sourcecode``, ``git_commit``, ``script_code``)),
``src/Luna.jl`` (``run``: groups ``grid`` (Grid.to_dict) and ``simulation_type`` (``field``, ``transform``, ``linop``);
the saved field windowed in omega and t), ``src/Grid.jl`` (RealGrid and EnvGrid fields; t = (n - N/2) dt, length(t) = 2
(length(omega) - 1), dt = pi / max omega), ``src/Processing.jl`` (``getEt``, ``envelope``, ``getEω`` with rfftnorm,
``getIω`` in J/(rad/s)), ``src/Maths.jl`` (rfftnorm(dt) = 2 dt / sqrt(2 pi), ``hilbert``), ``src/Fields.jl`` (energy_t =
int |hilbert(E)|^2 dt; energy_omega = 2 pi / omega_max^2 int |E_omega|^2 d omega), ``src/Stats.jl`` (the statistics),
``src/LinearOps.jl`` (linop = -i (beta - beta_1 omega) - alpha/2; radial -i (sqrt(k^2 - k_r^2) - beta_1 omega)),
``src/NonlinearRHS.jl`` (the ``show`` methods: "TransRadial ... radial points: N ... aperture: R"; mode-averaged fields
over sqrt(eps0 c / 2) sqrt(A_eff) are the SI fields, so the stored field is in sqrt(W)), ``src/Interface.jl``
(``prop_capillary_args``), ``examples/low_level_interface/freespace/radial.jl`` (the radial field is stored in Hankel
space: E(r) = q \\ E_k); Hankel.jl (github.com/chrisbrahms/Hankel.jl, ``src/qdht.jl`` and ``src/utils.jl``: QDHT{0, 1}).
Not implemented: modal fields (the mode functions are not in the file), full 3D free-space fields (TransFree's
transverse transform was not read) and the real field of envelope grids (their analytic field is given); a mode-averaged
field needs its effective area, which the file does not hold.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    from ..independent_codes import ExternalReference

__all__ = ["RMT_OUTPUTS", "harmonic_amplitude",
           "read_rmt", "read_rmt_input", "read_rmt_table", "rmt_suffix", "rmt_to_library", "rmt_absorption_cross_section",
           "trecx_run_directories", "read_trecx", "read_trecx_table", "read_trecx_linp", "trecx_parameter", "trecx_grid",
           "trecx_dipole_series", "trecx_laser_field", "trecx_energy_spectrum",
           "read_etraj", "etraj_momentum_density", "etraj_energy_spectrum", "etraj_to_tsurff_map", "orbits_on_etraj_grid",
           "read_luna", "luna_radial_transform", "luna_time_field", "luna_to_uppe",
           "register_external_run", "format_checks"]

PathLike = Union[str, Path]

#: The output files of RMT read here (paper, Sec. 5; documentation, Output Files), before their suffix
RMT_OUTPUTS = ("EField", "expec_z_all", "expec_v_all", "pop_all", "pop_inn", "pop_out")
_JLD2_HEADER = b"HDF5-based Julia Data Format"
_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
_REFERENCES_SCHEMA = "ultrafastq independent-code references 1.0"


# --------------------------------------------------------------------------------------------------------- shared
def _float_token(tok: str) -> float:
    """A number as Fortran may write it: D exponents and the three-digit exponent without its letter (1.0-100)."""
    s = tok.strip().replace("D", "E").replace("d", "e")
    try:
        return float(s)
    except ValueError:
        return float(re.sub(r"(?<=[0-9.])([+-]\d{3,})$", r"E\1", s))


def _load_table(path: Path, skip: int) -> np.ndarray:
    """Whitespace columns after ``skip`` lines; numpy's parser first, the Fortran-tolerant one if it fails."""
    try:
        arr = np.loadtxt(path, skiprows=skip, ndmin=2, dtype=float)
    except ValueError:
        rows = []
        with open(path, encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i < skip or not line.strip():
                    continue
                rows.append([_float_token(x) for x in line.split()])
        if len({len(r) for r in rows}) > 1:
            raise ValueError(f"{path.name}: rows of different lengths") from None
        arr = np.array(rows, dtype=float).reshape(len(rows), -1)
    return arr


def _uniform_step(t: np.ndarray) -> float:
    """The step of a uniform grid (its span over the intervals); ValueError when the samples are not uniform."""
    if t.ndim != 1 or t.size < 3:
        raise ValueError("a series needs at least three samples")
    dt = float((t[-1] - t[0]) / (t.size - 1))
    if dt <= 0 or np.max(np.abs(np.diff(t) - dt)) > 1e-6 * dt:
        raise ValueError("the samples are not uniform in time")
    return dt


def harmonic_amplitude(t: Any, x: Any, omega0: Optional[float] = None, *, form: str = "acceleration",
                       window: str = "hann", dt: Optional[float] = None) -> dict[str, Any]:
    """The library's harmonic amplitude of a series on uniform samples ``t`` (a.u.): A = dt sum_n a_n w_n
    exp(-i Omega (t_n - t_0)) with a the acceleration, from ``x`` = a (``form="acceleration"``,
    :func:`numerics.spectra.spectrum_from_acceleration`), = the dipole (``"length"``: A = -Omega^2 d(Omega)) or = its
    derivative (``"velocity"``: A = i Omega v(Omega)); ``window`` "hann" (sin^2 over the series) or "none".  The
    step is that of the samples, which must be uniform within 1e-6 of it, or ``dt`` when the times were written with
    too few digits.  Returns the positive frequencies ``omega``, the orders ``harmonics`` = omega / omega0 (None
    without omega0), ``amplitude`` and ``spectrum`` = |amplitude|^2."""
    tt = np.asarray(t, float)
    xx = np.asarray(x, float)
    if xx.shape != tt.shape:
        raise ValueError("t and x differ in shape")
    if dt is None:
        dt = _uniform_step(tt)
    else:
        dt = float(dt)
        tt = tt[0] + dt * np.arange(tt.size)
    if window == "hann":
        w = np.sin(np.pi * (tt - tt[0]) / (tt[-1] - tt[0])) ** 2
    elif window == "none":
        w = np.ones_like(tt)
    else:
        raise ValueError("window must be 'hann' or 'none'")
    om = np.fft.rfftfreq(tt.size, d=dt) * 2 * np.pi
    X = np.fft.rfft(xx * w) * dt
    if form == "acceleration":
        amp = X
    elif form == "length":
        amp = -(om**2) * X
    elif form == "velocity":
        amp = 1j * om * X
    else:
        raise ValueError("form must be 'acceleration', 'length' or 'velocity'")
    keep = om > 0
    return {"omega": om[keep], "harmonics": None if omega0 is None else om[keep] / float(omega0), "amplitude": amp[keep],
            "spectrum": np.abs(amp[keep]) ** 2, "form": form, "window": window}


def _decode(v: Any) -> Any:
    """An HDF5 value as Python data: strings decoded, scalars as Python numbers, (r, i) compounds as complex."""
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray):
        if v.dtype.names and set(v.dtype.names) == {"r", "i"}:
            return v["r"] + 1j * v["i"]
        if v.dtype.kind in ("S", "O"):
            flat = [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else x for x in v.ravel()]
            return flat[0] if v.ndim == 0 else flat
        return v
    if isinstance(v, np.generic):
        return v.item()
    return v


def _h5_read(obj: Any) -> Any:
    try:
        return _decode(obj[()])
    except (TypeError, ValueError, OSError) as e:          # a datatype h5py cannot map
        return {"unreadable": f"{type(e).__name__}: {e}"}


# ------------------------------------------------------------------------------------------------------------ RMT
def _strip_comment(line: str) -> str:
    if line.lstrip().startswith("#"):
        return ""
    out, quote = [], None
    for ch in line:
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "!":
            break
        out.append(ch)
    return "".join(out)


def _nml_scalar(tok: str) -> Any:
    s = tok.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    low = s.lower()
    if low in (".true.", "true", ".t.", "t"):
        return True
    if low in (".false.", "false", ".f.", "f"):
        return False
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?", s):
        return float(low.replace("d", "e"))
    return s


def _nml_values(text: str) -> list[Any]:
    toks, cur, quote = [], "", None
    for ch in text:
        if quote:
            cur += ch
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
            cur += ch
        elif ch == "," or ch.isspace():
            if cur:
                toks.append(cur)
                cur = ""
        else:
            cur += ch
    if cur:
        toks.append(cur)
    out: list[Any] = []
    for tk in toks:
        m = re.fullmatch(r"(\d+)\*(.+)", tk)
        out += [_nml_scalar(m.group(2))] * int(m.group(1)) if m else [_nml_scalar(tk)]
    return out


def read_rmt_input(path: PathLike) -> dict[str, Any]:
    """RMT's ``input.conf`` (the Fortran namelist ``&InputData``; '#' and '!' comments, logicals with or without
    dots, unquoted strings, lists for one value per solution, repeat counts r*value) as ``{lower-case name: value}``,
    a list when several values are given."""
    lines = []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = re.sub(r"^\s*&\w+", " ", _strip_comment(raw))         # the group name (&InputData) or &end
        s = s.rstrip()
        if s.endswith("/") and s.count("'") % 2 == 0 and s.count('"') % 2 == 0:
            s = s[:-1]                                              # the namelist's terminator
        if s.strip():
            lines.append(s)
    body = " ".join(lines)
    keys = list(re.finditer(r"([A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?)\s*=", body))
    out: dict[str, Any] = {}
    for i, m in enumerate(keys):
        end = keys[i + 1].start() if i + 1 < len(keys) else len(body)
        vals = _nml_values(body[m.end():end])
        out[re.sub(r"\s+", "", m.group(1)).lower()] = vals[0] if len(vals) == 1 else vals
    return out


def rmt_suffix(config: Mapping[str, Any]) -> str:
    """The suffix of RMT's output files: ``version_root`` + str(int(1000 * intensity)).zfill(8), with the first
    intensity (1e14 W/cm^2; 1.0 when absent) and an empty root when absent (rmt_utilities' ``RMTCalc._getSuffix``)."""
    inten = config.get("intensity", 1.0)
    if isinstance(inten, (list, tuple)):
        inten = inten[0]
    return str(config.get("version_root", "")) + str(int(1000 * float(inten))).zfill(8)


def read_rmt_table(path: PathLike) -> dict[str, Any]:
    """One of RMT's text outputs: an optional header (the first line, when its first token is not a number, as
    rmt_utilities decides), whitespace columns, the first column time (a.u.).  Returns ``t``, ``data`` (the other
    columns), ``header`` (its tokens or None) and ``names`` (the headings of ``data`` or None)."""
    p = Path(path)
    with open(p, encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    header = None
    toks = first.split()
    if toks:
        try:
            _float_token(toks[0])
        except ValueError:
            header = toks
    arr = _load_table(p, 1 if header else 0)
    if arr.shape[1] < 2:
        raise ValueError(f"{p.name}: a time column and at least one data column are needed")
    names = header[1:] if header is not None and len(header) == arr.shape[1] else None
    return {"file": p.name, "header": header, "names": names, "t": arr[:, 0].copy(), "data": arr[:, 1:].copy()}


def _rmt_series(path: Path) -> dict[str, Any]:
    """EField or expec file: per solution and component when the headings are <solution>_<x|y|z> or, without a
    header, when the columns are x, y, z for each solution in turn (the documented layout); raw columns otherwise."""
    tab = read_rmt_table(path)
    data, names = tab["data"], tab["names"]
    out: dict[str, Any] = {"file": tab["file"], "t": tab["t"], "header": tab["header"], "solutions": {}, "columns": {},
                           "layout": "unassigned"}
    parsed = [re.fullmatch(r"(\d+)_([xyzXYZ])", n) for n in names] if names is not None else []
    matches = [m for m in parsed if m is not None]
    if names is not None and len(matches) == len(names):
        for j, m in enumerate(matches):
            out["solutions"].setdefault(int(m.group(1)), {})[m.group(2).lower()] = data[:, j]
        out["layout"] = "headings"
    elif tab["header"] is None and data.shape[1] % 3 == 0:
        for j in range(data.shape[1]):
            out["solutions"].setdefault(j // 3 + 1, {})["xyz"[j % 3]] = data[:, j]
        out["layout"] = "x, y, z per solution"
    else:
        out["columns"] = {(names[j] if names is not None else str(j + 1)): data[:, j] for j in range(data.shape[1])}
    return out


def _rmt_populations(path: Path) -> dict[str, Any]:
    """A population file: columns per solution when the headings are solution numbers, raw columns otherwise (the
    layout without a header was not read)."""
    tab = read_rmt_table(path)
    data, names = tab["data"], tab["names"]
    out: dict[str, Any] = {"file": tab["file"], "t": tab["t"], "header": tab["header"], "solutions": {}, "columns": {}}
    if names is not None and all(re.fullmatch(r"\d+", n) for n in names):
        out["solutions"] = {int(n): data[:, j] for j, n in enumerate(names)}
    else:
        out["columns"] = {(names[j] if names is not None else str(j + 1)): data[:, j] for j in range(data.shape[1])}
    return out


def read_rmt(directory: PathLike, *, suffix: Optional[str] = None) -> dict[str, Any]:
    """The text outputs of an RMT run directory: ``config`` (``input.conf`` when present), ``field`` (EField),
    ``length`` (expec_z_all), ``velocity`` (expec_v_all), each with ``t`` (a.u.) and ``solutions`` {solution: {x, y,
    z}}, ``populations`` (pop_all, pop_inn, pop_out) and ``data_populations`` (the text files ``data/p*`` of the ground
    state and the channels, by file name; the binary ``popchn`` file, whose time axis was not read, is listed in
    ``binary_data`` only: rmt_utilities' data_recon turns it into the text files).  The files are
    ``<name>.<suffix>``, the suffix from ``input.conf`` (:func:`rmt_suffix`) or given; without either, the one file of
    each name (``EField.inp``, the input field, excluded)."""
    d = Path(directory)
    conf = d / "input.conf"
    config = read_rmt_input(conf) if conf.is_file() else None
    if suffix is None and config is not None:
        cand = rmt_suffix(config)
        if any((d / f"{s}.{cand}").is_file() for s in RMT_OUTPUTS):
            suffix = cand
    files: dict[str, Path] = {}
    for stem in RMT_OUTPUTS:
        if suffix is not None:
            if (d / f"{stem}.{suffix}").is_file():
                files[stem] = d / f"{stem}.{suffix}"
            continue
        cands = sorted(p for p in d.glob(f"{stem}.*") if p.is_file() and p.name != "EField.inp")
        if len(cands) > 1:
            raise ValueError(f"{len(cands)} files {stem}.* in the run directory; give the suffix")
        if cands:
            files[stem] = cands[0]
    if not files:
        raise FileNotFoundError(f"no RMT output ({', '.join(RMT_OUTPUTS)}) in {d}")
    out: dict[str, Any] = {"code": "rmt", "directory": str(d), "suffix": suffix, "config": config,
                           "files": {k: v.name for k, v in files.items()}, "field": None, "length": None, "velocity": None,
                           "populations": {}, "data_populations": {}, "binary_data": [], "unread": {}}
    for key, stem in (("field", "EField"), ("length", "expec_z_all"), ("velocity", "expec_v_all")):
        if stem in files:
            out[key] = _rmt_series(files[stem])
    for stem in ("pop_all", "pop_inn", "pop_out"):
        if stem in files:
            out["populations"][stem] = _rmt_populations(files[stem])
    for p in sorted((d / "data").glob("p*")) if (d / "data").is_dir() else []:
        if not p.is_file():
            continue
        if p.name.startswith("popchn"):
            out["binary_data"].append(p.name)
            continue
        try:
            out["data_populations"][p.name] = _rmt_populations(p)
        except (ValueError, UnicodeDecodeError) as e:
            out["unread"][f"data/{p.name}"] = str(e)
    return out


def _rmt_component(series: Optional[Mapping[str, Any]], solution: int, component: str, what: str) -> np.ndarray:
    if series is None:
        raise KeyError(f"the run has no {what} file")
    try:
        return np.asarray(series["solutions"][int(solution)][component], float)
    except KeyError:
        raise KeyError(f"{what}: no column for solution {solution}, component {component} (layout {series['layout']})") from None


def _check_sign(sign: int) -> int:
    if sign not in (1, -1):
        raise ValueError("sign must be +1 (the code's dipole is the electron coordinate <Z>) or -1 (it is the dipole "
                         "moment -<Z>); the sources read do not state it")
    return int(sign)


def rmt_to_library(run: Mapping[str, Any], *, sign: int, solution: int = 1, component: str = "z",
                   omega0: Optional[float] = None, window: str = "hann", dt: Optional[float] = None) -> dict[str, Any]:
    """An RMT run (:func:`read_rmt`) in the conventions of the TDCIS and 3D TDSE levels: ``t`` and ``dipole`` (<Z>,
    a.u.; ``sign`` * RMT's length-form expectation value, since the sources read do not state the sign of RMT's
    dipole operator), ``dipole_velocity``, ``field`` (on ``t_field``), the populations of the solution where their
    columns are labelled, and the harmonic amplitudes of both forms (:func:`harmonic_amplitude`, with ``dt`` when
    given; omega0 from ``input.conf``'s frequency when not given)."""
    s = _check_sign(sign)
    if omega0 is None and run.get("config") and "frequency" in run["config"]:
        f = run["config"]["frequency"]
        f = f[min(int(solution), len(f)) - 1] if isinstance(f, list) else f
        omega0 = float(f) if isinstance(f, (int, float)) and float(f) > 0 else None   # 0: a field from EField.inp
    out: dict[str, Any] = {"code": "rmt", "solution": int(solution), "component": component, "sign": s,
                           "omega0": omega0, "populations": {}}
    if run.get("length") is not None:
        out["t"] = np.asarray(run["length"]["t"], float)
        out["dipole"] = s * _rmt_component(run["length"], solution, component, "expec_z_all")
        sp = harmonic_amplitude(out["t"], out["dipole"], omega0, form="length", window=window, dt=dt)
        out.update(omega=sp["omega"], harmonics=sp["harmonics"], amplitude_length=sp["amplitude"], spectrum_length=sp["spectrum"])
    if run.get("velocity") is not None:
        out["t_velocity"] = np.asarray(run["velocity"]["t"], float)
        out["dipole_velocity"] = s * _rmt_component(run["velocity"], solution, component, "expec_v_all")
        sv = harmonic_amplitude(out["t_velocity"], out["dipole_velocity"], omega0, form="velocity", window=window, dt=dt)
        out.update(omega_velocity=sv["omega"], amplitude_velocity=sv["amplitude"], spectrum_velocity=sv["spectrum"])
    if run.get("field") is not None:
        out["t_field"] = np.asarray(run["field"]["t"], float)
        out["field"] = _rmt_component(run["field"], solution, component, "EField")
    for stem, pop in run.get("populations", {}).items():
        if int(solution) in pop["solutions"]:
            out["populations"][stem] = (np.asarray(pop["t"], float), np.asarray(pop["solutions"][int(solution)], float))
    return out


def rmt_absorption_cross_section(run: Mapping[str, Any], omegas: Any, *, sign: int, solution: int = 1,
                                 component: str = "z", damping: float = 0.0) -> dict[str, Any]:
    """The absorption cross-section of a weak-pulse RMT run by the library's formula
    sigma = -4 pi alpha omega Im[<Z>(omega)/E(omega)] (:func:`manybody.tdcis.absorption_cross_section`) on the
    length-form dipole times ``sign`` and the field of the same solution, which RMT writes at every output step with
    the dipole (``dipole_output_desired``).  With sign = +1 it equals rmt_utilities' ATAS, 4 pi omega
    Im[d(omega)/E(omega)]/c with numpy's exp(-i omega t) transforms (the ratio of the exp(+i omega t) transforms is its
    complex conjugate), up to the end weights of the quadrature.

    RMT (commit b8090be, ``io_files.f90``) writes the field at the middle of the time step, t + delta_t/2, and the
    dipole at t (the TDCIS, UPPE and orbit runs, 2026-10-18): a field whose samples are the dipole's shifted by one
    constant offset of at most one output interval is transformed on its own samples. Samples that are not such a shift
    raise ValueError."""
    from ...manybody.tdcis import absorption_cross_section
    s = _check_sign(sign)
    t = np.asarray(run["length"]["t"], float)
    tf = np.asarray(run["field"]["t"], float)
    d = _rmt_component(run["length"], solution, component, "expec_z_all")
    E = _rmt_component(run["field"], solution, component, "EField")
    scale = 1e-9 * max(1.0, float(np.max(np.abs(t))))
    if tf.shape == t.shape and np.max(np.abs(tf - t)) <= scale:
        out = absorption_cross_section(t, s * d, E, omegas, damping=damping)
        out["field_time_offset"] = 0.0
        return out
    if tf.shape != t.shape or t.size < 2:
        raise ValueError("the dipole and the field are not on the same time samples, nor one shifted by a constant offset")
    shift = tf - t
    step = float(np.min(np.diff(t)))
    off = float(np.median(shift))
    if np.max(np.abs(shift - off)) > scale or not 0.0 < abs(off) <= step * (1 + 1e-9):
        raise ValueError("the dipole and the field are not on the same time samples, nor one shifted by a constant offset "
                         f"of at most one output interval (offsets {float(np.min(shift)):.3g} to {float(np.max(shift)):.3g}, "
                         f"interval {step:.3g})")
    out = absorption_cross_section(t, s * d, E, omegas, damping=damping, t_field=tf)
    out["field_time_offset"] = off
    return out


# ---------------------------------------------------------------------------------------------------------- tRecX
def trecx_run_directories(path: PathLike) -> list[Path]:
    """The run directories of a tRecX input ``SomeName.inp`` (or of ``SomeName``): ``SomeName/xxxx``, xxxx four
    digits, in order."""
    p = Path(path)
    base = p.with_suffix("") if p.suffix == ".inp" else p
    if not base.is_dir():
        return []
    return sorted(q for q in base.iterdir() if q.is_dir() and re.fullmatch(r"\d{4}", q.name))


def _trecx_split(line: str, sep: Optional[str]) -> list[str]:
    return line.strip().split() if sep is None else line.strip().split(sep)


def read_trecx_table(path: PathLike) -> dict[str, Any]:
    """A tRecX data file by the grammar of tRecX's plotting tools (``DataFile``): the leading '#' lines are the
    header; its last line gives the axis names (before the first ':', split at commas) and the column names (after the
    last '=', split at blanks; then the names cover the data columns only, else every column); when the names do not
    match the columns they are the column numbers; the separator is ',' when the first data line holds one; blocks
    separated by blank lines make the first two columns axes.  Returns ``header``, ``axis_names``, ``axis_columns``,
    ``names`` ({column: name}), ``data`` (rows, columns), ``columns`` ({name: data column}), ``multi`` and ``blocks``."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    head: list[str] = []
    i = 0
    while i < len(lines) and lines[i][:1] == "#":
        head.append(lines[i])
        i += 1
    body = lines[i:]
    if not body or not body[0].strip():
        raise ValueError(f"{p.name}: no data line after the header")
    sep = "," if "," in body[0] else None
    multi = any(not a.strip() and b.strip() for a, b in zip(body, body[1:]))
    ax_cols = [0, 1] if multi else [0]
    nfields = len(_trecx_split(body[0], sep))
    col_names: list[Any] = head[-1][1:].split("=")[-1].split() if head else []
    axis_names = [a.strip() for a in head[-1][1:].split(":")[0].split(",")] if head else ["x", "y", "z"]
    n_ax_named = len(ax_cols) if head and "=" in head[-1] else 0
    if len(col_names) + n_ax_named != nfields:
        col_names = list(range(nfields))
    for j, n in enumerate(col_names):
        s = str(n).strip()
        if s.find("(") == 0:
            s = s[1:]
        if s.rfind(")") == len(s) - 1:
            s = s[:-1]
        col_names[j] = s
    rows, blocks, cur = [], [], []
    for line in body:
        if line.strip():
            vals = [float(x) for x in _trecx_split(line, sep)]
            if len(vals) != nfields:
                raise ValueError(f"{p.name}: a row of {len(vals)} fields, the first has {nfields}")
            rows.append(vals)
            cur.append(vals)
        elif cur:
            blocks.append(np.array(cur))
            cur = []
    if cur:
        blocks.append(np.array(cur))
    data = np.array(rows, dtype=float)
    names = {c: col_names[c - n_ax_named] for c in range(len(ax_cols), nfields)}
    return {"file": p.name, "header": head, "axis_names": axis_names, "axis_columns": ax_cols, "names": names,
            "data": data, "columns": {str(v): data[:, c] for c, v in names.items()}, "multi": multi,
            "blocks": blocks, "separator": sep}


def trecx_grid(table: Mapping[str, Any], column: Union[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A two-axis (blank-line separated) table as a grid: (first axis, second axis, values[first, second])."""
    if not table["multi"]:
        raise ValueError("the table has one axis")
    c = _trecx_column(table, column)
    blocks = table["blocks"]
    x = np.array([b[0, 0] for b in blocks])
    y = blocks[0][:, 1]
    if any(b.shape[0] != y.size or np.any(b[:, 1] != y) or np.any(b[:, 0] != b[0, 0]) for b in blocks):
        raise ValueError("the blocks do not form a regular grid")
    return x, y.copy(), np.array([b[:, c] for b in blocks])


def _trecx_column(table: Mapping[str, Any], column: Union[str, int]) -> int:
    if isinstance(column, int):
        return int(column)
    for c, n in table["names"].items():
        if str(n) == column:
            return int(c)
    if column in table["axis_names"]:
        return int(table["axis_columns"][table["axis_names"].index(column)])
    raise KeyError(f"no column {column!r} (axes {table['axis_names']}, columns {list(table['names'].values())})")


def read_trecx_linp(path: PathLike) -> list[dict[str, Any]]:
    """tRecX's ``linp`` (or ``linp-extract``), which "echos all inputs as actually read": per line ``name`` (the text
    before the first '='), ``value`` (the second field) and ``short`` (the third, or None), as tRecX's
    ``RunParameters`` splits it."""
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        f = line.split("=")
        out.append({"name": f[0].strip(), "value": f[1].strip() if len(f) > 1 else "",
                    "short": f[2].strip() if len(f) > 2 else None, "line": line})
    return out


def trecx_parameter(linp: Sequence[Mapping[str, Any]], name: str) -> list[str]:
    """Every value of the lines of ``linp`` that contain ``name`` (``RunParameters.allItems``)."""
    return [e["value"] for e in linp if name in e["line"]]


def read_trecx(run_dir: PathLike, *, input_copy: Optional[str] = None) -> dict[str, Any]:
    """A tRecX run directory (``SomeName/xxxx``): every file whose first line starts with '#' read as a table
    (:func:`read_trecx_table`; ``tables`` by file name, failures in ``unparsed``), ``linp`` (``linp-extract`` first, as
    tRecX's tools), and the copy of the input as text when its file name is given (not read in tRecX's sources)."""
    d = Path(run_dir)
    files = sorted(p for p in d.iterdir() if p.is_file())
    out: dict[str, Any] = {"code": "trecx", "directory": str(d), "run": d.name, "files": [p.name for p in files],
                           "tables": {}, "unparsed": {}, "linp": None, "input_copy": None}
    for p in files:
        with open(p, "rb") as fh:
            first = fh.read(1)
        if first == b"#":
            try:
                out["tables"][p.name] = read_trecx_table(p)
            except (ValueError, UnicodeDecodeError) as e:
                out["unparsed"][p.name] = str(e)
    for name in ("linp-extract", "linp"):
        if (d / name).is_file():
            out["linp"] = read_trecx_linp(d / name)
            break
    if input_copy is not None:
        out["input_copy"] = (d / input_copy).read_text(encoding="utf-8", errors="replace")
    return out


def trecx_dipole_series(table: Mapping[str, Any], *, time: Union[str, int], dipole: Union[str, int], sign: int,
                        time_unit: str = "au", omega0: Optional[float] = None, window: str = "hann") -> dict[str, Any]:
    """A dipole column of a tRecX table in the library's conventions: ``t`` (a.u.; ``time_unit`` "au" or "OptCyc",
    optical cycles of omega0), ``dipole`` = ``sign`` * the column (<Z>), and its harmonic amplitude (length form,
    :func:`harmonic_amplitude`).  The columns are named by the caller: the layout of tRecX's ``expec`` was not read."""
    s = _check_sign(sign)
    t = np.asarray(table["data"][:, _trecx_column(table, time)], float)
    if time_unit == "OptCyc":
        if omega0 is None:
            raise ValueError("optical cycles need omega0")
        t = t * (2 * np.pi / float(omega0))
    elif time_unit != "au":
        raise ValueError("time_unit must be 'au' or 'OptCyc'")
    d = s * np.asarray(table["data"][:, _trecx_column(table, dipole)], float)
    sp = harmonic_amplitude(t, d, omega0, form="length", window=window)
    return {"code": "trecx", "t": t, "dipole": d, "sign": s, "omega": sp["omega"], "harmonics": sp["harmonics"],
            "amplitude": sp["amplitude"], "spectrum": sp["spectrum"]}


def trecx_laser_field(source: Union[PathLike, Mapping[str, Any]], *, component: int = 0) -> dict[str, Any]:
    """tRecX's laser file (``Laser`` in a run directory, or its table from :func:`read_trecx_table`) in the library's
    conventions: ``t`` (a.u.), the vector potential ``A`` (``Apot[component]``) and the field ``E`` = -dA/dt.

    The file's last header line names its comma-separated columns (``time, |A|, dThetaA/dt, dThetaF/dt`` and, per
    direction 0, 1, 2 = z, x, y, ``Apot[c], Field[c], Int(Field[c]), Int(dField[c]/dt)``). tRecX's ``Field[c]`` column
    is +dA/dt, the opposite sign of the library's E = -dA/dt, and the field is written to ``Laser``, not to ``expec``
    (the operator's pulse check of the independent-code runs: the library's haCC pulse expressed in tRecX's input agrees
    with ``Apot[0]`` to 3.8e-7, and a comparison of ``Field[0]`` with the library's E gives 2.0). ``dA_dt_check``: the
    largest difference of ``Field[c]`` from the centred difference of ``A``, over the largest field (the file's own
    consistency, limited by the difference's step error)."""
    if not 0 <= int(component) <= 2:
        raise ValueError("component must be 0, 1 or 2 (z, x, y)")
    table = source if isinstance(source, Mapping) else read_trecx_table(source)
    data = np.asarray(table["data"], float)
    names = [x.strip() for x in table["header"][-1].lstrip("#").split(",")] if table.get("header") else []
    if len(names) != data.shape[1] or names[0] != "time" or f"Field[{component}]" not in names:
        raise ValueError(f"{table.get('file', 'the table')}: not a tRecX laser file (header {names[:6]}...)")
    t = data[:, 0]
    A = data[:, names.index(f"Apot[{component}]")]
    F = data[:, names.index(f"Field[{component}]")]
    scale = max(float(np.max(np.abs(F))), 1e-300)
    check = float(np.max(np.abs(np.gradient(A, t) - F)) / scale) if t.size > 2 else float("nan")
    return {"code": "trecx", "file": table.get("file"), "component": int(component), "t": t, "A": A, "E": -F,
            "field_column": F, "dA_dt_check": check,
            "convention": "E = -Field[c]: tRecX writes +dA/dt; the library's field is E = -dA/dt"}


def trecx_energy_spectrum(table: Mapping[str, Any], *, value: Union[str, int], axis: Union[str, int] = 0,
                          axis_kind: str, density: str) -> dict[str, Any]:
    """An angle-integrated photoelectron spectrum of a tRecX table as dP/dE against E (a.u.), the convention of
    :func:`tdse3d.tsurff.tsurff_spectrum`.  The axis (``axis_kind`` "energy" or "momentum", E = k^2/2) and the
    normalisation of the column (``density`` "dP/dE", "dP/dk" or "dP/(k^2dk)", the angle-integrated momentum density)
    are stated by the caller: tRecX's spectrum files were not read."""
    x = np.asarray(table["data"][:, _trecx_column(table, axis)], float)
    v = np.asarray(table["data"][:, _trecx_column(table, value)], float)
    if axis_kind == "energy":
        E = x
        k = np.sqrt(2 * np.maximum(E, 0.0))
    elif axis_kind == "momentum":
        k = x
        E = 0.5 * k**2
    else:
        raise ValueError("axis_kind must be 'energy' or 'momentum'")
    if density == "dP/dE":
        dPdE = v
    elif density == "dP/dk":
        with np.errstate(divide="ignore", invalid="ignore"):
            dPdE = np.where(k > 0, v / np.where(k > 0, k, 1.0), np.nan)
    elif density == "dP/(k^2dk)":
        dPdE = k * v
    else:
        raise ValueError("density must be 'dP/dE', 'dP/dk' or 'dP/(k^2dk)'")
    return {"energies": E, "k": k, "dPdE": dPdE}


# --------------------------------------------------------------------------------------------------------- eTraj
def _require_h5py() -> Any:
    try:
        import h5py
    except ImportError as e:                                                  # pragma: no cover - the io extra
        raise ImportError("reading eTraj.jl and Luna.jl outputs needs h5py (the io extra)") from e
    return h5py


def _hdf5_flavour(path: Path) -> str:
    with open(path, "rb") as fh:
        head = fh.read(len(_JLD2_HEADER))
    if head.startswith(_JLD2_HEADER):
        return "jld2"
    if head.startswith(_HDF5_SIGNATURE):
        return "hdf5"
    raise ValueError(f"{path.name} is neither a JLD2 nor an HDF5 file")


def read_etraj(path: PathLike) -> dict[str, Any]:
    """The output of eTraj.jl's ``perform_traj_simulation`` (JLD2 or HDF5): ``axes`` (``px``, ``py``, and ``pz`` for
    3D runs; a.u.), ``momentum_spec`` indexed [ix, iy(, iz)] as in Julia (the file stores the dimensions reversed),
    ``ion_prob``, ``ion_prob_uncollected``, ``num_effective_traj``, ``info`` with ``version``, ``params_text`` (YAML)
    and ``params`` (parsed from it when PyYAML is installed; the JLD2 dataset ``params``, a Julia dictionary, is not
    decoded)."""
    h5py = _require_h5py()
    p = Path(path)
    flavour = _hdf5_flavour(p)
    with h5py.File(p, "r") as f:
        keys = sorted(f.keys())
        missing = {"px", "py", "momentum_spec"} - set(keys)
        if missing:
            raise ValueError(f"{p.name} lacks {sorted(missing)}: not an eTraj.jl output")
        dim = 3 if "pz" in f else 2
        axes = {n: np.asarray(f[n][()], float).ravel() for n in ("px", "py", "pz")[:dim]}
        spec = np.asarray(f["momentum_spec"][()], float)
        scal = {k: _h5_read(f[k]) if k in f else None for k in ("info", "params_text", "ion_prob", "ion_prob_uncollected",
                                                                "num_effective_traj")}
    expect = tuple(a.size for a in axes.values())
    if spec.shape != expect[::-1]:
        raise ValueError(f"momentum_spec has shape {spec.shape}; the axes give {expect} (stored reversed: {expect[::-1]})")
    spec = spec.transpose(tuple(range(spec.ndim))[::-1]).copy()
    info = scal["info"] if isinstance(scal["info"], str) else None
    m = re.search(r"eTraj @ (\S+)", info or "")
    params = None
    if isinstance(scal["params_text"], str):
        try:
            import yaml
            params = yaml.safe_load(scal["params_text"])
        except Exception:  # noqa: BLE001 - PyYAML missing or text it cannot parse: the text is kept
            params = None
    return {"code": "etraj", "format": flavour, "file": p.name, "keys": keys, "dimension": dim, "axes": axes,
            "momentum_spec": spec, "info": info, "version": m.group(1) if m else None, "params_text": scal["params_text"],
            "params": params, "ion_prob": scal["ion_prob"], "ion_prob_uncollected": scal["ion_prob_uncollected"],
            "num_effective_traj": scal["num_effective_traj"]}


def _etraj_bins(axis: np.ndarray) -> tuple[np.ndarray, Optional[float]]:
    """Centres and width of eTraj.jl's bins on one axis: bin i (1-based) collects round((p + p_max)/D) = i,
    D = 2 p_max / N, so its centre is -p_max + i D; a single bin collects every momentum (width None)."""
    n = axis.size
    if n == 1:
        return np.array([0.0]), None
    pmax = 0.5 * float(axis[-1] - axis[0])
    width = 2 * pmax / n
    return -pmax + width * np.arange(1, n + 1), width


def etraj_momentum_density(run: Mapping[str, Any]) -> dict[str, Any]:
    """eTraj.jl's per-bin probabilities as a density over the resolved axes (a.u.): ``centres`` and ``widths`` per
    axis (the bins, not the stored axes), ``density`` = momentum_spec / bin volume, ``probability`` (the sum),
    ``axis_offset`` (the largest distance of a centre from the stored axis, per axis)."""
    centres, widths, offsets = {}, {}, {}
    vol = 1.0
    for name, ax in run["axes"].items():
        c, w = _etraj_bins(np.asarray(ax, float))
        centres[name], widths[name] = c, w
        if w is not None:
            vol *= w
            offsets[name] = float(np.max(np.abs(c - ax)))
    spec = np.asarray(run["momentum_spec"], float)
    return {"centres": centres, "widths": widths, "resolved": [n for n, w in widths.items() if w is not None],
            "bin_volume": vol, "density": spec / vol, "probability": float(spec.sum()), "axis_offset": offsets}


def _etraj_mesh(run: Mapping[str, Any]) -> list[np.ndarray]:
    dens = etraj_momentum_density(run)
    if len(dens["resolved"]) != len(run["axes"]):
        raise ValueError("an axis collects every momentum (a count of 1): the energy is not defined per bin")
    return np.meshgrid(*[dens["centres"][n] for n in run["axes"]], indexing="ij")


def etraj_energy_spectrum(run: Mapping[str, Any], edges: Any) -> dict[str, Any]:
    """dP/dE of an eTraj.jl map: each bin's probability at the energy of its centre, |p|^2 / 2 (the plane's momenta
    for 2D runs), histogrammed on ``edges`` (a.u.); ``collected`` inside the edges, ``outside`` the rest."""
    mesh = _etraj_mesh(run)
    E = 0.5 * sum(m**2 for m in mesh)
    spec = np.asarray(run["momentum_spec"], float)
    e = np.asarray(edges, float)
    h, _ = np.histogram(E.ravel(), bins=e, weights=spec.ravel())
    return {"energies": 0.5 * (e[1:] + e[:-1]), "edges": e, "dPdE": h / np.diff(e), "collected": float(h.sum()),
            "outside": float(spec.sum() - h.sum())}


def etraj_to_tsurff_map(run: Mapping[str, Any], energy_edges: Any, cos_edges: Any, *, field_axis: str = "x") -> dict[str, Any]:
    """A 3D eTraj.jl map as tSURFF's dP/dE dOmega (azimuthally averaged) on cells of E (a.u.) and cos(theta), theta
    measured from ``field_axis`` (eTraj's principal axis of polarization is x): each bin's probability goes to the cell
    of its centre and is divided by dE 2 pi d(cos theta); ``dPdE`` sums over the angles, as tSURFF's."""
    if run["dimension"] != 3:
        raise ValueError("a 2D run (motion in the xy plane) has no 3D momentum density")
    names = list(run["axes"])
    if field_axis not in ("x", "y", "z"):
        raise ValueError("field_axis must be 'x', 'y' or 'z'")
    mesh = _etraj_mesh(run)
    p = np.sqrt(sum(m**2 for m in mesh))
    pa = mesh[names.index("p" + field_axis)]
    cos = np.where(p > 0, pa / np.where(p > 0, p, 1.0), 1.0)
    E = 0.5 * p**2
    spec = np.asarray(run["momentum_spec"], float)
    ee, cc = np.asarray(energy_edges, float), np.asarray(cos_edges, float)
    P, _, _ = np.histogram2d(E.ravel(), cos.ravel(), bins=[ee, cc], weights=spec.ravel())
    dE, dc = np.diff(ee), np.diff(cc)
    return {"energies": 0.5 * (ee[1:] + ee[:-1]), "k": np.sqrt(ee[1:] + ee[:-1]), "cos_theta": 0.5 * (cc[1:] + cc[:-1]),
            "dPdE_dOmega": P / (dE[:, None] * 2 * np.pi * dc[None, :]), "dPdE": P.sum(axis=1) / dE,
            "yield": float(P.sum()), "field_axis": field_axis}


# ---------------------------------------------------------------------------------------------------------- Luna
def _complex(x: Any) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype.names and set(a.dtype.names) == {"r", "i"}:
        return np.asarray(a["r"] + 1j * a["i"], complex)
    return np.asarray(a, complex)


def read_luna(path: PathLike, *, z_indices: Optional[Sequence[int]] = None) -> dict[str, Any]:
    """An HDF5 output of Luna.jl (HDF5Output): ``Ew`` (the dataset "Eω", indexed [z, ..., omega]: Julia's
    (omega, ..., z) reversed; optionally only ``z_indices``), ``z`` (m), ``grid`` (t in s, omega in rad/s, ...),
    ``simulation_type`` (``field``: field-resolved or envelope; ``transform``; ``linop``), ``transform_kind`` and, for
    TransRadial, ``radial`` {N, R} from the transform's description, ``stats`` (per step), ``meta`` (``git_commit``,
    ``script_code`` and the SHA-256 of ``sourcecode``), ``args`` (``prop_capillary_args``), and ``complete`` (the saved
    z increase; an interrupted run leaves zeros)."""
    h5py = _require_h5py()
    p = Path(path)
    with h5py.File(p, "r") as f:
        if "Eω" not in f or "z" not in f:
            raise ValueError(f"{p.name} lacks the datasets Eω and z: not a Luna.jl output")
        z_all = np.asarray(f["z"][()], float)
        idx = None if z_indices is None else sorted({int(i) for i in z_indices})
        Ew = _complex(f["Eω"][()] if idx is None else f["Eω"][idx])
        grid = {k: _h5_read(v) for k, v in f["grid"].items()} if "grid" in f else {}
        simtype = {k: _h5_read(v) for k, v in f["simulation_type"].items()} if "simulation_type" in f else {}
        stats = {k: _h5_read(v) for k, v in f["stats"].items()} if "stats" in f else {}
        meta: dict[str, Any] = {}
        if "meta" in f:
            for k, v in f["meta"].items():
                if k == "sourcecode":
                    raw = v[()]
                    meta["sourcecode_sha256"] = hashlib.sha256(raw if isinstance(raw, bytes) else str(_decode(raw)).encode()).hexdigest()
                elif isinstance(v, h5py.Dataset):
                    meta[k] = _h5_read(v)
        args = {k: _h5_read(v) for k, v in f["prop_capillary_args"].items()} if "prop_capillary_args" in f else {}
        extra = {k: _h5_read(f[k]) for k in ("polarisation",) if k in f}
        has_modes = "modes" in f
    if Ew.shape[0] != (z_all.size if idx is None else len(idx)):
        raise ValueError(f"Eω has {Ew.shape[0]} positions, z has {z_all.size}")
    n_saved = z_all.size
    for k in range(1, z_all.size):
        if not z_all[k] > z_all[k - 1]:
            n_saved = k
            break
    transform = str(simtype.get("transform", ""))
    kind = transform.split()[0] if transform.split() else ""
    radial = None
    if kind == "TransRadial":
        mN = re.search(r"radial points:\s*(\d+)", transform)
        mR = re.search(r"aperture:\s*([0-9.eE+-]+)", transform)
        if mN and mR:
            radial = {"N": int(mN.group(1)), "R": float(mR.group(1))}
    for k in ("t", "ω"):
        if k in grid and not isinstance(grid[k], dict):
            grid[k] = np.asarray(grid[k], float)
    if "t" in grid and "ω" in grid and simtype.get("field") == "field-resolved" and grid["t"].size != 2 * (grid["ω"].size - 1):
        raise ValueError("the grid's t and ω do not form a real FFT pair (length(t) = 2 (length(ω) - 1))")
    if "ω" in grid and Ew.shape[-1] != grid["ω"].size:
        raise ValueError(f"Eω has {Ew.shape[-1]} frequencies, the grid {grid['ω'].size}")
    return {"code": "luna", "file": p.name, "Ew": Ew, "z": z_all if idx is None else z_all[idx], "z_indices": idx,
            "grid": grid, "simulation_type": simtype, "field": simtype.get("field"), "transform": transform,
            "transform_kind": kind, "radial": radial, "stats": stats, "meta": meta, "args": args, "modes": has_modes,
            "complete": n_saved == z_all.size, "n_saved": n_saved, **extra}


def luna_radial_transform(R: float, N: int) -> dict[str, Any]:
    """Hankel.jl's QDHT{0, 1}(R, N), the transform of Luna.jl's radial runs: r = j_m R / S, k = j_m / R (j_m the zeros
    of J0, S = j_(N+1)), forward E_k = (R/K) T E(r) (int E(r) J0(k r) r dr), inverse E(r) = T E_k / (R/K), on-axis
    E(0) = sum_j scaleK_j E_k,j, with T_mj = 2 J0(j_m j_j / S) / (S J1(j_j)^2), scaleR = 2/(K^2 J1^2),
    scaleK = 2/(R^2 J1^2) (int f r dr = sum scaleR f)."""
    from scipy.special import j0, j1, jn_zeros
    roots = jn_zeros(0, int(N) + 1)
    S, a = float(roots[-1]), roots[:-1]
    K = S / float(R)
    j1sq = j1(a) ** 2
    T = 2.0 / S * j0(np.outer(a, a) / S) / j1sq[None, :]
    rk = float(R) / K
    return {"r": a * float(R) / S, "k": a * K / S, "R": float(R), "K": K, "forward": T * rk, "inverse": T / rk,
            "onaxis": 2.0 / (float(R) ** 2 * j1sq), "scaleR": 2.0 / (K**2 * j1sq), "scaleK": 2.0 / (float(R) ** 2 * j1sq)}


def _luna_space(run: Mapping[str, Any], R: Optional[float], N: Optional[int]) -> tuple[np.ndarray, Optional[dict[str, Any]]]:
    """The stored field in real space: as stored for TransModeAvg, through the inverse QDHT for TransRadial."""
    kind = run["transform_kind"]
    Ew = np.asarray(run["Ew"])
    if kind == "TransModeAvg":
        return Ew, None
    if kind == "TransRadial":
        rad = run["radial"] or {}
        RR = float(R if R is not None else rad.get("R", np.nan))
        NN = int(N if N is not None else rad.get("N", 0))
        if not (np.isfinite(RR) and NN == Ew.shape[1]):
            raise ValueError("the radial transform needs R and N (from the transform's description or given)")
        q = luna_radial_transform(RR, NN)
        return np.einsum("mj,zjw->zmw", q["inverse"], Ew), q
    raise NotImplementedError(f"{kind or 'this transform'}: the transverse reconstruction is implemented for "
                              "TransModeAvg and TransRadial only (TransModal needs Luna's mode functions, which the file "
                              "does not hold; TransFree's transverse transform was not read)")


def _luna_hilbert(x: np.ndarray) -> np.ndarray:
    """Luna's Maths.hilbert along the last axis: positive FFT bins doubled, DC kept, the rest (Nyquist included)
    zeroed (the e^{+i omega t} analytic signal)."""
    X = np.fft.fft(x, axis=-1)
    n1 = x.shape[-1] // 2
    X[..., 1:n1] *= 2
    X[..., n1:] = 0
    return np.fft.ifft(X, axis=-1)


def luna_time_field(run: Mapping[str, Any], *, R: Optional[float] = None, N: Optional[int] = None) -> dict[str, Any]:
    """The field of a Luna.jl output in time, in Luna's units: field-resolved grids give the real field
    E(t) = irfft(E_omega) on the grid's t (centred on zero), envelope grids the analytic field
    ifft(E_omega) exp(i omega0 t) (Processing.envelope); radial runs first through the inverse QDHT (``r``)."""
    Ew, q = _luna_space(run, R, N)
    t = np.asarray(run["grid"]["t"], float)
    out: dict[str, Any] = {"t": t, "z": np.asarray(run["z"], float), "r": None if q is None else q["r"]}
    if run["field"] == "field-resolved":
        out["E"] = np.fft.irfft(Ew, n=t.size, axis=-1)
    elif run["field"] == "envelope":
        out["analytic"] = np.fft.ifft(Ew, axis=-1) * np.exp(1j * float(run["grid"]["ω0"]) * t)
    else:
        raise ValueError(f"unknown field kind {run['field']!r}")
    return out


def luna_to_uppe(run: Mapping[str, Any], *, aeff: Optional[float] = None, R: Optional[float] = None,
                 N: Optional[int] = None) -> dict[str, Any]:
    """A field-resolved Luna.jl output in the conventions of :mod:`propagation.uppe` (SI): ``t`` (s), ``z`` (m),
    ``omega`` (rad/s), the real field ``E`` (V/m), ``Ehat`` = conj(E_omega) (exp(+i omega t), unnormalised sums),
    ``axis_amplitude`` = dt Ehat on the axis (V s/m), ``on_axis_intensity`` (W/m^2) with ``peak_intensity``,
    ``energy`` = eps0 c int int E^2 dt dA (J) and ``spectrum`` dU/d omega (J s/rad; the paraxial vacuum flux for
    radial runs, the mode's for mode-averaged ones).  Mode-averaged fields are in sqrt(W) (|analytic E|^2 is the
    power): E_SI = E sqrt(2 / (eps0 c aeff)) with the effective area ``aeff`` (m^2, not in the file); without it the
    power-based quantities only.  Radial runs are transformed back with Hankel.jl's QDHT (R and N from the file)."""
    from ...propagation.driver_rzt import EPS0, C
    from ...propagation.uppe import analytic_signal
    if run["field"] != "field-resolved":
        raise NotImplementedError("envelope grids: the real field needs the carrier resampled; use luna_time_field's "
                                  "analytic field")
    Ew_r, q = _luna_space(run, R, N)
    t = np.asarray(run["grid"]["t"], float)
    om = np.asarray(run["grid"]["ω"], float)
    nt = t.size
    dt = float(t[1] - t[0])
    dw = float(om[1] - om[0])
    out: dict[str, Any] = {"t": t, "z": np.asarray(run["z"], float), "omega": om, "transform_kind": run["transform_kind"],
                           "aeff": aeff}
    E = np.fft.irfft(Ew_r, n=nt, axis=-1)
    if q is None:                                                  # mode-averaged: sqrt(W)
        Ea = _luna_hilbert(E)
        power = np.abs(Ea) ** 2
        out.update(power=power, peak_power=power.max(axis=-1), energy=2.0 * dt * np.sum(E**2, axis=-1),
                   spectrum=(2.0 * dt**2 / np.pi) * np.abs(Ew_r) ** 2)
        if aeff is not None:
            s = math.sqrt(2.0 / (EPS0 * C * float(aeff)))
            out.update(E=E * s, Ehat=np.conj(Ew_r) * s, axis_amplitude=dt * np.conj(Ew_r) * s,
                       on_axis_intensity=power / float(aeff), peak_intensity=power.max(axis=-1) / float(aeff))
        return out
    Eax_w = np.einsum("j,zjw->zw", q["onaxis"], np.asarray(run["Ew"]))
    Eax = np.fft.irfft(Eax_w, n=nt, axis=-1)
    Iax = 0.5 * EPS0 * C * np.abs(analytic_signal(Eax)) ** 2
    fluence = EPS0 * C * dt * np.sum(E**2, axis=-1)                 # (z, r)
    area = 2 * np.pi * q["scaleR"]
    out.update(r=q["r"], E=E, E_axis=Eax, Ehat=np.conj(Ew_r), Ehat_axis=np.conj(Eax_w), axis_amplitude=dt * np.conj(Eax_w),
               on_axis_intensity=Iax, peak_intensity=Iax.max(axis=-1), fluence=fluence, energy=fluence @ area,
               spectrum=EPS0 * C * 2.0 * dt / (nt * dw) * np.einsum("m,zmw->zw", area, np.abs(Ew_r) ** 2))
    return out


# --------------------------------------------------------------------------------------------------- registration
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _located(path: Path) -> dict[str, str]:
    """The entry of a file as references.json records it: its path relative to the package (location "package") or
    to the checkout (location "repository"), where verify_reference resolves it."""
    from .. import independent_codes as ic
    p = path.resolve()
    for loc, root in (("package", Path(ic._PACKAGE).resolve()), ("repository", Path(ic._REPO).resolve())):
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        if loc == "repository" and not (Path(ic._REPO) / "docs").is_dir():
            continue
        return {"path": rel.as_posix(), "location": loc, "sha256": _sha256(p)}
    raise ValueError(f"{path} lies neither in the package nor in the checkout, where verify_reference can find it")


def register_external_run(code: str, directory: PathLike, *, observables: Sequence[str], input_deck: Mapping[str, Any],
                          command: str, out: Optional[PathLike] = None, ref_id: Optional[str] = None,
                          version: Optional[str] = None, provenance: str = "", inputs: Sequence[PathLike] = (),
                          replace: bool = False) -> ExternalReference:
    """Record the run directory of an independent code as a stored reference: an entry of the format of
    ``benchmarks/data/external/references.json`` (id, code, version, input deck, command, the SHA-256 of every file
    under ``directory`` and of the ``inputs`` (programs, drivers), observables, provenance), appended to ``out``
    (default: the package's references.json; created when absent; an entry of the same id is replaced only with
    ``replace``).  The files must lie in the package or the checkout; ``version`` defaults to the code's entry of
    CODES (pass the run's: eTraj.jl writes it in ``info``, Luna.jl its ``git_commit`` in ``meta``).  Returns the
    :class:`~ultrafastq.benchmarks.independent_codes.ExternalReference`, verified by ``verify_reference``."""
    from .. import independent_codes as ic
    if code not in ic.CODES:
        raise KeyError(f"unknown code {code!r} (benchmarks.independent_codes.CODES: {sorted(ic.CODES)})")
    d = Path(directory)
    if not d.is_dir():
        raise NotADirectoryError(str(d))
    if not observables or not all(isinstance(o, str) and o for o in observables):
        raise ValueError("observables: a non-empty list of descriptions")
    if not isinstance(input_deck, Mapping):
        raise TypeError("input_deck: a mapping (the parameters of the run)")
    files = sorted((p for p in d.rglob("*") if p.is_file() and not p.is_symlink()), key=lambda p: p.relative_to(d).as_posix())
    if not files:
        raise ValueError(f"{d} holds no file")
    entry = {"id": ref_id or f"{code}_{d.name}", "code": code, "version": ic.CODES[code].version if version is None else version,
             "input_deck": json.loads(json.dumps(dict(input_deck))), "command": str(command),
             "outputs": [_located(p) for p in files], "observables": [str(o) for o in observables],
             "provenance": str(provenance), "inputs": [_located(Path(p)) for p in inputs]}
    target = Path(out) if out is not None else ic.DATA / "references.json"
    if target.resolve().is_relative_to(d.resolve()):
        raise ValueError("the references file must lie outside the run directory it hashes")
    data: dict[str, Any] = json.loads(target.read_text(encoding="utf-8")) if target.exists() else \
        {"schema": _REFERENCES_SCHEMA, "note": "Stored outputs of external programs (benchmarks.independent_codes).", "references": []}
    if data.get("schema") != _REFERENCES_SCHEMA:
        raise ValueError(f"{target} is not a references file ({_REFERENCES_SCHEMA})")
    same = [i for i, r in enumerate(data["references"]) if r["id"] == entry["id"]]
    if same and not replace:
        raise ValueError(f"a reference {entry['id']!r} exists in {target.name}; pass replace=True")
    if same:
        data["references"][same[0]] = entry
    else:
        data["references"].append(entry)
    target.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    ref = ic.ExternalReference(entry["id"], entry["code"], entry["version"], entry["input_deck"], entry["command"],
                               tuple(entry["outputs"]), tuple(entry["observables"]), entry["provenance"], tuple(entry["inputs"]))
    v = ic.verify_reference(ref)
    if not v["ok"]:
        raise RuntimeError(f"the registered reference does not verify: {v}")
    return ref


# ------------------------------------------------------------------------------------------ the format self-checks
def _fmt(x: float) -> str:
    return f"{x: .16E}"


def _write_columns(path: Path, header: Optional[str], cols: Sequence[np.ndarray], fortran: Optional[int] = None) -> None:
    """Whitespace columns with 17 significant digits; column ``fortran`` in Fortran's form without the exponent
    letter when the exponent has three digits (1.0000000000000000-105)."""
    lines = [header] if header else []
    for row in np.column_stack(cols):
        toks = [_fmt(float(x)) for x in row]
        if fortran is not None:
            toks[fortran] = re.sub(r"E([+-]\d{3})$", r"\1", toks[fortran])
        lines.append(" ".join(toks))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _hann_dft_closed_form(coef: complex, omega: float, t0: float, dt: float, n: int, m: np.ndarray) -> np.ndarray:
    """sum_{k<n} Re[coef exp(i omega (t0 + k dt))] sin^2(pi k/(n-1)) exp(-2 pi i m k/n) in closed form: three
    geometric sums sum_k exp(i g k) = sin(n g/2)/sin(g/2) exp(i (n - 1) g/2) per exponential, with g = 2 pi (f - m)/n
    + j 2 pi/(n - 1) (f = omega dt n / 2 pi, the frequency in bins, j = 0, +-1 from the window) and n g reduced to
    2 pi (f - round f) + j 2 pi/(n - 1), so that g stays accurate where the sum is resonant."""
    total = np.zeros(m.shape, complex)
    for s, c in ((1, coef), (-1, np.conj(coef))):
        f = s * omega * dt * n / (2 * np.pi)
        acc = np.zeros(m.shape, complex)
        for j, wgt in ((0, 0.5), (1, -0.25), (-1, -0.25)):
            x = (f - m) / n + j / (n - 1)                       # turns per sample, reduced without losing small values
            g = 2 * np.pi * (x - np.round(x))
            gn = math.remainder(2 * np.pi * (f - round(f)) + j * 2 * np.pi / (n - 1), 2 * np.pi)
            sg = np.sin(0.5 * g)
            G = np.where(np.abs(sg) > 0, np.sin(0.5 * gn) / np.where(np.abs(sg) > 0, sg, 1.0) * np.exp(0.5j * (gn - g)), n)
            acc += wgt * G
        total += 0.5 * c * np.exp(1j * s * omega * t0) * acc
    return total


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))


def _amplitude_deviation(spec: Mapping[str, Any], form: str, t: np.ndarray, closed: np.ndarray) -> float:
    """The largest deviation of a harmonic amplitude, divided by its factor (-Omega^2 dt or i Omega dt), from the
    closed-form windowed sum, over the largest sum: the scale at which an exact transform deviates by round-off (the
    factor itself would amplify the round-off of the high frequencies)."""
    dt = float((t[-1] - t[0]) / (t.size - 1))
    om = np.asarray(spec["omega"], float)
    fac = -(om**2) * dt if form == "length" else 1j * om * dt
    return _rel(np.asarray(spec["amplitude"]) / fac, closed)


def _check_rmt(d: Path) -> dict[str, Any]:
    """Two solutions of a synthetic RMT run: EField without a header (the documented 3N + 1 columns), expec_z_all and
    expec_v_all with headings, one column in Fortran's three-digit-exponent form, pop_all with solution headings."""
    d.mkdir(parents=True)
    n, dt, w0 = 4001, 0.05, 0.057
    t = dt * np.arange(n)
    env = np.sin(np.pi * t / t[-1]) ** 2
    terms = {1: [(0.8 * np.exp(0.3j), 1.0 * w0), (0.05 * np.exp(-1.1j), 3.0 * w0), (0.004 * np.exp(2.0j), 5.0 * w0)],
             2: [(1.3 * np.exp(-0.7j), 1.0 * w0), (0.11 * np.exp(0.4j), 3.0 * w0), (0.02 * np.exp(1.5j), 7.0 * w0)]}
    cols: dict[str, list[np.ndarray]] = {"field": [], "length": [], "velocity": []}
    expect: dict[tuple[str, int, str], np.ndarray] = {}
    for sol, tr in terms.items():
        E = 0.05 * sol * env * np.cos(w0 * t)
        dz = sum(np.real(c * np.exp(1j * w * t)) for c, w in tr)
        vz = sum(np.real(1j * w * c * np.exp(1j * w * t)) for c, w in tr)
        dx = 1.2345e-105 * np.cos(w0 * t)                                     # Fortran's 1.2345000000000000-105
        for key, comps in (("field", (0 * t, 0 * t, E)), ("length", (dx, 0 * t, dz)), ("velocity", (0 * t, 0 * t, vz))):
            for c, arr in zip("xyz", comps):
                cols[key].append(arr)
                expect[(key, sol, c)] = arr
    heads = " ".join(f"{s:04d}_{c}" for s in terms for c in "xyz")
    (d / "input.conf").write_text("&InputData\n # synthetic run of format_checks\n version_root = 'synth_'\n"
                                  " intensity = 1.0, 2.0   ! two solutions\n frequency = 0.057d0, 0.057d0\n"
                                  " no_of_field_confs = 2\n dipole_output_desired = .true.\n dipole_velocity_output = true\n"
                                  " delta_t = 0.05\n/\n", encoding="utf-8")
    suf = "synth_00001000"
    _write_columns(d / f"EField.{suf}", None, [t] + cols["field"])
    _write_columns(d / f"expec_z_all.{suf}", "Time " + heads, [t] + cols["length"], fortran=1)
    _write_columns(d / f"expec_v_all.{suf}", "Time " + heads, [t] + cols["velocity"])
    pops = {1: 1 - 0.01 * env, 2: 1 - 0.04 * env}
    _write_columns(d / f"pop_all.{suf}", "Time 0001 0002", [t, pops[1], pops[2]])
    run = read_rmt(d)
    worst = 0.0
    for (key, sol, c), arr in expect.items():
        worst = max(worst, float(np.max(np.abs(run[key]["solutions"][sol][c] - arr))))
    for key in ("field", "length", "velocity"):
        worst = max(worst, float(np.max(np.abs(run[key]["t"] - t))))
    worst = max(worst, max(float(np.max(np.abs(run["populations"]["pop_all"]["solutions"][s] - pops[s]))) for s in pops))
    layout_ok = (run["suffix"] == suf and run["field"]["layout"] == "x, y, z per solution"
                 and run["length"]["layout"] == "headings" and run["config"]["intensity"] == [1.0, 2.0]
                 and run["config"]["dipole_velocity_output"] is True and run["config"]["frequency"] == [0.057, 0.057])
    dev_l = dev_v = 0.0
    for sol, tr in terms.items():
        lib = rmt_to_library(run, sign=1, solution=sol)
        m = np.rint(lib["omega"] * n * dt / (2 * np.pi)).astype(int)
        cf_l = sum(_hann_dft_closed_form(c, w, 0.0, dt, n, m) for c, w in tr)
        cf_v = sum(_hann_dft_closed_form(1j * w * c, w, 0.0, dt, n, m) for c, w in tr)
        dev_l = max(dev_l, _amplitude_deviation({"omega": lib["omega"], "amplitude": lib["amplitude_length"]}, "length",
                                                lib["t"], cf_l))
        dev_v = max(dev_v, _amplitude_deviation({"omega": lib["omega_velocity"], "amplitude": lib["amplitude_velocity"]},
                                                "velocity", lib["t_velocity"], cf_v))
    return {"round_trip": worst, "layout_ok": bool(layout_ok), "spectrum_length": dev_l, "spectrum_velocity": dev_v,
            "points": n, "solutions": len(terms), "files": len(list(d.iterdir()))}


def _check_trecx(d: Path) -> dict[str, Any]:
    """A synthetic tRecX run directory SomeName/0000: an expectation-value table (time in optical cycles), a
    momentum spectrum, a two-axis spectrum in blank-line separated blocks and linp, by the grammar of tRecX's tools."""
    run = d / "synthetic" / "0000"
    run.mkdir(parents=True)
    w0, n = 0.057, 3001
    tc = np.arange(n) * (8.0 / (n - 1))                                       # 8 optical cycles
    t = tc * 2 * np.pi / w0
    terms = [(0.6 * np.exp(0.2j), w0), (0.03 * np.exp(-0.9j), 3 * w0), (0.002 * np.exp(1.7j), 9 * w0)]
    dz = sum(np.real(c * np.exp(1j * w * t)) for c, w in terms)
    h0 = -0.5 + 0.01 * np.sin(np.pi * tc / 8.0) ** 2
    _write_columns(run / "expec", "# synthetic expectation values\n# Time(OptCyc): expectation values = (<Z>) <H0>",
                   [tc, dz, h0])
    k = np.linspace(0.0, 2.5, 251)
    dPdk = 1e-3 * np.exp(-((k - 1.2) / 0.2) ** 2)
    _write_columns(run / "spec_total", "# kRn: synthetic spectrum = specRn", [k, dPdk])
    kx, ky = np.linspace(-1.0, 1.0, 21), np.linspace(-1.0, 1.0, 17)
    Z = np.exp(-np.add.outer(kx**2, ky**2))
    lines = ["# kX, kY: synthetic two-axis spectrum = sigma"]
    for i, a in enumerate(kx):
        lines += [f"{_fmt(a)}, {_fmt(b)}, {_fmt(Z[i, j])}" for j, b in enumerate(ky)] + [""]
    (run / "spec_partial").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run / "linp").write_text("Laser: lambda(nm) = 800 = lam\nLaser: I(W/cm2) = 1e14\nTimePropagation: end = 8 OptCyc\n",
                              encoding="utf-8")
    (run / "inpc").write_text("Laser: lambda(nm), I(W/cm2)\n 800, 1e14\n", encoding="utf-8")
    dirs = trecx_run_directories(d / "synthetic.inp")
    r = read_trecx(dirs[0], input_copy="inpc")
    ex, sp, s2 = r["tables"]["expec"], r["tables"]["spec_total"], r["tables"]["spec_partial"]
    gx, gy, gz = trecx_grid(s2, "sigma")
    worst = max(float(np.max(np.abs(ex["data"] - np.column_stack([tc, dz, h0])))),
                float(np.max(np.abs(sp["data"] - np.column_stack([k, dPdk])))),
                float(np.max(np.abs(gx - kx))), float(np.max(np.abs(gy - ky))), float(np.max(np.abs(gz - Z))))
    grammar_ok = (ex["axis_names"] == ["Time(OptCyc)"] and list(ex["names"].values()) == ["<Z>", "<H0>"]
                  and s2["multi"] and s2["separator"] == "," and len(s2["blocks"]) == kx.size
                  and trecx_parameter(r["linp"], "lambda(nm)") == ["800"] and r["linp"][0]["short"] == "lam"
                  and [p.name for p in dirs] == ["0000"] and r["input_copy"].startswith("Laser:"))
    ser = trecx_dipole_series(ex, time=0, dipole="<Z>", sign=1, time_unit="OptCyc", omega0=w0)
    dtt = float(t[-1] / (n - 1))
    m = np.rint(ser["omega"] * n * dtt / (2 * np.pi)).astype(int)
    cf = sum(_hann_dft_closed_form(c, w, 0.0, dtt, n, m) for c, w in terms)
    es = trecx_energy_spectrum(sp, value="specRn", axis_kind="momentum", density="dP/dk")
    sel = k > 0
    dev_e = _rel(es["dPdE"][sel], dPdk[sel] / k[sel])
    return {"round_trip": worst, "grammar_ok": bool(grammar_ok), "dipole_spectrum": _amplitude_deviation(ser, "length", ser["t"], cf),
            "energy_spectrum": dev_e, "points": n, "files": len(list(run.iterdir()))}


def _etraj_bin(p: np.ndarray, pmax: float, n: int) -> np.ndarray:
    """eTraj.jl's bin index (1-based): round(Int, (p + p_max)/(p_max/N*2)), ties to even as Julia's round."""
    return np.rint((p + pmax) / (pmax / n * 2)).astype(int)


def orbits_on_etraj_grid(ens: Mapping[str, Any], p_max: float, n: int, *, dimension: int = 3, mode: str = "incoherent",
                         t_final: Optional[float] = None, rng: Optional[np.random.Generator] = None) -> dict[str, Any]:
    """A planar ensemble of ``strong_field.orbits.scts_ensemble`` binned as eTraj.jl bins its trajectories, as a run in
    :func:`read_etraj`'s layout, so that eTraj.jl's own maps and the library's go through the same reductions
    (:func:`etraj_to_tsurff_map`, :func:`etraj_momentum_density`).

    eTraj.jl's x is the polarization axis (the library's z).  ``dimension=3``: every planar orbit at a uniform random
    azimuth about it (``rng``), on an n x n x n grid of +-``p_max``; ``dimension=2``: the orbit plane (eTraj.jl's xy)
    with the measure of one transverse dimension (the ring factor pi |v_perp| of the planar ensemble removed).
    ``mode="incoherent"`` sums the classical weights (CTMC); ``"coherent"`` the SCTS amplitudes with eTraj.jl's phase
    convention (the library's phase minus E t_F, ``t_final`` = eTraj.jl's final time on the library's clock) and
    stores |sum|^2, as eTraj.jl does; ``sums`` keeps the complex bin sums, which ensembles of several chunks add (each
    chunk's sums carry its own 1/n through the ensemble's measure, so the chunks' sums weighted by their sizes add)."""
    if mode not in ("incoherent", "coherent"):
        raise ValueError("mode must be 'incoherent' or 'coherent'")
    if dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    if not ens.get("planar", True):
        raise ValueError("a planar ensemble (linear polarization) is needed")
    keep = np.asarray(ens["good"], bool) & np.all(np.isfinite(np.asarray(ens["p"], float)), axis=1)
    p = np.asarray(ens["p"], float)[keep]                          # (p_x, p_z): transverse, parallel
    if mode == "incoherent":
        w = np.asarray(ens["weight"], float)[keep].astype(complex)
    else:
        if t_final is None:
            raise ValueError("the coherent mode needs t_final (eTraj.jl's final time on the library's clock)")
        E = 0.5 * np.sum(p**2, axis=1)
        w = np.asarray(ens["a_scts"], complex)[keep] * np.exp(-1j * E * float(t_final))
    if dimension == 3:
        rng = np.random.default_rng(0) if rng is None else rng
        phi = rng.uniform(0.0, 2.0 * np.pi, p.shape[0])
        pe = np.stack([p[:, 1], p[:, 0] * np.cos(phi), p[:, 0] * np.sin(phi)], axis=1)
    else:
        w = w / (np.pi * np.abs(np.asarray(ens["v0"], float)[keep, 0]))
        pe = np.stack([p[:, 1], p[:, 0]], axis=1)
    idx = [_etraj_bin(pe[:, k], float(p_max), int(n)) for k in range(dimension)]
    ok = np.all([(i >= 1) & (i <= n) for i in idx], axis=0)
    flat = np.zeros(int(ok.sum()), int)
    for i in idx:
        flat = flat * int(n) + (i[ok] - 1)
    size = int(n) ** dimension
    S = np.bincount(flat, weights=np.real(w[ok]), minlength=size) + 1j * np.bincount(flat, weights=np.imag(w[ok]), minlength=size)
    spec = np.real(S) if mode == "incoherent" else np.abs(S) ** 2
    axis = np.linspace(-float(p_max), float(p_max), int(n))
    names = ("px", "py", "pz")[:dimension]
    return {"code": "ultrafastq", "dimension": dimension, "axes": {k: axis for k in names},
            "momentum_spec": spec.reshape((int(n),) * dimension), "sums": S.reshape((int(n),) * dimension), "mode": mode,
            "orbits_binned": int(ok.sum()), "orbits_outside": int(keep.sum() - ok.sum())}


def _write_etraj(path: Path, flavour: str, axes: Sequence[np.ndarray], spec: np.ndarray, params: str, extra: dict[str, Any]) -> None:
    """An eTraj.jl output as HDF5.jl or JLD2 writes it: the arrays with their dimensions reversed, the JLD2 header
    before the superblock at byte 512."""
    h5py = _require_h5py()
    kw = {"userblock_size": 512} if flavour == "jld2" else {}
    with h5py.File(path, "w", **kw) as f:
        f["info"] = "Trajectory simulation output generated by eTraj @ 1.0.0-synthetic"
        f["params_text"] = params
        for name, ax in zip(("px", "py", "pz"), axes):
            f[name] = ax
        f.create_dataset("momentum_spec", data=spec.transpose(tuple(range(spec.ndim))[::-1]), compression="gzip",
                         shuffle=True)
        for k, v in extra.items():
            f[k] = v
    if flavour == "jld2":
        head = b"HDF5-based Julia Data Format, version 0.2.0\x00 (Julia 1.10.4 64-bit LE)\x00"
        with open(path, "r+b") as fh:
            fh.write(head + b"\x00" * (512 - len(head)))


def _check_etraj(d: Path) -> dict[str, Any]:
    """A 2D CTMC map (HDF5) and a 3D QTMC map (JLD2) binned by eTraj.jl's rule from seeded electrons; the reader's
    bin centres, densities, energy spectrum and angular map against the electrons."""
    d.mkdir(parents=True)
    rng = np.random.default_rng(20261013)
    out: dict[str, Any] = {"round_trip": 0.0, "probability": 0.0, "bin_rule": 0.0}
    # 2D, CTMC: probabilities add
    pmax2, n2 = (1.5, 1.2), (60, 48)
    p2 = rng.normal(0.0, 0.45, size=(20000, 2))
    w2 = rng.uniform(0.0, 1e-6, size=20000)
    i2 = [_etraj_bin(p2[:, a], pmax2[a], n2[a]) for a in range(2)]
    ok2 = (i2[0] >= 1) & (i2[0] <= n2[0]) & (i2[1] >= 1) & (i2[1] <= n2[1])
    spec2 = np.zeros(n2)
    np.add.at(spec2, (i2[0][ok2] - 1, i2[1][ok2] - 1), w2[ok2])
    ax2 = [np.linspace(-pmax2[a], pmax2[a], n2[a]) for a in range(2)]
    params2 = "dimension: 2\nfinal_p_max: [1.5, 1.2]\nfinal_p_num: [60, 48]\ntraj_phase_method: CTMC\n"
    _write_etraj(d / "ctmc.h5", "hdf5", ax2, spec2, params2,
                 {"ion_prob": float(w2.sum()), "ion_prob_uncollected": float(w2[~ok2].sum()), "num_effective_traj": 20000})
    r2 = read_etraj(d / "ctmc.h5")
    out["round_trip"] = max(float(np.max(np.abs(r2["momentum_spec"] - spec2))),
                            max(float(np.max(np.abs(r2["axes"][k] - a))) for k, a in zip(("px", "py"), ax2)))
    den2 = etraj_momentum_density(r2)
    out["probability"] = abs(float(np.sum(den2["density"]) * den2["bin_volume"]) / float(spec2.sum()) - 1.0)
    for a, name in enumerate(("px", "py")):
        c = den2["centres"][name][i2[a][ok2] - 1]
        out["bin_rule"] = max(out["bin_rule"], float(np.max(np.abs(p2[ok2, a] - c)) / (0.5 * den2["widths"][name])))
    out["axis_offset_bins"] = max(den2["axis_offset"][k] / den2["widths"][k] for k in ("px", "py"))
    es = etraj_energy_spectrum(r2, np.linspace(0.0, 3.0, 61))
    out["probability"] = max(out["probability"], abs((es["collected"] + es["outside"]) / float(spec2.sum()) - 1.0))
    # 3D, QTMC: amplitudes add, abs2 stored
    pmax3, n3 = (1.2, 1.0, 1.0), (24, 20, 20)
    p3 = rng.normal(0.0, 0.35, size=(8000, 3))
    w3 = rng.uniform(0.0, 1e-6, size=8000)
    ph3 = rng.uniform(0.0, 2 * np.pi, size=8000)
    i3 = [_etraj_bin(p3[:, a], pmax3[a], n3[a]) for a in range(3)]
    ok3 = np.all([(i3[a] >= 1) & (i3[a] <= n3[a]) for a in range(3)], axis=0)
    amp3 = np.zeros(n3, complex)
    np.add.at(amp3, tuple(i3[a][ok3] - 1 for a in range(3)), np.sqrt(w3[ok3]) * np.exp(1j * ph3[ok3]))
    spec3 = np.abs(amp3) ** 2
    ax3 = [np.linspace(-pmax3[a], pmax3[a], n3[a]) for a in range(3)]
    _write_etraj(d / "qtmc.jld2", "jld2", ax3, spec3, "dimension: 3\ntraj_phase_method: QTMC\n",
                 {"ion_prob": float(w3.sum()), "ion_prob_uncollected": float(w3[~ok3].sum()), "num_effective_traj": 8000})
    r3 = read_etraj(d / "qtmc.jld2")
    out["round_trip"] = max(out["round_trip"], float(np.max(np.abs(r3["momentum_spec"] - spec3))))
    out["formats_ok"] = bool(r2["format"] == "hdf5" and r3["format"] == "jld2" and r3["dimension"] == 3
                             and r2["version"] == "1.0.0-synthetic" and r2["num_effective_traj"] == 20000
                             and (r2["params"] is None or r2["params"].get("final_p_num") == [60, 48]))
    mp = etraj_to_tsurff_map(r3, np.linspace(0.0, 2.0, 41), np.linspace(-1.0, 1.0, 21))
    inside = float(np.sum(spec3[0.5 * sum(m**2 for m in _etraj_mesh(r3)) < 2.0]))
    out["probability"] = max(out["probability"], abs(mp["yield"] / inside - 1.0),
                             abs(float(np.sum(mp["dPdE_dOmega"] * np.diff(np.linspace(0.0, 2.0, 41))[:, None]
                                             * 2 * np.pi * 0.1)) / inside - 1.0))
    out["files"] = len(list(d.iterdir()))
    return out


def _write_luna(path: Path, Ew: np.ndarray, z: np.ndarray, t: np.ndarray, om: np.ndarray, transform: str,
                stats: dict[str, np.ndarray]) -> None:
    """A Luna.jl HDF5Output as HDF5.jl writes it: Eω (compound (r, i)) with the dimensions reversed, z, grid,
    simulation_type, stats, meta."""
    h5py = _require_h5py()
    with h5py.File(path, "w") as f:
        f.create_dataset("Eω", data=Ew)
        f["z"] = z
        g = f.create_group("grid")
        g["zmax"] = float(z[-1])
        g["referenceλ"] = 800e-9
        for k, v in (("t", t), ("to", t), ("ω", om), ("ωo", om)):
            g[k] = v
        g["sidx"] = (om > 0.25 * om[-1] / 4) & (om < om[-1])
        for k, n in (("ωwin", om.size), ("twin", t.size), ("towin", t.size)):
            g[k] = np.ones(n)
        s = f.create_group("simulation_type")
        s["field"] = "field-resolved"
        s["transform"] = transform
        s["linop"] = "constant"
        st = f.create_group("stats")
        for k, v in stats.items():
            st[k] = v
        m = f.create_group("meta")
        m["git_commit"] = "synthetic (format_checks)"
        m["sourcecode"] = "not Luna's source: a synthetic file"


def _check_luna(d: Path) -> dict[str, Any]:
    """A mode-averaged run of a Gaussian pulse under group-velocity dispersion only (Luna's linear operator
    -i (beta - beta_1 omega)) against the closed-form chirped pulse, and a radial run of a Gaussian beam stored in
    Hankel space against its profile."""
    from ...propagation.driver_rzt import EPS0, C
    d.mkdir(parents=True)
    nt = 2048
    wmax = 8e15
    dt = np.pi / wmax
    t = (np.arange(nt) - nt / 2) * dt
    om = np.arange(nt // 2 + 1) * (2 * np.pi / (nt * dt))
    w0 = 2 * np.pi * C / 800e-9
    T0, beta2 = 5e-15, 2e-26                                  # s, s^2/m (20 fs^2/mm)
    LD = T0**2 / beta2
    z = LD * np.arange(5.0)
    phi0 = 3.0                                                # beta_0 - beta_1 omega_0 (1/m), a constant phase rate

    def pulse(zz: float) -> np.ndarray:
        q = T0**2 + 1j * beta2 * zz
        return np.real(T0 / np.sqrt(q) * np.exp(-(t**2) / (2 * q)) * np.exp(-1j * phi0 * zz) * np.exp(1j * w0 * t))
    E0 = pulse(0.0)
    scale = math.sqrt(1e-6 / (dt * np.sum(np.abs(_luna_hilbert(E0)) ** 2)))   # 1 uJ by Luna's energy_t
    lin = -1j * (phi0 + 0.5 * beta2 * (om - w0) ** 2)            # beta - beta_1 omega
    Ew = np.array([np.fft.rfft(scale * E0) * np.exp(lin * zz) for zz in z])
    energy = np.array([2.0 * dt * np.sum(np.fft.irfft(e, n=nt) ** 2) for e in Ew])
    _write_luna(d / "modeavg.h5", Ew, z, t, om, "TransModeAvg\n  RealGrid\n  samples: 2048\n  responses: none",
                {"z": z, "dz": np.full(z.size, LD), "energy": energy})
    run = read_luna(d / "modeavg.h5")
    rt = max(float(np.max(np.abs(run["Ew"] - Ew))), float(np.max(np.abs(run["z"] - z))),
             float(np.max(np.abs(run["grid"]["t"] - t))))
    tf = luna_time_field(run)
    gvd = max(_rel(tf["E"][i], scale * pulse(zz)) for i, zz in enumerate(z))
    aeff = 1e-8
    lib = luna_to_uppe(run, aeff=aeff)
    band = np.abs(lib["Ehat"][0]) > 1e-3 * np.max(np.abs(lib["Ehat"][0]))
    lib_prop = max(_rel(lib["Ehat"][i][band] * np.exp(lin[band] * zz), lib["Ehat"][0][band]) for i, zz in enumerate(z))
    e_si = EPS0 * C * dt * np.sum(lib["E"] ** 2, axis=-1) * aeff
    energy_dev = max(_rel(lib["energy"], 1e-6 * np.ones(z.size)), _rel(e_si, lib["energy"]),
                     _rel(np.sum(lib["spectrum"], axis=-1) * (om[1] - om[0]), lib["energy"]), _rel(lib["energy"], run["stats"]["energy"]))
    # radial: a Gaussian beam with a Gaussian pulse, stored as int E(r) J0(k r) r dr
    R, nr, wb = 4e-3, 64, 5e-4
    q = luna_radial_transform(R, nr)
    tpulse = np.real(np.exp(-(t**2) / (2 * (10e-15) ** 2)) * np.exp(1j * w0 * t)) * 1e9
    Ek = (0.5 * wb**2 * np.exp(-((q["k"] * wb) ** 2) / 4))[:, None] * np.fft.rfft(tpulse)[None, :]
    trans = f"TransRadial\n  RealGrid\n  samples: {nt}\n  radial points: {nr}\n  aperture: {R}\n  responses: none"
    _write_luna(d / "radial.h5", Ek[None], np.array([0.0]), t, om, trans, {"z": np.array([0.0])})
    rr = read_luna(d / "radial.h5")
    lr = luna_to_uppe(rr)
    prof = np.exp(-(q["r"] ** 2) / wb**2)
    radial = max(_rel(lr["E"][0], prof[:, None] * tpulse[None, :]), _rel(lr["E_axis"][0], tpulse))
    U = EPS0 * C * dt * np.sum(tpulse**2) * np.pi * wb**2 / 2
    return {"round_trip": rt, "gvd": gvd, "library_propagation": lib_prop, "energy": energy_dev, "radial": radial,
            "radial_energy": abs(float(lr["energy"][0]) / U - 1.0), "dispersion_lengths": float(z[-1] / LD),
            "radial_ok": bool(rr["radial"] == {"N": nr, "R": R} and rr["transform_kind"] == "TransRadial"),
            "files": len(list(d.iterdir()))}


def _check_registration(root: Path, dirs: Mapping[str, Path]) -> dict[str, Any]:
    """Register the synthetic run directories in a temporary checkout, verify them, change one byte."""
    from .. import independent_codes as ic
    old = ic._REPO
    try:
        ic._REPO = root
        refs = [register_external_run(code, dd, observables=[f"synthetic outputs of {code} (format_checks)"],
                                      input_deck={"synthetic": True}, command="benchmarks.independent.external_outputs."
                                      "format_checks", out=root / "references.json") for code, dd in dirs.items()]
        ok = all(ic.verify_reference(r)["ok"] for r in refs)
        loaded = json.loads((root / "references.json").read_text(encoding="utf-8"))
        reload_ok = [r["id"] for r in loaded["references"]] == [r.id for r in refs]
        victim = root / refs[0].outputs[0]["path"]
        raw = victim.read_bytes()
        victim.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        v = ic.verify_reference(refs[0])
        found = (not v["ok"]) and v["changed"] == [refs[0].outputs[0]["path"]]
        victim.write_bytes(raw)
        restored = ic.verify_reference(refs[0])["ok"]
    finally:
        ic._REPO = old
    return {"files": sum(len(r.outputs) for r in refs), "references": len(refs), "ok": bool(ok and reload_ok and restored),
            "change_found": bool(found)}


def format_checks() -> dict[str, Any]:
    """Write synthetic outputs in every format read here, read them back and check the conversions (the record
    ``engines_adapters``): the largest deviation of the values read from those written (``round_trip``), of the
    harmonic amplitudes from their closed forms (RMT, tRecX), of eTraj.jl's densities and maps from the collected
    probability and of its bin centres from the electrons (in half bins), of a dispersed Gaussian pulse and a Gaussian
    beam read from Luna.jl's outputs from their closed forms, and the registration of the run directories.
    Deterministic; it writes in a temporary directory only."""
    import importlib.util
    import tempfile
    with tempfile.TemporaryDirectory(prefix="uq_k11_") as tmp:
        root = Path(tmp)
        runs = root / "docs" / "runs"
        out: dict[str, Any] = {"rmt": _check_rmt(runs / "rmt"), "trecx": _check_trecx(runs / "trecx")}
        dirs = {"rmt": runs / "rmt", "trecx": runs / "trecx" / "synthetic" / "0000"}
        if importlib.util.find_spec("h5py") is not None:
            out["etraj"] = _check_etraj(runs / "etraj")
            out["luna"] = _check_luna(runs / "luna")
            dirs.update(etraj=runs / "etraj", luna=runs / "luna")
        else:                                                              # pragma: no cover - the io extra
            out["etraj"] = out["luna"] = {"available": False}
        out["registration"] = _check_registration(root, dirs)
    out["h5py"] = "etraj" in dirs
    return out
