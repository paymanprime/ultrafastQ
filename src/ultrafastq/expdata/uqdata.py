# SPDX-License-Identifier: MIT
"""uqdata 1.0: the data standard of the library.

Measured data enter the library in one schema, stored as a directory or an HDF5 file:

* ``experiment.json``: the reference (key, DOI), group, date, apparatus, driver parameters with their uncertainties
  and calibrations, conditions;
* ``detector.json``: the detector model (a ``povm`` adapter and its parameters, or "ideal" with the reason), the
  calibration route and result, dynamic range, response;
* ``data/``: observables as arrays with axes, units and uncertainties, counting (statistical), systematic and, for
  digitized figures, digitization uncertainty kept apart;
* ``licence.json``: the licence, the redistribution rule ("full", "moments only", "derived values only",
  "on request", "none") and how a reader obtains the raw data;
* ``provenance.json``: who converted what, from which files (SHA-256), with which script, when;
* ``MANIFEST.json``: the SHA-256 of every file and the content hash of the dataset.

:func:`validate` returns every schema error at once. The licence is enforced: "moments only" admits only moments or
derived values, and anything short of "full" states how to obtain the raw data. :func:`digitization_uncertainty`
and :func:`axis_calibration_uncertainty` give a digitized curve its uncertainty, which enters the residuals.
Converters: :func:`from_heimerl_moments`, :func:`from_spasibko_table`, :func:`from_rasputnyi_source_data`,
:func:`from_digitized_csv`. A converter takes the DOI as an argument, never from memory: ``docs/convert_uqdata.py``
passes the DOI of the library's record. Datasets shipped with the library are listed by :func:`list_datasets`.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

__all__ = [
    "heimerl_rows",
    "spasibko_tables",
    "DATASETS_DIR",
    "KINDS",
    "REDISTRIBUTION",
    "SCHEMA_VERSION",
    "Dataset",
    "Observable",
    "axis_calibration_uncertainty",
    "digitization_uncertainty",
    "file_sha256",
    "from_digitized_csv",
    "from_heimerl_moments",
    "from_rasputnyi_source_data",
    "from_spasibko_table",
    "list_datasets",
    "load_dataset",
    "read_dataset",
    "validate",
    "write_dataset",
]

SCHEMA_VERSION = "1.0"
REDISTRIBUTION = ("full", "moments only", "derived values only", "on request", "none")
KINDS = ("measured", "moments", "histogram", "derived", "digitized")
DATASETS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "uqdata"
_DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "data"


@dataclass
class Observable:
    name: str
    values: np.ndarray
    unit: str
    axes: Mapping = field(default_factory=dict)          # axis name -> {"values": array, "unit": str}
    kind: str = "measured"
    counting: np.ndarray | None = None                 # one-sigma statistical uncertainty
    systematic: np.ndarray | None = None               # one-sigma systematic uncertainty
    digitization: np.ndarray | None = None             # one-sigma digitization uncertainty (digitized figures)
    description: str = ""

    def to_json(self) -> dict:
        def arr(a):
            return None if a is None else np.asarray(a, float).tolist()
        return {"name": self.name, "values": arr(self.values), "unit": self.unit, "kind": self.kind,
                "axes": {k: {"values": arr(v["values"]), "unit": v["unit"]} for k, v in self.axes.items()},
                "counting": arr(self.counting), "systematic": arr(self.systematic), "digitization": arr(self.digitization),
                "description": self.description}

    @classmethod
    def from_json(cls, d: Mapping) -> Observable:
        def arr(a):
            return None if a is None else np.asarray(a, float)
        return cls(d["name"], arr(d["values"]), d["unit"], {k: {"values": arr(v["values"]), "unit": v["unit"]} for k, v in d["axes"].items()},
                   d.get("kind", "measured"), arr(d.get("counting")), arr(d.get("systematic")), arr(d.get("digitization")),
                   d.get("description", ""))

    def total_uncertainty(self) -> np.ndarray:
        """Counting, systematic and digitization uncertainties added in quadrature (absent parts count as zero)."""
        parts = [np.asarray(x, float) for x in (self.counting, self.systematic, self.digitization) if x is not None]
        return np.sqrt(sum(p**2 for p in parts)) if parts else np.zeros_like(np.asarray(self.values, float))


@dataclass
class Dataset:
    key: str
    experiment: dict
    detector: dict
    data: dict                                             # name -> Observable
    licence: dict
    provenance: dict

    def content_hash(self) -> str:
        payload = {"experiment": self.experiment, "detector": self.detector, "licence": self.licence, "provenance": self.provenance,
                   "data": {k: v.to_json() for k, v in sorted(self.data.items())}}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def validate(self) -> list:
        return validate(self)

    def summary(self) -> str:
        return (f"{self.key}: {len(self.data)} observables ({', '.join(sorted(self.data))}); licence {self.licence.get('licence')} "
                f"({self.licence.get('redistribution')}); detector {self.detector.get('model')}")


def validate(ds: Dataset) -> list:
    """Every schema error of a dataset (an empty list when it conforms to uqdata 1.0)."""
    err = []
    e = ds.experiment
    if e.get("schema_version") != SCHEMA_VERSION:
        err.append(f"experiment.schema_version is {e.get('schema_version')!r}, not {SCHEMA_VERSION!r}")
    ref = e.get("reference") or {}
    if not ref.get("key") or not (ref.get("doi") or ref.get("citation")):
        err.append("experiment.reference needs a key and a DOI or citation")
    for part in ("apparatus", "driver", "conditions"):
        if not isinstance(e.get(part), dict):
            err.append(f"experiment.{part} must be an object")
    for name, q in (e.get("driver") or {}).items():
        if isinstance(q, dict) and q.get("value") is not None and not q.get("unit") and q.get("unit") != "":
            err.append(f"experiment.driver.{name} has a value without a unit")
    d = ds.detector
    if not d.get("model"):
        err.append("detector.model is missing (a povm adapter, or 'ideal' with the reason)")
    elif d["model"] == "ideal" and not d.get("reason"):
        err.append("detector.model 'ideal' needs a reason")
    if not ds.data:
        err.append("data has no observable")
    for k, ob in ds.data.items():
        v = np.asarray(ob.values, float)
        if ob.kind not in KINDS:
            err.append(f"data.{k}.kind {ob.kind!r} is not one of {KINDS}")
        if not isinstance(ob.unit, str):
            err.append(f"data.{k}.unit must be a string ('' for dimensionless)")
        if len(ob.axes) not in (0, v.ndim):
            err.append(f"data.{k} has {len(ob.axes)} axes for {v.ndim}-dimensional values")
        for i, (an, ax) in enumerate(ob.axes.items()):
            if i < v.ndim and np.asarray(ax["values"]).shape != (v.shape[i],):
                err.append(f"data.{k}.axes.{an} has {np.asarray(ax['values']).shape} points, not {v.shape[i]}")
            if "unit" not in ax:
                err.append(f"data.{k}.axes.{an} has no unit")
        for part in ("counting", "systematic", "digitization"):
            u = getattr(ob, part)
            if u is not None:
                u = np.asarray(u, float)
                if u.shape != v.shape:
                    err.append(f"data.{k}.{part} has shape {u.shape}, not {v.shape}")
                elif np.any(u[np.isfinite(u)] < 0):
                    err.append(f"data.{k}.{part} has negative uncertainties")
        if ob.kind == "digitized" and ob.digitization is None:
            err.append(f"data.{k} is digitized but carries no digitization uncertainty")
    lic = ds.licence
    if not lic.get("licence"):
        err.append("licence.licence is missing")
    if lic.get("redistribution") not in REDISTRIBUTION:
        err.append(f"licence.redistribution must be one of {REDISTRIBUTION}")
    elif lic["redistribution"] != "full" and not lic.get("how_to_obtain"):
        err.append(f"licence.redistribution {lic['redistribution']!r} needs how_to_obtain (how a reader gets the raw data)")
    if lic.get("redistribution") == "moments only":
        bad = [k for k, ob in ds.data.items() if ob.kind not in ("moments", "derived")]
        if bad:
            err.append(f"licence 'moments only' forbids raw or histogram observables: {bad}")
    if lic.get("redistribution") in ("on request", "none"):
        bad = [k for k, ob in ds.data.items() if ob.kind in ("measured", "histogram")]
        if bad:
            err.append(f"licence {lic['redistribution']!r} forbids shipping measured data: {bad}")
    p = ds.provenance
    for k in ("converted_by", "script", "date"):
        if not p.get(k):
            err.append(f"provenance.{k} is missing")
    files = p.get("source_files")
    if not isinstance(files, list) or not files or not all(f.get("name") and f.get("sha256") for f in files):
        err.append("provenance.source_files lists the files converted, each with its name and sha256")
    return err


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_dataset(ds: Dataset, path, fmt: str = "dir") -> Path:
    """Write a valid dataset as a directory (with MANIFEST.json) or an HDF5 file; refuses an invalid one."""
    errs = validate(ds)
    if errs:
        raise ValueError("not a valid uqdata dataset:\n  " + "\n  ".join(errs))
    path = Path(path)
    if fmt == "dir":
        (path / "data").mkdir(parents=True, exist_ok=True)
        files = {"experiment.json": ds.experiment, "detector.json": ds.detector, "licence.json": ds.licence, "provenance.json": ds.provenance}
        files.update({f"data/{k}.json": v.to_json() for k, v in ds.data.items()})
        for rel, obj in files.items():
            (path / rel).write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
        manifest = {"key": ds.key, "schema_version": SCHEMA_VERSION, "content_hash": ds.content_hash(),
                    "files": {rel: file_sha256(path / rel) for rel in sorted(files)}}
        (path / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        return path
    if fmt == "hdf5":
        import h5py
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as h:
            h.attrs["key"], h.attrs["schema_version"], h.attrs["content_hash"] = ds.key, SCHEMA_VERSION, ds.content_hash()
            for part in ("experiment", "detector", "licence", "provenance"):
                h.attrs[part] = json.dumps(getattr(ds, part), sort_keys=True)
            g = h.create_group("data")
            for k, v in ds.data.items():
                g.attrs[k] = json.dumps(v.to_json(), sort_keys=True)
        return path
    raise ValueError("fmt is 'dir' or 'hdf5'")


def read_dataset(path, verify: bool = True) -> Dataset:
    """Read a dataset written by :func:`write_dataset`; with ``verify`` the file hashes and the content hash must match."""
    path = Path(path)
    if path.is_dir():
        man = json.loads((path / "MANIFEST.json").read_text())
        if verify:
            bad = [rel for rel, h in man["files"].items() if file_sha256(path / rel) != h]
            if bad:
                raise ValueError(f"{path}: files changed since the manifest: {bad}")
        def load(rel):
            return json.loads((path / rel).read_text())
        data = {f.stem: Observable.from_json(load(f"data/{f.name}")) for f in sorted((path / "data").glob("*.json"))}
        ds = Dataset(man["key"], load("experiment.json"), load("detector.json"), data, load("licence.json"), load("provenance.json"))
        expected = man["content_hash"]
    else:
        import h5py
        with h5py.File(path, "r") as h:
            parts = {p: json.loads(h.attrs[p]) for p in ("experiment", "detector", "licence", "provenance")}
            data = {k: Observable.from_json(json.loads(v)) for k, v in h["data"].attrs.items()}
            ds = Dataset(str(h.attrs["key"]), parts["experiment"], parts["detector"], data, parts["licence"], parts["provenance"])
            expected = str(h.attrs["content_hash"])
    if verify and ds.content_hash() != expected:
        raise ValueError(f"{path}: the content hash does not match the manifest")
    return ds


def digitization_uncertainty(repeats) -> np.ndarray:
    """One-sigma digitization uncertainty per point from repeated digitizations, shape (n_repeats, n_points)."""
    r = np.asarray(repeats, float)
    if r.ndim != 2 or r.shape[0] < 2:
        raise ValueError("needs at least two digitizations of the same points")
    return r.std(axis=0, ddof=1)


def axis_calibration_uncertainty(pixel, value, at_pixel, log: bool = False) -> np.ndarray:
    """One-sigma uncertainty of values read on an axis calibrated by a line through the tick marks ``(pixel, value)``:
    the residual scatter of the fit, propagated with the fit's parameter covariance at ``at_pixel`` (in log10 for a
    logarithmic axis, returned as the absolute uncertainty of the value)."""
    x, y = np.asarray(pixel, float), np.asarray(value, float)
    yy = np.log10(y) if log else y
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
    dof = max(x.size - 2, 1)
    s2 = float(np.sum((yy - A @ coef) ** 2) / dof)
    cov = s2 * np.linalg.inv(A.T @ A)
    xp = np.atleast_1d(np.asarray(at_pixel, float))
    Ap = np.vstack([np.ones_like(xp), xp]).T
    sig = np.sqrt(np.einsum("ij,jk,ik->i", Ap, cov, Ap) + s2)
    if log:
        v = 10 ** (Ap @ coef)
        return v * np.log(10) * sig
    return sig


def _prov(files: Sequence[Path], script: str) -> dict:
    return {"converted_by": "ultrafastq.expdata.uqdata", "script": script, "date": datetime.now(timezone.utc).date().isoformat(),
            "source_files": [{"name": Path(f).name, "sha256": file_sha256(f)} for f in files]}


def from_heimerl_moments(path=None, *, doi: str) -> Dataset:
    """The Heimerl et al. 2024 Source Data moments (electron-number mean and Fano factor per pulse energy, coherent and
    BSV, and P(N >= 30) for BSV), as shipped with the library (the histograms are not redistributed)."""
    path = Path(path or _DATA / "heimerl2024_moments.json")
    d = json.loads(path.read_text())
    data = {}
    for kind in ("coherent", "bsv"):
        rows = [r for r in d["rows"] if r["kind"] == kind]
        E = np.array([r["E_p_nJ"] for r in rows], float)
        ax = {"pulse_energy": {"values": E, "unit": "nJ"}}
        data[f"{kind}_mean_electrons"] = Observable(f"{kind}_mean_electrons", np.array([r["mean"] for r in rows]), "", ax, "moments",
                                                     counting=np.array([r["mean_se"] for r in rows]), description=f"mean electron number per pulse, {kind}")
        data[f"{kind}_fano"] = Observable(f"{kind}_fano", np.array([r["var_over_mean"] for r in rows]), "", ax, "moments",
                                          counting=np.array([r["var_over_mean_se"] for r in rows]), description=f"Fano factor (variance over mean), {kind}")
        p = np.array([r["p_ge_30"] for r in rows], float)
        n = np.array([r["n_shots_est"] for r in rows], float)
        data[f"{kind}_p_ge_30"] = Observable(f"{kind}_p_ge_30", p, "", ax, "moments", counting=np.sqrt(np.maximum(p, 1.0 / n) / n),
                                             description="probability of at least 30 electrons in a pulse; counting error sqrt(max(p, 1/N)/N)")
    return Dataset("heimerl2024",
                   {"schema_version": SCHEMA_VERSION, "reference": {"key": "heimerl2024", "doi": doi,
                                                                   "citation": "Heimerl et al., Nat. Phys. 20, 945 (2024)"},
                    "group": "Hommelhoff (FAU Erlangen-Nuernberg)", "date": "2024",
                    "apparatus": {"source": "bright squeezed vacuum and coherent pulses", "target": "tungsten needle tip", "observable": "electron number per pulse"},
                    "driver": {"pulse_energy": {"value": None, "unit": "nJ", "note": "per row (axis)"}},
                    "conditions": {"n_shots": d.get("n_shots_note", ""),
                                   "recorded_pulses_estimate": {k: [float(r["n_shots_est"]) for r in d["rows"] if r["kind"] == k]
                                                                for k in ("coherent", "bsv")}}},
                   {"model": "electron counter", "adapter": "povm.adapters.from_electron_counter",
                    "calibration": {"route": "not stated in the source", "nuisance": "detection efficiency and multi-hit loss"}},
                   data,
                   {"licence": "Source Data of the article (moments derived by the library)", "redistribution": "moments only",
                    "how_to_obtain": "the histograms are in the article's Source Data; the raw records from the authors"},
                   _prov([path], "ultrafastq.expdata.uqdata.from_heimerl_moments"))


def from_spasibko_table(path=None, *, doi: str) -> Dataset:
    """Spasibko et al. 2017: Table I, the statistical enhancement of the n-th harmonic from BSV over the pseudo-coherent
    reference, and the Methods' correlation functions g^(n) of the BSV pump, of the pseudo-coherent source and the
    reduced BSV g^(4) used for fourth-harmonic generation (transcribed)."""
    path = Path(path or _DATA / "spasibko2017_enhancement.csv")
    rows = [ln.split(",") for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    n = np.array([float(r[0]) for r in rows])
    p_gn, p_ps = path.parent / "spasibko2017_gn.csv", path.parent / "spasibko2017_pseudocoherent.csv"

    def table(f):
        return np.array([[float(x) for x in ln.split(",")] for ln in f.read_text().splitlines() if ln.strip() and not ln.startswith("#")])
    gn, ps = table(p_gn), table(p_ps)
    order = {"harmonic_order": {"values": n, "unit": ""}}
    return Dataset("spasibko2017",
                   {"schema_version": SCHEMA_VERSION, "reference": {"key": "spasibko2017", "doi": doi,
                                                                   "citation": "Spasibko et al., Phys. Rev. Lett. 119, 223603 (2017)"},
                    "group": "Chekhova (MPI for the Science of Light)", "date": "2017",
                    "apparatus": {"source": "bright squeezed vacuum", "process": "n-th harmonic generation"},
                    "driver": {}, "conditions": {"note": "Table I, second column"}},
                   {"model": "ideal", "reason": "the enhancement is a ratio of yields recorded with the same detector, in which its efficiency cancels"},
                   {"enhancement": Observable("enhancement", np.array([float(r[1]) for r in rows]), "", order,
                                              "derived", counting=np.array([float(r[2]) for r in rows]),
                                              description="A_BSV^(n)/A_ps^(n), the n-th harmonic yield from BSV over the post-selected pseudo-coherent source"),
                    "bsv_g_n": Observable("bsv_g_n", gn[:, 1], "", {"order": {"values": gn[:, 0], "unit": ""}}, "measured", counting=gn[:, 2],
                                          description="normalized correlation functions g^(n) of the BSV pump (Methods, 2.5-4.5 nm filtering)"),
                    "pseudocoherent_g_n": Observable("pseudocoherent_g_n", ps[:, 1], "", {"order": {"values": ps[:, 0], "unit": ""}}, "measured",
                                                     counting=ps[:, 2], description="g^(n) of the post-selected pseudo-coherent source (Methods)"),
                    "bsv_g_n_used": Observable("bsv_g_n_used", ps[:, 3], "", {"order": {"values": ps[:, 0], "unit": ""}}, "measured",
                                               counting=ps[:, 4], description="the BSV g^(n) of the harmonic generation (g^(4) reduced to 69, Methods)")},
                   {"licence": "values transcribed from the publication", "redistribution": "derived values only",
                    "how_to_obtain": "the publication's Table I and Methods"},
                   _prov([path, p_gn, p_ps], "ultrafastq.expdata.uqdata.from_spasibko_table"))


def heimerl_rows(ds: "Dataset | None" = None) -> list:
    """The Heimerl et al. 2024 moments as rows (kind, E_p_nJ, mean, mean_se, var_over_mean, var_over_mean_se, p_ge_30,
    n_shots_est), read from the uqdata dataset (``load_dataset("heimerl2024")`` by default): the form the validators
    read."""
    ds = load_dataset("heimerl2024") if ds is None else ds
    out = []
    shots = ds.experiment["conditions"].get("recorded_pulses_estimate", {})
    for kind in ("coherent", "bsv"):
        m, f, p = ds.data[f"{kind}_mean_electrons"], ds.data[f"{kind}_fano"], ds.data[f"{kind}_p_ge_30"]
        E = m.axes["pulse_energy"]["values"]
        n = list(shots.get(kind, []))
        for i in range(len(E)):
            out.append({"kind": kind, "E_p_nJ": float(E[i]), "mean": float(m.values[i]), "mean_se": float(m.counting[i]),
                        "var_over_mean": float(f.values[i]), "var_over_mean_se": float(f.counting[i]), "p_ge_30": float(p.values[i]),
                        "n_shots_est": float(n[i]) if i < len(n) else float("nan")})
    return out


def spasibko_tables(ds: "Dataset | None" = None) -> tuple:
    """(g_n, enhancement, pseudo-coherent rows) of Spasibko et al. 2017 from the uqdata dataset: the first two as
    {"x", "y", "y_err"} records, the third as rows (n, g_ps, g_ps_err, g_bsv_used, g_bsv_used_err), the forms the
    validators read."""
    ds = load_dataset("spasibko2017") if ds is None else ds
    g, e = ds.data["bsv_g_n"], ds.data["enhancement"]
    gn = {"x": g.axes["order"]["values"], "y": g.values, "y_err": g.counting}
    enh = {"x": e.axes["harmonic_order"]["values"], "y": e.values, "y_err": e.counting}
    ps_, used = ds.data["pseudocoherent_g_n"], ds.data["bsv_g_n_used"]
    ps = np.column_stack([ps_.axes["order"]["values"], ps_.values, ps_.counting, used.values, used.counting])
    return gn, enh, ps


def from_rasputnyi_source_data(directory=None, *, doi: str) -> Dataset:
    """Rasputnyi et al. 2024, Fig. 3 Source Data (CC BY 4.0): H4-H7 yields of x-cut Mg:LN against the (mean) peak
    intensity, coherent and single-mode BSV."""
    directory = Path(directory or _DATA / "rasputnyi2024")
    files = sorted(directory.glob("fig3*_yield_vs_intensity.csv"))
    data = {}
    for f in files:
        _, kind, h = f.stem.split("_")[:3]
        rows = np.array([[float(x) for x in ln.split(",")] for ln in f.read_text().splitlines()[1:] if ln.strip()])
        name = f"{kind}_{h}_yield"
        data[name] = Observable(name, rows[:, 1], "arb. units", {"peak_intensity": {"values": rows[:, 0], "unit": "TW/cm^2"}}, "measured",
                                counting=rows[:, 2], description=f"{h} yield, {'mean ' if kind == 'bsv' else ''}peak intensity axis, {kind} pump")
    return Dataset("rasputnyi2024",
                   {"schema_version": SCHEMA_VERSION, "reference": {"key": "rasputnyi2024", "doi": doi,
                                                                   "citation": "Rasputnyi et al., Nat. Phys. 20, 1960 (2024)"},
                    "group": "Chekhova and Leuchs (MPI for the Science of Light)", "date": "2024",
                    "apparatus": {"source": "single-mode bright squeezed vacuum and coherent pump", "target": "6 um x-cut Mg:LN", "harmonics": "H4-H7"},
                    "driver": {"peak_intensity": {"value": None, "unit": "TW/cm^2", "note": "axis; the BSV axis is the mean peak intensity"}},
                    "conditions": {}},
                   {"model": "spectrometer", "calibration": {"route": "relative yields in arbitrary units; no absolute calibration stated"}},
                   data,
                   {"licence": "CC BY 4.0", "redistribution": "full"},
                   _prov(files, "ultrafastq.expdata.uqdata.from_rasputnyi_source_data"))


def from_digitized_csv(path, key: str, reference: Mapping, *, x_unit: str, y_unit: str, repeats=None, axis=None,
                       licence: str = "values digitized from a published figure") -> Dataset:
    """A digitized curve (columns x, y) with its digitization uncertainty: from repeated digitizations (``repeats``,
    shape (n, points)) or from the axis calibration (``axis`` = (tick_pixel, tick_value, point_pixel, log))."""
    path = Path(path)
    rows = np.array([[float(x) for x in ln.split(",")[:2]] for ln in path.read_text().splitlines() if ln.strip() and not ln[0].isalpha() and not ln.startswith("#")])
    if repeats is not None:
        dig = digitization_uncertainty(repeats)
    elif axis is not None:
        dig = axis_calibration_uncertainty(*axis)
    else:
        raise ValueError("a digitized curve needs its digitization uncertainty: repeated digitizations or the axis calibration")
    return Dataset(key, {"schema_version": SCHEMA_VERSION, "reference": dict(reference), "apparatus": {}, "driver": {}, "conditions": {}},
                   {"model": "ideal", "reason": "a digitized published curve: the detector is that of the publication"},
                   {"curve": Observable("curve", rows[:, 1], y_unit, {"x": {"values": rows[:, 0], "unit": x_unit}}, "digitized", digitization=dig)},
                   {"licence": licence, "redistribution": "derived values only", "how_to_obtain": "the published figure"},
                   _prov([path], "ultrafastq.expdata.uqdata.from_digitized_csv"))


def list_datasets() -> list:
    return sorted(p.name for p in DATASETS_DIR.iterdir() if (p / "MANIFEST.json").exists()) if DATASETS_DIR.exists() else []


def load_dataset(key: str) -> Dataset:
    """The stored dataset ``key`` (noted for ``ultrafastq.cite``)."""
    from ..citation import note
    ds = read_dataset(DATASETS_DIR / key)
    note("dataset", key)                                             # noted once it loaded
    return ds
