# SPDX-License-Identifier: MIT
"""Typed result schemas.

Every engine can return its result as a frozen dataclass carrying the
computed arrays, their units, the scope statement, a provenance record and
the library version, instead of an ad-hoc dictionary.  Eight schemas cover
the library's outputs:

* :class:`Spectrum` — harmonic spectra (single-atom, ensemble or macroscopic);
* :class:`GaussianResult` — Gaussian (mixture) states with their statistics;
* :class:`Certification` — the outcome of a calibrated certification test;
* :class:`DesignEstimate` — a design number with its unit, band and method;
* :class:`HelicitySpectrum` — helicity-resolved harmonic yields and forbidden orders;
* :class:`ChainResponse` — the squeezing spectrum of a coupled-mode chain;
* :class:`PropagationRecord` — coherence, purity and squeezing along a medium;
* :class:`ModeSpectrum` — the mode number and widths of a source against gain.

A result's validity statement, where its producer states one, is ``result.validity`` (``extra["validity"]``, also read
as ``result["validity"]``; ``None`` when there is none).

The classes keep dictionary-style read access (``result["spectrum"]``) for
the keys they carry, so code written against the dictionary API keeps
working, and every schema serializes to the NeXus-style HDF5/npz layout of
:mod:`ultrafastq.serialization` (``save``) and back (:func:`load_result`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

_SCHEMAS: Dict[str, type] = {}


def _current_version() -> str:
    from . import __version__
    return __version__


def _default_provenance() -> Dict[str, Any]:
    from .recipes import provenance_record
    return provenance_record()


@dataclass(frozen=True)
class Result:
    """Common fields of every typed result."""

    scope: str = ""
    units: Mapping[str, str] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=_default_provenance)
    version: str = field(default_factory=_current_version)
    extra: Mapping[str, Any] = field(default_factory=dict)
    #: optional uncertainty budget (``uq.Budget``) and convergence certificates (``uq.Certificate``); keyword-only, so
    #: the positional order of the subclasses is unchanged, and ignored by readers that predate them
    uncertainty: Any = field(default=None, kw_only=True)
    certificates: Tuple[Any, ...] = field(default=(), kw_only=True)

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        _SCHEMAS[cls.__name__] = cls

    # dictionary-style read access
    def __getitem__(self, key: str) -> Any:
        if key in self.__dataclass_fields__:
            return getattr(self, key)
        return self.extra[key]

    def __contains__(self, key: str) -> bool:
        return key in self.__dataclass_fields__ or key in self.extra

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self) -> List[str]:
        return [f.name for f in fields(self)] + list(self.extra)

    @property
    def validity(self) -> Any:
        """The producer's validity statement (``extra["validity"]``), or ``None`` when it states none."""
        return self.extra.get("validity")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["schema"] = type(self).__name__
        return d

    def save(self, path: str) -> str:
        """Write the result in the NeXus-style layout (HDF5 when h5py is installed, npz otherwise).

        A field that is an array, or a sequence of numbers, becomes a dataset of ``entry/data``. Every other field and
        ``extra`` go to ``entry/instrument/parameters_json`` in an encoding that keeps their types: arrays, complex
        numbers, tuples and the keys of mappings inside a field come back from :func:`load_result` as they were
        stored, and NumPy scalars as the Python scalars of the same value. A value the encoding cannot hold (an
        object that is not plain data) raises ``TypeError`` naming the field."""
        from .serialization import _encode, _write
        name = type(self).__name__
        data: Dict[str, Any] = {}
        params: Dict[str, Any] = {}
        for k, v in asdict(self).items():
            if k in ("provenance", "extra"):
                continue
            if isinstance(v, np.ndarray) or (isinstance(v, (list, tuple)) and len(v) and isinstance(v[0], (int, float, complex, np.number))):
                data[f"entry/data/{k}"] = np.asarray(v)
            else:
                params[k] = _encode(v, f"{name}.{k}")
        params["schema"] = name
        params["extra"] = _encode(dict(self.extra), f"{name}.extra")
        data["entry/instrument/parameters_json"] = np.asarray(json.dumps(params))
        attrs = {"entry": {"NX_class": "NXentry", "definition": f"ultrafastq:{name}"},
                 "entry/data": {"NX_class": "NXdata", **{f"unit_{k}": u for k, u in dict(self.units).items()}}}
        return _write(path, data, attrs, dict(self.provenance))


#: the unit of a spectrum by the ``convention`` its medium names (``media.targets.SPECTRUM_CONVENTIONS``)
_SPECTRUM_LABELS = {
    "dipole_acceleration": "a.u. (dipole acceleration squared)",
    "current_derivative": "a.u. (time derivative of the current squared)",
    "current": "a.u. (current squared; the radiated spectrum is Ω² times it)",
}


@dataclass(frozen=True)
class Spectrum(Result):
    """Harmonic spectrum: ``harmonics`` (orders), ``spectrum`` (photon-
    counting spectrum, a.u.), optional complex ``amplitude``, ionization
    fraction and the ensemble nodes/weights when applicable.  What the
    spectrum is differs between media (the dipole acceleration of an atom,
    the derivative of a crystal's current, or the current itself):
    :meth:`from_run` reads the ``convention`` key of the run, keeps it in
    ``extra`` and labels ``units["spectrum"]`` from it."""

    harmonics: np.ndarray = field(default_factory=lambda: np.zeros(0))
    spectrum: np.ndarray = field(default_factory=lambda: np.zeros(0))
    amplitude: Optional[np.ndarray] = None
    ionization_fraction: float = 0.0
    nodes: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    mode: str = "single"

    @classmethod
    def from_run(cls, out: Mapping[str, Any], scope: str = "") -> "Spectrum":
        known = {"harmonics", "spectrum", "amplitude", "ionization_fraction", "nodes", "amplitude_nodes", "weights", "mode", "scope", "provenance"}
        extra = {k: v for k, v in out.items() if k not in known}
        nodes = out.get("nodes", out.get("amplitude_nodes"))
        # what the spectrum is: the medium's response names it (``convention``); the unit's label follows
        label = _SPECTRUM_LABELS.get(str(out.get("convention")), "a.u. (the medium states no convention for its spectrum)")
        return cls(harmonics=np.asarray(out["harmonics"]), spectrum=np.asarray(out["spectrum"]),
                   amplitude=None if out.get("amplitude") is None else np.asarray(out["amplitude"]),
                   ionization_fraction=float(np.mean(out.get("ionization_fraction", 0.0))),
                   nodes=None if nodes is None else np.asarray(nodes),
                   weights=None if out.get("weights") is None else np.asarray(out["weights"]),
                   mode=str(out.get("mode", "single")), scope=scope or str(out.get("scope", "")),
                   units={"harmonics": "order", "spectrum": label, "amplitude": "a.u.", "ionization_fraction": "fraction"},
                   provenance=dict(out["provenance"]) if isinstance(out.get("provenance"), dict) else _default_provenance(), extra=extra)


@dataclass(frozen=True)
class GaussianResult(Result):
    """Gaussian or Gaussian-mixture state with per-mode statistics."""

    mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    n_modes: int = 0
    orders: Tuple[int, ...] = ()
    photon_statistics: Mapping[int, Mapping[str, float]] = field(default_factory=dict)
    squeezing: Mapping[int, Mapping[str, Any]] = field(default_factory=dict)
    witness: Optional[Mapping[str, Any]] = None

    @classmethod
    def from_harmonic_state(cls, out: Mapping[str, Any]) -> "GaussianResult":
        st = out.get("state", out.get("mixture"))
        if hasattr(st, "cov") and not callable(getattr(st, "cov", None)):
            mean, cov = st.mean, st.cov
        else:                                          # GaussianMixture: first and second moments of the mixture
            mean = st.mean() if callable(getattr(st, "mean", None)) else st.mixture_mean()
            cov = st.covariance() if callable(getattr(st, "covariance", None)) else st.mixture_covariance()
        known = {"state", "mixture", "orders", "photon_statistics", "squeezing", "witness", "scope", "provenance"}
        return cls(mean=np.asarray(mean), cov=np.asarray(cov), n_modes=len(mean) // 2, orders=tuple(int(q) for q in out.get("orders", ())),
                   photon_statistics={int(k): dict(v) for k, v in out.get("photon_statistics", {}).items()},
                   squeezing={int(k): dict(v) for k, v in out.get("squeezing", {}).items()}, witness=out.get("witness"),
                   scope=str(out.get("scope", "")), units={"mean": "sqrt(photon)", "cov": "vacuum variance = 1/2"},
                   extra={k: v for k, v in out.items() if k not in known})


@dataclass(frozen=True)
class Certification(Result):
    """Outcome of a calibrated certification test."""

    test: str = ""
    statistic: float = float("nan")
    p_value: float = float("nan")
    certified: bool = False
    confidence: float = 0.95
    n_per_delay: int = 0
    estimate: Mapping[str, float] = field(default_factory=dict)

    @classmethod
    def from_test(cls, out: Mapping[str, Any], test: str = "", confidence: float = 0.95, trace: Optional[Mapping[str, Any]] = None) -> "Certification":
        """``trace`` (the analysed streaking record) supplies ``n_per_delay``
        when the test output does not carry it."""
        stat = out.get("statistic", out.get("lr_statistic", out.get("z", float("nan"))))
        p = out.get("p_value", out.get("p", float("nan")))
        cert = out.get("certified", out.get("reject", out.get("squeezed", False)))
        known = {"statistic", "lr_statistic", "z", "p_value", "p", "certified", "reject", "squeezed", "scope", "provenance"}
        est = {k: float(v) for k, v in out.items() if isinstance(v, (int, float, np.floating)) and k not in known}
        n_pd = out.get("n_per_delay")
        if n_pd is None and trace is not None and "n_per_delay" in trace:
            n_pd = int(round(float(np.mean(trace["n_per_delay"]))))
        return cls(test=test or str(out.get("test", out.get("method", ""))), statistic=float(stat), p_value=float(p), certified=bool(cert),
                   confidence=float(out.get("confidence", confidence)),
                   n_per_delay=int(n_pd or 0), estimate=est, scope=str(out.get("scope", "")),
                   units={"statistic": "dimensionless", "p_value": "probability"}, extra={k: v for k, v in out.items() if k not in known and k not in est})


@dataclass(frozen=True)
class DesignEstimate(Result):
    """A design number with unit, uncertainty band and method."""

    quantity: str = ""
    value: float = float("nan")
    unit: str = ""
    band: Tuple[float, float] = (float("nan"), float("nan"))
    method: str = ""
    parameters: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_band(cls, quantity: str, value: float, band: Tuple[float, float], unit: str, method: str, parameters: Optional[Mapping[str, Any]] = None, scope: str = "") -> "DesignEstimate":
        return cls(quantity=quantity, value=float(value), unit=unit, band=(float(band[0]), float(band[1])), method=method,
                   parameters=dict(parameters or {}), scope=scope, units={"value": unit})


def load_result(path: str) -> Result:
    """Rebuild a typed result written by :meth:`Result.save`: the datasets as arrays (tuples for the tuple fields), the
    other fields and ``extra`` with the types they were stored with. A mapping field whose schema declares integer
    keys (``Mapping[int, ...]``) and that the file holds as a plain JSON object gets its keys back as integers."""
    from .serialization import _decode, _read, read_provenance
    d = _read(path)
    params = _decode(json.loads(str(d["entry/instrument/parameters_json"])))   # type: ignore[no-untyped-call]
    cls = _SCHEMAS[params.pop("schema")]
    extra = params.pop("extra", {})
    arrays = {k.split("/")[-1]: v for k, v in d.items() if k.startswith("entry/data/")}
    kwargs: Dict[str, Any] = {}
    for f in fields(cls):
        if f.name in ("provenance", "extra"):
            continue
        is_tuple = str(f.type).startswith(("Tuple", "tuple"))          # every tuple field comes back a tuple
        if f.name in arrays:
            v = arrays[f.name]
            if is_tuple:
                kwargs[f.name] = tuple(v.tolist())
            else:
                kwargs[f.name] = v.item() if (v.ndim == 0 and f.type in ("float", "int", "str", "bool")) else v
        elif f.name in params:
            v = params[f.name]
            if isinstance(v, list) and is_tuple:
                v = tuple(v)
            elif (isinstance(v, dict) and v and str(f.type).startswith("Mapping[int")
                    and all(isinstance(kk, str) and kk.lstrip("-").isdigit() for kk in v)):
                v = {int(kk): vv for kk, vv in v.items()}
            kwargs[f.name] = v
    prov = read_provenance(path) or {}
    out: Result = cls(**kwargs, provenance=prov, extra=extra)
    return out


@dataclass(frozen=True)
class HelicitySpectrum(Result):
    """Helicity-resolved harmonic yields of a planar current: photon-counting
    and mean-field yields per order, helicity contrast, mixture g², forbidden
    orders and their ratios to the allowed neighbours."""

    orders: Tuple[int, ...] = ()
    yield_photon_counting: Mapping[int, float] = field(default_factory=dict)
    yield_mean_field: Mapping[int, float] = field(default_factory=dict)
    helicity_contrast: Mapping[int, float] = field(default_factory=dict)
    g2_mixture: Mapping[int, float] = field(default_factory=dict)
    forbidden_orders: Tuple[int, ...] = ()
    forbidden_ratio: Mapping[int, Mapping[str, float]] = field(default_factory=dict)
    n_samples: int = 0

    @classmethod
    def from_dict(cls, out: Mapping[str, Any]) -> "HelicitySpectrum":
        known = {"orders", "yield_photon_counting", "yield_mean_field", "helicity_contrast", "g2_mixture", "forbidden_orders", "forbidden_ratio", "n_samples", "scope", "provenance"}
        return cls(orders=tuple(int(q) for q in out["orders"]), yield_photon_counting={int(k): float(v) for k, v in out["yield_photon_counting"].items()},
                   yield_mean_field={int(k): float(v) for k, v in out["yield_mean_field"].items()}, helicity_contrast={int(k): float(v) for k, v in out["helicity_contrast"].items()},
                   g2_mixture={int(k): float(v) for k, v in out["g2_mixture"].items()}, forbidden_orders=tuple(int(q) for q in out["forbidden_orders"]),
                   forbidden_ratio={int(k): dict(v) for k, v in out["forbidden_ratio"].items()}, n_samples=int(out["n_samples"]),
                   scope=str(out.get("scope", "")), units={"yield_photon_counting": "a.u. (|J(Ω)|² dt²)", "helicity_contrast": "(S+ − S−)/(S+ + S−)"},
                   extra={k: v for k, v in out.items() if k not in known and not isinstance(v, np.ndarray)})


@dataclass(frozen=True)
class ChainResponse(Result):
    """Strong-field and quantum-optical response of a finite chain: harmonic
    spectrum, edge-state data, winding number, and the squeezing spectrum of
    the emitted modes (minimum quadrature variance versus frequency)."""

    harmonics: np.ndarray = field(default_factory=lambda: np.zeros(0))
    spectrum: np.ndarray = field(default_factory=lambda: np.zeros(0))
    omega_grid: np.ndarray = field(default_factory=lambda: np.zeros(0))
    min_variance: np.ndarray = field(default_factory=lambda: np.zeros(0))
    gap: float = float("nan")
    winding_number: int = 0
    n_edge: int = 0
    n_cells: int = 0
    coupling: float = 0.0
    drive: Mapping[str, float] = field(default_factory=dict)

    @classmethod
    def from_squeezing(cls, chain: Any, sq: Mapping[str, Any]) -> "ChainResponse":
        """``sq`` is ``qed.squeezing_spectrum``'s; its ``"drive"`` (ω and the pulse) is kept."""
        e = chain.edge_states()
        return cls(harmonics=np.asarray(sq["harmonics"]), spectrum=np.asarray(sq["spectrum"]), omega_grid=np.asarray(sq["omega"]),
                   min_variance=np.asarray(sq["min_variance"]), gap=float(sq["gap"]), winding_number=int(chain.winding_number()),
                   n_edge=int(e["n_edge"]), n_cells=int(chain.n_cells), coupling=float(sq["coupling"]), scope=str(sq.get("scope", "")),
                   drive=dict(sq.get("drive", {}) or {}),
                   units={"harmonics": "order", "spectrum": "a.u. (current per cell)", "omega_grid": "a.u.", "min_variance": "vacuum = 1/2"})


@dataclass(frozen=True)
class PropagationRecord(Result):
    """Node-resolved quantized propagation: length grid, coherence factor,
    purity and minimum variance of the driver's node mixture versus length,
    mean transmission and phase spread at the exit."""

    z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    coherence: np.ndarray = field(default_factory=lambda: np.zeros(0))
    purity: np.ndarray = field(default_factory=lambda: np.zeros(0))
    min_variance: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mean_transmission: float = 1.0
    phase_spread: float = 0.0
    n_nodes: int = 0
    n_photons: Optional[float] = None
    #: the state at the entrance, z = 0 (coherence, purity, min_variance)
    entrance: Mapping[str, float] = field(default_factory=dict)

    @classmethod
    def from_propagation(cls, out: Mapping[str, Any]) -> "PropagationRecord":
        h = out["history"]
        n_ph = out.get("n_photons")
        return cls(z=np.asarray(h["z"]), coherence=np.asarray(h["coherence"]), purity=np.asarray(h["purity"]), min_variance=np.asarray(h["min_variance"]),
                   mean_transmission=float(h["mean_transmission"][-1]), phase_spread=float(h["phase_spread"][-1]), n_nodes=int(len(out["nodes"])),
                   n_photons=None if n_ph is None else float(n_ph), entrance=dict(h.get("entrance") or {}),
                   scope=str(out.get("scope", "")),
                   units={"z": "a.u.", "phase_spread": "rad",
                          "min_variance": ("mean-field units (the mean field's quadrature is √2; the vacuum is 1/(2 n̄))"
                                           if n_ph else "mean-field units (the node means' spread; the nodes' noise dropped)"),
                          "purity": "Gaussian purity of the node mixture's moments, photon units" if n_ph else "not defined without n_photons"})


@dataclass(frozen=True)
class ModeSpectrum(Result):
    """Gain-dependent Schmidt-mode structure of a squeezed-vacuum source:
    per-position mode number, marginal width and squeezing parameters, with
    the low-gain reference and the Bogoliubov consistency residual."""

    z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mode_number: np.ndarray = field(default_factory=lambda: np.zeros(0))
    marginal_width: np.ndarray = field(default_factory=lambda: np.zeros(0))
    r_max: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mode_shape_overlap: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mode_number_lowgain: float = float("nan")
    broadening: float = float("nan")
    photons: float = float("nan")
    gain: float = float("nan")
    bogoliubov_residual: float = float("nan")

    @classmethod
    def from_gain_dependent(cls, out: Mapping[str, Any]) -> "ModeSpectrum":
        return cls(z=np.asarray(out["z"]), mode_number=np.asarray(out["mode_number"]),
                   marginal_width=np.asarray(out["marginal_width"]),
                   r_max=np.array([r[0] for r in out["r_k"]]), mode_shape_overlap=np.asarray(out["mode_shape_overlap"]),
                   mode_number_lowgain=float(out["mode_number_lowgain"]), broadening=float(out["broadening"]),
                   photons=float(out["photons"]), gain=float(out["gain"]), bogoliubov_residual=float(out["bogoliubov_residual"]),
                   scope=str(out.get("scope", "")),
                   units={"z": "crystal length", "marginal_width": "frequency grid units", "mode_number": "effective modes"})
