"""Typed result schemas (``ultrafastq.results``): dictionary-style read access, the constructors from the engines'
raw dictionaries, the NeXus-style save/load round trip of every schema in both containers (HDF5 and npz), the schema
registry, and the types that mapping fields and the free-form ``extra`` field keep through a file."""
from __future__ import annotations

import dataclasses
import json
import math
import os

import numpy as np
import pytest

import ultrafastq
from ultrafastq import results as R
from ultrafastq import serialization
from ultrafastq.gaussian_multimode import GaussianMixture, MultimodeGaussianState
from ultrafastq.results import (
    Certification,
    ChainResponse,
    DesignEstimate,
    GaussianResult,
    HelicitySpectrum,
    ModeSpectrum,
    PropagationRecord,
    Result,
    Spectrum,
    load_result,
)

try:
    import h5py
except ImportError:                                            # the io extra is optional
    h5py = None

PROV = {"library": "ultrafastq", "run": "core-coverage"}
SUFFIXES = [".npz", pytest.param(".h5", marks=pytest.mark.skipif(h5py is None, reason="h5py not installed"))]
SCHEMAS = ("Spectrum", "GaussianResult", "Certification", "DesignEstimate", "HelicitySpectrum", "ChainResponse",
           "PropagationRecord", "ModeSpectrum")


def _examples() -> dict:
    """One populated instance of every schema (fixed seed)."""
    rng = np.random.default_rng(20261012)
    h = np.arange(1.0, 22.0, 2.0)
    amp = rng.normal(size=h.size) + 1j * rng.normal(size=h.size)
    st = MultimodeGaussianState.two_mode_squeezed(0.4)
    z = np.linspace(0.0, 1.0, 6)
    return {
        "Spectrum": Spectrum(harmonics=h, spectrum=np.abs(amp) ** 2, amplitude=amp, ionization_fraction=0.125,
                             nodes=rng.normal(size=(3, h.size)), weights=np.array([0.2, 0.3, 0.5]), mode="ensemble",
                             scope="ensemble spectrum", units={"harmonics": "order"}, extra={"cutoff": 31, "E0": 0.05},
                             provenance=PROV),
        "GaussianResult": GaussianResult(mean=st.mean, cov=st.cov, n_modes=2, orders=(13, 15),
                                         photon_statistics={13: {"mean": 0.17, "g2": 3.0}, 15: {"mean": 0.17, "g2": 3.0}},
                                         squeezing={13: {"db": -1.5, "angle": 0.25}},
                                         witness={"entangled": True, "nu_min": 0.41}, scope="two harmonics",
                                         provenance=PROV),
        "Certification": Certification(test="likelihood ratio", statistic=12.5, p_value=0.002, certified=True,
                                       confidence=0.99, n_per_delay=400, estimate={"r": 0.31}, scope="streaking",
                                       provenance=PROV),
        "DesignEstimate": DesignEstimate(quantity="cutoff", value=41.0, unit="order", band=(39.0, 44.5), method="SFA",
                                         parameters={"intensity_wcm2": 1.5e14, "medium": "Ar"}, units={"value": "order"},
                                         provenance=PROV),
        "HelicitySpectrum": HelicitySpectrum(orders=(3, 5, 7), yield_photon_counting={3: 1.0, 5: 0.25, 7: 0.0625},
                                             yield_mean_field={3: 0.9, 5: 0.2, 7: 0.05},
                                             helicity_contrast={3: 0.5, 5: -0.5, 7: 0.0}, g2_mixture={3: 2.0, 5: 2.5, 7: 3.0},
                                             forbidden_ratio={-2: {"lower": 0.01}}, n_samples=64, provenance=PROV),
        "ChainResponse": ChainResponse(harmonics=h, spectrum=np.exp(-h), omega_grid=z, min_variance=0.5 - 0.05 * z,
                                       gap=0.08, winding_number=1, n_edge=2, n_cells=12, coupling=0.5, provenance=PROV),
        "PropagationRecord": PropagationRecord(z=z, coherence=np.exp(-z), purity=1 - 0.1 * z, min_variance=0.5 - 0.1 * z,
                                               mean_transmission=0.8, phase_spread=0.25, n_nodes=4, provenance=PROV),
        "ModeSpectrum": ModeSpectrum(z=z, mode_number=1 + z, marginal_width=2 + z, r_max=3 * z, mode_shape_overlap=1 - 0.01 * z,
                                     mode_number_lowgain=1.2, broadening=1.5, photons=1e6, gain=8.0,
                                     bogoliubov_residual=1e-12, provenance=PROV),
    }


def _assert_round_trip(orig: Result, back: Result) -> None:
    assert type(back) is type(orig)
    for f in dataclasses.fields(orig):
        a, b = getattr(orig, f.name), getattr(back, f.name)
        if f.name in ("forbidden_orders", "certificates"):       # tuple fields come back as tuples
            assert isinstance(b, tuple) and b == tuple(a), f.name
        elif isinstance(a, np.ndarray):
            assert isinstance(b, np.ndarray) and b.dtype == a.dtype and b.shape == a.shape, f.name
            assert np.array_equal(a, b), f.name
        elif isinstance(a, float) and math.isnan(a):
            assert isinstance(b, float) and math.isnan(b), f.name
        else:
            assert type(b) is type(a) and b == a, (f.name, a, b)


# ------------------------------------------------------------------ dictionary-style access and defaults
def test_dictionary_access_reads_fields_then_extra_and_refuses_unknown_keys():
    sp = _examples()["Spectrum"]
    assert sp["harmonics"] is sp.harmonics and sp["mode"] == "ensemble" and sp["cutoff"] == 31
    assert "spectrum" in sp and "E0" in sp and "missing" not in sp
    assert sp.get("E0") == 0.05 and sp.get("missing") is None and sp.get("missing", 7) == 7
    with pytest.raises(KeyError):
        sp["missing"]
    names = [f.name for f in dataclasses.fields(Spectrum)]
    assert sp.keys() == names + ["cutoff", "E0"] and {"scope", "units", "provenance", "uncertainty"} <= set(names)
    with pytest.raises(dataclasses.FrozenInstanceError):
        sp.scope = "changed"


def test_defaults_carry_the_version_and_a_provenance_record():
    r = Result()
    assert r.version == ultrafastq.__version__ and r.scope == "" and dict(r.units) == {} and dict(r.extra) == {}
    assert r.provenance["library"] == "ultrafastq" and r.provenance["version"] == ultrafastq.__version__
    assert r.uncertainty is None and r.certificates == ()
    assert "Result" not in R._SCHEMAS and set(SCHEMAS) <= set(R._SCHEMAS)          # every subclass registers itself


def test_to_dict_names_the_schema():
    d = _examples()["DesignEstimate"].to_dict()
    assert d["schema"] == "DesignEstimate" and d["band"] == (39.0, 44.5) and d["provenance"] == PROV
    assert json.loads(json.dumps(d))["parameters"] == {"intensity_wcm2": 1.5e14, "medium": "Ar"}
    g = _examples()["GaussianResult"].to_dict()
    assert g["schema"] == "GaussianResult" and g["photon_statistics"][13] == {"mean": 0.17, "g2": 3.0}


# ------------------------------------------------------------------ the constructors from the engines' dictionaries
def test_spectrum_from_run_maps_the_engine_dictionary():
    out = {"harmonics": [1, 3, 5], "spectrum": [1.0, 0.5, 0.25], "amplitude": [1.0, 0.5j, -0.5],
           "ionization_fraction": np.array([0.1, 0.3]), "amplitude_nodes": [[1.0, 2.0]], "weights": [1.0],
           "mode": "ensemble", "scope": "engine scope", "provenance": PROV, "cutoff": 31, "E0": 0.05}
    sp = Spectrum.from_run(out)
    assert isinstance(sp.harmonics, np.ndarray) and sp.harmonics.tolist() == [1, 3, 5]
    assert sp.amplitude.dtype == complex and np.array_equal(sp.amplitude, [1.0, 0.5j, -0.5])
    assert sp.ionization_fraction == pytest.approx(0.2)                     # the mean over the ensemble
    assert sp.nodes.tolist() == [[1.0, 2.0]] and sp.weights.tolist() == [1.0]  # nodes from "amplitude_nodes"
    assert sp.mode == "ensemble" and sp.scope == "engine scope" and sp.provenance == PROV
    assert sp.extra == {"cutoff": 31, "E0": 0.05} and sp["cutoff"] == 31
    assert sp.units["harmonics"] == "order" and sp.units["ionization_fraction"] == "fraction"
    # an explicit scope wins, "nodes" wins over "amplitude_nodes", absent optional entries default
    sp2 = Spectrum.from_run({"harmonics": [1], "spectrum": [2.0], "nodes": [[0.5]], "amplitude_nodes": [[9.0]],
                             "scope": "from the run", "provenance": "not a record"}, scope="explicit")
    assert sp2.scope == "explicit" and sp2.nodes.tolist() == [[0.5]] and sp2.amplitude is None and sp2.weights is None
    assert sp2.mode == "single" and sp2.ionization_fraction == 0.0 and sp2.extra == {}
    assert sp2.provenance["library"] == "ultrafastq"                       # a malformed provenance is replaced
    assert Spectrum.from_run({"harmonics": [1], "spectrum": [2.0], "scope": "from the run"}).scope == "from the run"


def test_a_spectrum_is_labelled_by_the_convention_its_medium_names():
    """A response names what its spectrum is (``convention``), the engine passes the name on, and the typed spectrum
    labels its unit from it: the radiated spectrum of an atom's dipole, that of a solid's current, or the spectrum of
    the current itself, which is the radiated spectrum divided by Ω²."""
    from ultrafastq.drivers import CoherentDriver
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import BlochSolid, GasJet, SSHChain
    from ultrafastq.media.targets import SPECTRUM_CONVENTIONS, Medium
    w = 0.057
    labels = {}
    for medium, E0, convention in ((GasJet(0.5), 0.05, "dipole_acceleration"), (BlochSolid(), 0.005, "current_derivative")):
        kw = dict(n_cycles=4, pts_per_cycle=80)
        assert medium.response(E0, w, **kw)["convention"] == convention and medium.spectrum_convention == convention
        run = run_experiment(CoherentDriver(), medium, E0, w, **kw)
        sp = Spectrum.from_run(run)
        assert run["convention"] == convention and sp["convention"] == convention
        labels[convention] = sp.units["spectrum"]
    chain = SSHChain(n_cells=4, v=0.06, w=0.10).response(0.002, 0.02, n_cycles=2, pts_per_cycle=40)
    assert chain["convention"] == "current"
    labels["current"] = Spectrum.from_run(chain).units["spectrum"]
    assert set(labels) == set(SPECTRUM_CONVENTIONS) and len(set(labels.values())) == 3
    assert "dipole acceleration" in labels["dipole_acceleration"] and "derivative of the current" in labels["current_derivative"]
    assert "Ω²" in labels["current"]                                          # not the radiated spectrum: Ω² times it is

    class Bare(Medium):                                                        # a medium that names no convention
        def spectrum(self, E0, omega, **kwargs):
            return np.arange(1.0, 4.0), np.ones(3)

    out = Bare().response(0.01, w)
    assert out["convention"] is None and "no convention" in Spectrum.from_run(out).units["spectrum"]
    assert "no convention" in Spectrum.from_run({"harmonics": [1], "spectrum": [2.0]}).units["spectrum"]


class _MomentMethods:
    """A mixture that exposes its first and second moments as methods."""

    def __init__(self, mean, cov):
        self._mean, self._cov = np.asarray(mean), np.asarray(cov)

    def mean(self):
        return self._mean

    def covariance(self):
        return self._cov


class _MixtureMomentMethods:
    def __init__(self, mean, cov):
        self._mean, self._cov = np.asarray(mean), np.asarray(cov)

    def mixture_mean(self):
        return self._mean

    def mixture_covariance(self):
        return self._cov


def test_gaussian_result_from_a_state_and_from_mixtures():
    st = MultimodeGaussianState.two_mode_squeezed(0.5)
    out = {"state": st, "orders": [13.0, 15.0], "photon_statistics": {"13": {"mean": 0.27}, 15: {"mean": 0.27}},
           "squeezing": {13: {"db": -1.0}}, "witness": {"entangled": True}, "scope": "two-mode", "weights": [1.0]}
    g = GaussianResult.from_harmonic_state(out)
    assert np.array_equal(g.mean, st.mean) and np.array_equal(g.cov, st.cov) and g.n_modes == 2
    assert g.orders == (13, 15) and all(type(q) is int for q in g.orders)
    assert g.photon_statistics == {13: {"mean": 0.27}, 15: {"mean": 0.27}} and g.squeezing == {13: {"db": -1.0}}
    assert g.witness == {"entangled": True} and g.scope == "two-mode" and g.extra == {"weights": [1.0]}
    assert g.units == {"mean": "sqrt(photon)", "cov": "vacuum variance = 1/2"}
    # an equal mixture of the coherent states |+a> and |-a>: zero mean, x variance broadened by the spread 2 a^2
    a = 1.5
    mix = GaussianMixture([1.0, 1.0], [MultimodeGaussianState.vacuum(1).displace([a]),
                                       MultimodeGaussianState.vacuum(1).displace([-a])])
    gm = GaussianResult.from_harmonic_state({"mixture": mix})
    assert np.allclose(gm.mean, 0.0, atol=1e-15) and np.allclose(gm.cov, np.diag([0.5 + 2 * a**2, 0.5]), atol=1e-14)
    assert gm.n_modes == 1 and gm.orders == () and gm.photon_statistics == {} and gm.witness is None and gm.extra == {}
    # mixtures that expose their moments as methods
    mean, cov = np.array([0.1, 0.2, 0.3, 0.4]), np.diag([0.6, 0.7, 0.8, 0.9])
    for obj in (_MomentMethods(mean, cov), _MixtureMomentMethods(mean, cov)):
        gx = GaussianResult.from_harmonic_state({"state": obj, "orders": (1, 3)})
        assert np.array_equal(gx.mean, mean) and np.array_equal(gx.cov, cov) and gx.n_modes == 2 and gx.orders == (1, 3)


def test_certification_from_test_reads_every_spelling_of_the_outcome():
    lr = Certification.from_test({"lr_statistic": 12.5, "p": 0.002, "reject": np.bool_(True), "method": "likelihood ratio",
                                  "r_hat": 0.31, "n_events": 1000, "note": "toy"},
                                 trace={"n_per_delay": np.array([399.0, 401.0, 400.4])})
    assert (lr.test, lr.statistic, lr.p_value, lr.certified, lr.confidence) == ("likelihood ratio", 12.5, 0.002, True, 0.95)
    assert lr.certified is True and lr.n_per_delay == 400 and type(lr.n_per_delay) is int   # round(mean) of the trace
    assert lr.estimate == {"r_hat": 0.31, "n_events": 1000.0} and lr.extra == {"method": "likelihood ratio", "note": "toy"}
    assert lr.units == {"statistic": "dimensionless", "p_value": "probability"}
    z = Certification.from_test({"z": -2.5, "squeezed": True, "test": "quadrature z-test", "confidence": 0.9}, confidence=0.5)
    assert (z.test, z.statistic, z.certified, z.confidence, z.n_per_delay) == ("quadrature z-test", -2.5, True, 0.9, 0)
    assert math.isnan(z.p_value) and z.extra == {"test": "quadrature z-test"}
    own = Certification.from_test({"statistic": 1.0, "p_value": 0.4, "certified": False, "n_per_delay": 250, "scope": "s"},
                                  test="explicit", confidence=0.68, trace={"n_per_delay": [10, 10]})
    assert (own.test, own.n_per_delay, own.certified, own.confidence, own.scope) == ("explicit", 250, False, 0.68, "s")
    empty = Certification.from_test({}, trace={"other": 1})
    assert math.isnan(empty.statistic) and math.isnan(empty.p_value) and empty.certified is False
    assert empty.test == "" and empty.n_per_delay == 0 and empty.estimate == {} and empty.extra == {}


def test_design_estimate_from_band_converts_and_copies_its_inputs():
    params = {"intensity_wcm2": 1.5e14}
    de = DesignEstimate.from_band("cutoff", np.float64(41), [39, 44], "order", "SFA + clamp", parameters=params,
                                  scope="design")
    params["intensity_wcm2"] = 0.0                                           # the estimate keeps its own copy
    assert (de.quantity, de.value, de.band, de.unit, de.method) == ("cutoff", 41.0, (39.0, 44.0), "order", "SFA + clamp")
    assert type(de.value) is float and all(type(b) is float for b in de.band)
    assert de.parameters == {"intensity_wcm2": 1.5e14} and de.units == {"value": "order"} and de.scope == "design"
    assert DesignEstimate.from_band("x", 1, (0, 2), "", "m").parameters == {}


def test_helicity_spectrum_from_dict_normalizes_keys_and_values():
    out = {"orders": [3.0, 5.0], "yield_photon_counting": {"3": 1, "5": np.float32(0.5)}, "yield_mean_field": {3: 0.9, 5: 0.4},
           "helicity_contrast": {3: 1, 5: -1}, "g2_mixture": {3: 2, 5: 2.5}, "forbidden_orders": [4.0],
           "forbidden_ratio": {"4": {"lower": 0.01, "upper": 0.02}}, "n_samples": 64.0, "scope": "planar current",
           "provenance": PROV, "time_grid": np.linspace(0.0, 1.0, 5), "note": "toy"}
    hs = HelicitySpectrum.from_dict(out)
    assert hs.orders == (3, 5) and hs.forbidden_orders == (4,) and hs.n_samples == 64 and type(hs.n_samples) is int
    assert hs.yield_photon_counting == {3: 1.0, 5: 0.5} and all(type(v) is float for v in hs.yield_photon_counting.values())
    assert hs.helicity_contrast == {3: 1.0, 5: -1.0} and hs.g2_mixture == {3: 2.0, 5: 2.5}
    assert hs.forbidden_ratio == {4: {"lower": 0.01, "upper": 0.02}} and hs.scope == "planar current"
    assert hs.extra == {"note": "toy"}                     # arrays and the known keys stay out of extra
    assert hs.units["helicity_contrast"].startswith("(S+")


def test_chain_response_takes_the_topology_from_the_chain():
    from ultrafastq.media import SSHChain
    grid = np.linspace(0.02, 0.2, 5)
    sq = {"harmonics": [1, 3, 5], "spectrum": [1.0, 0.1, 0.01], "omega": grid, "min_variance": 0.5 - 0.01 * np.arange(5),
          "gap": 0.08, "coupling": 1.0, "scope": "SSH chain"}
    top = ChainResponse.from_squeezing(SSHChain(n_cells=12, v=0.06, w=0.10), sq)
    triv = ChainResponse.from_squeezing(SSHChain(n_cells=12, v=0.10, w=0.06), sq)
    assert (top.winding_number, top.n_edge, top.n_cells) == (1, 2, 12) and (triv.winding_number, triv.n_edge) == (0, 0)
    assert np.array_equal(top.omega_grid, grid) and np.isclose(top.min_variance.min(), 0.46) and top.gap == 0.08
    assert top.coupling == 1.0 and top.scope == "SSH chain" and top.units["min_variance"] == "vacuum = 1/2"


def test_propagation_record_keeps_the_exit_values():
    hist = {"z": [0.0, 1.0, 2.0], "coherence": [1.0, 0.9, 0.8], "purity": [1.0, 0.95, 0.9], "min_variance": [0.5, 0.45, 0.4],
            "mean_transmission": [1.0, 0.9, 0.81], "phase_spread": [0.0, 0.1, 0.25]}
    rec = PropagationRecord.from_propagation({"history": hist, "nodes": np.zeros((4, 2)), "scope": "medium"})
    assert (rec.mean_transmission, rec.phase_spread, rec.n_nodes, rec.scope) == (0.81, 0.25, 4, "medium")
    assert np.array_equal(rec.z, hist["z"]) and np.array_equal(rec.purity, hist["purity"]) and rec.units["phase_spread"] == "rad"


def test_mode_spectrum_takes_the_leading_squeezing_parameter_per_position():
    out = {"z": [0.5, 1.0], "mode_number": [1.8, 1.4], "marginal_width": [3.0, 2.5], "r_k": [[0.5, 0.2, 0.1], [1.0, 0.3]],
           "mode_shape_overlap": [0.99, 0.97], "mode_number_lowgain": 1.9, "broadening": 1.3, "photons": 2e6, "gain": 9.0,
           "bogoliubov_residual": 1e-13, "scope": "BSV source"}
    ms = ModeSpectrum.from_gain_dependent(out)
    assert ms.r_max.tolist() == [0.5, 1.0] and ms.mode_number.tolist() == [1.8, 1.4] and ms.scope == "BSV source"
    assert (ms.mode_number_lowgain, ms.broadening, ms.photons, ms.gain, ms.bogoliubov_residual) == (1.9, 1.3, 2e6, 9.0, 1e-13)


# ------------------------------------------------------------------ save / load
@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("schema", SCHEMAS)
def test_every_schema_round_trips_through_save_and_load(tmp_path, schema, suffix):
    orig = _examples()[schema]
    path = orig.save(str(tmp_path / f"{schema}{suffix}"))
    assert path.endswith(suffix) and os.path.exists(path)
    back = load_result(path)
    _assert_round_trip(orig, back)
    assert back.provenance == PROV                         # the provenance record travels in its own dataset


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_empty_orders_and_a_zero_dimensional_scalar_come_back_typed(tmp_path, suffix):
    g = GaussianResult(mean=np.zeros(2), cov=0.5 * np.eye(2), n_modes=1, orders=(), provenance=PROV)
    back = load_result(g.save(str(tmp_path / f"g{suffix}")))
    assert back.orders == () and type(back.orders) is tuple                  # stored as a JSON list, rebuilt as a tuple
    sp = Spectrum(harmonics=np.array([1.0]), spectrum=np.array([2.0]), ionization_fraction=np.array(0.3), provenance=PROV)
    back = load_result(sp.save(str(tmp_path / f"s{suffix}")))
    assert back.ionization_fraction == 0.3 and type(back.ionization_fraction) is float   # a 0-d dataset of a float field


def _same(a, b) -> bool:
    """Equal values of equal types, arrays by dtype, shape and content, containers element by element."""
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    if isinstance(a, dict):
        return (type(b) is dict and list(a) == list(b) and all(type(k) is type(kb) for k, kb in zip(a, b))
                and all(_same(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)):
        return type(b) is type(a) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(b) is type(a) and (a == b or (a != a and b != b))


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_extra_comes_back_with_its_types(tmp_path, suffix):
    """Arrays (real, complex, boolean, of any shape), complex numbers, tuples and mappings with integer keys inside
    ``extra`` come back as they were stored; NumPy scalars come back as the Python scalars of the same value."""
    extra = {"a": np.arange(3), 7: (1, 2.5), "z": 1 - 2j, "f": np.float32(0.5), "i": np.int64(4), "b": np.bool_(False),
             "s": "text", "n": None, "nested": {1: [np.int16(2)], "amps": np.array([1 + 1j, 2.0])},
             "grid": np.linspace(0.0, 1.0, 6).reshape(2, 3), "flags": np.array([True, False]), "empty": np.zeros((0, 2)),
             "nan": float("nan"), "__tuple__": "a key that looks like a tag"}
    expected = dict(extra, f=0.5, i=4, b=False, nested={1: [2], "amps": np.array([1 + 1j, 2.0])})
    sp = Spectrum(harmonics=np.array([1.0]), spectrum=np.array([1.0]), extra=extra, provenance=PROV)
    back = load_result(sp.save(str(tmp_path / f"extra{suffix}"))).extra
    assert _same(expected, back), back
    assert back["b"] is False and type(back["i"]) is int and type(back["f"]) is float


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_mapping_fields_keep_arrays_numpy_scalars_and_their_keys(tmp_path, suffix):
    """A mapping field keeps what it holds: an array stays an array, a NumPy boolean a boolean (``'False'`` would be
    true), a NumPy integer an integer, string keys strings and integer keys integers."""
    g = GaussianResult(mean=np.zeros(2), cov=0.5 * np.eye(2), n_modes=1, orders=(3,),
                       photon_statistics={3: {"mean": np.float64(0.25), "g2": 3.0}},
                       squeezing={3: {"squeezed": np.bool_(False), "order": np.int64(3), "covariance": 0.5 * np.eye(2),
                                      "component_min_variance": np.full(4, 0.5)}},
                       witness={"violated": np.bool_(True), "value": np.float32(0.5)}, provenance=PROV)
    back = load_result(g.save(str(tmp_path / f"g{suffix}")))
    sq = back.squeezing[3]
    assert sq["squeezed"] is False and sq["order"] == 3 and type(sq["order"]) is int
    assert isinstance(sq["covariance"], np.ndarray) and np.array_equal(sq["covariance"], 0.5 * np.eye(2))
    assert isinstance(sq["component_min_variance"], np.ndarray) and sq["component_min_variance"].shape == (4,)
    assert back.witness == {"violated": True, "value": 0.5} and back.witness["violated"] is True
    assert back.photon_statistics == {3: {"mean": 0.25, "g2": 3.0}}
    de = DesignEstimate(quantity="cutoff", value=np.float64(41.0), unit="order", band=(39.0, 44.5), method="SFA",
                        parameters={"grid": np.array([0.0, 0.5, 1.0]), "1": 2.0, "2": 3.0, "n": np.int32(5)}, provenance=PROV)
    back = load_result(de.save(str(tmp_path / f"d{suffix}")))
    assert list(back.parameters) == ["grid", "1", "2", "n"] and np.array_equal(back.parameters["grid"], [0.0, 0.5, 1.0])
    assert isinstance(back.parameters["grid"], np.ndarray) and back.parameters["n"] == 5 and back.value == 41.0
    c = Certification(test="lr", statistic=np.float64(2.0), p_value=0.01, certified=np.bool_(True), n_per_delay=np.int64(5),
                      provenance=PROV)
    back = load_result(c.save(str(tmp_path / f"c{suffix}")))
    assert back.certified is True and back.n_per_delay == 5 and type(back.n_per_delay) is int and back.statistic == 2.0


def test_a_value_that_is_not_plain_data_is_refused_not_stored_as_its_text(tmp_path):
    sp = Spectrum(harmonics=np.array([1.0]), spectrum=np.array([1.0]), extra={"driver": object()}, provenance=PROV)
    with pytest.raises(TypeError, match="Spectrum.extra\\['driver'\\]"):
        sp.save(str(tmp_path / "bad.npz"))
    de = DesignEstimate(quantity="q", value=1.0, parameters={"when": np.datetime64("2026-01-01")}, provenance=PROV)
    with pytest.raises(TypeError, match="DesignEstimate.parameters"):
        de.save(str(tmp_path / "bad2.npz"))


def test_a_file_with_plain_json_parameters_is_read(tmp_path):
    """A file whose parameters are a plain JSON object (integer keys written as strings) is read: the keys of a field
    declared ``Mapping[int, ...]`` come back as integers, those of a string-keyed field stay strings."""
    path = str(tmp_path / "plain.npz")
    params = {"schema": "HelicitySpectrum", "yield_photon_counting": {"3": 1.0, "5": 0.25}, "n_samples": 8, "scope": "",
              "units": {}, "version": "x", "forbidden_ratio": {"4": {"lower": 0.01}}, "extra": {"note": "toy"}}
    np.savez(path, **{"entry__data__orders": np.array([3, 5]), "entry__instrument__parameters_json": np.asarray(json.dumps(params)),
                      "entry__provenance__record_json": np.asarray(json.dumps(PROV))}, __attrs__=np.asarray("{}"))
    back = load_result(path)
    assert back.orders == (3, 5) and back.yield_photon_counting == {3: 1.0, 5: 0.25} and back.forbidden_ratio == {4: {"lower": 0.01}}
    assert back.extra == {"note": "toy"} and back.provenance == PROV


def test_the_hdf5_file_has_the_nexus_layout(tmp_path):
    pytest.importorskip("h5py")
    sp = _examples()["Spectrum"]
    path = sp.save(str(tmp_path / "spectrum.h5"))
    assert h5py.is_hdf5(path)
    with h5py.File(path, "r") as f:
        assert f["entry"].attrs["NX_class"] == "NXentry" and f["entry"].attrs["definition"] == "ultrafastq:Spectrum"
        assert f["entry/data"].attrs["NX_class"] == "NXdata" and f["entry/data"].attrs["unit_harmonics"] == "order"
        assert np.array_equal(f["entry/data/harmonics"][()], sp.harmonics)
        assert np.array_equal(f["entry/data/amplitude"][()], sp.amplitude)
        params = json.loads(f["entry/instrument/parameters_json"][()].decode())
        assert params["schema"] == "Spectrum" and params["mode"] == "ensemble" and params["extra"] == {"cutoff": 31, "E0": 0.05}
        assert "harmonics" not in params and "provenance" not in params            # arrays and provenance live apart
        assert json.loads(f["entry/provenance/record_json"][()].decode()) == PROV


def test_an_hdf5_request_without_h5py_writes_npz(tmp_path, monkeypatch):
    monkeypatch.setattr(serialization, "_have_h5py", lambda: False)
    de = _examples()["DesignEstimate"]
    path = de.save(str(tmp_path / "estimate.h5"))
    assert path == str(tmp_path / "estimate.npz") and os.path.exists(path)
    attrs = json.loads(str(np.load(path)["__attrs__"]))
    assert attrs["entry"]["definition"] == "ultrafastq:DesignEstimate" and attrs["entry/data"]["unit_value"] == "order"
    _assert_round_trip(de, load_result(path))


def test_a_new_schema_registers_itself_and_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_SCHEMAS", dict(R._SCHEMAS))                     # leave the real registry untouched

    @dataclasses.dataclass(frozen=True)
    class ProbeTrace(Result):
        t: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))
        label: str = ""
        peak: float = 0.0

    assert R._SCHEMAS["ProbeTrace"] is ProbeTrace
    tr = ProbeTrace(t=np.linspace(0.0, 1.0, 4), label="probe", peak=2.5, units={"t": "fs"}, provenance=PROV)
    _assert_round_trip(tr, load_result(tr.save(str(tmp_path / "trace.npz"))))


def test_save_returns_the_path_it_wrote(tmp_path):
    de = _examples()["DesignEstimate"]
    path = de.save(str(tmp_path / "estimate"))
    assert os.path.exists(path)
    assert load_result(path).band == (39.0, 44.5)


def test_forbidden_orders_come_back_as_a_tuple(tmp_path):
    hs = HelicitySpectrum(orders=(3, 5), forbidden_orders=(2, 4), provenance=PROV)
    back = load_result(hs.save(str(tmp_path / "helicity.npz")))
    assert back.orders == (3, 5)
    assert isinstance(back.forbidden_orders, tuple) and back.forbidden_orders == (2, 4)
