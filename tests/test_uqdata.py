"""The uqdata 1.0 data standard."""
import copy
import json

import numpy as np
import pytest

from ultrafastq.benchmarks import get_benchmark
from ultrafastq.expdata import uqdata as U


@pytest.fixture(scope="module")
def converted():
    doi = (lambda k: get_benchmark(k).doi)          # noqa: E731  the DOI of the library's record
    return {"heimerl2024": U.from_heimerl_moments(doi=doi("heimerl2024")), "spasibko2017": U.from_spasibko_table(doi=doi("spasibko2017")),
            "rasputnyi2024": U.from_rasputnyi_source_data(doi=doi("rasputnyi2024"))}


def test_converted_datasets_conform_and_round_trip(converted, tmp_path):
    for key, ds in converted.items():
        assert U.validate(ds) == [], key
        for fmt, path in (("dir", tmp_path / key), ("hdf5", tmp_path / f"{key}.h5")):
            back = U.read_dataset(U.write_dataset(ds, path, fmt=fmt))
            assert back.content_hash() == ds.content_hash() and set(back.data) == set(ds.data)


def test_converters_reproduce_the_sources(converted):
    rows = json.loads((U._DATA / "heimerl2024_moments.json").read_text())["rows"]
    bsv = [r for r in rows if r["kind"] == "bsv"]
    h = converted["heimerl2024"]
    assert np.array_equal(h.data["bsv_fano"].values, [r["var_over_mean"] for r in bsv])
    assert np.array_equal(h.data["bsv_mean_electrons"].axes["pulse_energy"]["values"], [r["E_p_nJ"] for r in bsv])
    s = converted["spasibko2017"].data["enhancement"]
    assert list(s.axes["harmonic_order"]["values"]) == [2.0, 3.0, 4.0] and np.allclose(s.values, [2.86, 13.6, 71.0])
    r = converted["rasputnyi2024"]
    assert len(r.data) == 8 and all(ob.axes["peak_intensity"]["unit"] == "TW/cm^2" for ob in r.data.values())
    assert r.licence["redistribution"] == "full" and h.licence["redistribution"] == "moments only"


def test_schema_and_licence_violations_are_caught(converted):
    ds = copy.deepcopy(converted["heimerl2024"])
    ds.detector = {"model": "ideal"}
    ds.licence = {"licence": "x", "redistribution": "moments only"}
    ds.data["bsv_fano"].kind = "histogram"
    ds.data["bsv_fano"].counting = ds.data["bsv_fano"].counting[:-1]
    ds.experiment["schema_version"] = "0.9"
    errs = " | ".join(U.validate(ds))
    for part in ("schema_version", "'ideal' needs a reason", "how_to_obtain", "forbids raw or histogram", "counting has shape"):
        assert part in errs, part
    with pytest.raises(ValueError):
        U.write_dataset(ds, "/tmp/never_written")


def test_altered_files_are_refused(converted, tmp_path):
    path = U.write_dataset(converted["spasibko2017"], tmp_path / "s")
    f = path / "data" / "enhancement.json"
    d = json.loads(f.read_text())
    d["values"][0] = 3.0
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="changed since the manifest"):
        U.read_dataset(path)


def test_digitization_uncertainty(tmp_path):
    rep = np.array([[1.0, 2.0, 3.0], [1.2, 2.0, 2.9], [0.8, 2.1, 3.1]])
    assert np.allclose(U.digitization_uncertainty(rep), rep.std(axis=0, ddof=1))
    ticks_px, ticks_v = np.array([0.0, 100.0, 200.0, 300.0]), np.array([0.0, 1.0, 2.0, 3.0])
    assert np.allclose(U.axis_calibration_uncertainty(ticks_px, ticks_v, [50.0, 150.0]), 0.0, atol=1e-12)
    noisy = ticks_v + np.array([0.01, -0.02, 0.015, -0.005])
    assert np.all(U.axis_calibration_uncertainty(ticks_px, noisy, [50.0]) > 0)
    csv = tmp_path / "c.csv"
    csv.write_text("x,y\n1,10\n2,20\n3,30\n")
    with pytest.raises(ValueError, match="digitization uncertainty"):
        U.from_digitized_csv(csv, "t", {"key": "t", "citation": "t"}, x_unit="", y_unit="")
    d = U.from_digitized_csv(csv, "t", {"key": "t", "citation": "t"}, x_unit="s", y_unit="m", repeats=[[10, 20, 30], [10.5, 19.5, 30.2]])
    assert U.validate(d) == [] and d.data["curve"].kind == "digitized"
