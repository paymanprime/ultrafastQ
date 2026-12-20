"""One parallel map, batched responses of the gas jet and the 1D TDSE atom (each shot equal to its single response bit
for bit), and the tracked kernels with their baselines."""
import json
from pathlib import Path

import numpy as np
import pytest

from ultrafastq import parallel
from ultrafastq.benchmarks import performance as PF
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet, TDSEAtom1D
from ultrafastq.semiclassical import sfa

ROOT = Path(__file__).resolve().parents[1]
W = 0.057


def _square(x):
    return x * x


def _draw(x, rng):
    return float(x + rng.standard_normal())


def test_the_parallel_map_gives_the_items_in_order_on_every_backend():
    items = list(range(7))
    want = [x * x for x in items]
    for backend in ("serial", "threads", "processes", "joblib", "dask"):
        if backend in ("joblib", "dask"):
            pytest.importorskip(backend)
        assert parallel.map(_square, items, jobs=2, backend=backend) == want, backend
    assert parallel.parallel_map(lambda x: x * x, items, n_jobs=2) == want          # a closure: joblib, or the loop
    with pytest.raises(ValueError):
        parallel.map(_square, items, jobs=2, backend="mpi")


def test_seeded_items_do_not_depend_on_the_backend_or_the_jobs():
    a = parallel.map(_draw, range(6), jobs=1, seed=11)
    assert parallel.map(_draw, range(6), jobs=2, backend="processes", seed=11) == a
    assert parallel.map(_draw, range(6), jobs=3, backend="threads", seed=11) == a
    assert a != parallel.map(_draw, range(6), jobs=1, seed=12)


def _same(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all((a[k] is None and b[k] is None) or np.array_equal(np.asarray(a[k]), np.asarray(b[k]))
                                    for k in a)


@pytest.mark.parametrize("kw", [dict(depletion=True), dict(depletion=False, harmonic_max=30.0),
                                dict(depletion=True, excursion_max=1.0), dict(depletion=True, rate_model="ppt_exact", cep=0.4)])
def test_a_batched_sfa_shot_equals_the_single_shot_bit_for_bit(kw):
    E0s = [0.035, 0.05, 0.062]
    single = [sfa.sfa_dipole_response(e, W, 0.5, n_cycles=3, pts_per_cycle=90, **kw) for e in E0s]
    batch = sfa.sfa_dipole_response_batch(E0s, W, 0.5, n_cycles=3, pts_per_cycle=90, **kw)
    assert all(_same(a, b) for a, b in zip(single, batch))


def test_the_gas_jet_answers_an_ensemble_in_one_batch_equal_to_its_nodes_one_by_one():
    g = GasJet(0.5)

    class OneByOne:                                         # the same medium without a batch
        def __init__(self, m):
            self.m = m

        def __getattr__(self, name):
            if name == "response_batch":
                raise AttributeError(name)
            return getattr(self.m, name)

    kw = dict(n_samples=6, mode="intensity", n_cycles=3, pts_per_cycle=90)
    a = run_experiment(BSVDriver(1), g, 0.05, W, **kw)
    b = run_experiment(BSVDriver(1), OneByOne(g), 0.05, W, **kw)
    assert np.array_equal(a["spectrum"], b["spectrum"]) and a["ionization_fraction"] == b["ionization_fraction"]


def test_a_batched_tdse1d_shot_equals_the_single_shot_bit_for_bit():
    atom = TDSEAtom1D(x_max=50.0, n_x=128, dt=0.1)
    E0s = [0.03, 0.05]
    single = [atom.response(e, W, n_cycles=1, pts_per_cycle=30) for e in E0s]
    batch = atom.response_batch(E0s, W, n_cycles=1, pts_per_cycle=30)
    assert all(_same(a, b) for a, b in zip(single, batch))
    assert TDSEAtom1D.batch_parallel is False and getattr(GasJet(0.5), "batch_parallel", True) is True


def test_a_slowdown_above_twenty_percent_is_a_regression():
    base = {"machine": {"processor": "x", "cpus": 2, "numba_threads": 2}, "quick": False,
            "kernels": {"a": {"seconds": 1.0}, "b": {"seconds": 2.0}}}
    now = json.loads(json.dumps(base))
    now["kernels"]["a"]["seconds"] = 1.3
    now["kernels"]["b"]["seconds"] = 2.1
    c = PF.compare_to_baseline(now, base)
    assert c["comparable"] and c["regressions"] == ["a"] and c["kernels"]["b"]["ratio"] == 1.05
    now["machine"]["cpus"] = 64
    assert PF.compare_to_baseline(now, base)["regressions"] == []


def test_the_stored_baselines_and_the_measured_section_of_the_documentation():
    m = json.loads((ROOT / PF.BASELINES).read_text())
    assert {"sfa_shot", "sfa_ensemble_loop", "sfa_ensemble_batch", "ensemble_layer", "tdse1d_ensemble_batch",
            "pmap_processes", "gaussian_core"} <= set(m["kernels"]) and m["machine"]["cpus"] >= 1
    doc = (ROOT / "docs/performance.md").read_text()
    assert PF.performance_section(m) in doc, "regenerate: ultrafastq perf update"

