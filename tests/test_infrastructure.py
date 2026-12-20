"""Infrastructure — kernels, parallel ensembles, cache,
plugins, recipes/provenance, serialization, gallery and dashboard."""

import json
import os
import tempfile

import numpy as np
import pytest

from ultrafastq.benchmarks import reproduction_gallery, residual_dashboard, run_validation_suite
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.media import GasJet
from ultrafastq.parallel import cached, configure_cache, parallel_map
from ultrafastq.plugins import (
    check_plugin,
    discover_entry_points,
    get_plugin,
    register_builtin_plugins,
    register_plugin,
)
from ultrafastq.recipes import canonical_json, provenance_record, recipe_hash, run_recipe
from ultrafastq.semiclassical import sfa_dipole_response
from ultrafastq.serialization import load_state, read_provenance, save_result, save_state
from ultrafastq.su11_interferometer import qfi_autodiff, su11_state
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.0e14)
RECIPE = {"driver": {"type": "BSVDriver", "args": {"n_modes": 1}}, "medium": {"type": "GasJet", "args": {"Ip": 0.5}},
          "intensity_wcm2": 1e14, "wavelength_nm": 800, "mode": "intensity", "n_samples": 6,
          "response": {"n_cycles": 4, "pts_per_cycle": 80}}


class TestPerformance:
    def test_kernels_agree_and_backend_selection(self):
        a = sfa_dipole_response(E0, W, 0.5, n_cycles=4, pts_per_cycle=80, kernel_backend="loop")
        b = sfa_dipole_response(E0, W, 0.5, n_cycles=4, pts_per_cycle=80, kernel_backend="blocked")
        assert np.allclose(a["dipole"], b["dipole"], rtol=1e-10, atol=1e-14 * np.max(np.abs(a["dipole"])))
        from ultrafastq.semiclassical.sfa import _HAVE_NUMBA
        if not _HAVE_NUMBA:
            with pytest.raises(RuntimeError):
                sfa_dipole_response(E0, W, 0.5, n_cycles=4, pts_per_cycle=80, kernel_backend="numba")

    def test_parallel_map_and_ensemble_identity(self):
        assert parallel_map(lambda x: x**2, [1, 2, 3], n_jobs=1) == [1, 4, 9]
        assert parallel_map(lambda x: x**2, [1, 2, 3], n_jobs=2) == [1, 4, 9]
        a = run_experiment(BSVDriver(1), GasJet(0.5), E0, W, n_samples=4, n_cycles=4, pts_per_cycle=80, n_jobs=1)
        b = run_experiment(BSVDriver(1), GasJet(0.5), E0, W, n_samples=4, n_cycles=4, pts_per_cycle=80, n_jobs=2)
        assert np.allclose(a["spectrum"], b["spectrum"])

    def test_cache_and_autodiff_fallback(self):
        calls = {"n": 0}

        @cached
        def f(x, arr):
            calls["n"] += 1
            return {"y": np.asarray(x) * arr}
        configure_cache(True)
        try:
            f(2.0, np.ones(3))
            f(2.0, np.ones(3))
            f(3.0, np.ones(3))
            assert calls["n"] == 2
        finally:
            configure_cache(False)
        f(2.0, np.ones(3))
        assert calls["n"] == 3
        out = qfi_autodiff(lambda p: su11_state(0.8, p), 0.3)
        assert out["qfi"] > 0 and "backend" in out

    def test_distinct_calls_have_distinct_cache_keys(self):
        """Arguments enter the key with their types and lengths: (1, 23) and (12, 3), ([1, 2], [3]) and ([1], [2, 3]),
        1 and 1.0 and "1" and True, a list and a tuple, positional and keyword values are different calls."""
        from ultrafastq.parallel import _hash_args
        calls = [((1, 23), {}), ((12, 3), {}), (([1, 2], [3]), {}), (([1], [2, 3]), {}), ((1,), {}), ((1.0,), {}), (("1",), {}),
                 ((True,), {}), (([1, 2],), {}), (((1, 2),), {}), ((), {"a": 1}), ((), {"a": 1.0}), (("a", 1), {}),
                 ((np.arange(4),), {}), ((np.arange(4.0),), {}), ((np.arange(4).reshape(2, 2),), {}), ((None,), {}), ((), {}),
                 (({"a": 1, "b": 2},), {}), (({"a": 12, "b": None},), {}), ((np.sin,), {}), ((np.cos,), {})]
        keys = [_hash_args("f", a, k) for a, k in calls]
        assert len(set(keys)) == len(keys)
        assert _hash_args("f", (1, 23), {}) == keys[0] and _hash_args("g", (1, 23), {}) != keys[0]
        assert _hash_args("f", ({"b": 2, "a": 1},), {}) == keys[18]                      # a mapping in any order

        seen = []

        @cached
        def grid_size(nx, ny):
            seen.append((nx, ny))
            return {"n": nx * ny}
        configure_cache(True)
        try:
            assert grid_size(1, 23)["n"] == 23 and grid_size(12, 3)["n"] == 36 and grid_size(1, 23)["n"] == 23
            assert seen == [(1, 23), (12, 3)]
        finally:
            configure_cache(False)

    def test_a_call_with_a_function_argument_is_computed_not_served_from_another_call(self):
        """A lambda has no stable key (its repr is an address the interpreter reuses), so the call runs every time and
        is counted as uncached; an object enters the key with its class and all of its attributes."""
        from ultrafastq.parallel import _hash_args, _NoStableKey

        @cached
        def peak(field):
            return {"peak": float(np.max(np.abs(field(np.linspace(0.0, 1.0, 11)))))}
        cache = configure_cache(True)
        try:
            peaks = [peak(lambda t, e0=e0: e0 * t)["peak"] for e0 in (1.0, 2.0, 3.0)]
            assert peaks == [1.0, 2.0, 3.0] and cache.uncached == 3 and cache.hits == 0
        finally:
            configure_cache(False)
        with pytest.raises(_NoStableKey):
            _hash_args("f", (lambda t: t,), {})
        with pytest.raises(_NoStableKey):
            _hash_args("f", (np.random.default_rng(0),), {})
        assert _hash_args("f", (GasJet(0.5),), {}) == _hash_args("f", (GasJet(0.5),), {})
        assert _hash_args("f", (GasJet(0.5),), {}) != _hash_args("f", (GasJet(0.579),), {})
        assert _hash_args("f", (BSVDriver(1),), {}) != _hash_args("f", (BSVDriver(2),), {})


class TestPlugins:
    def test_protocols_registry_and_entry_points(self):
        assert check_plugin(BSVDriver(1), "driver")["satisfies"] and check_plugin(GasJet(0.5), "medium")["satisfies"]
        assert not check_plugin(object(), "medium")["satisfies"]
        reg = register_builtin_plugins()
        assert "GasJet" in reg["medium"] and "CoherentDriver" in reg["driver"]

        class Obj:
            def evaluate(self, result):
                return float(result["spectrum"].max())
        register_plugin("objective", "peak", Obj())
        assert get_plugin("objective", "peak").evaluate({"spectrum": np.array([1.0, 3.0])}) == 3.0
        with pytest.raises(TypeError):
            register_plugin("detector", "bad", object())
        assert isinstance(discover_entry_points(), dict)


class TestRecipesAndSerialization:
    def test_recipe_hash_provenance_and_run(self):
        h1 = recipe_hash(RECIPE)
        h2 = recipe_hash(json.loads(canonical_json(RECIPE)))
        assert h1 == h2 and len(h1) == 64
        assert recipe_hash({**RECIPE, "n_samples": 7}) != h1
        prov = provenance_record(RECIPE)
        assert prov["recipe_hash"] == h1 and prov["library"] == "ultrafastq" and "numpy" in prov
        out = run_recipe(RECIPE)
        assert out["provenance"]["recipe_hash"] == h1 and out["spectrum"].max() > 0

    def test_yaml_numbers_are_read_as_numbers(self, tmp_path):
        """1.5e14 in a YAML recipe is a float (PyYAML's YAML 1.1 rules read it as a string), so the YAML and the
        dictionary recipe hash alike."""
        pytest.importorskip("yaml")
        from ultrafastq.recipes import load_recipe
        (tmp_path / "r.yaml").write_text("driver: {type: BSVDriver, args: {n_modes: 1}}\nmedium: {type: GasJet, args: {Ip: 0.5}}\n"
                                         "intensity_wcm2: 1.5e14\nwavelength_nm: 800\nmode: intensity\nn_samples: 3\n")
        y = load_recipe(str(tmp_path / "r.yaml"))
        assert isinstance(y["intensity_wcm2"], float) and y["intensity_wcm2"] == 1.5e14
        same = {"driver": {"type": "BSVDriver", "args": {"n_modes": 1}}, "medium": {"type": "GasJet", "args": {"Ip": 0.5}},
                "intensity_wcm2": 1.5e14, "wavelength_nm": 800, "mode": "intensity", "n_samples": 3}
        assert recipe_hash(y) == recipe_hash(same)
        (tmp_path / "q.yaml").write_text('a: "1.5e14"\nb: 1e3\nc: 800\nd: -2.5E-3\n')
        assert load_recipe(str(tmp_path / "q.yaml")) == {"a": "1.5e14", "b": 1000.0, "c": 800, "d": -0.0025}

    def test_a_recipe_builds_a_registered_class_and_refuses_an_instance(self):
        from ultrafastq.plugins import _REGISTRY
        register_plugin("medium", "test_instance_gasjet", GasJet(0.5))
        try:
            with pytest.raises(TypeError, match="registered as an instance"):
                run_recipe({**RECIPE, "medium": {"type": "test_instance_gasjet"}})
        finally:
            del _REGISTRY["medium"]["test_instance_gasjet"]

    def test_state_and_result_files(self):
        st = MultimodeGaussianState.vacuum(2).displace([1.0, 0.5j])
        out = run_recipe(RECIPE)
        with tempfile.TemporaryDirectory() as td:
            p = save_state(st, os.path.join(td, "s.h5"), out["provenance"])
            back = load_state(p)
            assert np.allclose(back.cov, st.cov) and np.allclose(back.mean, st.mean)
            assert read_provenance(p)["recipe_hash"] == out["provenance"]["recipe_hash"]
            q = save_result(out, os.path.join(td, "r.h5"))
            assert os.path.exists(q)


class TestGalleryAndDashboard:
    def test_gallery_and_dashboard(self):
        with tempfile.TemporaryDirectory() as td:
            paths = reproduction_gallery(td, keys=["constant1999"])
            assert len(paths) == 1 and open(paths[0]).read().startswith('"""')
            res = run_validation_suite(keys=["constant1999", "lewenstein2021"])["results"]
            h = os.path.join(td, "hist.json")
            d1 = residual_dashboard(res, h, fmt="markdown")
            d2 = residual_dashboard(res, h)
            assert d1["n_passed"] == d1["n_checks"] > 0 and d2["regressions"] == [] and "| check |" in d1["table"]
            assert len(json.load(open(h))) == 2


def test_lint_gate_is_clean():
    """The blocking ``ruff check src tests`` step of the CI workflow passes under the
    repository's own configuration (skipped when ruff is not installed)."""
    import os
    import subprocess
    import sys

    import pytest
    pytest.importorskip("ruff")
    root = os.path.join(os.path.dirname(__file__), "..")
    p = subprocess.run([sys.executable, "-m", "ruff", "check", "src", "tests"], cwd=root, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-2000:]


def test_anchor_map_is_generated_and_complete():
    """Every entry of the reference map carries at least one verified journal reference, and docs/anchor_map.md
    is the rendered form of the registry."""
    import os

    from ultrafastq.benchmarks import ANCHOR_REFERENCES, anchor_map
    assert all(len(v) >= 1 and all("(" in r and ")" in r for r in v) for v in ANCHOR_REFERENCES.values())
    assert sum(len(v) for v in ANCHOR_REFERENCES.values()) >= 50
    path = os.path.join(os.path.dirname(__file__), "..", "docs", "anchor_map.md")
    assert os.path.exists(path) and open(path).read().strip() == anchor_map().strip()
