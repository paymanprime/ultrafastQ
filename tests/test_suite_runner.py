"""The runner of the validation suite (ultrafastq.benchmarks.runner): records computed in fresh processes with what they
depend on, reused while current, tiers; the stored suite record by record."""
import json
import os
import textwrap
import time
from pathlib import Path

import pytest

from ultrafastq import reproduce as RP
from ultrafastq.benchmarks import runner as R
from ultrafastq.benchmarks.validation import _VALIDATORS
from ultrafastq.cli import main

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------------------------- a synthetic library
FILES = {
    "uqsynth/__init__.py": "",
    "uqsynth/core.py": '''
        """Code of the synthetic library."""
        import numpy as np

        SCALE = 2.0


        def f(x):
            """Scaled."""
            return SCALE * x


        def g(x):
            return x + 1


        def unused():
            return 0


        class K:
            def value(self):
                return 3
        ''',
    "uqsynth/consts.py": "C = 5\n",
    "uqsynth/data.py": '''
        _REG = {}


        def _register(key, value):
            _REG[key] = value


        def get(key):
            return _REG[key]


        _register("a", {"v": 1.0})
        _register("b", {"v": 2.0})
        ''',
    "uqsynth/records.py": '''
        import dataclasses
        import json
        import os

        from . import core
        from .consts import C
        from .data import get

        HERE = os.path.dirname(__file__)


        @dataclasses.dataclass
        class R:
            benchmark: str
            check: str
            computed: float
            passed: bool = True


        def _rec_a():
            v = get("a")["v"]
            with open(os.path.join(HERE, "a.json")) as fh:
                extra = json.load(fh)["x"]
            return [R("rec_a", "f", core.f(v) + extra)]


        def _rec_b():
            return [R("rec_b", "g", core.g(1.0))]


        def _rec_c():
            return [R("rec_c", "c", float(C))]


        def _rec_k():
            return [R("rec_k", "k", float(core.K().value()))]


        def _rec_o():
            try:
                import uqsynth_optional  # noqa: F401
                v = 1.0
            except ImportError:
                v = 0.0
            return [R("rec_o", "o", v)]


        VALIDATORS = {"rec_a": _rec_a, "rec_b": _rec_b, "rec_c": _rec_c, "rec_k": _rec_k, "rec_o": _rec_o}
        ''',
    "uqsynth/a.json": '{"x": 0.5}\n',
    "uqsynth/listing.py": '''
        import dataclasses
        import json
        from pathlib import Path

        HERE = Path(__file__).parent


        @dataclasses.dataclass
        class R:
            benchmark: str
            check: str
            computed: float
            passed: bool = True


        def _rec_l():
            return [R("rec_l", "sum", float(sum(json.loads(p.read_text())["v"] for p in sorted((HERE / "reg").glob("*.json")))))]


        def _rec_n():
            return [R("rec_n", "n", 1.0)]


        def _rec_t():
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                sub = Path(d) / "docs" / "runs" / "rmt"
                sub.mkdir(parents=True)
                (sub / "out.txt").write_text("2.0")
                v = float((sub / "out.txt").read_text())
            return [R("rec_t", "t", v)]


        VALIDATORS = {"rec_l": _rec_l, "rec_n": _rec_n, "rec_t": _rec_t}
        ''',
    "uqsynth/reg/x.json": '{"v": 1.5}\n',
}


@pytest.fixture()
def synth(tmp_path, monkeypatch):
    for name, text in FILES.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text).lstrip("\n"))
    monkeypatch.syspath_prepend(str(tmp_path))
    cfg = {"validators": "uqsynth.records:VALIDATORS", "prefix": "uqsynth", "root": str(tmp_path), "paths": [str(tmp_path)],
           "keyed": {"uqsynth.data:_REG": ("uqsynth.data:get", "key", ("_register",))}, "meta": False, "preload": False}
    return tmp_path, cfg


def _edit(path: Path, old: str, new: str) -> None:
    s = path.read_text()
    assert old in s
    path.write_text(s.replace(old, new))
    t = time.time() + 5                                     # a later modification time for the bytecode caches
    os.utime(path, (t, t))


def test_records_carry_the_definitions_entries_files_and_packages_they_used(synth):
    tmp, cfg = synth
    e = R.compute_records(["rec_a", "rec_b", "rec_c", "rec_k", "rec_o"], jobs=2, cfg=cfg)
    deps = {k: {(d[0], d[1]) for d in v["deps"]} for k, v in e.items()}
    assert ("def", "uqsynth.core:f") in deps["rec_a"] and ("def", "uqsynth.core:SCALE") in deps["rec_a"]
    assert ("def", "uqsynth.core:g") not in deps["rec_a"] and ("def", "uqsynth.core:unused") not in deps["rec_a"]
    assert ("entry", "uqsynth.data:_REG[a]") in deps["rec_a"] and ("entry", "uqsynth.data:_REG[b]") not in deps["rec_a"]
    assert ("data", "uqsynth/a.json") in deps["rec_a"] and ("def", "uqsynth.records:_rec_a") in deps["rec_a"]
    assert ("def", "uqsynth.core:g") in deps["rec_b"] and ("def", "uqsynth.records:_rec_a") not in deps["rec_b"]
    assert ("def", "uqsynth.consts:C") in deps["rec_c"]                       # an imported constant, followed
    assert ("def", "uqsynth.core:K") in deps["rec_k"]
    assert ("absent", "uqsynth_optional") in deps["rec_o"] and ("package", "numpy") not in deps["rec_c"]
    assert ("def", "uqsynth.data:<module-level>") not in deps["rec_a"]       # registrations are entries, by key
    assert e["rec_a"]["results"] == [["rec_a", "f", 2.5, True]] and e["rec_a"]["seconds"] >= 0
    assert all(d[2] is not None for v in e.values() for d in v["deps"])
    assert R.stale_records(e, cfg=cfg) == {}


def test_a_listed_directory_is_a_dependency(synth):
    """A record that lists a directory (a registry of files) depends on its listing, so a file added there makes it
    stale; the listings of the import system (packages, sys.path) are no dependencies."""
    tmp, cfg = synth
    cfg = dict(cfg, validators="uqsynth.listing:VALIDATORS")
    e = R.compute_records(["rec_l", "rec_n"], jobs=1, cfg=cfg)
    deps = {k: {(d[0], d[1]) for d in v["deps"]} for k, v in e.items()}
    assert {d[1] for d in deps["rec_l"] if d[0] == "listing"} == {"uqsynth/reg"} and ("data", "uqsynth/reg/x.json") in deps["rec_l"]
    assert not any(d[0] == "listing" for d in deps["rec_n"])
    assert e["rec_l"]["results"] == [["rec_l", "sum", 1.5, True]] and R.stale_records(e, cfg=cfg) == {}
    (tmp / "uqsynth/reg/y.json").write_text('{"v": 2.0}\n')
    assert R.stale_records(e, cfg=cfg) == {"rec_l": [["listing", "uqsynth/reg", "changed"]]}
    (tmp / "uqsynth/reg/y.json").unlink()
    assert R.stale_records(e, cfg=cfg) == {}


def test_a_temporary_tree_is_no_dependency(synth, monkeypatch):
    """A record that writes and reads a temporary directory depends on none of it, also when the working directory is
    the checkout: shutil.rmtree opens the subdirectories it removes by name relative to a directory descriptor, and the
    audit hook resolved those names against the working directory."""
    tmp, cfg = synth
    monkeypatch.chdir(tmp)
    cfg = dict(cfg, validators="uqsynth.listing:VALIDATORS")
    e = R.compute_records(["rec_t"], jobs=1, cfg=cfg)
    assert e["rec_t"]["results"] == [["rec_t", "t", 2.0, True]]
    assert not any(d[0] in ("data", "listing") for d in e["rec_t"]["deps"])
    assert R.stale_records(e, cfg=cfg) == {}


def test_the_pools_leave_the_thread_variables_of_the_caller_as_they_were(synth, monkeypatch):
    tmp, cfg = synth
    for v in R._THREAD_VARIABLES:                            # numba refuses another value once its threads run
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    e = R.compute_records(["rec_a"], jobs=1, cfg=cfg)
    assert e["rec_a"]["results"] == [["rec_a", "f", 2.5, True]]
    assert {v: os.environ.get(v) for v in R._THREAD_VARIABLES} == {"OPENBLAS_NUM_THREADS": None, "OMP_NUM_THREADS": "3",
                                                                   "MKL_NUM_THREADS": None, "NUMBA_NUM_THREADS": None}


def test_a_change_makes_stale_exactly_the_records_that_used_it(synth):
    tmp, cfg = synth
    e = R.compute_records(["rec_a", "rec_b", "rec_c", "rec_k", "rec_o"], jobs=2, cfg=cfg)
    core = tmp / "uqsynth/core.py"
    _edit(core, '"""Scaled."""', '"""Scaled by the module constant."""  # a docstring and a comment')
    _edit(core, "def unused():\n    return 0", "def unused():\n    return 10")
    assert R.stale_records(e, cfg=cfg) == {}                                  # docstrings, comments, unused code
    _edit(core, "return x + 1", "return x + 2")
    assert set(R.stale_records(e, cfg=cfg)) == {"rec_b"}
    _edit(tmp / "uqsynth/consts.py", "C = 5", "C = 55")
    assert set(R.stale_records(e, cfg=cfg)) == {"rec_b", "rec_c"}
    _edit(tmp / "uqsynth/data.py", '_register("b", {"v": 2.0})', '_register("b", {"v": 2.25})')
    assert set(R.stale_records(e, cfg=cfg)) == {"rec_b", "rec_c"}             # an entry rec_a did not read
    _edit(tmp / "uqsynth/a.json", "0.5", "0.75")
    st = R.stale_records(e, cfg=cfg)
    assert set(st) == {"rec_a", "rec_b", "rec_c"} and ["data", "uqsynth/a.json", "changed"] in st["rec_a"]
    (tmp / "uqsynth_optional.py").write_text("X = 1\n")                     # an optional package appears
    assert "rec_o" in R.stale_records(e, cfg=cfg) and "rec_o" not in R.stale_records(e, environment_counts=False, cfg=cfg)
    assert R.environment_differences(e) == {"rec_o": [["uqsynth_optional", "absent", "present"]]}


def test_run_suite_reuses_current_records_and_computes_the_others(synth):
    tmp, cfg = synth
    cache = tmp / "cache"
    s = R.run_suite(jobs=2, cache=cache, stored=False, cfg=cfg)
    assert s["runtime"]["computed"] == ["rec_a", "rec_b", "rec_c", "rec_k", "rec_o"] and len(s["results"]) == 5
    assert len(list(cache.glob("*.json"))) == 5
    s = R.run_suite(jobs=2, cache=cache, stored=False, cfg=cfg)
    assert s["runtime"]["computed"] == [] and len(s["runtime"]["reused"]) == 5
    _edit(tmp / "uqsynth/core.py", "SCALE = 2.0", "SCALE = 3.00")
    s = R.run_suite(jobs=2, cache=cache, stored=False, cfg=cfg)
    assert s["runtime"]["computed"] == ["rec_a"] and s["results"][0]["computed"] == 3.5
    assert s["runtime"]["stale"]["rec_a"] == [["def", "uqsynth.core:SCALE", "changed"]]
    assert R.run_suite(["rec_b"], jobs=1, cache=cache, stored=False, force=["rec_b"], cfg=cfg)["runtime"]["computed"] == ["rec_b"]


def test_the_stored_form_round_trips(synth, tmp_path):
    _, cfg = synth
    e = R.compute_records(["rec_a", "rec_c"], cfg=cfg)
    p = R.write_stored(e, ["rec_a", "rec_c"], tmp_path / "suite.json")
    text = p.read_text()
    assert text.count("\n") > 8 and json.loads(text)["format"] == R.SUITE_FORMAT
    back = R.load_stored(p)
    for k in e:
        assert {kk: v for kk, v in back[k].items() if kk != "environment"} == {kk: v for kk, v in e[k].items() if kk != "environment"}
    assert R.pack(back, ["rec_a", "rec_c"]) == json.loads(text)


def test_canonical_values_ignore_order_and_addresses():
    import numpy as np
    a = {"x": [1, 2.5, None], "s": {"b", "a"}, "arr": np.arange(4.0), "f": len}
    b = {"f": len, "arr": np.arange(4.0), "s": {"a", "b"}, "x": [1, 2.5, None]}
    assert R._value_digest(a) == R._value_digest(b)
    assert R._value_digest([1, 2]) != R._value_digest([2, 1]) and R._value_digest(1.0) != R._value_digest(1)
    assert R._value_digest(np.arange(4.0)) != R._value_digest(np.arange(4))


# ---------------------------------------------------------------------------------------------- the library itself
@pytest.fixture(scope="module")
def stored():
    return RP.load_stored_suite(ROOT)


def test_the_stored_suite_is_current_record_by_record(stored):
    st = stored["stored"]
    assert st["current"], f"store the suite of this checkout (`ultrafastq reproduce suite`): {RP._stale_text(st)}"
    assert st["records"] == len(_VALIDATORS) and not st["missing"] and not st["extra"]
    deps = [d for e in stored["entries"].values() for d in e["deps"]]
    kinds = {d[0] for d in deps}
    assert {"def", "entry", "data", "package"} <= kinds <= set(R.DEP_KINDS)
    assert all(d[2] for d in deps), "every dependency of a stored record hashes"


def test_every_record_depends_on_its_validator(stored):
    for k, e in stored["entries"].items():
        fn = _VALIDATORS[k]
        defs = [d[:2] for d in e["deps"]]
        # a topic record of the long runs: its validator is made by the factory, whose code it depends on
        made = fn.__module__ == "ultrafastq.benchmarks.long_runs" and ["def", f"{fn.__module__}:_topic_validator"] in defs
        assert ["def", f"{fn.__module__}:{fn.__name__}"] in defs or made, k


def test_hashes_are_the_same_in_two_processes(stored):
    sample = sorted({(d[0], d[1]) for k in list(stored["entries"])[:25] for d in stored["entries"][k]["deps"]})
    assert R.hash_dependencies(sample, root=ROOT) == R.hash_dependencies(sample, root=ROOT)


def test_a_quick_record_computed_again_equals_its_stored_result(stored):
    """A record computed twice on this machine gives its results bit for bit, with the dependencies of the checkout;
    against the stored suite, which another processor may have computed, every check keeps its verdict and its value
    within the tolerances of the reproduction (reproduce.toml: relative 1e-4, absolute 1e-9; the round-off of a
    processor moves residuals).  The environment's dependencies (package versions, absent modules) may differ where
    the tests run (level 0 runs them in the environment of the workflows).  The release compares every record with the
    stored suite bit for bit on the machine that stored it (the validators test)."""
    keys = R.tiers(root=ROOT)["quick"][:6]
    new = R.compute_records(keys, jobs=2, root=ROOT)
    again = R.compute_records(keys, jobs=2, root=ROOT)

    def checkout(deps):
        return sorted(tuple(d) for d in deps if d[0] not in R.ENVIRONMENT_KINDS)
    for k in keys:
        assert new[k]["results"] == again[k]["results"], k                       # repeatable, bit for bit
        assert checkout(new[k]["deps"]) == checkout(stored["entries"][k]["deps"]), k
    c = RP.compare_suites(R.assemble({k: stored["entries"][k] for k in keys}, keys),
                          R.assemble({k: new[k] for k in keys}, keys), rtol=1e-4, atol=1e-9)
    assert c["checks"] > 0 and not (c["differ"] or c["verdict_changed"] or c["missing"] or c["added"]), c


def test_tiers_partition_the_suite_by_time_and_evidence(stored):
    t = R.tiers(root=ROOT)
    cost = {k: e["seconds"] for k, e in stored["entries"].items()}
    assert set(t["full"]) | set(t["heavy"]) == set(_VALIDATORS) and not set(t["full"]) & set(t["heavy"])
    assert set(t["quick"]) <= set(t["full"]) and len(t["quick"]) > 50
    assert all(cost[k] > R.HEAVY_SECONDS for k in t["heavy"]) and all(cost[k] <= R.QUICK_SECONDS for k in t["quick"])


def test_impact_names_the_records_a_change_makes_stale(stored):
    k = next(iter(stored["entries"]))
    fn = _VALIDATORS[k]
    assert R.impact(f"{fn.__module__}:{fn.__name__}", stored["entries"]) == [k]
    assert len(R.impact("ultrafastq.benchmarks.validation", stored["entries"])) == len(_VALIDATORS)


def test_cli_suite_status_tiers_and_impact(capsys):
    assert main(["suite", "status", "--require-current"]) == 0
    assert "stored suite: current" in capsys.readouterr().out
    assert main(["suite", "tiers"]) == 0
    out = capsys.readouterr().out
    assert "quick:" in out and "heavy:" in out
    assert main(["suite", "impact", "ultrafastq.experiment"]) == 0
    assert "ultrafastq.experiment:" in capsys.readouterr().out


@pytest.mark.validators
def test_every_record_computed_again_equals_the_stored_suite(stored):
    """Every record recomputed in its own process (two at a time, or ULTRAFASTQ_SUITE_JOBS) equals the stored record,
    check by check, bit for bit: the stored suite and the reuse of its current records are sound."""
    jobs = int(os.environ.get("ULTRAFASTQ_SUITE_JOBS", "2"))
    s = R.run_suite(jobs=jobs, stored=False, recompute=True, root=ROOT)
    c = RP.compare_suites(stored, s, rtol=0.0, atol=0.0)
    assert c["checks"] == stored["n_total"] and c["identical"] == c["checks"], c["differ"][:5]
    assert not (c["verdict_changed"] or c["missing"] or c["added"])
    for k, e in s["entries"].items():
        assert sorted(map(tuple, e["deps"])) == sorted(map(tuple, stored["entries"][k]["deps"])), k
