"""Plugin API 1.0 — the fifteen protocols and the library's objects that satisfy them, the manifest, the contract
harness and its refusals, the evidence it runs, the catalogue, the template, the two extension packages converted to the
API, and the ``ultrafastq plugin`` command."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ultrafastq import plugins as PL

ROOT = Path(__file__).resolve().parents[1]


def _env(*paths) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([*(str(p) for p in paths), str(ROOT / "src")])
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    return env


def _run(cmd, cwd, *paths, timeout=600):
    return subprocess.run(cmd, cwd=cwd, env=_env(*paths), capture_output=True, text=True, timeout=timeout)


class _Plateau:
    """A medium in the shape of the template's (odd harmonics of equal strength up to the three-step cutoff)."""
    name = "plateau"

    def __init__(self, sign=1.0, drift=False):
        self.sign, self.drift, self.calls = sign, drift, 0

    def response(self, E0, omega, **kw):
        self.calls += 1
        nc = (0.5 + 3.17 * E0**2 / (4 * omega**2)) / omega
        h = np.arange(1.0, 2 * nc + 10, 2.0)
        s = self.sign * np.where(h <= nc, 1.0, np.exp(-(h - nc) / 2.0)) * E0**2 * (1 + 1e-3 * self.calls * self.drift)
        return {"harmonics": h, "spectrum": s, "amplitude": np.sqrt(np.abs(s)).astype(complex), "ionization_fraction": 0.0}


MANIFEST = {"name": "test-plateau", "api": "1.0", "kind": "medium", "level": "gas/plateau-model",
            "approximations": ["equal odd harmonics"], "capabilities": [], "evidence": ["tests/test_plugin.py"]}


def test_the_api_has_fifteen_kinds_with_their_members():
    assert PL.PLUGIN_API == "1.0"
    assert len(PL.PROTOCOLS) == 15 and set(PL.PROTOCOL_ORIGINS) == set(PL.PROTOCOLS) and set(PL._REGISTRY) >= set(PL.PROTOCOLS)
    assert PL.protocol_members("law") == ("derived_in", "domain", "evaluate", "name", "parameters")
    assert PL.protocol_members("route") == ("__call__",)
    assert all(PL.protocol_members(k) for k in PL.PROTOCOLS)


def test_the_library_objects_satisfy_the_protocols():
    from ultrafastq.benchmarks.independent_codes import CODES
    from ultrafastq.benchmarks.protocols import PROTOCOLS as REPRO
    from ultrafastq.expdata.uqdata import list_datasets, load_dataset
    from ultrafastq.media import GasJet
    from ultrafastq.qhhg import routes  # noqa: F401  (registers the routes)
    from ultrafastq.qo_core.adapters import MediumResponse
    from ultrafastq.qo_core.registry import get_route, list_routes
    from ultrafastq.questions.core import _QUESTIONS
    from ultrafastq.theory.laws import get_law, list_laws
    objs = {"law": get_law(list_laws()[0]), "question": next(iter(_QUESTIONS.values())), "dataset": load_dataset(list_datasets()[0]),
            "reproduction_protocol": next(iter(REPRO.values())), "external_code": next(iter(CODES.values())),
            "route": get_route(list_routes()[0]).fn, "response_model": MediumResponse(GasJet(0.5), 0.057)}
    for kind, obj in objs.items():
        assert PL.check_plugin(obj, kind)["satisfies"], kind
        r = PL.contract_check(obj, kind, evidence=False)
        assert r["manifest"] == [] and r["manifest_given"] is False and r["passed"]   # judged by its contract
        assert all(t["passed"] for t in r["contract"]), (kind, r["contract"])
        assert "manifest: not given" in PL.contract_text(r) and "contract: passed" in PL.contract_text(r)
    assert not PL.check_plugin(object(), "law")["satisfies"]


def test_the_manifest_is_read_and_judged():
    m = PL.read_manifest(MANIFEST)
    assert m.problems() == [] and m.as_dict()["evidence"] == ["tests/test_plugin.py"]
    for change, problem in (({"api": "2.0"}, "another major version"), ({"api": "1.1"}, "newer than"), ({"api": "one"}, "MAJOR.MINOR"),
                            ({"kind": "engine"}, "is not one of"), ({"evidence": []}, "no evidence"),
                            ({"evidence": ["papers/x"]}, "names no record")):
        assert any(problem in p for p in PL.read_manifest({**MANIFEST, **change}).problems()), change
    with pytest.raises(KeyError, match="unknown manifest keys"):
        PL.read_manifest({**MANIFEST, "licence": "MIT"})


def test_the_contract_of_a_medium_finds_a_wrong_spectrum_and_a_drift():
    good = PL.contract_check(_Plateau(), manifest=MANIFEST, evidence=False)   # MANIFEST's test exists nowhere here
    assert good["passed"] and good["kind"] == "medium" and len(good["contract"]) == 5
    bad = {t["test"]: t["passed"] for t in PL.contract_check(_Plateau(sign=-1.0), manifest=MANIFEST)["contract"]}
    assert bad["spectrum finite and non-negative"] is False
    drift = {t["test"]: t["passed"] for t in PL.contract_check(_Plateau(drift=True), manifest=MANIFEST)["contract"]}
    assert drift["deterministic (two calls equal)"] is False
    wrong = PL.contract_check(_Plateau(), "driver", manifest=MANIFEST)
    assert not wrong["passed"] and any("declares kind 'medium'" in p for p in wrong["manifest"])


def test_the_contract_of_a_driver_and_a_declared_refusal():
    from ultrafastq.drivers import ThermalDriver
    r = PL.contract_check(ThermalDriver(), "driver", evidence=False)
    assert all(t["passed"] for t in r["contract"]), r["contract"]

    class Refuses:
        name = "refuses"

        def response(self, E0, omega, **kw):
            raise NotImplementedError("outside its domain")

        def moments(self, order=2):
            raise ValueError("no field moments")

    rep = PL.contract_check(Refuses(), "representation", evidence=False)
    assert rep["contract"][0]["passed"] and rep["contract"][0]["detail"].startswith("refused")
    med = PL.contract_check(Refuses(), "medium", evidence=False)                # a refusal is recorded for every kind
    assert med["passed"] and len(med["contract"]) == 1 and med["contract"][0]["detail"].startswith("refused: outside")


class _MidInfrared(_Plateau):
    """A medium of another regime: it refuses frequencies above 0.03 a.u. (wavelengths below 1.5 um)."""
    name = "mid-infrared plateau"

    def response(self, E0, omega, **kw):
        if omega > 0.03:
            raise ValueError("this medium is defined for wavelengths above 1.5 um")
        return super().response(E0, omega, **kw)


def test_a_medium_of_another_regime_refuses_the_probe_or_names_its_own():
    from ultrafastq.capability import RegimeViolation
    refused = PL.contract_check(_MidInfrared(), "medium", evidence=False)
    assert refused["passed"] and [t["test"] for t in refused["contract"]] == ["response at the probe point, or a declared refusal"]
    assert "wavelengths above 1.5 um" in refused["contract"][0]["detail"] and "contract_probe" in refused["contract"][0]["detail"]

    class Regime(_MidInfrared):
        def response(self, E0, omega, **kw):
            if omega > 0.03:
                raise RegimeViolation("outside the regime of the model")
            return _Plateau.response(self, E0, omega, **kw)

    assert PL.contract_check(Regime(), "medium", evidence=False)["passed"]

    class Probed(_MidInfrared):
        contract_probe = {"E0": 0.01, "omega": 0.02}

        def response_batch(self, amplitudes, omega, **kw):
            self.batch_seen = (list(amplitudes), omega)
            return [_Plateau(self.sign).response(e, omega, **kw) for e in amplitudes]

    good = Probed()
    rep = PL.contract_check(good, "medium", evidence=False)
    assert rep["passed"] and len(rep["contract"]) == 6                         # its behaviour, checked at its point
    assert good.batch_seen[1] == 0.02 and np.allclose(good.batch_seen[0], [0.01, 0.02 / 3])
    bad = PL.contract_check(Probed(sign=-1.0), "medium", evidence=False)       # and a wrong value there fails
    assert not bad["passed"] and {t["test"]: t["passed"] for t in bad["contract"]}["spectrum finite and non-negative"] is False

    class Broken(_MidInfrared):
        def response(self, E0, omega, **kw):
            raise RuntimeError("a bug, not a refusal")

    assert not PL.contract_check(Broken(), "medium", evidence=False)["passed"]

    class Misnamed(_Plateau):
        contract_probe = {"wavelength": 3000.0}

    rep = PL.contract_check(Misnamed(), "medium", evidence=False)
    assert not rep["passed"] and "contract_probe" in rep["contract"][0]["detail"]
    assert PL._medium_probe(_Plateau()) == (0.03, 0.02, 0.057)                 # the library's point, by default


def test_a_class_is_judged_by_what_its_instances_have():
    class NamedInInit:
        def __init__(self, Ip=0.5):
            self.name, self.Ip = "named in __init__", Ip

        def response(self, E0, omega, **kw):
            return _Plateau().response(E0, omega, **kw)

    assert PL.check_plugin(NamedInInit(), "medium")["satisfies"]
    assert PL.check_plugin(NamedInInit, "medium") == {"kind": "medium", "satisfies": True, "missing": []}
    PL.register_plugin("medium", "test.NamedInInit", NamedInInit)
    assert PL.get_plugin("medium", "test.NamedInInit") is NamedInInit
    del PL._REGISTRY["medium"]["test.NamedInInit"]

    class NeedsArguments:
        def __init__(self, Ip):
            self.name, self.Ip = "needs an argument", Ip

        def response(self, E0, omega, **kw):
            return _Plateau().response(E0, omega, **kw)

    rep = PL.check_plugin(NeedsArguments, "medium")                            # not buildable: its class attributes count
    assert not rep["satisfies"] and rep["missing"] == ["name"]
    with pytest.raises(TypeError, match="missing \\['name'\\]"):
        PL.register_plugin("medium", "test.NeedsArguments", NeedsArguments)
    NeedsArguments.name = "needs an argument"
    assert PL.check_plugin(NeedsArguments, "medium")["satisfies"]


def _entry_point_site(tmp_path) -> Path:
    """A directory for sys.path with four distributions that declare entry points of the group ultrafastq.plugins: a
    medium class and a validator class with plugin_kind, a function that raises, and an object that is neither."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "ep_plugins.py").write_text(
        "import numpy as np\n\n\n"
        "class EpMedium:\n    name = 'entry-point medium'\n    plugin_kind = 'medium'\n\n"
        "    def __init__(self, Ip=0.5):\n        self.Ip = float(Ip)\n\n"
        "    def response(self, E0, omega, **kw):\n        h = np.arange(1.0, 31.0, 2.0)\n"
        "        return {'harmonics': h, 'spectrum': np.ones_like(h) * E0**2, 'amplitude': None, 'ionization_fraction': 0.0}\n\n\n"
        "class EpRecord:\n    plugin_kind = 'validator'\n\n    def check(self):\n        return []\n\n\n"
        "def register():\n    raise RuntimeError('its register() raises')\n\n\nNOT_A_PLUGIN = 3\n")
    for dist, target in (("ep_medium", "ep_plugins:EpMedium"), ("ep_record", "ep_plugins:EpRecord"),
                         ("ep_broken", "ep_plugins:register"), ("ep_neither", "ep_plugins:NOT_A_PLUGIN")):
        d = site / f"{dist}-0.1.0.dist-info"
        d.mkdir()
        (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: 0.1.0\n")
        (d / "entry_points.txt").write_text(f"[ultrafastq.plugins]\n{dist} = {target}\n")
    return site


def test_entry_points_register_classes_for_recipes_and_report_what_failed(tmp_path, monkeypatch, capsys):
    import importlib

    from ultrafastq.cli import main
    from ultrafastq.recipes import run_recipe
    monkeypatch.syspath_prepend(str(_entry_point_site(tmp_path)))
    importlib.invalidate_caches()
    with pytest.warns(RuntimeWarning) as caught:
        found = PL.discover_entry_points()
    try:
        assert found["ep_medium"] == "medium" and found["ep_record"] == "validator"
        assert found["ep_broken"] == "failed: RuntimeError: its register() raises"
        assert found["ep_neither"].startswith("failed: TypeError: ep_plugins:NOT_A_PLUGIN is neither")
        messages = " ".join(str(w.message) for w in caught)
        assert "'ep_broken'" in messages and "'ep_neither'" in messages
        medium = PL.get_plugin("medium", "ep_medium")
        assert isinstance(medium, type)                                        # the class: a recipe builds it
        out = run_recipe({"driver": {"type": "CoherentDriver"}, "medium": {"type": "ep_medium", "args": {"Ip": 0.6}},
                          "intensity_wcm2": 1e14, "wavelength_nm": 800, "n_samples": 1})
        assert out["harmonics"].size == 15
        assert not isinstance(PL.get_plugin("validator", "ep_record"), type)   # an instance: its check() is called
        with pytest.warns(RuntimeWarning):
            assert main(["plugin", "list"]) == 0
        text = capsys.readouterr().out
        assert "entry point ep_broken was not loaded: RuntimeError: its register() raises" in text
        assert "4 entry points, 2 of them not loaded" in text
    finally:
        PL._REGISTRY["medium"].pop("ep_medium", None)
        PL._REGISTRY["validator"].pop("ep_record", None)


def test_a_record_of_the_library_that_tests_nothing_of_the_plugin_is_said_so(tmp_path, monkeypatch):
    m = {**MANIFEST, "evidence": ["records/echternkamp2016"]}
    rep = PL.contract_check(_Plateau(), manifest=m)
    row = rep["evidence"][0]
    assert row["passed"] and row["related"] is False and "it is not evidence for the plugin" in row["detail"]
    assert "[NOTE] evidence: records/echternkamp2016" in PL.contract_text(rep) and rep["passed"]
    # a plugin that uses the library module the record tests may name that record
    (tmp_path / "ramsey_plugin.py").write_text(
        "import numpy as np\n\nfrom ultrafastq.dynamics.free_electron_ramsey import zero_loss_probability\n\n"
        f"PLUGIN_MANIFEST = {m!r}\n\n\nclass Medium:\n    name = 'ramsey'\n\n"
        "    def response(self, E0, omega, **kw):\n        h = np.arange(1.0, 31.0, 2.0)\n"
        "        s = np.full_like(h, zero_loss_probability(0.3, 0.3, 0.0))\n"
        "        return {'harmonics': h, 'spectrum': s, 'amplitude': None, 'ionization_fraction': 0.0}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import ramsey_plugin
    rep = PL.contract_check(ramsey_plugin.Medium(), manifest=ramsey_plugin)
    assert rep["evidence"][0]["related"] is True and "not evidence" not in rep["evidence"][0]["detail"]
    assert "[PASS] evidence: records/echternkamp2016" in PL.contract_text(rep)


def test_the_evidence_runs_records_of_the_suite_and_of_plugins(tmp_path):
    from ultrafastq.benchmarks.validation import ValidationResult

    class Record:
        plugin_kind = "validator"

        def check(self):
            return [ValidationResult("test_plateau_record", "one_is_one", passed=True, computed=1.0, expected="1", kind="analytic")]

    PL.register_plugin("validator", "test_plateau_record", Record())
    m = {**MANIFEST, "evidence": ["records/test_plateau_record", "records/pizzi2023", "records/no_such_record",
                                  "tests/test_plugin.py"]}
    (tmp_path / "pyproject.toml").write_text("[tool.ultrafastq.plugin]\n" + "\n".join(
        f"{k} = {json.dumps(v)}" for k, v in m.items()) + "\n")
    ev = {e["test"]: e for e in PL.contract_check(_Plateau(), manifest=tmp_path / "pyproject.toml")["evidence"]}
    assert ev["records/test_plateau_record"]["passed"] and ev["records/test_plateau_record"]["classes"] == {"CF": 1}
    assert ev["records/pizzi2023"]["passed"] and "a record of the validation suite" in ev["records/pizzi2023"]["detail"]
    assert not ev["records/no_such_record"]["passed"]
    assert not ev["tests/test_plugin.py"]["passed"]                           # no tests/ beside this manifest
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_plugin.py").write_text("")
    ev = {e["test"]: e for e in PL.contract_check(_Plateau(), manifest=tmp_path / "pyproject.toml")["evidence"]}
    assert not ev["tests/test_plugin.py"]["passed"]                           # it is run, and it holds no test
    assert ev["tests/test_plugin.py"]["detail"] == "run with pytest: it collects no test"
    (tmp_path / "tests" / "test_plugin.py").write_text("def test_one_is_one():\n    assert 1 == 1\n")
    ev = {e["test"]: e for e in PL.contract_check(_Plateau(), manifest=tmp_path / "pyproject.toml")["evidence"]}
    assert ev["tests/test_plugin.py"]["passed"] and ev["tests/test_plugin.py"]["detail"] == "run with pytest: 1 passed"
    del PL._REGISTRY["validator"]["test_plateau_record"]


def _evidence_project(tmp_path, package: str, tests: dict) -> tuple:
    """A plugin project (src layout) with a medium, its manifest in pyproject.toml and in the module, and the given
    test files, which the manifest names as its evidence (with one more that does not exist)."""
    proj = tmp_path / package.replace("_", "-")
    (proj / "src" / package).mkdir(parents=True)
    (proj / "tests").mkdir()
    man = {**MANIFEST, "name": package.replace("_", "-"), "evidence": [*(f"tests/{f}" for f in tests), "tests/test_missing.py"]}
    (proj / "pyproject.toml").write_text("[tool.ultrafastq.plugin]\n" + "\n".join(f"{k} = {json.dumps(v)}" for k, v in man.items()) + "\n")
    (proj / "src" / package / "__init__.py").write_text(
        f"import numpy as np\n\nPLUGIN_MANIFEST = {man!r}\n\n\nclass Medium:\n    name = 'evidence'\n\n"
        "    def response(self, E0, omega, **kw):\n        h = np.arange(1.0, 40.0, 2.0)\n"
        "        return {'harmonics': h, 'spectrum': np.exp(-h / 10.0), 'amplitude': np.exp(-h / 20.0) + 0j, 'ionization_fraction': 0.0}\n")
    for name, text in tests.items():
        (proj / "tests" / name).write_text(text)
    return proj, man


def test_a_test_named_as_evidence_is_located_and_run_whatever_the_form_of_the_manifest(tmp_path, monkeypatch):
    """A test file a manifest names is located (beside the pyproject.toml, or near the module that holds the manifest or
    defines the object) and run with pytest; one that fails, or is found nowhere, fails. Before, it was only looked for
    beside a pyproject.toml and never run, and with a mapping or a module it passed unseen."""
    proj, man = _evidence_project(tmp_path, "uq_evidence_pkg", {
        "test_ok.py": "import uq_evidence_pkg\n\n\ndef test_the_package_imports():\n    assert uq_evidence_pkg.Medium.name == 'evidence'\n",
        "test_bad.py": "def test_right():\n    assert 1 == 1\n\n\ndef test_wrong():\n    assert 1 == 2\n"})
    monkeypatch.syspath_prepend(str(proj / "src"))
    import uq_evidence_pkg
    try:
        for manifest in (proj / "pyproject.toml", uq_evidence_pkg, man):         # a file, a module, a mapping
            rep = PL.contract_check(uq_evidence_pkg.Medium(), manifest=manifest)
            ev = {e["test"]: e for e in rep["evidence"]}
            assert ev["tests/test_ok.py"]["passed"] and ev["tests/test_ok.py"]["detail"] == "run with pytest: 1 passed"
            assert not ev["tests/test_bad.py"]["passed"]
            assert ev["tests/test_bad.py"]["detail"] == ("run with pytest: 1 passed, 1 failed; "
                                                         "first failure tests/test_bad.py::test_wrong")
            assert not ev["tests/test_missing.py"]["passed"] and ev["tests/test_missing.py"]["detail"].startswith("not found")
            assert all(t["passed"] for t in rep["contract"]) and not rep["passed"]
        bare = type("Bare", (), {"__module__": "uq_no_such_module", "name": "bare"})()  # no source file to look beside
        ev = PL.contract_check(bare, "medium", manifest=man)["evidence"]
        assert not any(e["passed"] for e in ev) and all(e["detail"].startswith("not found anywhere") for e in ev)
        rows = PL.plugin_catalogue({"medium": {"uq_evidence_pkg.Medium": uq_evidence_pkg.Medium}}, evidence=True)
        assert [e["passed"] for e in rows[0]["evidence"]] == [True, False, False] and not rows[0]["evidence_passed"]
    finally:
        sys.modules.pop("uq_evidence_pkg", None)


def test_a_plugin_test_that_checks_its_plugin_is_run_once(tmp_path, monkeypatch):
    """A plugin's own test may call the harness on the plugin (the template's does): inside the harness's run of that
    test the harness starts no other run, so the check ends, and the outer report has the run's result."""
    proj, man = _evidence_project(tmp_path, "uq_selfcheck_pkg", {"test_self.py": (
        "from pathlib import Path\n\nimport uq_selfcheck_pkg\nfrom ultrafastq.plugins import contract_check\n\n\n"
        "def test_the_plugin_checks_itself():\n"
        "    r = contract_check(uq_selfcheck_pkg.Medium(), manifest=Path(__file__).resolve().parents[1] / 'pyproject.toml')\n"
        "    ev = {e['test']: e for e in r['evidence']}\n"
        "    assert ev['tests/test_self.py']['passed'] and ev['tests/test_self.py']['detail'].startswith('not run again')\n")})
    monkeypatch.syspath_prepend(str(proj / "src"))
    import uq_selfcheck_pkg
    try:
        ev = {e["test"]: e for e in PL.contract_check(uq_selfcheck_pkg.Medium(), manifest=proj / "pyproject.toml")["evidence"]}
        assert ev["tests/test_self.py"]["passed"] and ev["tests/test_self.py"]["detail"] == "run with pytest: 1 passed"
    finally:
        sys.modules.pop("uq_selfcheck_pkg", None)


def test_the_catalogue_reads_manifests_of_modules_and_packages():
    import types
    mod = types.ModuleType("uq_test_plugin_pkg")
    mod.PLUGIN_MANIFEST = MANIFEST
    sub = types.ModuleType("uq_test_plugin_pkg.media")
    cls = type("Medium", (_Plateau,), {"__module__": "uq_test_plugin_pkg.media"})
    sys.modules.update({"uq_test_plugin_pkg": mod, "uq_test_plugin_pkg.media": sub})
    try:
        rows = PL.plugin_catalogue({"medium": {"test.Medium": cls()}, "validator": {"test_rec": type(
            "R", (), {"__module__": "uq_test_plugin_pkg", "check": lambda self: []})()}}, evidence=True)
    finally:
        del sys.modules["uq_test_plugin_pkg"], sys.modules["uq_test_plugin_pkg.media"]
    med, rec = rows
    assert med["manifest"]["name"] == "test-plateau" and "part_of" not in med
    assert not med["evidence_passed"] and med["evidence"][0]["detail"].startswith("not found anywhere")  # a module with no file
    assert rec["part_of"] == "test-plateau" and "evidence" not in rec
    table = PL.catalogue_markdown(rows)
    assert "`test.Medium` (test-plateau)" in table and "test_rec" not in table
    b = PL.builtin_catalogue()
    assert set(b) >= {"driver", "medium", "law", "question", "route", "dataset", "reproduction_protocol", "external_code",
                      "validator", "response_model", "representation"}
    assert "GasJet" in b["medium"] and len(b["validator"]) > 100 and "| `law` |" in PL.builtin_markdown(b)


def test_the_documents_of_the_api_are_current():
    text = (ROOT / "docs/plugin_api.md").read_text(encoding="utf-8")
    assert PL.protocols_markdown() in text, "regenerate the protocols of docs/plugin_api.md (python docs/gen_plugin_catalogue.py)"
    cat = json.loads((ROOT / "docs/data/plugin_catalogue.json").read_text(encoding="utf-8"))
    assert cat["api"] == PL.PLUGIN_API and set(cat["kinds"]) == set(PL.PROTOCOLS)
    assert {c["name"] for c in cat["contracts"]} == {"ultrafastq-positivep", "ultrafastq-tensornet", "ultrafastq-plateau"}
    assert all(c["passed"] for c in cat["contracts"])
    from ultrafastq.benchmarks.evidence_gates import question_catalogue_markdown
    assert "## Plugins" in question_catalogue_markdown() and "ultrafastq-tensornet" in question_catalogue_markdown()


def test_the_catalogue_of_the_checkout_is_current():
    r = _run([sys.executable, "docs/gen_plugin_catalogue.py", "--check"], ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("dist", ["ultrafastq-positivep", "ultrafastq-tensornet"])
def test_the_extension_packages_keep_the_contract(dist):
    pkg = ROOT / "packages" / dist
    assert PL.read_manifest(pkg / "pyproject.toml").problems() == []
    r = _run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], pkg, pkg)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def test_a_plugin_from_the_template_installs_its_record_and_keeps_the_contract(tmp_path):
    files = PL.new_plugin("ultrafastq-plateau-test", tmp_path)
    root = tmp_path / "ultrafastq-plateau-test"
    names = {f.relative_to(root).as_posix() for f in files}
    assert names == {"README.md", "pyproject.toml", "src/ultrafastq_plateau_test/__init__.py", "tests/test_plugin.py",
                     ".github/workflows/ci.yml"}
    text = (root / "pyproject.toml").read_text()
    assert "{{" not in text and 'api = "1.0"' in text and "${{ matrix.library }}" in (root / ".github/workflows/ci.yml").read_text()
    with pytest.raises(FileExistsError):
        PL.new_plugin("ultrafastq-plateau-test", tmp_path)
    r = _run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], root, root / "src")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    r = _run([sys.executable, "-m", "ultrafastq", "plugin", "check", "ultrafastq_plateau_test:PlateauMedium", "--manifest",
              str(root / "pyproject.toml"), "--json", str(tmp_path / "check.json")], root, root / "src")
    assert r.returncode == 0 and "contract: passed" in r.stdout, r.stdout + r.stderr
    rep = json.loads((tmp_path / "check.json").read_text())
    assert {e["test"]: e["classes"] for e in rep["evidence"]}["records/ultrafastq_plateau_test_cutoff"] == {"CF": 1}
    assert "register_plugin(\"medium\", \"ultrafastq_plateau_test.PlateauMedium\", PlateauMedium)" in (
        root / "src/ultrafastq_plateau_test/__init__.py").read_text()                 # the class, for recipes


def test_the_plugin_command(tmp_path, capsys):
    from ultrafastq.cli import main
    assert main(["plugin", "list", "--builtin", "--json", str(tmp_path / "list.json")]) == 0
    out = json.loads((tmp_path / "list.json").read_text())
    assert out["api"] == "1.0" and len(out["kinds"]) == 15 and "GasJet" in out["builtin"]["medium"]
    assert main(["plugin", "new", "ultrafastq-cmd-test", "--outdir", str(tmp_path)]) == 0
    assert main(["plugin", "new", "ultrafastq-cmd-test", "--outdir", str(tmp_path)]) == 1          # it exists
    assert main(["plugin", "check", "no_such_module:Thing"]) == 1
    assert "plugin API 1.0" in capsys.readouterr().out


def test_the_template_is_package_data():
    from ultrafastq.release import package_data_report
    rep = package_data_report(ROOT)
    assert [f for f in rep["files"] if "plugin_template" in f] and not [f for f in rep["uncovered"] if "plugin_template" in f]
