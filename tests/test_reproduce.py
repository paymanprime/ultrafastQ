"""The reproduction levels (ultrafastq.reproduce), the manifest reproduce.toml, the stored suite."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ultrafastq import reproduce as RP
from ultrafastq.benchmarks import suite_counts
from ultrafastq.benchmarks.dashboard import documented_counts
from ultrafastq.cli import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stored():
    return RP.load_stored_suite(ROOT)


def test_manifest_is_consistent_and_covers_what_the_papers_read():
    if not (ROOT / RP.TRACE).is_file():
        pytest.skip("the trace of the documents' build is not in this checkout")
    rep = RP.check_manifest(ROOT)
    assert rep["problems"] == [], rep["problems"][:10]
    assert rep["rules"][2] > 0 and rep["rules"][3] > 0
    assert "uncovered" not in rep["coverage"] and rep["coverage"].get("rule", 0) > 0


def test_the_reads_of_a_removed_producer_are_not_checked():
    assert RP._producer_exists(ROOT, "validator:gorlach2020")
    assert not RP._producer_exists(ROOT, "gen_numbers.py:write_no_such_table")
    assert not RP._producer_exists(ROOT, "no_such_producer.py")
    if not (ROOT / "paper" / "gen_numbers.py").is_file():
        pytest.skip("the generators of the documents are not in this checkout")
    assert RP._producer_exists(ROOT, "gen_numbers.py:write_targets_table")
    assert RP._producer_exists(ROOT, "gen_check_listing.py")
    trace = {"steps": {"no_such_producer.py": {"reads": ["docs/data/no_such_file.json"], "writes": []},
                       "gen_check_listing.py": {"reads": ["docs/data/no_such_file.json"], "writes": []}}}
    problems = RP.check_manifest(ROOT, trace=trace)["problems"]
    assert len(problems) == 1 and "no_such_file.json" in problems[0] and "gen_check_listing.py" in problems[0], problems


def test_every_rule_names_existing_scripts_and_level_three_rules_name_their_campaign():
    man = RP.load_manifest(ROOT)
    names = [r["name"] for r in man["rules"]]
    assert len(names) == len(set(names)) and "validation_suite" in names
    for r in man["rules"]:
        assert r["level"] in (2, 3) and (r["outputs"] or r["updates"]) and r["what"], r["name"]
        if r["level"] == 3:
            assert r["cluster"] and not r["steps"], r["name"]
        else:
            assert r["steps"], r["name"]


def test_no_producer_names_a_path_of_one_machine():
    import re
    import shlex
    for r in RP.load_manifest(ROOT)["rules"]:
        for s in r["steps"]:
            w = shlex.split(s)
            if w[0] == "python" and w[1] != "-m":
                src = (ROOT / w[1]).read_text()
                assert not re.search(r"/home/|/Users/|/tmp/", src), (r["name"], w[1])


def test_stored_suite_is_current_and_gives_the_documented_counts(stored):
    assert stored["stored"]["current"], f"store the suite of this checkout (ultrafastq reproduce suite): {stored['stored']['stale']}"
    numbers = ROOT / "paper" / "numbers.tex"                          # the documents' numbers, where present
    counts = suite_counts({k: v for k, v in stored.items() if k not in ("stored", "entries")})
    if numbers.is_file():
        documented = documented_counts(str(numbers))
        assert {k: documented[k] for k in counts} == counts


def test_stored_suite_round_trips_and_its_summary_is_recomputed(stored):
    text = json.loads((ROOT / RP.STORED_SUITE).read_text())
    again = RP.suite_to_json(stored, ROOT)
    for k in ("deps", "records", "results", "fields", "environment"):
        assert again[k] == text[k], k
    summary = RP.summarize_suite(stored["results"], stored["limits"])
    assert text["limits"] == again["limits"] and len(text["limits"]) == stored["n_limits"] > 0
    for k, v in summary.items():
        if k != "results":
            assert v == stored[k], k
    with pytest.raises(ValueError):
        RP.suite_to_json({k: v for k, v in stored.items() if k != "entries"}, ROOT)


def test_compare_values_tolerances_and_ignored_keys():
    old = {"a": 1.0, "b": [1.0, 2.0], "seconds": 3.0, "c": {"d": float("nan"), "e": "x"}, "n": 3}
    new = {"a": 1.0 + 1e-9, "b": [1.0, 2.0], "seconds": 99.0, "c": {"d": float("nan"), "e": "x"}, "n": 3}
    c = RP.compare_values(old, new)
    assert c["diffs"] == [] and 0 < c["max_rel"] < 1e-8 and c["values"] == 6
    c = RP.compare_values(old, {**new, "a": 1.1, "n": 4, "f": 1})
    paths = sorted(d[0] for d in c["diffs"])
    assert paths == ["/a", "/f", "/n"]
    assert RP.compare_values({"x": [1, 2]}, {"x": [1]})["diffs"][0][0] == "/x"
    assert RP.compare_values({"runtime_s": 1.0, "x_secs": 2}, {"runtime_s": 5.0, "x_secs": 9})["diffs"] == []


def test_compare_files_json_npz_and_bytes(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"v": [1.0, 2.0], "created": "today"}))
    b.write_text(json.dumps({"v": [1.0, 2.0 * (1 + 1e-10)], "created": "tomorrow"}))
    assert RP.compare_files(a, b)["status"] == "within"
    b.write_text(json.dumps({"v": [1.0, 2.1], "created": "tomorrow"}))
    assert RP.compare_files(a, b)["status"] == "differs"
    x, y = tmp_path / "x.npz", tmp_path / "y.npz"
    np.savez(x, s=np.linspace(0, 1, 5), k=np.arange(3))
    np.savez(y, s=np.linspace(0, 1, 5) * (1 + 1e-12), k=np.arange(3))
    c = RP.compare_files(x, y)
    assert c["status"] == "within" and c["max_rel"] < 1e-11
    np.savez(y, s=np.linspace(0, 1, 5), k=np.arange(1, 4))
    assert RP.compare_files(x, y)["status"] == "differs"
    (tmp_path / "p.md").write_text("one")
    (tmp_path / "q.md").write_text("two")
    assert RP.compare_files(tmp_path / "p.md", tmp_path / "q.md")["status"] == "differs"
    assert RP.compare_files(tmp_path / "p.md", tmp_path / "p.md")["status"] == "identical"


def test_tracer_records_reads_and_writes_by_generator_function(tmp_path):
    (tmp_path / "data.json").write_text("{}")
    (tmp_path / "other.txt").write_text("x")
    script = tmp_path / "gen.py"
    script.write_text("import json\n"
                      "def write_table():\n"
                      "    json.load(open('data.json'))\n"
                      "    open('table.tex', 'w').write('% generated\\n')\n"
                      "open('other.txt').read()\n"
                      "write_table()\n")
    out = tmp_path / "trace.json"
    subprocess.run([sys.executable, "-c", RP.TRACER, str(out), str(script)], cwd=tmp_path, check=True)
    raw = json.loads(out.read_text())
    tr = RP.normalize_trace(raw, tmp_path / "root_elsewhere", tmp_path)
    assert tr["gen.py:write_table"] == {"reads": ["paper/data.json"], "writes": ["paper/table.tex"]}
    assert tr["gen.py"]["reads"] == ["paper/other.txt"]


def test_the_trace_leaves_out_caches_and_the_metadata_of_an_installation(tmp_path):
    root = tmp_path / "checkout"
    raw = {"gen.py:write_claims": {"reads": [str(root / "src/ultrafastq.egg-info/entry_points.txt"),
                                             str(root / "src/ultrafastq/__pycache__/x.cpython-313.pyc"),
                                             str(root / "docs/data/claims.json")], "writes": []}}
    tr = RP.normalize_trace(raw, root, tmp_path / "build")
    assert tr["gen.py:write_claims"]["reads"] == ["docs/data/claims.json"]


def test_tracer_runs_modules_and_passes_arguments(tmp_path):
    out = tmp_path / "trace.json"
    r = subprocess.run([sys.executable, "-c", RP.TRACER, str(out), "-m", "ultrafastq", "version", "--json"],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0 and json.loads(r.stdout)["ultrafastq"]
    assert out.is_file()


def test_classify_rule_output_stored_source_checkout_and_uncovered():
    man = RP.load_manifest(ROOT)
    owner, _ = RP._owners(ROOT, man)
    assert RP.classify(RP.STORED_SUITE, man, owner) == {"class": "rule", "entry": "validation_suite", "level": 2}
    assert RP.classify("paper/main.tex", man, owner)["class"] == "source"
    assert RP.classify("pyproject.toml", man, owner)["class"] == "checkout"
    assert RP.classify("tests/api_snapshot.json", man, owner)["class"] == "checkout"
    assert RP.classify("docs/data/no_such_file.json", man, owner)["class"] is None
    kinds = {RP.classify(f, man, owner)["class"] for f in owner}
    assert kinds == {"rule", "stored"}


def test_plan_lists_the_rules_of_each_level():
    man = RP.load_manifest(ROOT)
    p2 = RP.plan(2, ROOT)
    assert [s["step"] for s in p2[:-1]] == [f"rule {r['name']}" for r in man["rules"] if r["level"] == 2]
    p3 = RP.plan(3, ROOT)
    assert p3 and all(s["cluster"] for s in p3)
    assert len(RP.plan(0, ROOT)) == 3 and len(RP.plan(1, ROOT)) == 2


def test_level_three_is_not_run_here(tmp_path):
    rep = RP.reproduce(3, ROOT, tmp_path / "l3")
    assert rep["rules"] and rep["problems"] and (tmp_path / "l3" / "reproduction-report.json").is_file()


def test_level_two_reruns_a_rule_in_a_copy_and_compares_its_output(tmp_path):
    rep = RP.reproduce(2, ROOT, tmp_path / "l2", only=["rasputnyi2024_orders"], paper=False)
    rec = rep["steps"]["rule rasputnyi2024_orders"]
    assert rec["status"] == "reproduced", rec
    assert rec["outputs"]["docs/data/rasputnyi2024_orders.json"]["status"] in ("identical", "within")
    assert rec["reads"] and not rec["undeclared_writes"]
    assert rep["problems"] == []
    again = RP.reproduce(2, ROOT, tmp_path / "l2", only=["rasputnyi2024_orders"], paper=False)    # resumed
    assert again["steps"]["rule rasputnyi2024_orders"]["seconds"] == rec["seconds"]


def test_a_rule_that_reproduces_leaves_the_stored_output_in_the_copy(tmp_path):
    """Level 2 on a cluster rewrote a hashed reference with another version of PySCF in it: the rule reproduced (the
    version is ignored), the file's SHA-256 changed, and the papers' numbers stopped at the references. A rule whose
    outputs reproduce puts the stored files back; one that differs leaves what it wrote."""
    root, scratch, logs = tmp_path / "root", tmp_path / "scratch", tmp_path / "logs"
    stored = '{"pyscf_version": "2.14.0", "energy": -1.25}\n'
    for d in (root, scratch, logs):
        d.mkdir()
    for d in (root, scratch):
        (d / "out.json").write_text(stored)
        (d / "gen.py").write_text('import json\njson.dump({"pyscf_version": "2.15.1", "energy": -1.25}, open("out.json", "w"))\n')
    rule = {"name": "toy", "needs": [], "outputs": ["out.json"], "updates": [], "steps": ["python gen.py"], "compare": "values",
            "rtol": 1e-9, "atol": 1e-12, "ignore": ["pyscf_version"]}
    rec = RP._run_rule(rule, scratch, logs, root, 1)
    assert rec["status"] == "reproduced" and rec["stored_kept"] == ["out.json"], rec
    assert (scratch / "out.json").read_text() == stored
    rec = RP._run_rule(dict(rule, name="strict", ignore=[]), scratch, logs, root, 1)
    assert rec["status"] == "differs" and "stored_kept" not in rec and "2.15.1" in (scratch / "out.json").read_text()


def test_level_two_refuses_a_directory_inside_the_checkout():
    with pytest.raises(ValueError):
        RP.reproduce(2, ROOT, ROOT / "docs" / "_l2", only=["rasputnyi2024_orders"], paper=False)


def test_compute_suite_in_workers_reproduces_the_stored_checks_and_traces_their_files(stored):
    keys = ["rasputnyi2024", "spasibko2017"]
    new = RP.compute_suite(keys, jobs=2, trace=True, root=ROOT)
    sub = {"results": [r for r in stored["results"] if r.benchmark in keys]}
    c = RP.compare_suites(sub, new)
    assert c["checks"] == len(sub["results"]) > 0 and not (c["differ"] or c["verdict_changed"] or c["missing"])
    reads = new["trace"]["validator:spasibko2017"]["reads"]
    # the validator reads the uqdata dataset
    assert any(f.endswith("uqdata/spasibko2017/MANIFEST.json") for f in reads)
    assert any("uqdata/spasibko2017/data/" in f and "g_n" in f for f in reads)


def test_claims_map_covers_every_claim():
    from ultrafastq.benchmarks.claims import CLAIMS
    m = RP.claims_map(ROOT)
    assert len(m) == len(CLAIMS) and all(c["class"] for c in m)


def test_the_map_is_current():
    if not (ROOT / RP.MAP).is_file():
        pytest.skip("the map of the documents' reproduction is not in this checkout")
    assert RP.write_map(ROOT, write=False) == (ROOT / RP.MAP).read_text(), "regenerate: ultrafastq reproduce check --write"


def test_validators_test_carries_its_marker():
    src = (ROOT / "tests" / "test_suite_runner.py").read_text()
    i = src.index("def test_every_record_computed_again_equals_the_stored_suite")
    assert f"@pytest.mark.{RP.VALIDATORS_MARKER}" in src[max(0, i - 120):i]
    assert f'"{RP.VALIDATORS_MARKER}:' in (ROOT / "pyproject.toml").read_text()


def test_recorded_runs_have_their_times():
    runs = json.loads((ROOT / RP.RUNS).read_text())["levels"]
    assert runs["1"]["problems"] == 0, "level 1 of the release reproduced the papers"
    assert runs.get("2", {"problems": 0})["problems"] == 0, "the recorded run of level 2 reproduced its rules and the papers"
    for lv, r in runs.items():
        assert lv in ("0", "1", "2") and r["seconds"] > 0 and r["cpus"] >= 1 and r["jobs"] >= 1, lv
        assert all(math.isfinite(s["seconds"]) for s in r["steps"].values() if s["seconds"] is not None), lv


def test_cli_reproduce_check_and_dry_run(capsys):
    if (ROOT / RP.TRACE).is_file():                                      # the check reads the trace of the documents
        assert main(["reproduce", "check"]) == 0
        assert "manifest: consistent" in capsys.readouterr().out
    assert main(["reproduce", "paper", "--level", "2", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "rule validation_suite" in out and "the papers on the recomputed results" in out


def test_the_pyscf_reference_comes_back_the_same_bit_for_bit():
    """Level 2 found that the threads of a run move the last digits of PySCF's energies, while the file is pinned by its
    SHA-256 (references.json): the generator runs single-threaded and rounds to 1e-11 hartree."""
    from ultrafastq.benchmarks import independent_codes as I
    d = json.loads((ROOT / "src/ultrafastq/benchmarks/data/external/pyscf_h2plus_r2.json").read_text())
    assert d["threads"] == 1 and d["rounded_decimals"] == 11
    assert all(round(v, 11) == v for row in d["energies"].values() for v in row.values())
    assert I.verify_reference("pyscf_h2plus_r2")["ok"]
    src = (ROOT / "docs" / "pyscf_h2plus.py").read_text(encoding="utf-8")
    assert 'os.environ[_v] = "1"' in src and "lib.num_threads(1)" in src



def test_the_uqdata_conversion_comes_back_the_same_bit_for_bit():
    """Level 2 found that the provenance of each converted dataset recorded the day of the run, which its content hash,
    and so the table of datasets in the supplement, covers: the conversion records the date of the library's
    conversions, and level 2 compares the reconverted files without exceptions."""
    import re

    from ultrafastq.expdata import uqdata as U
    date = re.search(r'CONVERTED = "([0-9-]+)"', (ROOT / "docs" / "convert_uqdata.py").read_text(encoding="utf-8")).group(1)
    assert {U.load_dataset(k).provenance["date"] for k in U.list_datasets()} == {date}
    rule = next(r for r in RP.load_manifest(ROOT)["rules"] if r["name"] == "uqdata")
    assert not rule["ignore"]
