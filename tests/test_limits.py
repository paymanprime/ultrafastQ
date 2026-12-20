# SPDX-License-Identifier: MIT
"""The comparisons that the records compute beside the suite's checks (``benchmarks.limits``): the limits of validity
are stored with the suite and counted apart, and neither they nor the comparisons repeated at converged settings nor the
ones that need data their authors hold are checks."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

from ultrafastq.benchmarks import limits as L

ROOT = Path(__file__).resolve().parents[1]
STORED = json.loads((ROOT / "paper" / "data" / "validation_suite.json").read_text())


def _keys(rows):
    i = 1 + STORED["fields"].index("check")
    return {(row[0], row[i]) for row in rows}


def test_the_tables_are_disjoint_and_described():
    tables = (L.LIMITS, L.REPEATED, L.UNAVAILABLE)
    assert sum(len(t) for t in tables) == len(set().union(*tables))
    for key, (kind, what, documented) in L.LIMITS.items():
        assert kind in L.KINDS and what and documented, key
    for key, (route, why) in L.UNAVAILABLE.items():
        assert route and why, key
    assert all(L.REPEATED.values())


def test_every_entry_is_computed_by_a_record():
    source = "".join(p.read_text() for p in (ROOT / "src" / "ultrafastq" / "benchmarks").rglob("*.py") if p.name != "limits.py")
    registry = "".join(p.name for p in (ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "predictions").glob("*.json"))
    for record, check in (*L.LIMITS, *L.REPEATED, *L.UNAVAILABLE):
        if record == "predictions":                         # a check of the registry: <question>__<id of the entry>
            assert check.rpartition("__")[2] in registry, check
        else:
            assert f'"{check}"' in source or f"'{check}'" in source, (record, check)


def test_the_stored_suite_holds_the_limits_beside_its_checks():
    checks, limits = _keys(STORED["results"]), _keys(STORED["limits"])
    assert set(L.LIMITS) == limits, (sorted(set(L.LIMITS) - limits), sorted(limits - set(L.LIMITS)))
    out_of_suite = set(L.LIMITS) | set(L.REPEATED) | set(L.UNAVAILABLE)
    assert not (out_of_suite & checks), sorted(out_of_suite & checks)
    assert not (checks & limits)


def test_a_repeated_comparison_names_what_the_suite_holds():
    checks, limits = _keys(STORED["results"]), _keys(STORED["limits"])
    for key, successor in L.REPEATED.items():
        if "/" in successor and " " not in successor:
            assert tuple(successor.split("/", 1)) in checks | limits, (key, successor)


def test_split_and_status():
    rows = [NS(benchmark="solids", check="cutoff_against_ghimire_2011", passed=False),
            NS(benchmark="solids", check="breakdown_precedes_the_band_ceiling", passed=True),
            NS(benchmark="predictions", check="clamp_factor__0000", passed=True),
            NS(benchmark="predictions", check="clamp_factor__0001", passed=False),
            NS(benchmark="tdcis_xenon_hhg", check="rmt_semi_relativistic_runs", passed=False),
            NS(benchmark="uppe_against_luna", check="envelope_limit_against_luna_at_rtol_1e7", passed=False)]
    checks, limits = L.split(rows)
    assert [r.check for r in checks] == ["breakdown_precedes_the_band_ceiling", "clamp_factor__0000"]
    assert [r.check for r in limits] == ["cutoff_against_ghimire_2011", "clamp_factor__0001"]
    assert L.status("tdcis_xenon_hhg", "rmt_semi_relativistic_runs") == "unavailable"
    assert L.status("uppe_against_luna", "envelope_limit_against_luna_at_rtol_1e7") == "repeated"
    assert L.status("predictions", "anything", passed=False) == "limit" and L.status("predictions", "anything") == "check"


def test_the_counts_and_the_table():
    from ultrafastq.benchmarks.runner import assemble, unpack
    suite = assemble(unpack(STORED), [r[0] for r in STORED["records"]])
    assert suite["n_limits"] == len(suite["limits"]) == len(STORED["limits"]) and suite["n_total"] == len(STORED["results"])
    n = L.counts(suite["limits"])
    assert sum(n.values()) == suite["n_limits"] and set(n) == set(L.KINDS)
    assert not {(r.benchmark, r.check) for r in suite["results"]} & set(L.LIMITS)
    rows = L.rows(suite["limits"])
    assert [x["kind"] for x in rows] == sorted((x["kind"] for x in rows), key=list(L.KINDS).index)
    tex = L.latex(suite["limits"])
    assert tex.count("\\\\\n") == suite["n_limits"] and "_" not in tex.replace("\\_", "")
    numbers = ROOT / "paper" / "numbers.tex"            # the count the documents quote, where the checkout holds it
    assert not numbers.is_file() or f"\\newcommand{{\\nLimits}}{{{suite['n_limits']}}}" in numbers.read_text()
