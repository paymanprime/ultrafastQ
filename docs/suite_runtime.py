# SPDX-License-Identifier: MIT
"""The runtime of the validation suite, measured on the stored suite of this checkout: docs/data/suite_runtime.json.

The records, checks, run times, dependencies and tiers come from the stored suite (paper/data/validation_suite.json,
its per-record run times on one core and its dependency lists); the wall time on n cores is the length of the
longest-first schedule of those run times. Three runs are timed here: checking the stored suite for stale records,
a run with nothing changed, and a run after one validator's record is forced. The impact of a change is the number of
records whose dependencies name the target.

Usage: python docs/suite_runtime.py"""
import json
import statistics
import tempfile
import time
from pathlib import Path

from ultrafastq.benchmarks import runner

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data" / "suite_runtime.json"
IMPACT_TARGETS = ("ultrafastq.benchmarks.validation:ValidationResult", "ultrafastq.experiment", "ultrafastq.semiclassical.sfa",
                  "ultrafastq.strong_field.ionization_rates", "ultrafastq.gaussian_multimode", "ultrafastq.tdse3d",
                  "ultrafastq.benchmarks.datasets:get_benchmark", "numpy", "scipy")
FORCED = "pizzi2023"


def schedule(seconds, cores):
    """Length of the longest-first schedule of the run times on ``cores`` processes."""
    load = [0.0] * cores
    for s in sorted(seconds, reverse=True):
        load[load.index(min(load))] += s
    return max(load) if seconds else 0.0


def main():
    entries = runner.load_stored(root=ROOT)
    summary = runner.assemble(entries, list(entries))
    sec = {k: float(e["seconds"]) for k, e in entries.items()}
    longest = max(sec, key=sec.get)
    by_kind = {}
    for kind in ("def", "entry", "data", "package", "absent", "listing"):
        counts = [sum(1 for d in e["deps"] if d[0] == kind) for e in entries.values()]
        names = {d[1] for e in entries.values() for d in e["deps"] if d[0] == kind}
        by_kind[kind] = {"median": float(statistics.median(counts)), "max": max(counts), "distinct": len(names)}
    totals = [len(e["deps"]) for e in entries.values()]
    distinct = {(d[0], d[1]) for e in entries.values() for d in e["deps"]}
    modules = {d[1].partition(":")[0] for e in entries.values() for d in e["deps"] if d[0] == "def"}
    by_kind["total"] = {"median": float(statistics.median(totals)), "max": max(totals), "distinct": len(distinct),
                        "modules": len(modules)}
    tiers = runner.tiers(entries, root=ROOT)
    tiers["all"] = list(entries)
    tier_out = {}
    for name, keys in tiers.items():
        s = [sec[k] for k in keys if k in sec]
        tier_out[name] = {"records": len(s), "seconds": round(sum(s), 1), "two_cores_seconds": round(schedule(s, 2), 1),
                          "eight_cores_seconds": round(schedule(s, 8), 1)}
        if name == "heavy":
            tier_out[name]["keys"] = sorted(keys)
    with tempfile.TemporaryDirectory() as cache:
        t0 = time.perf_counter()
        stale = runner.stale_records(entries, environment_counts=False, root=ROOT)
        t_status = time.perf_counter() - t0
        t0 = time.perf_counter()
        runner.run_suite(cache=cache, stored=True, root=ROOT)
        t_nothing = time.perf_counter() - t0
        t0 = time.perf_counter()
        runner.run_suite(cache=cache, stored=True, force=[FORCED], root=ROOT)
        t_one = time.perf_counter() - t0
    out = {
        "note": "the stored suite of this checkout, its run times on one core and its dependencies; timed runs on this machine",
        "full": {"records": len(entries), "checks": summary["n_total"], "passed": summary["n_passed"],
                 "record_seconds": round(sum(sec.values()), 1), "two_cores_seconds": round(schedule(list(sec.values()), 2), 1),
                 "longest": longest, "longest_seconds": round(sec[longest], 1)},
        "deps": by_kind,
        "tiers": tier_out,
        "thresholds": {"quick_seconds": runner.QUICK_SECONDS, "heavy_seconds": runner.HEAVY_SECONDS,
                       "quick_classes": sorted(runner.QUICK_CLASSES)},
        "status": {"seconds": round(t_status, 1), "stale": len(stale)},
        "nothing_changed": {"seconds": round(t_nothing, 1)},
        "one_validator_changed": {"record": FORCED, "seconds": round(t_one, 1), "record_seconds": sec.get(FORCED)},
        "impact": {t: len(runner.impact(t, entries, root=ROOT)) for t in IMPACT_TARGETS},
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("full", "status", "nothing_changed", "one_validator_changed")}, indent=1))


if __name__ == "__main__":
    main()
