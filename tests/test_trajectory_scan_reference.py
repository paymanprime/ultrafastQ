"""The xenon, RMT and absorber runs integrated (docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md). Their
checks from the packaged analysis, the cells and the certificate they decide, the two checks
that follow the authors' decisions, the deposit of the returned archive, the trajectory scan's reference ingested from
the rerun, and the manifest's orders, tolerances and ignore lists that level 2 on the cluster asked for."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _results():
    from ultrafastq.benchmarks.long_runs import set_checks
    return {r.check: r for r in set_checks("xenon_rmt_absorbers")}


def test_the_checks_of_the_runs():
    """32 checks from the packaged analysis, each with its metadata; the failing ones are the recorded outcomes."""
    from ultrafastq.benchmarks import limits
    from ultrafastq.benchmarks.validation import _CHECK_META, KNOWN_FAILURES, RECORD_KNOWN_FAILURES
    res = _results()
    assert len(res) == 32
    for name, r in res.items():
        assert (r.benchmark, name) in _CHECK_META, name
        assert (r.passed or (r.benchmark, name) in KNOWN_FAILURES
                or limits.status(r.benchmark, name, bool(r.passed)) != "check"), name
    failed = {n for n, r in res.items() if not r.passed}
    keys = {(r.benchmark, n) for n, r in res.items()}
    in_suite = {n for n, r in res.items() if limits.status(r.benchmark, n, bool(r.passed)) == "check"}
    assert failed & in_suite == {n for (k, n) in RECORD_KNOWN_FAILURES if (k, n) in keys}   # the failed checks await requested runs
    assert len(failed) == 14
    # The enhancement within half a decade, the runs saturated, RMT 6.0 dB from TDCIS
    assert res["enhancement_within_half_a_decade"].passed
    assert res["enhancement_within_half_a_decade"].computed == pytest.approx(abs(__import__("math").log10(0.4368)), abs=1e-3)
    assert not res["strong_field_runs_below_saturation"].passed and res["strong_field_runs_below_saturation"].computed == pytest.approx(0.4223, abs=1e-4)
    assert res["rmt_and_tdcis_harmonics_within_3db"].computed == pytest.approx(6.00, abs=0.01)
    assert res["rmt_ground_population_agrees"].passed and res["rmt_ground_population_agrees"].computed < 1e-4
    # Luna.jl at rtol 1e-9 not yet decided, the envelope limit consistent
    assert res["envelope_cell_decided_at_rtol_1e9"].computed == pytest.approx(3.124e-4, rel=1e-3)
    assert res["envelope_limit_against_luna_at_rtol_1e9"].passed and res["envelope_limit_against_luna_at_rtol_1e9"].computed < 0.02
    # Not the absorber; S2's rule suffices
    assert not res["absorber_tested_as_the_cause"].passed and res["absorber_tested_as_the_cause"].computed == pytest.approx(0.643, abs=1e-3)
    assert res["absorber_rule_2p5_suffices"].passed and res["wider_absorber_reproduces_the_converged_grid"].passed
    # Xenon certified by replicas 3 and 4
    # ... through the standard error of the four replicas' mean (the authors' reading of ensemble_level)
    assert res["xenon_level_certified_by_four_replicas"].passed and res["xenon_level_certified_by_four_replicas"].computed == pytest.approx(0.2723, abs=1e-4)
    # One pair certified, one not
    assert res["strong_node_at_1p16e15_certified"].passed and res["strong_node_at_1p16e15_certified"].computed == 0.0
    assert res["strong_node_at_2p5e15_certified"].computed == pytest.approx(26.25)
    # The codes with the wider absorber, the absorber converged, the exact reading of the (r, z, t) BSV runs
    assert res["codes_within_1db_with_the_wider_absorber"].computed == pytest.approx(1.099, abs=1e-3)
    assert res["absorber_converged"].passed
    assert res["rzt_bsv_end_with_the_exact_reading"].computed == pytest.approx(12.0)
    assert res["interpolated_reading_reproduces_the_headroom_runs"].passed and res["interpolated_reading_reproduces_the_headroom_runs"].computed == 0.0
    assert res["the_box_does_not_shape_the_comparison"].computed == pytest.approx(3.871, abs=1e-3)
    assert res["exact_amplitudes_converged_in_the_step"].passed
    # The orders of the manifest, the container and the workflows
    assert res["rule_orders_in_the_manifest"].passed and res["container_runs_the_smoke_records_with_2_24_0"].passed
    assert res["workflows_accept_on_the_cluster_with_2_24_0"].passed


def test_the_decisions_follow_into_the_runs(monkeypatch):
    """the xenon, RMT and absorber runs' end in the surface passes with the midpoint end; xenon's level is certified
    under both readings of ensemble_level; the defaults are the stated readings."""
    from ultrafastq.benchmarks import decisions as D
    monkeypatch.delenv(D.ENV, raising=False)
    assert "photoelectron_plateau_3d" in D.AFFECTED_RECORDS
    assert "photoelectron_plateau_3d/end_at_1p4_isat_against_the_surface" in D.DECISIONS["depleted_shot_end"].affects
    assert "certificate 3d_noble_gas_clamp" in D.DECISIONS["ensemble_level"].affects
    r = _results()
    assert not r["end_at_1p4_isat_against_the_surface"].passed and "drop (default)" in r["end_at_1p4_isat_against_the_surface"].detail
    with D.use(depleted_shot_end="midpoint"):
        m = _results()["end_at_1p4_isat_against_the_surface"]
        assert m.passed and m.computed == pytest.approx(0.0134, abs=1e-4)
    with D.use(ensemble_level="spread"):                     # the reading stated before the runs: replicas 3 and 4
        x = _results()["xenon_level_certified_by_four_replicas"]
        assert x.passed and x.computed == pytest.approx(0.25)


def test_the_cells_and_the_certificate_the_runs_decide():
    from ultrafastq.benchmarks.certificate_policy import audit
    from ultrafastq.hierarchy import consistency_matrix
    cells = {c.id: c for c in consistency_matrix()}
    from ultrafastq.benchmarks.long_runs import set_checks
    # the convergence-partner runs score again the cells that these runs left undecided or at unconverged settings
    expect = {"tdcis-xenon-hhg-enhancement": "inconsistent", "tdcis-xenon-hhg-rmt": "inconsistent", "tdcis-argon-channels": "documented",
              "uppe-luna": "consistent", "uppe-luna-envelope-limit": "consistent", "peak-model-rzt-bsv": "inconsistent",
              "peak-model-rzt-coherent": "inconsistent", "fewmode-ensemble": "inconsistent"}
    ids = {f"{r.benchmark}/{n}" for n, r in _results().items()} | {f"{r.benchmark}/{r.check}" for r in set_checks("convergence_partners")}
    for cid, status in expect.items():
        assert cells[cid].status == status, (cid, cells[cid].status)
        assert cells[cid].check in ids, cells[cid].check
    assert "the xenon, RMT and absorber runs of 2026-10-31" in cells["3d-qprop-harmonics"].detail
    assert cells["tdcis-xenon-hhg-rmt"].difference == pytest.approx(5.26, abs=0.01) and "6.00 dB" in cells["tdcis-xenon-hhg-rmt"].detail
    xe = next(i for i in audit() if i["id"] == "3d_noble_gas_clamp")
    assert xe["assessment"]["verdict"] == "meets the policy" and xe["certificate"]["observable"] == [39.625, 39.875]


def test_the_deposit_of_the_runs():
    from ultrafastq.data import deposits
    d = deposits()["long-runs-2026-10-31-xenon-rmt-absorbers"]
    assert d.status == "staged" and d.size == 22000408 and [f.name for f in d.files] == ["ultrafastQ_round11_results.zip"]
    assert d.files[0].sha256 == "363a56ad1b9de358ed6285070beb34e8caf99b93f4b438d539a07d0b7497e51c"
    assert all((ROOT / p).exists() for p in d.derived) and d.derived_by == "docs/long_runs/2026-10-31_xenon_rmt_absorbers/extract.py"


def test_the_trajectory_scan_reference_is_the_rerun():
    """The 96 runs and the summary of the rerun are the stored reference of the trajectory scan; the trajectory-level
    runs' two node-study runs stay."""
    raw = ROOT / "docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/raw/traj_r11.json"
    if not raw.is_file():
        pytest.skip("the extracts of the xenon, RMT and absorber runs are not in this checkout")
    traj = json.loads(raw.read_text())
    runs = {k.split("/", 1)[1]: v for k, v in traj.items() if k.startswith("runs_traj/") and not k.endswith(".prov.json")}
    assert len(runs) == 96
    stored = ROOT / "docs/long_runs/2026-09-26_trajectory_level/data/runs_traj"
    for name, r in runs.items():
        assert json.loads((stored / name).read_text()) == r, name
    assert json.loads((ROOT / "docs/long_runs/2026-09-26_trajectory_level/data/traj_summary.json").read_text()) == traj["traj_summary.json"]
    assert (stored / "M4_adk_I2.000e+14_n24_s0.json").is_file()
    assert json.loads((stored / "M4_adk_x0.35_n384_s0.json").read_text())["end"] == pytest.approx(68.97, abs=0.01)
    assert "replace the trajectory-level runs' reference" in (ROOT / "docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/ingest_trajectory_r11.md").read_text()


def test_the_manifest_takes_level_2s_findings():
    """The three reads level 2 found without the order run after their producers; the tolerances and ignore lists that
    take the platform's round-off; the rules of the runs."""
    from graphlib import TopologicalSorter

    from ultrafastq import reproduce as RP
    rules = {r["name"]: r for r in RP.load_manifest(ROOT)["rules"]}
    assert "engines_orbits" in rules["engines_full_tail_tdse"]["after"]
    assert {"engines_orbits", "engines_orbits_tdse3d"} <= set(rules["engines_caustics"]["after"])
    assert "native_tdse3d_analysis" in rules["engines_rzt_exact_reading"]["after"]
    list(TopologicalSorter({n: set(r["after"]) for n, r in rules.items()}).static_order())
    v = rules["validation_suite"]
    assert v["compare"] == "suite" and v["rtol"] == pytest.approx(1e-4) and "xenon_rmt_absorbers_analysis" in v["after"]
    assert v["ignore"] == ["engines_response_table/exact_coefficient_is_the_sfa_amplitude"]
    assert {"wigner_moyal_n256", "r64_gauss_hermite_full_kernel"} <= set(rules["positive_p_gauge"]["ignore"])
    assert rules["xenon_rmt_absorbers_analysis"]["level"] == 2 and rules["xenon_rmt_absorbers_runs"]["level"] == 3
    assert {"converged_plateau_analysis", "tdcis_uppe_orbits_analysis"} <= set(rules["xenon_rmt_absorbers_analysis"]["after"])
    # the exact solution's comparison is a stored record (the engine's earlier start; the requested runs recomputes it)
    stored = {p for e in RP.load_manifest(ROOT)["stored"] for p in e["paths"]}
    assert {"src/ultrafastq/benchmarks/data/engines/expansion_routes.json", "src/ultrafastq/benchmarks/data/engines/expansion_exact_partners.json"} <= stored
    assert "docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/ingest_trajectory_r11.md" in rules["xenon_rmt_absorbers_runs"]["outputs"]


def test_a_suite_rule_ignores_the_named_checks():
    """The suite comparison of a level-2 rule leaves the values of the checks its ignore list names out (listed as
    ignored) and still compares their verdicts."""
    from types import SimpleNamespace as NS

    from ultrafastq import reproduce as RP
    old = {"results": [NS(benchmark="a", check="x", computed=0.11, passed=True), NS(benchmark="a", check="y", computed=1.0, passed=True)]}
    new = {"results": [NS(benchmark="a", check="x", computed=0.14, passed=True), NS(benchmark="a", check="y", computed=1.5, passed=True)]}
    c = RP.compare_suites(old, new)
    assert [d[0] for d in c["differ"]] == ["a/x", "a/y"] and not c["ignored"]
    c = RP.compare_suites(old, new, ignore=["a/x"])
    assert [d[0] for d in c["differ"]] == ["a/y"] and [d[0] for d in c["ignored"]] == ["a/x"] and c["max_rel"] == pytest.approx(1 / 3)
    new["results"][0].passed = False
    assert RP.compare_suites(old, new, ignore=["a/x"])["verdict_changed"] == [["a/x", True, False]]
