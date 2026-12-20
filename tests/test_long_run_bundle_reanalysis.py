"""The independent-code runs integrated (docs/long_runs/2026-11-03_independent_codes/specification.md). Their checks
from the packaged analysis, the cells they re-score, the deposit of the returned archive, the
manifest's rules, and the merge of the bundle reproduced by the re-analysis."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _results():
    from ultrafastq.benchmarks.long_runs import set_checks
    return {r.check: r for r in set_checks("independent_codes")}


def test_the_checks_of_the_independent_code_runs():
    """38 checks from the packaged analysis (37 and the log-space emulator's check), each with its metadata; the
    failing ones are the recorded outcomes."""
    from ultrafastq.benchmarks import limits
    from ultrafastq.benchmarks.validation import _CHECK_META, KNOWN_FAILURES, RECORD_KNOWN_FAILURES
    res = _results()
    assert len(res) == 38
    for name, r in res.items():
        assert (r.benchmark, name) in _CHECK_META, name
        assert (r.passed or (r.benchmark, name) in KNOWN_FAILURES
                or limits.status(r.benchmark, name, bool(r.passed)) != "check"), name
    failed = {n for n, r in res.items() if not r.passed}
    keys = {(r.benchmark, n) for n, r in res.items()}
    in_suite = {n for n, r in res.items() if limits.status(r.benchmark, n, bool(r.passed)) == "check"}
    assert failed & in_suite == {n for (k, n) in RECORD_KNOWN_FAILURES if (k, n) in keys}   # the failed checks await requested runs
    assert len(failed) == 14
    # Helium not converged at l_max 4-8, N2 and CO converged; tRecX's field read back with the library's sign
    assert not res["he_converged_in_l_max"].passed and res["he_converged_in_l_max"].computed == pytest.approx(0.420, abs=1e-3)
    assert res["n2_co_converged_in_l_max"].passed and res["n2_co_converged_in_l_max"].computed < 0.02
    assert res["trecx_field_read_back"].passed and res["trecx_field_read_back"].computed < 1e-6
    assert not res["channels_against_trecx"].passed and not res["tddft_lines_ran"].passed
    assert res["runner_inputs_valid"].passed and res["runner_inputs_valid"].computed == 8
    # The four checks stated before the runs hold; the 3D share far below the SFA's
    for name in ("momentum_balance_1pct", "l_max_converged_1e14", "l_max_converged_2e14", "m_max_converged"):
        assert res[name].passed, name
    assert res["share_against_the_sfa"].computed == pytest.approx(0.0319 - 0.2240, abs=1e-3)
    # The norm overshoot, the step converged, the ladder not evaluated, the energies variational
    assert not res["norm_at_most_1_plus_1e-5"].passed and res["norm_at_most_1_plus_1e-5"].computed == pytest.approx(7.285e-5, rel=1e-3)
    assert res["step_converged_1e-3"].passed and res["energies_descend_the_ladder"].passed
    # the emulators, the time-bin chains and Maxwell-Bloch
    assert res["emulated_within_2sigma_64"].computed == pytest.approx(2.14, abs=0.01) and res["pce_within_2sigma_64"].passed
    assert res["bond_converged_1e-3"].passed and res["bond_converged_1e-3"].computed < 1e-8
    assert res["hermitian_within_4sigma"].computed > 100 and res["gain_scan_finite"].computed == 2
    assert res["saturation_broadening_hermitian"].passed and res["saturation_broadening_phenomenological"].passed
    assert not res["gain_narrowing_hermitian"].passed and res["output_shorter_than_pump_hermitian"].passed
    # the Bell test and SiH4
    assert not res["rmt_semi_relativistic_runs"].passed
    assert res["beat_in_the_measured_bracket"].computed == pytest.approx(1.458, abs=1e-3)
    assert res["the_bases_bracket_the_measurement"].passed and res["modes_by_symmetry"].computed == 8
    assert res["decoherence_within_15fs"].computed == pytest.approx(21.26, abs=0.01)


def test_the_cells_the_independent_code_runs_decide():
    from ultrafastq.hierarchy import consistency_matrix
    cells = {c.id: c for c in consistency_matrix()}
    nd = cells["nondipole-3d-longitudinal"]
    assert nd.status == "documented" and nd.check == "photon_momentum_share/share_against_the_sfa"
    assert nd.difference == pytest.approx(-0.192, abs=1e-3) and "l_max 80" in nd.parameters
    for cid, check, status in (("molecular-channels-trecx", "molecular_channels_against_trecx/channels_against_trecx", "pending"),
                               ("tddft-tdcis", "tddft_lines/six_lines_ran_and_read_back", "documented")):      # Octopus ran since
        assert cells[cid].status == status and cells[cid].check == check, cid
    assert "fail their acceptance" in cells["tddft-tdcis"].detail and cells["tddft-tdcis"].difference == pytest.approx(8.07, abs=0.01)
    assert "COLUMBUS" in cells["molecular-channels-trecx"].detail and "Octopus 15.1" in cells["tddft-tdcis"].detail


def test_the_deposit_of_the_independent_code_runs():
    from ultrafastq.data import deposits
    d = deposits()["long-runs-2026-11-03-independent-codes"]
    assert d.status == "staged" and d.size == 13513910 and [f.name for f in d.files] == ["ultrafastQ_phase_c_results.zip"]
    assert d.files[0].sha256 == "27aae4ae5d4431c64b2eb56b622320b9754e0311c561a14b3f3f2ccc480f8ea4"
    assert all((ROOT / p).exists() for p in d.derived) and d.derived_by == "docs/long_runs/2026-11-03_independent_codes/extract.py"


def test_the_reanalysis_reproduces_the_bundles_merge():
    """docs/long_runs/2026-11-03_independent_codes/analysis.py recomputes the merge's measures from the extracts: the verdicts of summary_phase_c.json
    and its values within 1e-6 (the emulators' fits within their round-off)."""
    p = ROOT / "docs/long_runs/2026-11-03_independent_codes/data/derived.json"
    if not p.is_file():
        pytest.skip("the extracts of the independent-code runs are not in this checkout")
    d = json.loads(p.read_text())
    assert d["merge"]["verdicts_equal"] and d["merge"]["largest_relative_difference"] < 1e-6
    assert set(d["merge"]["failed_checks"]) == {"pc4/check_norm_at_most_1_plus_1e-5", "pc5/check_emulated_within_2sigma_64",
                                                "pc7/check_hermitian_within_4sigma"}
    assert d["runs"]["task_lines"] == 573 and d["runs"]["core_hours"] == pytest.approx(414.4, abs=0.1)
    packaged = json.loads((ROOT / "src/ultrafastq/benchmarks/data/long_runs/2026-11-03_independent_codes.json").read_text())
    assert packaged == d


def test_the_manifest_has_the_rules_of_the_runs():
    from ultrafastq import reproduce as RP
    rules = {r["name"]: r for r in RP.load_manifest(ROOT)["rules"]}
    assert rules["independent_codes_analysis"]["level"] == 2 and rules["independent_codes_runs"]["level"] == 3
    assert "independent_codes_analysis" in rules["validation_suite"]["after"]
    assert "src/ultrafastq/benchmarks/data/long_runs/2026-11-03_independent_codes.json" in rules["independent_codes_analysis"]["outputs"]
