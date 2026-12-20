"""The authors' decisions as switches: the defaults are the authors' readings; each alternative changes the verdicts
that follow it and is reported beside the default, the reading stated before the runs among them."""
import pytest

from ultrafastq.benchmarks import decisions as D
from ultrafastq.benchmarks.long_runs import set_checks
from ultrafastq.benchmarks.long_runs._common import analysis


def _checks(names):
    rs = set_checks("converged_plateau") + set_checks("tdcis_uppe_orbits")
    return {r.check: r for r in rs if r.check in names}


NAMES = ("end_at_2p8_isat_on_the_grid", "end_at_2p8_isat_against_the_surface", "hydrogen_level_certified_by_eight_replicas",
         "norm_at_most_one", "norm_and_depletion")
DECIDED = NAMES[2:]                                             # the checks that the authors' readings decide
STATED = {"depleted_shot_end": "drop", "ensemble_level": "spread", "norm_tolerance": "fixed", "table_depletion": "stated"}


def test_defaults_and_selection(monkeypatch):
    monkeypatch.delenv(D.ENV, raising=False)
    assert D.is_default() and D.choices() == {k: d.default for k, d in D.DECISIONS.items()}
    assert D.choices() == {"depleted_shot_end": "drop", "ensemble_level": "standard_error", "norm_tolerance": "steps",
                           "table_depletion": "trimmed"}
    with D.use(table_depletion="stated") as c:
        assert c["table_depletion"] == "stated" and not D.is_default()
    assert D.is_default()
    monkeypatch.setenv(D.ENV, "ensemble_level=spread, norm_tolerance=fixed")
    assert D.current("ensemble_level") == "spread" and D.current("norm_tolerance") == "fixed"
    with D.use(ensemble_level="standard_error"):             # an override beats the environment
        assert D.current("ensemble_level") == "standard_error"
    for bad, exc in (("nope=1", KeyError), ("table_depletion=sometimes", ValueError), ("table_depletion", ValueError)):
        monkeypatch.setenv(D.ENV, bad)
        with pytest.raises(exc):
            D.current("table_depletion")
    with pytest.raises(ValueError):
        with D.use(depleted_shot_end="median"):
            pass
    assert "default" in D.describe("depleted_shot_end", "drop") and "2.5 decades" in D.describe("depleted_shot_end", "drop", full=True)
    for name, option in STATED.items():                         # the reading stated before the runs says so
        assert "stated before the runs" in D.DECISIONS[name].options[option], name


def test_the_default_readings_are_the_authors(monkeypatch):
    monkeypatch.delenv(D.ENV, raising=False)
    r = _checks(NAMES)
    assert all(r[n].passed for n in DECIDED)
    assert not any(r[n].passed for n in NAMES if n not in DECIDED)      # the depleted end awaits its requested run
    assert r["hydrogen_level_certified_by_eight_replicas"].computed == pytest.approx(0.650, abs=0.002)
    assert r["norm_at_most_one"].computed == pytest.approx(1.37e-12, rel=0.01) and r["norm_and_depletion"].computed < 0.7
    assert all("(default)" in r[n].detail for n in NAMES)


def test_the_readings_stated_before_the_runs(monkeypatch):
    monkeypatch.delenv(D.ENV, raising=False)
    with D.use(**STATED):
        r = _checks(NAMES)
        assert not any(r[n].passed for n in NAMES)
        assert r["hydrogen_level_certified_by_eight_replicas"].computed == pytest.approx(5.56, abs=0.01)
        assert r["norm_at_most_one"].computed == pytest.approx(1.37e-12, rel=0.01)
        assert all("(alternative)" in r[n].detail for n in DECIDED)


def test_alternatives_change_only_their_verdicts(monkeypatch):
    monkeypatch.delenv(D.ENV, raising=False)
    with D.use(depleted_shot_end="midpoint"):
        r = _checks(NAMES)
        assert all(r[n].passed for n in NAMES) and all("(alternative)" in r[n].detail for n in NAMES[:2])
        assert r["end_at_2p8_isat_on_the_grid"].computed == pytest.approx(10.98, abs=0.02)        # the end in Up
    with D.use(table_depletion="below_isat"):
        assert _checks(NAMES)["norm_and_depletion"].passed
    with D.use(table_depletion="stated"):
        r = _checks(NAMES)
        assert not r["norm_and_depletion"].passed and all(r[n].passed for n in DECIDED[:2])


def test_the_table_rebuild_reproduces_the_merge():
    d = analysis("2026-10-22_tdcis_uppe_orbits")["decisions"]["pb7_table"]
    assert d["full"]["reproduces_the_merge"] and d["full"]["quantile_95"] == pytest.approx(0.7605, abs=1e-4)
    assert d["trimmed"]["intensities"] == 21 and d["trimmed"]["depletion_max"] < 0.7 and d["trimmed"]["quantile_95"] <= 1.0
    assert d["verdict"] == {"stated": "inconsistent", "trimmed": "consistent", "below_isat": "consistent"}


def test_the_cell_and_the_certificate_follow_the_decisions(monkeypatch):
    monkeypatch.delenv(D.ENV, raising=False)
    from ultrafastq.benchmarks.certificate_policy import audit
    from ultrafastq.hierarchy.consistency import consistency_matrix

    def cell():
        return next(c for c in consistency_matrix() if c.id == "response-table-3d")

    def item():
        return next(i for i in audit() if i["id"] == "3d_clamp_replicas")
    assert cell().status == "consistent" and cell().difference == pytest.approx(0.768, abs=0.001)
    it = item()
    assert it["certificate"]["converged"] and it["decision"]["certified"] == {"spread": False, "standard_error": True}
    with D.use(table_depletion="stated", ensemble_level="spread"):
        assert cell().status == "inconsistent" and not item()["certificate"]["converged"]


def test_the_stored_suite_holds_the_defaults(tmp_path):
    from ultrafastq.benchmarks.runner import write_stored
    with D.use(norm_tolerance="fixed"):
        with pytest.raises(RuntimeError):
            write_stored({}, path=tmp_path / "suite.json")


def test_the_decisions_page_is_current():
    from pathlib import Path
    page = Path(__file__).resolve().parents[1] / "docs" / "decisions.md"
    assert page.read_text(encoding="utf-8") == D.markdown(), "regenerate docs/decisions.md (benchmarks.decisions.markdown)"
    R = D.readings()
    assert R["table_depletion"]["trimmed"]["cell response-table-3d"]["status"] == "consistent"
    assert not R["norm_tolerance"]["fixed"]["attoclock_3d/norm_at_most_one"]["passed"]
