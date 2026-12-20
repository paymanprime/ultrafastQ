"""The prediction registry (scoring rules fixed at registration, outcomes apart, withdrawal, calibration)."""
import math

import pytest

from ultrafastq.benchmarks import predictions as P
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec

BUDGET = {"contributions": [{"name": "numerics", "kind": "numerical", "low": 0.1, "high": 0.1, "correlated_with": [], "note": ""}]}


def _sc(i=1.0):
    return Scenario(DriverSpec("bsv", 1e14 * i, omega_au=0.057), TargetSpec("atom", "Ar"), conditions={"photons_per_pulse": 1e12})


def _m(value, low=0.0, high=0.0):
    return P.Measurement(value, low, high, source="test measurement")


def _reg(tmp_path, value=1.0, scoring=None, i=1.0):
    reg = P.PredictionRegistry(tmp_path / "reg")
    e = P.register_prediction("macroscopic_harmonic_g2", _sc(i), value=value, budget=BUDGET, target_experiment="x", registry=reg, scoring=scoring,
                              uncertified_reason="a test")
    return reg, e


def test_the_scoring_rule_is_fixed_at_registration(tmp_path):
    reg, e = _reg(tmp_path)
    assert e["registration"]["scoring"] == {"rule": "pull", "k": 2.0}
    with pytest.raises(ValueError, match="fixed at registration"):
        P.score_prediction(e["id"], _m(1.25, 0.05, 0.05), k=3.0, registry=reg)
    s = P.score_prediction(e["id"], _m(1.25, 0.05, 0.05), registry=reg)
    assert s["scoring_rule_source"] == "registration" and s["k"] == 2.0 and s["outcome"] == "inconsistent"
    with pytest.raises(ValueError):
        P.validate_scoring({"rule": "pull", "k": -1})
    with pytest.raises(ValueError):
        P.validate_scoring({"rule": "interval", "level": 0.9})


def test_scoring_writes_an_outcome_and_never_changes_the_entry(tmp_path):
    reg, e = _reg(tmp_path)
    f = reg.path / f"{e['id']}.json"
    before = f.read_bytes()
    P.score_prediction(e["id"], _m(1.05, 0.05, 0.05), registry=reg)
    assert f.read_bytes() == before and len(list((reg.path / "outcomes").glob("*.json"))) == 1
    got = reg.get(e["id"])
    assert len(got["scores"]) == 1 and reg.verify(got) and len(reg.entries()) == 1


def test_entries_registered_before_the_rules_use_the_documented_default(tmp_path):
    reg = P.PredictionRegistry(tmp_path / "old")
    e = reg.add({"question": "q", "value": 1.0, "budget": BUDGET, "units": ""})                  # no "scoring" field
    s = P.score_prediction(e["id"], _m(1.1), registry=reg)
    assert s["scoring_rule"] == P.DEFAULT_SCORING and "without a scoring block" in s["scoring_rule_source"]


def test_withdrawal(tmp_path):
    reg, e = _reg(tmp_path)
    with pytest.raises(ValueError, match="reason"):
        P.withdraw_prediction(e["id"], " ", registry=reg)
    w = P.withdraw_prediction(e["id"], "the experiment changed its target", registry=reg)
    assert w["withdrawn"]["reason"] and P.prediction_status(w, set()) == "withdrawn"
    with pytest.raises(ValueError, match="already withdrawn"):
        P.withdraw_prediction(e["id"], "again", registry=reg)
    with pytest.raises(ValueError, match="withdrawn"):
        P.score_prediction(e["id"], _m(1.0, 0.1, 0.1), registry=reg)
    reg2, e2 = _reg(tmp_path / "b")
    P.score_prediction(e2["id"], _m(1.0, 0.1, 0.1), registry=reg2)
    with pytest.raises(ValueError, match="outcome stands"):
        P.withdraw_prediction(e2["id"], "too late", registry=reg2)


def test_interval_and_log_score_rules(tmp_path):
    reg, e = _reg(tmp_path, scoring={"rule": "interval", "level": 0.68})
    s = P.score_prediction(e["id"], _m(1.12), registry=reg)                          # z = 1.2: outside the 68 % interval
    assert s["outcome"] == "inconsistent" and s["within_95"] and not s["within_68"]
    reg2, e2 = _reg(tmp_path / "b", scoring={"rule": "log_score"})
    s2 = P.score_prediction(e2["id"], _m(1.0), registry=reg2)
    assert s2["outcome"] == "scored" and abs(s2["log_score"] + math.log(0.1 * math.sqrt(2 * math.pi))) < 1e-12


def test_calibration(tmp_path):
    reg = P.PredictionRegistry(tmp_path / "cal")
    for i, m in enumerate((1.05, 1.15, 1.25)):                                         # z = 0.5, 1.5, 2.5 (sigma 0.1)
        e = P.register_prediction("macroscopic_harmonic_g2", _sc(1.0 + i), value=1.0, budget=BUDGET, target_experiment="x", registry=reg,
                                  uncertified_reason="a test")
        P.score_prediction(e["id"], _m(m), registry=reg)
    ranges = {"contributions": [{"name": "model", "kind": "model", "low": 0.1, "high": 0.1}]}
    e = P.register_prediction("macroscopic_harmonic_g2", _sc(9.0), value=1.0, budget=ranges, target_experiment="x", registry=reg,
                              uncertified_reason="a test")
    P.score_prediction(e["id"], _m(1.05), registry=reg)                                # an exact value against a range: no interval
    c = P.prediction_calibration(reg)["overall"]
    assert c["n"] == 4 and c["n_probabilistic"] == 3 and c["n_range_only"] == 1 and c["range_only_within"] == 1
    assert abs(c["coverage_68"] - 1 / 3) < 1e-12 and abs(c["coverage_95"] - 2 / 3) < 1e-12 and c["inconsistent"] == 1
    assert c["mean_log_score"] is not None and math.isfinite(c["mean_log_score"])


def test_detector_contributions_combine_in_quadrature():
    b = {"contributions": [{"name": "a", "kind": "detector", "low": 0.3, "high": 0.3}, {"name": "b", "kind": "statistical", "low": 0.4, "high": 0.4}]}
    sl, sh, rl, rh = P._sides(b)
    assert abs(sl - 0.5) < 1e-12 and abs(sh - 0.5) < 1e-12 and rl == rh == 0.0


def test_the_project_registry_is_unchanged_by_the_new_rules():
    """Every entry of the project's registry verifies, none is withdrawn, and every outcome file belongs to an entry."""
    reg = P.project_registry()
    ents = reg.entries()
    assert ents and all(reg.verify(e) for e in ents) and not any(e["withdrawn"] for e in ents)
    assert not (reg.path / "outcomes").exists() or all(f.stem.split("__")[0] in {e["id"] for e in ents} for f in (reg.path / "outcomes").glob("*.json"))


def test_a_stated_value_of_an_unregistered_quantity_registers(tmp_path):
    """A registered certifiable question without certificates is still refused."""
    reg = P.PredictionRegistry(tmp_path / "reg")
    e = P.register_prediction("my_quantity", _sc(), value=1.0, budget=P.stated_tolerance(1.0, relative=0.1),
                              target_experiment="x", registry=reg)
    assert e["registration"]["question"] == "my_quantity" and reg.verify(reg.get(e["id"]))
    assert "uncertified_reason" not in e["registration"]
    with pytest.raises(ValueError, match="certifiable"):
        P.register_prediction("macroscopic_harmonic_g2", _sc(), value=3.8, target_experiment="x", registry=reg)
