"""The convergence-certificate policy and its enforcement."""
import pytest

from ultrafastq.benchmarks import certificate_policy as P
from ultrafastq.benchmarks import claims as C


def _cert(obs, schedule=(16, 24), parameter="n_nodes", tol=1.0, converged=True):
    return {"parameter": parameter, "schedule": list(schedule), "observable": list(obs), "tolerance": tol, "converged": converged}


def test_the_policy_holds_the_plan_tolerances():
    assert P.POLICY["driver_ensemble"].observables["end"][:2] == (1.0, "absolute")
    assert P.POLICY["sfa"].observables["end"][0] == 0.1 and P.POLICY["tdse3d"].observables["depletion"][:2] == (0.01, "relative")
    assert P.POLICY["fock"].observables["R"][:2] == (0.01, "relative") and P.POLICY["macroscopic"].observables["end"][0] == 0.5
    assert set(P.QUESTION_POLICY) >= {"ensemble_cutoff", "harmonic_statistics", "attosecond_timing_jitter"}


def test_the_precision_rule():
    assert P.supported_decimals(_cert([5.6833, 5.7939])) == 1          # a last change of 0.11 supports one decimal
    assert P.supported_decimals(_cert([3.7616, 3.7674])) == 2
    assert P.supported_decimals(_cert([119.06, 119.90])) == 0
    assert P.supported_decimals(_cert([1.291, 1.291])) is None


def test_assess():
    assert P.assess(_cert([90.0, 90.5]), "driver_ensemble", "end")["verdict"] == "meets the policy"
    loose = P.assess(_cert([90.0, 90.5], tol=3.0), "driver_ensemble", "end")      # run looser, but its change meets the policy
    assert loose["verdict"] == "meets the policy" and "looser" in loose["notes"][0]
    assert P.assess(_cert([90.0, 91.5], tol=3.0), "driver_ensemble", "end")["verdict"] == "below the policy"
    assert P.assess(_cert([90.0, 90.5], parameter="dt"), "driver_ensemble", "end")["verdict"] == "below the policy"
    assert P.assess(_cert([90.0, 90.5], schedule=(16, 20)), "driver_ensemble", "end")["verdict"] == "below the policy"
    assert P.assess(_cert([90.0, 93.0], converged=False), "driver_ensemble", "end")["verdict"] == "not converged"


def test_the_stored_certificates_against_the_policy():
    for q in ("harmonic_statistics", "conditional_driver", "electron_clamp", "solid_clamp_share", "two_centre_minimum",
              "macroscopic_harmonic_g2", "attosecond_timing_jitter"):
        assert P.assess_question(q)["verdict"] == "meets the policy", q
    # the time sampling meets the SFA row; the Monte Carlo over shots (4 seeds at n and 2n shots) does not converge at
    # the default 128 shots: the standard error over the seeds exceeds the tolerance
    a = P.assess_question("ensemble_cutoff")
    assert a["verdict"] == "not converged" and len(a["parts"]) == 2
    assert a["parts"][0]["verdict"] == "meets the policy" and a["parts"][1]["verdict"] == "not converged"
    shots = next(c for c in a["certificates"] if c["parameter"] == "n_samples")
    assert shots["schedule"] == [128, 256] and "4 seeds" in shots["note"] and "standard error" in shots["note"]


def test_an_answer_is_printed_at_the_precision_of_its_least_converged_certificate():
    assert P.question_decimals([_cert([1.0, 1.004]), _cert([2.0, 2.3])]) == 0
    assert P.question_decimals([_cert([1.0, 1.0])]) is None


def test_claims_are_printed_at_the_precision_their_certificates_support():
    by = {c.id: c for c in C.CLAIMS}
    assert C.certified_format(by["claim:c1_g2_h19"]) == "{:.1f}"            # 5.79 is printed 5.8: the last change was 0.11
    assert C.certified_format(by["claim:c6_g2_prediction"]) == "{:.3f}"     # the exact focal average: last change 3e-4
    assert C.certified_format(by["claim:c7_jitter_prediction"]) == "{:.0f}"
    assert C.certified_format(by["claim:c2_u_given_click"]) == by["claim:c2_u_given_click"].fmt
    assert C.certified_format(by["claim:n_checks"]) == by["claim:n_checks"].fmt


def _node_comparison():
    """The node series of hydrogen's 3D level, as its record computes it: a comparison that does not converge in the
    node count, which the suite repeats with the level certified by replicas (``benchmarks.limits.REPEATED``)."""
    from ultrafastq.benchmarks.validation import _VALIDATORS, _apply_meta, _load_survey_records
    _load_survey_records()
    return next(_apply_meta(r) for r in _VALIDATORS["tdse3d_hydrogen"]() if r.check == "the_3d_level_is_node_stable")


def test_the_3d_node_comparison_is_unconverged_and_the_suite_holds_none(validation_suite):
    from ultrafastq.benchmarks import limits as L
    r = _node_comparison()
    assert r.passed and r.certificate and r.certificate["converged"] is False
    status, why = P.check_status(r)
    assert status == "unconverged" and "did not converge" in why
    assert L.status(r.benchmark, r.check) == "repeated"       # the suite holds the level certified by its replicas
    st = P.suite_status(validation_suite)
    assert not st["unconverged_checks"] and st["unconverged"] == 0
    uncertified = {(x["record"], x["check"]) for x in L.rows(validation_suite["limits"]) if x["kind"] == "uncertified"}
    assert {("tdse3d_clamp_factor", "importance_stratified_c_lies_in_the_node_band"),    # reported as limits
            ("tdse3d_clamp_factor", "the_3d_extension_is_largest_at_the_lowest_mean"),
            ("tdse3d_clamp_factor", "argon_and_xenon_c_with_one_replica"),
            ("tdse3d_clamp_factor", "strong_node_at_2p5e15_certified_in_l_max_and_the_step")} <= uncertified
    assert uncertified == {k for k, v in L.LIMITS.items() if v[0] == "uncertified"}      # every one of them is computed
    assert st["passed"] + st["failed"] + st["unconverged"] + st["skipped"] == len(validation_suite["results"])


def test_a_check_that_needs_a_certificate_and_has_none_is_unconverged(monkeypatch):
    from ultrafastq.benchmarks.validation import ValidationResult
    r = ValidationResult("rec", "chk", True, 1.0, "x")
    assert P.check_status(r)[0] == "passed"
    monkeypatch.setitem(P.REQUIRES_CERTIFICATE, ("rec", "chk"), ("driver_ensemble", "end"))
    assert P.check_status(r) == ("unconverged", "the check reports an expensive result and carries no certificate")
    assert P.check_status(ValidationResult("rec", "chk", False, 1.0, "x"))[0] == "failed"


def test_a_skipped_check_is_not_a_pass():
    """"""
    from ultrafastq.benchmarks.validation import ValidationResult
    r = ValidationResult("gupt2019", "gaussian_quantities_agree_with_the_walrus", True, 0.0, "skipped", "The Walrus is not installed")
    assert P.check_status(r) == ("skipped", "The Walrus is not installed")
    assert P.check_status(ValidationResult("rec", "chk", True, 0.0, "skipped: qutip not installed", "skipped"))[0] == "skipped"
    assert P.suite_status({"results": [r]})["skipped_checks"] == {"gupt2019/gaussian_quantities_agree_with_the_walrus": "The Walrus is not installed"}
    cl = C.Claim(id="claim:tskip", text="t", location="test", source=("check", "gupt2019/gaussian_quantities_agree_with_the_walrus"),
                 macro="claimTskip", checks=("gupt2019/gaussian_quantities_agree_with_the_walrus",))
    v = C.claim_verdict(cl, {"results": [r]})
    assert v["verdict"] == "unsupported" and any("skipped" in x for x in v["reasons"]) and v["n_checks_passing"] == 0


def test_a_claim_bound_to_an_unconverged_check_is_not_converged(validation_suite):
    cl = C.Claim(id="claim:t3d", text="t", location="test", source=("check", "tdse3d_hydrogen/the_3d_level_is_node_stable"), macro="claimTthreeD",
                 checks=("tdse3d_hydrogen/the_3d_level_is_node_stable",))
    suite = {**validation_suite, "results": [*validation_suite["results"], _node_comparison()]}   # a suite that held it
    v = C.claim_verdict(cl, suite)
    assert v["verdict"] == "not converged" and any("unconverged" in x for x in v["reasons"])
    assert C.claim_verdict(cl, validation_suite)["verdict"] == "unsupported"       # the suite holds no such check


def test_predictions_need_certificates(tmp_path):
    from ultrafastq.benchmarks import predictions as R
    from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec
    reg = R.PredictionRegistry(tmp_path / "reg")
    sc = Scenario(DriverSpec("bsv", 1e14, omega_au=0.057), TargetSpec("atom", "Ar"), conditions={"photons_per_pulse": 1e12})
    with pytest.raises(ValueError, match="certifiable"):
        R.register_prediction("macroscopic_harmonic_g2", sc, value=3.7, target_experiment="x", registry=reg)
    with pytest.raises(ValueError, match="did not converge"):
        R.register_prediction("macroscopic_harmonic_g2", sc, value=3.7, target_experiment="x", registry=reg,
                              certificates=[_cert([3.70, 3.80], tol=0.02, converged=False)])
    e = R.register_prediction("macroscopic_harmonic_g2", sc, value=3.7, target_experiment="x", registry=reg,
                              certificates=[_cert([3.761, 3.767], tol=0.02)])
    assert e["registration"]["certificates"][0]["converged"] and "uncertified_reason" not in e["registration"]
    f = R.register_prediction("macroscopic_harmonic_g2", sc, value=3.8, target_experiment="x", registry=reg, uncertified_reason="a sketch")
    assert f["registration"]["uncertified_reason"] == "a sketch"


def test_the_audit():
    items = {it["id"]: it for it in P.audit()}
    assert set(items) == {"3d_clamp_nodes", "importance_replicas_3d", "sfa_clamp_nodes", "fock_ratio", "observability_model", "focusing_model",
                          "focusing_1600", "certification_mc", "3d_noble_gas_clamp", "3d_clamp_replicas"}
    rep = items["3d_clamp_replicas"]                   # eight replicas: certified by the standard error of their mean
    assert rep["assessment"]["verdict"] == "meets the policy" and rep["certificate"]["converged"]
    assert rep["decision"]["certified"] == {"spread": False, "standard_error": True}
    # xenon: replicas 3 and 4 of 96 shots per mean (the xenon, RMT and absorber runs of 2026-10-31) certify the level
    assert items["3d_noble_gas_clamp"]["assessment"]["verdict"] == "meets the policy"
    assert items["3d_noble_gas_clamp"]["decision"]["certified"] == {"spread": True, "standard_error": True}
    assert items["importance_replicas_3d"]["assessment"]["verdict"] == "not converged"          # the replicas as certificates
    assert items["3d_clamp_nodes"]["assessment"]["verdict"] == "not converged"
    assert items["sfa_clamp_nodes"]["assessment"]["verdict"] == "not converged"
    fock = items["fock_ratio"]                         # the grid study (docs/gen_fock_convergence.py) certifies R
    assert fock["assessment"]["verdict"] == "meets the policy" and not fock["assessment"]["reasons"]
    grid = next(c for k, c in fock["certificates"].items() if k.startswith("grid"))
    # the series from the engine's stationary ground state (docs/gen_fock_convergence.py --redo) ends at spacing 0.0125,
    # R the same at every spacing from 0.15
    assert grid["schedule"][-2:] == [0.025, 0.0125] and P.last_change(grid) / grid["observable"][-1] < 0.01
    obs = items["observability_model"]                 # 24 focal shells are not converged; the table uses 192 and shot replicas
    # the thin model converges from 96 shells on the grid with the corrected p-shell rates (192 with the uncorrected rates)
    assert obs["first_converged"] == 96 and obs["certified_table"]["shells"] == 192 and obs["certified_table"]["replicas"] == 4
    assert obs["assessment"]["verdict"] == ("meets the policy" if obs["certified_table"]["largest_spread"] <= 1.0 else "not converged")
    for key in ("focusing_model", "focusing_1600"):    # the tables: every end certified against half the shells and slices
        it = items[key]
        assert it["assessment"]["verdict"] == "not converged" and 0 < it["n_converged"] < it["n_configurations"]
    assert items["focusing_model"]["n_converged"] > 0.7 * items["focusing_model"]["n_configurations"]
    mc = items["certification_mc"]                     # four seeds at n and 2n trials
    assert mc["certificate"]["schedule"] == [500, 1000] and mc["assessment"]["verdict"] == "meets the policy" and mc["bound"] <= 0.09


def test_fock_certificates_from_rows():
    rows = [{"fock": m, "dx": 0.15, "R": r} for m, r in ((5, 1.117), (6, 1.111), (7, 1.110))]
    rows += [{"fock": 7, "dx": h, "R": r} for h, r in ((0.1, 1.182), (0.075, 1.206), (0.05, 1.223), (0.025, 1.236))]
    cutoff, grid, top, _ = P._fock_certificates(rows)
    assert top == 7 and cutoff[0.15]["converged"] and P.assess(cutoff[0.15], "fock", "R", 1.110)["verdict"] == "meets the policy"
    assert grid["schedule"] == [0.1, 0.05, 0.025]                  # the chain of halvings that ends at the finest spacing
    assert not grid["converged"]                                     # 1.223 -> 1.236 is 1.1 %


def test_the_run_store_keeps_certificates(tmp_path):
    import numpy as np

    from ultrafastq.tdse3d.store import RunStore
    from ultrafastq.uq import Certificate
    st = RunStore(str(tmp_path))
    spec = {"pulse": {"E0": 0.05}, "grid": {"dr": 0.1}}
    run = {k: np.arange(3.0) for k in ("t", "acceleration", "dipole", "norm")}
    cert = Certificate("dt", (0.01, 0.005), (90.0, 90.05), 0.1, True)
    st.put(spec, run, {"ionization_fraction": 0.1}, certificates=[cert])
    got = st.get(spec)
    assert got["certificates"][0]["parameter"] == "dt" and got["certificates"][0]["converged"]
    st.attach_certificate(spec, {**cert.to_dict(), "observable": [90.0, 90.02]})        # same parameter and schedule: replaced
    st.attach_certificate(spec, Certificate("l_max", (40, 60), (90.0, 90.01), 0.1, True))
    assert [c["parameter"] for c in st.certificates(spec)] == ["dt", "l_max"] and st.certificates(spec)[0]["observable"][1] == 90.02
    assert st.certificates({"other": 1}) == []
    with pytest.raises(KeyError):
        st.attach_certificate({"other": 1}, cert)


def test_a_reused_3d_run_carries_its_certificates():
    import numpy as np

    from ultrafastq.media.tdse3d import TDSEAtom3D
    t = np.linspace(0.0, 8 * 2 * np.pi / 0.057, 4001)
    rec = {"t": t, "acceleration": np.sin(0.057 * t), "dipole": np.zeros_like(t), "norm": np.ones_like(t), "ionization_fraction": 0.1,
           "ground_state_depletion": 0.1, "ionization_r20": 0.1, "ground_population": 0.9, "bound_population": 0.95, "dt": 0.01,
           "certificates": [{"parameter": "dt", "schedule": [0.01, 0.005], "observable": [1.0, 1.0], "tolerance": 0.1, "converged": True}]}

    class Store:
        def get(self, spec):
            return rec
    atom = TDSEAtom3D(grid={"l_max": 10, "dr": 0.2, "r_abs": 50.0, "width": 10.0, "dt": 0.01}, store=Store())
    out = atom.response(0.05, 0.057)
    assert out["certificates"] == rec["certificates"]


def _generator():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("gen_certificates", Path(__file__).resolve().parents[1] / "docs" / "gen_certificates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_stored_value_is_the_answer_at_the_finest_setting_of_its_certificate(tmp_path):
    import json

    from ultrafastq.uq.core import Certificate
    G = _generator()
    doubled = Certificate("n_nodes", (24, 48), (0.7564, 0.7552), 0.01, True)
    around = Certificate("n_nodes", (200, 400, 800), (4.6942, 4.6939, 4.6955), 0.05, True)
    halved = Certificate("n_samples", (64, 128), (5.6833, 5.7939), 0.29, True)
    assert G.finest(0.7564, (doubled,)) == (0.7552, doubled)        # the answer is the first point of n, 2n
    assert G.finest(4.6939, (around,)) == (4.6955, around)          # the middle point of n/2, n, 2n
    assert G.finest(5.7939, (halved,)) == (5.7939, halved)          # the answer's own setting is the finest of n/2, n
    methods = Certificate("events (closed form, Monte Carlo)", ("closed form", "200 simulated certifications"), (1000.0, 1100.0), 150.0, True)
    seeds = Certificate("n_samples", (128, 256), (96.72, 96.94), 0.5, False)
    sampling = Certificate("pts_per_cycle", (372, 558), (99.7165, 99.7277), 0.5, True)
    assert G.finest(1000.0, (methods,)) == (1000.0, None)           # two methods compared: no finer setting of the answer
    assert G.finest(99.7165, (seeds,)) == (99.7165, None)           # the means over seeds are another observable
    assert G.finest(99.7165, (seeds, sampling)) == (99.7277, sampling)
    # the generator stores that value: the jitter of the argon preset, certified with n and 2n shots
    G.run(["attosecond_timing_jitter"], tmp_path)
    rec = json.loads((tmp_path / "attosecond_timing_jitter.json").read_text())
    c = rec["certificates"][0]
    assert c["schedule"] == [384, 768] and c["observable"][0] != c["observable"][1]
    assert rec["value"] == c["observable"][1] and rec["value_at"] == {"n_shots": 768} and rec["value_at_inputs"] == c["observable"][0]
    assert rec["interval"][0] <= rec["value"] <= rec["interval"][1]


def test_a_stored_certificate_that_names_its_setting_holds_the_last_point_of_that_schedule():
    for q in P.QUESTION_POLICY:
        rec = C.load_certificate(q)
        if rec is None:
            continue
        for parameter, setting in rec.get("value_at", {}).items():
            c = next(c for c in rec["certificates"] if c["parameter"] == parameter)
            assert c["schedule"][-1] == setting and c["observable"][-1] == rec["value"], q
