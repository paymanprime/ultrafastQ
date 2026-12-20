"""Reproduction protocols."""
import json
from pathlib import Path

import pytest

from ultrafastq.benchmarks import protocols as P
from ultrafastq.benchmarks.dashboard import evidence_class

REGISTRY = Path(P.__file__).resolve().parent / "data" / "protocols" / "registry.json"


def test_every_rd_check_is_governed_by_one_protocol(validation_suite):
    rd = [r for r in validation_suite["results"] if evidence_class(r) == "RD"]
    assert rd
    ungoverned = [f"{r.benchmark}/{r.check}" for r in rd if P.protocol_for_check(r.benchmark, r.check) is None]
    assert ungoverned == [], "a reproduction of measured data needs a protocol"


def test_protocols_are_registered_and_changed_only_by_amendment():
    reg = json.loads(REGISTRY.read_text())
    for name, p in P.PROTOCOLS.items():
        assert name in reg, f"{name} is not registered"
        assert reg[name]["hash"] == p.content_hash(), f"{name} changed without updating its registration"
        assert reg[name]["amendments"] == len(p.amendments), f"{name}: a change needs an amendment with its reason"
        assert all(a.reason for a in p.amendments)


def test_the_validators_read_their_criteria_from_the_protocols():
    """The criterion in the code is the one recorded: each governed validator judges through its protocol."""
    import inspect

    from ultrafastq.benchmarks import records_survey as RS
    from ultrafastq.benchmarks import validation as V
    sources = {"heimerl2024": inspect.getsource(V._heimerl_validator), "spasibko2017": inspect.getsource(V._spasibko2017_validator),
               "rasputnyi2024": inspect.getsource(RS._solids_validator)}
    for name, src in sources.items():
        assert f'PROTOCOLS["{name}"]' in src and "judge(" in src, f"{name}: the validator does not judge through its protocol"


def test_judge_rules():
    p = P.PROTOCOLS["heimerl2024"]
    assert P.judge(p, "bsv_fano_10.4nJ", model=3.0, measured=3.3, sigma=0.2)[0] is True
    assert P.judge(p, "bsv_fano_10.4nJ", model=3.0, measured=3.5, sigma=0.2)[0] is False
    assert P.judge(p, "bsv_fano_chi2", p_value=0.21)[0] is True and P.judge(p, "bsv_fano_chi2", p_value=0.007)[0] is False
    s = P.PROTOCOLS["spasibko2017"]
    assert P.judge(s, "bsv_gn_chi2", chi2=7.0)[0] is True and P.judge(s, "bsv_gn_chi2", chi2=8.0)[0] is False
    with pytest.raises(KeyError):
        p.criterion("unknown_check")


def test_outcomes_and_templates(validation_suite):
    for p in P.PROTOCOLS.values():
        out = P.protocol_outcome(p, validation_suite)
        assert out["verdict"] == "reproduced" and out["registered_before_data"] is False
    assert P.PROTOCOLS["heimerl2024"].amendments[0].data_seen is True
    assert {"counting moments", "correlation functions", "yield curves"} <= set(P._TEMPLATES)


def test_chi_squared_criteria_carry_their_degrees_of_freedom():
    """Every chi-squared criterion carries its degrees of freedom, and a protocol whose criteria need none hashes as
    registered (an unset ``dof`` is left out of the hash)."""
    from scipy import stats
    for p in P.PROTOCOLS.values():
        for c in p.criteria:
            if c.kind == "chi2":
                assert c.dof and abs(stats.chi2.ppf(0.95, c.dof) - c.threshold) < 0.01, (p.name, c.id)
    assert P.PROTOCOLS["heimerl2024"].criterion("bsv_fano_chi2").dof == 4
    assert all(any(a.date == "2.13.8" for a in P.PROTOCOLS[n].amendments) for n in ("heimerl2024", "spasibko2017"))
    ras = P.PROTOCOLS["rasputnyi2024"]
    assert all(c.dof is None for c in ras.criteria)
    assert ras.content_hash() == json.loads(REGISTRY.read_text())["rasputnyi2024"]["hash"]


def test_an_exact_criterion_wins_over_a_pattern():
    assert P.PROTOCOLS["heimerl2024"].criterion("bsv_fano_chi2").kind == "p_value"
    assert P.PROTOCOLS["heimerl2024"].criterion("bsv_fano_10.4nJ").kind == "sigma"
    assert P.PROTOCOLS["spasibko2017"].criterion("bsv_gn_chi2").kind == "chi2"          # not the pattern bsv_g*
    assert P.PROTOCOLS["spasibko2017"].criterion("bsv_g3").kind == "sigma"


def test_protocols_enter_the_graph_and_its_snapshots(validation_suite):
    from ultrafastq.benchmarks.evidence import build_graph, snapshot
    g = build_graph(validation_suite)
    assert g.nodes["protocol:heimerl2024"]["verdict"] == "reproduced"
    assert "protocol:heimerl2024" in g.out("check:heimerl2024/bsv_fano_chi2", "judged_by")
    assert "dataset:heimerl2024" in g.out("protocol:heimerl2024", "reproduces")
    assert snapshot(g, "t")["nodes"]["protocol:heimerl2024"] == {"verdict": "reproduced", "amendments": 3, "registered_before_data": False}


def test_a_protocol_governs_only_reproductions(validation_suite):
    """No pattern over-captures: every governed check is a reproduction of measured data (RD)."""
    for p in P.PROTOCOLS.values():
        extra = [r.check for r in validation_suite["results"] if r.benchmark == p.record and p.governs(r.check) and evidence_class(r) != "RD"]
        assert extra == [], f"{p.name} governs checks outside its domain: {extra}"
