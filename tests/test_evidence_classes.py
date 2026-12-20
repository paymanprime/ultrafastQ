"""Evidence classes of the validation checks."""
from types import SimpleNamespace as NS

from ultrafastq.benchmarks import EVIDENCE_CLASSES, evidence_class, evidence_counts, reproduction_table


def test_mapping():
    assert set(EVIDENCE_CLASSES) == {"CF", "MI", "MP", "IC", "RD", "XR"}
    assert evidence_class(NS(kind="analytic", parameter_source="n/a")) == "CF"
    assert evidence_class(NS(kind="signature", parameter_source="illustrative")) == "MI"
    assert evidence_class(NS(kind="synthetic", parameter_source="paper")) == "MI"
    assert evidence_class(NS(kind="reference", parameter_source="paper")) == "MP"
    assert evidence_class(NS(kind="reference", parameter_source="chosen")) == "MI"
    assert evidence_class(NS(kind="calibrated", parameter_source="fitted")) == "MP"
    assert evidence_class(NS(kind="quantitative", parameter_source="paper")) == "RD"
    assert evidence_class(NS(kind="summary", parameter_source="paper")) == "RD"
    # stored outputs read without a library computation; an internal route is a closed form
    assert evidence_class(NS(kind="reference", parameter_source="independent code: QuTiP 5")) == "IC"
    assert evidence_class(NS(kind="reference", parameter_source="external reference: Qprop 3.2 stored outputs")) == "XR"
    assert evidence_class(NS(kind="signature", parameter_source="external reference: Qprop 3.2 stored outputs")) == "XR"
    assert evidence_class(NS(kind="analytic", parameter_source="internal route: qhhg.fock_sfa")) == "CF"


def test_counts_and_table():
    rows = [NS(kind="quantitative", parameter_source="paper", benchmark="x", check="g2", measured=2.97, uncertainty=0.06,
               computed=3.0, residual=0.03, pull=0.5),
            NS(kind="analytic", parameter_source="n/a", benchmark="y", check="c", measured=None, uncertainty=None,
               computed=1.0, residual=None, pull=None)]
    c = evidence_counts({"results": rows})
    assert c["RD"] == 1 and c["CF"] == 1 and c["rd_records"] == 1
    md = reproduction_table({"results": rows}, "markdown")
    assert "2.97 ± 0.06" in md and "+0.50" in md
