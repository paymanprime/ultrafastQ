"""Operator ordering of phase-space averages and the validity report of the ensembles."""
import numpy as np

from ultrafastq.ensembles.ordering import average_validity, normal_moment, ordering_error


def test_moments_and_errors():
    assert abs(normal_moment("thermal", 50, 3) / 50**3 - 6) < 1e-6
    assert abs(normal_moment("bsv", 100, 2) / 100**2 - (3 + 1 / 100)) < 1e-6
    for st, lead in (("coherent", 25 / 1000), ("thermal", 5 / 1000), ("bsv", 25 / 9 / 1000)):
        e = ordering_error(5, 1000, st)
        assert abs(e["leading"] - lead) < 1e-12 and abs(e["relative_error"] / lead - 1) < 0.03
    assert np.isclose(ordering_error(1, 7, "coherent")["relative_error"], 1 / 7)


def test_validity_report():
    assert average_validity("CoherentDriver")["status"] == "exact"
    assert average_validity("BSVDriver")["status"] == "bright-limit"
    assert average_validity("ThermalDriver", observable="squeezing")["status"] == "outside"
    assert len(average_validity("BSVDriver", depletion=False)["notes"]) == 2
