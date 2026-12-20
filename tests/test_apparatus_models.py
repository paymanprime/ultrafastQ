"""Detector and apparatus models."""
import math

import numpy as np
import pytest

from ultrafastq.expdata import apparatus as A
from ultrafastq.uq.core import Contribution


def test_the_budget_has_a_detector_kind():
    c = Contribution("intensity calibration", "detector", 0.1, 0.1)
    assert c.kind == "detector"
    with pytest.raises(ValueError):
        Contribution("x", "apparatus", 0.1, 0.1)


def test_intensity_calibration_marginalizes_a_power_law():
    cal = A.IntensityCalibration(0.15)
    r = cal.marginalize(lambda i: i**4, 2.0)
    exact = 2.0**4 * math.exp(4 * 3 * cal.s**2 / 2)                 # E[kappa^4] for a mean-one lognormal
    assert abs(r["value"] / exact - 1) < 1e-10 and r["value"] > r["at_nominal"]
    assert r["contribution"].kind == "detector" and r["contribution"].low == r["spread"] > 0


def test_focal_volumes():
    assert A.focal_volume(1.0) == 0.0 and abs(A.focal_volume(1.0, "thin_jet")) < 1e-15
    b = math.sqrt(1 / 0.999 - 1)
    assert abs(A.focal_volume(0.999) / (2 / 3 * b**3) - 1) < 1e-3                 # near the peak, (2/3) b^3
    assert A.focal_volume(1e-4) > A.focal_volume(1e-2) > 0
    with pytest.raises(ValueError):
        A.focal_volume(0.5, "cylinder")


def test_spectrometer_needs_a_uniform_grid():
    with pytest.raises(ValueError):
        A.spectrometer_response([0.0, 1.0, 3.0], [1.0, 1.0, 1.0], fwhm=0.5)
    assert np.allclose(A.spectrometer_response([0.0, 1.0], [2.0, 4.0], efficiency=[0.5, 0.25]), [1.0, 1.0])


def test_alternatives_report():
    a = A.NamedAlternative("emission", "emission", 4.0, 4, 0.4, 1.0)
    b = A.NamedAlternative("detector", "detector", 30.0, 4, 1e-5, 1.0)
    r = A.alternatives_report([a, b], "vary the efficiency")
    assert r["fit"] == ["emission"] and not r["indistinguishable"] and r["rejected"] == ["detector"]


def test_every_reproduction_declares_its_detector():
    from ultrafastq.benchmarks.protocols import PROTOCOLS
    from ultrafastq.expdata.uqdata import list_datasets, load_dataset
    for p in PROTOCOLS.values():
        d = dict(p.detector)
        assert d.get("adapter") and (d["adapter"] != "ideal" or d.get("reason")), p.name
    for key in list_datasets():
        d = load_dataset(key).detector
        assert d.get("model") and (d["model"] != "ideal" or d.get("reason")), key


def test_the_apparatus_record():
    from ultrafastq.benchmarks import run_validation_suite
    res = run_validation_suite(keys=["apparatus_models"])["results"]
    assert len(res) == 8 and all(r.passed for r in res)          # the six apparatus checks and the two nuisance checks
    assert {"duration_and_mode_number_priors_integrate_exactly", "joint_nuisance_marginalization_is_exact_for_products"} <= {r.check for r in res}
    alt = next(r for r in res if r.check == "heimerl_named_alternatives")
    assert "multi-hit loss in the detector" in alt.detail and "collection efficiency" in alt.detail
