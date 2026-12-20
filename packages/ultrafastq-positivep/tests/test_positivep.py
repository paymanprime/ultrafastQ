import numpy as np
from ultrafastq_positivep import positive_p_thermal, positive_p_tmsv, register, sampled_moments


def test_register_flags_no_squeezing():
    info = register()
    assert "no_squeezing_claims" in info["flags"]
    from ultrafastq.capability import CAPABILITIES
    assert "no_squeezing_claims" in CAPABILITIES["ultrafastq_positivep.PositivePSamples"].flags


def test_thermal_moments_match_analytic():
    m = sampled_moments(positive_p_thermal(2.0, 50000))
    assert abs(m["mean_photon"][0] - 2.0) < 4 * m["mean_photon_err"][0]
    assert abs(m["g2"][0] - 2.0) < 0.1


def test_tmsv_pair_amplitude():
    r = 0.6
    m = sampled_moments(positive_p_tmsv(r, 100000))
    assert abs(m["mean_photon"][0] - np.sinh(r) ** 2) < 0.05
    assert abs(m["pair_amplitude"] - np.sinh(r) * np.cosh(r)) < 0.05
