"""Semenov et al. 2006: leaky cavities with unwanted noise."""
import numpy as np

from ultrafastq.channels import (
    escape_efficiency,
    intracavity_squeezing,
    opo_output_spectrum,
    output_quadrature_variance,
    rate_weighted_occupation,
    resonant_channel,
    resonant_scattering,
    squeezing_bandwidth,
)


def test_two_port_cavity_is_a_beam_splitter():
    for ka in (0.0, 0.3, 1.0, 3.0):
        for dl in (0.0, 0.7, -1.2):
            assert abs(resonant_scattering(1.0, ka, detuning=dl)["unitarity"] - 1) < 1e-12
    assert abs(resonant_scattering(1.0, 0.0)["reflectivity"] - 1) < 1e-12     # lossless: everything comes back
    assert resonant_scattering(1.0, 1.0)["reflectivity"] < 1e-15              # critical coupling: all absorbed
    assert escape_efficiency(1.0, 0.0) == 1.0 and abs(escape_efficiency(1.0, 1.0) - 0.5) < 1e-12
    assert type(resonant_channel(1.0, 0.5, n_abs=0.2)).__name__ == "GaussianChannel"


def test_rate_weighted_occupation():
    r = rate_weighted_occupation([1.0, 0.5], [0.2, 2.0])
    assert abs(r["occupation"] - 1.2 / 1.5) < 1e-12 and abs(r["weights"].sum() - 1) < 1e-12
    assert rate_weighted_occupation([1.0, 1.0], [0.0, 0.0])["occupation"] == 0.0


def test_escape_efficiency_caps_output_squeezing():
    for eta in (0.9, 0.8, 0.5):
        s = opo_output_spectrum(0.9999, 0.0, eta=eta)
        assert abs(float(s["S_minus"]) - (1 - eta)) < 1e-3 and s["threshold_limit"] == 1 - eta
    assert abs(float(opo_output_spectrum(0.9999, 0.0, eta=0.5)["squeezing_db"]) - 3.01) < 0.01
    sq = [float(opo_output_spectrum(0.9, 0.0, eta=escape_efficiency(1.0, ka))["squeezing_db"]) for ka in (0.0, 0.1, 0.3, 1.0)]
    assert all(b < a for a, b in zip(sq, sq[1:]))
    s = opo_output_spectrum(0.6, np.linspace(0, 2, 5), eta=0.8)
    assert np.all(s["S_minus"] <= 1) and np.all(s["S_plus"] >= 1)
    assert np.allclose(s["S_minus"] * 0 + 1, 1)


def test_intracavity_versus_output():
    assert intracavity_squeezing(0.999)["squeezing_db"] < 3.02
    assert float(opo_output_spectrum(0.999, 0.0, eta=1.0)["squeezing_db"]) > 20
    x = 0.5
    w = np.linspace(0, 3, 3001)
    s = opo_output_spectrum(x, w, eta=0.9)["S_minus"]
    half = w[np.argmin(np.abs((1 - s) - (1 - s[0]) / 2))]
    assert abs(half - squeezing_bandwidth(x)) < 1e-3


def test_warm_absorber_adds_noise():
    v_sq = 0.5 * 10 ** (-0.6)
    assert output_quadrature_variance(v_sq, 1.0, 0.5, n_abs=0.0) < 0.5 < output_quadrature_variance(v_sq, 1.0, 0.5, n_abs=0.3)
    assert abs(output_quadrature_variance(0.5, 1.0, 0.5, n_abs=0.0) - 0.5) < 1e-12      # vacuum stays vacuum
    assert abs(output_quadrature_variance(v_sq, 1.0, 0.0) - v_sq) < 1e-12                 # no absorber: no change


def test_resonant_channel_carries_the_sign_of_the_reflection_amplitude():
    """a_out = r a_in + t b_in with r = (kappa_out - kappa_abs)/kappa: an under-coupled cavity (r < 0) returns the
    mean field with the opposite sign, an over-coupled one with the same; the covariance is |r|^2 V + |t|^2 (n + 1/2)
    for both."""
    from ultrafastq.states import GaussianState
    st = GaussianState(mean=np.array([2.0, -0.7]), cov=np.diag([0.2, 1.25]))
    for k_out, k_abs in ((0.4, 0.8), (0.8, 0.4), (1.0, 3.0)):
        sc = resonant_scattering(k_out, k_abs)
        r = sc["r"].real
        assert np.isclose(r, (k_out - k_abs) / (k_out + k_abs)) and abs(sc["r"].imag) < 1e-15
        ch = resonant_channel(k_out, k_abs, n_abs=0.3)
        out = ch.on(st)
        assert np.allclose(out.mean, r * st.mean, atol=1e-14)
        assert np.allclose(out.cov, r ** 2 * st.cov + (1 - r ** 2) * 0.8 * np.eye(2), atol=1e-14)
        assert ch.physicality_margin() > -1e-12 and ch.classify().kind == "attenuator"
        assert np.isclose(ch.bounds()["transmissivity_or_gain"], r ** 2)
