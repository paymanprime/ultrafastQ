"""atto_interferometry.rabbitt_ladder: the photoelectron lines of RABBITT, harmonics and sidebands, with the two
pathways of each sideband."""
import numpy as np
import pytest

from ultrafastq.atto_interferometry import dressing_moments, quantum_dressing_rabbitt, rabbitt_ladder

W, IP = 0.057, 0.5792


def test_sidebands_lie_at_even_multiples_of_omega_above_the_threshold():
    lad = rabbitt_ladder(W, IP, [17, 13, 15, 21, 23])                 # unsorted, with H19 missing
    assert lad["orders"].tolist() == [13, 15, 17, 21, 23]
    assert np.allclose(lad["harmonic_energy"], lad["orders"] * W - IP, rtol=0, atol=1e-15)
    assert lad["above_threshold"].tolist() == [True, True, True, True, True]       # 13 omega = 0.741 > Ip
    assert lad["sidebands"].tolist() == [14, 16, 22]                  # SB18 and SB20 would need H19
    assert np.allclose(lad["sideband_energy"], 2 * np.array([7, 8, 11]) * W - IP, rtol=0, atol=1e-15)
    assert lad["sideband_above_threshold"].all() and lad["omega"] == W and lad["Ip"] == IP
    for p, sb in zip(lad["paths"], lad["sidebands"]):
        assert p == {"sideband": int(sb), "absorb": (int(sb) - 1, +1), "emit": (int(sb) + 1, -1)}
        for q, photons in (p["absorb"], p["emit"]):                      # energy conservation along each pathway
            assert q in lad["orders"] and np.isclose((q + photons) * W - IP, lad["sideband_energy"][list(lad["sidebands"]).index(sb)])


def test_lines_below_the_threshold_are_flagged():
    lad = rabbitt_ladder(W, IP, [9, 11, 13])                              # 9 omega and 10 omega are below Ip = 10.16 omega
    assert lad["above_threshold"].tolist() == [False, True, True]
    assert lad["sidebands"].tolist() == [10, 12] and lad["sideband_above_threshold"].tolist() == [False, True]
    assert rabbitt_ladder(W, IP, [15.0, 17.0])["sidebands"].tolist() == [16]       # integral floats are orders


def test_the_two_pathways_differ_by_two_dressing_photons():
    """The pathways of a sideband exchange +1 and -1 dressing photons, so their interference oscillates at 2 omega in the
    delay: the sideband signal of quantum_dressing_rabbitt has the period pi/omega."""
    p = rabbitt_ladder(W, IP, [13, 15])["paths"][0]
    n_photons = p["absorb"][1] - p["emit"][1]
    assert n_photons == 2
    tau = np.linspace(0.0, 2 * np.pi / W, 401)
    s = quantum_dressing_rabbitt(dressing_moments("coherent", alpha=3.0), tau, W)["signal"]
    shift = 2 * np.pi / (n_photons * W)
    s_shift = quantum_dressing_rabbitt(dressing_moments("coherent", alpha=3.0), tau + shift, W)["signal"]
    assert np.allclose(s, s_shift, rtol=1e-12) and np.ptp(s) > 0


@pytest.mark.parametrize("orders, match", [([13, 14, 15], "odd"), ([13, 15.5], "integers"), ([13, 13, 15], "repeated"),
                                           ([-1, 1], "positive"), ([True, False], "odd integers")])
def test_refuses_orders_that_are_not_odd_harmonics(orders, match):
    with pytest.raises(ValueError, match=match):
        rabbitt_ladder(W, IP, orders)


@pytest.mark.parametrize("omega", [0.0, -0.057, float("nan")])
def test_refuses_a_non_positive_frequency(omega):
    with pytest.raises(ValueError, match="omega"):
        rabbitt_ladder(omega, IP, [13, 15])
