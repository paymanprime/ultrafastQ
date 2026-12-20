"""Attosecond pulse trains per shot; RABBITT with a quantum dressing field."""
import numpy as np
import pytest

from ultrafastq.atto_interferometry.attosecond_trains import (
    attochirp,
    emission_time,
    short_branch,
    shot_train,
    train_statistics,
)
from ultrafastq.atto_interferometry.quantum_dressing import dressing_moments, quantum_dressing_rabbitt

IP, W = 0.5792, 0.057


def test_short_branch_and_attochirp():
    g, pr = short_branch()
    assert abs(2 * g.max() - 3.17) < 0.01 and abs(np.degrees(pr[np.argmax(g)]) - 252) < 1
    up = 1.5e14 / 3.50944758e16 / (4 * W**2)
    r = attochirp(np.array([IP + 1.2 * up]), 1.5e14, IP, W)[0] / attochirp(np.array([IP + 2.4 * up]), 3e14, IP, W)[0]
    assert abs(r - 2) < 1e-3
    assert np.isnan(emission_time(np.array([IP + 4.0 * up]), 1.5e14, IP, W)[0])          # above the cutoff


def test_trains_and_their_statistics():
    a, b = shot_train(None, list(range(13, 27, 2)), 1.5e14, IP, W), shot_train(None, list(range(13, 27, 2)), 4e14, IP, W)
    assert 0 < b["timing"] < a["timing"]                     # stronger shots emit a given harmonic earlier on the short branch
    assert b["fwhm"] < a["fwhm"] < 0.25 * np.pi / W          # and their bursts are shorter; a burst is a fraction of the period
    s1 = train_statistics(None, list(range(13, 27, 2)), 1.5e14, IP, W, n_modes=1, n_shots=32)
    s4 = train_statistics(None, list(range(13, 27, 2)), 1.5e14, IP, W, n_modes=4, n_shots=32)
    assert s1["timing_std"] > s4["timing_std"] > 0 and s1["probability_empty"] > s4["probability_empty"]


def test_quantum_dressing():
    tau = np.linspace(0, 2 * np.pi / W, 200)
    assert abs(quantum_dressing_rabbitt(dressing_moments("coherent", alpha=3.0), tau, W)["visibility"] - 18 / 19) < 1e-12
    assert quantum_dressing_rabbitt(dressing_moments("thermal", n=9.0), tau, W)["visibility"] == 0.0
    sv = quantum_dressing_rabbitt(dressing_moments("squeezed_vacuum", r=0.6, theta=0.3), tau, W)
    assert abs(sv["visibility"] - np.tanh(1.2)) < 1e-12
    n = np.sinh(0.6) ** 2
    assert abs(sv["visibility"] - 2 * np.sqrt(n * (n + 1)) / (2 * n + 1)) < 1e-12
    assert abs(np.ptp(sv["signal"]) / 2 / sv["mean"] - sv["visibility"]) < 1e-3
    with pytest.raises(ValueError):
        dressing_moments("cat", alpha=1.0)


def test_unequal_pathways_at_a_few_photons():
    """V = 2|M_a M_e <a^2>|/(|M_a|^2 n + |M_e|^2 (n + 1)): the emission pathway carries the vacuum term, so the
    visibility is largest where the two pathways have equal rates, |M_e/M_a|^2 = n/(n + 1), where squeezed vacuum has
    V = 1; a weaker emission pathway raises V above its equal-pathway value, a stronger one lowers it, and the
    strong-field factor 2|M_a M_e|/(|M_a|^2 + |M_e|^2) holds only for n >> 1."""
    tau = np.linspace(0, 2 * np.pi / W, 200)
    for n in (0.2, 1.0, 5.0):
        mom = dressing_moments("squeezed_vacuum", r=np.arcsinh(np.sqrt(n)))
        vis = lambda x, mom=mom: quantum_dressing_rabbitt(mom, tau, W, M_a=1.0, M_e=x)["visibility"]     # noqa: E731
        best = np.sqrt(n / (n + 1))
        assert abs(vis(best) - 1.0) < 1e-12
        assert vis(0.9 * best) < 1.0 and vis(1.1 * best) < 1.0
        if best < 0.8:                                                # beyond the optimum the visibility falls
            assert vis(0.8) > vis(1.0) > vis(1.25)
        s = quantum_dressing_rabbitt(mom, tau, W, M_a=1.0, M_e=0.8)
        assert abs((s["signal"].max() - s["signal"].min()) / (s["signal"].max() + s["signal"].min()) - s["visibility"]) < 2e-3
    one = dressing_moments("squeezed_vacuum", r=np.arcsinh(1.0))
    assert abs(quantum_dressing_rabbitt(one, tau, W, M_a=1.0, M_e=0.8)["visibility"] - 0.9924) < 5e-5
    assert abs(quantum_dressing_rabbitt(one, tau, W, M_a=1.0, M_e=1.25)["visibility"] - 0.8571) < 5e-5
    strong = quantum_dressing_rabbitt(dressing_moments("coherent", alpha=100.0), tau, W, M_a=1.0, M_e=0.8)["visibility"]
    assert abs(strong - 2 * 0.8 / 1.64) < 1e-4


def test_the_window_holds_one_whole_burst():
    """The window is one period of the train centred on the mean emission time (before, a fixed [-0.1, 1.1] pi/omega cut
    the short-branch bursts of argon H13-H25, emitted 1.19-1.63 fs after the crest, in two)."""
    orders = list(range(13, 27, 2))
    te = emission_time(np.array(orders) * W, 1.5e14, IP, W)
    r = shot_train(None, orders, 1.5e14, IP, W)
    lo, hi = r["window"]
    assert abs((hi - lo) - np.pi / W * (1 - 1 / 2048)) < 1e-9 and lo < te.min() and te.max() < hi      # n_t = 2048 points
    assert abs(r["timing"] - te.mean()) < 0.1 * np.pi / W
    assert 160 < r["fwhm"] * 24.188843 < 230                 # near the Fourier limit of these harmonics (170 as)
    even = shot_train(None, list(range(12, 26, 1)), 1.5e14, IP, W)   # orders spaced by one: the period is a whole cycle
    assert abs((even["window"][1] - even["window"][0]) - 2 * np.pi / W * (1 - 1 / 2048)) < 1e-9
