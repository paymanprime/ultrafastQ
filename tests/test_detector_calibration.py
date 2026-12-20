"""Anchors for the detector-calibration standards.

Klyshko: the exact statistics-transform estimator is unbiased at
FINITE gain where the naive coincidence ratio is multi-pair biased
(Poisson and thermal cases); it is independent of the idler
efficiency (the celebrated property); its Poisson numerator is
dark-count invariant (denominator corrected by dark_i); bootstrap CIs
have honest coverage and shrink as 1/sqrt(shots). NRF: the balanced
law eta = 1 - NRF is exact for any brightness and statistics (proven
here at n_mean = 5 and 20, thermal M = 2); unbalanced arms trigger
the warning and bias the naive estimate as documented.
"""

import numpy as np

from ultrafastq.applications import (
    klyshko_efficiency,
    nrf_quantum_efficiency,
    simulate_pair_clicks,
    simulate_twin_beam_currents,
)

RNG = np.random.default_rng


class TestKlyshko:
    def test_exact_at_finite_gain_poisson(self):
        rec = simulate_pair_clicks(0.3, 0.6, 0.4, n_shots=300000,
                                   statistics="poisson", rng=RNG(1))
        out = klyshko_efficiency(rec, rng=RNG(2))
        assert abs(out["eta_signal"] - 0.6) < 3 * out["se"]
        # naive ratio is multi-pair biased high at this gain
        assert out["raw_coincidence_ratio"] - 0.6 > 3 * out["se"]

    def test_exact_thermal(self):
        rec = simulate_pair_clicks(0.2, 0.6, 0.4, n_shots=300000,
                                   statistics="thermal", rng=RNG(3))
        out = klyshko_efficiency(rec, rng=RNG(4))
        assert abs(out["eta_signal"] - 0.6) < 3 * out["se"]

    def test_idler_efficiency_independence(self):
        outs = []
        for k, ei in enumerate((0.2, 0.8)):
            rec = simulate_pair_clicks(0.1, 0.6, ei, n_shots=300000,
                                       statistics="poisson",
                                       rng=RNG(10 + k))
            outs.append(klyshko_efficiency(rec, rng=RNG(20 + k)))
        d = abs(outs[0]["eta_signal"] - outs[1]["eta_signal"])
        assert d < 3 * np.hypot(outs[0]["se"], outs[1]["se"])

    def test_dark_count_robustness(self):
        rec = simulate_pair_clicks(0.1, 0.6, 0.4, dark_s=0.01,
                                   dark_i=0.01, n_shots=300000,
                                   statistics="poisson", rng=RNG(5))
        out = klyshko_efficiency(rec, dark_i=0.01, rng=RNG(6))
        assert abs(out["eta_signal"] - 0.6) < 3.5 * out["se"]
        # the naive ratio is destroyed by darks
        assert abs(out["raw_coincidence_ratio"] - 0.6) > 0.05

    def test_coverage(self):
        hits = 0
        n_rep = 25
        for k in range(n_rep):
            rec = simulate_pair_clicks(0.1, 0.6, 0.4,
                                       n_shots=40000,
                                       statistics="poisson",
                                       rng=RNG(100 + k))
            out = klyshko_efficiency(rec, n_boot=200,
                                     rng=RNG(200 + k))
            lo, hi = out["ci"]
            if lo <= 0.6 <= hi:
                hits += 1
        assert hits / n_rep >= 0.7

    def test_se_shrinks_with_shots(self):
        ses = []
        for k, N in enumerate((30000, 120000)):
            rec = simulate_pair_clicks(0.1, 0.6, 0.4, n_shots=N,
                                       statistics="poisson",
                                       rng=RNG(300 + k))
            ses.append(klyshko_efficiency(rec, rng=RNG(310 + k))["se"])
        assert 1.4 < ses[0] / ses[1] < 2.9      # ~2 expected


class TestNRF:
    def test_balanced_law_exact(self):
        for k, eta in enumerate((0.4, 0.85)):
            ns, ni = simulate_twin_beam_currents(
                5.0, 2, eta, eta, n_shots=80000, rng=RNG(400 + k))
            out = nrf_quantum_efficiency(ns, ni, rng=RNG(410 + k))
            assert out["balanced"]
            assert abs(out["eta"] - eta) < 3 * out["se"]

    def test_brightness_independence(self):
        outs = []
        for k, nm in enumerate((5.0, 20.0)):
            ns, ni = simulate_twin_beam_currents(
                nm, 2, 0.6, 0.6, n_shots=80000, rng=RNG(500 + k))
            outs.append(nrf_quantum_efficiency(ns, ni,
                                               rng=RNG(510 + k)))
        d = abs(outs[0]["eta"] - outs[1]["eta"])
        assert d < 3 * np.hypot(outs[0]["se"], outs[1]["se"])

    def test_unbalanced_warning_and_bias(self):
        ns, ni = simulate_twin_beam_currents(
            5.0, 2, 0.7, 0.5, n_shots=80000, rng=RNG(600))
        out = nrf_quantum_efficiency(ns, ni, rng=RNG(601))
        assert not out["balanced"]
        assert out["warning"] is not None
        assert abs(out["eta"] - 0.6) > 3 * out["se"]   # biased

    def test_ci_covers_truth(self):
        ns, ni = simulate_twin_beam_currents(
            5.0, 2, 0.7, 0.7, n_shots=80000, rng=RNG(700))
        out = nrf_quantum_efficiency(ns, ni, rng=RNG(701))
        lo, hi = out["ci"]
        assert lo <= 0.7 <= hi
