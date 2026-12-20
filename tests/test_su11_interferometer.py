"""Anchors for su11_interferometer.

Yurke dark-fringe law exact from the Gaussian chain; (G+g)^2 = e^{2r};
identity chain at phi = 0; Manceau detection-loss tolerance by gain
unbalancing (k=2 retains >= 2.3 dB at 80% loss; balanced dies by 95%);
Frascella 3 dB at 50% loss and >= 87% tolerance; internal loss never
protected.
"""

import numpy as np

from ultrafastq.su11_interferometer import (
    heisenberg_limit,
    loss_tolerance_curve,
    phase_sensitivity,
    snr_enhancement,
    su11_state,
)


class TestIdealLimits:
    def test_yurke_dark_fringe_exact(self):
        """Optimal sensitivity = 1/sqrt(N(N+2)) with N = 2 sinh^2 r."""
        for r1 in (0.6, 1.2):
            out = phase_sensitivity(r1)
            N = out["n_phase_sensing"]
            assert np.isclose(N, 2 * np.sinh(r1) ** 2, rtol=1e-12)
            assert np.isclose(out["delta_phi"],
                              1.0 / np.sqrt(N * (N + 2.0)), rtol=5e-3)
            assert out["sub_shot_noise"]
            assert out["db_below_snl"] > 0.0

    def test_heisenberg_limit_dict(self):
        h = heisenberg_limit(50.0)
        assert np.isclose(h["delta_phi_exact"],
                          1.0 / np.sqrt(50 * 52), rtol=1e-12)
        # asymptote: exact -> 1/N for large N
        big = heisenberg_limit(1e4)
        assert np.isclose(big["delta_phi_exact"]
                          / big["delta_phi_heisenberg"], 1.0, atol=1e-3)
        assert h["snl"] > h["delta_phi_exact"]

    def test_snr_enhancement_identity(self):
        for r in (0.3, 1.0, 2.0):
            out = snr_enhancement(r)
            assert np.isclose(out["enhancement"],
                              out["enhancement_exact_e2r"], rtol=1e-12)
            assert np.isclose(out["G"] ** 2 - out["g"] ** 2, 1.0,
                              rtol=1e-12)

    def test_identity_chain_at_zero_phase(self):
        """Balanced lossless chain at phi = 0: S(-r)S(r) = identity ->
        exact vacuum at the output (perfect dark fringe)."""
        st = su11_state(1.0, phi=0.0, unbalance=1.0)
        assert np.allclose(st.mean_photon_numbers(), 0.0, atol=1e-12)
        assert np.allclose(st.cov, 0.5 * np.eye(4), atol=1e-12)


class TestLossTolerance:
    def test_manceau_unbalanced_survives_80_percent(self):
        """Manceau PRL 119, 223604: gain factor 2 preserves
        supersensitivity at 80% detection loss (>= their 2.3 dB)."""
        out = phase_sensitivity(1.0, unbalance=2.0, eta_detection=0.2)
        assert out["sub_shot_noise"]
        assert out["db_below_snl"] >= 2.3
        # unbalancing beats balanced at the same loss
        bal = phase_sensitivity(1.0, unbalance=1.0, eta_detection=0.2)
        assert out["db_below_snl"] > bal["db_below_snl"]

    def test_balanced_dies_by_95_percent(self):
        lt = loss_tolerance_curve(1.0, unbalance=1.0,
                                  detection_losses=np.array([0.0, 0.5,
                                                             0.95]))
        assert lt["db_below_snl"][0] > lt["db_below_snl"][1]
        assert lt["db_below_snl"][2] < 0.0
        assert lt["max_tolerable_loss"] < 0.95

    def test_balanced_chain_loses_one_plus_eta_over_two_eta(self):
        """Balanced gain: the dark-fringe output is vacuum, and detection
        loss multiplies the phase variance by (1 + eta)/(2 eta); at
        r1 = 1 the 6.78 dB fall to 2.01 dB at 80 % loss and the advantage
        ends at 88 %, between the unbalanced chain's values."""
        for r1 in (0.6, 1.0, 1.5):
            base = phase_sensitivity(r1)
            for eta in (0.9, 0.5, 0.2, 0.1):
                out = phase_sensitivity(r1, eta_detection=eta)
                assert np.isclose((out["delta_phi"] / base["delta_phi"]) ** 2, (1 + eta) / (2 * eta), rtol=1e-4)
        assert np.isclose(phase_sensitivity(1.0, eta_detection=0.2)["db_below_snl"], 2.01, atol=0.01)
        assert phase_sensitivity(1.0, eta_detection=0.13)["sub_shot_noise"]
        assert not phase_sensitivity(1.0, eta_detection=0.11)["sub_shot_noise"]
        assert phase_sensitivity(1.0, unbalance=2.0, eta_detection=0.2)["db_below_snl"] > 5.0

    def test_frascella_anchors(self):
        """npj QI 7, 72: ~3 dB below SNL at 50% loss; tolerance to
        ~87%."""
        lt = loss_tolerance_curve(1.0, unbalance=2.0,
                                  detection_losses=np.array([0.5, 0.87,
                                                             0.95]))
        assert lt["db_below_snl"][0] >= 3.0
        assert lt["db_below_snl"][1] > 0.0
        assert lt["max_tolerable_loss"] >= 0.87

    def test_stronger_unbalance_flatter(self):
        d2 = phase_sensitivity(1.0, unbalance=2.0, eta_detection=0.13)
        d3 = phase_sensitivity(1.0, unbalance=3.0, eta_detection=0.13)
        assert d3["db_below_snl"] > d2["db_below_snl"]

    def test_internal_loss_not_protected(self):
        """50% loss INSIDE the interferometer kills supersensitivity
        even with unbalanced gain; the same loss at DETECTION does
        not."""
        internal = phase_sensitivity(1.0, unbalance=2.0,
                                     eta_internal=0.5)
        detection = phase_sensitivity(1.0, unbalance=2.0,
                                      eta_detection=0.5)
        assert not internal["sub_shot_noise"]
        assert detection["sub_shot_noise"]
        assert detection["db_below_snl"] > 5.0
