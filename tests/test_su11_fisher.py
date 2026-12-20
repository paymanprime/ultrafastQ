"""Anchors for the SU(1,1) Fisher-information + detector-realism layer.

Gaussian QFI formula calibrated on exact anchors (coherent 4|alpha|^2,
squeezed phase 2 sinh^2 2r, TMSV arm-phase sinh^2 2r). Probe QFI =
N(N+2) (the Yurke sensitivity IS the QCRB) and is invariant under the
second amplifier and detection loss by construction. Direct detection
saturates the QFI at the ideal dark fringe; PNR saturates it too;
homodyne is dark-fringe-blind (vacuum noise floor does not vanish with
the signal). Under detection loss the optimal working point SHIFTS
with k, and the scanned at-detector QFI grows with gain unbalance --
the Manceau protection in Fisher language, with CFI <= QFI pointwise.
Dark counts and electronic noise degrade the direct readout
monotonically and reduce exactly to the lossless forms at zero.
"""

import numpy as np

from ultrafastq.gaussian_multimode import (
    MultimodeGaussianState,
    phase_symplectic,
    squeezer_symplectic,
    two_mode_squeezer_symplectic,
)
from ultrafastq.su11_interferometer import (
    classical_fisher_information,
    fisher_summary,
    gaussian_qfi,
    phase_sensitivity,
    quantum_fisher_information,
)


class TestGaussianQFI:
    def test_exact_anchors(self):
        def coh(p, a=1.7):
            return MultimodeGaussianState.vacuum(1).displace(
                [a * np.exp(1j * p)])

        assert np.isclose(gaussian_qfi(coh, 0.3), 4 * 1.7**2,
                          rtol=1e-6)
        r = 0.6

        def sq(p):
            st = MultimodeGaussianState.vacuum(1).apply_symplectic(
                squeezer_symplectic([r], [0.0]))
            return st.apply_symplectic(phase_symplectic([p]))

        assert np.isclose(gaussian_qfi(sq, 0.3),
                          2 * np.sinh(2 * r) ** 2, rtol=1e-6)

        def tmsv(p):
            st = MultimodeGaussianState.vacuum(2).apply_symplectic(
                two_mode_squeezer_symplectic(2, 0, 1, r))
            return st.apply_symplectic(phase_symplectic([p, 0.0]))

        assert np.isclose(gaussian_qfi(tmsv, 0.3),
                          np.sinh(2 * r) ** 2, rtol=1e-6)

    def test_mixed_state_sane(self):
        r = 0.6

        def lossy(p):
            st = MultimodeGaussianState.vacuum(2).apply_symplectic(
                two_mode_squeezer_symplectic(2, 0, 1, r)) \
                .loss([0.7, 0.7])
            return st.apply_symplectic(phase_symplectic([p, 0.0]))

        q = gaussian_qfi(lossy, 0.3)
        assert 0.0 < q < np.sinh(2 * r) ** 2


class TestSU11QFI:
    def test_probe_qfi_is_yurke_qcrb(self):
        r = 0.7
        q = quantum_fisher_information(r, stage="post_encoding")
        n = 2 * np.sinh(r) ** 2
        assert np.isclose(q["qfi"], n * (n + 2), rtol=1e-6)
        assert np.isclose(q["qfi"], q["ideal_qfi"], rtol=1e-6)

    def test_probe_invariances(self):
        r = 0.7
        base = quantum_fisher_information(r)["qfi"]
        for k in (2.0, 3.0):
            assert np.isclose(
                quantum_fisher_information(r, unbalance=k)["qfi"],
                base, rtol=1e-8)
        assert np.isclose(
            quantum_fisher_information(r, eta_detection=0.3)["qfi"],
            base, rtol=1e-8)
        # ideal chain: OPA2 is unitary -> at-detector QFI = probe QFI
        assert np.isclose(
            quantum_fisher_information(r, stage="at_detector")["qfi"],
            base, rtol=1e-6)

    def test_internal_loss_reduces_probe_qfi(self):
        r = 0.7
        base = quantum_fisher_information(r)["qfi"]
        lossy = quantum_fisher_information(r, eta_internal=0.5)["qfi"]
        assert 0.0 < lossy < 0.5 * base

    def test_manceau_in_fisher_language(self):
        """Scanned at-detector QFI grows with gain unbalance under
        heavy detection loss; the optimum shifts off the dark fringe
        for k > 1."""
        r, eta = 0.7, 0.2
        qs = {k: quantum_fisher_information(
            r, unbalance=k, eta_detection=eta, stage="at_detector",
            scan_phi=True) for k in (1.0, 2.0, 3.0)}
        assert qs[1.0]["qfi"] < qs[2.0]["qfi"] < qs[3.0]["qfi"]
        probe = quantum_fisher_information(r)["qfi"]
        assert qs[3.0]["qfi"] < probe
        assert qs[2.0]["phi_opt"] > 0.1


class TestCFI:
    def test_direct_saturates_ideal(self):
        r = 0.7
        q = quantum_fisher_information(r)["qfi"]
        c = classical_fisher_information(r, "direct")["cfi"]
        assert np.isclose(c, q, rtol=1e-5)
        # equals the moment-based sensitivity of phase_sensitivity
        ps = phase_sensitivity(r)
        assert np.isclose(c, 1.0 / ps["delta_phi"] ** 2, rtol=5e-3)

    def test_pnr_saturates_ideal(self):
        r = 0.7
        q = quantum_fisher_information(r)["qfi"]
        c = classical_fisher_information(r, "pnr", dim=25)["cfi"]
        assert np.isclose(c, q, rtol=1e-5)                 # 1.2e-6 at r = 0.7 with 25 Fock levels per mode

    def test_homodyne_dark_fringe_blind(self):
        """Single-arm homodyne: vacuum noise floor persists at the
        dark fringe -> CFI ~ 0 there, finite away from it."""
        r = 0.7
        near = classical_fisher_information(r, "homodyne",
                                            phi=1e-3)["cfi"]
        away = classical_fisher_information(r, "homodyne",
                                            phi=0.5)["cfi"]
        q_away = quantum_fisher_information(r, phi=0.5,
                                            stage="at_detector")["qfi"]
        assert near < 1e-3
        assert away > 0.1
        assert away <= q_away * (1 + 1e-6)

    def test_cfi_never_exceeds_qfi(self):
        r, eta, k = 0.7, 0.2, 2.0
        for p in (0.05, 0.4, 1.0):
            q = quantum_fisher_information(
                r, phi=p, unbalance=k, eta_detection=eta,
                stage="at_detector")["qfi"]
            c = classical_fisher_information(
                r, "direct", phi=p, unbalance=k,
                eta_detection=eta)["cfi"]
            assert c <= q * (1 + 1e-6)


class TestDetectorRealism:
    def test_dark_counts_monotone_and_backward_compatible(self):
        r = 0.7
        base = phase_sensitivity(r)["delta_phi"]
        zero = phase_sensitivity(r, dark_counts=0.0,
                                 electronic_noise_var=0.0)["delta_phi"]
        assert zero == base
        prev = base
        for nu in (0.5, 2.0, 10.0):
            cur = phase_sensitivity(r, dark_counts=nu)["delta_phi"]
            assert cur > prev
            prev = cur
        noisy = phase_sensitivity(r, electronic_noise_var=5.0)
        assert noisy["delta_phi"] > base

    def test_dark_counts_in_cfi(self):
        r = 0.7
        clean = classical_fisher_information(r, "direct")["cfi"]
        dark = classical_fisher_information(r, "direct",
                                            dark_counts=2.0)["cfi"]
        assert dark < clean


class TestSummary:
    def test_summary_structure_and_efficiencies(self):
        s = fisher_summary(0.7)
        assert set(s["cfi"]) == {"direct", "homodyne", "pnr"}
        for v in s["readout_efficiency"].values():
            assert v <= 1.0 + 1e-6
        assert np.isclose(s["readout_efficiency"]["direct"], 1.0,
                          rtol=1e-3)
        assert abs(s["loss_gap"]) < 1e-6
        lossy = fisher_summary(0.7, unbalance=2.0, eta_detection=0.2,
                               include_pnr=False)
        assert lossy["loss_gap"] > 0
        assert lossy["readout_efficiency"]["direct"] > 0.9
