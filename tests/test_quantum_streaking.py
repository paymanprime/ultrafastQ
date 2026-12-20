"""Anchors for quantum_streaking (preprint provenance: Stammer
arXiv:2607.06395, Zhou/He arXiv:2604.13485).

Coherent: mean oscillates at omega with exact |alpha|/phi retrieval
(phi = 0.786 Zhou-He anchor), variance flat at vacuum, depth = 0.
Squeezed: mean squeezing-blind; variance modulates at 2w with depth
= tanh(2r) exact, var_min = e^{-2r}/2 exact, theta_s = 1.572 retrieved,
r round trip. Certification: squeezed yes / coherent no / thermal no.
g2 blind spot: two-mode BSV vs thermal with g2 gap < 0.03 -> streaking
discriminates (depth ~1 vs ~0). Cross-module: machine-precision
agreement with atto_interferometry.streaking_quantum_noise under the
parameter map E_c = kappa*sqrt(2)|alpha|*omega, E_v = kappa*omega/sqrt(2).
"""

import numpy as np

from ultrafastq.quantum_streaking import (
    certify_squeezing,
    first_moment_displacement,
    g2_blind_spot_demo,
    second_moment_2omega,
    streaking_trace,
)
from ultrafastq.states import GaussianState

OMEGA = 0.057
TAU = np.linspace(0.0, 6 * 2 * np.pi / OMEGA, 500)


class TestFirstMoment:
    def test_coherent_retrieval_exact(self):
        """Zhou-He anchor: phi = 0.786 retrieved; |alpha| exact and
        linear."""
        for a in (1.0, 2.0):
            st = GaussianState.vacuum().displaced(a * np.exp(1j * 0.786))
            m1 = first_moment_displacement(streaking_trace(st, TAU))
            assert np.isclose(m1["alpha_abs"], a, rtol=1e-9)
            assert np.isclose(m1["coherent_phase"], 0.786, atol=1e-9)

    def test_mean_is_squeezing_blind(self):
        a = 2.0 * np.exp(1j * 0.786)
        coh = streaking_trace(GaussianState.vacuum().displaced(a), TAU)
        sq = streaking_trace(
            GaussianState.squeezed_vacuum(0.8, phi=0.3).displaced(a), TAU)
        assert np.allclose(coh["mean_p"], sq["mean_p"], atol=1e-12)


class TestSecondMoment:
    def test_coherent_flat_at_vacuum(self):
        st = GaussianState.vacuum().displaced(2.0)
        m2 = second_moment_2omega(streaking_trace(st, TAU))
        assert m2["modulation_depth"] < 1e-12
        assert not m2["modulates_at_2w"]
        assert np.isclose(m2["var_min"], 0.5, rtol=1e-10)

    def test_squeezed_exact_laws(self):
        """depth = tanh 2r, var_min = e^{-2r}/2, theta_s = 1.572
        (Zhou-He), r round trip."""
        r = 0.7
        st = GaussianState.squeezed_vacuum(r, phi=1.572 / 2)
        m2 = second_moment_2omega(streaking_trace(st, TAU))
        assert np.isclose(m2["modulation_depth"], np.tanh(2 * r),
                          rtol=1e-6)
        assert np.isclose(m2["var_min"], 0.5 * np.exp(-2 * r),
                          rtol=1e-6)
        assert np.isclose(m2["squeeze_phase"], 1.572, atol=1e-4)
        assert np.isclose(m2["r_retrieved"], r, rtol=1e-4)
        assert m2["modulates_at_2w"]


class TestCertification:
    def test_squeezed_certified_coherent_thermal_not(self):
        sq = certify_squeezing(streaking_trace(
            GaussianState.squeezed_vacuum(0.7, phi=0.5), TAU))
        assert sq["certified"]
        assert np.isclose(sq["db_below_shot_noise"],
                          10 * np.log10(np.exp(1.4)), rtol=1e-4)
        coh = certify_squeezing(streaking_trace(
            GaussianState.vacuum().displaced(3.0), TAU))
        assert not coh["certified"]
        th = certify_squeezing(streaking_trace(
            GaussianState(np.zeros(2), 3.5 * np.eye(2)), TAU))
        assert not th["certified"]

    def test_full_retrieval_round_trip(self):
        """Zhou-He: (phi, theta) = (0.786, 1.572) plus r and |alpha|
        from one trace."""
        st = GaussianState.squeezed_vacuum(0.6, phi=1.572 / 2) \
            .displaced(2.0 * np.exp(1j * 0.786))
        out = certify_squeezing(streaking_trace(st, TAU))
        assert np.isclose(out["coherent_phase"], 0.786, atol=1e-6)
        assert np.isclose(out["squeeze_phase"], 1.572, atol=1e-3)
        assert np.isclose(out["r_retrieved"], 0.6, rtol=1e-3)
        assert np.isclose(out["alpha_abs"], 2.0, rtol=1e-6)


class TestG2BlindSpot:
    def test_certification_where_g2_fails(self):
        """Two-mode BSV mimics thermal g2 (gap < 0.03) yet streaking
        discriminates: full 2w modulation vs none."""
        demo = g2_blind_spot_demo(nbar_per_mode=25.0)
        assert demo["g2_gap"] < 0.03
        assert demo["bsv"]["modulation_depth"] > 0.99
        assert demo["thermal"]["modulation_depth"] < 1e-12
        assert demo["bsv_certified"]
        assert not demo["thermal_certified"]


class TestCrossModule:
    def test_matches_parametrized_zhou_he_model(self):
        """Machine-precision agreement with
        atto_interferometry.streaking_quantum_noise under
        E_c = kappa*sqrt(2)*|alpha|*omega, E_v = kappa*omega/sqrt(2)."""
        from ultrafastq.atto_interferometry import streaking_quantum_noise

        kap, a, r = 0.08, 2.0, 0.6
        st = GaussianState.squeezed_vacuum(r, phi=1.572 / 2) \
            .displaced(a * np.exp(1j * 0.786))
        tr = streaking_trace(st, TAU, coupling=kap, sigma0_sq=1e-4)
        ref = streaking_quantum_noise(
            TAU, r=r, theta=1.572, omega=OMEGA, phi=0.786,
            E_c=kap * np.sqrt(2) * a * OMEGA,
            E_v=kap * OMEGA / np.sqrt(2), sigma0_sq=1e-4,
            envelope_fn=lambda t: np.ones_like(t))
        assert np.allclose(tr["mean_p"], ref["mean_p"], atol=1e-12)
        assert np.allclose(tr["var_p"], ref["var_p"], atol=1e-12)

    def test_spectrogram_normalized(self):
        st = GaussianState.squeezed_vacuum(0.5)
        p = np.linspace(1.0, 3.0, 800)
        tr = streaking_trace(st, TAU[:50], p_grid=p)
        norms = np.trapezoid(tr["spectrogram"], p, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-6)
