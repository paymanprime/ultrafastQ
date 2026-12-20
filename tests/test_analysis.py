"""Anchors for the analysis module — every routine validated by the
simulate → analyze round trip against the library's own forward models.

Tomography: POVM completeness; likelihood monotone; coherent-state
fidelity > 0.97 with ⟨n⟩ recovered; squeezed-vacuum quadrature variances
e^{∓2r}/2 within 10%; cat-state Wigner negativity recovered.
Estimators: Poisson g² ≈ 1 / thermal ≈ 2 with truth inside the 95% CI;
CI width shrinks ~1/√N; Mandel-Q non-classicality flag on sub-Poissonian
data; joint-bootstrap Cauchy–Schwarz violation on twin-beam records.
Bayesian: squeezing r recovered from homodyne-variance data; (L_abs,
L_coh) recovered from a Constant-yield length scan; posterior narrows
with lower noise; Poisson path recovers a rate parameter.
"""

import numpy as np
import pytest

from ultrafastq.analysis import (
    bayesian_inference,
    cross_g2_estimate,
    fidelity,
    g2_estimate,
    mandel_q_estimate,
    mlqst_homodyne,
    quadrature_wavefunctions,
    rho_quadrature_variance,
    sample_homodyne,
    state_to_fock_rho,
)
from ultrafastq.qed import CoherentSuperposition
from ultrafastq.states import GaussianState


class TestTomography:
    def test_povm_completeness(self):
        """∫ dx |φ_n(x)|² = 1 for every n (normalized eigenfunctions)."""
        x = np.linspace(-12, 12, 4001)
        phi = quadrature_wavefunctions(x, 18)
        norms = np.trapezoid(phi**2, x, axis=0)
        assert np.allclose(norms, 1.0, atol=1e-8)

    def test_coherent_round_trip(self):
        """20k samples of |α = 1.5⟩: monotone likelihood, F > 0.97,
        ⟨n⟩ within 5%."""
        st = GaussianState.vacuum().displaced(1.5 + 0.0j)
        x, th = sample_homodyne(st, 20000, rng=np.random.default_rng(1))
        out = mlqst_homodyne(x, th, n_max=15, n_iter=150)
        ll = out["log_likelihood"]
        assert np.all(np.diff(ll) > -1e-9)          # monotone anchor
        ref = state_to_fock_rho(CoherentSuperposition([1.5 + 0j], [1.0]),
                                15)
        assert fidelity(out["rho"], ref) > 0.97
        assert np.isclose(out["mean_n"], 2.25, rtol=0.05)

    def test_asymmetric_state_orientation(self):
        """Phase-asymmetric anchor (alpha = 1 + 1j): catches BOTH the
        R-matrix orientation and the e^{+in theta} sign convention —
        neither is visible to reflection-symmetric test states (the
        reflected reconstruction has IDENTICAL likelihood)."""
        st = GaussianState.vacuum().displaced(1.0 + 1.0j)
        x, th = sample_homodyne(st, 15000,
                                rng=np.random.default_rng(4))
        out = mlqst_homodyne(x, th, n_max=12, n_iter=120)
        d = 12
        a = np.diag(np.sqrt(np.arange(1, d)), k=1)
        xq = (a + a.conj().T) / np.sqrt(2)
        pq = (a - a.conj().T) / (1j * np.sqrt(2))
        assert np.isclose(np.real(np.trace(out["rho"] @ xq)),
                          np.sqrt(2), rtol=0.05)
        assert np.isclose(np.real(np.trace(out["rho"] @ pq)),
                          np.sqrt(2), rtol=0.05)

    def test_squeezed_variances_recovered(self):
        r = 0.6
        st = GaussianState.squeezed_vacuum(r)
        x, th = sample_homodyne(st, 25000, rng=np.random.default_rng(2))
        out = mlqst_homodyne(x, th, n_max=16, n_iter=200)
        v_min = rho_quadrature_variance(out["rho"], 0.0)
        v_max = rho_quadrature_variance(out["rho"], np.pi / 2)
        assert np.isclose(v_min, 0.5 * np.exp(-2 * r), rtol=0.10)
        assert np.isclose(v_max, 0.5 * np.exp(+2 * r), rtol=0.10)

    def test_cat_negativity_recovered(self):
        """The hard anchor: reconstructed cat has negative Wigner at the
        origin region (odd-cat-like fringes) — non-Gaussianity survives
        the ML round trip."""
        qt = pytest.importorskip("qutip")
        cat = CoherentSuperposition([1.6 + 0j, -1.6 + 0j], [1.0, 1.0])
        x, th = sample_homodyne(cat, 30000,
                                thetas=np.linspace(0, np.pi, 16,
                                                   endpoint=False),
                                rng=np.random.default_rng(3))
        out = mlqst_homodyne(x, th, n_max=18, n_iter=250)
        ref = state_to_fock_rho(cat, 18)
        assert fidelity(out["rho"], ref) > 0.9
        xv = np.linspace(-4, 4, 121)
        W = qt.wigner(qt.Qobj(out["rho"]), xv, xv)
        assert W.min() < -0.01


class TestEstimators:
    def test_poisson_and_thermal_g2(self):
        rng = np.random.default_rng(4)
        pois = rng.poisson(3.0, 40000)
        out_p = g2_estimate(pois, n_bootstrap=300, rng=rng)
        assert out_p["ci95"][0] < 1.0 < out_p["ci95"][1]
        th = rng.geometric(1.0 / (1 + 4.0), 40000) - 1  # nbar = 4 thermal
        out_t = g2_estimate(th, n_bootstrap=300, rng=rng)
        assert out_t["ci95"][0] < 2.0 < out_t["ci95"][1]
        assert abs(out_t["g2"] - 2.0) < 0.05

    def test_ci_shrinks_sqrt_n(self):
        rng = np.random.default_rng(5)
        big = rng.poisson(3.0, 64000)
        w = []
        for n in (4000, 64000):
            o = g2_estimate(big[:n], n_bootstrap=400,
                            rng=np.random.default_rng(6))
            w.append(o["ci68"][1] - o["ci68"][0])
        assert np.isclose(w[0] / w[1], 4.0, rtol=0.35)   # sqrt(16)

    def test_mandel_q_nonclassical_flag(self):
        rng = np.random.default_rng(7)
        # sub-Poissonian: binomial with high success prob
        sub = rng.binomial(4, 0.9, 30000)
        out = mandel_q_estimate(sub, n_bootstrap=300, rng=rng)
        assert out["mandel_q"] < 0
        assert out["nonclassical"]
        pois = rng.poisson(3.6, 30000)
        out_p = mandel_q_estimate(pois, n_bootstrap=300, rng=rng)
        assert not out_p["nonclassical"]

    def test_twin_beam_cs_violation(self):
        """Correlated twin counts (shared Poisson pairs + tiny noise):
        joint bootstrap flags Cauchy–Schwarz violation."""
        rng = np.random.default_rng(8)
        pairs = rng.poisson(1.5, 30000)
        a = pairs + rng.poisson(0.02, 30000)
        b = pairs + rng.poisson(0.02, 30000)
        out = cross_g2_estimate(a, b, n_bootstrap=300, rng=rng)
        assert out["cs_violated"]
        assert out["cs_ratio"] > 1.1
        # independent channels: no violation
        ind = cross_g2_estimate(rng.poisson(1.5, 30000),
                                rng.poisson(1.5, 30000),
                                n_bootstrap=300, rng=rng)
        assert not ind["cs_violated"]


    def test_bca_intervals_and_their_documented_coverage(self):
        """"""
        import ultrafastq.analysis.estimators as E
        c = np.random.default_rng(9).geometric(1 / 3.0, 3000) - 1
        p = g2_estimate(c, n_bootstrap=400, rng=np.random.default_rng(1))
        b = g2_estimate(c, n_bootstrap=400, rng=np.random.default_rng(1), method="bca")
        assert (p["interval_method"], b["interval_method"]) == ("percentile", "bca")
        assert b["g2"] == p["g2"] and b["std"] == p["std"] and b["ci95"] != p["ci95"]
        assert b["ci95"][0] < b["g2"] < b["ci95"][1] and b["ci68"][0] < b["g2"] < b["ci68"][1]
        q = mandel_q_estimate(c, n_bootstrap=200, method="bca")
        x = cross_g2_estimate(c, c[::-1], n_bootstrap=200, method="bca")
        assert q["interval_method"] == x["interval_method"] == "bca"
        with pytest.raises(ValueError):
            g2_estimate(c, method="bootstrap-t")
        assert "0.925" in E.__doc__ and "calibrated" not in E.__doc__.split("Coverage")[0]


class TestBayesian:
    def test_squeezing_from_homodyne_variances(self):
        """Recover r from Var X_θ measured at a phase set — the forward
        model is the library's rotated-covariance law."""
        r_true = 0.8
        thetas = np.linspace(0, np.pi, 25)

        def forward(r):
            st = GaussianState.squeezed_vacuum(r)
            return np.array([[np.cos(t), np.sin(t)] @ st.cov
                             @ [np.cos(t), np.sin(t)] for t in thetas])

        rng = np.random.default_rng(9)
        data = forward(r_true) + rng.normal(0, 0.01, len(thetas))
        out = bayesian_inference(data, forward,
                                 {"r": np.linspace(0.2, 1.4, 121)},
                                 noise_sigma=0.01)
        assert abs(out["map"]["r"] - r_true) < 0.02
        lo, hi = out["ci95"]["r"]
        assert lo < r_true < hi

    def test_posterior_narrows_with_noise(self):
        thetas = np.linspace(0, np.pi, 25)

        def forward(r):
            st = GaussianState.squeezed_vacuum(r)
            return np.array([[np.cos(t), np.sin(t)] @ st.cov
                             @ [np.cos(t), np.sin(t)] for t in thetas])

        data = forward(0.8)
        # fine grid (cell 5e-4) so the interval resolves the sigma
        # scaling instead of saturating at the one-cell floor
        widths = []
        for sig in (0.05, 0.005):
            out = bayesian_inference(data, forward,
                                     {"r": np.linspace(0.6, 1.0, 801)},
                                     noise_sigma=sig)
            lo, hi = out["ci95"]["r"]
            widths.append(hi - lo)
        # gaussian likelihood: width proportional to sigma (10x)
        assert widths[1] < 0.2 * widths[0]
        assert np.isclose(widths[0] / widths[1], 10.0, rtol=0.3)

    def test_2d_constant_yield_inference(self):
        """Recover (L_abs, L_coh) from a Constant-formula length scan —
        inference against the propagation module's forward model."""
        from ultrafastq.propagation import constant_yield

        L = np.linspace(0.1e-3, 6e-3, 40)
        La_t, Lc_t = 0.8e-3, 2.0e-3

        def forward(L_abs, L_coh):
            return np.array([constant_yield(l, L_abs, L_coh) for l in L])

        rng = np.random.default_rng(10)
        truth = forward(La_t, Lc_t)
        data = truth + rng.normal(0, 0.02 * truth.max(), len(L))
        out = bayesian_inference(
            data, forward,
            {"L_abs": np.linspace(0.4e-3, 1.4e-3, 41),
             "L_coh": np.linspace(1.0e-3, 3.5e-3, 41)},
            noise_sigma=0.02 * truth.max())
        assert abs(out["map"]["L_abs"] - La_t) < 0.08e-3
        assert abs(out["map"]["L_coh"] - Lc_t) < 0.15e-3
        for k, t in (("L_abs", La_t), ("L_coh", Lc_t)):
            lo, hi = out["ci95"][k]
            assert lo < t < hi

    def test_poisson_rate_recovery(self):
        rng = np.random.default_rng(11)
        lam_true = 4.2
        data = rng.poisson(lam_true, 500).astype(float)

        def forward(lam):
            return np.full_like(data, lam)

        out = bayesian_inference(data, forward,
                                 {"lam": np.linspace(3.0, 5.5, 126)},
                                 likelihood="poisson")
        # flat-prior Poisson posterior centers on the SAMPLE mean (the
        # sufficient statistic); the truth lands inside the 95% CI
        assert abs(out["mean"]["lam"] - data.mean()) < 0.02
        lo, hi = out["ci95"]["lam"]
        assert lo < lam_true < hi
        # interval width ~ 2*1.96*sqrt(lam/N)
        assert np.isclose(hi - lo, 2 * 1.96 * np.sqrt(4.2 / 500),
                          rtol=0.25)
