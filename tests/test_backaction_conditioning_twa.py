"""Driver back-action, Fock conditioning of joint
driver-harmonic states, truncated-Wigner SDE."""

import numpy as np
import pytest

from ultrafastq.dynamics import lossy_gaussian_covariance, self_consistent_driver, truncated_wigner
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ultrafastq.media import GasJet
from ultrafastq.nongaussian import SumOfGaussians, negativity_volume
from ultrafastq.qed import condition_on_harmonic, joint_driver_harmonic_state
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = wavelength_nm_to_omega_au(800.0)


class TestTruncatedWigner:
    def test_pure_loss_reproduces_gaussian_law(self):
        rng = np.random.default_rng(1)
        cov0 = 0.5 * np.diag([np.exp(-1.0), np.exp(1.0)])
        tw = truncated_wigner(3.0, cov0, 1.0, loss_rate=0.7, n_traj=20000, n_steps=200, rng=rng)
        exact = lossy_gaussian_covariance(cov0, 0.7, 1.0)
        assert np.allclose(np.diag(tw["cov"]), np.diag(exact), rtol=0.06)
        assert np.isclose(tw["mean"], 3.0 * np.exp(-0.35), rtol=0.01)

    def test_kerr_mean_field_rotation_and_parametric_growth(self):
        rng = np.random.default_rng(2)
        tw = truncated_wigner(4.0, 0.5 * np.eye(2), 1.0, kerr_gamma=0.05, n_traj=8000, n_steps=400, rng=rng)
        assert np.isclose(np.angle(tw["mean"]), -0.05 * 16.0, atol=0.02)
        assert abs(tw["g2"] - 1.0) < 0.02
        par = truncated_wigner(0.0, 0.5 * np.eye(2), 1.0, parametric_gain=0.4, n_traj=20000, n_steps=400, rng=rng)
        ev = np.linalg.eigvalsh(par["cov"])
        assert np.isclose(ev[1], 0.5 * np.exp(0.8), rtol=0.06) and np.isclose(ev[0], 0.5 * np.exp(-0.8), rtol=0.06)


class TestConditioning:
    def test_tmsv_heralding_is_exact(self):
        r = 0.6
        tmsv = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r))
        xv = np.linspace(-4, 4, 81)
        for n, ref in ((0, SumOfGaussians.vacuum()), (1, SumOfGaussians.fock1())):
            out = condition_on_harmonic(tmsv, n=n, mode=1)
            assert np.isclose(out["probability"], np.tanh(r) ** (2 * n) / np.cosh(r) ** 2, rtol=1e-9)
            assert np.max(np.abs(out["state"].wigner(xv, xv) - ref.wigner(xv, xv))) < 1e-12

    def test_product_state_unchanged_and_errors(self):
        prod = MultimodeGaussianState.vacuum(2).displace([1.0 + 0.5j, 0.3])
        out = condition_on_harmonic(prod, n=1, mode=1)
        xv = np.linspace(-3, 5, 61)
        assert np.max(np.abs(out["state"].wigner(xv, xv) - SumOfGaussians.coherent(1.0 + 0.5j).wigner(xv, xv))) < 1e-10
        assert np.isclose(out["probability"], 0.09 * np.exp(-0.09), rtol=1e-9)
        with pytest.raises(NotImplementedError):
            condition_on_harmonic(prod, n=2)
        with pytest.raises(ValueError):
            joint_driver_harmonic_state(0.5 * np.eye(2), 1.2 * np.eye(2))

    def test_heralded_non_gaussian_driver(self):
        """A squeezed-vacuum driver coupled with gain 0.5: heralding one
        harmonic photon leaves a Wigner-negative driver state."""
        Sd = 0.5 * np.diag([np.exp(-1.0), np.exp(1.0)])
        J = joint_driver_harmonic_state(Sd, 0.5 * np.eye(2))
        out = condition_on_harmonic(J, n=1, mode=1)
        xv = np.linspace(-5, 5, 161)
        W = out["state"].wigner(xv, xv)
        assert np.isclose(W.min(), -1 / np.pi, atol=1e-6) and W.max() < 1 / np.pi   # squeezed single photon
        nv = negativity_volume(out["state"])
        nv = nv["negativity_volume"] if isinstance(nv, dict) else nv
        assert nv > 0.1 and 0 < out["probability"] < 1
        # QuTiP oracle: heralded photon subtraction from a squeezed vacuum
        import qutip as qt
        dim, r, ell = 40, 0.5, 0.5
        psi = qt.tensor(qt.squeeze(dim, r) * qt.basis(dim, 0), qt.basis(dim, 0))
        th = np.arcsin(ell)
        U = (th * (qt.tensor(qt.create(dim), qt.destroy(dim)) - qt.tensor(qt.destroy(dim), qt.create(dim)))).expm()
        cond = qt.tensor(qt.qeye(dim), qt.basis(dim, 1).proj()) * (U * psi)
        P = cond.norm() ** 2
        rho_d = (cond * cond.dag()).ptrace(0) / P
        J2 = joint_driver_harmonic_state(0.5 * np.diag([np.exp(-2 * r), np.exp(2 * r)]), ell)
        out2 = condition_on_harmonic(J2, n=1, mode=1)
        assert np.isclose(out2["probability"], P, rtol=1e-6)
        assert np.max(np.abs(qt.wigner(rho_d, xv, xv, g=np.sqrt(2)) - out2["state"].wigner(xv, xv).T)) < 1e-7


class TestBackAction:
    def test_zero_density_identity_and_scaling(self):
        E0 = intensity_wcm2_to_E0_au(1.5e14)
        kw = dict(n_slices=3, n_cycles=6, pts_per_cycle=100)
        zero = self_consistent_driver(GasJet(0.5), E0, W, 0.0, 1e6, **kw)
        assert zero["phase_nl"] == 0.0 and zero["energy_loss_fraction"] == 0.0
        assert np.allclose(zero["driver_cov_out"], 0.5 * np.eye(2))
        a = self_consistent_driver(GasJet(0.5), E0, W, 3e-6, 1.89e6, **kw)
        b = self_consistent_driver(GasJet(0.5), E0, W, 3e-6, 2 * 1.89e6, **kw)
        assert a["phase_plasma"] < 0 and abs(b["phase_plasma"]) > abs(a["phase_plasma"])
        assert a["driver_min_variance"] < 0.45 < 0.55 < a["driver_max_variance"]     # Kerr-type shear
        assert 0.9 < a["driver_purity"] <= 1.0 + 1e-9 and 0 < a["energy_loss_fraction"] < 0.1
        weak = self_consistent_driver(GasJet(0.5), intensity_wcm2_to_E0_au(3e13), W, 3e-6, 1.89e6, **kw)
        assert abs(weak["driver_min_variance"] - 0.5) < 0.01                          # no ionization, no shear
        # R6: temporal-mode-resolved back-action is weaker than the peak-shear bound; linearization scope
        from ultrafastq.dynamics import linearization_check, plasma_defocusing_length, temporal_mode_backaction
        tm = temporal_mode_backaction(GasJet(0.5), E0, W, 3e-6, 1.89e6, n_cycles=6, pts_per_cycle=100)
        assert 0.3 < tm["shear_reduction"] < 0.8 and tm["driver_min_variance"] > a["driver_min_variance"]
        assert 0.95 < tm["mode_matching"] <= 1.0 and "upper bound" in a["bound"]
        coh = linearization_check(GasJet(0.5), E0, W, 3e-6, 1.89e6, photons_per_pulse=1e10, n_cycles=6, pts_per_cycle=100)
        bsv = linearization_check(GasJet(0.5), E0, W, 3e-6, 1.89e6, relative_intensity_fluctuation=1.0, n_cycles=6, pts_per_cycle=100)
        assert coh["linearization_valid"] and not bsv["linearization_valid"]
        lens = plasma_defocusing_length(a["phase_plasma"], 30e-6 / 5.29177e-11, W)
        assert lens["focal_length_au"] > 1.89e6                                        # weak within the medium
