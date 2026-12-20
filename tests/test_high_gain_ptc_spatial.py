"""High-gain PDC beyond fixed Schmidt modes, general
Floquet PTC with loss/dispersion/threshold and finite-squeezing clusters,
spatial-mode Gaussian states, interoperability."""

import os
import tempfile

import numpy as np
import pytest
from scipy.special import comb

from ultrafastq.bsv_source import fiber_fwm_jsa, gaussian_jsa, high_gain_pdc, mode_number_vs_gain
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ultrafastq.interop import (
    CONVENTIONS,
    export_gaussian,
    from_convention,
    import_gaussian,
    photon_number_moments_internal,
    to_convention,
    walrus_oracle,
)
from ultrafastq.photonic_time_crystal import (
    cluster_from_squeezers,
    lasing_threshold,
    ptc_bands_general,
    ptc_lossy_output,
    sellmeier_like,
)
from ultrafastq.structured_light import (
    coherent_vortex_state,
    harmonic_oam_spectrum,
    lg_mode,
    spin_orbit_entanglement,
    vector_beam_stokes,
)


class TestHighGainPDC:
    def test_separable_jsa_single_squeezer_at_any_gain(self):
        om = np.linspace(-3, 3, 13)
        dw = om[1] - om[0]
        f = np.exp(-om**2 / 2)
        env = np.outer(f, f)
        env /= np.sqrt(np.sum(env**2) * dw**2)
        for g in (0.3, 1.0, 2.0):
            out = high_gain_pdc(lambda z: env, g, n_z=20)
            assert len(out["r_k"]) == 1 and np.isclose(out["r_k"][0], g, atol=1e-6) and np.isclose(out["mode_number"], 1.0)

    def test_mode_number_matches_svd_at_low_gain_and_falls_with_gain(self):
        om = np.linspace(-3, 3, 13)
        jsa = gaussian_jsa(om, pump_width=1.0, gvm=0.8)
        mv = mode_number_vs_gain(jsa, np.array([0.05, 1.0, 3.0]), n_z=30)
        assert np.isclose(mv["mode_number"][0], mv["mode_number_low_gain"], rtol=0.01)
        assert mv["mode_number"][0] > mv["mode_number"][1] > mv["mode_number"][2] > 1.0
        # a moderate gain on this grid
        dep = high_gain_pdc(jsa, 1.4, n_z=30, pump_depletion=True, pump_photons=50.0)
        assert 0 < dep["pump_depletion_fraction"] < 0.3 and dep["photons"] < high_gain_pdc(jsa, 1.4, n_z=30)["photons"]
        assert high_gain_pdc(fiber_fwm_jsa(om, 1.0, beta2=0.5, gamma_spm=0.3), 0.5, n_z=20)["mode_number_low_gain"] > 1.5

    def test_z_independent_amplitude_follows_the_fixed_shape_law_on_any_window(self):
        """A z-independent double-Gaussian amplitude: the mode number at gain 3 is (sum n)^2 / sum n^2 of
        r_k = gain sqrt(lambda_k / lambda_0), on two frequency windows."""
        from ultrafastq.bsv_source import schmidt_spectrum
        ref = schmidt_spectrum(3.0, 1.0, 0.25)
        for half, n in ((4, 33), (6, 49)):
            om = np.linspace(-half, half, n)
            W_s, W_i = np.meshgrid(om, om, indexing="ij")
            env = np.exp(-((W_s + W_i) ** 2) / 4.0 - (W_s - W_i) ** 2 / (4 * 0.25**2)).astype(complex)
            out = high_gain_pdc(lambda z: env, 3.0, n_z=20)
            assert np.isclose(out["mode_number_low_gain"], ref["schmidt_K"], rtol=1e-4)
            assert np.isclose(out["mode_number"], ref["m_eff"], rtol=1e-4)
            assert np.allclose(out["r_k"][:4], ref["r_k"][:4], rtol=1e-4)

    def test_mismatched_source_mode_number_is_converged_in_the_window(self):
        """Gaussian pump with a group-velocity mismatch of 0.8: the mode number at gain 3 is 1.31 on windows of
        +-12 and +-24 pump widths, while the low-gain Schmidt number of the sinc amplitude still rises with the
        window."""
        rows = [high_gain_pdc(gaussian_jsa(np.linspace(-half, half, n), pump_width=1.0, gvm=0.8), 3.0, n_z=30)
                for half, n in ((12, 49), (24, 97))]
        assert abs(rows[0]["mode_number"] - rows[1]["mode_number"]) < 5e-3
        assert abs(rows[1]["mode_number"] - 1.311) < 2e-3
        assert rows[1]["mode_number_low_gain"] > rows[0]["mode_number_low_gain"] + 0.05


class TestGeneralFloquet:
    d, Om = 0.1, 2.0
    T = 2 * np.pi / Om
    eps = staticmethod(lambda t: 1.0 + 0.1 * np.cos(2.0 * t))

    def test_gap_position_and_dispersion(self):
        ks = np.linspace(0.6, 1.4, 41)
        b = ptc_bands_general(ks, self.eps, self.T)
        assert 0.95 < b["gap_k"].min() and b["gap_k"].max() < 1.05          # first gap at omega_k = Omega/2
        b2 = ptc_bands_general(ks, self.eps, self.T, dispersion_fn=sellmeier_like(1.0, 0.1))
        assert b2["gap_k"].min() > b["gap_k"].max()                          # dispersion shifts the gap
        sq = ptc_bands_general(ks, lambda t: 1.0 + 0.1 * np.sign(np.cos(2.0 * t)), self.T)
        assert sq["growth_rate"].max() > b["growth_rate"].max()

    def test_loss_threshold_and_bandwidth(self):
        lossless = ptc_lossy_output(1.0, self.eps, self.T, 20)
        lossy = ptc_lossy_output(1.0, self.eps, self.T, 20, loss_rate=0.01)
        assert lossless["purity"] > 0.999 and lossy["purity"] < 0.9 and lossy["photons"] < lossless["photons"]
        # R7: continuous Lyapunov integration versus the lumped recursion (first order in γT)
        from scipy.integrate import solve_ivp

        from ultrafastq.photonic_time_crystal import ptc_lossy_output_lumped
        def rhs(t, y):
            S = y.reshape(2, 2)
            A = np.array([[0.0, 1.0], [-1.0 / self.eps(t), -0.02]])
            D = np.diag([0.0, 0.02])
            return (A @ S + S @ A.T + D).ravel()
        ref = solve_ivp(rhs, (0, 20 * self.T), (0.5 * np.eye(2)).ravel(), rtol=1e-9, atol=1e-12).y[:, -1].reshape(2, 2)
        assert np.allclose(lossy["covariance"], ref, rtol=1e-4)
        lumped = ptc_lossy_output_lumped(1.0, self.eps, self.T, 20, loss_rate=0.01)
        assert 0.9 < lumped["photons"] / lossy["photons"] < 1.0
        env = ptc_lossy_output(1.0, self.eps, self.T, 20, envelope=lambda m: np.sin(np.pi * (m + 0.5) / 20) ** 2)
        assert env["photons"] < lossless["photons"]

    def test_lasing_threshold_is_the_root_of_the_net_growth_rate(self):
        from ultrafastq.photonic_time_crystal import floquet_exponent, monodromy

        def net(g):
            return floquet_exponent(monodromy(1.0, self.eps, self.T, g), self.T)["growth_rate"]

        th = lasing_threshold(1.0, self.eps, self.T, np.linspace(0, 0.05, 11))
        g_th = th["threshold_loss"]
        assert th["lossless_growth"] > 0 and abs(th["growth_at_threshold"]) < 1e-10 and abs(net(g_th)) < 1e-10
        assert net(g_th - 1e-4) > 0 > net(g_th + 1e-4)
        assert np.isclose(g_th, 0.025059, rtol=2e-4)                     # 0.0251, not a point of the grid of step 0.005
        # the root does not depend on the grid of the growth curve
        coarse = lasing_threshold(1.0, self.eps, self.T, np.array([0.0, 0.03, 0.06]))
        assert np.isclose(coarse["threshold_loss"], g_th, rtol=1e-9) and len(coarse["growth_rate"]) == 3
        # a mode outside the gap does not grow: threshold 0
        assert lasing_threshold(1.3, self.eps, self.T, [0.0, 0.01])["threshold_loss"] == 0.0

    def test_photon_number_grows_below_the_threshold_and_saturates_above(self):
        th = lasing_threshold(1.0, self.eps, self.T, [0.0])["threshold_loss"]
        below = 0.5 * (np.exp(ptc_lossy_output(1.0, self.eps, self.T, 160, loss_rate=0.8 * th)["log_trace_path"]) - 1)
        above = ptc_lossy_output(1.0, self.eps, self.T, 320, loss_rate=1.2 * th)
        path = 0.5 * (np.exp(above["log_trace_path"]) - 1)
        assert below[159] > 10 * below[79] and below[79] > 4 * below[39]
        assert abs(path[319] / path[159] - 1) < 0.01 and 0.5 < above["purity"] < 0.6

    def test_cluster_from_squeezers(self):
        cl = cluster_from_squeezers(9, 1.2, "square")
        assert np.allclose(cl["nullifier_variances"], 0.5 * np.exp(-2.4), atol=1e-9)
        assert cl["fraction_below_gkp_threshold"] == 1.0
        weak = cluster_from_squeezers(5, 0.3, "linear")
        assert weak["fraction_below_gkp_threshold"] == 0.0


class TestSpatialModes:
    def test_oam_spectrum_anchors(self):
        q = 5
        single = harmonic_oam_spectrum(coherent_vortex_state([3.0]), [1], q, n_samples=500)
        assert list(single["L"]) == [q] and np.isclose(single["P"][0], 1.0)
        bal = harmonic_oam_spectrum(coherent_vortex_state([30.0, 30.0]), [1, -1], q, n_samples=500)
        expected = np.array([comb(q, k) ** 2 for k in range(q + 1)])
        expected /= expected.sum()
        assert np.allclose(bal["P"], expected, atol=0.01)               # amplitudes add: weights ∝ C(q,k)²
        r = np.linspace(0, 4, 400)
        lg = lg_mode(r, np.zeros_like(r), 0, 1)
        assert np.isclose(np.trapezoid(np.abs(lg) ** 2 * 2 * np.pi * r, r), 1.0, atol=1e-3)

    def test_vector_beam_and_spin_orbit(self):
        coh = vector_beam_stokes(coherent_vortex_state([2.0, 2.0]))
        assert np.isclose(coh["S0"], 8.0) and np.isclose(coh["var_S1"], 8.0) and not coh["polarization_squeezed_S1"]
        sq = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.5)).displace([2.0, 2.0])
        st = vector_beam_stokes(sq)
        assert st["polarization_squeezed_S1"] and st["var_S1"] < st["S0"]
        so = spin_orbit_entanglement(sq)
        assert so["quantum_entangled"] and np.isclose(so["log_negativity"], 2 * 0.5 / np.log(2), rtol=1e-6)

    def test_classical_nonseparability_is_the_concurrence_of_the_mean_field(self):
        """2 sqrt(n_H n_V)/(n_H + n_V): 1 for a balanced coherent vector beam, 0.8 at a power ratio 4 : 1, 0 for one
        mode; the product state of two coherent modes has no quantum entanglement at any ratio."""
        for a_h, a_v in ((2.0, 2.0), (2.0, 1.0), (3.0, 0.5), (2.0, 0.0)):
            so = spin_orbit_entanglement(coherent_vortex_state([a_h, a_v]))
            assert np.isclose(so["classical_nonseparability"], 2 * a_h * a_v / (a_h**2 + a_v**2), atol=1e-9)
            assert not so["quantum_entangled"]
        assert np.isclose(spin_orbit_entanglement(coherent_vortex_state([2.0, 1.0]))["classical_nonseparability"], 0.8)


class TestInterop:
    def test_conventions_round_trip_and_files(self):
        st = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.6)).displace([1.0 + 0.5j, -0.3j])
        for name in CONVENTIONS:
            d = to_convention(st, name)
            back = from_convention(d["mean"], d["cov"], name)
            assert np.allclose(back.cov, st.cov) and np.allclose(back.mean, st.mean)
        sf = to_convention(MultimodeGaussianState.vacuum(1), "strawberryfields")
        assert np.allclose(sf["cov"], np.eye(2))                             # hbar = 2 vacuum
        with tempfile.TemporaryDirectory() as td:
            for ext in (".npz", ".json"):
                back = import_gaussian(export_gaussian(st, os.path.join(td, "s" + ext), target="thewalrus"))
                assert np.allclose(back.cov, st.cov) and np.allclose(back.mean, st.mean)

    def test_walrus_oracle_if_available(self):
        pytest.importorskip("thewalrus")
        st = MultimodeGaussianState.vacuum(1).displace([0.8])
        p = walrus_oracle(st)["probabilities"]
        assert np.isclose(np.sum(np.arange(len(p)) * p), photon_number_moments_internal(st)["mean_photons"][0], atol=1e-3)


def test_general_floquet_takes_the_permittivity():
    """The eps(t) convention stated: eps = (1 + 2 delta cos Omega t)^2 is the index modulation of the closed form and
    opens its gap kappa = delta Omega / 2; eps = 1 + 2 delta cos Omega t opens half of it."""
    from ultrafastq.photonic_time_crystal import floquet_band_structure
    delta, Om = 0.05, 2.0
    T = 2 * np.pi / Om
    k = np.array([1.0])
    index = ptc_bands_general(k, lambda t: (1 + 2 * delta * np.cos(Om * t)) ** 2, T)["growth_rate"][0]
    perm = ptc_bands_general(k, lambda t: 1 + 2 * delta * np.cos(Om * t), T)["growth_rate"][0]
    kappa = floquet_band_structure(delta, Om, np.array([1.0]))["kappa"]
    assert abs(index / kappa - 1) < 0.01 and abs(perm / kappa - 0.5) < 0.01
