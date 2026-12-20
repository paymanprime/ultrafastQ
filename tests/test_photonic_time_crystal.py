"""Anchors for photonic_time_crystal (Lyubarov et al., Optica Quantum
3, 366 (2025)).

Band structure: closed-form growth vs EXACT Floquet monodromy of the
Mathieu ODE (center 2e-4 relative; |eig| = 1 outside; tongue edges at
1 +- |q|). Vacuum amplification: the detuned-amplifier photon spectrum
against the exact Gaussian evolution of the mode equation inside, at
and outside the gap; n_max = sinh^2(kappa T) at the gap center,
symmetric, bounded outside; delta = 0 -> vacuum.
Output state: EXACT identity with bsv_source.bogoliubov_evolve
(twin-beam); per-pair E_N = 2r/ln2, Duan-Simon violated. Cluster
layer: nullifier law Var = 0.5 e^{-2r} EXACT for any graph (linear and
star tested), -> 0.5 at r = 0; every single-node cut entangled; CZ
gates symplectic.
"""

import numpy as np

from ultrafastq.photonic_time_crystal import (
    cluster_state_synthesis,
    entanglement_spectrum,
    floquet_band_structure,
    floquet_monodromy,
    nullifier_variances,
    ptc_lossy_output,
    ptc_output_state,
    vacuum_amplification,
)


class TestBandStructure:
    def test_closed_form_vs_monodromy(self):
        delta = 0.02
        q = -2.0 * delta
        center = floquet_monodromy(1.0, q)
        assert np.isclose(center["mu"], delta, rtol=0.02)
        assert np.isclose(center["mu"], center["mu_first_order"],
                          rtol=0.02)
        half = floquet_monodromy(1.0 + 0.5 * abs(q), q)
        assert np.isclose(half["mu"], half["mu_first_order"],
                          rtol=0.02)
        out = floquet_monodromy(1.0 + 2.0 * abs(q), q)
        assert not out["unstable"]
        assert np.allclose(out["eig_abs"], 1.0, atol=1e-6)

    def test_tongue_edges(self):
        q = -0.04
        a_scan = np.linspace(0.90, 1.10, 81)
        mus = np.array([floquet_monodromy(a, q)["mu"] for a in a_scan])
        unst = a_scan[mus > 1e-6]
        assert np.isclose(unst.min(), 1.0 - abs(q), atol=0.005)
        assert np.isclose(unst.max(), 1.0 + abs(q), atol=0.005)

    def test_closed_form_gap(self):
        band = floquet_band_structure(0.05, 2.0,
                                      np.linspace(0.9, 1.1, 401))
        assert np.isclose(band["kappa"], 0.05, rtol=1e-12)
        assert np.isclose(band["growth"].max(), 0.05, rtol=1e-4)
        lo, hi = band["gap_edges"]
        assert np.isclose(lo, 0.95, rtol=1e-12)
        assert np.isclose(hi, 1.05, rtol=1e-12)
        assert np.all(band["growth"][~band["in_gap"]] == 0.0)


class TestVacuumAmplification:
    def test_photon_spectrum_peak_and_symmetry(self):
        va = vacuum_amplification(0.05, 2.0, duration=30.0)
        assert np.isclose(va["n_max"], np.sinh(0.05 * 30.0) ** 2,
                          rtol=1e-12)
        assert np.isclose(va["n_photons"].max(), va["n_max"], rtol=1e-12)
        i0 = int(np.argmax(va["n_photons"]))
        assert np.isclose(va["omega"][i0], 1.0, atol=1e-12)
        assert np.allclose(va["n_photons"], va["n_photons"][::-1],
                           rtol=1e-9)
        assert np.allclose(np.sinh(va["r"]) ** 2, va["n_photons"],
                           rtol=1e-12)

    def test_photon_spectrum_against_the_exact_mode_evolution(self):
        """Inside, at and outside the gap the photon number is that of
        the exact Gaussian evolution of the mode equation with the index
        modulation n(t) = 1 + 2 delta cos(Omega t), eps = n^2."""
        delta, Om, n_periods = 0.005, 2.0, 100
        kappa, period = 0.5 * delta * Om, 2.0 * np.pi / Om

        def eps(t):
            return (1.0 + 2.0 * delta * np.cos(Om * t)) ** 2

        x = np.array([-1.3, -0.8, 0.0, 0.5, 0.8, 1.0, 1.3])
        omega = 0.5 * Om + x * kappa
        va = vacuum_amplification(delta, Om, n_periods * period,
                                  omega_grid=omega)
        exact = np.array([ptc_lossy_output(w, eps, period, n_periods)[
            "photons"] for w in omega])
        assert np.allclose(va["n_photons"], exact, rtol=0.01)
        assert exact[5] > 2.0 and exact[6] > 1.0      # no zero outside

    def test_photon_spectrum_closed_forms(self):
        """(kappa/g)^2 sinh^2(gT) inside the gap, kappa^2 T^2 at its
        edges, (kappa/|g|)^2 sin^2(|g|T) outside, bounded there by
        kappa^2/(Delta^2 - kappa^2)."""
        delta, Om, T = 0.05, 2.0, 40.0
        kappa = 0.5 * delta * Om
        d_in, d_out = 0.6 * kappa, 1.7 * kappa
        g_in = np.sqrt(kappa**2 - d_in**2)
        g_out = np.sqrt(d_out**2 - kappa**2)
        omega = 0.5 * Om + np.array([d_in, kappa, -kappa, d_out])
        n = vacuum_amplification(delta, Om, T, omega_grid=omega)[
            "n_photons"]
        assert np.isclose(n[0], (kappa / g_in * np.sinh(g_in * T)) ** 2,
                          rtol=1e-12)
        assert np.allclose(n[1:3], (kappa * T) ** 2, rtol=1e-6)
        assert np.isclose(n[3], (kappa / g_out * np.sin(g_out * T)) ** 2,
                          rtol=1e-12)
        wings = 0.5 * Om + np.linspace(1.2, 4.0, 400) * kappa
        for T_long in (40.0, 400.0, 4000.0):
            nw = vacuum_amplification(delta, Om, T_long,
                                      omega_grid=wings)["n_photons"]
            bound = kappa**2 / ((wings - 0.5 * Om) ** 2 - kappa**2)
            assert np.all(nw <= bound * (1 + 1e-12))

    def test_no_modulation_preserves_vacuum(self):
        va = vacuum_amplification(0.0, 2.0, duration=30.0)
        assert np.all(va["n_photons"] == 0.0)
        st = ptc_output_state(va["r"][:3])
        assert np.allclose(st.cov, 0.5 * np.eye(12), atol=1e-14)


class TestOutputState:
    def test_identity_with_bogoliubov_evolve(self):
        """The PTC output IS broadband twin-beam BSV: exact
        cross-module identity."""
        from ultrafastq.bsv_source import bogoliubov_evolve

        r_k = np.array([1.2, 0.7, 0.3])
        st = ptc_output_state(r_k)
        ref = bogoliubov_evolve(r_k, "twin_beam")
        assert np.allclose(st.cov, ref.cov, atol=1e-14)
        assert np.allclose(st.mean, ref.mean, atol=1e-14)

    def test_entanglement_spectrum(self):
        r_k = np.array([1.0, 0.5, 0.2])
        es = entanglement_spectrum(r_k)
        assert np.allclose(es["log_negativity"],
                           2.0 * r_k / np.log(2.0), rtol=1e-9)
        assert all(d["violated"] for d in es["duan_simon"])
        for r, d in zip(r_k, es["duan_simon"]):
            assert np.isclose(d["value"], 2.0 * np.exp(-2 * r),
                              rtol=1e-9)


class TestClusterStates:
    A_lin = np.array([[0, 1, 0, 0], [1, 0, 1, 0],
                      [0, 1, 0, 1], [0, 0, 1, 0]], dtype=float)

    def test_nullifier_law_exact_any_graph(self):
        """Var(delta_i) = 0.5 e^{-2r} for every node, any graph."""
        for r in (0.0, 0.4, 0.8):
            cl = cluster_state_synthesis(self.A_lin, r)
            nv = nullifier_variances(cl, self.A_lin)
            assert np.allclose(nv["variances"],
                               0.5 * np.exp(-2 * r), rtol=1e-10)
        A_star = np.zeros((4, 4))
        A_star[0, 1:] = A_star[1:, 0] = 1.0
        nv = nullifier_variances(cluster_state_synthesis(A_star, 0.6),
                                 A_star)
        assert np.allclose(nv["variances"], 0.5 * np.exp(-1.2),
                           rtol=1e-10)

    def test_certification_and_cuts(self):
        cl0 = cluster_state_synthesis(self.A_lin, 0.0)
        assert not nullifier_variances(cl0, self.A_lin)[
            "cluster_certified"]
        cl = cluster_state_synthesis(self.A_lin, 0.8)
        assert nullifier_variances(cl, self.A_lin)["cluster_certified"]
        for k in range(4):
            assert cl.log_negativity([k]) > 0.5

    def test_cz_symplectic(self):
        from ultrafastq.photonic_time_crystal.ptc import _cz_symplectic

        n = 3
        S = _cz_symplectic(n, 0, 2, 0.7)
        Om = np.zeros((2 * n, 2 * n))
        for k in range(n):
            Om[2 * k, 2 * k + 1] = 1.0
            Om[2 * k + 1, 2 * k] = -1.0
        assert np.allclose(S @ Om @ S.T, Om, atol=1e-12)
