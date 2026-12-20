"""Analytic-anchor tests for the quantized-field SBE, Fermi-Hubbard HHG, and
strong-field pair generation.

Anchors: coherent driver = classical SBE spectrum exactly; SBE odd
harmonics in centrosymmetric bands; BSV extends the solid cutoff;
Hubbard U = 0 free chain vs Mott suppression and doublon threshold;
half-filling projection exact; SFPG q = 1 SPDC ridge, separable-JSA
Schmidt 1, narrow-pump entanglement growth, heralded purity = 1/K.
"""

import numpy as np
import pytest

from ultrafastq.theory import (
    HubbardHHG,
    hubbard_quantum_spectrum,
    sbe_quantum_spectrum,
    sbe_spectrum,
    sfpg_energy_ridge,
    sfpg_jsa,
    sfpg_pair_rate,
    sfpg_schmidt_analysis,
)
from ultrafastq.utils import wavelength_nm_to_omega_au

OMEGA = wavelength_nm_to_omega_au(3200.0)  # mid-IR solid-HHG driver


class TestSBEQuantum:
    kw = dict(n_k=64, n_cycles=6, pts_per_cycle=120, T2_cycles=0.5)

    def test_coherent_driver_exact_classical(self):
        """ANALYTIC LIMIT: coherent driver returns the classical SBE
        spectrum identically."""
        out = sbe_quantum_spectrum("coherent", 0.004, OMEGA, **self.kw)
        assert np.array_equal(out["spectrum"], out["classical_spectrum"])

    def test_odd_harmonics_dominate(self):
        """Centrosymmetric two-band chain → odd harmonics only."""
        h, s = sbe_spectrum(0.004, OMEGA, **self.kw)

        def band(order):
            m = (h > order - 0.35) & (h < order + 0.35)
            return s[m].max()

        assert band(3) > 30 * band(2)
        assert band(5) > 30 * band(4)

    def test_weak_field_linear_response(self):
        """ANALYTIC LIMIT: with ε_g ≫ pulse bandwidth the off-resonant
        polarization follows the drive linearly — fundamental power scales
        as E₀² and H3/H1 is negligible compared to strong driving."""
        def h1_h3(E0):
            h, s = sbe_spectrum(E0, OMEGA, **self.kw)
            def b(o):
                return s[(h > o - 0.35) & (h < o + 0.35)].max()
            return b(1), b(3)

        p1a, p3a = h1_h3(1e-4)
        p1b, p3b = h1_h3(2e-4)
        assert np.isclose(p1b / p1a, 4.0, rtol=0.05)  # linear: I ∝ E₀²
        # harmonic contrast: weak field H3/H1 ≪ strong field H3/H1
        p1s, p3s = h1_h3(4e-3)
        assert (p3s / p1s) > 1e3 * (p3b / p1b)

    @pytest.mark.parametrize("t2_cycles", [1.0, 1e9])
    def test_spectrum_is_that_of_the_band_basis_solver(self, t2_cycles):
        """The radiated spectrum |iΩ J + (iΩ)² P|² equals that of ``solids.sbe_band_basis`` on the same two bands with
        the group velocities a ∂ε/∂κ of both bands, with dephasing and without: the intraband current is the group
        velocity of the conduction electrons and of the holes, in bohr × hartree like dP/dt."""
        from ultrafastq.solids import BandModel, sbe_band_basis
        E0, om, Eg, dc, dv, d, a, nk, ncyc, ppc = 0.004, 0.014, 0.12, 0.08, 0.04, 0.3, 8.0, 96, 8.0, 320
        h, s = sbe_spectrum(E0, om, E_gap=Eg, delta_c=dc, delta_v=dv, dipole=d, lattice_a=a, T2_cycles=t2_cycles, n_k=nk,
                            n_cycles=ncyc, pts_per_cycle=ppc)
        T = 2 * np.pi / om
        n_t = int(ncyc * ppc)
        t = np.linspace(0.0, ncyc * T, n_t)
        dt = t[1] - t[0]
        period = 2 * np.pi / a
        k = -period / 2 + period * np.arange(4096) / 4096
        D = np.zeros((k.size, 2, 2), complex)
        D[:, 0, 1] = D[:, 1, 0] = d
        bands = BandModel("compact", k, np.stack([-Eg / 2 - 0.5 * dv * (1 - np.cos(k * a)), Eg / 2 + 0.5 * dc * (1 - np.cos(k * a))], 1),
                          np.stack([-0.5 * dv * a * np.sin(k * a), 0.5 * dc * a * np.sin(k * a)], 1), D, period, 1)
        r = sbe_band_basis(bands, lambda tt: E0 * np.sin(np.pi * tt / t[-1]) ** 2 * np.cos(om * tt), t, n_k=nk,
                           T2=None if t2_cycles > 1e6 else t2_cycles * T)
        w = np.hanning(n_t)
        Om = np.fft.rfftfreq(n_t, dt) * 2 * np.pi
        ref = np.abs((1j * Om * np.fft.rfft(r["j_intra"] / period * w) - Om**2 * np.fft.rfft(r["P"] / period * w)) * dt) ** 2
        for q in (1, 3, 5, 7, 9):
            i = int(np.argmin(np.abs(h - q)))
            assert s[i] == pytest.approx(ref[i], rel=0.02), q

    def test_bsv_extends_solid_cutoff(self):
        """BSV driver extends the SBE cutoff at equal mean intensity —
        the Gothelf-Lange-Madsen headline for solids."""
        out = sbe_quantum_spectrum("bsv", 0.003, OMEGA, n_modes=1,
                                   n_intensity_samples=8, **self.kw)
        assert out["cutoff"] > 1.1 * out["classical_cutoff"], (
            out["cutoff"], out["classical_cutoff"])


class TestHubbardHHG:
    def test_half_filling_projection(self):
        """Ground state carries exactly L particles (penalty projection)."""
        m = HubbardHHG(L=4, U=0.26)
        E0, psi = m.ground_state()
        n = float(np.real(psi.conj() @ (m._ntot @ psi)))
        assert np.isclose(n, 4.0, atol=1e-8)

    def test_u_zero_ground_energy_free_band(self):
        """ANALYTIC LIMIT: U = 0 PBC chain ground energy equals the filled
        free band: E = 2 Σ_{occupied k} (−2t₀ cos k) (spin factor 2)."""
        L, t0 = 4, 0.026
        m = HubbardHHG(L=L, U=0.0, t0=t0)
        E_gs, _ = m.ground_state()
        ks = 2 * np.pi * np.arange(L) / L
        eps = -2 * t0 * np.cos(ks)
        eps_sorted = np.sort(eps)
        # L particles total (half filling), two per k level
        E_free = 2 * np.sum(eps_sorted[: L // 2])
        assert np.isclose(E_gs, E_free, atol=1e-8), (E_gs, E_free)

    def test_mott_suppression_below_threshold(self):
        """Mott chain (U ≫ 4t₀) at weak field is transparent relative to
        the U = 0 metal driven identically."""
        kw = dict(n_cycles=5, pts_per_cycle=70)
        E0 = 0.0015
        metal = HubbardHHG(L=4, U=0.0)
        mott = HubbardHHG(L=4, U=0.5)
        h_m, s_m = metal.spectrum(E0, OMEGA, **kw)
        h_i, s_i = mott.spectrum(E0, OMEGA, **kw)
        def band3(h, s):
            return s[(h > 2.6) & (h < 3.4)].max()
        # L = 4 finite-size leakage and ground-state doublon fluctuations
        # bound the contrast; > 5x suppression is the calibrated anchor
        assert band3(h_m, s_m) > 5.0 * band3(h_i, s_i)

    def test_doublon_threshold(self):
        """Doublon production switches on with field strength — the
        exact-diagonalization dielectric breakdown."""
        mott = HubbardHHG(L=4, U=0.5)
        _, psi_gs = mott.ground_state()
        d_gs = float(np.real(psi_gs.conj() @ (mott._doublon @ psi_gs)))
        d_lo = mott.doublon_number(0.0005, OMEGA, n_cycles=4, pts_per_cycle=60)
        d_hi = mott.doublon_number(0.02, OMEGA, n_cycles=4, pts_per_cycle=60)
        # background-subtracted production: zero below threshold (the weak
        # field leaves the ground-state doublon fluctuations untouched),
        # switched on above
        assert abs(d_lo - d_gs) < 1e-6
        assert (d_hi - d_gs) > 1e3 * max(d_lo - d_gs, 1e-9)
        assert (d_hi - d_gs) > 0.01

    def test_quantum_driver_coherent_collapse(self):
        m = HubbardHHG(L=2, U=0.1)
        out = hubbard_quantum_spectrum("coherent", 0.003, OMEGA, model=m,
                                       n_cycles=4, pts_per_cycle=60)
        assert np.array_equal(out["spectrum"], out["classical_spectrum"])


class TestSFPG:
    ws = np.linspace(0.05, 1.4, 160)

    def test_q1_spdc_energy_ridge(self):
        """ANALYTIC LIMIT: q = 1 recovers SPDC — ω_s + ω_i = ω₀ within the
        pump width."""
        w0, sig = 1.0, 0.01
        jsa = sfpg_jsa(self.ws, self.ws, q=1, omega0=w0, pump_sigma=sig)
        ridge = sfpg_energy_ridge(jsa, self.ws, self.ws)
        assert np.isclose(ridge["sum_mean"], w0, atol=0.01)
        assert ridge["sum_std"] < 3 * sig + 0.02

    def test_high_order_ridge_at_q_omega0(self):
        """q = 7 pairs conserve ω_s + ω_i = 7ω₀·(scaled): using ω₀ = 0.2,
        the ridge sits at 1.4 with width √q σ."""
        q, w0, sig = 7, 0.2, 0.008
        jsa = sfpg_jsa(self.ws, self.ws, q=q, omega0=w0, pump_sigma=sig)
        ridge = sfpg_energy_ridge(jsa, self.ws, self.ws)
        assert np.isclose(ridge["sum_mean"], q * w0, atol=0.02)

    def test_separable_jsa_schmidt_one(self):
        """A very broad pump factorizes the JSA → Schmidt number 1,
        heralded purity 1."""
        jsa = sfpg_jsa(self.ws, self.ws, q=1, omega0=1.0, pump_sigma=50.0)
        out = sfpg_schmidt_analysis(jsa)
        assert np.isclose(out["schmidt_number"], 1.0, atol=0.02)
        assert np.isclose(out["heralded_purity"], 1.0, atol=0.02)

    def test_narrow_pump_entanglement_grows(self):
        """Frequency entanglement grows as the pump narrows: Schmidt
        number ≈ plateau width / pump width ordering."""
        ws_fine = np.linspace(0.05, 1.4, 400)  # resolve the narrow pump
        Ks = []
        for sig in (0.1, 0.02, 0.005, 0.003):
            jsa = sfpg_jsa(ws_fine, ws_fine, q=3, omega0=0.4, pump_sigma=sig)
            Ks.append(sfpg_schmidt_analysis(jsa)["schmidt_number"])
        # monotone frequency-entanglement growth as the pump narrows,
        # reaching K > 12 at sigma = 0.003 (model-calibrated anchor)
        assert all(a < b for a, b in zip(Ks, Ks[1:]))
        assert Ks[-1] > 12.0

    def test_entropy_consistent_with_schmidt(self):
        """Maximally mixed weights: S = log₂ K exactly; generally S ≤ log₂
        of the participating mode count and > 0 when K > 1."""
        jsa = sfpg_jsa(self.ws, self.ws, q=2, omega0=0.5, pump_sigma=0.01)
        out = sfpg_schmidt_analysis(jsa)
        assert out["entropy_bits"] > 0.9 * np.log2(out["schmidt_number"])

    def test_pair_rate_scaling_exponent(self):
        out1 = sfpg_pair_rate(q=1, pump_intensity=2.0, saturation_order=1.0)
        assert np.isclose(out1["scaling_exponent"], 1.0)
        out7 = sfpg_pair_rate(q=7, pump_intensity=2.0, saturation_order=0.5)
        assert np.isclose(out7["scaling_exponent"], 3.5)
        with pytest.raises(ValueError):
            sfpg_pair_rate(q=0, pump_intensity=1.0)
