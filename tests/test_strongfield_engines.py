"""The strong-field engines: quantum-orbit SFA, the 1D TDSE oracle, ATI under quantum drivers, multiband SBE and
external media, and the cycle-resolved emission weights."""

import numpy as np
import pytest

from ultrafastq.drivers import BSVDriver, CoherentDriver
from ultrafastq.experiment import ati_spectrum_quantum_driver
from ultrafastq.media import (
    ExternalMedium,
    GasJet,
    SBEMedium,
    TDSEAtom1D,
    ati_direct_amplitude,
    harmonic_yields,
    rice_mele_chain,
)
from ultrafastq.semiclassical import (
    GaussianBound,
    LCAODiatomic,
    classical_return_map,
    harmonic_phase_coherence,
    harmonic_phase_derivative,
    noble_gas,
    quantum_orbits,
    saddle_point_spectrum,
    sfa_dipole_response,
)
from ultrafastq.semiclassical.saddlepoint import Hydrogenic1s
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
G = GaussianBound(0.5)


class TestQuantumOrbits:
    def test_classical_cutoff_law(self):
        assert np.isclose(classical_return_map()["cutoff_over_up"], 3.17, atol=0.01)

    def test_saddle_points_and_cutoff(self):
        rm = classical_return_map()
        orbs = quantum_orbits(E0, W, 0.5, 21, rm)
        assert [o["label"] for o in orbs] == ["short", "long"] and all(o["converged"] for o in orbs)
        assert orbs[0]["travel_time"] < orbs[1]["travel_time"]
        assert np.isclose(saddle_point_spectrum(E0, W, G, [21])["cutoff_order"], (0.5 + 3.17 * E0**2 / (4 * W**2)) / W, rtol=1e-3)
        assert quantum_orbits(E0, W, 0.5, 41, rm)[0]["label"] == "cutoff"

    def test_orbit_amplitudes_are_continuous_to_the_cutoff(self):
        """The Gaussian integral of exp(i(Omega t - S)) over (t', t) is 2 pi/sqrt(det(i S'')) with the principal roots
        of the eigenvalues of i S''.  On the plateau the birth-time eigenvalue lies near the positive real axis (the
        tunnelling Gaussian) and the return-time one near the imaginary axis (a Fresnel integral), away from the cut
        of the root, so each orbit's amplitude is continuous in the harmonic order up to the cutoff: at 1600 nm and
        1e14 W/cm^2 (classical cutoff H115) the short and long amplitudes equal the terms of uniform_spectrum, whose
        root is continued from the middle of the plateau, on H85-H113, and their sum follows the periodic SFA of the
        same model within 1 dB over H67-H103 and within 3 dB over H105-H113."""
        from ultrafastq.semiclassical import orbit_partition, periodic_sfa_amplitudes, uniform_spectrum
        from ultrafastq.semiclassical.saddlepoint import action_hessian
        w16 = wavelength_nm_to_omega_au(1600.0)
        E = intensity_wcm2_to_E0_au(1e14)
        rm = classical_return_map()
        for n in (69, 85, 101, 103, 107, 113):
            for o in quantum_orbits(E, w16, 0.5, n, rm):
                arg = np.angle(1j * np.linalg.eigvals(action_hessian(o, E, w16, 0.5)))
                assert np.min(np.abs(arg)) < 0.1 * np.pi and np.max(np.abs(arg)) < 0.51 * np.pi
        orders = list(range(67, 114, 2))
        q = np.array(orders)
        sp = saddle_point_spectrum(E, w16, G, orders)
        top = q >= 85
        u = uniform_spectrum(E, w16, G, q[top])
        for k in ("short", "long"):
            assert np.max(np.abs(sp[k][top] / u[k] - 1)) < 1e-9
        part = orbit_partition(w16)
        ref = periodic_sfa_amplitudes(E, w16, 0.5, orders, excursion_weight=part["total"], tau_max=part["tau_max"])
        r = 10 * np.log10(np.abs(sp["total"]) ** 2 * (q * w16) ** 4 / np.abs(ref) ** 2)
        r -= np.median(r[q <= 103])
        assert np.max(np.abs(r[q <= 103])) < 1.0 and np.max(np.abs(r[q >= 105])) < 3.0

    def test_trajectory_phase_coefficients_match_literature(self):
        """Balcou/Lewenstein: α_short ~ 0–6, α_long ~ 15–26 (10⁻¹⁴ cm²/W) at 800 nm."""
        h = harmonic_phase_derivative(E0, W, G, 21)
        assert -1.0 < h["short"]["alpha_1e-14_cm2_W"] < 6.0
        assert 15.0 < h["long"]["alpha_1e-14_cm2_W"] < 26.0
        assert np.isclose(h["long"]["alpha_1e-14_cm2_W"], h["long"]["semiclassical_1e-14_cm2_W"], rtol=0.25)

    def test_phase_derivative_unwrapped_at_long_wavelength(self):
        """At 1600 nm the long orbit's phase moves by more than pi over the default step; the difference is unwrapped
        against the action's slope (before: -142.5 instead of +172 x 1e-14 cm^2/W for Kr, H79, 1e14 W/cm^2)."""
        w16 = wavelength_nm_to_omega_au(1600.0)
        E = intensity_wcm2_to_E0_au(1e14)
        kr = GaussianBound(0.5145)
        h = harmonic_phase_derivative(E, w16, kr, 79)
        fine = harmonic_phase_derivative(E, w16, kr, 79, rel_step=0.002)
        assert h["long"]["wraps"] != 0 and fine["long"]["wraps"] == 0
        assert np.isclose(h["long"]["alpha_1e-14_cm2_W"], fine["long"]["alpha_1e-14_cm2_W"], rtol=0.01)
        assert np.isclose(h["long"]["alpha_1e-14_cm2_W"], h["long"]["semiclassical_1e-14_cm2_W"], rtol=0.15)

    def test_phase_coherence_resolves_strong_fluctuations(self):
        """The coherence integrates over the driver's amplitude law on points that resolve each orbit's phase and
        converges with the phase step; under single-mode BSV at 1600 nm (Kr, H79) both orbits are incoherent, with no
        overflow warnings (before: 24 equal-probability nodes aliased the sum, short 0.54 < long 0.76)."""
        import warnings
        w16 = wavelength_nm_to_omega_au(1600.0)
        E = intensity_wcm2_to_E0_au(1e14)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            c = harmonic_phase_coherence(BSVDriver(1), E, w16, GaussianBound(0.5145), 79)
        assert c["resolved"] and all(c["orbits"][k]["coherence"] < 0.01 and c["orbits"][k]["n_failed"] == 0 for k in ("short", "long"))
        assert 0.5 < c["probability_beyond_cutoff"] < 0.65                   # H79 is beyond the cutoff in these shots
        a = harmonic_phase_coherence(BSVDriver(10), E0, W, G, 21)
        b = harmonic_phase_coherence(BSVDriver(10), E0, W, G, 21, max_phase_step=np.pi / 8)
        assert abs(a["orbits"]["short"]["coherence"] - b["orbits"]["short"]["coherence"]) < 1e-3
        assert a["orbits"]["short"]["coherence"] > 10 * a["orbits"]["long"]["coherence"]

    def test_bound_states_and_lcao_minimum(self):
        assert noble_gas("Ar").Ip == pytest.approx(0.5792) and noble_gas("Ar", "hydrogenic").__class__ is Hydrogenic1s
        mol = LCAODiatomic(0.5, 3.0)
        sp = saddle_point_spectrum(E0, W, mol, range(11, 27, 2))
        q_min = round(mol.interference_minimum_energy() / W)
        orders = np.array(list(range(11, 27, 2)))
        # the two-centre minimum is a property of the recombination matrix element: it sits in each orbit's amplitude
        # (the coherent total also carries short-long interference, which moves its minimum)
        for orbit in ("short", "long"):
            amp = np.abs(sp[orbit])
            assert orders[np.argmin(amp[1:]) + 1] in (q_min - 1, q_min, q_min + 1)
        with pytest.raises(ValueError):
            noble_gas("Og")

    def test_quantum_driver_acts_as_trajectory_filter(self):
        c = harmonic_phase_coherence(BSVDriver(100), E0, W, G, 21, n_samples=12)
        assert c["orbits"]["short"]["coherence"] > 0.8 > 0.3 > c["orbits"]["long"]["coherence"]

    def test_narrow_law_that_moves_the_phase_is_integrated(self):
        # BSV with M = 6000 spreads the field by less than 5 %, yet the long orbit's phase moves by about 0.6 rad
        # across it: the coherence is the integral (0.84), not the mean field's 1 (the coherent driver's shortcut)
        c = harmonic_phase_coherence(BSVDriver(6000), E0, W, G, 21, n_samples=12)
        assert len(c["nodes"]) > 1 and 0.75 < c["orbits"]["long"]["coherence"] < 0.92 < c["orbits"]["short"]["coherence"]
        k = harmonic_phase_coherence(CoherentDriver(), E0, W, G, 21)
        assert len(k["nodes"]) == 1 and k["orbits"]["long"]["coherence"] == pytest.approx(1.0)


class TestTDSEAndATI:
    atom = TDSEAtom1D(x_max=150.0, n_x=1024, dt=0.1)

    def test_soft_core_ground_state(self):
        assert np.isclose(self.atom.E0_bound, -0.5, atol=2e-3)

    def test_oracle_cutoff_consistent_with_sfa(self):
        from ultrafastq.semiclassical import plateau_knee
        E = intensity_wcm2_to_E0_au(1.0e14)
        r = self.atom.response(E, W, n_cycles=4, pts_per_cycle=80)
        g = GasJet(0.5).response(E, W, n_cycles=4, pts_per_cycle=80)
        assert set(("harmonics", "spectrum", "dipole", "t", "ionization_fraction")) <= set(r)
        assert abs(plateau_knee(r["harmonics"], r["spectrum"]) - plateau_knee(g["harmonics"], g["spectrum"])) < 6
        assert 0 < r["ionization_fraction"] < 0.5

    def test_rescattering_plateau_only_in_tdse(self):
        E = intensity_wcm2_to_E0_au(1.0e14)
        p = np.linspace(-2.5, 2.5, 201)
        r = self.atom.response(E, W, n_cycles=4, pts_per_cycle=80)
        tdse = self.atom.photoelectron_spectrum(r, p)
        # the direct-SFA amplitude needs a fine time grid (phase per step << 1 at p ~ 2)
        T = 2 * np.pi / W
        t = np.linspace(0, 4 * T, 4 * 400, endpoint=False)
        f = E * np.sin(np.pi * t / (4 * T)) ** 2 * np.cos(W * t)
        sfa = np.abs(ati_direct_amplitude(f, t, p, 0.5)) ** 2
        ratio_tdse = np.interp(1.6, p, tdse) / np.interp(0.5, p, tdse)   # inside the 10U_p plateau
        ratio_sfa = np.interp(1.6, p, sfa) / np.interp(0.5, p, sfa)
        assert ratio_tdse > 100 * ratio_sfa          # rescattering plateau vs direct-only decay

    def test_mask_method_spectrum_does_not_depend_on_the_box(self):
        """"""
        E = intensity_wcm2_to_E0_au(6e13)
        Up = E**2 / (4 * W**2)
        en = np.linspace(0.01, 10 * Up, 400)
        p = np.sqrt(2 * en)
        small, big = TDSEAtom1D(x_max=100.0, n_x=1024, dt=0.1), TDSEAtom1D(x_max=400.0, n_x=4096, dt=0.1)
        rs = small.response(E, W, n_cycles=4, pts_per_cycle=100, photoelectrons=True)
        rb = big.response(E, W, n_cycles=4, pts_per_cycle=100, photoelectrons=True)
        assert rs["norm"][-1] < 0.995 and rb["norm"][-1] > 0.9999           # the small box absorbs, the big one keeps
        plain = small.response(E, W, n_cycles=4, pts_per_cycle=100)            # without the records: propagated again
        assert "absorbed_volkov_k" not in plain and np.array_equal(small.photoelectron_spectrum(plain, p), small.photoelectron_spectrum(rs, p))

        def bands(d):
            return np.array([np.trapezoid(d[m] * p[m], p[m]) for m in ((en >= lo * Up) & (en < hi * Up) for lo, hi in ((0.1, 1), (1, 2), (2, 4), (4, 8)))])
        for sgn in (1.0, -1.0):
            ref = bands(big.photoelectron_spectrum(rb, sgn * p) / p)
            assert np.all(np.abs(bands(small.photoelectron_spectrum(rs, sgn * p) / p) / ref - 1) < 0.25)
            assert bands(small.photoelectron_spectrum(rs, sgn * p, method="flux") / p)[2] < 0.1 * ref[2]

    def test_ensemble_ati_extends_beyond_2up(self):
        E = intensity_wcm2_to_E0_au(1.0e14)
        p = np.linspace(-2.5, 2.5, 201)
        c = ati_spectrum_quantum_driver(CoherentDriver(), GasJet(0.5), E, W, p, n_samples=6)
        b = ati_spectrum_quantum_driver(BSVDriver(1), GasJet(0.5), E, W, p, n_samples=12)
        assert b["p_2Up_ensemble_max"] > b["p_2Up_mean"]
        assert np.interp(1.5, p, b["spectrum"]) > 10 * np.interp(1.5, p, c["spectrum"])
        with pytest.raises(ValueError):
            ati_spectrum_quantum_driver(BSVDriver(1), GasJet(0.5), E, W, p, mode="nope")


class TestSBE:
    def test_linear_response_and_symmetry(self):
        med = SBEMedium(rice_mele_chain(), n_k=60, T2=100.0)
        y = [harmonic_yields(med.response(e, W, n_cycles=3, pts_per_cycle=60), (1,))[1] for e in (1e-4, 2e-4)]
        assert np.isclose(y[1] / y[0], 4.0, rtol=0.1)
        # even harmonics of the inversion-symmetric model come only from the
        # pulse envelope and fall with the pulse length (2.1 at 4 cycles, 0.21 at
        # 5, 0.03 at 6); with the mass term they dominate
        med5 = SBEMedium(rice_mele_chain(), n_k=100, T2=100.0)
        sym = harmonic_yields(med5.response(5e-3, W, n_cycles=5, pts_per_cycle=60), (2, 3))
        broken = harmonic_yields(SBEMedium(rice_mele_chain(m=0.03), n_k=100, T2=100.0)
                                 .response(5e-3, W, n_cycles=5, pts_per_cycle=60), (2, 3))
        assert sym[2] / sym[3] < 0.3 < 1.0 < broken[2] / broken[3]

    def test_external_medium_round_trip(self):
        med = SBEMedium(rice_mele_chain(), n_k=40, T2=100.0)
        r1 = med.response(0.004, W, n_cycles=3, pts_per_cycle=60)
        r2 = med.response(0.008, W, n_cycles=3, pts_per_cycle=60)
        ext = ExternalMedium([0.004, 0.008], r1["t"], np.array([r1["current"], r2["current"]]))
        assert np.allclose(ext.response(0.004, W)["spectrum"], r1["spectrum"])
        mid = ext.response(0.006, W)["current"]
        assert np.allclose(mid, 0.5 * (r1["current"] + r2["current"]))


def test_cycle_resolved_emission_weights():
    r = sfa_dipole_response(intensity_wcm2_to_E0_au(1.0e14), W, 0.5, n_cycles=6, pts_per_cycle=100)
    w = r["cycle_emission_weights"]
    assert np.isclose(w.sum(), 1.0) and np.argmax(w) in (2, 3)
