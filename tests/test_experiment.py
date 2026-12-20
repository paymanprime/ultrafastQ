"""Analytic-limit tests for the driver × medium × measurement architecture.

Anchors: squeezed-quadrature variances e^{∓2r}/2; heterodyne = homodyne +
vacuum unit; Poisson→Poisson under loss; perfect HOM dip for |1,1⟩ and
the visibility of coherent states, 1/2 for weak light; linear (Bloch) vs quadratic (gas)
cutoff-field scaling; ω–2ω symmetry breaking producing even harmonics;
Mott dielectric-breakdown threshold; coherent-driver collapse of the
experiment orchestrator onto the classical spectrum.
"""

import numpy as np

from ultrafastq.drivers import (
    AmplitudeSqueezedDriver,
    BSVDriver,
    CoherentDriver,
    PhaseSqueezedDriver,
    PumpProbeDriver,
    ThermalDriver,
)
from ultrafastq.experiment import run_experiment
from ultrafastq.measure import (
    condition_on_click,
    emccd_detection,
    g2_inequality,
    heterodyne_covariance,
    hom_coincidence,
    homodyne_distribution,
    loss_channel,
    quadrature_variance,
    squeezing_measurement,
)
from ultrafastq.media import BlochSolid, GasJet, MottInsulator, SemiconductorMedium
from ultrafastq.qed import conditioned_cat
from ultrafastq.semiclassical import spectrum_cutoff
from ultrafastq.states import (
    GaussianState,
    coherent_pn,
    g2_from_pn,
    mean_n,
    thermal_pn,
)
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

OMEGA = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------

class TestDrivers:
    def test_amplitude_distributions_normalized_with_correct_mean_intensity(self):
        for drv in [CoherentDriver(), ThermalDriver(), BSVDriver(1),
                    BSVDriver(8), AmplitudeSqueezedDriver(r=1.0, nbar=1e4),
                    PhaseSqueezedDriver(r=1.0, nbar=1e4)]:
            E, P = drv.amplitude_distribution(E0)
            assert np.isclose(np.trapezoid(P, E), 1.0, atol=1e-3), drv.name
            mean_I = np.trapezoid(E**2 * P, E)
            assert np.isclose(mean_I, E0**2, rtol=0.06), (drv.name, mean_I / E0**2)

    def test_tabulated_laws_keep_the_mass_below_their_first_grid_point(self):
        """The thermal and BSV laws keep the point E = 0: dropping it lost the mass below the first grid point (0.6 %
        for an exponential law, 0.2 % for one-mode BSV), so that the mean intensity was that much high and the g2 of the
        law that much low."""
        for drv, g2 in ((ThermalDriver(), 2.0), (BSVDriver(1), 3.0), (BSVDriver(2), 2.0),
                        (BSVDriver(1, statistics="twin_beam"), 2.0), (BSVDriver(8), 1.25)):
            for mean_E0 in (1.0, E0):
                E, P = drv.amplitude_distribution(mean_E0)
                assert E[0] == 0.0 and np.isclose(np.trapezoid(P, E), 1.0, rtol=1e-12)
                m1 = np.trapezoid(E**2 * P, E) / mean_E0**2
                m2 = np.trapezoid(E**4 * P, E) / mean_E0**4
                assert abs(m1 - 1.0) < 2e-4, (drv.name, mean_E0, m1)       # was 1.006 (exponential), 1.002 (M = 1)
                assert abs(m2 / m1**2 - g2) < 1e-3 * g2, (drv.name, m2 / m1**2)   # the 12 <I> cut: 2e-4 to 5e-4
        E, P = BSVDriver(1).amplitude_distribution(1.0)
        assert np.isclose(P[0], np.sqrt(2.0 / np.pi), rtol=1e-6)               # P_E(0) = 2/sqrt(pi theta), theta = 2<I>

    def test_phase_squeezed_broader_than_amplitude_squeezed(self):
        """Phase squeezing anti-squeezes the amplitude quadrature →
        broader intensity distribution than both coherent shot noise and
        amplitude-squeezed light (Even Tzur 2023 physics)."""
        def width(drv):
            E, P = drv.amplitude_distribution(E0)
            m = np.trapezoid(E * P, E)
            return np.sqrt(np.trapezoid((E - m) ** 2 * P, E))

        r, nbar = 1.2, 1e4
        w_amp = width(AmplitudeSqueezedDriver(r=r, nbar=nbar))
        w_ph = width(PhaseSqueezedDriver(r=r, nbar=nbar))
        # widths differ by e^{2r}
        assert np.isclose(w_ph / w_amp, np.exp(2 * r), rtol=0.05)

    def test_squeezed_driver_gaussian_states(self):
        """Amplitude-squeezed: reduced variance along the amplitude axis."""
        alpha = 5.0 + 0.0j  # amplitude direction = x
        r = 0.8
        st_a = AmplitudeSqueezedDriver(r=r).gaussian_state(alpha)
        st_p = PhaseSqueezedDriver(r=r).gaussian_state(alpha)
        assert np.isclose(quadrature_variance(st_a, 0.0),
                          0.5 * np.exp(-2 * r), rtol=1e-10)
        assert np.isclose(quadrature_variance(st_p, 0.0),
                          0.5 * np.exp(+2 * r), rtol=1e-10)

    def test_bsv_photon_distribution_g2(self):
        pn = BSVDriver(1).photon_distribution(nbar=20.0, n_max=2000)
        assert np.isclose(g2_from_pn(pn), 3.0 + 1.0 / 20.0, rtol=1e-3)

    def test_pump_probe_field_contains_both_colors(self):
        drv = PumpProbeDriver(ratio=0.3, harmonic_of_pump=2.0)
        fn = drv.field_fn(E0, OMEGA, 10 * 2 * np.pi / OMEGA)
        t = np.linspace(0, 10 * 2 * np.pi / OMEGA, 8192)
        E = fn(t)
        F = np.abs(np.fft.rfft(E * np.hanning(len(t))))
        fr = np.fft.rfftfreq(len(t), t[1] - t[0]) * 2 * np.pi / OMEGA
        pk1 = F[np.argmin(np.abs(fr - 1.0))]
        pk2 = F[np.argmin(np.abs(fr - 2.0))]
        floor = F[np.argmin(np.abs(fr - 3.5))]
        assert pk1 > 10 * floor and pk2 > 10 * floor


# ---------------------------------------------------------------------------
# Media
# ---------------------------------------------------------------------------

class TestMedia:
    def test_gasjet_wraps_sfa(self):
        h, s = GasJet(Ip=0.5).spectrum(E0, OMEGA, n_cycles=6, pts_per_cycle=140)
        assert h.max() > 30 and s.max() > 0

    def test_bloch_solid_linear_cutoff_scaling(self):
        """Solid-HHG hallmark: the Bloch harmonic ladder edge advances
        *linearly* with field (Jacobi–Anger: edge ≈ a·E0/ω).  The spectral
        estimator carries a constant rolloff offset, so the anchor is the
        cutoff *difference* under a field increment, compared with
        a·ΔE0/ω, plus strict monotonicity.  Flat envelope keeps the peak
        field constant over the pulse (sharp ladder edge)."""
        solid = BlochSolid(lattice_a=8.0)
        fields = (0.03, 0.06, 0.09)
        cuts = []
        for E in fields:
            h, s = solid.spectrum(
                E, OMEGA, n_cycles=12, pts_per_cycle=260,
                field_fn=(lambda E_: lambda t: E_ * np.cos(OMEGA * t))(E),
            )
            cuts.append(spectrum_cutoff(h, s, drop_db=40.0))
        assert cuts[0] < cuts[1] < cuts[2], cuts
        d_est = cuts[2] - cuts[0]
        d_law = solid.bloch_cutoff_order(fields[2] - fields[0], OMEGA)
        assert abs(d_est - d_law) / d_law < 0.5, (cuts, d_est, d_law)

    def test_bloch_ladder_edge_tracks_analytic_estimate(self):
        """The −40 dB point lies past the analytic edge a·E0/ω but within a
        few harmonic orders of it (exponential Bessel rolloff)."""
        solid = BlochSolid(lattice_a=8.0)
        E = 0.06
        h, s = solid.spectrum(
            E, OMEGA, n_cycles=12, pts_per_cycle=260,
            field_fn=lambda t: E * np.cos(OMEGA * t),
        )
        est = solid.bloch_cutoff_order(E, OMEGA)
        cut = spectrum_cutoff(h, s, drop_db=40.0)
        assert est < cut < est + 10.0, (cut, est)

    def test_solid_odd_harmonics_only(self):
        """Inversion-symmetric band → strictly odd harmonics."""
        h, s = BlochSolid().spectrum(0.03, OMEGA, n_cycles=14,
                                     pts_per_cycle=240)

        def band(order):
            m = (h > order - 0.3) & (h < order + 0.3)
            return s[m].max()

        assert band(3) > 1e3 * band(2)
        assert band(5) > 1e3 * band(4)

    def test_mott_breakdown_threshold(self):
        """Below-threshold transparency; above-threshold emission."""
        mott = MottInsulator(E_threshold=0.08)
        y_below = mott.total_yield(0.01, OMEGA, n_cycles=8, pts_per_cycle=200)
        y_above = mott.total_yield(0.08, OMEGA, n_cycles=8, pts_per_cycle=200)
        assert y_above > 1e6 * y_below

    def test_semiconductor_runs_and_has_harmonics(self):
        h, s = SemiconductorMedium().spectrum(0.03, OMEGA, n_cycles=10,
                                              pts_per_cycle=220)
        m = (h > 2.5) & (h < 3.5)
        assert s[m].max() > 0


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

class TestQuadratureMeasurements:
    def test_homodyne_variance_of_squeezed_vacuum(self):
        """ANALYTIC LIMIT: Var(x_0) = e^{−2r}/2, Var(x_{π/2}) = e^{+2r}/2."""
        r = 0.9
        st = GaussianState.squeezed_vacuum(r)
        assert np.isclose(quadrature_variance(st, 0.0), 0.5 * np.exp(-2 * r))
        assert np.isclose(quadrature_variance(st, np.pi / 2),
                          0.5 * np.exp(+2 * r))
        x, P = homodyne_distribution(st, theta=0.0)
        var = np.trapezoid(x**2 * P, x)
        assert np.isclose(var, 0.5 * np.exp(-2 * r), rtol=1e-3)

    def test_heterodyne_adds_one_vacuum_unit(self):
        """ANALYTIC LIMIT: Σ_het = Σ + I/2."""
        st = GaussianState.squeezed_vacuum(0.7, phi=0.3)
        het = heterodyne_covariance(st)
        assert np.allclose(het, st.cov + 0.5 * np.eye(2))

    def test_squeezing_measurement_db(self):
        """squeezing_db = −8.686 r for pure squeezed vacuum."""
        r = 1.0
        out = squeezing_measurement(GaussianState.squeezed_vacuum(r))
        expected = -10.0 * np.log10(np.exp(2 * r))
        assert np.isclose(out["squeezing_db"], expected, rtol=1e-10)
        assert np.isclose(out["anti_squeezing_db"], -expected, rtol=1e-10)
        assert np.isclose(out["purity"], 1.0)

    def test_homodyne_of_cat_deviates_from_classical_mixture(self):
        """Cat-state homodyne along the fringe quadrature oscillates around
        the incoherent-mixture marginal: the deviation takes both signs
        with > 1% relative amplitude — the interference no classical
        mixture of the same branches reproduces."""
        st = conditioned_cat(alpha=0.0 + 0.0j, delta_alpha=3.0 + 0.0j)
        x = np.linspace(-5, 5, 1001)
        _, P = homodyne_distribution(st, theta=np.pi / 2, x_grid=x)
        w = np.abs(st.coeffs) ** 2
        w = w / w.sum()
        P_mix = sum(
            wi * np.exp(-((x - np.sqrt(2) * a.imag) ** 2)) / np.sqrt(np.pi)
            for wi, a in zip(w, st.amplitudes)
        )
        dev = P - P_mix
        assert dev.max() > 0.01 * P.max()
        assert dev.min() < -0.01 * P.max()


class TestPhotonCountingMeasurements:
    def test_loss_preserves_poisson(self):
        """ANALYTIC LIMIT: Bernoulli thinning of Poisson(n̄) = Poisson(ηn̄)."""
        pn = coherent_pn(np.sqrt(9.0), n_max=80)
        out = loss_channel(pn, efficiency=0.6)
        ref = coherent_pn(np.sqrt(0.6 * 9.0), n_max=80)
        assert np.allclose(out, ref, atol=1e-10)

    def test_loss_preserves_thermal(self):
        pn = thermal_pn(5.0, n_max=400)
        out = loss_channel(pn, efficiency=0.4)
        ref = thermal_pn(2.0, n_max=400)
        assert np.allclose(out, ref, atol=1e-8)

    def test_g2_inequality_classification(self):
        assert not g2_inequality(coherent_pn(2.0, 60))["nonclassical"]
        assert g2_inequality(thermal_pn(3.0, 300))["superbunched"] is False
        assert np.isclose(g2_inequality(thermal_pn(3.0, 300))["g2"], 2.0,
                          atol=1e-4)
        pn_bsv = BSVDriver(1).photon_distribution(10.0, 1500)
        assert g2_inequality(pn_bsv)["superbunched"]
        # sub-Poissonian: single photon
        pn1 = np.zeros(5)
        pn1[1] = 1.0
        assert g2_inequality(pn1)["nonclassical"]

    def test_g2_inequality_needs_more_than_round_off_and_truncation(self):
        """Round-off (g2 = 1 - 4e-16 for coherent_pn(0.5, 30)) and a truncated tail (g2 = 1 - 3.8e-8 for
        coherent_pn(3.0, 30)) were reported as nonclassical; the bound must now be crossed by more than the precision of
        the moments."""
        for a, n in ((0.5, 30), (1.0, 30), (3.0, 30), (3.0, 40)):
            r = g2_inequality(coherent_pn(a, n))
            assert not r["nonclassical"] and abs(1.0 - r["g2"]) <= r["tolerance"]
        assert g2_inequality(coherent_pn(3.0, 30))["norm_deficit"] > 1e-9
        fock2 = np.zeros(3)
        fock2[2] = 1.0
        r = g2_inequality(loss_channel(fock2, 0.01))                     # g2 = 1/2 at any loss
        assert r["nonclassical"] and np.isclose(r["g2"], 0.5) and r["tolerance"] < 1e-12

    def test_emccd_click_probability_poisson(self):
        """Click probability for Poisson light: 1 − e^{−ηn̄}."""
        nbar, eta = 3.0, 0.7
        pn = coherent_pn(np.sqrt(nbar), n_max=80)
        out = emccd_detection(pn, efficiency=eta, dark_counts=0.0)
        assert np.isclose(out["click_probability"], 1 - np.exp(-eta * nbar),
                          rtol=1e-6)
        assert np.isclose(out["detected_g2"], 1.0, atol=1e-6)

    def test_conditioning_weak_tap_exact_limits(self):
        """ANALYTIC LIMIT: weak-tap heralding gives ⟨n|click⟩ → ⟨n²⟩/⟨n⟩,
        i.e. 2n̄ + 1 for thermal light and n̄ + 1 for Poissonian light."""
        nbar = 4.0
        pn = thermal_pn(nbar, n_max=600)
        post = condition_on_click(pn, efficiency=0.001)
        assert np.isclose(mean_n(post), 2 * nbar + 1.0, rtol=0.02)
        pnc = coherent_pn(np.sqrt(nbar), n_max=100)
        postc = condition_on_click(pnc, efficiency=0.001)
        assert np.isclose(mean_n(postc), nbar + 1.0, rtol=0.02)


class TestHOM:
    def test_perfect_dip_for_single_photons(self):
        """ANALYTIC LIMIT: |1,1⟩ → zero coincidences (indistinguishable),
        1/2 (distinguishable), visibility 1."""
        pn1 = np.zeros(4)
        pn1[1] = 1.0
        out = hom_coincidence(pn1, pn1, indistinguishability=1.0)
        assert out["p_coincidence"] < 1e-12
        assert np.isclose(out["p_coincidence_distinguishable"], 0.5)
        assert np.isclose(out["visibility"], 1.0)

    def test_coherent_visibility_is_one_half_for_weak_light_only(self):
        """Phase-averaged coherent states of nbar photons each on threshold detectors: the dip visibility is
        1 - [1 - 2 exp(-nbar) I0(nbar) + exp(-2 nbar)]/(1 - exp(-nbar))^2, which is 1/2 for weak light, 0.497 at
        nbar = 0.5 and 0.463 at nbar = 2."""
        from scipy.special import i0

        seen = []
        for nbar in (0.01, 0.5, 2.0):
            pn = coherent_pn(np.sqrt(nbar), n_max=40)
            vis = hom_coincidence(pn, pn, indistinguishability=1.0)["visibility"]
            closed = 1 - (1 - 2 * np.exp(-nbar) * i0(nbar) + np.exp(-2 * nbar)) / (1 - np.exp(-nbar)) ** 2
            assert np.isclose(vis, closed, atol=1e-6)
            seen.append(vis)
        assert np.isclose(seen[0], 0.5, atol=1e-4) and np.isclose(seen[1], 0.4974, atol=1e-4) and np.isclose(seen[2], 0.4632, atol=1e-4)

    def test_visibility_interpolates(self):
        pn1 = np.zeros(4)
        pn1[1] = 1.0
        v = hom_coincidence(pn1, pn1, indistinguishability=0.6)["visibility"]
        assert np.isclose(v, 0.6, atol=1e-10)


# ---------------------------------------------------------------------------
# Experiment orchestrator: the composition point
# ---------------------------------------------------------------------------

class TestExperiment:
    def test_coherent_driver_collapses_to_classical(self):
        """CONSISTENCY CHECK (by construction): the delta-like coherent
        distribution collapses onto the mean, so coherent × gas returns the
        classical SFA spectrum exactly; see tests/test_ensemble_scope.py."""
        out = run_experiment(CoherentDriver(), GasJet(0.5), E0, OMEGA,
                             n_cycles=6, pts_per_cycle=140)
        assert np.allclose(out["spectrum"], out["classical_spectrum"])
        assert len(out["amplitude_nodes"]) == 1

    def test_bsv_gas_extends_cutoff(self):
        out = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA,
                             n_samples=10, n_cycles=6, pts_per_cycle=140)
        assert out["cutoff"] > 1.1 * out["classical_cutoff"]

    def test_bsv_solid_extends_cutoff(self):
        """Cross-combination: quantum driver × solid medium."""
        out = run_experiment(BSVDriver(1), BlochSolid(), 0.03, OMEGA,
                             n_samples=10, n_cycles=12, pts_per_cycle=260)
        assert out["cutoff"] > 1.1 * out["classical_cutoff"]

    def test_pump_probe_gas_produces_even_harmonics(self):
        """ω–2ω waveform breaks inversion symmetry → even harmonics appear
        (classic two-color anchor)."""
        drv = PumpProbeDriver(ratio=0.25, harmonic_of_pump=2.0)
        out = run_experiment(drv, GasJet(0.5), E0, OMEGA,
                             n_cycles=8, pts_per_cycle=170)
        h, s = out["harmonics"], out["spectrum"]

        def band(order):
            m = (h > order - 0.3) & (h < order + 0.3)
            return s[m].max()

        # even harmonics within an order of magnitude of odd neighbors
        assert band(10) > 0.02 * band(11)
        # and far above the one-color even-harmonic suppression
        out1 = run_experiment(CoherentDriver(), GasJet(0.5), E0, OMEGA,
                              n_cycles=8, pts_per_cycle=170)
        h1, s1 = out1["harmonics"], out1["spectrum"]
        m1 = (h1 > 9.7) & (h1 < 10.3)
        assert band(10) > 3.0 * s1[m1].max()

    def test_thermal_mott_composition_runs(self):
        """Cross-combination smoke + physics: heavy-tailed drivers boost
        above-threshold Mott emission."""
        mott = MottInsulator(E_threshold=0.10)
        out_th = run_experiment(ThermalDriver(), mott, 0.05, OMEGA,
                                n_samples=10, n_cycles=8, pts_per_cycle=180)
        out_c = run_experiment(CoherentDriver(), mott, 0.05, OMEGA,
                               n_cycles=8, pts_per_cycle=180)
        y_th = np.trapezoid(out_th["spectrum"][out_th["harmonics"] > 2],
                            out_th["harmonics"][out_th["harmonics"] > 2])
        y_c = np.trapezoid(out_c["spectrum"][out_c["harmonics"] > 2],
                           out_c["harmonics"][out_c["harmonics"] > 2])
        assert y_th > y_c


def test_drop_cutoff_at_the_top_of_the_range_is_flagged():
    """The -25 dB end of a heavy-tailed ensemble can sit at the top of the computed range (single-mode BSV driving argon
    at 1.5e14 W/cm^2: H99.94 of a range ending at H99.94), where it marks the range, not a cutoff; the result says so in
    "cutoff_at_range_end". The coherent driver's end (H37) is not flagged."""
    w, E0 = wavelength_nm_to_omega_au(800.0), intensity_wcm2_to_E0_au(1.5e14)
    kw = dict(n_cycles=8, pts_per_cycle=200)
    bsv = run_experiment(BSVDriver(n_modes=1), GasJet(Ip=0.579), E0, w, n_samples=16, **kw)
    coh = run_experiment(CoherentDriver(), GasJet(Ip=0.579), E0, w, n_samples=1, **kw)
    assert bsv["cutoff_at_range_end"] and bsv["cutoff"] >= bsv["harmonics"].max() - 1.0
    assert not bsv["classical_cutoff_at_range_end"]
    assert not coh["cutoff_at_range_end"] and coh["cutoff"] < 0.5 * coh["harmonics"][-1]


def test_a_field_sized_grid_returns_the_reference_on_the_ensembles_harmonics():
    """A plasma mirror sizes its harmonic grid from the field (four times its gamma-cubed cutoff), so the coherent
    reference at the mean a0 lies on a grid of its own; it is returned on the ensemble's harmonics, beside which it is
    read (it was returned on its own grid, and a plot against "harmonics" stretched it 7.5 times for single-mode BSV at
    a0 = 3). Its cutoffs are read on its own grid."""
    from ultrafastq.media import PlasmaMirror
    w = wavelength_nm_to_omega_au(800.0)
    rom = PlasmaMirror(mechanism="rom")
    coh = run_experiment(CoherentDriver(), rom, mean_E0=3.0, omega=w)
    bsv = run_experiment(BSVDriver(1), rom, mean_E0=3.0, omega=w, n_samples=12)
    h = bsv["harmonics"]
    assert h.max() > 2 * coh["harmonics"].max()                   # the strongest shot's grid reaches further
    want = np.interp(h, coh["harmonics"], coh["spectrum"], left=0.0, right=0.0)
    assert np.array_equal(bsv["classical_spectrum"], want)
    assert bsv["classical_cutoff"] == coh["cutoff"] and bsv["classical_cutoff_knee"] == coh["cutoff_knee"]
    k = int(np.argmin(np.abs(h - 200.0)))                          # BSV's strong shots extend the spectrum
    assert bsv["spectrum"][k] > 1e3 * bsv["classical_spectrum"][k]
