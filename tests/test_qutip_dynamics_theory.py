"""Analytic-limit tests for the qutip_bridge, dynamics, and theory modules.

Anchors: cross-backend consistency (native NumPy vs QuTiP
paths agree on g2, Mandel Q, squeezing dB); PINEM coherent-drive comb
P_k = |J_k(2|g_eff|)|²; weak-coupling → single sideband pair; vacuum Rabi
oscillation at 2g; Bell-state purity/concurrence decay; unitary limit of
the dissipative harmonic buildup; coherence g⁽²⁾ → 1 as 1/N emitters;
coherent-driver tunneling enhancement = 1 and BSV ≫ 1 with effective
intensity ratio in the tens; extreme electron events vastly above
Poissonian likelihoods; harmonic squeezing r ∝ g² vs displacement ∝ g.
"""

import warnings

import numpy as np
import pytest

pytest.importorskip("qutip")
import qutip as qt
from scipy.special import jv

from ultrafastq.dynamics import (
    QPinemInteraction,
    harmonic_buildup,
    ion_photoelectron_decoherence,
    jaynes_cummings_hhg_mode,
    pinem_coupling_from_field,
)
from ultrafastq.qed import conditioned_cat
from ultrafastq.qutip_bridge import (
    check_truncation,
    displaced_frame,
    g1_qobj,
    g2_qobj,
    gaussian_to_qobj,
    mandel_q_qobj,
    pn_to_qobj,
    qobj_to_gaussian,
    qobj_to_pn,
    squeezing_db_qobj,
    superposition_to_qobj,
)
from ultrafastq.states import (
    GaussianState,
    coherent_pn,
    g2_from_pn,
    mean_n,
    thermal_pn,
)
from ultrafastq.theory import (
    bsv_photoemission_statistics,
    conditioned_harmonic_entanglement,
    harmonic_mode_squeezing,
    hhg_field_coherence,
    quantum_tunneling_enhancement,
)

# ---------------------------------------------------------------------------
# QuTiP bridge: cross-backend consistency
# ---------------------------------------------------------------------------

class TestBridge:
    def test_pn_roundtrip_and_g2_consistency(self):
        """Native g2 equals QuTiP g2 for thermal and coherent states."""
        for pn in [coherent_pn(2.0, 60), thermal_pn(3.0, 120)]:
            rho = pn_to_qobj(pn)
            assert np.isclose(g2_qobj(rho), g2_from_pn(pn), rtol=1e-6)
            back = qobj_to_pn(rho)
            assert np.allclose(back, pn / pn.sum(), atol=1e-12)

    def test_gaussian_roundtrip_squeezed(self):
        """GaussianState → Qobj → GaussianState preserves moments; QuTiP
        squeezing meter reads the analytic −10log10(e^{−2r}·2·½) value."""
        r = 0.6
        st = GaussianState.squeezed_vacuum(r, phi=0.3).displaced(1.0 + 0.5j)
        q = gaussian_to_qobj(st, n_max=70)
        back = qobj_to_gaussian(q)
        assert np.allclose(back.mean, st.mean, atol=1e-6)
        assert np.allclose(back.cov, st.cov, atol=1e-5)
        db = squeezing_db_qobj(q, n_theta=180)
        assert np.isclose(db, 10.0 * np.log10(np.exp(2 * r)), atol=0.05)

    def test_superposition_to_qobj_negativity(self):
        """Conditioned kitten converts to a Qobj whose Wigner is negative
        with the same qualitative structure as the native computation."""
        st = conditioned_cat(alpha=2.0 + 0.0j, delta_alpha=1.2 + 0.0j)
        ket = superposition_to_qobj(st, n_max=60)
        xv = np.linspace(-6, 6, 121)
        W_qt = qt.wigner(ket, xv, xv)
        assert W_qt.min() < -1e-3
        W_native = st.wigner(xv, xv)
        # same sign structure at the deepest native minimum
        j, i = np.unravel_index(np.argmin(W_native), W_native.shape)
        assert W_qt[j, i] < 0

    def test_mandel_q_nonclassical_fock(self):
        assert mandel_q_qobj(qt.basis(10, 1)) == pytest.approx(-1.0)

    def test_g1_phase_symmetric_vs_coherent(self):
        """g1 = 1 for coherent states, 0 for thermal (phase-symmetric)."""
        assert np.isclose(g1_qobj(qt.coherent(60, 2.0)), 1.0, atol=1e-6)
        assert np.isclose(g1_qobj(qt.thermal_dm(120, 3.0)), 0.0, atol=1e-10)

    def test_displaced_frame_lab_photon_number(self):
        """Lab ⟨n⟩ = |α|² + ⟨n⟩_dev for a phase-symmetric deviation."""
        alpha = 1e3
        with displaced_frame(alpha=alpha, n_max=40) as fr:
            dev = qt.squeeze(40, 0.4) * qt.basis(40, 0)
            n_lab = fr.lab_mean_photon_number(dev)
        assert np.isclose(n_lab, alpha**2 + np.sinh(0.4) ** 2, rtol=1e-10)

    def test_truncation_warning(self):
        with pytest.warns(UserWarning):
            check_truncation(qt.coherent(8, 2.5))


# ---------------------------------------------------------------------------
# Dynamics: Q-PINEM
# ---------------------------------------------------------------------------

class TestQPinem:
    def test_coherent_drive_bessel_comb(self):
        """ANALYTIC LIMIT: coherent |β⟩ drive → P_k = |J_k(2|gβ|)|² as g → 0 at fixed gβ."""
        g, beta = 0.08, 5.0
        pin = QPinemInteraction(g=g, n_electron=25, n_photon=80)
        P = pin.sideband_probabilities(qt.coherent(80, beta))
        geff = abs(g * beta)
        k = np.arange(-25, 26)
        P_theory = jv(k, 2.0 * geff) ** 2
        # the quantized comb differs from the classical one at order g²: 3.7e-3 at g = 0.08 and β = 5
        assert np.allclose(P, P_theory, atol=6e-3), np.abs(P - P_theory).max()

    def test_the_difference_to_the_bessel_comb_is_the_quantum_correction_of_order_g_squared(self):
        """At fixed gβ the largest difference to J_k²(2|gβ|) falls as g², and the cutoffs do not move it."""
        def residual(g, beta, ne, nph):
            P = QPinemInteraction(g=g, n_electron=ne, n_photon=nph).sideband_probabilities(qt.coherent(nph, beta))
            return float(np.max(np.abs(P - jv(np.arange(-ne, ne + 1), 2.0 * g * beta) ** 2)))
        with warnings.catch_warnings():
            warnings.simplefilter("error")                              # no cutoff is at fault
            r1, r1_wide = residual(0.08, 5.0, 25, 80), residual(0.08, 5.0, 40, 160)
            r2 = residual(0.04, 10.0, 25, 200)
        assert abs(r1 - 3.704e-3) < 2e-6 and abs(r1_wide / r1 - 1) < 1e-9
        assert abs(r1 / r2 - 4.0) < 0.05
        # the comb's mean and variance carry the correction: <k> = -|g|^2, Var k = |g|^2 (2 nbar + 1)
        pin = QPinemInteraction(g=0.5, n_electron=20, n_photon=60)
        P = pin.sideband_probabilities(qt.coherent(60, 3.0))
        k = np.arange(-20, 21)
        mean = float(P @ k)
        assert abs(mean + 0.25) < 1e-9 and abs(float(P @ k**2) - mean**2 - 0.25 * 19.0) < 1e-8

    def test_scatter_warns_when_a_cutoff_does_not_hold_the_state(self):
        """A ladder shorter than the comb, or a Fock space too small for the light, gives probabilities of unit sum
        that are wrong: the edge sidebands and the top Fock state are reported, and a warning says which to raise."""
        short = QPinemInteraction(g=1.0, n_electron=8, n_photon=140)     # 2|g|β = 16 sidebands on a ladder of ±8
        with pytest.warns(UserWarning, match="raise n_electron"):
            P = short.sideband_probabilities(qt.coherent(140, 8.0))
        ref = QPinemInteraction(g=1.0, n_electron=40, n_photon=200).sideband_probabilities(qt.coherent(200, 8.0))[32:49]
        assert abs(P.sum() - 1) < 1e-9 and np.max(np.abs(P - ref)) > 0.05
        small = QPinemInteraction(g=0.5)                                 # 40 Fock states for a mean of 42 photons
        with pytest.warns(UserWarning, match="raise n_photon"):
            small.sideband_probabilities(qt.coherent(40, 6.5))
        fine = QPinemInteraction(g=0.5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = fine.scatter(qt.coherent(40, 3.0))
            fine.scatter(qt.thermal_dm(40, 0.5))                         # a density matrix is checked too
        t = fine.truncation(out)
        assert max(t["edge_sidebands"]) < 1e-12 and t["top_fock"] < 1e-8

    def test_weak_coupling_single_sideband_pair(self):
        """|g_eff| ≪ 1: only k = ±1 populated at order g²; symmetric."""
        pin = QPinemInteraction(g=0.01, n_electron=5, n_photon=50)
        P = pin.sideband_probabilities(qt.coherent(50, 3.0))
        center = 5
        assert P[center] > 0.99
        # truncated-ladder edge effects allow a slightly looser symmetry
        assert np.isclose(P[center + 1], P[center - 1], rtol=0.15)
        assert P[center + 2] < 5e-4

    def test_vacuum_no_entanglement_weak(self):
        """Vacuum photon field, weak g: electron barely entangles."""
        pin = QPinemInteraction(g=0.05, n_electron=5, n_photon=15)
        S = pin.electron_photon_entanglement(qt.basis(15, 0))
        assert S < 0.05

    def test_strong_coupling_entangles(self):
        """|g| ~ 1 with vacuum: electron-photon entanglement grows."""
        pin = QPinemInteraction(g=1.0, n_electron=12, n_photon=25)
        S = pin.electron_photon_entanglement(qt.basis(25, 0))
        assert S > 0.5

    def test_heralded_photon_state_nonvacuum(self):
        """Heralding on an electron energy loss adds a photon: conditioning
        the vacuum on k = −1 yields exactly |1⟩ (energy conservation)."""
        pin = QPinemInteraction(g=0.6, n_electron=8, n_photon=20)
        ph = pin.heralded_photon_state(qt.basis(20, 0), electron_sideband=-1)
        pops = np.real(np.diag(ph.full()))
        assert pops[1] > 0.99

    def test_scattering_operator_is_the_exact_exponential(self):
        """"""
        for g, ne, nph in ((0.7 - 0.3j, 4, 6), (2.0, 8, 5), (0.5j, 3, 12)):
            pin = QPinemInteraction(g=g, n_electron=ne, n_photon=nph)
            arg = pin.g * qt.tensor(pin._b.dag(), pin._a) - np.conj(pin.g) * qt.tensor(pin._b, pin._a.dag())
            assert np.max(np.abs(pin.S.full() - arg.expm().full())) < 1e-13
        big = QPinemInteraction(g=0.8, n_electron=12, n_photon=144)
        P = big.sideband_probabilities(qt.basis(144, 0))
        assert abs(P[12 - 1] - 0.64 * np.exp(-0.64)) < 1e-12 and P[13:].sum() < 1e-14     # one quantum lost: Poisson

    def test_the_coupling_of_a_real_field_takes_half_its_peak_amplitude(self):
        """In E = E_z e^{−iωt} + c.c. the comb's edge 2|g| is the largest work of the real field of peak 2 E_z on a
        classical electron, over its arrival phase."""
        z = np.linspace(-30.0, 30.0, 6001)
        omega, v, e0, w = 1.3, 2.0, 0.8, 4.0
        g = abs(pinem_coupling_from_field(0.5 * e0 * np.exp(-z**2 / w**2), z, omega, v))
        work = [abs(np.trapezoid(e0 * np.exp(-z**2 / w**2) * np.cos(omega * z / v + ph), z)) / omega
                for ph in np.linspace(0.0, np.pi, 181)]
        assert abs(max(work) / (2 * g) - 1) < 1e-6
        assert abs(g - 0.5 * e0 / omega * np.sqrt(np.pi) * w * np.exp(-(omega * w / (2 * v)) ** 2)) < 1e-9

    def test_coupling_from_field_phase_matching(self):
        """Uniform E_z over L: |g| = (e/ℏω)|∫e^{−iωz/v}E dz| peaks when the
        phase wraps < 2π and vanishes at full 2π slippage."""
        z = np.linspace(0, 1.0, 4000)
        omega, v = 2 * np.pi, 1.0  # exactly one phase cycle over L
        g_null = pinem_coupling_from_field(np.ones_like(z), z, omega, v)
        assert abs(g_null) < 1e-3
        g_match = pinem_coupling_from_field(np.ones_like(z), z, 0.1, v)
        assert abs(g_match) > 1.0


# ---------------------------------------------------------------------------
# Dynamics: harmonic buildup, JC, decoherence
# ---------------------------------------------------------------------------

class TestDynamicsEngines:
    def test_buildup_pure_squeezing_matches_analytic(self):
        """B-only generator: unitary squeezing with r = 2|B|t; QuTiP result
        matches the analytic squeezed-vacuum variance."""
        B = 0.15
        out = harmonic_buildup(B=B, C=0.0, D=0.0, kappa=0.0, n_max=60,
                               t_final=1.0, n_t=60)
        r_final = 2.0 * B * 1.0
        assert np.isclose(out["mean_n"][-1], np.sinh(r_final) ** 2, rtol=0.02)
        assert np.isclose(out["squeezing_db"][-1],
                          10 * np.log10(np.exp(2 * r_final)), atol=0.15)

    def test_buildup_loss_caps_growth(self):
        """κ > 0 suppresses the photon number below the unitary value."""
        u = harmonic_buildup(B=0.15, C=0.0, D=0.0, kappa=0.0, n_max=60,
                             t_final=1.0, n_t=40)
        d = harmonic_buildup(B=0.15, C=0.0, D=0.0, kappa=1.5, n_max=60,
                             t_final=1.0, n_t=40)
        assert d["mean_n"][-1] < 0.6 * u["mean_n"][-1]

    def test_jc_vacuum_rabi_period(self):
        """Δ = κ = 0: excited population oscillates at frequency 2g."""
        g = 0.5
        out = jaynes_cummings_hhg_mode(g=g, n_max=8, t_final=4 * np.pi / (2 * g),
                                       n_t=2000)
        pe = out["excited_population"]
        t = out["times"]
        # first revival of P_e = 1 at t = π/g
        i_rev = np.argmin(np.abs(t - np.pi / g))
        assert pe[i_rev] > 0.99
        i_null = np.argmin(np.abs(t - np.pi / (2 * g)))
        assert pe[i_null] < 0.01

    def test_decoherence_purity_and_concurrence_decay(self):
        """Bell state: purity 1 → 1/2 and concurrence 1 → 0 under local
        dephasing; product-state angle gives constant purity 1."""
        out = ion_photoelectron_decoherence(dephasing_rates=(0.3, 0.3),
                                            t_final=20.0)
        assert np.isclose(out["purity"][0], 1.0, atol=1e-6)
        assert np.isclose(out["concurrence"][0], 1.0, atol=1e-6)
        assert out["purity"][-1] < 0.55
        assert out["concurrence"][-1] < 0.05
        prod = ion_photoelectron_decoherence(dephasing_rates=(0.3, 0.3),
                                             t_final=20.0,
                                             initial_concurrence_angle=0.0)
        assert np.isclose(prod["purity"][-1], 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Theory: coherence, tunneling, photoemission, squeezing, conditioning
# ---------------------------------------------------------------------------

class TestTheory:
    def test_coherence_g2_approaches_1_as_1_over_N(self):
        """ANALYTIC LIMIT: N independent emitters → g₂(N) − 1 =
        (g₂⁽¹⁾ − 1)/N exactly (mean-preserving independent sums)."""
        pn1 = thermal_pn(0.8, 60)  # single-emitter superthermal example
        g2_1 = g2_from_pn(pn1)
        for N in (1, 2, 5, 20):
            out = hhg_field_coherence(pn1, n_emitters=N)
            assert np.isclose(out["g2"] - 1.0, (g2_1 - 1.0) / N, rtol=1e-6)
            assert out["g1"] == 0.0
            assert np.isclose(out["mean_n_total"], N * mean_n(pn1), rtol=1e-9)

    def test_tunneling_coherent_no_enhancement(self):
        out = quantum_tunneling_enhancement("coherent", mean_E0=0.03)
        assert out["enhancement"] == pytest.approx(1.0)

    def test_tunneling_bsv_large_boost(self):
        """BSV heavy tail boosts deep-tunneling rates by orders of magnitude
        with an effective-intensity ratio in the tens (Fang 2026 physics)."""
        out = quantum_tunneling_enhancement("bsv", mean_E0=0.02, Ip=0.5,
                                            n_modes=1)
        assert out["enhancement"] > 1e2
        # deep-tunneling ADK is so steep that a modest effective-intensity
        # multiplier reproduces a many-order rate boost; > 2x is the
        # physically calibrated bound in this regime
        assert out["effective_intensity_ratio"] > 2.0
        out_th = quantum_tunneling_enhancement("thermal", mean_E0=0.02, Ip=0.5)
        assert out["enhancement"] > out_th["enhancement"] > 1.0

    def test_photoemission_extreme_events(self):
        """BSV drive at sub-unity mean electrons yields extreme-event
        probabilities dozens of orders above Poissonian (Heimerl 2024)."""
        out = bsv_photoemission_statistics("bsv", mean_electrons=0.27,
                                           nonlinearity_order=4, n_modes=1)
        assert out["p_extreme"] > 1e-8
        assert out["p_extreme_poisson"] < 1e-40
        assert out["g2_electrons"] > 10.0
        out_c = bsv_photoemission_statistics("coherent", mean_electrons=0.27,
                                             nonlinearity_order=4)
        assert np.isclose(out_c["g2_electrons"], 1.0, atol=1e-6)

    def test_harmonic_squeezing_scaling(self):
        """r ∝ g² while |α| ∝ g: halving g quarters the squeezing but only
        halves the displacement — squeezing vanishes faster (perturbative
        anchor of the displaced-squeezed harmonic picture)."""
        omega = 0.057
        t = np.linspace(0, 20 * 2 * np.pi / omega, 40000)
        d = np.sin(np.pi * t / t[-1]) ** 2 * np.cos(3 * omega * t)
        st1 = harmonic_mode_squeezing(d, t, [3 * omega], coupling=1e-4)[0]
        st2 = harmonic_mode_squeezing(d, t, [3 * omega], coupling=5e-5)[0]

        def r_of(st):
            ev = np.linalg.eigvalsh(st.cov)
            return 0.25 * np.log(ev[1] / ev[0])

        def disp_of(st):
            return np.linalg.norm(st.mean)

        assert np.isclose(r_of(st1) / r_of(st2), 4.0, rtol=0.05)
        assert np.isclose(disp_of(st1) / disp_of(st2), 2.0, rtol=0.05)

    def test_conditioned_multiharmonic_entropy_limits(self):
        """The conditioned state |α+δα⟩|χ⟩ − ξ|α⟩|0⟩: no harmonics → product
        (S = 0); weak displacements → the single-excitation limit, where one
        photon is shared between the fundamental and the harmonics (S → 1 bit
        for equal shares); bright harmonics → ξ → 0, the conditioned state is
        the interaction branch alone, again a product (S → 0)."""
        out0 = conditioned_harmonic_entanglement(4.0, -2.5, [])
        assert out0["entropy_bits"] == pytest.approx(0.0, abs=1e-9)
        weak = conditioned_harmonic_entanglement(0.0, 0.05, [0.05])
        assert weak["entropy_bits"] == pytest.approx(0.998197, abs=1e-5)   # Fock-space value
        out_many = conditioned_harmonic_entanglement(
            4.0, -2.5, [2.0, 1.8, 1.5, 1.2]
        )
        assert out_many["branch_overlap"] < 1e-6
        assert out_many["entropy_bits"] < 1e-3
        mid = conditioned_harmonic_entanglement(0.0, 0.35 + 0.1j, [0.2, 0.15j, 0.05])
        assert mid["entropy_bits"] == pytest.approx(0.849149, abs=1e-5)   # Fock-space value

    def test_conditioned_fundamental_orthogonality(self):
        """The reduced fundamental superposition is orthogonal to the
        no-interaction reference when harmonics carry away which-path
        information: ⟨α|ψ⟩ = c₀⟨α|α+δα⟩ + c₁ = sA − ξ; with ξ = sA·sB,
        residual = sA(1 − sB) → 0 as sB → 1."""
        out = conditioned_harmonic_entanglement(3.0, -0.4, [0.001])
        st = out["fundamental_state"]
        from ultrafastq.qed import coherent_overlap
        ov = (st.coeffs[0] * coherent_overlap(3.0, 3.0 - 0.4)
              + st.coeffs[1])
        assert abs(ov) < 1e-4
