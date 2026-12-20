"""Anchors for resonant_hhg_entangler (Yi et al., PRX 15, 011023).

Dressed atlas exact vs direct diagonalization (quasi-energies, Mollow sigma_- elements, sidebands at omega_L +-
Omega_gen); resonance factor R = Omega^2/(Omega^2+Delta^2) exact, = 1 on resonance. Mechanism: the bridge channel IS the
squeezing source (off -> exactly coherent comb; on -> pure squeezed comb, every bipartition entangled = massive). Pump
control: E_N strictly grows with pump strength; near-resonant media strongest (E_N strictly decreasing in |Delta|);
envelope shape moves R_eff (flat-top > sin^2 at fixed peak when detuned) and changes E_N. Bridge-dominated comb:
super-thermal cross-g2 at the CS boundary (rank-one supermode: cross = auto exactly).
"""

import numpy as np

from ultrafastq.gaussian_multimode import cross_g2
from ultrafastq.resonant_hhg_entangler import (
    dressed_state_transitions,
    effective_resonance_factor,
    entangled_harmonic_state,
    logneg_vs_pump,
    pump_envelope,
    squeezing_per_harmonic,
)

Q = [11, 13, 15, 17, 19]


class TestDressedAtlas:
    def test_quasi_energies_vs_diagonalization(self):
        for Om, De in ((0.4, 0.25), (0.7, 0.0), (0.2, 1.0)):
            d = dressed_state_transitions(Om, De)
            H = 0.5 * np.array([[-De, Om], [Om, De]])
            ev = np.linalg.eigvalsh(H)
            assert np.allclose(d["quasi_energies"], ev, atol=1e-12)
            assert np.isclose(d["splitting"], np.sqrt(Om**2 + De**2),
                              rtol=1e-12)

    def test_mollow_elements_vs_eigenvectors(self):
        Om, De = 0.5, 0.3
        d = dressed_state_transitions(Om, De)
        H = 0.5 * np.array([[-De, Om], [Om, De]])   # basis (|e>, |g>)
        _, V = np.linalg.eigh(H)
        # identify |+> (higher quasi-energy) and |->
        plus, minus = V[:, 1], V[:, 0]
        sm = np.array([[0.0, 0.0], [1.0, 0.0]])     # sigma_- = |g><e|
        # element-by-element against the atlas closed forms
        assert np.isclose(abs(minus @ sm @ plus),
                          abs(d["d_bridge_mp"]), atol=1e-10)
        assert np.isclose(abs(plus @ sm @ minus),
                          abs(d["d_bridge_pm"]), atol=1e-10)
        assert np.isclose(abs(plus @ sm @ plus),
                          abs(d["d_center"]), atol=1e-10)
        # bridge product invariant: 4|d_mp d_pm| = sin^2(2 theta) = R
        assert np.isclose(4 * abs(d["d_bridge_mp"] * d["d_bridge_pm"]),
                          d["resonance_enhancement"], rtol=1e-10)

    def test_resonance_enhancement_exact(self):
        on = dressed_state_transitions(0.6, 0.0)
        assert np.isclose(on["resonance_enhancement"], 1.0, rtol=1e-12)
        assert np.isclose(on["mixing_angle"], np.pi / 4, rtol=1e-12)
        det = dressed_state_transitions(0.4, 0.25)
        assert np.isclose(det["resonance_enhancement"],
                          0.4**2 / (0.4**2 + 0.25**2), rtol=1e-12)

    def test_sideband_frequencies(self):
        d = dressed_state_transitions(0.4, 0.3, omega_laser=0.057)
        lo, c, hi = d["sideband_frequencies"]
        assert np.isclose(c, 0.057, rtol=1e-12)
        assert np.isclose(hi - lo, 2 * d["splitting"], rtol=1e-12)


class TestMechanism:
    def test_bridge_off_exactly_coherent(self):
        out = entangled_harmonic_state(Q, include_bridge=False)
        st = out["state"]
        assert np.allclose(st.cov, 0.5 * np.eye(10), atol=1e-12)
        assert np.isclose(st.purity, 1.0, atol=1e-10)
        sq = squeezing_per_harmonic(st)
        assert abs(sq["joint_squeezing_db"]) < 1e-8

    def test_bridge_on_squeezed_pure_massive(self):
        """The Yi anchor: a harmonic bridging dressed states generates
        squeezing; the comb is pure and EVERY single-harmonic
        bipartition is entangled."""
        out = entangled_harmonic_state(Q, rabi_peak=0.5, detuning=0.0)
        st = out["state"]
        sq = squeezing_per_harmonic(st)
        assert sq["joint_squeezing_db"] > 1.0
        assert np.isclose(st.purity, 1.0, atol=1e-8)
        for k in range(len(Q)):
            assert st.log_negativity([k]) > 0.0

    def test_cross_g2_bridge_dominated(self):
        """Pair-channel signature: super-thermal cross-correlation; the
        rank-one comb sits exactly AT the Cauchy-Schwarz boundary
        (cross = auto: one squeezed supermode)."""
        out = entangled_harmonic_state(Q, rabi_peak=0.5, detuning=0.0,
                                       coupling_coherent=0.0)
        cg = cross_g2(out["state"], 0, 1)
        assert cg["g2_cross"] > 2.0
        assert cg["cs_ratio"] >= 1.0 - 1e-9
        assert np.isclose(cg["g2_cross"], cg["g2_auto_i"], rtol=1e-8)


class TestPumpControl:
    def test_logneg_grows_with_pump(self):
        lp = logneg_vs_pump(Q, scan="rabi_peak", detuning=0.5)
        en = lp["log_negativity"]
        assert np.all(np.diff(en) > 0)
        assert en[-1] > 5 * en[0]

    def test_near_resonant_strongest(self):
        ld = logneg_vs_pump(Q, scan="detuning", rabi_peak=0.4)
        en = ld["log_negativity"]
        assert np.all(np.diff(en) < 0)      # decreasing with |Delta|
        assert np.argmax(en) == 0           # maximal at Delta = 0

    def test_resonance_factor_shape_control(self):
        t = np.linspace(0.0, 1000.0, 4000)
        # exactly 1 on resonance for any shape
        for kind in ("sin2", "flat_top"):
            f = pump_envelope(t, kind, 0.6)
            assert np.isclose(effective_resonance_factor(t, f, 0.4, 0.0),
                              1.0, rtol=1e-12)
        # detuned: flat-top dwells at high Rabi -> larger R_eff,
        # monotone in the flat fraction
        f_sin = pump_envelope(t, "sin2")
        r_sin = effective_resonance_factor(t, f_sin, 0.4, 0.5)
        rs = [effective_resonance_factor(
            t, pump_envelope(t, "flat_top", ff), 0.4, 0.5)
            for ff in (0.2, 0.5, 0.8)]
        assert rs[0] > r_sin or rs[1] > r_sin
        assert rs[0] < rs[1] < rs[2]

    def test_envelope_shape_moves_entanglement(self):
        """States are controllable by the pump shape: E_N responds to
        the envelope at fixed peak and duration."""
        a = entangled_harmonic_state(Q, rabi_peak=0.4, detuning=0.5,
                                     envelope_kind="sin2")
        b = entangled_harmonic_state(Q, rabi_peak=0.4, detuning=0.5,
                                     envelope_kind="flat_top",
                                     flat_fraction=0.8)
        ea = a["state"].log_negativity([0])
        eb = b["state"].log_negativity([0])
        assert abs(ea - eb) > 1e-3
        assert b["r_eff"] > a["r_eff"]


class TestGainProfile:
    """The relative strengths of the comb lines are an assumed gain profile with a centre and a width in harmonic
    orders: an input that the outputs report, a function of the orders alone."""

    def test_default_profile_of_the_five_line_comb(self):
        out = entangled_harmonic_state(Q)
        g = out["gain_profile"]
        assert g["center"] == 11.0 and g["width"] == 5.0
        assert np.allclose(g["weights"], [1.0, 0.90098, 0.64965, 0.35435, 0.12129], atol=2e-5)
        assert np.allclose(np.abs(np.diag(out["xi"])), 0.35**2 * out["r_eff"] * g["weights"]**2, rtol=1e-12)
        assert np.isclose(np.trace(np.abs(out["xi"])).real, 0.29083, atol=1e-5)      # the supermode squeezing r
        assert "gain profile" in out["magnitude_provenance"] and "H11" in out["magnitude_provenance"]
        # the width is in harmonic orders, whatever the length of the pump
        assert np.allclose(entangled_harmonic_state(Q, n_cycles=20)["gain_profile"]["weights"], g["weights"], atol=1e-6)

    def test_the_comb_does_not_depend_on_the_order_of_its_list(self):
        from ultrafastq.resonant_hhg_entangler import mollow_pair_state, multipath_harmonic_state

        perm = [3, 0, 4, 2, 1]
        shuffled = [Q[i] for i in perm]
        a = entangled_harmonic_state(Q, rabi_peak=0.5, detuning=0.3)
        b = entangled_harmonic_state(shuffled, rabi_peak=0.5, detuning=0.3)
        assert np.allclose(b["xi"], a["xi"][np.ix_(perm, perm)], atol=1e-13)
        assert np.allclose(b["alphas"], a["alphas"][perm], atol=1e-13)
        for k, i in enumerate(perm):                                   # the same harmonic, the same entanglement
            assert np.isclose(b["state"].log_negativity([k]), a["state"].log_negativity([i]), atol=1e-10)
        ma, mb = mollow_pair_state(Q), mollow_pair_state(shuffled)
        both = perm + [5 + i for i in perm]
        assert np.allclose(mb["xi"], ma["xi"][np.ix_(both, both)], atol=1e-13)
        pa = multipath_harmonic_state(Q, n_time_slices=4, chirp=0.002, detuning=0.3)
        pb = multipath_harmonic_state(shuffled, n_time_slices=4, chirp=0.002, detuning=0.3)
        assert np.allclose(pb["xi"], pa["xi"][np.ix_(perm, perm)], atol=1e-13)
        assert np.isclose(pb["rank"]["k_pair"], pa["rank"]["k_pair"], rtol=1e-10)

    def test_centre_and_width_are_inputs(self):
        import pytest

        centred = entangled_harmonic_state(Q, gain_center=15.0)
        w = centred["gain_profile"]["weights"]
        assert np.argmax(w) == 2 and np.allclose(w, w[::-1], atol=1e-12)          # symmetric about its centre
        assert "H15" in centred["magnitude_provenance"]
        narrow = entangled_harmonic_state(Q, gain_width=0.5)                      # one line: no comb, no entanglement
        assert np.allclose(narrow["gain_profile"]["weights"], [1, 0, 0, 0, 0], atol=1e-6)
        assert narrow["state"].log_negativity([0]) < 1e-6
        wide = entangled_harmonic_state(Q, gain_width=50.0)
        assert wide["state"].log_negativity([0]) > entangled_harmonic_state(Q)["state"].log_negativity([0])
        for bad in (0.0, -1.0, np.inf):
            with pytest.raises(ValueError, match="gain profile"):
                entangled_harmonic_state(Q, gain_width=bad)
