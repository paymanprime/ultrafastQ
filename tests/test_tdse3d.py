"""The native 3D TDSE: pulses, radial core, length-gauge propagator, shared measure, medium."""
import json
import os

import numpy as np
import pytest

from ultrafastq.tdse3d import TDSE3D, Coulomb, LibraryPulse, RadialGrid, VectorPotentialPulse, auto_grid, bound_states


@pytest.mark.parametrize("cls", [LibraryPulse, VectorPotentialPulse])
@pytest.mark.parametrize("cep", [0.0, 0.7])
def test_minus_dA_dt_reproduces_the_field(cls, cep):
    """CF: -dA/dt = E(t) (complex-step derivative, exact to rounding); A(tau) = 0 for an integer number of cycles."""
    p = cls(0.0755, 0.057, 8.0, cep)
    t = np.linspace(1e-3, p.tau - 1e-3, 2001)
    dA = np.imag(p.vector_potential(t + 1e-20j)) / 1e-20
    assert np.max(np.abs(-dA - p.field(t))) < 1e-12
    assert abs(p.residual_vector_potential()) < 1e-14


def test_hydrogen_energies_reproduce_qprop_and_converge():
    """CF and parity: the 1s energies of Qprop's discretization (-0.500151, -0.500048, -0.5000094 at dr 0.2, 0.15, 0.1,
    from the Qprop adapter); fourth order for s, third for p (the centrifugal term is not corrected); l >= 2 accurate."""
    e1s = {}
    for dr in (0.2, 0.15, 0.1, 0.05):
        e1s[dr] = bound_states(RadialGrid(dr, 200.0, 1.0), Coulomb(), 0, k=1)[0][0]
    for dr, q in ((0.2, -0.500151), (0.15, -0.500048), (0.1, -0.5000094)):
        assert abs(e1s[dr] - q) < 1e-6
    assert 14 < (e1s[0.1] + 0.5) / (e1s[0.05] + 0.5) < 18                       # fourth order
    e2p = {dr: bound_states(RadialGrid(dr, 200.0, 1.0), Coulomb(), 1, k=1)[0][0] for dr in (0.1, 0.05)}
    assert 6 < (e2p[0.1] + 0.125) / (e2p[0.05] + 0.125) < 10                    # third order
    g = RadialGrid(0.1, 200.0, 1.0)
    for l in (2, 3, 4):
        E, phi = bound_states(g, Coulomb(), l, k=5 - l)
        assert np.max(np.abs(E / np.array([-0.5 / n**2 for n in range(l + 1, 6)]) - 1)) < 1e-8
        assert np.max(np.abs(phi @ phi.T * g.dr - np.eye(5 - l))) < 1e-12


def _small(**kw):
    return TDSE3D(l_max=kw.pop("l_max", 16), dr=0.1, r_abs=kw.pop("r_abs", 40.0), width=kw.pop("width", 10.0), **kw)


def test_norm_conservation_without_absorber_and_back_end_agreement():
    """CF: 1,000 strong-field steps without absorber keep the norm to 1e-12; numba and numpy agree to 1e-12."""
    from ultrafastq.tdse3d.propagate import AtomicPropagator, coupling_coefficients, length_gauge_step
    from ultrafastq.tdse3d.states import radial_potential
    g = RadialGrid(0.1, 40.0, 1.0)
    lv = np.arange(12)
    V = np.array([radial_potential(g, Coulomb(), int(l)) for l in lv]).astype(complex)
    c = coupling_coefficients(12)
    phi1 = bound_states(g, Coulomb(), 0)[1][0]
    out = {}
    for bk in ("numpy", "numba"):
        ap = AtomicPropagator(g, V, lv, 0.025, backend=bk)
        phi = np.zeros((12, g.n), complex)
        phi[0] = phi1
        for k in range(1000):
            ap(phi)
            length_gauge_step(phi, g.r, c, 0.1 * np.sin(0.057 * 0.05 * k), 0.05, backend=ap.backend)
            ap(phi)
        out[bk] = phi
        assert abs(np.sum(np.abs(phi) ** 2) * g.dr - 1) < 1e-12
    assert np.max(np.abs(out["numba"] - out["numpy"])) < 1e-12


def test_field_free_ground_state_is_stationary():
    """CF: without a field the ground state acquires only the Cayley phase -2 arctan(a E) per half step."""
    from ultrafastq.tdse3d.propagate import AtomicPropagator
    from ultrafastq.tdse3d.states import radial_potential
    g = RadialGrid(0.1, 40.0, 1.0)
    E, phi = bound_states(g, Coulomb(), 0)
    V = radial_potential(g, Coulomb(), 0)[None, :].astype(complex)
    ap = AtomicPropagator(g, V, np.array([0]), 0.05)
    psi = phi.astype(complex).copy()
    for _ in range(200):
        ap(psi)
    ov = np.sum(phi[0] * psi[0]) * g.dr
    assert abs(abs(ov) - 1) < 1e-12
    assert abs(np.angle(ov * np.exp(1j * 200 * 2 * np.arctan(0.5 * 0.05 * E[0])))) < 1e-10


def test_shared_measure_and_plateau_definition():
    from ultrafastq.analysis.spectra import cutoff_order, plateau_level_db, spectrum_from_acceleration
    rng = np.random.default_rng(1)
    t = np.linspace(0, 100, 4000, endpoint=False)
    a = rng.normal(size=t.size)
    sp = spectrum_from_acceleration(t, a, 0.057)
    w = np.sin(np.pi * t / t[-1]) ** 2
    ref = np.abs(np.fft.rfft(a * w) * (t[1] - t[0])) ** 2
    assert np.array_equal(sp["spectrum"], ref[1:])
    assert cutoff_order(1e14) == pytest.approx(20.965642125916776, rel=1e-14)
    h = np.linspace(0.1, 60, 2000)
    s = np.where(h < 30, 1e-2, 1e-9)
    s[np.argmin(np.abs(h - 5))] = 1.0
    assert plateau_level_db(h, s, 1e14) == pytest.approx(-20.0, abs=1e-9)


def test_auto_grid_rules():
    assert auto_grid(1e14) == {"l_max": 60, "dr": 0.1, "width": 100.0, "dt": 0.05, "r_abs": 100.0, "imag_ampl": 100.0, "verified": True}
    g = auto_grid(1.34e15)
    assert g["l_max"] == 200 and g["dt"] == 0.005 and g["r_abs"] == pytest.approx(3 * np.sqrt(1.34e15 / 3.50944758e16) / 0.057**2)
    assert auto_grid(1e14, gauge="velocity")["dt"] == 0.025


def test_medium_interface_on_a_small_grid():
    from ultrafastq.media.tdse3d import TDSEAtom3D
    med = TDSEAtom3D(grid=dict(l_max=12, dr=0.1, r_abs=30.0, width=10.0, dt=0.05), pts_per_cycle=100)
    r = med.response(0.04, 0.057, n_cycles=1.0)
    for k in ("harmonics", "spectrum", "amplitude", "ionization_fraction", "ground_state_depletion", "dipole", "acceleration", "t"):
        assert k in r
    assert 0 < r["ground_state_depletion"] < 0.1 and r["provenance"]["gauge"] == "length"
    with pytest.raises(ValueError):
        TDSE3D(gauge="coulomb")


@pytest.mark.crosscheck
def test_qprop_row_at_1e14_in_the_length_gauge():
    """IC across codes and gauges: the native length-gauge run on Qprop's converged grid reproduces the stored velocity-
    gauge Qprop row at 1e14 W/cm^2 (depletion within 1 %, -25 dB end within 0.1 order, plateau within 0.5 dB)."""
    from ultrafastq.analysis.spectra import plateau_level_db
    from ultrafastq.media.tdse3d import TDSEAtom3D
    from ultrafastq.semiclassical.sfa import spectrum_cutoff
    here = os.path.join(os.path.dirname(__file__), "..", "src", "ultrafastq", "benchmarks", "data", "tdse3d_hydrogen.json")
    ref = [row for row in json.load(open(here))["comparison"] if abs(row["I_wcm2"] - 1e14) < 1][0]
    r = TDSEAtom3D(pts_per_cycle=220).response(np.sqrt(1e14 / 3.50944758e16), 0.057, n_cycles=8.0)
    assert abs(r["ground_state_depletion"] / ref["ground_depletion_3d"] - 1) < 0.01
    assert abs(spectrum_cutoff(r["harmonics"], r["spectrum"], plateau_band=(11.0, ref["N_c"])) - ref["end_3d"]) < 0.1
    assert abs(plateau_level_db(r["harmonics"], r["spectrum"], 1e14) - ref["plateau_db"]) < 0.5


def test_one_cycle_vector_potential():
    """N_c = 1 makes omega - w1 = 0: the limit t cos(phi) gives A(tau) = E0 tau cos(phi)/4, and -dA/dt = E."""
    p = LibraryPulse(0.05, 0.057, 1.0, 0.4)
    t = np.linspace(1e-3, p.tau - 1e-3, 501)
    assert np.max(np.abs(-np.imag(p.vector_potential(t + 1e-20j)) / 1e-20 - p.field(t))) < 1e-14
    assert p.residual_vector_potential() == pytest.approx(0.05 * p.tau * np.cos(0.4) / 4, rel=1e-12)


def test_pair_operator_band_algebra_and_cusp():
    """The velocity-gauge pair operator P = D4 - k/r: band products against dense matrices, and the cancellation
    (d/dr - (l+1)/r) phi_l on the nodeless hydrogenic states with the cusp-aware ghost at r = -dr."""
    from ultrafastq.tdse3d.propagate import _band_mul, _band_mul_T, pair_operator_bands, ppt_bands
    N, dr = 30, 0.1
    r = dr * np.arange(1, N + 1)
    b = pair_operator_bands(N, dr, r, 2.0, 1, 1.0)
    P = np.zeros((N, N))
    for k in range(-2, 3):
        for j in range(N):
            if 0 <= j + k < N:
                P[j, j + k] = b[k + 2, j]
    x = np.random.default_rng(1).normal(size=N)
    assert np.allclose(_band_mul(b, x), P @ x) and np.allclose(_band_mul_T(b, x), P.T @ x)
    pb = ppt_bands(b)
    S = np.zeros((N, N))
    for k in range(5):
        for j in range(k, N):
            S[j - k, j] = S[j, j - k] = pb[4 - k, j]
    assert np.allclose(S, P @ P.T)
    rr = 0.1 * np.arange(1, 101)
    for l in (0, 1):
        f = rr ** (l + 1) * np.exp(-rr / (l + 1))
        bb = pair_operator_bands(rr.size, 0.1, rr, l + 1.0, l, 1.0)
        assert abs(_band_mul(bb, f)[0] / (-f[0] / (l + 1)) - 1) < 5e-3


def test_velocity_step_is_unitary_and_back_ends_agree():
    from ultrafastq.tdse3d.propagate import AtomicPropagator, VelocityPairs, coupling_coefficients
    from ultrafastq.tdse3d.states import radial_potential
    g = RadialGrid(0.1, 40.0, 1.0)
    lv = np.arange(12)
    c = coupling_coefficients(12)
    vp = VelocityPairs(g, lv, c)
    rng = np.random.default_rng(3)
    phi = (rng.normal(size=(12, g.n)) + 1j * rng.normal(size=(12, g.n))) * np.exp(-g.r / 8)[None, :]
    a, b = phi.copy(), phi.copy()
    vp.step(a, 0.7, 0.05, backend="numpy")
    vp.step(b, 0.7, 0.05, backend="numba")
    assert np.max(np.abs(a - b)) < 1e-12 * np.max(np.abs(a))
    V = np.array([radial_potential(g, Coulomb(), int(l)) for l in lv]).astype(complex)
    ap = AtomicPropagator(g, V, lv, 0.025)
    psi = np.zeros((12, g.n), complex)
    psi[0] = bound_states(g, Coulomb(), 0)[1][0]
    for k in range(300):
        ap(psi)
        vp.step(psi, 1.2 * np.sin(0.057 * 0.05 * k), 0.05)
        ap(psi)
    assert abs(np.sum(np.abs(psi) ** 2) * g.dr - 1) < 1e-12


@pytest.mark.parametrize("gauge", ["length", "velocity"])
def test_segmented_run_equals_the_uninterrupted_run(gauge):
    s = TDSE3D(l_max=8, dr=0.1, r_abs=25.0, width=10.0, gauge=gauge)
    p = LibraryPulse(0.05, 0.057, 1.0)
    full = s.run(p, dt=0.05, pts_per_cycle=60)
    c1 = s.run(p, dt=0.05, pts_per_cycle=60, stop_after=23)
    assert not c1["complete"]
    c2 = s.run(p, dt=0.05, pts_per_cycle=60, resume=c1)
    assert c2["complete"] and np.array_equal(full["acceleration"], c2["acceleration"]) and np.array_equal(full["phi"], c2["phi"])


@pytest.mark.crosscheck
def test_gauge_invariance_on_a_small_problem():
    """CF (gauge invariance, plan Section 7): length and velocity gauge at 1e14 W/cm^2 (2 cycles, l_max 20) agree in the
    ground-state depletion (1e-3 relative) and in the Ehrenfest acceleration (rms 1e-5) at dt 0.025."""
    E0 = np.sqrt(1e14 / 3.50944758e16)
    p = LibraryPulse(E0, 0.057, 2.0)
    kw = dict(l_max=20, dr=0.1, r_abs=50.0, width=20.0)
    rl = TDSE3D(gauge="length", **kw).run(p, dt=0.025, pts_per_cycle=220)
    rv = TDSE3D(gauge="velocity", **kw).run(p, dt=0.025, pts_per_cycle=220)
    assert abs(rv["ground_state_depletion"] / rl["ground_state_depletion"] - 1) < 1e-3
    assert np.sqrt(np.mean((rv["acceleration"] - rl["acceleration"]) ** 2)) < 1e-5


def test_velocity_gauge_populations_are_those_of_the_length_gauge_when_the_vector_potential_stays():
    """A one-cycle pulse leaves A(tau) = E0 tau/4. The state of the velocity gauge then differs from the length-gauge
    state by the factor exp(-i A(tau) z); with the factor taken out, the ground and bound populations at the end and the
    ground-state population at every sample equal those of the length gauge. The plain projection of the velocity-gauge
    state misses the ground population by 0.09."""
    p = LibraryPulse(0.05, 0.35, 1.0)
    A = p.residual_vector_potential()
    assert A == pytest.approx(0.05 * p.tau / 4, abs=1e-12) and abs(A) > 0.2
    kw = dict(l_max=10, dr=0.1, r_abs=120.0, width=20.0, imag_ampl=0.0)
    rl = TDSE3D(gauge="length", **kw).run(p, dt=0.02, pts_per_cycle=100, record_ground=True)
    sv = TDSE3D(gauge="velocity", **kw)
    rv = sv.run(p, dt=0.02, pts_per_cycle=100, record_ground=True)
    assert abs(rv["ground_population"] - rl["ground_population"]) < 1e-4
    assert abs(rv["bound_population"] - rl["bound_population"]) < 1e-4
    assert rv["ground_state_depletion"] == pytest.approx(rl["ground_state_depletion"], rel=3e-3)
    assert np.max(np.abs(rv["ground_population_t"] - rl["ground_population_t"])) < 1e-4
    plain = sv._final(rv["phi"])
    assert rl["ground_population"] - plain["ground_population"] > 0.08
    assert plain["norm_final"] == pytest.approx(rv["norm_final"], abs=1e-12)          # the factor is unitary at each radius


def test_velocity_gauge_populations_are_untouched_when_the_vector_potential_returns_to_zero():
    """For an integer number of cycles A(tau) = 0 to round-off: the populations are the plain projections of the
    propagated state, bit for bit, and agree with the length gauge."""
    p = LibraryPulse(0.05, 0.35, 2.0)
    assert abs(p.residual_vector_potential()) < 1e-12
    kw = dict(l_max=10, dr=0.1, r_abs=120.0, width=20.0, imag_ampl=0.0)
    sv = TDSE3D(gauge="velocity", **kw)
    rv = sv.run(p, dt=0.02, pts_per_cycle=100)
    plain = sv._final(rv["phi"])
    assert all(rv[k] == plain[k] for k in ("ground_population", "bound_population", "norm_final"))
    rl = TDSE3D(gauge="length", **kw).run(p, dt=0.02, pts_per_cycle=100)
    assert abs(rv["ground_population"] - rl["ground_population"]) < 1e-4


def test_run_store_keys_hits_and_identity(tmp_path):
    """F9: a run is stored under the SHA-256 of its specification; the repeat is a hit with an identical response, and any
    change of the specification is a new key."""
    from ultrafastq.media.tdse3d import TDSEAtom3D
    from ultrafastq.tdse3d import run_key
    med = TDSEAtom3D(grid=dict(l_max=8, dr=0.1, r_abs=25.0, width=10.0, dt=0.05), pts_per_cycle=60, store=str(tmp_path))
    a = med.response(0.04, 0.057, n_cycles=1.0)
    b = med.response(0.04, 0.057, n_cycles=1.0)
    assert med.store.hits == 1 and med.store.misses == 1
    assert np.array_equal(a["spectrum"], b["spectrum"]) and a["ground_state_depletion"] == b["ground_state_depletion"]
    med.response(0.04, 0.057, n_cycles=1.0, cep=0.3)
    assert len(med.store.keys()) == 2
    spec = {"a": 1.0, "b": [1, 2], "c": {"d": 0.5}}
    assert run_key(spec) == run_key({"c": {"d": 0.5}, "b": [1, 2], "a": 1.0}) != run_key({**spec, "a": 1.0000001})


def test_one_photon_rate_matches_stobbe():
    """CF: the depletion rate of H(1s) in a weak flat-top field above threshold equals sigma I / omega with Stobbe's
    cross-section (within 1 %; measured 0.02 %)."""
    from ultrafastq.tdse3d import FlatTopPulse
    cc, w, F0 = 137.035999084, 0.8, 0.002
    eta = 1 / np.sqrt(2 * (w - 0.5))
    sigma = (2**9 * np.pi**2 / (3 * cc)) * (0.5 / w) ** 4 * np.exp(-4 * eta * np.arctan(1 / eta)) / (1 - np.exp(-2 * np.pi * eta))
    ramp = 4 * 2 * np.pi / w
    r = TDSE3D(l_max=3, dr=0.1, r_abs=150.0, width=100.0).run(FlatTopPulse(F0, w, ramp, ramp + 300.0), dt=0.02, pts_per_cycle=40,
                                                            record_ground=True)
    m = (r["t"] > ramp + 40) & (r["t"] < ramp + 290)
    W = -np.polyfit(r["t"][m], np.log(r["ground_population_t"][m]), 1)[0]
    assert abs(W / (sigma * cc * F0**2 / (8 * np.pi * w)) - 1) < 0.01


@pytest.mark.parametrize("atom,Z", [("He", 2), ("Ne", 10), ("Ar", 18), ("Xe", 54)])
def test_tong_lin_charge_at_the_origin(atom, Z):
    """Transcription check of the Tong-Lin parameters: Zc + a1 + a5 is the nuclear charge."""
    from ultrafastq.tdse3d import TongLin
    assert TongLin(atom).z_origin == pytest.approx(Z, abs=1e-9)


@pytest.mark.parametrize("atom,dr,tol", [("He", 0.025, 1e-3), ("Ar", 0.00625, 2e-3)])
def test_tong_lin_valence_levels_reproduce_the_ionization_potentials(atom, dr, tol):
    """The model potentials: the valence level (the eigenstate of the valence l nearest -Ip) converges to the published Ip."""
    from ultrafastq.tdse3d import TongLin
    pot = TongLin(atom)
    E, _ = bound_states(RadialGrid(dr, 50.0, pot.z_origin), pot, pot.valence[1], k=1, sigma=-pot.ionization_potential)
    assert abs(-E[0] / pot.ionization_potential - 1) < tol


def test_argon_valence_start_m_channels_and_the_corner_guard():
    from ultrafastq.tdse3d import TongLin
    assert RadialGrid(0.1, 10.0, 1.0).corner_corrected and not RadialGrid(0.1, 10.0, 18.0).corner_corrected
    e = {m: TDSE3D(TongLin("Ar"), l_max=4, dr=0.0125, r_abs=25.0, width=10.0, m=m).E_init for m in (0, 1)}
    assert e[0] == pytest.approx(e[1], abs=1e-12) and abs(e[0] + 0.5792) < 2e-3
    with pytest.raises(ValueError):
        TDSE3D(l_max=4, dr=0.1, r_abs=20.0, width=5.0, m=1)               # hydrogen 1s has no m = 1


@pytest.mark.parametrize("atom,dr", [("Ne", 0.1), ("Ar", 0.1), ("Ar", 0.05), ("Xe", 0.1), ("Xe", 0.0125)])
def test_a_model_atom_on_a_grid_that_misses_its_valence_level_is_refused(atom, dr):
    """The uniform grid converges as dr^2 with a large coefficient for a deep core: a step that leaves the valence
    level more than 2 mHa from -Ip (argon's default dr = 0.1 misses by 117 mHa, xenon's selects another state) raises
    an error that names the level and the finite-element grid."""
    from ultrafastq.tdse3d import TongLin
    with pytest.raises(ValueError, match="valence level of Tong-Lin " + atom) as err:
        TDSE3D(TongLin(atom), l_max=2, dr=dr, r_abs=30.0, width=10.0)
    assert "radial='fedvr'" in str(err.value) and "mHa from -Ip" in str(err.value)


def test_a_resolved_model_atom_and_hydrogen_are_accepted():
    """Helium at the default step, argon at dr = 0.0125 and hydrogenic states start within 2 mHa of their levels; a
    Coulomb potential carries no valence level, so an excited initial state is not compared with -Ip."""
    from ultrafastq.tdse3d import TongLin
    kw = dict(l_max=2, r_abs=30.0, width=10.0)
    assert abs(TDSE3D(TongLin("He"), dr=0.1, **kw).E_init + 0.9036) < 2e-3
    assert abs(TDSE3D(TongLin("Ar"), dr=0.0125, **kw).E_init + 0.5792) < 2e-3
    assert abs(TDSE3D(dr=0.1, n_init=2, l_init=1, **kw).E_init + 0.125) < 1e-4


def test_the_medium_refuses_a_model_atom_on_the_hydrogen_rules_and_marks_only_hydrogen_verified():
    """The grid rules (dr = 0.1) are hydrogen's: the medium of a model atom raises on them and runs on the
    finite-element grid; ``verified`` is set for hydrogen on the uniform grid at 800 nm only."""
    from ultrafastq.media.tdse3d import TDSEAtom3D
    from ultrafastq.tdse3d import TongLin
    with pytest.raises(ValueError, match="valence level of Tong-Lin Ar"):
        TDSEAtom3D(TongLin("Ar")).response(0.03, 0.057, n_cycles=0.25, pts_per_cycle=20)
    assert TDSEAtom3D().grid_for(0.05, 0.057)["verified"] is True
    assert TDSEAtom3D().grid_for(0.05, 0.0285)["verified"] is False                       # 1600 nm
    assert TDSEAtom3D(Coulomb(2.0)).grid_for(0.05, 0.057)["verified"] is False
    assert TDSEAtom3D(radial="fedvr").grid_for(0.05, 0.057)["verified"] is False
    assert TDSEAtom3D(TongLin("Ar"), radial="fedvr").grid_for(0.05, 0.057)["verified"] is False
    assert TDSEAtom3D(grid=dict(l_max=4, dr=0.1, r_abs=20.0, width=10.0, dt=0.05)).grid_for(0.05, 0.057).get("verified") is None


def test_closed_shell_combination_and_response_batch():
    from ultrafastq.media.tdse3d import TDSEAtom3D
    from ultrafastq.tdse3d import TongLin
    g = dict(l_max=6, dr=0.0125, r_abs=20.0, width=8.0, dt=0.05)
    med_c = TDSEAtom3D(TongLin("Ar"), grid=g, pts_per_cycle=40, shell="closed")
    rc = med_c.response(0.05, 0.057, n_cycles=0.5)
    P0, P1 = rc["channels"]["m0"], rc["channels"]["m1"]
    assert rc["ground_state_depletion"] == pytest.approx(1 - P0**2 * P1**4, rel=1e-12)
    with pytest.raises(ValueError):
        TDSEAtom3D(shell="closed")                                       # hydrogen has no p shell
    med = TDSEAtom3D(grid=dict(l_max=6, dr=0.1, r_abs=20.0, width=10.0, dt=0.05), pts_per_cycle=60)
    batch = med.response_batch([0.03, 0.04], 0.057, n_cycles=1.0)
    single = med.response(0.04, 0.057, n_cycles=1.0)
    # equal to rounding: ARPACK's random start leaves the initial state reproducible to about 1e-14, not bit for bit
    assert np.allclose(batch[1]["spectrum"], single["spectrum"], rtol=1e-9, atol=0)


def _toy3d():
    from ultrafastq.media.tdse3d import TDSEAtom3D
    return TDSEAtom3D(grid=dict(l_max=8, dr=0.1, r_abs=25.0, width=10.0, dt=0.05), pts_per_cycle=60)


def test_single_atom_grid_and_depletion_curve_from_the_3d_medium():
    """Definition of done, item 5: single_atom_grid takes the 3D medium without special cases."""
    from ultrafastq.propagation.harmonic_rz import macroscopic_hhg
    from ultrafastq.propagation.macroscopic_bsv import single_atom_grid
    from ultrafastq.tdse3d import depletion_curve
    med = _toy3d()
    g = single_atom_grid([5e13, 1e14, 2e14], omega=0.057, n_cycles=2.0, pts_per_cycle=60, Ip=0.5, medium=med)
    assert g["spectra"].shape[0] == 3 and g["rate_model"] is None
    assert np.all(np.diff(g["eta_end"]) > 0) and np.all((g["eta_peak"] >= 0) & (g["eta_peak"] <= 1))
    assert np.allclose(depletion_curve(med, [5e13, 1e14, 2e14], 0.057, n_cycles=2.0), g["eta_end"], rtol=1e-9)
    with pytest.raises(ValueError):          # a medium grid needs an explicit rate model for a propagated driver
        macroscopic_hhg(g, I_peak_wcm2=1e14, w0=50e-6, jet_length=1e-4, driver="propagated", n_z=4, n_r=16)


@pytest.mark.crosscheck
def test_clamp_factor_and_calibration_with_the_3d_medium():
    """clamp_factor(medium=TDSEAtom3D) and calibrate_rates on a native depletion curve run without special cases (toy
    grid; the physical runs are those of the native 3D TDSE)."""
    from ultrafastq.casestudies import clamp_factor
    from ultrafastq.strong_field.calibration import calibrate_rates
    from ultrafastq.tdse3d import depletion_curve
    med = _toy3d()
    cf = clamp_factor(Ip=0.5, omega=0.057, n_cycles=2.0, medium=med, n_samples=4, means_over_isat=(0.35, 0.5),
                      grid_wcm2=np.geomspace(5e13, 2e15, 8))
    assert np.isfinite(cf["I_sat_wcm2"]) and np.isfinite(cf["clamp_level"])
    I = np.geomspace(5e13, 1e15, 8)
    D = depletion_curve(med, I, 0.057, n_cycles=2.0)
    cal = calibrate_rates(I, D, name="toy_native", ionization_potential=0.5, omega=0.057, n_cycles=2.0, base_model="adk", n_knots=4)
    assert cal.metrics["n_points"] == 8 and 0 <= cal.metrics["rms_lnY"] < 0.5 and min(cal.metrics["K_range"]) > 0
    assert cal.parent == "atoms/3d-sae"


def test_truncated_potential_and_ramped_flat_top():
    from ultrafastq.tdse3d import FlatTopPulse, TruncatedPotential
    tp = TruncatedPotential(Coulomb(), 30.0, 8.0)
    r = np.linspace(1, 40, 2001)
    assert np.allclose(tp.V(r)[r < 22], -1 / r[r < 22]) and np.all(tp.V(r)[r >= 30] == 0)
    num = np.gradient(tp.V(r), r)                      # finite differences see the kinks of the cos^2 ramp
    assert np.max(np.abs(num - tp.dVdr(r))[5:-5]) < 5e-4
    E_full = bound_states(RadialGrid(0.1, 60.0, 1.0), Coulomb(), 0)[0][0]
    E_cut = bound_states(RadialGrid(0.1, 60.0, 1.0), tp, 0)[0][0]
    assert abs(E_cut - E_full) < 1e-9
    p = FlatTopPulse(0.01, 0.8, 4 * 2 * np.pi / 0.8, 20 * 2 * np.pi / 0.8, ramp_down=True)
    t = np.linspace(0.5, p.duration - 0.5, 4001)
    dA = np.gradient(p.vector_potential(t), t)
    assert np.max(np.abs(-dA - p.field(t))) < 1e-4 and abs(float(p.vector_potential(np.array([p.duration]))[0])) < 1e-8


def test_tsurff_one_photon_peak_yield_and_beta():
    """CF: one-photon ionization of H(1s) at omega = 0.8 by tSURFF: the photoelectron peak at omega - Ip, the total
    yield equal to the probability that left the bound states, and the angular distribution 1 + 2 P2 (beta = 2)."""
    from ultrafastq.tdse3d import FlatTopPulse, TruncatedPotential, tsurff_spectrum
    w, T = 0.8, 2 * np.pi / 0.8
    s = TDSE3D(TruncatedPotential(Coulomb(), 30.0, 8.0), l_max=3, dr=0.1, r_abs=45.0, width=60.0, gauge="velocity")
    r = s.run(FlatTopPulse(0.002, w, 4 * T, 28 * T, ramp_down=True), dt=0.025, pts_per_cycle=40, surface=32.0, post_time=150.0)
    E = np.linspace(0.05, 0.6, 221)
    sp = tsurff_spectrum(r["surface_record"], E, n_theta=16)
    k = int(np.argmax(sp["dPdE"]))
    assert abs(E[k] - 0.3) < 0.005
    assert abs(sp["yield"] / (1 - r["bound_population"]) - 1) < 0.01
    x, y = sp["cos_theta"], sp["dPdE_dOmega"][k]
    coef = np.linalg.lstsq(np.vstack([np.ones_like(x), 0.5 * (3 * x**2 - 1)]).T, y, rcond=None)[0]
    assert abs(coef[1] / coef[0] - 2) < 0.02
    with pytest.raises(ValueError):                                                # a surface beyond the absorber
        TDSE3D(l_max=2, dr=0.1, r_abs=30.0, width=10.0).run(FlatTopPulse(0.002, w, T, 4 * T), dt=0.05, surface=35.0)


def test_surface_record_survives_checkpointed_segments():
    from ultrafastq.tdse3d import FlatTopPulse, TruncatedPotential
    w, T = 0.8, 2 * np.pi / 0.8
    p = FlatTopPulse(0.002, w, 2 * T, 8 * T, ramp_down=True)
    s = TDSE3D(TruncatedPotential(Coulomb(), 20.0, 5.0), l_max=2, dr=0.1, r_abs=30.0, width=30.0, gauge="velocity")
    full = s.run(p, dt=0.025, pts_per_cycle=20, surface=22.0, post_time=30.0)
    c1 = s.run(p, dt=0.025, pts_per_cycle=20, surface=22.0, stop_after=70)
    c2 = s.run(p, dt=0.025, pts_per_cycle=20, surface=22.0, post_time=30.0, resume=c1)
    assert np.array_equal(full["surface_record"]["phi"], c2["surface_record"]["phi"])


def test_fedvr_reports_the_partial_wave_tail():
    """The diagnostic of the angular cutoff: the population of the highest tenth of the partial waves and their share
    at the surface fall as l_max grows, and a checkpointed run reports the uninterrupted run's value."""
    from ultrafastq.tdse3d.checkpoint import load_checkpoint, save_checkpoint
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR
    p = LibraryPulse(0.08, 0.114, 2.0)
    kw = dict(dt=0.05, pts_per_cycle=40, surface=14.0, post_time=10.0)
    tails = []
    for l_max in (4, 10):
        r = TDSE3DFEDVR(l_max=l_max, order=8, r_abs=20.0, width=12.0).run(p, **kw)
        tails.append(r["partial_wave_tail"])
        assert tails[-1]["l_from"] == l_max and 0.0 < tails[-1]["surface_share"] < 1.0
    assert tails[1]["largest_population"] < 0.5 * tails[0]["largest_population"] < 0.05
    assert tails[1]["surface_share"] < tails[0]["surface_share"]
    s = TDSE3DFEDVR(l_max=4, order=8, r_abs=20.0, width=12.0)
    ck = s.run(p, stop_after=35, **kw)
    assert not ck["complete"] and 0.0 < ck["partial_wave_tail"] <= tails[0]["largest_population"]
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = save_checkpoint(os.path.join(d, "ck.npz"), ck)
        again = s.run(p, resume=load_checkpoint(path), **kw)
    assert again["partial_wave_tail"] == tails[0]


def test_fedvr_hydrogen_energies_reach_the_plan_target():
    """On the FE-DVR basis the hydrogen energies n <= 5, l <= 4 are spectrally accurate (plan target 1e-6; the Numerov
    grid gives 2.4e-5 at dr 0.1)."""
    from ultrafastq.tdse3d.fedvr import FEDVRGrid, fedvr_bound_states
    g = FEDVRGrid(np.arange(0, 150.0 + 1e-9, 2.0), 10)
    for l in range(5):
        E, vec = fedvr_bound_states(g, Coulomb(), l, k=5 - l, sigma=-0.6)
        assert np.max(np.abs(E / np.array([-0.5 / n**2 for n in range(l + 1, 6)]) - 1)) < 1e-9
        assert np.max(np.abs(vec @ vec.T - np.eye(5 - l))) < 1e-12


def test_fedvr_argon_valence_with_few_points():
    from ultrafastq.tdse3d import TongLin
    from ultrafastq.tdse3d.fedvr import FEDVRGrid, fedvr_bound_states, graded_elements
    g = FEDVRGrid(graded_elements(60.0, inner=2.0, h_inner=0.2, h_outer=2.0), 10)
    E, _ = fedvr_bound_states(g, TongLin("Ar"), 1, k=1, sigma=-0.5792)
    assert g.n < 500 and abs(-E[0] / 0.5792 - 1) < 2e-3


def test_fedvr_stationarity_norm_and_agreement_with_numerov():
    """The FE-DVR propagation: field-free stationarity with the exact Cayley phase (a test that catches a wrong band
    assembly, which norm conservation does not), the norm without absorber, and agreement with the Numerov solver on a
    short strong pulse."""
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, FEDVRAtomicPropagator
    s = TDSE3DFEDVR(l_max=4, bounds=np.arange(0, 60.0 + 1e-9, 2.0), order=10, r_abs=60.0, width=1.0)
    r = s.grid.r
    V = np.array([s.potential.V(r) + l * (l + 1) / (2 * r**2) for l in s.l_values]).astype(complex)
    ap = FEDVRAtomicPropagator(s.grid, V, 0.025)
    phi = np.zeros((5, s.grid.n), complex)
    phi[0] = s.phi_init
    for _ in range(200):
        ap(phi)
    ov = np.vdot(s.phi_init, phi[0])
    assert abs(abs(ov) - 1) < 1e-12 and abs(np.angle(ov * np.exp(1j * 200 * 2 * np.arctan(0.5 * 0.025 * s.E_init)))) < 1e-10
    p = LibraryPulse(0.06, 0.057, 1.0)
    rf = TDSE3DFEDVR(l_max=16, bounds=np.arange(0, 50.0 + 1e-9, 2.0), order=10, r_abs=40.0, width=10.0).run(p, dt=0.05, pts_per_cycle=60)
    rn = TDSE3D(l_max=16, dr=0.1, r_abs=40.0, width=10.0).run(p, dt=0.05, pts_per_cycle=60)
    assert abs(rf["ground_state_depletion"] / rn["ground_state_depletion"] - 1) < 2e-3


def test_medium_with_the_fedvr_radial_basis():
    from ultrafastq.media.tdse3d import TDSEAtom3D
    med = TDSEAtom3D(grid=dict(l_max=6, dr=0.1, r_abs=20.0, width=10.0, dt=0.05), pts_per_cycle=40, radial="fedvr")
    out = med.response(0.04, 0.057, n_cycles=1.0)
    assert out["provenance"]["radial"] == "fedvr" and 0 < out["ground_state_depletion"] < 0.1
    with pytest.raises(NotImplementedError):
        TDSEAtom3D(radial="fedvr", gauge="velocity")


def test_the_response_adapter_takes_the_3d_medium():
    """The theory core's MediumResponse runs the native 3D medium on batches of waveforms."""
    from ultrafastq.media.tdse3d import TDSEAtom3D
    from ultrafastq.qo_core.adapters import MediumResponse
    med = TDSEAtom3D(grid=dict(l_max=6, dr=0.1, r_abs=20.0, width=10.0, dt=0.05), pts_per_cycle=40)
    T = 2 * np.pi / 0.057
    m = MediumResponse(med, 0.057, 1.0, 40, [3, 5, 7])
    fns = [lambda t, s=s: s * 0.03 * np.sin(np.pi * np.clip(np.asarray(t, float) / T, 0, 1)) ** 2 * np.cos(0.057 * np.asarray(t, float))
           for s in (1.0, 1.2)]
    rb = m.response(fns, ("harmonic_intensities", "ionization"))
    hi = np.asarray(rb["harmonic_intensities"])
    assert hi.shape == (2, 3) and np.all(hi[1] > hi[0]) and rb["ionization"][1] > rb["ionization"][0]


def test_the_qprop_noble_gas_runs_pass_and_document_the_velocity_gauge_artefact():
    """The Qprop noble-gas runs (Qprop) as a validation record: the importance-stratified 3D c lies in the node band,
    the argon energy matches the native FE-DVR, and the native diagnostic of the velocity-gauge artefact is stored with
    it."""
    from ultrafastq.benchmarks import evidence_class, run_validation_suite
    from ultrafastq.benchmarks.long_runs import set_checks
    names = {r.check for r in set_checks("qprop_noble_gases")}
    suite = run_validation_suite(keys=["tdse3d_clamp_factor", "tdse3d_saturation"])
    res = {r.check: r for r in suite["results"] if r.check in names}
    assert len(res) == 6 and all(r.passed for r in res.values())
    beside = {r.check: r for r in suite["limits"] if r.check in names}      # values without a node certificate: limits
    assert set(beside) == {"importance_stratified_c_lies_in_the_node_band", "the_3d_extension_is_largest_at_the_lowest_mean"}
    assert abs(beside["importance_stratified_c_lies_in_the_node_band"].computed - 1.272) < 1e-3
    # The converged Tong-Lin levels against the measured ionization potentials (a reported number)
    lv = res["tong_lin_levels_against_the_measured_ionization_potentials"]
    assert evidence_class(lv) == "MP" and 1e-4 < lv.computed <= 1.5e-3
    assert res["argon_energy_matches_the_native_fedvr"].computed < 2e-4
    assert evidence_class(res["argon_ppt_p_saturates_below_the_3d_atom"]) == "IC"
    assert evidence_class(res["the_velocity_gauge_artefact_is_reproduced_natively"]) == "MI"
