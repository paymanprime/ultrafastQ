"""Second-quantized HHG: de-la-Peña et al., J. Chem. Theory Comput. 21, 283 (2025) and arXiv:2512.03987."""
import numpy as np

from ultrafastq.qedhhg import (
    ElectronGrid,
    HarmonicModeQED,
    ModelAtom,
    SingleModeQED,
    cauchy_schwarz_violation,
    cavity_length,
    dipole_spectrum,
    duration_jctc,
    duration_letter,
    effective_coupling,
    entanglement_entropy,
    envelope_jctc,
    envelope_letter,
    field_from_intensity,
    focal_average,
    focal_weights,
    harmonic_yield,
    intensity_from_field,
    keldysh_parameter,
    log_intensity_grid,
    photon_observables,
    quiver_length,
    squeezed_coherent_wavefunction,
    squeezed_correlation,
    squeezed_fock_mean,
    squeezed_moments,
    wigner_samples,
)

W = 0.057


def test_atoms_and_envelopes():
    for pot, ip in (("neon", 0.7925), ("helium", 0.9037)):
        a = ModelAtom(ElectronGrid(200.0, 0.3), potential=pot, coupling=0.0)
        assert abs(a.ground_state()["ionization_potential"] - ip) < 3e-3
    assert abs(cavity_length(0.015) * 0.0529177e-3 - 6.0) < 0.2
    assert abs(effective_coupling(W) - 0.032) < 0.002
    for env, dur, cyc in ((envelope_jctc, duration_jctc, 9.0), (envelope_letter, duration_letter, 8.0)):
        t = np.linspace(0, dur(W), 3001)
        f = env(t, W)
        assert abs(dur(W) * W / (2 * np.pi) - cyc) < 1e-9
        assert f.max() <= 1 + 1e-12 and f[0] < 1e-12 and f[-1] < 1e-12 and f.max() > 0.999
    assert abs(quiver_length(0.053, W) - 0.053 / W**2) < 1e-12
    assert abs(keldysh_parameter(0.053, W) - 1.354) < 0.01


def test_squeezed_state_representations():
    for xi in (-0.5, 0.0, 0.5):
        m = squeezed_moments(3.0, xi)
        assert abs(squeezed_fock_mean(3.0, xi) - m["mean_photons"]) < 1e-9
        y = np.linspace(-40, 40, 8001)
        p = np.abs(squeezed_coherent_wavefunction(y, 3.0, xi, W)) ** 2
        p = p / np.trapezoid(p, y)
        mean = np.trapezoid(y * p, y)
        var = np.trapezoid((y - mean) ** 2 * p, y)
        assert abs(mean - np.sqrt(2 / W) * 3.0) < 1e-4 * np.sqrt(2 / W) * 3.0
        assert abs(var * W / 2 - m["var_amplitude"]) < 1e-3 * m["var_amplitude"]
        al = wigner_samples(3.0, xi, 60000, np.random.default_rng(2))
        assert abs(np.var(al.real) / m["var_amplitude"] - 1) < 0.05
    assert abs(squeezed_correlation(2, 4.0, 0.0) - 1) < 1e-9
    assert squeezed_correlation(2, 4.0, 0.5) > 1 > squeezed_correlation(2, 4.0, -0.5)


def test_single_mode_engine():
    lam = 0.053 / (np.sqrt(2 * W) * 4.0)
    atom = ModelAtom(ElectronGrid(50.0, 0.5), coupling=lam, absorber_width=10.0)
    q = SingleModeQED(atom, omega=W, alpha0=4.0, dt=0.15, cycles=1.0)
    assert abs(q.field_amplitude - 0.053) < 1e-12
    ph = q.photon_grid()
    assert ph["nyquist"] > 2 * ph["p_max"] and ph["n"] >= 64
    r = q.propagate(keep_state=True)
    sc = q.semiclassical_dipole()
    assert abs(r["norm"] - 1) < 5e-3
    assert np.max(np.abs(r["dipole"] - sc["dipole"])) < 0.1 * np.max(np.abs(sc["dipole"]))
    ent = entanglement_entropy(r["state"], atom.grid.spacing, ph["dy"])
    assert 0 <= ent["entropy"] < 0.1 and ent["schmidt_number"] >= 1 - 1e-9
    sp = dipole_spectrum(r["t"], r["dipole"], r["envelope"])
    assert harmonic_yield(sp, 1, W) > harmonic_yield(sp, 5, W) > 0
    m = q.mtef_dipole(n_trajectories=6, seed=0)
    assert m["dipole"].shape == r["dipole"].shape and np.all(np.isfinite(m["dipole"]))


def test_photon_observables_and_focal_average():
    state = np.zeros((3, 3), complex)
    state[0, 0], state[2, 0], state[0, 2], state[1, 1] = 1.0, 0.2, 0.3, 0.4
    state = state / np.linalg.norm(state)
    o = photon_observables(state)
    n = np.abs(state) ** 2
    assert abs(o["n1"] - (2 * n[2, 0] + n[1, 1])) < 1e-12
    assert abs(o["aa1"] - 2 * n[2, 0]) < 1e-12 and abs(o["cross"] - n[1, 1]) < 1e-12
    assert abs(o["R"] - o["cross"] ** 2 / (o["aa1"] * o["aa2"])) < 1e-12
    assert cauchy_schwarz_violation({"R": 1.5}) and not cauchy_schwarz_violation({"R": 0.5})
    grid = log_intensity_grid(2e14, 0.32e14, 5)
    w = focal_weights(grid)
    assert abs(w.sum() - 1) < 1e-12 and np.allclose(w * grid, (w * grid)[0])
    av = focal_average([photon_observables(state)] * 5, grid)
    assert abs(av["R"] - o["R"]) < 1e-9
    assert abs(intensity_from_field(field_from_intensity(1e14)) - 1e14) < 1.0


def test_harmonic_mode_engine():
    atom = ModelAtom(ElectronGrid(40.0, 0.4), coupling=0.05, absorber_width=8.0)
    q = HarmonicModeQED(atom, omega=W, orders=(3, 5), intensity_w_cm2=1e14, fock_cutoff=2, dt=0.1, cycles=1.0)
    assert np.allclose(q.mode_couplings(), q.coupling * np.sqrt(q.mode_frequencies() / 2))
    assert np.allclose(q.mode_couplings(), np.sqrt(4 * np.pi * q.mode_frequencies() / cavity_length(q.coupling)))
    r = q.propagate(order=4)
    o = photon_observables(r["photon_state"])
    assert abs(r["norm"] - 1) < 1e-2 and 0 < r["ground_state_weight"] <= 1
    assert o["n1"] > 0 and o["n2"] > 0 and o["g2_12"] > 1


def test_jaynes_cummings_model():
    from ultrafastq.qedhhg import (
        JaynesCummingsHHG,
        coherent_amplitude,
        joint_observables,
        mode_density_matrix,
        mode_observables,
    )
    jc = JaynesCummingsHHG(resonance_order=5.0, rabi=0.2, mode_orders=(3, 5), mode_couplings=(1e-3, 1e-3),
                           fock_cutoff=3, n_cycles=4.0)
    assert abs(jc.omega_l - 0.2) < 1e-12 and jc.operators()["dim"] == 2 * 4 * 4
    r = jc.propagate(dt=2 * np.pi / 40)
    assert abs(r["norm"] - 1) < 1e-8 and r["shape"] == (2, 4, 4)
    sc = jc.semiclassical_dipole(dt=2 * np.pi / 40)
    m3 = mode_observables(mode_density_matrix(r["state"], r["shape"], 0))
    al = coherent_amplitude(sc["t"], sc["dipole"], 3, 1e-3, jc.omega_l)
    assert abs(abs(m3["mean_field"]) / abs(al) - 1) < 0.02
    assert m3["n"] >= m3["coherent_photons"] - 1e-18 and m3["incoherent_photons"] >= -1e-18
    jo = joint_observables(r["state"], r["shape"])
    assert jo["n1"] > 0 and jo["R"] > 0 and jo["atom_light_entropy"] >= 0
    gaps = jc.stark_shifted_gap(np.array([0.0, 0.02]))
    assert abs(gaps[0] - jc.omega_eg) < 1e-9
    assert abs(gaps[1] / jc.perturbative_gap(np.array([0.02]))[0] - 1) < 1e-5
    rf = JaynesCummingsHHG(resonance_order=4.8, rabi=0.35).resonance_fields(orders=(5,), n_scan=61, field_max=0.4)
    assert len(rf["resonances"][5]) == 1 and abs(rf["resonances"][5][0] - 0.203) < 0.01
