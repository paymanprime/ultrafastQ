# SPDX-License-Identifier: MIT
""""""
import math

import numpy as np
import pytest


# ------------------------------------------------------------------------------------------------- batched runs
def test_fast_velocity_kernel_is_bit_identical():
    from ultrafastq.tdse3d.grid import RadialGrid
    from ultrafastq.tdse3d.propagate import HAVE_NUMBA_VELOCITY, VelocityPairs, coupling_coefficients
    if not HAVE_NUMBA_VELOCITY:
        pytest.skip("numba")
    g = RadialGrid(0.1, 20.0)
    lv = np.arange(0, 9)
    c = coupling_coefficients(9, 0)[:8]
    rng = np.random.default_rng(1)
    phi0 = (rng.normal(size=(lv.size, g.n)) + 1j * rng.normal(size=(lv.size, g.n))) * np.exp(-g.r / 5)[None, :]
    vp = VelocityPairs(g, lv, c)
    a, b, ref = phi0.copy(), phi0.copy(), phi0.copy()
    for k in range(6):
        vp.step(a, 0.2 + 0.05 * k, 0.05, backend="numba")
        vp.step(b, 0.2 + 0.05 * k, 0.05, backend="numba-reference")
        vp.step(ref, 0.2 + 0.05 * k, 0.05, backend="numpy")
    assert np.array_equal(a, b)
    assert np.abs(a - ref).max() < 1e-13 * np.abs(ref).max()


def test_xp_batch_matches_the_numba_batch():
    from ultrafastq.tdse3d.batch import run_batch
    from ultrafastq.tdse3d.pulses import LibraryPulse
    from ultrafastq.tdse3d.solver import TDSE3D
    from ultrafastq.tdse3d.xp_batch import array_namespace, run_batch_xp
    sb = TDSE3D(l_max=4, dr=0.25, r_abs=20.0, width=10.0, n_bound=2, l_bound=1)
    pulses = [LibraryPulse(E0, 0.114, 1) for E0 in (0.04, 0.08)]
    a = run_batch(sb, pulses, dt=0.05, pts_per_cycle=20)
    b = run_batch_xp(sb, pulses, dt=0.05, pts_per_cycle=20)
    for x, y in zip(a, b):
        assert np.abs(x["dipole"] - y["dipole"]).max() < 1e-12 * np.abs(x["dipole"]).max()
    assert b[0]["pcr_residual"] < 1e-13 and b[0]["backend"] == "xp:numpy"
    assert array_namespace(None) is np
    with pytest.raises(ValueError):
        array_namespace("tensorflow")


def test_cyclic_reduction_refuses_a_matrix_it_cannot_solve():
    from ultrafastq.tdse3d.xp_batch import PCRSolver
    n = 64
    lo, di, up = np.full((1, n), 1.0), np.zeros((1, n)), np.full((1, n), 1.0)      # zero pivots: nonsingular, not reducible
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="cyclic reduction"):
        PCRSolver(lo, di, up)
    rng = np.random.default_rng(0)
    di = 4 + rng.random((3, n)) + 1j * rng.random((3, n))
    s = PCRSolver(-np.ones((3, n)), di, -np.ones((3, n)) * 0.5)
    d = rng.normal(size=(2, 3, n)) + 0j
    x = s.solve(d)
    r = di * x
    r[..., 1:] += -1.0 * x[..., :-1]
    r[..., :-1] += -0.5 * x[..., 1:]
    assert np.abs(r - d).max() < 1e-13


# ------------------------------------------------------------------------------------------------- irECS
def test_two_colour_vector_pulse():
    from ultrafastq.tdse3d.polarized import TwoColourVectorPulse
    from ultrafastq.tdse3d.pulses import TwoColourPulse
    t = np.linspace(0, 2 * np.pi * 4 / 0.057, 777)
    par = TwoColourVectorPulse(0.05, 0.057, 4, ratio=0.3, phase=0.7, angle=0.0, flat=1.0, axis="z")
    ref = TwoColourPulse(0.05, 0.057, 4, eps=0.3, phi=0.7, ramp_cycles=1.0).field(t)
    assert np.abs(par.field_vector(t)[:, 2] - ref).max() < 1e-15 and np.abs(par.field(t) - ref).max() < 1e-15
    orth = TwoColourVectorPulse(0.05, 0.057, 4, ratio=0.5, angle=0.5 * np.pi, flat=1.0)
    F = orth.field_vector(t)
    a, b = orth.components(t)
    assert np.allclose(F[:, 0], a) and np.allclose(F[:, 1], b, atol=1e-16) and not np.any(F[:, 2])
    with pytest.raises(ValueError):
        orth.field(t)
    with pytest.raises(ValueError):
        TwoColourVectorPulse(0.05, 0.057, 4, angle=0.3, axis="z")


# ------------------------------------------------------------------------------------------------- polarized fields
def test_bsv_moments_peaks_and_electron_statistics():
    from ultrafastq.strong_field.photoelectron_spectra import (
        ati_peak_yields,
        bsv_moment_ratio,
        electron_number_statistics,
    )
    assert [round(bsv_moment_ratio(n), 12) for n in (1, 2, 3, 4)] == [1.0, 3.0, 15.0, 105.0]
    assert abs(bsv_moment_ratio(2, n_modes=1e8) - 1.0) < 1e-6
    w, Ip = 0.3, 0.5
    en = np.linspace(0.0, 1.5, 3001)
    f = sum(a * np.exp(-((en - (n * w - Ip)) / 0.01) ** 2) for n, a in ((2, 1.0), (3, 0.1)))
    Y = ati_peak_yields(en, f, w, Ip, (2, 3))
    assert np.allclose(Y, [math.sqrt(math.pi) * 0.01, 0.1 * math.sqrt(math.pi) * 0.01], rtol=1e-6)
    st = electron_number_statistics([0.01], [1.0], 100)                     # one shot: binomial
    assert abs(st["mean"] - 1.0) < 1e-12 and abs(st["variance"] - 0.99) < 1e-12 and abs(st["g2"] - 0.99) < 1e-12
    st2 = electron_number_statistics([0.0, 0.02], [0.5, 0.5], 10 ** 6)      # a two-point mixture
    assert abs(st2["moment_ratio"] - 2.0) < 1e-12 and abs(sum(st2["distribution"]) - 1) < 1e-9


# ------------------------------------------------------------------------------- waveform estimators
@pytest.mark.parametrize("statistics", ["degenerate", "twin_beam"])
def test_waveform_estimators_shapes_and_mean_energy(statistics):
    from ultrafastq.ensembles.estimators import sample_waveform_coefficients
    w = np.array([0.5, 0.3, 0.2])
    for m in ("plain", "energy-stratified", "importance", "stratified-importance", "qmc", "qmc-importance"):
        c, wt = sample_waveform_coefficients(4096, 3, m, rng=np.random.default_rng(3), kappa=2.0, mode_weights=w,
                                             statistics=statistics)
        assert c.shape == (4096, 3) and np.iscomplexobj(c) == (statistics == "twin_beam")
        X = np.sum(np.abs(c) ** 2, axis=1)
        assert abs(np.sum(wt * X) - 1.0) < 0.06                               # <X> = 1
        assert np.allclose(np.sum(wt[:, None] * np.abs(c) ** 2, axis=0), w, atol=0.05)
    with pytest.raises(ValueError):
        sample_waveform_coefficients(8, 3, "importance", kappa=0.5)
    with pytest.raises(ValueError):
        sample_waveform_coefficients(8, 3, "plain", statistics="thermal")


# -------------------------------------------------------------------------------------------------
def test_log_gaussian_process_integral_is_lognormal():
    from ultrafastq.uq.emulators import GaussianProcess, Input, _tensor_quadrature, latin_hypercube
    ins = [Input("normal", 0.0, 0.3, "x"), Input("periodic", 0.0, 2 * np.pi, "phi")]
    f = lambda X: np.exp(1.0 + 2.0 * X[:, 0] + 0.3 * np.cos(X[:, 1]))     # noqa: E731
    X = latin_hypercube(ins, 24, np.random.default_rng(2))
    gp = GaussianProcess(ins, seed=0, transform="log").fit(X, f(X))
    nodes, weights = _tensor_quadrature(ins, [16, 24])
    v, e = gp.integral(nodes, weights)
    truth = float(f(nodes) @ weights)
    assert abs(v - truth) < 3 * e + 1e-3 * truth
    m, C = gp.predict(nodes, return_cov=True)                              # the closed form against sampling
    rng = np.random.default_rng(0)
    Lc = np.linalg.cholesky(C + 1e-12 * np.eye(C.shape[0]) * np.max(np.diag(C)))
    draws = np.exp(m[None, :] + (Lc @ rng.normal(size=(C.shape[0], 20000))).T) @ weights
    assert abs(draws.mean() - v) < 5 * draws.std() / math.sqrt(20000) and abs(draws.std() / e - 1) < 0.05
    with pytest.raises(ValueError):
        GaussianProcess(ins, transform="log").fit(X, -f(X))
    assert gp.loo_scale >= 1.0


# -------------------------------------------------------------------------------------------------
def test_vector_tdcis_reduces_to_the_m_conserving_tdcis_and_bell_measures():
    from ultrafastq.manybody.hartree_fock import CentralPotentialReference
    from ultrafastq.manybody.tdcis import TDCIS
    from ultrafastq.manybody.tdcis_vector import VectorTDCIS, ion_spin_entanglement
    from ultrafastq.tdse3d.fedvr import FEDVRGrid
    from ultrafastq.tdse3d.polarized import PolarizedPulse
    from ultrafastq.tdse3d.potentials import Coulomb
    from ultrafastq.tdse3d.pulses import LibraryPulse
    ref = CentralPotentialReference(Coulomb(1.0), FEDVRGrid(np.arange(0, 20.0 + 1e-9, 2.0), 8))
    p = LibraryPulse(0.05, 0.5, 1.0)
    ts = np.linspace(0.0, p.tau, 41)
    lin = TDCIS(ref, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=2, e_cut=20.0)
    dl = lin.run(p, ts)["dipole"]
    vt = VectorTDCIS(ref, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", l_max=2, e_cut=20.0)
    dz = vt.run(None, ts, field=lambda x: (0.0, 0.0, float(p.field(np.array([x]))[0])))["dipole"]
    assert np.abs(dz[:, 2] - dl).max() < 1e-12 and np.abs(dz[:, :2]).max() < 1e-14
    rp = vt.run(PolarizedPulse(0.05, 0.5, 1.0, eps=1.0, helicity=1), ts)["dipole"]
    rm = vt.run(PolarizedPulse(0.05, 0.5, 1.0, eps=1.0, helicity=-1), ts)["dipole"]
    assert np.abs(rp[:, 0] - rm[:, 0]).max() < 1e-13 and np.abs(rp[:, 1] + rm[:, 1]).max() < 1e-13
    assert np.abs(rp[:, 1]).max() > 1e-3
    bell = np.zeros(4, complex)
    bell[0] = bell[3] = 1 / math.sqrt(2)                                     # (hole a, up) + (hole b, down)
    ent = ion_spin_entanglement(np.outer(bell, bell.conj()), 2)
    assert abs(ent["negativity"] - 0.5) < 1e-12 and abs(ent["chsh_max"] - 2 * math.sqrt(2)) < 1e-12
    prod = np.kron(np.diag([0.7, 0.3]), np.diag([0.6, 0.4])).astype(complex)
    ent2 = ion_spin_entanglement(prod, 2)
    assert ent2["negativity"] < 1e-14 and ent2["chsh_max"] <= 2.0 + 1e-12


# ------------------------------------------------------------------------------------ the mode chain
def test_chain_mapping_and_mps_helpers():
    from ultrafastq.qedhhg.mode_chain import chain_mapping
    from ultrafastq.tensornet.mps import apply_local_sum, correlation_matrix, mps_from_dense
    w = 0.057 * np.arange(3, 35, 2)
    c = 0.015 * np.sqrt(w / 2)
    ch = chain_mapping(w, c)
    Q = ch["Q"]
    assert ch["residual"] < 1e-12 and np.abs(Q.T @ Q - np.eye(w.size)).max() < 1e-12
    assert np.allclose(Q.T @ c, np.eye(w.size)[0] * np.linalg.norm(c), atol=1e-14)
    rng = np.random.default_rng(4)
    dims = [3, 2, 3]
    v = rng.normal(size=18) + 1j * rng.normal(size=18)
    m = mps_from_dense(v, dims)
    a3 = np.diag(np.sqrt(np.arange(1, 3)), 1).astype(complex)
    a2 = np.diag([1.0], 1).astype(complex)
    psi = v.reshape(dims)
    out = apply_local_sum(m, {0: a3, 1: 0.5 * a2}).to_dense()
    ref = np.einsum("st,tbc->sbc", a3, psi) + 0.5 * np.einsum("st,atc->asc", a2, psi)
    assert np.abs(out - ref.reshape(-1)).max() < 1e-14
    C = correlation_matrix(m, [a3.conj().T, a2.conj().T], [a3, a2], [0, 1])
    exp01 = np.vdot(v, np.einsum("st,tbc->sbc", a3.conj().T, np.einsum("st,atc->asc", a2, psi)).reshape(-1)) / np.vdot(v, v)
    assert abs(C[0, 1] - exp01) < 1e-14


def test_mode_chain_mps_equals_the_dense_chain_and_per_site_cutoffs():
    from ultrafastq.qedhhg.atoms import ElectronGrid, ModelAtom
    from ultrafastq.qedhhg.mode_chain import MultimodeQEDChain
    atom = ModelAtom(ElectronGrid(40.0, 0.5), absorber_width=0.0)
    mc = MultimodeQEDChain(atom, orders=(3, 5), fock_cutoff=2, n_electron_states=12, cycles=0.5)
    n = int(round(mc.duration() / 0.1))
    r = mc.propagate(dt=0.1, max_bond=None, correlations=True)
    d = mc.dense_chain(n_steps=n)
    assert np.abs(r["photon_numbers"] / d["photon_numbers"] - 1).max() < 1e-7
    mc2 = MultimodeQEDChain(atom, orders=(3, 5), fock_cutoff=(2, 2), n_electron_states=12, cycles=0.5)
    r2 = mc2.propagate(dt=0.1, max_bond=None, correlations=True)
    assert np.array_equal(r["photon_numbers"], r2["photon_numbers"])
    assert np.allclose(r["correlations"]["G"], r2["correlations"]["G"], rtol=1e-12, atol=0)
    assert mc2.cutoffs() == [2, 2] and MultimodeQEDChain(atom, orders=(3, 5, 7), fock_cutoff=(4, 2)).cutoffs() == [4, 2, 2]


# ------------------------------------------------------------------------------------------------- the QED fix
def test_qed_ground_states_are_stationary():
    from ultrafastq.qedhhg.atoms import ElectronGrid, ModelAtom
    atom = ModelAtom(ElectronGrid(40.0, 0.4))
    for kin, nself in (("spectral", 1), ("spectral", 2), ("finite_difference", 2)):
        gs = atom.ground_state(kinetic=kin, self_energy_modes=nself)
        T = atom.spectral_kinetic_matrix() if kin == "spectral" else np.asarray(atom.grid.laplacian_matrix().todense())
        V = atom.static_potential() + 0.5 * (nself - 1) * atom.coupling ** 2 * atom.grid.x ** 2
        Hpsi = T @ gs["psi"] + V * gs["psi"]
        assert np.abs(Hpsi - gs["energy"] * gs["psi"]).max() < 1e-9 * np.abs(gs["psi"]).max()
    old = atom.ground_state()
    new = atom.ground_state(kinetic="spectral", self_energy_modes=2)
    assert 1 - abs(np.sum(np.conj(old["psi"]) * new["psi"]) * atom.grid.spacing) ** 2 > 1e-6    # not the same state
    with pytest.raises(ValueError):
        atom.ground_state(kinetic="pseudo")


def test_two_mode_engine_radiates_nothing_without_a_drive():
    from ultrafastq.qedhhg.atoms import ElectronGrid, ModelAtom
    from ultrafastq.qedhhg.harmonic_modes import HarmonicModeQED
    # two cycles: the coupling's sin^2 switching is then adiabatic for both modes (one cycle creates pairs, ~1e-11)
    q = HarmonicModeQED(ModelAtom(ElectronGrid(80.0, 0.4)), orders=(3, 5), fock_cutoff=2, cycles=2.0, dt=0.05,
                        intensity_w_cm2=1e8)
    P = np.abs(q.propagate()["photon_state"]) ** 2
    nn = np.arange(3)
    assert float(np.sum(P * nn[None, :])) < 1e-15 and float(np.sum(P * nn[:, None])) < 1e-15   # 3e-10 and 1e-13 from the finite-difference ground state


# ------------------------------------------------------------------------------------------------- Maxwell-Bloch, coupling x 64
def test_maxwell_bloch_common_noise_paths():
    from ultrafastq.propagation import maxwell_bloch as MB
    tau = np.linspace(0.0, 2.0, 21)
    med = MB.MaxwellBlochMedium(atoms=200.0, gamma=64 * 8.0 / 8000.0, gamma_u=1.0, gamma_l=5.0, n_slices=40)
    a = MB.simulate(med, tau, 20, variant="hermitian", seed=7, substeps=29)
    b = MB.simulate(med, tau, 20, variant="hermitian", seed=7, substeps=29, brownian_steps=29)
    assert np.array_equal(a["flux"], b["flux"])                        # one increment per step: the default draws
    with pytest.raises(ValueError):
        MB.simulate(med, tau, 4, variant="hermitian", seed=7, substeps=29, brownian_steps=50)
    ph = [MB.simulate(med, tau, 40, variant="hermitian", seed=7, substeps=s, brownian_steps=232)["photons"] for s in (58, 116, 232)]
    assert all(np.all(np.isfinite(p)) for p in ph)
    d1, d2 = np.sqrt(np.mean((ph[1] - ph[0]) ** 2)), np.sqrt(np.mean((ph[2] - ph[1]) ** 2))
    assert d2 < 0.5 * d1                                               # one path per trajectory: the step error shrinks
