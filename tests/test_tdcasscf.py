# SPDX-License-Identifier: MIT
"""TD-CASSCF of an active pair (manybody.tdcasscf)."""
import numpy as np
import pytest

from ultrafastq.manybody import TDCIS, hartree_fock
from ultrafastq.manybody.tdcasscf import (
    HELIUM_EXACT,
    TDCASSCF,
    PartialWaveSpace,
    cis_singles_matrix,
    frozen_singles_run,
    hydrogenic_slater_check,
    tdhf_pair,
)


class _Pulse:
    def __init__(self, E0=0.02, w=0.3, T=20.0):
        self.E0, self.w, self.T = E0, w, T

    def field(self, t):
        t = np.asarray(t, float)
        return np.where((t > 0) & (t < self.T), self.E0 * np.sin(np.pi * t / self.T) ** 2 * np.sin(self.w * t), 0.0)


@pytest.fixture(scope="module")
def helium():
    return hartree_fock("He", r_max=20.0)


def test_pair_integrals_are_the_hydrogenic_slater_integrals():
    out = hydrogenic_slater_check(2.0, r_max=30.0, L=2)
    for key in ("F0_1s1s", "F0_1s2s", "G0_1s2s"):
        assert out[key] == pytest.approx(out[key + "_exact"], rel=1e-10)
    for m in ("+0", "+1", "-1"):
        assert out[f"F0_1s2p{m}"] == pytest.approx(out["F0_1s2p_exact"], rel=1e-10)
        assert out[f"K_1s2p{m}"] == pytest.approx(out["K_1s2p_exact"], rel=1e-10)


def test_p_shell_multipoles_with_two_units_of_m(helium):
    """J and K among the 2p_m of a hydrogenic ion (charge 2): F0 = 93Z/512, F2 = 45Z/512 enter with the Gaunt
    weights of m; K(2p+1, 2p-1) needs the potentials of mu = -2."""
    from ultrafastq.manybody.hartree_fock import atomic_grid
    from ultrafastq.manybody.tdcasscf import _BareNucleus
    Z = 2.0
    sp = PartialWaveSpace(_BareNucleus(Z, atomic_grid(Z, 40.0)), 2)
    p = np.zeros((3, sp.N))
    p[1] = sp._eig[1][1][:, 0]
    F0, F2 = 93 * Z / 512, 45 * Z / 512

    def J(ma, mb):
        V, mu = sp.pair_potential(p, ma, p, ma)
        return float(np.real(sp.inner(p, sp.apply_pair(V, mu, p, mb))))

    def K(ma, mb):
        V, mu = sp.pair_potential(p, ma, p, mb)
        return float(np.real(sp.inner(p, sp.apply_pair(V, mu, p, ma))))
    assert J(0, 0) == pytest.approx(F0 + 4 * F2 / 25, rel=1e-9)
    assert J(1, 1) == pytest.approx(F0 + F2 / 25, rel=1e-9)
    assert J(1, -1) == pytest.approx(F0 + F2 / 25, rel=1e-9)
    assert J(0, 1) == pytest.approx(F0 - 2 * F2 / 25, rel=1e-9)
    assert K(1, -1) == pytest.approx(6 * F2 / 25, rel=1e-9)
    assert K(0, 1) == pytest.approx(3 * F2 / 25, rel=1e-9)


def test_one_orbital_is_hartree_fock_and_correlation_is_variational(helium):
    sp = PartialWaveSpace(helium, 2)
    e1 = TDCASSCF(sp, (0,)).ground_state().info["energy"]
    assert e1 == pytest.approx(helium.total_energy, abs=1e-9)
    s2 = TDCASSCF(sp, (0, 0)).ground_state()
    s5 = TDCASSCF(sp, (0, 0, 0, 1, -1)).ground_state()
    assert HELIUM_EXACT < s5.info["energy"] < s2.info["energy"] < e1
    occ = s5.info["occupations"]
    assert np.sum(occ) == pytest.approx(2.0, abs=1e-12)
    # the 2p natural orbital is a p shell: equal occupations of m = 0 and m = +-1
    assert np.ptp(np.sort(occ)[:3]) < 1e-8
    # orthonormal; 2p+1 and 2p-1 have the same radial coefficients and are orthogonal through m (the defect read 1)
    assert TDCASSCF(sp, (0, 0, 0, 1, -1)).orthonormality_defect(s5.orbitals) < 1e-12


def test_frozen_singles_are_tdcis(helium):
    L = 2
    cis = TDCIS(helium, [(1, 0)], l_max=L, e_cut=3.0, coupling="full")
    sp = PartialWaveSpace(helium, L)
    phi0 = np.zeros((L + 1, sp.N))
    phi0[0] = cis.occ_vec[(1, 0)]
    virt = []
    for l in range(L + 1):
        for j in range(cis.U[l].shape[1]):
            f = np.zeros((L + 1, sp.N))
            f[l] = cis.U[l][:, j]
            virt.append(f)
    B = cis_singles_matrix(sp, phi0, np.array(virt))
    H = cis.hamiltonian_matrix()
    Fnorm = max(np.max(np.abs(np.linalg.eigvalsh(helium.fock_matrix(l)))) for l in range(L + 1))
    off = B["A"] - H
    np.fill_diagonal(off, 0.0)
    assert np.max(np.abs(off)) < 1e-16 * Fnorm                        # round-off of the graded grid's eigenproblem
    # TDCIS's diagonal holds LAPACK's eigenvalues; with their Rayleigh quotients the diagonals agree too
    e0 = float(cis.occ_vec[(1, 0)] @ helium.fock_matrix(0) @ cis.occ_vec[(1, 0)])
    rq = np.concatenate([np.einsum("ij,ij->j", cis.U[l], helium.fock_matrix(l) @ cis.U[l]) - e0 for l in range(L + 1)])
    assert np.max(np.abs(np.diag(B["A"]) - (np.diag(H) - cis.diag[1:] + rq))) < 1e-9
    assert np.max(np.abs(np.diag(B["A"]) - np.diag(H))) < 1e-7
    assert np.max(np.abs(B["couple"])) < 1e-8                         # Brillouin (to the SCF convergence)
    dim = cis.dim
    Zt = np.array([cis.apply(np.eye(dim, dtype=complex)[k][None, :], 0.0, 1.0)[0] for k in range(dim)]).T
    assert np.max(np.abs(B["Z"] - Zt[1:, 1:])) < 1e-12
    assert np.max(np.abs(B["Z0"] - Zt[1:, 0])) < 1e-12
    assert B["E0"] == pytest.approx(helium.total_energy, abs=1e-10)
    t = np.arange(0.0, 24.0 + 1e-9, 0.2)
    d1 = cis.run(_Pulse(), t)["dipole"]
    d2 = frozen_singles_run(B, _Pulse(), t)["dipole"]
    assert np.max(np.abs(d1 - d2)) < 1e-7 * np.max(np.abs(d1)) + 1e-10


def test_frozen_core_singles_are_tdcis_of_the_valence_hole():
    be = hartree_fock("Be", r_max=25.0)
    L = 1
    cis = TDCIS(be, [(2, 0)], l_max=L, e_cut=2.0, coupling="full")
    sp = PartialWaveSpace(be, L, core=[(1, 0)])
    phi0 = np.zeros((L + 1, sp.N))
    phi0[0] = cis.occ_vec[(2, 0)]
    virt = []
    for l in range(L + 1):
        for j in range(cis.U[l].shape[1]):
            f = np.zeros((L + 1, sp.N))
            f[l] = cis.U[l][:, j]
            virt.append(f)
    B = cis_singles_matrix(sp, phi0, np.array(virt))
    H = cis.hamiltonian_matrix()
    Fnorm = max(np.max(np.abs(np.linalg.eigvalsh(be.fock_matrix(l)))) for l in range(L + 1))
    off = B["A"] - H
    np.fill_diagonal(off, 0.0)
    assert np.max(np.abs(off)) < 1e-16 * Fnorm
    assert np.max(np.abs(np.diag(B["A"]) - np.diag(H))) < 1e-6
    assert B["E0"] == pytest.approx(be.total_energy, abs=1e-9)        # frozen core + pair = Hartree-Fock


def test_one_orbital_dynamics_is_tdhf_and_the_scheme_is_fourth_order(helium):
    sp = PartialWaveSpace(helium, 2)
    eng = TDCASSCF(sp, (0,))
    st = eng.ground_state()
    t = np.arange(0.0, 24.0 + 1e-9, 0.4)
    ref = tdhf_pair(sp, st.orbitals[0], _Pulse(), t, steps=16)["dipole"]
    errs, diffs = [], []
    for steps in (2, 4):
        d = eng.propagate(st, _Pulse(), t, steps=steps)["dipole"]
        h = tdhf_pair(sp, st.orbitals[0], _Pulse(), t, steps=steps)["dipole"]
        errs.append(np.max(np.abs(d - ref)))
        diffs.append(np.max(np.abs(d - h)))
    assert errs[1] < errs[0] / 10.0                                    # fourth order: 1/16 per halving
    assert diffs[1] < diffs[0] / 10.0 and diffs[1] < 1e-4 * np.max(np.abs(ref))   # the two limits meet as dt -> 0


def test_absorber_takes_norm_only(helium):
    sp = PartialWaveSpace(helium, 1, cap=(12.0, 0.05, 2))
    eng = TDCASSCF(sp, (0, 0))
    st = eng.ground_state()
    out = eng.propagate(st, _Pulse(E0=0.3, w=0.8, T=12.0), np.arange(0.0, 20.0 + 1e-9, 0.25), steps=5)
    n = out["norm"]
    assert n[0] == pytest.approx(1.0, abs=1e-12)
    assert np.max(np.diff(n)) < 1e-7 and n[-1] < 0.99                 # only the scheme's error can raise it
    assert np.max(out["defect"]) < 1e-6


def test_norm_balance_keeps_the_norm_below_one(helium):
    """The scheme's local error in the orbitals' overlap, turned into norm by the Lowdin step that keeps Psi, raised the
    norm above 1 (here by 7e-6 before the absorber acts; helium's CAS(2,5) by 7e-5 on the cluster, more than the
    absorber took).  The balance closes d<Psi|Psi>/dt = -2 <W> after every step: the norm never rises, 1 - norm is the
    absorbed norm, nearer the finer step's than the scheme's own norm was, and the dipole moves within the step
    error."""
    sp = PartialWaveSpace(helium, 1, cap=(12.0, 0.05, 2))
    eng = TDCASSCF(sp, (0, 0))
    st = eng.ground_state()
    p, t = _Pulse(E0=0.3, w=0.8, T=12.0), np.arange(0.0, 16.0 + 1e-9, 0.25)
    old = eng.propagate(st, p, t, steps=2, norm_balance=False)
    fine = eng.propagate(st, p, t, steps=4, norm_balance=False)
    new = eng.propagate(st, p, t, steps=2)
    assert np.max(old["norm"]) > 1 + 1e-6                                 # the overshoot without the norm balance
    assert np.max(np.abs(old["norm"] + old["absorbed"] - old["norm_drift"] - 1)) < 1e-13   # the drift it carried
    n, A = new["norm"], new["absorbed"]
    assert np.max(n) <= 1 + 1e-10 and np.max(np.diff(n)) <= 1e-14
    assert np.min(np.diff(A)) >= 0 and A[-1] > 1e-3 and np.max(np.abs(n + A - 1)) < 1e-13
    assert abs(A[-1] - fine["absorbed"][-1]) < 0.5 * abs(1 - old["norm"][-1] - fine["absorbed"][-1])
    assert np.max(np.abs(new["dipole"] - old["dipole"])) < np.max(np.abs(old["dipole"] - fine["dipole"]))


def test_checkpoint_and_restart_continue_the_run_to_the_last_bit(helium, tmp_path):
    sp = PartialWaveSpace(helium, 1, cap=(12.0, 0.05, 2))
    eng = TDCASSCF(sp, (0, 0))
    st = eng.ground_state()
    p, t = _Pulse(E0=0.3, w=0.8, T=12.0), np.arange(0.0, 6.5 + 1e-9, 0.25)
    kw = dict(steps=1, observe_every=4)
    ref = eng.propagate(st, p, t, **kw)
    # a job stopped half-way (its grid ends at t = 3.25), resumed by a new engine on the whole grid
    half = tmp_path / "half.npz"
    eng.propagate(st, p, t[:14], checkpoint=half, checkpoint_every=5, **kw)
    out = TDCASSCF(sp, (0, 0)).propagate(st, p, t, checkpoint=half, checkpoint_every=5, restart=True, **kw)

    class _Killed(_Pulse):                                                # the job is killed after t = 4.5
        def field(self, x):
            if np.max(x) > 4.6:
                raise RuntimeError("killed")
            return super().field(x)
    job = dict(checkpoint=tmp_path / "job.npz", checkpoint_every=5, restart=True, **kw)    # every job's call
    with pytest.raises(RuntimeError):
        eng.propagate(st, _Killed(E0=0.3, w=0.8, T=12.0), t, **job)        # no checkpoint yet: starts from st
    with np.load(tmp_path / "job.npz") as z:
        assert int(z["interval"]) == 15 and float(z["x"]) == pytest.approx(3.75, abs=1e-12)
    out2 = eng.propagate(st, p, t, **job)
    for res in (out, out2):
        for k in ("t", "dipole", "norm", "occupations", "defect", "absorbed", "norm_drift"):
            assert np.array_equal(res[k], ref[k]), k
        assert np.array_equal(res["state"].C, ref["state"].C)
        assert np.array_equal(res["state"].orbitals, ref["state"].orbitals)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["half.npz", "job.npz"]       # no temporary file left
    with pytest.raises(ValueError, match="steps"):                         # another run's checkpoint is refused
        eng.propagate(st, p, t, steps=2, observe_every=4, checkpoint=half, restart=True)


def test_an_unstable_step_is_refused_by_name(helium):
    """dt = 1.05 is beyond the scheme's stability on helium's graded grid: the norm rises by more than a factor of a
    hundred in the first step (without the check the norm balance scaled it back, a later step overflowed, and the run
    stopped in the SVD of the occupations, numpy.linalg.LinAlgError). propagate refuses the first step, naming it and
    dt; the same run at dt = 0.1 passes the check."""
    from ultrafastq.tdse3d import LibraryPulse
    sp = PartialWaveSpace(helium, 2, cap=(12.0, 5e-3, 2))
    eng = TDCASSCF(sp, (0, 0))
    st = eng.ground_state()
    pulse = LibraryPulse(0.1, 0.3, 2.0)
    with pytest.raises(ValueError, match=r"step 1 \(t = 0 to 1\.0475, dt = 1\.0475\) is unstable: the norm rose"):
        eng.propagate(st, pulse, np.linspace(0.0, 41.9, 21), steps=2)
    out = eng.propagate(st, pulse, np.linspace(0.0, 41.9, 21), steps=20)              # dt = 0.105
    assert np.all(np.isfinite(out["occupations"])) and np.max(out["norm"]) <= 1 + 1e-12
    assert 0.0 < out["absorbed"][-1] < 1e-2

    class _Broken(_Pulse):                                                 # a field that turns NaN after t = 1
        def field(self, x):
            return np.where(np.asarray(x) > 1.0, np.nan, super().field(x))
    with pytest.raises(ValueError, match=r"step 11 \(t = 1 to 1\.1, dt = 0\.1\) is unstable: the orbitals"):
        eng.propagate(st, _Broken(), np.linspace(0.0, 2.0, 11), steps=2)
    with pytest.raises(ValueError, match="max_norm_rise"):
        eng.propagate(st, pulse, np.linspace(0.0, 2.0, 11), max_norm_rise=0.0)


def test_a_run_keeps_the_modes_its_step_resolves(helium):
    """A step keeps the orbitals on the eigenmodes of h0 with E dt <= theta_max: the mask follows the step, the run
    starts from the state's projection (the removed norm is reported and small), and theta_max = None keeps the grid."""
    sp = PartialWaveSpace(helium, 1)
    eng = TDCASSCF(sp, (0, 0))
    keep = eng.resolved_modes(0.05)
    assert keep.shape == (2, sp.N) and all(np.array_equal(keep[l], sp._eig[l][0] <= 60.0) for l in range(2))
    assert keep.sum() < eng.resolved_modes(0.025).sum() < 2 * sp.N and TDCASSCF(sp, (0, 0), theta_max=None).resolved_modes(0.05) is None
    st = eng.ground_state()
    t = np.arange(0.0, 2.0 + 1e-9, 0.5)
    out = eng.propagate(st, _Pulse(), t, steps=10)
    b = out["step_bound"]
    assert b["theta_max"] == 3.0 and b["e_cut"] == pytest.approx(60.0) and 0.0 < b["norm_removed"] < 1e-6
    assert out["norm"][0] == pytest.approx(1.0, abs=1e-13)
    high = sp.to_eig(out["state"].orbitals) * ~keep                        # nothing above the cutoff after the run
    assert np.max(np.abs(high)) < 1e-12
    every = TDCASSCF(sp, (0, 0), theta_max=None).propagate(st, _Pulse(), t, steps=10)
    assert every["step_bound"]["norm_removed"] == 0.0 and np.isinf(every["step_bound"]["e_cut"])
    assert np.max(np.abs(out["dipole"] - every["dipole"])) < 1e-4 * np.max(np.abs(every["dipole"]))
    with pytest.raises(ValueError, match="theta_max must be positive"):
        TDCASSCF(sp, (0, 0), theta_max=0.0)


def test_a_weak_orbital_is_stable_on_the_resolved_modes_and_the_scheme_on_every_mode_is_stopped(helium):
    """Three s orbitals (the weakest natural occupation 1.3e-4): on every mode of the graded grid the fourth-order
    scheme aliases the coupling of the stiff modes to the weak orbital's mean field and the orbitals' overlap grows
    whatever the step; the run is stopped by name when a step leaves orthonormality by more than max_defect. On the
    modes the step resolves the state is stationary."""
    sp = PartialWaveSpace(helium, 0)
    eng = TDCASSCF(sp, (0, 0, 0))
    st = eng.ground_state(tol=1e-13, res_tol=1e-10)
    assert st.info["converged"] and st.info["occupations"].min() == pytest.approx(1.3e-4, rel=0.05)
    t = np.arange(0.0, 12.0 + 1e-9, 0.5)
    out = eng.propagate(st, lambda x: 0.0, t, steps=10)
    assert np.max(out["defect"]) < 1e-3 and abs(eng.energy(out["state"].orbitals, out["state"].C) - st.info["energy"]) < 1e-5
    with pytest.raises(ValueError, match=r"is unstable: the orbitals left orthonormality by .* \(more than max_defect = 0\.001\)"
                                        r".*keeps every eigenmode of the grid.*keep theta_max at 3"
                                        r".*bounds the explicit stages at dt of about"):
        TDCASSCF(sp, (0, 0, 0), theta_max=None).propagate(st, lambda x: 0.0, t, steps=10)
    with pytest.raises(ValueError, match="max_defect must be positive"):
        eng.propagate(st, lambda x: 0.0, t, max_defect=0.0)


def test_step_bound_follows_the_weakest_orbital(helium):
    """The largest rate of the right-hand side without h0: 6 per a.u. for CAS(2,2), three times that with a natural
    orbital of occupation 1.3e-4, whose run is stable at dt = 0.05 (the test above) and stopped at 0.25."""
    two = TDCASSCF(PartialWaveSpace(helium, 1), (0, 0))
    b2 = two.step_bound(*(lambda s: (s.orbitals, s.C))(two.ground_state()))
    three = TDCASSCF(PartialWaveSpace(helium, 0), (0, 0, 0))
    st = three.ground_state(tol=1e-13, res_tol=1e-10)
    b3 = three.step_bound(st.orbitals, st.C)
    assert 4.0 < b2["rate"] < 8.0 and b2["dt_max"] == pytest.approx(1.5 / b2["rate"])
    assert 15.0 < b3["rate"] < 21.0 and 0.05 < b3["dt_max"] < 0.1
    assert b3["sigma_max"] / b3["sigma_min"] == pytest.approx(np.sqrt(st.info["occupations"].max() / st.info["occupations"].min()))
    with pytest.raises(ValueError, match=r"dt = 0\.25\) is unstable"):
        three.propagate(st, lambda x: 0.0, np.arange(0.0, 20.0 + 1e-9, 0.5), steps=2)


def test_ground_state_shortens_its_step_and_does_not_return_an_unconverged_state(helium):
    """The iteration is explicit in the mean field: at a step too long for it (here 8 for CAS(2,2); 0.5 can be for an
    active space with a nearly empty orbital) it does not converge, and it is repeated with a quarter of the step from
    the same orbitals. A state that does not converge is an error."""
    sp = PartialWaveSpace(helium, 0)
    two = TDCASSCF(sp, (0, 0))
    ref = two.ground_state()
    assert ref.info["attempts"] == 1 and ref.info["dtau"] == 0.5 and ref.info["converged"]
    long = two.ground_state(dtau=8.0, max_steps=400)
    assert long.info["attempts"] == 2 and long.info["dtau"] == 2.0 and long.info["energy"] == pytest.approx(ref.info["energy"], abs=1e-9)
    three = TDCASSCF(sp, (0, 0, 0)).ground_state()
    four = TDCASSCF(sp, (0, 0, 0, 0)).ground_state()                       # a fourth s orbital: occupation 8e-6
    assert four.info["converged"] and four.info["residual"] < 1e-8 and four.info["occupations"].min() == pytest.approx(8e-6, rel=0.2)
    assert HELIUM_EXACT < four.info["energy"] < three.info["energy"] - 1e-5 < ref.info["energy"]
    with pytest.raises(ValueError, match=r"TDCASSCF\.ground_state: not converged with the steps 0\.5 to 0\.5 .*after 5 iterations"):
        TDCASSCF(sp, (0, 0, 0)).ground_state(max_steps=5, retries=0)
    with pytest.raises(ValueError, match=r"not converged with the steps 8 to 8 "):
        two.ground_state(dtau=8.0, max_steps=400, retries=0)
