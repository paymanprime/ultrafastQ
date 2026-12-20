# SPDX-License-Identifier: MIT
"""The Arnoldi exponential of numerics.propagators against the dense exponential, its a-posteriori estimate against the
true error, and the irECS step on it, bit for bit the private Arnoldi step of the irECS atom (copied below as the
reference)."""
import types

import numpy as np
import pytest
from scipy.linalg import expm

from ultrafastq.numerics.propagators import arnoldi_expm
from ultrafastq.tdse3d.fedvr import _HAVE_NB

TAUS = (0.3, 1.0, 3.0, 6.0)


def _matrices(seed: int, n: int = 60) -> tuple:
    """Random complex matrices of four kinds (spectral radius about 1) and a start vector: non-normal, complex
    skew-symmetric (S^T = -S, the symmetry of the irECS coupling), upper triangular with a real diagonal, and dissipative
    (H - 0.3i C C^H: exp(-i s A) a contraction for s >= 0)."""
    rng = np.random.default_rng(seed)

    def gauss():
        return (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2 * n)
    G, B = gauss(), gauss()
    T = np.triu(np.sqrt(2.0) * gauss(), 1) + np.diag(rng.uniform(-1, 1, n))
    X, C = gauss(), gauss()
    D = 0.5 * (X + X.conj().T) - 0.3j * (C @ C.conj().T)
    v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return {"non-normal": G, "skew-symmetric": B - B.T, "triangular": T, "dissipative": D}, v


def _expv_reference(self, phi, coef, m_max=40, tol=1e-12):
    """The private Arnoldi step of ``ECSVelocityAtom``, verbatim (the reference of the bit-for-bit tests)."""
    from scipy.linalg import expm
    v0 = phi.ravel()
    beta = np.linalg.norm(v0)
    if beta == 0.0 or coef == 0.0:
        return phi.copy()
    shape = phi.shape
    Vb = np.zeros((m_max + 1, v0.size), complex)
    Hh = np.zeros((m_max + 1, m_max), complex)
    Vb[0] = v0 / beta
    for j in range(m_max):
        w = (coef * self._p_matvec(Vb[j].reshape(shape))).ravel()
        for i in range(j + 1):
            Hh[i, j] = np.vdot(Vb[i], w)
            w = w - Hh[i, j] * Vb[i]
        Hh[j + 1, j] = np.linalg.norm(w)
        Em = expm(Hh[: j + 1, : j + 1])
        err = abs(Hh[j + 1, j]) * abs(Em[j, 0]) * beta
        if err < tol * beta or abs(Hh[j + 1, j]) < 1e-300:
            return (beta * (Em[:, 0] @ Vb[: j + 1])).reshape(shape)
        Vb[j + 1] = w / Hh[j + 1, j]
    half = _expv_reference(self, phi, 0.5 * coef, m_max, tol)                 # not converged: two half steps
    return _expv_reference(self, half, 0.5 * coef, m_max, tol)


def _same_bits(a, b) -> bool:
    """Bit for bit (signed zeros included), as np.array_equal is not."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _small_atom():
    """The irECS atom of the record engines_numerics: hydrogen cut at 14 bohr, l <= 2, scaled beyond 22 bohr."""
    from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    from ultrafastq.tdse3d.potentials import Coulomb, TruncatedPotential
    b = list(np.round(np.arange(0, 2.0001, 0.25), 10)) + list(np.arange(3.0, 28.0001, 1.0))
    bs = ECSRadialBasis(np.array(b), 8, R0=22.0, theta=0.3, n_inf=20, alpha=0.6)
    return ECSVelocityAtom(TruncatedPotential(Coulomb(1.0), r_cut=14.0, width=4.0), basis=bs, l_max=2, m=0, l_init=0, n_bound=1)


def test_arnoldi_equals_the_dense_exponential():
    for seed in (0, 1):
        M, v = _matrices(seed)
        for name, A in M.items():
            for tau in TAUS + (1.0 - 0.5j,):
                w, est, nmv = arnoldi_expm(lambda x, A=A: A @ x, v, tau)
                ref = expm(-1j * tau * A) @ v
                assert np.linalg.norm(w - ref) < 1e-11 * np.linalg.norm(ref), (name, tau)
                assert est < 1e-12 * np.linalg.norm(v) and 0 < nmv <= 40, (name, tau, est, nmv)


def test_arnoldi_estimate_bounds_the_error():
    """Single steps (no split within m_max = 40): the defect estimate exceeds the true error for every kind, tau and
    tolerance, by about the Krylov dimension.  Split steps sum the estimates of their substeps: a bound where the
    exponential does not amplify the earlier substeps' errors (the dissipative and the triangular matrices here)."""
    ratios = []
    for seed in (0, 1, 2):
        M, v = _matrices(seed)
        for name, A in M.items():
            for tau in TAUS:
                ref = expm(-1j * tau * A) @ v
                for tol in (1e-3, 1e-5, 1e-7, 1e-9):
                    w, est, nmv = arnoldi_expm(lambda x, A=A: A @ x, v, tau, tol=tol)
                    assert nmv <= 40, (name, tau, tol)
                    err = np.linalg.norm(w - ref)
                    assert err <= est, (name, seed, tau, tol, err, est)
                    ratios.append(err / est)
                    if name in ("dissipative", "triangular"):
                        w, est, nmv = arnoldi_expm(lambda x, A=A: A @ x, v, tau, tol=tol, m_max=8)
                        assert np.linalg.norm(w - ref) <= est, (name, seed, tau, tol, "split")
    assert 0.01 < float(np.median(ratios)) < 0.5


def test_arnoldi_splits_steps_that_do_not_converge():
    M, v = _matrices(3)
    S = M["skew-symmetric"]
    ref = expm(-3j * S) @ v
    w, est, nmv = arnoldi_expm(lambda x: S @ x, v, 3.0, m_max=6)
    assert nmv > 6 and np.linalg.norm(w - ref) < 1e-10 * np.linalg.norm(ref)
    w40, _, n40 = arnoldi_expm(lambda x: S @ x, v, 3.0)
    assert n40 < nmv and np.linalg.norm(w40 - ref) < 1e-11 * np.linalg.norm(ref)


def test_arnoldi_trivial_inputs_and_shapes():
    A = _matrices(4, 12)[0]["non-normal"]
    v = np.arange(24.0).reshape(2, 12) + 1j
    w, est, nmv = arnoldi_expm(lambda x: x @ A.T, v, 0.7)                 # a (2, 12) state: A acts on each row
    assert w.shape == (2, 12) and np.linalg.norm(w - v @ expm(-0.7j * A).T) < 1e-12 * np.linalg.norm(w)
    for vv, tau in ((np.zeros((2, 12), complex), 0.7), (v, 0.0)):
        w, est, nmv = arnoldi_expm(lambda x: x @ A.T, vv, tau)
        assert _same_bits(w, vv) and w is not vv and est == 0.0 and nmv == 0
    with pytest.raises(RuntimeError), np.errstate(invalid="ignore"):          # never converges: 31 halvings, then stop
        arnoldi_expm(lambda x: np.full_like(x, np.nan), v, 1.0, m_max=2)


def test_irecs_step_is_the_reference_step_bit_for_bit():
    """ECSVelocityAtom._expv on the shared step against the private step: the ground state, a random
    state and their sum, for coefficients from weak fields to one that splits the step (A = 25: 453 products), bit for
    bit; and the split step against the dense exponential of the scaled p_z (complex skew-symmetric)."""
    atom = _small_atom()
    rng = np.random.default_rng(5)
    phi = np.zeros((len(atom.l_values), atom.basis.n), complex)
    phi[0] = atom.phi_init
    rand = rng.standard_normal(phi.shape) + 1j * rng.standard_normal(phi.shape)
    for A in (1e-3, -2e-3, 0.05, -0.3, 1.0, -8.0, 25.0):
        for state in (phi, rand, phi + 1e-3 * rand):
            new, old = atom._expv(state, -1j * 0.04 * A), _expv_reference(atom, state, -1j * 0.04 * A)
            assert _same_bits(new, old), A
    assert _same_bits(atom._expv(phi, 0.0), phi) and _same_bits(atom._expv(0 * phi, 0.3j), 0 * phi)
    n = rand.size
    P = np.array([atom._p_matvec(e.reshape(rand.shape)).ravel() for e in np.eye(n, dtype=complex)]).T
    assert np.max(np.abs(P + P.T)) < 1e-12 * np.max(np.abs(P))      # p_z on the scaled grid: complex skew-symmetric
    w, est, nmv = arnoldi_expm(atom._p_matvec, rand, 0.04 * 25.0)
    ref = (expm(-0.04j * 25.0 * P) @ rand.ravel()).reshape(rand.shape)
    assert nmv > 40 and np.linalg.norm(w - ref) <= est + 1e-12 * np.linalg.norm(ref)


@pytest.mark.skipif(not _HAVE_NB, reason="the FE-DVR propagator needs numba")
def test_irecs_runs_are_the_reference_runs_bit_for_bit():
    """ECSVelocityAtom.run and flux.irecs_surface_run (iSURF) with the shared step against the same runs with the private
    step: every output array bit for bit."""
    from ultrafastq.tdse3d.flux import irecs_surface_run
    from ultrafastq.tdse3d.pulses import VectorPotentialPulse
    atom = _small_atom()
    old = _small_atom()
    old._expv = types.MethodType(_expv_reference, old)
    pulse = VectorPotentialPulse(E0=0.05, omega=1.0, n_cycles=2)
    a, b = atom.run(pulse, dt=0.04, pts_per_cycle=25), old.run(pulse, dt=0.04, pts_per_cycle=25)
    for k in ("t", "dipole", "acceleration", "norm_inner", "phi"):
        assert _same_bits(a[k], b[k]), k
    assert a["populations"] == b["populations"] and a["inner_norm_final"] == b["inner_norm_final"] < 1.0
    sa, sb = irecs_surface_run(atom, pulse, 16.0, dt=0.04, pts_per_cycle=25), irecs_surface_run(old, pulse, 16.0, dt=0.04, pts_per_cycle=25)
    assert _same_bits(sa["phi"], sb["phi"])
    for k in ("t", "phi", "dphi", "A"):
        assert _same_bits(sa["record"][k], sb["record"][k]), k
