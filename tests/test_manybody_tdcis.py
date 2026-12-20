"""

Tolerances are stated before the computation: exact identities (determinant algebra, equal Hamiltonians in different
bases, the propagation of one Hamiltonian in two representations) at round-off (1e-10 or tighter, as stated); the
convergence checks by the observed order (second order: the error ratio within 10 % of the step ratio squared); the
linear-response cross-section of the one-electron identity against the continuum states of tdse3d.continuum within the
CAP's error budget of 1e-3 (reflection (eta/k^3)^2 < 1e-4 and complete absorption, exp(-4 eta L^3/(3k)) ~ 0, for
k >= 0.77)."""
import itertools
import math

import numpy as np
import pytest
from scipy.special import sph_harm_y

from ultrafastq.manybody.core_polarization import PolarizedCoreSAE
from ultrafastq.manybody.hartree_fock import CentralPotentialReference, RadialPoisson, atomic_grid, hartree_fock
from ultrafastq.manybody.tdcis import TDCIS, SAEEigenbasis, cis_dipole_expectation
from ultrafastq.tdse3d.continuum import photoionization_cross_section
from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, FEDVRGrid, fedvr_bound_states
from ultrafastq.tdse3d.potentials import Coulomb, TongLin
from ultrafastq.tdse3d.pulses import LibraryPulse


# ------------------------------------------------------------------------------- brute-force Slater determinants
def _sign(det, p):
    return -1.0 if bin(det & ((1 << p) - 1)).count("1") % 2 else 1.0


def _one_body(state, h):
    """sum_pq h_pq a+_p a_q on a state {bits: coefficient} (spin orbitals)."""
    out = {}
    n = h.shape[0]
    for det, c in state.items():
        for q in range(n):
            if not det >> q & 1:
                continue
            d1, s1 = det ^ (1 << q), _sign(det, q)
            for p in range(n):
                if h[p, q] == 0 or d1 >> p & 1:
                    continue
                d2 = d1 | (1 << p)
                out[d2] = out.get(d2, 0.0) + c * h[p, q] * s1 * _sign(d1, p)
    return out


def _two_body(state, v):
    """1/2 sum_pqrs <pq|rs> a+_p a+_q a_s a_r on a state (spin orbitals, physicists' integrals)."""
    out = {}
    n = v.shape[0]
    for det, c in state.items():
        occ = [q for q in range(n) if det >> q & 1]
        for r, s in itertools.permutations(occ, 2):
            d1, s1 = det ^ (1 << r), _sign(det, r)
            d2, s2 = d1 ^ (1 << s), _sign(d1, s)
            for p in range(n):
                for q in range(n):
                    if p == q or v[p, q, r, s] == 0:
                        continue
                    if d2 >> q & 1:
                        continue
                    d3, s3 = d2 | (1 << q), _sign(d2, q)
                    if d3 >> p & 1:
                        continue
                    d4, s4 = d3 | (1 << p), _sign(d3, p)
                    out[d4] = out.get(d4, 0.0) + 0.5 * c * v[p, q, r, s] * s1 * s2 * s3 * s4
    return out


def _excite(state, a, i):
    out = {}
    for det, c in state.items():
        if not det >> i & 1:
            continue
        d1, s1 = det ^ (1 << i), _sign(det, i)
        if d1 >> a & 1:
            continue
        out[d1 | (1 << a)] = out.get(d1 | (1 << a), 0.0) + c * s1 * _sign(d1, a)
    return out


def _add(*terms):
    out = {}
    for w, st in terms:
        for d, c in st.items():
            out[d] = out.get(d, 0.0) + w * c
    return out


def _dot(a, b):
    return sum(np.conj(c) * b.get(d, 0.0) for d, c in a.items())


def _model(n_occ=2, n_vir=2, seed=0):
    """A closed-shell model: random chemists' integrals (pq|rs) with the 8-fold symmetry, orbital energies eps, and
    h chosen so that the Fock matrix is diag(eps) (Brillouin's theorem holds)."""
    rng = np.random.default_rng(seed)
    n = n_occ + n_vir
    g = rng.standard_normal((n, n, n, n))
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(0, 1, 3, 2)
    g = (g + g.transpose(2, 3, 0, 1)) * 0.05
    eps = np.sort(rng.uniform(-2, 1, n))
    eps[n_occ:] = np.sort(rng.uniform(0.2, 2.0, n_vir))
    h = np.diag(eps) - sum(2 * g[:, :, k, k] - g[:, k, k, :] for k in range(n_occ))
    so_h = np.kron(h, np.eye(2))
    v = np.zeros((2 * n,) * 4)                                    # <p s, q t| r s, s t> = (pr|qs)
    for s1 in (0, 1):
        for s2 in (0, 1):
            v[s1::2, s2::2, s1::2, s2::2] = g.transpose(0, 2, 1, 3)
    phi0 = {sum(1 << (2 * k + s) for k in range(n_occ) for s in (0, 1)): 1.0}
    return dict(n=n, n_occ=n_occ, g=g, eps=eps, h=so_h, v=v, phi0=phi0)


def _H(m, st):
    return _add((1.0, _one_body(st, m["h"])), (1.0, _two_body(st, m["v"])))


def test_cis_matrix_elements_against_determinants():
    """Brute-force determinants: <Phi_i^a|H - E_HF|Phi_j^b> = (eps_a - eps_i) delta + 2 (ai|jb) - (ab|ji) for the
    singlet configurations and (eps_A - eps_I) delta + <AJ|v|IB> - <AJ|v|BI> for spin orbitals; Brillouin's theorem
    (1e-12, exact algebra)."""
    m = _model()
    n, no, g, eps = m["n"], m["n_occ"], m["g"], m["eps"]
    E0 = _dot(m["phi0"], _H(m, m["phi0"])).real
    sing = {(i, a): _add((1 / math.sqrt(2), _excite(m["phi0"], 2 * a, 2 * i)), (1 / math.sqrt(2), _excite(m["phi0"], 2 * a + 1, 2 * i + 1)))
            for i in range(no) for a in range(no, n)}
    for (i, a), sa in sing.items():
        Hs = _H(m, sa)
        assert abs(_dot(m["phi0"], Hs)) < 1e-12
        for (j, b), sb in sing.items():
            brute = _dot(sb, Hs).real - (E0 if (i, a) == (j, b) else 0.0)
            formula = (eps[a] - eps[i]) * (i == j) * (a == b) + 2 * g[a, i, j, b] - g[a, b, j, i]
            assert abs(brute - formula) < 1e-12
    so_eps = np.repeat(eps, 2)
    v = m["v"]
    occ, vir = range(2 * no), range(2 * no, 2 * n)
    for I in occ:
        for A in vir:
            HIA = _H(m, _excite(m["phi0"], A, I))
            for J in occ:
                for B in vir:
                    brute = _dot(_excite(m["phi0"], B, J), HIA).real - (E0 if (I, A) == (J, B) else 0.0)
                    formula = (so_eps[A] - so_eps[I]) * (I == J) * (A == B) + v[B, I, J, A] - v[B, I, A, J]
                    assert abs(brute - formula) < 1e-12


def test_dipole_formula_against_determinants():
    """<Psi|Z|Psi> of random singlet and spin-orbital CIS states by explicit determinants equals
    cis_dipole_expectation (1e-12; the occupied z_kk vanish, as for an atom)."""
    rng = np.random.default_rng(5)
    m = _model(seed=1)
    n, no = m["n"], m["n_occ"]
    z = rng.standard_normal((n, n))
    z = z + z.T
    z[np.arange(no), np.arange(no)] = 0.0
    Zso = np.kron(z, np.eye(2))
    a0 = complex(rng.standard_normal(), rng.standard_normal())
    amp = rng.standard_normal((no, n - no)) + 1j * rng.standard_normal((no, n - no))
    psi = _add((a0, m["phi0"]), *[(amp[i, a - no] / math.sqrt(2), _excite(m["phi0"], 2 * a + s, 2 * i + s))
                                  for i in range(no) for a in range(no, n) for s in (0, 1)])
    brute = _dot(psi, _one_body(psi, Zso)).real
    zv = z[:no, no:]
    pzc = np.einsum("ia,ia->i", zv, amp)
    czc = np.einsum("ia,ab,ib->i", np.conj(amp), z[no:, no:], amp)
    ov = np.conj(amp) @ amp.T
    assert abs(cis_dipole_expectation(a0, pzc, czc, z[:no, :no], ov, spin="singlet") - brute) < 1e-12
    occ, vir = list(range(2 * no)), list(range(2 * no, 2 * n))
    A = rng.standard_normal((len(occ), len(vir))) + 1j * rng.standard_normal((len(occ), len(vir)))
    psi = _add((a0, m["phi0"]), *[(A[I, B - 2 * no], _excite(m["phi0"], B, I)) for I in occ for B in vir])
    brute = _dot(psi, _one_body(psi, Zso)).real
    pzc = np.einsum("ia,ia->i", Zso[np.ix_(occ, vir)], A)
    czc = np.einsum("ia,ab,ib->i", np.conj(A), Zso[np.ix_(vir, vir)], A)
    assert abs(cis_dipole_expectation(a0, pzc, czc, Zso[np.ix_(occ, occ)], np.conj(A) @ A.T, spin="spin_orbital") - brute) < 1e-12


# ------------------------------------------------------------------------------------------ the grid engine
@pytest.fixture(scope="module")
def neon():
    return hartree_fock("Ne", grid=atomic_grid(10, 20.0, order=8, growth=1.5, h_max=2.0))


def _ylm_grid():
    x, wx = np.polynomial.legendre.leggauss(16)
    ph = 2 * np.pi * np.arange(16) / 16
    TH, PH = np.meshgrid(np.arccos(x), ph, indexing="ij")
    return TH, PH, wx[:, None] * (2 * np.pi / 16)


def _ang(TH, PH, wq, a, b, c):
    """int Y*_a Y_b Y_c over the quadrature grid; a, b, c = (l, m)."""
    f = np.conj(sph_harm_y(a[0], a[1], TH, PH)) * sph_harm_y(b[0], b[1], TH, PH) * sph_harm_y(c[0], c[1], TH, PH)
    return float(np.real(np.sum(f * wq)))


def test_cis_matrix_on_the_grid_against_two_electron_integrals():
    """The engine's CIS matrix (neon, holes 2s and 2p of every m, particles in s and p waves, interchannel coupling)
    equals (eps_a - eps_i) delta + 2 (ai|jb) - (ab|ji) built from two-electron integrals whose angular parts come from a
    direct quadrature of the spherical harmonics and whose radial parts from the dense Poisson kernel (1e-9 of the
    matrix scale: the two are the same Galerkin operator)."""
    hf = hartree_fock("Ne", grid=atomic_grid(10, 12.0, order=6, growth=1.6, h_max=2.5))
    e = TDCIS(hf, [(2, 0), (2, 1)], l_max=1, coupling="full", mirror=False, e_cut=15.0)
    H = e.hamiltonian_matrix().real
    TH, PH, wq = _ylm_grid()
    P = RadialPoisson(hf.grid)
    M = np.zeros_like(H)
    for t, (c, l) in enumerate(e.cw):
        hI = e.holes[e.channels[c].hole]
        PI = e.occ_vec[(hI.n, hI.l)]
        mI = int(hI.m)
        Ut = e.U[l]
        it = slice(e.offsets[t] - 1, e.offsets[t + 1] - 1)
        for s, (d, lp) in enumerate(e.cw):
            hJ = e.holes[e.channels[d].hole]
            PJ = e.occ_vec[(hJ.n, hJ.l)]
            mJ = int(hJ.m)
            Us = e.U[lp]
            js = slice(e.offsets[s] - 1, e.offsets[s + 1] - 1)
            blk = np.zeros((Ut.shape[1], Us.shape[1]))
            if t == s:
                blk += np.diag(e.eps[l] - hI.energy)
            for k in range(0, 4):
                for q in range(-k, k + 1):
                    # direct (ai|jb): angular int Y*_a Y_i Y*_kq x int Y*_j Y_b Y_kq
                    A1 = _ang(TH, PH, wq, (l, mI), (hI.l, mI), (k, -q)) * (-1) ** q
                    A2 = _ang(TH, PH, wq, (hJ.l, mJ), (lp, mJ), (k, q))
                    if A1 and A2:
                        blk += 2 * 4 * np.pi / (2 * k + 1) * A1 * A2 * ((Ut * PI[:, None]).T @ P.kernel(k) @ (Us * PJ[:, None]))
                    # exchange (ab|ji): int Y*_a Y_b Y*_kq x int Y*_j Y_i Y_kq
                    B1 = _ang(TH, PH, wq, (l, mI), (lp, mJ), (k, -q)) * (-1) ** q
                    B2 = _ang(TH, PH, wq, (hJ.l, mJ), (hI.l, mI), (k, q))
                    if B1 and B2:
                        Vji = P.kernel(k) @ (PJ * PI)
                        blk -= 4 * np.pi / (2 * k + 1) * B1 * B2 * (Ut.T @ (Vji[:, None] * Us))
            M[it, js] = blk
    assert np.max(np.abs(H - M)) < 1e-9 * np.max(np.abs(M))


def test_norm_mirror_and_spin_orbit_identities(neon):
    """Neon with 2s and 2p holes, interchannel coupling, a one-cycle pulse: without absorption the norm stays 1 (1e-9:
    the Krylov tolerance 1e-11 per step); propagating only m >= 0 (mirror) and the spin-orbital form with zero
    splitting give the dipole and the hole populations of the full singlet run (1e-10); the dipole of the engine is
    the explicit CIS expression (1e-12 relative)."""
    p = LibraryPulse(0.1, 1.0, 1.0)
    t = np.linspace(0, p.tau, 31)
    kw = dict(l_max=2, coupling="full", e_cut=10.0)
    full = TDCIS(neon, [(2, 0), (2, 1)], mirror=False, **kw)
    out = {"full": full.run(p, t)}
    out["mirror"] = TDCIS(neon, [(2, 0), (2, 1)], mirror=True, **kw).run(p, t)
    out["so"] = TDCIS(neon, [(2, 0), (2, 1)], spin="spin_orbital", **kw).run(p, t)
    assert np.max(np.abs(out["full"]["norm"] - 1)) < 1e-9
    assert np.max(np.abs(out["full"]["dipole"])) > 1e-2
    for k in ("mirror", "so"):
        assert np.max(np.abs(out[k]["dipole"] - out["full"]["dipole"])) < 1e-10
        assert abs(out[k]["hole_populations"][-1].sum() - out["full"]["hole_populations"][-1].sum()) < 1e-10
    y = out["full"]["state"]
    assert abs(full.dipole(y) - full.dipole_formula(y)) < 1e-12 * max(1.0, abs(full.dipole(y)))
    rho = full.ion_density_matrix(y)
    assert np.max(np.abs(rho - rho.conj().T)) < 1e-14 and abs(np.trace(rho).real + abs(y[0]) ** 2 - 1) < 1e-9


def test_spin_orbit_hole_energies():
    """The (n l j m_j) hole energies are split by Delta about the barycentre: eps_{l-1/2} - eps_{l+1/2} = -Delta and
    sum (2j + 1) eps_j = (4l + 2) eps_nl (exact)."""
    hf = hartree_fock("Ne", grid=atomic_grid(10, 20.0, order=8, growth=1.5, h_max=2.0))
    e = TDCIS(hf, [(2, 1)], spin="spin_orbital", splitting={(2, 1): 0.0035}, l_max=2, coupling="none", e_cut=5.0)
    E = {h.j: h.energy for h in e.holes}
    assert abs((E[0.5] - E[1.5]) + 0.0035) < 1e-15
    assert abs(4 * E[1.5] + 2 * E[0.5] - 6 * e.occ_eps[(2, 1)]) < 1e-13


def test_dipole_derivative_is_the_time_derivative_of_the_dipole(neon):
    """d<Z>/dt = 2 Im <Z Psi|H Psi> against central differences of the dipole: the difference falls as the square of
    the difference step (ratio of the errors at steps 2h and h within 10 % of 4)."""
    p = LibraryPulse(0.05, 1.0, 1.0)
    e = TDCIS(neon, [(2, 1)], l_max=2, coupling="intra", e_cut=10.0)
    t = np.linspace(0, 0.5 * p.tau, 81)
    out = e.run(p, t, velocity=True)
    d, v, h = out["dipole"], out["dipole_velocity"], t[1] - t[0]
    idx = np.arange(8, 72, 4)
    e1 = np.abs((d[idx + 1] - d[idx - 1]) / (2 * h) - v[idx])
    e2 = np.abs((d[idx + 2] - d[idx - 2]) / (4 * h) - v[idx])
    assert np.max(e1) < 1e-3 * np.max(np.abs(v))
    assert abs(np.max(e2) / np.max(e1) / 4 - 1) < 0.1


# --------------------------------------------------------------------------------- cell tdcis-single-orbital:
# one-electron identity
def test_c2_one_electron_tdcis_is_the_sae_tdse():
    """Hydrogen, one spin-orbital hole 1s, no coupling: TDCIS is the SAE TDSE in the same eigenbasis with the same CFM4
    propagator to round-off (1e-11 absolute on dipoles of order 0.3), and TDSE3DFEDVR (Crank-Nicolson with split
    angular rotations) within its second-order propagator error: the deviations at the two steps h1, h2 scale as
    (h1/h2)^2 within 10 %."""
    bounds = np.arange(0, 30.0 + 1e-9, 2.0)
    g = FEDVRGrid(bounds, 10)
    L = 3
    p = LibraryPulse(0.05, 0.5, 2.0)
    n_t = 40
    sample = p.tau / n_t
    n_sub = int(np.ceil(sample / 0.32 - 1e-9))                  # CFM4 error ~1e-7, below 1 % of the CN error at h2
    ts = np.arange(n_t * n_sub + 1) * (sample / n_sub)
    e = TDCIS(CentralPotentialReference(Coulomb(1.0), g), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital",
              coupling="none", l_max=L, e_cut=30.0)
    dc = e.run(p, ts, observe_every=n_sub)["dipole"][:n_t]
    ds = SAEEigenbasis(Coulomb(1.0), g, l_max=L, e_cut=30.0).run(p, ts, observe_every=n_sub)["dipole"][:n_t]
    assert np.max(np.abs(dc - ds)) < 1e-11 and np.max(np.abs(ds)) > 0.1
    errs, hs = [], []
    for dt in (0.1, 0.05):
        s = TDSE3DFEDVR(Coulomb(1.0), l_max=L, bounds=bounds, order=10, r_abs=30.0, width=1.0)
        r = s.run(p, dt=dt, pts_per_cycle=n_t // 2)
        errs.append(np.max(np.abs(r["dipole"] - dc)))
        hs.append(r["dt"])
    assert abs(errs[0] / errs[1] / (hs[0] / hs[1]) ** 2 - 1) < 0.1


def test_c2_linear_response_cross_section_equals_the_continuum_states():
    """The one-electron TDCIS of hydrogen with a CAP (r_abs 80, eta 3e-4, quadratic) in a box of 150: sigma = 4 pi alpha
    omega Im alpha(omega) equals the cross-section of tdse3d.continuum (Stobbe's) within 1e-3 for photoelectron
    momenta 0.77 to 1.73, in the length and in the velocity form (one local Hamiltonian); at k = 0.45 the error grows
    with the CAP strength (reflection ~ eta^2); the CAP-flux decomposition reproduces the resolvent's resonant part
    (1e-10)."""
    H = Coulomb(1.0)
    w = np.array([0.6, 0.8, 1.0, 1.5, 2.0])
    k6 = photoionization_cross_section(H, 1, 0, w)["sigma"]
    g = FEDVRGrid(np.arange(0, 150.0 + 1e-9, 2.0), 10)
    ref = CentralPotentialReference(H, g)
    errs = {}
    for eta in (3e-4, 3e-3):
        e = TDCIS(ref, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=1, parity=-1,
                  e_cut=10.0, cap=(80.0, eta, 2))
        Hm = e.hamiltonian_matrix()
        ps = e.partial_cross_sections(w, H=Hm, method="solve")
        errs[eta] = ps["sigma_resolvent"] / k6 - 1
        assert np.max(np.abs(ps["sigma_total"] - ps["sigma_resonant"])) < 1e-10 * np.max(k6)
        if eta == 3e-4:
            sv = e.cross_section(w[1:], form="velocity", H=Hm)["sigma"]
            assert np.max(np.abs(sv / k6[1:] - 1)) < 1e-3
    assert np.max(np.abs(errs[3e-4][1:])) < 1e-3
    assert abs(errs[3e-4][0]) < abs(errs[3e-3][0])



def test_the_eigendecomposition_response_holds_with_degenerate_eigenvalues():
    """polarizability and partial_cross_sections with ``method="eig"`` equal the LU solves (1e-10) for a complex
    symmetric H with exactly degenerate eigenvalues, where eig returns vectors within a degenerate eigenvalue that are
    not c-orthogonal (with the c-normalized eigenvectors alone, (d^T v)^2, the resolvent of this matrix was off by 5 %)."""
    g = FEDVRGrid(np.arange(0, 40.0 + 1e-9, 2.0), 8)
    e = TDCIS(CentralPotentialReference(Coulomb(1.0), g), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital",
              coupling="none", l_max=1, parity=-1, e_cut=6.0, cap=(25.0, 3e-3, 2))
    n = e.dim - 1
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    lam = rng.uniform(0.3, 3.0, n) - 1j * rng.uniform(0.0, 0.05, n)
    lam[5:9] = lam[5]
    lam[20:22] = lam[20]
    H = Q @ np.diag(lam) @ Q.T
    w = np.array([0.8, 1.7])
    a_eig, a_solve = e.polarizability(w, H=H, method="eig"), e.polarizability(w, H=H, method="solve")
    assert np.max(np.abs(a_eig / a_solve - 1)) < 1e-10
    p_eig, p_solve = e.partial_cross_sections(w, H=H, method="eig"), e.partial_cross_sections(w, H=H, method="solve")
    for k in p_solve["sigma"]:
        assert np.max(np.abs(p_eig["sigma"][k] - p_solve["sigma"][k])) < 1e-10 * np.max(np.abs(p_solve["sigma"][k]))


# ------------------------------------------------------------------------------- cell sae-polarization-zero: core
# polarization
def test_c1_zero_polarizability_is_the_sae_run_bit_for_bit():
    """alpha_c = 0 reproduces TDSE3DFEDVR exactly: dipole, acceleration, norm and final state equal bit for bit."""
    kw = dict(l_max=3, bounds=np.arange(0, 30.0 + 1e-9, 2.0), order=10, r_abs=20.0, width=10.0, imag_ampl=10.0)
    p = LibraryPulse(0.05, 0.3, 2.0)
    a = TDSE3DFEDVR(TongLin("Ar"), **kw).run(p, dt=0.1, pts_per_cycle=16)
    b = PolarizedCoreSAE(TongLin("Ar"), alpha_c=0.0, r_c=1.0, **kw).run(p, dt=0.1, pts_per_cycle=16)
    for key in ("dipole", "acceleration", "norm", "phi"):
        assert np.array_equal(a[key], b[key])
    assert np.array_equal(b["dipole_total"], b["dipole"]) and a["ground_population"] == b["ground_population"]


def test_core_polarization_first_order_shift_and_unitarity():
    """The static term shifts the argon valence level by <-alpha_c/(2 (r^2 + r_c^2)^2)> to first order: the remainder
    falls as alpha_c^2 (ratio at alpha_c and alpha_c/2 within 10 % of 4); the screened coupling keeps the propagation
    unitary without an absorber (norm 1 within 1e-12).  The values of alpha_c and r_c are test inputs, not the
    polarizability of Ar+."""
    g = FEDVRGrid(np.arange(0, 40.0 + 1e-9, 1.0), 10)
    V = TongLin("Ar")
    E0, v0 = fedvr_bound_states(g, V, 1, k=1, sigma=-0.6)
    rc = 1.5
    first = float(np.sum(v0[0] ** 2 * (-0.5 / (g.r**2 + rc**2) ** 2)))
    rem = []
    for a in (0.2, 0.1):
        from ultrafastq.manybody.core_polarization import CorePolarizationPotential
        Ea, _ = fedvr_bound_states(g, CorePolarizationPotential(V, a, rc), 1, k=1, sigma=-0.6)
        rem.append(Ea[0] - E0[0] - a * first)
    assert abs(rem[0] / rem[1] / 4 - 1) < 0.1
    s = PolarizedCoreSAE(V, alpha_c=2.0, r_c=rc, l_max=3, bounds=np.arange(0, 30.0 + 1e-9, 2.0), order=10, r_abs=30.0, width=1.0)
    out = s.run(LibraryPulse(0.08, 0.3, 1.0), dt=0.1, pts_per_cycle=16)
    assert np.max(np.abs(out["norm"] - 1)) < 1e-12


# ------------------------------------------------------------------------------- spectra: linear response, tSURFF
def test_absorption_cross_section_of_a_damped_two_level_system():
    """sigma = -4 pi alpha omega Im[<Z>(omega)/E(omega)] from a weak Gaussian pulse acting on a two-level system with
    a decaying upper level (energy w0 - i Gamma/2, dipole z) is the Lorentzian 4 pi alpha omega z^2 (Gamma/2) /
    ((w0 - omega)^2 + Gamma^2/4) plus its anti-resonant partner (1e-3: first order in E0 = 1e-5, a time window
    of 30/Gamma, the trapezoid rule at omega dt = 0.01)."""
    from ultrafastq.manybody.tdcis import absorption_cross_section
    w0, G, z, E0 = 1.0, 0.1, 0.7, 1e-5
    t = np.arange(0.0, 300.0, 0.01)
    E = E0 * np.exp(-0.5 * ((t - 20.0) / 2.0) ** 2) * np.cos(1.0 * t)
    # first-order amplitude of the upper level: c1(t) = -i z int E(t') e^{-(i w0 + G/2)(t - t')} dt' (trapezoid recursion)
    lam = np.exp(-(1j * w0 + G / 2) * 0.01)
    c1 = np.zeros(t.size, complex)
    for k in range(1, t.size):
        c1[k] = lam * c1[k - 1] - 1j * z * 0.5 * 0.01 * (lam * E[k - 1] + E[k])
    d = 2 * z * np.real(c1)
    w = np.array([0.9, 0.95, 1.0, 1.05, 1.1])
    out = absorption_cross_section(t, d, E, w)
    alpha = z**2 * (1 / (w0 - 0.5j * G - w) + 1 / (w0 + 0.5j * G + w))
    exact = 4 * math.pi * 7.2973525693e-3 * w * np.imag(alpha)
    assert np.max(np.abs(out["sigma"] / exact - 1)) < 1e-3


def test_channel_tsurff_of_the_one_electron_tdcis_is_the_sae_tsurff():
    """Hydrogen with its Coulomb tail cut at 12 (TruncatedPotential), a weak three-cycle XUV pulse: the channel spectrum
    of the one-electron TDCIS (surface record at R = 15, the ionic propagator of the hole, spline refinement) equals the
    length-gauge tSURFF of TDSE3DFEDVR's surface record within 1 % over the photoelectron peak (Crank-Nicolson at dt
    0.05 accumulates a phase error of about 0.025 rad there)."""
    from ultrafastq.manybody.tdcis import channel_spectra
    from ultrafastq.tdse3d.potentials import TruncatedPotential
    from ultrafastq.tdse3d.tsurff import tsurff_spectrum
    TP = TruncatedPotential(Coulomb(1.0), 12.0, 4.0)
    bounds = np.arange(0, 50.0 + 1e-9, 2.0)
    p = LibraryPulse(0.005, 2.0, 3.0)
    post = 15.0
    E = np.linspace(1.2, 1.8, 7)
    s = TDSE3DFEDVR(TP, l_max=2, bounds=bounds, order=10, r_abs=25.0, width=25.0, imag_ampl=2.0)
    ref = tsurff_spectrum(s.run(p, dt=0.05, pts_per_cycle=20, surface=15.0, post_time=post)["surface_record"], E, n_theta=12)["dPdE"]
    e = TDCIS(CentralPotentialReference(TP, FEDVRGrid(bounds, 10)), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital",
              coupling="none", l_max=2, e_cut=12.0, cap=(25.0, 4e-3, 2))
    T = p.tau + post
    run = e.run(p, np.linspace(0.0, T, int(round(T / 0.2)) + 1), surface=15.0, observe_every=1000)
    cs = channel_spectra(run["surface"], E, n_theta=12, refine=4)
    dP = list(cs["channels"].values())[0]["dPdE"]
    assert np.max(np.abs(dP / ref - 1)) < 1e-2


# ---------------------------------------------------------------------------------- TDCIS in the velocity gauge
def test_velocity_gauge_one_body_operator_against_determinants():
    """An antisymmetric one-body operator K (d/dz in a real basis) in the singlet CIS space by explicit determinants:
    <Phi_i^a|K|Phi_j^b> = K_ab delta_ij - K_ji delta_ab and <Phi_i^a|K|Phi_0> = sqrt(2) K_ai (1e-12): the hole term
    -K_ji is +K_ij for an antisymmetric K, where the symmetric z gives -z_ij."""
    rng = np.random.default_rng(7)
    m = _model(seed=2)
    n, no = m["n"], m["n_occ"]
    K = rng.standard_normal((n, n))
    K = K - K.T
    Kso = np.kron(K, np.eye(2))
    sing = {(i, a): _add((1 / math.sqrt(2), _excite(m["phi0"], 2 * a, 2 * i)), (1 / math.sqrt(2), _excite(m["phi0"], 2 * a + 1, 2 * i + 1)))
            for i in range(no) for a in range(no, n)}
    K0 = _one_body(m["phi0"], Kso)
    for (i, a), sa in sing.items():
        assert abs(_dot(sa, K0) - math.sqrt(2) * K[a, i]) < 1e-12
        Ks = _one_body(sa, Kso)
        for (j, b), sb in sing.items():
            assert abs(_dot(sb, Ks) - (K[b, a] * (i == j) - K[i, j] * (a == b))) < 1e-12


def test_velocity_gauge_operator_of_the_engine():
    """Neon, holes 2s and 2p of every m, particles up to d waves, interchannel coupling: the engine's K (P = -i K) is
    real and antisymmetric (1e-14 of its scale) and equals K_ab delta_IJ - <phi_J|d/dz|phi_I> delta_ab and the
    sources sqrt(2) <a|d/dz|I> assembled from the FE-DVR derivative matrix and the virtual eigenvectors (1e-13); the
    one-cycle run with only m >= 0 (mirror) gives the dipole and the momentum of the full run (1e-10)."""
    from ultrafastq.manybody.hartree_fock import derivative_matrix
    from ultrafastq.manybody.tdcis import cos_coupling
    hf = hartree_fock("Ne", grid=atomic_grid(10, 12.0, order=6, growth=1.6, h_max=2.5))
    e = TDCIS(hf, [(2, 0), (2, 1)], l_max=2, coupling="full", mirror=False, e_cut=15.0, gauge="velocity")
    M = e.dim
    K = np.zeros((M, M), complex)
    for j in range(M):
        y = np.zeros((1, M), complex)
        y[0, j] = 1.0
        K[:, j] = 1j * e.apply(y, 0.0, 1.0, operator="p")[0]
    scale = np.max(np.abs(K))
    assert np.max(np.abs(K.imag)) < 1e-14 * scale and np.max(np.abs(K + K.T)) < 1e-14 * scale
    D = derivative_matrix(hf.grid)

    def dz(u, lt, lf):
        return D @ u - (lf + 1) * u / e.r if lt == lf + 1 else D @ u + lf * u / e.r
    Kx = np.zeros((M, M))
    for t, (c, l) in enumerate(e.cw):
        hI = e.holes[e.channels[c].hole]
        it = slice(e.offsets[t], e.offsets[t + 1])
        if abs(l - hI.l) == 1:
            Kx[it, 0] = math.sqrt(2) * cos_coupling(l, hI.l, int(hI.m)) * (e.U[l].T @ dz(e.occ_vec[(hI.n, hI.l)], l, hI.l))
            Kx[0, it] = -Kx[it, 0]
        for s, (d, lp) in enumerate(e.cw):
            hJ = e.holes[e.channels[d].hole]
            js = slice(e.offsets[s], e.offsets[s + 1])
            blk = np.zeros((e.U[l].shape[1], e.U[lp].shape[1]))
            if hI is hJ and abs(l - lp) == 1:
                blk += cos_coupling(l, lp, int(hI.m)) * (e.U[l].T @ np.column_stack([dz(e.U[lp][:, k], l, lp)
                                                                                     for k in range(e.U[lp].shape[1])]))
            if l == lp and hI.m == hJ.m and abs(hI.l - hJ.l) == 1:
                kji = cos_coupling(hJ.l, hI.l, int(hI.m)) * float(e.occ_vec[(hJ.n, hJ.l)] @ dz(e.occ_vec[(hI.n, hI.l)], hJ.l, hI.l))
                blk -= kji * np.eye(blk.shape[0])
            Kx[it, js] = blk
    assert np.max(np.abs(K.real - Kx)) < 1e-13 * scale
    p = LibraryPulse(0.1, 1.0, 1.0)
    t = np.linspace(0, p.tau, 31)
    full = e.run(p, t)
    mir = TDCIS(hf, [(2, 0), (2, 1)], l_max=2, coupling="full", mirror=True, e_cut=15.0, gauge="velocity").run(p, t)
    assert np.max(np.abs(full["dipole"])) > 1e-3 and np.max(np.abs(full["momentum"])) > 1e-3
    assert np.max(np.abs(mir["dipole"] - full["dipole"])) < 1e-10
    assert np.max(np.abs(mir["momentum"] - full["momentum"])) < 1e-10


def test_velocity_gauge_one_electron_is_the_length_gauge():
    """Hydrogen, one spin-orbital hole, no coupling, the full grid basis (no cutoff): the singles space is the whole
    one-electron space, so the two gauges propagate one TDSE.  The dipoles agree within the partial-wave truncation (1e-7
    at l_max 5; it falls from 1.4e-5 at l_max 3 to 6e-10 at 8), and d<z>/dt = <P> + A(t), the kinetic momentum
    (1e-6 of its scale: the FE-DVR quadrature of [T, z])."""
    g = FEDVRGrid(np.arange(0, 30.0 + 1e-9, 2.0), 10)
    ref = CentralPotentialReference(Coulomb(1.0), g)
    p = LibraryPulse(0.05, 0.5, 2.0)
    ts = np.linspace(0, p.tau, 251)
    out = {}
    for gauge in ("length", "velocity"):
        e = TDCIS(ref, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=5, e_cut=None, gauge=gauge)
        out[gauge] = e.run(p, ts, observe_every=10, velocity=True)
    dl, dv = out["length"]["dipole"], out["velocity"]["dipole"]
    assert np.max(np.abs(dl)) > 0.3 and np.max(np.abs(dl - dv)) < 1e-7
    vg = out["velocity"]
    kin = vg["momentum"] + p.vector_potential(vg["t"])
    assert np.max(np.abs(vg["dipole_velocity"] - kin)) < 1e-6 * np.max(np.abs(kin))


def test_velocity_gauge_weak_pulse_is_the_velocity_form_response(neon):
    """Neon with interchannel coupling, a weak two-cycle pulse in the velocity gauge: <P>(t) equals the first-order
    response -2 sum_n |<n|P|Phi_0>|^2 int A(t') sin(E_n (t - t')) dt' of the dense H_0's eigenstates, the response
    behind the velocity form of :meth:`TDCIS.polarizability` (1e-6 of max |<P>|: the Krylov tolerance)."""
    e = TDCIS(neon, [(2, 0), (2, 1)], l_max=2, coupling="full", e_cut=10.0, gauge="velocity")
    p = LibraryPulse(1e-4, 1.0, 2.0)
    out = e.run(p, np.linspace(0, 1.5 * p.tau, 301), observe_every=30, tol=1e-13)
    lam, V = np.linalg.eigh(e.hamiltonian_matrix().real)
    w2 = (V.T @ e.excitation_vector("velocity")[1:]) ** 2
    xg, wg = np.polynomial.legendre.leggauss(40)
    ref = []
    for tk in out["t"]:
        tot = 0.0
        edges = np.linspace(0, tk, 41)
        for a, b in zip(edges[:-1], edges[1:]):
            x, w = 0.5 * (a + b) + 0.5 * (b - a) * xg, 0.5 * (b - a) * wg
            tot += np.sum(w2[:, None] * np.sin(lam[:, None] * (tk - x[None, :])) * (p.vector_potential(x) * w)[None, :])
        ref.append(-2 * tot)
    P = out["momentum"]
    assert np.max(np.abs(P)) > 1e-4 and np.max(np.abs(P - np.array(ref))) < 1e-6 * np.max(np.abs(P))


# ------------------------------------------------------------------------------------ irECS for the particle
def test_irecs_tdcis_one_electron_cross_section_is_exact():
    """Hydrogen, one spin-orbital hole, the particle on the irECS basis (R0 30, theta 0.4, 30 Laguerre functions): the
    length- and velocity-form cross-sections of the complex-scaled resolvent equal the exact (Stobbe) ones of
    tdse3d.continuum to 1e-7 for photoelectron momenta 0.32 to 1.73 (4e-9 observed), down where the CAP of the test of cell tdcis-single-orbital
    reflects."""
    H = Coulomb(1.0)
    w = np.array([0.55, 0.6, 0.8, 1.0, 1.5, 2.0])
    k6 = photoionization_cross_section(H, 1, 0, w)["sigma"]
    g = FEDVRGrid(np.arange(0, 40.0 + 1e-9, 2.0), 10)
    e = TDCIS(CentralPotentialReference(H, g), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=1,
              parity=-1, gauge="velocity", ecs={"R0": 30.0, "theta": 0.4, "n_inf": 30, "alpha": 0.5})
    Hm = e.hamiltonian_matrix()
    for form in ("length", "velocity"):
        assert np.max(np.abs(e.cross_section(w, form=form, H=Hm)["sigma"] / k6 - 1)) < 1e-7


def test_irecs_tdcis_propagation_is_the_irecs_tdse():
    """Hydrogen in a two-cycle pulse on one irECS basis: the TDCIS particle (CFM4 with Arnoldi exponentials, cut at
    Re e < 30) and ECSVelocityAtom (Crank-Nicolson, second order) give the same inner norm at every sample (1e-7 at dt
    0.025, the atom's error about 2e-8), their dipoles differ by the atom's propagator error (the deviations at dt 0.05
    and 0.025 in the ratio 4 within 15 %), and the inner norm never exceeds 1 (1e-9)."""
    from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    H = Coulomb(1.0)
    bounds = np.arange(0, 40.0 + 1e-9, 2.0)
    sc = {"R0": 30.0, "theta": 0.4, "n_inf": 30, "alpha": 0.5}
    p = LibraryPulse(0.05, 0.5, 2.0)
    post, n_t = 10.0, 40
    T = p.tau + post
    n_out = int(round(T / p.tau * n_t))
    ts = np.arange(n_out * 4 + 1) * (T / n_out / 4)
    e = TDCIS(CentralPotentialReference(H, FEDVRGrid(bounds, 10)), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital",
              coupling="none", l_max=1, e_cut=30.0, gauge="velocity", ecs=sc)
    r = e.run(p, ts, observe_every=4, tol=1e-12)
    a = ECSVelocityAtom(H, basis=ECSRadialBasis(bounds, 10, **sc), l_max=1)
    errs = []
    for dt in (0.05, 0.025):
        o = a.run(p, dt=dt, pts_per_cycle=n_t // 2, post_time=post)
        n = o["norm_inner"].size
        assert np.max(np.abs(o["t"] - r["t"][:n])) < 1e-12
        errs.append(np.max(np.abs(o["dipole"] - r["dipole"][:n])))
    assert np.max(np.abs(o["norm_inner"] - r["norm"][:n])) < 1e-7 and 1 - r["norm"][-1] > 1e-5
    assert abs(errs[0] / errs[1] / 4 - 1) < 0.15
    assert r["norm"].max() < 1 + 1e-9


def test_irecs_tdcis_many_electron_cross_section_against_the_cap(neon):
    """Neon with interchannel coupling: irECS beyond R0 = 40 (the continued exchange tails and -(Z - N)/z) and the CAP
    of a box of 150 give the length-form cross-section within 1e-3 and the velocity form within 5e-3 over 20-110 eV
    (two absorbers, two truncations of the virtual space); the two forms differ by about 25 % in CIS, by about 1e-3 in
    either absorber."""
    g = atomic_grid(10, 150.0, order=8, growth=1.5, h_max=2.0)
    hf = hartree_fock("Ne", grid=g)
    w = np.array([1.5, 2.0, 2.5, 3.0, 4.0])
    kw = dict(l_max=2, coupling="full", e_cut=10.0, parity=-1)
    cap = TDCIS(hf, [(2, 0), (2, 1)], cap=(80.0, 3e-4, 2), **kw)
    R0 = float(g.bounds[np.argmin(np.abs(g.bounds - 40.0))])
    ecs = TDCIS(hf, [(2, 0), (2, 1)], gauge="velocity", ecs={"R0": R0, "theta": 0.4, "n_inf": 30, "alpha": 0.5}, **kw)
    sig = {(name, f): eng.cross_section(w, form=f)["sigma"] for name, eng in (("cap", cap), ("ecs", ecs)) for f in ("length", "velocity")}
    assert np.max(np.abs(sig[("ecs", "length")] / sig[("cap", "length")] - 1)) < 1e-3
    assert np.max(np.abs(sig[("ecs", "velocity")] / sig[("cap", "velocity")] - 1)) < 5e-3
    assert np.all(np.abs(sig[("ecs", "velocity")] / sig[("ecs", "length")] - 1) > 0.2)
