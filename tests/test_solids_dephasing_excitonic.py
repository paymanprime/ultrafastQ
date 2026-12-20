"""Microscopic dephasing (solids.dephasing) and the excitonic SBE (solids.excitonic); consistency cell
sbe-dephasing-houston (the Wannier dephasing fix against the Houston gauge) and excitonic-sbe-identity (the excitonic
SBE without interaction against the SBE)."""
import numpy as np
import pytest

from ultrafastq.solids import haldane, rice_mele, sbe_velocity_gauge
from ultrafastq.solids.dephasing import (
    BandShifted,
    WannierGrid,
    averaged_occupations,
    band_clusters,
    high_order_floor,
    intraband_weights,
    phonon_jitter_ensemble,
    relax_band_basis,
    sbe_velocity_gauge_dephasing,
)
from ultrafastq.solids.excitonic import (
    BoxKernel,
    LatticeKernel,
    ParabolicTwoBand,
    box_grid,
    coulomb_2d,
    epstein_zeta_half,
    keldysh_2d,
    peak_frequency,
    sbe_excitonic,
    soft_coulomb_1d,
    wannier_equation,
)

W = 0.014


def _pulse(E0, n_cycles, w=W):
    T = n_cycles * 2 * np.pi / w

    def f(t):
        t = np.asarray(t, float)
        return E0 * np.sin(np.pi * t / T) ** 2 * np.cos(w * t)
    return f, T


def _rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))


# ------------------------------------------------------------------------------------------ (a) the reduced operators
def test_subspace_and_smooth_relaxation_are_basis_independent_at_a_degeneracy():
    """Exact identities: subspace labels and Gaussian weights (Thuemmler et al., Eqs. 28-29) on given energies; at an
    exact degeneracy (straddling the Fermi level) the reduced operators give the same density matrix for any basis of
    the degenerate subspace (round-off, 1e-14), while the plain operator depends on it (by more than 1e-3)."""
    assert band_clusters(np.array([[0.0, 0.3, 0.3 + 1e-4, 1.0]]), 1e-3).tolist() == [[0, 1, 1, 2]]
    assert intraband_weights(np.array([[0.0, 0.01]]), "smooth", width=0.01)[0, 0, 1] == pytest.approx(np.exp(-1.0), rel=1e-15)
    g = intraband_weights(np.array([[0.0, 0.3, 0.3]]), "subspace", tolerance=1e-3)
    assert np.allclose(averaged_occupations(g, np.array([1.0, 1.0, 0.0])), [[1.0, 0.5, 0.5]], atol=1e-15)
    rng = np.random.default_rng(3)
    V, _ = np.linalg.qr(rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))
    Wr, _ = np.linalg.qr(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    V2 = V.copy()
    V2[:, 1:] = V[:, 1:] @ Wr                                         # another basis of the degenerate pair
    X = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    rho = X @ X.conj().T
    rho /= np.trace(rho)
    E = np.array([[0.0, 0.3, 0.3]])
    out = {}
    for kind in ("plain", "subspace", "smooth"):
        res = []
        for B in (V, V2):
            rb = (B.conj().T @ rho @ B)[None]
            rb = relax_band_basis(rb, E, 7.0, T2=50.0, T1=300.0, occ=np.array([1.0, 1.0, 0.0]), kind=kind, tolerance=1e-3,
                                  width=1e-3)
            res.append(B @ rb[0] @ B.conj().T)
        out[kind] = float(np.max(np.abs(res[0] - res[1])))
    assert out["subspace"] < 1e-14 and out["smooth"] < 1e-14 and out["plain"] > 1e-3


def test_every_variant_reduces_to_the_coherent_sbe():
    """T2 = inf (rate 0 for the distance form): every variant equals the coherent run to round-off (1e-12 of max |j|);
    the deviation is linear in 1/T2 (ratio 10 between T2 = 1e5 and 1e6 within 5 %: the quadratic term is T/T2 ~ 1e-2
    relative)."""
    m = rice_mele(separation=2.0)
    f, T = _pulse(0.004, 1.0)
    t = np.linspace(0.0, T, 241)
    coh = sbe_velocity_gauge(m, f, t, n_k=8)["current"]
    for kw in (dict(dephasing="plain", T2=np.inf), dict(dephasing="subspace", T2=np.inf, T1=np.inf),
               dict(dephasing="smooth", T2=np.inf), dict(dephasing="distance", rate=lambda d: 0.0 * d),
               dict(dephasing="distance", rate=lambda d: 0.0 * d, target="interband")):
        assert _rel(sbe_velocity_gauge_dephasing(m, f, t, n_k=8, **kw)["current"], coh) < 1e-12
    dev = [np.max(np.abs(sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="smooth", T2=T2)["current"] - coh))
           for T2 in (1e5, 1e6)]
    assert 9.5 < dev[0] / dev[1] < 10.5


def test_reduced_operators_equal_the_plain_one_for_nondegenerate_bands():
    """Rice-Mele (gap 0.072 hartree, 78 times the 25 meV width): subspace and smooth equal plain to round-off (1e-12);
    the plain kind is sbe_velocity_gauge bit for bit."""
    m = rice_mele()
    f, T = _pulse(0.004, 1.5)
    t = np.linspace(0.0, T, 361)
    ref = sbe_velocity_gauge(m, f, t, n_k=8, T2=200.0, T1=1000.0)
    plain = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, T2=200.0, T1=1000.0)
    assert np.array_equal(plain["current"], ref["current"]) and np.array_equal(plain["conduction_population"], ref["conduction_population"])
    for kind in ("subspace", "smooth"):
        r = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, T2=200.0, T1=1000.0, dephasing=kind)
        assert _rel(r["current"], ref["current"]) < 1e-12


def test_c13_wannier_dephasing_agrees_with_the_houston_gauge():
    """Cell sbe-dephasing-houston: the Wannier (velocity-gauge, orbital-basis) propagator with the smooth operator
    against the band-basis (Houston) solver sbe_bands at T2 = 200 a.u., same 16 k points, Rice-Mele. Stated
    discretization error: the step-halving (Richardson) estimates of both solvers, |j(dt) - j(dt/2)|/3 each; the
    difference at dt/2 must lie within their sum, and fall at second order (ratio 3 to 5.5 when dt halves)."""
    from ultrafastq.solids.band_models import BandModel
    from ultrafastq.solids.sbe_bands import sbe_band_basis
    m = rice_mele()
    f, T = _pulse(0.004, 2.0)
    bm = BandModel.from_tight_binding(m, n_tab=2048)
    K = -0.5 * bm.period + bm.period * np.arange(16) / 16
    res = {}
    for ppc in (150, 300):
        t = np.linspace(0.0, T, 2 * ppc + 1)
        rec = ppc // 150
        jh = -sbe_band_basis(bm, f, t, n_k=16, T2=200.0, record_every=rec)["j_total"] / bm.period
        jw = sbe_velocity_gauge_dephasing(m, f, t, k_points=K[:, None], dephasing="smooth", T2=200.0, record_every=rec)["current"]
        res[ppc] = (jh, jw)
    scale = np.max(np.abs(res[300][0]))
    d1 = np.max(np.abs(res[150][1] - res[150][0])) / scale
    d2 = np.max(np.abs(res[300][1] - res[300][0])) / scale
    err_w = np.max(np.abs(res[150][1] - res[300][1])) / 3 / scale
    err_h = np.max(np.abs(res[150][0] - res[300][0])) / 3 / scale
    assert d2 <= err_w + err_h and 3.0 < d1 / d2 < 5.5


def test_reduced_operator_removes_the_floor_of_a_narrow_crossing():
    """SSH chain with an avoided crossing of 2.7 meV at the zone edge, T2 = 200 a.u.: the plain operator turns the
    diabatic passages into kinks and raises a flat floor of |omega j|^2 at harmonic orders 40-80 (every step recorded at
    400 steps per cycle: no aliasing below order 200); the smooth and subspace operators (25 meV) lower it by more than an
    order of magnitude, and the smooth floor is converged in the step (within 25 % at 800 steps per cycle)."""
    eps = 2.5e-5
    m = rice_mele(t1=0.05 + eps, t2=0.05 - eps, delta=0.0)
    f, T = _pulse(0.003, 2.0)
    floor = {}
    for kind, ppc in (("plain", 400), ("smooth", 400), ("subspace", 400), ("smooth", 800)):
        t = np.linspace(0.0, T, 2 * ppc + 1)
        r = sbe_velocity_gauge_dephasing(m, f, t, n_k=16, dephasing=kind, T2=200.0, record_every=ppc // 400)
        floor[kind, ppc] = high_order_floor(r["t"], r["current"], W, orders=(40.0, 80.0))["mean"]
    assert floor["plain", 400] > 10 * floor["smooth", 400] and floor["plain", 400] > 10 * floor["subspace", 400]
    assert abs(floor["smooth", 800] / floor["smooth", 400] - 1) < 0.25


# ------------------------------------------------------------------------------------- (b) distance-dependent dephasing
def test_wannier_grid_multiplication_is_the_lattice_sum():
    """The FFT of WannierGrid.multiply equals the explicit double sum (1/N) sum_j sum_R f_ab(R) exp(i (k_n - k_j) . r)
    X_ab(k_j) to round-off (1e-12), in 1D with displaced orbitals and on the oblique honeycomb lattice."""
    rng = np.random.default_rng(7)
    for model, n in ((rice_mele(separation=2.5), 10), (haldane(t1=0.1, t2=0.02, M=0.05, d=2.68), 5)):
        g = WannierGrid(model, n)
        b, d, N = model.n_bands, model.dim, g.n_points
        X = rng.standard_normal((N, b, b)) + 1j * rng.standard_normal((N, b, b))
        fac = rng.standard_normal(g.shape + (b, b))
        idx = np.stack(np.meshgrid(*[np.arange(m) for m in g.shape], indexing="ij"), -1).reshape(-1, d)
        r = (idx @ model.lattice)[:, None, None, :] + (model.positions[None, :, :] - model.positions[:, None, :])[None]
        q = g.k[:, None, :] - g.k[None, :, :]
        kern = np.einsum("njmab,mab->njab", np.exp(1j * np.einsum("njd,mabd->njmab", q, r)), fac.reshape(-1, b, b))
        direct = np.einsum("njab,jab->nab", kern, X) / N
        assert np.max(np.abs(g.multiply(X, fac) - direct)) < 1e-12 * np.max(np.abs(direct))


def test_distance_dephasing_with_a_constant_rate_is_the_uniform_operator():
    """gamma(d) = 1/T2 for every separation: the equilibrium form (Cardenas et al.) is the band-basis operator with
    T1 = T2, the interband form (Brown et al.) the one with T2 alone (round-off, 1e-12); with a distance-dependent rate
    the trace is conserved (1e-12)."""
    m = rice_mele(separation=2.0)
    f, T = _pulse(0.004, 1.0)
    t = np.linspace(0.0, T, 241)
    eq = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="distance", rate=lambda d: 0.0 * d + 1 / 150.0)
    assert _rel(eq["current"], sbe_velocity_gauge(m, f, t, n_k=8, T2=150.0, T1=150.0)["current"]) < 1e-12
    ib = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="distance", rate=lambda d: 0.0 * d + 1 / 150.0, target="interband")
    assert _rel(ib["current"], sbe_velocity_gauge(m, f, t, n_k=8, T2=150.0)["current"]) < 1e-12
    cut = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="distance",
                                       rate=lambda d: np.where(d >= 16.0, 2.4e-3 * (d - 16.0) / 8.0, 0.0))
    assert np.max(np.abs(cut["trace"] - 1)) < 1e-12


# ------------------------------------------------------------------------------------------- (c) the phonon-jitter ensemble
def test_band_shifted_velocity_and_the_inhomogeneous_dephasing_of_dimers():
    """BandShifted: the velocity is the k-derivative of the shifted Hamiltonian (central differences, 1e-7).  A
    crystal of isolated dimers (flat bands, a two-level system per cell) with the upper band shifted by sigma u, u ~ N(0, 1):
    the Gauss-Hermite coherent average of the currents is the closed-form Gaussian-dephased linear response,
    j(t) = 2 |mu|^2 int E(t') S'(t - t') dt', S(tau) = sin(w0 tau) exp(-sigma^2 tau^2 / 2), within the time-step error
    (1.5 times the step-halving estimate of the central shot) plus 1e-4 (12 nodes: 2.5e-5 for sigma tau <= 3)."""
    base = rice_mele(separation=1.5)
    sh = BandShifted(base, [0.002, -0.003])
    k = np.array([[0.11], [0.31]])
    num = (sh.H(k + 1e-6) - sh.H(k - 1e-6)) / 2e-6
    assert np.max(np.abs(sh.grad_H(k)[:, 0] - num)) < 1e-7
    Delta, J, s, sig = 0.06, 0.03, 2.0, 0.015
    m = rice_mele(t1=J, t2=0.0, delta=Delta, separation=s)
    w0 = np.sqrt(Delta**2 + 4 * J**2)
    E0, tc, tau = 1e-5, 100.0, 15.0

    def field(t):
        t = np.asarray(t, float)
        return E0 * np.exp(-((t - tc) ** 2) / (2 * tau**2)) * np.cos(w0 * (t - tc))
    t = np.arange(0.0, tc + 3.0 / sig + 0.5, 1.0)
    kp = np.array([[0.0]])
    ens = phonon_jitter_ensemble(m, field, t, shifts=[0.0, sig], kind="bands", n_shots=12, k_points=kp, record_every=2)
    E, V = m.bands(kp)
    mu = s * np.conj(V[0, 1, 1]) * V[0, 1, 0]
    tq = np.arange(0.0, t[-1] + 1e-9, 0.05)
    Eq = field(tq)
    jan = np.zeros(ens["t"].size)
    for i, ti in enumerate(ens["t"]):
        n = int(round(ti / 0.05)) + 1
        x = ti - tq[:n]
        Sp = (w0 * np.cos(w0 * x) - sig**2 * x * np.sin(w0 * x)) * np.exp(-0.5 * sig**2 * x**2)
        jan[i] = 2 * abs(mu) ** 2 * np.trapezoid(Eq[:n] * Sp, tq[:n])
    err = _rel(ens["current"], jan)
    one = [sbe_velocity_gauge_dephasing(m, field, np.arange(0.0, t[-1] + 0.25, dt), k_points=kp, record_every=rec)["current"]
           for dt, rec in ((1.0, 2), (0.5, 4))]
    step_err = np.max(np.abs(one[0] - one[1])) * 4 / 3 / np.max(np.abs(jan))
    assert err < 1.5 * step_err + 1e-4


# --------------------------------------------------------------------------------------------------- the excitonic SBE
def test_c14_excitonic_sbe_without_interaction_is_the_sbe():
    """Cell excitonic-sbe-identity: with V = 0 (the soft-Coulomb kernel scaled by zero, through the full
    predictor-corrector) the excitonic SBE is sbe_velocity_gauge bit for bit, coherent and with T2, T1, and the
    smooth-dephasing propagator bit for bit with the smooth operator."""
    m = rice_mele(separation=2.0)
    f, T = _pulse(0.004, 1.5)
    t = np.linspace(0.0, T, 301)
    zero = soft_coulomb_1d(0.3, 8.0, 100.0).scaled(0.0)
    for kw in ({}, dict(T2=200.0, T1=1000.0)):
        ref = sbe_velocity_gauge(m, f, t, n_k=8, **kw)
        r = sbe_excitonic(m, f, t, interaction=zero, n_k=8, **kw)
        assert np.array_equal(r["current"], ref["current"]) and np.array_equal(r["conduction_population"], ref["conduction_population"])
    ref = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, T2=200.0, dephasing="smooth")
    r = sbe_excitonic(m, f, t, interaction=zero, n_k=8, T2=200.0, dephasing="smooth")
    assert np.array_equal(r["current"], ref["current"])


def test_kernels_and_the_mixed_gauge_continuum_path():
    """Exact identities: the FFT convolutions of the lattice and box kernels equal their dense matrices, which the
    Wannier equation uses (round-off, 1e-12); the sparse (Lanczos) and dense Tamm-Dancoff solutions agree (1e-9); cell
    excitonic-sbe-identity in the mixed gauge: the parabolic two-band model on a 1D box grid with V = 0 is
    sbe_velocity_gauge bit for bit, and with V the trace is conserved (1e-12)."""
    rng = np.random.default_rng(5)
    m = rice_mele(separation=2.0)
    V1 = soft_coulomb_1d(0.5, 2.0, 10.0)
    for K in (LatticeKernel(m, V1, 12), BoxKernel(V1, box_grid(1.5, 24, 1))):
        N = K.n_points
        X = rng.standard_normal((N, 2, 2)) + 1j * rng.standard_normal((N, 2, 2))
        direct = np.einsum("njab,jab->nab", np.broadcast_to(K.dense(), (N, N, 2, 2)), X)
        assert np.max(np.abs(K.convolve(X) - direct)) < 1e-12 * np.max(np.abs(direct))
    LK = LatticeKernel(m, V1, 12)
    dense = wannier_equation(m, LK, tda=True)["energies"][:3]
    sparse = wannier_equation(m, LK, tda=True, method="sparse", n_states=3)["energies"]
    assert np.max(np.abs(dense - sparse)) < 1e-9
    pb = ParabolicTwoBand(gap=0.1, mass_e=0.5, mass_h=0.8, dipole=2.0, dim=1)
    BK = BoxKernel(V1.scaled(0.0), box_grid(0.6, 16, 1))
    f, T = _pulse(0.002, 1.0, w=0.05)
    t = np.linspace(0.0, T, 301)
    ref = sbe_velocity_gauge(pb, f, t, k_points=BK.k)
    r = sbe_excitonic(pb, f, t, kernel=BK)
    assert np.array_equal(r["current"], ref["current"]) and np.array_equal(r["conduction_population"], ref["conduction_population"])
    rv = sbe_excitonic(pb, f, t, kernel=BoxKernel(V1, box_grid(0.6, 16, 1)))
    assert np.max(np.abs(rv["trace"] - 1)) < 1e-12 and np.max(rv["sigma_max"]) > 0


def test_exchange_terms_identities():
    """Exact identities: the exchange current of the full Fock term vanishes, sum_k Tr[rho grad Sigma[rho]] = 0 (an
    internal force; round-off, 1e-13 of the sum of the magnitudes of its terms); the Wannier equation with V = 0
    returns the transition energies (round-off); the excitonic SBE with V conserves the trace (1e-12) and converges at
    second order in dt (errors of dt and dt/2 against dt/4 in the ratio 5, within 12 %)."""
    m = rice_mele(separation=2.0)
    K = LatticeKernel(m, soft_coulomb_1d(0.3, 8.0, 100.0), 12)
    rng = np.random.default_rng(1)
    X = rng.standard_normal((12, 2, 2)) + 1j * rng.standard_normal((12, 2, 2))
    rho = X @ np.conj(np.swapaxes(X, 1, 2))
    G = K.convolve_gradient(rho, np.array([1.0]))
    force = np.einsum("kab,kba->", rho, G)
    assert abs(force) < 1e-13 * np.sum(np.abs(rho * np.swapaxes(G, 1, 2)))
    w0 = wannier_equation(m, LatticeKernel(m, soft_coulomb_1d(0.3, 8.0, 100.0).scaled(0.0), 12))
    E, _ = m.bands(K.k)
    assert np.max(np.abs(np.sort(w0["energies"]) - np.sort(E[:, 1] - E[:, 0]))) < 1e-14
    f, T = _pulse(0.004, 1.0)
    cur = {}
    for n in (201, 401, 801):
        r = sbe_excitonic(m, f, np.linspace(0.0, T, n), kernel=K, record_every=(n - 1) // 200)
        assert np.max(np.abs(r["trace"] - 1)) < 1e-12
        cur[n] = r["current"]
    e1, e2 = np.max(np.abs(cur[201] - cur[801])), np.max(np.abs(cur[401] - cur[801]))
    assert 4.4 < e1 / e2 < 5.6                                   # (15/16) / (3/16) = 5 for second order


def test_exciton_line_of_the_sbe_is_the_wannier_eigenvalue():
    """Weak-field linear absorption: the line of the excitonic SBE below the gap (Rice-Mele, soft Coulomb s = 0.5,
    a = 8 bohr, lambda = 100 bohr, 16 k points) converges at second order in dt (ratio 3 to 5 between dt = 2 and 1) to
    the lowest eigenvalue of the full linearized problem on the same grid with the same V; the Richardson value agrees
    within 2e-6 hartree (window leakage ~1e-8 and O(dt^4) ~1e-7 a priori), which resolves the Tamm-Dancoff shift."""
    m = rice_mele()
    K = LatticeKernel(m, soft_coulomb_1d(0.5, 8.0, 100.0), 16)
    full = wannier_equation(m, K)
    tda = wannier_equation(m, K, tda=True)
    ex = float(full["energies"][0])
    assert full["oscillator"][0] == pytest.approx(full["oscillator"][:3].max()) and full["binding"][0] > 0.03
    assert abs(float(tda["energies"][0]) - ex) > 5e-6
    A0, tc, tau, wc = 1e-5, 120.0, 20.0, 0.04

    def field(t):                                     # E = -dA/dt of a Gaussian vector potential: A returns to zero
        t = np.asarray(t, float)
        g = np.exp(-((t - tc) ** 2) / (2 * tau**2))
        return -A0 * g * (wc * np.cos(wc * (t - tc)) - (t - tc) / tau**2 * np.sin(wc * (t - tc)))
    om = {}
    for dt in (2.0, 1.0):
        t = np.arange(0.0, 1850.0 + dt / 2, dt)
        r = sbe_excitonic(m, field, t, kernel=K, record_every=int(round(4.0 / dt)))
        om[dt] = peak_frequency(r["t"], r["current"], (0.02, 0.05), t_start=250.0)["omega"]
    assert 3.0 < (om[2.0] - ex) / (om[1.0] - ex) < 5.0
    assert abs((4 * om[1.0] - om[2.0]) / 3 - ex) < 2e-6


def test_two_dimensional_coulomb_binding_approaches_four_rydberg():
    """Closed forms: the corrected weight -Z(1/2) h of the square grid (Z = 4 zeta(1/2) beta(1/2), mpmath) makes the
    trapezoidal rule for int exp(-q^2)/q d^2q = pi^(3/2) third order (error ratio 8 +- 1 when h halves); the 2D
    two-band parabolic model (mu = 1, eps = 1: Ry* = 1/2) on box grids of spacing 0.5 and half-widths 8, 16, 32 binds
    the 1s exciton by E_g - E_1 rising towards 4 Ry*, the truncation error falls as 1/L^2 (ratio 3 to 5 from L = 16 to
    32), and the 1/L^2 extrapolation lies within 0.5 % of 4 Ry* (bounded a priori by the last error, 0.6 %)."""
    mpmath = pytest.importorskip("mpmath")
    assert abs(epstein_zeta_half(np.eye(2)) - float(4 * mpmath.zeta(0.5) * mpmath.dirichlet(0.5, [0, 1, 0, -1]))) < 1e-12
    Z = epstein_zeta_half(np.eye(2))
    errs = []
    for h in (0.5, 0.25, 0.125):
        ax = h * np.arange(-int(7 / h), int(7 / h) + 1)
        X, Y = np.meshgrid(ax, ax, indexing="ij")
        q = np.hypot(X, Y)
        s = np.sum(np.where(q > 0, np.exp(-(q**2)) / np.where(q > 0, q, 1.0), 0.0)) * h * h - h * Z
        errs.append(abs(s - np.pi**1.5))
    assert 7.0 < errs[0] / errs[1] < 9.0 and 7.0 < errs[1] / errs[2] < 9.0
    m = ParabolicTwoBand(gap=1.0, mass_e=2.0, mass_h=2.0, dim=2)
    V = coulomb_2d(1.0)
    eb = {}
    for L in (8.0, 16.0, 32.0):
        r = wannier_equation(m, BoxKernel(V, box_grid(L, int(4 * L), 2)), tda=True, method="sparse", n_states=1)
        eb[L] = (1.0 - float(r["energies"][0])) / 0.5                  # E_g - E_1 in Ry*
    assert eb[8.0] < eb[16.0] < eb[32.0] < 4.0
    assert 3.0 < (4 - eb[16.0]) / (4 - eb[32.0]) < 5.0
    assert abs((4 * eb[32.0] - eb[16.0]) / 3 - 4.0) < 0.02


def test_sparse_box_grid_solver_converges_for_several_states():
    """On the 2D Coulomb box grid of half-width 16 and 64 points per dimension it stalled for 3 and 5 states (the
    degenerate 2p pair) with scipy's warning "not reaching the requested tolerance" (largest residuals 5.9e-7 and
    1.6e-7); the states agree with the dense Tamm-Dancoff solution."""
    import warnings
    m = ParabolicTwoBand(gap=1.0, mass_e=2.0, mass_h=2.0, dim=2)
    K = BoxKernel(coulomb_2d(1.0), box_grid(16.0, 64, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r3 = wannier_equation(m, K, tda=True, method="sparse", n_states=3)
        r5 = wannier_equation(m, K, tda=True, method="sparse", n_states=5)
    assert r3["max_residual"] <= 1e-7 and r5["max_residual"] <= 1e-7
    assert abs(r5["energies"][1] - r5["energies"][2]) < 1e-9 and np.max(np.abs(r3["energies"] - r5["energies"][:3])) < 1e-9
    small = BoxKernel(coulomb_2d(1.0), box_grid(4.0, 16, 2))
    dense = wannier_equation(m, small, tda=True, n_states=5)["energies"]
    sparse = wannier_equation(m, small, tda=True, method="sparse", n_states=5)
    assert np.max(np.abs(dense - sparse["energies"])) < 1e-9 and sparse["max_residual"] <= 1e-7


def test_interaction_closed_forms():
    """The 1D soft-Coulomb transform 2 s K0(a sqrt(q^2 + kappa^2)) (Gradshteyn and Ryzhik 3.961.2) against a direct
    quadrature (1e-8); the Rytova-Keldysh potential tends to 1/(eps r) at large r (1e-3 at r = 400 r0/eps) and to
    -(1/r0)[ln(eps r/(2 r0)) + gamma] at small r (1e-3 at r = 1e-3 r0/eps)."""
    from scipy.integrate import quad
    V = soft_coulomb_1d(0.7, 3.0, 20.0)
    for q in (0.0, 0.2, 1.1):
        def pot(x):
            return float(V.potential(np.array([x]))[0])
        num = 2 * (quad(pot, 0.0, np.inf, limit=400)[0] if q == 0 else quad(pot, 0.0, np.inf, weight="cos", wvar=q)[0])
        assert abs(num - float(V.momentum(np.array(q)))) < 1e-8
    Kd = keldysh_2d(r0=10.0, epsilon=2.0)
    far = 400 * 10.0 / 2.0
    assert abs(float(Kd.potential(np.array([far]))[0]) * 2.0 * far - 1) < 1e-3
    near = 1e-3 * 10.0 / 2.0
    approx = -(1 / 10.0) * (np.log(2.0 * near / 20.0) + np.euler_gamma)
    assert abs(float(Kd.potential(np.array([near]))[0]) / approx - 1) < 1e-3
