"""The minimal diffusion gauge of the positive-P representation (Takagi factor of the normally ordered covariance),
Gauss-Hermite quadrature of positive-P averages and the existence of an average (CF)."""
import numpy as np
import pytest

from ultrafastq.phasespace import displaced_squeezed, product, squeezed_vacuum, squeezing_for_nbar, thermal
from ultrafastq.phasespace.diagnostics import growth_exponent
from ultrafastq.phasespace.gaussian import takagi
from ultrafastq.qhhg.routes import run_route


@pytest.mark.parametrize("n", [1, 2, 5])
def test_takagi_factorization_of_complex_symmetric_matrices(n):
    rng = np.random.default_rng(n)
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    C = A + A.T
    W, s = takagi(C)
    assert np.abs(W @ np.diag(s) @ W.T - C).max() < 1e-12 * np.abs(C).max()
    assert np.abs(W.conj().T @ W - np.eye(W.shape[1])).max() < 1e-12
    assert np.allclose(s, np.linalg.svd(C, compute_uv=False)[: s.size])


def test_takagi_with_degenerate_singular_values():
    sv = squeezed_vacuum(squeezing_for_nbar(3.0))
    st = product([sv, sv, displaced_squeezed(0.5 + 0.2j, 0.4, 0.3)])
    C = st.normal_pair_covariance()
    W, s = takagi(C)
    assert np.abs(W @ np.diag(s) @ W.T - C).max() < 1e-12 * np.abs(C).max()
    with pytest.raises(ValueError):
        takagi(np.array([[1.0, 2.0], [0.0, 1.0]]))


@pytest.mark.parametrize("state", [displaced_squeezed(1.3 + 0.4j, 0.5, 0.7), squeezed_vacuum(squeezing_for_nbar(5.0)),
                                   product([squeezed_vacuum(0.6), thermal(1.5)])])
def test_minimal_gauge_has_the_least_spread(state):
    C = state.normal_pair_covariance()
    nuclear = np.linalg.svd(C, compute_uv=False).sum()
    for gauge in ("minimal", "canonical"):
        mean, L = state.positive_p_factor(gauge)
        assert np.abs(L @ L.T - C).max() < 1e-12 * max(1.0, np.abs(C).max())
    spread_min = np.trace(state.positive_p_factor("minimal")[1] @ state.positive_p_factor("minimal")[1].conj().T).real
    spread_can = np.trace(state.positive_p_factor("canonical")[1] @ state.positive_p_factor("canonical")[1].conj().T).real
    assert abs(spread_min - nuclear) < 1e-10 * nuclear and spread_can > spread_min


def test_minimal_gauge_of_squeezed_vacuum_is_real():
    a, b, xi = squeezed_vacuum(squeezing_for_nbar(16.0)).sample_positive_p(50, np.random.default_rng(0), "minimal")
    assert np.abs(a.imag).max() < 1e-12 and np.abs(b.imag).max() < 1e-12 and xi.shape == (50, 2)


def test_canonical_factor_reproduces_the_sampler():
    st = displaced_squeezed(1.3 + 0.4j, 0.5, 0.7)
    a1, b1 = st.sample("P+", 500, np.random.default_rng(11))
    a2, b2, _ = st.sample_positive_p(500, np.random.default_rng(11), "canonical")
    assert np.abs(a1 - a2).max() < 1e-12 and np.abs(b1 - b2).max() < 1e-12


@pytest.mark.parametrize("gauge", ["minimal", "canonical"])
def test_positive_p_quadrature_is_exact_for_normal_moments(gauge):
    st = displaced_squeezed(1.3 + 0.4j, 0.5, 0.7)
    a, b, w, _ = st.positive_p_quadrature(6, gauge)
    for m, n in ((1, 1), (0, 2), (1, 2), (2, 2), (3, 2), (3, 3)):
        assert abs((w * b[:, 0] ** m * a[:, 0] ** n).sum() - st.normal_moment(m, n)) < 1e-11 * max(1.0, abs(st.normal_moment(m, n)))


def test_anisotropic_wigner_quadrature_counts():
    sv = squeezed_vacuum(squeezing_for_nbar(4.0))
    x, w = sv.quadrature("W", (20, 3))
    assert x.shape[0] == 60
    # <|alpha|^2>_W = nbar + 1/2, exact with any node count >= 2 per direction
    assert abs((w * np.abs(x[:, 0]) ** 2).sum() - 4.5) < 1e-12


def _bilinear(kappa):
    def F(a, b):
        a = np.asarray(a, complex).reshape(np.shape(a)[0], -1)
        b = np.asarray(b, complex).reshape(a.shape)
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(kappa * (a[:, :1] ** 2 - b[:, :1] ** 2))
    F.capabilities = frozenset({"complex_field"})
    return F


def test_an_average_that_exists_only_in_the_minimal_gauge():
    """<:exp(kappa (a^2 - a^dag^2)):> = (1 - 4 kappa^2 nbar)^(-1/2) for squeezed vacuum; the minimal gauge's growth
    exponent is c = 2 kappa sqrt(nbar), the canonical one's about sqrt(2) c: at c = 0.8 only the minimal quadrature
    converges, at c = 1.2 neither (no average)."""
    nbar = 4.0
    st = squeezed_vacuum(squeezing_for_nbar(nbar))
    for c, exists in ((0.3, (True, True)), (0.8, (True, False)), (1.2, (False, False))):
        F = _bilinear(c / (2 * np.sqrt(nbar)))
        rm = run_route("positive-p", F, st, method="quadrature", n_per_dim=40, gauge="minimal", tol=1e-6)
        rc = run_route("positive-p", F, st, method="quadrature", n_per_dim=12, gauge="canonical", tol=1e-6)
        assert (rm.validity.verdict == "valid", rc.validity.verdict == "valid") == exists
        if exists[0]:
            assert abs(rm.value[0] - (1 - c * c) ** -0.5) < 1e-9


def test_growth_exponent_of_the_bilinear_model():
    rng = np.random.default_rng(0)
    xi = rng.normal(size=(4000, 2))
    for c, verdict in ((0.3, "finite variance"), (0.7, "finite mean, infinite variance"), (1.2, "no average")):
        g = growth_exponent((1.0 + 0.2 * xi[:, 0] + c * xi[:, 0] * xi[:, 1])[:, None], xi)
        assert abs(g["g_max"] - c) < 1e-9 and g["verdict"] == verdict


def test_route_reports_the_excess_over_the_real_section():
    def tame(a, b):
        a = np.asarray(a, complex).reshape(np.shape(a)[0], -1)
        b = np.asarray(b, complex).reshape(a.shape)
        return (a[:, :1] * b[:, :1]) ** 2
    tame.capabilities = frozenset({"complex_field"})
    r = run_route("positive-p", tame, squeezed_vacuum(squeezing_for_nbar(2.0)), n=2000, rng=np.random.default_rng(3), n_check=50)
    assert r.provenance["gauge"] == "minimal" and r.extra["excess"]["n_check"] == 50
    assert "max_excess_over_real_section" in r.validity.diagnostics


# ------------------------------------------------------------------------ the trapezoid rule, the window, the split-P route
def test_trapezoid_rule_is_nested_and_exact_for_gaussian_moments():
    from ultrafastq.phasespace.gaussian import rule_nodes
    x, w = rule_nodes(161, "trapezoid", 12.0)            # spacing 0.15: the rule's error is exp(-2 pi^2 / h^2) ~ 1e-381
    xc, wc = rule_nodes(81, "trapezoid", 12.0)
    assert np.allclose(x[::2], xc, rtol=0, atol=1e-14) and abs(w.sum() - 1) < 1e-14
    for k, m in ((2, 1.0), (4, 3.0), (6, 15.0), (8, 105.0)):
        assert abs((w * x**k).sum() - m) < 1e-12 * m
    with pytest.raises(ValueError):
        rule_nodes(5, "simpson")


def test_trapezoid_positive_p_route_shares_the_nested_nodes():
    st = displaced_squeezed(0.4 + 0.2j, 0.5, 0.7)
    r = run_route("positive-p", _bilinear(0.1), st, method="quadrature", n_per_dim=(41, 41), gauge="minimal",
                  rule="trapezoid", tol=1e-8)
    assert r.provenance["n_evaluations"] == 41 * 41 and r.validity.verdict == "valid"
    rg = run_route("positive-p", _bilinear(0.1), st, method="quadrature", n_per_dim=(41, 7), gauge="minimal",
                   rule=("trapezoid", "gauss-hermite"), tol=1e-8)
    # the coarse grid is 21 x 5: its x nodes are fine nodes, and the Gauss-Hermite node 0 is common to 7 and 5 nodes
    assert abs(rg.value[0] - r.value[0]) < 1e-10 and rg.provenance["n_evaluations"] == 41 * 7 + 21 * 5 - 21


def test_windowed_continued_kernel_is_the_windowed_sfa_on_the_real_section():
    pytest.importorskip("numba")
    from ultrafastq.qo_core import FieldMap
    from ultrafastq.qo_core.adapters import sfa_positive_p_functional
    from ultrafastq.semiclassical.sfa import sfa_dipole_response
    from ultrafastq.semiclassical.sfa_complex import sfa_dipole_complex
    w, nc = 0.057, 4.0
    T = nc * 2 * np.pi / w
    fm = FieldMap(w, T, (lambda t: np.sin(np.pi * np.clip(np.asarray(t, float) / T, 0, 1)) ** 2,), (0.01,), 0.0)
    F = sfa_positive_p_functional(fm, 0.5, w, (3, 5, 7), n_cycles=nc, pts_per_cycle=120, excursion_max=1.0, backend="numba")
    a = np.array([[2.4 + 0.3j]])
    val = F(a, np.conj(a))[0]
    ref = sfa_dipole_response(fm.peak_field(a[0]), w, 0.5, n_cycles=nc, pts_per_cycle=120, depletion=False,
                              field_fn=fm.field_fn(a[0]), excursion_max=1.0)
    idx = np.searchsorted(ref["harmonics"], [3, 5, 7])
    assert np.max(np.abs(val.real / ref["spectrum"][idx] - 1)) < 1e-10
    f = fm.complex_field_fn(np.array([2.4 + 0.3j]), np.array([2.2 - 0.6j]))
    fp = fm.complex_field_fn(np.array([2.2 + 0.6j]), np.array([2.4 - 0.3j]))
    rn = sfa_dipole_complex(f, fp, w, 0.5, n_cycles=nc, pts_per_cycle=120, backend="numpy", excursion_max=1.25)
    rb = sfa_dipole_complex(f, fp, w, 0.5, n_cycles=nc, pts_per_cycle=120, backend="numba", excursion_max=1.25)
    assert np.max(np.abs(rb["dipole"] - rn["dipole"])) < 1e-12 * np.max(np.abs(rn["dipole"]))
    full = sfa_dipole_complex(f, fp, w, 0.5, n_cycles=nc, pts_per_cycle=120, backend="numba")
    long = sfa_dipole_complex(f, fp, w, 0.5, n_cycles=nc, pts_per_cycle=120, backend="numba", excursion_max=6.0, excursion_taper=1.0)
    assert np.array_equal(full["dipole"], long["dipole"])


def test_split_p_route_is_exact_for_polynomials_and_has_the_minimal_gauge_domain():
    st = squeezed_vacuum(squeezing_for_nbar(4.0))

    def quartic(a):
        a = np.asarray(a).reshape(len(a), -1)
        return np.abs(a[:, :1]) ** 4
    r = run_route("split-p", quartic, st, n_per_dim=6, n_series=7, radius=2.0)
    assert abs(r.value[0] - st.normal_moment(2, 2).real) < 1e-10 and r.validity.verdict == "valid"
    for c, ok in ((0.3, True), (1.2, False)):
        kappa = c / 4.0

        def G(a, kappa=kappa):
            a = np.asarray(a).reshape(len(a), -1)
            with np.errstate(over="ignore", invalid="ignore"):
                return np.exp(kappa * (a[:, :1] ** 2 - np.conj(a[:, :1]) ** 2))
        r = run_route("split-p", G, st, n_per_dim=40, n_series=15, radius=2.5, tol=1e-6)
        assert (r.validity.verdict == "valid") == ok
        if ok:
            assert abs(r.value[0] - (1 - c * c) ** -0.5) < 1e-7
    st2 = product([squeezed_vacuum(0.6), thermal(1.5)])

    def mixed(a):
        a = np.asarray(a).reshape(len(a), -1)
        return (np.abs(a[:, 0]) ** 2 * np.abs(a[:, 1]) ** 2 + np.abs(a[:, 0]) ** 4)[:, None]
    r = run_route("split-p", mixed, st2, n_per_dim=5, n_series=7, radius=2.0)
    exact = (st2.normal_moment(1, 1, 0) * st2.normal_moment(1, 1, 1) + st2.normal_moment(2, 2, 0)).real
    assert abs(r.value[0] - exact) < 1e-10 * exact and (r.provenance["n_positive"], r.provenance["n_negative"]) == (3, 1)
    with pytest.raises(ValueError):
        run_route("split-p", mixed, product([squeezed_vacuum(0.3)] * 3), n_per_dim=3)
