"""Uncertainty objects, phase-space states and their samplers, the Moyal expansion engine and the route
registry. Evidence classes: CF (closed form), IC (independent implementation)."""
import math

import numpy as np
import pytest

from ultrafastq.ensembles.ordering import antinormal_moment, normal_moment
from ultrafastq.phasespace import coherent, displaced_squeezed, squeezed_vacuum, squeezing_for_nbar, thermal
from ultrafastq.theory.expansion import DerivativeSpec, central_2d, local_jacobians, normal_order_average
from ultrafastq.uq import Budget, Contribution, UncertainValue, converge


# ------------------------------------------------------------------ A5: uncertainty objects
def test_budget_combines_statistical_and_numerical_and_keeps_model_ranges_apart():
    b = Budget((Contribution.symmetric("Monte Carlo", "statistical", 3.0), Contribution("grid", "numerical", 4.0, 0.0),
                Contribution("rate model", "model", 10.0, 20.0)))
    assert b.total() == (5.0, 3.0)
    assert b.total("linear") == (7.0, 3.0)
    assert b.ranges() == {"rate model": (10.0, 20.0)}
    with pytest.raises(ValueError):
        Budget((Contribution.symmetric("a", "statistical", 1), Contribution.symmetric("a", "numerical", 1)))
    with pytest.raises(ValueError):
        Contribution("x", "guess", 1, 1)


def test_converge_certifies_and_flags_an_exhausted_schedule():
    v, cert = converge(lambda n: 1 + 1 / n**2, "n", (2, 4, 8, 16, 32), 1e-2)
    assert cert.converged and cert.schedule == (2, 4, 8, 16, 32) and abs(v - (1 + 1 / 1024)) < 1e-15
    v, cert = converge(lambda n: float(n), "n", (1, 2, 3), 0.5)
    assert not cert.converged
    assert UncertainValue(1.0, Budget(), (cert,)).certified is False


def test_result_carries_uncertainty_keyword_only():
    from ultrafastq.results import Result
    b = Budget((Contribution.symmetric("Monte Carlo", "statistical", 0.1),))
    r = Result(scope="x", uncertainty=b)
    d = r.to_dict()
    assert d["uncertainty"]["contributions"][0]["name"] == "Monte Carlo" and d["certificates"] == ()


# ------------------------------------------------------------------ phase-space states
def test_squeezed_vacuum_covariances_and_positivity():
    r = squeezing_for_nbar(2.0)
    sv = squeezed_vacuum(r)                                   # theta = pi: anti-squeezed along x
    assert np.allclose(np.diag(sv.cov_real("W")), [0.25 * math.exp(2 * r), 0.25 * math.exp(-2 * r)])
    assert np.allclose(sv.cov_real("Q") - sv.cov_real("W"), 0.25 * np.eye(2))
    assert not sv.is_positive("P") and thermal(1.5).is_positive("P") and coherent(2.0).is_positive("P")


def test_wick_moments_against_closed_forms():
    r = squeezing_for_nbar(2.0)
    s, c = math.sinh(r), math.cosh(r)
    sv = squeezed_vacuum(r)
    assert abs(sv.normal_moment(1, 1) - s * s) < 1e-12
    assert abs(sv.normal_moment(2, 2) - (3 * s**4 + s * s)) < 1e-10
    assert abs(sv.normal_moment(0, 2) - s * c) < 1e-12               # <a a> = -e^{i pi} s c
    for k in (1, 2, 3):
        assert abs(sv.normal_moment(k, k).real - normal_moment("bsv", 2.0, k)) < 1e-8 * max(1, normal_moment("bsv", 2.0, k))


@pytest.mark.parametrize("state", [squeezed_vacuum(squeezing_for_nbar(2.0)), displaced_squeezed(1.3 + 0.4j, 0.5, 0.7)])
def test_positive_p_reproduces_normal_moments(state):
    a, b = state.sample("P+", 400_000, np.random.default_rng(11))
    for m, n in ((1, 1), (0, 2), (1, 2), (2, 2)):
        est = b**m * a**n
        se = est.std() / math.sqrt(est.size)
        assert abs(est.mean() - state.normal_moment(m, n)) < 4.5 * se


def test_gauss_hermite_quadrature_is_exact_for_polynomials():
    sv = squeezed_vacuum(squeezing_for_nbar(2.0))
    x, w = sv.quadrature("Q", 12)
    assert abs((w * np.abs(x[:, 0]) ** 4).sum() - antinormal_moment("bsv", 2.0, 2)) < 1e-9


# ------------------------------------------------------------------ A1: Moyal engine (CF checks)
@pytest.mark.parametrize("nbar", [0.5, 2.0, 5.0])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_husimi_series_of_k_photon_observables_terminates_and_is_exact(nbar, k):
    sv = squeezed_vacuum(squeezing_for_nbar(nbar))
    res = normal_order_average(lambda a: (np.abs(a[:, 0]) ** 2) ** k, sv, "Q", order=k, method="quadrature", n_per_dim=16,
                               spec=DerivativeSpec(rel_step=0.3, levels=3))
    exact = normal_moment("bsv", nbar, k)
    assert abs(res.value[0] / exact - 1) < {1: 1e-12, 2: 1e-11, 3: 1e-9}[k]          # rounding floor of nested differences
    # the first Husimi correction is k^2 <|alpha|^{2(k-1)}>_Q, the antinormal moment of order k-1 (Appendix A)
    assert abs(-res.terms[1][0] - k**2 * antinormal_moment("bsv", nbar, k - 1)) < 1e-7 * max(1.0, k**2 * antinormal_moment("bsv", nbar, k - 1))


def test_wigner_series_of_a_polynomial_is_exact_for_thermal_light():
    th = thermal(3.0)
    res = normal_order_average(lambda a: np.abs(a[:, 0]) ** 4, th, "W", order=2, method="quadrature", n_per_dim=12,
                               spec=DerivativeSpec(rel_step=0.3, levels=3))
    assert abs(res.value[0] - 2 * 3.0**2) < 1e-9                   # <a+^2 a^2> = 2 nbar^2 for thermal light


def test_wigner_moyal_against_the_positive_p_function_of_thermal_light():
    F = lambda a: 1.0 / (1.0 + np.exp(-(np.abs(a[:, 0]) ** 2 - 6.0) / 1.5))      # noqa: E731
    th = thermal(2.0)
    exact = normal_order_average(F, th, "P", method="quadrature", n_per_dim=40).value[0]
    w = normal_order_average(F, th, "W", order=1, method="quadrature", n_per_dim=40, spec=DerivativeSpec(rel_step=0.05, levels=3))
    assert abs(w.value[0] - exact) < 2 * abs(w.next_term[0])


def test_coherent_corrections_converge_to_the_point_value():
    F = lambda a: 1.0 / (1.0 + np.exp(-(np.abs(a[:, 0]) ** 2 - 6.0) / 1.5))      # noqa: E731
    co = coherent(2.6)
    exact = F(np.array([[2.6]]))[0]
    errs = [abs(normal_order_average(F, co, "W", order=o, method="quadrature", n_per_dim=40,
                                     spec=DerivativeSpec(rel_step=0.05, levels=3)).value[0] - exact) for o in (1, 2, 3)]
    assert errs[2] < errs[0]
    # the P function of a coherent state is a point: no series
    assert abs(normal_order_average(F, co, "P", method="quadrature", n_per_dim=8).value[0] - exact) < 1e-14


def test_the_first_correction_reuses_the_classical_values_and_a_richardson_subset():
    """The first Laplacian reuses F at the samples of the classical average, and DerivativeSpec(richardson_fraction)
    takes the second Richardson level on a subset only, where it measures the error of the first level (4.5 responses
    per sample for one mode at 1/8, against 8 at two levels everywhere)."""
    th = thermal(4.0)
    calls = []

    def F(a):
        calls.append(a.shape[0])
        return np.abs(a[:, 0]) ** 4 + np.cos(a[:, 0].real)
    full = normal_order_average(F, th, "W", order=1, n=128, rng=np.random.default_rng(3), spec=DerivativeSpec(levels=2), n_truncation=8)
    assert calls[:2] == [128, 2 * 4 * 128]                      # the classical values; the stencil without its centre
    calls.clear()
    spec = DerivativeSpec(levels=2, richardson_fraction=1 / 8)
    econ = normal_order_average(F, th, "W", order=1, n=128, rng=np.random.default_rng(3), spec=spec, n_truncation=8)
    assert calls[:2] == [128, 4 * 128 + 4 * 16]
    assert 0 < econ.deriv_error[0] and abs(econ.value[0] - full.value[0]) <= 3 * econ.deriv_error[0]
    assert spec.richardson_subset(128).size == 16 and spec.richardson_subset(40).size == 8 and spec.richardson_subset(8) is None
    assert DerivativeSpec().richardson_subset(128) is None


def test_local_jacobians_of_analytic_functionals():
    alpha = np.array([[1.2 - 0.3j], [0.4 + 0.9j]])
    G = lambda a: np.stack([a[:, 0] ** 2, a[:, 0] * np.conj(a[:, 0])], axis=1)   # noqa: E731
    J, L, g0, err = local_jacobians(G, alpha, np.full(2, 1e-3), levels=2)
    for s in range(2):
        a = alpha[s, 0]
        assert np.allclose(J[s, :, 0], [2 * a, np.conj(a)], atol=1e-9)
        assert np.allclose(L[s, :, 0], [0.0, a], atol=1e-9)


def test_central_2d_is_the_in_line_stencil():
    f = lambda dq, dp: np.array([np.exp(1j * dp) * (1 + dq) ** 3, (1 + dq) * np.cos(dp)])   # noqa: E731
    a0, d1, d2 = central_2d(f, 5e-3, 5e-3)
    hq = hp = 5e-3
    assert np.array_equal(d1[0], (f(hq, 0) - f(-hq, 0)) / (2 * hq))
    assert np.array_equal(d2[0, 1], (f(hq, hp) - f(hq, -hp) - f(-hq, hp) + f(-hq, -hp)) / (4 * hq * hp))


# ------------------------------------------------------------------ A0: drivers, registry, protocols
def test_driver_phase_space_states():
    from ultrafastq.drivers import BSVDriver, CoherentDriver, ThermalDriver
    ps = BSVDriver(1).phase_space(0.05, 0.057, nbar=1e12)
    assert abs(ps.cov_real("W")[0, 0] - (1e12 + 0.5)) / 1e12 < 1e-9 and ps.field_map.eps[0] == pytest.approx(0.05 / 2e6)
    assert BSVDriver(4).phase_space(0.05, 0.057, nbar=4e12).n_modes == 4
    assert BSVDriver(2, statistics="twin_beam").phase_space(0.05, 0.057, nbar=10.0).is_positive("P")
    assert CoherentDriver().phase_space(0.05, 0.057, nbar=9.0).mu[0] == pytest.approx(3.0)
    assert ThermalDriver().phase_space(0.05, 0.057, nbar=2.0).is_positive("P")


def test_field_map_real_and_complex_fields_agree_on_the_real_section():
    ps = squeezed_vacuum(squeezing_for_nbar(4.0))
    from ultrafastq.qo_core import FieldMap
    fm = FieldMap(0.057, 8 * 2 * np.pi / 0.057, (lambda t: np.sin(np.pi * np.asarray(t) / (8 * 2 * np.pi / 0.057)) ** 2,), (0.01,), 0.3)
    a = np.array([1.5 - 0.7j])
    t = np.linspace(0, fm.t_total, 101)
    assert np.allclose(fm.complex_field_fn(a, np.conj(a))(t), fm.field_fn(a)(t), atol=1e-15)
    del ps


def test_route_registry_and_expansion_route_on_an_analytic_model():
    from ultrafastq.qhhg.routes import list_routes, run_route
    from ultrafastq.qo_core import FieldMap, ResponseBatch
    assert {"ensemble-intensity", "ensemble-trajectory", "fluctuation-operator", "fock-sfa", "wigner+moyal", "husimi+moyal"} <= set(list_routes())

    class FourthPower:                                     # an "electron model" whose observable is (peak field)^4
        name, capabilities = "fourth-power", frozenset()

        def response(self, fields, observables):
            return ResponseBatch({"harmonic_intensities": np.array([[np.abs(f.amplitudes[0]) ** 4] for f in fields])})
    fm = FieldMap(0.057, 100.0, (lambda t: np.ones_like(np.asarray(t, float)),), (0.01,))
    sv = squeezed_vacuum(squeezing_for_nbar(2.0), field_map=fm)
    r = run_route("husimi+moyal", FourthPower(), sv, order=2, method="quadrature", n_per_dim=12,
                  spec=DerivativeSpec(rel_step=0.3, levels=3))
    assert r.ordering == "normal" and r.validity.verdict == "valid"
    assert abs(r.value[0] - normal_moment("bsv", 2.0, 2)) < 1e-9


def test_response_model_protocol():
    from ultrafastq.plugins import ResponseModelProtocol
    from ultrafastq.qo_core.adapters import SFAResponse
    assert isinstance(SFAResponse(0.5, 0.057, orders=(3,)), ResponseModelProtocol)


# ------------------------------------------------------------------ sampling, harmonic mixture, QED route, step rule
@pytest.mark.parametrize("method", ["stratified", "importance"])
def test_variance_reduced_samplers_are_unbiased(method):
    sv = squeezed_vacuum(squeezing_for_nbar(3.0))
    F = lambda a: np.abs(a[:, 0]) ** 4                                          # noqa: E731
    exact = normal_moment("bsv", 3.0, 2)
    vals = [normal_order_average(F, sv, "W", order=2, method=method, n=300, rng=np.random.default_rng(s),
                                 spec=DerivativeSpec(rel_step=0.3, levels=3), importance_scale=1.6).value[0] for s in range(12)]
    assert abs(np.mean(vals) - exact) < 4 * np.std(vals) / math.sqrt(len(vals)) + 1e-9


def test_latin_hypercube_reduces_the_variance_of_the_bsv_intensity():
    sv = squeezed_vacuum(squeezing_for_nbar(3.0))
    F = lambda a: np.abs(a[:, 0]) ** 2                                          # noqa: E731
    spread = {m: np.std([normal_order_average(F, sv, "W", order=1, method=m, n=200, rng=np.random.default_rng(s),
                                              spec=DerivativeSpec(rel_step=0.3, levels=2)).value[0] for s in range(10)])
              for m in ("mc", "stratified")}
    assert spread["stratified"] < 0.4 * spread["mc"]


@pytest.mark.parametrize("make", [lambda: coherent(1.5 - 0.5j), lambda: squeezed_vacuum(squeezing_for_nbar(2.0)), lambda: thermal(1.0)])
def test_harmonic_mixture_is_exact_for_a_beam_splitter(make):
    """CF: a linear map G = c alpha (a beam splitter of transmission c) gives |c|^2 Sigma_driver + (1 - |c|^2)/2 for any
    Gaussian driver; the W and Q decompositions with the local vacuum-cell correction reproduce it, the plain
    truncated-Wigner mixture overestimates it by |c|^2/2 (W)."""
    from ultrafastq.theory.harmonic_state import harmonic_mixture
    st = make()
    c = 0.6 * np.exp(0.4j)
    R = np.array([[c.real, -c.imag], [c.imag, c.real]])
    exact = R @ (2 * st.cov_real("W")) @ R.T + 0.5 * (1 - abs(c) ** 2) * np.eye(2)
    G = lambda a: (c * a[:, 0])[:, None]                                          # noqa: E731
    for dec in ("W", "Q") + (("P",) if st.is_positive("P") else ()):
        mix = harmonic_mixture(G, st, decomposition=dec, method="quadrature", spec=DerivativeSpec(rel_step=0.1, levels=2))
        assert np.abs(mix.total_covariance() - exact).max() < 1e-12
    twa = harmonic_mixture(G, st, decomposition="W", method="quadrature", local_correction=False)
    assert abs(np.abs(twa.total_covariance() - exact).max() - 0.5 * abs(c) ** 2) < 1e-12


def test_harmonic_mixture_entanglement_of_split_squeezed_vacuum():
    from ultrafastq.qhhg.entangled_xuv import logarithmic_negativity
    from ultrafastq.theory.harmonic_state import harmonic_mixture
    r = squeezing_for_nbar(1.0)
    sv = squeezed_vacuum(r)
    G = lambda a: np.stack([a[:, 0], a[:, 0]], axis=1) / math.sqrt(2)              # noqa: E731
    mix = harmonic_mixture(G, sv, decomposition="W", method="quadrature", spec=DerivativeSpec(rel_step=0.1, levels=2))
    e = mix.entanglement(0, 1)
    S = 2 * sv.cov_real("W")                                                      # x, p of the squeezed input
    B = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, 0, -1]]) / math.sqrt(2)
    exact = B @ np.block([[S, np.zeros((2, 2))], [np.zeros((2, 2)), 0.5 * np.eye(2)]]) @ B.T
    assert e["entangled_by_covariance"] and abs(e["log_negativity_gaussian_reference"] - logarithmic_negativity(exact, 1)) < 1e-10
    assert abs(mix.photon_numbers().sum() - 1.0) < 1e-10
    assert mix.to_lcog().n_modes == 2


def test_harmonic_mixture_at_the_mean_reproduces_the_fluctuation_operator():
    """IC (internal): one component at the mean of a bright displaced squeezed driver, with the driver's Wigner
    covariance mapped through the local Jacobians, against the linear term of qhhg.fluctuation_operator."""
    from ultrafastq.media import GasJet
    from ultrafastq.qhhg.fluctuation_operator import driver_covariance, hhg_spectrum_fluctuation, response_derivatives
    from ultrafastq.qo_core import FieldMap
    from ultrafastq.qo_core.adapters import MediumResponse, amplitude_functional
    from ultrafastq.states import GaussianState as QState
    from ultrafastq.theory.harmonic_state import harmonic_mixture
    E0, w, nc, ppc, orders = 0.06, 0.057, 4.0, 80, [3, 5]
    nbar, r = 25.0, 0.3
    a0 = math.sqrt(nbar - math.sinh(r) ** 2)
    T = nc * 2 * math.pi / w
    fm = FieldMap(w, T, (lambda t: np.sin(np.pi * np.clip(np.asarray(t, float) / T, 0, 1)) ** 2,), (E0 / (2 * a0),), 0.0)
    st = displaced_squeezed(a0, r, 0.0, fm)
    G = amplitude_functional(MediumResponse(GasJet(Ip=0.5), w, nc, ppc, orders), fm, "harmonic_amplitudes")
    mix = harmonic_mixture(G, st, points=np.array([[a0]]), local_cov=st.cov_real("W"), harmonic_vacuum=False,
                           spec=DerivativeSpec(rel_step=1e-3, levels=3))
    C = mix.total_covariance()
    var = np.array([0.5 * (C[2 * q, 2 * q] + C[2 * q + 1, 2 * q + 1]) for q in range(len(orders))])
    d = response_derivatives(GasJet(Ip=0.5), E0, w, orders, n_cycles=nc, pts_per_cycle=ppc, rel_step=2e-4, phase_step=2e-4)
    qs = QState(cov=2 * st.cov_real("W"), mean=np.array([math.sqrt(2) * a0, 0.0]))
    lin = hhg_spectrum_fluctuation(d, driver_covariance(qs, nbar=a0**2)["C"])["fluctuation_linear"]
    assert np.all(np.abs(var / lin - 1) < 1e-4)


def test_noise_level_and_balanced_step():
    from ultrafastq.theory.expansion import balanced_step, noise_level
    rng = np.random.default_rng(5)
    sigma = 1e-8
    f = lambda x: math.sin(x) + sigma * rng.normal()                               # noqa: E731
    est = noise_level(f, 0.7, 1e-6)
    assert sigma / 2.5 < est < 2.5 * sigma
    h = balanced_step(est, 1.0)                                                     # |f''''| = |sin| <= 1
    errs = {}
    for name, hh in (("balanced", h), ("tiny", 1e-6)):
        d2 = np.mean([(f(0.7 + hh) - 2 * f(0.7) + f(0.7 - hh)) / hh**2 for _ in range(20)])
        errs[name] = abs(d2 + math.sin(0.7))
    assert errs["balanced"] < 0.1 * errs["tiny"]


def test_qed_adapter_maps_amplitudes_onto_the_reference_field():
    import ultrafastq.qedhhg as Q
    from ultrafastq.qo_core.adapters import QEDSemiclassicalResponse, _ft_amplitudes, qed_phase_space
    qed = Q.SingleModeQED(Q.ModelAtom(Q.ElectronGrid(length=60.0, spacing=0.5)), alpha0=3.0, squeezing=0.2, cycles=2.0)
    m = QEDSemiclassicalResponse(qed, (3,))
    assert 2 * m.eps * qed.alpha0 == pytest.approx(qed.field_amplitude, rel=1e-14)
    a = np.array([2.7 * np.exp(0.3j)])
    b = m.response([m.field_map().field_fn(a)])["harmonic_amplitudes"][0]
    r = qed.semiclassical_dipole(2 * m.eps * 2.7, -0.3)
    assert np.allclose(b, _ft_amplitudes(np.asarray(r["t"]), np.asarray(r["dipole"]), qed.omega, (3,), 1.0), rtol=1e-10, atol=0)
    st = qed_phase_space(qed)
    assert st.mu[0] == pytest.approx(3.0) and st.cov_real("W")[0, 0] > st.cov_real("W")[1, 1]
