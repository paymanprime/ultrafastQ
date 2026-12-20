"""The SFA continued to complex fields, the positive-P route and its diagnostics (CF checks)."""
import numpy as np
import pytest

from ultrafastq.ensembles.ordering import normal_moment
from ultrafastq.phasespace import hill_tail_index, sample_verdict, squeezed_vacuum, squeezing_for_nbar
from ultrafastq.qhhg.routes import run_route
from ultrafastq.qo_core import FieldMap
from ultrafastq.qo_core.adapters import sfa_positive_p_functional

W, NC = 0.057, 4.0
T = NC * 2 * np.pi / W
FM = FieldMap(W, T, (lambda t: np.sin(np.pi * np.clip(np.asarray(t, float) / T, 0, 1)) ** 2,), (0.01,), 0.0)


def test_complex_path_equals_the_real_sfa_on_the_real_section():
    from ultrafastq.semiclassical.sfa import sfa_dipole_response
    F = sfa_positive_p_functional(FM, 0.5, W, (3, 5, 7), n_cycles=NC, pts_per_cycle=120)
    a = np.array([[2.4 + 0.3j]])
    val = F(a, np.conj(a))[0]
    ref = sfa_dipole_response(FM.peak_field(a[0]), W, 0.5, n_cycles=NC, pts_per_cycle=120, depletion=False, field_fn=FM.field_fn(a[0]))
    idx = np.searchsorted(ref["harmonics"], [3, 5, 7])
    assert np.max(np.abs(val.real / ref["spectrum"][idx] - 1)) < 1e-10 and np.max(np.abs(val.imag / val.real)) < 1e-12


def test_continued_functional_is_holomorphic_in_alpha_and_beta():
    F = sfa_positive_p_functional(FM, 0.5, W, (3, 5), n_cycles=NC, pts_per_cycle=120)
    a0, b0 = np.array([[2.4 + 0.3j]]), np.array([[2.2 - 0.6j]])
    h = 1e-4
    for move in ("alpha", "beta"):
        def f(d):
            return F(a0 + d, b0) if move == "alpha" else F(a0, b0 + d)
        d_re = (f(h) - f(-h)) / (2 * h)
        d_im = (f(1j * h) - f(-1j * h)) / (2 * h)
        assert np.max(np.abs(d_im - 1j * d_re) / np.abs(d_re)) < 1e-5


def test_positive_p_route_is_exact_in_expectation_without_a_false_heavy_tail():
    def poly(a, b):
        return (b[:, 0] * a[:, 0]) ** 2
    poly.capabilities = frozenset({"complex_field"})
    r = run_route("positive-p", poly, squeezed_vacuum(squeezing_for_nbar(1.0)), n=400000, rng=np.random.default_rng(2))
    assert abs(r.value[0] - normal_moment("bsv", 1.0, 2)) < 4.5 * r.budget.contributions[0].high
    # (beta alpha)^2 of the Gaussian positive-P draws has a stretched-exponential tail and every moment finite: the 5 %
    # Hill estimate is below 2, but it rises with the depth of the tail, so it is no power law
    d = r.extra["diagnostics"]
    assert r.validity.verdict == "exact" and not d["power_law_tail"] and d["tail_index"] == np.inf
    assert d["tail_index_hill"] < 2.0 < d["tail_index_deep"]


def test_positive_p_route_refuses_a_functional_without_continuation():
    with pytest.raises(ValueError):
        run_route("positive-p", lambda a, b: a, squeezed_vacuum(0.5), n=10)


def test_hill_estimator_and_verdicts():
    rng = np.random.default_rng(0)
    assert abs(hill_tail_index(rng.pareto(1.5, 200000) + 1, 2000) - 1.5) < 0.15
    assert abs(hill_tail_index(rng.pareto(3.0, 200000) + 1, 2000) - 3.0) < 0.3
    assert sample_verdict(rng.normal(size=5000))["verdict"] == "exact"
    assert sample_verdict(rng.pareto(0.7, 20000) + 1)["verdict"] == "unreliable"


def test_sample_verdict_tells_power_laws_from_stretched_exponentials():
    """The false alarm before: the normally ordered fourth moment of positive-P squeezed vacuum (finite variance) was
    reported heavy-tailed with index 1.52."""
    from ultrafastq.bsv_source import sample_pareto_photons
    from ultrafastq.drivers import BSVDriver, normal_order_values, sample_drive
    s = sample_drive(BSVDriver(1), "positive-p", 20000, rng=6, nbar=4.0)
    v = sample_verdict(normal_order_values(s, 2, 2))
    assert v["verdict"] == "exact" and not v["power_law_tail"] and v["tail_index_hill"] < 2.0 < v["tail_index_deep"]
    rng = np.random.default_rng(3)
    assert sample_verdict(rng.normal(size=20000) ** 4)["verdict"] == "exact"          # every moment finite
    heavy = sample_verdict(sample_pareto_photons(1.31, 1.0, 1e14, 20000, np.random.default_rng(1)))
    assert heavy["verdict"] == "unreliable" and heavy["power_law_tail"] and abs(heavy["tail_index"] - 0.31) < 0.05
    mid = sample_verdict(rng.pareto(1.5, 20000) + 1)
    assert mid["power_law_tail"] and "heavy-tailed" in mid["verdict"] and abs(mid["tail_index"] - 1.5) < 0.2


def test_positive_p_route_with_the_sfa_runs():
    F = sfa_positive_p_functional(FM, 0.5, W, (3, 5), n_cycles=NC, pts_per_cycle=80)
    st = squeezed_vacuum(squeezing_for_nbar(2.0), field_map=FM)
    r = run_route("positive-p", F, st, n=16, rng=np.random.default_rng(1))
    assert r.ordering == "normal" and np.all(np.isfinite(r.value)) and r.extra["samples"].shape == (16, 2)
