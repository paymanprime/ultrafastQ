"""Gothelf, Madsen & Lange, Phys. Rev. A 113, 063107 (2026): limits of the approximative phase-space description."""
import numpy as np

from ultrafastq.qhhg import (
    app_counterpart,
    app_error,
    classical_no_go,
    emitted_ensemble,
    ensemble_moments,
    error_scaling,
    min_quadrature_variance,
    source_quadrature,
    validity_criterion,
)
from ultrafastq.sources import two_level_source


def test_classical_no_go():
    rng = np.random.default_rng(7)
    for _ in range(200):
        k = int(rng.integers(2, 6))
        r = classical_no_go(rng.normal(size=k) + 1j * rng.normal(size=k), rng.random(k))
        assert r["gap"] > -1e-10 and r["min_variance"] > 0.5 - 1e-10 and r["mandel_q"] > -1e-10
        assert not r["squeezed"] and not r["sub_poissonian"]
    single = ensemble_moments([2.0 + 1j], [1.0])
    assert abs(single["normal"]) < 1e-18 and abs(single["pair"]) < 1e-18
    assert abs(min_quadrature_variance(0.0, 0.0) - 0.5) < 1e-15
    assert min_quadrature_variance(0.1, 0.3) < 0.5              # only a quantum state can do this
    em = emitted_ensemble(lambda x: 0.02 * x**4, rng.normal(size=300) * 0.1 + 2.0)
    assert not em["squeezed"] and not em["sub_poissonian"]


def test_source_versus_approximation():
    src = two_level_source(g=0.0025, pts_per_cycle=60)
    ex = source_quadrature(src)
    assert abs(ex["min_variance"] - (0.5 + ex["normal"] - abs(ex["pair"]))) < 1e-15
    app = app_counterpart(src, driver_spread=0.05, exponent=3.0)
    assert app["min_variance"] >= 0.5 - 1e-12
    rep = app_error(src, driver_spread=0.05, exponent=3.0)
    assert rep["absolute_error"] > 0 and not rep["app_can_show_squeezing"]
    assert validity_criterion(1.0, rep)["trustworthy"]
    assert not validity_criterion(1e-8, rep)["trustworthy"]


def test_error_scaling():
    sc = error_scaling(pulse_factors=(1.0, 3.0), emitter_numbers=(1, 50))
    assert abs(sc["pulse"][1]["error_ratio"] / sc["pulse"][0]["error_ratio"] - 3) < 1e-9
    assert abs(sc["emitters"][1]["error_ratio"] / sc["emitters"][0]["error_ratio"] - 50) < 1e-9
