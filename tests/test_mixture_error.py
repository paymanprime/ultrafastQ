"""The classical-field mixture picture is
exact for P-representable drivers and approximate for bright squeezed
vacuum; the node quadrature error is quantified and removable."""

import numpy as np
import pytest

from ultrafastq.drivers import BSVDriver, ThermalDriver
from ultrafastq.experiment import _stratified_nodes, ensemble_node_statistics_error, set_node_scheme


@pytest.mark.parametrize("driver,M", [(BSVDriver(1), 1), (BSVDriver(2), 2), (ThermalDriver(), 2)])
def test_node_g2_against_classical_and_quantum_values(driver, M):
    out = ensemble_node_statistics_error(driver, n_samples_list=(24, 48, 96, 192), nbar_list=(10.0, 100.0, 1e4))
    assert np.isclose(out["g2_classical"], 1 + 2 / M)
    res = [abs(r["residual_stratified"]) for r in out["rows"]]
    assert all(a > b for a, b in zip(res, res[1:]))                 # stratified error decreases with nodes
    assert res[2] < 0.05                                             # < 5 % at 96 nodes
    assert all(abs(r["residual_gauss"]) < 1e-9 for r in out["rows"])  # Gauss-Laguerre exact
    # model error of the classical picture: 1/nbar for degenerate squeezed vacuum, zero for P-representable drivers
    degenerate = isinstance(driver, BSVDriver)
    for m in out["model_error"]:
        assert np.isclose(m["g2_exact_quantum"] - m["g2_classical"], 1 / m["nbar"] if degenerate else 0.0)


def test_node_scheme_switch_and_fallback():
    set_node_scheme("gauss")
    try:
        nodes, w, _, _ = _stratified_nodes(BSVDriver(1), 0.05, 32)
        I = nodes**2
        assert np.isclose(np.sum(w * I**2) / np.sum(w * I) ** 2, 3.0, atol=1e-9)
        assert np.isclose(np.sum(w * I), 0.05**2, rtol=1e-9)         # mean intensity preserved
        from ultrafastq.drivers import CoherentDriver
        nodes_c, w_c, _, collapsed = _stratified_nodes(CoherentDriver(), 0.05, 8)   # no gamma law: fallback
        assert collapsed or len(nodes_c) == 8
    finally:
        set_node_scheme("stratified")
    with pytest.raises(ValueError):
        set_node_scheme("nope")


def test_model_error_uses_the_exact_moment_law_per_statistics():
    """The exact quantum reference of the mixture-picture budget comes from
    ``states.intensity_correlation_orders``: 1 + 2/M + 1/nbar for a degenerate
    BSV driver, and the gamma-law value itself for thermal light."""
    import numpy as np

    from ultrafastq.drivers import BSVDriver, ThermalDriver
    from ultrafastq.experiment import ensemble_node_statistics_error

    out = ensemble_node_statistics_error(BSVDriver(n_modes=1), n_samples_list=(24,), nbar_list=(10.0, 100.0))
    assert np.isclose(out["g2_classical"], 3.0)
    assert np.isclose(out["model_error"][0]["g2_exact_quantum"], 3.1)
    assert np.isclose(out["model_error"][0]["relative_model_error"], 0.1 / 3.1)
    assert np.isclose(out["model_error"][1]["relative_model_error"], 0.01 / 3.01)
    th = ensemble_node_statistics_error(ThermalDriver(), n_samples_list=(24,), nbar_list=(10.0,))
    assert np.isclose(th["model_error"][0]["g2_exact_quantum"], th["g2_classical"])
    assert th["model_error"][0]["relative_model_error"] == 0.0
