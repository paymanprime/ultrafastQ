"""experiment.ensemble_nodes: the intensity-ensemble nodes and weights that run_experiment averages over, from the same
private routine, for the stratified and the Gauss-Laguerre schemes."""
import numpy as np
import pytest

from ultrafastq import experiment
from ultrafastq.drivers import BSVDriver, CoherentDriver, HeavyTailDriver, ThermalDriver
from ultrafastq.experiment import ensemble_nodes, run_experiment, set_node_scheme
from ultrafastq.media.targets import Medium

E0, OMEGA = 0.05, 0.057
DRIVERS = {"thermal": ThermalDriver(), "bsv1": BSVDriver(n_modes=1), "bsv4": BSVDriver(n_modes=4), "coherent": CoherentDriver()}


class _PlateauMedium(Medium):
    """A medium with a cheap spectrum: a plateau whose end moves with the field (no damage threshold)."""

    name = "toy plateau"

    def spectrum(self, E0, omega, **kwargs):
        h = np.arange(1.0, 60.0, 0.5)
        return h, E0**2 / (1.0 + np.exp(h - 10.0 - 400.0 * E0))


def _run_nodes(driver, n, scheme):
    saved = experiment.NODE_SCHEME
    try:
        set_node_scheme(scheme)
        out = run_experiment(driver, _PlateauMedium(), E0, OMEGA, n_samples=n, mode="intensity")
    finally:
        set_node_scheme(saved)
    return out["amplitude_nodes"], out["weights"]


@pytest.mark.parametrize("scheme", ["stratified", "gauss"])
@pytest.mark.parametrize("name", list(DRIVERS))
def test_the_nodes_are_those_run_experiment_averages_over(name, scheme):
    d = DRIVERS[name]
    nodes = ensemble_nodes(d, E0, 12, scheme=scheme)
    run_E, run_w = _run_nodes(d, 12, scheme)
    assert np.array_equal(nodes["E0"], run_E) and np.array_equal(nodes["weights"], run_w)
    assert np.array_equal(nodes["intensity"], nodes["E0"] ** 2) and abs(nodes["weights"].sum() - 1.0) < 1e-12
    priv, w, (grid, cdf), collapsed = experiment._stratified_nodes(d, E0, 12)       # the module's scheme: stratified
    if scheme == "stratified":
        assert np.array_equal(nodes["E0"], priv) and np.array_equal(nodes["weights"], w)
    assert np.array_equal(nodes["E_grid"], grid) and np.array_equal(nodes["cdf"], cdf)
    gamma = name != "coherent"
    assert nodes["scheme"] == (scheme if gamma else "stratified")          # coherent light has no gamma law
    assert nodes["collapsed"] is (name == "coherent")
    if name == "coherent":
        assert np.array_equal(nodes["E0"], [E0]) and np.array_equal(nodes["weights"], [1.0])
    else:
        assert len(nodes["E0"]) == 12


@pytest.mark.parametrize("name, k2, k3", [("bsv1", 3.0, 15.0), ("thermal", 2.0, 6.0), ("twin1", 2.0, 6.0), ("bsv4", 1.5, 3.0)])
def test_gauss_nodes_are_exact_for_the_intensity_moments(name, k2, k3):
    """<I^n>/Ibar^n of the gamma law of shape k: (k + 1)/k and (k + 1)(k + 2)/k^2. Degenerate single-mode BSV (k = 1/2)
    gives 3 and 15; thermal light and one arm of a single-mode twin beam (k = 1) give 2 and 6; four-mode BSV (k = 2) 1.5
    and 3. Gauss nodes reproduce them to round-off (exact for polynomials up to order 2 n - 1); the stratified midpoints
    miss the tail."""
    Ibar = E0**2
    drivers = {**DRIVERS, "twin1": BSVDriver(n_modes=1, statistics="twin_beam")}
    g = ensemble_nodes(drivers[name], E0, 8, scheme="gauss")
    I, w = g["intensity"], g["weights"]
    assert abs(w @ I / Ibar - 1.0) < 1e-12
    assert abs(w @ I**2 / Ibar**2 - k2) < 1e-11 * k2
    assert abs(w @ I**3 / Ibar**3 - k3) < 1e-10 * k3
    s = ensemble_nodes(drivers[name], E0, 8, scheme="stratified")
    assert s["weights"] @ s["intensity"] ** 3 / Ibar**3 < 0.97 * k3


def test_the_scheme_is_for_the_call_only_and_restored_on_errors():
    saved = experiment.NODE_SCHEME
    assert saved == "stratified"
    ensemble_nodes(DRIVERS["bsv1"], E0, 6, scheme="gauss")
    assert experiment.NODE_SCHEME == saved
    with pytest.raises(ValueError):                                   # a law without a finite mean is refused ...
        ensemble_nodes(HeavyTailDriver(exponent=1.31), E0, 6, scheme="gauss")
    assert experiment.NODE_SCHEME == saved                            # ... and the module's scheme is back
    with pytest.raises(ValueError):
        ensemble_nodes(DRIVERS["bsv1"], E0, 6, scheme="laguerre")
    with pytest.raises(ValueError):
        ensemble_nodes(DRIVERS["bsv1"], E0, 0)
    try:                                                              # None follows the module's scheme
        set_node_scheme("gauss")
        assert ensemble_nodes(DRIVERS["thermal"], E0, 6)["scheme"] == "gauss"
        assert ensemble_nodes(DRIVERS["thermal"], E0, 6, scheme="stratified")["scheme"] == "stratified"
        assert experiment.NODE_SCHEME == "gauss"
        assert ensemble_nodes(DRIVERS["thermal"], E0, 1)["scheme"] == "stratified"      # one node: no Gauss rule
    finally:
        set_node_scheme(saved)
