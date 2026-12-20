"""The ensemble estimators in run_experiment and clamp_factor."""
import numpy as np
import pytest

from ultrafastq.drivers import BSVDriver
from ultrafastq.ensembles.estimators import GammaIntensityLaw
from ultrafastq.experiment import run_experiment


class PowerLawMedium:
    """S(q; E0) = (E0^2/E_ref^2)^p(q): the ensemble mean over single-mode BSV is <I/I_ref>^p E[x^p], x ~ Gamma(1/2, 2)."""
    name = "power law"
    q = np.linspace(1, 60, 300)
    p = np.where(q < 30, 1.0, 1.0 + 0.2 * (q - 30))

    def response(self, E0, omega, **kw):
        return {"harmonics": self.q, "spectrum": (E0**2 / 0.05**2) ** self.p, "ionization_fraction": 0.0}


EXACT = GammaIntensityLaw(1.0, 1.0).moment(PowerLawMedium.p)


@pytest.mark.parametrize("est", ["plain", "stratified", "qmc", {"method": "importance", "kappa": 4.0}])
def test_estimators_in_run_experiment_are_unbiased(est):
    vals = np.array([run_experiment(BSVDriver(1), PowerLawMedium(), 0.05, 0.057, n_samples=200, mode="intensity",
                                    rng=np.random.default_rng(s), estimator=est)["spectrum"] for s in range(30)])
    k = [50, 200, 280]
    rel = (vals.mean(axis=0) / EXACT)[k] - 1
    se = (vals.std(axis=0) / np.sqrt(len(vals)) / EXACT)[k]
    assert np.all(np.abs(rel) < 4 * se + 1e-9)


def test_default_nodes_underestimate_tail_dominated_orders():
    """Documented property (the reason for B5): the deterministic CDF-midpoint nodes underestimate E[I^p] for the
    convex, tail-dominated orders, at 200 nodes by more than 50 % at p = 6.3."""
    r = run_experiment(BSVDriver(1), PowerLawMedium(), 0.05, 0.057, n_samples=200, mode="intensity")
    rel = r["spectrum"] / EXACT - 1
    assert abs(rel[50]) < 0.01 and rel[280] < -0.5
    assert "estimate" not in r


def test_estimate_carries_replicas_and_the_mode_is_checked():
    r = run_experiment(BSVDriver(1), PowerLawMedium(), 0.05, 0.057, n_samples=64, mode="intensity", rng=np.random.default_rng(1),
                       estimator={"method": "importance", "kappa": 3.0, "n_boot": 50})
    est = r["estimate"]
    assert est["replicas"].shape == (50, PowerLawMedium.q.size) and 0 < est["ess"] <= 64 and est["kappa"] == 3.0
    with pytest.raises(ValueError):
        run_experiment(BSVDriver(1), PowerLawMedium(), 0.05, 0.057, n_samples=8, mode="amplitude", estimator="plain")


@pytest.mark.crosscheck
def test_clamp_factor_with_importance_sampling():
    """H, 800 nm, 8 cycles, ADK: the importance-sampled clamp factor with its interval and certificates (the default
    24 nodes give 1.332; the unbiased estimate is about 0.05 higher, within the node-quadrature uncertainty)."""
    from ultrafastq.casestudies import clamp_factor
    r = clamp_factor(Ip=0.5, omega=0.057, n_cycles=8.0, rate_model="adk", n_samples=64, means_over_isat=(0.35, 0.5),
                     estimator="importance", tolerance=0.75, n_max=128)
    lo, hi = r["c_interval"]
    assert lo < r["c"] < hi and 1.30 < r["c"] < 1.46 and 2.0 <= r["estimator"]["kappa"] <= 10.0
    assert all(row["certificate"].parameter == "shots" for row in r["ensemble"])


class EnergyMedium:
    """A response that depends on the waveform's relative energy X only: S(q) = X^p(q), so the trajectory-level ensemble
    mean is E[X^p], X ~ Gamma(M/2, 2/M)."""
    name = "energy power law"
    q = np.linspace(1, 40, 120)
    p = np.where(q < 20, 1.0, 1.0 + 0.2 * (q - 20))

    def response(self, E0, omega, field_fn=None, **kw):
        X = float(getattr(field_fn, "relative_energy", 1.0))
        return {"harmonics": self.q, "spectrum": X**self.p, "ionization_fraction": 0.0}


@pytest.mark.parametrize("method", ["plain", "energy-stratified", "importance", "qmc"])
def test_trajectory_coefficient_samplers_have_the_bsv_law(method):
    from ultrafastq.ensembles.estimators import sample_waveform_coefficients
    M = 3
    law = GammaIntensityLaw(1.0, M)
    v = []
    for s in range(60):
        c, w = sample_waveform_coefficients(400, M, method, rng=np.random.default_rng(s), kappa=1 + 4.0 / law.shape)
        X = np.sum(c**2, axis=1)
        v.append([w @ X, w @ X**4, w @ c[:, 0] ** 4])
    v = np.array(v)
    exact = np.array([1.0, law.moment(4.0), 3.0 / M**2])
    assert np.all(np.abs(v.mean(axis=0) / exact - 1) < 4 * v.std(axis=0) / np.sqrt(len(v)) / exact + 1e-12)


def test_trajectory_level_estimators_through_run_experiment():
    M = 2
    exact = GammaIntensityLaw(1.0, M).moment(EnergyMedium.p)
    for est in ("energy-stratified", {"method": "importance", "kappa": 3.0}):
        vals = np.array([run_experiment(BSVDriver(M), EnergyMedium(), 0.05, 0.057, n_samples=128, mode="trajectory",
                                        rng=np.random.default_rng(s), estimator=est, n_cycles=4.0)["spectrum"] for s in range(20)])
        k = [10, 100]
        rel = (vals.mean(axis=0) / exact)[k] - 1
        se = (vals.std(axis=0) / np.sqrt(len(vals)) / exact)[k]
        assert np.all(np.abs(rel) < 4 * se + 1e-9)
    r = run_experiment(BSVDriver(M), EnergyMedium(), 0.05, 0.057, n_samples=16, mode="trajectory", rng=np.random.default_rng(0),
                       estimator={"method": "importance", "kappa": 3.0}, n_cycles=4.0)
    assert r["estimate"]["level"] == "trajectory" and r["estimate"]["replicas"].shape[1] == EnergyMedium.q.size
    # a qmc design keeps its estimate but gets no bootstrap replicas
    r = run_experiment(BSVDriver(M), EnergyMedium(), 0.05, 0.057, n_samples=16, mode="trajectory", rng=np.random.default_rng(0),
                       estimator="qmc", n_cycles=4.0)
    assert r["estimate"]["replicas"] is None and "independent shots" in r["estimate"]["interval"]
