# SPDX-License-Identifier: MIT
"""Pulse-duration and mode-number nuisances and their joint marginalization."""
import numpy as np
import pytest
from scipy.stats import truncnorm

from ultrafastq.expdata.apparatus import (
    IntensityCalibration,
    ModeNumberNuisance,
    PulseDurationNuisance,
    marginalize_nuisances,
)


def test_duration_prior_is_a_mean_one_lognormal():
    pd_ = PulseDurationNuisance(0.15)
    r, w = pd_.nodes(15)
    for p in (1, 2, -1, 3):
        assert abs(float(w @ r**p) / np.exp(p * (p - 1) * pd_.s**2 / 2) - 1) < 1e-10
    m = pd_.marginalize(lambda tau: tau**2, 10.0)
    assert abs(m["value"] / (100.0 * (1 + 0.15**2)) - 1) < 1e-10 and m["contribution"].kind == "detector"


def test_mode_number_prior_is_truncated_at_the_physical_bound():
    mn = ModeNumberNuisance(2.97, 0.06, upper=3.0)
    g, w = mn.nodes(40)
    tn = truncnorm((1 - 2.97) / 0.06, (3 - 2.97) / 0.06, loc=2.97, scale=0.06)
    assert np.all(g <= 3.0) and abs(float(w @ g) - tn.mean()) < 1e-10 and abs(float(w @ (g - w @ g) ** 2) / tn.var() - 1) < 1e-8
    # the gamma law: M equal BSV modes have g2 = 1 + 2/M and g3 = (1 + 2/M)(1 + 4/M)
    for M in (1, 2, 5):
        g2 = 1 + 2 / M
        assert abs(ModeNumberNuisance.gamma_moments(g2, 3) - (1 + 2 / M) * (1 + 4 / M)) < 1e-12
    with pytest.raises(ValueError):
        ModeNumberNuisance(3.5, 0.01, upper=3.0).nodes()


def test_joint_marginalization_matches_closed_forms_and_monte_carlo():
    cal, pd_, mn = IntensityCalibration(0.2), PulseDurationNuisance(0.1), ModeNumberNuisance(2.5, 0.2, upper=3.0)

    def f(intensity, duration, mode):
        return [intensity**2 / duration * mode, np.sin(intensity * duration) * mode]
    mg = marginalize_nuisances(f, {"intensity": cal, "duration": pd_, "mode": mn}, {"intensity": 1.0, "duration": 1.0, "mode": 2.5},
                               n={"intensity": 15, "duration": 15, "mode": 40})
    g, wg = mn.nodes(40)
    assert abs(mg["mean"][0] / (np.exp(cal.s**2) * np.exp(pd_.s**2) * float(wg @ g)) - 1) < 1e-8
    rng = np.random.default_rng(1)
    n = 400000
    k = np.exp(cal.s * rng.standard_normal(n) - cal.s**2 / 2)
    rho = np.exp(pd_.s * rng.standard_normal(n) - pd_.s**2 / 2)
    tn = truncnorm((1 - 2.5) / 0.2, (3 - 2.5) / 0.2, loc=2.5, scale=0.2)
    gm = tn.rvs(n, random_state=rng)
    v = np.sin(k * rho) * gm
    assert abs(mg["mean"][1] - v.mean()) < 4 * v.std() / np.sqrt(n)
    assert all(mg["alone"][x][0] < mg["spread"][0] for x in ("intensity", "duration", "mode"))
