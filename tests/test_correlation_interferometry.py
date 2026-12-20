"""Attosecond correlation interferometry with two-mode bright squeezed vacuum (arXiv:2609.37838, PREPRINT): the TMBSV
sampler, the g2 laws, the even-harmonic delay oscillation, the signal-idler covariance and the time-domain joint
suppression, each against the independent thermal control."""
from dataclasses import replace

import numpy as np
import pytest

from ultrafastq.atto_interferometry.correlation_interferometry import (
    CorrelationSetup,
    correlation_response,
    delay_oscillation,
    g2_laws,
    joint_suppression,
    line_statistics,
    pathway_ratios,
    simulate_shots,
    tmbsv_amplitudes,
)


@pytest.fixture(scope="module")
def resp():
    return correlation_response(CorrelationSetup())


@pytest.fixture(scope="module")
def weak():
    """The deep perturbative limit (second order, 1e8 W/cm^2 per arm) where the closed laws hold."""
    return correlation_response(replace(CorrelationSetup(), bsv_intensity=1e8, max_order=2))


def test_tmbsv_sampler_moments():
    r = np.arcsinh(np.sqrt(4.0))
    a_s, a_i = tmbsv_amplitudes(200000, 4.0, pump_phase=0.7, rng=np.random.default_rng(3))
    assert abs(np.mean(np.abs(a_s) ** 2) / (np.sinh(r) ** 2 + 0.5) - 1) < 0.02
    m = np.mean(a_s * a_i)
    assert abs(abs(m) / (np.sinh(r) * np.cosh(r)) - 1) < 0.02 and abs(np.angle(m) - 0.7) < 0.02
    b_s, b_i = tmbsv_amplitudes(200000, 4.0, correlated=False, rng=np.random.default_rng(3))
    assert abs(np.mean(b_s * b_i)) < 0.05 * np.mean(np.abs(b_s) ** 2)
    assert abs(np.mean(np.abs(b_s) ** 2) / (np.sinh(r) ** 2 + 0.5) - 1) < 0.02


def test_g2_laws_in_the_perturbative_limit(weak):
    for M in (1, 2):
        sh = simulate_shots(weak, 100000, n_cells=M, rng=np.random.default_rng(11))
        st = line_statistics(sh["intensities"][:, 0, :])
        g = sh["bins"]["groups"]
        first = [k for k, x in enumerate(g) if x in ("s+", "s-", "i+", "i-")]
        even = [k for k, x in enumerate(g) if x == "even"]
        assert np.all(np.abs(st["g2"][first] / g2_laws(M)["first_order"] - 1) < 0.05)
        assert np.all(np.abs(st["g2"][even] / g2_laws(M)["pair_cells"] - 1) < 0.05)
        shu = simulate_shots(weak, 100000, n_cells=M, correlated=False, rng=np.random.default_rng(11))
        stu = line_statistics(shu["intensities"][:, 0, :])
        N = [int(round(shu["bins"]["centers"][k])) for k in even]
        laws = np.array([g2_laws(M, correlated=False, pathway_ratio=r)["pair_cells"] for r in pathway_ratios(weak, N)])
        assert np.all(np.abs(stu["g2"][even] / laws - 1) < 0.05)


def test_even_harmonics_oscillate_only_for_tmbsv(weak):
    w = weak["omega"]
    wsum = weak["weak_omegas"][0] + weak["weak_omegas"][1]
    delays = np.linspace(0, 2 * np.pi / w, 16, endpoint=False)
    vis = {}
    for corr in (True, False):
        sh = simulate_shots(weak, 4000, delays=delays, correlated=corr)
        osc = delay_oscillation(delays, sh["intensities"].mean(axis=0), 2 * wsum)
        g = sh["bins"]["groups"]
        vis[corr] = (osc["visibility"][[k for k, x in enumerate(g) if x == "even"]],
                     osc["visibility"][[k for k, x in enumerate(g) if x in ("s+", "s-", "i+", "i-")]])
    assert vis[True][0].min() > 0.7 and vis[False][0].max() < 0.05
    assert vis[True][1].max() < 0.05                         # the first-order lines are flat with the delay


def test_signal_idler_covariance(resp):
    out = {}
    for corr in (True, False):
        sh = simulate_shots(resp, 6000, correlated=corr)
        P = line_statistics(sh["intensities"][:, 0, :])["pearson"]
        g = sh["bins"]["groups"]
        s = [k for k, x in enumerate(g) if x.startswith("s")]
        i = [k for k, x in enumerate(g) if x.startswith("i")]
        odd = [k for k, x in enumerate(g) if x == "odd"]
        out[corr] = (P[np.ix_(s, i)].mean(), P[np.ix_(s, odd)].mean())
    assert out[True][0] > 0.95 and abs(out[False][0]) < 0.05
    assert out[True][1] < -0.3                               # the odd harmonics lose what the families gain


def test_joint_fluctuations_cancel_in_alternate_half_cycles(resp):
    T = 2 * np.pi / resp["omega"]
    t = np.linspace(-T / 2, T / 2, 801)
    js = joint_suppression(resp, simulate_shots(resp, 3000, keep_amplitudes=True), t)
    assert js["R_min"] < 0.3 and js["R_max"] > 1.6
    ind = joint_suppression(resp, simulate_shots(resp, 3000, correlated=False, keep_amplitudes=True), t)
    assert np.all(np.abs(ind["R"] - 1) < 0.1)
    # the pump phase moves the silent half cycle: pi moves it by half a period
    k0 = np.argmin(js["R"])
    jp = joint_suppression(resp, simulate_shots(resp, 3000, pump_phase=np.pi, keep_amplitudes=True), t)
    shift = abs(t[np.argmin(jp["R"])] - t[k0])
    assert abs(min(shift, T - shift) - T / 2) < 0.1 * T
