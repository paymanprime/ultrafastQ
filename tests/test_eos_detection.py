"""Electro-optic sampling of field fluctuations through a balanced detector."""
import numpy as np

from ultrafastq.applications import eos_sensing_budget
from ultrafastq.atto_interferometry import eos_sampling_variance
from ultrafastq.atto_interferometry.eos_detection import (
    BalancedDetector,
    certify_eos,
    detected_variance,
    eos_certification_budget,
    eos_sensing_budget_detected,
    sample_eos_run,
)

EV = eos_sampling_variance(1e8, squeeze_M=2.0, tau=np.linspace(0, 1 / 40e12, 64, endpoint=False))
R, TAU, MF = EV["ratio"], EV["tau"], EV["modulation_frequency"]
DET = BalancedDetector(efficiency=0.8, electronic_noise=0.05, common_mode_rejection=1e-3, laser_rin=1e-3, shot_noise_calibration=1e-3)


def test_noiseless_limits():
    c = detected_variance(R, 0.02, 1e8)
    assert np.allclose(c["field"] / c["field_vacuum"], R, rtol=1e-14, atol=0) and np.allclose(c["total"] - 1, c["field"], rtol=1e-12, atol=0)
    a = eos_sensing_budget(0.5, 1e8, squeeze_M=2.0)
    b = eos_sensing_budget_detected(0.5, 1e9, 1e8, squeeze_M=2.0)
    assert b["shots_required"] == a["shots_required"] and abs(b["advantage"] / a["advantage"] - 1) < 1e-6
    assert eos_sensing_budget_detected(0.5, 0.02, 1e8, squeeze_M=2.0)["advantage"] < 1.05          # shot noise dilutes the squeezing


def test_budget_against_monte_carlo():
    bud = eos_certification_budget(R, 0.02, 1e8, 10**6, TAU, MF, DET)
    rng = np.random.default_rng(4)
    rm = np.array([certify_eos(sample_eos_run(R, 0.02, 1e8, 10**6, rng, DET), TAU, MF)["ratio_min"] for _ in range(600)])
    tot = float(np.hypot(bud["se_statistical"], bud["se_calibration"]))
    assert 0.85 < rm.std(ddof=1) / tot < 1.15 and abs(rm.mean() - bud["ratio_min"].value) < 3 * rm.std(ddof=1) / np.sqrt(rm.size)
    stat_only = BalancedDetector(efficiency=0.8, electronic_noise=0.05)
    rng = np.random.default_rng(7)
    out = [certify_eos(sample_eos_run(R, 0.02, 1e8, 10**6, rng, stat_only), TAU, MF) for _ in range(600)]
    sd = float(np.std([o["ratio_min"] for o in out], ddof=1))
    assert 0.85 < np.mean([o["se"] for o in out]) / sd < 1.15                                          # the reported error is statistical


def test_classical_noise_does_not_certify_vacuum():
    noisy = BalancedDetector(efficiency=0.8, electronic_noise=0.5, common_mode_rejection=1e-2, laser_rin=1e-2)
    rng = np.random.default_rng(5)
    fc = np.mean([certify_eos(sample_eos_run(np.ones(64), 0.02, 1e8, 10**6, rng, noisy), TAU, MF)["certified"] for _ in range(2000)])
    assert fc < 0.075


def test_calibration_and_reference_limits():
    rng = np.random.default_rng(6)
    r1 = np.mean([certify_eos(sample_eos_run(R, 0.02, 1e8, 10**6, rng, BalancedDetector(), calibration_bias=0.004), TAU, MF)["ratio_min"]
                  for _ in range(300)])
    assert abs(r1 - (0.02 * R.min() - 0.004) / (0.02 - 0.004)) < 0.02                               # an over-estimated level deepens the dip
    assert eos_certification_budget(R, 0.02, 1e8, 10**5, TAU, MF, DET)["reference_limited"]
    c = certify_eos(sample_eos_run(R, 0.02, 1e8, 10**5, np.random.default_rng(1), DET), TAU, MF)
    assert c["reference_limited"] and not c["certified"]


def test_vertex_critical_value_gives_the_nominal_false_certification_rate():
    """Z is not normal for a vacuum field (debiased amplitude, reference error at the fitted minimum); with the normal
    1.645 an ideal detector certified a vacuum field in about 8 % of campaigns at a nominal 5 %."""
    from scipy.stats import norm

    rng = np.random.default_rng(9)
    cs = [certify_eos(sample_eos_run(np.ones(64), 0.02, 1e8, 10**6, rng, BalancedDetector()), TAU, MF) for _ in range(2000)]
    se = np.sqrt(0.05 * 0.95 / len(cs))
    rate = np.mean([c["certified"] for c in cs])
    rate_normal = np.mean([c["z"] > norm.ppf(0.95) for c in cs])
    assert abs(rate - 0.05) < 3 * se and rate_normal > 0.05 + 3 * se
    assert all(c["critical"] == "vertex" and c["z_critical"] > 1.8 for c in cs)
    old = certify_eos(sample_eos_run(np.ones(64), 0.02, 1e8, 10**6, rng, BalancedDetector()), TAU, MF, critical="normal")
    assert old["z_critical"] == norm.ppf(0.95) and abs(old["p_value"] - norm.sf(old["z"])) < 1e-15


def test_budget_models_classical_noise_and_the_critical_value_as_the_chain_does():
    """The budget dilutes R by the classical noise that stays in the vacuum excess, and uses the test's critical value;
    before, a noisy detector's budget predicted R_min = 0.36 (the chain measures 0.987)."""
    noisy = BalancedDetector(efficiency=0.8, electronic_noise=0.5, common_mode_rejection=1e-2, laser_rin=1e-2)
    bud = eos_certification_budget(R, 0.02, 1e8, 10**6, TAU, MF, noisy)
    rng = np.random.default_rng(8)
    out = [certify_eos(sample_eos_run(R, 0.02, 1e8, 10**6, rng, noisy), TAU, MF) for _ in range(200)]
    rm = np.array([o["ratio_min"] for o in out])
    assert abs(rm.mean() - bud["ratio_min"].value) < 3 * rm.std(ddof=1) / np.sqrt(rm.size)
    assert 0.85 < rm.std(ddof=1) / bud["se_statistical"] < 1.15 and not bud["reference_limited"]
    assert abs(np.median([o["z_critical"] for o in out]) - bud["z_critical"]) < 0.02
    normal = eos_certification_budget(R, 0.02, 1e8, 10**6, TAU, MF, DET, critical="normal")
    vertex = eos_certification_budget(R, 0.02, 1e8, 10**6, TAU, MF, DET)
    assert abs(vertex["pulses_needed"] / normal["pulses_needed"] / (vertex["z_critical"] / 1.6448536269514722) ** 2 - 1) < 1e-12


def test_reference_and_dark_pulses_reach_the_certification():
    """"""
    rng = np.random.default_rng(10)
    out = [certify_eos(sample_eos_run(R, 0.02, 1e8, 10**6, rng, BalancedDetector(electronic_noise=0.05),
                                      dark_pulses=16 * 10**6, reference_pulses=16 * 10**6), TAU, MF) for _ in range(300)]
    sd = float(np.std([o["ratio_min"] for o in out], ddof=1))
    assert 0.85 < np.mean([o["se"] for o in out]) / sd < 1.15
