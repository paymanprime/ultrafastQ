"""Watch-list item sfpg_phase_matched_yield: the medium for strong-field parametric pair generation."""
import numpy as np

from ultrafastq.qhhg import (
    critical_ionization,
    daughter_energies,
    emission_angle,
    optimal_pressure,
    pair_absorption_length,
    pair_mismatch,
    pair_yield,
)


def test_energy_sharing_and_vacuum_matching():
    for split in (0.25, 0.5, 0.75):
        e1, e2 = daughter_energies(25, split)
        assert abs(e1 + e2 - 25 * 1239.841984 / 800.0) < 1e-9
        assert abs(pair_mismatch(25, split, pressure_bar=0.0)["vacuum"]) < 1e-6
    assert pair_mismatch(25, 0.5, pressure_bar=0.03)["total"] > 0


def test_pressure_and_ionization():
    a = pair_mismatch(25, 0.5, pressure_bar=0.01)["total"]
    b = pair_mismatch(25, 0.5, pressure_bar=0.05)["total"]
    assert abs(b / a - 5) < 1e-9
    eta = critical_ionization(25, 0.5, pressure_bar=0.02)
    assert 0.0 < eta < 0.2
    assert abs(pair_mismatch(25, 0.5, pressure_bar=0.02, ionization=eta)["total"]) < 1e-6
    assert abs(critical_ionization(25, 0.5, pressure_bar=0.2) - eta) < 1e-6


def test_absorption_yield_and_angle():
    la = pair_absorption_length(25, 0.45, pressure_bar=0.02)             # 17.4 and 21.3 eV: both daughters absorbed
    assert np.all(np.isfinite(la["single"])) and abs(la["pair"] - 1 / (1 / la["single"][0] + 1 / la["single"][1])) < 1e-15
    lb = pair_absorption_length(25, 0.35, pressure_bar=0.02)             # a 13.6 eV daughter, below argon's 15.76 eV
    assert np.isinf(lb["single"][0]) and lb["pair"] == lb["single"][1] and np.isfinite(lb["pair"])
    assert np.isinf(pair_absorption_length(11, 0.5, pressure_bar=0.02)["pair"])              # both below: no absorption
    assert not pair_yield(0.005, 11, 0.5, pressure_bar=0.02)["absorption_limited"]
    y = pair_yield(0.005, 25, 0.5, pressure_bar=0.02)
    assert y["yield"] > 0 and y["absorption_length"] > 0
    opt = optimal_pressure(0.005, 25, pressures=np.geomspace(1e-3, 0.2, 60))
    assert 1e-3 < opt["pressure_bar"] < 0.2
    assert opt["coherence_length"] > 5 * opt["absorption_length"]
    angles = [emission_angle(25, 0.5, pressure_bar=p, ionization=0.01)["angle_mrad"] for p in (0.02, 0.08)]
    assert 0 < angles[0] < angles[1]
