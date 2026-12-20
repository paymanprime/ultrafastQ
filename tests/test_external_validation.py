"""Comparisons with independent codes (The Walrus, QuTiP), an independent TDSE algorithm and published static rates."""
import importlib.util

import numpy as np
import pytest

from ultrafastq.benchmarks.external import (
    compare_qutip,
    compare_static_rates,
    compare_tdse_algorithms,
    compare_thewalrus,
    xpxp_to_walrus,
)


def test_convention_map():
    mu, cov = xpxp_to_walrus(np.zeros(4), 0.5 * np.eye(4))
    assert np.allclose(cov, np.eye(4)) and np.allclose(mu, 0)


@pytest.mark.skipif(importlib.util.find_spec("thewalrus") is None, reason="The Walrus not installed")
def test_thewalrus():
    assert compare_thewalrus(n_states=3)["max"] < 1e-12


@pytest.mark.skipif(importlib.util.find_spec("qutip") is None, reason="QuTiP not installed")
def test_qutip():
    assert compare_qutip()["max"] < 1e-6


def test_static_rates_and_tdse():
    rows = compare_static_rates()["rows"]
    assert all(r["adk_over_exact"] > 1 for r in rows)
    r = compare_tdse_algorithms(E0=0.0534, n_cycles=4.0)
    assert abs(r["ionization_fraction_library"] / r["ionization_cn"] - 1) < 0.02 and r["plateau_log_rms"] < 0.1
    assert abs(r["ground_energy_cn"] + 0.5) < 1e-3
