"""Quantum-light ionization anchors and PECD metrology."""
import numpy as np

from ultrafastq.strong_field import (
    channel_closing_weight,
    channel_closings,
    cutoff_spread,
    intensity_samples,
    multiphoton_enhancement,
    squeezed_coherent_enhancement,
    tunneling_enhancement,
    tunneling_rate,
)
from ultrafastq.structured_light import (
    asymmetry_for_excess,
    delay_from_phase,
    delay_uncertainty,
    electrons_for_excess,
    excess_uncertainty,
    mirror_delay,
    pecd_from_counts,
    phase_for_delay,
)


def test_intensity_laws_and_enhancements():
    assert multiphoton_enhancement(3, "thermal") == 6.0 and abs(multiphoton_enhancement(3, "bsv") - 15.0) < 1e-9
    assert multiphoton_enhancement(3, "coherent") == 1.0
    for drv in ("thermal", "bsv"):
        s = intensity_samples(drv, 2.0, n=200000, seed=1)
        assert abs(np.mean(s) / 2.0 - 1) < 0.02
    assert np.all(intensity_samples("coherent", 1.5, n=10) == 1.5)
    assert tunneling_rate(np.array([0.01]))[0] > tunneling_rate(np.array([0.005]))[0]
    he = 0.9036
    low = tunneling_enhancement(1.5e-3, "bsv", ionization_potential=he, n=40000)
    high = tunneling_enhancement(9e-2, "bsv", ionization_potential=he, n=40000)
    assert low > 1e3 and high < 1          # large far from saturation, a loss once the coherent pulse saturates
    assert cutoff_spread("bsv", n=100000)["quantile_over_mean"] > 1


def test_channel_closings_and_squeezed_coherent():
    omega = 0.057
    i_close = (np.ceil(0.5 / omega) * omega - 0.5) * 4 * omega**2
    assert channel_closings(0.5, omega, [i_close])[0] < 1e-12
    assert channel_closing_weight("coherent", i_close, n=1000) == 1.0
    assert channel_closing_weight("thermal", i_close, n=50000) < 1.0
    a = squeezed_coherent_enhancement(3, 1.0, 0.0, n=200000, seed=2)
    b = squeezed_coherent_enhancement(3, 1.0, 4.0, n=200000, seed=2)
    assert a > b > 1


def test_pecd_metrology():
    assert abs(pecd_from_counts(51, 49) - 0.04) < 1e-12
    assert abs(asymmetry_for_excess(0.06, 1.0) - 0.03) < 1e-15
    n = electrons_for_excess(0.05, 0.02)
    assert abs(excess_uncertainty(0.05, n) - 0.02) < 1e-9
    assert abs(delay_from_phase(phase_for_delay(10.0))["tau_as"] - 10.0) < 1e-9
    assert mirror_delay(7.0) == -7.0
    assert delay_uncertainty(4e6, contrast=0.5) < delay_uncertainty(1e6, contrast=0.5)
