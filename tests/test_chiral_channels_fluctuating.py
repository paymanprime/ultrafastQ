"""Chiral-only harmonic channels under a fluctuating field component."""
import numpy as np

from ultrafastq.symmetry.improper import channel_dimension, dynamical_symmetry_group
from ultrafastq.symmetry.noisy_chirality import (
    first_order_channel_dimension,
    noisy_chiral_channels,
    perturbation_eigenphase,
)

KW = dict(max_order=6, time_steps=12)
X, Y, Z = np.eye(3).astype(complex)
MEAN = [(1, X + 1j * Y), (3, Z)]


def test_protection_by_amplitude_noise_and_by_odd_harmonics():
    g0 = dynamical_symmetry_group(MEAN, **KW)
    for m, e in MEAN:
        assert all(first_order_channel_dimension(g0, m, e, q) == channel_dimension(g0, q) for q in range(1, 9))
    r = noisy_chiral_channels(MEAN, [(1, X - 1j * Y), (3, X), (1, Z)], q_max=8, **KW)
    assert r["chiral_only"] == [2, 4, 6, 8] and r["protected"] == [2, 4, 6, 8] and r["opened"] == []


def test_even_harmonic_noise_opens_and_the_eigenphase():
    r = noisy_chiral_channels(MEAN, [(2, Z)], q_max=8, **KW)
    assert r["opened"] == [2, 4, 6, 8]
    inv = {"R": -np.eye(3), "tau": 0.5, "proper": False}
    assert abs(perturbation_eigenphase(inv, 3, X + 0.3j * Z) - 1) < 1e-12        # odd harmonic: inversion + T/2 holds
    assert abs(perturbation_eigenphase(inv, 2, Z) + 1) < 1e-12                    # even harmonic: it flips sign
