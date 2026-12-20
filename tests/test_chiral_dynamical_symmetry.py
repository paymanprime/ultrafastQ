"""Chiral spectroscopy by dynamical symmetry breaking in HHG."""
import numpy as np

from ultrafastq.structured_light import (
    allowed_amplitude,
    background_for_signal,
    chiral_achiral_signal,
    excess_from_spectrum,
    forbidden_amplitude,
    helicity,
    mirror_image,
)

D1, D2, D3 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.1, 0.4, 0.8])


def test_forbidden_channel():
    assert forbidden_amplitude(D1, D2, np.array([0.3, 0.3, 0.0])) == 0.0
    assert forbidden_amplitude(D1, D2, D3, enantiomeric_excess=0.0) == 0.0
    a = forbidden_amplitude(D1, D2, D3, enantiomeric_excess=0.5)
    assert abs(forbidden_amplitude(D1, D2, D3, enantiomeric_excess=1.0) - 2 * a) < 1e-15
    assert helicity(D1, D2, D3) == -helicity(mirror_image(D1), mirror_image(D2), mirror_image(D3))


def test_signal_and_excess():
    assert chiral_achiral_signal(1.0, 0.0) == 1.0 and chiral_achiral_signal(0.0, 0.0) == 0.0
    assert abs(chiral_achiral_signal(1.0, background_for_signal(0.9)) - 0.9) < 1e-12
    kappa = (forbidden_amplitude(D1, D2, D3) / allowed_amplitude()) ** 2
    for ee in (0.25, -0.8):
        f = forbidden_amplitude(D1, D2, D3, enantiomeric_excess=ee) ** 2
        assert abs(excess_from_spectrum(f, allowed_amplitude() ** 2, kappa, helicity(D1, D2, D3, enantiomeric_excess=ee)) - ee) < 1e-12
