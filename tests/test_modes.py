"""The mode registry: carriers, specs, compatibility, and attachment to the existing constructors."""

import numpy as np
import pytest

from ultrafastq.capability import ConventionMismatch
from ultrafastq.modes import (
    CARRIERS,
    Mode,
    compatible,
    harmonic_spec,
    merge,
    oam_spec,
    polarization_spec,
    require_compatible,
    schmidt_spec,
)


def test_carriers_are_validated():
    assert "frequency" in CARRIERS
    with pytest.raises(ValueError):
        Mode("colour", 1)


def test_builders_and_merge():
    h = harmonic_spec(0.057, [3, 5, 7])
    assert [m.label for m in h] == [3, 5, 7] and np.isclose(h[1].center, 5 * 0.057)
    o = oam_spec([-1, 0, 1], 0.057)
    p = polarization_spec([[1, 0], [0, 1]], 0.057)
    s = schmidt_spec([0.6, 0.3, 0.1])
    assert len(merge(h, o, p, s)) == 3 + 3 + 2 + 3
    assert merge(merge(h, o), p) == merge(h, merge(o, p))                      # associative
    assert np.isclose(sum(m.meta["weight"] for m in s), 1.0)


def test_compatibility_detects_relabelling_basis_and_carrier():
    a = harmonic_spec(0.057, [3, 5])
    assert compatible(a, harmonic_spec(0.057, [3, 5]))
    assert not compatible(a, harmonic_spec(0.057, [3, 7]))                     # relabelled order
    assert not compatible(a, tuple(m.with_basis("temporal") for m in a))       # different basis
    assert not compatible(a, oam_spec([3, 5], 0.057))                          # different carrier
    assert compatible(a, oam_spec([3, 5], 0.057), strict=False) is not None
    assert compatible(a, None) and compatible(None, a)                         # unlabelled sides are allowed
    with pytest.raises(ConventionMismatch):
        require_compatible(a, harmonic_spec(0.057, [3, 7]))


def test_existing_constructors_carry_specs():
    from ultrafastq.gaussian_multimode import MultimodeGaussianState, joint_harmonic_state
    omega = 0.057
    t = np.linspace(0.0, 6 * 2 * np.pi / omega, 1200)
    d = np.sin(np.pi * t / t[-1]) ** 2 * (np.cos(omega * t) + 0.05 * np.cos(3 * omega * t))
    st = joint_harmonic_state(d, t, [omega, 3 * omega], coupling=1e-4)
    assert st.modes is not None and [m.carrier for m in st.modes] == ["frequency", "frequency"]
    assert np.isclose(st.modes[1].center, 3 * omega)
    assert st.loss([0.5, 0.5]).modes == st.modes and st.reduced([1]).modes == (st.modes[1],)
    with pytest.raises(ValueError):
        MultimodeGaussianState(np.zeros(4), 0.5 * np.eye(4), modes=harmonic_spec(omega, [1]))
    assert MultimodeGaussianState(np.zeros(4), 0.5 * np.eye(4)).modes is None            # unlabelled
