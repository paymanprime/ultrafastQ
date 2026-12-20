# SPDX-License-Identifier: MIT
"""Strong_field.orbits.field_bent_potential, the potential cut in a static field."""

import numpy as np
import pytest

from ultrafastq.strong_field import barrier_suppression_field
from ultrafastq.strong_field.orbits import field_bent_potential, parabolic_exit


def test_the_cut_meets_minus_ip_at_the_tunnel_exit_in_a_weak_field():
    F, Ip = 1e-4, 0.5
    r_e = float(parabolic_exit(F, Ip))
    assert r_e * F / Ip == pytest.approx(0.9998, abs=1e-4)
    assert float(field_bent_potential(r_e, F)) == pytest.approx(-Ip, abs=2 * F)


@pytest.mark.parametrize("Ip, Z", [(0.5, 1.0), (0.579, 1.0), (0.9, 2.0)])
def test_the_barrier_top_reaches_minus_ip_at_the_barrier_suppression_field(Ip, Z):
    F = barrier_suppression_field(Ip, Z)
    assert F == pytest.approx(Ip**2 / (4 * Z))
    x = np.linspace(0.5, 4 * np.sqrt(Z / F), 20001)
    assert float(np.max(field_bent_potential(x, F, Z))) == pytest.approx(-Ip, rel=1e-6)


def test_a_soft_core_is_finite_at_the_nucleus():
    assert np.isfinite(field_bent_potential(0.0, 0.05, 1.0, soft_core=0.5))
    assert field_bent_potential(0.0, 0.05, 1.0, soft_core=0.5) == pytest.approx(-2.0)
