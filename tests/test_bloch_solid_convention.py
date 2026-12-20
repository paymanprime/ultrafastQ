# SPDX-License-Identifier: MIT
"""``media.BlochSolid`` follows the acceleration theorem of an electron, dk/dt = -E, i.e. k(t) = k0 + A(t) with
A = -int E dt: the check integrates dk/dt = -E independently and compares the current J = -v(k)."""
import numpy as np
from scipy.integrate import solve_ivp

from ultrafastq.media import BlochSolid


def test_current_follows_dk_dt_equal_minus_e():
    solid = BlochSolid(lattice_a=8.0, bandwidth=0.15)
    w, E0 = 0.014, 0.004
    t = np.linspace(0.0, 4 * 2 * np.pi / w, 4001)

    def E(tt):
        return E0 * np.sin(np.pi * tt / t[-1]) ** 2 * np.cos(w * tt)
    k = solve_ivp(lambda tt, y: [-E(tt)], (t[0], t[-1]), [0.0], t_eval=t, rtol=1e-11, atol=1e-14).y[0]
    J_ref = -0.5 * solid.bandwidth * solid.lattice_a * np.sin(solid.lattice_a * k)    # J = -v(k), v = (D a/2) sin(k a)
    J = solid.current(t, E(t))
    assert np.max(np.abs(J - J_ref)) < 2e-5 * np.max(np.abs(J_ref))                  # the trapezoid A of the code
    assert np.max(np.abs(J + J_ref)) > 0.5 * np.max(np.abs(J_ref))                  # the k0 - A(t) sign would differ
    doc = BlochSolid.__doc__
    assert "k(t) = k₀ + A(t)" in doc and "A(t) = −∫₀ᵗ E dt'" in doc
