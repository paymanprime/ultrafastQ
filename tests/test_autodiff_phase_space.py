# SPDX-License-Identifier: MIT
"""Exact derivatives of phase-space functionals by JAX (theory.autodiff)."""
import numpy as np
import pytest

from ultrafastq.theory.autodiff import JAX_AVAILABLE

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is optional")


def _poly():
    import jax.numpy as jnp

    from ultrafastq.theory.autodiff import JaxFunctional
    def n2(z):                                       # |z|^2 as a polynomial (jnp.abs has no derivative at zero)
        return jnp.real(z) ** 2 + jnp.imag(z) ** 2
    return JaxFunctional(lambda a: n2(a[0]) ** 2 + 0.3 * n2(a[1]) ** 3, 2)


def test_laplacian_powers_of_polynomials_are_exact():
    from ultrafastq.theory.autodiff import jax_laplacian_power, jax_mode_laplacian
    F = _poly()
    al = np.array([[1.2 + 0.5j, -0.4 + 0.9j], [0.3 - 0.2j, 1.1 + 0.0j], [0.0, 2.0 - 1.0j]])
    # Delta |a|^{2k} = k^2 |a|^{2(k-1)}
    assert np.max(np.abs(jax_mode_laplacian(F, al)[:, 0] - (4 * np.abs(al[:, 0]) ** 2 + 0.3 * 9 * np.abs(al[:, 1]) ** 4))) < 1e-12
    assert np.max(np.abs(jax_laplacian_power(F, al, 2)[:, 0] - (4 + 0.3 * 9 * 4 * np.abs(al[:, 1]) ** 2))) < 1e-11
    assert np.allclose(F(al)[:, 0], np.abs(al[:, 0]) ** 4 + 0.3 * np.abs(al[:, 1]) ** 6, atol=1e-14)


def test_moyal_series_with_autodiff_is_exact_for_a_polynomial():
    from ultrafastq.phasespace import thermal
    from ultrafastq.theory.expansion import DerivativeSpec, normal_order_average
    F = _poly()
    import jax.numpy as jnp

    from ultrafastq.theory.autodiff import JaxFunctional
    F1 = JaxFunctional(lambda a: (jnp.real(a[0]) ** 2 + jnp.imag(a[0]) ** 2) ** 2, 1)
    res = normal_order_average(F1, thermal(3.0), "W", order=2, method="quadrature", n_per_dim=12, spec=DerivativeSpec(autodiff=True))
    assert abs(res.value[0] - 2 * 3.0**2) < 1e-10 and res.deriv_error[0] == 0.0          # <a+^2 a^2> = 2 nbar^2
    with pytest.raises(ValueError):
        normal_order_average(lambda a: np.abs(a[:, 0]) ** 4, thermal(3.0), "W", order=1, method="quadrature", n_per_dim=8,
                             spec=DerivativeSpec(autodiff=True))
    assert F.n_modes == 2


def test_jax_sfa_functional_equals_the_library_kernel_and_its_laplacian_the_differences():
    from ultrafastq.qo_core.types import FieldMap
    from ultrafastq.semiclassical.sfa_complex import continued_spectrum, sfa_dipole_complex
    from ultrafastq.theory.autodiff import jax_mode_laplacian, sfa_intensity_functional_jax
    from ultrafastq.theory.expansion import DerivativeSpec, mode_laplacian
    w = 0.057
    T = 2 * np.pi / w * 4
    fm = FieldMap(w, T, (lambda t: np.sin(np.pi * t / T) ** 2,), (0.01,), 0.0)
    F = sfa_intensity_functional_jax(fm, 0.5, (11, 15, 19), n_cycles=4, pts_per_cycle=100, excursion_max=1.0)
    A = np.array([[2.0 + 0.5j], [1.4 - 0.9j], [2.6 + 0.1j], [0.9 + 1.7j]])
    for a in A[:2]:
        _, I = continued_spectrum(sfa_dipole_complex(fm.field_fn(a), None, w, 0.5, n_cycles=4, pts_per_cycle=100, excursion_max=1.0))
        ref = np.real(I[F.bins])
        assert np.max(np.abs(F(a[None])[0] - ref) / ref) < 1e-10
    lj = jax_mode_laplacian(F, A)
    lf, ef, _ = mode_laplacian(F, A, DerivativeSpec(rel_step=1e-2, levels=3).steps(A, 1.0), 3)
    scale = np.max(np.abs(lj), axis=0)
    assert np.max(np.abs(lj - lf) / scale) < 1e-6 and np.all(np.abs(lj - lf) <= 10 * ef + 1e-12 * scale)
