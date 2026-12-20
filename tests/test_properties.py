"""Property-based tests.

Two routes sample the same properties: a seeded 25-case sweep that is always
collected, and a Hypothesis search that is collected in every environment and
skipped, not dropped, when the package is absent — so the number of tests the
suite reports does not depend on the environment.
"""

import numpy as np
import pytest

from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.gaussian_multimode.core import beamsplitter_symplectic, squeezer_symplectic
from ultrafastq.nongaussian import SumOfGaussians

pytestmark = pytest.mark.property
try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
    HAVE_HYP = True
except ImportError:  # pragma: no cover - exercised only without the test extra
    HAVE_HYP = False


def _random_two_mode(rng):
    r = rng.uniform(0, 1.2)
    th = rng.uniform(0, np.pi)
    s = MultimodeGaussianState.vacuum(2).apply_symplectic(squeezer_symplectic([r, 0.5 * r], [th, 0.0]))
    s = s.apply_symplectic(beamsplitter_symplectic(2, 0, 1, rng.uniform(0, np.pi / 2)))
    return s.displace([rng.normal() + 1j * rng.normal(), rng.normal()])


def _check_state(s, eta):
    assert np.all(s.symplectic_eigenvalues() >= 0.5 - 1e-9)          # uncertainty principle
    lossy = s.loss([eta, eta])
    assert np.all(lossy.symplectic_eigenvalues() >= 0.5 - 1e-9)
    assert lossy.log_negativity([0]) <= s.log_negativity([0]) + 1e-9   # loss never creates entanglement
    pure = np.prod(1.0 / (2 * s.symplectic_eigenvalues()))
    assert pure <= 1.0 + 1e-9


@pytest.mark.parametrize("seed", range(25))
def test_gaussian_properties_seeded(seed):
    rng = np.random.default_rng(seed)
    _check_state(_random_two_mode(rng), rng.uniform(0.05, 1.0))


if HAVE_HYP:
    @settings(max_examples=25, deadline=None)
    @given(seed=st.integers(0, 10**6), eta=st.floats(0.05, 1.0))
    def test_gaussian_properties_hypothesis(seed, eta):
        _check_state(_random_two_mode(np.random.default_rng(seed)), eta)
else:
    @pytest.mark.skip(reason="hypothesis not installed; the seeded sweep above covers the same properties")
    def test_gaussian_properties_hypothesis():
        pass


@pytest.mark.parametrize("seed", range(10))
def test_lcog_norm_and_symplectic_invariance(seed):
    rng = np.random.default_rng(seed)
    a1, a2 = rng.normal(size=2) + 1j * rng.normal(size=2)
    st_ = SumOfGaussians.coherent_superposition([a1, a2], [1.0, rng.uniform(-1, 1)])
    assert np.isclose(st_.norm(), 1.0, atol=1e-9)
    r, th = rng.uniform(0, 1), rng.uniform(0, np.pi)
    S = squeezer_symplectic([r], [th])
    assert np.isclose(st_.apply_symplectic(S).norm(), 1.0, atol=1e-9)
    assert np.isclose(st_.loss(rng.uniform(0.2, 1.0)).norm(), 1.0, atol=1e-9)
