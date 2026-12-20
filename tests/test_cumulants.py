"""The cumulant ladder: order-2 equality with the kernel route, the order-3 rung against the exact oracle."""

import numpy as np
import pytest

from ultrafastq.capability import UnsupportedCapability
from ultrafastq.correlations import Cumulants, cumulants_from_kernel, cumulants_from_two_level_oracle
from ultrafastq.gaussian_multimode import joint_harmonic_state_from_kernel
from ultrafastq.gaussian_multimode.harmonics import _complex_moments
from ultrafastq.modes import Mode

pytest.importorskip("qutip")


@pytest.fixture(scope="module")
def oracle():
    from ultrafastq.benchmarks import two_level_emission_fock_oracle
    return two_level_emission_fock_oracle(g=0.0025, pts_per_cycle=120)


def test_order_two_rung_equals_the_kernel_route(oracle):
    o = oracle
    cum = cumulants_from_kernel(o["d_mean"], o["kernel"], o["t"], (Mode("frequency", 0, center=o["omega_c"]),), o["g"])
    m = cum.moments()
    st = joint_harmonic_state_from_kernel(o["d_mean"], o["kernel"], o["t"], [o["omega_c"]], coupling=o["g"])
    a2, n2, m2 = _complex_moments(st)
    assert abs(m.alpha[0] - a2[0]) < 1e-15 and abs(m.normal[0, 0] - n2[0, 0]) < 1e-15 and abs(m.pair[0, 0] - m2[0, 0]) < 1e-15
    g_state = cum.to_state("G")
    assert np.allclose(g_state.cov, st.cov, atol=1e-13) and g_state.modes == cum.modes
    assert cum.order == 2
    with pytest.raises(UnsupportedCapability):
        cum.third(0)
    with pytest.raises(UnsupportedCapability):
        cum.to_state("L")


def test_order_three_rung_matches_the_exact_third_cumulant(oracle):
    """kappa3 of the emitted mode from the emitter's time-ordered three-point function agrees with the exact
    joint simulation, and the Gaussianity deficit is order unity for a two-level emitter."""
    cum = cumulants_from_two_level_oracle(oracle)
    k3 = cum.third(0)
    assert abs(k3 - oracle["kappa3"]) / abs(oracle["kappa3"]) < 5e-3
    assert 1.5 < cum.deficit() < 2.5
    assert cum.classify()["kind"] == "non_gaussian"


def test_order_three_deviation_grows_with_the_emitted_photon_number(oracle):
    from ultrafastq.benchmarks import two_level_emission_fock_oracle
    o2 = two_level_emission_fock_oracle(g=0.01, pts_per_cycle=120)
    d1 = abs(cumulants_from_two_level_oracle(oracle).third(0) - oracle["kappa3"]) / abs(oracle["kappa3"])
    d2 = abs(cumulants_from_two_level_oracle(o2).third(0) - o2["kappa3"]) / abs(o2["kappa3"])
    assert d2 > 5 * d1 and d2 < 0.1
    assert o2["N"] > 10 * oracle["N"]


def test_c_number_source_is_coherent_at_every_rung():
    t = np.linspace(0.0, 40.0, 401)
    d = np.sin(t) * np.exp(-((t - 20) / 8) ** 2)
    K = np.zeros((t.size, t.size), dtype=complex)

    def three_point(pa, pb, pc):
        return complex((pa @ d) * (pb @ d) * (pc @ d))

    cum = cumulants_from_kernel(d, K, t, (Mode("frequency", 0, center=1.0),), 0.01, three_point=three_point)
    m = cum.moments()
    assert abs(m.alpha[0]) > 0 and abs(m.normal[0, 0]) < 1e-30 and abs(m.pair[0, 0]) < 1e-30
    assert abs(cum.third(0)) < 1e-18 and cum.classify()["kind"] == "coherent"
    assert isinstance(cum, Cumulants) and cum.order == 3
