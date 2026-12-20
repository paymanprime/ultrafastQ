"""The state protocol, the moment record and the conversion lattice with its refusals."""

import numpy as np
import pytest

from ultrafastq.capability import BudgetExceeded, UnsupportedCapability
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.observables import OBSERVABLES, evaluate
from ultrafastq.states import GaussianState
from ultrafastq.states.convert import CONVERSIONS, convert, representation_of
from ultrafastq.states.protocol import Moments, StateProtocol


def test_moments_round_trip_through_the_one_builder():
    rng = np.random.default_rng(7)
    for _ in range(100):
        n = 2
        a = rng.normal(size=n) + 1j * rng.normal(size=n)
        N = rng.uniform(0, 0.2, (n, n)) + 1j * rng.uniform(-0.05, 0.05, (n, n))
        N = 0.5 * (N + N.conj().T)
        M = rng.uniform(-0.2, 0.2, (n, n)) + 1j * rng.uniform(-0.2, 0.2, (n, n))
        M = 0.5 * (M + M.T)
        st = MultimodeGaussianState.from_moments(a, N, M, restore_physicality=False)
        from ultrafastq.gaussian_multimode.harmonics import _complex_moments
        a2, N2, M2 = _complex_moments(st)
        m = Moments(a2, N2, M2)
        back = MultimodeGaussianState.from_moments(m.alpha, m.normal, m.pair, restore_physicality=False)
        assert np.allclose(back.cov, st.cov, atol=1e-13) and np.allclose(back.mean, st.mean, atol=1e-13)
        assert np.isclose(m.squeezing_coefficient(0), abs(M2[0, 0]) - np.real(N2[0, 0]))


def test_representation_detection_and_registered_edges():
    st = GaussianState.squeezed_vacuum(0.2)
    assert representation_of(st) == "G" and ("G", "L") in CONVERSIONS and ("G", "F") in CONVERSIONS
    assert type(convert(st, "L")).__name__ == "SumOfGaussians"
    with pytest.raises(UnsupportedCapability):
        convert(st, "H")
    pytest.importorskip("qutip")
    from ultrafastq.capability import Budget
    with pytest.warns(UserWarning, match="Fock truncation suspect"), pytest.raises(BudgetExceeded):
        convert(GaussianState.squeezed_vacuum(0.6).displaced(1.5), "F", Budget(fock_dimension=8), n_max=8)
    q = convert(st, "F", n_max=40)
    assert hasattr(q, "full")


def test_observables_dispatch_and_refuse():
    st = GaussianState.squeezed_vacuum(0.4).displaced(1.0)
    assert np.isclose(evaluate("min_variance", st).value, np.exp(-0.8) / 2)
    assert np.isclose(evaluate("mean_photons", st).value[0], np.sinh(0.4) ** 2 + 1.0)
    assert np.isclose(evaluate("g2", GaussianState.vacuum().displaced(2.0)).value, 1.0, atol=1e-9)
    assert np.isclose(evaluate("squeezing_coefficient", GaussianState.squeezed_vacuum(0.4)).value,
                      np.sinh(0.4) * np.cosh(0.4) - np.sinh(0.4) ** 2)
    with pytest.raises(UnsupportedCapability):
        evaluate("log_negativity", st)                                                  # needs two modes
    assert "log_negativity" in OBSERVABLES


def test_the_library_states_implement_the_protocol():
    """"""
    from ultrafastq.channels import GaussianChannel
    from ultrafastq.gaussian_multimode.harmonics import _complex_moments
    from ultrafastq.hybrid import JaynesCummingsSource
    from ultrafastq.povm import from_homodyne
    single = GaussianState.squeezed_vacuum(0.5).displaced(0.3 - 0.2j)
    multi = MultimodeGaussianState.two_mode_squeezed(0.4)
    hybrid = JaynesCummingsSource(g=0.3, n_fock=6).exact_joint(t_end=2.0, n_steps=100)
    assert all(isinstance(x, StateProtocol) for x in (single, multi, hybrid))
    m1, m2 = single.moments(), MultimodeGaussianState.from_single_modes([single]).moments()
    assert all(np.allclose(getattr(m1, k), getattr(m2, k), atol=1e-14) for k in ("alpha", "normal", "pair"))
    a, N, M = _complex_moments(multi)
    mm = multi.moments()
    assert np.allclose(mm.alpha, a) and np.allclose(mm.normal, N) and np.allclose(mm.pair, M) and mm.n_modes == 2
    assert np.isclose(single.moments().squeezing_coefficient(), evaluate("squeezing_coefficient", single).value)
    loss = GaussianChannel.loss([0.6])
    assert np.allclose(single.apply(loss).cov, loss.on(single).cov)
    hd = from_homodyne(0.0)
    assert np.allclose(single.probability(hd), hd.probability(single))
    assert type(single.to("L")).__name__ == "SumOfGaussians" and single.to("G") is single
    assert np.allclose(single.reduced(0).cov, single.cov) and multi.reduced([1]).n_modes == 1
    with pytest.raises(ValueError):
        single.reduced(1)
    rm, rf = hybrid.reduced("matter"), hybrid.reduced("field")
    assert np.isclose(np.trace(rm).real, 1.0) and np.isclose(np.trace(rf).real, 1.0) and rf.shape == (6, 6)
    assert hybrid.moments().n_modes == 1
    with pytest.raises(UnsupportedCapability):
        hybrid.to("G")                                       # the Jaynes-Cummings field is not Gaussian: refused
    with pytest.raises(ValueError):
        hybrid.reduced("electron")

