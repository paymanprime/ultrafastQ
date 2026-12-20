"""Mixed third cumulants on the ladder (so that the Edgeworth rung is built from a source) and the Schmidt-truncated
hybrid backend."""

import numpy as np
import pytest

from ultrafastq.capability import RegimeViolation
from ultrafastq.hybrid import (
    FieldSpec,
    HybridGenerator,
    HybridState,
    LowRankHybridState,
    MatterSpec,
    entanglement,
    field_operators,
    propagate,
    propagate_lowrank,
    rank_convergence,
)
from ultrafastq.hybrid.spec import MatterLevel
from ultrafastq.nongaussian import EdgeworthState


@pytest.fixture(scope="module")
def two_level():
    pytest.importorskip("qutip")
    from ultrafastq.sources import two_level_source
    return two_level_source(g=0.0025, pts_per_cycle=120)


def test_mixed_cumulant_matches_the_exact_joint_state_and_fixes_the_quadrature_cumulants(two_level):
    from ultrafastq.hybrid import TwoLevelEmitterSource
    cum = two_level.cumulants(3)
    st = TwoLevelEmitterSource(g=0.0025, pts_per_cycle=120, n_fock=24).exact_joint()
    assert abs(cum.third_mixed(0) - st.third_cumulant_mixed()) / abs(st.third_cumulant_mixed()) < 5e-3
    q = cum.third_quadrature_cumulants(0)
    ed_h = EdgeworthState.from_hybrid(st)
    assert abs(q["xxx"] - ed_h.kappa3[0, 0, 0]) < 5e-3 * np.abs(ed_h.kappa3).max()
    assert abs(q["ppp"] - ed_h.kappa3[1, 1, 1]) < 5e-3 * np.abs(ed_h.kappa3).max()
    assert abs(q["xxp"] - ed_h.kappa3[0, 0, 1]) < 5e-3 * np.abs(ed_h.kappa3).max()


def test_edgeworth_state_is_built_from_the_source_and_refuses_without_the_mixed_provider(two_level):
    from ultrafastq.hybrid import TwoLevelEmitterSource
    from ultrafastq.sources import KernelSource
    ed_src = EdgeworthState.from_cumulants(two_level.cumulants(3))
    ed_hyb = EdgeworthState.from_hybrid(TwoLevelEmitterSource(g=0.0025, pts_per_cycle=120, n_fock=24).exact_joint())
    x = np.linspace(-3.0, 3.0, 121)
    assert np.abs(ed_src.wigner(x, x) - ed_hyb.wigner(x, x)).max() < 1e-3 * ed_hyb.wigner(x, x).max()
    plain = KernelSource(two_level.d_mean, two_level.kernel, two_level.t, two_level.modes, two_level.coupling, "plain", two_level.three_point)
    with pytest.raises(RegimeViolation):
        EdgeworthState.from_cumulants(plain.cumulants(3))                       # kappa_3 alone is not enough


def _many_channel_problem(dm=16, df=12, seed=0):
    rng = np.random.default_rng(seed)
    matter = MatterSpec(tuple(MatterLevel(k, 0.02 * k) for k in range(dm)), "channels")
    fld = FieldSpec(dims=(df,))
    Hm = np.diag([0.02 * k for k in range(dm)]).astype(complex)
    a, ad = field_operators(df)
    C = rng.normal(size=(dm, dm)) + 1j * rng.normal(size=(dm, dm))
    C = (C + C.conj().T) / np.sqrt(2 * dm)
    gen = HybridGenerator(matter, fld, lambda t: Hm, ad @ a, couplings=((0.05, C, a + ad),))
    return HybridState.product(np.eye(dm)[0], np.eye(df)[0], matter, fld), gen


def test_lowrank_backend_converges_to_the_dense_reference_and_reports_its_truncation():
    psi0, gen = _many_channel_problem()
    t = np.linspace(0.0, 6.0, 61)
    dense = propagate(psi0, gen, t, method="expm")
    lr0 = LowRankHybridState.from_dense(psi0)
    assert lr0.rank == 1 and lr0.discarded_weight == 0.0 and np.isclose(np.sum(lr0.schmidt_weights()), 1.0)
    fids, drops = [], []
    for chi in (2, 4, 8):
        lr = propagate_lowrank(lr0, gen, t, max_rank=chi, order=8)
        fids.append(abs(np.vdot(lr.to_dense().data, dense.data)) ** 2)
        drops.append(lr.discarded_weight)
        assert len(lr.truncation_history) == 61 and lr.rank <= chi          # the initial SVD plus one per step
    assert fids[0] > 0.999 and fids[-1] > 1 - 1e-8 and drops[0] > drops[1] > drops[2]
    assert 1 - fids[0] < 10 * drops[0]                                                   # the discarded weight bounds the loss
    lr = propagate_lowrank(lr0, gen, t, max_rank=6, order=8)
    assert np.isclose(lr.entanglement_entropy(), entanglement(dense), atol=1e-6)
    assert np.allclose(lr.reduced_field_dm(), dense.reduced_field_dm(), atol=1e-5) and np.isclose(np.trace(lr.reduced_matter_dm()).real, 1.0)
    rep = rank_convergence(lr0, gen, t, [2, 4, 8, 16], lambda s: s.entanglement_entropy(), tol=1e-6)
    assert rep.converged and rep.history[-1][0] <= 16


def test_lowrank_backend_refuses_a_dense_reconstruction_beyond_its_budget():
    psi0, gen = _many_channel_problem(dm=8, df=6)
    lr = LowRankHybridState.from_dense(psi0)
    from ultrafastq.capability import BudgetExceeded
    with pytest.raises(BudgetExceeded):
        lr.to_dense(budget_elements=10)
