"""The hybrid CV ⊗ DV core: state, invariants, frames, operations, dynamics and sources."""

import numpy as np
import pytest

from ultrafastq.capability import BudgetExceeded, ConventionMismatch, UnsupportedCapability
from ultrafastq.hybrid import (
    FieldSpec,
    Frame,
    FrameTransform,
    HybridGenerator,
    HybridState,
    JaynesCummingsSource,
    MatterSpec,
    PINEMSource,
    TwoLevelEmitterSource,
    chsh,
    coherent_vector,
    condition,
    entanglement,
    entropy,
    fock_projectors,
    joint_distribution,
    propagate,
    purity,
    reduce_field,
    reduce_matter,
)


def test_state_invariants_and_diagnostics():
    m, f = MatterSpec.two_level(1.0), FieldSpec(dims=(12,))
    st = HybridState.product(np.array([0.6, 0.8]), coherent_vector(1.0, 12), m, f)
    assert st.pure and st.dims == (2, 12) and np.isclose(st.trace(), 1.0)
    d = st.diagnostics
    assert d.matter_rank == 1 and d.matter_rank_residual < 1e-12 and d.field_top_population < 1e-8 and d.backend == "dense"
    rho = st.density_matrix()
    assert np.allclose(rho, rho.conj().T) and np.isclose(np.trace(rho).real, 1.0) and np.linalg.eigvalsh(rho).min() > -1e-12
    assert np.allclose(reduce_matter(st), np.outer([0.6, 0.8], [0.6, 0.8]))
    assert np.isclose(np.trace(reduce_field(st)).real, 1.0) and np.isclose(purity(reduce_field(st)), 1.0)
    with pytest.raises(ConventionMismatch):
        HybridState(np.zeros(5), m, f)
    with pytest.raises(BudgetExceeded):
        from ultrafastq.capability import Budget
        HybridState.product(np.array([1.0, 0.0]), np.eye(12)[0], m, f, budget=Budget(fock_dimension=8))


def test_moments_and_reduction_of_a_product_coherent_state():
    m, f = MatterSpec.two_level(1.0), FieldSpec(dims=(40,))
    st = HybridState.product(np.array([0.0, 1.0]), coherent_vector(1.5 + 0.5j, 40), m, f)
    mo = st.field_moments()
    assert np.isclose(mo.alpha[0], 1.5 + 0.5j, atol=1e-10) and abs(mo.normal[0, 0]) < 1e-10 and abs(mo.pair[0, 0]) < 1e-10
    assert abs(st.third_cumulant()) < 1e-9
    g = reduce_field(st, rep="G")
    assert np.allclose(g.cov, 0.5 * np.eye(2), atol=1e-9)


def test_displaced_frame_round_trip_and_residual():
    m, f = MatterSpec.two_level(0.0), FieldSpec(dims=(60,))
    alpha = 3.0 + 1.0j
    st = HybridState.product(np.array([1.0, 0.0]), coherent_vector(alpha, 60), m, f)
    fr = FrameTransform(alpha)
    disp = fr.forward(st)
    assert disp.field.frame is Frame.DISPLACED and disp.diagnostics.frame_residual < 1e-6
    assert np.isclose(disp.field_moments().alpha[0], alpha, atol=1e-6)            # lab-frame read-out
    back = fr.inverse(disp)
    assert np.isclose(abs(np.vdot(back.data, st.data)), 1.0, atol=1e-8)
    with pytest.raises(ConventionMismatch):
        fr.forward(disp)


def test_jaynes_cummings_vacuum_rabi_and_operations():
    src = JaynesCummingsSource(g=0.3)
    gen = src.generator()
    psi0 = HybridState.product(np.array([1.0, 0.0]), np.eye(4)[0], gen.matter, gen.field)
    t = np.linspace(0.0, 5.0, 501)
    out = propagate(psi0, gen, t, observables={"Pe": np.kron(np.diag([1.0, 0.0]), np.eye(4))})
    assert np.allclose(out["expect"]["Pe"].real, np.cos(0.3 * t[1:]) ** 2, atol=1e-12)
    st = out["state"]
    assert entanglement(st) > 0 and np.isclose(entanglement(st), entropy(reduce_matter(st)), atol=1e-12)
    assert entanglement(st, "log_negativity") > 0 and entanglement(st, "schmidt_rank") == 2
    cond, p = condition(st, np.diag([1.0, 0.0]), "matter")
    assert 0 < p < 1 and np.isclose(abs(cond.tensor()[0, 0]) ** 2, 1.0)          # excited atom <-> no photon
    joint = joint_distribution(st, [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])], fock_projectors(4))
    assert np.isclose(joint.sum(), 1.0) and joint[0, 1] < 1e-12 and joint[1, 0] < 1e-12       # excitation is conserved
    with pytest.raises(UnsupportedCapability):
        HybridGenerator(gen.matter, gen.field, gen.h_matter, gen.h_field, gen.couplings, dissipators=(np.eye(8),))


def test_chsh_on_a_maximally_entangled_state_and_a_product():
    m, f = MatterSpec.two_level(0.0), FieldSpec(dims=(2,))
    bell = HybridState(np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2), m, f)
    sz, sx = np.diag([1.0, -1.0]).astype(complex), np.array([[0, 1], [1, 0]], complex)
    b1, b2 = (sz + sx) / np.sqrt(2), (sx - sz) / np.sqrt(2)
    out = chsh(bell, [sz, sx], [b1, b2])
    assert np.isclose(abs(out["S"]), 2 * np.sqrt(2)) and out["violates_local_realism"]
    prod = HybridState.product(np.array([1.0, 0.0]), np.array([1.0, 0.0]), m, f)
    assert abs(chsh(prod, [sz, sx], [b1, b2])["S"]) <= 2.0 + 1e-12
    assert out["margin"] > 0.8 and out["tolerance"] == 1e-9
    assert np.isclose(entanglement(bell), 1.0)                       # one bit: the logarithms are to base 2
    assert np.isclose(entanglement(bell, "log_negativity"), 1.0)


def test_chsh_does_not_flag_states_at_the_bound():
    """Product states measured along their own axes have |S| = 2 exactly; round-off puts a part of them above 2 by
    parts in 1e16, and none of them violates local realism."""
    m, f = MatterSpec.two_level(1.0), FieldSpec(dims=(2,))
    sz, sx = np.diag([1.0, -1.0]).astype(complex), np.array([[0, 1], [1, 0]], complex)
    rng = np.random.default_rng(0)
    above = 0
    for _ in range(400):
        th, ph = rng.uniform(0, np.pi, 2)
        a, b = np.array([np.cos(th / 2), np.sin(th / 2)]), np.array([np.cos(ph / 2), np.sin(ph / 2)])
        A, B = np.cos(th) * sz + np.sin(th) * sx, np.cos(ph) * sz + np.sin(ph) * sx
        r = chsh(HybridState.product(a, b, m, f), [A, A], [B, B])
        assert abs(r["margin"]) < 1e-12 and not r["violates_local_realism"]
        above += r["margin"] > 0
    assert above > 0                                    # the sample does contain values above 2


@pytest.mark.parametrize("g", [0.0025, 0.01])
def test_two_level_source_reproduces_the_exact_oracle(g):
    pytest.importorskip("qutip")
    from ultrafastq.benchmarks import two_level_emission_fock_oracle
    st = TwoLevelEmitterSource(g=g, pts_per_cycle=120).exact_joint()
    o = two_level_emission_fock_oracle(g=g, pts_per_cycle=120)
    m = st.field_moments()
    assert abs(m.alpha[0] - o["alpha"]) / abs(o["alpha"]) < 1e-3
    assert abs(m.pair[0, 0] - o["M"]) / abs(o["M"]) < 2e-3
    assert abs(m.squeezing_coefficient() - o["squeezing_coefficient"]) / o["squeezing_coefficient"] < 1e-2
    assert abs(st.third_cumulant() - o["kappa3"]) / abs(o["kappa3"]) < 5e-3
    assert st.diagnostics.field_top_population < 1e-12 and st.diagnostics.matter_rank == 2


def test_pinem_exact_joint_is_one_exponential(monkeypatch):
    """Regression: H is time independent, so one exponential gives the state that 200 midpoint steps gave, to round-off,
    at 70 to 270 times less cost."""
    import ultrafastq.hybrid.dynamics as hd
    from ultrafastq.hybrid import joint_amplitudes
    calls = []
    step = hd._step

    def counted(*args, **kw):
        calls.append(args[3])
        return step(*args, **kw)

    monkeypatch.setattr(hd, "_step", counted)
    g = 0.6 * np.exp(0.3j)
    for p in (PINEMSource(g_quantum=0.4, n_sidebands=4, n_fock=6),                     # dense
              PINEMSource(g_quantum=g, n_sidebands=16, n_fock=17),                     # sparse
              PINEMSource(g_quantum=0.15, n_sidebands=6, n_fock=40, field_alpha=3.0)):
        calls.clear()
        one = p.exact_joint()
        assert len(calls) == 1
        assert np.max(np.abs(one.data - p.exact_joint(n_steps=200).data)) < 1e-13
    T = PINEMSource(g_quantum=g, n_sidebands=16, n_fock=17).exact_joint().tensor()
    amp = np.array([T[16 - n, n] for n in range(13)])                   # the vacuum closed form, off the truncation edge
    assert np.max(np.abs(amp - np.diag(joint_amplitudes(-1j * np.conj(g), 16))[:13])) < 1e-14


def test_pinem_ladder_tends_to_the_bessel_comb():
    devs = []
    for alpha in (3.0, 6.0):
        p = PINEMSource(g_quantum=0.15, n_sidebands=12, n_fock=int(alpha**2 + 8 * alpha + 10), field_alpha=alpha)
        st = p.exact_joint()
        comb = p.energy_comb(st)
        assert np.isclose(comb.sum(), 1.0, atol=1e-9) and p.edge_population(st) < 1e-9
        devs.append(np.abs(comb - p.bessel_comb()).max())
    assert devs[1] < devs[0] < 2e-2                                             # the quantum correction fades with n̄
    vac = PINEMSource(g_quantum=0.3, n_sidebands=6, n_fock=8).exact_joint()
    comb = PINEMSource(g_quantum=0.3, n_sidebands=6, n_fock=8).energy_comb(vac)
    assert comb[7:].sum() < 1e-12                                                 # from the vacuum the electron only loses energy
    assert entanglement(vac) > 0


def test_coherent_vector_holds_its_state_or_raises():
    """The Fock amplitudes of a coherent state are finite at any cut, and a cut that loses more than 1e-6 of the
    state raises: 30 levels hold 82 % of |alpha = 5>."""
    v = coherent_vector(20.0, 600)
    assert np.all(np.isfinite(v)) and np.isclose(np.sum(np.arange(600) * np.abs(v) ** 2), 400.0, rtol=1e-9)
    w = coherent_vector(1.5 + 0.5j, 40)
    n = np.arange(40)
    assert np.isclose(np.sum(np.conj(w[:-1]) * np.sqrt(n[1:]) * w[1:]), 1.5 + 0.5j, atol=1e-10)       # <a> = alpha
    for alpha, dim in ((5.0, 30), (20.0, 300)):
        with pytest.raises(ValueError, match="Fock levels"):
            coherent_vector(alpha, dim)
    with pytest.raises(ValueError, match="Fock levels"):
        PINEMSource(field_alpha=5.0).exact_joint()                    # the default cut of 30 levels
