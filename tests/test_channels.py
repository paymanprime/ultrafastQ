"""Channel algebra: composition, physicality, classification, bounds, and the loss-function identity."""

import numpy as np
import pytest

from ultrafastq.capability import ConventionMismatch
from ultrafastq.channels import GaussianChannel, ProbabilisticMap, StochasticChannel, compose
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ultrafastq.modes import harmonic_spec
from ultrafastq.states import GaussianState


def test_attenuators_compose_multiplicatively_and_channels_are_physical():
    c = GaussianChannel.loss([0.5]).compose(GaussianChannel.loss([0.6]))
    assert np.isclose(np.diag(c.X)[0] ** 2, 0.3)
    for ch in (GaussianChannel.loss([0.3, 0.9]), GaussianChannel.amplifier([2.5]), GaussianChannel.squeezer([0.4]),
               GaussianChannel.rotation([0.7]), c):
        assert ch.physicality_margin() >= -1e-10
    assert GaussianChannel.amplifier([3.0]).classify().kind == "amplifier"
    assert GaussianChannel.rotation([1.1]).classify().kind == "unitary"
    assert np.isclose(GaussianChannel.amplifier([3.0]).bounds()["caves_noise_floor"], 1.0)      # (G - 1)/2


def test_bounds_hold_for_phase_insensitive_channels_and_take_the_determinant():
    """The transmissivity is |det X_k| (before, X[0, 0]^2: a rotation by 0.3 reported 0.913 with a PLOB ceiling, a
    squeezer 0.368, and a rotated layout of losses 0.9 and 0.8 reported 0.6916 instead of 0.72)."""
    from ultrafastq.channels import propagate
    for ch in (GaussianChannel.rotation([0.3]), GaussianChannel.squeezer([0.5])):
        b = ch.bounds()
        assert b["kind"] == "unitary" and np.isclose(b["transmissivity_or_gain"], 1.0)
        assert "plob_ceiling_bits" not in b and "caves_noise_floor" not in b and "note" in b
    layout = [GaussianChannel.rotation([0.2]), GaussianChannel.loss([0.9]), GaussianChannel.loss([0.8])]
    b = propagate(GaussianState.squeezed_vacuum(1.0), layout).bounds
    assert b["kind"] == "attenuator" and b["phase_insensitive"] and np.isclose(b["transmissivity_or_gain"], 0.72)
    assert np.isclose(b["plob_ceiling_bits"], -np.log2(0.28)) and np.isclose(b["eb_threshold_thermal_photons"], 0.72 / 0.28)
    amp = GaussianChannel.rotation([1.2]).compose(GaussianChannel.amplifier([2.0]))     # diag(X) = sqrt2 cos 1.2 < 1
    assert amp.classify().kind == "amplifier" and np.isclose(amp.bounds()["caves_noise_floor"], 0.5)
    sensitive = GaussianChannel.squeezer([0.3]).compose(GaussianChannel.loss([0.9])).bounds()
    assert not sensitive["phase_insensitive"] and np.isclose(sensitive["transmissivity_or_gain"], 0.9)
    assert "plob_ceiling_bits" not in sensitive
    two = propagate(MultimodeGaussianState.two_mode_squeezed(0.5), [GaussianChannel.loss([0.9, 0.5]),
                                                                    GaussianChannel.rotation([0.3, 0.1])]).bounds
    assert np.allclose([m["transmissivity_or_gain"] for m in two["per_mode"]], [0.9, 0.5])
    assert np.isclose(GaussianChannel.loss([0.9, 0.5]).bounds(1)["transmissivity_or_gain"], 0.5)
    with pytest.raises(ValueError):
        GaussianChannel.loss([0.9]).bounds(1)


def test_entanglement_breaking_threshold_matches_the_lossy_tmsv():
    """A pure-loss channel never breaks entanglement; with thermal noise n >= eta/(1-eta) it does, and the
    library's lossy-TMSV log-negativity vanishes exactly there."""
    assert not GaussianChannel.loss([0.05]).is_entanglement_breaking()
    eta = 0.6
    thr = GaussianChannel.loss([eta]).bounds()["eb_threshold_thermal_photons"]
    assert np.isclose(thr, eta / (1 - eta))
    assert GaussianChannel.loss([eta], thermal=thr * 1.02).is_entanglement_breaking()
    assert not GaussianChannel.loss([eta], thermal=thr * 0.98).is_entanglement_breaking()
    S = two_mode_squeezer_symplectic(2, 0, 1, 0.8)
    tmsv = MultimodeGaussianState.vacuum(2).apply_symplectic(S)
    hot = GaussianChannel.loss([eta, 1.0], thermal=thr * 1.02).on(tmsv)
    cold = GaussianChannel.loss([eta, 1.0], thermal=thr * 0.98).on(tmsv)
    assert hot.log_negativity([0]) < 1e-9 < cold.log_negativity([0])


def test_channel_route_equals_the_loss_function_on_random_states():
    rng = np.random.default_rng(4)
    for _ in range(200):
        n = int(rng.integers(1, 4))
        S = np.eye(2 * n)
        for k in range(n):
            r, ph = rng.uniform(0, 1), rng.uniform(0, 2 * np.pi)
            R = np.array([[np.cos(ph), -np.sin(ph)], [np.sin(ph), np.cos(ph)]])
            S[2 * k:2 * k + 2, 2 * k:2 * k + 2] = R @ np.diag([np.exp(-r), np.exp(r)]) @ R.T
        st = MultimodeGaussianState(rng.normal(size=2 * n), S @ (0.5 * np.eye(2 * n)) @ S.T)
        etas = rng.uniform(0.05, 1.0, n)
        legacy_cov = np.diag(np.repeat(np.sqrt(etas), 2)) @ st.cov @ np.diag(np.repeat(np.sqrt(etas), 2)) \
            + 0.5 * (np.eye(2 * n) - np.diag(np.repeat(etas, 2)))
        out = GaussianChannel.loss(etas).on(st)
        assert np.allclose(out.cov, legacy_cov, atol=1e-14) and np.allclose(out.mean, np.repeat(np.sqrt(etas), 2) * st.mean)


def test_mode_specs_are_checked_and_single_mode_states_are_supported():
    spec = harmonic_spec(0.057, [3])
    st = MultimodeGaussianState(np.zeros(2), 0.5 * np.eye(2), modes=spec)
    assert GaussianChannel.loss([0.5], modes=spec).on(st).modes == spec
    with pytest.raises(ConventionMismatch):
        GaussianChannel.loss([0.5], modes=harmonic_spec(0.057, [5])).on(st)
    single = GaussianChannel.loss([0.4]).on(GaussianState.squeezed_vacuum(0.3))
    assert isinstance(single, GaussianState) and np.isclose(np.linalg.eigvalsh(single.cov).min(),
                                                             0.4 * np.exp(-0.6) / 2 + 0.3)


def test_stochastic_and_probabilistic_wrappers():
    a, b = GaussianChannel.loss([0.5]), GaussianChannel.loss([0.9])
    sc = StochasticChannel((a, b), (0.25, 0.75))
    states, w = sc.on(GaussianState.vacuum())
    assert len(states) == 2 and np.isclose(sum(w), 1.0)
    assert any(sc.sample(np.random.default_rng(0)) is m for m in (a, b))
    with pytest.raises(ValueError):
        StochasticChannel((a, b), (0.5, 0.6))
    pm = ProbabilisticMap(lambda s: s, success_probability=0.2)
    assert pm.on(GaussianState.vacuum())[1] == 0.2
    assert np.isclose(np.diag(compose(a, b, GaussianChannel.loss([0.5])).X)[0] ** 2, 0.225)


def test_loss_and_amplifier_take_physical_parameters_only():
    """A transmissivity lies in [0, 1], a gain is at least 1 and a thermal occupation is not negative: the
    constructors refuse anything else, since the channel would not be completely positive."""
    for bad in ([1.3], [-0.1], [0.5, np.nan], [np.inf]):
        with pytest.raises(ValueError):
            GaussianChannel.loss(bad)
    with pytest.raises(ValueError):
        GaussianChannel.loss([0.5], thermal=-0.4)
    with pytest.raises(ValueError):
        GaussianChannel.loss([0.5, 0.7], thermal=[0.1, -1e-3])
    for bad in ([0.5], [2.0, 0.999], [np.nan]):
        with pytest.raises(ValueError):
            GaussianChannel.amplifier(bad)
    # the ends of the ranges are channels: total loss, no loss, no gain
    for ch in (GaussianChannel.loss([0.0, 1.0]), GaussianChannel.amplifier([1.0]), GaussianChannel.loss([0.3], thermal=0.0)):
        assert ch.physicality_margin() >= -1e-12
    assert np.allclose(GaussianChannel.loss([0.0]).X, 0.0) and np.allclose(GaussianChannel.loss([0.0]).Y, 0.5 * np.eye(2))
    assert GaussianChannel.amplifier([1.0]).classify().kind == "unitary"


def test_a_layout_with_a_channel_outside_the_composition_reports_no_bounds():
    """Loss 0.9, a fibre of transmission 0.5 with phase noise (a stochastic channel) and loss 0.8 transmit
    0.9 x 0.5 x 0.8 = 0.36 of the energy of the mean field's coherent part times exp(-v) for the phase variance v;
    the two Gaussian losses alone compose to 0.72, which is not the layout's transmissivity."""
    from ultrafastq.channels import fibre, propagate
    coh = GaussianState.coherent(3.0)
    v = 1e-3 * 10.0
    f = fibre(10.0, loss_per_length=np.log(2.0) / 10.0, gawbs_phase_variance_per_length=1e-3)
    assert isinstance(f, StochasticChannel)
    out = propagate(coh, [GaussianChannel.loss([0.9]), f, GaussianChannel.loss([0.8])])
    assert np.isclose((np.linalg.norm(out.state.mean) / np.linalg.norm(coh.mean)) ** 2, 0.36 * np.exp(-v), rtol=1e-6)
    assert out.bounds["excluded"] == (f.name,) and f.name in out.bounds["note"]
    assert not {"kind", "transmissivity_or_gain", "plob_ceiling_bits", "per_mode"} & set(out.bounds)
    # without the stochastic channel the layout is its composition, and the bounds are the composed attenuator's
    b = propagate(coh, [GaussianChannel.loss([0.9]), GaussianChannel.loss([0.5]), GaussianChannel.loss([0.8])]).bounds
    assert np.isclose(b["transmissivity_or_gain"], 0.36) and np.isclose(b["plob_ceiling_bits"], -np.log2(1 - 0.36))
    assert "excluded" not in b
    # a layout of stochastic channels alone has no Gaussian part: the note says what is left out
    assert propagate(coh, [f]).bounds["excluded"] == (f.name,)
    assert propagate(coh, [f], record=False).bounds == {}


def test_positive_partial_transpose_does_not_decide_a_channel_that_mixes_modes():
    """``is_entanglement_breaking`` tests the positive-partial-transpose condition. It decides one-mode channels and
    products of them; a channel that mixes modes can meet it without breaking entanglement.

    The example is the channel whose output on halves of two two-mode squeezed pairs (cosh 2r = sqrt 2) is the
    bound-entangled state of Werner and Wolf, Phys. Rev. Lett. 86, 3658 (2001). The test checks the state without
    the paper: it has a positive partial transpose, and it is minimal among the covariances that are states with a
    positive partial transpose (the null vectors of gamma - i sigma and of gamma - i sigma~ span the phase space, so
    nothing positive can be subtracted). A separable Gaussian state dominates a product covariance, which is in that
    set, so a minimal separable one is a product; this one is correlated, hence entangled."""
    g = np.array([[2, 0, 0, 0, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, -1], [0, 0, 2, 0, 0, 0, -1, 0], [0, 0, 0, 1, 0, -1, 0, 0],
                  [1, 0, 0, 0, 2, 0, 0, 0], [0, 0, 0, -1, 0, 4, 0, 0], [0, 0, -1, 0, 0, 0, 2, 0], [0, -1, 0, 0, 0, 0, 0, 4]],
                 float)                                                    # vacuum = 1; modes 1, 2 | 3, 4
    J = np.array([[0.0, 1.0], [-1.0, 0.0]])
    sig, sig_pt = np.kron(np.eye(4), J), np.kron(np.diag([1.0, 1.0, -1.0, -1.0]), J)
    assert np.linalg.eigvalsh(g - 1j * sig).min() > -1e-12 and np.linalg.eigvalsh(g - 1j * sig_pt).min() > -1e-12

    def null(m):
        w, vec = np.linalg.eigh(m)
        return vec[:, np.abs(w) < 1e-9]

    ker = np.hstack([null(g - 1j * sig), null(g - 1j * sig_pt)])
    assert np.linalg.matrix_rank(np.hstack([ker.real, ker.imag]), tol=1e-9) == 8          # minimal
    assert np.abs(g[:4, 4:]).max() == 1.0                                                  # and correlated: entangled

    squeeze = np.kron(np.eye(2), np.diag([2.0 ** -0.25, 2.0 ** 0.25]))    # local: the marginal of modes 1, 2 becomes sqrt 2
    C, B, c = squeeze @ g[:4, 4:], g[4:, 4:], np.sqrt(2.0)
    X = C.T @ np.kron(np.eye(2), np.diag([1.0, -1.0]))                    # sinh 2r = 1
    ch = GaussianChannel(X, 0.5 * (B - c * X @ X.T))                       # vacuum = 1/2
    assert ch.physicality_margin() > -1e-12
    r = 0.5 * np.arccosh(c)
    pairs = MultimodeGaussianState.vacuum(4).apply_symplectic(two_mode_squeezer_symplectic(4, 0, 2, r)) \
        .apply_symplectic(two_mode_squeezer_symplectic(4, 1, 3, r))
    zero = np.zeros((4, 4))
    out = GaussianChannel(np.block([[np.eye(4), zero], [zero, ch.X]]), np.block([[zero, zero], [zero, ch.Y]])).on(pairs)
    assert np.allclose(out.cov, 0.5 * np.block([[c * np.eye(4), C], [C.T, B]]), atol=1e-12)   # the entangled state
    assert out.log_negativity([0, 1]) < 1e-9                               # which no partial transpose detects
    assert ch.is_entanglement_breaking()                                   # the condition holds all the same
    assert "necessary only" in ch.classify().note
    # one-mode channels and products of them: the condition decides, and the classification carries no note
    eta = 0.6
    for one in (GaussianChannel.loss([eta], thermal=1.02 * eta / (1 - eta)), GaussianChannel.loss([eta, 0.3], thermal=4.0)):
        assert one.is_entanglement_breaking() and one.classify().note == ""
    assert not GaussianChannel.loss([eta], thermal=0.98 * eta / (1 - eta)).is_entanglement_breaking()
