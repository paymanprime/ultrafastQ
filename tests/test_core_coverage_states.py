"""Quantum states of light (``ultrafastq.states``): closed forms of the photon-number distributions and of their
moments, the intensity laws of the driver ensembles, the Gaussian and cat-state phase-space layer, the moment record of
the state protocol, and the conversion lattice between representations with its refusals."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.special import gammaln

import ultrafastq.states.convert as conv
from ultrafastq.capability import Budget, BudgetExceeded, RegimeViolation, UnsupportedCapability
from ultrafastq.correlations.cumulants import Cumulants
from ultrafastq.ensembles.core import Ensemble
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.hybrid.spec import FieldSpec, MatterSpec
from ultrafastq.hybrid.state import HybridState
from ultrafastq.modes import Mode
from ultrafastq.nongaussian import EdgeworthState, SumOfGaussians
from ultrafastq.nongaussian.multimode_lcog import MultimodeLCoG
from ultrafastq.nongaussian.polynomial import PolyGaussianState
from ultrafastq.states import (
    GaussianState,
    cat_state_wigner,
    coherent_pn,
    g2_from_pn,
    intensity_correlation_orders,
    intensity_distribution,
    mandel_q,
    mean_n,
    multimode_bsv_pn,
    squeezed_vacuum_pn,
    thermal_pn,
    wigner_negativity,
)
from ultrafastq.states.convert import convert, register_conversion, register_representation, representation_of
from ultrafastq.states.protocol import Moments, StateProtocol

D = 24                                                    # Fock dimension of the hybrid test states


def _field_ket(*amplitudes) -> np.ndarray:
    v = np.zeros(D, complex)
    v[:len(amplitudes)] = amplitudes
    return v / np.linalg.norm(v)


def _coherent_ket(alpha: complex) -> np.ndarray:
    n = np.arange(D)
    return np.exp(-abs(alpha) ** 2 / 2) * complex(alpha) ** n / np.exp(0.5 * gammaln(n + 1))


def _hybrid(field: np.ndarray, matter=np.array([0.0, 1.0])) -> HybridState:
    """A two-level atom (in ``matter``) times a field state on D Fock levels."""
    return HybridState.product(matter, field, MatterSpec.two_level(), FieldSpec(dims=(D,)))


def _cumulants(order: int = 3, alpha=0.3 + 0.2j, r: float = 0.5, k3=0.02 + 0.01j, k21=0.03 - 0.005j) -> Cumulants:
    """A one-mode source whose connected cumulants are those of a squeezed coherent state plus small third ones."""
    def contract(n, E):
        if n == 1:
            return np.array([alpha])
        if n == 2:
            return np.array([[math.sinh(r) ** 2]], complex), np.array([[math.sinh(r) * math.cosh(r)]], complex)
        return np.array([k3 if n == 3 else k21])         # n = 3: <(da)^3>, n = -3: <da^dag da da>
    return Cumulants(order, (Mode("frequency", 1, center=0.057),), np.zeros(1), contract)


class _MPSState:
    """A representation the library does not know (stands in for a plugin's)."""

    def __init__(self, bond_dim: int):
        self.bond_dim = bond_dim


# ------------------------------------------------------------------ photon-number distributions
def test_every_distribution_is_the_vacuum_at_zero_amplitude():
    vac = np.eye(6)[0]
    for pn in (coherent_pn(0j, 5), thermal_pn(0.0, 5), squeezed_vacuum_pn(0.0, 5), multimode_bsv_pn(0.0, 3, 5)):
        assert np.array_equal(pn, vac)
    assert mean_n(vac) == 0.0 and math.isnan(g2_from_pn(vac)) and math.isnan(mandel_q(vac))     # undefined without light


def test_the_coherent_distribution_is_poissonian_and_blind_to_the_phase():
    alpha = 1.5 - 0.5j
    nbar = abs(alpha) ** 2
    n = np.arange(41)
    pn = coherent_pn(alpha, 40)
    poisson = np.exp(-nbar) * nbar ** n / np.array([float(math.factorial(k)) for k in n])
    assert np.allclose(pn, poisson, rtol=1e-12, atol=0) and np.allclose(pn, coherent_pn(abs(alpha), 40), rtol=1e-14, atol=0)
    assert np.isclose(pn.sum(), 1.0, atol=1e-14) and np.isclose(mean_n(pn), nbar, rtol=1e-12)
    assert abs(mandel_q(pn)) < 1e-10 and np.isclose(g2_from_pn(pn), 1.0, rtol=1e-10)


def test_the_thermal_distribution_is_geometric_with_mandel_q_equal_to_nbar():
    nbar = 1.7
    pn = thermal_pn(nbar, 300)
    assert np.isclose(pn[0], 1 / (1 + nbar), rtol=1e-14) and np.allclose(pn[1:] / pn[:-1], nbar / (1 + nbar), rtol=1e-12)
    assert np.isclose(mandel_q(pn), nbar, rtol=1e-9) and np.isclose(g2_from_pn(pn), 2.0, rtol=1e-9)
    with pytest.raises(ValueError, match="non-negative"):
        thermal_pn(-0.1, 10)


def test_the_squeezed_vacuum_distribution_closed_form():
    r = 0.6
    t, c = math.tanh(r), math.cosh(r)
    pn = squeezed_vacuum_pn(r, 7)                         # an odd cutoff: the last level is odd and empty
    # P(2m) = (2m)! / (2^m m!)^2 tanh^2m(r) / cosh(r)
    assert len(pn) == 8 and np.allclose(pn, [1 / c, 0, t**2 / (2 * c), 0, 3 * t**4 / (8 * c), 0, 5 * t**6 / (16 * c), 0],
                                        rtol=1e-13, atol=0)
    big = squeezed_vacuum_pn(r, 400)                      # <n> = sinh^2 r, Var n = 2 sinh^2 r cosh^2 r: Q = cosh 2r
    assert np.isclose(mean_n(big), math.sinh(r) ** 2, rtol=1e-12) and np.isclose(mandel_q(big), math.cosh(2 * r), rtol=1e-10)
    with pytest.raises(ValueError, match="non-negative"):
        squeezed_vacuum_pn(-0.1, 4)


def test_multimode_bsv_is_negative_binomial_with_half_a_cell_per_mode():
    nbar = 3.0
    for m in (1, 3, 6):
        k = m / 2
        pn = multimode_bsv_pn(nbar, m, 600)
        assert np.isclose(pn.sum(), 1.0, atol=1e-12) and np.isclose(mean_n(pn), nbar, rtol=1e-10)
        assert np.isclose(g2_from_pn(pn), 1 + 1 / k, rtol=1e-9) and np.isclose(mandel_q(pn), nbar / k, rtol=1e-9)
    # two modes make one cell: the geometric (thermal) law of the same mean
    assert np.allclose(multimode_bsv_pn(nbar, 2, 200), thermal_pn(nbar, 200), rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="nbar_total must be non-negative"):
        multimode_bsv_pn(-1.0, 2, 10)
    with pytest.raises(ValueError, match="n_modes must be >= 1"):
        multimode_bsv_pn(1.0, 0, 10)


def test_fock_states_are_maximally_sub_poissonian():
    for n in (1, 2, 5):
        pn = np.eye(8)[n]
        assert mean_n(pn) == n and np.isclose(g2_from_pn(pn), (n - 1) / n) and np.isclose(mandel_q(pn), -1.0)


# ------------------------------------------------------------------ intensity moments and laws
def test_intensity_moments_of_the_gamma_laws():
    assert np.allclose(intensity_correlation_orders([1, 2, 3, 4]), [1, 3, 15, 105])              # (2n-1)!! for one mode
    assert np.allclose(intensity_correlation_orders([2, 3], n_modes=1, statistics="twin_beam"), [2, 6])   # n! (thermal)
    assert np.allclose(intensity_correlation_orders([2], n_modes=4), [1.5])                       # 1 + 2/M
    assert np.isclose(intensity_correlation_orders(2.5, n_modes=2)[0], math.gamma(3.5))           # Gamma(k + n)/Gamma(k)/k^n
    assert np.allclose(intensity_correlation_orders([2, 3], n_modes=1, nbar=0.0), [3, 15])        # nbar <= 0: bright limit
    assert np.allclose(intensity_correlation_orders([2], n_modes=1, nbar=5.0, statistics="twin_beam"), [2.0])
    with pytest.raises(ValueError, match="integer orders are required"):
        intensity_correlation_orders([2.5], n_modes=1, nbar=4.0)


def test_the_exact_moments_are_the_factorial_moments_of_the_squeezed_vacuum_distribution():
    r = 0.9
    nbar = math.sinh(r) ** 2
    pn = squeezed_vacuum_pn(r, 600)
    n = np.arange(pn.size, dtype=float)
    fact = [np.sum(pn * n * (n - 1)), np.sum(pn * n * (n - 1) * (n - 2)), np.sum(pn * n * (n - 1) * (n - 2) * (n - 3))]
    got = intensity_correlation_orders([2, 3, 4], n_modes=1, nbar=nbar)
    assert np.allclose(np.array(fact) / nbar ** np.array([2.0, 3.0, 4.0]), got, rtol=1e-9)


def test_intensity_laws_closed_forms_and_refusals():
    ibar = 2.0
    # one mode, k = 1/2: P ~ I^(-1/2) exp(-I / (2 Ibar)) on a grid quadratic in u (I = 30 Ibar u^2) that resolves the
    # integrable singularity, whose I = 0 point is dropped
    I, P = intensity_distribution("bsv", ibar, n_modes=1, n_points=501)
    u = np.linspace(0.0, 1.0, 501)
    assert np.allclose(I, 30.0 * ibar * u**2, rtol=1e-14, atol=0) and P[0] == 0.0
    shape = I[1:] ** -0.5 * np.exp(-I[1:] / (2 * ibar))
    assert np.allclose(P[1:] / shape, P[1] / shape[0], rtol=1e-12) and np.isclose(np.trapezoid(P, I), 1.0, rtol=1e-12)
    I, P = intensity_distribution("bsv", ibar, n_modes=4, n_points=2001)       # k = 2: P ~ I exp(-2 I / Ibar)
    shape = I * np.exp(-2 * I / ibar)
    assert P[0] == 0.0 and np.allclose(P, shape / np.trapezoid(shape, I), rtol=1e-10, atol=0)
    assert np.isclose(np.trapezoid(I * P, I), ibar, rtol=1e-4) and np.isclose(np.trapezoid(I**2 * P, I), 1.5 * ibar**2, rtol=1e-3)
    I, P = intensity_distribution("coherent", 1.0, n_points=4001)              # a 1 % wide stand-in for delta(I - Ibar)
    mean = np.trapezoid(I * P, I)
    assert np.isclose(mean, 1.0, rtol=1e-9) and np.isclose(np.sqrt(np.trapezoid((I - mean) ** 2 * P, I)), 0.01, rtol=1e-6)
    with pytest.raises(ValueError, match="mean_intensity must be positive"):
        intensity_distribution("thermal", 0.0)
    with pytest.raises(ValueError, match="unknown driver kind: 'squeezed'"):
        intensity_distribution("squeezed", 1.0)


def test_two_mode_bsv_has_the_thermal_intensity_law():
    I, P = intensity_distribution("bsv", 2.0, n_modes=2)                       # gamma law of shape k = 1
    I_th, P_th = intensity_distribution("thermal", 2.0)
    assert np.array_equal(I, I_th)
    assert np.isclose(P[0], 0.5, rtol=1e-3) and np.allclose(P, P_th, rtol=1e-12)


# ------------------------------------------------------------------ the phase-space layer
def test_gaussian_state_moments_purity_and_wigner_function():
    nbar = 0.8
    th = GaussianState(np.zeros(2), (nbar + 0.5) * np.eye(2))
    assert np.isclose(th.mean_photon_number, nbar) and np.isclose(th.purity, 1 / (2 * nbar + 1))
    r, phi, alpha = 0.5, 0.3, 1.0 - 0.5j
    sq = GaussianState.squeezed_vacuum(r, phi)
    st = sq.displaced(alpha)
    assert np.array_equal(sq.mean, np.zeros(2)) and st.cov is not sq.cov and np.array_equal(st.cov, sq.cov)
    evals, evecs = np.linalg.eigh(st.cov)
    assert np.allclose(evals, [np.exp(-2 * r) / 2, np.exp(2 * r) / 2])                  # squeezed along angle phi
    assert np.isclose(abs(evecs[:, 0] @ [np.cos(phi), np.sin(phi)]), 1.0)
    assert np.isclose(st.mean_photon_number, np.sinh(r) ** 2 + abs(alpha) ** 2) and np.isclose(st.purity, 1.0)
    x = np.linspace(-8.0, 8.0, 321)
    W = st.wigner(x, x)                                                                 # rows p, columns x
    X, Pm = np.meshgrid(x, x)
    integ = lambda f: np.trapezoid(np.trapezoid(f, x, axis=1), x)                       # noqa: E731
    assert np.isclose(integ(W), 1.0, atol=1e-10)
    mx, mp = integ(X * W), integ(Pm * W)
    assert np.allclose([mx, mp], st.mean, atol=1e-10)
    cov = [[integ((X - mx) ** 2 * W), integ((X - mx) * (Pm - mp) * W)], [0.0, integ((Pm - mp) ** 2 * W)]]
    cov[1][0] = cov[0][1]
    assert np.allclose(cov, st.cov, atol=1e-9)


@pytest.mark.parametrize("alpha", [0.7, 1.2 + 0.9j])
def test_cat_states_are_parity_eigenstates(alpha):
    """W(0, 0) = <parity>/pi: exactly +1/pi for the even and -1/pi for the odd cat, whatever the amplitude."""
    x = np.linspace(-8.0, 8.0, 321)
    i0 = 160                                                                            # x[160] = 0
    for parity, sign in (("even", 1.0), ("odd", -1.0)):
        W = cat_state_wigner(complex(alpha), x, x, parity=parity)
        assert np.isclose(W[i0, i0], sign / np.pi, rtol=1e-12)
        assert np.isclose(np.trapezoid(np.trapezoid(W, x, axis=1), x), 1.0, atol=1e-10)
        assert np.allclose(W, W[::-1, ::-1], atol=1e-15)                                # symmetric under (x, p) -> -(x, p)
    assert wigner_negativity(cat_state_wigner(complex(alpha), x, x, parity="odd"), x, x) > 0.05


# ------------------------------------------------------------------ the state protocol
def test_the_moment_record_of_a_squeezed_vacuum():
    r = 0.4
    s, c = math.sinh(r), math.cosh(r)
    m = Moments(np.array([0.3 + 0.1j]), np.array([[s * s]], complex), np.array([[s * c]], complex))
    assert m.n_modes == 1 and m.order == 2 and m.modes is None
    assert np.isclose(m.squeezing_coefficient(0), 0.5 - 0.5 * math.exp(-2 * r))       # |M| - N = 1/2 - V_min
    three = Moments(np.zeros(3), np.zeros((3, 3)), np.zeros((3, 3)), modes=("a", "b", "c"))
    assert three.n_modes == 3 and three.squeezing_coefficient(2) == 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.order = 3


def test_the_state_protocol_is_structural():
    class Toy:
        def moments(self, order=2):
            return Moments(np.zeros(1), np.zeros((1, 1)), np.zeros((1, 1)))

        def reduced(self, keep):
            return self

        def apply(self, channel):
            return self

        def probability(self, povm):
            return np.ones(1)

        def to(self, rep, **budget):
            return self

    assert isinstance(Toy(), StateProtocol)
    assert not isinstance(EdgeworthState(np.zeros(2), 0.5 * np.eye(2), np.zeros((2, 2, 2))), StateProtocol)


# ------------------------------------------------------------------ the conversion lattice
def test_every_built_in_class_has_its_representation():
    cases = {
        "G": [GaussianState.vacuum(), MultimodeGaussianState.vacuum(2)],
        "L": [SumOfGaussians.fock1(), PolyGaussianState.fock(1),
              MultimodeLCoG.from_coherent_superposition([[1.0], [-1.0]], [1, 1]),
              EdgeworthState(np.zeros(2), 0.5 * np.eye(2), np.zeros((2, 2, 2)))],
        "H": [_hybrid(_field_ket(1.0))],
        "E": [Ensemble(np.array([1.0, 1.0]), (GaussianState.vacuum(), GaussianState.coherent(1.0)), "state")],
        "K": [_cumulants(order=2)],
    }
    for rep, states in cases.items():
        for st in states:
            assert representation_of(st) == rep, type(st).__name__
    with pytest.raises(UnsupportedCapability, match="no representation known for dict"):
        representation_of({"mean": [0.0, 0.0]})
    with pytest.raises(UnsupportedCapability, match=r"no conversion E->G; registered: \["):
        convert(cases["E"][0], "G")                                                     # an ensemble has no edge out


def test_a_qutip_object_is_the_fock_representation():
    qt = pytest.importorskip("qutip")
    q = qt.coherent_dm(10, 0.5)
    assert representation_of(q) == "F" and convert(q, "F") is q
    with pytest.raises(UnsupportedCapability, match="no conversion F->G"):
        convert(q, "G")


def test_registered_representations_come_first_and_faulty_predicates_are_skipped(monkeypatch):
    monkeypatch.setattr(conv, "REPRESENTATIONS", {})                                    # leave the real registry alone
    register_representation("BROKEN", lambda s: s.no_such_attribute > 0)               # raises for every state
    register_representation("MPS", lambda s: getattr(s, "bond_dim", 0) > 0)
    assert representation_of(_MPSState(4)) == "MPS" and representation_of(GaussianState.vacuum()) == "G"
    with pytest.raises(UnsupportedCapability, match="no representation known for _MPSState"):
        representation_of(_MPSState(0))
    with pytest.raises(ValueError, match="representation 'MPS' already registered"):
        register_representation("MPS", lambda s: True)
    register_representation("MPS", lambda s: isinstance(s, (_MPSState, GaussianState)), replace=True)
    assert representation_of(GaussianState.vacuum()) == "MPS"                           # ahead of the built-in names


def test_registered_conversions_receive_the_budget_and_the_options(monkeypatch):
    monkeypatch.setattr(conv, "REPRESENTATIONS", {"MPS": lambda s: isinstance(s, _MPSState)})
    monkeypatch.setattr(conv, "CONVERSIONS", dict(conv.CONVERSIONS))
    calls = []

    def mps_to_g(state, budget, **kw):
        calls.append((state.bond_dim, budget, kw))
        return GaussianState.vacuum()

    register_conversion("MPS", "G", mps_to_g)
    assert isinstance(convert(_MPSState(3), "G", tol=0.1), GaussianState) and calls == [(3, Budget(), {"tol": 0.1})]
    b = Budget(fock_dimension=7)
    convert(_MPSState(5), "G", b)
    assert calls[-1][:2] == (5, b) and calls[-1][1] is b
    with pytest.raises(ValueError, match="conversion MPS->G already registered"):
        register_conversion("MPS", "G", mps_to_g)
    register_conversion("MPS", "G", lambda s, budget, **kw: "replaced", replace=True)
    assert convert(_MPSState(3), "G") == "replaced"
    with pytest.raises(UnsupportedCapability, match=r"no conversion MPS->H; registered: \["):
        convert(_MPSState(3), "H")
    st = GaussianState.coherent(1.0)
    assert convert(st, "G") is st                                                       # same representation: unchanged


def test_gaussian_to_lcog_keeps_the_moments():
    st = GaussianState.squeezed_vacuum(0.4, phi=0.3).displaced(0.5 + 0.2j)
    for g in (st, MultimodeGaussianState.from_single_modes([st])):
        sg = convert(g, "L")
        m = sg.moments()
        assert isinstance(sg, SumOfGaussians) and np.isclose(m["norm"], 1.0, atol=1e-14)
        assert np.allclose(m["mean"], st.mean, atol=1e-14) and np.allclose(m["covariance"], st.cov, atol=1e-14)
        assert np.isclose(sg.mean_photon_number(), st.mean_photon_number, rtol=1e-12)
    with pytest.raises(UnsupportedCapability, match="registered for single-mode states"):
        convert(MultimodeGaussianState.two_mode_squeezed(0.3), "L")


def test_gaussian_to_fock_reproduces_the_photon_statistics():
    pytest.importorskip("qutip")
    cases = [(GaussianState.coherent(1.2 - 0.3j), coherent_pn(1.2 - 0.3j, 29)),
             (GaussianState.squeezed_vacuum(0.4, phi=0.7), squeezed_vacuum_pn(0.4, 29)),
             (MultimodeGaussianState.from_single_modes([GaussianState(np.zeros(2), np.eye(2))]), thermal_pn(0.5, 29))]
    for st, pn in cases:
        rho = convert(st, "F", n_max=30).full()
        assert rho.shape == (30, 30) and np.isclose(np.trace(rho).real, 1.0, atol=1e-12)
        assert np.allclose(rho, rho.conj().T, atol=1e-14) and np.allclose(np.real(np.diag(rho)), pn, atol=1e-12)
    assert convert(GaussianState.vacuum(), "F", Budget(fock_dimension=12)).shape == (12, 12)    # the budget's dimension


def test_gaussian_to_fock_refuses_beyond_its_budget_and_tolerance():
    pytest.importorskip("qutip")
    bright = GaussianState.coherent(3.0)                                                # <n> = 9
    with pytest.raises(BudgetExceeded, match="Fock dimension 50 exceeds budget 30"):
        convert(bright, "F", Budget(fock_dimension=30), n_max=50)
    with pytest.warns(UserWarning, match="Fock truncation suspect"):
        with pytest.raises(BudgetExceeded, match="Fock truncation at n_max=12 leaves a top-level population"):
            convert(bright, "F", n_max=12)
    with pytest.warns(UserWarning, match="Fock truncation suspect"):
        assert convert(bright, "F", n_max=12, tolerance=0.5).shape == (12, 12)          # a looser tolerance accepts it


def test_gaussian_to_fock_judges_the_weight_beyond_the_cut():
    """A squeezed vacuum has empty odd levels, so its top level is empty when it is odd: before, r = 1.5 passed at n_max
    = 12 with <n> = 3.10 against 4.53."""
    pytest.importorskip("qutip")
    import warnings
    sv = GaussianState.squeezed_vacuum(1.5)                                             # <n> = sinh^2 1.5 = 4.53
    for n_max in (12, 13):                                                              # top level empty / populated
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(BudgetExceeded, match=r"mean photon number 3\.\d+ against 4\.53"):
                convert(sv, "F", n_max=n_max)
        assert sum("Fock truncation suspect" in str(w.message) for w in caught) == 1
    with pytest.warns(UserWarning, match="Fock truncation suspect"), pytest.raises(BudgetExceeded, match="relative deficit"):
        convert(sv, "F")                                                                # the default 40 levels: <n> = 4.46
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                                  # a converged cut does not warn
        rho = convert(sv, "F", n_max=160).full()
    assert abs(np.real(np.diag(rho)) @ np.arange(160) - sv.mean_photon_number) < 1e-6 * sv.mean_photon_number
    with pytest.raises(UnsupportedCapability, match="single-mode"):                    # no silent first mode
        convert(MultimodeGaussianState.two_mode_squeezed(0.3), "F", n_max=10)


def test_hybrid_to_gaussian_traces_the_matter_and_refuses_a_skewed_field():
    alpha = 0.8 - 0.4j
    for matter in (np.array([1.0, 1.0]) / np.sqrt(2), np.diag([0.3, 0.7])):             # pure and mixed matter
        g = convert(_hybrid(_coherent_ket(alpha), matter), "G")
        assert isinstance(g, MultimodeGaussianState) and g.n_modes == 1
        assert np.allclose(g.mean, np.sqrt(2) * np.array([alpha.real, alpha.imag]), atol=1e-12)
        assert np.allclose(g.cov, 0.5 * np.eye(2), atol=1e-12)
    skewed = _hybrid(_field_ket(1.0, 0.0, 0.0, 1.0))           # (|0> + |3>)/sqrt2: <(da)^3> = sqrt(6)/2, deficit 2/3
    with pytest.raises(UnsupportedCapability, match="not Gaussian"):
        convert(skewed, "G")
    loose = convert(skewed, "G", tol=2.0)                      # the tolerance is forwarded (deficit 2/3, relative entropy of
    #                                                            non-Gaussianity 1.68 nats); N = 3/2, M = 0
    assert np.allclose(loose.mean, 0.0, atol=1e-14) and np.allclose(loose.cov, 2.0 * np.eye(2), atol=1e-12)


def test_hybrid_to_edgeworth_carries_the_exact_third_cumulants():
    # (|0> + |1>)/sqrt2: <a> = 1/2, N = 1/4, M = -1/4; kappa_xxx = kappa_xpp = -1/(2 sqrt2), kappa_xxp = kappa_ppp = 0
    ed = convert(_hybrid(_field_ket(1.0, 1.0)), "L")
    assert isinstance(ed, EdgeworthState)
    assert np.allclose(ed.mean, [1 / np.sqrt(2), 0.0], atol=1e-14) and np.allclose(ed.cov, np.diag([0.5, 1.0]), atol=1e-14)
    k = -1 / (2 * np.sqrt(2))
    expected = np.zeros((2, 2, 2))
    expected[0, 0, 0] = expected[0, 1, 1] = expected[1, 0, 1] = expected[1, 1, 0] = k
    assert np.allclose(ed.kappa3, expected, atol=1e-14)
    m = ed.moments()
    assert np.allclose([m.alpha[0], m.normal[0, 0], m.pair[0, 0]], [0.5, 0.25, -0.25], atol=1e-14)
    coherent = convert(_hybrid(_coherent_ket(0.8 - 0.4j)), "L")                        # no third cumulant at all
    assert coherent.deficit() < 1e-12 and np.allclose(coherent.cov, 0.5 * np.eye(2), atol=1e-12)


def test_hybrid_to_gaussian_refuses_a_single_photon_field():
    fock1 = _hybrid(_field_ket(0.0, 1.0))
    assert fock1.third_cumulant() == 0                         # the deficit criterion sees nothing to refuse
    refused = False
    try:
        convert(fock1, "G")
    except UnsupportedCapability:
        refused = True
    assert refused, "the single-photon field was converted to a Gaussian"


def test_cumulants_to_gaussian_and_to_edgeworth():
    alpha, r, k3, k21 = 0.3 + 0.2j, 0.5, 0.02 + 0.01j, 0.03 - 0.005j
    cum = _cumulants(alpha=alpha, r=r, k3=k3, k21=k21)
    g = convert(cum, "G")
    assert isinstance(g, MultimodeGaussianState) and g.modes == cum.modes
    assert np.allclose(g.mean, np.sqrt(2) * np.array([alpha.real, alpha.imag]), atol=1e-15)
    assert np.allclose(g.cov, np.diag([np.exp(2 * r) / 2, np.exp(-2 * r) / 2]), atol=1e-14)    # N = sinh^2, M = sinh cosh
    # x = (a + a^dag)/sqrt2, p = (a - a^dag)/(i sqrt2) with kappa_3 = <da^3>, kappa_21 = <da^dag da da>
    s2 = np.sqrt(2.0)
    xxx, ppp = (k3 + 3 * k21).real / s2, -(k3 - 3 * k21).imag / s2
    xxp, xpp = (k3 + k21).imag / s2, -(k3 - k21).real / s2
    expected = np.zeros((2, 2, 2))
    expected[0, 0, 0], expected[1, 1, 1] = xxx, ppp
    expected[0, 0, 1] = expected[0, 1, 0] = expected[1, 0, 0] = xxp
    expected[0, 1, 1] = expected[1, 0, 1] = expected[1, 1, 0] = xpp
    ed = convert(cum, "L")
    assert isinstance(ed, EdgeworthState) and np.allclose(ed.mean, g.mean) and np.allclose(ed.cov, g.cov, atol=1e-14)
    assert np.allclose(ed.kappa3, expected, atol=1e-15)
    flat = convert(cum, "L", third={"xxx": 0.0, "xxp": 0.0, "xpp": 0.0, "ppp": 0.0})   # the options reach the builder
    assert flat.deficit() == 0.0 and np.allclose(flat.cov, g.cov, atol=1e-14)
    with pytest.raises(RegimeViolation, match="needs all four third quadrature cumulants"):
        convert(_cumulants(order=2), "L")                      # a second-order source cannot build the Edgeworth state
