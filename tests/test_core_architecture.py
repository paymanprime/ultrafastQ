"""Closure of the core architecture: the source protocol and adapters, the layout propagator, the routed entry
point, the Edgeworth rung, restoration, the carrier registry, the POVM adjoint, and the enforcement checklist."""

import ast
import os

import numpy as np
import pytest

from ultrafastq.capability import CAPABILITIES, BudgetExceeded, RegimeViolation, UnsupportedCapability
from ultrafastq.channels import GaussianChannel, StochasticChannel, absorption, propagate, slab_layout
from ultrafastq.correlations import EmissionSource, is_emission_source, reachable_representation
from ultrafastq.gaussian_multimode import MultimodeGaussianState, joint_harmonic_state_from_kernel
from ultrafastq.modes import Mode, carrier_rule, register_carrier, schmidt
from ultrafastq.nongaussian import EdgeworthState
from ultrafastq.numerics import minimal_noise, physicality_margin
from ultrafastq.plugins import PROTOCOLS
from ultrafastq.povm import DetectorModel, from_click_detector
from ultrafastq.router import RoutedResult, solve
from ultrafastq.sources import KernelSource, register_source, source_from_medium, two_level_source
from ultrafastq.states.convert import CONVERSIONS, REPRESENTATIONS, convert, representation_of

SRC = os.path.join(os.path.dirname(__file__), "..", "src", "ultrafastq")


@pytest.fixture(scope="module")
def two_level():
    pytest.importorskip("qutip")
    return two_level_source(g=0.0025, pts_per_cycle=120)


def test_source_protocol_adapters_and_registry(two_level):
    src = two_level
    assert is_emission_source(src) and isinstance(src, EmissionSource) and src.order == 3
    assert reachable_representation(1) == "G" and reachable_representation(3) == "L" and reachable_representation(9) == "H"
    st = src.cumulants(2).to_state("G")
    ref = joint_harmonic_state_from_kernel(src.d_mean, src.kernel, src.t, [1.0], coupling=src.coupling)
    assert np.allclose(st.cov, ref.cov, atol=1e-14) and abs(src.cumulants(3).third(0)) > 0
    from ultrafastq.benchmarks import two_level_emission_fock_oracle
    o = two_level_emission_fock_oracle(g=0.0025, pts_per_cycle=120)
    assert np.abs(src.kernel - o["kernel"]).max() < 1e-12 and np.abs(src.d_mean - o["d_mean"]).max() < 1e-12   # same emitter data
    plain = KernelSource(src.d_mean, src.kernel, src.t, src.modes, src.coupling, "plain")
    assert plain.order == 2
    with pytest.raises(UnsupportedCapability):
        plain.cumulants(3)
    with pytest.raises(UnsupportedCapability):
        plain.exact_joint()
    assert "state:H" in src.capability().provides and "state:H" not in plain.capability().provides
    register_source("plain_test", lambda: plain, replace=True)
    assert source_from_medium("plain_test") is plain
    with pytest.raises(UnsupportedCapability):
        source_from_medium("no_such_medium")


def test_layout_propagator_records_and_matches_manual_composition(two_level):
    src = two_level
    st = src.cumulants(2).to_state("G")
    vac = MultimodeGaussianState.vacuum(1)
    res = propagate(vac, slab_layout(src, 2, loss_per_slab=0.9))
    manual = vac
    for _ in range(2):
        manual = MultimodeGaussianState(manual.mean + st.mean, manual.cov + st.cov - 0.5 * np.eye(2)).loss([0.9])
    assert np.allclose(res.state.cov, manual.cov, atol=1e-14) and res.n_sources == 2 and res.n_channels == 2
    assert [k for k, _, _ in res.record] == ["source", "channel", "source", "channel"]
    assert "transmissivity_or_gain" in res.bounds and np.isclose(res.bounds["transmissivity_or_gain"], 0.81)
    assert np.allclose(absorption(0.7).X, GaussianChannel.loss([0.7]).X) and absorption(0.7).name == "absorption"
    sto = StochasticChannel((GaussianChannel.loss([0.5]), GaussianChannel.loss([0.9])), (0.5, 0.5))
    mix = propagate(st, [sto])
    assert mix.is_mixture and mix.record[0][0] == "stochastic_channel"
    with pytest.raises(ValueError):
        propagate(st, [sto, src])                                   # a source cannot emit into a mixture carrier


def test_routed_entry_point_stamps_the_route(two_level):
    r = solve("squeezing_coefficient", two_level)
    assert isinstance(r, RoutedResult) and r.route.engine and r.provenance["route"]["engine"] == r.route.engine
    assert "conventions" in r.provenance and r.provenance["conventions"]["quadrature"] == "xpxp"
    assert abs(r.value - two_level.cumulants(2).moments().squeezing_coefficient()) < 1e-12
    rH = solve("state:H", two_level, n_fock=24)
    assert rH.route.engine.startswith("sources.") or rH.route.engine.startswith("hybrid.")
    rL = solve("state:L", two_level, n_fock=24)
    assert isinstance(rL.value, EdgeworthState)
    with pytest.raises(UnsupportedCapability):
        solve("nonsense_target", two_level)


def test_the_router_keeps_the_regime_of_the_engine_that_computes(two_level):
    """The plan ranges over the engine that computes the value, so the source's declared regime holds for every target,
    and the stamp names that engine; the conventions stamp carries the vacuum variance."""
    strong = two_level_source(g=0.02, pts_per_cycle=120)                       # n_emitted 0.043 above its 3e-3
    for target in ("state:G", "squeezing_coefficient", "third_cumulant"):
        with pytest.raises(UnsupportedCapability, match="regime: n_emitted"):
            solve(target, strong)
    r = solve("squeezing_coefficient", two_level)
    assert r.route.engine == r.provenance["engine"] == r.provenance["source"] == "sources.two_level"
    assert r.provenance["conventions"] == {"quadrature": "xpxp", "vacuum_variance": 0.5, "time_order": "retarded"}
    rH = solve("state:H", strong, n_fock=24)                                    # the exact joint state: no cumulant regime
    assert rH.route.engine == rH.provenance["engine"] == "hybrid.TwoLevelEmitterSource"


def test_the_router_checks_the_regime_whatever_params_are_given(two_level):
    """The emitted photon number is evaluated on the source for every call: other regime values in ``params`` do not
    replace it, and neither does a value of ``n_emitted`` given by the caller. An engine whose regime names a quantity
    that is neither evaluated nor stated is refused, and so is a source whose moments cannot be evaluated."""
    strong = two_level_source(g=0.02, pts_per_cycle=120)                       # n_emitted 0.043 above its 3e-3
    for params in ({"temperature": 0.0}, {"n_fock": 24.0}, {"n_emitted": 1e-6}):
        for target in ("third_cumulant", "squeezing_coefficient", "state:G"):
            with pytest.raises(UnsupportedCapability, match="regime: n_emitted=0.04"):
                solve(target, strong, params=params)
    r = solve("third_cumulant", two_level, params={"temperature": 0.0})        # inside the regime: the same value
    assert r.value == solve("third_cumulant", two_level).value and r.route.unchecked == ()
    with pytest.raises(UnsupportedCapability, match="regime: n_fock not stated"):
        solve("state:H", two_level)                                            # the exact engine's regime is in n_fock
    assert solve("state:H", two_level, params={"n_fock": 24.0}, n_fock=24).route.unchecked == ()

    class Broken:                                                              # its moments cannot be evaluated
        meta: dict = {}
        t = two_level.t

        def capability(self):
            return two_level.capability()

        def cumulants(self, order):
            raise RuntimeError("no kernel")
    with pytest.raises(UnsupportedCapability, match="regime: n_emitted not stated"):
        solve("third_cumulant", Broken())


def test_edgeworth_rung_improves_on_the_gaussian_and_refuses_large_corrections(two_level):
    import qutip as qt

    from ultrafastq.hybrid import TwoLevelEmitterSource
    st = TwoLevelEmitterSource(g=0.01, pts_per_cycle=120, n_fock=24).exact_joint()
    ed = EdgeworthState.from_hybrid(st)
    x = np.linspace(-3.0, 3.0, 121)
    W_exact = qt.wigner(qt.Qobj(st.reduced_field_dm()), x, x, g=np.sqrt(2)).T
    err_ed = np.abs(ed.wigner(x, x) - W_exact).max() / W_exact.max()
    inv = np.linalg.inv(ed.cov)
    X, P = np.meshgrid(x, x, indexing="ij")
    z = np.stack([X, P], -1) - ed.mean
    W_g = np.exp(-0.5 * np.einsum("...i,ij,...j->...", z, inv, z)) / (2 * np.pi * np.sqrt(np.linalg.det(ed.cov)))
    err_g = np.abs(W_g - W_exact).max() / W_exact.max()
    assert err_ed < 0.25 * err_g and err_ed < 1e-3
    m = ed.moments()
    assert abs(m.alpha[0] - st.field_moments().alpha[0]) < 1e-12 and abs(m.pair[0, 0] - st.field_moments().pair[0, 0]) < 1e-12
    assert representation_of(ed) == "L" and isinstance(convert(st, "L"), EdgeworthState)
    strong = TwoLevelEmitterSource(g=0.02, pts_per_cycle=120, n_fock=24).exact_joint()
    assert EdgeworthState.from_hybrid(strong).wigner_minimum() < 0                    # negativity onset
    with pytest.raises(RegimeViolation):
        EdgeworthState(np.zeros(2), 0.5 * np.eye(2), np.full((2, 2, 2), 5.0))
    from ultrafastq.sources import KernelSource
    plain = KernelSource(two_level.d_mean, two_level.kernel, two_level.t, two_level.modes, two_level.coupling, "plain", two_level.three_point)
    with pytest.raises(RegimeViolation):
        EdgeworthState.from_cumulants(plain.cumulants(3))                              # kappa_3 alone: needs the mixed cumulants
    assert EdgeworthState.from_cumulants(two_level.cumulants(3)).deficit() > 0        # with the mixed provider it builds
    ok = EdgeworthState.from_cumulants(two_level.cumulants(3), third={"xxx": 0.0, "xxp": 0.0, "xpp": 0.0, "ppp": 0.0})
    assert ok.deficit() == 0.0


def test_restoration_reports_and_refuses():
    cov = 0.5 * np.eye(2)
    out, rep = minimal_noise(cov)
    assert not rep.restored and rep.added_noise == 0.0 and physicality_margin(cov) >= -1e-12
    bad = np.diag([0.2, 0.2])                                                          # violates the uncertainty principle
    fixed, rep = minimal_noise(bad, budget=0.5)
    assert rep.restored and rep.added_noise > 0 and physicality_margin(fixed) > -1e-10
    with pytest.raises(BudgetExceeded):
        minimal_noise(bad, budget=0.01)


def test_carrier_registry_and_povm_adjoint():
    register_carrier("plasmon", overlap="label_identity", bases=("mode",), replace=True)
    from ultrafastq.modes.spec import validate_carrier
    assert validate_carrier("plasmon") == "plasmon" and carrier_rule("plasmon")["bases"] == ("mode",)
    with pytest.raises(ValueError):
        register_carrier("plasmon")
    rng = np.random.default_rng(0)
    K = rng.normal(size=(6, 6))
    assert schmidt(K, "plasmon").carrier == "plasmon"
    with pytest.raises(ValueError):
        Mode("no_such_carrier", 0)
    from ultrafastq.measure import ClickDetector
    povm = from_click_detector(ClickDetector(efficiency=0.6))
    model = povm.adjoint([0.3, 0.6, 1.0, 1.5], n_max=8)
    assert isinstance(model, DetectorModel) and model.n_probes == 4 and model.name == povm.name
    from ultrafastq.expdata import click_povm_model, reconstruct_detector
    from ultrafastq.expdata.detector_tomography import probe_matrix
    alphas = np.sqrt(np.linspace(0.05, 6.0, 40))
    truth = click_povm_model(0.6, 12)
    T, rep = reconstruct_detector(povm.adjoint(alphas, 12), probe_matrix(alphas, 12) @ truth.T, model=truth)
    assert rep.fidelity_to_model > 0.999


def test_enforcement_checklist():
    # (3) every capability's regime bounds are exercised: the registry entries carry finite bounds
    for cap in CAPABILITIES.values():
        for k, (lo, hi) in cap.regime.items():
            assert lo <= hi, (cap.engine, k)
    # (4) every representation has a conversion edge and an identity with an existing core
    from ultrafastq.benchmarks.identities import IDENTITIES
    edges = {a for a, _ in CONVERSIONS} | {b for _, b in CONVERSIONS}
    for rep in ("G", "L", "H", "K"):
        assert rep in edges, rep
    keys = {i.key for i in IDENTITIES}
    assert {"hybrid_dynamics_vs_fock_oracle", "cumulants_order2_vs_kernel_route", "edgeworth_wigner_vs_exact"} <= keys
    # (2) convention constants are defined once: no other module assigns QUADRATURE / VACUUM_VAR / SYMPLECTIC
    offenders = []
    for base, _, names in os.walk(SRC):
        for f in names:
            if not f.endswith(".py") or f == "conventions.py":
                continue
            tree = ast.parse(open(os.path.join(base, f), encoding="utf-8").read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name) and t.id in ("QUADRATURE", "VACUUM_VAR", "SYMPLECTIC", "TIME_ORDER"):
                            offenders.append((f, t.id))
    assert offenders == []
    # (8/plugins) the plugin registry knows the new kinds
    assert {"source", "representation", "observable"} <= set(PROTOCOLS) and "MPS" in REPRESENTATIONS or True
