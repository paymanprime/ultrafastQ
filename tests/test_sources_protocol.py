# SPDX-License-Identifier: MIT
"""

Every registered source passes the protocol check; the check refuses sources that break it; the exports read through
the contractions are the kernels the sources hold; the route chooser follows the capability and route_recommendation's
preference order; the harmonic-state routes agree where their domains overlap on the 1D atom (kernel, classical and
exact two-mode QED routes) and on the two-level emitter (kernel, exact joint and regression routes).

Tolerances: 1e-12 of the natural scale for identities computed by two codes or two contractions (round-off); the
tolerances of the agreements are those of sources.protocol.ATOMIC_TOLERANCES and TWO_LEVEL_TOLERANCES, stated there
before the computation (the 1 % of cell atomic-source-qed-fock for the photon numbers and amplitudes)."""
from dataclasses import replace

import numpy as np
import pytest

from ultrafastq.capability import UnsupportedCapability
from ultrafastq.modes import harmonic_spec
from ultrafastq.qhhg.hierarchy import OBSERVABLES, ROUTES, route_recommendation
from ultrafastq.sources import SOURCES, KernelSource, register_source
from ultrafastq.sources.collective import CollectiveSource
from ultrafastq.sources.protocol import (
    ATOMIC_TOLERANCES,
    EXAMPLES,
    TWO_LEVEL_TOLERANCES,
    _preference,
    atomic_route_agreement,
    check_source,
    example_source,
    kernel_export,
    protocol_report,
    route_recommendation_for_source,
    route_table_for_source,
    two_level_route_agreement,
)

BUILT_IN = ("hubbard", "intraband", "lindblad", "tdse3d_atomic", "tdse_atomic", "two_level")


@pytest.fixture(scope="module")
def examples():
    return {name: example_source(name) for name in BUILT_IN}


@pytest.fixture(scope="module")
def small_two_level():
    """The oracle's emitter on 40 points per cycle (241 source times): cheap material for the refusals."""
    return example_source("two_level", pts_per_cycle=40)


def test_every_registered_source_satisfies_the_protocol(examples):
    assert set(BUILT_IN) <= set(SOURCES) and set(BUILT_IN) <= set(EXAMPLES)
    rep = protocol_report(BUILT_IN, sources=examples)
    assert rep["all_passed"], {n: r["failed"] for n, r in rep["sources"].items()}
    for name, r in rep["sources"].items():
        c = r["checks"]
        assert r["export"] == ("contractions" if name == "lindblad" else "attributes")
        assert c["kernel_hermitian"]["value"] <= 1e-12 and c["kernel_positive_semidefinite"]["value"] >= -1e-9
        assert c["kernel_export"]["value"] <= 1e-12 and c["mean"]["value"] <= 1e-12 and c["time_grid"]["value"] < 1
        assert c["exact_joint"]["value"] == (1.0 if name == "two_level" else 0.0)
        assert all(v["required"] for k, v in c.items() if k != "three_point_off_diagonal")
    two = rep["sources"]["two_level"]["checks"]
    assert two["ladder"]["value"] == 3.0 and two["third_order"]["value"] <= 1e-12
    assert rep["sources"]["hubbard"]["checks"]["gaussian_state_physical"]["detail"].endswith("physical to fourth order only")


def test_the_report_covers_every_registered_name_and_a_plugin_source(small_two_level):
    plain = KernelSource(small_two_level.d_mean, small_two_level.kernel, small_two_level.t, small_two_level.modes,
                         small_two_level.coupling, "plain")
    register_source("protocol_test_plain", lambda: plain, replace=True)
    try:
        assert example_source("protocol_test_plain") is plain
        rep = protocol_report(["protocol_test_plain"])
        assert rep["all_passed"] and rep["sources"]["protocol_test_plain"]["example"] == "the factory without arguments"
        register_source("protocol_test_needs_args", lambda x: plain, replace=True)
        with pytest.raises(UnsupportedCapability):
            example_source("protocol_test_needs_args")
        bad = protocol_report(["protocol_test_needs_args"])
        assert not bad["all_passed"] and "error" in bad["sources"]["protocol_test_needs_args"]
    finally:
        SOURCES.pop("protocol_test_plain", None)
        SOURCES.pop("protocol_test_needs_args", None)
    with pytest.raises(UnsupportedCapability):
        example_source("no_such_source")


def test_exports_through_the_contractions_are_the_held_kernels(examples):
    """The kernel a KernelSource holds is the one its contractions use; the Lindblad source without dissipation, read
    through its contractions alone, is the two-level oracle's kernel and mean (the regression theorem)."""
    src = examples["tdse_atomic"]
    att, con = kernel_export(src), kernel_export(src, via="contractions")
    s = np.max(np.real(np.diag(att["kernel"])) + np.abs(att["mean"]) ** 2)
    assert att["how"] == "attributes" and con["how"] == "contractions"
    assert np.max(np.abs(att["kernel"] - con["kernel"])) < 1e-12 * s and np.max(np.abs(att["mean"] - con["mean"])) < 1e-12 * np.sqrt(s)
    hi = np.maximum.outer(np.arange(src.t.size), np.arange(src.t.size))
    lo = np.minimum.outer(np.arange(src.t.size), np.arange(src.t.size))
    assert np.max(np.abs(con["time_ordered"] - att["kernel"][hi, lo])) < 1e-12 * s
    two = examples["two_level"]
    closed = example_source("lindblad", rate=0.0, pts_per_cycle=120)
    lin = kernel_export(closed)
    assert lin["how"] == "contractions" and np.array_equal(lin["t"], two.t)
    assert np.max(np.abs(lin["kernel"] - two.kernel)) < 1e-12 and np.max(np.abs(lin["mean"] - two.d_mean)) < 1e-12
    sub = kernel_export(two, times=[0, 5, 100])
    assert sub["kernel"].shape == (3, 3) and np.array_equal(sub["t"], two.t[[0, 5, 100]])
    with pytest.raises(UnsupportedCapability):
        kernel_export(closed, via="attributes")


def test_the_check_refuses_sources_that_break_the_protocol(small_two_level):
    base = small_two_level
    # a collective source inherits exact_joint and state:H from its emitter's capability but serves no exact joint route
    col = check_source(CollectiveSource(base, 2, 0.2))
    assert not col["passed"] and col["failed"] == ["exact_joint"] and col["export"] == "contractions"
    # the Edgeworth rung needs the mixed third cumulant: state:L without the mixed provider is refused
    plain3 = KernelSource(base.d_mean, base.kernel, base.t, base.modes, base.coupling, "plain3", base.three_point)
    r = check_source(plain3)
    assert r["failed"] == ["third_order"] and "state:L is declared without the mixed provider" in r["checks"]["third_order"]["detail"]
    # a kernel that is not a covariance
    neg = KernelSource(base.d_mean, -base.kernel, base.t, base.modes, base.coupling, "negative")
    r = check_source(neg)
    assert {"kernel_positive_semidefinite", "gaussian_state_physical"} <= set(r["failed"])
    # a mode above the Nyquist frequency of the source times (pi / dt = 20 here)
    fast = KernelSource(base.d_mean, base.kernel, base.t, harmonic_spec(1.0, [25]), base.coupling, "fast")
    assert check_source(fast)["failed"] == ["time_grid"]
    # outside the declared regime (n_emitted <= 3e-3): the same emitter at four times the coupling
    strong = replace(base, coupling=0.01)
    assert check_source(strong, run_exact_joint=False)["failed"] == ["in_declared_regime"]
    # a non-Hermitian kernel
    skew = base.kernel.copy()
    skew[5, 3] += 1e-3
    assert "kernel_hermitian" in check_source(KernelSource(base.d_mean, skew, base.t, base.modes, base.coupling, "skew"))["failed"]


def test_degenerate_sources_are_refused_not_crashed():
    from ultrafastq.capability import Capability
    from ultrafastq.correlations import cumulants_from_kernel
    t = np.linspace(0.0, 10.0, 101)

    class OrderOne:
        order, modes, coupling = 1, harmonic_spec(1.0, [1]), 1e-3

        def cumulants(self, order=1):
            if order > 1:
                raise UnsupportedCapability("order 1")
            return cumulants_from_kernel(np.sin(t), np.zeros((t.size, t.size)), t, self.modes, self.coupling)

        def capability(self):
            return Capability("test.order_one", frozenset({"source:1", "state:G"}))

    class Broken(OrderOne):
        def capability(self):
            raise RuntimeError("no capability")

    r = check_source(OrderOne())
    assert not r["passed"] and "declared_order" in r["failed"]
    r = check_source(Broken())
    assert r["failed"] == ["interface"] and "RuntimeError" in r["checks"]["interface"]["detail"]


def test_the_cube_provider_is_contracted_on_its_diagonal(small_two_level):
    """The ladder uses three_point(p, p, p) only; the check records, without failing, whether the provider is the
    symmetric trilinear form off the diagonal, and requires the cube and mixed providers to agree at equal times (for
    the two-level emitter sigma_x^3 = sigma_x, so both are the mean dipole)."""
    r = check_source(small_two_level, run_exact_joint=False)
    assert r["passed"] and not r["checks"]["three_point_off_diagonal"]["required"]
    tp, n = small_two_level.three_point, small_two_level.t.size
    for k in (3, n // 2, n - 1):
        e = np.zeros(n)
        e[k] = 1.0
        assert abs(tp(e, e, e) - small_two_level.d_mean[k]) < 1e-12 and abs(tp.mixed(e) - small_two_level.d_mean[k]) < 1e-12


def test_the_preference_order_is_route_recommendations():
    for obs in OBSERVABLES:
        for mean_field in (True, False):
            for correlated in (True, False):
                rec = route_recommendation(obs, mean_field=mean_field, correlated_medium=correlated, nbar=1.0)
                pref = _preference(obs, mean_field, correlated)
                assert set(rec["applicable"]) <= set(pref)
                assert next((r for r in pref if r in rec["applicable"]), None) == rec["recommended"]


EXPECTED = {   # recommended route per observable, from each source's capability (module docstring of sources.protocol)
    "two_level": dict(traced_spectrum="current_correlation", harmonic_statistics="fock_exact", joint_driver_harmonic="fock_exact",
                      harmonic_covariance="current_correlation", conditioned_state="conditioning"),
    "tdse_atomic": dict(traced_spectrum="current_correlation", harmonic_statistics=None, joint_driver_harmonic=None,
                        harmonic_covariance="current_correlation", conditioned_state=None),
    "intraband": dict(traced_spectrum="current_correlation", harmonic_statistics="ensemble", joint_driver_harmonic=None,
                      harmonic_covariance="current_correlation", conditioned_state=None),
    "hubbard_closed_shell": dict(traced_spectrum="ensemble", harmonic_statistics="ensemble", joint_driver_harmonic=None,
                                 harmonic_covariance="current_correlation", conditioned_state=None),
}
EXPECTED["hubbard"] = EXPECTED["lindblad"] = EXPECTED["tdse3d_atomic"] = EXPECTED["tdse_atomic"]
EXPECTED["intraband_cold"] = EXPECTED["hubbard_closed_shell"]


def test_the_route_chooser_follows_the_capability(examples):
    sources = dict(examples)
    sources["hubbard_closed_shell"] = example_source("hubbard", U=0.0)            # a closed shell: the kernel vanishes
    sources["intraband_cold"] = example_source("intraband", thermal_spread=0.0)   # one crystal momentum: K = 0
    for name, src in sources.items():
        cap = src.capability()
        table = route_table_for_source(src)
        assert set(table) == set(OBSERVABLES)
        if name == "intraband":                 # the table reads the source once; one call per observable decides alike
            assert all(table[o] == route_recommendation_for_source(src, o) for o in OBSERVABLES)
        for obs in OBSERVABLES:
            r = table[obs]
            assert r["recommended"] == EXPECTED[name][obs], (name, obs, r["recommended"])
            assert set(r["routes"]) == set(ROUTES) and r["applicable"][:1] == ([r["recommended"]] if r["recommended"] else [])
            assert not ({"gaussian_expansion", "linearized"} & set(r["applicable"]))
            if obs in ("joint_driver_harmonic", "conditioned_state"):
                assert bool(r["applicable"]) == ("exact_joint" in cap.provides)
            if obs in ("traced_spectrum", "harmonic_statistics"):
                assert ("ensemble" in r["applicable"]) == (max(r["evidence"]["connected_share"]) <= 0.01)
        f = table["traced_spectrum"]["flags"]
        assert f["correlated_medium"] == (name not in ("hubbard_closed_shell", "intraband_cold"))
        assert f["exact_joint"] == (name == "two_level") and f["third_order"] == f["edgeworth"] == (name == "two_level")
    r = route_recommendation_for_source(sources["hubbard_closed_shell"], "harmonic_covariance")
    assert "coherent limit" in r["routes"]["current_correlation"]["reason"]
    st = route_recommendation_for_source(sources["two_level"], "harmonic_statistics")
    assert st["evidence"]["deficit"] > 1e-2 and "deficit" in st["excluded"]["current_correlation"]
    ext = route_recommendation_for_source(sources["tdse_atomic"], "joint_driver_harmonic", exact_joint="qed-fock")
    assert ext["recommended"] == "fock_exact" and ext["flags"]["external_exact_joint"] == "qed-fock"
    with pytest.raises(ValueError):
        route_recommendation_for_source(sources["two_level"], "not_an_observable")


@pytest.fixture(scope="module")
def atomic():
    return atomic_route_agreement()


def test_the_routes_agree_on_the_atom(atomic):
    """Cell atomic-source-qed-fock's setting: the kernel route's coherent part is the classical emission of the TDSE
    dipole to round-off; the kernel and exact two-mode QED routes agree within the 1 % of cell atomic-source-qed-fock (photon numbers and amplitudes)."""
    a = atomic
    assert a["tolerances"] == ATOMIC_TOLERANCES and a["agree"] and all(a["passed"].values())
    assert a["deviations"]["coherent_kernel_vs_classical"] <= 1e-12 and a["information"]["mean_kernel_vs_classical"] < 1e-12
    assert a["deviations"]["photons_kernel_vs_exact"] < 0.01 and a["deviations"]["coherent_kernel_vs_exact"] < 0.01
    assert a["setup"]["n_source_times"] == 552 and a["setup"]["fock_cutoff"] == 1


def test_the_ensemble_route_is_outside_its_domain_for_the_atoms_photons(atomic):
    """The connected kernel carries more than the 1 % of the single atom's photons that the ensemble route allows (the
    chooser's connected tolerance): the chooser excludes the ensemble route for the traced spectrum, and its photon
    numbers (the coherent part) miss the exact ones by more than 1 %.  From the stationary ground state the connected
    share is 10-19 % (the ensemble 81-89 % of the exact photons); the spurious emission of the finite-difference ground
    state makes it 98 %."""
    a, ch = atomic, atomic["chooser"]
    assert ch["consistent"] and set(ch["applicable"]) == {"current_correlation", "fock_exact"} and "ensemble" in ch["excluded"]
    assert min(a["information"]["connected_share"]) > 0.01
    assert min(abs(x - 1.0) for x in a["information"]["ensemble_photons_over_exact"]) > 0.01
    assert a["information"]["photons_kernel_order2_vs_exact"] > 0.01          # the photon numbers need the fourth order at 0.05 a.u.


def test_the_two_level_routes_agree(examples):
    t = two_level_route_agreement(source=examples["two_level"])
    assert t["tolerances"] == TWO_LEVEL_TOLERANCES and t["agree"], t["grouped"]
    assert t["grouped"]["regression_vs_kernel"] < 1e-12 and t["grouped"]["moments_kernel_vs_exact"] < 0.01
    assert t["deficit"] > 1e-2 and t["top_fock_population"] < 1e-12
    with pytest.raises(ValueError):
        two_level_route_agreement(source=example_source("two_level", pts_per_cycle=40))   # another grid than the exact route's


def test_the_protocol_lives_above_the_route_hierarchy():
    """sources (layer 3) imports qhhg (layer 2); qhhg never imports sources."""
    from ultrafastq.api_stability import LAYERS, import_graph
    layer = {n: k for k, v in LAYERS.items() for n in v}
    assert layer["sources"] > layer["qhhg"]
    edges = import_graph("all")["edges"]
    assert "qhhg" in edges["sources"] and "sources" not in edges["qhhg"]
