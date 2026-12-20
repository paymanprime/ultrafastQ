"""The harmonic-state questions (harmonic statistics, squeezing, entanglement, conditioned states)."""
import math

import numpy as np
import pytest

from ultrafastq.questions import QuestionNotApplicable, ask, list_questions
from ultrafastq.scenario import DetectorSpec, DriverSpec, Scenario, TargetSpec


def _sc(kind="coherent", photons=1e10, **kw):
    return Scenario(DriverSpec(kind, 1.5e14, omega_au=0.057, n_cycles=4.0), TargetSpec("atom", "H", **kw), conditions={"photons_per_pulse": photons})


def test_coherent_limits():
    sc = _sc()
    a = ask("harmonic_statistics", sc, order=11, other_order=13, coupling=1e-3, n_samples=8, pts_per_cycle=120)
    assert a.route == "harmonic-state-P" and abs(a.value - 1) < 1e-10 and a.validity.verdict == "valid"
    assert abs(a.extra["g2_cross"] - 1) < 1e-10 and abs(a.extra["mandel_q"]) < 1e-12
    lo, hi = a.uncertainty.total("quadrature")
    assert lo < 1e-12 and hi < 1e-12                                                  # identical components: no sampling spread
    sq = ask("harmonic_squeezing", sc.with_(detector=DetectorSpec("homodyne", {"efficiency": 0.8, "excess_noise": 0.02})), order=11,
             coupling=1e-3, n_samples=8, pts_per_cycle=120)
    assert abs(sq.value - 10 * math.log10(1.02)) < 1e-9 and abs(sq.extra["effective_efficiency"] - 0.8) < 1e-12
    en = ask("harmonic_entanglement", sc, order=11, other_order=13, coupling=1e-3, n_samples=8, pts_per_cycle=120)
    assert en.value == 0.0 and en.units == "nats"
    co = ask("conditioned_harmonic_state", sc, order=11, herald_order=13, coupling=3.0, n_samples=8, pts_per_cycle=120)
    lo, hi = co.uncertainty.total("quadrature")
    assert co.extra["herald_probability"] > 1e-9 and abs(co.value - 1) <= max(hi, 1e-12)   # a coherent product is unchanged
    assert abs(co.extra["unconditioned_value"] - 1) < 1e-10
    tiny = ask("conditioned_harmonic_state", sc, order=11, herald_order=13, coupling=1e-2, n_samples=8, pts_per_cycle=120)
    assert not tiny.validity.diagnostics["herald_probability"][2] and abs(tiny.value - 1) <= tiny.uncertainty.total("quadrature")[1]


def test_bsv_routes_and_validity():
    sc = _sc("bsv")
    a = ask("harmonic_statistics", sc, order=11, coupling=1e-6, n_samples=32, pts_per_cycle=120, include_driver=True)
    assert a.route == "harmonic-state-W" and a.validity.verdict == "valid" and a.value > 1.5
    assert a.validity.diagnostics["physical_state"][2] and "g2_with_driver" in a.extra
    kinds = {c.kind for c in a.uncertainty.contributions}
    assert {"statistical", "numerical"} <= kinds
    bad = ask("harmonic_statistics", _sc("bsv", photons=4.0), order=15, coupling=1e-3, n_samples=16, pts_per_cycle=120)
    assert bad.validity.verdict == "invalid" and not np.isfinite(bad.value)


def test_requirements_and_catalogue():
    with pytest.raises(QuestionNotApplicable, match="phase-space driver"):
        ask("harmonic_statistics", _sc("heavy_tail"), order=11, coupling=1e-3)
    with pytest.raises(QuestionNotApplicable, match="photons_per_pulse"):
        ask("harmonic_statistics", Scenario(DriverSpec("coherent", 1.5e14, omega_au=0.057, n_cycles=4.0), TargetSpec("atom", "H")), order=11,
            coupling=1e-3)
    with pytest.raises((QuestionNotApplicable, ValueError)):
        ask("harmonic_statistics", Scenario(DriverSpec("coherent", 1.5e14, omega_au=0.057, n_cycles=4.0), TargetSpec("atom", "H", "tdse3d"),
                                            conditions={"photons_per_pulse": 1e10}), order=11, coupling=1e-3)
    with pytest.raises(ValueError):
        ask("harmonic_statistics", _sc(), order=11)                                    # the coupling is required
    rows = {r["name"]: r for r in list_questions()}
    for name in ("harmonic_statistics", "harmonic_squeezing", "harmonic_entanglement", "conditioned_harmonic_state"):
        assert rows[name]["direction"] == "harmonic_state" and rows[name]["evidence"].get("CF", 0) >= 6


def test_a_none_default_is_not_coerced_and_a_needed_input_is_named():
    """"""
    with pytest.raises(QuestionNotApplicable, match="complete scenario"):
        ask("harmonic_statistics", Scenario.preset("heimerl2024"))
    with pytest.raises(ValueError, match=r"needs the input\(s\) \['coupling'\]: required"):
        ask("harmonic_statistics", _sc(), order=11)
    with pytest.raises(ValueError, match=r"\['coupling', 'order'\]"):
        ask("harmonic_statistics", _sc())

