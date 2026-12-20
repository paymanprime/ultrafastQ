"""The scene model of the mechanism views (plots, level schemes, graphs, the validity and its badge) and the three
colour maps.
"""

import json

import numpy as np
import pytest

from ultrafastq.viz import testing as T
from ultrafastq.viz.mechanisms.panels import lab
from ultrafastq.viz.scene import (
    Axis,
    Check,
    Edge,
    EnergyLevel,
    Graph,
    LevelScheme,
    Mark,
    MechanismScene,
    Node,
    Plot,
    Scene,
    Series,
    Transition,
    Validity,
    check_status,
    worst_status,
)
from ultrafastq.viz.style import COLOUR_MAPS, DIVERGING_ENDS, colour_map, colour_map_colours, get_theme


def _scene(**kw):
    x = np.linspace(0, 1, 11)
    p = Plot("p", (Series("line", {"x": x, "y": x ** 2}, "harmonic", "states.thermal_pn",
                          label=lab("x²", "states.thermal_pn", anchor="p")),),
             Axis("x"), Axis("y", scale="log"),
             marks=(Mark("vline", (0.5,), lab("half", "states.thermal_pn", anchor="p")),), title="a plot")
    lv = LevelScheme("l", (EnergyLevel("g", 0.0, lab("g", "states.thermal_pn", anchor="l")),
                           EnergyLevel("e", 1.0, lab("e", "states.thermal_pn", anchor="l"))),
                     (Transition("g", "e", "absorb", label=lab("ω", "states.thermal_pn", anchor="l")),),
                     Axis("energy", "eV"))
    g = Graph("g", (Node("a", lab("a", "states.thermal_pn", anchor="g"), "mode"),
                    Node("b", lab("b", "states.thermal_pn", anchor="g"), "mode")),
              (Edge("a", "b", "couple", weight=0.5),), layout="circular")
    args = dict(view="test", title="a test", description="A test of the scene model.", panels=(p, lv, g),
                validity=Validity("a model", (Check("r", 0.5, (0.0, 1.0), "inside", "states.thermal_pn"),), "inside"),
                caption="computed with states.thermal_pn")
    args.update(kw)
    return MechanismScene(**args)


def test_mechanism_scene_round_trips():
    sc = _scene()
    sc.validate()
    back = Scene.from_dict(json.loads(json.dumps(sc.to_dict())))
    assert isinstance(back, MechanismScene)
    assert back.to_dict() == sc.to_dict()
    assert [getattr(p, "id") for p in back.panels] == ["p", "l", "g"]
    assert {lb.text for lb in back.labels()} >= {"x²", "half", "g", "e", "ω", "a", "b"}


def test_validation_refuses_what_cannot_be_drawn():
    x = np.linspace(0, 1, 5)
    with pytest.raises(ValueError):
        _scene(panels=(Plot("p", (Series("nope", {"x": x, "y": x}, "ink", "s"),), Axis("x"), Axis("y")),)).validate()
    with pytest.raises(ValueError):
        _scene(panels=(Plot("p", (Series("line", {"x": x}, "ink", "s"),), Axis("x"), Axis("y")),)).validate()
    with pytest.raises(ValueError):
        _scene(panels=(LevelScheme("l", (EnergyLevel("g", 0.0, lab("g", "s", anchor="l")),),
                                   (Transition("g", "x", "absorb"),), Axis("E")),)).validate()
    with pytest.raises(ValueError):
        _scene(panels=(Graph("g", (Node("a", lab("a", "s", anchor="g"), "m"),), (Edge("a", "z", "c"),)),)).validate()
    with pytest.raises(ValueError):
        Scene((), layout="mechanism", description="d").validate()                 # only a MechanismScene has it


def test_check_status_rule():
    assert check_status(0.5, (0.0, 1.0)) == "inside"
    assert check_status(0.95, (0.0, 1.0)) == "edge"                                # within 10 % of the bound
    assert check_status(1.2, (0.0, 1.0)) == "outside"
    assert check_status(1.0, (1.0, 1.0)) == "inside" and check_status(1.1, (1.0, 1.0)) == "outside"
    assert check_status(0.001, (0.0, 1.0)) == "inside"                             # zero has no edge
    assert check_status(5.0, None) == "unknown" and check_status("assumed", (0.0, 1.0)) == "unknown"
    assert check_status(float("nan"), (0.0, 1.0)) == "outside"
    assert worst_status(["inside", "unknown", "edge"]) == "edge"
    assert worst_status(["inside", "outside", "edge"]) == "outside"
    assert worst_status(["inside", "unknown"]) == "unknown"


def test_colour_maps_exist_in_every_theme():
    for theme in ("notebook", "paper", "dark"):
        for name in COLOUR_MAPS:
            cols = colour_map_colours(name, theme, 64)
            assert len(cols) == 64 and all(c.startswith("#") for c in cols)
            assert colour_map(name, theme).N == 256
    with pytest.raises(ValueError):
        colour_map_colours("rainbow")


def test_sequential_map_rises_in_lightness():
    L = [T.rgb_to_lab(c)[0] for c in colour_map_colours("sequential", "notebook", 64)]
    assert all(b > a for a, b in zip(L, L[1:]))


@pytest.mark.parametrize("theme", ["notebook", "paper", "dark"])
def test_diverging_map_is_symmetric_in_lightness_and_survives_colour_blindness(theme):
    cols = colour_map_colours("diverging", theme, 65)
    L = np.array([T.rgb_to_lab(c)[0] for c in cols])
    assert np.max(np.abs(L - L[::-1])) < 1.5                                       # equal L* at equal |value|
    paper = T.rgb_to_lab(get_theme(theme).tokens["paper"])[0]
    assert abs(L[32] - paper) < 1.5                                                 # zero is the paper
    ends = (cols[0], cols[-1])
    assert len(DIVERGING_ENDS) == 2
    for kind in ("protan", "deutan", "tritan"):
        a, b = (T.rgb_to_lab(T.simulate_cvd(c, kind)) for c in ends)
        assert T.delta_e76(a, b) > 20.0, (theme, kind)                             # the two signs stay apart


def test_cyclic_map_closes():
    cols = colour_map_colours("cyclic", "notebook", 64)
    assert T.delta_e76(T.rgb_to_lab(cols[0]), T.rgb_to_lab(cols[-1])) < 6.0
