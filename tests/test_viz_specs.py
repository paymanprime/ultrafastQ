"""The spec machinery and every card of the 87 adapters, checked the same way (built from its example, validated, drawn
without overlapping or escaping text), a property test over perturbed parameters, and the eight contact sheets of cards
against their baselines."""

import json
import math
import time

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.serialization import describe_element, element_from_description  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402
from ultrafastq.viz.adapters import main_card, registry, roles_of, scene_of  # noqa: E402
from ultrafastq.viz.adapters.examples import example_object  # noqa: E402
from ultrafastq.viz.adapters.spec import (  # noqa: E402
    AdapterSpec,
    Computed,
    block_average,
    evaluate_call,
    parse_call,
    register_spec,
)
from ultrafastq.viz.scene import CARRIES  # noqa: E402

LIBRARY = {k: e for k, e in registry().items() if not k.startswith("ultrafastq.viz.") and e.example}
SOURCE_ELEMENTS = ("viz.sources.pdc(gain=1.2)", "viz.sources.xray_pairs(gain=0.1)",
                   "viz.sources.fel('sase', mean_photons=50, n_longitudinal_modes=4)")


@pytest.fixture(scope="module")
def examples():
    return {k: example_object(e.example) for k, e in LIBRARY.items()}


def test_call_grammar():
    assert parse_call("Ip") == (("attr", "Ip"),)
    assert parse_call("g2()") == (("attr", "g2"), ("call", (), {}))
    assert parse_call("confusion(10).matrix") == (("attr", "confusion"), ("call", (10,), {}), ("attr", "matrix"))
    assert parse_call('capability()["engine"]')[-1] == ("item", "engine")
    assert parse_call("f(1.5, 'a', None, (1, 2), k=True)")[1] == ("call", (1.5, "a", None, (1, 2)), {"k": True})
    for bad in ("_private", "a._b", "a + b", "f(x)", "lambda: 0", "f(*a)", "f(**k)", "a[b]", "(1)", "", "a[True]",
                "__import__('os')", "f()()", "1", "a if b else c"):
        with pytest.raises(ValueError):
            parse_call(bad)
    with pytest.raises(ValueError, match="only a named method"):
        parse_call("f()()")


def test_evaluate_call_uses_only_the_objects_own_calls():
    class Obj:
        x = 2.0

        def twice(self, k):
            return {"v": k * self.x}

    assert evaluate_call(Obj(), "twice(3)['v']") == 6.0
    assert evaluate_call(Obj(), "x") == 2.0


def test_register_spec_checks_what_it_registers():
    with pytest.raises(ValueError, match="family"):
        register_spec(AdapterSpec(cls="ultrafastq.nowhere.A", family="nonsense", glyph="atom", fields=()))  # type: ignore
    with pytest.raises(ValueError, match="roles"):
        register_spec(AdapterSpec(cls="ultrafastq.nowhere.A", family="media", glyph="atom", fields=(), takes=("light",)))
    with pytest.raises(ValueError, match="outputs"):
        register_spec(AdapterSpec(cls="ultrafastq.nowhere.A", family="media", glyph="atom", fields=(), outputs=3))
    with pytest.raises(ValueError):
        register_spec(AdapterSpec(cls="ultrafastq.nowhere.A", family="media", glyph="atom", fields=(),
                           computed=(Computed("x", "a + b"),)))
    assert "ultrafastq.nowhere.A" not in registry()


def test_there_are_114_library_adapters_and_the_families_of_the_plan():
    lib = [k for k in registry() if not k.startswith("ultrafastq.viz.") and not k.startswith("ultrafastq.states.")]
    # the 87 setup elements and layer 0's 7 pulses (drivers), 12 engines (media) and two
    # states as sources (sources), the cards of 2 detectors, CylindricalAtom and CollectiveSource, and the two
    # classes drawn by their cards (MultimodeQEDChain, MaxwellBlochMedium)
    assert len(lib) == 114
    fam = {}
    for k in lib:
        fam[registry()[k].family] = fam.get(registry()[k].family, 0) + 1
    assert fam == {"drivers": 19, "media": 44, "detectors": 26, "channels": 8, "sources": 17}


def test_every_card_builds_validates_and_draws_without_overlaps(examples):
    objs = list(examples.items()) + [(x, example_object(x)) for x in SOURCE_ELEMENTS]
    objs.append(("optics", example_object("viz.optics.focus(f_mm=500)")))
    slow = []
    for key, obj in objs:
        t0 = time.perf_counter()
        scene = scene_of(obj)
        scene.validate()
        ax = viz.draw(obj)
        try:
            assert T.label_overlaps(ax) == [], key
            assert T.text_outside(ax) == [], key
            assert T.smallest_font(ax) >= 6.0, key
        finally:
            plt.close(ax.figure)
        if time.perf_counter() - t0 > 2.0:
            slow.append(key)
    assert slow == [], f"cards slower than 2 s to build and draw: {slow}"


def test_set_and_default_labels_name_attributes_the_object_holds(examples):
    for key, obj in examples.items():
        for scene in (scene_of(obj),) if scene_of(obj).layout != "grid" else scene_of(obj).panels[:1]:
            for e in scene.elements:
                for lab in e.labels:
                    if lab.role == "param" and lab.provenance in ("set", "default"):
                        cls, _, attr = str(lab.source).partition(".")
                        assert attr, (key, lab.text)
                        assert cls == type(obj).__name__ or e is not main_card(scene).elements[0], (key, lab.source)
                        if cls == type(obj).__name__:
                            assert hasattr(obj, attr.split(".")[0]), (key, lab.source)
                    if lab.provenance == "computed":
                        assert lab.source, (key, lab.text)


def test_insets_respect_their_limits(examples):
    for key, obj in examples.items():
        scene = main_card(scene_of(obj))
        for e in scene.elements:
            if e.inset is None:
                continue
            data = e.inset.data
            if e.inset.kind in ("line", "bars"):
                for k in ("x", "y"):
                    if k in data:
                        assert np.size(data[k]) <= 400, (key, k, np.size(data[k]))
            if e.inset.kind == "image":
                z = np.asarray(data["z"])
                assert z.shape[0] <= 64 and z.shape[1] <= 64, (key, z.shape)
    z, fy, fx = block_average(np.ones((130, 70)))
    assert z.shape == (44, 35) and (fy, fx) == (3, 2)


def test_no_driver_card_prints_a_run_time_quantity(examples):
    """The drivers of the drivers namespace hold no wavelength, intensity or duration: their cards say these are set
    at run time and print none of them."""
    for key, obj in examples.items():
        if not key.startswith("ultrafastq.drivers."):
            continue
        scene = scene_of(obj)
        for panel in (scene.panels if scene.layout == "grid" else (scene,)):
            texts = [lab.text for e in panel.elements for lab in e.labels if lab.role == "param"]
            run_time = [t for t in texts if "W/cm²" in t or t.endswith(" nm") or t.split(" = ")[0] in (
                "cycles", "n_cycles", "λ", "wavelength", "intensity", "duration")]
            assert run_time == [], (key, run_time)
            notes = [lab.text for e in panel.elements for lab in e.labels if lab.role == "note"]
            assert any("set at run time" in n for n in notes), key


def test_roles_are_declared_for_every_placeable_card(examples):
    for key, obj in examples.items():
        r = roles_of(obj)
        assert set(r.takes) <= set(CARRIES) | {"photons", "any"}, key
        assert set(r.gives) <= set(CARRIES) | {"same"}, key
        assert r.outputs in (1, 2), key
        if r.placeable:
            assert r.takes or r.gives, key


def _perturbed(desc, rng):
    """A description with its float parameters scaled by factors in [1/2, 2] (sign kept); ints, strings and flags
    kept."""
    def walk(v):
        if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
            return v
        if isinstance(v, float):
            return v * math.exp(rng.uniform(-math.log(2), math.log(2))) if v != 0.0 else v
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, dict):
            if set(v) == {"element"}:
                return {"element": dict(v["element"], params={k: walk(x) for k, x in v["element"]["params"].items()})}
            if set(v) in ({"array"}, {"complex"}):
                return v
            return {k: walk(x) for k, x in v.items()}
        return v
    return dict(desc, params={k: walk(x) for k, x in desc["params"].items()})


def test_cards_build_for_perturbed_parameters(examples):
    """A property test: each card with a plain description is rebuilt from perturbed parameters (scaled by up to a
    factor of two) and must build and validate whenever the object itself can be built: 100 sets per card, and 5 for
    the cards whose objects take long to build (a TDSE atom's eigenproblem, a kernel source)."""
    rng = np.random.default_rng(20261107)
    built = 0
    refused_all = []
    for key, obj in examples.items():
        desc = json.loads(json.dumps(describe_element(obj)))
        if desc["opaque"]:
            continue
        t0 = time.perf_counter()
        element_from_description(desc)
        n = 5 if time.perf_counter() - t0 > 0.02 else 100
        ok = 0
        for _ in range(n):
            try:
                again = element_from_description(_perturbed(desc, rng))
            except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError):
                continue                                    # a parameter set the class itself refuses
            scene = scene_of(again)
            scene.validate()
            ok += 1
        built += ok
        if ok == 0:                                         # constrained parameters (weights that sum to one)
            refused_all.append(key)
    assert len(refused_all) <= 3, f"classes that refused every perturbed set: {refused_all}"
    assert built > 4000


def test_card_sheets_match_their_baselines():
    record = T.baseline_record().get("setups", {})
    sheets = [n for n in T.SETUP_BASELINES if n.startswith("sheet_")]
    assert len(sheets) == 8
    for name in sheets:
        entry = record.get(name)
        assert entry and entry["reason"] and entry["release"], name
        data = (T.BASELINE_DIR / f"{name}.png").read_bytes()
        assert T.sha256(data) == entry["sha256"], name
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    for name in sheets:
        cmp = T.compare_png(T.BASELINE_DIR / f"{name}.png", T.baseline_png(name))
        assert cmp["status"] in ("identical", "same image"), (name, cmp)
