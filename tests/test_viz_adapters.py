"""One entry point (ultrafastq.viz.draw): dispatch along the class hierarchy, scenes drawn as they are, the three
plugin-protocol fallbacks, NotDrawable with the nearest drawable classes, the plugin hook through an entry point's
register function, drawing into a given axes, and the registry's dotted paths."""

import importlib
import importlib.metadata
import math

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ultrafastq import plugins, viz  # noqa: E402
from ultrafastq.viz import Element, Label, Scene  # noqa: E402
from ultrafastq.viz.adapters import _REGISTRY, registry, scene_of  # noqa: E402

R = importlib.import_module("ultrafastq.viz.render")


@pytest.fixture
def clean_registry():
    before = dict(_REGISTRY)
    yield
    _REGISTRY.clear()
    _REGISTRY.update(before)


def one_element(name, glyph="atom"):
    return Scene((Element("e", glyph, labels=(Label(name, None, None, None, "stated", "e", "name"),)),),
                 description=f"the {name} scene")


class Base:
    pass


class Sub(Base):
    pass


def test_dispatch_follows_the_class_hierarchy(clean_registry):
    @viz.register_adapter(Base)
    def base_card(obj):
        return one_element("base")

    assert viz.adapter_for(Sub()) is base_card                    # a subclass inherits its parent's card
    assert scene_of(Sub()).elements[0].labels[0].text == "base"

    @viz.register_adapter(f"{Sub.__module__}.{Sub.__qualname__}")  # by dotted path
    def sub_card(obj):
        return one_element("sub")

    assert viz.adapter_for(Sub()) is sub_card
    assert viz.adapter_for(Base()) is base_card
    assert registry()[f"{Base.__module__}.Base"].registered_by == __name__
    with pytest.raises(ValueError, match="dotted path"):
        viz.register_adapter("not a path")
    with pytest.raises(TypeError):
        viz.register_adapter(3)


def test_scene_is_drawn_as_it_is():
    s = one_element("plain")
    ax = viz.draw(s)
    fig = ax.figure
    assert isinstance(fig, R.VizFigure) and fig.viz_scene is s
    assert fig.viz_record["description"] == "the plain scene"
    with pytest.raises(TypeError, match="drawn as it is"):
        viz.draw(s, wigner=True)


class StandInDriver:
    """A plugin driver: every member of plugins.DriverProtocol."""

    name = "plugin pulse"

    def __init__(self, width=0.1):
        self.width = width

    def amplitude_distribution(self, mean_E0, n_points=800):
        E = np.linspace(0.2 * mean_E0, 1.8 * mean_E0, n_points)
        P = np.exp(-0.5 * ((E - mean_E0) / (self.width * mean_E0)) ** 2)
        return E, P / np.trapezoid(P, E)

    def photon_distribution(self, nbar, n_max):
        return np.ones(n_max + 1) / (n_max + 1)

    def gaussian_state(self, alpha):
        return None

    def field_fn(self, *args, **kwargs):
        return lambda t: 0.0 * t

    def sample_amplitudes(self, n, mean_E0, rng):
        return np.full(n, mean_E0)

    def field_fn_complex(self, alpha, mean_E0, omega, T):
        return lambda t: 0.0 * t


class StandInMedium:
    name = "plugin medium"

    def __init__(self, Ip=0.6, cells=3, label="slab"):
        self.Ip, self.cells, self.label = Ip, cells, label

    def response(self, E0, omega, **kwargs):
        return {"harmonics": np.arange(3), "spectrum": np.ones(3), "amplitude": None, "ionization_fraction": 0.0}


class StandInDetector:
    def __init__(self, efficiency=0.5):
        self.efficiency = efficiency

    def measured_distribution(self, pn):
        pn = np.asarray(pn, float)
        out = np.zeros_like(pn)
        for n, p in enumerate(pn):                       # binomial loss with the efficiency
            for k in range(n + 1):
                out[k] += p * math.comb(n, k) * self.efficiency**k * (1 - self.efficiency) ** (n - k)
        return out


def test_driver_protocol_fallback():
    obj = StandInDriver()
    assert isinstance(obj, plugins.DriverProtocol) and viz.adapter_for(obj) is None
    s = scene_of(obj)
    s.validate()
    labels = {lab.text.split(" = ")[0]: lab for lab in s.labels()}
    assert labels["name"].value == "plugin pulse" and labels["width"].value == 0.1
    assert labels["width"].provenance == "default"
    assert any("DriverProtocol" in lab.text for lab in s.labels() if lab.role == "note")
    E, P = obj.amplitude_distribution(1.0)
    from ultrafastq.viz.cards import g2_of
    assert labels["g⁽²⁾"].value == pytest.approx(g2_of(E, P), rel=1e-15)
    assert s.elements[0].inset.source == "StandInDriver.amplitude_distribution(1.0)"
    viz.draw(obj)


def test_medium_protocol_fallback():
    obj = StandInMedium(Ip=0.7)
    assert isinstance(obj, plugins.MediumProtocol) and not isinstance(obj, plugins.DriverProtocol)
    s = scene_of(obj)
    s.validate()
    shown = {lab.source: lab for lab in s.labels() if lab.role == "param"}
    assert shown["StandInMedium.Ip"].value == 0.7 and shown["StandInMedium.Ip"].provenance == "set"
    assert shown["StandInMedium.cells"].provenance == "default" and shown["StandInMedium.label"].value == "slab"
    assert any("MediumProtocol" in lab.text for lab in s.labels())
    viz.draw(obj)


def test_detector_protocol_fallback():
    obj = StandInDetector(efficiency=0.3)
    assert isinstance(obj, plugins.DetectorProtocol)
    s = scene_of(obj)
    s.validate()
    inset = s.elements[0].inset
    n = np.arange(26)
    pn = np.exp(-5.0 + n * math.log(5.0) - np.array([math.lgamma(k + 1) for k in n]))
    assert np.array_equal(inset.data["y"], obj.measured_distribution(pn))
    assert np.array_equal(inset.references["Poisson input"][1], pn)
    assert inset.kind == "bars"
    viz.draw(obj)


def test_not_drawable_names_the_class_and_neighbours():
    class Widget:
        pass

    with pytest.raises(viz.NotDrawable, match="cannot draw Widget: no adapter is registered for it or its bases, and "
                                              "it satisfies no plugin protocol; drawable classes near it: "):
        viz.draw(Widget())
    Odd = type("Odd", (), {"__module__": "ultrafastq.media.targets"})      # a class beside GasJet
    with pytest.raises(viz.NotDrawable) as err:
        viz.draw(Odd())
    near = str(err.value).split("near it: ")[1].split(", ")
    beside = {k.rpartition(".")[2] for k in registry() if k.startswith("ultrafastq.media.targets.")}
    assert "GasJet" in beside and set(near) <= beside and 1 <= len(near) <= 3       # the drawable classes beside it
    assert issubclass(viz.NotDrawable, TypeError)


class Gadget:
    pass


def gadget_card(obj):
    return one_element("gadget", "photodiode")


def register():
    """The register function a plugin's entry point names."""
    viz.register_adapter(f"{__name__}.Gadget", example="Gadget()")(gadget_card)


def test_plugin_register_function_adds_an_adapter(monkeypatch, clean_registry):
    class FakeEntryPoint:
        name = "gadgets"

        def load(self):
            return register

    def entry_points(group=None):
        return [FakeEntryPoint()] if group == "ultrafastq.plugins" else []

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)
    assert viz.adapter_for(Gadget()) is None
    found = plugins.discover_entry_points()
    assert "gadgets" in found
    entry = registry()[f"{__name__}.Gadget"]
    assert entry.adapter is gadget_card and entry.registered_by == __name__ and entry.example == "Gadget()"
    ax = viz.draw(Gadget())
    assert ax.figure.viz_scene.elements[0].glyph == "photodiode"


def test_draw_into_a_given_axes_leaves_the_figure():
    from ultrafastq.drivers import BSVDriver
    fig = Figure(figsize=(5.0, 4.0), dpi=80)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 2, 1)
    before = (fig.get_size_inches().tolist(), fig.dpi, len(fig.axes))
    out = viz.draw(BSVDriver(n_modes=2), ax=ax)
    assert out is ax and not isinstance(fig, R.VizFigure)
    assert (fig.get_size_inches().tolist(), fig.dpi, len(fig.axes)) == before
    assert len(ax.texts) > 4 and len(ax.child_axes) == 1                  # the table and the inset


def test_draw_validates_the_scene(clean_registry):
    @viz.register_adapter(Base)
    def broken(obj):
        return Scene((Element("e", "atom"),), description="")

    with pytest.raises(ValueError, match="no description"):
        viz.draw(Base())


def test_every_registered_path_names_its_class():
    for key, entry in registry().items():
        module, _, qual = key.rpartition(".")
        cls = getattr(importlib.import_module(module), qual)
        assert f"{cls.__module__}.{cls.__qualname__}" == key, key
        assert entry.example, key
        assert entry.registered_by.startswith("ultrafastq.viz."), key


def test_importing_viz_imports_no_matplotlib_and_its_modules_no_other_namespace():
    import ast
    import subprocess
    import sys
    code = ("import sys; sys.modules['qutip'] = None; import ultrafastq.viz; "
            "print('matplotlib' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr[-2000:]
    from pathlib import Path

    def module_level(body):                             # top-level statements, into if/try blocks, not TYPE_CHECKING
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
                continue
            yield node
            for name in ("body", "orelse", "finalbody", "handlers"):
                sub = getattr(node, name, None)
                if isinstance(sub, list):
                    yield from module_level(sub)

    pkg = Path(importlib.import_module("ultrafastq.viz").__path__[0])
    pyplot_modules = {"plots.py", "schematics.py"}               # viz.plots keeps its edges to qed and states
    files = [f for f in sorted(pkg.rglob("*.py")) if f.parent != pkg or f.name not in pyplot_modules]
    assert len(files) >= 14                               # the fourteen modules of the cards and those of the setups
    for f in files:                                     # viz, the standard library and NumPy; no matplotlib
        depth = 2 + len(f.relative_to(pkg).parts) - 1    # a module of viz.glyphs or viz.adapters is one deeper
        for node in module_level(ast.parse(f.read_text(encoding="utf-8")).body):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                outside = node.level >= depth or (node.level == 0 and (mod.split(".")[0] == "matplotlib" or (
                    mod.startswith("ultrafastq") and not mod.startswith("ultrafastq.viz"))))
                assert not outside, f"{f.name} imports {mod} at module level"
            elif isinstance(node, ast.Import):
                assert not any(a.name.startswith("ultrafastq") and not a.name.startswith("ultrafastq.viz")
                               or a.name.split(".")[0] == "matplotlib" for a in node.names), f.name
