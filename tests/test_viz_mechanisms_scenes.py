"""The scenes of the mechanism views, parametrized over the 55 views of the catalogue at their defaults (35, 20).

A scene is valid and survives its JSON round trip; every series and mark names a function the view declares; a
parameter set within its bounds is printed as set; the badge follows the checks' regimes; ``show_equations`` adds the
equations without overlaps; a view calls no library function it does not declare; and a scenario that leaves a needed value unstated
is refused with the field and the way to set it.
"""

import json
import math
import sys
import zlib
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import ultrafastq  # noqa: E402
import ultrafastq.benchmarks  # noqa: E402,F401  (registers evidence_graph)
import ultrafastq.expdata  # noqa: E402,F401  (registers inference_chain)
import ultrafastq.hierarchy  # noqa: E402,F401  (registers hierarchy_graph)
from ultrafastq.viz.adapters import NotDrawable  # noqa: E402
from ultrafastq.viz.mechanisms import mechanism, mechanism_scene  # noqa: E402
from ultrafastq.viz.mechanisms.registry import get_view, resolve_path  # noqa: E402
from ultrafastq.viz.scene import STATUSES, MechanismScene, Plot, Scene, check_status, worst_status  # noqa: E402
from ultrafastq.viz.testing import MECHANISM_BASELINES, label_overlaps, text_outside  # noqa: E402

VIEWS = [b[len("mech_"):] for b in MECHANISM_BASELINES]
LIB = Path(ultrafastq.__file__).resolve().parent
VIZ = LIB / "viz"
PROVIDED = {LIB / "hierarchy" / "views.py", LIB / "expdata" / "views.py", LIB / "benchmarks" / "views.py"}  # by packages


@pytest.fixture(scope="module")
def scenes():
    return {v: mechanism_scene(name=v) for v in VIEWS}


def test_there_are_55_views():
    assert len(VIEWS) == 55


@pytest.mark.parametrize("name", VIEWS)
def test_scene_is_valid(scenes, name):
    sc = scenes[name]
    assert isinstance(sc, MechanismScene) and sc.view == name
    sc.validate()
    assert sc.validity is not None and sc.validity.status in STATUSES
    assert sc.caption.startswith("computed with ")
    back = Scene.from_dict(sc.to_dict())
    assert isinstance(back, MechanismScene)
    assert json.dumps(back.to_dict(), sort_keys=True) == json.dumps(sc.to_dict(), sort_keys=True)   # NaN = NaN


@pytest.mark.parametrize("name", VIEWS)
def test_every_series_and_mark_has_a_source(scenes, name):
    """Each series and mark comes from a call the view declares, or is a closed form it states ("closed form: ...",
    drawn upright as a reference); a mark at a parameter's value (a stated limit) names that parameter."""
    sc, view = scenes[name], get_view(name)
    declared = set(view.computes_with)
    own = {f"{name}.{q.name}" for q in view.params}

    def ok(src):
        return src in declared or str(src).startswith("closed form: ")
    for p in sc.panels:
        if not isinstance(p, Plot):
            continue
        for s in p.series:
            assert ok(s.source), (name, p.id, s.source)
        for m in p.marks:
            src = m.label.source
            assert ok(src) or (m.label.role == "param" and src in own), (name, p.id, src)
    for lab in sc.labels():
        assert lab.source, (name, lab.text)


def _draws(spec, rng):
    lo, hi = spec.bounds
    if isinstance(spec.default, (int, np.integer)) and not isinstance(spec.default, bool):
        return int(rng.integers(int(lo), int(hi) + 1))
    if lo > 0 and hi / lo > 50:                                                   # a log-uniform draw
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    return float(rng.uniform(lo, hi))


@pytest.mark.parametrize("name", VIEWS)
def test_labels_equal_their_sources(name):
    """A property test: each bounded parameter, set to a value drawn within its bounds, is printed with that value
    and the provenance "set"."""
    view = get_view(name)
    rng = np.random.default_rng(zlib.crc32(name.encode()))                     # the same draws on every run
    bounded = [p for p in view.params if p.bounds is not None and isinstance(p.default, (int, float))
               and not isinstance(p.default, bool) and name not in p.name]
    for spec in bounded[:4]:
        value = _draws(spec, rng)
        sc = mechanism_scene(name=name, **{spec.name: value})
        lab = next(lab for lab in sc.parameters if lab.anchor == "parameters" and lab.source and
                   lab.source.endswith(f".{spec.name}") or (lab.provenance == "set" and lab.text.startswith(
                       (spec.symbol or spec.name) + " ")))
        assert lab.provenance == "set", (name, spec.name, lab)
        shown = float(lab.value)
        assert math.isclose(shown, float(value) * spec.factor, rel_tol=1e-12, abs_tol=1e-300), (name, spec.name)


@pytest.mark.parametrize("name", VIEWS)
def test_validity_badge_follows_the_regimes(scenes, name):
    v = scenes[name].validity
    order = {s: i for i, s in enumerate(("inside", "unknown", "edge", "outside"))}
    for c in v.checks:
        if isinstance(c.value, (int, float)) and c.regime is not None:
            assert c.status == check_status(float(c.value), tuple(c.regime)), (name, c)
        assert order[v.status] >= order[c.status], (name, c)
    if v.checks:
        assert order[v.status] >= order[worst_status([c.status for c in v.checks])]


def test_show_equations_adds_the_equations():
    """... and gives each line of mathtext the height it is drawn with: no equation touches its neighbours."""
    for name in VIEWS:
        sc = mechanism_scene(name=name)
        if not sc.equations:
            continue
        for show in (False, True):
            ax = mechanism(name=name, show_equations=show)
            try:
                text = " ".join(t.get_text() for t in ax.texts if t.get_gid() == "equation")
                for eq in sc.equations:
                    assert (eq in text) == show, (name, show, eq)
                if show:
                    assert not label_overlaps(ax, deep=True), (name, label_overlaps(ax, deep=True))
                    assert not text_outside(ax, deep=True), (name, text_outside(ax, deep=True))
            finally:
                plt.close("all")


def _allowed_codes(view):
    """The code objects a view may call: its declared functions, methods (with their overrides in subclasses),
    properties and constructors."""
    out = set()

    def add(obj):
        if isinstance(obj, property):
            for f in (obj.fget, obj.fset):
                if f is not None:
                    out.add(f.__code__)
        elif isinstance(obj, type):
            for attr in ("__init__", "__post_init__", "__new__", "__call__"):
                f = obj.__dict__.get(attr)
                if f is not None and hasattr(f, "__code__"):
                    out.add(f.__code__)
        elif hasattr(obj, "__func__"):
            out.add(obj.__func__.__code__)
        elif hasattr(obj, "__code__"):
            out.add(obj.__code__)
        elif hasattr(obj, "__wrapped__"):
            add(obj.__wrapped__)

    def subclasses(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from subclasses(sub)

    def nested(code):                             # functions a declared function defines and returns (closures)
        for c in code.co_consts:
            if hasattr(c, "co_code"):
                out.add(c)
                nested(c)

    for path in view.computes_with:
        try:
            obj = resolve_path(path)
        except ImportError:
            continue
        add(obj)
        owner, _, attr = path.rpartition(".")
        try:
            cls = resolve_path(owner)
        except ImportError:
            cls = None
        if isinstance(cls, type):
            for sub in subclasses(cls):
                if attr in sub.__dict__:
                    add(sub.__dict__[attr])
    for code in list(out):
        nested(code)
    return out


def _library_calls(fn):
    """The library functions (outside the visual layer) that code of the visual layer calls while ``fn`` runs."""
    seen = {}

    def prof(frame, event, arg):
        if event != "call":
            return
        code = frame.f_code
        f = Path(code.co_filename)
        if not str(f).startswith(str(LIB)) or str(f).startswith(str(VIZ)) or f in PROVIDED:
            return
        caller = frame.f_back
        if caller is None:
            return
        cf = Path(caller.f_code.co_filename)
        if str(cf).startswith(str(VIZ)) or cf in PROVIDED:
            seen[code] = f"{f.relative_to(LIB)}:{code.co_qualname}"

    sys.setprofile(prof)
    try:
        fn()
    finally:
        sys.setprofile(None)
    return seen


#: functions of the infrastructure outside the layer rule that any view may call (validity from the capability
#: registry, defaults for the provenance of a parameter)
INFRASTRUCTURE = ("capability", "cards", "api_stability", "serialization", "_version")


@pytest.mark.parametrize("name", VIEWS)
def test_views_call_only_their_functions(name):
    view = get_view(name)
    mechanism_scene(name=name)                                                     # caches and first calls warm
    calls = _library_calls(lambda: mechanism_scene(name=name))
    allowed = _allowed_codes(view)
    stray = sorted(where for code, where in calls.items()                   # a closure came from a library call
                   if code not in allowed and "<locals>" not in code.co_qualname
                   and where.split("/")[0].split(".")[0] not in INFRASTRUCTURE)
    assert stray == [], f"{name} calls library functions it does not declare: {stray}"


def test_unstated_scenario_values_refuse_with_the_field():
    from ultrafastq.scenario import UNSTATED, Scenario
    # the preset states its mode number (the filtered single-mode BSV): unstate it again
    sc = Scenario.preset("heimerl2024").with_(driver_params={"n_modes": UNSTATED})
    with pytest.raises(NotDrawable) as exc:
        mechanism_scene(sc, "intensity_law")
    msg = str(exc.value)
    assert "driver.params.n_modes" in msg and "heimerl2024" in msg and "Scenario.with_(driver_params=" in msg
    with pytest.raises(NotDrawable, match="mean_intensity_wcm2"):
        mechanism_scene(sc, "timing_jitter")
    ok = Scenario.preset("argon-bsv")
    for view in ("intensity_law", "rabbitt_paths", "attosecond_train", "timing_jitter"):
        out = mechanism_scene(ok, view)
        assert {lab.provenance for lab in out.parameters} & {"stated", "assumed", "derived"}, view


@pytest.mark.parametrize("name", VIEWS)
def test_views_draw_without_overlaps(name):
    """Every text of every panel (marks, levels, transitions, nodes, titles, ticks, legends) stays apart and inside
    the figure, in the three themes."""
    from ultrafastq.viz import testing as T
    for theme in ("notebook", "paper", "dark"):
        ax = mechanism(name=name, theme=theme)
        try:
            assert T.label_overlaps(ax, deep=True) == [], (name, theme)
            assert T.text_outside(ax, deep=True) == [], (name, theme)
            assert T.smallest_font(ax, deep=True) >= (6.0 if theme == "paper" else 7.0), (name, theme)
        finally:
            plt.close("all")
