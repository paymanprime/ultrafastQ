# SPDX-License-Identifier: MIT
"""The visual layer: draw any object of the library, with a visual language shared by every figure.

A figure is a scene: what the figure says, every value with its source and provenance, kept apart from how it is
drawn. The layer draws four kinds of figure, and composes them.

* **Cards.** ``viz.draw(obj)`` draws the card of a setup element: its glyph, the table of its parameters (each marked
  set, default or computed against the object's own constructor) and an inset. The library's drivers and pulses,
  media and targets, detectors, modes and channels, sources and interactions, and the layer-0 classes the tutorials
  construct, all draw; most are declared as specs (:class:`AdapterSpec`, :func:`register_spec`), the rest written as
  adapters (:func:`register_adapter`, :func:`adapter_for`, :func:`card_scene`), with protocol fallbacks and a plugin
  hook; :class:`NotDrawable` names what is not drawn, and :func:`coverage` gives the decision for every class of
  layers 1–3.
* **Setups.** :func:`setup` composes elements into beam paths, with arms, merges, signal lines and beam roles
  (:func:`arm`, :class:`Setup`, :class:`SetupError`). :mod:`viz.sources <ultrafastq.viz.sources>` draws the sources
  the library models with functions (``pdc``, ``xray_pairs``, ``fel``) and quantum states as sources;
  :mod:`viz.optics <ultrafastq.viz.optics>` draws the elements the library does not model, grey and marked °; and
  :func:`modelled` (:class:`ModelledElement`) draws an element modelled by a library function. :func:`scenario_scene`
  (``Scenario.draw()``) draws a scenario from its plain data, every value marked from its records, and
  :func:`setup_of` the setup of a ``run_experiment`` result. A setup is a drawing: it composes the objects the user
  holds and runs nothing.
* **Mechanism views.** :func:`mechanism` draws a small figure computed by the library function the physics already
  uses, which states its model and its validity on the figure (:func:`mechanism_scene`, :func:`list_mechanisms`,
  :func:`register_mechanism`, :class:`MechanismView`, :class:`ViewParam`). The catalogue's 55 views cover the eleven
  areas of the library; three are provided by ``hierarchy``, ``expdata`` and ``benchmarks``, which register them on
  import. ``viz.draw`` of a state, a level or band model, a dielectric function, a symmetry or an ensemble draws its
  default view.
* **Result views.** ``viz.draw(result)`` draws a result (:func:`list_result_views`, :func:`result_scene`,
  :class:`ResultView`, :func:`register_result_view`): the typed schemas of ``ultrafastq.results``, the result and
  report classes, and the dicts of library functions such as ``run_experiment``. Each states its validity as a badge
  read from the producer's own statement (:func:`badge_of`), never ✓ without a check, and, where the result records
  what made it, a strip of that setup sits above it.

* **Figures for print.** :func:`paper_figure` (:class:`PaperFigure`) composes a figure of a paper, a column or a
  page wide: a setup laid out for print (:func:`print_scene`: its glyphs and the few values the result depends on),
  plots of mechanism and result views drawn without their cards (:func:`draw_panel`) and plots of the values the figure
  reads (:mod:`viz.figure <ultrafastq.viz.figure>`), each panel lettered, the whole checked for overlapping and
  undersized type before it is saved.

``viz.explain(scenario)`` draws setup, mechanism and observable as one figure (:func:`explain`,
:func:`explain_scene`), the observable computed with the scenario's own model; ``questions.explain(name, scenario)``
draws a question's answer as the observable. :func:`interact` puts the values of a scenario, an element or a view on
sliders (ipywidgets), and :func:`small_multiple` draws the same figure at a few values side by side. :func:`animate`
animates the views where motion is the point (:func:`list_animations`), as HTML, with ``strip(n)`` for print.

The scene model is :class:`Scene` (:class:`Element`, :class:`Port`, :class:`Beam`, :class:`Label`, :class:`Inset`,
:class:`Group`), the computed panels :class:`Plot` (:class:`Series`, :class:`Axis`, :class:`Mark`),
:class:`LevelScheme` (:class:`EnergyLevel`, :class:`Transition`), :class:`Graph` (:class:`Node`, :class:`Edge`) and
:class:`Card` (a panel that states instead of drawing), the validity a view states (:class:`Validity`,
:class:`Check`), drawn as a badge: ✓ valid, ! caution, ✕ outside validity, ? unknown, and the composed scenes
:class:`MechanismScene`, :class:`ResultScene` and :class:`ExplainScene` (with :class:`ElementKey`) and
:class:`FrameSet`.

The visual language is colour tokens with roles and a second cue for every role, three themes (``notebook``,
``paper``, ``dark``: :func:`style`, :func:`tokens`, :class:`Theme`) and three colour maps (sequential, diverging,
cyclic); 73 glyphs in five families (:func:`list_glyphs`, :func:`glyph_info`, :func:`glyph_sheet`,
:func:`register_glyph`); layouts (:func:`layout_beamline`, :func:`layout_grid`) and label placement
(:func:`place_labels`). The renderers draw to matplotlib, SVG and PNG (:func:`render`, :func:`to_svg`,
:func:`to_png`) and display in notebooks (:func:`notebook`), where every figure keeps a record of what it draws in
the output's metadata.

:func:`list_setups` (:class:`SetupEntry`) lists every drawable part of a setup and the setups the library names, each
with the code that draws it and the tutorial notebooks that draw it; every view, result view and spec carries that
code (``MechanismView.example``, ``ResultView.example``, ``AdapterSpec.example``), which the gallery prints and draws.

>>> from ultrafastq import viz
>>> from ultrafastq.drivers import BSVDriver
>>> from ultrafastq.media import GasJet
>>> ax = viz.draw(BSVDriver(n_modes=2))                                          # doctest: +SKIP
>>> s = viz.setup(BSVDriver(n_modes=2), viz.optics.focus(f_mm=500), GasJet(Ip=0.579))  # doctest: +SKIP
>>> ax = viz.mechanism(name="photon_ladder", kind="thermal", nbar=2.0)          # doctest: +SKIP
>>> ax = viz.glyph_sheet(family="targets")                                      # doctest: +SKIP

matplotlib is imported on the first draw, never at import. ``docs/visual_language.md`` is the reference of the
visual language, ``docs/visual_guide.md`` the guide to drawing, ``docs/gallery.md`` every figure the layer draws.

The layer belongs to the core tier (``api_stability.CORE``): its public names and their signatures are kept within a
major version (``DEPRECATION_POLICY.md``).
"""

from . import figure, optics, sources
from .adapters import AdapterSpec, NotDrawable, adapter_for, coverage, draw, register_adapter, register_spec
from .adapters.spec import Computed, InsetSpec
from .animations import Animation, AnimationSpec, animate, list_animations
from .cards import FieldSpec, UnitSpec, card_scene
from .catalogue import SetupEntry, list_setups
from .explain import explain, explain_scene
from .figure import PaperFigure, draw_panel, paper_figure, print_scene
from .glyphs import GlyphSpec, glyph_info, list_glyphs, register_glyph
from .interact import Range, interact, small_multiple
from .layout import layout_beamline, layout_grid, place_labels
from .mechanisms import MechanismView, ViewParam, list_mechanisms, mechanism, mechanism_scene, register_mechanism
from .modelled import ModelledElement, modelled
from .plots import (
    HAS_MPL,
    plot_buildup,
    plot_density_matrix,
    plot_experiment,
    plot_homodyne_tomogram,
    plot_intensity_distribution,
    plot_jsa,
    plot_kraken_traces,
    plot_photon_statistics,
    plot_rabbitt,
    plot_schmidt_weights,
    plot_sideband_comb,
    plot_spectra,
    plot_trajectories,
    plot_wigner,
)
from .render import glyph_sheet, notebook, render, to_png, to_svg
from .result_views import ResultView, badge_of, list_result_views, register_result_view, result_scene
from .scenario import scenario_scene
from .scene import (
    Axis,
    Beam,
    Card,
    Check,
    Edge,
    Element,
    ElementKey,
    EnergyLevel,
    ExplainScene,
    FrameSet,
    Graph,
    Group,
    Inset,
    Label,
    LevelScheme,
    Mark,
    MechanismScene,
    Node,
    Plot,
    Port,
    ResultScene,
    Scene,
    Series,
    Transition,
    Validity,
)
from .schematics import SCHEMATICS, list_schematics, show_schematic
from .setup import Arm, Setup, SetupError, arm, setup, setup_of
from .style import TOKENS, Theme, colour_of, style, tokens, wavelength_colour

__all__ = [
    # drawing an object: draw and its adapters, and the cards declared as specs
    "draw", "register_adapter", "adapter_for", "NotDrawable", "coverage",
    "AdapterSpec", "register_spec", "card_scene", "FieldSpec", "UnitSpec", "Computed", "InsetSpec",
    # setups: elements composed into beam paths; sources, optics, modelled elements and scenarios
    "Setup", "Arm", "setup", "arm", "setup_of", "SetupError", "scenario_scene", "sources", "optics",
    "modelled", "ModelledElement", "list_setups", "SetupEntry",
    # mechanism views
    "mechanism", "mechanism_scene", "list_mechanisms", "register_mechanism", "MechanismView", "ViewParam",
    # result views, explanations, sliders, small multiples and animations
    "ResultView", "register_result_view", "list_result_views", "result_scene", "badge_of",
    "explain", "explain_scene", "interact", "small_multiple", "Range",
    "animate", "list_animations", "Animation", "AnimationSpec",
    # the scene model
    "Scene", "Element", "Port", "Beam", "Label", "Inset", "Group",
    "Plot", "Series", "Axis", "Mark", "LevelScheme", "EnergyLevel", "Transition", "Graph", "Node", "Edge",
    "Card", "Validity", "Check", "MechanismScene", "ResultScene", "ExplainScene", "ElementKey", "FrameSet",
    # the visual language: themes and colours, glyphs, layout
    "style", "Theme", "TOKENS", "tokens", "colour_of", "wavelength_colour",
    "register_glyph", "list_glyphs", "glyph_info", "GlyphSpec", "glyph_sheet",
    "layout_beamline", "layout_grid", "place_labels",
    # rendering
    "render", "to_svg", "to_png", "notebook", "VizFigure",
    # figures for print: a setup and the plots of its results, panel by panel
    "figure", "paper_figure", "PaperFigure", "print_scene", "draw_panel",
    # the named schematics and the plots of the library's results
    "SCHEMATICS", "list_schematics", "show_schematic",
    "HAS_MPL", "plot_buildup", "plot_density_matrix", "plot_experiment", "plot_homodyne_tomogram",
    "plot_intensity_distribution", "plot_jsa", "plot_kraken_traces", "plot_photon_statistics", "plot_rabbitt",
    "plot_schmidt_weights", "plot_sideband_comb", "plot_spectra", "plot_trajectories", "plot_wigner",
]


def __getattr__(name: str) -> object:
    # the viz figure class is made on first use, so that importing the visual layer imports no matplotlib
    if name == "VizFigure":
        from .render import _viz_figure_class
        return _viz_figure_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

