# SPDX-License-Identifier: MIT
"""Result views: ``viz.draw(result)`` for the library's results, reports and function outputs, in the visual language of
the setups and the mechanism views.

>>> from ultrafastq import viz
>>> from ultrafastq.experiment import run_experiment
>>> ax = viz.draw(run_experiment(driver, medium, E0, omega))          # doctest: +SKIP

32 views (:data:`RESULT_VIEWS`, :func:`list_result_views`) draw the 8 typed schemas of ``ultrafastq.results``, 18
result and report classes, and the dicts of 6 library functions (``run_experiment`` among them, identified by their
keys). Each figure states its validity as a badge read from the producer's own statement (:func:`badge_of`), or says
that it states none, and never shows ✓ without a check; where the result records what made it, the strip of that
setup sits above it (the inputs record, a channel chain, a driver's draws, or ``setup=`` given by the caller); the
caption names the producer and the version and commit the result's provenance records. A view draws only what the
result holds, through the shared panels of the mechanism views.

:func:`result_scene` gives the scene (plain data that tests read); :func:`register_result_view` registers a view
(``expdata`` registers its reconstructions when it is imported).
"""

from __future__ import annotations

from typing import Any, Optional

from ..scene import ResultScene
from .common import ResultParts, caption_of
from .dispatch import result_view_for, views_for
from .registry import (
    GROUPS,
    PROVIDED,
    RESULT_VIEWS,
    ResultView,
    get_result_view,
    list_result_views,
    register_result_view,
    registered,
)
from .strip import STRIP_MAX, strip_of
from .validity import badge_of

__all__ = ["ResultView", "RESULT_VIEWS", "PROVIDED", "GROUPS", "register_result_view", "list_result_views",
           "get_result_view", "result_scene", "badge_of", "result_view_for", "views_for", "strip_of", "STRIP_MAX",
           "ResultParts", "registered"]


def _builder(view: ResultView) -> Any:
    import importlib
    module, _, fn = view.builder.partition(":")
    return getattr(importlib.import_module(module), fn)


def result_scene(result: Any, *, setup: Any = None, strip: bool = True, view: Optional[str] = None,
                 **params: Any) -> ResultScene:
    """The scene of a result: the view that draws it (``view`` names one), its panels, the validity its producer
    states, the strip of the setup that made it (``setup=``: a Setup, an element or a tuple of elements, when the
    result records none; ``strip=False`` leaves it out) and its caption. ``params`` go to the view's builder."""
    from ..adapters import NotDrawable
    v = get_result_view(view) if view is not None else result_view_for(result)
    if v is None:
        raise NotDrawable(f"no result view draws a {type(result).__name__} (viz.list_result_views())")
    parts: ResultParts = _builder(v)(result, **params)
    s = strip_of(result, view=v, setup=setup) if strip else None
    badge = badge_of(result)
    # the description names a badge that is not ✓ and its reason, as a mechanism's does
    from ..mechanisms.resolve import _with_badge
    return ResultScene(view=v.name, title=parts.title, description=_with_badge(parts.description, badge),
                       panels=parts.panels,
                       ncols=parts.ncols, strip=s, validity=badge, parameters=parts.parameters,
                       caption=caption_of(v, result, setup_missing=bool(strip and s is None)),
                       footnotes=parts.notes, equations=parts.equations)
