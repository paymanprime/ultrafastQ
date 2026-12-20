# SPDX-License-Identifier: MIT
"""Code that draws: the examples of the gallery, the baselines and the tests, written as a user would type them.

A snippet is Python: statements (imports, assignments) and, last, one expression that draws, a call of the visual
layer (``viz.draw``, ``viz.mechanism``, ``viz.explain``, ``viz.setup``, ``viz.small_multiple``, ``viz.glyph_sheet``,
a ``viz.plot_*`` function), a scenario's ``.draw()`` or an animation's ``.strip()``::

    from ultrafastq.media import GasJet
    viz.draw(GasJet(Ip=0.579))

:func:`run_snippet` executes the statements and evaluates the last call's function and arguments without calling it,
so that the caller can draw the figure (:meth:`Drawing.figure` calls the function, exactly as the code does) or build
its scene without rendering anything (:meth:`Drawing.scene`, for the calls that have a scene): both from the same
evaluated arguments, so the figure is the one the code shown draws. A snippet runs in a namespace that holds ``viz``
(this package) and ``np`` (NumPy); it imports everything else itself.

Importing this module imports no plotting library: a figure is drawn only by :meth:`Drawing.figure`.
"""

from __future__ import annotations

import ast
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, Union

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .scene import Scene

__all__ = ["Drawing", "run_snippet", "split_snippet", "snippet_scene", "snippet_figure", "DRAWING_CALLS"]

#: the calls a snippet may end with, by the name it is written with (the last attribute of the call)
DRAWING_CALLS: tuple[str, ...] = ("draw", "mechanism", "explain", "setup", "small_multiple", "glyph_sheet", "strip",
                                  "plot_*")


def split_snippet(code: str) -> tuple[str, ast.Call]:
    """The statements before a snippet's last line, as source, and its last expression, which must be a call.

    Raises ``ValueError`` for a snippet that does not end with a call (an assignment, a bare name)."""
    tree = ast.parse(code)
    if not tree.body or not isinstance(tree.body[-1], ast.Expr) or not isinstance(tree.body[-1].value, ast.Call):
        raise ValueError("a snippet ends with the call that draws (viz.draw(...), viz.mechanism(...), ...), not "
                         f"with {ast.unparse(tree.body[-1]) if tree.body else 'nothing'!r}")
    last = tree.body[-1]
    body = ast.Module(body=tree.body[:-1], type_ignores=[])
    return ast.unparse(body), last.value  # type: ignore[return-value]


def _namespace() -> dict[str, Any]:
    import numpy as np

    from .. import viz
    return {"viz": viz, "np": np, "__name__": "__snippet__"}


@dataclass
class Drawing:
    """A snippet run up to its drawing call: the call's source, the function, its evaluated arguments and the
    namespace the snippet left. :meth:`figure` calls the function; :meth:`scene` builds the scene of the same call
    without rendering, or returns ``None`` for a call that draws with matplotlib directly (a plot, a glyph sheet, a
    strip, a small multiple)."""

    code: str
    call: str
    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    namespace: dict[str, Any] = field(repr=False, default_factory=dict)
    cwd: Optional[str] = None

    @property
    def name(self) -> str:
        """The name the call is written with (``draw``, ``mechanism``, ``plot_wigner``, ``strip``)."""
        fn = ast.parse(self.call, mode="eval").body.func                                # type: ignore[attr-defined]
        return str(fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", ""))

    def result(self) -> Any:
        """What the call returns: the code's last line, run (from the snippet's working directory)."""
        with _working_directory(self.cwd):
            return self.function(*self.args, **self.kwargs)

    def figure(self) -> "Figure":
        """The figure the snippet draws (a setup, which draws when displayed, is drawn by ``viz.draw``)."""
        out = self.result()
        return _figure_of(out)

    def scene(self) -> Optional["Scene"]:
        """The scene of the drawing call, built without rendering; ``None`` for a call with no scene."""
        from .adapters import draw, scene_of
        from .explain import explain, explain_scene
        from .mechanisms import mechanism, mechanism_scene
        from .setup import setup
        with _working_directory(self.cwd):
            return self._scene(draw, scene_of, explain, explain_scene, mechanism, mechanism_scene, setup)

    def _scene(self, draw: Any, scene_of: Any, explain: Any, explain_scene: Any, mechanism: Any,
               mechanism_scene: Any, setup: Any) -> Optional["Scene"]:
        fn = self.function
        kw = {k: v for k, v in self.kwargs.items() if k not in ("ax", "theme", "show_equations")}
        args = self.args
        if fn is draw:
            return scene_of(args[0], **kw)
        if fn is mechanism:
            return mechanism_scene(*args, **kw)
        if fn is explain:
            return explain_scene(*args, **kw)
        if fn is setup:
            return setup(*args, **self.kwargs).scene()
        owner = getattr(fn, "__self__", None)
        if getattr(fn, "__name__", "") == "draw" and type(owner).__name__ == "Scenario":
            scene = owner.scene(**{k: v for k, v in kw.items() if k in ("notes", "conditions")})
            return scene  # type: ignore[no-any-return]
        return None


def _figure_of(out: Any) -> "Figure":
    from .scene import Scene
    if isinstance(out, Scene):
        from .render import render
        out = render(out)
    if hasattr(out, "scene") and callable(out.scene) and hasattr(out, "parts"):      # a setup
        from .adapters import draw
        out = draw(out)
    if isinstance(out, (list, tuple)) and out:
        out = out[0]
    elif type(out).__name__ == "ndarray" and getattr(out, "size", 0):      # axes in an array (plot_buildup)
        out = out.flat[0]
    fig = getattr(out, "figure", out)
    if fig is None or not hasattr(fig, "savefig"):
        raise TypeError(f"the snippet's last call returned {type(out).__name__}, not a figure or axes")
    return fig  # type: ignore[no-any-return]


@contextmanager
def _working_directory(cwd: Optional[Union[str, "os.PathLike[str]"]]) -> Iterator[None]:
    if cwd is None:
        yield
        return
    here = os.getcwd()
    os.chdir(cwd)
    try:
        yield
    finally:
        os.chdir(here)


def run_snippet(code: str, namespace: Optional[dict[str, Any]] = None, *,
                cwd: Optional[Union[str, "os.PathLike[str]"]] = None) -> Drawing:
    """Execute a snippet's statements and evaluate its last call's function and arguments (not the call itself).

    ``cwd`` runs the snippet from that directory (the gallery's examples run from the repository's root, where a path
    such as ``tests/data/viz/evidence_suite.json`` is found)."""
    body, call = split_snippet(code)
    ns = dict(_namespace()) if namespace is None else namespace
    with _working_directory(cwd):
        exec(compile(body, "<snippet>", "exec"), ns)  # noqa: S102 - the library's own examples, as the gallery shows
        fn = eval(compile(ast.Expression(call.func), "<snippet>", "eval"), ns)  # noqa: S307
        args: list[Any] = []
        for a in call.args:
            if isinstance(a, ast.Starred):
                args.extend(eval(compile(ast.Expression(a.value), "<snippet>", "eval"), ns))  # noqa: S307
            else:
                args.append(eval(compile(ast.Expression(a), "<snippet>", "eval"), ns))  # noqa: S307
        kwargs: dict[str, Any] = {}
        for k in call.keywords:
            v = eval(compile(ast.Expression(k.value), "<snippet>", "eval"), ns)  # noqa: S307
            if k.arg is None:
                kwargs.update(v)
            else:
                kwargs[k.arg] = v
    return Drawing(code, ast.unparse(call), fn, tuple(args), kwargs, ns, None if cwd is None else str(cwd))


def snippet_scene(code: str, *, cwd: Optional[Union[str, "os.PathLike[str]"]] = None) -> Optional["Scene"]:
    """The scene a snippet draws, without rendering (``None`` for a call with no scene)."""
    return run_snippet(code, cwd=cwd).scene()


def snippet_figure(code: str, *, cwd: Optional[Union[str, "os.PathLike[str]"]] = None) -> "Figure":
    """The figure a snippet draws."""
    return run_snippet(code, cwd=cwd).figure()
