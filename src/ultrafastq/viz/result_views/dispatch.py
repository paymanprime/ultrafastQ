# SPDX-License-Identifier: MIT
"""Which result view draws an object.

* **Results and reports** are drawn by class along the MRO, as adapters are: the nearest class a view names wins.
* **Dicts** are drawn by their key signature: a dict that holds every identifying key of one view's producer is that
  producer's. A dict that matches no view, or several, raises :class:`~ultrafastq.viz.NotDrawable`, naming the
  candidates and the keys that tell them apart.
* **Arrays** are refused: an array carries no meaning of its own, so the message names the plots that take one.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from .registry import ResultView, registered

__all__ = ["views_for", "result_view_for", "dict_views", "ARRAY_PLOTS"]

#: the plots that take arrays, with what each array is
ARRAY_PLOTS: tuple[str, ...] = ("viz.plot_sideband_comb(P) for sideband probabilities",
                                "viz.plot_photon_statistics(pn) for a photon-number distribution",
                                "viz.plot_wigner(W, x, p) for a Wigner function on a grid",
                                "viz.plot_density_matrix(rho, energies) for a density matrix",
                                "viz.plot_jsa(jsa, omega_s, omega_i) for a joint spectral amplitude")

_RESOLVED: dict[str, Optional[type]] = {}


def _cls(path: str) -> Optional[type]:
    if path not in _RESOLVED:
        from ..mechanisms.registry import resolve_path
        try:
            obj = resolve_path(path)
        except (ImportError, AttributeError):
            obj = None
        _RESOLVED[path] = obj if isinstance(obj, type) else None
    return _RESOLVED[path]


def dict_views() -> list[ResultView]:
    """The registered views of function dicts."""
    return [v for v in registered().values() if v.dicts]


def _is_dict(obj: Any) -> bool:
    return isinstance(obj, Mapping)


def views_for(obj: Any) -> list[ResultView]:
    """Every view that draws ``obj``, without raising: for a dict, the views whose identifying keys it holds; for any
    other object, the views of the nearest class along its MRO that a view names."""
    if _is_dict(obj):
        keys = {k for k in obj.keys() if isinstance(k, str)}
        return [v for v in dict_views() if v.keys <= keys]
    views = [v for v in registered().values() if v.classes]
    for c in type(obj).__mro__:
        hits = [v for v in views for p in v.classes if p.rpartition(".")[2] == c.__name__ and _cls(p) is c]
        if hits:
            return hits
    return []


def _differ(views: list[ResultView]) -> str:
    common = frozenset.intersection(*(v.keys for v in views)) if views else frozenset()
    return "; ".join(f"{v.name} ({', '.join(v.dicts)}) holds {', '.join(sorted(v.keys - common)) or 'no other key'}"
                     for v in views)


def result_view_for(obj: Any) -> Optional[ResultView]:
    """The view that draws ``obj``, or ``None`` when no view names its class (it is not a result). An array, and a dict
    that matches no view or several, raise ``NotDrawable`` with the reason."""
    from ..adapters import NotDrawable
    try:
        import numpy as np
        if isinstance(obj, np.ndarray):
            raise NotDrawable("an array carries no meaning of its own: draw it with the plot that takes it, "
                              + "; ".join(ARRAY_PLOTS))
    except ImportError:                                # pragma: no cover - numpy is a dependency
        pass
    hits = views_for(obj)
    if _is_dict(obj):
        if len(hits) == 1:
            return hits[0]
        keys = sorted(k for k in obj.keys() if isinstance(k, str))
        if not hits:
            near = sorted(dict_views(), key=lambda v: -len(v.keys & set(keys)))[:3]
            nearest = "; ".join(f"{v.name} ({', '.join(v.dicts)}) needs {', '.join(sorted(v.keys))}"
                                f"{' (lacks ' + ', '.join(sorted(v.keys - set(keys))) + ')' if v.keys - set(keys) else ''}"
                                for v in near)
            raise NotDrawable(f"no result view draws a dict with the keys {', '.join(keys[:12]) or 'none'}"
                              f"{' …' if len(keys) > 12 else ''}: the dicts of six library functions are drawn, each "
                              f"identified by its keys; nearest: {nearest}")
        raise NotDrawable(f"the dict matches {len(hits)} result views, so which drew it is ambiguous: {_differ(hits)}; "
                          f"draw the result its producer returns, or pass a dict of one of them")
    if len(hits) > 1:                                   # two views name the same class: the first registered wins
        return hits[0]
    return hits[0] if hits else None
