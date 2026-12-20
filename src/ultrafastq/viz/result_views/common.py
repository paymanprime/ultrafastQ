# SPDX-License-Identifier: MIT
"""What the builders of the result views share: the parts a builder returns, the labels of a result's parameters, the
caption, number formats."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from ..scene import Label

__all__ = ["ResultParts", "fmt", "param", "computed", "provenance_of", "caption_of", "get", "anchor"]

#: the anchor of a result's labels (a result scene has no elements)
anchor = "result"


@dataclass(frozen=True)
class ResultParts:
    """What a builder gives: the panels, a one-sentence description, a title, the parameters with their provenance,
    notes listed under the panels, the number of columns, and equations (printed with ``show_equations``)."""

    panels: tuple[Any, ...]
    description: str
    title: Optional[str] = None
    parameters: tuple[Label, ...] = ()
    notes: tuple[str, ...] = ()
    ncols: int = 2
    equations: tuple[str, ...] = ()


def fmt(v: Any, digits: int = 4) -> str:
    """A number as printed: up to ``digits`` significant digits, scientific beyond 1e5 or below 1e-3."""
    if isinstance(v, bool) or v is None:
        return str(v)
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x == 0 or not math.isfinite(x):
        return f"{x:g}"
    if abs(x) >= 1e5 or abs(x) < 1e-3:
        return f"{x:.{max(digits - 1, 1)}e}".replace("e+0", "e").replace("e-0", "e-").replace("e+", "e")
    return f"{x:.{digits}g}"


def param(text: str, value: Any, source: str, *, provenance: str = "set", unit: Optional[str] = None) -> Label:
    """A parameter of a result: a value its producer was given (``set``, with the attribute or argument it was read
    from: ``"run_experiment.n_samples"``), or what the result records (``stated``)."""
    return Label(text=text, value=value if isinstance(value, (int, float, str)) or value is None else str(value),
                 unit=unit, source=source, provenance=provenance, anchor=anchor, role="param")  # type: ignore[arg-type]


def computed(text: str, value: Any, source: str, *, unit: Optional[str] = None) -> Label:
    """A value the producer computed, with the call or attribute it comes from."""
    return param(text, value, source, provenance="computed", unit=unit)


def get(obj: Any, key: str, default: Any = None) -> Any:
    """A field of a result: a dict's key, a typed result's field or extra, an object's attribute."""
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    g = getattr(obj, "get", None)
    if callable(g) and hasattr(obj, "keys"):
        try:
            return g(key, default)
        except Exception:                               # noqa: BLE001 - a result that cannot be asked
            return default
    return getattr(obj, key, default)


def provenance_of(result: Any) -> Optional[Mapping[str, Any]]:
    """The provenance a result records (a typed result's, a route result's, a dict's ``provenance``), or ``None``."""
    prov = None
    if isinstance(result, Mapping):
        prov = result.get("provenance")
    else:
        prov = getattr(result, "provenance", None)
    if isinstance(prov, Mapping) and prov:
        out = dict(prov)
        if "version" not in out and getattr(result, "version", None):
            out["version"] = result.version
        return out
    return None


def caption_of(view: Any, result: Any, *, setup_missing: bool = False) -> str:
    """The caption of a result view: its producers, the library version and commit the result's provenance records
    (or that it records none), and "setup not recorded" for a view that draws a strip but has none."""
    prods = list(view.producers)
    made = prods[0] if len(prods) == 1 else f"{', '.join(prods[:-1])} or {prods[-1]}"
    prov = provenance_of(result)
    if prov is None:
        p = "no provenance recorded"
    else:
        version = prov.get("version")
        commit = prov.get("git_commit") or prov.get("commit")
        p = (f"ultrafastq {version}" if version else "ultrafastq, version not recorded") + \
            (f", commit {str(commit)[:12]}" if commit else ", no commit recorded")
    parts = [f"made by {made}", p]
    if setup_missing:
        parts.append("setup not recorded")
    return " · ".join(parts)
