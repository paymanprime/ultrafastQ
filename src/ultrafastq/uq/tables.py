# SPDX-License-Identifier: MIT
"""Generated uncertainty tables and the certification guard for manuscript numbers.

* :func:`budget_rows` — one row per (label, UncertainValue): the value, the combined statistical-plus-numerical
  interval, the dominant contribution, and every model or definition contribution as its own range (never combined).
* :func:`budget_table` — the rows as Markdown or LaTeX (booktabs-free, ``ruledtabular``-compatible body).
* :func:`require_certified` — the guard of the number generator: an uncertified value is refused (``strict``) or
  returned with the label ``unconverged``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

from .core import UncertainValue

__all__ = ["budget_rows", "budget_table", "require_certified", "UncertifiedValueError"]


class UncertifiedValueError(ValueError):
    """Raised when an uncertified value would enter a manuscript macro."""


def budget_rows(items: Sequence[Tuple[str, UncertainValue]]) -> List[Dict[str, Any]]:
    rows = []
    for label, uv in items:
        lo, hi = uv.budget.total("quadrature")
        dom = uv.budget.dominant()
        rows.append({"label": label, "value": uv.value, "low": lo, "high": hi,
                     "dominant": None if dom is None else dom.name, "ranges": uv.budget.ranges(),
                     "certified": uv.certified, "n_certificates": len(uv.certificates)})
    return rows


def _fmt(x: float, digits: int) -> str:
    return f"{x:.{digits}g}"


def budget_table(items: Sequence[Tuple[str, UncertainValue]], fmt: str = "markdown", digits: int = 3) -> str:
    rows = budget_rows(items)
    if fmt == "markdown":
        out = ["| quantity | value | statistical + numerical + detector | dominant | model / definition ranges | certified |",
               "|---|---|---|---|---|---|"]
        for r in rows:
            rng = "; ".join(f"{k}: -{_fmt(a, digits)}/+{_fmt(b, digits)}" for k, (a, b) in r["ranges"].items()) or "—"
            out.append(f"| {r['label']} | {_fmt(r['value'], digits)} | -{_fmt(r['low'], 2)}/+{_fmt(r['high'], 2)} | "
                       f"{r['dominant'] or '—'} | {rng} | {'yes' if r['certified'] else 'no'} |")
        return "\n".join(out)
    if fmt == "latex":
        out = []
        for r in rows:
            rng = "; ".join(f"{k}: $-{_fmt(a, digits)}/+{_fmt(b, digits)}$" for k, (a, b) in r["ranges"].items()) or "---"
            out.append(f"{r['label']} & {_fmt(r['value'], digits)} & $-{_fmt(r['low'], 2)}/+{_fmt(r['high'], 2)}$ & "
                       f"{r['dominant'] or '---'} & {rng} \\\\")
        return "\n".join(out)
    raise ValueError("fmt must be 'markdown' or 'latex'")


def require_certified(uv: UncertainValue, *, strict: bool = True, label: str = "") -> UncertainValue:
    """Return ``uv`` if every certificate converged (and there is at least one); otherwise raise
    :class:`UncertifiedValueError` (``strict``) or return it relabelled ``unconverged``."""
    if uv.certified:
        return uv
    if strict:
        failed = [c.parameter for c in uv.certificates if not c.converged]
        raise UncertifiedValueError(f"{label or uv.label or 'value'} is not certified"
                                    + (f" (unconverged: {', '.join(failed)})" if failed else " (no certificate)"))
    return UncertainValue(uv.value, uv.budget, uv.certificates, (uv.label + " " if uv.label else "") + "(unconverged)")
