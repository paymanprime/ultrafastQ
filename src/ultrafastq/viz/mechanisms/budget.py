# SPDX-License-Identifier: MIT
"""The timing harness of the view budget.

The physics of a view, the building of its scene (the library calls, without drawing), takes under
:data:`BUDGET_MS` at its defaults: the median of five warm calls, with the factor :data:`MARGIN` on slow
machines. A first call in a fresh process may pay numba compilation or a per-process cache; the registry records it
(``MechanismView.cold_ms``). Options beyond the budget are listed in ``MechanismView.slow_options`` with their measured seconds and are
never run by default.
"""

from __future__ import annotations

import statistics
import time
from typing import Any

__all__ = ["BUDGET_MS", "MARGIN", "time_view"]

#: the warm budget of a view's physics at its defaults, in ms
BUDGET_MS = 100.0
#: the factor a test allows on a slow machine
MARGIN = 3.0


def time_view(name: str, obj: Any = None, *, n: int = 5, **params: Any) -> dict[str, Any]:
    """Build a view's scene ``n + 1`` times: the first call's time (``first_ms``: cold if this process has not built
    the view before) and the median of the next ``n`` (``warm_ms``), in ms."""
    from .registry import get_view
    from .resolve import build
    view = get_view(name)
    t0 = time.perf_counter()
    build(view, obj, params)
    first = (time.perf_counter() - t0) * 1e3
    warm = []
    for _ in range(max(1, n)):
        t0 = time.perf_counter()
        build(view, obj, params)
        warm.append((time.perf_counter() - t0) * 1e3)
    return {"view": name, "first_ms": first, "warm_ms": statistics.median(warm), "all_ms": warm}
