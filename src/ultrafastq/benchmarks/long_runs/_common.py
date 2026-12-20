# SPDX-License-Identifier: MIT
"""What the computations of the long runs share: the packaged analyses of the sets of runs and a number format."""
from __future__ import annotations

import json
import math
import os

__all__ = ["analysis", "fmt", "DATA"]

#: the packaged analyses, one per set of runs (``benchmarks/data/long_runs/<date>_<set>.json``)
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "long_runs")


def analysis(name: str) -> dict:
    """The packaged analysis ``name`` (``<date>_<set>``), {} if absent."""
    path = os.path.join(DATA, f"{name}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def fmt(x, f="%.3g") -> str:
    """``x`` in format ``f``, or "-" for None and non-finite values."""
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f % x
