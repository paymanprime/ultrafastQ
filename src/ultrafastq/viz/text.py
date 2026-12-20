# SPDX-License-Identifier: MIT
"""Plain-text maths as a figure prints it.

The library's statements and notes are plain text (``"W/cm^2"``, ``"k^2/((2k-1) nbar)"``, ``"6 um"``), which the
figures printed as written beside values set with raised powers and µ (the review of the gallery: "W/cm^2" in a
footnote under "1.5e+14 W/cm²"). :func:`typeset` raises the powers and writes micrometres as µm, wherever a figure
prints a note, a validity sentence, a parameter line or a footnote; the statements themselves keep their text.
"""

from __future__ import annotations

import re

__all__ = ["typeset"]

_SUPERSCRIPTS = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")
_POWER = re.compile(r"\^\{?([-+]?\d+)\}?")
_MICRO = re.compile(r"(\d)\s?um\b")


def typeset(text: str) -> str:
    """``text`` with its powers raised (``W/cm^2`` → W/cm², ``sin^2`` → sin², ``10^-3`` → 10⁻³, ``x^{12}`` →
    x¹²) and micrometres written µm (``6 um`` → 6 µm)."""
    out = _POWER.sub(lambda m: m.group(1).translate(_SUPERSCRIPTS), str(text))
    return _MICRO.sub(r"\1 µm", out)
