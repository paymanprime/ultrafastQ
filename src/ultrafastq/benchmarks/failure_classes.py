# SPDX-License-Identifier: MIT
"""The class of every failing check of the validation suite, and the capability status that follows
(``docs/capabilities.md``).

A check of the suite that fails does so for one reason, and the class says what the library does about it:

* ``cluster`` -- the computation it needs is a requested long run (``docs/long_runs/requested/specification.md``; the
  code exists, and the check is computed again from the run's results); the capability is listed as not verified until
  then.

No check of this release fails.  The two that failed in 3.2.0 compared runs of which one was not sound (a TD-CASSCF
run whose step was unstable, a TDDFT code's runs that failed their acceptance); the runs were repeated
(``docs/long_runs/2026-12-13_ladder_and_tddft_ground_states``), and the comparisons of the repeated runs are two checks
that pass and two limits of validity.  A comparison outside the documented domain of what it tests is not a check:
``benchmarks.limits`` names the limits of validity, the comparisons repeated at converged settings and the routes
that need data their authors hold.

``FAILURE_CLASSES`` maps every entry of ``validation.RECORD_KNOWN_FAILURES`` to (class, what it says, the action);
``UNCONVERGED_CLASSES`` the checks the certificate policy reports as unconverged.  ``tests/test_failure_classes.py``
holds the two tables to the suite: a new failure needs its class."""
from __future__ import annotations

from typing import Any

__all__ = ["CLASSES", "FAILURE_CLASSES", "UNCONVERGED_CLASSES", "classify", "class_counts", "capability_status"]

CLASSES = {
    "cluster": "needs a requested long run",
}

FAILURE_CLASSES: dict[tuple[str, str], tuple[str, str, str]] = {
}

UNCONVERGED_CLASSES: dict[tuple[str, str], tuple[str, str, str]] = {
}


def classify(record: str, check: str) -> dict[str, str]:
    """The class, the summary and the action of a recorded failure or unconverged check (KeyError if unclassified)."""
    key = (str(record), str(check))
    if key in FAILURE_CLASSES:
        c, what, action = FAILURE_CLASSES[key]
        return {"kind": "failure", "class": c, "meaning": CLASSES[c], "what": what, "action": action}
    c, what, action = UNCONVERGED_CLASSES[key]
    return {"kind": "unconverged", "class": c, "meaning": CLASSES[c], "what": what, "action": action}


def class_counts() -> dict[str, dict[str, int]]:
    """The number of recorded failures and unconverged checks per class."""
    out: dict[str, dict[str, int]] = {c: {"failures": 0, "unconverged": 0} for c in CLASSES}
    for c, _, _ in FAILURE_CLASSES.values():
        out[c]["failures"] += 1
    for c, _, _ in UNCONVERGED_CLASSES.values():
        out[c]["unconverged"] += 1
    return out


def capability_status() -> dict[str, Any]:
    """The failed and unconverged checks per class with their records, the limits of validity by kind, the comparisons
    with independent codes that need data their authors hold, and the counts: the content of docs/capabilities.md
    (``tools/gen_capabilities.py``)."""
    from .limits import KINDS, LIMITS, UNAVAILABLE
    by: dict[str, list[dict[str, str]]] = {c: [] for c in CLASSES}
    for (r, ch), (c, what, action) in sorted(FAILURE_CLASSES.items()):
        by[c].append({"record": r, "check": ch, "kind": "failure", "what": what, "action": action})
    for (r, ch), (c, what, action) in sorted(UNCONVERGED_CLASSES.items()):
        by[c].append({"record": r, "check": ch, "kind": "unconverged", "what": what, "action": action})
    limits: dict[str, list[dict[str, str]]] = {k: [] for k in KINDS}
    for (r, ch), (kind, what, documented) in sorted(LIMITS.items()):
        limits[kind].append({"record": r, "check": ch, "what": what, "documented": documented})
    unavailable = [{"record": r, "check": ch, "route": route, "why": why} for (r, ch), (route, why) in sorted(UNAVAILABLE.items())]
    return {"classes": CLASSES, "checks": by, "counts": class_counts(), "limit_kinds": dict(KINDS), "limits": limits,
            "unavailable": unavailable}
