"""The budget of the mechanism views.

The physics of a view at its defaults (the library calls that build its scene, without drawing) takes under 100 ms
warm: the median of five calls, with a factor-3 margin for a slow machine. The first call in a fresh process
(numba compilation, per-process caches) is recorded in the registry as ``MechanismView.cold_ms`` and matches a measurement
within a factor of 3 (above a floor of 20 ms, below which the timer measures the machine). Options beyond the budget
are listed in ``MechanismView.slow_options`` and are never the defaults.
"""

import json
import subprocess
import sys

import pytest

import ultrafastq.benchmarks  # noqa: F401  (registers evidence_graph)
import ultrafastq.expdata  # noqa: F401  (registers inference_chain)
import ultrafastq.hierarchy  # noqa: F401  (registers hierarchy_graph)
from ultrafastq.viz.mechanisms.budget import BUDGET_MS, MARGIN, time_view
from ultrafastq.viz.mechanisms.registry import get_view
from ultrafastq.viz.testing import MECHANISM_BASELINES

VIEWS = [b[len("mech_"):] for b in MECHANISM_BASELINES]
FLOOR_MS = 20.0


@pytest.mark.parametrize("name", VIEWS)
def test_warm_physics_within_the_budget(name):
    if "qutip" in get_view(name).requires:
        pytest.importorskip("qutip")
    r = time_view(name, n=5)
    assert r["warm_ms"] < BUDGET_MS * MARGIN, (name, r)


def _first_call_ms() -> dict:
    """The first call of every view in a fresh process, in ms."""
    code = ("import json, ultrafastq, ultrafastq.hierarchy, ultrafastq.expdata, ultrafastq.benchmarks; "
            "from ultrafastq.viz.mechanisms import registry; "
            "registry._load(); from ultrafastq.viz.mechanisms.budget import time_view; "
            "from ultrafastq.viz.testing import MECHANISM_BASELINES as B; "
            "print(json.dumps({b[5:]: time_view(b[5:], n=1)['first_ms'] for b in B}))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_cold_costs_match_the_registry():
    """The first call is measured in two fresh processes and the faster one is kept: a busy machine can delay a single
    call several-fold (a 3.2 ms view once took 64.6 ms beside a validation run on the other core), which says nothing
    about the view."""
    runs = [_first_call_ms(), _first_call_ms()]
    first = {name: min(r[name] for r in runs) for name in runs[0]}
    off = {}
    for name in VIEWS:
        cold = get_view(name).cold_ms
        assert cold is not None and cold > 0, name
        a, b = max(first[name], FLOOR_MS), max(cold, FLOOR_MS)
        if not (1 / MARGIN <= a / b <= MARGIN):
            off[name] = (round(first[name], 1), cold)
    assert off == {}, f"measured against recorded first-call ms: {off}"


def test_slow_options_never_run_by_default():
    for name in VIEWS:
        view = get_view(name)
        defaults = {p.name: p.default for p in view.params}
        for option, seconds in view.slow_options.items():
            assert seconds * 1e3 > BUDGET_MS, (name, option)                       # beyond the budget
            settings = dict(item.split("=", 1) for item in option.split(", ") if "=" in item)
            if not settings:                                                       # an option named in words
                continue
            assert any(str(defaults.get(k)) != v.strip() for k, v in settings.items()), (name, option)
