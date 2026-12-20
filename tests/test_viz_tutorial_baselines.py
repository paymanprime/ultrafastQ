"""Its baselines are recorded and match.

The 27 baselines of the tutorials (``ultrafastq.viz.testing.TUTORIAL_BASELINES``): five contact sheets of the cards the
tutorials need (layer 0's pulses and engines, the new cards, the states as sources and a modelled element), four setups
of the composer's additions (run values, electrons, a state as the source, a modelled element) and eighteen views at the
notebooks' parameters (gap G7). Every stored PNG matches its SHA-256 in ``tests/data/viz/BASELINES.json``; where this
environment draws as the baselines' did, each is drawn again and compared under the paper figures' rule.
"""

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ultrafastq.viz import testing as T  # noqa: E402


def test_every_tutorial_baseline_is_recorded_and_unchanged():
    record = T.baseline_record().get("tutorials", {})
    assert set(record) == set(T.TUTORIAL_BASELINES), (sorted(set(T.TUTORIAL_BASELINES) - set(record)),
                                                   sorted(set(record) - set(T.TUTORIAL_BASELINES)))
    for name, entry in record.items():
        assert T.sha256((T.BASELINE_DIR / f"{name}.png").read_bytes()) == entry["sha256"], name
        assert entry["reason"] and entry["release"], name


def test_the_tutorial_baselines_have_their_sheets_setups_and_views():
    names = T.TUTORIAL_BASELINES
    assert len(names) == 27 and len(set(names)) == 27
    assert sum(n.startswith("tut_sheet_") for n in names) == 5
    assert sum(n.startswith("tut_setup_") for n in names) == 4
    assert len(T.TUTORIAL_VIEWS) == 18


@pytest.mark.parametrize("name", T.TUTORIAL_BASELINES)
def test_tutorial_baselines_match(name):
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    try:
        new = T.baseline_png(name)
    finally:
        plt.close("all")
    cmp = T.compare_png(T.BASELINE_DIR / f"{name}.png", new)
    assert cmp["status"] in ("identical", "same image"), (name, cmp)
