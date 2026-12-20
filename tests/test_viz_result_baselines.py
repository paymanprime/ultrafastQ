"""The baselines of the mechanism views and of the result figures are recorded and match.

Every stored PNG matches its SHA-256 in ``tests/data/viz/BASELINES.json`` (a baseline replaced by hand fails), with
the release that wrote it and why. Where this environment draws as the baselines' did (the same matplotlib and
FreeType), the result views, the restyled plots and the animation strips are drawn again and compared under the
paper figures' rule; the ten explained presets, whose observables take up to a minute (h2plus-bsv's 3D TDSE
trajectory), are compared by ``tools/viz_baselines.py`` in the full check.
"""

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import ultrafastq.expdata  # noqa: E402,F401  (provides two result views)
from ultrafastq.viz import testing as T  # noqa: E402


def _record(section):
    return T.baseline_record().get(section, {})


@pytest.mark.parametrize("section,names", [("mechanisms", T.MECHANISM_BASELINES), ("results", T.RESULT_BASELINES)])
def test_every_baseline_is_recorded_and_unchanged(section, names):
    record = _record(section)
    assert set(record) == set(names), (sorted(set(names) - set(record)), sorted(set(record) - set(names)))
    for name, entry in record.items():
        data = (T.BASELINE_DIR / f"{name}.png").read_bytes()
        assert T.sha256(data) == entry["sha256"], name
        assert entry["reason"] and entry["release"], name


def test_the_result_baselines_are_complete():
    """34 result views (the visual layer's 32 and expdata's 2), 14 plots, 10 explained presets, 3 animation strips."""
    names = T.RESULT_BASELINES
    assert len(names) == 61 and len(set(names)) == 61
    assert sum(n.startswith("res_") for n in names) == 34
    assert sum(n.startswith("plot_") for n in names) == 14
    assert sum(n.startswith("explain_") for n in names) == 10
    assert sum(n.startswith("anim_") for n in names) == 3


FAST = [n for n in T.RESULT_BASELINES if not n.startswith("explain_")]


@pytest.mark.parametrize("name", FAST)
def test_result_baselines_match(name):
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    if name == "plot_buildup":
        pytest.importorskip("qutip")
    try:
        new = T.baseline_png(name)
    finally:
        plt.close("all")
    cmp = T.compare_png(T.BASELINE_DIR / f"{name}.png", new)
    assert cmp["status"] in ("identical", "same image"), (name, cmp)
