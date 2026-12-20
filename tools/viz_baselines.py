"""Check or update the baseline images of the visual layer (tests/data/viz/*.png).

Usage:
    python tools/viz_baselines.py                                  # check: exit 1 and list what differs
    python tools/viz_baselines.py --update --reason "why"          # rewrite what differs; record why
    python tools/viz_baselines.py --only card_bsv_driver glyph_sheet_light
    python tools/viz_baselines.py --group setups                   # only the 23 baselines of the setups
    python tools/viz_baselines.py --group mechanisms               # only the 55 baselines of the mechanism views
    python tools/viz_baselines.py --group results                  # only the 61 baselines of the results
    python tools/viz_baselines.py --group tutorials                # only the 27 baselines of the tutorials
    python tools/viz_baselines.py --group readme                   # only the README's lead figure
    python tools/viz_baselines.py --update --force --only NAME --reason "why"   # record a change under the rule

It draws the 178 baselines: the eleven scenes of the cards and glyphs (``ultrafastq.viz.testing.BASELINES``), the 23 of
the setups (``SETUP_BASELINES``: eight contact sheets of cards, the ten preset drawings, two sheets of the fourteen
setup schematics and the three setups), the 55 of the mechanism views (``MECHANISM_BASELINES``: each mechanism view of
the catalogue at its defaults, ``mech_<view>``) and the 61 of the results (``RESULT_BASELINES``, the 34 result views at
their examples, ``res_<view>``, the two ``expdata`` provides drawn after importing it; the 14 restyled plots,
``plot_<name>``; the ten presets explained, ``explain_<preset>``, their observables computed as ``viz.explain`` computes
them, h2plus-bsv's 3D TDSE trajectory included; the strips of the three animations, ``anim_<name>``), the 27 of the
tutorials (``TUTORIAL_BASELINES``, five contact sheets of the cards the tutorials need, ``tut_sheet_<what>``, four
setups of the composer's additions, ``tut_setup_<what>``, and eighteen views at the notebooks' parameters,
``tut_<view>_<case>``) and the README's lead figure (``README_BASELINES``, ``docs/img/readme_explain.png``,
``viz.explain(Scenario.preset("argon-bsv"))`` at 200 dpi). A baseline that a gallery entry draws is drawn by the same
code (``viz.testing``'s examples are the gallery's). Each is compared with its PNG under the paper figures' rule (a
pixel changes when a channel moves by more than 0.1; an image differs when more than 0.1 % of its pixels change). It
also checks each stored PNG against its SHA-256 in ``tests/data/viz/BASELINES.json`` (under "baselines", "setups",
"mechanisms", "results", "tutorials" and "readme"), so that a baseline replaced by hand is caught, and the environment
the baselines were drawn in (matplotlib, FreeType). The presets are drawn here with ``Scenario.preset(name).draw``, and
the views a layer-4 package provides (``hierarchy_graph``, ``inference_chain``, ``evidence_graph``) after importing
that package: the visual layer itself imports none of them. ``evidence_graph`` draws the frozen suite
``tests/data/viz/evidence_suite.json`` (the record of its default claim), not the repository's, which every release
recomputes.

``--update`` refuses to run without ``--reason``. For each baseline it rewrites (or writes for the first time) it writes
a review sheet (old, new, difference) to ``build/viz_review/``, updates the baseline's entry in BASELINES.json (its
SHA-256, the release that changed it, why, and the fraction of pixels that changed: null for a first baseline) and
appends a line to ``tests/data/viz/CHANGES.md``. ``--force`` (with ``--only``) records a change that the 0.1 % rule
would let pass as the same image, so that a change made on purpose is recorded with its reason. Without ``--update`` it
changes nothing.
"""
import argparse
import datetime as _dt
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ultrafastq import __version__  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402

DATA = ROOT / "tests" / "data" / "viz"
REVIEW = ROOT / "build" / "viz_review"


def review_sheet(old: bytes, new: bytes) -> bytes:
    """Old, new and their difference side by side, as PNG."""
    from PIL import Image, ImageOps
    a = Image.open(io.BytesIO(old)).convert("RGB") if old else None
    b = Image.open(io.BytesIO(new)).convert("RGB")
    if a is None:
        a = Image.new("RGB", b.size, "white")
    w, h = max(a.width, b.width), max(a.height, b.height)
    pa, pb = Image.new("RGB", (w, h), "white"), Image.new("RGB", (w, h), "white")
    pa.paste(a, (0, 0))
    pb.paste(b, (0, 0))
    diff = np.abs(np.asarray(pa, float) - np.asarray(pb, float)).max(axis=-1)
    d = ImageOps.invert(Image.fromarray(np.clip(diff * 4, 0, 255).astype("uint8"))).convert("RGB")
    sheet = Image.new("RGB", (3 * w + 20, h), "white")
    for k, im in enumerate((pa, pb, d)):
        sheet.paste(im, (k * (w + 10), 0))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


def baseline_png(name: str) -> bytes:
    """A baseline drawn now (a preset through ``Scenario.preset(name).draw()``)."""
    if name in T.README_BASELINES:
        return T.readme_png()
    if name in T.PRESET_BASELINES:
        import matplotlib.pyplot as plt

        from ultrafastq.scenario import Scenario
        fig = Scenario.preset(T.PRESET_BASELINES[name]).draw().figure
        try:
            return T.preset_png(fig)
        finally:
            plt.close(fig)
    if name in T.MECHANISM_BASELINES:
        import importlib

        from ultrafastq.viz.mechanisms.registry import CATALOGUE
        importlib.import_module(CATALOGUE[name[len("mech_"):]][2])          # the view's provider
    if name in T.EXPLAIN_BASELINES:
        return explain_png(name)
    if name.startswith("res_") and name[len("res_"):] in T.PROVIDED_RESULTS:
        import importlib
        importlib.import_module(T.PROVIDED_RESULTS[name[len("res_"):]])      # the view's provider
    return T.baseline_png(name)


def explain_png(name: str) -> bytes:
    """An explained preset (``viz.explain(Scenario.preset(p))``) at 100 dpi."""
    from ultrafastq import viz
    from ultrafastq.scenario import Scenario
    from ultrafastq.viz.render import figure_png
    return figure_png(viz.explain(Scenario.preset(T.EXPLAIN_BASELINES[name])), dpi=100)


def image_path(name: str) -> Path:
    """Where a baseline's image is stored: the README's lead figure in docs/img, every other in tests/data/viz."""
    return T.README_IMAGE if name in T.README_BASELINES else DATA / f"{name}.png"


def section(name: str) -> str:
    """The section of BASELINES.json that records a baseline."""
    if name in T.README_BASELINES:
        return "readme"
    if name in T.BASELINES:
        return "baselines"
    if name in T.RESULT_BASELINES:
        return "results"
    if name in T.TUTORIAL_BASELINES:
        return "tutorials"
    return "mechanisms" if name in T.MECHANISM_BASELINES else "setups"


#: The groups of baselines, by their section of tests/data/viz/BASELINES.json, and the table of viz.testing that holds
#: each.
GROUPS = {"baselines": "BASELINES", "setups": "SETUP_BASELINES", "mechanisms": "MECHANISM_BASELINES",
          "results": "RESULT_BASELINES", "tutorials": "TUTORIAL_BASELINES", "readme": "README_BASELINES"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--update", action="store_true", help="rewrite the baselines that differ (needs --reason)")
    ap.add_argument("--reason", default=None, help="why the baselines change (recorded in BASELINES.json)")
    ap.add_argument("--only", nargs="+", default=None, help="only these baselines")
    ap.add_argument("--release", default=__version__, help="the release that changes them (default: the package's)")
    ap.add_argument("--group", choices=tuple(GROUPS), default=None,
                    help="only the baselines of this group (the sections of BASELINES.json)")
    ap.add_argument("--force", action="store_true",
                    help="with --update and --only: rewrite those baselines whose pixels changed at all, the changes "
                         "under the 0.1 %% rule included (a change made on purpose is recorded with its reason)")
    args = ap.parse_args(argv)
    if args.update and not (args.reason and args.reason.strip()):
        ap.error("--update needs --reason: say why the baselines change")
    if args.force and not (args.update and args.only):
        ap.error("--force rewrites the baselines named by --only, with --update and its --reason")
    every = (list(T.BASELINES) + list(T.SETUP_BASELINES) + list(T.MECHANISM_BASELINES) + list(T.RESULT_BASELINES)
             + list(T.TUTORIAL_BASELINES) + list(T.README_BASELINES))
    if args.only:
        names = list(args.only)
    elif args.group is not None:
        names = list(getattr(T, GROUPS[args.group]))
    else:
        names = every
    unknown = [n for n in names if n not in every]
    if unknown:
        ap.error(f"unknown baselines: {', '.join(unknown)}; they are {', '.join(every)}")
    record = T.baseline_record(DATA)
    env = T.baseline_environment()
    skip = (T.pixel_comparison_skip_reason(record)
            if any(record.get(k) for k in ("baselines", "setups", "mechanisms", "results", "tutorials", "readme"))
            else None)
    if skip and not args.update:
        print(f"note: {skip}; the comparison may report differences that are the environment's")
    bad = []
    changed = []
    for name in names:
        path = image_path(name)
        new = baseline_png(name)
        old = path.read_bytes() if path.is_file() else b""
        entry = record.get(section(name), {}).get(name)
        if not old:
            status, frac = "missing", None                       # a first baseline: nothing to compare with
        else:
            cmp = T.compare_png(old, new)
            status, frac = cmp["status"], cmp["pixels_changed"]
            if entry is not None and entry.get("sha256") != T.sha256(old):
                status = "differs from its record (replaced by hand?)"
            elif entry is None:
                status = "not in BASELINES.json" if status != "differs" else status
        ok = status in ("identical", "same image") and not (args.force and status == "same image" and frac)
        print(f"{name:28s} {status:44s} " + ("     new" if frac is None else f"{100 * frac:8.4f} % changed"))
        if not ok:
            bad.append(name)
            changed.append((name, old, new, frac))
    if not args.update:
        if bad:
            print(f"{len(bad)} of {len(names)} baselines differ: {', '.join(bad)}")
            return 1
        print(f"all {len(names)} baselines match")
        return 0
    if not changed:
        print("nothing to update")
        return 0
    REVIEW.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    record["environment"] = env
    record.setdefault("baselines", {})
    record.setdefault("setups", {})
    record.setdefault("mechanisms", {})
    record.setdefault("results", {})
    record.setdefault("tutorials", {})
    today = _dt.date.today().isoformat()
    lines = []
    record.setdefault("readme", {})
    for name, old, new, frac in changed:
        (REVIEW / f"{name}.png").write_bytes(review_sheet(old, new))
        image_path(name).write_bytes(new)
        record[section(name)][name] = {"sha256": T.sha256(new), "release": args.release,
                                       "reason": args.reason.strip(),
                                       "pixels_changed": None if frac is None else round(frac, 6)}
        lines.append(f"| {today} | {name} | {'new' if frac is None else f'{100 * frac:.4f} %'} | {args.reason.strip()} |")
    for key, order in (("baselines", T.BASELINES), ("setups", T.SETUP_BASELINES), ("mechanisms", T.MECHANISM_BASELINES),
                       ("results", T.RESULT_BASELINES), ("tutorials", T.TUTORIAL_BASELINES),
                       ("readme", T.README_BASELINES)):
        record[key] = dict(sorted(record[key].items(), key=lambda kv, o=order: o.index(kv[0]) if kv[0] in o else 99))
    (DATA / "BASELINES.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    changes = DATA / "CHANGES.md"
    if not changes.is_file():
        changes.write_text("# Changes of the visual baselines\n\nEvery rewrite of a baseline, written by "
                           "`tools/viz_baselines.py --update --reason`.\n\n| Date | Baseline | Pixels changed | Reason |\n"
                           "| --- | --- | --- | --- |\n", encoding="utf-8")
    with changes.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"updated {len(changed)} baselines; review sheets in {REVIEW.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
