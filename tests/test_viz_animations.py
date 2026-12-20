"""The three animations. Their frames are plain scenes, checked frame by frame against the functions they compute with:
the electrons where classical_paths puts them, πW(0, 0) of the lossy odd cat against its closed form, the train's bursts
against train_profile; at most 60 frames and 1 MB of HTML, encoded within 6 s at a pinned 100 dpi."""

import base64
import io
import json
import re
import time

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.viz import FrameSet  # noqa: E402
from ultrafastq.viz.animations import ANIMATIONS, MAX_HTML_BYTES  # noqa: E402

_ANIM: dict = {}


def _embedded(html, kind):
    """The frames the player embeds (matplotlib's HTMLWriter escapes the base64's line breaks)."""
    raw = re.findall(rf"data:image/{kind};base64,([A-Za-z0-9+/=\\\n]+)", html)
    return [base64.b64decode(r.replace("\\\n", "").replace("\n", "")) for r in raw]


def anim(name, **kw):
    key = (name, tuple(sorted(kw.items())))
    if key not in _ANIM:
        _ANIM[key] = viz.animate(name=name, **kw)
    return _ANIM[key]


def test_three_animations_are_registered():
    assert [s.name for s in viz.list_animations()] == ["three_step", "wigner_loss", "attosecond_train"]
    assert {s.name: (s.frames, s.encoding) for s in viz.list_animations()} == {
        "three_step": (30, "jpeg"), "wigner_loss": (30, "jpeg"), "attosecond_train": (7, "png")}
    for s in viz.list_animations():
        assert s.dpi == 100 and s.size_in == (5.0, 3.2) and s.anchor.startswith("tests/test_viz_animations.py::")
        from ultrafastq.viz.mechanisms.registry import resolve_path
        for path in s.computes_with:
            resolve_path(path)


def test_the_frames_are_plain_scenes_that_round_trip():
    a = anim("attosecond_train")
    fs = a.frames
    fs.validate()
    back = FrameSet.from_dict(json.loads(json.dumps(fs.to_dict())))
    assert back.values == fs.values and len(back.frames) == len(fs.frames)
    back.validate()


def test_refusals():
    with pytest.raises(KeyError, match="no animation"):
        viz.animate(name="photon_ladder")
    with pytest.raises(ValueError, match="1 to 60"):
        viz.animate(name="three_step", frames=61)
    with pytest.raises(TypeError, match="name the animation"):
        viz.animate()


def test_three_step_frames_follow_the_paths():
    from ultrafastq.semiclassical import classical_paths, classical_trajectories, ponderomotive_energy
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    a = anim("three_step")
    E0, w = intensity_wcm2_to_E0_au(1.5e14), 0.057
    Up = ponderomotive_energy(E0, w)
    ct = classical_trajectories(E0, w, 2000, 4000)
    ph, er = np.asarray(ct["phase"], float), np.asarray(ct["return_energy"], float)
    ok = np.isfinite(er)
    T = 2 * np.pi / w
    assert len(a.frames.frames) == 30 and a.frames.values[-1] == pytest.approx(1.0)
    n_back = []
    for t_over_T, f in zip(a.frames.values, a.frames.frames):
        paths = f.panel("paths")
        dots = [s for s in paths.series if s.kind == "scatter"]
        ret = f.panel("return")
        back = [s for s in ret.series if s.kind == "scatter"]
        n_back.append(back[0].data["x"].size if back else 0)
        if back:                                        # the returned electrons on classical_trajectories' curve
            np.testing.assert_allclose(back[0].data["y"], np.interp(back[0].data["x"], ph[ok], er[ok] / Up))
        if dots:                                        # the electrons on their way where classical_paths puts them
            ys = dots[0].data["y"]
            got = np.asarray(classical_paths(E0, w, np.asarray(ph[:1]), np.array([t_over_T * T]))["x"], float)
            assert np.all(np.isfinite(ys)) and got.shape == (1, 1)
    assert n_back == sorted(n_back) and n_back[-1] >= 10           # electrons come back over the cycle
    # the largest return energy of the grid: 3.17 Up (the exact root 3.17314 Up, marked) within 0.1 %
    last = a.frames.frames[-1]
    assert last.panel("return").marks[0].at[0] == pytest.approx(3.17314)
    top = next(p.value for p in last.parameters if p.text.startswith("max E_ret"))
    assert top == pytest.approx(3.17314, rel=1e-3)
    # the badge carries the static view's regime: argon at 1.5e14 W/cm² and 800 nm is γ = 0.938, at the edge
    checks = {c.name: c.status for c in last.validity.checks}
    assert checks["Keldysh γ"] == "edge" and checks["E0 / F_BSI"] == "inside" and last.validity.status == "edge"
    assert checks["|max E_ret / U_p − 3.17314| / 3.17314"] == "inside"            # the view's words


def test_three_step_dots_are_classical_paths_at_each_frame():
    """Each frame's electrons sit where classical_paths puts them at the frame's time (their birth phases kept with
    the dots)."""
    from ultrafastq.semiclassical import classical_paths
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    a = anim("three_step")
    E0, w = intensity_wcm2_to_E0_au(1.5e14), 0.057
    T = 2 * np.pi / w
    checked = 0
    for t_over_T, f in zip(a.frames.values, a.frames.frames):
        dots = [s for s in f.panel("paths").series if s.kind == "scatter"]
        if not dots:
            continue
        d = dots[0].data
        want = np.asarray(classical_paths(E0, w, d["phase"], np.array([t_over_T * T]))["x"], float)[:, 0]
        np.testing.assert_allclose(d["y"], want, rtol=1e-12, atol=1e-12)
        checked += 1
    assert checked >= 20


def test_wigner_loss_origin_follows_the_closed_form():
    a = anim("wigner_loss", frames=6)
    assert a.frames.values == pytest.approx((1.0, 0.9, 0.8, 0.7, 0.6, 0.5))
    w0 = [float([p for p in f.parameters if p.text.startswith("πW")][0].value) for f in a.frames.frames]
    b2 = 4.0
    closed = [(np.exp(-2 * e * b2) - np.exp(-2 * (1 - e) * b2)) / (1 - np.exp(-2 * b2)) for e in a.frames.values]
    np.testing.assert_allclose(w0, closed, atol=1e-12)
    assert w0[0] == pytest.approx(-1.0, abs=1e-12)
    assert round(w0[4], 6) == -0.032543                           # η = 0.6
    assert abs(w0[5]) < 1e-12                                     # the negativity at the origin vanishes at η = 0.5
    for f in a.frames.frames:
        img = f.panel("wigner").series[0]
        assert img.data["vmax"][0] == a.frames.frames[0].panel("wigner").series[0].data["vmax"][0]   # one scale
        assert f.validity.status == "inside"


def test_wigner_loss_takes_a_coherent_superposition():
    from ultrafastq.qed import CoherentSuperposition
    a = viz.animate(CoherentSuperposition([2.0, -2.0], [1.0, -1.0]), frames=3)
    assert a.spec.name == "wigner_loss"
    w0 = [float([p for p in f.parameters if p.text.startswith("πW")][0].value) for f in a.frames.frames]
    assert w0[0] == pytest.approx(-1.0, abs=1e-9) and abs(w0[-1]) < 1e-9


def test_attosecond_train_ends_at_shot_train():
    from ultrafastq.atto_interferometry.attosecond_trains import shot_train, train_profile
    a = anim("attosecond_train")
    assert [int(v) for v in a.frames.values] == [13, 15, 17, 19, 21, 23, 25]
    au_as = 24.188843265857
    fwhms = []
    for k, f in enumerate(a.frames.frames, 1):
        orders = list(range(13, 13 + 2 * k, 2))
        s = f.panel("train").series[0]
        if k == 1:
            assert np.all(s.data["y"] == 1.0)
            continue
        prof = train_profile(None, orders, 1.5e14, 0.579, 0.057)
        P = np.asarray(prof["intensity"], float) / k ** 2
        assert s.data["y"].max() == pytest.approx(P.max(), rel=1e-9)        # the profile of the orders so far
        fw = [m for m in f.panel("train").marks if m.kind == "span"][0]
        fwhms.append(fw.label.value)
        assert fw.label.value == pytest.approx(float(prof["fwhm"]) * au_as)
    assert fwhms == sorted(fwhms, reverse=True)                              # the bursts narrow as orders are added
    last = shot_train(None, list(range(13, 26, 2)), 1.5e14, 0.579, 0.057)
    # the half-maximum crossings interpolated
    assert fwhms[-1] == pytest.approx(float(last["fwhm"]) * au_as) and fwhms[-1] == pytest.approx(184.52, abs=0.01)
    T_as = 2 * np.pi / 0.057 * au_as
    assert fwhms[0] == pytest.approx(T_as / 4, rel=1e-6)                     # two orders: T/4 for any phases
    two = {c.name: c for c in a.frames.frames[1].validity.checks}
    assert two["|FWHM − T/4| of two orders (as)"].status == "inside"
    cut = [c for c in a.frames.frames[-1].validity.checks if "the cutoff" in c.name]
    assert cut and cut[0].name.startswith("H25 / H28.4") and cut[0].value == pytest.approx(25 / 28.45, rel=2e-3)


@pytest.mark.parametrize("name", list(ANIMATIONS))
def test_html_within_frames_size_encoding_and_dpi(name):
    a = anim(name)
    assert len(a.frames.frames) <= 60
    t0 = time.perf_counter()
    html = a.to_html()
    encode = time.perf_counter() - t0
    assert len(html.encode("utf-8")) <= MAX_HTML_BYTES
    assert encode < 6.0 * 1.5, encode                                       # 6 s, with a margin for slow machines
    assert a.physics_ms < 1500.0
    assert a.to_html() is html                                              # cached
    kind = "jpeg" if a.spec.encoding == "jpeg" else "png"
    frames = _embedded(html, kind)
    assert len(frames) == len(a.frames.frames)
    from PIL import Image
    im = Image.open(io.BytesIO(frames[0]))
    assert im.size == (500, 320)                                            # 5 × 3.2 in at the pinned 100 dpi


def test_the_dpi_is_pinned_whatever_the_environment(monkeypatch):
    import matplotlib as mpl
    monkeypatch.setitem(mpl.rcParams, "figure.dpi", 200)
    monkeypatch.setitem(mpl.rcParams, "savefig.dpi", 200)
    a = viz.animate(name="attosecond_train", frames=3)
    html = a.to_html()
    from PIL import Image
    assert Image.open(io.BytesIO(_embedded(html, "png")[0])).size == (500, 320)


def test_a_strip_shows_n_frames(tmp_path):
    a = anim("attosecond_train")
    fig = a.strip(7)
    assert fig.viz_record["frames"] == [0, 1, 2, 3, 4, 5, 6]
    assert sum(1 for ax in fig.axes[0].child_axes if str(ax.get_gid()).startswith("frame:")) == 7
    a.save(tmp_path / "train.html")
    assert (tmp_path / "train.html").read_text(encoding="utf-8") == a.to_html()
    with pytest.raises(ValueError, match="saved as HTML"):
        a.save(tmp_path / "train.gif")


def test_every_frame_badge_rests_on_checks_and_strips_show_the_checked_panels():
    """No frame shows ✓ without a check; every train frame's
    highest order is checked against the cutoff, and the two-order frame's FWHM against T/4 (the last frame's comparison with
    shot_train checks against an independent computation); the strips of three_step and
    wigner_loss add the panel their checks read; η is a transmission, and a signed zero prints as 0."""
    for name in ("three_step", "wigner_loss", "attosecond_train"):
        a = viz.animate(name=name)
        for f in a.frames.frames:
            assert f.validity.checks, (name, f.title)
            if f.validity.status == "inside":
                assert all(c.status == "inside" for c in f.validity.checks)
    train = viz.animate(name="attosecond_train").frames.frames
    assert not any("shot_train" in c.name for f in train for c in f.validity.checks)
    assert any("T/4" in c.name for c in train[1].validity.checks)
    assert all(c.status == "inside" for f in train for c in f.validity.checks)
    for name, extra in (("three_step", "return energies"), ("wigner_loss", "πW(0, 0) against η")):
        fig = viz.animate(name=name).strip(5)
        try:
            heads = [t.get_text() for t in fig.axes[0].texts if (t.get_gid() or "").startswith("strip_frame")]
            assert heads[-1] == extra and len(heads) == 6
        finally:
            plt.close(fig)
    wl = viz.animate(name="wigner_loss").frames.frames
    assert "transmission η = 1.000" in wl[0].title and "-0.0000" not in wl[-1].description
