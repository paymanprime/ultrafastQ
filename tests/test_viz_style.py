"""The visual language (ultrafastq.viz.style): every token in every theme, the role colours apart under simulated
colour-vision deficiencies, a second cue for every role, text contrast, the style context and its isolation from global
rcParams, and the wavelength colours."""

import importlib
import itertools

import pytest

pytest.importorskip("matplotlib")

from ultrafastq import viz  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402

S = importlib.import_module("ultrafastq.viz.style")

CVD_MIN = 15.0          # ΔE76 between field roles under simulation
PLAIN_MIN = 25.0        # ΔE76 between field roles without simulation


def test_every_token_exists_in_every_theme():
    assert set(S.TOKENS) == {"notebook", "paper", "dark"}
    for name, th in S.TOKENS.items():
        assert th.name == name
        assert set(th.tokens) == set(S.ROLES), name
        for role, hexc in th.tokens.items():
            assert len(hexc) == 7 and hexc.startswith("#"), (name, role, hexc)
            int(hexc[1:], 16)
        assert set(th.sizes) >= {"label", "name", "title", "small"}
        assert set(th.lines) >= {"outline", "beam", "halo", "arrow", "leader"}
        assert th.rc["svg.fonttype"] == "none" and th.rc["svg.hashsalt"] == "ultrafastq"
    assert S.TOKENS["notebook"].width_in == 6.4 and S.TOKENS["paper"].width_in == 3.4
    assert S.TOKENS["notebook"].unit_in == 0.9 and S.TOKENS["paper"].unit_in == 0.55
    assert (S.TOKENS["notebook"].sizes["label"], S.TOKENS["notebook"].sizes["name"],
            S.TOKENS["notebook"].sizes["title"]) == (8, 9, 10.5)
    assert (S.TOKENS["paper"].sizes["label"], S.TOKENS["paper"].sizes["name"], S.TOKENS["paper"].sizes["title"]) == \
        (7, 7.5, 8.5)
    # the light themes are the Okabe-Ito tokens
    assert S.TOKENS["notebook"].tokens["driver"] == "#D55E00" and S.TOKENS["notebook"].tokens["electron"] == "#0072B2"


@pytest.mark.parametrize("theme", ["notebook", "dark"])
@pytest.mark.parametrize("kind", [None, "protan", "deutan", "tritan"])
def test_role_colours_stay_apart_under_colour_blindness(theme, kind):
    tok = S.TOKENS[theme].tokens
    for a, b in itertools.combinations(S.FIELD_ROLES, 2):
        ca, cb = tok[a], tok[b]
        if kind is not None:
            ca, cb = T.simulate_cvd(ca, kind), T.simulate_cvd(cb, kind)
        d = T.delta_e76(T.rgb_to_lab(ca), T.rgb_to_lab(cb))
        assert d >= (PLAIN_MIN if kind is None else CVD_MIN), f"{theme}: {a} vs {b} under {kind}: ΔE76 = {d:.1f}"


def test_the_candidate_dark_values_fail_and_the_adjustment_is_lightness_only():
    """The candidate dark tokens put electron and optic 15 apart (10.5 under tritanopia); the shipped dark tokens
    move the six field roles in lightness only."""
    cand = S.CANDIDATE_DARK
    d = T.delta_e76(T.rgb_to_lab(cand["electron"]), T.rgb_to_lab(cand["optic"]))
    assert d < PLAIN_MIN
    for role in S.FIELD_ROLES:
        _, c0, h0 = S.lch_of(cand[role])
        _, c1, h1 = S.lch_of(S.TOKENS["dark"].tokens[role])
        assert abs((h1 - h0 + 180) % 360 - 180) < 4.0, role
        assert c1 <= c0 + 3.0, role


def test_colour_science_reference_values():
    assert T.rgb_to_lab("#FFFFFF") == pytest.approx([100.0, 0.0, 0.0], abs=0.02)
    assert T.rgb_to_lab("#000000") == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert T.rgb_to_lab("#FF0000") == pytest.approx([53.24, 80.09, 67.20], abs=0.05)
    for kind in ("protan", "deutan", "tritan"):
        assert T.simulate_cvd("#FFFFFF", kind) == "#FFFFFF"            # each matrix keeps white
        assert T.simulate_cvd("#000000", kind) == "#000000"
    # protanopia and deuteranopia confuse red with green; tritanopia keeps them apart
    red, green = "#D55E00", "#009E73"
    for kind, close in (("protan", True), ("deutan", True), ("tritan", False)):
        d = T.delta_e76(T.rgb_to_lab(T.simulate_cvd(red, kind)), T.rgb_to_lab(T.simulate_cvd(green, kind)))
        d0 = T.delta_e76(T.rgb_to_lab(red), T.rgb_to_lab(green))
        assert (d < 0.6 * d0) is close, (kind, d, d0)
    assert T.delta_e76([0, 0, 0], [3, 4, 0]) == 5.0


def test_every_role_has_a_second_cue():
    for role in S.ROLES:
        if role in S.NEUTRAL_ROLES:
            continue
        cue = S.STYLE_CUES[role]
        assert cue.describe, role
        assert cue.marker or cue.hatch or cue.icon or cue.linestyle or cue.word, role
    for role in ("good", "warning", "critical"):
        assert S.STYLE_CUES[role].icon and S.STYLE_CUES[role].word
    from ultrafastq.viz.scene import CARRIES
    for carries in CARRIES:                       # every beam role is drawn with its cue
        assert carries in S.STYLE_CUES
    beam_looks = {(S.STYLE_CUES[c].linestyle, S.STYLE_CUES[c].width, S.STYLE_CUES[c].marker) for c in CARRIES}
    assert len(beam_looks) == len(CARRIES)        # no two beam roles look alike without colour


@pytest.mark.parametrize("theme", ["notebook", "paper", "dark"])
def test_text_contrast(theme):
    tok = S.TOKENS[theme].tokens
    assert S.contrast_ratio(tok["ink"], tok["paper"]) >= 7.0
    assert S.contrast_ratio(tok["quiet"], tok["paper"]) >= 4.5


def test_style_restores_rc_and_tokens():
    import matplotlib as mpl
    with mpl.rc_context({"axes.grid": True, "figure.dpi": 90, "lines.linewidth": 3.3}):
        before = dict(mpl.rcParams)
        backend = mpl.get_backend()
        assert S.active_theme() is None
        with viz.style("paper") as th:
            assert th.name == "paper"
            assert mpl.rcParams["axes.grid"] is False          # the notebook's settings never reach a viz figure
            assert mpl.rcParams["figure.dpi"] == 100
            assert mpl.rcParams["svg.fonttype"] == "none"
            assert viz.tokens() == S.TOKENS["paper"].tokens
            with viz.style("dark"):
                assert viz.tokens()["paper"] == S.TOKENS["dark"].tokens["paper"]
                assert mpl.rcParams["figure.facecolor"] == S.TOKENS["dark"].tokens["paper"]
            assert S.active_theme().name == "paper"
            assert mpl.rcParams["figure.facecolor"] == S.TOKENS["paper"].tokens["paper"]
        assert dict(mpl.rcParams) == before
        assert S.active_theme() is None
        with pytest.raises(RuntimeError):
            with viz.style("dark"):
                raise RuntimeError("inside")
        assert dict(mpl.rcParams) == before
        assert S.active_theme() is None
        assert mpl.get_backend() == backend
    with pytest.raises(ValueError, match="notebook, paper, dark"):
        with viz.style("neon"):
            pass


@pytest.mark.parametrize("theme", ["notebook", "dark"])
def test_wavelength_colour_keeps_hue_and_orders_lightness(theme):
    tok = S.TOKENS[theme].tokens
    lo, hi = S.WAVELENGTH_LIGHTNESS["dark" if theme == "dark" else "light"]
    for role in S.FIELD_ROLES:
        _, _, h0 = S.lch_of(tok[role])
        lightness = []
        for nm in (400.0, 800.0, 1600.0, 3200.0):
            c = viz.wavelength_colour(nm, role, theme)
            L, C, h = S.lch_of(c)
            if C > 8:
                assert abs((h - h0 + 180) % 360 - 180) < 3.5, (role, nm, h, h0)
            lightness.append(L)
        assert all(a > b for a, b in zip(lightness, lightness[1:])), (role, lightness)
        assert lightness[0] == pytest.approx(lo, abs=1.0) and lightness[-1] == pytest.approx(hi, abs=1.0)
        assert viz.wavelength_colour(200.0, role, theme) == viz.wavelength_colour(400.0, role, theme)
        assert viz.wavelength_colour(9000.0, role, theme) == viz.wavelength_colour(3200.0, role, theme)
    with pytest.raises(ValueError):
        viz.wavelength_colour(0.0)


def test_colour_of_maps_carries_and_roles():
    tok = S.TOKENS["notebook"].tokens
    assert viz.colour_of("driver", "notebook") == tok["driver"]
    assert viz.colour_of("signal", "notebook") == tok["quiet"]
    assert viz.colour_of("optic", "notebook") == tok["optic"]
    with viz.style("dark"):
        assert viz.colour_of("harmonic") == S.TOKENS["dark"].tokens["harmonic"]
    with pytest.raises(ValueError, match="a beam carries one of"):
        viz.colour_of("plasma")
