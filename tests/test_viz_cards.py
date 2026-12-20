"""The cards (ultrafastq.viz.cards): every number a card prints equals its object's attribute or its named call's
result; set and default follow the class signature; each inset equals its library call array for array; the anchors of
the cards hold; and the five cards match their baselines."""

import math

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from ultrafastq import viz  # noqa: E402
from ultrafastq.drivers import BSVDriver, CoherentDriver  # noqa: E402
from ultrafastq.measure import Spectrometer  # noqa: E402
from ultrafastq.media import GasJet  # noqa: E402
from ultrafastq.states import GaussianState  # noqa: E402
from ultrafastq.utils import HARTREE_EV, E0_au_to_intensity_wcm2  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402
from ultrafastq.viz.adapters import scene_of  # noqa: E402
from ultrafastq.viz.cards import FieldSpec, comb_input, g2_of, intensity_law  # noqa: E402

SEEDS = range(12)


def table(scene):
    """The card's labels by printed name: {name: label}."""
    out = {}
    for lab in scene.labels():
        name = lab.text.partition(" = ")[0]
        out[name] = lab
    return out


def notes(scene):
    return [lab.text for lab in scene.labels() if lab.role == "note"]


# ---------------------------------------------------------------------------------------------------------------------
# labels against the object
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_card_labels_equal_their_attributes(seed):
    rng = np.random.default_rng(seed)
    # CoherentDriver: its name
    name = "".join(rng.choice(list("abcdefgh "), size=int(rng.integers(1, 12)))).strip() or "c"
    t = table(scene_of(CoherentDriver(name=name)))
    assert t["name"].value == name and t["name"].source == "CoherentDriver.name"
    # BSVDriver: M over 1 to 50, its statistics
    M = float(rng.integers(1, 51)) if seed % 3 else float(np.round(rng.uniform(1, 50), 2))
    stats = ["degenerate", "twin_beam"][seed % 2]
    t = table(scene_of(BSVDriver(n_modes=M, statistics=stats)))
    assert t["M"].value == M and t["M"].source == "BSVDriver.n_modes"
    assert t["statistics"].value == stats
    # GasJet: Ip in eV, the three switches
    Ip = float(rng.uniform(0.3, 1.0))
    jet = GasJet(Ip=Ip, depletion=bool(seed % 2), excursion_max=None if seed % 3 else 1.5)
    t = table(scene_of(jet))
    assert t["Ip"].value == Ip * HARTREE_EV and t["Ip"].unit == "eV"
    assert t["Ip"].text == f"Ip = {format(Ip * HARTREE_EV, '.4g')} eV"
    assert t["rate_model"].value == "adk" and t["depletion"].value == str(bool(seed % 2))
    assert t["excursion_max"].value == (None if seed % 3 else 1.5)
    assert t["excursion_max"].text == ("excursion_max = not set" if seed % 3 else "excursion_max = 1.5")
    # Spectrometer: sigma over 0.02 to 0.5, the filter on and off
    sigma = float(rng.uniform(0.02, 0.5))
    on = seed % 2 == 0
    sp = Spectrometer(resolution_sigma=sigma, filter_center=1.0 if on else None, filter_width=0.7 if on else None)
    t = table(scene_of(sp))
    assert t["resolution_sigma"].value == sigma
    assert t["filter_center"].text == ("filter_center = 1" if on else "filter_center = no filter")
    # GaussianState: a random physical covariance (det >= 1/4) and mean
    r, th, nu = rng.uniform(0, 1.5), rng.uniform(0, math.pi), rng.uniform(1.0, 3.0)
    c, s = math.cos(th), math.sin(th)
    Rm = np.array([[c, -s], [s, c]])
    cov = Rm @ np.diag([0.5 * nu * math.exp(-2 * r), 0.5 * nu * math.exp(2 * r)]) @ Rm.T
    mean = rng.normal(size=2)
    st = GaussianState(mean=mean, cov=cov)
    assert np.linalg.det(cov) >= 0.25 * (1 - 1e-12)
    t = table(scene_of(st))
    assert t["mean (⟨x⟩, ⟨p⟩)"].value == tuple(mean.tolist())
    assert t["⟨n⟩"].value == st.mean_photon_number and t["purity"].value == st.purity
    lam = np.linalg.eigh(cov)[0]
    assert t["squeezing"].value == pytest.approx(-10 * math.log10(lam[0] / 0.5), rel=1e-12)
    assert t["antisqueezing"].value == pytest.approx(10 * math.log10(lam[1] / 0.5), rel=1e-12)
    assert not notes(scene_of(st))                      # a physical state: no warning


def test_set_and_default_follow_the_signature():
    prov = {k: v.provenance for k, v in table(scene_of(GasJet())).items() if v.role == "param"}
    assert prov == {"Ip": "default", "rate_model": "default", "depletion": "default", "excursion_max": "default"}
    t = table(scene_of(GasJet(Ip=0.579, depletion=False)))
    assert t["Ip"].provenance == "set" and t["depletion"].provenance == "set" and t["rate_model"].provenance == "default"
    assert table(scene_of(GasJet(Ip=0.5)))["Ip"].provenance == "default"      # equal to the default: default
    assert table(scene_of(GaussianState()))["mean (⟨x⟩, ⟨p⟩)"].provenance == "default"   # a factory default
    assert table(scene_of(GaussianState(mean=np.array([1.0, 0.0]))))["mean (⟨x⟩, ⟨p⟩)"].provenance == "set"
    assert table(scene_of(BSVDriver(n_modes=2)))["M"].provenance == "set"
    assert table(scene_of(BSVDriver()))["statistics"].provenance == "default"
    for lab in scene_of(GasJet(Ip=0.6)).labels():                               # sources name class and attribute
        if lab.provenance in ("set", "default"):
            assert lab.source.startswith("GasJet.")


def test_card_reads_attributes_and_never_calls_them():
    with pytest.raises(TypeError, match="never calls them"):
        viz.card_scene(CoherentDriver(), glyph="laser_pulse", fields=["amplitude_distribution"])
    with pytest.raises(AttributeError, match="wavelength"):
        viz.card_scene(CoherentDriver(), glyph="laser_pulse", fields=["wavelength"])
    s = viz.card_scene(GasJet(Ip=0.579), glyph="gas_jet", fields=[FieldSpec("Ip", label="Ip", fmt=".3f")])
    assert table(s)["Ip"].text == "Ip = 0.579"


def test_driver_cards_claim_nothing_the_driver_does_not_hold():
    for obj in (CoherentDriver(), BSVDriver(n_modes=2)):
        s = scene_of(obj)
        cls = type(obj).__name__
        for lab in s.labels():
            if lab.role == "param":
                assert lab.source.startswith(cls + "."), lab
        assert any("set at run time" in n for n in notes(s))
        texts = " ".join(lab.text for lab in s.labels() if lab.role == "param")
        for word in ("nm", "W/cm", "cycles ="):
            assert word not in texts


# ---------------------------------------------------------------------------------------------------------------------
# insets against the library
# ---------------------------------------------------------------------------------------------------------------------

def test_insets_equal_their_library_calls():
    drv = CoherentDriver()
    ins = scene_of(drv).elements[0].inset
    x, y = intensity_law(*drv.amplitude_distribution(1.0))
    assert np.array_equal(ins.data["x"], x) and np.array_equal(ins.data["y"], y)
    assert len(ins.data["x"]) <= 400
    E, P = drv.amplitude_distribution(1.0)                     # the transformation itself, checked once
    m = np.trapezoid(E**2 * P, E)
    assert np.allclose(x, (E**2 / m)[::2]) and np.allclose(y, (P * m / (2 * E))[::2])

    bsv = BSVDriver(n_modes=2)
    ins = scene_of(bsv).elements[0].inset
    x, y = intensity_law(*bsv.amplitude_distribution(1.0), x_max=6.0)
    assert np.array_equal(ins.data["x"], x) and np.array_equal(ins.data["y"], y)
    assert ins.data["x"].max() <= 6.0 and len(x) <= 400
    xc, yc = intensity_law(*CoherentDriver().amplitude_distribution(1.0))
    assert np.array_equal(ins.references["coherent"], np.vstack([xc, yc]))

    from ultrafastq.semiclassical import adk_rate_absolute
    from ultrafastq.semiclassical.sfa import adk_rate_cycle_averaged_continued
    from ultrafastq.strong_field.ionization_rates import instantaneous_rate
    E = np.linspace(0.01, 0.15, 200)
    jet = GasJet(Ip=0.579)
    ins = scene_of(jet).elements[0].inset
    assert np.array_equal(ins.data["x"], E) and np.array_equal(ins.data["y"], adk_rate_absolute(E, 0.579))
    assert ins.source == "semiclassical.adk_rate_absolute(E, Ip)"
    assert np.allclose([E0_au_to_intensity_wcm2(v) for v in ins.data["top_x"]], [1e13, 1e14, 5e14], rtol=1e-12)
    ins = scene_of(GasJet(Ip=0.579, rate_model="adk_cycle")).elements[0].inset
    assert np.array_equal(ins.data["y"], adk_rate_cycle_averaged_continued(E**2, 0.579))
    ins = scene_of(GasJet(Ip=0.5, rate_model="exact_static")).elements[0].inset
    assert np.array_equal(ins.data["y"], [instantaneous_rate(np.array([e]), ionization_potential=0.5,
                                                             model="exact_static")[0] for e in E])

    sp = Spectrometer(resolution_sigma=0.2, filter_center=0.5, filter_width=1.0)
    ins = scene_of(sp).elements[0].inset
    f, comb = comb_input(0.5, 0.2)
    assert np.array_equal(ins.data["x"], f) and np.array_equal(ins.data["y"], sp.apply(f, comb))

    st = GaussianState.squeezed_vacuum(0.7, 0.3).displaced(0.5 + 0.2j)
    ins = scene_of(st).elements[0].inset
    lam, vec = np.linalg.eigh(st.cov)
    assert ins.data["width"][0] / 2 == pytest.approx(math.sqrt(lam[1]), rel=1e-14)
    assert ins.data["height"][0] / 2 == pytest.approx(math.sqrt(lam[0]), rel=1e-14)
    assert np.array_equal(ins.data["center"][0], st.mean)
    ang = math.radians(ins.data["angle"][0])
    assert abs(abs(np.dot([math.cos(ang), math.sin(ang)], vec[:, 1])) - 1.0) < 1e-12
    assert np.allclose(np.hypot(*ins.references["vacuum"]), 1 / math.sqrt(2))


def test_wigner_inset_equals_the_state_s_wigner_function():
    st = GaussianState.squeezed_vacuum(0.4)
    ins = scene_of(st, wigner=True).elements[0].inset
    assert ins.kind == "image" and ins.data["z"].shape == (121, 121)
    assert np.array_equal(ins.data["z"], st.wigner(ins.data["x"], ins.data["y"]))
    viz.draw(st, wigner=True)


# ---------------------------------------------------------------------------------------------------------------------
# anchors
# ---------------------------------------------------------------------------------------------------------------------

def test_card_anchors():
    g2 = table(scene_of(CoherentDriver()))["g⁽²⁾"]
    assert abs(g2.value - 1.0) < 2e-4 and g2.text == "g⁽²⁾ = 1.000"          # the library's regularized delta
    assert g2.source == "CoherentDriver.amplitude_distribution(1.0)" and g2.provenance == "computed"
    assert table(scene_of(BSVDriver(n_modes=1)))["g⁽²⁾"].value == pytest.approx(3.0, rel=0.01)
    assert table(scene_of(BSVDriver(n_modes=2)))["g⁽²⁾"].value == pytest.approx(2.0, rel=0.01)
    for M in (1, 2, 5, 20):                                   # g2 = 1 + 2/M, the bright limit
        E, P = BSVDriver(n_modes=M).amplitude_distribution(1.0)
        assert g2_of(E, P) == pytest.approx(1 + 2 / M, rel=0.01)
    for model, ip in (("adk", 0.579), ("adk_cycle", 0.9), ("exact_static", 0.5), ("ppt_exact", 0.5)):
        y = scene_of(GasJet(Ip=ip, rate_model=model)).elements[0].inset.data["y"]
        assert np.all(np.diff(y) > 0), model                  # the rate rises with the field
    for sigma in (0.02, 0.1, 0.5):
        sp = Spectrometer(resolution_sigma=sigma)
        f, comb = comb_input(0.0, sigma)
        out = scene_of(sp).elements[0].inset.data["y"]
        assert abs(out.sum() - comb.sum()) <= 1e-12 * comb.sum()   # a normalized kernel inside the grid
    t = table(scene_of(GaussianState()))
    assert t["squeezing"].value == 0.0 and t["antisqueezing"].value == 0.0 and t["purity"].value == 1.0


def test_cards_say_what_they_cannot_draw():
    s = scene_of(GasJet(Ip=0.579, rate_model="exact_static"))
    assert s.elements[0].inset is None
    assert any("hydrogen" in n and "refuses to run" in n for n in notes(s))
    with pytest.raises(ValueError):                           # the medium itself refuses, as the note says
        GasJet(Ip=0.579, rate_model="exact_static").response(0.05, 0.057, n_cycles=2)
    assert any("ω" in n for n in notes(scene_of(GasJet(rate_model="ppt_exact"))))
    assert any("filter inactive" in n for n in notes(scene_of(Spectrometer(filter_center=1.0))))
    bad = GaussianState(cov=np.diag([0.1, 0.5]))
    assert any("uncertainty principle" in n for n in notes(scene_of(bad)))


def test_cards_validate_and_draw():
    for obj in (CoherentDriver(), BSVDriver(n_modes=2), GasJet(Ip=0.579), Spectrometer(), GaussianState()):
        s = scene_of(obj)
        s.validate()
        assert s.layout == "card" and s.title == type(obj).__name__ and s.description
        ax = viz.draw(obj)
        assert ax.figure.get_figwidth() == pytest.approx(6.4, abs=0.05)     # 6.4 in wide in the notebook theme
        assert T.label_overlaps(ax) == [] and T.text_outside(ax) == []


def test_cards_match_their_baselines():
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    for name in T.BASELINES:
        if name.startswith("card_"):
            cmp = T.compare_png(T.BASELINE_DIR / f"{name}.png", T.baseline_png(name))
            assert cmp["status"] in ("identical", "same image"), (name, cmp)
