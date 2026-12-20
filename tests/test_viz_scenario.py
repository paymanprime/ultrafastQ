"""Scenarios drawn from their plain data. Every kind draws; a preset's marks are the prefixes of its notes; a changed
field loses its note; the preset field changes no fingerprint; drawing never builds; the ten preset drawings match their
baselines."""

import dataclasses

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ultrafastq import scenario as S  # noqa: E402
from ultrafastq import viz  # noqa: E402
from ultrafastq.utils import omega_au_to_wavelength_nm  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402

REQ = {"thickness_um": 6.0, "pressure_mbar": 50.0, "length_mm": 1.0, "waist_um": 50.0, "rate_model": "adk",
       "potential": "coulomb", "radial": "numerov", "shell": "m0", "R_bohr": 2.0}
SPECIES = {"atom": "H", "free_field": "none", "material": "ZnO", "molecule": "H2+", "tip": "tungsten"}
# the records' values (Heimerl 2024 and 2025, the Rasputnyi exponents and enhancement, the Spasibko enhancements, the
# stated observables of Heimerl 2025 and Theidel), each with its note; heimerl2025 states its local intensity and its electrons per pulse, the Rasputnyi
# presets the shots' exponents and intensities they were fitted over (a medium's repeated thickness printed once), and
# spasibko2017 the light's own g(n) and the comparison source's
FOOTNOTES = {"heimerl2024": 15, "heimerl2025": 25, "kern2026": 14, "lemieux2025": 10, "argon-bsv": 15,
             "h2plus-bsv": 16, "rasputnyi2024-LN": 25, "rasputnyi2024-aSi": 19, "spasibko2017": 21,
             "theidel2024": 10}
PREFIX = {"stated": "stated", "assumption": "assumed", "derived": "derived", "unstated": "unstated"}


def _kind_scenarios():
    kt = S.kind_table()

    def req(key):
        return tuple((p, REQ[p]) for p, d in kt[key]["params"].items() if not d["has_default"])

    base = S.Scenario(S.DriverSpec("coherent", 1e14, 0.057),
                      S.TargetSpec("atom", "Ar", "sfa", params=(("rate_model", "adk"),)))
    out = {}
    for key in kt:
        cat, _, rest = key.partition("/")
        if cat == "driver":
            sc = dataclasses.replace(base, driver=S.DriverSpec(rest, 1e14, 0.057, params=req(key)))
        elif cat == "target":
            kind, model = rest.split("/")
            sc = dataclasses.replace(base, target=S.TargetSpec(kind, SPECIES[kind], model, params=req(key)))
        elif cat == "medium":
            tgt = base.target if rest == "gas_jet" else S.TargetSpec("material", "ZnO", "phenomenological")
            sc = dataclasses.replace(base, target=tgt, medium=S.MediumSpec(rest, params=req(key)))
        else:
            sc = dataclasses.replace(base, detector=S.DetectorSpec(rest, params=req(key)))
        out[key] = sc
    return out


def _labels(scene):
    return [lab for e in scene.elements for lab in e.labels]


def test_every_kind_draws():
    scs = _kind_scenarios()
    assert len(scs) == 27
    for key, sc in scs.items():
        scene = sc.scene()
        scene.validate()
        ax = sc.draw()
        try:
            assert T.label_overlaps(ax) == [], key
            assert T.text_outside(ax) == [], key
        finally:
            plt.close(ax.figure)


def test_kind_implemented_flags_agree_with_the_builders():
    """A kind marked not implemented describes a part the library cannot build yet: its builder says so. The driver
    builders of the implemented kinds give library drivers."""
    scs = _kind_scenarios()
    for key, entry in S.kind_table().items():
        cat, _, rest = key.partition("/")
        kind = S.get_kind(cat, rest)
        assert kind.implemented == entry["implemented"], key
        if cat != "driver":
            continue
        spec = scs[key].driver
        if kind.implemented:
            drv = kind.builder(spec)
            assert type(drv).__module__.startswith("ultrafastq."), key
        else:
            with pytest.raises(NotImplementedError, match="not a library driver yet"):
                kind.builder(spec)
    assert [k for k, e in S.kind_table().items() if not e["implemented"]] == ["driver/pump_plus_bsv_seed"]
    scene = _kind_scenarios()["driver/pump_plus_bsv_seed"].scene()
    badges = [lab.text for lab in _labels(scene) if lab.role == "badge"]
    assert "described: not a library driver yet" in badges


@pytest.mark.parametrize("name", sorted(FOOTNOTES))
def test_preset_marks_equal_their_notes(name):
    sc = S.Scenario.preset(name)
    notes = S.preset_notes(name)
    scene = sc.scene()
    checked = 0
    for lab in _labels(scene):
        note = notes.get(str(lab.source))
        if note is None or lab.role == "badge":
            continue
        prefix = note.split(":", 1)[0].strip()
        assert lab.provenance == PREFIX[prefix], (name, lab.source, lab.provenance, note)
        checked += 1
    assert checked >= 5, name
    assert len(scene.footnotes) == FOOTNOTES[name], (name, len(scene.footnotes))


def test_footnotes_total_170():
    # h2plus-bsv gained its driver's photon number
    assert sum(len(S.Scenario.preset(n).scene().footnotes) for n in FOOTNOTES) == 170


def test_changed_fields_lose_their_notes():
    sc = S.Scenario.preset("argon-bsv")
    assert "driver.mean_intensity_wcm2" in sc.drawing_notes()
    changed = sc.with_(mean_intensity_wcm2=2e14)
    assert changed.preset == "argon-bsv"
    assert "driver.mean_intensity_wcm2" not in changed.drawing_notes()
    lab = next(lab for lab in _labels(changed.scene()) if lab.source == "driver.mean_intensity_wcm2")
    assert lab.provenance not in ("stated", "assumed", "derived", "unstated")
    assert "driver.omega_au" in changed.drawing_notes()                    # the other notes stay


def test_a_changed_preset_says_so_and_a_new_kind_drops_its_parts_notes():
    from ultrafastq.scenario import DriverSpec
    sc = S.Scenario.preset("argon-bsv")
    assert sc.changed_parts() == () and sc.drawing_title() == "argon-bsv"
    coh = sc.with_(driver=DriverSpec("coherent", 1.5e14, omega_au=sc.driver.omega_au, n_cycles=8.0))
    assert coh.changed_parts() == ("driver",)
    # the drawing of a changed preset does not pass for the preset (its title and its record say so)
    assert coh.scene().title == "argon-bsv, driver changed"
    ax = coh.draw()
    assert ax.figure.viz_record["name"] == "argon-bsv, driver changed"
    plt.close(ax.figure)
    # another driver kind: none of the BSV driver's notes hold for it (its CEP note was "BSV has no defined phase")
    notes = coh.drawing_notes()
    assert not [k for k in notes if k.startswith("driver.")] and "target.species" in notes
    cep = next(lab for lab in _labels(coh.scene()) if lab.source == "driver.cep")
    assert cep.provenance == "default" and cep.note is None
    # a label of one's own is printed as it is; a long preset label keeps the preset's name in the record
    assert coh.with_(label="argon, coherent").drawing_title() == "argon, coherent"
    # under a label of one's own the record (by the preset's name) still says what changed
    assert coh.with_(label="argon, coherent").drawing_title(by="preset") == "argon-bsv, driver changed"
    assert sc.with_(label="argon").drawing_title(by="preset") == "argon-bsv"      # relabelled only
    heim = S.Scenario.preset("heimerl2024").with_(mean_intensity_wcm2=1e11)
    assert heim.drawing_title(by="preset") == "heimerl2024, driver changed"
    assert heim.drawing_title().startswith("Heimerl et al. 2024") and heim.drawing_title().endswith("driver changed")


def test_preset_field_changes_no_fingerprint():
    for name in FOOTNOTES:
        sc = S.Scenario.preset(name)
        plain = dataclasses.replace(sc, preset=None)
        assert sc.preset == name and plain.preset is None
        assert sc.fingerprint() == plain.fingerprint()
        assert sc == plain and hash(sc) == hash(plain)
        assert "preset" not in sc.to_dict()
        assert S.Scenario.from_dict(sc.to_dict()).fingerprint() == sc.fingerprint()


def test_draw_never_builds(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("draw built the scenario")

    monkeypatch.setattr(S.Scenario, "build", refuse)
    for name in FOOTNOTES:
        ax = S.Scenario.preset(name).draw()
        plt.close(ax.figure)


def test_unstated_values_and_parts_draw_as_placeholders():
    sc = S.Scenario.preset("theidel2024")
    scene = sc.scene()
    det = scene.find("detector")
    assert det.look == "placeholder" and det.glyph == "placeholder"
    unstated = [lab for lab in _labels(scene) if lab.provenance == "unstated"]
    assert unstated
    fields = {str(lab.source) for lab in unstated}
    assert {f"driver.{f}" for f in ("mean_intensity_wcm2",)} <= fields | set(sc.unstated())


def test_printed_values_equal_to_dict():
    sc = S.Scenario.preset("rasputnyi2024-LN")
    d = sc.to_dict()
    labs = {str(lab.source): lab for lab in _labels(sc.scene())}
    assert labs["driver.mean_intensity_wcm2"].value == pytest.approx(d["driver"]["mean_intensity_wcm2"])
    lam = omega_au_to_wavelength_nm(d["driver"]["omega_au"])
    assert labs["driver.omega_au"].value == pytest.approx(float(f"{lam:.6g}"))
    assert labs["driver.n_cycles"].value == pytest.approx(d["driver"]["n_cycles"])
    assert labs["driver.cep"].value == pytest.approx(d["driver"]["cep"])
    assert labs["target.params.thickness_um"].value == pytest.approx(d["target"]["params"]["thickness_um"])
    assert labs["target.params.thickness_um"].unit == "um" or "µm" in labs["target.params.thickness_um"].text


def test_conditions_table_equals_the_conditions():
    sc = S.Scenario.preset("rasputnyi2024-LN")
    cond = sc.to_dict()["conditions"]
    table = sc.scene().find("conditions")
    shown = {str(lab.source).split(".", 1)[1]: lab for lab in table.labels if lab.role == "param"}
    assert set(shown) == set(cond)
    for k, v in cond.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            assert shown[k].value == pytest.approx(v), k
    no_table = sc.scene(conditions=False)
    assert all(e.id != "conditions" for e in no_table.elements)


def test_marks_mode_draws_no_footnotes():
    sc = S.Scenario.preset("rasputnyi2024-LN")
    scene = sc.scene(notes="marks")
    assert scene.footnotes == ()
    assert any(lab.provenance == "stated" for lab in _labels(scene))


def test_wavelength_helpers_agree():
    """The utils helper (45.563352529… nm·hartree / ω) round-trips within 10⁻¹⁵; the scenario helper keeps its own
    constant (decision 8: its values feed scenario fingerprints) and agrees within 10⁻⁹ relative."""
    for omega in (0.0114, 0.057, 0.0285, 0.5):
        lam = omega_au_to_wavelength_nm(omega)
        assert abs(45.563352529 / lam - omega) / omega < 1e-15
        assert abs(S.wavelength_nm_from_omega(omega) - lam) / lam < 1e-9
        assert abs(S.omega_from_wavelength_nm(lam) - omega) / omega < 1e-9
    with pytest.raises(ValueError):
        omega_au_to_wavelength_nm(0.0)


def test_scenario_scene_takes_plain_data_only():
    sc = S.Scenario.preset("kern2026")
    a = viz.scenario_scene(sc.to_dict(), unstated=sc.unstated(), notes=sc.drawing_notes(), kinds=S.kind_table())
    b = sc.scene()
    assert [e.id for e in a.elements] == [e.id for e in b.elements]
    assert a.footnotes == b.footnotes


def test_preset_drawings_match_their_baselines():
    record = T.baseline_record().get("setups", {})
    for bname in T.PRESET_BASELINES:
        entry = record.get(bname)
        assert entry and T.sha256((T.BASELINE_DIR / f"{bname}.png").read_bytes()) == entry["sha256"], bname
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    for bname, name in T.PRESET_BASELINES.items():
        fig = S.Scenario.preset(name).draw().figure
        try:
            cmp = T.compare_png(T.BASELINE_DIR / f"{bname}.png", T.preset_png(fig))
        finally:
            plt.close(fig)
        assert cmp["status"] in ("identical", "same image"), (bname, cmp)
