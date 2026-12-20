"""The named schematics: the 24 names draw; the 14 setup types are drawn as setups of library objects whose captions
name the computing functions; the 10 mechanism types are drawn as computed views, so that no name draws invented data;
the two schematic sheets match their baselines."""


import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ultrafastq.viz import SCHEMATICS, list_schematics, show_schematic  # noqa: E402
from ultrafastq.viz import schematics as SCH  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402
from ultrafastq.viz.scene import MechanismScene  # noqa: E402
from ultrafastq.viz.schematic_setups import (  # noqa: E402
    COMPUTED_BY,
    MECHANISM_VIEWS,
    NAMES,
    SQUEEZED_NAMES,
    TITLES,
    _object_classes,
    schematic_mechanism_scene,
    schematic_setup,
)
from ultrafastq.viz.setup import Setup  # noqa: E402

#: the library objects of each composition
OBJECTS = {
    "hhg_beamline": ["CoherentDriver", "GasJet", "Spectrometer"],
    "homodyne": ["CoherentDriver", "POVM"],
    "hom": ["ClickDetector", "ClickDetector"],
    "kraken": [],
    "plasma_mirror": ["CoherentDriver", "PlasmaMirror"],
    "plasma_fwm": ["PlasmaFWM"],
    "pinem": ["CoherentDriver", "QPinemInteraction"],
    "electron_herald_cat": ["FreeElectronCatGenerator"],
    "cavity_hhg": ["CoherentDriver"],
    "nuclear_cavity": ["NuclearCavity"],
    "fel_spdc": ["SourceElement", "SourceElement"],
    "ghost_imaging": ["EMCCDModel"],
    # a Mach–Zehnder read by two photodiodes and their intensity difference; the photodiodes are optics the library does
    # not model
    "squeezed_interferometer": ["CoherentDriver"],
    "oam_pairs": ["POVM", "POVM"],
}
MECHANISMS = ("three_step", "quantum_ensemble", "squeezed_drivers", "qed_conditioning", "rabbitt", "sbe_bands",
              "hubbard_chain", "sfpg", "energy_ladder", "phase_matching")
#: the views that draw the mechanism names
VIEWS = {"three_step": ("three_step",), "quantum_ensemble": ("intensity_ensemble",), "squeezed_drivers": ("phase_space",),
         "qed_conditioning": ("conditioning",), "rabbitt": ("rabbitt_paths",), "sbe_bands": ("band_transitions",),
         "hubbard_chain": ("hubbard_doublon",), "sfpg": ("pair_generation",), "energy_ladder": ("squeeze_buildup",),
         "phase_matching": ("phase_matching", "buildup")}


def test_all_24_names_draw():
    assert len(SCHEMATICS) == 24
    assert set(NAMES) | set(MECHANISMS) == set(SCHEMATICS) and not set(NAMES) & set(MECHANISMS)
    for name in SCHEMATICS:
        ax = show_schematic(name)
        try:
            assert ax.get_title(), name
        finally:
            plt.close("all")


def test_14_setup_names_draw_compositions():
    assert NAMES == SCH.REDRAWN and len(NAMES) == 14
    for name in NAMES:
        s = schematic_setup(name)
        assert isinstance(s, Setup)
        assert sorted(_object_classes(name)) == sorted(OBJECTS[name]), name
        sc = s.scene()
        assert sc.title == TITLES[name]
        assert sc.legend[-1] == f"computed by {COMPUTED_BY[name]}: the drawing runs nothing"
        ax = show_schematic(name)
        try:
            assert ax.get_title() == TITLES[name]
            assert T.label_overlaps(ax) == [], name
            assert T.text_outside(ax) == [], name
        finally:
            plt.close("all")
    assert sum(1 for n in NAMES if OBJECTS[n]) == 13                # kraken places no library object


def test_values_a_technique_does_not_fix_are_chosen_and_set():
    sc = schematic_setup("electron_herald_cat").scene()
    labs = [lab for e in sc.elements for lab in e.labels if str(lab.source).endswith(".g")]
    assert labs and all(lab.provenance == "set" for lab in labs)


def test_10_mechanism_names_draw_their_views():
    """The ten mechanism names draw their views: a valid mechanism scene with the schematic's title, the views'
    panels, a validity, and a caption naming the computing functions, without overlaps."""
    assert dict(MECHANISM_VIEWS) == VIEWS
    assert set(VIEWS) == set(MECHANISMS)
    for name, views in VIEWS.items():
        sc = schematic_mechanism_scene(name)
        assert isinstance(sc, MechanismScene)
        sc.validate()
        assert sc.title == SCHEMATICS[name][2], name
        assert sc.view == "+".join(views), name
        assert sc.validity is not None and sc.caption.startswith("computed with "), name
        ax = show_schematic(name)
        try:
            assert ax.figure.viz_record["view"] == sc.view
            assert T.label_overlaps(ax) == [], name
            assert T.text_outside(ax) == [], name
        finally:
            plt.close("all")


def test_combined_schematics_name_their_parts():
    """squeezed_drivers draws the phase space of the four drivers, each panel titled with its driver; phase_matching
    draws the budget's panels and the buildup's."""
    sc = schematic_mechanism_scene("squeezed_drivers")
    assert len(sc.panels) == 4
    assert [p.title.split(":")[0] for p in sc.panels] == list(SQUEEZED_NAMES)
    assert len({p.id for p in sc.panels}) == 4
    sc = schematic_mechanism_scene("phase_matching")
    from ultrafastq.viz.mechanisms import mechanism_scene
    a, b = mechanism_scene(name="phase_matching"), mechanism_scene(name="buildup")
    assert len(sc.panels) == len(a.panels) + len(b.panels)
    assert sc.validity.status == "inside"
    for fn in a.caption.replace("computed with ", "").split(" · ") + b.caption.replace("computed with ", "").split(" · "):
        assert fn in sc.caption


def test_three_step_draws_its_view():
    """"""
    from ultrafastq.viz.mechanisms import mechanism_scene
    sc, view = schematic_mechanism_scene("three_step"), mechanism_scene(name="three_step")
    assert sc.title == SCHEMATICS["three_step"][2] and sc.panels == view.panels and sc.parameters == view.parameters
    ax = SCHEMATICS["three_step"][0](ax=None)
    try:
        assert ax.get_title()
    finally:
        plt.close("all")


def test_list_schematics_marks_the_setup_names(capsys):
    cat = list_schematics(verbose=True)
    rows = capsys.readouterr().out.splitlines()[2:]
    assert set(cat) == set(SCHEMATICS)
    for row in rows:
        name, _module, drawn = row.split()[:3]
        assert (drawn == "setup") == (name in NAMES), row
        assert (drawn == "view:") == (name in VIEWS), row


def test_schematic_sheets_match_their_baselines():
    record = T.baseline_record().get("setups", {})
    for name in ("schematic_sheet_1", "schematic_sheet_2"):
        entry = record.get(name)
        assert entry and T.sha256((T.BASELINE_DIR / f"{name}.png").read_bytes()) == entry["sha256"], name
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    for name in ("schematic_sheet_1", "schematic_sheet_2"):
        cmp = T.compare_png(T.BASELINE_DIR / f"{name}.png", T.baseline_png(name))
        assert cmp["status"] in ("identical", "same image"), (name, cmp)
