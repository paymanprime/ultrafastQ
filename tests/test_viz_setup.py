"""The setup composer (paths, arms, merges, signal lines, roles and validation), the not-modelled optics, the
function-backed sources, a property test over 500 seeded setups, and three reference setups against their
baselines."""

import warnings

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.applications import NanotipMedium  # noqa: E402
from ultrafastq.bsv_source import schmidt_spectrum  # noqa: E402
from ultrafastq.drivers import BSVDriver, CoherentDriver  # noqa: E402
from ultrafastq.dynamics import FreeElectronCatGenerator  # noqa: E402
from ultrafastq.measure import ClickDetector, EventBased, PNRDetector, Spectrometer  # noqa: E402
from ultrafastq.media import GasJet  # noqa: E402
from ultrafastq.strong_field import RateTable  # noqa: E402
from ultrafastq.viz import optics  # noqa: E402
from ultrafastq.viz import testing as T
from ultrafastq.viz.render import _placed_labels  # noqa: E402
from ultrafastq.viz.setup import SetupError, arm, setup  # noqa: E402
from ultrafastq.viz.style import get_theme  # noqa: E402
from ultrafastq.xray_qo import xray_pair_source  # noqa: E402


def _edges(s):
    sc = s.scene()
    return {(b.src[0], b.dst[0]) for b in sc.beams}, sc


def test_parts_in_order_make_the_beam_path():
    s = setup(CoherentDriver(), optics.focus(f_mm=300), GasJet(), Spectrometer())
    edges, sc = _edges(s)
    ids = [e.id for e in sc.elements]
    assert ids == ["coherent_driver", "focus", "gas_jet", "spectrometer"]
    assert edges == {("coherent_driver", "focus"), ("focus", "gas_jet"), ("gas_jet", "spectrometer")}
    xs = [e.at[0] for e in sc.elements]
    assert xs == sorted(xs)                                          # left to right


def test_arms_branch_and_rejoin():
    s = setup(CoherentDriver(), optics.beam_splitter(), [arm(optics.delay_stage(label="τ")), arm(optics.flat_mirror())],
              optics.beam_splitter(), optics.photodiode())
    edges, sc = _edges(s)
    ports = {(b.src[0], b.src[1], b.dst[0], b.dst[1]) for b in sc.beams}
    assert ("beam_splitter", "out_t", "delay", "in") in ports
    assert ("beam_splitter", "out_r", "mirror", "in") in ports
    assert {("delay", "beam_splitter_2"), ("mirror", "beam_splitter_2")} <= edges   # they rejoin at the next splitter
    dst_ports = {b.dst[1] for b in sc.beams if b.dst[0] == "beam_splitter_2"}
    assert dst_ports == {"in", "in_r"}
    assert any(e.glyph == "beam_dump" for e in sc.elements)          # one path after the second splitter


def test_pair_sources_have_two_outputs():
    s = setup(viz.sources.pdc(gain=0.5), [arm(ClickDetector()), arm(ClickDetector())])
    sc = s.scene()
    outs = {b.src[1] for b in sc.beams if b.src[0] == "pdc_pairs"}
    assert outs == {"out_t", "out_r"}
    with pytest.raises(SetupError, match="two outputs"):
        setup(CoherentDriver(), [arm(ClickDetector()), arm(ClickDetector())])


def test_two_output_elements_give_each_output_its_roles():
    s = setup(optics.element("electron comb", glyph="electron_gun", gives=("electron",)),
              FreeElectronCatGenerator(g=1.0),
              [arm(optics.element("spectrometer", glyph="electron_tof", takes=("electron",), gives=("signal",))),
               arm(optics.element("cat", glyph="photon", takes=("quantum",)))])
    roles = s.roles()
    assert roles["spectrometer"] == ("electron",) and roles["cat"] == ("quantum",)


def test_merged_inputs_enter_both_ports():
    s = setup((CoherentDriver(name="carrier"), optics.element("squeezed", glyph="phase_space_ellipse",
                                                              gives=("quantum",))), optics.beam_splitter(),
              optics.photodiode())
    sc = s.scene()
    assert {b.dst[1] for b in sc.beams if b.dst[0] == "beam_splitter"} == {"in", "in_r"}
    s2 = setup((CoherentDriver(), optics.element("seed", gives=("quantum",))), GasJet(), Spectrometer())
    assert {b.dst[1] for b in s2.scene().beams if b.dst[0] == "gas_jet"} == {"in", "in_b"}
    with pytest.raises(SetupError, match="end"):
        setup(CoherentDriver(), (optics.element("a", gives=("driver",)), optics.element("b", gives=("driver",))))


def test_signal_elements_attach_to_detectors():
    s = setup(viz.sources.pdc(gain=0.3), [arm(ClickDetector()), arm(ClickDetector())],
              EventBased(time_resolution=5e-11, window=1e-9))
    sc = s.scene()
    sig = [b for b in sc.beams if b.carries == "signal"]
    assert len(sig) == 2 and all(b.src[1] == "sig" for b in sig)
    assert all(b.dst[0] == "coincidence_events" for b in sig)
    with pytest.raises(SetupError, match="signal element"):
        setup(CoherentDriver(), EventBased(time_resolution=5e-11, window=1e-9))


def test_roles_propagate():
    s = setup(CoherentDriver(), GasJet(), optics.filter("Al", blocks=("driver",)), Spectrometer())
    assert s.roles()["spectrometer"] == ("harmonic",)
    assert s.roles()["al_filter"] == ("driver", "harmonic")
    d = setup(CoherentDriver(), GasJet(), optics.dichroic_mirror(reflects=("harmonic",)),
              [arm(optics.photodiode(label="IR diode")), arm(Spectrometer())])
    r = d.roles()
    assert r["ir_diode"] == ("driver",) and r["spectrometer"] == ("harmonic",)
    e = setup(CoherentDriver(), NanotipMedium(), optics.element("electron spectrometer", glyph="electron_tof",
                                                                 takes=("electron",), gives=("signal",)))
    assert e.roles()["electron_spectrometer"] == ("electron",)


def test_a_filter_that_blocks_everything_warns():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        setup(CoherentDriver(), optics.filter("glass", blocks=("driver",)), optics.iris())
    assert any("blocks every role" in str(x.message) for x in w)


@pytest.mark.parametrize("parts,match", [
    ((CoherentDriver(), NanotipMedium(), ClickDetector()), "receives only electron from nanotip"),
    ((CoherentDriver(), RateTable(n=40), Spectrometer()), "not an element of a beam path"),
    ((CoherentDriver(), optics.focus(), [arm(Spectrometer())]), "two outputs"),
    ((CoherentDriver(), optics.beam_splitter(), [arm(optics.iris()), arm(optics.iris()), arm(optics.iris())]),
     "at most two arms"),
    ((CoherentDriver(), (optics.element("a", gives=("driver",)),)), "end"),
    ((CoherentDriver(), optics.element("counter", takes=("signal",))), "signal element"),
    ((optics.iris(), CoherentDriver()), "cannot start a path"),
])
def test_validate_rejects(parts, match):
    with pytest.raises(SetupError, match=match):
        setup(*parts)


def test_not_modelled_optics_are_grey_and_marked():
    s = setup(CoherentDriver(), optics.focus(f_mm=500), GasJet(), optics.filter("Al", blocks=("driver",)),
              Spectrometer())
    sc = s.scene()
    looks = {e.id: e.look for e in sc.elements}
    assert looks["focus"] == "not_modelled" and looks["al_filter"] == "not_modelled"
    assert looks["coherent_driver"] == "normal" and looks["gas_jet"] == "normal"
    # the mark on the name, never on a value
    names = [lab.text for e in sc.elements if e.look == "not_modelled" for lab in e.labels if lab.role == "name"]
    values = [lab.text for e in sc.elements if e.look == "not_modelled" for lab in e.labels if lab.role != "name"]
    # before the name, as the legend writes it (the second pass: after "delay τ" or "τ = 0" it read as degrees)
    assert names == ["° focus", "° Al filter"] and all(optics.MARK not in t for t in values)
    assert "f = 500 mm" in values
    assert optics.NOT_MODELLED in sc.legend
    constructors = [n for n in optics.__all__ if n not in ("OpticsElement", "NOT_MODELLED", "MARK")]
    assert len(constructors) == 20                                   # the twenty constructors


def test_sources_equal_fresh_calls():
    p = viz.sources.pdc(gain=1.2)
    fresh = schmidt_spectrum(1.2)
    assert p.outputs["schmidt_K"] == fresh["schmidt_K"] and np.array_equal(p.outputs["lambdas"], fresh["lambdas"])
    assert p.given == ("gain",) and set(p.arguments) >= {"gain", "pump_sigma", "phasematch_sigma", "n_modes"}
    x = viz.sources.xray_pairs(gain=0.1)
    fresh_x = xray_pair_source(0.1)
    for k, v in fresh_x.items():
        if isinstance(v, (int, float, bool, np.floating, np.bool_)):
            assert x.outputs[k] == v, k
    labels = {lab.source: lab.provenance for e in p.scene.elements for lab in e.labels if lab.role == "param"}
    assert labels["schmidt_spectrum.gain"] == "set" and labels["schmidt_spectrum.n_modes"] == "default"
    assert p.call()["schmidt_K"] == p.outputs["schmidt_K"]


def test_u_turn_wraps_a_long_path():
    parts = [CoherentDriver()] + [optics.iris() for _ in range(9)] + [optics.photodiode()]
    sc = setup(*parts).scene()
    folds = [e for e in sc.elements if e.id.startswith("fold")]
    assert len(folds) == 2
    row2 = [e for e in sc.elements if e.angle == 180.0 and e.mirror and not e.id.startswith("fold")]
    assert row2 and all(e.at[1] < 0 for e in row2)                    # the second row is below the first


def _random_setup(rng):
    """A valid setup of 3 to 10 parts: a source (or two merging), optics, perhaps a medium, perhaps a splitter with
    two arms that rejoin or end in detectors, a detector, and perhaps a signal element."""
    passes = [lambda: optics.focus(f_mm=float(rng.integers(100, 900))), optics.iris, optics.flat_mirror,
              lambda: optics.half_wave_plate(angle=float(rng.integers(0, 90))), lambda: optics.polarizer(angle=0.0),
              lambda: optics.delay_stage(label="τ"), optics.fibre, lambda: optics.slm(label="mask"), optics.grating]
    parts = []
    if rng.random() < 0.25:
        parts.append((CoherentDriver(), optics.element("seed", gives=("quantum",))))
    else:
        parts.append([CoherentDriver(), BSVDriver(n_modes=2), viz.sources.pdc(gain=0.3)][int(rng.integers(0, 3))])
    two_out = getattr(parts[0], "kind", None) == "pdc"
    if two_out:
        n_arm = int(rng.integers(0, 3))
        parts.append([arm(*[passes[int(rng.integers(0, len(passes)))]() for _ in range(n_arm)], ClickDetector()),
                      arm(ClickDetector())])
        if rng.random() < 0.5:
            parts.append(EventBased(time_resolution=5e-11, window=1e-9))
        return parts
    harmonic = False
    for _ in range(int(rng.integers(1, 6))):
        u = rng.random()
        if u < 0.15 and not harmonic and isinstance(parts[0], (CoherentDriver, BSVDriver)):
            parts.append(GasJet())
            harmonic = True
        elif u < 0.3 and len(parts) < 6:
            parts.append(optics.beam_splitter())
            a = [passes[int(rng.integers(0, len(passes)))]() for _ in range(int(rng.integers(0, 3)))]
            b = [passes[int(rng.integers(0, len(passes)))]() for _ in range(int(rng.integers(0, 2)))] or [
                optics.flat_mirror()]
            parts.append([arm(*a) if a else arm(optics.iris()), arm(*b)])
            if rng.random() < 0.6:
                parts.append(optics.beam_splitter())
            else:
                parts[-1] = [arm(*(a or [optics.iris()]), PNRDetector()), arm(*b, PNRDetector())]
                if rng.random() < 0.5:
                    parts.append(optics.element("coincidences", takes=("signal",)))
                return parts[:10]
        else:
            parts.append(passes[int(rng.integers(0, len(passes)))]())
        if len(parts) >= 8:
            break
    parts.append(Spectrometer() if harmonic and rng.random() < 0.5 else optics.photodiode())
    return parts[:10]


def test_random_setups_have_no_overlapping_labels():
    """A property test over 500 seeded setups: each validates, and its labels, placed at the scale of its figure,
    neither overlap one another nor leave out a label; every 25th is drawn and its text checked in the figure."""
    rng = np.random.default_rng(31)
    th = get_theme("notebook")
    drawn = 0
    for k in range(500):
        parts = _random_setup(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = setup(*parts)
        sc = s.scene()
        sc.validate()
        placed, _, _ = _placed_labels(sc, None, th)
        n_labels = sum(len(e.labels) for e in sc.elements) + sum(1 for b in sc.beams if b.label is not None) + sum(
            1 for g in sc.groups if g.label is not None)
        assert len(placed) == n_labels, k
        boxes = [p.box for p in placed]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                inter = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
                assert not (inter[0] > 1e-6 and inter[1] > 1e-6), (k, placed.placements[i].text,
                                                                     placed.placements[j].text)
        if k % 25 == 0:
            ax = s.draw()
            try:
                assert T.label_overlaps(ax) == [], k
                assert T.text_outside(ax) == [], k
            finally:
                plt.close(ax.figure)
            drawn += 1
    assert drawn == 20


def test_setup_baselines():
    record = T.baseline_record().get("setups", {})
    for name in T.SETUP_EXAMPLES:
        entry = record.get(name)
        assert entry and T.sha256((T.BASELINE_DIR / f"{name}.png").read_bytes()) == entry["sha256"], name
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    for name in T.SETUP_EXAMPLES:
        cmp = T.compare_png(T.BASELINE_DIR / f"{name}.png", T.baseline_png(name))
        assert cmp["status"] in ("identical", "same image"), (name, cmp)


def test_a_setup_draws_the_same_through_viz_draw_and_its_method():
    s = setup(CoherentDriver(), GasJet(), Spectrometer())
    a, b = viz.draw(s), s.draw()
    try:
        assert viz.to_svg(s.scene()) == viz.to_svg(s.scene())
        assert a.figure.get_size_inches().tolist() == b.figure.get_size_inches().tolist()
    finally:
        plt.close(a.figure)
        plt.close(b.figure)
