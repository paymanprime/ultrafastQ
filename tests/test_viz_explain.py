"""``viz.explain``. Setup, mechanism and observable as one figure for the 27 scenario kinds
and the 10 presets, each panel in its mode; ``build()`` never called on a preset that leaves a needed value unstated;
one colour per element across the panels; the observable computed with the scenario's own model and cached by its
fingerprint; results and setups explained; ``questions.explain`` passing its Answer on."""

import importlib
import math

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.scenario import DetectorSpec, DriverSpec, MediumSpec, Scenario, TargetSpec, list_kinds  # noqa: E402
from ultrafastq.viz import Card, ExplainScene, NotDrawable, ResultScene  # noqa: E402

X = importlib.import_module("ultrafastq.viz.explain")      # the module (viz.explain is the function)

ATOM = TargetSpec("atom", "Ar", "sfa")
TIP4 = {"work_function_ev": 4.5, "enhancement": 5.0, "nonlinearity_order": 4}


def drv(kind="coherent", I=1.5e14, nm=800.0, nc=8.0, **p):
    return DriverSpec(kind, mean_intensity_wcm2=I, wavelength_nm=nm, n_cycles=nc, params=p)


def kind_scenarios():
    """One scenario per kind (the kind under test with its default driver)."""
    s = {}
    for k in ("coherent", "bsv", "thermal", "bsv_schmidt", "amplitude_squeezed", "phase_squeezed", "two_colour",
              "bicircular", "heavy_tail", "pump_plus_bsv_seed"):
        s[f"driver/{k}"] = Scenario(drv(k, **({"n_modes": 1} if k == "bsv" else {})), ATOM, label=f"the {k} driver")
    s["target/atom/sfa"] = Scenario(drv(), ATOM, label="atom/sfa")
    s["target/atom/tdse1d"] = Scenario(drv(I=1e14), TargetSpec("atom", "H", "tdse1d"), label="atom/tdse1d")
    s["target/atom/tdse3d"] = Scenario(drv(I=1e14, nc=4), TargetSpec("atom", "H", "tdse3d"), label="atom/tdse3d")
    s["target/molecule/tdse3d"] = Scenario(drv("bsv", I=2e14, nm=780, n_modes=1),
                                           TargetSpec("molecule", "H2+", "tdse3d", {"R_bohr": 2.0}),
                                           label="molecule/tdse3d")
    s["target/material/sbe"] = Scenario(drv(I=5e11, nm=3200, nc=6), TargetSpec("material", "ZnO:Gamma-M", "sbe"),
                                        label="material/sbe")
    s["target/material/phenomenological"] = Scenario(
        drv("bsv", I=7e11, nm=1600, n_modes=1),
        TargetSpec("material", "LiNbO3", "phenomenological", {"thickness_um": 6.0, "band_gap_ev": 4.2}),
        conditions={"harmonic_orders": (4, 5, 6, 7)}, label="material/phenomenological")
    s["target/material/perturbative"] = Scenario(
        drv("bsv", I=1e11, nm=1600, n_modes=1), TargetSpec("material", "LiNbO3", "perturbative",
                                                           {"thickness_um": 1000.0}),
        conditions={"harmonic_orders": (2, 3, 4)}, label="material/perturbative")
    s["target/tip/multiphoton"] = Scenario(drv("bsv", I=1e11, nm=1600, n_modes=1),
                                           TargetSpec("tip", "W", "multiphoton", TIP4),
                                           conditions={"mean_electrons_per_pulse": 0.27}, label="tip/multiphoton")
    s["target/tip/metal_emission"] = Scenario(
        drv("bsv", I=1e11, nm=1600, n_modes=1),
        TargetSpec("tip", "W", "metal_emission", {"work_function_ev": 4.5, "fermi_energy_ev": 9.0,
                                                  "local_field_vnm": 13.0}),
        conditions={"mean_electrons_per_pulse": 1.0}, label="tip/metal_emission")
    s["target/free_field/none"] = Scenario(drv("bsv_schmidt", nm=1600), TargetSpec("free_field", "vacuum", "none"),
                                           label="free_field/none")
    s["medium/gas_jet"] = Scenario(drv(), ATOM, MediumSpec("gas_jet", {"pressure_mbar": 50.0, "length_mm": 1.0,
                                                                       "waist_um": 40.0}), label="gas jet")
    s["medium/film"] = Scenario(drv("bsv", I=7e11, nm=1600, n_modes=1),
                                TargetSpec("material", "LiNbO3", "phenomenological",
                                           {"thickness_um": 6.0, "band_gap_ev": 4.2}),
                                MediumSpec("film", {"thickness_um": 6.0}), conditions={"harmonic_orders": (5, 7)},
                                label="film")
    for k in ("spectrometer", "pnr", "click", "homodyne"):
        s[f"detector/{k}"] = Scenario(drv(), ATOM, None, DetectorSpec(k), label=f"detector {k}")
    s["detector/electron_counter"] = Scenario(drv("bsv", I=1e11, nm=1600, n_modes=1),
                                              TargetSpec("tip", "W", "multiphoton", TIP4), None,
                                              DetectorSpec("electron_counter"),
                                              conditions={"mean_electrons_per_pulse": 0.27}, label="electron counter")
    return s


KINDS = kind_scenarios()
#: the kinds whose observable takes seconds to minutes (the TDSE): drawn outlined in the matrix, computed below
SLOW = {"target/atom/tdse1d", "target/atom/tdse3d", "target/molecule/tdse3d"}
#: (mechanism, observable) modes of each kind's figure, the slow ones outlined
KIND_MODES = {**{k: ("computed", "computed") for k in KINDS},
              "driver/bicircular": ("computed", "outline"), "driver/heavy_tail": ("computed", "refused"),
              "driver/pump_plus_bsv_seed": ("not_implemented", "not_implemented"),
              **{k: ("computed", "outline") for k in SLOW}}
#: the presets' modes (Appendix A.2; theidel2024's coherent intensity law needs no unstated value, and lemieux2025's
#: driver is not a library driver, so neither panel can be outlined; h2plus-bsv outlined here and computed in
#: test_h2plus_bsv_is_computed)
# heimerl2024 states its tip and its BSV (both drawn and computed), heimerl2025 its intensity, focus, enhancement and
# electrons per pulse (its counting computed on the tip's own J(F) curve; its post-selected spectra no route computes:
# an outline) and theidel2024 its observable (none computes it)
PRESET_MODES = {"heimerl2024": ("computed", "computed"), "heimerl2025": ("computed", "outline"),
                "kern2026": ("computed", "computed"), "lemieux2025": ("not_implemented", "not_implemented"),
                "argon-bsv": ("computed", "computed"), "h2plus-bsv": ("computed", "outline"),
                "rasputnyi2024-LN": ("computed", "computed"), "rasputnyi2024-aSi": ("computed", "computed"),
                "spasibko2017": ("computed", "computed"), "theidel2024": ("computed", "not_implemented")}
#: the presets whose Scenario.build() refuses (a value they need is unstated)
REFUSING = ("heimerl2024", "kern2026", "lemieux2025", "rasputnyi2024-aSi", "spasibko2017", "theidel2024")
_FIGS: dict = {}


def figure(key, sc, observable="auto"):
    if (key, observable) not in _FIGS:
        _FIGS[(key, observable)] = viz.explain(sc, observable=observable)
    return _FIGS[(key, observable)]


def teardown_module():
    for f in _FIGS.values():
        plt.close(f)


# ---------------------------------------------------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------------------------------------------------

def test_every_kind_has_a_row():
    kinds = {f"{c}/{n}" for c, n in list_kinds()}
    assert len(kinds) == 27
    rows = {r[0] for r in X.kind_rows()}
    assert kinds == rows, (sorted(kinds - rows), sorted(rows - kinds))
    assert set(KINDS) == kinds
    for c, n in list_kinds():
        if c == "driver":
            assert n in X.SFA_DRIVER_VIEWS
        elif c == "target":
            assert n in X.TARGET_VIEWS and n in X.OBSERVABLES
        elif c == "medium":
            assert n in X.MEDIA
        else:
            assert n in X.DETECTORS
    from ultrafastq.viz.mechanisms.registry import get_view
    for v in list(X.TARGET_VIEWS.values()) + list(X.SFA_DRIVER_VIEWS.values()):
        if v is not None:
            get_view(v)                                   # every view the table names is registered


def test_the_class_table_covers_what_the_kinds_build():
    """A result or a setup is explained through its objects' kinds: every library object a kind builds is in the
    table (the kinds that build no object, or a dict, are explained only as scenarios)."""
    built_none = []
    for key, sc in KINDS.items():
        cat = key.split("/")[0]
        if cat not in ("driver", "target"):
            continue
        try:
            obj = sc.driver.build() if cat == "driver" else sc.target.build()
        except NotImplementedError:
            built_none.append(key)
            continue
        if obj is None or isinstance(obj, dict):
            built_none.append(key)
            continue
        assert type(obj).__name__ in X.CLASS_KINDS, (key, type(obj).__name__)
        assert X.CLASS_KINDS[type(obj).__name__].startswith(cat)
    assert sorted(built_none) == ["driver/pump_plus_bsv_seed", "target/free_field/none",
                                  "target/material/perturbative", "target/material/phenomenological",
                                  "target/molecule/tdse3d", "target/tip/metal_emission"]


# ---------------------------------------------------------------------------------------------------------------------
# one figure per kind and per preset
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", sorted(KINDS))
def test_one_figure_per_kind_in_its_mode(key):
    fig = figure(key, KINDS[key], "outline" if key in SLOW else "auto")
    s = fig.viz_scene
    assert isinstance(s, ExplainScene)
    s.validate()
    assert (s.modes["mechanism"], s.modes["observable"]) == KIND_MODES[key]
    assert s.modes["setup"] == "drawn" and s.setup is not None
    assert fig.viz_record["kind"] == "explain"
    want = X.TARGET_VIEWS.get(key.partition("/")[2]) if key.startswith("target/") else None
    if want is not None and isinstance(s.mechanism, viz.MechanismScene):
        assert s.mechanism.view == want
    assert {a.get_gid() for a in fig.axes[0].child_axes} >= {"explain:setup", "explain:mechanism",
                                                             "explain:observable"}


@pytest.mark.parametrize("name", sorted(PRESET_MODES))
def test_one_figure_per_preset_in_its_mode(name):
    sc = Scenario.preset(name)
    fig = figure(name, sc, "outline" if name == "h2plus-bsv" else "auto")
    s = fig.viz_scene
    s.validate()
    assert (s.modes["mechanism"], s.modes["observable"]) == PRESET_MODES[name]
    # the preset's notes are numbered on the drawing and listed under the whole figure
    notes = sc.scene(notes="numbered").footnotes
    assert len(notes) >= 5
    assert all(any(n in line for line in s.notes) for n in notes)
    texts = [t.get_text() for t in fig.axes[0].texts if t.get_gid() == "note"]
    assert texts and texts[0].startswith("¹")


@pytest.mark.parametrize("name", REFUSING)
def test_build_is_never_called_on_a_preset_that_refuses_it(name, monkeypatch):
    sc = Scenario.preset(name)
    with pytest.raises(Exception):
        sc.build()

    def refuse(self):
        raise AssertionError(f"explain called build() on {name}")
    monkeypatch.setattr(Scenario, "build", refuse)
    X.clear_cache()
    s = X.explain_scene(sc)
    s.validate()


def test_needs_cards_name_the_fields_and_how_to_set_them():
    from ultrafastq.scenario import UNSTATED
    # heimerl2025 without its mean electron number per pulse (the preset states the paper's 0.22 since release
    # 2.34.0's second review): the counting view needs it and says how to set it
    sc = Scenario.preset("heimerl2025")
    sc = sc.with_(conditions={k: v for k, v in sc.conditions if k != "mean_electrons_per_pulse"})
    s = figure("heimerl2025/unstated", sc).viz_scene
    assert isinstance(s.mechanism, Card) and s.mechanism.kind == "needs"
    assert [lab.source for lab in s.mechanism.lines if lab.provenance == "unstated"] == \
        ["conditions.mean_electrons_per_pulse"]
    assert any("Scenario.with_(conditions={..., 'mean_electrons_per_pulse'" in lab.text for lab in s.mechanism.lines)
    # heimerl2024 with its mode number unstated again (the preset states it): both parts need it
    sc = Scenario.preset("heimerl2024").with_(driver_params={"n_modes": UNSTATED})
    s = figure("heimerl2024/unstated", sc).viz_scene
    for part in (s.mechanism, s.observable):
        assert isinstance(part, Card) and part.kind == "needs"
        srcs = [lab.source for lab in part.lines if lab.provenance == "unstated"]
        assert "driver.params.n_modes" in srcs
        assert any("Scenario.with_(driver_params={'n_modes'" in lab.text for lab in part.lines)
    obs = s.observable
    # the observable's card marks the stated 0.27 electrons per pulse and the largest count stated, 65, on its axis
    assert obs.axis is not None and [m.at[0] for m in obs.marks] == [0.27, 65.0]
    assert {m.label.provenance for m in obs.marks} == {"stated"}


def test_a_driver_that_is_not_a_library_driver_says_so():
    s = figure("lemieux2025", Scenario.preset("lemieux2025")).viz_scene
    for part in (s.mechanism, s.observable):
        assert isinstance(part, Card) and part.kind == "not_implemented"
    assert "is not a library driver yet" in s.mechanism.lines[0].text
    # the stated observable no route computes is named as such, with the record's closed form
    assert s.observable.lines[0].text.startswith("no route of the library computes g2 of the high-harmonic sidebands")
    closed = [lab for lab in s.observable.lines if lab.provenance == "stated"]
    assert closed and "g2 = 1 + 2/M" in closed[0].text and closed[0].source == "lemieux2025.sideband_g2_first_order"


def test_refusals_carry_the_librarys_reason():
    s = figure("driver/heavy_tail", KINDS["driver/heavy_tail"]).viz_scene
    assert isinstance(s.observable, Card) and s.observable.kind == "refused"
    assert "bsv_source.sample_pareto_photons" in s.observable.lines[0].text
    assert s.mechanism.view == "intensity_law"                    # the heavy tail's own power law
    law = s.mechanism.panel("law")
    assert law.x.scale == "log" and "median" in law.x.label


def test_a_bicircular_field_is_outlined_by_its_selection_rule():
    from ultrafastq.structured_light import bicircular_allowed_harmonics
    s = figure("driver/bicircular", KINDS["driver/bicircular"]).viz_scene
    obs = s.observable
    assert isinstance(obs, ResultScene) and obs.view == "observable:bicircular_orders"
    p = obs.panel("orders")
    plus, minus, forb = p.series
    q_top = int(p.x.limits[1] - 1)
    rule = bicircular_allowed_harmonics(q_top)
    assert sorted(plus.data["x"].tolist() + minus.data["x"].tolist()) == rule["allowed"]
    assert all(rule["helicity"][int(q)] == 1 for q in plus.data["x"])
    assert forb.data["x"].tolist() == rule["forbidden"]
    assert "run_experiment refuses a bicircular field" in obs.footnotes[0]


# ---------------------------------------------------------------------------------------------------------------------
# the observable's data
# ---------------------------------------------------------------------------------------------------------------------

def test_the_argon_spectrum_is_the_runs_at_the_sampling_rule():
    from ultrafastq.experiment import run_experiment
    from ultrafastq.semiclassical import cutoff_energy
    from ultrafastq.semiclassical.sfa import headroom_pts_per_cycle
    sc = Scenario.preset("argon-bsv")
    s = figure("argon-bsv", sc).viz_scene
    b = sc.build()
    d = sc.driver
    nc3 = (sc.target.ionization_potential + 3.17 * 3 * d.ponderomotive_au) / d.omega_au
    ppc = headroom_pts_per_cycle(nc3)
    assert ppc == 248
    out = run_experiment(b.driver, b.medium, b.E0_au, b.omega_au, n_samples=X.N_NODES, rng=np.random.default_rng(0),
                         n_cycles=b.n_cycles, pts_per_cycle=ppc)
    spectra = s.observable.panel("spectra")
    ens = spectra.series[0]
    S = np.asarray(out["spectrum"], float)
    C = np.asarray(out["classical_spectrum"], float)
    top = max(S.max(), C.max())
    # the drawn spectrum is the run's, jointly normalized (decimated to the panel's points)
    h = np.asarray(out["harmonics"], float)
    np.testing.assert_allclose(ens.data["y"], np.maximum(np.interp(ens.data["x"], h, S / top), 1e-10), rtol=1e-9)
    # the three-step cutoff of the mean field, in the driver's colour, beside the run's own ends
    hc = cutoff_energy(sc.target.ionization_potential, d.E0_au, d.omega_au) / d.omega_au
    cut = [m for m in spectra.marks if m.label.source == "semiclassical.cutoff_energy"]
    assert len(cut) == 1 and cut[0].at[0] == pytest.approx(hc) and hc == pytest.approx(28.5, abs=0.05)
    assert cut[0].role == "driver" and cut[0].element == "driver"
    # the run's own knees of the fall-off, ensemble and coherent
    knees = {m.label.source: m.at[0] for m in spectra.marks if "_knee']" in m.label.source}
    assert knees == {"experiment.run_experiment['cutoff_knee']": pytest.approx(float(out["cutoff_knee"])),
                     "experiment.run_experiment['classical_cutoff_knee']":
                         pytest.approx(float(out["classical_cutoff_knee"]))}
    assert [p.id for p in s.observable.panels] == ["spectra"]       # the nodes are the mechanism's
    # the mechanism's nodes are on the observable's grid: every node cutoff within its range
    assert s.mechanism.panel("spectra").x.limits[1] == pytest.approx(ppc / 2, rel=0.02)


def test_kern2026_durations_are_1000_shots_beside_the_stated_values():
    from ultrafastq.bsv_source import kern2026_preset, single_shot_ensemble
    s = figure("kern2026", Scenario.preset("kern2026")).viz_scene
    pre = kern2026_preset("degenerate")
    # 1000 shots, the std's sampling error 2 %
    out = single_shot_ensemble(np.asarray(pre["n_k"], float), float(pre["t_char_fs"]), n_shots=1000,
                               rng=np.random.default_rng(0), statistics="degenerate")
    p = s.observable.panel("durations")
    assert p.series[0].data["y"].sum() == 1000
    marks = {m.label.source: m.at[0] for m in p.marks}
    assert marks["bsv_source.single_shot_ensemble"] == pytest.approx(out["mean_fs"])
    assert marks["conditions.mean_duration_fs"] == 27.2
    # one model, one badge: the model against the record is a calibration, not a test
    v = s.observable.validity
    assert v.status == "unknown" and v.checks
    assert {c.name: c.status for c in v.checks}["the model against the record"] == "unknown"
    assert s.mechanism.validity.status == "unknown"


def test_spasibko2017_g_n_is_the_driver_lights_moments():
    s = figure("spasibko2017", Scenario.preset("spasibko2017")).viz_scene
    gn = s.observable.panel("gn")
    c = Scenario.preset("spasibko2017").to_dict()["conditions"]
    ref, ref_s = np.asarray(c["comparison_gn"], float), np.asarray(c["comparison_gn_sigma"], float)
    # the model's bars: the ideal single-mode law's g(n) = 3, 15, 105 over the pseudo-coherent comparison's own g(n),
    # as the paper's Table I compares them
    bars = gn.series[0]
    assert bars.data["x"].tolist() == [2.0, 3.0, 4.0]
    model = np.array([3.0, 15.0, 105.0]) / ref
    np.testing.assert_allclose(bars.data["y"], model, rtol=1e-12)
    assert gn.y.label == "enhancement over the comparison source"
    # the measured enhancements, and the light's own g(n) under each harmonic's conditions over the comparison's
    # (Table I: 2.94, 14.5 and 62.7, the fourth harmonic's light at the reduced g4 = 69)
    pts = {se.label.text: se.data["y"] for se in gn.series if se.kind == "scatter"}
    np.testing.assert_allclose(pts["measured enhancement"], c["measured_enhancement"])
    light = np.asarray(c["measured_gn"], float) / ref
    np.testing.assert_allclose(pts["the light's g(n) over the comparison's"], light)
    np.testing.assert_allclose(light, [2.94, 14.5, 62.7], atol=0.05)
    v = s.observable.validity
    z = {ch.name: ch for ch in v.checks}
    ls = light * np.hypot(np.asarray(c["measured_gn_sigma"], float) / np.asarray(c["measured_gn"], float),
                          ref_s / ref)
    for k, (q, m, e) in enumerate(zip((2, 3, 4), c["measured_enhancement"], c["measured_enhancement_sigma"])):
        law = z[f"g({q}) of the driver's law against the measured enhancement, in standard errors"]
        assert law.value == pytest.approx((model[k] - m) / e)
        own = z[f"the measured enhancement of H{q} against the light's g({q}) over the comparison's, in standard "
                f"errors"]
        assert own.value == pytest.approx((m - light[k]) / math.hypot(e, ls[k]))
    # the fourth harmonic misses the ideal law by 4.1 standard errors; the light's own g(n) agrees with every
    # measured enhancement within 1.32 (-0.81, -0.92 and 1.32)
    assert [ch.status for ch in v.checks if "driver's law" in ch.name] == ["inside", "inside", "outside"]
    assert z["g(4) of the driver's law against the measured enhancement, in standard errors"].value > 4.0
    assert [ch.status for ch in v.checks if "light's g" in ch.name] == ["inside"] * 3
    assert max(abs(ch.value) for ch in v.checks if "light's g" in ch.name) < 1.32
    assert v.status == "outside" and "the response's regime is assumed" in v.model
    assert any("against the ideal law they do not" in t for t in s.observable.footnotes)


def test_rasputnyi_shot_exponents_are_the_source_datas():
    """The exponents of the shot-resolved BSV yields the LN and a-Si presets check the model against: each shot's yield
    against its own peak intensity, least squares in log-log below 2 TW/cm² (above it the yields saturate), over the
    Source Data of Figs. 3e-h and 4c,d; and the range of the shots' intensities."""
    from pathlib import Path

    from ultrafastq.expdata.rasputnyi import load_fig3
    from ultrafastq.qhhg.bsv_solid_hhg import RASPUTNYI
    data = Path(__file__).resolve().parents[1] / "docs" / "data" / "rasputnyi2024"
    files = {("ln", 4): "fig3e_bsv_H4", ("ln", 5): "fig3f_bsv_H5", ("ln", 6): "fig3g_bsv_H6", ("ln", 7): "fig3h_bsv_H7",
             ("asi", 5): "fig4c_aSi_bsv_H5", ("asi", 7): "fig4d_aSi_bsv_H7"}
    packaged = load_fig3()
    ends: dict = {"ln": [], "asi": []}
    for (film, q), stem in files.items():
        x, y = np.loadtxt(data / f"{stem}_yield_vs_intensity.csv", delimiter=",", skiprows=1, usecols=(0, 1),
                          unpack=True)
        if film == "ln":                                     # the packaged dataset holds the same shots, value for value
            np.testing.assert_allclose(packaged[q]["bsv"][0], x)
            np.testing.assert_allclose(packaged[q]["bsv"][1], y)
        low = (x < 2.0) & (y > 0)
        assert low.sum() >= 15
        slope = np.polyfit(np.log(x[low]), np.log(y[low]), 1)[0]
        assert slope == pytest.approx(RASPUTNYI[f"exponents_{film}_bsv_shots"][q], abs=0.005), (film, q, slope)
        ends[film] += [float(x.min()), float(x.max())]
    for film in ("ln", "asi"):
        lo, hi = RASPUTNYI[f"shot_intensity_range_{film}_tw_cm2"]           # as stored: 0.53, 13.6
        assert lo == pytest.approx(min(ends[film]), abs=0.005) and hi == pytest.approx(max(ends[film]), rel=1e-3)
    # the presets state them, with the record they came from
    for name, film, orders in (("rasputnyi2024-LN", "ln", (4, 5, 6, 7)), ("rasputnyi2024-aSi", "asi", (5, 7))):
        c = Scenario.preset(name).to_dict()["conditions"]
        assert [float(v) for v in c["shot_exponents"]] == [RASPUTNYI[f"exponents_{film}_bsv_shots"][q]
                                                             for q in orders]


def test_the_yield_scan_marks_the_stated_operating_point_only():
    ln = figure("rasputnyi2024-LN", Scenario.preset("rasputnyi2024-LN")).viz_scene.observable.panel("yield")
    asi = figure("rasputnyi2024-aSi", Scenario.preset("rasputnyi2024-aSi")).viz_scene.observable.panel("yield")
    # the stated operating point, and the damage intensity where the scan ends
    assert [m.label.source for m in ln.marks] == ["driver.mean_intensity_wcm2", "conditions.damage_intensity_wcm2"]
    assert ln.marks[0].at[0] == pytest.approx(0.69e12) and ln.marks[1].at[0] == pytest.approx(3e12)
    assert ln.marks[1].role == "critical"
    assert asi.marks == ()
    sc = Scenario.preset("rasputnyi2024-LN")
    exps = [float(p) for p in sc.to_dict()["conditions"]["coherent_exponents"]]
    lines = [s for s in ln.series if s.kind == "line"]
    assert [s.label.text for s in lines] == [f"H{q} (exponent {p:.3g})" for q, p in zip((4, 5, 6, 7), exps)]
    assert max(float(np.max(s.data["x"])) for s in lines) == pytest.approx(3e12)
    # the yield at the stated intensity is single-mode BSV's enhancement of a power law I^p: 2^p Γ(p + ½)/√π
    for s, p in zip(lines, exps):
        y_at = np.interp(np.log(0.69e12), np.log(s.data["x"]), np.log(s.data["y"]))
        assert math.exp(y_at) == pytest.approx(2 ** p * math.gamma(p + 0.5) / math.sqrt(math.pi), rel=2e-2)
    # the measured BSV/coherent enhancement, in the panel's units, and the check that it is overstated (✕)
    meas = next(s for s in ln.series if s.kind == "scatter")
    assert meas.label.text == "measured BSV/coherent"
    obs = figure("rasputnyi2024-LN", sc).viz_scene.observable
    dev = next(c for c in obs.validity.checks if c.name.startswith("largest |log₁₀(model/measured)|"))
    assert dev.status == "outside" and dev.value > 1.0 and obs.validity.status == "outside"


def test_the_tips_statistics_are_their_functions():
    from ultrafastq.strong_field import tip_statistics as T
    from ultrafastq.theory import bsv_photoemission_statistics
    s = figure("target/tip/multiphoton", KINDS["target/tip/multiphoton"]).viz_scene
    bars = s.observable.panel("pn").series[0]
    pe = np.asarray(bsv_photoemission_statistics("bsv", 0.27, 4, n_modes=1)["pe"], float)
    np.testing.assert_allclose(bars.data["y"], pe[pe > 1e-16])
    s = figure("target/tip/metal_emission", KINDS["target/tip/metal_emission"]).viz_scene
    st = T.electron_statistics(T.stored_curve(), 13.0 * T._VNM, 1.0, 1.0)
    bars = s.observable.panel("pn").series[0]
    pmf = np.asarray(st["pmf"], float)
    np.testing.assert_allclose(bars.data["y"], pmf[pmf > 1e-16])


def test_a_counter_records_the_emitted_electrons():
    s = figure("detector/electron_counter", KINDS["detector/electron_counter"]).viz_scene
    names = [x.label.text for x in s.observable.panel("pn").series if x.label is not None]
    assert "through the counter" in names


def test_a_spectrometer_records_the_spectrum():
    s = figure("detector/spectrometer", KINDS["detector/spectrometer"]).viz_scene
    names = [x.label.text for x in s.observable.panel("spectra").series if x.label is not None]
    assert "as the spectrometer records it" in names


def test_outline_mode_draws_the_closed_forms_and_names_the_call():
    from ultrafastq.semiclassical import cutoff_energy
    sc = Scenario.preset("argon-bsv")
    s = X.explain_scene(sc, observable="outline")
    o = s.observable
    assert isinstance(o, Card) and o.kind == "outline" and s.modes["observable"] == "outline"
    hc = cutoff_energy(sc.target.ionization_potential, sc.driver.E0_au, sc.driver.omega_au) / sc.driver.omega_au
    assert [m.at[0] for m in o.marks] == [pytest.approx(hc)]
    assert "experiment.run_experiment" in o.lines[0].text
    s = X.explain_scene(Scenario.preset("h2plus-bsv"), observable="outline")
    assert any("LCAO" in m.label.text for m in s.observable.marks)


# ---------------------------------------------------------------------------------------------------------------------
# one colour per element
# ---------------------------------------------------------------------------------------------------------------------

def _children(a):
    out = [a]
    for c in a.get_children():
        out += _children(c)
    return out


def _all_axes(ax):
    out = [ax]
    for c in ax.child_axes:
        out += _all_axes(c)
    return out


def _colour(art):
    for get in ("get_color", "get_facecolor", "get_edgecolor"):
        f = getattr(art, get, None)
        if f is None:
            continue
        c = np.asarray(f(), dtype=object)
        if c.dtype == object and c.size == 1 and isinstance(c.item(), str):
            return to_rgba(c.item())[:3]
        arr = np.asarray(f(), float).reshape(-1, 4) if np.size(f()) else None
        if arr is not None and arr.size:
            return tuple(arr[0][:3])
    return None


@pytest.mark.parametrize("key", ["argon-bsv", "kern2026", "spasibko2017", "rasputnyi2024-LN",
                                 "driver/two_colour", "target/tip/multiphoton", "driver/coherent", "heimerl2024"])
def test_one_colour_per_element_across_the_panels(key):
    sc = KINDS[key] if key in KINDS else Scenario.preset(key)
    fig = figure(key, sc)
    s = fig.viz_scene
    colours = {k.id: to_rgba(k.colour)[:3] for k in s.key}
    roles = {k.role: k.id for k in s.key}
    top = fig.axes[0]
    parts = {a.get_gid(): a for a in top.child_axes}
    seen: dict[str, set] = {}
    for where in ("explain:mechanism", "explain:observable"):
        for ax in _all_axes(parts[where]):
            for art in _children(ax):
                gid = art.get_gid() if hasattr(art, "get_gid") else None
                if isinstance(gid, str) and gid.startswith("element:"):
                    eid = gid.partition(":")[2]
                    assert eid in colours, (where, eid)
                    c = _colour(art)
                    if c is not None:
                        seen.setdefault(eid, set()).add(tuple(round(v, 3) for v in c))
                        assert np.allclose(c, colours[eid], atol=2e-3), (where, eid, c, colours[eid])
    # the setup's beams carry the same colours as the key
    from ultrafastq.viz.style import colour_of
    for b in s.setup.beams:
        if b.carries in roles:
            assert to_rgba(colour_of(b.carries, "notebook"))[:3] == colours[roles[b.carries]]
    # the driver appears, in its colour, in every drawn panel whose view depicts it (cards state, they do not draw)
    drawn = [p for p in (s.mechanism, s.observable) if not isinstance(p, Card)]
    depicts = [p for p in drawn if any(x.element == "driver" for x in list(p.series()) + list(p.marks()))]
    if key in ("argon-bsv", "kern2026", "rasputnyi2024-LN", "driver/two_colour"):
        assert len(depicts) == len(drawn) == 2
    if drawn:
        assert "driver" in seen or not depicts


def test_the_explain_scene_validates_tags_against_the_key():
    s = figure("argon-bsv", Scenario.preset("argon-bsv")).viz_scene
    tagged = s.tagged()
    assert {e for _, e, _ in tagged} <= {k.id for k in s.key}
    assert any(w == "mechanism" and e == "driver" for w, e, _ in tagged)
    assert any(w == "observable" and e == "driver" for w, e, _ in tagged)
    assert any(w == "observable" and e == "harmonic" for w, e, _ in tagged)
    bad = ExplainScene(title="t", description="d", setup=s.setup, mechanism=s.mechanism, observable=s.observable,
                       modes=s.modes, key=tuple(k for k in s.key if k.id != "harmonic"))
    with pytest.raises(ValueError, match="not in the key"):
        bad.validate()


# ---------------------------------------------------------------------------------------------------------------------
# the cache and the budget
# ---------------------------------------------------------------------------------------------------------------------

def test_a_second_draw_computes_nothing():
    sc = Scenario.preset("argon-bsv")
    X.clear_cache()
    a = X.explain_scene(sc)
    assert len(X.cache_info()["computed"]) == 1
    b = X.explain_scene(sc)
    assert len(X.cache_info()["computed"]) == 1                    # served from the cache
    assert "from the cache" in b.notes[-1] and "computed in" in a.notes[-1]
    ya, yb = (o.observable.panel("spectra").series[0].data["y"] for o in (a, b))
    assert np.array_equal(ya, yb)
    c = X.explain_scene(sc.with_(n_cycles=6.0))                     # a new fingerprint computes again
    assert len(X.cache_info()["computed"]) == 2
    assert not np.array_equal(c.observable.panel("spectra").series[0].data["y"], ya)


@pytest.mark.parametrize("key", ["driver/coherent", "driver/amplitude_squeezed", "driver/two_colour",
                                 "target/material/sbe", "target/material/phenomenological",
                                 "target/material/perturbative", "target/tip/multiphoton",
                                 "target/tip/metal_emission", "target/free_field/none", "argon-bsv"])
def test_the_plans_computed_rows_stay_within_their_budget(key):
    """The rows computed within 0.5 s, with a factor-3 margin, on a warm process;
    argon-bsv runs its eight intensity nodes over the scenario's 8 cycles at 248 points per cycle (about 1 s
    on one idle core; 4 cycles measured), so its budget is 3 s."""
    import time
    sc = KINDS[key] if key in KINDS else Scenario.preset(key)
    d = sc.to_dict()
    X.explain_scene(sc)                                             # warm (compilation, the stored curves)
    X.clear_cache()
    t0 = time.perf_counter()
    _out, mode, secs = X._observable(sc, d, list(sc.unstated()), "auto", X._kind_table(sc))
    assert mode == "computed"
    assert time.perf_counter() - t0 < (3.0 if key == "argon-bsv" else 1.5), (key, secs)


# ---------------------------------------------------------------------------------------------------------------------
# results, setups and answers
# ---------------------------------------------------------------------------------------------------------------------

def test_a_result_that_records_its_inputs_is_explained():
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import GasJet
    out = run_experiment(BSVDriver(1), GasJet(0.579), 0.0534, 0.057, n_samples=6, n_cycles=4, pts_per_cycle=120)
    fig = viz.explain(out)
    s = fig.viz_scene
    s.validate()
    assert s.modes == {"setup": "drawn", "mechanism": "computed", "observable": "given"}
    assert s.mechanism.view == "intensity_ensemble" and s.observable.view == "experiment"
    plt.close(fig)
    typed = run_experiment(BSVDriver(1), GasJet(0.579), 0.0534, 0.057, n_samples=6, n_cycles=4, pts_per_cycle=120,
                           typed=True)
    assert X.explain_scene(typed).modes["observable"] == "given"


def test_a_setup_with_the_runs_values_is_explained():
    from ultrafastq.drivers import CoherentDriver
    from ultrafastq.media import GasJet
    s = X.explain_scene((CoherentDriver(), GasJet(0.579)), mean_intensity_wcm2=1e14, wavelength_nm=800.0)
    s.validate()
    assert s.modes == {"setup": "drawn", "mechanism": "computed", "observable": "computed"}
    assert s.mechanism.view == "three_step"
    s = X.explain_scene((CoherentDriver(), GasJet(0.579)))
    assert s.modes["observable"] == "outline" and "mean_intensity_wcm2" in s.observable.lines[0].text


@pytest.mark.parametrize("obj", [42, "argon-bsv", np.zeros(3), {"harmonics": [1, 2]}])
def test_explain_refuses_what_it_does_not_take(obj):
    with pytest.raises(NotDrawable, match="viz.explain takes a scenario"):
        X.explain_scene(obj)


def test_questions_explain_draws_the_answer_with_its_route_validity():
    from ultrafastq import questions
    sc = KINDS["target/tip/metal_emission"]
    ans = questions.ask("electron_number_statistics", sc, mean_electrons=1.0)
    fig = questions.explain("electron_number_statistics", sc, mean_electrons=1.0)
    s = fig.viz_scene
    s.validate()
    assert s.modes["observable"] == "given"
    o = s.observable
    assert o.view == "answer:electron_number_statistics"
    # the answer's own diagnostics with the route's
    from ultrafastq.viz.result_views.validity import answer_validity
    assert o.validity == answer_validity(ans)
    names = [c.name for c in o.validity.checks]
    assert len(names) == len(ans.validity.diagnostics) + len(ans.route_validity.diagnostics) + 1
    assert names[-1] == "verdict" and o.validity.word == ans.validity.verdict
    assert o.panels[0].x.label == "electron-number g2"            # what the value is, not "value"
    assert o.panels[0].series[0].role == "electron"                  # a tip's answer is about electrons
    lo, hi = ans.interval
    vals = o.panels[0].series
    assert any(np.isclose(float(np.ravel(v.data["x"])[0]), float(ans.value)) for v in vals if "x" in v.data)
    plt.close(fig)


def test_explain_scenes_round_trip_through_json():
    s = figure("spasibko2017", Scenario.preset("spasibko2017")).viz_scene
    d = s.to_dict()
    import json
    back = viz.Scene.from_dict(json.loads(json.dumps(d)))
    assert isinstance(back, ExplainScene)
    back.validate()
    assert back.modes == s.modes and [k.id for k in back.key] == [k.id for k in s.key]
    assert back.notes == s.notes


# ---------------------------------------------------------------------------------------------------------------------
# the slow routes, computed
# ---------------------------------------------------------------------------------------------------------------------

def test_the_1d_tdse_observable_is_computed_on_its_grid():
    s = X.explain_scene(KINDS["target/atom/tdse1d"])
    assert s.modes["observable"] == "computed"
    assert s.observable.view == "experiment" and "TDSE1D" in (s.observable.title or "")


def test_h2plus_bsv_is_computed():
    """The molecule's single trajectory at the mean intensity in the 3D partial-wave solver (about 45 s): its burst
    ratio's minimum lies in the k R = π bracket, the LCAO prediction drawn beside it; the badge is at its edge, since
    the drive is a coherent proxy at the mean intensity, neither the driver's law nor its pulse."""
    s = X.explain_scene(Scenario.preset("h2plus-bsv"))
    assert s.modes == {"setup": "drawn", "mechanism": "computed", "observable": "computed"}
    o = s.observable
    assert o.view == "observable:two_centre_minimum"
    first, *rest = o.validity.checks
    assert first.name.startswith("minimum inside") and first.status == "inside"
    assert [c.status for c in rest] == ["edge"] and rest[0].name == "the driver's law"
    assert o.validity.status == "edge" and o.validity.word == "coherent proxy at ⟨I⟩"
    ratio = o.panel("ratio")
    lo, hi = [m for m in ratio.marks if m.kind == "span"][0].at
    q_min = [m for m in ratio.marks if m.label.text.startswith("solver's minimum")][0].at[0]
    assert lo <= q_min <= hi
    # one cue per quantity: the bracket's LCAO edges in the harmonic colour (dotted, dashed), the minimum in ink
    edges = {m.label.text.split(":")[0]: (m.role, m.style) for m in ratio.marks if m.label.text.startswith("Ω =")}
    assert edges == {"Ω = k²/2": ("harmonic", "dotted"), "Ω = Ip + k²/2": ("harmonic", "dashed")}


@pytest.mark.convergence
def test_the_3d_tdse_observable_is_computed():
    """The 3D TDSE atom's spectrum (minutes): run in the convergence tier."""
    s = X.explain_scene(KINDS["target/atom/tdse3d"])
    assert s.modes["observable"] == "computed" and s.observable.view == "experiment"


def test_an_answers_mechanism_is_drawn_at_the_answers_drive():
    """The mechanism of an explained Answer is drawn at the drive its route used (the solid-state
    question's 0.2 I_bd of ZnO, notebook 4.12), not at the scenario's own driver, which the setup panel says the answer
    did not use; a drive of another kind (the molecular question's sine) leaves the scenario's."""
    from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec
    from ultrafastq.viz.explain import _with_drive, explain_scene
    sc = Scenario.preset("lemieux2025").with_(
        driver=DriverSpec("bsv", 1e12, omega_au=45.5634 / 3250, n_cycles=8.0, params={"n_modes": 1}),
        target=TargetSpec("material", "ZnO:Gamma-M", "sbe"), label="lemieux2025 completed")
    drive = {"kind": "bsv", "mean_intensity_wcm2": 2.25e11, "wavelength_nm": 3250.0, "n_cycles": 8.0, "n_modes": 1.0}
    m = _with_drive(sc, drive)
    assert m.driver.mean_intensity_wcm2 == 2.25e11 and m.driver.kind == "bsv" and sc.driver.mean_intensity_wcm2 == 1e12
    assert m.driver.omega_au == pytest.approx(45.5634 / 3250, rel=1e-4)
    mech = explain_scene(m, observable="outline").mechanism
    assert mech.view == "band_transitions"
    e0 = next(lab for lab in mech.parameters if lab.text.startswith("E0"))
    assert e0.value == pytest.approx(math.sqrt(2.25e11 / 3.50944758e16), rel=1e-4)
    assert _with_drive(sc, {"kind": "sine", "intensity_wcm2": 1e14, "n_cycles": 1.25}) is sc
