"""The 32 result views. Each view is drawn from an example its producer made (``viz.testing.RESULT_EXAMPLES``), and its
drawn data are checked against the object; dispatch by class and by a dict's keys,
the validity badges read from the producers' statements (never ✓ without a check) and the setup strip from its four
sources."""

import json
import math

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.viz import Card, NotDrawable, Scene  # noqa: E402
from ultrafastq.viz.mechanisms.registry import resolve_path  # noqa: E402
from ultrafastq.viz.result_views import (  # noqa: E402
    PROVIDED,
    RESULT_VIEWS,
    STRIP_MAX,
    badge_of,
    list_result_views,
    result_scene,
    result_view_for,
)
from ultrafastq.viz.result_views.schemas import BOHR_UM, joint_scale  # noqa: E402
from ultrafastq.viz.testing import RESULT_EXAMPLES, result_example  # noqa: E402

_CACHE: dict = {}


def example(name):
    if name not in _CACHE:
        _CACHE[name] = result_example(name)
    return _CACHE[name]


def scene(name, **extra):
    obj, opts = example(name)
    sc = result_scene(obj, **{**opts, **extra})
    sc.validate()
    return obj, sc


def series_of(panel, source_part=None, kind=None):
    return [s for s in panel.series if (source_part is None or source_part in s.source)
            and (kind is None or s.kind == kind)]


# ---------------------------------------------------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------------------------------------------------

def test_the_registry_holds_32_views_in_three_groups():
    assert len(RESULT_VIEWS) == 32 and set(RESULT_EXAMPLES) == set(RESULT_VIEWS)
    groups = {g: [v.name for v in list_result_views(group=g) if v.provider == "ultrafastq.viz"]
              for g in ("schema", "report", "function")}
    assert [len(groups[g]) for g in ("schema", "report", "function")] == [8, 18, 6]
    assert set(PROVIDED) == {"detector_reconstruction", "inference_result"}
    with pytest.raises(ValueError, match="unknown group"):
        list_result_views(group="nope")


def test_every_view_names_classes_builders_and_producers_that_exist():
    import ultrafastq.expdata  # noqa: F401 - producers of layer 4, named by the views
    import ultrafastq.questions  # noqa: F401
    for v in RESULT_VIEWS.values():
        module, _, fn = v.builder.partition(":")
        assert callable(getattr(__import__(module, fromlist=[fn]), fn)), v.name
        for path in v.classes:
            assert isinstance(resolve_path(path), type), (v.name, path)
        for p in v.producers:
            assert resolve_path(p) is not None, (v.name, p)
        for p in v.dicts:
            assert callable(resolve_path(p)), (v.name, p)
        assert v.anchor.endswith(f"[{v.name}]")


def test_the_coverage_map_draws_the_18_report_classes_with_result_views():
    cov = viz.coverage()
    results = {d.name: d.detail for d in cov.values() if d.decision == "result"}
    assert len(results) == 18
    for name, view in results.items():
        assert name in RESULT_VIEWS[view].applies_to, (name, view)


# ---------------------------------------------------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(RESULT_EXAMPLES))
def test_every_example_dispatches_to_its_view(name):
    obj, _ = example(name)
    assert result_view_for(obj).name == name
    assert [v.name for v in list_result_views(obj)] == [name]


def test_the_dict_signatures_match_their_producers_only():
    for name in ("experiment", "trajectories", "force_panels", "buildup_result", "rabbitt_trace", "schmidt_weights"):
        obj, _ = example(name)
        hits = [v.name for v in RESULT_VIEWS.values() if v.keys and v.keys <= set(obj)]
        assert hits == [name], (name, hits)
    from ultrafastq.expdesign import schmidt_mode_decomposition
    other = schmidt_mode_decomposition(np.diag([1.2, 1.0, 0.9, 0.8]))
    assert result_view_for(other).name == "schmidt_weights"          # the second producer of the same view


def test_ambiguous_and_unknown_dicts_and_arrays_are_refused_with_the_reason():
    a, _ = example("rabbitt_trace")
    b, _ = example("schmidt_weights")
    with pytest.raises(NotDrawable, match="ambiguous") as exc:
        viz.draw({**a, **b})
    assert "rabbitt_trace" in str(exc.value) and "schmidt_weights" in str(exc.value)
    with pytest.raises(NotDrawable, match="no result view draws a dict") as exc:
        viz.draw({"weights": [0.5, 0.5]})
    assert "schmidt_weights" in str(exc.value) and "lacks schmidt_number" in str(exc.value)
    with pytest.raises(NotDrawable, match="plot_sideband_comb"):
        viz.draw(np.ones(5))


def test_a_run_and_its_typed_result_draw_the_same_figure():
    run, _ = example("experiment")
    typed, _ = example("spectrum")
    a, b = result_scene(run), result_scene(typed)
    assert (a.view, b.view) == ("experiment", "spectrum")
    sa, sb = a.panel("spectra").series, b.panel("spectra").series
    assert len(sa) == len(sb) == 2
    assert np.array_equal(sa[0].data["x"], sb[0].data["x"]) and sa[0].role == sb[0].role == "harmonic"
    assert [m.label.text for m in a.panel("spectra").marks] == [m.label.text for m in b.panel("spectra").marks]
    assert a.validity == b.validity and a.strip is not None and b.strip is not None


def test_viz_draw_renders_a_result_and_records_it():
    run, _ = example("experiment")
    ax = viz.draw(run)
    try:
        rec = ax.figure.viz_record
        # the run's nodes reach above argon's barrier suppression: ✕, as viz.explain of the same run says
        assert rec["kind"] == "result" and rec["view"] == "experiment" and rec["badge"] == "outside" and rec["strip"]
        gids = {a.get_gid() for a in ax.child_axes}
        assert "strip" in gids and "panel:spectra" in gids
        assert any(t.get_gid() == "badge" and t.get_text() == "✕ outside validity" for t in ax.texts)
    finally:
        plt.close("all")


# ---------------------------------------------------------------------------------------------------------------------
# what is drawn equals what the object holds
# ---------------------------------------------------------------------------------------------------------------------

def _check_spectrum(obj, sc):
    p = sc.panel("spectra")
    ens, mf = p.series
    S = np.asarray(obj["spectrum"], float)
    C = np.asarray(obj["classical_spectrum"], float)
    scale = joint_scale(S, C)
    h = np.asarray(obj["harmonics"], float)
    idx = np.searchsorted(h, ens.data["x"])
    assert np.allclose(ens.data["y"], np.maximum(S[idx] / scale, 1e-10))
    assert np.allclose(mf.data["y"], np.maximum(C[idx] / scale, 1e-10)) and mf.style == "dashed"
    assert max(ens.data["y"]) / max(mf.data["y"]) == pytest.approx(S.max() / C.max())     # joint: the ratio is kept
    cuts = sorted(m.at[0] for m in p.marks)                              # the knees, not the −25 dB ends
    assert cuts == pytest.approx(sorted([obj["cutoff_knee"], obj["classical_cutoff_knee"]]))
    end = next(lab for lab in sc.parameters if "−25 dB" in lab.text)     # printed: the ends of the fall-off
    assert f"H{obj['cutoff']:.1f}" in end.text and f"H{obj['classical_cutoff']:.1f}" in end.text
    stems, heads = sc.panel("nodes").series                              # stems from zero to each node's weight
    assert np.array_equal(heads.data["y"], np.asarray(obj["weights"], float))
    assert np.array_equal(stems.data["y1"], heads.data["y"]) and not np.any(stems.data["y0"])


def _check_gaussian_result(obj, sc):
    for k in range(min(obj.n_modes, 6)):
        V = np.asarray(obj.cov)[2 * k:2 * k + 2, 2 * k:2 * k + 2]
        lam = np.linalg.eigvalsh(0.5 * (V + V.T))
        line = sc.panel(f"mode{k}").series[0]
        mu = np.asarray(obj.mean)[2 * k:2 * k + 2]
        r2 = (line.data["x"] - mu[0]) ** 2 + (line.data["y"] - mu[1]) ** 2
        assert r2.max() / 2 == pytest.approx(lam[1], rel=1e-9) and r2.min() / 2 == pytest.approx(lam[0], rel=1e-6)
    rows = sc.panel("variances").series
    pts = [s for s in rows if s.kind == "scatter"]
    assert len(pts) == obj.n_modes


def _check_certification(obj, sc):
    pt = series_of(sc.panel("test"), kind="scatter")[0]                 # a log axis draws points
    assert pt.data["x"][0] == pytest.approx(obj.p_value)
    assert sc.validity.word == (f"certified at {100 * obj.confidence:g} %" if obj.certified else
                                f"not certified at {100 * obj.confidence:g} %")
    assert sc.validity.status == ("inside" if obj.certified else "outside")


def _check_design_estimate(obj, sc):
    p = sc.panel("estimate")
    seg = series_of(p, kind="segments")[0]
    pt = series_of(p, kind="scatter")[0]
    assert obj.band[0] <= obj.value <= obj.band[1]
    assert (seg.data["x0"][0], seg.data["x1"][0]) == (obj.band[0], obj.band[1]) and pt.data["x"][0] == obj.value


def _check_helicity_spectrum(obj, sc):
    bars = sc.panel("yields").series[0]
    want = [obj.yield_photon_counting[int(q)] for q in obj.orders]
    assert np.allclose(bars.data["y"], want)
    assert sorted(m.at[0] for m in sc.panel("yields").marks) == sorted(obj.forbidden_orders)
    for q in obj.forbidden_orders:
        for k, v in obj.forbidden_ratio[q].items():
            assert any(lab.value == pytest.approx(v) and f"[{q}]['{k}']" in lab.source for lab in sc.parameters)
    g2 = sc.panel("g2").series[0]                                         # the mixture's g² per order, drawn
    assert np.allclose(g2.data["y"], [obj.g2_mixture[int(q)] for q in g2.data["x"]])
    pc = np.array([obj.yield_photon_counting[int(q)] for q in obj.forbidden_orders])
    mf = np.array([obj.yield_mean_field[int(q)] for q in obj.forbidden_orders])
    assert not np.allclose(pc, mf, rtol=1e-6)                             # the quantum mode tells them apart


def _check_chain_response(obj, sc):
    line = sc.panel("squeezing").series[0]                               # (½ − V_min)/g², independent of g
    want = (0.5 - np.asarray(obj.min_variance)) / obj.coupling ** 2
    assert np.allclose(line.data["y"], want) and np.allclose(line.data["x"], obj.omega_grid)
    gap = [m for m in sc.panel("squeezing").marks if m.kind == "vline"]
    assert gap and gap[0].at[0] == pytest.approx(obj.gap)
    q_gap = [m for m in sc.panel("spectrum").marks if m.kind == "vline"]   # the gap in harmonic orders, gap/ω
    assert q_gap and q_gap[0].at[0] == pytest.approx(obj.gap / obj.drive["omega"])
    assert any(lab.source == "ChainResponse.drive" for lab in sc.parameters)


def _check_propagation_record(obj, sc):
    # each curve starts at the entrance state the record holds, drawn at z = 0
    ent = dict(obj.entrance)
    assert set(ent) == {"coherence", "purity", "min_variance"} and ent["coherence"] == pytest.approx(1.0)
    loss, = sc.panel("coherence").series                                 # 1 − C on a log axis
    coh = np.concatenate([[ent["coherence"]], np.asarray(obj.coherence)])
    # a loss of exactly zero (the entrance) is left off the log axis, not drawn at a floor
    want = np.where(1.0 - coh > 0.0, 1.0 - coh, np.nan)
    assert np.allclose(loss.data["y"], want, equal_nan=True) and np.isnan(loss.data["y"][0])
    z = np.concatenate([[0.0], np.asarray(obj.z) * BOHR_UM])
    assert np.allclose(loss.data["x"], z) and sc.panel("coherence").x.limits[0] == 0.0
    pur, = sc.panel("purity").series                                     # photon units: the record holds n̄
    pur_z = np.concatenate([[ent["purity"]], np.asarray(obj.purity)])
    assert obj.n_photons and np.allclose(pur.data["y"], pur_z) and np.all(pur_z <= 1.0)
    var, = sc.panel("variance").series
    assert np.allclose(var.data["y"], np.concatenate([[ent["min_variance"]], np.asarray(obj.min_variance)]))
    vac = [m for m in sc.panel("variance").marks if m.kind == "hline"][0]
    assert vac.at[0] == pytest.approx(0.5 / obj.n_photons)               # the vacuum in mean-field units


def _check_mode_spectrum(obj, sc):
    line = sc.panel("modes").series[0]
    assert np.allclose(line.data["y"], obj.mode_number)
    assert sc.panel("modes").marks[0].at[0] == pytest.approx(obj.mode_number_lowgain)


def _check_drive_samples(obj, sc):
    w = np.asarray(obj.weights)
    assert float(w.sum()) - 1.0 == pytest.approx(0.0, abs=1e-12)
    mean_mark = sc.panel("intensities").marks[0]
    assert mean_mark.at[0] == pytest.approx(2.5, abs=1e-12)                      # n̄ + ½ for the Wigner draws, n̄ = 2
    draws = sc.panel("draws").series[0]
    assert np.allclose(draws.data["x"], np.real(obj.points[:, 0])) and np.allclose(draws.data["c"], w)
    assert sc.strip is not None and sc.strip.elements[0].labels[0].text == "BSV driver"


def _check_drive_estimate(obj, sc):
    pt = series_of(sc.panel("estimate"), kind="scatter")[0]
    assert pt.data["x"][0] == pytest.approx(2.0, abs=1e-12) and pt.data["x"][0] == pytest.approx(np.real(obj.value))


def _check_unfolding(obj, sc):
    meas, unf, truth = sc.panel("distributions").series
    assert np.array_equal(meas.data["y"], obj.measured) and np.array_equal(unf.data["y"], obj.unfolded)
    assert np.array_equal(truth.data["y"], example("unfolding")[1]["truth"]) and truth.style == "dashed"
    reg = next(lab for lab in sc.parameters if lab.text.startswith("regularization"))
    assert reg.provenance == "stated" and reg.value == obj.regularization


def _check_mixture_moments(obj, sc):
    mean = next(lab for lab in sc.parameters if lab.text.startswith("|mean|"))
    assert mean.value == pytest.approx(2.0 * math.exp(-0.3 / 2), rel=1e-12)       # GAWBS: the mean shrinks by e^{−σ²/2}


def _check_propagation_result(obj, sc):
    vmin = next(lab for lab in sc.parameters if lab.text.startswith("minimum variance"))
    assert vmin.value == pytest.approx(0.8 * 0.5 * math.exp(-1.0) + 0.2 / 2, rel=1e-12)    # ηV + (1 − η)/2
    assert [e.labels[0].text for e in sc.strip.elements] == ["rotation", "loss"]


def _check_response_batch(obj, sc):
    lines = series_of(sc.panel("samples"), kind="line")
    data = np.abs(np.asarray(obj.data["harmonic_intensities"]))
    assert len(lines) == data.shape[0] + 1 and np.allclose(lines[0].data["y"], data[0])
    dots = series_of(sc.panel("samples"), kind="scatter")              # six samples on 20 orders: a point at each
    assert len(dots) == data.shape[0] and np.allclose(dots[0].data["x"], obj.meta["orders"])
    amp = np.asarray(obj.data["harmonic_amplitudes"])
    assert np.allclose(data, np.abs(amp) ** 2, rtol=1e-10, atol=0)


def _check_validity_report(obj, sc):
    pts = series_of(sc.panel("diagnostics"), kind="scatter")             # a point on the log axis
    assert pts[0].role == ("good" if obj.diagnostics["truncation_ratio"][2] else "critical")
    assert pts[0].data["x"][0] == pytest.approx(obj.diagnostics["truncation_ratio"][0])
    assert sc.panel("diagnostics").y.ticks[0][1] == "|next correction|/|value| (limit 0.1)"
    assert sc.validity.status == "inside" and obj.passed


def _check_route_result(obj, sc):
    from ultrafastq.ensembles.ordering import normal_moment
    pt = series_of(sc.panel("value"), kind="scatter")[0]
    assert pt.data["x"][0] == pytest.approx(normal_moment("bsv", 2.0, 2), abs=1e-9)
    assert sc.panel("value").marks[0].at[0] == 14.0                      # the closed form 3n̄² + n̄, dashed
    assert sc.validity.status == "inside" and sc.validity.checks
    names = [t for _, t in sc.panel("corrections").y.ticks]
    neg = [k for k, c in obj.corrections.items() if np.real(np.asarray(c).reshape(-1)[0]) < 0]
    assert neg and all(any(n.startswith(k.replace("_", " ")) and "negative" in n for n in names) for k in neg)


def _check_observable_result(obj, sc):
    pt = series_of(sc.panel("value"), kind="scatter")[0]
    assert pt.data["x"][0] == pytest.approx(math.exp(-1.0) / 2, rel=1e-15)


def _check_markov_report(obj, sc):
    bar = sc.panel("markov").series[0]
    assert bar.data["x1"][0] == pytest.approx(0.02 / 1.0)
    # the flatness was not supplied: an assumption, not a passed check
    assert sc.validity.status == "edge" and sc.validity.word == "flat bath assumed"
    assert [c.status for c in sc.validity.checks] == ["inside", "edge"]
    assert len(sc.panel("markov").y.ticks) == 1 and "flat (white) bath is assumed" in sc.footnotes[0]
    assert {lab.provenance for lab in sc.parameters} == {"stated"}


def _check_open_result(obj, sc):
    fill, line = sc.panel("expect").series[:2]
    y = np.real(obj.expect["P_e"])
    se = np.asarray(obj.sampling_error["standard_error"]["P_e"])
    assert np.allclose(line.data["y"], y) and np.allclose(fill.data["upper"] - fill.data["lower"], 2 * np.abs(se))


def _check_few_mode_fit(obj, sc):
    from ultrafastq.viz.result_views.reports import _lorentz
    assert sorted(np.round(obj.frequencies, 1)) == [-2.0, 3.0]
    fit = [s for s in sc.panel("fit").series if "fitted model" in s.source][0]
    assert np.allclose(fit.data["y"], _lorentz(obj, fit.data["x"]))
    data = [s for s in sc.panel("fit").series if s.kind == "scatter"][0]
    x, y = example("few_mode_fit")[1]["x"], example("few_mode_fit")[1]["y"]
    assert np.array_equal(data.data["y"], y)
    assert np.std(y - _lorentz(obj, x)) == pytest.approx(0.02, rel=0.15)         # the fit leaves the example's noise
    hist = sc.panel("history").series[0]
    assert list(hist.data["x"]) == [n for n, _ in obj.history] and hist.data["y"][-1] < hist.data["y"][0]


def _check_mqed_report(obj, sc):
    eta, nth = obj.transmissivity, obj.thermal_occupation
    assert obj.added_noise == pytest.approx((1 - eta) * (0.5 + nth), rel=1e-12)
    bars = series_of(sc.panel("tests"), kind="segments")                 # what the report tests, against its tolerance
    values = [b.data["x1"][0] for b in bars if b.weight == "beam"]
    ticks = [b.data["x0"][0] for b in bars if b.weight == "thin"]
    assert values == pytest.approx([obj.deviation, obj.dispersion]) and ticks == pytest.approx([obj.tolerance] * 2)
    pts = series_of(sc.panel("channel"), kind="scatter")
    assert [p.data["x"][0] for p in pts] == pytest.approx([1 - eta, obj.added_noise])
    assert all("holds" not in c.name for c in sc.validity.checks) and "assumed, not checked" in sc.validity.model


def _check_hybrid_diagnostics(obj, sc):
    state = example("hybrid_diagnostics")[1]["state"]
    w = sc.panel("schmidt").series[0].data["y"]
    assert np.allclose(w, np.asarray(state.schmidt())[:w.size]) and w.sum() == pytest.approx(1.0)
    pts = series_of(sc.panel("truncation"), kind="scatter")
    assert pts[0].data["x"][0] == pytest.approx(obj.field_top_population) and 1e-8 < obj.field_top_population < 1e-6
    assert pts[1].data["x"][0] == pytest.approx(abs(obj.step_convergence.change)) and obj.step_convergence.converged


def _check_compatibility(obj, sc):
    assert not obj and obj.checked and obj.reasons == ("mode 1: label 5 != 7",)
    kinds = [e.kind for e in sc.panel("specs").edges]
    assert kinds == ["match", "mismatch"]
    assert sc.validity.status == "outside"


def _check_amortized_gaussian(obj, sc):
    std = np.sqrt(np.diag(obj.cov))
    segs = [series_of(sc.panel(f"posterior{i}"), kind="segments")[0] for i in range(std.size)]   # one axis each
    assert np.allclose([s.data["x1"][0] - s.data["x0"][0] for s in segs], 4 * std)
    printed = [lab.value for lab in sc.parameters if lab.text.startswith("σ(")]
    assert np.allclose(printed, std[:len(printed)])
    truth = example("amortized_gaussian")[1]["truth"]
    marks = [sc.panel(f"posterior{i}").marks[0] for i in range(std.size)]
    assert [m.at[0] for m in marks] == pytest.approx(list(truth)) and {m.role for m in marks} == {"quiet"}


def _check_inverse_problem(obj, sc):
    chi2 = next(lab.value for lab in sc.parameters if lab.text.startswith("χ²"))
    theta = np.array([series_of(sc.panel(f"parameters{i}"), kind="scatter")[0].data["x"][0] for i in range(4)])
    lines = series_of(sc.panel("data"), kind="line")                    # one trace per sideband, not joined
    assert len(lines) == np.asarray(obj.forward(theta)).shape[0] == 3
    assert sc.footnotes == ("The posterior mode given to the view (fit=).",)
    resid = (np.asarray(obj.forward(theta)).reshape(-1) - np.asarray(obj.data).reshape(-1)) / obj.sigma
    assert chi2 == pytest.approx(float(np.sum(resid ** 2)), rel=1e-6)


def _check_detector_model(obj, sc):
    from ultrafastq.states import coherent_pn
    povm = example("detector_model")[1]["povm"]
    E = np.asarray(povm.elements(obj.n_max))
    a = float(obj.alphas[3])
    want = E @ np.asarray(coherent_pn(a, obj.n_max))
    lines = sc.panel("predicted").series
    i = int(np.where(np.isclose(lines[0].data["x"], a ** 2))[0][0])     # against the probe's photon number |α|²
    assert [s.data["y"][i] for s in lines] == pytest.approx(list(want))
    assert sum(s.data["y"][i] for s in lines) == pytest.approx(1.0, abs=1e-6)
    assert [lab.label.text for lab in lines] == ["no click", "click"] and {s.role for s in lines} == {"quantum"}


def _check_trajectories(obj, sc):
    pts = sc.panel("returns").series[0].data["y"]
    assert np.nanmax(pts) == pytest.approx(3.1760, abs=2e-3)                     # its grid; the exact root 3.17314 Up
    assert any(m.at[0] == pytest.approx(3.17) for m in sc.panel("returns").marks)


def _check_force_panels(obj, sc):
    spread = sc.parameters[0].value
    assert spread == obj["return_energy_spread_up"]
    assert sc.panel("excursions").title.endswith(f"{obj['return_energy_spread_up']:.3f} U_p")
    assert sc.panel("excursions").title.startswith("E_ret(E₀ + δE) − E_ret(E₀ − δE)")      # a ± δE span, not an SD


def _check_buildup_result(obj, sc):
    t = np.asarray(obj["times"])
    n = sc.panel("mean_n").series[0].data["y"]
    assert np.allclose(n, np.sinh(2 * 0.3 * t) ** 2, atol=1e-6)                    # the mechanism view's anchor: sinh²(2|B|t)


def _check_rabbitt_trace(obj, sc):
    assert sc.panel("trace").title.startswith(f"visibility = {obj['visibility']:.3f}")
    assert np.allclose(sc.panel("trace").series[0].data["y"], obj["signal"])


def _check_schmidt_weights(obj, sc):
    w = np.asarray(obj["weights"])
    assert obj["schmidt_number"] == pytest.approx(1.0 / np.sum(w ** 2), rel=1e-9)
    assert np.allclose(sc.panel("weights").series[0].data["y"], w[:12])


CHECKS = {name[len("_check_"):]: fn for name, fn in globals().items() if name.startswith("_check_")}
CHECKS["experiment"] = _check_spectrum


@pytest.mark.parametrize("name", sorted(RESULT_VIEWS))
def test_view_checks(name):
    obj, sc = scene(name)
    CHECKS[name](obj, sc)
    assert sc.caption.startswith("made by ")
    assert Scene.from_dict(json.loads(json.dumps(sc.to_dict()))) == sc


def test_every_view_has_a_check():
    assert set(CHECKS) == set(RESULT_VIEWS)


# ---------------------------------------------------------------------------------------------------------------------
# badges
# ---------------------------------------------------------------------------------------------------------------------

def test_badges_read_the_average_validity_statement():
    v = badge_of({"validity": {"status": "bright-limit", "notes": ["a k-photon observable is overstated"]}})
    assert (v.status, v.word) == ("edge", "bright limit") and "overstated" in v.model
    assert badge_of({"validity": {"status": "exact", "notes": []}}).status == "inside"
    assert badge_of({"validity": {"status": "outside"}}).status == "outside"
    assert badge_of({"validity": {"status": "unknown"}}).status == "unknown"
    none = badge_of({"harmonics": [1]})
    assert (none.status, none.word) == ("unknown", "no validity statement") and not none.checks


def test_a_run_has_one_badge_wherever_it_is_drawn():
    """A run of the ensemble engine is badged by its own nodes' limits in every figure that draws it: the result view,
    ``plot_experiment``'s badge and the explanation's observable read the same checks, each once."""
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import GasJet
    from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    out = run_experiment(BSVDriver(n_modes=1), GasJet(Ip=0.5), intensity_wcm2_to_E0_au(1.5e14),
                         wavelength_nm_to_omega_au(800.0), n_samples=10)
    v = badge_of(out)
    names = [c.name for c in v.checks]
    assert v.status == "outside" and "top node I/I_BSI" in names and "the cutoffs of the fall-off" in names
    top = next(c for c in v.checks if c.name == "top node I/I_BSI")
    assert top.status == "outside" and top.value > 1.0
    assert result_scene(out).validity.status == v.status
    scene_ = viz.explain_scene(out)
    obs = scene_.observable.validity
    assert obs.status == v.status and sorted(c.name for c in obs.checks) == sorted(names), "the same checks, once"
    try:
        ax = viz.plot_experiment(out)
        badges = [t.get_text() for t in ax.texts if t.get_gid() == "badge"]
        assert len(badges) == 1 and badges[0].startswith("✕ outside validity\ntop node I/I_BSI = ")
    finally:
        plt.close("all")


def test_badges_read_validity_reports():
    from ultrafastq.qo_core.types import RouteResult, ValidityReport
    ok = badge_of(ValidityReport({"t": (1e-3, 0.1, True)}, "valid", "fine"))
    assert ok.status == "inside" and ok.word == "valid"
    bare = badge_of(ValidityReport({}, "valid"))
    assert bare.status == "unknown" and bare.word == "no diagnostics"          # never ✓ without a check
    assert badge_of(ValidityReport({}, "marginal")).status == "edge"
    assert badge_of(ValidityReport({}, "invalid")).status == "outside"
    assert badge_of(ValidityReport({}, "unassessed")).status == "unknown"
    assert badge_of(ValidityReport({}, "not applicable")).status == "outside"
    failed = badge_of(ValidityReport({"t": (0.5, 0.1, False)}, "valid"))
    assert failed.status == "outside"                                          # a failed diagnostic is not valid
    # a marginal verdict over a failed diagnostic is badged as the verdict, the diagnostic keeping its ✕
    marginal = badge_of(ValidityReport({"t": (0.5, 0.1, False)}, "marginal"))
    assert marginal.status == "edge" and marginal.word == "marginal"
    assert [c.status for c in marginal.checks if c.name != "verdict"] == ["outside"]
    r = RouteResult("x", "normal", 1.0, validity=ValidityReport({}, "marginal", "bright limit"))
    assert badge_of(r).status == "edge" and badge_of(RouteResult("x", "normal", 1.0)).status == "unknown"


def test_badges_read_markov_mqed_compatibility_hybrid_and_certification():
    from ultrafastq.hybrid.state import HybridDiagnostics
    from ultrafastq.modes import Mode, compatible
    from ultrafastq.open_systems.generators import MarkovReport
    from ultrafastq.results import Certification
    assert (badge_of(MarkovReport.unchecked()).status, badge_of(MarkovReport.unchecked()).word) == ("edge", "assumed")
    # an unsupplied flatness is assumed, not checked: ! with its word; supplied, ✓
    assert (badge_of(MarkovReport.from_bath(0.02, 1.0)).status,
            badge_of(MarkovReport.from_bath(0.02, 1.0)).word) == ("edge", "flat bath assumed")
    assert badge_of(MarkovReport.from_bath(0.02, 1.0, flatness=0.01)).status == "inside"
    assert badge_of(MarkovReport.from_bath(0.5, 1.0)).status == "outside"
    spec = (Mode("frequency", 3),)
    assert badge_of(compatible(None, spec)).status == "unknown"
    assert badge_of(compatible(spec, spec)).status == "inside"
    assert badge_of(compatible(spec, (Mode("frequency", 4),))).status == "outside"
    assert badge_of(HybridDiagnostics(2, 0.0, 1e-9, 0.0, "dense")).status == "inside"
    assert badge_of(HybridDiagnostics(2, 0.0, 9.5e-7, 0.0, "dense")).status == "edge"
    assert badge_of(HybridDiagnostics(2, 0.0, 1e-4, 0.0, "dense")).status == "outside"
    cert = Certification(test="t", statistic=3.0, p_value=0.01, certified=True)
    assert (badge_of(cert).status, badge_of(cert).word) == ("inside", "certified at 95 %")
    no = Certification(test="t", statistic=0.3, p_value=0.4, certified=False)
    assert (badge_of(no).status, badge_of(no).word) == ("outside", "not certified at 95 %")


@pytest.mark.parametrize("name", sorted(RESULT_VIEWS))
def test_never_a_tick_without_a_check(name):
    obj, sc = scene(name)
    if sc.validity.status == "inside":
        assert sc.validity.checks, name
    assert sc.validity == badge_of(obj)


def _all_axes(fig):
    out, todo = [], list(fig.axes)
    while todo:
        ax = todo.pop()
        out.append(ax)
        todo.extend(getattr(ax, "child_axes", ()))
    return out


@pytest.mark.parametrize("name", sorted(RESULT_EXAMPLES))
def test_neighbouring_ticks_never_read_the_same(name):
    """A linear axis labels its ticks with as many digits as tell them apart."""
    obj, opts = example(name)
    fig = viz.draw(obj, **opts).figure
    try:
        fig.canvas.draw()
        for ax in _all_axes(fig):
            if not ax.axison:
                continue
            for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
                texts = [t.get_text() for t in labels if t.get_text().strip() and t.get_visible()]
                assert len(texts) == len(set(texts)), (name, texts)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# the strip
# ---------------------------------------------------------------------------------------------------------------------

def test_the_strip_from_the_inputs_record_names_the_run():
    run, _ = example("experiment")
    sc = result_scene(run)
    names = [e.labels[0].text for e in sc.strip.elements]
    assert names == ["BSV driver", "gas jet"] and sc.strip.beams[0].carries == "driver"
    driver = sc.strip.elements[0]
    assert [lab.source for lab in driver.labels[1:]] == ["run_experiment.mean_E0", "run_experiment.omega"]
    assert all(lab.provenance == "set" for lab in driver.labels[1:])
    assert result_scene(run, strip=False).strip is None
    old = {k: v for k, v in run.items() if k != "inputs"}                   # a run that does not record its inputs
    sc_old = result_scene(old)
    assert sc_old.strip is None and sc_old.caption.endswith("setup not recorded")


def test_the_strip_from_a_record_from_meta_and_from_the_caller():
    obj, sc = scene("propagation_result")
    assert [e.glyph for e in sc.strip.elements] == ["box", "box"]
    assert [lab.text for lab in sc.strip.elements[1].labels] == ["loss", "attenuator"]
    _, sd = scene("drive_samples")
    assert sd.strip.elements[0].glyph == "bsv_source"
    from ultrafastq.drivers import CoherentDriver
    from ultrafastq.measure import Spectrometer
    from ultrafastq.media import GasJet
    o, opts = example("open_result")
    given = result_scene(o, setup=(CoherentDriver(), GasJet(0.579), Spectrometer()))
    assert [e.labels[0].text for e in given.strip.elements][0].lower().startswith("coherent")
    assert len(given.strip.elements) == 3 and not given.caption.endswith("setup not recorded")
    assert result_scene(o).strip is None and result_scene(o).caption.endswith("setup not recorded")


def test_a_long_chain_elides_its_middle():
    from ultrafastq.channels import GaussianChannel, propagate
    from ultrafastq.gaussian_multimode import MultimodeGaussianState
    st = MultimodeGaussianState(np.zeros(2), 0.5 * np.eye(2))
    r = propagate(st, [GaussianChannel.loss([0.99]) for _ in range(9)], record=True)
    sc = result_scene(r)
    assert len(sc.strip.elements) == 5 <= STRIP_MAX
    elided = [b for b in sc.strip.beams if b.label is not None]
    assert len(elided) == 1 and elided[0].label.text == "… 4 more"
    ax = viz.render(sc)
    try:
        assert any(t.get_gid() == "strip_elided" and t.get_text() == "… 4 more"
                   for a in ax.child_axes for t in a.texts)
    finally:
        plt.close("all")


# ---------------------------------------------------------------------------------------------------------------------
# the scene additions
# ---------------------------------------------------------------------------------------------------------------------

def test_cards_state_their_fields_and_round_trip():
    from ultrafastq.viz import Axis, Label, Mark
    need = Card("needs", "the observable needs", (Label("n_modes: unstated; Scenario.with_(...)", None, None,
                                                          "driver.params.n_modes", "unstated", "card"),))
    from ultrafastq.viz.scene import _validate_card
    _validate_card("v", need)
    bad = Card("needs", "x", (Label("a note", None, None, "a free text", "computed", "card"),))
    with pytest.raises(ValueError, match="names at least one unstated field"):
        _validate_card("v", bad)
    outline = Card("outline", "spectrum", (Label("ask(...): 11.6 s", None, None, "questions.ask", "computed", "card"),),
                   marks=(Mark("vline", (28.5,), Label("H28.5", 28.5, None, "semiclassical.cutoff_energy",
                                                        "computed", "card"), element="driver"),),
                   axis=Axis("harmonic order", limits=(0, 60)))
    _validate_card("v", outline)
    from ultrafastq.viz.scene import _card_from_dict, _card_to_dict
    assert _card_from_dict(json.loads(json.dumps(_card_to_dict(outline)))) == outline


def test_frame_sets_hold_at_most_60_frames():
    from ultrafastq.viz import FrameSet
    _, sc = scene("observable_result")
    from ultrafastq.viz.mechanisms import mechanism_scene
    frame = mechanism_scene(None, "photon_ladder", kind="thermal", nbar=1.0)
    fs = FrameSet("demo", "nbar", (1.0,), (frame,))
    fs.validate()
    assert FrameSet.from_dict(json.loads(json.dumps(fs.to_dict()))).values == (1.0,)
    with pytest.raises(ValueError, match="at most 60"):
        FrameSet("demo", "nbar", tuple(range(61)), (frame,) * 61).validate()
    with pytest.raises(ValueError, match="values for"):
        FrameSet("demo", "nbar", (1.0, 2.0), (frame,)).validate()


def test_expdata_provides_its_views():
    """expdata registers the two views PROVIDED names when it is imported: the detector reconstruction (its report's
    badge from its own statement, its elements and the probes' fit) and the posterior of an inference."""
    import ultrafastq.expdata  # noqa: F401
    from ultrafastq.expdata import (
        click_povm_model,
        mle_fit,
        posterior_sample,
        reconstruct_detector,
        sample_streaking_counts,
    )
    from ultrafastq.expdata.detector_tomography import probe_matrix
    from ultrafastq.measure import ClickDetector
    from ultrafastq.povm import from_click_detector
    names = {v.name: v for v in list_result_views()}
    for n in PROVIDED:
        assert n in names and names[n].provider == "ultrafastq.expdata"
    povm = from_click_detector(ClickDetector(efficiency=0.6))
    alphas = np.sqrt(np.linspace(0.05, 6.0, 40))
    truth = click_povm_model(0.6, 12)
    F = probe_matrix(alphas, 12) @ truth.T
    T, rep = reconstruct_detector(povm.adjoint(alphas, 12), F, model=truth)
    assert result_view_for(rep).name == "detector_reconstruction"
    sc = result_scene(rep, theta=T, alphas=alphas, frequencies=F)
    sc.validate()
    assert sc.validity.status == "inside" and sc.validity.word == "identified"
    for k, s in enumerate(sc.panel("elements").series):
        np.testing.assert_array_equal(s.data["y"], T[k])
    fit = [s for s in sc.panel("fit").series if s.kind == "line"]
    np.testing.assert_allclose(fit[0].data["y"], (probe_matrix(np.sort(alphas), 12) @ T.T)[:, 0])
    # an under-determined reconstruction is badged as such
    few = np.sqrt(np.array([0.1, 0.11, 0.12]))
    T2, rep2 = reconstruct_detector(povm.adjoint(few, 12), probe_matrix(few, 12) @ truth.T,
                                    allow_underdetermined=True)
    assert badge_of(rep2).status == "outside" and badge_of(rep2).word == "not identified"
    # the posterior
    from ultrafastq import quantum_streaking as Q
    from ultrafastq.states import GaussianState
    st = GaussianState.squeezed_vacuum(0.3).displaced(0.5)
    delays = np.linspace(0, 4 * 2 * np.pi / 0.057, 96)
    data = sample_streaking_counts(Q.streaking_trace(st, delays, omega=0.057, coupling=0.08, sigma0_sq=0.01), 300,
                                   np.random.default_rng(1))
    post = posterior_sample(data, n_samples=600, burn=200, rng=np.random.default_rng(2))
    assert result_view_for(post).name == "inference_result"
    sc = result_scene(post, fit=mle_fit(data), truth=0.27, data=data)
    sc.validate()
    p = sc.panel("posterior")
    span = [m for m in p.marks if m.kind == "span"][0]
    assert span.at == pytest.approx(post["v_min_ci_95"])
    assert sc.validity.word == "no validity statement"


# ---------------------------------------------------------------------------------------------------------------------
# the drawn values against their sources
# ---------------------------------------------------------------------------------------------------------------------

def test_a_linear_axis_takes_one_notation():
    """2.5e-4 beside 1.75e-3, not beside 0.00175: an axis is scientific when any of its ticks needs it."""
    from ultrafastq.viz.mechanism_render import _linear_formatter, _tick
    fig, ax = plt.subplots()
    try:
        ax.set_xlim(0.0, 1.8e-3)
        f = _linear_formatter()
        ax.xaxis.set_major_formatter(f)
        locs = [0.0, 2.5e-4, 5e-4, 1e-3, 1.25e-3, 1.75e-3]
        f.set_locs(locs)
        # the drawn labels take the typographic minus, as matplotlib's own formatters
        assert [f(v) for v in locs] == ["0", "2.5e\u22124", "5e\u22124", "1e\u22123", "1.25e\u22123", "1.75e\u22123"]
        ax.set_xlim(0.0, 40000.0)
        f.set_locs([0.0, 10000.0, 35000.0])
        assert [f(v) for v in (0.0, 10000.0, 35000.0)] == ["0", "10000", "35000"]
        ax.set_xlim(-1.0, 1.0)
        f.set_locs([-1.0, -0.5, 0.0, 0.5, 1.0])
        assert [f(v) for v in (-1.0, -0.5, 0.0, 0.5, 1.0)] == ["\u22121", "\u22120.5", "0", "0.5", "1"]
    finally:
        plt.close(fig)
    assert _tick(0.00175) == "0.00175" and _tick(2.5e-4) == "2.5e-4"           # read back as numbers: ASCII


def test_the_detector_model_marks_probes_whose_tail_the_cutoff_misses():
    from ultrafastq.measure import ClickDetector
    from ultrafastq.povm import from_click_detector
    povm = from_click_detector(ClickDetector(efficiency=0.8), 1)
    assert povm.outcomes.labels == ("no click", "click")
    short = povm.adjoint(np.linspace(0.2, 2.4, 12), 12)                  # |α|² = 5.76 leaves 6e-3 beyond n = 12
    sc = result_scene(short, povm=povm)
    sc.validate()
    tail = [m for m in sc.panel("predicted").marks if "Poisson tail" in m.label.text]
    assert len(tail) == 1 and tail[0].role == "warning"
    assert next(lab for lab in sc.parameters if lab.text.startswith("largest Poisson tail")).value > 1e-3
    ok = result_scene(povm.adjoint(np.linspace(0.2, 2.4, 12), 20), povm=povm)
    assert not ok.panel("predicted").marks


def test_compatibility_draws_a_carrier_or_basis_mismatch_as_one():
    from ultrafastq.modes import Mode, compatible
    a = (Mode("frequency", 3), Mode("frequency", 5))
    for b in ((Mode("frequency", 3), Mode("time", 5)), (Mode("frequency", 3), Mode("frequency", 5, basis="hermite"))):
        sc = result_scene(compatible(a, b), specs=(a, b))
        assert [e.kind for e in sc.panel("specs").edges] == ["match", "mismatch"]
        texts = [n.label.text for n in sc.panel("specs").nodes]
        assert texts[0] == "mode 0: frequency 3" and texts[-1] in ("mode 1: time 5", "mode 1: frequency 5, hermite basis")
    uneven = result_scene(compatible(a, a[:1]), specs=(a, a[:1]))
    assert [e.kind for e in uneven.panel("specs").edges] == ["not compared"]


def test_an_estimate_is_named_by_its_moment_and_its_orderings():
    from ultrafastq.drivers import normal_order_moment
    samples, _ = example("drive_samples")
    est = normal_order_moment(samples, 2, 2)
    assert est.meta["moment"] == {"p": 2, "q": 2, "mode": 0, "ordering": "normal"}
    sc = result_scene(est)
    assert sc.panel("estimate").y.ticks[0][1] == "⟨a†²a²⟩"
    assert any(lab.text == "draws: Wigner (symmetric order); moment: normally ordered" for lab in sc.parameters)
    assert sc.panel("estimate").title == "estimate (no standard error: a deterministic quadrature)"


def test_a_batch_of_two_shots_names_them_and_draws_its_orders_as_points():
    """Two shots on two orders (a scan, notebook 4.3): each named in the batch's order, solid and dotted, a point at
    each order with a tick at it, and no ensemble mean when ``mean=False``."""
    from ultrafastq.qo_core import ResponseBatch
    from ultrafastq.viz.result_views.reports import response_batch
    data = {"harmonic_intensities": np.array([[1.0, 1e-3], [1.44, 2.99e-3]]), "ionization": np.array([1e-5, 2e-5])}
    b = ResponseBatch(data=data, meta={"orders": [1, 3]})
    parts = response_batch(b)
    lines = [s for s in parts.panels[0].series if s.kind == "line"]
    assert [s.label.text for s in lines] == ["sample 1", "sample 2", "unweighted mean of the samples"]
    assert [s.style for s in lines] == ["solid", "dotted", "dashed"]
    assert [s.kind for s in parts.panels[0].series].count("scatter") == 2
    assert parts.panels[0].x.ticks == ((1.0, "1"), (3.0, "3"))
    alone = response_batch(b, mean=False)
    assert [s.label.text for s in alone.panels[0].series if s.kind == "line"] == ["sample 1", "sample 2"]
    assert not alone.notes and "mean" not in alone.description
    assert any(lab.text == "ionization = 1.00e-5, 2.00e-5" for lab in alone.parameters)


def test_a_single_helicity_run_draws_no_statistics():
    """One run (a classical bicircular field, notebook 4.10) has no shots to give a g² or a sampling error: no g² panel,
    and a note that says why."""
    from dataclasses import replace

    from ultrafastq.viz.result_views.schemas import helicity_spectrum
    obj, _ = result_example("helicity_spectrum")
    parts = helicity_spectrum(replace(obj, n_samples=1))
    assert [p.id for p in parts.panels] == ["yields", "contrast"]
    assert any(n.startswith("One run") for n in parts.notes) and not any("random shots" in n for n in parts.notes)
    assert "g²" not in parts.description
    assert [p.id for p in helicity_spectrum(obj).panels] == ["yields", "contrast", "g2"]
