"""Presets of published experiments (every field sourced; stated values equal the records; unstated values marked and
refused by the question layer)."""
import numpy as np
import pytest

from ultrafastq.scenario import UNSTATED, DetectorSpec, DriverSpec, Scenario, list_presets, preset_notes

TAGS = ("stated:", "derived:", "assumption:", "unstated")
PRESETS = ["heimerl2024", "heimerl2025", "kern2026", "lemieux2025", "rasputnyi2024-LN", "rasputnyi2024-aSi", "spasibko2017", "theidel2024"]


def _leaves(sc: Scenario) -> dict:
    d = sc.to_dict(with_label=False)
    out = {}
    for part in ("driver", "target", "medium", "detector"):
        v = d[part]
        if v is None:
            out[part] = None
            continue
        for k, x in v.items():
            if k == "params":
                out.update({f"{part}.params.{p}": y for p, y in x.items()})
            else:
                out[f"{part}.{k}"] = x
    out.update({f"conditions.{k}": v for k, v in d["conditions"].items()})
    return out


# library scenarios (the scenarios predictions), held to the same field rules as the published ones
LIBRARY_PRESETS = ["argon-bsv", "h2plus-bsv"]


def test_every_field_of_every_preset_is_sourced():
    listed = {p["name"]: p for p in list_presets()}
    assert sorted(listed) == sorted(PRESETS + LIBRARY_PRESETS)
    assert all(listed[n]["reference"].startswith("ultrafastq: ") for n in LIBRARY_PRESETS)       # declared, not published
    assert not any(listed[n]["reference"].startswith("ultrafastq") for n in PRESETS)
    for name in PRESETS + LIBRARY_PRESETS:
        sc, notes = Scenario.preset(name), preset_notes(name)
        leaves = _leaves(sc)
        assert set(notes) == set(leaves), (name, set(leaves) ^ set(notes))
        for field, note in notes.items():
            assert note.startswith(TAGS), (name, field, note)
            if note.startswith("unstated"):
                assert leaves[field] is None, (name, field)
            if leaves[field] is None and field not in ("medium", "detector"):     # no medium / no detector model is meaningful
                assert note.startswith("unstated"), (name, field)
        assert set(sc.unstated()) == {f for f, n in notes.items() if n.startswith("unstated") and f not in ("medium", "detector")}
        assert Scenario.from_json(sc.to_json()).fingerprint() == sc.fingerprint()
    assert len({Scenario.preset(n).fingerprint() for n in PRESETS + LIBRARY_PRESETS}) == len(PRESETS + LIBRARY_PRESETS)


def test_stated_values_equal_the_records():
    from ultrafastq.benchmarks import get_benchmark
    from ultrafastq.qhhg.bsv_solid_hhg import RASPUTNYI
    ln = Scenario.preset("rasputnyi2024-LN")
    assert ln.target.param("thickness_um") == get_benchmark("rasputnyi2024").quantities["sample_thickness_um"]["value"]
    assert ln.target.param("band_gap_ev") == RASPUTNYI["ln_gap_ev"] and ln.driver.param("n_modes") == 1
    assert abs(ln.driver.wavelength - RASPUTNYI["wavelength_nm"]) < 1e-9 and abs(ln.driver.intensity_fwhm_fs - RASPUTNYI["bsv_duration_fs"]) < 1e-9
    assert ln.driver.mean_intensity_wcm2 == 0.69e12 and ln.condition("harmonic_orders") == tuple(RASPUTNYI["harmonics_ln"])
    h4 = Scenario.preset("heimerl2024")
    q4 = get_benchmark("heimerl2024").quantities
    assert h4.target.param("nonlinearity_order") == q4["nonlinearity_order"]["value"]
    assert h4.condition("mean_electrons_per_pulse") == q4["mean_electrons"]["value"]
    assert h4.condition("extreme_threshold_electrons") == q4["extreme_threshold"]["value"]
    h5 = Scenario.preset("heimerl2025")
    assert h5.condition("pulse_energy_range_nj") == tuple(get_benchmark("heimerl2025").quantities["pulse_energy_range_nj"]["value"])
    assert abs(h5.driver.wavelength - 1600.0) < 1e-9 and h5.target.species == "tungsten needle tip"
    k = Scenario.preset("kern2026")
    qk = get_benchmark("kern2026").quantities
    assert k.condition("mean_duration_fs") == qk["mean_duration_fs"]["value"] and k.condition("duration_std_fs") == qk["duration_std_fs"]["value"]
    assert Scenario.preset("spasibko2017").condition("harmonic_orders") == (2, 3, 4)


def test_templates_are_refused_until_filled():
    from ultrafastq.questions import QuestionNotApplicable, ask
    with pytest.raises(QuestionNotApplicable, match="unstated"):
        ask("ensemble_cutoff", Scenario.preset("heimerl2024"))
    asi = Scenario.preset("rasputnyi2024-aSi")
    assert asi.with_(mean_intensity_wcm2=1.0e12).unstated() == ["target.params.band_gap_ev"]
    with pytest.raises(ValueError, match="with_"):
        _ = asi.driver.E0_au
    with pytest.raises(ValueError):
        DriverSpec("coherent", 1e14)                                           # a forgotten carrier is still an error
    with pytest.raises(ValueError):
        DetectorSpec("homodyne", {"efficiency": UNSTATED})                     # only parameters declared statable may be unstated
    with pytest.raises(NotImplementedError):
        Scenario.preset("lemieux2025").driver.build()


def test_kern_weights_and_the_tip_model():
    from ultrafastq.applications.nanotip import NanotipMedium
    from ultrafastq.scenario import TargetSpec
    d = DriverSpec("bsv_schmidt", 1e12, omega_au=0.0285).build()                       # single-beam BSV, the default
    w = np.asarray(d.schmidt_weights)
    assert abs(w.sum() - 1) < 1e-12 and abs(1 / np.sum(w**2) - 1.0848) < 1e-3          # M_eff of the degenerate fit
    assert d.n_modes == pytest.approx(1 / np.sum(w**2))          # the intensity law of the participation number, not 25
    tw = DriverSpec("bsv_schmidt", 1e12, omega_au=0.0285, params={"statistics": "twin_beam"}).build()
    assert abs(1 / np.sum(np.asarray(tw.schmidt_weights) ** 2) - 1.5243) < 1e-3       # the twin-beam fit's
    from ultrafastq.drivers.sources import temporal_mode_layout
    assert temporal_mode_layout(d)[0] == w.size                                          # the samplers read the weights
    tip = TargetSpec("tip", "tungsten", "multiphoton", {"work_function_ev": 4.5, "enhancement": 5.0, "nonlinearity_order": UNSTATED}).build()
    assert isinstance(tip, NanotipMedium) and tip.work_function_ev == 4.5
