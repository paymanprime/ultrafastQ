"""Run_experiment records its inputs as plain data, elements are described and rebuilt (only the library's drawable
classes and the helpers printed on their cards, checked before anything is imported), and setup_of draws the setup of a
run."""

import json
import subprocess
import sys

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ultrafastq import run_experiment, viz  # noqa: E402
from ultrafastq.drivers import BSVDriver  # noqa: E402
from ultrafastq.media import GasJet, SBEMedium  # noqa: E402
from ultrafastq.media.sbe_multiband import rice_mele_chain  # noqa: E402
from ultrafastq.serialization import describe_element, element_from_description, plain  # noqa: E402
from ultrafastq.utils import E0_au_to_intensity_wcm2, omega_au_to_wavelength_nm  # noqa: E402
from ultrafastq.viz.adapters import NotDrawable, registry  # noqa: E402
from ultrafastq.viz.adapters.examples import example_object  # noqa: E402

KW = dict(n_samples=4, n_cycles=4, pts_per_cycle=60)


@pytest.fixture(scope="module")
def run():
    return run_experiment(BSVDriver(n_modes=2), GasJet(Ip=0.5), 0.065, 0.057, **KW)


def test_run_experiment_records_its_inputs(run):
    inp = run["inputs"]
    assert inp["driver"] == describe_element(BSVDriver(n_modes=2))
    assert inp["medium"]["class"] == "ultrafastq.media.targets.GasJet" and inp["medium"]["params"]["Ip"] == 0.5
    assert (inp["mean_E0_au"], inp["omega_au"], inp["n_samples"]) == (0.065, 0.057, 4)
    assert inp["mode"] == "auto" and inp["damage_policy"] == "clip" and inp["estimator"] is None
    assert inp["medium_kwargs"] == {"n_cycles": 4, "pts_per_cycle": 60}
    back = json.loads(json.dumps(inp))                                      # plain data: a JSON round trip
    assert back == inp
    assert list(run)[-1] == "inputs" and list(run)[-2] == "validity"       # added after validity


def test_inputs_record_takes_no_rng_and_keeps_an_estimator_dict():
    out = run_experiment(BSVDriver(n_modes=2), GasJet(Ip=0.5), 0.065, 0.057, rng=np.random.default_rng(3),
                         estimator={"method": "importance", "n_boot": 8}, **KW)
    assert "rng" not in out["inputs"] and "n_jobs" not in out["inputs"]
    assert out["inputs"]["estimator"] == {"method": "importance", "n_boot": 8}


def test_the_inputs_record_leaves_the_results_unchanged():
    a = run_experiment(BSVDriver(n_modes=2), GasJet(Ip=0.5), 0.065, 0.057, rng=np.random.default_rng(1), **KW)
    b = run_experiment(BSVDriver(n_modes=2), GasJet(Ip=0.5), 0.065, 0.057, rng=np.random.default_rng(1), **KW)
    assert np.array_equal(a["spectrum"], b["spectrum"]) and a["inputs"] == b["inputs"]


def test_describe_and_rebuild_every_driver_and_medium_with_plain_parameters():
    rebuilt = 0
    for key, entry in registry().items():
        if key.startswith("ultrafastq.viz.") or entry.family not in ("drivers", "media", "detectors", "channels",
                                                                      "sources"):
            continue
        obj = example_object(entry.example)
        d = json.loads(json.dumps(describe_element(obj)))
        assert d["class"] == key
        if d["opaque"]:
            continue
        back = element_from_description(d)
        assert type(back) is type(obj)
        assert describe_element(back) == d, key
        rebuilt += 1
    assert rebuilt >= 75


def test_opaque_parameters_are_reported_not_rebuilt():
    med = SBEMedium(rice_mele_chain())
    d = describe_element(med)
    assert "hamiltonian" in d["opaque"]
    with pytest.raises(ValueError, match="hamiltonian"):
        element_from_description(d)
    assert plain(lambda x: x) == {"opaque": "function"}
    assert plain(np.zeros(20_000))["opaque"].startswith("ndarray")
    assert plain({"a": (1, 2.5, None), "b": 1 + 2j}) == {"mapping": {"a": {"tuple": [1, 2.5, None]},
                                                                      "b": {"complex": [1.0, 2.0]}}}


def test_nested_elements_are_described_and_rebuilt():
    from ultrafastq.measure import EMCCDModel, PixelGrid, ReadoutNoise
    cam = EMCCDModel(grid=PixelGrid(shape=(16,)), noise=ReadoutNoise(sigma=2.0, cic=0.01))
    d = json.loads(json.dumps(describe_element(cam)))
    assert d["params"]["noise"]["element"]["class"] == "ultrafastq.measure.arrays.ReadoutNoise"
    back = element_from_description(d)
    assert back.noise.sigma == 2.0 and back.grid.shape == (16,)


@pytest.mark.parametrize("path", ["os.system", "subprocess.Popen", "ultrafastq.viz.setup.Setup",
                                  "ultrafastq.release.bump", "ultrafastq.media.targets.np",
                                  "ultrafastq.scenario.Scenario", "builtins.eval"])
def test_rebuild_refuses_classes_outside_the_registry(path):
    with pytest.raises(ValueError, match="refusing to rebuild"):
        element_from_description({"class": path, "params": {}, "opaque": []})


def test_rebuild_checks_the_path_before_any_import():
    """In a subprocess: a refused description imports no module it names."""
    code = ("import sys, ultrafastq; from ultrafastq.serialization import element_from_description as f\n"
            "before = set(sys.modules)\n"
            "for p in ('zzz_not_a_module.Thing', 'xml.dom.minidom.Node', 'ultrafastq.zzz.Thing'):\n"
            "    try:\n        f({'class': p, 'params': {}, 'opaque': []})\n"
            "    except ValueError:\n        pass\n"
            "print(sorted(m for m in set(sys.modules) - before if 'zzz' in m or m.startswith('xml.dom')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.stdout.strip().splitlines()[-1] == "[]", out.stderr[-2000:]


def test_typed_result_keeps_inputs():
    t = run_experiment(BSVDriver(n_modes=2), GasJet(Ip=0.5), 0.065, 0.057, typed=True, **KW)
    assert t["inputs"]["driver"]["class"] == "ultrafastq.drivers.sources.BSVDriver"
    assert "inputs" in t and "inputs" in t.extra


def test_setup_of_draws_the_run(run):
    s = viz.setup_of(run)
    sc = s.scene()
    assert [e.id for e in sc.elements] == ["bsv_driver", "gas_jet"]
    labs = {lab.source: lab for lab in sc.find("bsv_driver").labels}
    i = labs["run_experiment.mean_E0"]
    lam = labs["run_experiment.omega"]
    assert i.provenance == "set" and lam.provenance == "set"
    assert i.value == pytest.approx(E0_au_to_intensity_wcm2(0.065))
    assert lam.value == pytest.approx(omega_au_to_wavelength_nm(0.057))
    assert "n_samples = 4" in sc.legend[-1]
    ax = viz.draw(s)
    plt.close(ax.figure)
    s2 = viz.setup_of({"inputs": json.loads(json.dumps(run["inputs"]))})      # from a result read back from JSON
    assert s2.roles() == s.roles()


def test_setup_of_draws_an_opaque_element_as_a_placeholder(run):
    inputs = dict(run["inputs"], medium=describe_element(SBEMedium(rice_mele_chain())))
    sc = viz.setup_of({"inputs": inputs}).scene()
    ph = sc.find("sbemedium")
    assert ph.look == "placeholder" and ph.glyph == "placeholder"
    note = [lab.text for lab in ph.labels if lab.role == "note"][0]
    assert "hamiltonian" in note and "opaque" in note
    assert sc.find("bsv_driver").look == "normal"                            # the rest is drawn


def test_setup_of_a_result_without_its_inputs_says_why():
    with pytest.raises(NotDrawable, match="no inputs record"):
        viz.setup_of({"harmonics": np.arange(3), "spectrum": np.ones(3)})
    with pytest.raises(NotDrawable, match="no inputs record"):
        viz.setup_of({"inputs": {"mean_E0_au": 0.05}})
