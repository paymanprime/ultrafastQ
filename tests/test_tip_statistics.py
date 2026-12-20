"""The electron statistics of a metal tip (strong_field.tip_statistics)."""
import json
import math
from pathlib import Path

import numpy as np

from ultrafastq.expdata.nanotip_bsv_emission import electron_distribution
from ultrafastq.strong_field import tip_statistics as T

DATA = Path(T.__file__).resolve().parents[1] / "benchmarks" / "data" / "tip" / "tungsten_1600nm.json"


def _curve(key):
    d = json.loads(DATA.read_text())
    c = d["curves"][key]
    return {"F": np.array(c["F"]), "J": np.array(c["J"]), "omega": d["omega_au"], "W": 4.5 / 27.211386, "EF": c["EF_ev"] / 27.211386}


def test_multiphoton_limit_is_the_gamma_mixed_poisson_law():
    F = np.geomspace(0.3, 40.0, 48) * T._VNM
    st = T.electron_statistics({"F": F, "J": (F / F[0]) ** 8, "omega": 0.0285, "W": 0.165, "EF": 0.33}, 3.0 * T._VNM, 0.27, 1.0, n_max=200)
    ref = electron_distribution(0.27, order=4, n_modes=1, n_max=200)
    g2 = math.exp(math.lgamma(8.5) + math.lgamma(0.5) - 2 * math.lgamma(4.5))
    assert abs(st["g2"] / g2 - 1) < 1e-3 and abs(st["fano"] - (1 + 0.27 * (g2 - 1))) < 0.05
    assert np.max(np.abs(st["pmf"][:66] / ref[:66] - 1)[ref[:66] > 1e-8]) < 1e-3


def test_stored_curves_and_the_operating_point():
    d = json.loads(DATA.read_text())
    assert set(d["curves"]) == {"EF9_bw0", "EF9_bw0.09", "EF11_bw0", "EF11_bw0.09"}
    c0, cb = _curve("EF9_bw0"), _curve("EF9_bw0.09")
    # the current rises by about 20 decades, with channel-closing dips (the n-photon thresholds rise with the
    # ponderomotive energy) that the bandwidth makes fewer and shallower
    d0, db = np.diff(np.log(c0["J"])), np.diff(np.log(cb["J"]))
    assert np.log10(cb["J"][-1] / cb["J"][0]) > 15
    assert np.sum(db <= 0) < np.sum(d0 <= 0) and db.min() > d0.min()
    n0, nb = len(T.operating_fields(c0, 4.0)), len(T.operating_fields(cb, 4.0))
    assert n0 > 1 and nb > 1                                             # the operating point stays ambiguous
    st = T.electron_statistics(cb, 4.0 * T._VNM, 1.0, 1.0)
    assert 1.0 < st["g2"] < 183.9                                       # below the pure N = 4 law: the order falls at strong shots


def test_tip_target_kind():
    from ultrafastq.scenario import TargetSpec
    t = TargetSpec("tip", "tungsten", "metal_emission", {"work_function_ev": 4.5, "fermi_energy_ev": 9.0, "local_field_vnm": 4.0}).build()
    assert t["work_function_ev"] == 4.5 and t["rel_bandwidth_fwhm"] == 0.0
