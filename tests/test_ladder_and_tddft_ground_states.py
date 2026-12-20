# SPDX-License-Identifier: MIT
"""The comparisons of the long runs returned on 2026-12-13 (docs/long_runs/2026-12-13_ladder_and_tddft_ground_states):
the TD-CASSCF ladder of helium with accepted runs and the ground states of neon and argon in Octopus and SALMON."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ultrafastq.benchmarks import limits
from ultrafastq.benchmarks.long_runs import SETS, TOPIC_SETS, set_checks
from ultrafastq.benchmarks.long_runs._common import analysis

ROOT = Path(__file__).resolve().parents[1]
SET = "ladder_and_tddft_ground_states"
HERE = ROOT / "docs" / "long_runs" / f"2026-12-13_{SET}"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{SET}_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_comparisons_of_the_runs():
    """Six comparisons with their metadata: four checks that pass and two limits of validity."""
    from ultrafastq.benchmarks.validation import _CHECK_META
    res = {r.check: r for r in set_checks(SET)}
    assert SETS[SET][:2] == ("2026-12-13", "ultrafastq 3.2.0") and len(res) == 6
    assert {r.benchmark for r in res.values()} == {"tdcasscf_ladder", "tddft_lines"}
    assert all(SET in TOPIC_SETS[t] for t in ("tdcasscf_ladder", "tddft_lines"))
    status = {n: limits.status(r.benchmark, n, bool(r.passed)) for n, r in res.items()}
    for n, r in res.items():
        assert (r.benchmark, n) in _CHECK_META and r.detail and r.expected, n
        assert r.passed == (status[n] == "check"), n               # every check passes; what does not hold is a limit
    assert sorted(n for n, s in status.items() if s == "limit") == ["cas_2_5_against_cas_2_9_within_1db",
                                                                   "octopus_and_salmon_p_levels_within_5_millihartree"]
    # the ladder: accepted runs, converged in the step, 2.0 dB apart with H9 carrying it
    assert res["runs_accepted_with_the_step_on_the_resolved_modes"].computed == pytest.approx(4.76e-4, rel=1e-2)
    assert res["active_spaces_converged_in_the_step"].computed == pytest.approx(2.71e-4, rel=1e-2)
    ladder = res["cas_2_5_against_cas_2_9_within_1db"]
    assert ladder.computed == pytest.approx(2.005, abs=1e-3) and "H9 +4.69" in ladder.detail and "0.66 dB" in ladder.detail
    # the ground states: Octopus at the pseudopotentials' levels, SALMON 1.0e-2 and 4.3e-2 hartree above
    assert res["octopus_ground_states_at_the_pseudopotentials_levels"].computed == pytest.approx(2.4e-4, rel=2e-2)
    levels = res["octopus_and_salmon_p_levels_within_5_millihartree"]
    assert levels.computed == pytest.approx(0.0433, abs=1e-4) and "zero beyond the table's last radius" in levels.detail
    assert res["radial_pseudo_atom_accounts_for_both_codes"].computed == pytest.approx(1.9e-3, rel=2e-2)


def test_the_analysis_reproduces_from_the_extract(tmp_path, monkeypatch):
    """analysis.py computes the packaged analysis from data/extract.json and data/pseudo_atom.json, and its verdicts are
    those of the criteria stated before the runs."""
    mod = _load("analysis")
    monkeypatch.setattr(mod, "OUT", str(tmp_path / "derived.json"))
    monkeypatch.setattr(mod, "PACKAGED", str(tmp_path / "packaged.json"))
    mod.main()
    packaged = analysis(f"2026-12-13_{SET}")
    assert json.loads((tmp_path / "packaged.json").read_text()) == packaged == json.loads((HERE / "data" / "derived.json").read_text())
    lad, gs = packaged["f2_11"], packaged["f5_2"]
    assert lad["verdict"] == "uncertified" and lad["accepted"] and lad["step_converged"] and not lad["ladder_converged"]
    assert lad["largest_order"] == lad["weakest_order"] == 9 and not lad["stopped"]
    fine5, fine9 = lad["runs"]["casscf_n5_s20"], lad["runs"]["casscf_n9_s20"]
    assert fine9["energy"] < fine5["energy"] and 0 < fine9["energy_above_exact"] < fine5["energy_above_exact"]      # variational
    rms = float(np.sqrt(np.mean((10 * np.log10(np.array(fine5["hhg"]) / np.array(fine9["hhg"]))) ** 2)))
    assert rms == pytest.approx(lad["ladder_rms_db"], rel=1e-12)
    assert gs["verdict"] == "agreement" and gs["octopus_accepted"] and gs["octopus_at_the_reference"] and gs["radial_accounts_for_both"]
    for atom, shift in (("Ne", 1.02e-2), ("Ar", 4.3e-2)):
        a = gs["atoms"][atom]
        assert not a["codes_agree"] and all(d > 5e-3 for d in a["p_difference"].values()) and len(a["p_difference"]) == 4
        assert a["radial"]["shift_of_the_cut"]["p"] == pytest.approx(shift, rel=2e-2)
        assert a["salmon_minus_octopus"]["0.25"]["p"] == pytest.approx(a["radial"]["shift_of_the_cut"]["p"], abs=2e-3)
        assert all(not r["completed"] for r in a["salmon_attempts_without_a_result"])
    assert gs["atoms"]["Ne"]["salmon_accepted"] == {"0.3": True, "0.25": True, "0.2": True}
    assert not any(gs["atoms"]["Ar"]["salmon_accepted"].values())                # the split p shell
    assert packaged["runs"]["kicks_not_run"] == 12 and packaged["runs"]["tasks"] == 20


def test_the_stored_data_name_no_machine():
    for name in ("extract.json", "derived.json", "pseudo_atom.json"):
        text = (HERE / "data" / name).read_text()
        assert not any(w in text for w in ("/scratch", "/home/", "della-", "slurm")), name


def test_the_radial_pseudo_atom_solver():
    """The stencils of local.py against closed forms, and the pseudo-atom of a small table: with the Coulomb tail a
    bound closed shell of eight electrons, and with the local potential cut at the table's end levels that lie higher."""
    mod = _load("local")
    assert max(mod.check().values()) < 1e-8
    r = 0.05 * np.arange(81)                                    # a table to 4 bohr
    from math import erf
    psp = {"zion": 8.0, "step": 0.05, "r": r, "core": None, "mmax": r.size,
           "vloc": np.array([-8.0 * (erf(x) / x if x > 0 else 2.0 / np.sqrt(np.pi)) for x in r]),
           "valence": np.exp(-2.0 * r), "projectors": {0: np.zeros((r.size, 1)) + (r * np.exp(-r * r))[:, None],
                                                        1: np.zeros((r.size, 1)) + (r * r * np.exp(-r * r))[:, None]},
           "ekb": {0: [0.5], 1: [0.2]}}
    tail = mod.solve(psp, xc="pz", cut=False, r_max=16.0)
    cut = mod.solve(psp, xc="pz", cut=True, r_max=16.0)
    assert tail["s"] < tail["p"] < 0 and abs(tail["electrons"] - 8.0) < 1e-9
    assert cut["s"] > tail["s"] and cut["p"] > tail["p"] and tail["electrons_beyond_the_table"] > 0
    pw = mod.solve(psp, xc="pw", cut=False, r_max=16.0)
    assert 0 < abs(pw["p"] - tail["p"]) < 5e-3                   # the two correlations differ a little
    with pytest.raises(ValueError):
        mod.vxc_lda(np.ones(3), "pbe")
