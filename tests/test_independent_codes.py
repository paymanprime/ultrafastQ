"""The independent-code program (codes, stored references, comparison protocols, the comparisons run live, the
checks classified as internal and the replica certificates of the Qprop noble-gas runs)."""
import json
from pathlib import Path

import numpy as np
import pytest

from ultrafastq.benchmarks import certificate_policy as P
from ultrafastq.benchmarks import independent_codes as I
from ultrafastq.benchmarks.dashboard import evidence_class

DOCS = Path(__file__).resolve().parents[1] / "docs"
INTERNAL = ("harmonic_state/fock_route_equals_the_wigner_harmonic_state", "solids/band_basis_against_the_velocity_gauge")
XR = ("tdse3d_hydrogen/the_1d_atom_overionizes", "tdse3d_hydrogen/the_3d_level_is_node_stable",
      "tdse3d_hydrogen/ati_peaks_are_spaced_by_the_photon_energy", "tdse3d_clamp_factor/importance_stratified_c_lies_in_the_node_band",
      "tdse3d_clamp_factor/importance_replicas_agree_at_035", "tdse3d_clamp_factor/the_3d_extension_is_largest_at_the_lowest_mean",
      "tdse3d_clamp_factor/argon_ends_at_the_finest_step_lie_beyond_the_cutoff",
      # the native 3D TDSE runs: the native 3D TDSE against Qprop, stored outputs of both
      "tdse3d_against_qprop/native_saturation_matches_qprop", "tdse3d_against_qprop/native_rows_match_qprop_at_220_samples",
      "tdse3d_against_qprop/native_node_ensembles_match_qprop", "tdse3d_against_qprop/native_photoelectrons_match_qprop",
      "tdse3d_saturation/argon_length_gauge_saturation_confirms_the_velocity_gauge",
      # the headroom and replica runs: the native 3D TDSE and Qprop's rerun against the stored outputs
      "tdse3d_against_qprop/ensembles_with_the_output_by_the_headroom_match_qprop", "tdse3d_against_qprop/velocity_rows_with_the_output_by_the_headroom_match_qprop",
      "tdse3d_against_qprop/qprop_references_reproduce",
      # the long runs of the SFA-level and the atom and medium engines: Qprop, SCID-TDSE, Luna.jl and eTraj.jl, stored outputs
      "tdse3d_against_qprop/native_and_qprop_harmonics_within_1db", "tdse3d_against_scid/native_agrees_with_scid_tdse",
      "uppe_against_luna/uppe_against_luna", "uppe_against_luna/envelope_limit_against_luna_at_rtol_1e7",
      "coulomb_orbits_against_3d/orbits_against_etraj",
      # tdcis-single-orbital and tdcis-xenon-giant-resonance against RMT's base runs, stored outputs
      "tdcis_xenon_hhg/rmt_cross_sections_scored",
      # the xenon, RMT and absorber runs: RMT, Luna.jl and Qprop against the library's runs, stored outputs
      "tdcis_xenon_hhg/rmt_and_tdcis_harmonics_within_3db", "tdcis_xenon_hhg/rmt_ground_population_agrees",
      "uppe_against_luna/envelope_cell_decided_at_rtol_1e9", "uppe_against_luna/envelope_limit_against_luna_at_rtol_1e9",
      "tdse3d_against_qprop/codes_within_1db_with_the_wider_absorber",
      # the independent-code runs: tRecX's field read back from its Laser file
      "molecular_channels_against_trecx/trecx_field_read_back",
      # the convergence-partner runs: Luna.jl, RMT, Qprop, Octopus and SALMON at their partner settings, stored outputs
      "uppe_against_luna/envelope_cell_against_luna_at_rtol_1e11", "tdcis_xenon_hhg/rmt_and_tdcis_within_3db_with_converged_partners",
      "tdse3d_against_qprop/codes_within_1db_at_half_the_radial_step", "tddft_lines/octopus_and_salmon_within_10pct",
      # the ladder and ground-state runs: Octopus and SALMON at four grid spacings, stored outputs
      "tddft_lines/octopus_ground_states_at_the_pseudopotentials_levels", "tddft_lines/octopus_and_salmon_p_levels_within_5_millihartree",
      "tddft_lines/radial_pseudo_atom_accounts_for_both_codes")


def _by_key(suite):
    return {f"{r.benchmark}/{r.check}": r for r in suite["results"]}


def test_every_stored_reference_verifies():
    refs = I.external_references()
    assert set(refs) == {"qprop_hydrogen_rounds1_3", "qprop_hydrogen_ati_1e14", "qprop_round4", "qprop_1s_energies", "pyscf_h2plus_r2",
                         "cued_dirac_velocity"}                     # CUED's SBE references
    for rid, ref in refs.items():
        v = I.verify_reference(ref)
        assert v["ok"] and not v["unavailable"], (rid, v)          # in the checkout the raw outputs are present too
        assert ref.code in I.CODES and ref.outputs and ref.observables and ref.command


def test_a_changed_reference_file_is_found(tmp_path, monkeypatch):
    ref = I.external_references()["qprop_1s_energies"]
    pkg = tmp_path / "pkg"
    (pkg / "benchmarks/data/external").mkdir(parents=True)
    src = Path(I.__file__).resolve().parents[1] / ref.outputs[0]["path"]
    (pkg / ref.outputs[0]["path"]).write_text(src.read_text().replace("-0.500151", "-0.500152"))
    monkeypatch.setattr(I, "_PACKAGE", pkg)
    v = I.verify_reference(ref)
    assert not v["ok"] and v["changed"] == [ref.outputs[0]["path"]]


def test_the_ic_program_is_clean(validation_suite):
    aud = I.ic_audit(validation_suite)
    assert aud["ok"], {k: v for k, v in aud.items() if k not in ("by_code", "references") and v}
    from ultrafastq.benchmarks import limits as L
    in_suite = [k for k in XR if L.status(*k.split("/", 1)) == "check"]      # the others are limits or repeated comparisons
    assert aud["n_xr"] == len(in_suite) == len(XR) - 14 and aud["n_ic"] >= 30
    import importlib.util
    if all(importlib.util.find_spec(m) for m in ("qutip", "thewalrus", "pyscf")):
        assert not aud["skipped"]                     # every code is installed here, so nothing may be skipped
    assert set(aud["by_code"]) == {"qutip", "piqs", "thewalrus", "pyscf", "qprop", "cued", "scid", "luna", "etraj", "rmt", "trecx", "octopus"}


def test_internal_routes_and_stored_outputs_are_not_ic(validation_suite):
    res = _by_key(validation_suite)
    for k in INTERNAL:
        assert evidence_class(res[k]) == "CF" and res[k].parameter_source.startswith("internal route")
    from ultrafastq.benchmarks import limits as L
    for k in XR:
        assert not I.comparison_protocols()[k].library_computation
        if k in res:
            assert evidence_class(res[k]) == "XR"
        else:                                               # a comparison that its record computes beside the suite's checks
            assert L.status(*k.split("/", 1)) in ("limit", "repeated"), k
    nci = json.loads((Path(I.__file__).parent / "data/external/protocols.json").read_text())["not_independent"]
    assert {x["check"] for x in nci} == set(INTERNAL)


def test_the_comparisons_with_qutip_and_the_walrus_pass(validation_suite):
    pytest.importorskip("qutip")
    pytest.importorskip("thewalrus")
    from ultrafastq.benchmarks.independent import comparisons
    rs = [r for r in validation_suite["results"] if r.benchmark == "independent_codes"]
    assert {r.check for r in rs} == set(comparisons()) and len(rs) == 17       # 13, the detectors and open QED, CUED
    assert all(r.passed and P.check_status(r)[0] == "passed" and evidence_class(r) == "IC" for r in rs)


def test_the_independent_codes_document_is_current(validation_suite):
    assert (DOCS / "independent_codes.md").read_text() == I.ic_markdown(validation_suite), \
        "regenerate docs/independent_codes.md (independent_codes.ic_markdown)"


def test_the_evidence_graph_names_codes_and_references(validation_suite):
    from ultrafastq.benchmarks.evidence import build_graph
    g = build_graph(validation_suite)
    assert g.nodes["code:qutip"]["independent"] and g.nodes["code:qprop"]["code_kind"] == "stored outputs"
    assert g.nodes["reference:qprop_round4"]["verified"] and "code:qprop" in g.out("reference:qprop_round4", "produced_by")
    cid = "check:tdse3d_clamp_factor/argon_ends_at_the_finest_step_lie_beyond_the_cutoff"
    assert "reference:qprop_round4" in g.out(cid, "reads") and "code:qprop" in g.out(cid, "tests_against")
    assert "code:thewalrus" in g.out("check:independent_codes/click_probabilities_agree_with_the_walrus_torontonian")


def test_replica_certificates_judge_the_spread():
    means = {"a": {"replica_ends": [10.0, 12.0, 10.5]}, "b": {"replica_ends": [5.0, 5.0]}, "c": {"replica_ends": [7.0, 7.4]}}
    a = P.replica_certificate(means, "a")
    assert P.last_change(a) == 2.0 and not a["converged"] and P.assess(a, "driver_ensemble", "end")["verdict"] == "not converged"
    b = P.replica_certificate(means, "b")
    assert b["invalid"] and P.assess(b, "driver_ensemble", "end")["reasons"] == [b["invalid"]]
    c = P.replica_certificate(means, "c")
    assert c["converged"] and P.assess(c, "driver_ensemble", "end")["verdict"] == "meets the policy"


def test_the_importance_sampled_3d_comparisons_are_uncertified(validation_suite):
    """The stratified clamp factor and the ordering of the 3D extension carry certificates that did not converge: the suite
    reports them as limits of validity, values without a convergence certificate; the replicas that were not independent
    are repeated by the level of eight independent replicas."""
    from ultrafastq.benchmarks import limits as L
    limits = {f"{r.benchmark}/{r.check}": r for r in validation_suite["limits"]}
    for k in ("tdse3d_clamp_factor/importance_stratified_c_lies_in_the_node_band",
              "tdse3d_clamp_factor/the_3d_extension_is_largest_at_the_lowest_mean"):
        st, why = P.check_status(limits[k])
        assert limits[k].passed and st == "unconverged" and L.LIMITS[tuple(k.split("/", 1))][0] == "uncertified", (k, st)
    assert L.REPEATED[("tdse3d_clamp_factor", "importance_replicas_agree_at_035")] == "tdse3d_clamp_factor/hydrogen_level_certified_by_eight_replicas"
    item = next(x for x in P.audit() if x["id"] == "importance_replicas_3d")
    assert item["assessment"]["verdict"] != "meets the policy" and "3d_clamp_replicas" in item["to_certify"]


def test_the_argon_saturation_check_computes_the_library_value(validation_suite):
    r = _by_key(validation_suite)["tdse3d_saturation/argon_ppt_p_saturates_below_the_3d_atom"]
    from ultrafastq.semiclassical.clamp_theory import saturation_intensity
    stored = json.loads((Path(I.__file__).parent / "data/long_runs/2026-10-03_qprop_noble_gases.json").read_text())["argon"]["saturation"]["I_sat_closed_shell"]
    assert np.isclose(r.computed, saturation_intensity(0.5792, 0.057, 8.0, "ppt_p") / stored, rtol=1e-12)
    assert "computed in the run" in r.detail


def test_the_pyscf_check_reads_the_packaged_reference():
    data = json.loads((Path(I.__file__).parent / "data/external/pyscf_h2plus_r2.json").read_text())
    assert data["energies"]["aug-cc-pv5z"]["e_electronic"] < -1.1026
    pyscf = pytest.importorskip("pyscf")
    from ultrafastq.tdse3d.molecular_structure import linear_molecule_from_pyscf
    e = linear_molecule_from_pyscf([("H", 1.0), ("H", -1.0)], charge=1, basis="aug-cc-pvtz")["e_electronic"]
    assert abs(e - data["energies"]["aug-cc-pvtz"]["e_electronic"]) < 1e-9, pyscf.__version__
