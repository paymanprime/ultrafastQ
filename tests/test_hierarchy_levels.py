"""The level registry, the report and the consistency matrix."""
import pytest

from ultrafastq.hierarchy import Scenario, consistency_matrix, get_level, hierarchy_report, list_levels, plasma_phase


def test_registry_levels_resolve():
    ids = set(list_levels())
    assert {"atoms/3d-sae", "atoms/1d-softcore", "atoms/sfa", "fewmode/qed-fock", "macro/thin-target", "source/gamma"} <= ids
    for lid in ids:
        lv = get_level(lid)
        obj = lv.resolve()
        assert (obj is None) == lv.model.startswith("external:")
        assert all(p in ids or p == "macro/rzt" for p in lv.parents)


def test_plasma_phase_closed_form():
    """(omega/2c)(n_e/n_c)L: n_c(800 nm) = 1.742e27 m^-3; 10 mbar, 1 mm gives 0.17 and 0.56 rad at eta = 0.3 and 1."""
    assert plasma_phase(10, 1, 0.3) == pytest.approx(0.167, abs=2e-3)
    assert plasma_phase(10, 1, 1.0) == pytest.approx(3 * plasma_phase(10, 1, 0.3) / 0.9, rel=1e-12)
    assert plasma_phase(10, 2, 0.5) == pytest.approx(2 * plasma_phase(10, 1, 0.5), rel=1e-12)


def test_report_recommends_the_cheapest_adequate_level_and_the_thin_target_domain_moves_with_pressure():
    r = hierarchy_report(Scenario(intensity_wcm2=2e14), ("end",))
    assert r["recommended"] in r["adequate"] and get_level(r["recommended"]).cost == min(get_level(a).cost for a in r["adequate"])
    jet = dict(system="jet", species="Ar", ionization_potential=0.5792, intensity_wcm2=3e14, length_mm=1)
    low = hierarchy_report(Scenario(pressure_mbar=1, **jet), ("recorded end",))
    high = hierarchy_report(Scenario(pressure_mbar=100, **jet), ("recorded end",))
    tt = lambda rep: [x["applies"] for x in rep["levels"] if x["level"] == "macro/thin-target"][0]   # noqa: E731
    assert tt(low) and not tt(high)


def test_the_propagation_levels_are_offered_for_jets():
    """"""
    jet = Scenario(system="jet", species="Ar", ionization_potential=0.5792, intensity_wcm2=3e14, pressure_mbar=10, length_mm=1)
    rep = hierarchy_report(jet, ("far field",))
    applies = {x["level"]: x["applies"] for x in rep["levels"]}
    assert applies["macro/rzt"] and applies["macro/harmonic-rz"]
    assert rep["recommended"] in ("macro/rzt", "macro/harmonic-rz")
    assert not get_level("macro/rzt").domain(Scenario(system="jet", intensity_wcm2=3e14))       # no pressure or length
    assert get_level("macro/rzt").domain(Scenario(system="macroscopic", pressure_mbar=10, length_mm=1))
    assert not get_level("macro/rzt").domain(Scenario(intensity_wcm2=3e14))                     # a single atom


def test_consistency_matrix_from_stored_data():
    cells = {c.id: c for c in consistency_matrix()}
    assert cells["rates-h-depletion"].status == "consistent" and cells["rates-h-isat"].status == "consistent"
    assert cells["1d-3d-ionization"].status == "documented" and cells["1d-3d-ionization"].values["ratios"][0] > 10
    assert cells["1d-3d-ends"].status == "consistent"
    # the computed cells are shipped (docs/consistency_cells.py), so none of them is pending; the convergence-partner runs
    # decided the cells that waited for the cluster, and the one pending cell needs data that tRecX's authors hold
    assert cells["sfa-3d-ends"].status == "consistent" and cells["thin-target-propagation"].status == "consistent"
    assert cells["thin-jet-rz"].status == "consistent" and cells["gamma-pdc-moments"].status == "consistent"
    assert [c.id for c in cells.values() if c.status == "pending"] == ["molecular-channels-trecx"]
    # the native 3D TDSE runs: calibrated argon, xenon and hydrogen at other pulses; the (r, z, t) level
    assert cells["rates-h-transfer"].status == "consistent"
    assert cells["rates-ar-depletion"].status == "consistent" and cells["rates-xe-depletion"].status == "consistent"
    assert cells["rates-ar-isat-uncalibrated"].difference < -0.2 and cells["rates-xe-isat-uncalibrated"].difference < -0.1
    # the xenon, RMT and absorber runs: the exact source reading; the convergence-partner runs: the routes in a box of 480 a.u.
    assert cells["peak-model-rzt-coherent"].status == "inconsistent" and cells["peak-model-rzt-bsv"].status == "inconsistent"
    assert cells["peak-model-rzt-bsv"].difference == pytest.approx(12.0) and cells["fewmode-ensemble"].status == "inconsistent"
    # the photoelectron and bunching runs and the orbit model: the matrix holds 25 cells or more
    assert len(cells) >= 25
    assert cells["1d-3d-g2"].status == "consistent" and cells["sfa-3d-g2"].status == "inconsistent"
    assert cells["sfa-3d-photoelectron-plateau"].status == "inconsistent"
    assert cells["orbit-sfa-electron-clamp"].status == "inconsistent"
    assert cells["orbit-sfa-c-peak-envelope-16-32"].status == "consistent"
    assert cells["orbit-sfa-c-peak-envelope-8"].status == "inconsistent" and cells["orbit-sfa-c-dense-8"].status == "inconsistent"


def test_every_level_and_cell_is_carried_by_records():
    """Every level names the records that test it, and every cell of the consistency matrix names the suite check that
    carries it: a check of the record consistency_matrix, or of another record. Where the stored suite holds the check,
    a consistent or documented cell is a passing check and an inconsistent or pending one a failing (recorded) check."""
    import os

    from ultrafastq.benchmarks import list_benchmarks
    from ultrafastq.benchmarks.records_core import CORE_META
    from ultrafastq.benchmarks.validation import KNOWN_FAILURES, _load_survey_records
    _load_survey_records()
    records = set(list_benchmarks())
    for lid in list_levels():
        lv = get_level(lid)
        assert lv.records and set(lv.records) <= records, (lid, lv.records)
    from ultrafastq.benchmarks.limits import status as comparison_status
    cells = consistency_matrix()
    for c in cells:
        rec, _, name = c.check.partition("/")
        assert rec in records and name, (c.id, c.check)
        if rec == "consistency_matrix":
            assert (rec, name) in CORE_META, c.check
        kind = comparison_status(rec, name)                 # a check of the suite, a limit of validity, or unavailable
        if c.status == "inconsistent":
            assert kind == "limit" or (rec, name) in KNOWN_FAILURES, c.check
        if c.status == "pending":
            assert kind == "unavailable" or (rec, name) in KNOWN_FAILURES, c.check
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    if not os.path.exists(os.path.join(root, "paper", "data", "validation_suite.json")):
        return
    from ultrafastq import reproduce as RP
    suite = RP.load_stored_suite(root, check=False)
    stored = {(r.benchmark, r.check): bool(r.passed) for r in suite["results"]}
    limits = {(r.benchmark, r.check) for r in suite["limits"]}
    if ("consistency_matrix", "sfa_3d_ends") not in stored:
        return                                            # a stored suite without the consistency checks
    for c in cells:
        key = tuple(c.check.split("/", 1))
        if comparison_status(*key) == "unavailable":      # an independent code that needs data its authors hold
            assert c.status == "pending", (c.id, c.status)
            continue
        if key in limits:                                 # a limit of validity is an inconsistent cell
            assert c.status == "inconsistent", (c.id, c.status)
            continue
        assert key in stored, c.check
        assert stored[key] == (c.status not in ("inconsistent", "pending")), (c.id, c.status, stored[key])


def test_the_3d_level_covers_the_native_3d_runs():
    lv = get_level("atoms/3d-sae")
    assert lv.resolve() is not None and {"tdse3d_clamp_factor", "tdse3d_saturation", "tdse3d_against_qprop"} <= set(lv.records)
    assert lv.domain(Scenario(species="Ar", ionization_potential=0.5792, intensity_wcm2=4e14))
    assert lv.domain(Scenario(intensity_wcm2=3e14, n_cycles=32.0))
    assert not lv.domain(Scenario(species="Ne", ionization_potential=0.7925, intensity_wcm2=4e14))


@pytest.mark.crosscheck
def test_sfa_ends_against_3d_within_the_declared_tolerance():
    cells = {c.id: c for c in consistency_matrix(compute=True)}
    c = cells["sfa-3d-ends"]
    assert c.status == "consistent" and c.difference <= 0.4


def test_the_rungs_of_the_sfa_level_engines_and_their_cells():
    """The rungs of the SFA-level engines enter with their cells (uniform-sfa-cutoff, qrs-sfa-identity,
    atomic-source-qed-fock, the transient-absorption identity), the photoelectron
    plateau is re-scored with QRS (still inconsistent), the orbit cells carry the uniform-tail re-score, and the 3D
    level has independent-code cells against Qprop 3.2."""
    ids = set(list_levels())
    assert {"atoms/uniform-orbits", "atoms/qrs", "source/atomic-kernel", "external/qprop-3d", "atto/ata-bound", "atto/ata-fano"} <= ids
    assert get_level("external/qprop-3d").resolve() is None
    cells = {c.id: c for c in consistency_matrix()}
    for cid in ("uniform-sfa-cutoff", "qrs-sfa-identity", "qrs-coulomb-sfa", "atomic-source-qed-fock", "ata-fano-bound-identity",
                "3d-qprop-saturation", "3d-qprop-rows", "3d-qprop-photoelectrons", "3d-qprop-argon"):
        assert cells[cid].status == "consistent", (cid, cells[cid].difference, cells[cid].tolerance)
    assert cells["qrs-3d-photoelectron-plateau"].status == "inconsistent"
    assert cells["orbit-sfa-c-peak-envelope-8"].values["uniform_tails"]["rms"] > 0.05
    rep = hierarchy_report(Scenario(species="Kr", ionization_potential=0.5145, wavelength_nm=1600, intensity_wcm2=1e14), ("harmonic lines",))
    assert rep["recommended"] == "atoms/uniform-orbits"


def test_the_atom_and_medium_engine_levels_and_the_verdicts_of_their_cells():
    """The new levels and the verdicts of their cells, from the shipped benchmarks/data/engines/*.json
    (docs/engine_numbers_atoms_media.py)."""
    cells = {c.id: c for c in consistency_matrix()}
    expect = {"sae-polarization-zero": "consistent", "tdcis-single-orbital": "consistent", "tdcis-xenon-giant-resonance": "documented",
              "uniform-sfa-two-colour-cusp": "consistent", "qrs-molecular-sfa-identity": "consistent",
              "qrs-molecular-atomic-limit": "consistent", "qrs-molecular-3d-h2plus-minimum": "documented",
              "coulomb-orbits-sfa-identity": "consistent", "saddle-sfa-numerical-sfa": "consistent",
              "coulomb-orbits-3d-hydrogen": "inconsistent", "coulomb-orbits-argon-plateau": "consistent",
              "atomic-kernel-3d": "consistent", "nondipole-dipole-limit": "consistent", "drive-gamma-law": "consistent",
              "response-table-thin-target": "consistent", "response-table-sfa-direct": "consistent",
              "uppe-envelope-limit": "consistent", "maxwell-thick-film-limit": "consistent",
              "sbe-dephasing-houston": "consistent", "excitonic-sbe-identity": "consistent",
              "ata-ghost-local": "consistent", "ata-ghost-dressed": "documented"}
    for cid, status in expect.items():
        assert cells[cid].status == status, (cid, cells[cid].status)
    new = {"atoms/tdcis", "atoms/tdcis-intrachannel", "atoms/sae-polarization", "atoms/coulomb-orbits", "atoms/nondipole",
           "atoms/response-table", "molecules/qrs", "molecules/3d-sae", "source/atomic-kernel-3d", "propagation/uppe",
           "solids/maxwell-thick", "solids/sbe-bands", "solids/dephasing", "solids/excitonic", "atto/ata-ghost"}
    assert new <= set(list_levels())
    assert get_level("macro/rzt").parents == ("propagation/uppe",)
    rep = hierarchy_report(Scenario(system="molecule", species="H2+", ionization_potential=1.1, intensity_wcm2=2e14), ("spectrum",))
    assert {x["level"]: x["applies"] for x in rep["levels"]}["molecules/qrs"]


def test_the_cells_of_the_long_runs_of_the_atom_and_medium_engines():
    """The cells tdcis-single-orbital and tdcis-xenon-giant-resonance against RMT are scored from the base runs
    (consistent), the xenon, RMT and absorber runs decide the channels of argon, and the convergence-partner runs the
    strong-field cells of xenon at the converged energy cutoff and uppe-envelope-limit against Luna.jl at rtol 1e-11."""
    cells = {c.id: c for c in consistency_matrix()}
    expect = {"qrs-3d-harmonics": "inconsistent", "3d-qprop-harmonics": "inconsistent", "qrs-3d-photoelectron-plateau-coulomb": "inconsistent",
              "scid-3d-live": "consistent", "sfa-3d-photoelectron-plateau-end": "inconsistent",
              "tdcis-xenon-giant-resonance-rmt": "consistent", "tdcis-xenon-4d-rmt": "consistent", "tdcis-xenon-hhg-enhancement": "inconsistent",
              "tdcis-xenon-hhg-rmt": "inconsistent", "tdcis-argon-channels": "documented", "tdcis-argon-sae-plateau": "documented",
              "atomic-kernel-3d-production": "consistent", "uppe-luna": "consistent", "uppe-luna-envelope-limit": "consistent",
              "uppe-rzt-gas-cell": "documented", "coulomb-orbits-3d-hydrogen-full-tail": "inconsistent",
              "coulomb-orbits-scts-3d-hydrogen": "inconsistent", "coulomb-orbits-etraj": "consistent",
              "coulomb-orbits-argon-plateau": "consistent", "attoclock-hydrogen": "documented", "response-table-3d": "consistent",
              "qrs-molecular-3d-h2plus-tilted": "inconsistent", "excitonic-hbn-harmonics": "documented"}
    for cid, status in expect.items():
        assert cells[cid].status == status, (cid, cells[cid].status)
    for lid in ("external/scid-tdse", "external/rmt", "external/luna", "external/etraj"):
        assert get_level(lid).resolve() is None and get_level(lid).cost == 5
    ap = cells["coulomb-orbits-argon-plateau"]
    assert ap.check == "coulomb_orbits_against_3d/classical_argon_plateau_at_2pct_precision" and ap.values["local_2_21_0"]["difference"] < ap.tolerance
    pl = cells["qrs-3d-photoelectron-plateau"]
    assert pl.check == "photoelectron_plateau_3d/plateau_height_against_qrs_on_converged_grids" and pl.status == "inconsistent"
    assert pl.values["rows"]["x0.35"]["ratio_3d_over_qrs"] == pytest.approx(10.24, abs=0.01)
    sf = cells["sfa-3d-photoelectron-plateau"]
    assert sf.check == "photoelectron_plateau_3d/plateau_height_against_the_first_born_sfa_on_converged_grids"
    assert sf.values["tong_lin"]["x0.5"] == pytest.approx(4.28, abs=0.01)
    assert cells["fewmode-ensemble"].check == "qed_expansion_routes/routes_at_h3_h5_in_the_480_box"
    assert cells["uppe-luna"].check == "uppe_against_luna/envelope_cell_against_luna_at_rtol_1e11" and cells["uppe-luna"].difference < 2e-4
    assert cells["scid-3d-live"].difference < 0.1 and cells["coulomb-orbits-etraj"].difference <= 1.0
    assert len(cells) >= 86


def test_the_thin_target_cells_of_the_rzt_level():
    """The thin-target cells of the (r, z, t) level with its sources from response tables (consistent, with 32 phases;
    inconsistent near the threshold with 16), and the full-tail cell of the Coulomb orbits, which states the uniform sum at caustics."""
    cells = {c.id: c for c in consistency_matrix()}
    t = cells["rzt-table-sources-thin-target"]
    assert t.lower == "atoms/response-table" and t.higher == "macro/rzt" and t.status == "consistent" and "16 phases" in t.detail
    assert t.check == "harmonic_sources_from_tables/table_sources_meet_the_direct_sources"
    assert cells["response-table-3d-thin-target"].status == "documented"
    assert "uniform" in cells["coulomb-orbits-3d-hydrogen-full-tail"].detail
    assert len(cells) >= 88


def test_the_cells_of_the_molecular_and_uncertainty_engines():
    """The cells and levels of the molecular and uncertainty engines: supermodes, the Maxwell-Bloch closure, TD-CASSCF,
    molecular channels, TDDFT and the 3D nondipole term."""
    cells = {c.id: c for c in consistency_matrix()}
    expect = {"supermodes-gaussian-limit": "consistent", "supermodes-fock-core": "consistent",
              "maxwell-bloch-linear-closure": "consistent", "tdcasscf-singles-tdcis": "consistent",
              "molecular-channels-atom-identity": "consistent", "molecular-channels-trecx": "pending", "tddft-tdcis": "documented",
              "nondipole-3d-longitudinal": "documented"}
    for cid, status in expect.items():
        assert cells[cid].status == status, (cid, cells[cid].status)
    ids = set(list_levels())
    assert {"fewmode/supermodes", "fewmode/gaussian-multimode", "fewmode/fock-exact", "macro/maxwell-bloch",
            "macro/maxwell-bloch-closure", "atoms/tdcasscf", "molecules/channels", "external/trecx", "external/tddft",
            "atoms/3d-nondipole"} <= ids
    for lid in ("external/trecx", "external/tddft"):
        assert get_level(lid).resolve() is None and get_level(lid).cost == 5
    assert all(c.lower in ids and c.higher in ids for c in cells.values())
    assert cells["supermodes-gaussian-limit"].difference < 1e-11 and cells["tdcasscf-singles-tdcis"].difference < 1e-7
    assert len(cells) >= 96
