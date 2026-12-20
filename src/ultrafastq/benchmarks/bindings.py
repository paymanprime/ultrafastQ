# SPDX-License-Identifier: MIT
"""Every printed number bound to its source and evidence.

The manuscript and the supplement print numbers only through generated macros (``paper/*_macros.tex``,
``paper/numbers.tex``, ``paper/theorycore_macros.tex``, ``paper/claims.tex``, ...), each file written by one function of
``paper/gen_numbers.py``.  A **binding** ties a printed macro to

* its **value** as generated;
* its **writer** and the **sources** it was computed from: stored outputs of the documentation scripts (hashed with
  SHA-256 at generation), library modules, the validation suite or the repository;
* its **evidence**: the records of the validation suite that test the computation behind the sources (or, for the
  claims of :mod:`benchmarks.claims`, the claim's own checks, certificates and predictions).

A value of a figure (``figure_values.tex``) is bound to its own figure: the figure's ``figs/<name>.json``, the stored
files its script read (a file changed since the figure was drawn makes the value **stale**) and the records of the
validation suite whose checks it read (its evidence).

:func:`binding_report` lists the macros printed by ``main.tex`` and ``supplement.tex`` (and the tables they input) and
gives each a verdict:

* **bound**: a binding exists, every source file exists with the hash recorded at generation, and every evidence record
  is in the suite with all its checks passing or documented as known failures (a printed number may report a failure);
* **stale**: a source file changed after the macros were generated (regenerate);
* **unsupported**: an evidence record is missing from the suite or has an undocumented failing check;
* **unbound**: no binding (a macro printed without a declared source).

``paper/gen_numbers.py`` writes ``paper/macro_bindings.json`` after all writers and stops when a printed macro is
unbound or unsupported, as it already stops on an unsupported claim.  The claims of :mod:`benchmarks.claims` keep their
stricter verdict (bound checks must pass, evidence classes, converged certificates); their macros are bound through it.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional, Union

__all__ = ["MACRO_FILES", "parse_macros", "printed_macros", "collect_bindings", "write_bindings", "binding_report"]

#: generated file -> writer, kind, sources (repository-relative paths or globs), evidence records and the scripts that
#: produced the stored sources.  kind: "data" (stored outputs), "suite" (the validation suite), "library" (computed by
#: library functions from shipped data), "repository" (counts of the checkout), "claims" (benchmarks.claims).
MACRO_FILES: dict[str, dict[str, Any]] = {
    "figure_values.tex": {"writer": "write_figure_values", "kind": "data", "sources": ["paper/figs/*.json"],
                          "records": [], "scripts": ["paper/figures/*.py"]},
    "numbers.tex": {"writer": "gen_numbers (module level)", "kind": "suite", "sources": ["src/ultrafastq/benchmarks/dashboard.py", "paper/data/validation_suite.json"],
                    "records": [], "scripts": ["paper/gen_numbers.py"]},
    "theorycore_macros.tex": {"writer": "write_theory_core", "kind": "data",
                    "sources": ["docs/data/theory_core_numbers.json", "docs/data/clamp_theory.json", "docs/data/normal_order_correction_cost.json",
                                "docs/data/clamp_detection_uncertainty.json"],
                    "records": ["theory_core", "scaling_laws", "consistency_matrix"], "scripts": ["docs/theory_core_numbers.py"]},
    "claims.tex": {"writer": "write_result_claims", "kind": "data",
                   "sources": ["docs/data/clamp_universality.json", "docs/data/clamp_flatness.json", "docs/long_runs/2026-10-09_native_tdse3d/data/derived.json",
                               "docs/data/experiment_facing_clamp.json", "docs/data/clamp_source_statistics.json", "docs/data/clamp_focusing.json"],
                   "records": ["tdse3d_against_qprop", "tdse3d_saturation", "tdse3d_clamp_factor", "clamp_factor_estimators", "qed_expansion_routes", "macroscopic_rzt", "tdse3d_native", "consistency_matrix", "harmonic_state"], "scripts": []},
    "claims_macros.tex": {"writer": "write_claims", "kind": "claims", "sources": ["src/ultrafastq/benchmarks/claims.py"], "records": [],
                          "scripts": []},
    "nativeruns_macros.tex": {"writer": "write_native_runs", "kind": "data",
                          "sources": ["docs/long_runs/2026-10-09_native_tdse3d/data/derived.json", "docs/data/experiment_facing_clamp.json",
                                      "docs/data/clamp_source_statistics.json", "docs/data/clamp_cep1600_ensembles.json",
                                      "docs/long_runs/2026-09-27_experiment_facing_clamp/data/trajectory_round5.json", "docs/long_runs/2026-09-27_experiment_facing_clamp/data/c1b_c_diagnostic.json",
                                      "docs/data/clamp_universality.json", "docs/data/clamp_flatness.json"],
                          "records": ["tdse3d_against_qprop", "tdse3d_saturation", "tdse3d_clamp_factor", "clamp_factor_estimators", "qed_expansion_routes", "macroscopic_rzt"], "scripts": ["docs/long_runs/2026-10-09_native_tdse3d/analysis.py"]},
    "headroomruns_macros.tex": {"writer": "write_headroom_runs", "kind": "data",
                             "sources": ["docs/long_runs/2026-10-15_headroom_replicas/data/derived.json", "docs/long_runs/2026-10-15_bunching_400_samples/data/derived.json",
                                         "docs/long_runs/2026-10-09_native_tdse3d/data/derived.json", "docs/data/experiment_facing_clamp_3d.json"],
                             "records": ["tdse3d_against_qprop", "tdse3d_clamp_factor", "tdse3d_saturation", "macroscopic_rzt", "clamp_factor_estimators", "qed_expansion_routes", "quantum_driver_bunching", "reproduction_at_scale", "photoelectron_plateau_3d", "two_centre_minimum_3d", "two_colour_even_harmonics", "predictions"],
                             "scripts": ["docs/long_runs/2026-10-15_headroom_replicas/analysis.py", "docs/long_runs/2026-10-15_bunching_400_samples/analysis.py", "docs/experiment_facing_clamp_3d.py"]},
    "convergedruns_macros.tex": {"writer": "write_converged_runs", "kind": "data",
                             "sources": ["docs/long_runs/2026-10-22_converged_plateau/data/derived.json",
                                         "docs/long_runs/2026-10-22_tdcis_uppe_orbits/data/derived.json"],
                             "records": ["photoelectron_plateau_3d", "tdse3d_clamp_factor", "clamp_factor_estimators", "qed_expansion_routes", "reproduction_at_scale", "qrs_against_3d", "tdse3d_against_qprop", "tdse3d_against_scid", "tdcis_xenon_hhg", "tdcis_argon_channels", "atomic_kernel_3d", "uppe_against_luna", "coulomb_orbits_against_3d", "attoclock_3d", "response_tables_3d", "hbn_excitons", "two_centre_minimum_3d"],
                             "scripts": ["docs/long_runs/2026-10-22_converged_plateau/analysis.py", "docs/long_runs/2026-10-22_tdcis_uppe_orbits/analysis.py"]},
    "bunchingruns_macros.tex": {"writer": "write_bunching_runs", "kind": "data",
                          "sources": ["docs/long_runs/2026-10-10_bunching_photoelectrons/data/derived.json", "docs/data/electron_clamp/*.json"],
                          "records": ["quantum_driver_bunching", "photoelectron_plateau_3d", "solid_zone_average", "two_centre_minimum_3d", "two_colour_even_harmonics", "predictions", "photoelectrons"], "scripts": ["docs/long_runs/2026-10-10_bunching_photoelectrons/analysis.py", "docs/sfa_electron_clamp.py"]},
    "audit_macros.tex": {"writer": "write_audit", "kind": "library",
                         "sources": ["src/ultrafastq/benchmarks/certificate_policy.py", "docs/data/convergence.json", "docs/data/certification_mc.json",
                                     "docs/data/audit_certification_mc.json"],
                         "records": ["statistical_protocols"], "scripts": ["docs/gen_fock_convergence.py", "docs/gen_audit_data.py"]},
    "focusing_macros.tex": {"writer": "write_focusing", "kind": "data",
                            "sources": ["docs/data/clamp_focusing.json", "docs/data/clamp_detection.json", "docs/data/observability.json",
                                        "docs/data/observability_certified.json"],
                            "records": ["propagation_closed_forms", "collective_emission"], "scripts": []},
    "ic_macros.tex": {"writer": "write_independent_codes", "kind": "suite",
                      "sources": ["src/ultrafastq/benchmarks/independent_codes.py", "src/ultrafastq/benchmarks/data/long_runs/2026-10-03_qprop_noble_gases.json"],
                      "records": ["independent_codes", "tdse3d_clamp_factor", "tdse3d_saturation"], "scripts": []},
    "stat_macros.tex": {"writer": "write_statistics", "kind": "suite", "sources": ["src/ultrafastq/benchmarks/statistical_protocols.py"],
                        "records": ["statistical_protocols"], "scripts": []},
    "report_macros.tex": {"writer": "write_reporting", "kind": "suite", "sources": ["src/ultrafastq/benchmarks/report.py"], "records": [],
                          "scripts": []},
    "obs_macros.tex": {"writer": "write_observability", "kind": "data", "sources": ["docs/data/observability_certified.json"],
                       "records": ["harmonic_state", "collective_emission"], "scripts": ["docs/observability_certified.py"]},
    "acq_macros.tex": {"writer": "write_acquisition", "kind": "library", "sources": ["src/ultrafastq/benchmarks/acquisition.py"],
                       "records": [], "scripts": []},
    "rel_macros.tex": {"writer": "write_release", "kind": "repository", "sources": ["src/ultrafastq/release.py"], "records": [], "scripts": []},
    "paper_macros.tex": {"writer": "write_paper", "kind": "repository", "sources": ["src/ultrafastq/paper.py"], "records": [], "scripts": []},
    "env_macros.tex": {"writer": "write_environments", "kind": "data",
                       "sources": ["docs/data/determinism_repeat.json", "docs/data/lock_tests.json"], "records": [], "scripts": []},
    "environment.tex": {"writer": "write_environment", "kind": "data", "sources": ["paper/data/test_run.json"], "records": [],
                        "scripts": []},
    "repro_macros.tex": {"writer": "write_reproduction", "kind": "data",
                         "sources": ["reproduce.toml", "docs/data/reproduce_trace.json", "docs/data/reproduce_runs.json"], "records": [],
                         "scripts": []},
    "wf_macros.tex": {"writer": "write_workflows", "kind": "data", "sources": ["docs/data/workflow_acceptance.json"], "records": [],
                      "scripts": []},
    "suite_macros.tex": {"writer": "write_suite_runtime", "kind": "data", "sources": ["docs/data/suite_runtime.json", "paper/data/validation_suite.json"], "records": [],
                         "scripts": ["docs/suite_runtime.py"]},
    "perf_macros.tex": {"writer": "write_performance", "kind": "data", "sources": ["docs/data/performance_baselines.json"], "records": [],
                        "scripts": []},
    "plugin_macros.tex": {"writer": "write_plugins", "kind": "data", "sources": ["docs/data/plugin_catalogue.json"], "records": [],
                          "scripts": ["docs/gen_plugin_catalogue.py"]},
    "docs_macros.tex": {"writer": "write_docs", "kind": "repository",
                        "sources": ["paper/data/validation_suite.json", "tests/api_snapshot.json", "docs/gen_site.py"], "records": [], "scripts": []},
    "quality_macros.tex": {"writer": "write_quality", "kind": "data", "sources": ["docs/data/quality.json"], "records": [], "scripts": []},
    "bindings_macros.tex": {"writer": "write_bindings", "kind": "library", "sources": ["src/ultrafastq/benchmarks/bindings.py"],
                            "records": [], "scripts": []},
    "closure_macros.tex": {"writer": "write_closure", "kind": "data",
                           "sources": ["src/ultrafastq/benchmarks/data/consistency_cells.json", "src/ultrafastq/benchmarks/data/jet_geometry_g2.json",
                                       "docs/data/focused_end_measures.json", "src/ultrafastq/benchmarks/data/long_runs/2026-10-22_converged_plateau.json",
                                       "src/ultrafastq/benchmarks/data/long_runs/2026-10-22_tdcis_uppe_orbits.json"],
                           "records": ["consistency_matrix", "collective_emission"], "scripts": ["docs/consistency_cells.py", "docs/jet_geometry_g2.py",
                                                                                           "docs/focused_end_measures.py"]},
    "qxuv_macros.tex": {"writer": "write_quantum_xuv", "kind": "data", "sources": ["docs/data/quantum_xuv.json"],
                        "records": ["shonfeld2026", "mor2026"], "scripts": ["docs/quantum_xuv.py"]},
    "enginesfa_macros.tex": {"writer": "write_engines_sfa", "kind": "data",
                          "sources": ["docs/data/engine_numbers_sfa.json", "docs/data/clamp_theory.json"],
                          "records": ["engines_uniform", "engines_continuum", "engines_numerics", "engines_source", "engines_fano"],
                          "scripts": ["docs/engine_numbers_sfa.py", "docs/clamp_theory.py"]},
    "engineatoms_macros.tex": {"writer": "write_engines_atoms", "kind": "data",
                          "sources": ["src/ultrafastq/benchmarks/data/engines/adapters.json", "src/ultrafastq/benchmarks/data/engines/irecs.json", "src/ultrafastq/benchmarks/data/engines/manybody.json", "src/ultrafastq/benchmarks/data/engines/nondipole.json", "src/ultrafastq/benchmarks/data/engines/orbits.json", "src/ultrafastq/benchmarks/data/engines/dephasing_excitonic.json", "src/ultrafastq/benchmarks/data/engines/pearcey.json", "src/ultrafastq/benchmarks/data/engines/qrs_molecular.json", "src/ultrafastq/benchmarks/data/engines/response_table.json", "src/ultrafastq/benchmarks/data/engines/sampling.json", "src/ultrafastq/benchmarks/data/engines/source3d.json", "src/ultrafastq/benchmarks/data/engines/sources_protocol.json", "src/ultrafastq/benchmarks/data/engines/stochastic.json", "src/ultrafastq/benchmarks/data/engines/thick.json", "src/ultrafastq/benchmarks/data/engines/uppe.json"],
                          "records": ["engines_pearcey", "engines_qrs_molecular", "engines_krylov", "engines_source3d", "engines_manybody", "engines_orbits", "engines_nondipole", "engines_sampling", "engines_response_table", "engines_sources_protocol", "engines_uppe", "engines_thick_crystals", "engines_dephasing", "engines_excitonic", "engines_stochastic", "engines_adapters"],
                          "scripts": ["docs/engine_numbers_atoms_media.py"]},
    "engineorbits_macros.tex": {"writer": "write_engines_orbits", "kind": "data",
                          "sources": ["src/ultrafastq/benchmarks/data/engines/full_tail_tdse.json", "src/ultrafastq/benchmarks/data/engines/caustics.json",
                                      "src/ultrafastq/benchmarks/data/engines/rzt_table.json", "src/ultrafastq/benchmarks/data/engines/expansion_routes.json",
                                      "src/ultrafastq/benchmarks/data/engines/expansion_exact_partners.json",
                                      "src/ultrafastq/benchmarks/data/long_runs/2026-10-22_tdcis_uppe_orbits.json", "src/ultrafastq/benchmarks/data/long_runs/2026-10-22_converged_plateau.json"],
                          "records": ["coulomb_orbits_caustics", "harmonic_sources_from_tables", "expansion_routes_fixed_field", "photoelectron_orbits_etraj", "tdcis_xenon_hhg", "tdcis_argon_channels", "atomic_kernel_3d", "uppe_against_luna", "coulomb_orbits_against_3d", "attoclock_3d", "response_tables_3d", "hbn_excitons", "two_centre_minimum_3d", "photoelectron_plateau_3d", "tdse3d_clamp_factor", "clamp_factor_estimators", "qed_expansion_routes", "reproduction_at_scale"],
                          "scripts": ["docs/engine_numbers_molecules_uq.py", "docs/long_runs/2026-10-22_tdcis_uppe_orbits/analysis.py", "docs/long_runs/2026-10-22_converged_plateau/analysis.py"]},
    "xenonruns_macros.tex": {"writer": "write_xenon_runs", "kind": "data",
                           "sources": ["docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/derived.json"],
                           "records": ["tdcis_xenon_hhg", "tdcis_argon_channels", "uppe_against_luna", "photoelectron_plateau_3d", "tdse3d_clamp_factor", "tdse3d_against_qprop", "macroscopic_rzt", "reproduction_at_scale", "qed_expansion_routes"], "scripts": ["docs/long_runs/2026-10-31_xenon_rmt_absorbers/analysis.py"]},
    "independentruns_macros.tex": {"writer": "write_independent_runs", "kind": "data",
                           "sources": ["docs/long_runs/2026-11-03_independent_codes/data/derived.json"],
                           "records": ["molecular_channels_against_trecx", "tddft_lines", "photon_momentum_share", "tdcasscf_ladder", "emulators_at_scale", "mps_bond_dimension", "maxwell_bloch_gain", "tdcis_xenon_hhg", "silane_vibronic_coherence"], "scripts": ["docs/long_runs/2026-11-03_independent_codes/analysis.py"]},
    "partnerruns_macros.tex": {"writer": "write_partner_runs", "kind": "data",
                           "sources": ["docs/long_runs/2026-11-29_convergence_partners/data/derived.json"],
                           "records": ["tdse3d_clamp_factor", "photoelectron_plateau_3d", "tdse3d_against_qprop", "clamp_factor_estimators", "reproduction_at_scale", "tdcis_xenon_hhg", "records_at_scale", "molecular_channels_against_trecx", "tdcasscf_ladder", "silane_vibronic_coherence", "uppe_against_luna", "qed_expansion_routes", "tddft_lines"], "scripts": ["docs/long_runs/2026-11-29_convergence_partners/analysis.py"]},
    "ladderruns_macros.tex": {"writer": "write_ladder_runs", "kind": "data",
                           "sources": ["docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/data/derived.json"],
                           "records": ["tdcasscf_ladder", "tddft_lines"], "scripts": ["docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/analysis.py"]},
    "structured_macros.tex": {"writer": "write_structured", "kind": "suite", "sources": ["paper/data/validation_suite.json"],
                              "records": ["prabhu2026"], "scripts": []},
    "enginemolecules_macros.tex": {"writer": "write_engines_molecules", "kind": "data",
                           "sources": ["src/ultrafastq/benchmarks/data/engines/field_object.json",
                                       "src/ultrafastq/benchmarks/data/engines/emulators.json",
                                       "src/ultrafastq/benchmarks/data/engines/retrieval.json",
                                       "src/ultrafastq/benchmarks/data/engines/supermodes.json",
                                       "src/ultrafastq/benchmarks/data/engines/maxwell_bloch.json",
                                       "src/ultrafastq/benchmarks/data/engines/tdcasscf.json",
                                       "src/ultrafastq/benchmarks/data/engines/molecular_channels.json",
                                       "src/ultrafastq/benchmarks/data/engines/nuclear_motion.json",
                                       "src/ultrafastq/benchmarks/data/engines/tddft_adapters.json",
                                       "src/ultrafastq/benchmarks/data/engines/nondipole_3d.json",
                                       "src/ultrafastq/benchmarks/data/engines/nondipole_3d_box.json",
                                       "src/ultrafastq/benchmarks/data/engines/scts_qi.json", "src/ultrafastq/benchmarks/data/engines/xuv_tdcis_sbe.json",
                                       "src/ultrafastq/benchmarks/data/engines/kraken_argon.json"],
                           "records": ["field_objects", "emulators", "retrieval", "supermodes", "maxwell_bloch", "tdcasscf", "molecular_channels", "nuclear_motion_sih4", "tddft_adapters", "nondipole_3d", "scts_qi_hydrogen", "quantum_light_orbit_weights", "xuv_tdcis_and_sbe_methods", "argon_kraken", "consistency_matrix", "riveradean2026"],
                           "scripts": ["docs/engine_numbers_molecules_uq.py"]},
    "methods_macros.tex": {"writer": "write_methods", "kind": "data",
                           "sources": ["docs/data/multimode_wigner_jet.json", "docs/data/positive_p_gauge.json", "docs/data/autodiff_reference.json",
                                       "docs/data/quantum_orbits.json", "docs/data/coulomb_sfa.json", "docs/data/cylindrical_electron.json",
                                       "docs/data/tdse3d_methods.json", "docs/data/dyson_reference.json", "docs/data/depleted_attosecond_trains.json"],
                           "records": ["theory_core", "positive_p_gauge", "quantum_orbits", "cylindrical_qed", "tdse3d_methods", "molecules", "attosecond_trains", "consistency_matrix"],
                           "scripts": ["docs/multimode_wigner_jet.py", "docs/positive_p_gauge.py", "docs/autodiff_reference.py",
                                       "docs/quantum_orbits.py", "docs/coulomb_sfa.py", "docs/cylindrical_electron.py", "docs/tdse3d_methods.py",
                                       "docs/dyson_reference.py", "docs/depleted_attosecond_trains.py"]},
}

_NEWCOMMAND = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{")


def parse_macros(path: Path) -> dict[str, str]:
    """macro -> value of the ``\\newcommand`` lines of a generated file (balanced braces)."""
    text = Path(path).read_text()
    out = {}
    for m in _NEWCOMMAND.finditer(text):
        i, depth = m.end(), 1
        j = i
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        out[m.group(1)] = text[i:j - 1]
    return out


def printed_macros(paper_dir: Union[str, os.PathLike[str]]) -> dict[str, list[str]]:
    """The generated macros used by ``main.tex`` and ``supplement.tex`` and the files they input (not the files that
    define them): macro -> the files that print it."""
    paper_dir = Path(paper_dir)
    generated = set()
    for name in MACRO_FILES:
        p = paper_dir / name
        if p.exists():
            generated |= set(parse_macros(p))
    files = ["main.tex", "supplement.tex"]
    for top in ("main.tex", "supplement.tex"):
        files += [f if f.endswith(".tex") else f + ".tex" for f in re.findall(r"\\input\{([^}]+)\}", (paper_dir / top).read_text())]
    out: dict[str, set[str]] = {}
    for f in dict.fromkeys(files):
        p = paper_dir / f
        if not p.exists() or f in MACRO_FILES:
            continue
        text = re.sub(r"\\newcommand\{\\[A-Za-z]+\}", "", p.read_text())
        for m in re.finditer(r"\\([A-Za-z]+)", text):
            if m.group(1) in generated:
                out.setdefault(m.group(1), set()).add(f)
    return {k: sorted(v) for k, v in out.items()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sources(root: Path, patterns: Iterable[str]) -> dict[str, Optional[str]]:
    out: dict[str, Optional[str]] = {}
    for pat in patterns:
        hits = sorted(glob.glob(str(root / pat)))
        if not hits:
            out[pat] = None                                          # a declared source that does not exist
        for h in hits:
            out[os.path.relpath(h, root)] = _sha256(Path(h))
    return out


def _figure_bindings(paper_dir: Path, root: Path) -> dict[str, dict[str, Any]]:
    """The values of the figures (``figs/<name>.json``), each bound to its own figure's file, to the stored files the
    figure's script read (with their SHA-256 now, and as the script read them, ``drawn_with``) and to the records of the
    validation suite whose checks it read."""
    out: dict[str, dict[str, Any]] = {}
    for f in sorted((paper_dir / "figs").glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        reads = rec.get("reads") or {}
        drawn = dict(reads.get("files") or {})
        src: dict[str, Optional[str]] = {os.path.relpath(f, root) if f.resolve().is_relative_to(root.resolve())
                                         else f"paper/figs/{f.name}": _sha256(f)}
        for path in drawn:
            q = root / path
            src[path] = _sha256(q) if q.is_file() else None
        script = f"paper/figures/{rec.get('figure', f.stem)}.py"
        for macro in rec.get("values", {}):
            out[macro] = {"figure": rec.get("figure", f.stem), "sources": src, "drawn_with": drawn,
                          "records": list(reads.get("records") or []), "scripts": [script]}
    return out


def collect_bindings(paper_dir: Union[str, os.PathLike[str]], root: Union[str, os.PathLike[str]]) -> dict[str, dict[str, Any]]:
    """The bindings of every generated macro: macro -> {value, file, writer, kind, sources (path -> sha256), records,
    scripts}; a value of a figure is bound to its own figure (:func:`_figure_bindings`)."""
    paper_dir, root = Path(paper_dir), Path(root)
    out = {}
    figures = _figure_bindings(paper_dir, root) if (paper_dir / "figs").is_dir() else {}
    for name, spec in MACRO_FILES.items():
        p = paper_dir / name
        if not p.exists():
            continue
        src = _sources(root, spec["sources"])
        for macro, value in parse_macros(p).items():
            out[macro] = {"value": value, "file": name, "writer": spec["writer"], "kind": spec["kind"], "sources": src,
                          "records": list(spec["records"]), "scripts": list(spec["scripts"])}
            if name == "figure_values.tex" and macro in figures:
                out[macro].update(figures[macro])
    return out


def write_bindings(paper_dir: Union[str, os.PathLike[str]], root: Union[str, os.PathLike[str]], path: Optional[Path] = None) -> Path:
    """Write ``macro_bindings.json`` (the bindings at generation, with the hashes of their sources)."""
    paper_dir = Path(paper_dir)
    path = Path(path) if path is not None else paper_dir / "macro_bindings.json"
    path.write_text(json.dumps({"bindings": collect_bindings(paper_dir, root)}, indent=0, sort_keys=True) + "\n")
    return path


def binding_report(paper_dir: Union[str, os.PathLike[str]], root: Union[str, os.PathLike[str]], suite: Optional[dict[str, Any]] = None,
                   stored: Optional[Path] = None) -> dict[str, Any]:
    """The verdict of every printed macro (module docstring).  ``suite`` (a validation suite) is needed for the evidence
    records and the claims; without it only the existence and freshness of the sources are judged."""
    from .claims import CLAIMS, claim_verdict
    paper_dir, root = Path(paper_dir), Path(root)
    printed = printed_macros(paper_dir)
    stored = Path(stored) if stored is not None else paper_dir / "macro_bindings.json"
    recorded = json.loads(stored.read_text())["bindings"] if stored.exists() else {}
    current = collect_bindings(paper_dir, root)
    claims = {c.macro: c for c in CLAIMS}
    record_state: dict[str, dict[str, Any]] = {}
    st: Optional[dict[str, Any]]                                     # a record's state (None below: not in the suite)
    if suite is not None:
        from .validation import KNOWN_FAILURES
        for r in suite["results"]:
            st = record_state.setdefault(r.benchmark, {"checks": 0, "bad": []})
            st["checks"] += 1
            if not r.passed and (r.benchmark, r.check) not in KNOWN_FAILURES:
                st["bad"].append(r.check)
        for r in suite.get("limits", []):                   # a record that holds a limit of validity is in the suite
            record_state.setdefault(r.benchmark, {"checks": 0, "bad": []})
    verdicts: dict[str, dict[str, Any]] = {}
    for macro, where in sorted(printed.items()):
        b = current.get(macro)
        if b is None:
            verdicts[macro] = {"status": "unbound", "printed_in": where, "reasons": ["no binding"]}
            continue
        reasons = []
        status = "bound"
        missing = [p for p, h in b["sources"].items() if h is None]
        if missing:
            status, reasons = "unsupported", [f"missing source {m}" for m in missing]
        drawn = b.get("drawn_with") or {}
        moved = [p for p, h in drawn.items() if b["sources"].get(p) not in (None, h)]
        if status == "bound" and moved:
            status, reasons = "stale", [f"changed since the figure {b.get('figure')} was drawn: {m}" for m in moved]
        old = recorded.get(macro)
        if status == "bound" and old is not None:
            changed = [p for p, h in b["sources"].items() if old["sources"].get(p) not in (None, h)]
            if changed or old["value"] != b["value"]:
                status, reasons = "stale", [f"source changed since generation: {c}" for c in changed] or ["value changed"]
        if status == "bound" and suite is not None:
            for rec in b["records"]:
                st = record_state.get(rec)
                if st is None:
                    status = "unsupported"
                    reasons.append(f"evidence record {rec} not in the suite")
                elif st["bad"]:
                    status = "unsupported"
                    reasons.append(f"undocumented failures in {rec}: {', '.join(st['bad'][:3])}")
            if macro in claims:
                cv = claim_verdict(claims[macro], suite)
                if cv["verdict"] == "unsupported":
                    status = "unsupported"
                    reasons += list(cv.get("reasons", ["claim unsupported"]))
        verdicts[macro] = {"status": status, "printed_in": where, "file": b["file"], "writer": b["writer"], "kind": b["kind"],
                           "records": b["records"], "reasons": reasons}
    counts: dict[str, int] = {}
    for v in verdicts.values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    by_kind: dict[str, int] = {}
    for v in verdicts.values():
        if v["status"] == "bound":
            by_kind[v["kind"]] = by_kind.get(v["kind"], 0) + 1
    return {"printed": len(printed), "counts": counts, "by_kind": by_kind, "verdicts": verdicts,
            "claims": sum(1 for m in printed if m in claims), "suite_checked": suite is not None}
