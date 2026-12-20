# SPDX-License-Identifier: MIT
"""Curated experimental benchmarks + validation suite: headline values
from the anchor papers with provenance/confidence flags, CSV loader for
user digitizations, and validators running the library's own models.

Every check is classified (:data:`KINDS`): analytic identities, reference
data, reproductions of published simulations, quantitative comparisons,
parameter inferences, calibrated presets and qualitative signatures.
:func:`validation_dashboard` tabulates computed/measured/residual per check.
Cross-module identities live in :mod:`.identities`, classified statically
from the call graph as independent, shared-helper or delegation
(:func:`verify_classification`).
"""
from .anchors import ANCHOR_REFERENCES, anchor_map
from .coverage import core_fingerprint, coverage_matrix, escape_log
from .crosschecks import CROSSCHECKS, ENGINE_MODULES, uncovered_engines
from .dashboard import documented_counts, repository_counts, reproduction_gallery, residual_dashboard, suite_counts
from .datasets import (
    BenchmarkDataset,
    get_benchmark,
    list_benchmarks,
    load_digitized_csv,
)
from .harness import CapacityRow, ScalingRecord, capacity_matrix, performance_dashboard, scaling_measurement
from .identities import (
    IDENTITIES,
    RELATIONS,
    heralded_stats_fock_oracle,
    identities_table,
    kernel_route_validity_scan,
    number_covariance_fock_oracle,
    ptc_pair_state_from_monodromy,
    run_identity_checks,
    static_relation,
    two_level_emission_fock_oracle,
    verify_classification,
)
from .performance import parallel_timing_table, scaling_report
from .validation import (
    KINDS,
    ValidationResult,
    residuals_against_digitized,
    run_validation_suite,
    su11_parameter_inference,
    validation_dashboard,
)

__all__ = ["accuracy_targets", "EVIDENCE_CLASSES", "evidence_class", "evidence_counts", "reproduction_table", "WATCHLIST", "WatchItem", "promotion_rules", "watchlist", "watchlist_table",
    "parallel_timing_table",
    "reproduction_gallery", "residual_dashboard", "suite_counts", "repository_counts", "documented_counts", "ANCHOR_REFERENCES", "anchor_map", "core_fingerprint", "coverage_matrix", "escape_log", "ScalingRecord", "scaling_measurement",
           "performance_dashboard", "CapacityRow", "capacity_matrix", "CROSSCHECKS", "ENGINE_MODULES", "uncovered_engines",
    "BenchmarkDataset", "ValidationResult", "get_benchmark",
    "list_benchmarks", "load_digitized_csv", "run_validation_suite",
    "KINDS", "validation_dashboard", "residuals_against_digitized",
    "su11_parameter_inference",
    "IDENTITIES", "RELATIONS", "run_identity_checks", "verify_classification",
    "static_relation", "identities_table", "ptc_pair_state_from_monodromy",
    "heralded_stats_fock_oracle", "number_covariance_fock_oracle", "two_level_emission_fock_oracle", "kernel_route_validity_scan", "scaling_report",
]
# the package provides its mechanism view (the visual layer may not import this layer-4 package)
from . import views as views  # noqa: E402,F401
from .dashboard import EVIDENCE_CLASSES, evidence_class, evidence_counts, reproduction_table  # noqa: E402
from .targets import accuracy_targets  # noqa: E402,F401
from .watchlist import WATCHLIST, WatchItem, promotion_rules, watchlist, watchlist_table  # noqa: E402
