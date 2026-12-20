"""Per-node propagation of the design scan, populated typed schemas, typed
certification, tier promotion rule."""

import numpy as np

from ultrafastq.api_stability import CORE, EXPERIMENTAL, PROMOTION_CANDIDATES, stability
from ultrafastq.casestudies import bsv_hhg_design_scan
from ultrafastq.drivers import BSVDriver
from ultrafastq.expdata import certify_squeezing_calibrated, sample_streaking_counts
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.results import Certification, Spectrum
from ultrafastq.states import GaussianState
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au


def test_per_node_propagation_differs_for_broad_and_agrees_for_narrow_distributions():
    out = bsv_hhg_design_scan(mode_numbers=(1, 4), intensities_wcm2=(1.0e14,), pressures_bar=(0.01,), n_samples=12, pts_per_cycle=160)
    r1 = next(r for r in out["rows"] if r["mode_number"] == 1)
    r4 = next(r for r in out["rows"] if r["mode_number"] == 4)
    assert r1["yield_ratio_macroscopic_per_node"] < 0.8 * r1["yield_ratio_macroscopic"]        # single mode: mean route overstates
    assert r1["extension_knee_macroscopic_per_node"] < 0.5 * r1["extension_knee_macroscopic"]
    assert 0.7 < r4["per_node_over_mean_yield"] < 1.4                                          # four modes: routes agree
    assert r1["propagation_mode"] == "both" and "per-node route" in out["scope"]


def test_typed_spectrum_and_certification_fields_are_populated():
    W = wavelength_nm_to_omega_au(800.0)
    sp = run_experiment(BSVDriver(1), GasJet(0.5), intensity_wcm2_to_E0_au(1e14), W, n_samples=3, n_cycles=4, pts_per_cycle=60, typed=True)
    assert isinstance(sp, Spectrum) and sp.nodes is not None and len(sp.nodes) == 3 and np.isclose(sp.weights.sum(), 1.0)
    assert sp["validity"]["status"] == "bright-limit"                                  # the validity is carried
    w = 0.057
    tau = np.linspace(0, 4 * 2 * np.pi / w, 48)
    rng = np.random.default_rng(1)
    tr = sample_streaking_counts(streaking_trace(GaussianState.squeezed_vacuum(0.3).displaced(2.0), tau, omega=w), 300, rng)
    c = certify_squeezing_calibrated(tr, method="z_bootstrap", n_boot=60, rng=rng, typed=True)
    assert isinstance(c, Certification) and c.n_per_delay == 300 and c.test == "certify_squeezing_calibrated" and c.certified
    d = certify_squeezing_calibrated(tr, method="z_bootstrap", n_boot=60, rng=rng)
    assert d["n_per_delay"] == 300


def test_new_namespaces_are_experimental_until_promotion():
    for ns in ("results", "units", "serialization", "recipes"):
        assert stability(ns) == "experimental" and ns in PROMOTION_CANDIDATES and ns not in CORE and ns in EXPERIMENTAL
