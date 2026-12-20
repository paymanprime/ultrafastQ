"""Case studies: the three composed studies run at reduced size and reproduce their headline structure."""

import numpy as np
import pytest

from ultrafastq.casestudies import (
    bsv_hhg_design_scan,
    comb_resource_comparison,
    streaking_certification_budget,
    supermode_extraction_key_rate,
)


def test_design_scan_small():
    out = bsv_hhg_design_scan(mode_numbers=(1, 4), intensities_wcm2=(1.0e14,), pressures_bar=(0.01, 0.1),
                              n_samples=8, n_cycles=6, pts_per_cycle=120)
    rows = out["rows"]
    assert len(rows) == 4 and all(r["extension_drop"] > 0 for r in rows)
    m1 = [r for r in rows if r["mode_number"] == 1]
    m4 = [r for r in rows if r["mode_number"] == 4]
    assert m1[0]["extension_drop"] >= m4[0]["extension_drop"]            # narrower distribution for larger M
    assert m1[0]["ionization_fraction"] > out["coherent"][1.0e14]["ionization_fraction"]
    assert all(np.isfinite(r["yield_ratio_macroscopic"]) for r in rows)
    assert "missing_for_quantitative" in out["scope"]


_SHORT = dict(mode_numbers=(1,), intensities_wcm2=(1.0e14,), pressures_bar=(0.03,), n_samples=8, n_cycles=6)


def test_design_scan_extends_the_range_until_it_holds_the_end():
    """On 120 points per cycle (top order H59.9) the -25 dB end of single-mode BSV at 1e14 W/cm^2 lies beyond the
    computed range. The scan extends the grid until the range holds the end with 30 % headroom, reads every value there
    (the same values as a scan started on that grid), and the end is the one of a grid 1.5 times as fine."""
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import GasJet
    from ultrafastq.semiclassical.sfa import measured_end
    from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

    out = bsv_hhg_design_scan(pts_per_cycle=120, **_SHORT)
    g, r = out["grids"][1.0e14], out["rows"][0]
    assert g["tried"][0] == 120 and len(g["tried"]) > 1 and g["unresolved"] == []
    assert r["pts_per_cycle"] == g["pts_per_cycle"] == g["tried"][-1] and r["flags"] == {}
    assert r["drop"] <= r["range_top"] / 1.3 and r["extension_drop"] > 15
    assert out["summary"]["n_flagged"] == 0 and out["summary"]["extension_drop_range"] == (r["extension_drop"],) * 2
    direct = bsv_hhg_design_scan(pts_per_cycle=g["pts_per_cycle"], **_SHORT)
    assert direct["grids"][1.0e14]["tried"] == [g["pts_per_cycle"]]
    for key in ("drop", "knee", "extension_drop", "extension_knee", "knee_macroscopic", "yield_ratio_macroscopic_per_node"):
        assert direct["rows"][0][key] == r[key]
    E0, w = intensity_wcm2_to_E0_au(1.0e14), wavelength_nm_to_omega_au(800.0)
    fine = run_experiment(BSVDriver(1), GasJet(0.579), E0, w, n_samples=8, n_cycles=6, pts_per_cycle=3 * g["pts_per_cycle"] // 2)
    n_c = (0.579 + 3.17 * E0**2 / (4 * w**2)) / w
    assert abs(measured_end(fine["harmonics"], fine["spectrum"], plateau_band=(11.0, n_c)).value - r["drop"]) < 0.5


def test_design_scan_flags_what_its_grid_does_not_resolve():
    """"""
    out = bsv_hhg_design_scan(pts_per_cycle=120, max_pts_per_cycle=120, **_SHORT)
    r = out["rows"][0]
    assert out["grids"][1.0e14]["tried"] == [120] and out["grids"][1.0e14]["unresolved"]
    assert np.isnan(r["drop"]) and "capped" in r["flags"]["drop"] and np.isnan(r["extension_drop"])
    assert np.isnan(r["knee"]) and np.isnan(r["extension_knee"]) and np.isnan(r["coherence_length_at_knee_mm"])
    assert np.isfinite(r["drop_coherent"]) and np.isfinite(r["knee_coherent"]) and np.isfinite(r["yield_ratio_single_atom"])
    assert out["summary"]["n_flagged"] == 1 and all(np.isnan(out["summary"]["extension_drop_range"]))
    with pytest.raises(ValueError, match="max_pts_per_cycle"):
        bsv_hhg_design_scan(pts_per_cycle=200, max_pts_per_cycle=100, **_SHORT)


@pytest.mark.convergence
def test_design_scan_resolves_the_range_end_at_its_defaults():
    """With 200 points per cycle (top H99.94) the -25 dB end of single-mode BSV on argon at 1.5e14 W/cm^2 (16 nodes,
    8 cycles) is the top of the range (run_experiment's cutoff_at_range_end), which would report a 62.6-order extension
    and a knee at H24.7; the scan reads them on 300 points per cycle: end H97.3 and knee H95.5, against H97.4 and H95.4
    at 600 points per cycle."""
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import GasJet
    from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

    E0, w = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)
    assert run_experiment(BSVDriver(1), GasJet(0.579), E0, w, n_samples=16, n_cycles=8.0, pts_per_cycle=200)["cutoff_at_range_end"]
    out = bsv_hhg_design_scan(mode_numbers=(1,), intensities_wcm2=(1.5e14,), pressures_bar=(0.03,))
    r = out["rows"][0]
    assert out["grids"][1.5e14]["tried"] == [200, 300] and r["flags"] == {}
    assert abs(r["drop"] - 97.4) < 0.3 and abs(r["drop_coherent"] - 37.0) < 0.3 and abs(r["knee"] - 95.4) < 0.3


def test_comb_resource_comparison_structure():
    out = comb_resource_comparison(r_target=0.5, transmissions=(1.0, 0.7))
    at1 = {r["source"]: r for r in out["rows"] if r["transmission"] == 1.0}
    assert at1["resonant (rank one)"]["n_squeezed_supermodes"] == 1
    assert at1["Mollow pairs (rank two)"]["n_squeezed_supermodes"] == 2
    assert at1["photonic time crystal"]["n_squeezed_supermodes"] == 6
    # direct pairs of a shared supermode carry no key; block-diagonal pairs do
    assert at1["resonant (rank one)"]["best_pair_key_rate"] == 0.0
    assert at1["Mollow pairs (rank two)"]["best_pair_key_rate"] == 0.0
    assert at1["photonic time crystal"]["best_pair_key_rate"] > 0.5
    assert at1["photonic time crystal"]["supermode_extracted_key_rate"] == at1["photonic time crystal"]["best_pair_key_rate"]
    # supermode extraction equalizes the twin-beam sources
    assert np.isclose(at1["Mollow pairs (rank two)"]["supermode_extracted_key_rate"],
                      at1["photonic time crystal"]["supermode_extracted_key_rate"], atol=1e-9)
    assert at1["resonant (rank one)"]["supermode_extracted_key_rate"] < 0.1
    # loss reduces every supermode to r' = 1/4 ln[(1 + T(e^{2r} - 1)) / (1 - T(1 - e^{-2r}))]
    at7 = {r["source"]: r for r in out["rows"] if r["transmission"] == 0.7}
    r_eff = 0.25 * np.log((1 + 0.7 * (np.exp(1.0) - 1)) / (1 - 0.7 * (1 - np.exp(-1.0))))
    assert np.isclose(at7["photonic time crystal"]["supermode_r"].max(), r_eff, atol=1e-6)
    assert supermode_extraction_key_rate(0.5, 1.0, "split_smsv")["key_rate"] < supermode_extraction_key_rate(0.5, 1.0, "tmsv")["key_rate"]


def test_certification_budget_small():
    out = streaking_certification_budget(r_values=(0.3,), alpha_abs=20.0, n_delays=24,
                                         n_datasets=12, n_datasets_lr=4, n_boot_lr=15)
    r = out["rows"][0]
    assert r["electrons_design"] > 0 and 0.3 < r["calibration_share"] < 0.7
    assert len(r["power_grid"]) == 4 and r["power_grid"][-1] >= r["power_grid"][0]
    assert 0 <= r["lr_power"] <= 1 and r["tau_e_max_calibrated_as"] > 100
    reg = out["regime"]                     # the defaults are the documented regime, rho = kappa^2 / 2 sigma0^2 = 0.32
    assert np.isclose(reg["vacuum_to_width_ratio"], 0.32) and 1.6 < reg["mode_side_nm"] < 1.8
    assert reg["reference"]["electron_budget_factor"] > 1e22


def test_propagation_anchors():
    """ANALYTIC: coherent source reproduces the Constant factor; phase-matched
    lossless squeezing adds; mismatch halves the squeezing coherence length."""
    import numpy as np

    from ultrafastq.casestudies import constant_yield_factor, propagate_harmonic_gaussian
    from ultrafastq.states import GaussianState
    coh = GaussianState.vacuum().displaced(1.0)
    for x, a in ((0.5, 0.0), (1.0, 0.0), (2.0, 0.5)):
        L = x * np.pi
        out = propagate_harmonic_gaussian(coh, [1.0], [a], L, n_slices=300)
        assert np.isclose(out["yield_factor"][0], constant_yield_factor(1.0, a, L), rtol=1e-2)   # slab discretization
    sq = GaussianState.squeezed_vacuum(0.5).displaced(1.0)
    pm = propagate_harmonic_gaussian(sq, [0.0], [0.0], 3.0, n_slices=300)
    assert np.isclose(pm["min_variance_out"][0], 0.5 * np.exp(-1.0), rtol=1e-6) and np.isclose(pm["purity"], 1.0)
    half = propagate_harmonic_gaussian(sq, [1.0], [0.0], 0.5 * np.pi, n_slices=300)   # L = L_coh/2
    full = propagate_harmonic_gaussian(sq, [1.0], [0.0], np.pi, n_slices=300)         # L = L_coh
    r_half = 0.5 * np.abs(np.sinc(0.5))       # r_net = r sinc(Δk L / π)
    assert np.isclose(half["min_variance_out"][0], 0.5 * np.exp(-2 * r_half), rtol=0.03)
    assert full["min_variance_out"][0] > 0.49 and full["yield_factor"][0] > 0.4
    lossy = propagate_harmonic_gaussian(sq, [1.0], [0.5], np.pi, n_slices=300)
    assert lossy["purity"] < 1.0


def test_statistics_inheritance_small():
    from ultrafastq.casestudies import statistics_inheritance_scan
    sc = statistics_inheritance_scan(orders=(3, 7, 11), drivers=("thermal",), n_samples=16, pts_per_cycle=100)
    rows = sc["rows"]
    assert all(r["g2_mixture"] > 1.0 for r in rows)
    assert all(r["g2_powerlaw_nodes"] > r["g2_mixture"] for r in rows)      # power law overstates
    assert all(0 <= r["tail_saturation"] < 0.5 for r in rows)               # depleted bright tail


def test_click_budget_small():
    from ultrafastq.casestudies import click_certification_budget
    from ultrafastq.hhg_click_statistics import heralded_interorder_stats
    pn = heralded_interorder_stats(r=0.6, herald_n=1, eta_a=1.0, eta_b=0.6)["p_conditional"][:40]
    b = click_certification_budget(pn, n_detectors=8, efficiency=0.5, shots_grid=(100, 1000), n_datasets=20)
    assert b["q_binomial_true"] < 0 and b["rows"][-1]["power_null_referred"] >= 0.9
    assert b["rows"][-1]["size_null_referred"] <= 0.25


def test_kerr_budget_small():
    from ultrafastq.casestudies import kerr_bsv_negativity_budget
    kb = kerr_bsv_negativity_budget(mean_photons=(4.0,), total_phases=(1.0,), losses=(1.0, 0.7, 0.52), n_samples=3)
    rows = kb["rows"]
    assert rows[0]["fraction_negative"] == 1.0 and rows[-1]["mean_wigner_min"] > rows[0]["mean_wigner_min"]
    assert "50 %" in kerr_bsv_negativity_budget.__doc__ or "½" in kerr_bsv_negativity_budget.__doc__
