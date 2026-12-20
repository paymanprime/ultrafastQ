"""Cutoff definitions and numerical convergence.

Anchors: the plateau knee (two-segment fit of the
harmonic-peak envelope) agrees with the three-step law ``I_p + 3.17 U_p``
and scales with ``U_p``; the −25 dB criterion marks the end of the
fall-off region and lies systematically beyond it; dt-normalized spectra
converge with the time grid; with depletion the BSV ensemble converges in
node count, whereas the undepleted ensemble's plateau yield keeps growing
with the node count because the intensity tail dominates (the
node-truncation artefact).
"""


import numpy as np
import pytest

from ultrafastq.drivers import BSVDriver, CoherentDriver
from ultrafastq.experiment import ensemble_convergence, run_experiment
from ultrafastq.media import GasJet
from ultrafastq.qhhg import cutoff_extension_estimate, saturation_field
from ultrafastq.semiclassical import (
    cutoff_energy,
    plateau_knee,
    ponderomotive_energy,
    sfa_dipole_spectrum,
    spectrum_cutoff,
)
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

OMEGA = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
IP = 0.5


class TestCutoffDefinitions:
    def test_knee_matches_three_step_law(self):
        """ANALYTIC: plateau knee within 12 % of I_p + 3.17 U_p at three
        intensities (drop criterion sits 6–8 orders beyond)."""
        for I in (1.0e14, 1.5e14, 2.5e14):
            E = intensity_wcm2_to_E0_au(I)
            h, s = sfa_dipole_spectrum(E, OMEGA, IP, n_cycles=8, pts_per_cycle=220)
            law = cutoff_energy(IP, E, OMEGA) / OMEGA
            knee = plateau_knee(h, s)
            drop = spectrum_cutoff(h, s)
            assert abs(knee - law) < 0.12 * law, (I, knee, law)
            assert drop > knee + 4.0

    def test_knee_scales_with_ponderomotive_energy(self):
        """ANALYTIC: Δknee / ΔU_p ≈ 3.17/ω within 20 %."""
        E1, E2 = intensity_wcm2_to_E0_au(1.0e14), intensity_wcm2_to_E0_au(2.5e14)
        h1, s1 = sfa_dipole_spectrum(E1, OMEGA, IP, n_cycles=8, pts_per_cycle=220)
        h2, s2 = sfa_dipole_spectrum(E2, OMEGA, IP, n_cycles=8, pts_per_cycle=220)
        dk = plateau_knee(h2, s2) - plateau_knee(h1, s1)
        dlaw = 3.17 * (ponderomotive_energy(E2, OMEGA)
                       - ponderomotive_energy(E1, OMEGA)) / OMEGA
        assert abs(dk - dlaw) < 0.2 * dlaw

    def test_knee_details_and_method_switch(self):
        h, s = sfa_dipole_spectrum(E0, OMEGA, IP, n_cycles=8, pts_per_cycle=220)
        d = plateau_knee(h, s, details=True)
        assert d["slope_falloff"] < -2.0            # dB per order
        assert abs(d["slope_plateau"]) < 1.5
        assert spectrum_cutoff(h, s, method="knee") == d["knee"]

    def test_knee_beyond_the_computed_range_is_reported(self):
        """"""
        E = intensity_wcm2_to_E0_au(8e14)
        h, s = sfa_dipole_spectrum(E, OMEGA, IP, n_cycles=8, pts_per_cycle=220)
        d = plateau_knee(h, s, details=True)
        assert d["at_boundary"] == "low" and d["knee"] == plateau_knee(h, s) == 5.0
        h1, s1 = sfa_dipole_spectrum(E0, OMEGA, IP, n_cycles=8, pts_per_cycle=220)
        assert plateau_knee(h1, s1, details=True)["at_boundary"] is None

    def test_experiment_reports_both_definitions(self):
        out = run_experiment(CoherentDriver(), GasJet(IP), E0, OMEGA,
                             n_cycles=6, pts_per_cycle=140)
        assert out["classical_cutoff_knee"] < out["classical_cutoff"]
        assert out["cutoff_knee"] == out["classical_cutoff_knee"]


class TestGridConvergence:
    def test_dt_normalized_spectrum_converges_with_grid(self):
        """Spectra are dt-normalized: plateau yield changes < 10 % from 220 to
        400 pts/cycle and the knee is grid-invariant."""
        res = {}
        for pts in (220, 300, 400):
            h, s = sfa_dipole_spectrum(E0, OMEGA, IP, n_cycles=8,
                                       pts_per_cycle=pts, depletion=True)
            m = (h > 5) & (h < 20)
            res[pts] = (s[m].sum(), plateau_knee(h, s))
        assert abs(res[400][0] - res[220][0]) < 0.10 * res[400][0]
        assert abs(res[400][0] - res[300][0]) < 0.05 * res[400][0]
        assert abs(res[400][1] - res[220][1]) <= 1.0

    def test_unnormalized_scaling_is_gone(self):
        """"""
        y = []
        for pts in (140, 400):
            h, s = sfa_dipole_spectrum(E0, OMEGA, IP, n_cycles=8, pts_per_cycle=pts)
            m = (h > 5) & (h < 20)
            y.append(s[m].sum())
        assert 0.5 < y[1] / y[0] < 2.0


class TestNodeConvergence:
    def test_depleted_ensemble_converges_with_nodes(self):
        """With depletion the BSV yield and knee converge in the node
        count (12 → 96 nodes within 15 % / 3 orders); without depletion the
        yield keeps growing with the node count (tail artefact, > 30 %)."""
        dep = ensemble_convergence(BSVDriver(1), GasJet(IP), E0, OMEGA,
                                   n_samples_list=(12, 24, 48, 96),
                                   pts_per_cycle_list=(140, 200),
                                   n_cycles=6, pts_per_cycle=140)
        und = ensemble_convergence(BSVDriver(1), GasJet(IP, depletion=False),
                                   E0, OMEGA, n_samples_list=(12, 96),
                                   pts_per_cycle_list=(140,),
                                   n_cycles=6, pts_per_cycle=140)
        d12, d24, d96 = dep["nodes"][12], dep["nodes"][24], dep["nodes"][96]
        u12, u96 = und["nodes"][12], und["nodes"][96]
        assert abs(d96["yield"] - d12["yield"]) < 0.15 * d96["yield"]
        assert abs(d96["knee"] - d24["knee"]) <= 3.0
        assert u96["yield"] > 1.3 * u12["yield"]
        assert dep["converged"]["nodes"]
        assert dep["node_changes"][-1]["yield_rel"] < 0.10
        # the grid table is reported at the largest node count
        assert set(dep["grid"]) == {140, 200}

    def test_the_verdict_takes_tol_and_reads_the_grid_end_against_a_fixed_band(self, monkeypatch):
        """The node verdict reads the end run_experiment returns ("drop"); the grid verdict reads the end against one
        band fixed in harmonic orders ("end", by measured_end), and needs it measured (status ok) at the last two grids."""
        import ultrafastq.experiment as ex
        runs = []

        def fake(*args, **kwargs):
            end, drop = runs.pop(0)
            h = np.arange(1.0, 100.0, 0.25)
            return {"harmonics": h, "spectrum": np.where(h < end, 1.0, 1e-4), "cutoff_knee": 30.0, "cutoff": drop,
                    "classical_cutoff_knee": 27.0, "ionization_fraction": 0.1}

        monkeypatch.setattr(ex, "run_experiment", fake)

        def report(rows, **kw):
            runs[:] = rows                                     # nodes 8 and 16, then the grids 140 and 200 at 16 nodes
            return ex.ensemble_convergence(None, None, E0, OMEGA, n_samples_list=(8, 16), pts_per_cycle_list=(140, 200), **kw)

        # the reading of run_experiment moves 5 orders with the grid, the spectrum does not: the grid has converged
        rep = report([(60.0, 70.0), (60.0, 75.0), (60.0, 80.0), (60.0, 85.0)])
        assert rep["converged"] == {"nodes": False, "grid": True} and rep["end_band"] == (11.0, 27.0)
        assert rep["grid_changes"][0]["drop_abs"] == 5.0 and rep["grid_changes"][0]["end_abs"] == 0.0
        # the spectrum's end moves 5 orders with the grid: it has not
        rep = report([(60.0, 70.0), (60.0, 70.0), (60.0, 80.0), (65.0, 80.0)])
        assert rep["converged"] == {"nodes": True, "grid": False} and abs(rep["grid_changes"][0]["end_abs"] - 5.0) < 0.5
        rep = report([(60.0, 70.0), (60.0, 75.0), (60.0, 80.0), (65.0, 80.0)], tol={"cutoff": 6.0})
        assert rep["converged"] == {"nodes": True, "grid": True}
        # an end at the top of the computed range is capped, not measured: no verdict of convergence from it
        rep = report([(60.0, 70.0), (60.0, 70.0), (200.0, 99.0), (200.0, 99.0)], end_band=(11.0, 30.0))
        assert rep["grid"][200]["end_status"] == "capped" and rep["converged"]["grid"] is False
        assert rep["end_band"] == (11.0, 30.0)
        with pytest.raises(ValueError, match="tol"):
            ex.ensemble_convergence(None, None, E0, OMEGA, tol={"end": 1.0})

    def test_a_grid_that_cuts_the_spectrum_is_not_converged(self):
        """At 130 points per cycle the axis of single-mode BSV on hydrogen stops at H65, below the end: the end is
        capped there and the grid verdict is False (8 nodes; the band H11 to N_c = 27.1 from the medium's Ip)."""
        rep = ensemble_convergence(BSVDriver(1), GasJet(IP), E0, OMEGA, n_samples_list=(8,), pts_per_cycle_list=(130, 220))
        assert abs(rep["end_band"][1] - 27.11) < 0.01
        assert rep["grid"][130]["end_status"] == "capped" and rep["grid"][220]["end_status"] == "ok"
        assert rep["converged"]["grid"] is False

    @pytest.mark.convergence
    def test_the_grid_verdict_judges_the_spectrum_not_the_reading(self):
        """Single-mode BSV on hydrogen at 1.5e14 W/cm^2, 32 nodes: run_experiment's end moves from H69.2 to H73.8 between
        220 and 300 points per cycle (its plateau level is taken over the lower half of the computed range), the end
        against the band H11 to N_c does not (H68.96, H68.97); the grid has converged (about 20 s)."""
        rep = ensemble_convergence(BSVDriver(1), GasJet(IP), E0, OMEGA, n_samples_list=(32,), pts_per_cycle_list=(220, 300))
        g = rep["grid_changes"][0]
        assert g["drop_abs"] > 4.0 and g["end_abs"] < 0.1 and g["yield_rel"] < 0.01 and g["knee_abs"] < 1.0
        assert rep["converged"]["grid"] is True

    def test_convergence_report_structure(self):
        rep = ensemble_convergence(CoherentDriver(), GasJet(IP), E0, OMEGA,
                                   n_samples_list=(4,), pts_per_cycle_list=(140, 180),
                                   n_cycles=6, pts_per_cycle=140)
        assert set(rep) == {"nodes", "grid", "node_changes", "grid_changes", "end_band", "converged"}
        assert rep["grid_changes"][0]["from"] == 140
        assert {"yield_rel", "knee_abs", "drop_abs", "end_abs"} <= set(rep["grid_changes"][0])
        for row in rep["grid"].values():
            assert {"yield", "knee", "drop", "end", "end_status", "ionization_fraction"} <= set(row)


class TestSaturationCap:
    def test_saturation_field_is_monotone_and_physical(self):
        """90 % ionization of hydrogen in an 8-cycle 800-nm pulse occurs at a
        few 10¹⁴ W/cm² (2–4 ⟨I⟩ at 1.5e14); longer pulses saturate earlier."""
        E_sat = saturation_field(OMEGA, IP, n_cycles=8)
        assert 1.5 < (E_sat / E0) ** 2 < 4.5
        assert saturation_field(OMEGA, IP, n_cycles=16) < E_sat

    def test_capped_estimate_is_below_undepleted_bound(self):
        est = cutoff_extension_estimate("bsv", E0, OMEGA, IP)
        assert est["saturated"]
        assert est["quantum_cutoff_order"] < est["quantum_cutoff_order_undepleted"]
        assert est["quantum_cutoff_order"] > est["classical_cutoff_order"]
        raw = cutoff_extension_estimate("bsv", E0, OMEGA, IP, saturation=False)
        assert raw["quantum_cutoff_order"] == raw["quantum_cutoff_order_undepleted"]
        assert not raw["saturated"]
        # a driver whose 98 % quantile lies below saturation is not capped
        weak = cutoff_extension_estimate("coherent", E0, OMEGA, IP)
        assert not weak["saturated"]
