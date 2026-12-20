"""Anchors for the optimize module: KNOWN-OPTIMUM RECOVERY.

Like expdata, this infrastructure module is anchored by calibration
properties: the optimizer must rediscover physics the library has
already proven -- the paraboloid plumbing check to 1e-3, the
near-resonant-strongest law (Delta* = 0), the monotone-in-k Manceau
protection (boundary optimum, value above the k = 3 landmark), exact
mode-number targeting, monotone certification margin, correct Pareto
non-domination, negative curvature at maxima, and seed determinism.
"""

import numpy as np

from ultrafastq.optimize import (
    OBJECTIVES,
    optimize_design,
    pareto_front,
    sensitivity_scan,
)


class TestPlumbing:
    def test_custom_objective_paraboloid(self):
        res = optimize_design(
            lambda p: -(p["x"] - 0.3) ** 2 - (p["y"] + 0.2) ** 2,
            bounds={"x": (-1, 1), "y": (-1, 1)}, seed=1)
        assert abs(res["best_params"]["x"] - 0.3) < 1e-3
        assert abs(res["best_params"]["y"] + 0.2) < 1e-3
        assert res["best_value"] > -1e-6

    def test_seed_determinism(self):
        f = lambda p: -(p["x"] - 0.5) ** 2          # noqa: E731
        a = optimize_design(f, bounds={"x": (0, 1)}, seed=7)
        b = optimize_design(f, bounds={"x": (0, 1)}, seed=7)
        assert a["best_params"] == b["best_params"]
        assert a["best_value"] == b["best_value"]

    def test_nelder_mead_path(self):
        res = optimize_design(lambda p: -(p["x"] - 0.4) ** 2,
                              bounds={"x": (0, 1)},
                              method="nelder-mead")
        assert abs(res["best_params"]["x"] - 0.4) < 1e-3

    def test_registry_complete(self):
        for name, entry in OBJECTIVES.items():
            assert "builder" in entry
            assert "default_bounds" in entry
            assert entry["description"]


class TestKnownOptima:
    def test_entangler_rediscovers_resonance(self):
        """Near-resonant media strongest: Delta* = 0."""
        res = optimize_design("entangler_logneg",
                              bounds={"detuning": (0.0, 1.5)},
                              fixed={"rabi_peak": 0.4,
                                     "flat_fraction": 0.5},
                              maxiter=25, popsize=8, seed=2)
        assert res["best_params"]["detuning"] < 0.02
        from ultrafastq.resonant_hhg_entangler import entangled_harmonic_state

        direct = entangled_harmonic_state(
            [11, 13, 15, 17, 19], rabi_peak=0.4, detuning=0.0,
            envelope_kind="flat_top",
            flat_fraction=0.5)["state"].log_negativity([0])
        assert np.isclose(res["best_value"], direct, rtol=1e-3)

    def test_su11_loss_protection_boundary(self):
        """Monotone-in-k protection at 80% loss: optimum at the upper
        bound, value above the k = 3 landmark (2.87)."""
        res = optimize_design("su11_qfi_lossy",
                              bounds={"unbalance": (1.0, 4.0)},
                              fixed={"r1": 0.7, "eta_detection": 0.2},
                              maxiter=20, popsize=6, seed=3)
        assert res["best_params"]["unbalance"] > 3.8
        assert res["best_value"] > 2.9

    def test_bsv_mode_target_hit(self):
        for target in (1.3, 2.0):
            res = optimize_design("bsv_mode_target",
                                  fixed={"target_m": target},
                                  maxiter=30, popsize=8, seed=4)
            from ultrafastq.bsv_source import schmidt_spectrum

            m = schmidt_spectrum(
                res["best_params"]["gain"], 1.0,
                res["best_params"]["phasematch_sigma"])["m_eff"]
            assert abs(m - target) < 0.01

    def test_streaking_margin_monotone_boundary(self):
        res = optimize_design("streaking_margin",
                              bounds={"coupling": (0.02, 0.15)},
                              fixed={"n_cycles": 6.0,
                                     "electrons_per_delay": 200},
                              maxiter=15, popsize=6, seed=5)
        assert res["best_params"]["coupling"] > 0.145
        assert res["best_value"] > 10.0

    def test_mollow_epr_resonant(self):
        res = optimize_design("mollow_epr",
                              bounds={"detuning": (0.0, 1.5)},
                              fixed={"rabi_peak": 0.5},
                              maxiter=15, popsize=6, seed=6)
        assert res["best_params"]["detuning"] < 0.05

    def test_k_pair_objective_runs(self):
        res = optimize_design("entangler_k_pair",
                              bounds={"chirp": (0.0, 0.005)},
                              fixed={"rabi_peak": 0.5,
                                     "n_time_slices": 6},
                              maxiter=8, popsize=5, seed=7)
        assert res["best_value"] > 1.0     # beyond rank-one


class TestParetoAndSensitivity:
    def test_pareto_non_domination(self):
        """Toy pair with a genuine interior-dominated region."""
        fa = lambda p: p["x"]                          # noqa: E731
        fb = lambda p: -(p["x"] - 0.3) ** 2            # noqa: E731
        pf = pareto_front(fa, fb, bounds={"x": (0.0, 1.0)}, n_grid=11)
        # points with x < 0.3 are dominated (both objectives improve
        # moving right); front = x >= 0.3
        assert np.all(pf["pareto_params"][:, 0] >= 0.3 - 1e-9)
        # non-domination property holds pairwise on the front
        a, b = pf["pareto_a"], pf["pareto_b"]
        for i in range(len(a)):
            assert not np.any((a >= a[i]) & (b >= b[i])
                              & ((a > a[i]) | (b > b[i])))

    def test_pareto_physics_tradeoff(self):
        pf = pareto_front(
            "su11_qfi_lossy",
            lambda p: -2 * np.sinh(p["r1"]) ** 2,
            bounds={"r1": (0.3, 1.2)},
            fixed={"eta_detection": 0.2, "unbalance": 2.0}, n_grid=6)
        assert pf["pareto_mask"].sum() == 6     # genuine trade-off
        assert np.all(np.diff(pf["pareto_a"]) > 0)
        assert np.all(np.diff(pf["pareto_b"]) < 0)

    def test_sensitivity_negative_curvature_at_max(self):
        sens = sensitivity_scan(
            lambda p: -(p["x"] - 0.3) ** 2, {"x": 0.3},
            spans={"x": 0.2}, n_points=11)
        assert sens["scans"]["x"]["curvature"] < -1.5
        assert np.isclose(sens["value_at_optimum"], 0.0, atol=1e-12)

    def test_sensitivity_physics(self):
        sens = sensitivity_scan("entangler_logneg",
                                {"detuning": 0.0},
                                fixed={"rabi_peak": 0.4,
                                       "flat_fraction": 0.5},
                                rel_span=0.3, n_points=9)
        ys = sens["scans"]["detuning"]["objective"]
        assert ys[len(ys) // 2] >= ys[-1]      # falls off resonance
