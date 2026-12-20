"""Anchors for dose-limited metrology.

Exact closed forms: coherent transmission QFI = N/eta (the numeric
Gaussian chain matches to 1e-6 -- the convention anchor); the
dose-normalized coherent figure 1/(eta(1-eta)) is independent of probe
power; the Fock advantage per unit damage is exactly 1/(1-eta);
coherent lossy-phase QFI = 4 eta N; lossless all-squeezed phase QFI =
8N(N+1). The squeezed-vacuum transmission QFI is
N[eta^2 + (1-eta)^2]/{eta(1-eta)[1 + 2N eta(1-eta)]}, symmetric under
eta -> 1 - eta and not constant, and the lossy phase landscape is
NON-CONVEX in the squeeze fraction (a dip before the optimum) -- the
global-search requirement is itself an anchor. Damage budgets flip
feasibility at the analytic boundary.
"""

import numpy as np
import pytest

from ultrafastq.applications import (
    damage_threshold_shots,
    dose_normalized_fisher,
    optimal_probe_dose_limited,
    phase_qfi_lossy,
    probe_comparison,
    transmission_qfi,
)
from ultrafastq.gaussian_multimode import MultimodeGaussianState


class TestTransmissionAnchors:
    def test_coherent_numeric_matches_analytic(self):
        for eta in (0.3, 0.7):
            st = MultimodeGaussianState.vacuum(1).displace([2.0])
            num = transmission_qfi("custom", eta, state=st)
            assert np.isclose(num, 4.0 / eta, rtol=1e-5)
            assert np.isclose(transmission_qfi("coherent", eta, 4.0),
                              4.0 / eta, rtol=1e-12)

    def test_dose_normalized_coherent_power_independent(self):
        for eta in (0.3, 0.7):
            a = dose_normalized_fisher("transmission", "coherent",
                                       eta, 1.0)
            b = dose_normalized_fisher("transmission", "coherent",
                                       eta, 100.0)
            ref = 1.0 / (eta * (1.0 - eta))
            assert np.isclose(a["fisher_per_absorbed_photon"], ref,
                              rtol=1e-12)
            assert np.isclose(b["fisher_per_absorbed_photon"], ref,
                              rtol=1e-12)

    def test_fock_advantage_exact(self):
        for eta in (0.3, 0.6, 0.9):
            cmp = probe_comparison(eta, 4.0)
            assert np.isclose(cmp["fock_advantage_per_dose"],
                              1.0 / (1.0 - eta), rtol=1e-12)

    def test_squeezed_vacuum_closed_form_and_symmetry(self):
        """The squeezed-vacuum transmission QFI is N[eta^2 + (1-eta)^2]/{eta(1-eta)[1 + 2N eta(1-eta)]}: it depends
        on eta (21.2, 7.46, 4.12, 2.67 at eta = 0.1, 0.2, 0.3, 0.5 for N = 4), is the same at eta and 1 - eta, has
        its minimum 4N/(N+2) at eta = 1/2, never exceeds the Fock probe, and crosses the coherent probe."""
        def closed(eta, n):
            return n * (eta**2 + (1 - eta) ** 2) / (eta * (1 - eta) * (1 + 2 * n * eta * (1 - eta)))

        for n in (0.5, 4.0):
            for eta in (0.1, 0.2, 0.3, 0.5, 0.8, 0.9):
                f = transmission_qfi("squeezed_vacuum", eta, n)
                assert np.isclose(f, closed(eta, n), rtol=1e-5)
                assert np.isclose(f, transmission_qfi("squeezed_vacuum", 1 - eta, n), rtol=1e-5)
                assert f <= transmission_qfi("fock", eta, n) * (1 + 1e-9)
            assert np.isclose(transmission_qfi("squeezed_vacuum", 0.5, n), 4 * n / (n + 2), rtol=1e-5)
        values = [transmission_qfi("squeezed_vacuum", eta, 4.0) for eta in (0.1, 0.2, 0.3, 0.5)]
        assert np.allclose(values, [21.19, 7.456, 4.122, 2.667], rtol=1e-3)
        assert values[0] > 2 * values[1] > 2 * values[2] > 2 * values[3]            # far from constant
        # below the coherent probe N/eta for eta <= 1/2, above it at high transmission (beyond 3/4 for N = 4)
        for n in (0.5, 4.0):
            for eta in (0.1, 0.3, 0.5):
                assert transmission_qfi("squeezed_vacuum", eta, n) <= transmission_qfi("coherent", eta, n)
        assert transmission_qfi("squeezed_vacuum", 0.7, 4.0) < transmission_qfi("coherent", 0.7, 4.0)
        assert transmission_qfi("squeezed_vacuum", 0.8, 4.0) > transmission_qfi("coherent", 0.8, 4.0)
        assert transmission_qfi("squeezed_vacuum", 0.7, 0.5) > transmission_qfi("coherent", 0.7, 0.5)


class TestPhaseAnchors:
    def test_coherent_lossy_phase(self):
        for eta in (1.0, 0.3):
            assert np.isclose(phase_qfi_lossy(4.0, 0.0, eta),
                              4.0 * eta * 4.0, rtol=1e-5)

    def test_lossless_all_squeezed_exact(self):
        N = 4.0
        assert np.isclose(phase_qfi_lossy(N, 1.0, 1.0),
                          8.0 * N * (N + 1.0), rtol=1e-4)

    def test_lossy_landscape_nonconvex(self):
        """The dip: mid-fraction below BOTH endpoints at eta = 0.3."""
        lo = phase_qfi_lossy(4.0, 0.0, 0.3)
        mid = phase_qfi_lossy(4.0, 0.3, 0.3)
        hi = phase_qfi_lossy(4.0, 1.0, 0.3)
        assert mid < lo and mid < hi

    def test_optimal_probe_beats_endpoints(self):
        out = optimal_probe_dose_limited(0.3, 4.0, seed=1)
        assert out["qfi"] >= out["coherent_only_qfi"] * (1 - 1e-6)
        assert out["qfi"] >= out["all_squeezed_qfi"] * (1 - 1e-6)
        # lossless: all-squeezing optimal
        ideal = optimal_probe_dose_limited(1.0, 4.0, seed=2)
        assert ideal["squeeze_fraction"] > 0.95
        assert np.isclose(ideal["qfi"], 8.0 * 4.0 * 5.0, rtol=1e-3)


class TestPhaseOrientation:
    """"""

    def test_orientation_of_the_squeezing(self):
        amp = phase_qfi_lossy(4.0, 0.5, 1.0)                                  # default: squeezed along the displacement
        ph = phase_qfi_lossy(4.0, 0.5, 1.0, orientation="phase")
        r, a2 = np.arcsinh(np.sqrt(2.0)), 2.0
        assert np.isclose(amp, 4 * (a2 * np.exp(-2 * r) + 2 * np.sinh(r) ** 2 * np.cosh(r) ** 2), rtol=1e-4)
        assert np.isclose(ph, 4 * (a2 * np.exp(2 * r) + 2 * np.sinh(r) ** 2 * np.cosh(r) ** 2), rtol=1e-4)
        assert np.isclose(phase_qfi_lossy(4.0, 0.3, 0.3, orientation="optimal"),
                          phase_qfi_lossy(4.0, 0.3, 0.3, orientation="phase"), rtol=1e-6)
        for f in (0.0, 1.0):                                                   # the endpoints do not depend on it
            assert np.isclose(phase_qfi_lossy(4.0, f, 0.3, orientation="phase"), phase_qfi_lossy(4.0, f, 0.3), rtol=1e-6)
        with pytest.raises(ValueError):
            phase_qfi_lossy(4.0, 0.5, 0.3, orientation="diagonal")

    def test_the_optimal_probe_uses_the_phase_axis(self):
        out = optimal_probe_dose_limited(0.3, 4.0, seed=1)
        assert out["orientation"] == "phase" and out["squeeze_fraction"] < 0.3
        assert out["qfi"] > 1.07 * max(out["coherent_only_qfi"], out["all_squeezed_qfi"])   # 5.84 against 5.37


class TestDamageBudget:
    def test_feasibility_flip_at_analytic_boundary(self):
        # coherent transmission: F = N/eta; absorbed = (1-eta)N
        eta, N, sig = 0.7, 10.0, 0.01
        F = N / eta
        n_needed = int(np.ceil(1.0 / (F * sig**2)))
        dose_exact = n_needed * (1 - eta) * N
        ok = damage_threshold_shots(sig, dose_exact * 1.01,
                                    eta=eta, n_photons=N)
        bad = damage_threshold_shots(sig, dose_exact * 0.9,
                                     eta=eta, n_photons=N)
        assert ok["feasible"] and not bad["feasible"]
        assert ok["shots_required"] == n_needed

    def test_best_std_within_budget_roundtrip(self):
        out = damage_threshold_shots(1e-4, 50.0, eta=0.7,
                                     n_photons=10.0)
        assert not out["feasible"]
        n_max = int(np.floor(50.0 / 3.0))
        assert np.isclose(out["best_std_within_budget"],
                          1.0 / np.sqrt((10.0 / 0.7) * n_max),
                          rtol=1e-9)


class TestDomain:
    """Inputs outside the physical domain are refused; before, eta = 1.5 gave a negative phase QFI."""

    def test_unphysical_inputs_are_refused(self):
        for bad in (dict(eta=1.5), dict(eta=-0.1), dict(squeeze_fraction=1.5), dict(squeeze_fraction=-0.5),
                    dict(n_photons=-1.0), dict(eta=float("nan"))):
            kw = dict(n_photons=4.0, squeeze_fraction=0.5, eta=0.7) | bad
            with pytest.raises(ValueError):
                phase_qfi_lossy(kw["n_photons"], kw["squeeze_fraction"], kw["eta"])
        for eta in (0.0, 1.0, 1.5, -0.1):                                   # estimating eta needs 0 < eta < 1
            with pytest.raises(ValueError):
                transmission_qfi("coherent", eta, 4.0)
        for eta in (1.5, -0.2):
            with pytest.raises(ValueError):
                optimal_probe_dose_limited(eta, 4.0)
        with pytest.raises(ValueError):
            probe_comparison(1.2, 4.0)
        with pytest.raises(ValueError):
            dose_normalized_fisher("phase", eta=2.0, n_photons=4.0, squeeze_fraction=0.5)

    def test_the_ends_of_the_domain_are_accepted(self):
        assert phase_qfi_lossy(4.0, 0.5, 0.0) < 1e-12 and phase_qfi_lossy(4.0, 0.0, 1.0) > 0
        assert np.isclose(phase_qfi_lossy(4.0, 0.0, 1.0), 16.0, rtol=1e-6)    # coherent, lossless: 4 eta N
        assert phase_qfi_lossy(0.0, 0.5, 0.7) < 1e-12
