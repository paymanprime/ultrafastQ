"""Coupling scale of the streaking certification.

κ = √(4π/(ωV)) is the vector-potential kick per unit quadrature of a mode of
quantization volume V (checked against the SI single-photon field
√(ħω/2ε₀V)); only ρ = κ²/2σ₀² enters the certification and the design
budget scales as (1 + 1/ρ)²; the case-study κ = 0.08 a.u. is a confined mode
of ~(1.7 nm)³, a free-space (10 µm)³ focus sits at ρ ~ 10⁻¹²; the design
estimate is independent of its reference electron number; the transform
limit bounds σ₀² from below at a given wavepacket duration."""

import numpy as np

from ultrafastq.casestudies import certification_budget_vs_ratio
from ultrafastq.expdata import required_electrons
from ultrafastq.quantum_streaking import (
    certification_regime,
    coupling_from_mode_volume,
    mode_volume_from_coupling,
)
from ultrafastq.quantum_streaking.streaking import AS_PER_AU, AU_PER_NM3, AU_PER_UM3

OMEGA = 0.05695          # 800 nm
T = 2 * np.pi / OMEGA
DELAYS = np.linspace(0.0, 2 * T, 48)


class TestCouplingScale:
    def test_kappa_from_si_single_photon_field(self):
        hbar, eps0, e, a0, Eh, c = (1.054571817e-34, 8.8541878128e-12, 1.602176634e-19,
                                   5.29177210903e-11, 4.3597447222071e-18, 2.99792458e8)
        omega_si = 2 * np.pi * c / 800e-9
        V = (10e-6) ** 3
        E1_au = np.sqrt(hbar * omega_si / (2 * eps0 * V)) / (Eh / (e * a0))
        kappa_si = np.sqrt(2.0) * E1_au / (hbar * omega_si / Eh)
        assert np.isclose(coupling_from_mode_volume(hbar * omega_si / Eh, V / a0**3), kappa_si, rtol=1e-9)
        assert 1.7e-7 < kappa_si < 1.9e-7

    def test_inverse_and_case_study_volume(self):
        for k in (0.08, 1e-3, 1.8e-7):
            assert np.isclose(coupling_from_mode_volume(OMEGA, mode_volume_from_coupling(k, OMEGA)), k, rtol=1e-12)
        side_nm = (mode_volume_from_coupling(0.08, OMEGA) / AU_PER_NM3) ** (1 / 3)
        assert 1.6 < side_nm < 1.8                                   # (1.7 nm)^3
        assert np.isclose(AU_PER_UM3, 1e9 * AU_PER_NM3)

    def test_regime_of_the_case_study(self):
        reg = certification_regime(0.08, 0.01, omega=OMEGA, p0=2.0, tau_e=334.0 / AS_PER_AU)
        assert np.isclose(reg["vacuum_to_width_ratio"], 0.32)
        assert 1.6 < reg["mode_side_nm"] < 1.8
        ref = reg["reference"]
        assert ref["volume_um3"] == 1000.0 and 1.7e-7 < ref["kappa"] < 1.9e-7
        assert 1e-12 < ref["vacuum_to_width_ratio"] < 2e-12
        assert 1e22 < ref["electron_budget_factor"] < 3e22
        fb = reg["fourier_bound"]
        assert fb["sigma0_sq_consistent"] and 3e-4 < fb["sigma0_sq_min"] < 3.5e-4   # 0.01 is above the bound
        assert 0.014 < fb["kappa_min_for_ratio"] < 0.015                             # rho = 0.32 at 334 as
        assert 100 < fb["mode_volume_max_nm3"] < 200
        # a wavepacket too short for the stated width is flagged
        assert not certification_regime(0.08, 1e-4, omega=OMEGA, tau_e=334.0 / AS_PER_AU)["fourier_bound"]["sigma0_sq_consistent"]


class TestDesignEstimate:
    def test_reference_independent_and_case_study_values(self):
        # converged delta-method estimates at rho = 0.32 (|alpha| does not enter the exact-trace fit)
        expected = {0.05: 1872, 0.1: 502, 0.2: 145, 0.3: 75}
        for r, n_exp in expected.items():
            d = required_electrons(r, DELAYS, omega=OMEGA, coupling=0.08, sigma0_sq=0.01)
            assert abs(d["electrons_per_delay"] - n_exp) <= 0.02 * n_exp, (r, d["electrons_per_delay"])
            assert d["n_reference"] >= 100 * d["electrons_per_delay"]
            assert np.isclose(d["vacuum_to_width_ratio"], 0.32)

    def test_small_ratio_does_not_report_unsqueezed(self):
        d = required_electrons(0.3, DELAYS, omega=OMEGA, coupling=0.01, sigma0_sq=0.01, n_max=10**9)
        assert 1.5e5 < d["electrons_per_delay"] < 3e5                  # a fixed 1000-electron reference fails here

    def test_budget_scales_as_one_plus_inverse_ratio_squared(self):
        out = certification_budget_vs_ratio(r=0.3, ratios=(0.32, 0.1, 0.01, 1e-3, 1e-6, 1.6e-12), omega=OMEGA)
        n = np.array([row["electrons_per_delay"] for row in out["rows"]])
        assert np.all(np.diff(n) > 0)                                  # monotone in the shrinking ratio
        assert all(1.0 <= row["ratio_to_law"] <= 1.15 for row in out["rows"])
        assert 1e24 < n[-1] < 3e24                                      # free-space (10 um)^3 focus
        assert np.isclose(out["rows"][-1]["mode_volume_nm3"], 1e12, rtol=0.03)
