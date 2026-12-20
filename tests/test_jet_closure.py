# SPDX-License-Identifier: MIT
"""The jet (m and v of a real medium) and the second-order closure."""
import numpy as np
import pytest
from scipy.special import j1

from ultrafastq.correlations.jet import (
    absorption_limited_gain,
    branch_moments,
    closure_scan,
    emitters_per_coherence_cell,
    jet_decomposition,
    jet_shells,
    qed_emitter_grid,
)
from ultrafastq.propagation.macroscopic_bsv import phase_matching_amplitude, phase_matching_factor


def _toy_grid():
    """A single-atom grid with a steep power law and a linear ionization (no SFA run needed)."""
    I = np.geomspace(1e13, 4e15, 40)
    q = np.arange(1.0, 40.0, 0.5)
    S = (I[:, None] / 1e14) ** 6 * np.exp(-q[None, :] / 10.0)
    eta = np.clip(I / 2e15, 0, 1)
    return {"intensities": I, "harmonics": q, "spectra": S, "eta_peak": eta, "eta_end": eta}


def test_build_up_amplitude_is_the_root_of_the_phase_matching_factor():
    eta = np.array([0.0, 0.05, 0.3])
    pm = phase_matching_amplitude([13, 21], eta, pressure_bar=0.2, length_m=2e-3)
    assert np.allclose(np.abs(pm["b"]) ** 2, phase_matching_factor([13, 21], eta, pressure_bar=0.2, length_m=2e-3), rtol=1e-12, atol=0)
    # the integral (1/L) int exp(i dk z) exp(-(L - z)/2L_abs) dz, up to the exit phase
    L = 2e-3
    z = np.linspace(0, L, 200001)
    for i in range(3):
        dk, la = pm["delta_k"][i, 1], np.ravel(pm["l_abs"])[1]
        f = np.exp(1j * dk * z) * np.exp(-(L - z) / (2 * la))
        num = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(z)) / L
        assert abs(num * np.exp(-1j * dk * L) - pm["b"][i, 1]) < 1e-8
    assert np.allclose(pm["tau"], np.ravel(pm["l_abs"]) / L * (1 - np.exp(-L / np.ravel(pm["l_abs"]))))


def test_coherent_far_field_of_a_phased_disk_is_lambda_squared_over_its_area():
    """Parseval: int dOmega |FT(k sin theta)|^2 -> lambda^2 A for a uniform disk much wider than lambda (the basis of N_c)."""
    lam = 1.0
    k = 2 * np.pi / lam
    for R, tol in ((10.0, 0.03), (40.0, 0.01)):
        th = np.linspace(1e-9, np.pi / 2, 400001)
        x = k * np.sin(th) * R
        ft = 2 * np.pi * R**2 * j1(x) / x
        val = np.sum(2 * np.pi * np.sin(th) * ft**2) * (th[1] - th[0])
        assert abs(val / (lam**2 * np.pi * R**2) - 1) < tol


def test_emitters_per_cell_scale_with_density_length_and_wavelength():
    n1 = emitters_per_coherence_cell(19, pressure_bar=0.1, length_m=1e-3)
    assert np.isclose(emitters_per_coherence_cell(19, pressure_bar=0.2, length_m=3e-3), 6 * n1)
    assert np.isclose(emitters_per_coherence_cell(38, pressure_bar=0.1, length_m=1e-3), n1 / 4)
    assert np.isclose(emitters_per_coherence_cell(19, pressure_bar=0.1, length_m=1e-3, acceptance_sr=1e-4), n1 * (8 * np.pi / 3) / 1e-4)
    rho_l = 0.1 * 2.5e25 * 1e-3
    assert np.isclose(n1, 3 * rho_l * (800e-9 / 19) ** 2 / (8 * np.pi))


def test_jet_parts_identities_and_the_generalized_law():
    g = _toy_grid()
    for s1 in (0.2, 0.9):
        j = jet_shells(g, 1.5e14, 19, share=s1, pressure_bar=0.05, length_m=5e-4, n_shots=120)
        d = jet_decomposition(j)
        assert d["coherent"] < 1e-12 * d["shared"]                     # BSV: the odd harmonic changes sign with the field
        assert abs(d["share"] / d["law"] - 1) < 1e-12 and abs(d["s_bar"] - s1) < 1e-12
        assert np.isclose(d["intrinsic"] / d["total"], d["share"])
    # an intensity-dependent share: the law holds with the photon-weighted single-emitter share
    j = jet_shells(g, 1.5e14, 19, share=lambda I: 0.1 + 0.8 * (I / (I + 1e14)), pressure_bar=0.05, length_m=5e-4, n_shots=120)
    d = jet_decomposition(j)
    assert abs(d["share"] / d["law"] - 1) < 1e-12 and 0.1 < d["s_bar"] < 0.9
    # a coherent driver: no shared part
    dc = jet_decomposition(jet_shells(g, 1.5e14, 19, n_modes=0, share=0.5, pressure_bar=0.05, length_m=5e-4))
    assert dc["shared"] < 1e-12 * dc["coherent"]
    # no phase matching: G = N_c and F_eff = 1
    dn = jet_decomposition(jet_shells(g, 1.5e14, 19, share=0.5, phase_matching="none", pressure_bar=0.05, length_m=5e-4, n_shots=60))
    assert np.isclose(dn["F_eff"], 1.0) and np.isclose(dn["gain"], dn["N_c"])


def test_jet_yields_are_the_quantum_phase_matching_focal_averages():
    from ultrafastq.propagation.quantum_phase_matching import macroscopic_statistics
    g = _toy_grid()
    d = jet_decomposition(jet_shells(g, 2e14, 21, share=0.3, pressure_bar=0.1, length_m=1e-3, n_shots=100, focal_nodes=32, u_min=1e-2))
    st = macroscopic_statistics(g, 2e14, [21], n_modes=1.0, n_nodes=100, focal="nodes", n_focal=32, u_min=1e-2, pressure_bar=0.1, length_m=1e-3)
    assert abs(d["phase_matched_yield"] / st["macroscopic"]["mean"][0] - 1) < 1e-12
    assert abs(d["bare_yield"] / st["single_atom"]["mean"][0] - 1) < 1e-12


def test_long_jet_reaches_the_absorption_limited_gain():
    g = _toy_grid()
    d = jet_decomposition(jet_shells(g, 1.5e14, 19, n_modes=0, share=0.5, pressure_bar=0.1, length_m=0.3, focal=False, phase_matching="no_plasma"))
    assert abs(d["gain"] / absorption_limited_gain(19, 0.0, pressure_bar=0.1) - 1) < 1e-9
    # without dispersion the limit is 3 lambda^2 / (2 pi sigma), independent of the pressure
    from ultrafastq.propagation import phasematching as pmod
    sig = pmod.xuv_cross_section("Ar", 19 * 1239.84193 / 800.0)
    old = dict(pmod.GAS_DELTA_N_800)
    try:
        pmod.GAS_DELTA_N_800["Ar"] = 0.0
        for p in (0.01, 1.0):
            assert np.isclose(absorption_limited_gain(19, 0.0, pressure_bar=p), 3 * (800e-9 / 19) ** 2 / (2 * np.pi * sig), rtol=1e-12)
    finally:
        pmod.GAS_DELTA_N_800.clear()
        pmod.GAS_DELTA_N_800.update(old)


def test_absorption_limited_gain_at_zero_ionization_carries_the_neutral_mismatch():
    # the docstring as corrected: at eta = 0 the mismatch is the neutral q k_1 Delta n, so the gain is below 3 lambda^2
    # / (2 pi sigma); it reaches that value only where the plasma cancels the neutral dispersion
    from ultrafastq.propagation import phasematching as pmod
    q, lam = 19, 800e-9
    lam_q, sig = lam / q, pmod.xuv_cross_section("Ar", 19 * 1239.84193 / 800.0)
    pm_val = 3 * lam_q**2 / (2 * np.pi * sig)
    for p in (0.01, 0.1, 1.0):
        pm = phase_matching_amplitude([q], np.array([0.0]), pressure_bar=p, length_m=1.0)
        dk, l_abs = float(pm["delta_k"][0, 0]), float(np.ravel(pm["l_abs"])[0])
        assert np.isclose(dk, q * 2 * np.pi / lam * pmod.GAS_DELTA_N_800["Ar"] * p, rtol=1e-12)
        closed = p * pmod.RHO_ATM * lam_q**2 / (8 * np.pi / 3 * l_abs * (dk**2 + 0.25 / l_abs**2))
        assert np.isclose(absorption_limited_gain(q, 0.0, pressure_bar=p), closed, rtol=1e-12)
        assert np.isclose(absorption_limited_gain(q, 0.0, pressure_bar=p), 1.2604e5, rtol=1e-4) and closed < 0.5 * pm_val
    a = q * 2 * np.pi / lam * pmod.GAS_DELTA_N_800["Ar"]
    b = (q - 1 / q) * pmod.R_E * lam * pmod.RHO_ATM
    eta_pm = a / (a + b)                                           # Delta k = 0, the same at every pressure
    assert abs(eta_pm - pmod.critical_ionization("Ar")) < 2e-4
    for p in (0.01, 1.0):
        assert np.isclose(absorption_limited_gain(q, eta_pm, pressure_bar=p), pm_val, rtol=1e-9)


def test_no_absorption_limited_gain_for_a_harmonic_that_is_not_absorbed():
    """H9 of 800 nm (13.9 eV) lies below argon's ionization threshold: a jet does not saturate for it, and the gain of
    the long-jet limit is refused; its shells carry the mean transmission one."""
    import pytest

    from ultrafastq.correlations.jet import absorption_limited_gain
    with pytest.raises(ValueError, match="not absorbed"):
        absorption_limited_gain(9, 0.0, gas="Ar", pressure_bar=0.1)
    assert absorption_limited_gain(11, 0.0, gas="Ar", pressure_bar=0.1) > 0
    pm = phase_matching_amplitude([9], np.array([0.0]), pressure_bar=0.1, length_m=1e-3)
    assert pm["tau"][0] == 1.0 and np.isinf(pm["l_abs"][0])


def test_branch_moments_of_coherent_and_fock_states():
    from math import factorial
    m = 12
    a = np.diag(np.sqrt(np.arange(1, m)), 1)
    beta = 0.7 - 0.4j
    coh = np.array([np.exp(-abs(beta) ** 2 / 2) * beta**k / np.sqrt(factorial(k)) for k in range(m)], complex)
    r = branch_moments(coh, a)
    assert abs(r["beta"] - beta) < 1e-6 and max(abs(r["n"]), abs(r["M"]), abs(r["kappa_21"]), abs(r["kappa_3"]), abs(r["kappa_22"])) < 1e-6
    one = np.zeros(m, complex)
    one[1] = 1.0
    r1 = branch_moments(one, a)
    assert abs(r1["n"] - 1) < 1e-14 and abs(r1["kappa_22"] + 2) < 1e-14       # <a^dag2 a^2> = 0 for one photon


def test_closure_scan_structure_and_parity():
    r = closure_scan((1, 2), n_branches=16, steps=200)
    for row in r["per_n"]:
        for h in ("H3", "H5"):
            x = row[h]
            assert abs(x["closure_error"] - x["third_order"] - x["fourth_order"]) < 1e-12
            assert x["global_third_cumulants"] < 1e-12 and x["global_mean_over_rms"] < 1e-12
            assert x["g2_exact"] > x["g2_global_closure"]
            assert 0 < x["share"] < 1
    s = [row["H3"]["share"] for row in r["per_n"]]
    assert s[1] < s[0]                                                  # coherent emission adds in amplitude


def test_qed_emitter_grid_format():
    g = qed_emitter_grid([1e14], orders=(3, 5), box=40.0, spacing=0.4, dt=0.1, cycles=0.5, absorber_width=8.0)
    assert g["spectra"].shape == (1, 2) and g["intrinsic"].shape == (1, 2)
    assert np.all(g["intrinsic"] >= -1e-15) and np.all((g["share"] >= 0) & (g["share"] <= 1))
    assert np.allclose(g["share"], g["intrinsic"] / (g["intrinsic"] + g["spectra"]))
    with pytest.raises(ValueError):
        jet_shells(g, 1e14, 5)                                          # one intensity: nothing to interpolate
    with pytest.raises(KeyError):
        jet_shells(_toy_grid(), 1e14, 5, gas="Unobtainium")
