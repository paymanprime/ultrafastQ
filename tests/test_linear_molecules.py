"""Linear molecules in the partial-wave basis."""
import numpy as np

from ultrafastq.tdse3d.molecular import H2PLUS_R2, axial_multipoles, legendre_matrix, molecular_bound_states
from ultrafastq.tdse3d.propagate import coupling_coefficients


def test_multipoles_and_angular_elements():
    from scipy.special import eval_legendre
    V = axial_multipoles(np.array([2.5]), [(1.0, 1.0), (-1.0, 1.0)], 80)[:, 0]
    series = sum(V[lam] * eval_legendre(lam, np.cos(0.4)) for lam in range(81))
    x, z = 2.5 * np.sin(0.4), 2.5 * np.cos(0.4)
    assert abs(series + 1 / np.hypot(x, z - 1) + 1 / np.hypot(x, z + 1)) < 1e-10
    assert np.max(np.abs(V[1::2])) == 0.0
    assert np.allclose(np.diag(legendre_matrix(8, 1), 1), coupling_coefficients(8), atol=1e-13)


def test_h2plus_ground_state():
    g = molecular_bound_states([(1.0, 1.0), (-1.0, 1.0)], l_max=30, dr=0.0125, r_max=25.0, n_states=1, sigma=-1.3, parity=+1)["energies"][0]
    assert abs(g - H2PLUS_R2["1s_sigma_g"]) < 5e-5


def test_molecular_propagation_is_stationary_and_the_data_are_stored():
    from pathlib import Path

    from ultrafastq.tdse3d.molecular import molecular_tdse_run
    ff = molecular_tdse_run([(1.0, 1.0), (-1.0, 1.0)], None, l_max=12, dr=0.1, r_abs=12.0, width=6.0, dt=0.0125, field_free_time=5.0)
    assert abs(ff["overlap"]) > 0.9999
    assert abs(np.angle(ff["overlap"] * np.exp(1j * ff["energy"] * 5.0))) < 0.02
    data = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "h2plus"
    for f in ("h2plus_r2_hhg.npz", "h2plus_r2_hhg_2p6e14.npz", "h2plus_r2_gated.npz"):
        assert (data / f).exists()


def test_noise_symmetry_breaking_engine():
    from ultrafastq.qhhg.noise_symmetry_breaking import (
        chi_from_quadratures,
        forbidden_photons,
        mode_moments,
        semiclassical_route,
        wigner_route,
    )
    cp, cm = chi_from_quadratures(1.0 + 0.5j, 0.3 - 0.2j)
    assert abs((cp + cm) - (1.0 + 0.5j)) < 1e-14                     # the cos run is e = eps: A = chi_+ + chi_-
    assert abs(float(forbidden_photons(cp, cm, mode_moments("vacuum"))) - abs(cm) ** 2) < 1e-14
    assert float(semiclassical_route(cp, cm, mode_moments("vacuum"))) == 0.0
    rng = np.random.default_rng(0)
    b = np.sqrt(2.5 / 2) * (rng.standard_normal(200000) + 1j * rng.standard_normal(200000))      # thermal n = 2
    ex = float(forbidden_photons(cp, cm, mode_moments("thermal", n=2.0)))
    assert abs(wigner_route(cp, cm, b) - ex) / ex < 0.02


def test_h2plus_response_and_target_kind():
    import pytest

    from ultrafastq.qhhg.noise_symmetry_breaking import h2plus_even_harmonic_response
    from ultrafastq.scenario import TargetSpec
    r = h2plus_even_harmonic_response(orders=[20, 30])
    th = (np.abs(r["chi_plus"]) ** 2 + np.abs(r["chi_minus"]) ** 2) / np.abs(r["B0"]) ** 2
    assert np.all(th > 1)
    t = TargetSpec("molecule", "H2+", "tdse3d", {"R_bohr": 2.0})
    assert t.build()["centres"] == [(1.0, 1.0), (-1.0, 1.0)]
    assert np.allclose(r["chi_plus"], (r["B_cos"] - 1j * r["B_sin"]) / 2) and np.allclose(r["chi_minus"], (r["B_cos"] + 1j * r["B_sin"]) / 2)
    with pytest.raises(ValueError):
        TargetSpec("molecule", "N2", "tdse3d", {"R_bohr": 2.07}).build()


def test_h2plus_response_uses_the_emission_sign(tmp_path):
    """Regression: numpy's rfft sign exchanged chi_+ and chi_-, so a response linear in the 2 omega mode appeared to
    emit into the mode's vacuum. Runs in the stored layout, with a dipole linear in the mode, d = Re[kappa e eps E0
    e^{-2i omega t}] S(t) for the mode's field eps E0 Re[e e^{-2i omega t}] (e = 1: cos, e = i: sin), switched on by S
    after the window that fixes the polarization."""
    from ultrafastq.qhhg.noise_symmetry_breaking import forbidden_photons, h2plus_even_harmonic_response, mode_moments
    w0, E0, eps, kappa = 45.5634 / 780.0, 0.0755, 0.01, 0.8 * np.exp(0.6j)
    T = 2 * np.pi / w0
    t = np.linspace(0.0, T, 4001)
    S = np.sin(np.clip((t / T - 0.45) / 0.1, 0, 1) * np.pi / 2) ** 2
    np.savez(tmp_path / "h2plus_r2_gated.npz", t=t, omega=w0, E0=E0, dipole_molecule=np.zeros_like(t))
    np.savez(tmp_path / "h2plus_r2_gated_2w_x.npz", eps_2w=eps, dipole_molecule=np.real(kappa * 1j * eps * E0 * np.exp(-2j * w0 * t)) * S)
    np.savez(tmp_path / "h2plus_r2_gated_2w_y.npz", dipole_molecule=np.real(kappa * eps * E0 * np.exp(-2j * w0 * t)) * S)
    r = h2plus_even_harmonic_response(orders=[2], data_dir=tmp_path)
    cp, cm = r["chi_plus"][0], r["chi_minus"][0]
    assert abs(np.angle(cp / kappa)) < 0.01                   # chi_+ carries the susceptibility: the mode's photon re-emitted
    assert abs(cm) < 0.15 * abs(cp)                            # (the gate's spectral leakage)
    assert float(forbidden_photons(cp, cm, mode_moments("vacuum"))) < 0.02 * abs(cp) ** 2


def test_pyscf_interface():
    import pytest

    from ultrafastq.tdse3d.molecular_structure import PYSCF_AVAILABLE, linear_molecule_from_pyscf
    if not PYSCF_AVAILABLE:
        pytest.skip("PySCF is optional")
    s = linear_molecule_from_pyscf([("H", 1.0), ("H", -1.0)], charge=1, basis="cc-pvdz")
    assert s["centres"] == [(1.0, 1.0), (-1.0, 1.0)] and abs(s["e_nuc"] - 0.5) < 1e-12 and abs(s["homo_energy"] - s["e_electronic"]) < 1e-10


def test_tilted_molecules_and_checkpoints():
    from ultrafastq.tdse3d.molecular import molecular_tdse_run
    from ultrafastq.tdse3d.molecular_tilted import tilted_molecule_run
    from ultrafastq.tdse3d.pulses import TwoColourPulse
    p = TwoColourPulse(0.03, 0.057, 0.5, ramp_cycles=0.25)
    kw = dict(l_max=4, dr=0.15, r_abs=12.0, width=6.0, dt=0.05, pts_per_cycle=40, sigma=-0.6)
    a0 = tilted_molecule_run([(0.0, 1.0)], p, 0.0, m_max=4, **kw)
    a1 = tilted_molecule_run([(0.0, 1.0)], p, 1.1, m_max=4, **kw)
    assert np.max(np.abs(a0["dipole_parallel"] - a1["dipole_parallel"])) < 1e-10        # rotational invariance (every m)
    assert np.max(np.abs(a1["dipole_perpendicular"])) < 1e-10
    mol = [(1.0, 1.0), (-1.0, 1.0)]
    km = dict(l_max=6, dr=0.15, r_abs=12.0, width=6.0, dt=0.05, pts_per_cycle=40)
    full = molecular_tdse_run(mol, p, **km)
    seg = molecular_tdse_run(mol, p, resume=molecular_tdse_run(mol, p, stop_after=7, **km), **km)
    assert np.max(np.abs(seg["dipole"] - full["dipole"])) < 1e-13
    ti = tilted_molecule_run(mol, p, 0.0, m_max=1, **km)
    assert np.max(np.abs(ti["dipole_parallel"] - full["dipole"])) < 1e-5 * np.max(np.abs(full["dipole"])) + 1e-9
