"""Rivera-Dean et al., Phys. Rev. B 109, 035203 (2024): nonclassical light after HHG in ZnO, Bloch-based."""
import numpy as np
import pytest

from ultrafastq.theory import (
    MidInfraredPulse,
    calibrate_coupling,
    conditioned_fundamental,
    conditioned_fundamental_state,
    conditioned_harmonic_entanglement,
    displacement_from_fidelities,
    displacements_from_current,
    fidelity_closed_forms,
    mode_displacements,
    mode_linear_entropies,
    solve_bloch,
    transverse_gap_offsets,
    zno_bands,
)
from ultrafastq.theory.bloch_quantum_optics import ZNO_GAP, harmonic_spectrum, peak_contrast


def test_zno_model():
    for d in ("x", "y", "z"):
        b = zno_bands(d)
        ev, ec = b.energies(np.array([0.0]))
        assert abs(ev[0]) < 1e-12 and abs(ec[0] - ZNO_GAP) < 1e-12
        k = np.linspace(-b.zone, b.zone, 11)
        assert np.allclose(b.dipole(k), np.sqrt(b.kane / (2 * b.band_gap(k) ** 2)))
    assert zno_bands("x").kane == zno_bands("y").kane != zno_bands("z").kane      # in-plane equivalence
    lo, hi = zno_bands("x").gap_range()
    assert abs(lo * 27.211386 - 3.3) < 1e-3 and hi > 3 * lo
    off = transverse_gap_offsets([zno_bands("y"), zno_bands("z")], 4)
    assert off.size == 16 and off.min() >= -1e-12


def test_pulse_and_solver():
    p = MidInfraredPulse(0.3)
    assert abs(p.omega - 45.56335 / 3250) < 1e-9 and abs(p.amplitude * 51.422067476 - 0.3) < 1e-12
    t = p.grid(1.0)
    assert abs(p.vector_potential(t)[-1]) < 1e-12
    sol = solve_bloch(zno_bands("x"), p, t2_fs=1.0, n_k=64)
    assert 0 < sol["excited_fraction"] < 0.5 and np.all(sol["final_conduction"] >= -1e-9)


def test_displacement_routes_and_physics():
    b = zno_bands("x")
    sol = solve_bloch(b, MidInfraredPulse(0.3), t2_fs=1.0, n_k=96)
    a = mode_displacements(sol, [1, 3], envelope_weighting=False)
    c = displacements_from_current(sol, [1, 3])
    assert np.allclose(np.abs(a / c), 1.0, atol=1e-3)
    inter = abs(mode_displacements(sol, [1], part="inter")[0])
    intra = abs(mode_displacements(sol, [1], part="intra")[0])
    assert intra > inter
    total = mode_displacements(sol, [1, 2, 3], coupling=2.0)
    assert np.allclose(total, 2.0 * mode_displacements(sol, [1, 2, 3], coupling=1.0))
    kap = calibrate_coupling(sol, 0.5)
    assert abs(abs(mode_displacements(sol, [1], coupling=kap)[0]) - 0.5) < 1e-9
    eta = np.arange(1, 20.01, 0.05)
    s1 = harmonic_spectrum(sol, eta)
    assert np.all(s1 >= 0) and np.isfinite(peak_contrast(s1, eta, range(5, 16)))


def test_conditioned_state_measures():
    for x in (1e-3, 0.3, 3.0):
        cf = conditioned_fundamental([np.sqrt(x)])
        cl = fidelity_closed_forms(x)
        assert abs(cf["fidelity_coherent"] - cl["fidelity_coherent"]) < 1e-12
        assert abs(cf["fidelity_single_photon"] - cl["fidelity_single_photon"]) < 1e-12
    inv = displacement_from_fidelities(0.98, 0.05)
    assert 0.02 < inv["from_single_photon"] < 0.06 and 0.04 < inv["from_coherent"] < 0.06
    mins = [conditioned_fundamental_state([a]).wigner_minimum() for a in (0.2, 1.0, 2.0)]
    assert mins[0] < mins[1] < mins[2] and mins[0] < -0.1


def test_mode_entropies_match_fock_space():
    chi = np.array([0.35 + 0.1j, 0.2, 0.15j, 0.05])
    m = mode_linear_entropies(chi)
    assert m["von_neumann_bits"][0] == pytest.approx(0.849149, abs=1e-5)             # Fock-space value
    assert m["linear"][0] == pytest.approx(0.399136, abs=1e-5)
    assert np.all(m["linear"] <= 0.5 + 1e-12) and np.all(m["linear"] >= -1e-12)
    lib = conditioned_harmonic_entanglement(0.0, chi[0], list(chi[1:]))
    assert abs(lib["entropy_bits"] - m["von_neumann_bits"][0]) < 1e-9
    assert mode_linear_entropies(np.array([1e-9, 1e-9]))["linear"][0] == pytest.approx(0.5, abs=1e-6)
