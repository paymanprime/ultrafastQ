"""Correlated-medium photonic state: the connected current correlation of a
Hubbard ring, the excitonic squeezing of the extended model, and the shared
Gaussian-moment convention."""

import numpy as np
import pytest

from ultrafastq.qed import gaussian_state_from_moments
from ultrafastq.theory import (
    HubbardHHG,
    admissible_frequencies,
    closed_shell,
    exciton_energy,
    hubbard_convergence,
    hubbard_current_correlation,
    hubbard_quantum_state,
    hubbard_squeezing_peak,
    nyquist_omega,
)

W, E0 = 0.005, 0.008
KW = dict(n_cycles=3.0, omega_max=5 * W)          # correlation grid sized to resolve the frequencies evaluated below
COARSE = dict(n_cycles=3.0, pts_per_cycle=12, stride=2)   # 18 retained times: Nyquist at 2.9167 drive frequencies


def test_shared_moment_builder_conventions():
    coh = gaussian_state_from_moments(0.5 + 0j, 0.0, 0.0)
    assert np.isclose(coh["min_variance"], 0.5) and np.isclose(coh["max_variance"], 0.5)
    assert not coh["squeezed"] and np.isclose(coh["mean_photons"], 0.25)
    sq = gaussian_state_from_moments(0.0, 0.1, 0.1)                    # |m| = n: variance touches vacuum
    assert np.isclose(sq["min_variance"], 0.5) and sq["max_variance"] > 0.5
    ok = gaussian_state_from_moments(0.0, 0.05, 0.12)                  # |m| > n is still physical
    assert ok["added_noise"] == 0.0 and ok["min_variance"] < 0.5        # genuinely squeezed
    deep = gaussian_state_from_moments(0.0, 0.05, 0.30)                # beyond sqrt(n^2 + n): unphysical
    assert deep["added_noise"] > 0 and not deep["physical_without_noise"]
    assert np.linalg.det(deep["cov"]) >= 0.25 - 1e-12                  # the repair restores the determinant


def test_the_open_shell_has_a_degenerate_ground_manifold_with_different_currents():
    """Half-filled rings at U = 0: one ground state on the closed shell L = 2; six on the open shell L = 4, among
    which the current takes the values 0 (four times) and +-4 t0 a.  Which state of the manifold the sparse eigensolver
    returns depends on its round-off, so the validation suite scores the manifold, not that state."""
    m = HubbardHHG(L=2, t0=0.026, U=0.0).ground_manifold()
    assert m["dimension"] == 1 and abs(m["current"][0]) < 1e-12
    model = HubbardHHG(L=4, t0=0.026, U=0.0)
    m = model.ground_manifold()
    unit = model.t0 * model.a
    assert m["dimension"] == 6 and np.allclose(m["current"] / unit, [-4, 0, 0, 0, 0, 4], atol=1e-10)
    e, psi = model.ground_state()
    assert abs(e - m["energy"]) < 1e-9                                 # the sparse ground state lies in the manifold
    assert HubbardHHG(L=4, t0=0.026, U=0.26).ground_manifold()["dimension"] == 1   # the interaction lifts the degeneracy
    import pytest
    model._dim = 4 ** 7                                                 # a chain of seven sites is not diagonalized densely
    with pytest.raises(ValueError):
        model.ground_manifold()


def test_uncorrelated_closed_shell_emits_a_coherent_state():
    assert closed_shell(6) and closed_shell(2) and not closed_shell(4)
    free = HubbardHHG(L=6, t0=0.026, U=0.0)
    c = hubbard_current_correlation(free, E0, W, **KW)
    assert c["max_abs_C"] < 1e-9 and c["hermiticity_residual"] < 1e-12
    st = hubbard_quantum_state(free, E0, W, np.array([2 * W, 3 * W]), coupling=1e-3, corr=c)
    assert np.max(st["n"]) < 1e-10 and np.allclose(st["min_variance"], 0.5, atol=1e-10)
    assert not st["any_squeezed"]                                      # exactly coherent


def test_open_shell_does_not_satisfy_the_coherent_limit():
    """L = 4 is an open shell: the degenerate ground manifold is not an
    occupation eigenstate, so the correlation does not vanish at U = 0."""
    c = hubbard_current_correlation(HubbardHHG(L=4, t0=0.026, U=0.0), E0, W, **KW)
    assert c["max_abs_C"] > 1e-3


def test_interaction_switches_on_the_fluctuations():
    n = []
    for U in (0.0, 0.13, 0.26):
        st = hubbard_quantum_state(HubbardHHG(L=6, t0=0.026, U=U), E0, W, np.array([2 * W]), coupling=1e-3, **KW)
        n.append(float(st["n"][0]))
    assert n[0] < 1e-10 and min(n[1], n[2]) > 1e-3                     # correlation makes the light non-coherent


def test_extended_hubbard_binds_the_exciton_and_squeezes_the_light():
    a, b = HubbardHHG(L=4, t0=0.026, U=0.26), HubbardHHG(L=4, t0=0.026, U=0.26, V=0.0)
    assert np.max(np.abs((a._hamiltonian(0.03) - b._hamiltonian(0.03)).toarray())) < 1e-14
    exc = [exciton_energy(HubbardHHG(L=4, t0=0.026, U=0.26, V=V))["exciton_energy"] for V in (0.0, 0.05, 0.10)]
    assert np.all(np.diff(exc) < 0) and exc[-1] < 0.26                 # binding grows with V
    og = np.linspace(2 * W, 40 * W, 153)                               # 0.25 w spacing: the exciton line is narrow
    mins, peaks = [], []
    for V in (0.05, 0.10):
        m = HubbardHHG(L=4, t0=0.026, U=0.26, V=V)
        pk = hubbard_squeezing_peak(m, E0, W, og, coupling=1e-3, n_cycles=3.0, pts_per_cycle=151, omega_max=float(og.max()))   # dt converged to ~1 %
        mins.append(pk["min_variance"])
        peaks.append(pk["omega_peak"])
        assert pk["grid_resolution"] > 0
    assert 0.5 > mins[0] and 0.5 > mins[1] and abs(peaks[0] - 34.0 * W) <= W   # squeezed at the exciton line (V = 0.05)
    with pytest.raises(ValueError):
        HubbardHHG(L=1)


def test_nyquist_guard_alias_identity_and_resolved_grid():
    """Only the retained correlation times enter the Fourier sums: with 18
    retained times over three cycles the Nyquist frequency is 2.9167 drive
    frequencies, the aliased spectrum repeats with period 2 w_N, frequencies
    above 0.8 w_N are rejected, and omega_max sizes the grid so that they are
    resolved."""
    m = HubbardHHG(L=4, t0=0.026, U=0.26, V=0.10)
    c = hubbard_current_correlation(m, E0, W, **COARSE)
    assert c["n_times"] == 18 and np.isclose(c["nyquist_harmonic"], 35.0 / 12.0)
    wN = c["nyquist_omega"]
    assert np.isclose(wN, nyquist_omega(c["dt_retained"]))
    st = hubbard_quantum_state(m, E0, W, np.array([1.1 * W, 1.1 * W + 2 * wN, 1.1 * W + 4 * wN]), coupling=1e-3, corr=c, allow_aliased=True)
    assert np.allclose(st["min_variance"], st["min_variance"][0], atol=1e-10)     # exact aliasing
    assert st["admissible"].tolist() == [True, False, False]
    with pytest.raises(ValueError, match="Nyquist"):
        hubbard_quantum_state(m, E0, W, np.linspace(5 * W, 120 * W, 80), coupling=1e-3, corr=c)
    adm = admissible_frequencies(c, np.array([2 * W, 3 * W]))
    assert adm["admissible"].tolist() == [True, False] and adm["admissible_fraction"] == 0.5
    c2 = hubbard_current_correlation(m, E0, W, n_cycles=3.0, omega_max=40 * W)
    assert c2["stride"] == 1 and 0.8 * c2["nyquist_harmonic"] >= 40.0 and c2["n_times"] > 250
    st2 = hubbard_quantum_state(m, E0, W, np.array([40 * W]), coupling=1e-3, corr=c2)
    assert st2["admissible"].all() and st2["nyquist_harmonic"] > 50


def test_convergence_driver_reports_stability():
    m = HubbardHHG(L=4, t0=0.026, U=0.26, V=0.10)
    og = np.linspace(2 * W, 24 * W, 45)
    out = hubbard_convergence(m, E0, W, og, coupling=1e-3, n_cycles=3.0, factor=1.5, tol=0.05, max_refinements=1)
    rep = out["convergence"]
    assert len(rep["history"]) >= 2 and rep["history"][1][0] > rep["history"][0][0]
    assert rep["last_change"] is not None and rep["last_change"] < 0.05   # stable minimum under refinement
    assert out["min_variance"].min() < 0.5                                 # the interacting ring is squeezed
