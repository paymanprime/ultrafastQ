"""Open joint electron-field dynamics (quantum-jump trajectories of the few-mode QED engine)."""
import math

import numpy as np
import pytest

import ultrafastq.qedhhg as Q
from ultrafastq.open_systems.qed_adapter import OpenHarmonicQED, photon_master_equation


def _qed(intensity=1e14, cycles=1.0):
    return Q.HarmonicModeQED(Q.ModelAtom(Q.ElectronGrid(length=80.0, spacing=0.5)), intensity_w_cm2=intensity,
                             cycles=cycles, dt=0.1, fock_cutoff=2)


def test_ground_state_phase_is_fixed_and_the_engine_reproducible():
    qed = _qed()
    a, b = qed.propagate(keep_state=True), qed.propagate(keep_state=True)
    assert np.max(np.abs(a["state"] - b["state"])) < 1e-12
    gs = qed.atom.ground_state()["psi"]
    k = int(np.argmax(np.abs(gs)))
    assert gs[k].real > 0 and abs(gs[k].imag) < 1e-15


def test_no_jump_trajectories_follow_the_closed_engine_exactly():
    """IC: with kappa = 0 the trajectories without a sink jump are the closed engine's state, and the averaged photon
    density matrix is its (normalized) photon density matrix."""
    qed = _qed()
    closed = qed.propagate(keep_state=True)
    r = OpenHarmonicQED(qed).trajectories(3, rng=np.random.default_rng(0), keep_states=True)
    ref = closed["state"] / math.sqrt(closed["norm"])
    assert r.sink_fraction == 0.0
    assert max(float(np.max(np.abs(s - ref))) for s in r.conditioned["no_sink_final_states"]) < 1e-12
    assert np.max(np.abs(r.photon_rdm - closed["photon_rdm"] / closed["norm"])) < 1e-12
    assert abs(np.real(np.einsum("ijij->", r.photon_rdm)) - 1) < 1e-12


def test_photon_only_master_equation_thins_fock_states_binomially():
    from scipy.stats import binom
    m = 4
    rho = np.zeros((m, m, m, m), complex)
    rho[3, 1, 3, 1] = 1.0
    k1, k2, T = 0.01, 0.03, 50.0
    out = photon_master_equation(rho, (0.2, 0.3), (k1, k2), T)
    exact = np.outer(binom.pmf(np.arange(m), 3, math.exp(-k1 * T)), binom.pmf(np.arange(m), 1, math.exp(-k2 * T)))
    assert np.max(np.abs(np.real(np.einsum("ijij->ij", out)) - exact)) < 1e-12


@pytest.mark.crosscheck
def test_sink_jumps_reproduce_the_absorbed_norm():
    """CF (in expectation): the fraction of trajectories ending in the sink estimates the closed engine's absorbed
    norm; with photon loss the photon numbers fall and the trace stays one."""
    qed = _qed(intensity=4e14, cycles=1.5)
    closed = qed.propagate()
    p = 1.0 - closed["norm"]
    r = OpenHarmonicQED(qed).trajectories(60, rng=np.random.default_rng(1))
    assert abs(r.sink_fraction - p) < 3.5 * math.sqrt(max(p * (1 - p), 1e-4) / 60) + 1e-9
    lossy = OpenHarmonicQED(qed, kappa=(0.02, 0.02)).trajectories(20, rng=np.random.default_rng(2))
    assert abs(np.real(np.einsum("ijij->", lossy.photon_rdm)) - 1) < 1e-10
