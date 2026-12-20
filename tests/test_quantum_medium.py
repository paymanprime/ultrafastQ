"""Quantized propagation with decoherence: channel identities, node mixture
moments, driver decoherence and harmonic witnesses versus length."""

import numpy as np
import pytest

from ultrafastq.drivers import BSVDriver, CoherentDriver
from ultrafastq.media import GasJet
from ultrafastq.propagation import channel_composition_check, harmonic_nonclassicality_vs_length, propagate_driver_state
from ultrafastq.propagation.quantum_medium import _gaussian_photon_variance, _mixture_moments
from ultrafastq.results import PropagationRecord
from ultrafastq.states import GaussianState
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
N_AU = 3e-6
L = 1.89e6
KW = dict(n_slices=5, n_samples=5, n_cycles=4, pts_per_cycle=80)


def test_closed_forms_channel_composition_photon_variance_and_mixture():
    cc = channel_composition_check([0.9, 0.7, 0.99], [0.2, -0.5, 1.0], GaussianState.squeezed_vacuum(0.4).cov)
    assert cc["max_abs_difference"] < 1e-12
    assert np.isclose(_gaussian_photon_variance(np.zeros(2), 0.5 * np.eye(2)), 0.0)
    assert np.isclose(_gaussian_photon_variance(np.sqrt(2) * np.array([3.0, 0.0]), 0.5 * np.eye(2)), 9.0)          # coherent |α|²
    assert np.isclose(_gaussian_photon_variance(np.zeros(2), 2.5 * np.eye(2)), 6.0)                              # thermal n̄² + n̄
    assert np.isclose(_gaussian_photon_variance(np.zeros(2), np.diag([0.5 * np.exp(-2), 0.5 * np.exp(2)])), 0.5 * np.sinh(2.0) ** 2)
    means = np.array([[1.0, 0.0], [-1.0, 0.0]])
    covs = np.array([0.5 * np.eye(2)] * 2)
    mm = _mixture_moments(means, covs, np.array([0.5, 0.5]))
    assert np.isclose(mm["coherence"], 0.0) and np.isclose(mm["cov"][0, 0], 1.5) and mm["purity"] < 1   # opposite phases: no mean field, spread


def test_coherent_driver_is_lossy_but_pure_and_bsv_decoheres():
    coh = propagate_driver_state(CoherentDriver(), GasJet(0.5), E0, W, N_AU, L, n_photons=2e12, **KW)
    h = coh["history"]
    assert np.isclose(h["purity"][-1], 1.0) and np.isclose(h["coherence"][-1], 1.0) and 0.9 < h["mean_transmission"][-1] < 1.0
    # one unit for means and noise: a coherent node's variance is the vacuum's 1/(2 n̄) in mean-field units; without the
    # photon number the nodes' noise is dropped and no purity is defined
    assert np.allclose(h["min_variance"], 0.5 / 2e12, rtol=1e-9)
    bare = propagate_driver_state(CoherentDriver(), GasJet(0.5), E0, W, N_AU, L, **KW)["history"]
    assert np.all(np.isnan(bare["purity"])) and np.allclose(bare["min_variance"], 0.0)
    bsv = propagate_driver_state(BSVDriver(1), GasJet(0.5), E0, W, N_AU, L, typed=True, **KW)
    assert isinstance(bsv, PropagationRecord) and bsv.coherence[-1] < 0.7 * bsv.coherence[0] and bsv.phase_spread > 0.5 and bsv.n_nodes == 5
    quiet = propagate_driver_state(BSVDriver(1), GasJet(0.5), intensity_wcm2_to_E0_au(2e13), W, N_AU, L, **KW)["history"]
    assert quiet["phase_spread"][-1] < 1e-3 and np.isclose(quiet["coherence"][-1], quiet["coherence"][0], atol=1e-6)   # no ionization, no dephasing


class _FixedIonization:
    """A medium of fixed ionization fraction whose dipole is the q-th power of the field (in units of 0.05 a.u.): its
    harmonic q has the amplitude E^q and the phase q phi of the driver, and its ionization does not change along the
    medium."""
    Ip = 0.5

    def __init__(self, eta, power):
        self.eta, self.power = float(eta), int(power)

    def response(self, E0, omega, n_cycles=6.0, pts_per_cycle=100, field_fn=None, **kw):
        T = n_cycles * 2 * np.pi / omega
        t = np.linspace(0.0, T, int(n_cycles * pts_per_cycle) + 1)
        f = field_fn(t) if field_fn is not None else E0 * np.sin(np.pi * t / T) ** 2 * np.cos(omega * t)
        return {"t": t, "dipole": (f / 0.05) ** self.power, "ionization_fraction": self.eta}


@pytest.mark.parametrize("q, eta, p_bar, length_m, tol", [
    (3, 0.08, 1.0, 3e-4, 2e-3),       # below argon's threshold: no absorption; the plasma term sets the mismatch (-1.8 rad)
    (13, 0.03, 0.3, 2e-4, 2e-3),      # absorbed (4.8 absorption lengths); neutral +1.7 rad against plasma -1.3 rad
    (13, 0.0, 0.3, 2e-4, 1e-6),       # no ionization: the driver does not change, and the slices are exact
])
def test_harmonic_of_one_node_follows_the_constant_formula(q, eta, p_bar, length_m, tol):
    """One node of constant ionization: the harmonic's yield along the medium is |a0|^2 F(z)/L^2 with Constant's
    F for the mismatch of delta_k_budget (the driver's plasma dispersion once, as -(q - 1/q) r_e lambda n_e) and the
    absorption length of xuv_cross_section, at any number of slices; with ionization, within the change of the
    single-atom amplitude by the energy the driver loses (below 0.1 %)."""
    from ultrafastq.propagation.phasematching import (
        RHO_ATM,
        absorption_length,
        constant_yield,
        delta_k_budget,
        xuv_cross_section,
    )
    from ultrafastq.qhhg.fluctuation_operator import response_derivatives
    a_m = 5.29177210903e-11
    kw = dict(n_cycles=2000, pts_per_cycle=64)
    medium = _FixedIonization(eta, q)
    a0 = response_derivatives(medium, E0, W, [q], **kw)["alpha0"][0]
    budget = delta_k_budget(q, gas="Ar", pressure_bar=p_bar, wavelength_nm=800.0, ionization_fraction=eta)
    l_abs = absorption_length(p_bar * RHO_ATM, xuv_cross_section("Ar", q * 27.211386 * W))
    assert np.isinf(l_abs) == (q == 3)
    for n_slices in (4, 16):
        out = harmonic_nonclassicality_vs_length(CoherentDriver(), medium, E0, W, p_bar * RHO_ATM * a_m**3, length_m / a_m, orders=(q,),
                                                 n_slices=n_slices, n_samples=1, pressure_bar=p_bar, **kw)
        ref = np.array([constant_yield(z * a_m, l_abs, budget["coherence_length"]) for z in out["z"]]) / length_m**2
        assert np.max(np.abs(out[q]["yield"] / (abs(a0) ** 2 * ref) - 1)) < tol
        assert out["driver"]["history"]["mean_transmission"][-1] > 0.998
    assert abs(budget["total"] * length_m) > 0.3                                   # a mismatch that shapes the build-up


def test_harmonics_below_and_above_the_ionization_threshold():
    """H3 of 800 nm (4.65 eV) lies below argon's ionization threshold and is not absorbed: its yield grows over the
    medium nearly as z^2 and the squeezing it takes from an amplitude-squeezed driver grows with it. H15 (23.2 eV,
    L_abs = 15 um at 2e19 cm^-3) is emitted by the last absorption lengths: yield and squeezing saturate."""
    sq = GaussianState.squeezed_vacuum(1.0).displaced(100.0)
    out = harmonic_nonclassicality_vs_length(CoherentDriver(), GasJet(0.5), E0, W, N_AU, L, orders=(3, 15), n_slices=6, n_samples=1, driver_state=sq,
                                             coupling=300.0, n_cycles=6, pts_per_cycle=100)
    h3, h15 = out[3], out[15]
    assert np.isinf(h3["absorption_length"]) and abs(h15["absorption_length"] * 5.29177210903e-5 - 15.0) < 0.5        # um
    assert 30 < h3["yield"][-1] / h3["yield"][0] < 36 and h15["yield"][-1] / h15["yield"][0] < 6
    gain3, gain15 = (0.5 - h3["min_variance"]), (0.5 - h15["min_variance"])
    assert np.all(np.diff(gain3) > 0) and 30 < gain3[-1] / gain3[0] < 40 and h3["squeezed_at_exit"] and h3["mandel_q"][-1] < 0
    assert np.all(gain15 > 0) and gain15[-1] / gain15[0] < 6 and gain15[-1] - gain15[-2] < 0.1 * gain15[-1]
    assert h3["max_length_squeezing"] == out["z"][-1] and len(out["z"]) == 6


def test_a_coherent_driver_gives_coherent_harmonics():
    coh = harmonic_nonclassicality_vs_length(CoherentDriver(), GasJet(0.5), E0, W, N_AU, L, orders=(3,), n_slices=3, n_samples=1, coupling=300.0, n_cycles=4, pts_per_cycle=80)
    assert np.allclose(coh[3]["min_variance"], 0.5) and np.allclose(coh[3]["mandel_q"], 0.0, atol=1e-9)              # coherent in, coherent out
    assert not coh[3]["squeezed_at_exit"] and coh[3]["max_length_squeezing"] == 0.0
