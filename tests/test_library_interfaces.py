# SPDX-License-Identifier: MIT
"""Library interfaces: few_mode_fit honours max_modes; POVM.adjoint takes complex probes; run_experiment refuses a
bicircular driver with its reason; temporal_schmidt_modes states the JSA order (sfpg_jsa's rows are omega_i);
GaussianChannel.on refuses a cat state with the route that applies; UnfoldingReport holds what it reports on; the
stored tip curves have a public loader."""

import numpy as np
import pytest

from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, W = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)


def test_few_mode_fit_honours_max_modes():
    from ultrafastq.open_systems.io_modes import few_mode_fit
    x = np.linspace(-10, 10, 401)
    y = 1.0 / ((x + 2) ** 2 + 0.25) + 0.5 / ((x - 3) ** 2 + 1.0)
    assert few_mode_fit(x, y, 2, max_modes=1).n_modes == 1
    two = few_mode_fit(x, y, 2)
    assert two.n_modes == 2 and two.residual < 1e-6
    with pytest.raises(ValueError, match="at least one pole"):
        few_mode_fit(x, y, 2, max_modes=0)


def test_povm_adjoint_takes_complex_probes_where_the_phase_does_not_matter():
    from ultrafastq.measure import ClickDetector
    from ultrafastq.povm import from_click_detector, from_homodyne
    p = from_click_detector(ClickDetector(efficiency=0.8), 1)
    m = p.adjoint([1.0 + 0.5j, 0.5, -0.3], 4)
    assert m.alphas == (pytest.approx(abs(1.0 + 0.5j)), 0.5, -0.3)      # real probes kept as given
    with pytest.raises(ValueError, match="phase-sensitive"):
        from_homodyne(0.0, efficiency=0.9).adjoint([1.0 + 0.5j], 4)


def test_run_experiment_refuses_a_bicircular_driver_with_its_reason():
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import BicircularDriver, GasJet
    with pytest.raises(TypeError, match="rotates in the plane"):
        run_experiment(BicircularDriver(E0, E0, W), GasJet(0.5), E0, W, n_samples=4)


def test_temporal_schmidt_modes_states_the_jsa_order():
    from ultrafastq.modes.temporal import temporal_schmidt_modes
    from ultrafastq.theory.sfpg import sfpg_jsa
    ws, wi = np.linspace(0.9, 1.1, 50), np.linspace(0.85, 1.15, 70)
    J = sfpg_jsa(ws, wi, 2, 1.0, 0.02)
    assert J.shape == (70, 50)                                            # rows = omega_i
    with pytest.raises(ValueError, match="indexing='idler_signal'"):
        temporal_schmidt_modes(J, ws, wi, 3)
    a = temporal_schmidt_modes(J, ws, wi, 3, indexing="idler_signal")
    b = temporal_schmidt_modes(J.T, ws, wi, 3)
    assert np.allclose(a.weights, b.weights) and a.K == pytest.approx(b.K)
    assert a.modes[0].meta["function"].size == ws.size                    # the signal function on the signal grid


def test_gaussian_channel_refuses_a_cat_with_the_route_that_applies():
    from ultrafastq.channels import GaussianChannel
    from ultrafastq.nongaussian import SumOfGaussians
    from ultrafastq.qed import CoherentSuperposition
    ch = GaussianChannel.loss([0.8])
    for cat in (CoherentSuperposition([2.0, -2.0], [1.0, 1.0]), SumOfGaussians.coherent_superposition([2.0, -2.0], [1.0, 1.0])):
        with pytest.raises(TypeError, match="SumOfGaussians.loss"):
            ch.on(cat)


def test_unfolding_report_holds_what_it_reports_on():
    from ultrafastq.measure.response import efficiency_confusion
    cm = efficiency_confusion(0.7, 6)
    p = np.exp(-1.5) * 1.5 ** np.arange(7) / np.array([1, 1, 2, 6, 24, 120, 720])
    p /= p.sum()
    x, rep = cm.invert(cm.apply(p))
    assert np.array_equal(rep.measured, cm.apply(p)) and np.array_equal(rep.unfolded, x)
    assert "condition number" in rep.note and "Tikhonov" in rep.note
    assert rep.residual == pytest.approx(float(np.linalg.norm(cm.matrix.T @ x - cm.apply(p))))


def test_stored_tip_curve_is_the_one_ask_reads():
    from ultrafastq.strong_field.tip_statistics import electron_statistics, operating_field, stored_curve
    c = stored_curve()
    assert c["source"].startswith("stored (tungsten, EF9_bw0")
    assert c["F"].size == c["J"].size == 48 and c["W"] == pytest.approx(4.5 / 27.211386)
    st = electron_statistics(c, operating_field(c, 4.0), 0.27, 1.0)
    assert st["g2"] > 1.0
    assert stored_curve(fermi_energy_ev=11.0, bandwidth=0.09)["EF"] == pytest.approx(11.0 / 27.211386)
    with pytest.raises(ValueError, match="stored:"):
        stored_curve("gold")
    with pytest.raises(ValueError, match="stored:"):
        stored_curve(fermi_energy_ev=7.0)


def test_photoemission_statistics_are_exact_beyond_the_cut():
    """The electron statistics of a multiphoton tip under single-mode BSV (Heimerl et al. 2024, n = 4, 0.27 electrons):
    g2 = <I^8>/<I^4>^2 = Γ(8.5)Γ(0.5)/Γ(4.5)^2 = 183.86 in closed form; the distribution cut at 200 electrons and
    renormalized gives 107.4 and a mean of 0.255."""
    from scipy.special import gammaln

    from ultrafastq.theory import bsv_photoemission_statistics
    out = bsv_photoemission_statistics("bsv", 0.27, 4, n_modes=1)
    exact = float(np.exp(gammaln(8.5) + gammaln(0.5) - 2 * gammaln(4.5)))
    assert out["g2_electrons"] == pytest.approx(exact, rel=1e-12) and exact == pytest.approx(183.857, abs=1e-3)
    assert out["pe"].sum() + out["p_beyond"] == pytest.approx(1.0, abs=1e-9)
    wide = bsv_photoemission_statistics("bsv", 0.27, 4, n_modes=1, n_max_electrons=60000)
    pe = wide["pe"]
    n = np.arange(pe.size)
    assert (n * pe).sum() == pytest.approx(0.27, rel=2e-3)                     # the stated mean, not 0.255
    assert (n * (n - 1) * pe).sum() / (n * pe).sum() ** 2 == pytest.approx(exact, rel=3e-3)
    assert wide["p_extreme"] == pytest.approx(out["p_extreme"], rel=1e-9)        # P(N >= 30) does not depend on the cut
    thermal = bsv_photoemission_statistics("thermal", 0.27, 3)
    assert thermal["g2_electrons"] == pytest.approx(20.0)                      # 6!/(3!)^2
    coherent = bsv_photoemission_statistics("coherent", 0.27, 4)
    assert coherent["g2_electrons"] == 1.0 and coherent["p_extreme"] == pytest.approx(coherent["p_extreme_poisson"])


def test_photon_statistics_force_reads_the_return_at_its_time():
    """The return-energy spread of fields E0(1 ± 0.3) at birth phase 0.3: (1.3² − 0.7²) E_ret(φ)/Up exactly, 3.80327;
    the velocity was read at the first sample past the return, which gave 3.809 (review of the restyled plots)."""
    from scipy.optimize import brentq

    from ultrafastq.qhhg import photon_statistics_force
    phi0 = 0.3

    def x(phi):
        return np.cos(phi) - np.cos(phi0) + np.sin(phi0) * (phi - phi0)
    g = np.linspace(phi0 + 1e-3, phi0 + 3 * np.pi, 20001)
    i = int(np.argmax(np.signbit(x(g[1:])) != np.signbit(x(g[0])))) + 1
    pr = brentq(x, g[i - 1], g[i])
    exact = (1.3 ** 2 - 0.7 ** 2) * 2 * (np.sin(pr) - np.sin(phi0)) ** 2
    out = photon_statistics_force(E0, W, delta_E=0.3 * E0)
    assert out["return_energy_spread_up"] == pytest.approx(exact, rel=1e-9) and exact == pytest.approx(3.80327, abs=1e-5)
