"""Cross-engine consistency tier (``pytest -m crosscheck``): every comparison
here pits two independent routes of the library against each other."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from ultrafastq.applications import PROTOCOLS, finite_size_key_rate, protocol_comparison
from ultrafastq.benchmarks import CROSSCHECKS, ENGINE_MODULES, run_validation_suite, uncovered_engines
from ultrafastq.dynamics import lossy_gaussian_covariance, truncated_wigner
from ultrafastq.expdata import bayes_factor_report, gaussian_homodyne_mle, sample_streaking_counts
from ultrafastq.media import GasJet, TDSEAtom1D
from ultrafastq.photonic_time_crystal import ptc_lossy_output, ptc_lossy_output_lumped
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.semiclassical import plateau_knee
from ultrafastq.states import GaussianState
from ultrafastq.su11_interferometer import qfi_autodiff, su11_state
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

pytestmark = pytest.mark.crosscheck
W = wavelength_nm_to_omega_au(800.0)


def test_every_engine_has_a_registered_crosscheck():
    assert uncovered_engines() == [] and set(CROSSCHECKS) >= set(ENGINE_MODULES)


def test_saddle_point_vs_periodic_sfa():
    """The quantum orbits' stationary-phase evaluation against the periodic SFA of the same model (lewenstein1994):
    the coherent spectrum, each orbit's amplitude and the short-long relative phase agree in mid-plateau, the plain
    evaluation departs by more than 3 dB only where the saddles coalesce near the cutoff, and the cutoff law holds."""
    res = {r.check: r for r in run_validation_suite(keys=["lewenstein1994"])["results"]}
    assert set(res) == {"cutoff_law_3p17", "spa_total_spectrum_vs_periodic_sfa", "spa_orbit_amplitudes_vs_periodic_sfa",
                        "spa_short_long_relative_phase", "plain_spa_fails_where_saddles_coalesce"}
    assert all(r.passed for r in res.values())
    assert res["spa_total_spectrum_vs_periodic_sfa"].computed < 1.0 < res["plain_spa_fails_where_saddles_coalesce"].computed


def test_tdse_vs_sfa_plateau_knee():
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    knees = []
    for med in (GasJet(0.5), TDSEAtom1D(x_max=150.0, n_x=1024, dt=0.1)):
        r = med.response(E0, W, n_cycles=6, pts_per_cycle=120)
        knees.append(plateau_knee(r["harmonics"], r["spectrum"]))
    assert abs(knees[0] - knees[1]) < 4.0                     # two independent single-atom engines


def test_truncated_wigner_vs_gaussian():
    from ultrafastq.gaussian_multimode.core import squeezer_symplectic
    cov0 = (squeezer_symplectic([0.4], [0.2]) @ (0.5 * np.eye(2)) @ squeezer_symplectic([0.4], [0.2]).T)
    tw = truncated_wigner(3.0, cov0, 1.0, loss_rate=0.7, n_traj=20000, n_steps=200, rng=np.random.default_rng(1))
    ref = lossy_gaussian_covariance(cov0, 0.7, 1.0)
    key = "cov" if "cov" in tw else ("covariance_final" if "covariance_final" in tw else [k for k in tw if "cov" in k][0])
    assert np.allclose(tw[key], ref, atol=0.06 * np.max(np.abs(ref)))


def test_lumped_vs_continuous_lyapunov():
    Om = 2.0
    T = 2 * np.pi / Om
    def eps(t):
        return 1.0 + 0.1 * np.cos(Om * t)
    cont = ptc_lossy_output(1.0, eps, T, 20, loss_rate=0.02)
    lump = ptc_lossy_output_lumped(1.0, eps, T, 20, loss_rate=0.02)
    def rhs(t, y):
        S = y.reshape(2, 2)
        A = np.array([[0.0, 1.0], [-1.0 / eps(t), -0.04]])
        D = np.diag([0.0, 0.04])
        return (A @ S + S @ A.T + D).ravel()
    ref = solve_ivp(rhs, (0, 20 * T), (0.5 * np.eye(2)).ravel(), rtol=1e-9, atol=1e-12).y[:, -1].reshape(2, 2)
    assert np.allclose(cont["covariance"], ref, rtol=1e-4) and 0.85 < lump["photons"] / cont["photons"] < 1.0


def test_qkd_protocols_consistent():
    V = 5.0
    T = 0.5
    xi = 0.01
    c = np.sqrt(T * (V**2 - 1))
    b = T * (V + xi) + 1 - T
    cov = np.array([[V, 0, c, 0], [0, V, 0, -c], [c, 0, b, 0], [0, -c, 0, b]])
    cmp = protocol_comparison(cov)
    for p in PROTOCOLS:
        assert np.isclose(finite_size_key_rate(4.0, T, xi, 10**10, beta=1.0, protocol=p)["asymptotic_rate"], cmp[p]["key_rate"], atol=1e-9)


def test_homodyne_mle_recovers_known_state():
    from ultrafastq.expdata import homodyne_settings, sample_homodyne
    from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
    rng = np.random.default_rng(4)
    tm = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.5)).loss([0.9, 0.9])
    sett = homodyne_settings(2, 4)
    est = gaussian_homodyne_mle(sample_homodyne(tm, sett, 40000, rng), sett, 2)
    assert np.max(np.abs(est["covariance"] - tm.cov)) < 0.05 and est["physical"]


def test_bayes_factor_three_routes():
    tau = np.linspace(0, 4 * 2 * np.pi / 0.057, 96)
    tr = sample_streaking_counts(streaking_trace(GaussianState.squeezed_vacuum(0.05).displaced(2.0), tau, omega=0.057), 300, np.random.default_rng(3))
    rep = bayes_factor_report(tr, n_grid=41)
    assert abs(rep["log10_bf_laplace"] - rep["log10_bf_quadrature"]) < 0.2 and abs(rep["log10_bf_bic"] - rep["log10_bf_laplace"]) < 1.0


def test_qfi_autodiff_vs_finite_difference():
    pytest.importorskip("jax")
    from ultrafastq.su11_interferometer import su11_covariance_jax
    a = qfi_autodiff(cov_fn=lambda p: su11_covariance_jax(0.8, p), phi=0.3, backend="jax")["qfi"]
    b = qfi_autodiff(lambda p: su11_state(0.8, p), 0.3, backend="fd")["qfi"]
    assert abs(a - b) / b < 1e-6


def test_multimode_lcog_vs_qutip_two_mode():
    """Reduced single-mode Wigner function of a two-mode entangled coherent
    state: exact multimode LCoG partial trace against QuTiP's Fock-space
    partial trace."""
    qutip = pytest.importorskip("qutip")
    from ultrafastq.nongaussian.multimode_lcog import entangled_coherent_state
    st = entangled_coherent_state(1.0, 1.0)
    red = st.partial_trace(0)
    N = 30
    a = qutip.coherent(N, 1.0)
    b = qutip.coherent(N, -1.0)
    psi = (qutip.tensor(a, a) + qutip.tensor(b, b)).unit()
    rho0 = psi.ptrace(0)
    xs = np.linspace(-3, 3, 41)
    Wq = np.asarray(qutip.wigner(rho0, xs, xs))          # ħ = 1, x = (a + a†)/√2: same convention as the library
    Wl = np.asarray(red.wigner(xs, xs))
    err = min(np.max(np.abs(Wq - Wl)), np.max(np.abs(Wq.T - Wl)))
    assert err < 2e-3, err


def test_forbidden_harmonics_sampling_vs_linear_response():
    """Husimi-sampling route against the perturbative linear-response route for
    the fluctuation-activated forbidden order (independent routes; small
    fluctuations)."""
    from ultrafastq.applications import fluctuation_response_linear, forbidden_harmonic_spectrum
    from ultrafastq.media import BicircularDriver, SBEMedium, gapped_graphene
    med = SBEMedium(gapped_graphene(m=0.03), n_k=12, T2=100.0, dt_max=0.25, grid="lattice")
    d = BicircularDriver(0.012, 0.012, 0.057, quantum_frequency=2, quantum_polarization="linear_x", sigma_max=0.003, sigma_min=0.0003)
    lr = fluctuation_response_linear(d, med, order=6, n_cycles=6, pts_per_cycle=50)
    ens = forbidden_harmonic_spectrum(d, med, orders=(5, 6, 7), n_samples=8, n_cycles=6, pts_per_cycle=50, rng=np.random.default_rng(2))
    y_ens = ens["yield_photon_counting"][6]
    assert 0.4 < y_ens / lr["predicted_yield"] < 2.5                         # sampling noise with 8 samples
    assert ens["g2_mixture"][6] > 1.05 and ens["forbidden_ratio"][6]["photon_counting"] > ens["forbidden_ratio"][6]["mean_field"]


def test_ssh_periodic_chain_vs_kspace_rice_mele():
    """Real-space periodic chain (velocity gauge, per-cell current) against the
    k-space Rice–Mele semiconductor-Bloch engine without dephasing."""
    from ultrafastq.media import SBEMedium, SSHChain, rice_mele_chain
    from ultrafastq.media.sbe_multiband import harmonic_yields
    ch = SSHChain(n_cells=60, v=0.1, w=0.06, a=5.0, intracell_offset=0.0, periodic=True)
    r_rs = ch.response(0.002, 0.057, n_cycles=4, pts_per_cycle=60, gauge="velocity")
    r_k = SBEMedium(rice_mele_chain(t1=0.1, t2=0.06, a=5.0), n_k=60, T2=1e9, dt_max=0.25).response(0.002, 0.057, n_cycles=4, pts_per_cycle=60)
    y_rs = harmonic_yields(r_rs, (1, 3, 5))
    y_k = harmonic_yields(r_k, (1, 3, 5))
    for q in (1, 3, 5):
        assert 0.85 < y_rs[q] / y_k[q] < 1.15


def test_fluctuation_expansion_vs_husimi_ensemble():
    """Operator expansion (first order in the driver's symmetric covariance) against Husimi sampling for bright
    coherent and amplitude-squeezed drivers: within 6 % at the smoothly responding orders.  At H7, whose vacuum term
    is 12 % for the coherent driver, the two orderings are told apart: the Husimi average carries twice the
    symmetric vacuum term."""
    from ultrafastq.media import GasJet
    from ultrafastq.qhhg import fluctuation_hhg
    from ultrafastq.states import GaussianState
    from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    orders = (3, 5, 7, 9, 11)
    smooth = [0, 1, 3, 4]
    for st in (GaussianState.coherent(100.0), GaussianState.squeezed_vacuum(1.0).displaced(100.0)):
        ge = fluctuation_hhg(GasJet(0.5), st, w, orders, route="gaussian_expansion", E0=E0, n_cycles=6, pts_per_cycle=100)
        en = fluctuation_hhg(GasJet(0.5), st, w, orders, route="ensemble", E0=E0, n_samples=24, n_cycles=6, pts_per_cycle=100)
        assert ge["valid"] and np.all(np.abs(ge["spectrum"][smooth] / en["spectrum"][smooth] - 1) < 0.06)
        if st.cov[0, 0] == st.cov[1, 1]:                              # the coherent driver: vacuum terms at H7
            vac_w = ge["spectrum"][2] / ge["coherent_only"][2] - 1
            vac_q = en["spectrum"][2] / ge["coherent_only"][2] - 1
            assert 0.10 < vac_w < 0.14 and abs(vac_q / vac_w - 2.0) < 0.5


def test_quantum_medium_vs_mean_field_backaction():
    """Node-resolved quantized propagation of a coherent driver against the
    mean-field back-action route: the same energy loss and plasma phase."""
    from ultrafastq.drivers import CoherentDriver
    from ultrafastq.dynamics import self_consistent_driver
    from ultrafastq.media import GasJet
    from ultrafastq.propagation import propagate_driver_state
    from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.5e14)
    q = propagate_driver_state(CoherentDriver(), GasJet(0.5), E0, w, 3e-6, 1.89e6, n_slices=6, n_samples=1, n_cycles=6, pts_per_cycle=100)
    m = self_consistent_driver(GasJet(0.5), E0, w, 3e-6, 1.89e6, n_slices=6, n_cycles=6, pts_per_cycle=100)
    assert abs((1 - q["history"]["mean_transmission"][-1]) / m["energy_loss_fraction"] - 1) < 0.2
    assert abs(q["history"]["phase_nodes"][-1, 0] / m["phase_plasma"] - 1) < 0.2


def test_gain_dependent_modes_vs_high_gain_pdc():
    """Frequency-domain Bogoliubov transfer against the quadrature-space
    symplectic integrator: two representations of the same source."""
    from ultrafastq.bsv_source import gain_dependent_modes, gaussian_jsa, high_gain_pdc
    om = np.linspace(-4, 4, 40)
    F = gaussian_jsa(om, pump_width=1.0, gvm=3.0)
    for gain in (1.0, 4.0):
        a = gain_dependent_modes(F, gain, n_z=40)
        b = high_gain_pdc(F, gain, n_z=40)
        assert abs(a["photons_both_arms"] / b["photons"] - 1) < 0.05      # one-arm vs two-arm convention
        assert abs(a["mode_number"][-1] / b["mode_number"] - 1) < 0.05
        assert abs(a["r_k"][-1][0] / b["r_k"][0] - 1) < 0.05


def test_magnus_series_converges_to_the_time_ordered_solution():
    """The single-exponential approximations against the ordered product:
    adding the second Magnus term must reduce the transfer-matrix error
    while the series converges, and the two engines must agree on which
    regime that is."""
    from ultrafastq.bsv_source import gaussian_jsa, magnus_correction, time_ordering_report
    om = np.linspace(-4, 4, 36)
    F = gaussian_jsa(om, pump_width=1.0, gvm=3.0)
    prev = None
    for gain in (0.25, 0.5, 1.0, 2.0):
        r = time_ordering_report(F, gain, n_z=30)
        assert r["error_magnus2"] < r["error_first_order"]
        assert np.isclose(r["magnus_ratio"], magnus_correction(F, gain, n_z=30)["magnus_ratio"])
        imp = r["error_first_order"] / r["error_magnus2"]
        if prev is not None:
            assert imp < prev                                    # the correction loses its edge as the ratio grows
        prev = imp


def test_heavy_tail_sampler_vs_closed_form_law():
    """Inverse-transform sampler against the closed-form truncated law:
    the empirical distribution function must track the analytic one, and
    the Hill estimator must return the exponent that generated it."""
    from ultrafastq.bsv_source import fit_tail_exponent, pareto_photon_distribution, sample_pareto_photons
    rng = np.random.default_rng(7)
    for beta in (1.31, 3.0):
        law = pareto_photon_distribution(beta, 1.0, 1e8, n_points=20000)
        x = np.sort(sample_pareto_photons(beta, 1.0, 1e8, 60000, rng))
        cdf_analytic = np.cumsum(0.5 * (law["pdf"][1:] + law["pdf"][:-1]) * np.diff(law["N"]))
        cdf_analytic = np.concatenate([[0.0], cdf_analytic]) / cdf_analytic[-1]
        emp = np.searchsorted(x, law["N"]) / len(x)
        assert np.max(np.abs(emp - cdf_analytic)) < 0.01                       # Kolmogorov-type distance
        assert abs(fit_tail_exponent(x)["exponent"] - beta) < 0.08


def test_twin_beam_degeneracy_two_routes():
    """Schmidt spectrum from the frequency-domain solver against the
    symplectic Bloch–Messiah spectrum of the same source: each Schmidt
    squeezing parameter appears twice in the symplectic spectrum."""
    from ultrafastq.bsv_source import gain_dependent_modes, gaussian_jsa, high_gain_pdc
    from ultrafastq.gaussian_multimode import bloch_messiah_degeneracy
    om = np.linspace(-4, 4, 24)
    F = gaussian_jsa(om, pump_width=1.0, gvm=3.0)
    for gain in (1.0, 3.0):
        svd = np.sort(gain_dependent_modes(F, gain, n_z=20)["r_k"][-1])[::-1]
        deg = bloch_messiah_degeneracy(high_gain_pdc(F, gain, n_z=20)["symplectic"])
        sym = np.sort(np.abs(deg["r"]))[::-1]
        assert deg["pairwise_degenerate"]
        assert np.allclose(svd[:3], sym[:6:2], atol=1e-6)              # every Schmidt value, twice


def test_stokes_witness_vs_gaussian_core():
    """Analytic Stokes witness against the Gaussian core: the noise-reduction
    factor of a polarization-entangled twin beam computed from the moment
    formulas must match the photon-number statistics obtained from the
    covariance of the two-mode squeezed state built and lost by the
    multimode engine."""
    from ultrafastq.bsv_source import heralded_fano, stokes_entanglement_witness
    from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
    for r, eta in ((1.2, 0.8), (2.0, 0.6)):
        st = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r)).loss([eta, eta])
        V = st.cov
        n = np.array([0.5 * (V[2 * k, 2 * k] + V[2 * k + 1, 2 * k + 1]) - 0.5 for k in range(2)])
        # Gaussian moments of a zero-mean state: Var(n_k) = n_k(n_k+1) for a thermal marginal,
        # Cov(n_1,n_2) = |<a_1 a_2>|^2 + |<a_1 a_2^dagger>|^2 with the squeezed correlations
        c = 0.5 * (V[0, 2] - V[1, 3])                      # <x1 x2> - <p1 p2> combination: the pair correlation
        var = n * (n + 1)
        cov = c**2
        nrf_core = float((var.sum() - 2 * cov) / n.sum())
        assert abs(nrf_core - (1 - eta)) < 1e-6            # NRF = 1 - eta from the covariance alone
        assert abs(stokes_entanglement_witness(np.sinh(r) ** 2, eta, 1)["nrf"] - (1 - eta)) < 1e-12
        assert heralded_fano(np.sinh(r) ** 2, 1, eta)["fano"] >= 1 - eta - 1e-9


def test_source_geometries_against_the_mode_solver():
    """Each engineered geometry is handed to the gain-dependent mode solver:
    the mode number it reports in the low-gain limit must equal the one the
    geometry helper computes from the joint amplitude directly, and the
    coupled-mode engine must agree on the photon number."""
    from ultrafastq.bsv_source import (
        beamlike_jsa,
        gain_dependent_modes,
        gas_filled_pcf_jsa,
        high_gain_pdc,
        pcf_bandwidth,
    )
    om = np.linspace(-4, 4, 28)
    for pressure in (1.0, 20.0):
        direct = pcf_bandwidth(om, pressure_bar=pressure, pump_width=1.0)
        solver = gain_dependent_modes(gas_filled_pcf_jsa(om, pressure_bar=pressure, pump_width=1.0), 1e-3, n_z=16)
        assert abs(solver["mode_number_lowgain"] / direct["mode_number"] - 1) < 1e-6
    F = beamlike_jsa(om, 1.0, gvm=1.0, matched=True)
    a = gain_dependent_modes(F, 2.0, n_z=24)
    b = high_gain_pdc(F, 2.0, n_z=24)
    assert abs(a["photons_both_arms"] / b["photons"] - 1) < 0.05


def test_fock_exact_vs_expansion_and_ensemble():
    """Three routes to the same harmonic mode: the exact Fock-space solution,
    the operator expansion and the photon-statistics ensemble.  The traced
    photon number must agree across all three at large mean photon number,
    while the joint driver-harmonic distribution separates the exact route
    from the ensemble."""
    from ultrafastq.media import GasJet
    from ultrafastq.qhhg import driver_fock_vector, fock_sfa_state, husimi_validity_report, response_derivatives
    from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    d = response_derivatives(GasJet(0.5), E0, w, (3, 5), n_cycles=4, pts_per_cycle=80)
    g = 1.0 / abs(d["alpha0"][0])
    exact = fock_sfa_state(d, driver_fock_vector("coherent", 400.0, n_max=1000), 0, coupling=g)
    assert abs(exact["photons"] - 1.0) < 0.02                       # classical amplitude of the expansion route
    assert exact["mandel_q"] < 0.05 and exact["truncation_residual"] < 1e-8
    rep = husimi_validity_report(d, driver_fock_vector("coherent", 25.0, n_max=140), 0, coupling=g,
                                 n_samples=4000, rng=np.random.default_rng(1))
    e = rep["ensembles"]
    assert rep["traced_deviation"] < 0.03 and e["wigner"]["joint_disagreement"] < 0.08     # Wigner samples: sampling noise
    assert 0.10 < e["husimi"]["traced_deviation"] < 0.22 and e["husimi"]["joint_disagreement"] > 0.12   # one vacuum term too many
    assert -0.17 < e["p"]["traced_deviation"] < -0.13 and e["p"]["joint_disagreement"] > 0.15           # none: 4/nbar at nbar = 25


def test_antibunching_moment_and_distribution_routes():
    """The witness computed from a photon-number distribution against the same
    witness from its moments, and against the Gaussian-state route, which can
    never be anti-bunched."""
    from ultrafastq.hhg_click_statistics import antibunching_witness, gaussian_photon_statistics
    from ultrafastq.states import GaussianState
    for n in (1, 3, 8):
        pn = np.zeros(n + 1)
        pn[n] = 1.0
        m = {k: float(n**k) for k in (1, 2, 3, 4)}
        for eta in (1.0, 0.5, 0.2):
            a = antibunching_witness(pn, shots=10**5, eta=eta)
            b = antibunching_witness(moments=m, shots=10**5, eta=eta)
            assert abs(a["g2"] - b["g2"]) < 1e-12 and abs(a["mandel_q"] - b["mandel_q"]) < 1e-12
    # the witness must agree with the Gaussian route on a state both can describe
    st = GaussianState.squeezed_vacuum(0.4).displaced(1.5)
    g = gaussian_photon_statistics(st)
    w = antibunching_witness(moments={1: g["mean_n"], 2: g["var_n"] + g["mean_n"] ** 2, 3: 0.0, 4: 0.0}, shots=10**5)
    assert abs(w["g2"] - g["g2"]) < 1e-9 and w["antibunched"] and g["mandel_q"] < 0
    assert gaussian_photon_statistics(GaussianState.squeezed_vacuum(0.6))["g2"] > 1.0


def test_hierarchy_routes_agree_on_one_problem():
    """The three routes that apply to a bright coherent driver, run on the
    same problem: their traced photon numbers must agree inside the
    tolerance each documents, and the recommended route must be one of
    them."""
    from ultrafastq.media import GasJet
    from ultrafastq.qhhg import hierarchy_report
    from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    for nbar in (100.0, 200.0):
        h = hierarchy_report(GasJet(0.5), w, (3, 5), E0, nbar=nbar, n_max=int(2.6 * nbar), n_samples=24)
        assert h["consistent"] and max(h["deviation_from_exact"].values()) < 0.3
        assert h["recommendation"]["recommended"] in h["photons"]


def test_cutoff_variance_sampled_vs_linear_transduction():
    """The classical cutoff variance sampled over the driver's intensity nodes against the linear transduction the
    witness assumes, each driver with the cutoff slope over its own intensity range. The knee is a staircase in the
    intensity: drivers that span several knee steps follow the transduction (BSV with M = 8 and 200), while a driver
    narrower than one knee step (M = 5000, a 2 % spread against a step of 16 %) cannot be judged by the knee and is
    reported unresolved."""
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.media import GasJet
    from ultrafastq.qhhg import cutoff_variance
    from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    cv = {M: cutoff_variance(BSVDriver(M), GasJet(0.5), E0, w, n_photons=1e3, n_samples=8, n_cycles=6,
                             pts_per_cycle=120) for M in (8, 200, 5000)}
    for M in (8, 200):
        assert cv[M]["knee_resolved"] and cv[M]["linear_response_valid"], M
        assert abs(cv[M]["linearity_ratio"] - 1.0) < 0.25, M
    narrow = cv[5000]
    assert not narrow["knee_resolved"] and narrow["slope_range_floored"] and not narrow["linear_response_valid"]
    assert "cannot resolve" in narrow["linear_response_reason"]


def test_hubbard_free_limit_vs_shared_gaussian_builder():
    """The correlated many-body route and the Slater-determinant route share
    one covariance convention: in the uncorrelated closed-shell limit the
    Hubbard route must return exactly the vacuum-level state that the shared
    moment builder gives for vanishing connected moments."""
    from ultrafastq.qed import gaussian_state_from_moments
    from ultrafastq.theory import HubbardHHG, hubbard_current_correlation, hubbard_quantum_state
    w, E0 = 0.005, 0.008
    free = HubbardHHG(L=6, t0=0.026, U=0.0)
    og = np.array([2 * w, 3 * w, 5 * w])
    c = hubbard_current_correlation(free, E0, w, n_cycles=3.0, omega_max=float(og.max()))
    st = hubbard_quantum_state(free, E0, w, og, coupling=1e-3, corr=c)
    for k in range(len(og)):
        ref = gaussian_state_from_moments(st["alpha"][k], 0.0, 0.0)
        assert abs(st["min_variance"][k] - ref["min_variance"]) < 1e-10
        assert abs(st["max_variance"][k] - ref["max_variance"]) < 1e-10
    interacting = hubbard_quantum_state(HubbardHHG(L=6, t0=0.026, U=0.26), E0, w, og, coupling=1e-3,
                                        n_cycles=3.0, omega_max=float(og.max()))
    assert np.max(interacting["n"]) > 1e-3                             # and the correlated case departs from it


def test_cavity_closed_limit_vs_free_space():
    """The cavity route with the mirror closed against the free-space route:
    two code paths through the same connected correlation must give the same
    Gaussian state at every emitted frequency."""
    from ultrafastq.theory import HubbardHHG, cavity_ull_state, hubbard_current_correlation, hubbard_quantum_state
    m = HubbardHHG(L=4, t0=0.026, U=0.26)
    c = hubbard_current_correlation(m, 0.008, 0.005, n_cycles=3.0, omega_max=9 * 0.005)   # resolves the highest Omega below
    for k in (2, 5, 9):
        Om = k * 0.005
        free = hubbard_quantum_state(m, 0.008, 0.005, np.array([Om]), coupling=1e-3, corr=c)
        cav = cavity_ull_state(c, Om, kappa=0.0, coupling=1e-3)
        assert abs(free["n"][0] - cav["n"]) < 1e-12
        assert abs(free["min_variance"][0] - cav["min_variance"]) < 1e-12
        assert abs(free["alpha"][0] - cav["alpha"]) < 1e-12
    opened = cavity_ull_state(c, 5 * 0.005, kappa=0.2, coupling=1e-3)
    assert opened["intracavity_photons"] < cavity_ull_state(c, 5 * 0.005, kappa=0.0, coupling=1e-3)["intracavity_photons"]


def test_correlated_emitters_vs_coherence_law():
    """The correlated-emitter interpolation against the coherence law that
    propagation.n_emitter_scaling implements: two independent code paths
    must agree exactly in the uncorrelated limit and separate as the
    pairwise correlation is turned on."""
    from ultrafastq.propagation import n_emitter_scaling
    from ultrafastq.theory import correlated_emitter_g2
    for g2_1 in (2.0, 3.0, 5.0):
        for N in (2, 25, 500):
            a = correlated_emitter_g2(g2_1, N, 0.0)["g2"]
            b = n_emitter_scaling(1.0 + 0j, 1.0, g2_1, N)["g2"]
            assert abs(a - b) < 1e-12
            assert correlated_emitter_g2(g2_1, N, 1.0)["g2"] > a         # correlation defeats the dilution
            assert abs(correlated_emitter_g2(g2_1, N, 1.0)["g2"] - g2_1) < 1e-12
