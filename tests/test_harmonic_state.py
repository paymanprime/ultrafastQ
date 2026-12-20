"""The harmonic state (closed forms in both representations, coherent and inherited statistics from drivers, the Wigner
function and its negativity, the builders)."""
import math

import numpy as np
import pytest

import ultrafastq.phasespace as P
from ultrafastq.qhhg.harmonic_state import (
    HarmonicState,
    fock_coherent,
    fock_number,
    fock_squeezed_vacuum,
    fock_thermal,
    fock_two_mode_squeezed_vacuum,
)


def test_gaussian_closed_forms_in_both_representations():
    r = 0.6
    n = math.sinh(r) ** 2
    for st in (HarmonicState.from_gaussian(P.squeezed_vacuum(r, 0.0)), fock_squeezed_vacuum(r, 60)):
        assert abs(st.g2(0) - (3 + 1 / n)) < 1e-9 and abs(st.mandel_q(0) - (2 * n + 1)) < 1e-9
        assert abs(st.squeezing_db(0) + 20 * r / math.log(10)) < 1e-9
    for st in (HarmonicState.from_gaussian(P.thermal(2.5)), fock_thermal(2.5, 150)):
        assert abs(st.g2(0) - 2) < 1e-9 and abs(st.photon_numbers()[0] - 2.5) < 1e-9
    for st in (HarmonicState.from_gaussian(P.coherent(1.2 - 0.7j)), fock_coherent(1.2 - 0.7j, 40)):
        assert abs(st.g2(0) - 1) < 1e-10 and abs(st.mandel_q(0)) < 1e-9 and abs(st.mean_amplitudes()[0] - (1.2 - 0.7j)) < 1e-9
        assert abs(st.squeezing_db(0)) < 1e-9
    s2, sc = math.sinh(r) ** 2, math.sinh(r) * math.cosh(r)
    tm = HarmonicState.from_gaussian(P.GaussianState(np.zeros(2, complex), np.diag([s2, s2]).astype(complex),
                                                     np.array([[0, -sc], [-sc, 0]], complex), label="TMSV"))
    ftm = fock_two_mode_squeezed_vacuum(r, 30)
    for st in (tm, ftm):
        assert abs(st.g2(0, 1) - (2 + 1 / s2)) < 1e-6 and abs(st.g2(0) - 2) < 1e-6
    assert abs(tm.entanglement(0, 1)["log_negativity_gaussian_reference"] - 2 * r) < 1e-9
    assert abs(ftm.entanglement(0, 1)["log_negativity"] - 2 * r) < 1e-6 and ftm.entanglement(0, 1)["entangled"]


def test_wigner_function_and_negativity():
    x = np.linspace(-5, 5, 201)
    fc = fock_coherent(1.2 - 0.7j, 40)
    W = fc.wigner(0, x, x)
    i, j = np.unravel_index(np.argmax(W), W.shape)
    assert abs(x[i] - math.sqrt(2) * 1.2) < 0.05 and abs(x[j] + math.sqrt(2) * 0.7) < 0.05     # phase convention
    assert abs(W.sum() * (x[1] - x[0]) ** 2 - 1) < 1e-4
    assert np.abs(HarmonicState.from_gaussian(P.coherent(1.2 - 0.7j)).wigner(0, x, x) - W).max() < 1e-10
    assert abs(fock_number(1, 10).wigner_negativity(0, n_grid=401) - (2 / math.sqrt(math.e) - 1)) < 1e-3
    assert HarmonicState.from_gaussian(P.squeezed_vacuum(0.5, 0.0)).wigner_negativity(0) == 0.0
    assert fock_squeezed_vacuum(0.5, 40).wigner_negativity(0) < 1e-6


def test_coherent_driver_gives_coherent_harmonics():
    from ultrafastq.drivers.sources import CoherentDriver
    from ultrafastq.media import GasJet
    E0 = math.sqrt(1.5e14 / 3.50944758e16)
    hs = HarmonicState.from_driver(CoherentDriver(), GasJet(Ip=0.5), E0, 0.057, 1e6, (11, 13, 15), coupling=1e-3, n_cycles=4.0,
                                   pts_per_cycle=150, n=8)
    assert hs.meta["decomposition"] == "P"
    for i in range(3):
        assert abs(hs.g2(i) - 1) < 1e-10 and abs(hs.mandel_q(i)) < 1e-12 and abs(hs.squeezing_db(i)) < 1e-9
    assert abs(hs.g2(0, 2) - 1) < 1e-10 and not hs.entanglement(0, 1)["entangled_by_covariance"]


def test_inheritance_closed_forms_for_power_law_responses():
    """G_q = c alpha^q: a thermal driver gives g2 = (2q)!/(q!)^2 and the cross g2 (q+q')!/(q! q'!) exactly (P quadrature);
    a bright squeezed vacuum (W with the local correction) gives (4q-1)!!/((2q-1)!!)^2."""
    def G(alpha):
        a = np.asarray(alpha, complex)[:, 0]
        return np.stack([1e-3 * a**q for q in (1, 2, 3)], axis=1)
    th = HarmonicState.from_response(G, P.thermal(3.0), (1, 2, 3), method="quadrature")
    for i, q in enumerate((1, 2, 3)):
        assert abs(th.g2(i) / (math.factorial(2 * q) / math.factorial(q) ** 2) - 1) < 1e-9
    assert abs(th.g2(0, 1) - 3.0) < 1e-9 and abs(th.g2(1, 2) - 10.0) < 1e-9
    def dfact(k):
        return math.prod(range(k, 0, -2))
    sv = HarmonicState.from_response(G, P.squeezed_vacuum(math.asinh(100.0), 0.0), (1, 2, 3), method="quadrature")
    assert sv.meta["decomposition"] == "W"
    for i, q in enumerate((1, 2, 3)):
        assert abs(sv.g2(i) / (dfact(4 * q - 1) / dfact(2 * q - 1) ** 2) - 1) < 2e-3


def test_builders_and_their_refusals():
    from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec
    sc = Scenario(DriverSpec("bsv", 1.5e14, omega_au=0.057, n_cycles=4.0), TargetSpec("atom", "H"),
                  conditions={"photons_per_pulse": 1e8})
    hs = HarmonicState.from_scenario(sc, (11, 13), coupling=1e-4, n=8, pts_per_cycle=120)
    assert hs.meta["scenario"] == sc.fingerprint() and hs.meta["decomposition"] == "W" and np.all(hs.photon_numbers() > 0)
    with pytest.raises(ValueError, match="photons_per_pulse"):
        HarmonicState.from_scenario(sc.with_(conditions={}), (11,), coupling=1e-4)
    with pytest.raises(ValueError, match="unstated"):
        HarmonicState.from_scenario(Scenario.preset("heimerl2024"), (3,), coupling=1e-4)
    with pytest.raises(ValueError, match="trace"):
        HarmonicState((0,), "fock", rho=np.diag([0.5, 0.2]).astype(complex), cutoff=2)
    with pytest.raises(ValueError, match="Hermitian"):
        HarmonicState((0,), "fock", rho=np.array([[0.5, 0.3], [0.1, 0.5]], complex), cutoff=2)


def test_driver_mode_and_the_few_mode_engine():
    """The joint driver-harmonic state: a thermal driver with G_q = c alpha^q gives the driver-harmonic g2 = q + 1 exactly.
    The few-mode QED engine (de-la-Peña et al.): photon numbers, g2 and the Cauchy-Schwarz ratio equal the engine's own."""
    def G(alpha):
        a = np.asarray(alpha, complex)[:, 0]
        return np.stack([1e-3 * a**q for q in (2, 3)], axis=1)
    j = HarmonicState.from_response(G, P.thermal(2.0), (2, 3), method="quadrature", include_driver=True)
    assert j.orders == ("driver", 2, 3) and abs(j.photon_numbers()[0] - 2.0) < 1e-9
    assert abs(j.g2(0, 1) - 3.0) < 1e-9 and abs(j.g2(0, 2) - 4.0) < 1e-9 and abs(j.g2(0) - 2.0) < 1e-9
    from ultrafastq.qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom
    from ultrafastq.qedhhg.harmonic_modes import photon_observables
    res = HarmonicModeQED(ModelAtom(ElectronGrid(length=80.0, spacing=0.5)), omega=0.057, orders=(3, 5), intensity_w_cm2=1e14,
                          fock_cutoff=2, dt=0.1, cycles=1.0).propagate()
    po = photon_observables(res["photon_state"])
    hs = HarmonicState.from_harmonic_mode_qed(res, (3, 5))
    assert np.allclose(hs.photon_numbers(), [po["n1"], po["n2"]], rtol=1e-10)
    assert abs(hs.g2(0, 1) / po["g2_12"] - 1) < 1e-10 and abs(hs.g2(0) / po["g2_11"] - 1) < 1e-10
    assert abs(hs.cauchy_schwarz_ratio(0, 1) / po["R"] - 1) < 1e-10 and hs.cauchy_schwarz_ratio(0, 1) > 1
    hu = HarmonicState.from_harmonic_mode_qed(res, (3, 5), conditioned=False)
    assert 0.99 < hu.meta["retained_norm"] <= 1.0 + 1e-12


def test_linearized_paths_are_views_of_the_harmonic_state():
    """The fluctuation-operator correlations are an exact view of the HarmonicState (Gaussian P function of the
    linearized amplitudes); the Monte Carlo path is kept and agrees within its noise; the closed form is reproduced; the
    expansion route's spectrum uses the same correlations; the mixture's own observables equal the state's."""
    from ultrafastq.media import GasJet
    from ultrafastq.qhhg import fluctuation_hhg, harmonic_correlations, inheritance_closed_form, response_derivatives
    from ultrafastq.states import GaussianState
    from ultrafastq.theory.harmonic_state import harmonic_mixture
    from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w, E0 = wavelength_nm_to_omega_au(800.0), intensity_wcm2_to_E0_au(1.0e14)
    d = response_derivatives(GasJet(0.5), E0, w, (3, 5, 9, 11), n_cycles=6, pts_per_cycle=100)
    C1 = np.diag([1e-4, 0.0])
    ex = harmonic_correlations(d, C1)
    assert ex["method"] == "exact" and np.max(np.abs(inheritance_closed_form(d, 1e-4) / ex["g2_intra"] - 1)) < 1e-8
    C2 = np.array([[2e-3, 3e-4], [3e-4, 5e-3]])
    ex2 = harmonic_correlations(d, C2)
    sa2 = harmonic_correlations(d, C2, n_samples=200000, rng=np.random.default_rng(1), method="sampled")
    assert sa2["method"] == "sampled"
    assert np.max(np.abs((sa2["g2_intra"] - 1) / (ex2["g2_intra"] - 1) - 1)) < 0.03
    assert np.max(np.abs(sa2["g2_harmonic_driver"] - ex2["g2_harmonic_driver"])) < 2e-3
    assert np.max(np.abs(sa2["g2_matrix"] - ex2["g2_matrix"])) < 0.02
    with pytest.raises(ValueError):
        harmonic_correlations(d, C2, method="guess")
    hs = HarmonicState.from_linearized(d, C2)
    assert hs.orders[0] == "driver" and np.allclose(hs.g2_matrix()[1:, 1:], ex2["g2_matrix"], rtol=1e-12)
    ge = fluctuation_hhg(GasJet(0.5), GaussianState.coherent(100.0), w, (3, 5), route="gaussian_expansion", E0=E0, n_cycles=6,
                         pts_per_cycle=100)
    d2 = response_derivatives(GasJet(0.5), E0, w, (3, 5), n_cycles=6, pts_per_cycle=100)
    assert np.allclose(ge["g2_intra"], harmonic_correlations(d2, ge["C"])["g2_intra"], rtol=1e-12)     # deterministic now

    def G(alpha):
        a = np.asarray(alpha, complex)[:, 0]
        return np.stack([1e-2 * a**2, 1e-3 * a**3 + 1e-2 * a], axis=1)
    mix = harmonic_mixture(G, P.squeezed_vacuum(1.0, 0.0), decomposition="W", method="quadrature", orders=(2, 3))
    st = HarmonicState.from_mixture(mix)
    assert np.allclose(st.photon_numbers(), mix.photon_numbers(), rtol=1e-12)
    assert abs(st.squeezing_db(1) - mix.squeezing_db(1)) < 1e-12
    assert abs(st.entanglement(0, 1)["ppt_symplectic_eigenvalue"] - mix.entanglement(0, 1)["ppt_symplectic_eigenvalue"]) < 1e-10


def test_detection_closed_forms():
    """The loss channel on Gaussian states; mode mismatch as loss plus vacuum (and excess noise) in homodyne; parity and
    the no-click probability of Gaussian states; PNR crosstalk and saturation; both representations."""
    from ultrafastq.measure.detectors import ClickDetector, PNRDetector
    from ultrafastq.povm import crosstalk_channel, from_click_detector, from_homodyne, from_pnr, saturate
    from ultrafastq.qhhg.harmonic_state import gaussian_to_fock
    r = 0.7
    rho, lost = gaussian_to_fock([0, 0], np.diag([0.5 * math.exp(-2 * r), 0.5 * math.exp(2 * r)]), 60)
    assert np.abs(rho - fock_squeezed_vacuum(r, 60).rho).max() < 1e-12 and lost < 1e-12
    th = 0.9
    R = np.array([[math.cos(th / 2), -math.sin(th / 2)], [math.sin(th / 2), math.cos(th / 2)]])
    rho2, _ = gaussian_to_fock([0, 0], R @ np.diag([0.5 * math.exp(-2 * r), 0.5 * math.exp(2 * r)]) @ R.T, 60)
    assert np.abs(rho2 - fock_squeezed_vacuum(r, 60, theta=th).rho).max() < 1e-12
    for st in (HarmonicState.from_gaussian(P.squeezed_vacuum(r, 0.0)), fock_squeezed_vacuum(r, 70)):
        L = st.apply_loss(0.6)
        assert abs(L.squeezing_db(0) - 10 * math.log10(0.6 * math.exp(-2 * r) + 0.4)) < 1e-9
        assert abs(L.photon_numbers()[0] - 0.6 * math.sinh(r) ** 2) < 1e-9 and abs(L.g2(0) - st.g2(0)) < 1e-9
        assert abs(st.parity(0) - 1.0) < 1e-9
        eta, xi, eps = 0.8, 0.9, 0.1
        grid = np.linspace(-6, 6, 1201)
        pd = st.detect(from_homodyne(0.0, grid, efficiency=eta, mode_overlap=xi, excess_noise=eps), 0)
        var_closed = eta * xi**2 * 0.5 * math.exp(-2 * r) + (1 - eta * xi**2) / 2 + eps / 2
        h = grid[1] - grid[0]
        assert abs(pd.sum() * h - 1) < 1e-6 and abs(np.sum(pd * grid**2) * h - var_closed) < 2e-4
        pl = st.apply_loss(eta * xi**2).detect(from_homodyne(0.0, grid, excess_noise=eps), 0)
        assert np.abs(pd - pl).max() < 1e-9                                        # mismatch is loss plus vacuum
    for st in (HarmonicState.from_gaussian(P.thermal(1.5)), fock_thermal(1.5, 150)):
        assert abs(st.parity(0) - 0.25) < 1e-9 and abs(st.vacuum_probability() - 0.4) < 1e-9
        pc = st.detect(from_click_detector(ClickDetector(efficiency=0.5, dark_count_prob=0.01)), 0)
        assert abs(pc[0] - 0.99 / (1 + 0.5 * 1.5)) < 1e-9
        pp = st.detect(from_pnr(PNRDetector(efficiency=0.6, resolution_sigma=1e-3), 60, crosstalk=0.1), 0)
        k = np.arange(pp.size)
        mN, vN = 0.9, 0.9 * 1.9
        assert abs(pp @ k - 1.1 * mN) < 1e-8 and abs(pp @ k**2 - (pp @ k) ** 2 - (1.21 * vN + 0.09 * mN)) < 1e-7
    for st in (HarmonicState.from_gaussian(P.coherent(0.8 + 0.3j)), fock_coherent(0.8 + 0.3j, 40)):
        assert abs(st.parity(0) - math.exp(-2 * 0.73)) < 1e-9
    pn = np.array([0.1, 0.2, 0.3, 0.25, 0.15])
    assert np.allclose(saturate(pn, 2), [0.1, 0.2, 0.7]) and abs(crosstalk_channel(pn, 0.2).sum() - 1) < 1e-12
    with pytest.raises(ValueError, match="above n_max"):
        from_pnr(PNRDetector(efficiency=1.0, resolution_sigma=1e-3), 4, crosstalk=0.5).probability(pn)
    assert abs(from_pnr(PNRDetector(efficiency=1.0, resolution_sigma=1e-3), 4, crosstalk=0.5, saturation=4).probability(pn).sum() - 1) < 1e-12


def test_conditioning_heralding_and_cats():
    """Click and vacuum heralding against nongaussian.heralding and its closed form; homodyne conditioning; the HHG cat
    construction and its limits; Wigner negativity under loss (closed form for |1>)."""
    from ultrafastq.gaussian_multimode import MultimodeGaussianState
    from ultrafastq.nongaussian.heralding import herald_click, heralded_tmsv_reference
    from ultrafastq.qhhg.cat_geometry import hhg_cat, mean_photons_cat
    r = 0.5
    s2, sc = math.sinh(r) ** 2, math.sinh(r) * math.cosh(r)
    tm = HarmonicState.from_gaussian(P.GaussianState(np.zeros(2, complex), np.diag([s2, s2]).astype(complex),
                                                     np.array([[0, -sc], [-sc, 0]], complex)))
    ref = herald_click(MultimodeGaussianState(tm.mixture.means[0], tm.mixture.covs[0]), [0], [1], efficiency=0.7)
    for st in (tm, fock_two_mode_squeezed_vacuum(r, 40)):
        h, pc = st.condition_on_click(1, efficiency=0.7)
        assert abs(pc - ref["herald_probability"]) < 1e-10
        h1, pc1 = st.condition_on_click(1)
        assert abs(h1.photon_numbers()[0] - math.cosh(r) ** 2) < 1e-8 and abs(pc1 - math.tanh(r) ** 2) < 1e-8
        assert abs(h1.parity(0) / math.pi - heralded_tmsv_reference(r)["wigner_origin"]) < 1e-8
        hq, dens = st.condition_on_quadrature(1, 0.8)
        assert abs(hq.quadrature_covariance(0)[0, 0] - 1 / (2 * math.cosh(2 * r))) < 1e-8
    vac, _ = tm.condition_on_vacuum(1, efficiency=0.7)
    assert np.abs(vac.mixture.covs[0] - np.asarray(ref["conditioned_on_vacuum"].cov)).max() < 1e-12
    assert tm.condition_on_click(1)[0].mixture.weights.min() < 0                     # a signed mixture
    for delta in (0.05, 1.0, 3.0):
        co = HarmonicState.from_gaussian(P.coherent(delta))
        co.meta["fock_cutoff"] = 60
        cat, pr = co.project_out_vacuum(0)
        assert abs(cat.fidelity(hhg_cat(delta, 60)) - 1) < 1e-10 and abs(cat.photon_numbers()[0] - mean_photons_cat(delta)) < 1e-8
        assert abs(pr - (1 - math.exp(-delta**2))) < 1e-10
    small = HarmonicState.from_gaussian(P.coherent(0.05))
    small.meta["fock_cutoff"] = 30
    assert abs(small.project_out_vacuum(0)[0].wigner_negativity(0) - (2 / math.sqrt(math.e) - 1)) < 1e-3       # |1> limit
    large = HarmonicState.from_gaussian(P.coherent(3.0))
    large.meta["fock_cutoff"] = 60
    assert large.project_out_vacuum(0)[0].fidelity(_coh(3.0, 60)) > 1 - 1e-3                          # coherent limit
    for eta in (0.4, 0.6, 0.9):
        u0 = (2 * eta - 1) / (2 * eta)
        closed = 0.0 if eta <= 0.5 else (2 * eta - 1) * (1 - math.exp(-u0)) - 2 * eta * (1 - (1 + u0) * math.exp(-u0))
        assert abs(fock_number(1, 10).apply_loss(eta).wigner_negativity(0, n_grid=401) - closed) < 5e-5
    with pytest.raises(ValueError):
        fock_coherent(1.0, 30).condition_on_click(0)                                 # no other mode
    with pytest.raises(ValueError):
        fock_number(0, 5).project_out_vacuum(0)


def _coh(alpha, d):
    k = np.arange(d)
    return np.exp(-0.5 * abs(alpha) ** 2 + k * np.log(abs(alpha)) - 0.5 * np.array([math.lgamma(i + 1) for i in k])).astype(complex)
