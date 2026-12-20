"""Frequency combs and cluster states, LO mismatch and mode-resolved squeezing, spiral
bandwidth and OAM Schmidt structure, FWM presets, N-emitter scaling, fibre/filter-cavity/noiseless-amplifier
channels, Stokes covariance and the focal-bias protocol."""

import numpy as np
import pytest

from ultrafastq.atom_optics import FourWaveMixingSource, noise_reduction_factor
from ultrafastq.casestudies import fluctuating_link, focal_average_bias
from ultrafastq.channels import GaussianChannel, fibre, filter_cavity, noiseless_amplifier, propagate
from ultrafastq.conventions import omega
from ultrafastq.correlations import anti_bunching_condition, n_emitter_scaling
from ultrafastq.gaussian_multimode import (
    MultimodeGaussianState,
    cluster_state,
    comb_covariance_from_jsa,
    cz_shear_symplectic,
    nullifier_variances,
    spopo_supermode_state,
    two_mode_squeezer_symplectic,
)
from ultrafastq.measure import mode_resolved_squeezing, squeezing_measurement
from ultrafastq.states import GaussianState
from ultrafastq.structured_light import high_gain_angular_schmidt, oam_schmidt, spiral_bandwidth, stokes_covariance

LINEAR4 = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], float)


def test_cluster_states_have_exact_nullifiers_and_the_network_is_symplectic():
    S = cz_shear_symplectic(LINEAR4)
    assert np.allclose(S @ omega(4) @ S.T, omega(4))
    for r in (0.5, 1.2):
        cl = cluster_state(spopo_supermode_state([r] * 4, omega0=1.0, spacing=0.01), LINEAR4)
        assert np.allclose(cl["nullifier_variances"], np.exp(-2 * r) / 2) and np.isclose(cl["state"].purity, 1.0)
        assert cl["state"].modes[1].basis == "cluster" and cl["state"].modes[1].meta["degree"] == 2
    vac = cluster_state(spopo_supermode_state([0.0] * 4, omega0=1.0, spacing=0.01), LINEAR4)
    assert np.allclose(vac["nullifier_variances"], 0.5)                                           # vacuum input: no cluster
    with pytest.raises(ValueError):
        cluster_state(spopo_supermode_state([0.5] * 3, omega0=1.0, spacing=0.01), LINEAR4)
    x = np.linspace(-6.0, 6.0, 301)
    X, Y = np.meshgrid(x, x, indexing="ij")
    comb = comb_covariance_from_jsa(np.exp(-(X + Y) ** 2 / 4) * np.exp(-(X - Y) ** 2 / (4 * 0.25**2)), 1.0, omega0=1.0, spacing=0.01, n_modes=4)
    assert comb.n_modes == 4 and comb.modes[0].meta["squeezing"] > comb.modes[3].meta["squeezing"]
    assert np.allclose(nullifier_variances(comb, np.zeros((4, 4))), [np.asarray(comb.cov)[2 * k + 1, 2 * k + 1] for k in range(4)])


def test_lo_mismatch_and_mode_resolved_squeezing():
    st = GaussianState.squeezed_vacuum(0.6)
    assert np.isclose(squeezing_measurement(st)["squeezing_db"], -20 * np.log10(np.e) * 0.6, atol=1e-9)
    db = squeezing_measurement(st, lo_overlap=0.8, efficiency=0.9)["squeezing_db"]
    eta = 0.72
    assert np.isclose(db, 10 * np.log10(2 * (eta * np.exp(-1.2) / 2 + (1 - eta) * 0.5)), atol=1e-9)
    # the amplitude overlap of povm.from_homodyne: xi = 0.8 is a transmission of 0.64 (variance 0.2233 for r = 1), the
    # power overlap 0.8 a transmission of 0.8 (0.1541); the two keywords name the same mismatch
    from ultrafastq.povm import from_homodyne
    sq = GaussianState.squeezed_vacuum(1.0)
    by_amplitude = squeezing_measurement(sq, mode_overlap=0.8)["squeezing_db"]
    assert np.isclose(by_amplitude, 10 * np.log10(2 * (0.64 * np.exp(-2.0) / 2 + 0.36 * 0.5)), atol=1e-9)
    assert np.isclose(by_amplitude, squeezing_measurement(sq, lo_overlap=0.64)["squeezing_db"], atol=1e-12)
    assert squeezing_measurement(sq, lo_overlap=0.8)["squeezing_db"] < by_amplitude - 1.0
    x = np.linspace(-6.0, 6.0, 2401)
    pdf = from_homodyne(0.0, x, mode_overlap=0.8).probability(sq)
    assert np.isclose(np.trapezoid(x**2 * pdf, x) / np.trapezoid(pdf, x), 0.5 * 10 ** (by_amplitude / 10), rtol=1e-4)
    with pytest.raises(ValueError):
        squeezing_measurement(sq, lo_overlap=0.8, mode_overlap=0.8)
    mr = mode_resolved_squeezing(spopo_supermode_state([0.5, 0.3, 0.1], omega0=1.0, spacing=0.01).cov)
    assert mr["n_squeezed"] == 3 and np.allclose(sorted(mr["squeezing_db"]), sorted(-20 * np.log10(np.e) * np.array([0.5, 0.3, 0.1])), atol=1e-6)


def test_spiral_bandwidth_and_oam_schmidt_agree_and_high_gain_reduces_the_mode_number():
    sb = spiral_bandwidth(12, pump_waist=1.0, phase_matching_width=1.0)
    res = oam_schmidt(12, pump_waist=1.0, phase_matching_width=1.0)
    assert np.isclose(sb["schmidt_number"], res.K, atol=1e-9) and res.carrier == "oam" and sb["l"][np.argmax(sb["spectrum"])] == 0
    assert spiral_bandwidth(12, pump_waist=3.0)["schmidt_number"] > sb["schmidt_number"]          # a wider pump entangles more modes
    hg = high_gain_angular_schmidt(2.0, 12, pump_waist=1.0)
    assert hg["effective_mode_number"] < hg["low_gain_schmidt_number"] and hg["effective_mode_number"] >= 1.0


def test_fwm_presets_dual_seeding_and_the_record_efficiency():
    fw = FourWaveMixingSource.preset("rb85_d1")
    eta = 1 - 10 ** (-0.35)
    assert np.isclose(fw.intensity_difference_squeezing_db(eta), -3.5, atol=1e-9)
    weak, bright = fw.dual_seeded(2.0, 2.0), fw.dual_seeded(6.0, 6.0)
    nrf_w, nrf_b = noise_reduction_factor(weak, 1.0)["nrf"], noise_reduction_factor(bright, 1.0)["nrf"]
    assert nrf_w < 1.0 and nrf_b < 1.0 and bright.mean[0] > 0                                       # equal seeds stay sub-shot-noise
    assert abs(nrf_b - np.exp(-2 * fw.gain_parameter())) < 0.02                                    # bright seeds: the quadrature level e^(-2r)
    assert noise_reduction_factor(fw.dual_seeded(2.0, 1.0), 1.0)["nrf"] > nrf_w                     # unequal seeds mix in the anti-squeezed combination
    assert FourWaveMixingSource.preset("rb85_d1_high_od").gain_parameter() > fw.gain_parameter()
    with pytest.raises(ValueError):
        FourWaveMixingSource.preset("no_such")


def test_n_emitter_scaling_and_anti_bunching_condition():
    pytest.importorskip("qutip")
    from ultrafastq.sources import two_level_source
    src = two_level_source(g=0.0025, pts_per_cycle=120)
    c1, c5 = src.cumulants(3), n_emitter_scaling(src.cumulants(3), 5)
    assert np.isclose(abs(c5.moments().pair[0, 0] / c1.moments().pair[0, 0]), 5.0) and np.isclose(abs(c5.third(0) / c1.third(0)), 5.0)
    assert np.isclose(c5.deficit() / c1.deficit(), 1 / np.sqrt(5))
    ab = anti_bunching_condition(c1)
    assert ab["g2_gaussian"] >= 1.0 and not ab["anti_bunching_possible_at_order_2"] and ab["needs_third_rung"]


def test_fibre_filter_cavity_and_noiseless_amplifier():
    st = GaussianState.squeezed_vacuum(0.6)
    f = fibre(10.0, loss_per_length=0.02)
    assert np.allclose(f.X, GaussianChannel.loss([np.exp(-0.2)]).X) and f.name == "fibre"
    g = fibre(10.0, loss_per_length=0.02, gawbs_phase_variance_per_length=0.01)
    res = propagate(st, [g])
    assert res.is_mixture and np.linalg.eigvalsh(res.state.cov).min() > np.linalg.eigvalsh(f.on(st).cov).min()   # phase noise costs squeezing
    assert np.allclose(filter_cavity(0.0, 1.0).X, np.eye(2)) and np.isclose(abs(filter_cavity(0.5, 1.0).X[0, 1]), np.sin(np.pi / 4))
    rot = filter_cavity(1e6, 1.0).on(st)
    assert np.isclose(rot.cov[0, 0], st.cov[1, 1], atol=1e-6)                                        # far above the detuning: the ellipse turned by 90 degrees
    nla = noiseless_amplifier(2.0, 3)
    out, p = nla.on(GaussianState.vacuum().displaced(0.1))
    assert np.isclose(out.mean[0], 2 * GaussianState.vacuum().displaced(0.1).mean[0]) and np.isclose(p, 2.0 ** (-6))


def test_fibre_gawbs_is_the_exact_gaussian_phase_average():
    # regression: the default 16 phase nodes give the closed form of a Gaussian phase of variance g L; the CDF-midpoint
    # nodes before it gave 0.4827 for the squeezed variance of record shelby1986 instead of 0.4939
    st = GaussianState.squeezed_vacuum(0.8)
    eta, c = np.exp(-0.2), np.exp(-2 * 0.2)
    v_exact = eta * (0.5 * np.exp(-1.6) * (1 + c) / 2 + 0.5 * np.exp(1.6) * (1 - c) / 2) + (1 - eta) / 2
    res = propagate(st, [fibre(10.0, loss_per_length=0.02, gawbs_phase_variance_per_length=0.02)])
    assert np.isclose(np.linalg.eigvalsh(res.state.cov).min(), v_exact, rtol=0, atol=1e-12) and np.isclose(v_exact, 0.49389, atol=1e-5)
    mu = 3 * np.sqrt(2)                                     # a bright coherent beam: the phase noise shows across its mean
    for length, g in ((10.0, 1e-3), (100.0, 0.05)):         # phase variances 0.01 (Gauss-Hermite) and 5 rad^2 (wrapped rule)
        v, eta_f = g * length, np.exp(-0.01 * length)
        out = propagate(GaussianState.coherent(3.0), [fibre(length, loss_per_length=0.01, gawbs_phase_variance_per_length=g)]).state
        var_x = 0.5 + eta_f * mu**2 * ((1 + np.exp(-2 * v)) / 2 - np.exp(-v))
        var_p = 0.5 + eta_f * mu**2 * (1 - np.exp(-2 * v)) / 2
        assert np.allclose(np.diag(out.cov), [var_x, var_p], rtol=0, atol=1e-11) and np.isclose(out.mean[0], np.sqrt(eta_f) * mu * np.exp(-v / 2))
    with pytest.raises(ValueError, match="at least 3"):
        fibre(10.0, gawbs_phase_variance_per_length=0.01, n_phase_nodes=2)

def test_stokes_covariance_has_the_signs_of_vector_beam_stokes():
    """S_3 = -i(a_x† a_y - h.c.) = 2 Im <a_x† a_y>: +|alpha|^2 for the coherent state with alpha_y = i alpha_x, the value
    vector_beam_stokes gives; S_1 and S_2 agree as well."""
    from ultrafastq.structured_light import vector_beam_stokes
    for ax, ay in ((3 / np.sqrt(2), 3j / np.sqrt(2)), (3 / np.sqrt(2), -3j / np.sqrt(2)), (2.0, 1.0 + 0.5j), (1.0 - 1.0j, -2.0)):
        st = MultimodeGaussianState.vacuum(2).displace([ax, ay])
        cov, ref = stokes_covariance(st), vector_beam_stokes(st)
        assert all(np.isclose(cov[f"S{k}_mean"], ref[f"S{k}"], atol=1e-9) for k in (1, 2, 3))
        assert np.isclose(cov["S3_mean"], 2 * np.imag(np.conj(ax) * ay), atol=1e-9)
    assert np.isclose(stokes_covariance(MultimodeGaussianState.vacuum(2).displace([3 / np.sqrt(2), 3j / np.sqrt(2)]))["S3_mean"], 9.0)


def test_stokes_covariance_and_focal_bias_protocol():
    tm = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.5))
    bright = MultimodeGaussianState(tm.mean + np.array([5.0, 0.0, 5.0, 0.0]), tm.cov)
    sk = stokes_covariance(bright)
    assert sk["polarization_squeezed"] and sk["S1_var"] < sk["S0_mean"] and np.isclose(sk["S1_mean"], 0.0, atol=1e-9)
    coh = MultimodeGaussianState(np.array([5.0, 0.0, 5.0, 0.0]), 0.5 * np.eye(4))
    skc = stokes_covariance(coh)
    assert not skc["polarization_squeezed"] and np.isclose(skc["S1_var"], skc["S0_mean"], rtol=1e-9)   # coherent light: shot noise
    with pytest.raises(ValueError):
        stokes_covariance(MultimodeGaussianState.vacuum(3))
    rep = focal_average_bias(lambda I: MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.8 * np.sqrt(I))),
                             lambda s: s.log_negativity([0]))
    assert 0 < rep["ensemble_average"] < rep["peak_value"] and "bias" in rep and rep["n_nodes"] == 24
    link = fluctuating_link(lambda x: GaussianChannel.loss([x]), np.linspace(0.3, 0.9, 100), np.ones(100), 6)
    assert len(link.members) == 6


def test_click_heralding_matches_the_closed_form_and_the_pair_source_heralds_photons():
    from ultrafastq.nongaussian import herald_click, heralded_tmsv_reference
    for r in (0.1, 0.5):
        tm = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r))
        h = herald_click(tm, [0], [1])
        ref = heralded_tmsv_reference(r)
        assert np.isclose(h["herald_probability"], ref["herald_probability"], atol=1e-12)
        assert np.isclose(h["state"].mean_photon_number(), ref["mean_photon_number"], atol=1e-6)
        assert np.isclose(h["state"].wigner(np.array([0.0]), np.array([0.0]))[0, 0], ref["wigner_origin"], atol=1e-6)
        assert np.isclose(h["state"].norm(), 1.0, atol=1e-6)
    weak = herald_click(MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.05)), [0], [1])
    assert abs(weak["state"].wigner(np.array([0.0]), np.array([0.0]))[0, 0] + 1 / np.pi) < 3e-3            # a single photon
    lossy = herald_click(MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.5)), [0], [1], efficiency=0.5)
    full = herald_click(MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.5)), [0], [1])
    assert lossy["herald_probability"] < full["herald_probability"]
    with pytest.raises(ValueError):
        herald_click(MultimodeGaussianState.vacuum(2), [0], [1])                                        # vacuum never clicks
    pytest.importorskip("qutip")
    from ultrafastq.qhhg import PairSource
    from ultrafastq.sources import two_level_source
    src = two_level_source(g=0.0025, pts_per_cycle=120)
    ps = PairSource(src.d_mean, src.kernel, src.t, 1.0, [1, 2], src.coupling)
    h = ps.heralded_single_photon(0, 1)
    assert 0 <= h["herald_probability"] < 1 and "wigner_origin" in h


def test_intraband_source_is_a_coherent_displacement_for_a_cold_wavepacket():
    from ultrafastq.correlations import is_emission_source
    from ultrafastq.sources import source_from_medium
    from ultrafastq.sources.intraband import IntrabandBand, intraband_source
    band = IntrabandBand(hopping=0.05)
    cold = intraband_source(band, 0.02, 0.0125, [1, 3, 5], coupling=1e-3)
    m = cold.cumulants(2).moments()
    assert is_emission_source(cold) and np.all(np.abs(np.diag(m.normal)) < 1e-14) and np.abs(m.alpha[0]) > np.abs(m.alpha[1]) > np.abs(m.alpha[2]) > 0
    even = intraband_source(band, 0.02, 0.0125, [2], coupling=1e-3).cumulants(2).moments()
    assert np.abs(even.alpha[0]) < 1e-2 * np.abs(m.alpha[0])                                                 # even orders suppressed by the band's symmetry
    warm = intraband_source(band, 0.02, 0.0125, [1], coupling=1e-3, thermal_spread=0.3).cumulants(2).moments()
    assert np.real(warm.normal[0, 0]) > 0 and np.isclose(abs(warm.pair[0, 0]), np.real(warm.normal[0, 0]), rtol=1e-6)   # classical (super-Poissonian) spread
    assert type(source_from_medium("intraband", band, 0.02, 0.0125, [1])).__name__ == "KernelSource"
