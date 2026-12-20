"""Macroscopic polarization entanglement, heralded sub-Poissonian light and
the source-engineering geometries."""

import numpy as np
import pytest

from ultrafastq.bsv_source import (
    aperture_mode_number,
    beamlike_enhancement,
    beamlike_jsa,
    brightness_scan,
    gvd_engineered_spectrum,
    gvd_scan,
    heralded_fano,
    heralding_scan,
    nrf_to_fano,
    pcf_bandwidth,
    polarization_log_negativity,
    stokes_entanglement_witness,
    stokes_moments,
)

OM = np.linspace(-4, 4, 40)


def test_stokes_witness_closed_forms_and_classical_reference():
    for eta in (1.0, 0.8, 0.5, 0.1):
        w = stokes_entanglement_witness(1e5, eta, modes=1)
        assert np.isclose(w["nrf"], 1 - eta, atol=1e-12) and w["sub_shot_noise"] == (eta > 0)
    w = stokes_entanglement_witness(1e5, 0.8, modes=1)
    assert w["nrf_classical"] > 1e3 > 1 > w["nrf"]
    assert np.isclose(stokes_moments(1e5, 0.8, 1)["S0"], 2 * 0.8 * 1e5)
    assert not stokes_moments(1e5, 0.8, 1, correlated=False)["covariance"]


def _stokes_variances_of_the_gaussian_state(r, n_pairs, eta, correlated):
    """Var S1, S2, S3 of ``n_pairs`` pairs of polarization modes (a_k, b_k) from the Gaussian state: twin beams (a
    two-mode squeezer per pair) or independent thermal beams of the same brightness, behind a loss; S2 and S3 are
    photon-number differences behind a 50:50 beam splitter, without and with a quarter-wave phase on b."""
    from ultrafastq.gaussian_multimode import (
        MultimodeGaussianState,
        beamsplitter_symplectic,
        intensity_covariance,
        phase_symplectic,
        two_mode_squeezer_symplectic,
    )
    n = 2 * n_pairs
    if correlated:
        st = MultimodeGaussianState.vacuum(n)
        for k in range(n_pairs):
            st = st.apply_symplectic(two_mode_squeezer_symplectic(n, 2 * k, 2 * k + 1, r))
    else:
        st = MultimodeGaussianState(np.zeros(2 * n), (np.sinh(r) ** 2 + 0.5) * np.eye(2 * n))
    st = st.loss([eta] * n)
    sign = np.tile([1.0, -1.0], n_pairs)
    out = []
    for phase in (None, 0.0, np.pi / 2):
        rot = st
        if phase is not None:
            rot = rot.apply_symplectic(phase_symplectic([0.0, phase] * n_pairs))
            for k in range(n_pairs):
                rot = rot.apply_symplectic(beamsplitter_symplectic(n, 2 * k, 2 * k + 1, np.pi / 4))
        out.append(float(sign @ intensity_covariance(rot) @ sign))
    return out, float(np.sum(st.mean_photon_numbers()))


@pytest.mark.parametrize("r,n_pairs,eta", [(0.8, 1, 1.0), (1.2, 1, 1.0), (0.8, 1, 0.6), (0.5, 3, 0.7), (1.5, 2, 0.25)])
def test_stokes_variances_against_the_gaussian_state(r, n_pairs, eta):
    """Var S1 = (1 - eta) S0 and Var S2 = Var S3 = S0 [1 + eta (2 n / M + 1)] for twin beams (4 n (n + 1) for one
    lossless pair), and S0 (1 + eta n / M) in every basis for independent thermal beams."""
    n = n_pairs * np.sinh(r) ** 2                        # photons per polarization beam before the loss
    for correlated in (True, False):
        (v1, v2, v3), s0 = _stokes_variances_of_the_gaussian_state(r, n_pairs, eta, correlated)
        m = stokes_moments(n, eta, n_pairs, correlated=correlated)
        assert np.isclose(m["S0"], s0, rtol=1e-12)
        assert np.isclose(m["var_S1"], v1, rtol=1e-10, atol=1e-10)
        assert np.isclose(m["var_S2"], v2, rtol=1e-10) and np.isclose(m["var_S3"], v3, rtol=1e-10)
    if n_pairs == 1 and eta == 1.0:
        assert np.isclose(stokes_moments(n, 1.0, 1)["var_S2"], 4 * n * (n + 1), rtol=1e-12)


def test_log_negativity_and_brightness_independence():
    for r in (0.5, 2.0):
        e = polarization_log_negativity(r)
        assert np.isclose(e["log_negativity"], 2 * r / np.log(2), atol=1e-9) and e["entangled"]
    assert polarization_log_negativity(1.0, eta=0.5)["log_negativity"] < polarization_log_negativity(1.0)["log_negativity"]
    sc = brightness_scan((0.5, 2.0, 5.0), eta=0.9)
    assert np.allclose(sc["nrf"], 0.1, atol=1e-12)                       # loss limited, brightness independent
    assert np.all(np.diff(sc["photons"]) > 0) and sc["photons"][-1] > 1e3


def test_heralded_fano_limits_and_loss_bound():
    assert heralded_fano(6.3e5, 1000, 1.0)["fano"] < 1e-9               # perfect detection: noiseless
    assert np.isclose(heralded_fano(6.3e5, 1000, 0.0)["fano"], 1.0)     # no herald: unchanged
    etas = np.linspace(0.1, 0.95, 12)
    f = heralding_scan(6.3e5, 1000, etas)["fano"]
    assert np.all(np.diff(f) < 0) and np.all(f >= 1 - etas - 1e-9)
    hi = heralded_fano(6.3e5, 1000, 0.9)
    assert hi["sub_poissonian"] and hi["fano"] < hi["fano_unconditional"]
    assert nrf_to_fano(0.166, 0.85)["consistent"] and nrf_to_fano(0.166, 0.85)["nrf_db"] > 7


def test_source_geometries():
    # in the one-dimensional low-gain model the walk-off term only tilts the phase-matching ridge, so the acceptance
    # ratio is 1; the grid ratio exceeds it only while the tilted ridge leaves the window (before, a closed form
    # sqrt(gvm^2 + walk_off^2)/gvm = 12.04 was returned here)
    narrow = beamlike_enhancement(np.linspace(-4, 4, 60), 1.0, walk_off=6.0, gvm=0.5)
    wide = beamlike_enhancement(np.linspace(-48, 48, 720), 1.0, walk_off=6.0, gvm=0.5)
    assert narrow["enhancement"] == 1.0 and wide["enhancement"] == 1.0 and not wide["flux_gain_in_scope"]
    assert abs(narrow["enhancement_grid"] - 2.007) < 0.01 and not narrow["window_converged"]
    assert abs(wide["enhancement_grid"] - 1.0) < 1e-3 and wide["window_converged"]
    with pytest.raises(ValueError):
        beamlike_enhancement(OM, 1.0, walk_off=6.0, gvm=0.0)
    pb = [pcf_bandwidth(OM, pressure_bar=p, pump_width=1.0) for p in (1.0, 40.0)]
    assert pb[0]["raman_free"] and pb[1]["mode_number"] < pb[0]["mode_number"]
    assert pb[1]["correlation_width"] < pb[0]["correlation_width"]
    F = beamlike_jsa(OM, 1.0, gvm=1.0, matched=True)
    z = gvd_engineered_spectrum(F, 0.0)
    assert np.isclose(z["mode_number"], z["mode_number_single_crystal"], atol=1e-10)
    K = gvd_scan(F, (0.0, 0.3, 1.0, 3.0))["mode_number"]
    assert K.max() / K.min() > 2 and np.isclose(np.sum(z["schmidt_weights"]), 1.0)


def test_aperture_numbers_do_not_depend_on_the_frequency_window():
    """A broadband source (phase matching ten times wider than the pump) behind a hard aperture: the emission width is
    that of the spectrum, and the mode number and the transmission behind the aperture are the same on windows of
    +-16 and +-32 pump widths and on two grid steps."""
    rows = {}
    for half, n in ((16, 320), (32, 640), (32, 321)):
        om = np.linspace(-half, half, n)
        rows[(half, n)] = [aperture_mode_number(om, 1.0, gvm=0.3, aperture=a) for a in (1.0, 0.5, 0.25)]
    ref = rows[(32, 640)]
    assert np.isclose(ref[0]["emission_width"], 1.3916 / 0.3, rtol=0.01)       # sinc^2(gvm w) = 1/2 at gvm w = 1.3916
    for key, tol in (((16, 320), 2e-4), ((32, 321), 1e-3)):
        for a, b in zip(rows[key], ref):
            assert np.isclose(a["emission_width"], b["emission_width"], rtol=1e-4)
            assert np.isclose(a["mode_number"], b["mode_number"], rtol=tol)
            assert np.isclose(a["transmitted"], b["transmitted"], rtol=3e-3)
    K = [r["mode_number"] for r in ref]
    T = [r["transmitted"] for r in ref]
    assert K[0] > K[1] > K[2] > 1.0 and K[2] < 1.1 and T[0] > T[1] > T[2] and 0.1 < T[2] < 0.2
    assert ref[0]["mode_number_open"] > 4.0 > K[0]
    # the open source's sinc tails leave the window: its mode number rises with the window, with the emission in it
    assert rows[(16, 320)][0]["mode_number_open"] < ref[0]["mode_number_open"]
    assert np.isclose(rows[(16, 320)][0]["window_tail"], 2.0 / (np.pi * 0.3 * 2 * 16), rtol=0.1)
    assert np.isclose(ref[0]["window_tail"], 2.0 / (np.pi * 0.3 * 2 * 32), rtol=0.1)


def test_aperture_model_is_phase_matched():
    """The joint amplitude carries the phase matching of the crystal: the emission width scales as 1/gvm, the open
    source is the matched beamlike amplitude, a Gaussian phase matching gives the closed-form Schmidt number, and a
    window that does not hold the emission band is refused."""
    from ultrafastq.bsv_source.geometries import _schmidt_number
    om = np.linspace(-16, 16, 320)
    w = [aperture_mode_number(om, 0.2, gvm=g)["emission_width"] for g in (1.0, 2.0)]
    assert np.isclose(w[0] / w[1], 2.0, rtol=0.02)
    wide = aperture_mode_number(om, 1.0, gvm=1.0, aperture=1e3)
    assert np.isclose(wide["mode_number"], wide["mode_number_open"], rtol=1e-12)
    assert np.isclose(wide["mode_number_open"], _schmidt_number(beamlike_jsa(om, 1.0, gvm=1.0, matched=True)(0.0)),
                      rtol=1e-10)
    # double Gaussian: K = (sigma_p^2 + sigma_pm^2) / (2 sigma_p sigma_pm) = 2.125, whatever the window
    for half in (8, 12):
        g = aperture_mode_number(np.linspace(-half, half, 40 * half), 1.0, gvm=1.0, aperture=1e3,
                                 phase_matching=lambda dk: np.exp(-dk**2 / (4 * 0.25**2)))
        assert np.isclose(g["mode_number_open"], 2.125, rtol=1e-6) and abs(g["window_tail"]) < 1e-9
        assert np.isclose(g["transmitted"], 1.0, rtol=1e-9)
    with pytest.raises(ValueError):
        aperture_mode_number(np.linspace(-4, 4, 60), 1.0, gvm=0.0, aperture=0.2)
    with pytest.raises(ValueError):
        aperture_mode_number(np.linspace(-4, 4, 60), 1.0, gvm=0.3, aperture=0.2)


def test_beamlike_jsa_has_the_crystal_length_of_the_module():
    """"""
    from ultrafastq.bsv_source import gaussian_jsa
    from ultrafastq.bsv_source.high_gain import crystal_averaged_jsa
    Fb = beamlike_jsa(OM, 1.0, gvm=1.0, matched=True)(0.0)
    Fg = crystal_averaged_jsa(gaussian_jsa(OM, pump_width=1.0, gvm=1.0), 1.0, n_z=400)
    assert np.allclose(np.abs(Fb) / np.linalg.norm(Fb), np.abs(Fg) / np.linalg.norm(Fg), atol=1e-5)
