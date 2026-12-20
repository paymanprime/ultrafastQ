"""Goodrich et al., arXiv:2310.13078 (Optica 13, 135 (2026)): imaging X-ray SPDC pairs with a Timepix3 detector."""
import numpy as np

from ultrafastq.xray_qo import (
    acceptance_edges,
    accidental_pair_rate,
    cross_section_eisenberger,
    detected_pair_fraction,
    detected_pair_fraction_mc,
    emission_angle,
    ghost_imaging_time,
    pair_acceptance,
    phase_matching_constant,
    photon_energy,
    single_acceptance,
    spdc_spectrum,
)


def test_phase_matching():
    a = phase_matching_constant()
    assert abs(np.degrees(np.sqrt(a)) - 0.9965) < 1e-3
    e = np.linspace(1.0, 14.0, 9)
    assert np.allclose(photon_energy(emission_angle(e)), e)
    assert np.allclose(emission_angle(e) * emission_angle(15.0 - e), a)
    x = np.linspace(0.1, 0.9, 5)
    assert np.allclose(cross_section_eisenberger(x) * a, spdc_spectrum(x))


def test_acceptance():
    ed = acceptance_edges()
    assert ed["detector_full_kev"] < ed["detector_partial_kev"] < ed["beamstop_partial_kev"] < ed["beamstop_full_kev"]
    s = single_acceptance(np.array([3.0, 8.0, 13.0]))
    assert s[0] == 0.0 and s[1] == 1.0 and s[2] == 0.0
    p = pair_acceptance(np.array([7.5]))[0]
    assert p == 1.0
    assert abs(detected_pair_fraction() - detected_pair_fraction_mc(100000, seed=3)) < 5e-3


def test_rates_and_budget():
    assert accidental_pair_rate() > 4145 / 3600
    g = ghost_imaging_time(3.0, 100)
    assert abs(g["pairs_needed"] - 900) < 1e-9 and abs(g["seconds"] - 900 * 3600 / 4145) < 1e-6


def test_the_accidental_rate_counts_each_pair_of_one_poisson_stream_once():
    """The pairs of one Poisson stream of rate R closer than n sigma, each counted once, arrive at R^2 n sigma."""
    rate, sigma_ns, n_sigma, seconds = 1.0e4, 1.0e3, 2.0, 100.0
    tau = n_sigma * sigma_ns * 1e-9
    rng = np.random.default_rng(11)
    t = np.sort(rng.uniform(0.0, seconds, rng.poisson(rate * seconds)))
    later = np.searchsorted(t, t + tau, side="left") - np.arange(t.size) - 1      # partners after each photon
    counted = float(later.sum()) / seconds
    library = accidental_pair_rate(background_rate_hz=rate, sigma_dt_ns=sigma_ns, n_sigma=n_sigma)
    assert abs(library - rate**2 * tau) < 1e-9 * library
    assert abs(counted / library - 1.0) < 5.0 / np.sqrt(later.sum())               # five standard errors of the count
    # the reference's stream: 7.3 kHz and 16.3 ns give 0.87 Hz per sigma of half-window, the 1.15 Hz of pairs at 1.33
    assert abs(accidental_pair_rate(n_sigma=1.0) - 7300.0**2 * 16.3e-9) < 1e-12
    assert accidental_pair_rate(n_sigma=1.0) < 4145 / 3600 < accidental_pair_rate(n_sigma=1.4)
