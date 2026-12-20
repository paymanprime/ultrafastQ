"""Photoelectron spectra (SFA with rescattering, Filon quadrature, ensembles under BSV)."""
import math

import numpy as np
import pytest

from ultrafastq.qo_core.adapters import PhotoelectronResponse
from ultrafastq.semiclassical.sfa_photoelectrons import (
    SFAAliasWarning,
    ati_comb_phase,
    classical_cutoffs,
    plateau_end,
    sfa_photoelectron_amplitudes,
    vector_potential,
)
from ultrafastq.strong_field.photoelectron_spectra import photoelectron_ensemble, sin2_field

W, IP = 0.057, 0.5
T = 2 * np.pi / W


def _e0(i):
    return math.sqrt(i / 3.50944758e16)


def test_ati_comb_in_a_flat_top_pulse():
    E0 = _e0(5e13)
    Up = E0**2 / (4 * W**2)
    t = np.linspace(0, 12 * T, 12 * 300 + 1)
    env = np.ones_like(t)
    a, b = t < 2 * T, t > 10 * T
    env[a] = np.sin(0.25 * np.pi * t[a] / T) ** 2
    env[b] = np.sin(0.25 * np.pi * (t[-1] - t[b]) / T) ** 2
    en = np.linspace(0.005, 1.8 * Up, 600)
    d = sfa_photoelectron_amplitudes(E0 * env * np.cos(W * t), t, IP, en, np.array([0.0]), rescattering=False, omega=W)["density_direct"][:, 0]
    assert abs(ati_comb_phase(en, d, W, IP + Up)[0]) < 0.03


def test_rescattering_plateau_and_the_cutoff_law():
    E0 = _e0(1e14)
    Up = E0**2 / (4 * W**2)
    t = np.linspace(0, 8 * T, 8 * 300 + 1)
    F = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(W * t)
    cc = classical_cutoffs(F, t, omega=W)
    assert abs(cc["direct_end"] / Up - 2.0) < 0.05 and abs(cc["rescattered_end"] / Up - 10.0) < 0.15
    en = np.linspace(0.01, 14 * Up, 600)
    r = sfa_photoelectron_amplitudes(F, t, IP, en, np.array([0.0]), rescattering=True, omega=W)
    pe = plateau_end(en, r["density"][:, 0], W, (0.5 * cc["rescattered_end"], 1.4 * cc["rescattered_end"]))
    assert abs(pe / (10.007 * Up + 0.538 * IP) - 1) < 0.06
    plateau = np.median(r["density"][(en > 4 * Up) & (en < 7 * Up), 0])
    assert 1e-7 < plateau / r["density"][en < 1.2 * Up, 0].max() < 1e-3        # far below the direct electrons
    assert abs(vector_potential(F, t)[-1]) < 1e-14
    with pytest.raises(ValueError):
        sfa_photoelectron_amplitudes(F, np.r_[t[:-1], t[-1] + 1.0], IP, en, np.array([0.0]))


def test_bsv_ensemble_is_unbiased():
    resp = PhotoelectronResponse(W, np.linspace(0.005, 1.5, 120), angles=np.linspace(0, np.pi, 5), n_cycles=4, pts_per_cycle=260,
                                 rescattering=False)          # 260: free of alias images to 1.5 a.u. at 1.2e15 W/cm^2
    from ultrafastq.ensembles.estimators import GammaIntensityLaw
    Ig = np.geomspace(1e11, 1.2e15, 50)
    Y = resp.response([sin2_field(_e0(x), W, 4) for x in Ig], ("photoelectron_yield",)).data["photoelectron_yield"]
    Iu = GammaIntensityLaw(5e13, 1.0).ppf((np.arange(4000) + 0.5) / 4000)
    ref = float(np.mean(np.exp(np.interp(np.log(Iu), np.log(Ig), np.log(np.maximum(Y, 1e-300))))))
    r = photoelectron_ensemble(resp, 5e13, n_samples=40, rng=np.random.default_rng(3), n_boot=300)          # importance (default)
    assert r["estimator"] == "importance" and abs(r["yield"] - ref) < 3 * r["yield_sd"]   # unbiased within its bootstrap error
    assert r["yield_ratio_to_coherent"] > 10 and r["spectrum"].shape == (120, 5)
    # stratified shots give the estimate but no bootstrap interval (it does not apply to them)
    st = photoelectron_ensemble(resp, 5e13, n_samples=40, estimator="stratified", rng=np.random.default_rng(3), n_boot=50)
    assert np.isfinite(st["yield"]) and np.isnan(st["yield_sd"]) and np.all(np.isnan(st["spectrum_lo"]))


def test_response_interface_and_the_1d_backend():
    from ultrafastq.media import TDSEAtom1D
    resp = PhotoelectronResponse(W, np.linspace(0.01, 0.5, 20), angles=(0.0,), n_cycles=2, pts_per_cycle=200, rescattering=False)
    with pytest.raises(ValueError):
        resp.response([sin2_field(_e0(1e14), W, 2)], ("harmonic_intensities",))
    out = resp.response([sin2_field(_e0(1e14), W, 2)], ("photoelectron_amplitudes", "photoelectron_spectrum", "photoelectron_yield")).data
    assert out["photoelectron_amplitudes"].shape == (1, 20) and np.isnan(out["photoelectron_yield"][0])     # one angle: no solid angle
    with pytest.raises(ValueError, match="angles 0 and pi"):
        PhotoelectronResponse(W, np.linspace(0.01, 0.5, 20), angles=(0.0, 1.0), medium=TDSEAtom1D())
    one_d = PhotoelectronResponse(W, np.linspace(0.02, 0.6, 15), angles=(0.0, np.pi), n_cycles=2, pts_per_cycle=100, medium=TDSEAtom1D())
    d = one_d.response([sin2_field(_e0(1e14), W, 2)], ("photoelectron_spectrum", "photoelectron_yield")).data
    assert d["photoelectron_spectrum"].shape == (1, 30) and np.all(d["photoelectron_spectrum"] >= 0) and d["photoelectron_yield"][0] > 0
    with pytest.raises(ValueError, match="densities"):
        one_d.response([sin2_field(_e0(1e14), W, 2)], ("photoelectron_amplitudes",))


def test_depletion_and_the_local_frequency_integrator():
    """Depletion weights the birth time by the survival amplitude; the local-frequency Filon rules make
    the plateau converge at 150 points per cycle; a grid too coarse for the phase curvature is refused."""
    E0 = _e0(1e14)
    Up = E0**2 / (4 * W**2)
    en = np.linspace(0.01, 13 * Up, 400)
    ends, levels = [], []
    for ppc in (150, 300):
        t = np.linspace(0, 8 * T, 8 * ppc + 1)
        F = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(W * t)
        r = sfa_photoelectron_amplitudes(F, t, IP, en, np.array([0.0]), rescattering=True, omega=W)
        ends.append(plateau_end(en, r["density"][:, 0], W, (3 * Up, 13 * Up)))
        levels.append(np.median(r["density"][(en > 4 * Up) & (en < 7 * Up), 0]))
    assert abs(ends[0] / ends[1] - 1) < 0.02 and abs(levels[0] / levels[1] - 1) < 0.05
    rd = sfa_photoelectron_amplitudes(F, t, IP, en, np.array([0.0]), rescattering=False, omega=W, rate_model="adk")
    assert 0.98 < rd["survival_amplitude"][-1] ** 2 < 1.0                        # 1e14: little depletion
    assert abs(rd["density_direct"][:, 0].sum() / r["density_direct"][:, 0].sum() - 1) < 0.02    # the direct yield barely changes
    Es = _e0(8e14)
    ts = np.linspace(0, 8 * T, 8 * 480 + 1)
    Fs = Es * np.sin(np.pi * ts / ts[-1]) ** 2 * np.cos(W * ts)
    ens = np.linspace(0.05, 2.0, 60)
    full = sfa_photoelectron_amplitudes(Fs, ts, IP, ens, np.array([0.0]), rescattering=False, omega=W)
    dep = sfa_photoelectron_amplitudes(Fs, ts, IP, ens, np.array([0.0]), rescattering=False, omega=W, rate_model="adk")
    assert dep["survival_amplitude"][-1] ** 2 < 1e-6 and dep["density_direct"].sum() < full["density_direct"].sum()
    tc = np.linspace(0, 8 * T, 8 * 100 + 1)
    with pytest.raises(ValueError, match="too coarse"), pytest.warns(SFAAliasWarning):      # far beyond its alias-free energy too
        sfa_photoelectron_amplitudes(Es * np.sin(np.pi * tc / tc[-1]) ** 2 * np.cos(W * tc), tc, IP, np.linspace(0.05, 20.0, 30),
                                     np.array([0.0]), rescattering=True, omega=W)
