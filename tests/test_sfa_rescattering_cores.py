"""The alias condition of the SFA photoelectron spectra, the Tong-Lin and zero-range cores of the SFA's rescattering,
the SFA electron clamp at the orbit model's definitions, the checkpointed segments of the FE-DVR solver, and the record
of the round."""
import math

import numpy as np
import pytest

AU = 3.50944758e16
W = 0.057


def test_sfa_alias_images_move_with_the_step_and_vanish():
    """Direct electrons of a hydrogen shot at 1e14 W/cm^2 (4 cycles): at 60 points per cycle the spectrum carries images
    above the alias onset, many decades above the true spectrum; at the alias-free number of points they are gone, and a
    finer grid changes nothing; the coarse grid warns."""
    from ultrafastq.semiclassical.sfa_photoelectrons import (
        SFAAliasWarning,
        alias_free_points,
        alias_onset_energy,
        sfa_photoelectron_amplitudes,
    )
    E0 = np.sqrt(1e14 / AU)
    T = 4 * 2 * np.pi / W
    en = np.linspace(0.05, 4.0, 80)

    def spectrum(n):
        t = np.linspace(0.0, T, n)
        F = E0 * np.sin(np.pi * t / T) ** 2 * np.cos(W * t)
        return sfa_photoelectron_amplitudes(F, t, 0.5, en, np.array([0.0]), rescattering=False, omega=W)
    with pytest.warns(SFAAliasWarning):
        coarse = spectrum(4 * 60 + 1)
    assert not coarse["alias"]["ok"]
    onset = coarse["alias"]["onset_energy"]
    assert 0.5 < onset < 2.0
    assert abs(onset - alias_onset_energy(T / (4 * 60), E0 / W, 0.5)) < 0.05      # the pulse's A_max is a little below E0/w
    n_free = alias_free_points(T, E0 / W, 0.5, float(en.max()))
    free = spectrum(n_free)
    assert free["alias"]["ok"]
    fine = spectrum(2 * n_free)
    hi = (en > 1.2) & (en < 1.8)        # beyond the onset, where the true spectrum (1e-9 to 1e-15) lies above the floor
    d_c, d_f, d_ff = (np.log10(r["density_direct"][hi, 0]) for r in (coarse, free, fine))
    assert np.min(d_c - d_f) > 1.0 and np.max(d_c - d_f) > 4.0                    # images many decades above the spectrum
    assert np.max(np.abs(d_ff - d_f)) < 0.1
    low = en < 0.4                                    # below the onset the grids agree to the coarse grid's quadrature error
    assert np.max(np.abs(np.log10(coarse["density_direct"][low, 0] / free["density_direct"][low, 0]))) < 0.06


def test_tong_lin_form_factor():
    """With a1 = a3 = a5 = 0 the Tong-Lin transform is the Yukawa core; at large q it tends to the nuclear charge
    Zc + a1 + a5 over 2 pi^2 q^2; the SFA accepts the potential and keeps the direct amplitude."""
    from ultrafastq.semiclassical.sfa_photoelectrons import sfa_photoelectron_amplitudes, tong_lin_form_factor
    from ultrafastq.tdse3d import TongLin
    q2 = np.geomspace(1e-3, 1e4, 50)
    assert np.allclose(tong_lin_form_factor(q2, (1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0), 2.0), -1.0 / (2 * np.pi**2 * (q2 + 0.25)), rtol=1e-12)
    ar = TongLin("Ar")
    big = np.array([1e8])
    assert abs(float(tong_lin_form_factor(big, ar.params)[0]) * (-2 * np.pi**2 * big[0]) / ar.z_origin - 1) < 1e-3
    E0 = np.sqrt(1e14 / AU)
    t = np.linspace(0.0, 2 * 2 * np.pi / W, 2 * 300 + 1)
    F = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(W * t)
    en = np.linspace(0.1, 2.0, 12)
    y = sfa_photoelectron_amplitudes(F, t, 0.5792, en, np.array([0.0]), omega=W)
    tl = sfa_photoelectron_amplitudes(F, t, 0.5792, en, np.array([0.0]), omega=W, core=ar)
    assert np.allclose(y["M0"], tl["M0"]) and tl["model"]["core"] == ar.name
    assert np.max(np.abs(tl["M1"])) > 2 * np.max(np.abs(y["M1"]))                # the core's charge raises the rescattering
    with pytest.raises(ValueError):
        sfa_photoelectron_amplitudes(F, t, 0.5792, en, np.array([0.0]), omega=W, core=(1.0, 2.0))


def test_zero_range_core_is_the_short_range_limit_and_blocks_change_nothing():
    """The zero-range core is the Yukawa core's limit of short screening (0.2 % at a = 0.05 here), and the blocks of
    final momenta (``chunk``) give the unblocked amplitudes to rounding for every core."""
    from ultrafastq.semiclassical.sfa_photoelectrons import sfa_photoelectron_amplitudes
    E0 = np.sqrt(1e14 / AU)
    T = 4 * 2 * np.pi / W
    t = np.linspace(0.0, T, 4 * 300 + 1)
    F = E0 * np.sin(np.pi * t / T) ** 2 * np.cos(W * t)
    en = np.linspace(0.05, 1.5, 30)
    th = np.array([0.0, 0.5])
    kw = dict(omega=W, rate_model="adk")
    zr = sfa_photoelectron_amplitudes(F, t, 0.5, en, th, core="zero_range", screening=0.05, **kw)
    yk = sfa_photoelectron_amplitudes(F, t, 0.5, en, th, screening=0.05, **kw)
    assert np.max(np.abs(zr["M1"] - yk["M1"])) < 0.01 * np.max(np.abs(yk["M1"]))
    assert zr["model"]["core"] == "zero_range" and np.array_equal(zr["M0"], yk["M0"])
    for core in (None, "zero_range"):
        a = sfa_photoelectron_amplitudes(F, t, 0.5, en, th, core=core, **kw)
        b = sfa_photoelectron_amplitudes(F, t, 0.5, en, th, core=core, chunk=7, **kw)
        for k in ("M0", "M1"):
            assert np.max(np.abs(a[k] - b[k])) <= 1e-13 * np.max(np.abs(a[k])), (core, k)
    with pytest.raises(ValueError):
        sfa_photoelectron_amplitudes(F, t, 0.5, en, th, core="contact", **kw)


def test_comb_average_and_falling_envelope():
    """The comb average keeps a constant density constant up to the ends of the grid (no zeros of the log are averaged
    in at the ends); the falling envelope leaves a non-increasing spectrum unchanged and fills a dip."""
    from ultrafastq.strong_field.electron_clamp import comb_average, falling_envelope
    E = np.arange(0.012, 5.0, 0.012)
    assert np.allclose(comb_average(E, np.full(E.size, 1e-8), W), 1e-8, rtol=1e-12)
    S = np.where(E < 3.0, 1.0, np.exp(-(E - 3.0) * 10))
    assert np.array_equal(falling_envelope(S), S)
    dip = S.copy()
    dip[(E > 1.0) & (E < 1.2)] = 1e-6
    assert np.array_equal(falling_envelope(dip), S)


def test_inversion_through_ends_that_do_not_rise():
    """c_e is the lowest single-shot intensity whose end reaches the ensemble end: an end below an earlier one is dropped
    (strongly depleted SFA shots), log-linear interpolation between the rising ones, nan beyond the highest end."""
    from ultrafastq.strong_field.electron_clamp import c_e_from_ends, rising_ends
    g = [1.0, 2.0, 3.0, 4.0, 5.0]
    ends = [10.0, 20.0, 15.0, float("nan"), 30.0]
    assert rising_ends(ends).tolist() == [True, True, False, False, True]
    assert c_e_from_ends(20.0, g, ends) == pytest.approx(2.0, rel=1e-12)
    assert c_e_from_ends(25.0, g, ends) == pytest.approx(math.exp(0.5 * (math.log(2.0) + math.log(5.0))), rel=1e-12)
    assert math.isnan(c_e_from_ends(31.0, g, ends)) and math.isnan(c_e_from_ends(float("nan"), g, ends))
    assert math.isnan(c_e_from_ends(12.0, [1.0, 2.0], [10.0, 9.0]))          # one rising shot
    # the refined grid of docs/sfa_electron_clamp.py: three shots inside every interval, the second its geometric midpoint
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    src = (root / "docs" / "sfa_electron_clamp.py").read_text()
    ns = {}
    exec(compile("from itertools import pairwise\n" + src[src.index("def refined_singles"):src.index("def refine(")], "c3", "exec"), ns)
    extra = ns["refined_singles"]((1.0, 2.0, 2.8, 4.0), 2.0)
    assert len(extra) == 6 and extra[1] == pytest.approx(math.sqrt(2.0 * 2.8), abs=1e-6) and extra[4] == pytest.approx(math.sqrt(2.8 * 4.0), abs=1e-6)


def test_sfa_electron_clamp_reduces_to_the_orbit_model_and_its_ends_rise(monkeypatch):
    """With the orbit model's spectra in place of the SFA's, the SFA clamp is the orbit model on the same nodes and shots;
    the zero-range SFA's single-shot ends (alias-free, falling envelope) rise with the intensity and lie within 25 % below
    the orbit model's."""
    import ultrafastq.strong_field.electron_clamp as EC
    from ultrafastq.semiclassical.clamp_theory import saturation_intensity
    orb = EC.cutoff_orbits(W, 8.0, 400)
    real = EC.sfa_rescattered_envelope
    monkeypatch.setattr(EC, "sfa_rescattered_envelope",
                        lambda I, Ip, omega, n_cycles, en, rate_model="adk", **kw: EC.orbit_electron_spectrum(orb, I, Ip, en, rate_model))
    r = EC.sfa_clamp_factor(0.5, W, 8, "adk", x=0.35, n_modes=4.0, n_nodes=24, single_grid=(0.2, 0.5, 1.0, 1.4, 2.0, 2.8), de=0.02)
    assert abs(r["c_e"] / r["orbit_c_e_same_quadrature"] - 1) < 0.01
    isat = float(saturation_intensity(0.5, W, 8, rate_model="adk", depletion=0.9))
    fs = (0.35, 1.0, 2.0)
    en = np.arange(0.024, 1.25 * EC.single_shot_end(orb, 2.0 * isat, 0.5, rate_model="adk"), 0.024)
    ends = [EC.end_half(en, EC.falling_envelope(real(f * isat, 0.5, W, 8, en, "adk"))) for f in fs]
    o = [EC.single_shot_end(orb, f * isat, 0.5, rate_model="adk") for f in fs]
    assert np.all(np.diff(ends) > 0)
    assert all(0.75 < e / oe < 1.0 for e, oe in zip(ends, o))


def test_fedvr_checkpointed_segments_equal_one_run(tmp_path):
    """A run split into segments of 13 samples' steps, each checkpoint written to disk and read back, gives the
    uninterrupted run's result to the last bit, through the pulse and the field-free continuation of the surface record."""
    from ultrafastq.tdse3d import Coulomb
    from ultrafastq.tdse3d.checkpoint import load_checkpoint, save_checkpoint
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, graded_elements
    from ultrafastq.tdse3d.pulses import LibraryPulse
    s = TDSE3DFEDVR(Coulomb(1.0), l_max=3, bounds=graded_elements(30.0, inner=2.0, h_inner=0.5, h_outer=2.0), order=6, r_abs=22.0, width=8.0)
    pulse = LibraryPulse(0.05, 0.114, 1.0)
    kw = dict(dt=0.1, pts_per_cycle=30, surface=15.0, post_time=20.0, record_ground=True)
    ref = s.run(pulse, **kw)
    ck, segments = None, 0
    while True:
        r = s.run(pulse, stop_after=13, resume=ck, **kw)
        segments += 1
        if r["complete"]:
            break
        assert r["next_sample"] <= ref["t"].size
        ck = load_checkpoint(save_checkpoint(tmp_path / "ck.npz", r))
    assert segments >= 3
    for key in ("dipole", "acceleration", "norm", "phi", "ground_population_t"):
        assert np.array_equal(ref[key], r[key]), key
    for key in ("t", "phi", "dphi", "A"):
        assert np.array_equal(ref["surface_record"][key], r["surface_record"][key]), key
    with pytest.raises(ValueError):
        s.run(pulse, resume=ck, **{**kw, "pts_per_cycle": 40})


def test_the_runs_of_2026_10_10():
    """The checks of the runs returned 2026-10-10: every check that fails is a documented failure, and the analysis keeps
    the numbers the documents quote."""
    from ultrafastq.benchmarks import limits
    from ultrafastq.benchmarks import validation as V
    from ultrafastq.benchmarks.long_runs import set_checks
    rs = set_checks("bunching_photoelectrons")
    res = {r.check: r for r in rs}
    assert len(res) == 20
    for r in rs:
        assert (r.passed or (r.benchmark, r.check) in V.KNOWN_FAILURES
                or limits.status(r.benchmark, r.check, bool(r.passed)) != "check"), r.check
    assert res["zone_average_keeps_the_interband_share"].passed
    assert abs(res["zone_average_keeps_the_interband_share"].computed - 0.729) < 0.005
    assert res["length_gauge_yields_at_most_one"].passed and res["induced_even_harmonics_are_the_2w_response"].passed
    assert not res["plateau_height_against_the_first_born_sfa_on_a_12_up_grid"].passed
    assert not res["zone_average_against_ghimire_2011"].passed
