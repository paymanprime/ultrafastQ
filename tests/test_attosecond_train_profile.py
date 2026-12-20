"""attosecond_trains: train_profile, the burst's intensity in time from the step shot_train uses, and the per-shot data
of train_statistics(shots=True)."""
import numpy as np
import pytest

from ultrafastq.atto_interferometry import shot_train, train_profile, train_statistics

IP, W = 0.5792, 0.057
ODD = list(range(13, 27, 2))


def _sfa_like(I):
    """A non-trivial amplitude law: unequal orders that change with the intensity (negative values clip to 0)."""
    q = np.array(ODD, float)
    return np.cos(0.7 * q + float(I) / 2e14) * (1.0 + q / 10.0) + 0.3 * np.exp(-((q - 19.0) / 4.0) ** 2) * float(I) / 1e14


CASES = [(None, ODD, I) for I in (3e13, 1.5e14, 4e14)] + [(_sfa_like, ODD, I) for I in (8e13, 1.5e14, 2.5e14)] + [
    (None, list(range(12, 26)), 1.5e14), (None, [13, 15, 19, 21, 25], 2e14), (None, [13], 1.5e14)]


@pytest.mark.parametrize("amp, orders, I", CASES)
def test_profile_is_the_burst_of_shot_train(amp, orders, I):
    s = shot_train(amp, orders, I, IP, W)
    p = train_profile(amp, orders, I, IP, W)
    for key in s:                                                             # the same step: equal bit for bit
        assert repr(p[key]) == repr(s[key]), key
    if np.isnan(s["timing"]):                                                 # an empty shot: no window, no profile
        assert p["t"].size == 0 and p["intensity"].size == 0
        return
    t, P = p["t"], p["intensity"]
    assert t.shape == (2048,) and P.shape == (2048,) and (t[0], t[-1]) == s["window"]
    step = 1 if np.gcd.reduce(np.diff(orders)) == 1 else 2
    assert np.allclose(np.diff(t), 2 * np.pi / (step * W) / 2048, rtol=1e-9)             # one period of the train
    assert float(np.sum(t * P) / np.sum(P)) == s["timing"] and float(P.max()) == s["peak"]
    above = np.nonzero(P >= 0.5 * P.max())[0]
    # the width between the half-maximum crossings, interpolated between the samples: within one
    # step of the sampled width on each side
    dt = float(t[1] - t[0])
    assert float(t[above[-1]] - t[above[0]]) <= s["fwhm"] <= float(t[above[-1]] - t[above[0]]) + 2 * dt
    i0, i1, h = int(above[0]), int(above[-1]), 0.5 * float(P.max())
    if 0 < i0 and i1 < t.size - 1:
        left = t[i0 - 1] + (h - P[i0 - 1]) / (P[i0] - P[i0 - 1]) * dt
        right = t[i1] + (P[i1] - h) / (P[i1] - P[i1 + 1]) * dt
        assert s["fwhm"] == pytest.approx(right - left, rel=1e-12)


def test_flat_plateau_burst_is_at_most_the_coherent_sum():
    p = train_profile(None, ODD, 1.5e14, IP, W, n_t=1024)
    assert p["t"].shape == (1024,) and 0.0 < p["peak"] <= len(ODD) ** 2 * (1 + 1e-12)
    assert 160 < p["fwhm"] * 24.188843 < 230                                  # the burst of the attosecond-metrology record, about 184 as


@pytest.mark.filterwarnings("ignore:invalid value encountered in scalar divide")      # a shot whose amplitudes all clip to 0
@pytest.mark.parametrize("amp, n_modes", [(None, 1.0), (None, 4.0), (_sfa_like, 2.0)])
def test_shots_reproduce_the_reported_statistics(amp, n_modes):
    """shots=True adds the per-shot data and changes nothing else; the timing and FWHM statistics weight the non-empty
    shots by quadrature weight times the energy of the train per unit time (burst energy over period), peak_mean by the
    weight alone, and probability_empty sums the weights of the empty shots."""
    a = train_statistics(amp, ODD, 1.5e14, IP, W, n_modes=n_modes, n_shots=48)
    b = train_statistics(amp, ODD, 1.5e14, IP, W, n_modes=n_modes, n_shots=48, shots=True)
    sh = b.pop("shots")
    assert repr(a) == repr(b)
    assert set(sh) == {"intensity_wcm2", "timing", "fwhm", "peak", "energy", "period", "weight", "energy_weight", "empty",
                       "n_harmonics"}
    assert all(len(v) == 48 for v in sh.values()) and abs(sh["weight"].sum() - 1.0) < 1e-12
    assert np.array_equal(sh["intensity_wcm2"], a["intensities"]) and np.all(np.diff(sh["intensity_wcm2"]) > 0)
    assert np.array_equal(sh["empty"], np.isnan(sh["timing"])) and np.all(sh["peak"][sh["empty"]] == 0.0)
    assert not sh["empty"][-1] and (amp is not None or sh["empty"][0])     # the weakest shots of the law reach no H13
    ok = ~sh["empty"]
    assert abs(sh["weight"][~ok].sum() - a["probability_empty"]) < 1e-15
    we = sh["weight"][ok] * sh["energy"][ok] / sh["period"][ok]
    we = we / we.sum()
    assert np.allclose(sh["energy_weight"][ok], we, rtol=1e-12, atol=0.0) and np.all(sh["energy_weight"][~ok] == 0.0)
    assert abs(sh["energy_weight"].sum() - 1.0) < 1e-12
    for key in ("timing", "fwhm"):
        m = we @ sh[key][ok]
        assert abs(m - a[f"{key}_mean"]) <= 1e-12 * abs(m)
        assert abs(np.sqrt(we @ (sh[key][ok] - m) ** 2) - a[f"{key}_std"]) <= 1e-12 * a[f"{key}_std"]
    wo = sh["weight"][ok] / sh["weight"][ok].sum()
    assert abs(wo @ sh["peak"][ok] - a["peak_mean"]) <= 1e-12 * a["peak_mean"]
    for r, I in zip((0, 20, 47), sh["intensity_wcm2"][[0, 20, 47]]):        # each shot is shot_train at its intensity
        s = shot_train(amp, ODD, float(I), IP, W)
        assert repr(float(sh["timing"][r])) == repr(s["timing"]) and float(sh["peak"][r]) == s["peak"]
        assert float(sh["energy"][r]) == s["energy"]


@pytest.mark.parametrize("amp, orders, I", [(None, ODD, 8e13), (None, ODD, 1.5e14), (_sfa_like, ODD, 1.5e14),
                                            (None, list(range(12, 26)), 1.5e14), (None, [13, 15, 19, 21, 25], 2e14)])
def test_burst_energy_is_the_period_times_the_harmonic_intensities(amp, orders, I):
    """The energy of a burst is the integral of |E(t)|^2 over one period of the train: by Parseval the period times the
    sum of the harmonic intensities below the shot's cutoff (their number for the flat plateau), whatever the phases;
    it differs from the peak, which the phases set."""
    from ultrafastq.atto_interferometry.attosecond_trains import emission_time
    p = train_profile(amp, orders, I, IP, W)
    kept = np.isfinite(emission_time(np.asarray(orders, float) * W, I, IP, W))
    intensities = np.ones(len(orders)) if amp is None else np.maximum(np.asarray(amp(I), float), 0.0)
    step = 1 if np.gcd.reduce(np.diff(orders)) == 1 else 2
    period = 2 * np.pi / (step * W)
    assert p["period"] == pytest.approx(period, rel=1e-12) and p["n_harmonics"] == int(kept.sum())
    assert p["energy"] == pytest.approx(period * float(intensities[kept].sum()), rel=1e-12)
    dt = float(p["t"][1] - p["t"][0])
    assert p["energy"] == pytest.approx(float(np.sum(p["intensity"]) * dt), rel=1e-12)   # one whole period, uniform samples
    assert p["peak"] < p["energy"] / period * int(kept.sum()) * (1 + 1e-12)                   # peak <= n times the mean power


def test_the_burst_sum_is_the_sum_over_the_harmonics():
    """|E(t)|^2 on the window against the sum over the harmonics term by term, with the short-branch phases
    phi_q = int t_e dOmega, for integer orders (one Fourier transform) and for orders off the integers."""
    from ultrafastq.atto_interferometry.attosecond_trains import emission_time
    for orders in (ODD, [13, 15, 19, 21, 25], list(range(12, 26)), [13.5, 15.5, 17.5, 19.5]):
        p = train_profile(None, orders, 1.5e14, IP, W, n_t=512)
        oq = np.asarray(orders, float) * W
        te = emission_time(oq, 1.5e14, IP, W)
        assert np.all(np.isfinite(te))
        phi = np.concatenate([[0.0], np.cumsum(0.5 * (te[1:] + te[:-1]) * np.diff(oq))])
        direct = np.abs(np.exp(-1j * (np.outer(p["t"], oq) - phi)).sum(axis=1)) ** 2
        assert np.max(np.abs(p["intensity"] - direct)) < 1e-11 * direct.max(), orders


def test_two_harmonics_beat_at_their_mean_emission_time():
    """Two harmonics: |E|^2 = 2 + 2 cos((q2 - q1) omega (t - t*)) with t* the mean of their emission times (the
    trapezoid of phi_q = int t_e dOmega), so the timing is t*, the FWHM half the period and the peak 4."""
    from ultrafastq.atto_interferometry.attosecond_trains import emission_time
    te = emission_time(np.array([15.0, 17.0]) * W, 1.5e14, IP, W)
    s = shot_train(None, [15, 17], 1.5e14, IP, W)
    assert s["timing"] == pytest.approx(float(te.mean()), rel=1e-12)
    assert s["fwhm"] == pytest.approx(0.5 * np.pi / W, rel=1e-6) and s["peak"] == pytest.approx(4.0, rel=1e-12)


def test_emission_time_solves_the_classical_return():
    """The emission time of a harmonic against the classical return solved here from Newton's equation: an electron
    born at rest at phase b in E0 cos(phase) returns to the origin at phase r with the kinetic energy
    2 Up (sin r - sin b)^2 = Omega - Ip; the short branch is the later birth."""
    from scipy.optimize import brentq

    from ultrafastq.atto_interferometry.attosecond_trains import emission_time
    I = 1.5e14
    up = I / 3.50944758e16 / (4 * W ** 2)

    def returns(b):
        return brentq(lambda r: np.cos(r) - np.cos(b) + (r - b) * np.sin(b), b + 1e-3, b + 2 * np.pi - 1e-3)

    def energy(b):
        return 2 * up * (np.sin(returns(b)) - np.sin(b)) ** 2
    b_cut = np.radians(17.96)                                   # the birth phase of the 3.17 Up return
    for q in (13, 19, 25):
        b = brentq(lambda x, q=q: energy(x) - (q * W - IP), b_cut, 0.5 * np.pi - 0.05)   # births after the cutoff's: short
        assert emission_time(np.array([q * W]), I, IP, W)[0] == pytest.approx(returns(b) / W, rel=2e-5)


def test_the_jitter_weights_each_shot_by_the_energy_of_its_train():
    """The timing statistics against an independent quadrature: a dense trapezoid rule in the standard normal variable
    x of single-mode BSV (I = <I> x^2), each shot weighted by the number of flat-plateau harmonics below its cutoff
    (the energy of its train per unit time), not by the peak of its burst, which the phases set."""
    from scipy import stats
    as_ = 24.188843
    x = np.linspace(1e-3, 6.5, 3001)
    rows = [shot_train(None, ODD, float(1.5e14 * xi ** 2), IP, W, n_t=512) for xi in x]
    tim = np.array([r["timing"] for r in rows])
    nh = np.array([r["n_harmonics"] for r in rows], float)
    pk = np.array([r["peak"] for r in rows])
    ok = np.isfinite(tim)

    def jitter(weight):
        f = np.where(ok, 2 * stats.norm.pdf(x) * weight, 0.0)
        m = np.trapezoid(f * np.nan_to_num(tim), x) / np.trapezoid(f, x)
        return m, np.sqrt(np.trapezoid(f * (np.nan_to_num(tim) - m) ** 2, x) / np.trapezoid(f, x))
    m_energy, s_energy = jitter(nh)
    m_peak, s_peak = jitter(pk)
    assert (s_energy - s_peak) * as_ > 4.0 and (m_energy - m_peak) * as_ > 20.0     # the two weights are told apart
    for n in (384, 768):
        r = train_statistics(None, ODD, 1.5e14, IP, W, n_modes=1.0, n_shots=n)
        assert abs(r["timing_std"] - s_energy) * as_ < 1.5 and abs(r["timing_mean"] - m_energy) * as_ < 3.0, n
