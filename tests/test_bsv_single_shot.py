# SPDX-License-Identifier: MIT
"""``bsv_source.single_shot_pulse`` draws complex (thermal) Schmidt amplitudes by default, one arm of a twin beam;
Kern et al. (Optica 13, 395 (2026)) measured single-beam (degenerate) BSV, whose amplitudes are real (the
anti-squeezed quadrature; phase 0 or pi), which ``statistics="degenerate"`` and its preset draw. Over many shots
``kern2026_preset`` gives 27.75 and 6.02 fs, against the 27.2 and 5.5 fs it was fitted to with 300 shots."""
import numpy as np
import pytest

from ultrafastq.bsv_source import kern2026_preset, single_shot_ensemble, single_shot_pulse
from ultrafastq.bsv_source.source import _hermite_gauss


def _durations(preset, statistics, n_shots, seed):
    """The durations of ``single_shot_pulse`` for many shots at once (its grid, modes and duration estimator)."""
    n_k, tc = preset["n_k"], preset["t_char_fs"]
    K = len(n_k)
    t = np.linspace(-6 * tc * np.sqrt(K), 6 * tc * np.sqrt(K), 1200)
    U = np.array([_hermite_gauss(t, k, tc) for k in range(K)])
    rng = np.random.default_rng(seed)
    if statistics == "twin_beam":                                  # per shot: K real parts, then K imaginary parts
        z = rng.normal(size=(n_shots, 2, K))
        c = (z[:, 0] + 1j * z[:, 1]) * np.sqrt(n_k / 2)
    else:
        c = rng.normal(size=(n_shots, K)) * np.sqrt(n_k)
    out = []
    for i in range(0, n_shots, 4000):
        I = np.abs(c[i:i + 4000] @ U) ** 2
        w = I / I.sum(axis=1, keepdims=True)
        tb = w @ t
        out.append(2 * np.sqrt(2 * np.log(2)) * np.sqrt(np.sum(w * (t[None, :] - tb[:, None]) ** 2, axis=1)))
    return np.concatenate(out)


def test_the_vectorized_durations_are_the_library_estimator():
    p = kern2026_preset()
    for stat in ("twin_beam", "degenerate"):
        rng = np.random.default_rng(5)
        lib = [single_shot_pulse(p["n_k"], p["t_char_fs"], rng=rng, statistics=stat)["duration_fs"] for _ in range(4)]
        assert np.allclose(lib, _durations(p, stat, 4, 5), rtol=1e-12)


def test_degenerate_amplitudes_are_real_and_the_phase_is_binary():
    p = kern2026_preset("degenerate")
    rng = np.random.default_rng(2)
    shots = [single_shot_pulse(p["n_k"], p["t_char_fs"], rng=rng, statistics="degenerate") for _ in range(200)]
    assert all(np.allclose(s["field"].imag, 0.0) for s in shots)
    phases = np.array([s["global_phase_rad"] for s in shots])
    assert np.all(np.isclose(phases, 0.0) | np.isclose(phases, np.pi))
    assert 0.35 < np.mean(np.isclose(phases, np.pi)) < 0.65 and np.allclose([s["global_phase_mod_pi"] for s in shots], 0.0)
    twin = [single_shot_pulse(p["n_k"], p["t_char_fs"], rng=rng)["global_phase_rad"] for _ in range(200)]
    assert np.std(twin) > 1.4                                   # uniform on [0, 2 pi): std pi/sqrt3 = 1.81
    with pytest.raises(ValueError):
        single_shot_pulse(p["n_k"], p["t_char_fs"], statistics="thermal")


def test_the_default_preset_and_its_fitted_draw():
    """The default preset holds twin-beam amplitudes; the draw of 300 shots it was fitted to gives 27.07 and 5.41 fs."""
    p = kern2026_preset()
    ens = single_shot_ensemble(p["n_k"], p["t_char_fs"], n_shots=300, rng=np.random.default_rng(1))
    assert ens["mean_fs"] == pytest.approx(27.066442560947387, rel=1e-12)
    assert ens["std_fs"] == pytest.approx(5.4114713426852905, rel=1e-12)
    assert p["statistics"] == "twin_beam" and p["t_char_fs"] == 13.36


def test_the_record_draws_the_single_beam_law():
    """The record kern2026 passes the degenerate law to the preset and to the ensemble: 4000 shots of real amplitudes
    meet the anchors within 0.3 fs, which the twin-beam preset with its own law does not."""
    from ultrafastq.benchmarks.validation import run_validation_suite
    p = kern2026_preset("degenerate")
    ens = single_shot_ensemble(p["n_k"], p["t_char_fs"], n_shots=4000, rng=np.random.default_rng(1),
                               statistics="degenerate")
    assert ens["mean_fs"] == pytest.approx(27.13021168508954, rel=1e-9)
    assert ens["std_fs"] == pytest.approx(5.458622799619202, rel=1e-9)
    assert p["statistics"] == "degenerate" and p["t_char_fs"] == 15.81 and abs(p["m_eff"] - 1.085) < 1e-3
    rows = {r.check: r for r in run_validation_suite(["kern2026"])["results"]}
    assert rows["mean_duration"].computed == pytest.approx(ens["mean_fs"], rel=1e-12)
    assert rows["duration_std"].computed == pytest.approx(ens["std_fs"], rel=1e-12)
    assert all(r.passed for r in rows.values()) and "single-beam" in rows["mean_duration"].detail
    q = kern2026_preset()
    twin = single_shot_ensemble(q["n_k"], q["t_char_fs"], n_shots=4000, rng=np.random.default_rng(1))
    assert abs(twin["std_fs"] - 5.5) > 0.3


def test_preset_statistics_over_many_shots():
    n = 20000                                                     # sampling errors 0.06 fs (mean and std), over seeds
    d = _durations(kern2026_preset(), "twin_beam", n, 13)
    assert abs(d.mean() - 27.75) < 0.2 and abs(d.std() - 6.02) < 0.15
    assert d.mean() - 27.2 > 0.3 and d.std() - 5.5 > 0.25         # the documented anchors are not its statistics
    dd = _durations(kern2026_preset("degenerate"), "degenerate", n, 14)
    assert abs(dd.mean() - 27.2) < 0.2 and abs(dd.std() - 5.47) < 0.2
    same_modes = _durations(kern2026_preset(), "degenerate", n, 15)  # the twin-beam fit with the real amplitudes
    assert same_modes.std() / same_modes.mean() > 0.28            # 0.30: the amplitude law matters
