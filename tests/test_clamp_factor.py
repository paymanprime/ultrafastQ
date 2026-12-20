"""The clamp factor of the BSV cutoff extension: one saturation definition, one measure on both sides."""
import numpy as np

from ultrafastq.casestudies import clamp_factor


def test_clamp_factor_small():
    grid = np.geomspace(3e13, 1.5e15, 12)
    r = clamp_factor(n_samples=8, means_over_isat=(0.35, 0.7), grid_wcm2=grid, n_cycles=6)
    assert 1.5e14 < r["I_sat_wcm2"] < 6e14
    assert r["saturation_definition"] == "ground-state depletion"
    assert all(e["end"] > e["coherent_end"] for e in r["ensemble"])
    assert 1.0 < r["c"] < 2.0 and r["three_step_c"] > r["c"]


def test_clamp_factor_trajectory_level():
    grid = np.geomspace(3e13, 1.5e15, 10)
    r = clamp_factor(n_samples=8, n_modes=2, means_over_isat=(0.5,), grid_wcm2=grid, n_cycles=6, ensemble_level="trajectory",
                     rng_seed=1, ppc_headroom=1.5)
    assert r["ensemble_level"] == "trajectory" and r["rng_seed"] == 1
    e = r["ensemble"][0]
    assert 10 < e["end"] < 200 and 0 < e["ionization"] < 1       # a few Monte Carlo waveforms: a smoke test only


def test_clamp_flatness():
    from ultrafastq.casestudies import clamp_flatness
    flat = [{"mean_over_isat": x, "end": 70.0, "coherent_end": 30.0 + 20 * x} for x in (0.2, 0.35, 0.5, 0.7)]
    rising = [{"mean_over_isat": x, "end": 60.0 + 20 * x, "coherent_end": 30.0 + 20 * x} for x in (0.2, 0.35, 0.5, 0.7)]
    assert clamp_flatness(flat)["R"] == 0.0 and clamp_flatness(flat)["class"] == "clamped"
    assert abs(clamp_flatness(rising)["R"] - 1.0) < 1e-12 and clamp_flatness(rising)["class"] == "not clamped"


def test_sfa_cep_shifts_the_carrier_only():
    import numpy as np

    from ultrafastq.semiclassical.sfa import sfa_dipole_response
    a = sfa_dipole_response(0.05, 0.057, 0.5, n_cycles=4, pts_per_cycle=120, depletion=True)
    b = sfa_dipole_response(0.05, 0.057, 0.5, n_cycles=4, pts_per_cycle=120, depletion=True, cep=0.0)
    c = sfa_dipole_response(0.05, 0.057, 0.5, n_cycles=4, pts_per_cycle=120, depletion=True, cep=np.pi)
    assert np.allclose(a["spectrum"], b["spectrum"])
    # a sign flip of the field (CEP + pi) leaves the spectrum of an inversion-symmetric atom unchanged
    assert np.allclose(a["spectrum"], c["spectrum"], rtol=1e-6, atol=1e-12 * np.max(a["spectrum"]))


def test_trajectory_level_uses_the_medium_pulse_length():
    """Without n_cycles, one mode at the trajectory level equals the intensity level for a GasJet: the waveforms span
    the medium's own 8-cycle window (they spanned 10 cycles, cut at 8)."""
    import numpy as np

    from ultrafastq.drivers import BSVDriver
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import GasJet
    from ultrafastq.semiclassical.sfa import spectrum_cutoff
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    mean, w = 0.5 * 3.311e14, 0.057
    nc = (0.5 + 3.17 * intensity_wcm2_to_E0_au(mean) ** 2 / (4 * w**2)) / w
    ends = []
    for mode in ("intensity", "trajectory"):
        r = run_experiment(BSVDriver(1), GasJet(Ip=0.5, depletion=True, rate_model="adk"), intensity_wcm2_to_E0_au(mean), w,
                           n_samples=12, mode=mode, pts_per_cycle=300, rng=np.random.default_rng(0))
        ends.append(spectrum_cutoff(np.asarray(r["harmonics"]), np.asarray(r["spectrum"]), plateau_band=(11.0, nc)))
    assert abs(ends[0] - ends[1]) < 0.05
