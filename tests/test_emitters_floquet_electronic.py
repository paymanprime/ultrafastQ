"""Emitter-emitter correlations, the Floquet ladder behind noninteger
harmonics, and electronic sensing of vacuum fluctuations."""

import numpy as np
import pytest

from ultrafastq.measure import (
    added_noise_cancellation,
    environment_spectral_density,
    junction_shot_noise,
    vacuum_third_cumulant,
)
from ultrafastq.propagation import n_emitter_scaling
from ultrafastq.theory import (
    HubbardHHG,
    correlated_emitter_g2,
    emitter_number_scan,
    floquet_quasienergies,
    interruption_scan,
    noninteger_offsets,
    noninteger_peaks,
)


def test_correlated_emitters_interpolate_between_the_two_limits():
    for N in (1, 10, 1000):
        assert np.isclose(correlated_emitter_g2(3.0, N, 0.0)["g2"],
                          n_emitter_scaling(1.0 + 0j, 1.0, 3.0, N)["g2"], atol=1e-12)
        assert np.isclose(correlated_emitter_g2(3.0, N, 1.0)["g2"], 3.0, atol=1e-12)
    mid = correlated_emitter_g2(3.0, 100, 0.5)
    assert 1.02 < mid["g2"] < 3.0 and mid["nonclassical_retained"] and not mid["undiluted"]
    sc = emitter_number_scan(3.0, (1, 10, 100), correlation=0.0)
    assert np.allclose(sc["g2"], sc["coherence_law"])
    with pytest.raises(ValueError):
        correlated_emitter_g2(3.0, 0)
    with pytest.raises(ValueError):
        correlated_emitter_g2(3.0, 10, 1.5)


def test_interruption_time_controls_the_statistics():
    sc = interruption_scan(3.0, 100, (0.1, 0.5, 2.0, 5.0), tau=1.0)
    assert sc["monotone"] and sc["g2"][0] < sc["g2"][-1]
    assert sc["g2_independent"] < sc["g2"][0] and sc["g2"][-1] < sc["g2_fully_correlated"]


def test_floquet_zero_field_identity_and_peak_classifier():
    w = 0.02
    m = HubbardHHG(L=3, t0=0.026, U=0.26)
    fq = floquet_quasienergies(m, 0.0, w, n_steps=60)
    static = np.sort(np.mod(np.linalg.eigvalsh(m._hamiltonian(0.0).toarray()) + w / 2, w) - w / 2)
    assert np.max(np.abs(np.sort(fq["quasienergies"]) - static)) < 1e-12
    assert fq["unitarity_residual"] < 1e-10
    h = np.linspace(0.0, 10.0, 400)
    sp = np.exp(-((h - 3.0) / 0.05) ** 2) + 0.5 * np.exp(-((h - 5.4) / 0.05) ** 2) + 1e-6
    pk = noninteger_peaks(h, sp)
    assert pk["n_noninteger"] == 1 and np.isclose(pk["noninteger_peaks"][0], 5.4, atol=0.05)
    assert np.isclose(pk["integer_peaks"][0], 3.0, atol=0.05) and 0.0 < pk["noninteger_weight"] < 1.0
    # the driven state on the Floquet states of its half-filled sector: three populated states at E0 = 0.008, one
    # without a field, one without interaction on a closed shell, and one at half that field
    off = noninteger_offsets(m, 0.008, w, n_keep=5, n_steps=60)
    assert off["has_noninteger"] and off["unitarity_residual"] < 1e-10 and off["n_particles"] == 3 and off["dimension"] == 20
    assert len(off["populations"]) == 3 and off["populations"][0] > 0.99 and abs(off["population_retained"] - 1.0) < 1e-9
    assert 1e-3 < off["strongest_noninteger_weight"] < 3e-3
    assert not noninteger_offsets(m, 0.0, w, n_keep=5, n_steps=60)["has_noninteger"]
    assert not noninteger_offsets(HubbardHHG(L=2, t0=0.026, U=0.0), 0.008, w, n_keep=5, n_steps=60)["has_noninteger"]
    weak = noninteger_offsets(m, 0.004, w, n_keep=5, n_steps=60)
    assert not weak["has_noninteger"] and weak["populations"][0] > 0.999
    with pytest.raises(ValueError):
        noninteger_peaks(np.arange(2.0), np.arange(2.0))


def test_junction_and_environment_closed_forms():
    j = junction_shot_noise(0.0, 0.1)
    assert np.isclose(j["S2"], j["johnson_limit"], rtol=1e-12)          # Johnson-Nyquist at zero bias
    j2 = junction_shot_noise(1e-3, 0.0)
    assert np.isclose(j2["S2"], j2["shot_limit"], rtol=1e-12)           # full shot noise at zero temperature
    e0 = environment_spectral_density(6e9, 0.0)
    assert e0["thermal_part"] == 0.0 and e0["vacuum_part"] > 0 and e0["vacuum_dominated"]
    hot = environment_spectral_density(6e9, 4.0)
    assert hot["thermal_part"] > hot["vacuum_part"] and hot["n_thermal"] > 1.0


def test_third_cumulant_is_vacuum_dominated_and_immune_to_added_noise():
    t = vacuum_third_cumulant(1e-3, 0.02, 6e9)
    assert t["vacuum_fraction"] > 0.9 and abs(t["S3"]) > 0
    warm = vacuum_third_cumulant(1e-3, 4.0, 6e9)
    assert warm["vacuum_fraction"] < t["vacuum_fraction"]               # thermal takes over
    rng = np.random.default_rng(0)
    x = rng.exponential(1.0, 200000) - 1.0
    c = added_noise_cancellation(x, rng.normal(0.0, 3.0, 200000))
    assert abs(c["third_cumulant_shift"]) / abs(c["third_cumulant_source"]) < 0.15
    assert c["variance_total"] > 5 * c["variance_source"]               # the variance is destroyed, the cumulant is not
