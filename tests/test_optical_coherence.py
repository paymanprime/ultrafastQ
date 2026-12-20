"""Stammer, Rivera-Dean & Lewenstein 2025: optical coherence of harmonic radiation."""
import numpy as np

from ultrafastq.qhhg import (
    SFPGSource,
    coherent_fraction,
    dipole_correlations,
    driven_two_level_dipole,
    first_order_coherence,
    g2_zero,
    g2_zero_tensor_product,
    harmonic_mode_operator,
    normally_ordered_moments,
    parity_contrast,
    spectrum_decomposition,
)


def _off():
    return SFPGSource(gap=8.0, amplitude=4.0, cycles=8.0, steps_per_cycle=120)


def _resonant():
    return SFPGSource(gap=1.0, amplitude=0.05, cycles=20.0, steps_per_cycle=60, envelope="ramped", ramp_cycles=3.0)


def test_split_and_sum_rule():
    c = dipole_correlations(_off())
    assert np.max(np.abs(c["equal_time_power"] - 1)) < 1e-9          # sigma_x^2 = 1
    assert np.max(np.abs(c["coherent_power"] + c["incoherent_power"] - 1)) < 1e-9
    assert np.allclose(c["G"], c["G"].conj().T, atol=1e-12)          # <d(t1)d(t2)>* = <d(t2)d(t1)>


def test_ordered_correlation_matches_the_pair_module():
    src = _off()
    c = dipole_correlations(src)
    G = c["G"]
    T = np.where(np.triu(np.ones_like(G, dtype=bool)), G.T, G) - np.outer(c["d_mean"], c["d_mean"])
    assert np.max(np.abs(T - driven_two_level_dipole(src.gap, src.field(), src.t)["C"])) < 1e-12


def test_coherent_part_is_semiclassical_and_keeps_parity():
    src = _off()
    eta = np.arange(1.0, 12.01, 0.05)
    sd = spectrum_decomposition(src, eta)
    semi = np.abs(src.harmonic_spectrum(eta)["x_omega"]) ** 2
    assert np.max(np.abs(sd["S_coh"] - semi)) / semi.max() < 1e-9
    assert parity_contrast(sd["S_coh"], eta, [3, 4, 5, 6, 7, 8, 9, 10]) > 1e3
    assert np.all(sd["S_inc"] > -1e-9) and np.all((sd["coherent_fraction"] >= 0) & (sd["coherent_fraction"] <= 1 + 1e-12))


def test_emitter_number_scalings():
    fr = [coherent_fraction(1.0, 40.0, n) for n in (1, 10, 1000, 10**6)]
    assert abs(fr[0] - 1 / 41) < 1e-12 and all(b > a for a, b in zip(fr, fr[1:])) and fr[-1] > 0.9999


def test_first_order_coherence_is_that_of_the_coherent_part():
    """|g1(tau)| of a harmonic from the two-time dipole correlation, between two windows of the field: one where the
    emission is coherent (an emitter far off resonance; a million emitters), below one where the coherent and the
    incoherent parts compete (a hundred weakly, resonantly driven emitters), one at equal times, never above one."""
    import pytest

    off, res = _off(), _resonant()
    T = 2 * np.pi / res.omega0
    g_off = first_order_coherence(off, 5)
    assert 0.0 < 1.0 - g_off < 1e-4
    g = {N: first_order_coherence(res, 1, tau=2 * T, n_emitters=N) for N in (1, 10, 100, 10**6)}
    assert 0.93 < g[1] < 0.97 and g[10] < 0.85 and g[100] < 0.85          # fluctuations lower the coherence
    assert 0.0 < 1.0 - g[10**6] < 1e-3                                   # the N^2 coherent part alone is coherent
    assert all(v <= 1.0 + 1e-12 for v in g.values())
    assert abs(first_order_coherence(res, 1, tau=0.0) - 1.0) < 1e-12
    assert first_order_coherence(res, 1, tau=2 * T) < first_order_coherence(res, 1, tau=T) < first_order_coherence(res, 1, tau=0.5 * T)
    with pytest.raises(ValueError, match="windows"):
        first_order_coherence(res, 1, tau=40 * T)


def test_resonant_single_emitter_is_incoherent_and_antibunched():
    res = _resonant()
    eta = np.arange(0.5, 6.01, 0.05)
    sd = spectrum_decomposition(res, eta)
    assert sd["coherent_fraction"][int(np.argmin(np.abs(eta - 1.0)))] < 0.1
    g1 = g2_zero(res, 1, 1)["g2_zero"]
    assert g1 < 0.5 and g2_zero(res, 3, 1)["g2_zero"] < 0.5
    assert abs(g2_zero(res, 1, 10**6)["g2_zero"] - 1) < 1e-3


def test_partition_expansion_matches_tensor_product():
    op = harmonic_mode_operator(_resonant(), 1)
    for n in (1, 2, 3):
        a = normally_ordered_moments(op["S"], op["psi0"], n)["g2_zero"]
        assert abs(a - g2_zero_tensor_product(op["S"], op["psi0"], n)) < 1e-9
