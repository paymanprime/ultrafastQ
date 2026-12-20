"""Time ordering in high-gain PDC: the Magnus correction, the ordering
switch and the gain-induced group delay."""

import numpy as np

from ultrafastq.bsv_source import (
    gain_dependent_modes,
    gain_induced_group_delay,
    gaussian_jsa,
    high_gain_pdc,
    magnus_correction,
    time_ordering_report,
)

OM = np.linspace(-4, 4, 36)


def _z_independent():
    g = np.exp(-OM**2 / 2)
    S = np.outer(g, g) / np.linalg.norm(np.outer(g, g))

    def F(z):
        return S.astype(complex)
    F.grid = OM
    return F


def test_commuting_generators_give_no_correction():
    F = _z_independent()
    m = magnus_correction(F, 3.0, n_z=24)
    assert m["norm_omega2"] < 1e-12 and m["magnus_ratio"] < 1e-12 and m["ordering_negligible"]
    r = time_ordering_report(F, 3.0, n_z=24)
    assert abs(r["photon_ratio"] - 1) < 1e-9 and r["error_first_order"] < 1e-12
    a = high_gain_pdc(F, 3.0, n_z=24, time_ordering=True)
    b = high_gain_pdc(F, 3.0, n_z=24, time_ordering=False)
    assert np.isclose(a["photons"], b["photons"], rtol=1e-9) and a["time_ordering"] and not b["time_ordering"]
    assert abs(gain_induced_group_delay(F, 6.0, n_z=24)["dominant_delay"]) < 1e-9


def test_magnus_ratio_is_linear_in_gain_and_flags_validity():
    F = gaussian_jsa(OM, pump_width=1.0, gvm=3.0)
    ratios = np.array([magnus_correction(F, g, n_z=24)["magnus_ratio"] / g for g in (0.5, 1.0, 4.0)])
    assert np.allclose(ratios, ratios[0], rtol=1e-8)                       # Ω₁ ∝ Γ, Ω₂ ∝ Γ²
    assert magnus_correction(F, 0.1, n_z=24)["ordering_negligible"]
    assert not magnus_correction(F, 4.0, n_z=24)["ordering_negligible"]


def test_second_order_improves_in_the_convergent_regime():
    F = gaussian_jsa(OM, pump_width=1.0, gvm=3.0)
    # a low, a moderate and a high gain on this grid
    for gain in (0.17, 0.7):
        r = time_ordering_report(F, gain, n_z=24)
        assert r["error_magnus2"] < 0.5 * r["error_first_order"]
        assert r["photon_ratio"] < 1.0                                     # neglecting ordering underestimates the gain
    strong = time_ordering_report(F, 2.1, n_z=24)
    assert strong["magnus_ratio"] > 0.5 and strong["photons_unordered"] < strong["photons_time_ordered"]


def test_group_delay_grows_with_gain_and_needs_ordering():
    F = gaussian_jsa(OM, pump_width=1.0, gvm=3.0)
    d = [abs(gain_induced_group_delay(F, g, n_z=24)["dominant_delay"]) for g in (0.5, 2.0, 6.0)]
    assert d[0] < d[1] < d[2]
    assert abs(gain_induced_group_delay(F, 6.0, n_z=24, time_ordering=False)["dominant_delay"]) < 1e-6
    o = gain_dependent_modes(F, 6.0, n_z=24, time_ordering=False)
    assert not o["time_ordering"] and o["bogoliubov_residual"] < 1e-10


def test_oracle_certifies_the_squeezing_coefficient_and_its_range():
    """The binding comparison of the emitter-mode oracle is the squeezing
    coefficient |M| - n = 1/2 - V_min, a small difference of two agreeing
    moments; it is reproduced at the per-cent level where the emitted photon
    number is small, and every deviation grows with that photon number."""
    import numpy as np
    import pytest
    pytest.importorskip("qutip")
    from ultrafastq.benchmarks import kernel_route_validity_scan, two_level_emission_fock_oracle
    from ultrafastq.gaussian_multimode import joint_harmonic_state_from_kernel
    from ultrafastq.gaussian_multimode.harmonics import _complex_moments

    o = two_level_emission_fock_oracle(g=0.0025, pts_per_cycle=120)
    assert np.isclose(o["squeezing_coefficient"], abs(o["M"]) - o["N"])
    assert np.isclose(o["min_variance"], 0.5 - o["squeezing_coefficient"])
    assert o["truncation_mass"] < 1e-12 and abs(o["norm_defect"]) < 1e-9     # a real diagnostic, not the norm
    st = joint_harmonic_state_from_kernel(o["d_mean"], o["kernel"], o["t"], [o["omega_c"]], coupling=0.0025)
    _, m, s_ = _complex_moments(st)
    sq = float(abs(s_[0, 0]) - np.real(m[0, 0]))
    assert abs(sq - o["squeezing_coefficient"]) / o["squeezing_coefficient"] < 0.02
    assert abs(sq / o["squeezing_coefficient"] - 1.0) > abs(abs(s_[0, 0]) / abs(o["M"]) - 1.0)   # magnified by |M|/(|M|-n)

    scan = kernel_route_validity_scan(couplings=(0.0025, 0.01), pts_per_cycle=120)
    small, large = scan["rows"]
    assert large["n_emitted"] > 10 * small["n_emitted"]
    for key in ("d_alpha", "d_normal", "d_pair", "d_squeezing"):
        assert large[key] > 5 * small[key]                                   # linear in the emitted photon number
    assert small["d_squeezing"] < 0.05 <= large["d_squeezing"]
    assert np.isclose(scan["n_emitted_for_5pc_squeezing"], small["n_emitted"])
