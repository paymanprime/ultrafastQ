"""The molecular and uncertainty engines: the uniform sum at
the folds of the quantum orbits, the (r, z, t) level's exact source reading and its sources from response tables, the
QED model's absorber of fixed strength per unit time, and the records that read docs/engine_numbers_molecules_uq.py's
numbers."""
import math

import numpy as np
import pytest
from scipy.special import airy


def test_uniform_pair_formula_on_the_real_axis():
    """semiclassical.saddles._pair_formula with two real saddles (zeta > 0) is 2 pi Ai(-zeta) for the Airy normal form
    at every zeta, including zeta >~ 3, where -zeta of a real zeta carried -0.0 and the scale's phase went wrong."""
    from ultrafastq.semiclassical.saddles import _pair_formula
    for z in (0.05, 0.5, 2.0, 3.5, 8.0, 30.0):
        x = (2.0 / 3.0) * z**1.5
        g = math.sqrt(math.pi / math.sqrt(z))
        val = _pair_formula(g * np.exp(0.25j * math.pi), g * np.exp(-0.25j * math.pi), -x + 0j, x + 0j, complex(z), complex(z) ** 0.25)
        assert abs(val - 2 * math.pi * airy(-z)[0]) <= 1e-10 * max(1.0, abs(2 * math.pi * airy(-z)[0]))


def test_uniform_caustic_sum_pairs_only_a_fold():
    """strong_field.orbits.uniform_caustic_sum: an Airy pair of one target is summed uniformly; the same pair with its
    Maslov indices the wrong way round keeps the stationary-phase sum."""
    from ultrafastq.benchmarks.records_orbits_sources import _airy_pair
    from ultrafastq.strong_field.orbits import uniform_caustic_sum
    for z in (0.01, 1.0, 10.0):
        u = uniform_caustic_sum(_airy_pair(z), 1, {0: (1.0, 0.1)})
        assert u["n_pairs"] == 1 and abs(complex(u["M"][0]) - 2 * math.pi * airy(-z)[0]) <= 1e-10
    rev = _airy_pair(1.0)
    rev["nu"] = np.array([1, 0])
    u = uniform_caustic_sum(rev, 1, {0: (1.0, 0.1)})
    assert not u["pairs"][0]["maslov_order"] and complex(u["M"][0]) == complex(rev["amplitude"].sum())


JET = dict(I_peak_wcm2=2e14, w0=30e-6, jet_length=20e-6, pressure_bar=0.001, driver="gaussian", n_r=4, n_z=1, n_t=65, pts_per_cycle=60)


def test_rzt_exact_and_interpolated_readings():
    """propagation.rzt: the exact reading (the default) is the windowed coefficient at q omega0; the interpolated reading
    of the FFT samples loses amplitude between them, order by order."""
    from ultrafastq.propagation.rzt import macroscopic_hhg_rzt
    q = np.array([11, 13, 15, 17])
    ex = macroscopic_hhg_rzt(**JET, orders=q)
    old = macroscopic_hhg_rzt(**JET, orders=q, source_read="interp")
    assert ex["source_read"] == "exact" and old["source_read"] == "interp" and ex["n_sfa_runs"] == old["n_sfa_runs"] > 0
    ratio = old["yield"] / ex["yield"]
    assert ratio.min() < 0.5 and np.all(ratio < 1.2)                 # the interpolated reading loses much of the yield at some orders
    assert np.all(np.abs(ex["yield"] / ex["thin_limit"] - 1) < 0.02)     # the thin jet still radiates its focal integral
    with pytest.raises(ValueError):
        macroscopic_hhg_rzt(**JET, orders=q, source_read="fft")


def test_rzt_sources_from_a_response_table():
    """sources="table": a table of the jet's own driver (short trajectories, as docs/engine_numbers_molecules_uq.py builds it) gives
    the direct sources' yields within the interpolation of a coarse table (9 intensities x 8 phases: 2 %); a jet above
    the table's top is refused; the error estimate moves the yields. With both trajectories the dipole phase of the long
    ones turns too fast in intensity for a table this coarse (up to 40 % at H17)."""
    from ultrafastq.media.response_table import ResponseTable, interpolation_error
    from ultrafastq.propagation.rzt import gaussian_table_response, macroscopic_hhg_rzt
    q = np.array([15, 17, 19])
    resp = gaussian_table_response(pts_per_cycle=60, n_t=65, trajectories="short")
    tab = ResponseTable.build(resp, np.geomspace(5e12, 2e14, 9), ceps=np.arange(8) * np.pi / 4, wavelengths=(800.0,), orders=q)
    err = interpolation_error(tab)
    direct = macroscopic_hhg_rzt(**JET, orders=q, trajectories="short")
    t = macroscopic_hhg_rzt(**JET, orders=q, sources="table", table=tab, table_error=err, trajectories="short")
    assert t["sources_from"] == "table" and t["n_sfa_runs"] == 0 and t["n_table_points"] > 0
    assert np.all(np.abs(t["yield"] / direct["yield"] - 1) < 0.05)
    assert np.all(t["yield_error"] > 0)
    with pytest.raises(ValueError, match="above the table"):
        macroscopic_hhg_rzt(**dict(JET, I_peak_wcm2=4e14), orders=q, sources="table", table=tab)
    with pytest.raises(ValueError, match="needs a ResponseTable"):
        macroscopic_hhg_rzt(**JET, orders=q, sources="table")


def test_the_absorber_of_fixed_strength_per_unit_time():
    """qedhhg.ModelAtom.absorber_step: the mask raised to dt / absorber_step at every step, equal to the per-step mask
    at dt = absorber_step. With the per-step mask (the default) half the step doubles the absorption and the
    semiclassical amplitudes do not converge in the step at the library's 1 %; with the fixed absorber they do."""
    import ultrafastq.qedhhg as Q
    from ultrafastq.qo_core.adapters import _ft_amplitudes
    g = Q.ElectronGrid(length=60.0, spacing=0.4)
    per_step, fixed = Q.ModelAtom(g, coupling=0.015), Q.ModelAtom(g, coupling=0.015, absorber_step=0.05)
    assert np.array_equal(per_step.step_mask(0.025), per_step.mask()) and np.array_equal(fixed.step_mask(0.05), fixed.mask())
    assert np.allclose(fixed.step_mask(0.025) ** 2, fixed.mask(), rtol=1e-13, atol=0)
    change = {}
    for name, ast in (("per_step", None), ("fixed", 0.05)):
        amps = []
        for dt in (0.05, 0.025):
            qed = Q.SingleModeQED(Q.ModelAtom(g, coupling=0.015, absorber_step=ast), alpha0=14.0, cycles=2.0, dt=dt)
            r = qed.semiclassical_dipole()
            amps.append(np.asarray(_ft_amplitudes(np.asarray(r["t"]), np.asarray(r["dipole"]), qed.omega, [3, 5, 7, 9], 1.0)))
        change[name] = np.abs(amps[1] - amps[0]) / np.abs(amps[1])
    assert change["per_step"].max() > 0.01 and change["fixed"].max() < 0.005
    assert change["per_step"].max() > 4 * change["fixed"].max()


def test_the_orbit_and_source_records_read_their_numbers():
    """The records that read docs/engine_numbers_molecules_uq.py's outputs: the full-tail reference reproduces the
    cluster's run, cell coulomb-orbits-sfa-identity stays at 0.230 with the uniform sum, and the table sources meet 5 % at every order
    with 32 phases."""
    from ultrafastq.benchmarks.records_orbits_sources import _caustics_validator, _routes_validator, _tables_validator
    r = {x.check: x for x in _caustics_validator() + _tables_validator()}
    assert r["uniform_sum_is_the_airy_integral"].passed and r["full_tail_reference_reproduces_the_cluster"].passed
    assert r["full_tail_reference_reproduces_the_cluster"].computed < 1e-9
    c6 = r["quantum_orbits_against_the_full_tail_3d_uniform"]
    assert not c6.passed and c6.computed == pytest.approx(0.230, abs=0.001)
    tb = r["table_sources_meet_the_direct_sources"]
    assert tb.passed and tb.computed < 0.01 and "with 16 phases" in tb.detail and "H15-H41" in tb.detail
    assert r["exact_source_reading_documented"].passed and r["exact_source_reading_documented"].computed < 0.01
    for x in _routes_validator():
        assert x.benchmark == "expansion_routes_fixed_field" and np.isfinite(x.computed)
