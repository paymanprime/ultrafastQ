"""Single-shot saturation with validity, and the solid clamp."""
import math

import numpy as np
import pytest

from ultrafastq.solids.clamp import breakdown_field
from ultrafastq.solids.materials import material
from ultrafastq.solids.saturation import (
    critical_fraction,
    effective_mass,
    kp_transverse_lines,
    population_estimate,
    single_shot_validity,
    solid_harmonic_end,
)
from ultrafastq.solids.sbe_bands import sbe_band_basis
from ultrafastq.theory.bloch_quantum_optics import (
    bloch_lines,
    transverse_gap_offsets,
    transverse_gap_quadrature,
    zno_bands,
)

W = 45.56335 / 3250.0
VPA = 1 / 51.422067


def test_breakdown_criterion():
    """n_c is the density at which the plasma frequency of carriers of mass m* equals the driver's, eps0 m* omega^2 / e^2
    in SI units, and the critical fraction is n_c over the two valence electrons of the wurtzite cell."""
    from scipy import constants as c
    zno = material("ZnO:Gamma-M")
    m = effective_mass(zno.band_model)
    assert 0.18 < m < 0.3                                                             # measured 0.24-0.28 m_e
    cf = critical_fraction(zno, W)
    assert abs(cf["wavelength_um"] - 3.25) < 1e-3
    omega_si = 2 * np.pi * c.c / (cf["wavelength_um"] * 1e-6)
    n_c_si = c.epsilon_0 * m * c.m_e * omega_si**2 / c.e**2 * 1e-6                     # m^-3 -> cm^-3
    assert abs(cf["critical_density_cm3"] / n_c_si - 1) < 1e-6
    cell_cm3 = np.sqrt(3) / 2 * 3.250**2 * 5.207 * 1e-24                              # wurtzite: (sqrt3/2) a^2 c
    assert abs(zno.meta["cell_volume_A3"] * 1e-24 / cell_cm3 - 1) < 1e-3
    assert abs(cf["fraction"] / (n_c_si * cell_cm3 / 2.0) - 1) < 1e-3
    with pytest.raises(ValueError):
        critical_fraction(material("rice-mele"), W)                                     # no cell data, no criterion


def test_the_transverse_grid_holds_every_momentum_of_the_zone_once():
    """The periodic grid counts the zone edge once, so its plain mean is the zone average: for cosine bands the mean
    gap offset is the sum of the offsets' cosine amplitudes, exactly, on any grid of two or more points."""
    tr = (zno_bands("y"), zno_bands("z"))
    exact = sum(-sum(cc - cv for cc, cv in zip(b.alpha_c[1:], b.alpha_v[1:])) for b in tr)      # <gap(k) - gap(0)> over the zone
    for n in (2, 3, 4, 5, 16):
        off = transverse_gap_offsets(tr, n)
        assert off.size == n * n and off.min() >= -1e-15 and abs(off.mean() - exact) < 1e-12
        assert np.sum(np.isclose(off, 0.0, atol=1e-14)) == 1                            # the line through Gamma, once
    off = transverse_gap_offsets(tr, 4)
    assert np.sum(np.isclose(off, off.max())) == 1                                      # the zone corner, once
    closed = transverse_gap_offsets(tr, 5, endpoint=True)                               # both edges: the corner four times
    assert np.sum(np.isclose(closed, closed.max())) == 4 and abs(closed.mean() / exact - 1.2) < 1e-12
    assert np.array_equal(transverse_gap_offsets(tr, 0), np.zeros(1))


def test_the_offset_quadrature_is_exact_for_a_linear_dependence_and_converges_quadratically():
    tr = (zno_bands("y"), zno_bands("z"))
    grid = transverse_gap_offsets(tr, 64)
    errs = []
    for n_lines in (8, 16, 32):
        off, wts = transverse_gap_quadrature(tr, 64, n_lines)
        assert off.size <= n_lines and abs(wts.sum() - 1) < 1e-14 and np.all(np.diff(off) > 0)
        assert abs(wts @ off - grid.mean()) < 1e-14                                     # exact for a linear function
        errs.append(abs(wts @ np.exp(-off / 0.05) - np.mean(np.exp(-grid / 0.05))))
    assert errs[1] < 0.35 * errs[0] and errs[2] < 0.35 * errs[1]                        # second order in the class width
    off, wts = transverse_gap_quadrature(tr, 64, 4096)                                  # classes of 1e-4 hartree
    assert abs(wts @ np.exp(-off / 0.05) - np.mean(np.exp(-grid / 0.05))) < 1e-7


def test_the_batched_lines_are_the_band_basis_equations():
    """bloch_lines propagates every line as sbe_band_basis propagates the band model of that line."""
    zno = material("ZnO:Gamma-M")
    T = 4 * 2 * np.pi / W
    t = np.linspace(0.0, T, 4 * 200 + 1)

    def f(tt):
        return 0.3 * VPA * np.sin(np.pi * np.asarray(tt) / T) ** 2 * np.cos(W * np.asarray(tt))
    lines = kp_transverse_lines(zno, 8, 3)
    off, wts = transverse_gap_quadrature((zno_bands("y"), zno_bands("z")), 8, 3)
    assert [w for _, w in lines] == pytest.approx(list(wts))
    E = f(t)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * (t[1] - t[0]))])
    b = bloch_lines(zno_bands("x"), t, E, A, offsets=off, weights=wts, t2=None, n_k=48)
    ref = [sbe_band_basis(bm, f, t, n_k=48, T2=None)["excited_fraction"] for bm, _ in lines]
    assert np.allclose(b["line_excited_fraction"], ref, rtol=1e-4, atol=0)
    assert b["excited_fraction"] == pytest.approx(float(wts @ np.asarray(ref)), rel=1e-4)


def test_the_zone_averaged_density_is_converged_in_the_transverse_sampling():
    """At 0.31 V/A the default quadrature (256 lines from 256 x 256 momenta) and the doubled one agree within 0.5 %;
    the closed 5 x 5 grid with equal weights, which counts the zone edge twice, is 30 % above them."""
    zno = material("ZnO:Gamma-M")
    fc = critical_fraction(zno, W)["fraction"]
    default = population_estimate(zno, W, 0.31 * VPA) / fc
    fine = population_estimate(zno, W, 0.31 * VPA, n_points=512, n_lines=512) / fc
    assert abs(default / fine - 1) < 5e-3 and 0.9 < default < 1.0
    T = 8 * 2 * np.pi / W
    t = np.linspace(0.0, T, 1601)
    E = 0.31 * VPA * np.sin(np.pi * t / T) ** 2 * np.cos(W * t)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * (t[1] - t[0]))])
    closed = transverse_gap_offsets((zno_bands("y"), zno_bands("z")), 5, endpoint=True)
    coarse = bloch_lines(zno_bands("x"), t, E, A, offsets=closed, n_k=96)["excited_fraction"] / fc
    assert coarse / fine > 1.2
    lines = kp_transverse_lines(zno, 5, endpoint=True)                                  # the grid of the stored runs
    assert len(lines) == 25 and all(w == pytest.approx(0.04) for _, w in lines)


def test_the_critical_density_fields_of_zno():
    """The field of n_c along Gamma-M is 0.311 V/A (bisection in a bracket around it), and the densities at 0.378 and
    0.480 V/A are 3 n_c and 10 n_c: the values of the converged zone average."""
    zno = material("ZnO:Gamma-M")
    fc = critical_fraction(zno, W)["fraction"]
    F = breakdown_field(zno, W, lo_vpa=0.305, hi_vpa=0.318, iters=5) / VPA
    assert abs(F - 0.3113) < 1.5e-3
    assert abs(population_estimate(zno, W, 0.3780 * VPA) / fc / 3 - 1) < 0.02
    assert abs(population_estimate(zno, W, 0.4803 * VPA) / fc / 10 - 1) < 0.02
    assert single_shot_validity(zno, W, 0.291 * VPA)["verdict"] == "marginal"           # 0.69 n_c


def test_end_measure_and_a_valid_shot():
    q = np.arange(1, 40, 2, dtype=float)
    I = np.where(q < 9, 10.0 ** (-(q - 1)), np.where(q <= 25, 1e-6, 1e-6 * 10.0 ** (-(q - 25) / 2)))
    e = solid_harmonic_end(q, I, 8.7)
    assert abs(e - 30.0) < 1e-9                                                       # 2.5 decades below the plateau, interpolated
    assert math.isnan(solid_harmonic_end(q, I, 50.0))
    v = single_shot_validity(material("ZnO:Gamma-M"), W, 0.05 * VPA, n_cycles=4, n_points=3)
    assert v["verdict"] == "valid" and v["ratio_to_critical"] < 0.1
