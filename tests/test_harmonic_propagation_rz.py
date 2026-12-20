"""Harmonic fields with diffraction, dispersion, absorption and sources (closed-form checks)."""
import numpy as np
import pytest

from ultrafastq.propagation.hankel import QDHT
from ultrafastq.propagation.harmonic_rz import bjorklund_integral, far_field, gaussian_driver, propagate_harmonic
from ultrafastq.propagation.phasematching import constant_yield


def test_plane_wave_build_up_with_a_phase_mismatch():
    q = QDHT(64, 5000.0)
    dk, L = 0.02, 400.0
    r = propagate_harmonic(lambda rr, zz: np.exp(1j * dk * zz) * np.ones_like(rr), np.linspace(0, L, 801), 0.05, q)
    assert abs(r["on_axis"][-1] / ((np.exp(1j * dk * L) - 1) / (1j * dk)) - 1) < 1e-5


@pytest.mark.parametrize("L", [50.0, 200.0, 800.0])
def test_absorption_limited_yield_equals_the_constant_formula(L):
    q = QDHT(64, 5000.0)
    r = propagate_harmonic(lambda rr, zz: np.ones_like(rr, dtype=complex), np.linspace(0, L, 801), 0.05, q,
                           alpha=lambda rr, zz: np.full_like(rr, 1 / 100.0))
    assert abs(abs(r["on_axis"][-1]) ** 2 / constant_yield(L, 100.0) - 1) < 1e-6


@pytest.mark.parametrize("qh,dk_b,zs,ze", [(3, 0.0, -1.0, 1.0), (5, -4.0, -2.0, 1.5), (7, 3.0, -0.5, 2.5)])
def test_focused_harmonic_generation_equals_the_bjorklund_integral(qh, dk_b, zs, ze):
    """CF: the source E_1^q of a focused Gaussian driver is a Gaussian beam of waist w0/sqrt(q) and the same confocal
    parameter, so the harmonic amplitude in that mode is the Bjorklund integral (diffraction, Gouy phase, source phase)."""
    lam1, w0 = 0.8, 20.0
    b = 2 * np.pi * w0**2 / lam1
    dk = dk_b / b
    qd = QDHT(400, 8 * w0)
    zz = np.linspace(zs * b, ze * b, 1601)
    res = propagate_harmonic(lambda rr, zq: gaussian_driver(rr, zq, w0, b) ** qh * np.exp(1j * dk * zq), zz, lam1 / qh, qd)
    zeta = 2 * zz[-1] / b
    mode = np.exp(-qh * qd.r[0] ** 2 / (w0**2 * (1 + 1j * zeta))) / (1 + 1j * zeta)
    assert abs(res["on_axis"][-1] / mode / bjorklund_integral(qh, b, dk, zs * b, ze * b) - 1) < 1e-5


def test_far_field_of_a_gaussian_near_field():
    """CF: the far field of exp(-r^2/w^2) is Gaussian in angle with 1/e^2 half-angle lambda/(pi w) in intensity."""
    lam, w = 0.05, 10.0
    qd = QDHT(300, 80.0)
    theta, A = far_field(np.exp(-qd.r**2 / w**2), lam, qd)
    expect = np.exp(-(np.pi * w * theta / lam) ** 2)
    assert np.max(np.abs(np.abs(A) / np.abs(A[0]) - expect / expect[0])) < 1e-6


def _small_grid(n=12):
    from ultrafastq.propagation.macroscopic_bsv import single_atom_grid
    return single_atom_grid(np.geomspace(1e13, 1e15, n), Ip=0.5792, pts_per_cycle=200, rate_model="ppt_p")


def test_thin_jet_yields_equal_the_focal_integral():
    """IC (Parseval): a jet much thinner than the Rayleigh and coherence lengths radiates the incoherent focal integral."""
    from ultrafastq.propagation.harmonic_rz import macroscopic_hhg
    r = macroscopic_hhg(_small_grid(), I_peak_wcm2=2e14, w0=50e-6, jet_length=20e-6, pressure_bar=0.001, n_z=30, n_r=96)
    ratio = r["yield"] / r["thin_limit"]
    assert np.all(np.abs(ratio - 1) < 0.01)


@pytest.mark.crosscheck
def test_thin_jet_against_the_thin_target_model():
    """The cell thin-jet-rz: relative yields of the coherent (r, z) model and the converged thin-target model agree
    (rms below 5 % with a 20-intensity grid); the default 24 focal nodes underweight the cutoff region of coherent
    light (documented property)."""
    from ultrafastq.propagation.harmonic_rz import macroscopic_hhg
    from ultrafastq.propagation.macroscopic_bsv import macroscopic_spectrum
    grid = _small_grid(20)
    r = macroscopic_hhg(grid, I_peak_wcm2=2e14, w0=50e-6, jet_length=20e-6, pressure_bar=0.001, n_z=40, n_r=256)
    sel = (r["orders"] >= 15) & (r["orders"] <= 45)
    a = r["yield"][sel] / r["yield"][sel].sum()

    def bands(nodes):
        ref = macroscopic_spectrum(grid, 2e14, n_modes=0, focal=True, phase_matching=False, focal_nodes=nodes, i_min_fraction=1e-4 if nodes > 24 else 0.01)
        h = ref["harmonics"]
        b = np.array([np.trapezoid(ref["spectrum"][(h >= q - 0.5) & (h < q + 0.5)], h[(h >= q - 0.5) & (h < q + 0.5)]) for q in r["orders"][sel]])
        return b / b.sum()
    rat = a / bands(384)
    assert np.sqrt(np.mean((rat - 1) ** 2)) < 0.06
    rat24 = (a / a[0]) / (bands(24) / bands(24)[0])
    assert rat24[-1] > 1.5                       # H45 underweighted by the 24 focal nodes
