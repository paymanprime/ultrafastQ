"""Convergence and stability tier; run with ``pytest -m convergence``."""

import numpy as np
import pytest

from ultrafastq.media import GasJet, TDSEAtom1D
from ultrafastq.nongaussian import conditioned_cat_state
from ultrafastq.semiclassical import plateau_knee
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

pytestmark = pytest.mark.convergence
W = wavelength_nm_to_omega_au(800.0)


def test_sfa_knee_converges_in_time_step():
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    knees = [plateau_knee(*(lambda r: (r["harmonics"], r["spectrum"]))(GasJet(0.5).response(E0, W, n_cycles=6, pts_per_cycle=p))) for p in (80, 160, 320)]
    assert abs(knees[2] - knees[1]) < abs(knees[1] - knees[0]) + 1.0 and abs(knees[2] - knees[1]) < 2.0


def test_tdse_ground_state_converges_in_grid():
    e = [TDSEAtom1D(x_max=100.0, n_x=n, dt=0.1).E0_bound for n in (512, 1024, 2048)]
    assert abs(e[2] - e[1]) < abs(e[1] - e[0]) + 1e-6 and abs(e[2] + 0.5) < 1e-3


def test_lcog_norm_stable_under_grid_and_origin():
    st = conditioned_cat_state(1.0, 1.4)["state"]
    norms = [np.trapezoid(np.trapezoid(st.wigner(np.linspace(-6, 8, n), np.linspace(-6, 6, n)), np.linspace(-6, 6, n), axis=1), np.linspace(-6, 8, n)) for n in (101, 201, 401)]
    assert abs(norms[2] - 1.0) < 1e-4 and abs(norms[2] - 1.0) <= abs(norms[0] - 1.0) + 1e-6


def test_sbe_2d_honeycomb_respects_inversion_on_every_grid():
    """On the reciprocal-lattice grid (the default of a two-dimensional medium) the filled band of graphene carries
    no current before the field arrives and the current is odd in the field, J[-E] = -J[E], on a coarse grid as on a
    fine one: by symmetry, not by convergence. The mass term breaks the identity. The second-harmonic window of the
    six-cycle pulse stays below 0.3 of the third on the 40 x 40 grid."""
    from ultrafastq.media import SBEMedium, gapped_graphene, harmonic_yields
    T = 2 * np.pi / 0.057
    t = np.linspace(0.0, 6 * T, 6 * 60, endpoint=False)
    E = 0.005 * np.sin(np.pi * t / (6 * T)) ** 2 * np.cos(0.057 * t)
    for n_k in (12, 24, 40):
        med = SBEMedium(gapped_graphene(m=0.0), n_k=n_k, T2=100.0, direction=(1.0, 0.0), dt_max=0.2)
        assert med.grid == "lattice"
        Jp, Jm = med.propagate(E, t)["current"], med.propagate(-E, t)["current"]
        scale = np.max(np.abs(Jp))
        assert abs(Jp[0]) < 1e-12 * scale and np.max(np.abs(Jp + Jm)) < 1e-9 * scale
    y = harmonic_yields(med.response(0.005, 0.057, n_cycles=6, pts_per_cycle=60), (2, 3))
    assert y[2] / y[3] < 0.3
    broken = SBEMedium(gapped_graphene(m=0.03), n_k=24, T2=100.0, direction=(1.0, 0.0), dt_max=0.2)
    Bp, Bm = broken.propagate(E, t)["current"], broken.propagate(-E, t)["current"]
    assert np.max(np.abs(Bp + Bm)) > 0.02 * np.max(np.abs(Bp))


def test_bicircular_selection_rule_floor_falls_with_pulse_length():
    """The classical forbidden-order floor is envelope leakage: it decreases
    with the flat-top length (a periodic field gives zero)."""
    from ultrafastq.applications import forbidden_harmonic_spectrum
    from ultrafastq.media import BicircularDriver, SBEMedium, gapped_graphene
    med = SBEMedium(gapped_graphene(m=0.0), n_k=18, T2=100.0, dt_max=0.25, grid="lattice")
    r = [forbidden_harmonic_spectrum(BicircularDriver(0.004, 0.004, 0.057), med, orders=(2, 3, 4), n_cycles=nc, pts_per_cycle=60)["forbidden_ratio"][3]["photon_counting"] for nc in (8, 12)]
    assert r[1] < r[0] and r[1] < 2e-3
