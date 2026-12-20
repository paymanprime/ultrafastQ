"""Haldane and Kane-Mele models, ribbons with explicit edges, the Hall response (TKNN)."""
import numpy as np
import pytest

from ultrafastq.solids import TightBinding, sbe_velocity_gauge
from ultrafastq.solids.topological_models import edge_crossings, haldane, kane_mele, ribbon, spin_chern_number
from ultrafastq.solids.topology import chern_number, qi_wu_zhang


def test_invariants():
    for phi, M, C in ((np.pi / 2, 0.3, -1), (-np.pi / 2, 0.3, 1), (np.pi / 2, 0.8, 0), (np.pi / 3, 0.4, -1), (np.pi / 3, 0.5, 0)):
        assert abs(chern_number(haldane(1.0, 0.1, phi, M), n_k=24, bands=[0]) - C) < 1e-6      # |M| < 3 sqrt3 t2 |sin phi|
    assert abs(abs(spin_chern_number(1.0, 0.06, 0.1, n_k=24)) - 1) < 1e-6 and abs(spin_chern_number(1.0, 0.06, 0.4, n_k=24)) < 1e-6
    assert abs(chern_number(kane_mele(1.0, 0.06, 0.1), n_k=24, bands=[0, 1])) < 1e-6           # time-reversal symmetric


def _other_order(model):
    """The same crystal with its two lattice vectors listed in the other order."""
    hop = {(n[1], n[0]): t for n, t in model.hoppings.items()}
    return TightBinding(hop, model.lattice[::-1].copy(), positions=model.positions, name=model.name)


def _hall_number(model, n_k):
    """j_y / E_x of the filled lower band in units of A_cell / 2 pi, from the velocity-gauge SBE at a low frequency."""
    w, E0 = 0.02, 1e-4
    T = 2 * 2 * np.pi / w

    def f(t):
        return E0 * np.sin(np.pi * np.asarray(t) / T) ** 2 * np.cos(w * np.asarray(t))
    r = sbe_velocity_gauge(model, f, np.linspace(0, T, 3001), direction=[1.0, 0.0], n_k=n_k, record_every=4)
    jy, Ex = r["current_vector"][:, 1], f(r["t"])
    m = np.abs(Ex) > 0.5 * E0
    return float(np.sum(jy[m] * Ex[m]) / np.sum(Ex[m] ** 2) * 2 * np.pi / abs(np.linalg.det(model.lattice)))


def test_the_chern_number_is_the_cartesian_curvature_integral_for_either_order_of_the_lattice_vectors():
    """C = (1/2 pi) int Omega d^2k with A = i <u|grad u>: -1 for Haldane at phi = +pi/2 and for Qi-Wu-Zhang at m = +1,
    whichever lattice vector is listed first (the honeycomb vectors of ``haldane`` are left-handed, the square ones of
    ``qi_wu_zhang`` right-handed)."""
    cases = ((haldane(1.0, 0.1, np.pi / 2, 0.3), -1), (haldane(1.0, 0.1, -np.pi / 2, 0.3), 1), (qi_wu_zhang(1.0), -1),
             (qi_wu_zhang(-1.0), 1), (qi_wu_zhang(3.0), 0))
    for model, C in cases:
        assert np.sign(np.linalg.det(model.lattice)) == -np.sign(np.linalg.det(_other_order(model).lattice))
        for m in (model, _other_order(model)):
            assert abs(chern_number(m, n_k=16, bands=[0]) - C) < 1e-6
    # the same integral by the Berry phases of Cartesian plaquettes, counterclockwise in (kx, ky): the phase of
    # prod <u_a|u_b> around a plaquette is minus the flux of the curvature of A = i <u|grad u> through it
    q, n = qi_wu_zhang(1.0), 24
    kx = 2 * np.pi * np.arange(n + 1) / n
    _, V = q.bands(np.array([[x, y] for x in kx for y in kx]))
    u = V[:, :, 0].reshape(n + 1, n + 1, 2)
    flux = 0.0
    for i in range(n):
        for j in range(n):
            loop = (np.vdot(u[i, j], u[i + 1, j]) * np.vdot(u[i + 1, j], u[i + 1, j + 1])
                    * np.vdot(u[i + 1, j + 1], u[i, j + 1]) * np.vdot(u[i, j + 1], u[i, j]))
            flux -= np.angle(loop)
    assert abs(flux / (2 * np.pi) - chern_number(q, n_k=n, bands=[0])) < 1e-9


def test_the_hall_current_has_the_sign_of_the_chern_number_in_both_models():
    """The Hall response j_y / E_x of the filled band has the sign of the Chern number in the Qi-Wu-Zhang model and in
    the Haldane model, for either order of the lattice vectors; on the square lattice of the Qi-Wu-Zhang model, in units
    of A_cell / 2 pi, it is the Chern number within 5 %."""
    for model, n_k, tol in ((qi_wu_zhang(1.0), 16, 0.05), (haldane(1.0, 0.1, np.pi / 2, 0.3), 16, None)):
        C = chern_number(model, n_k=16, bands=[0])
        for m in (model, _other_order(model)):
            hall = _hall_number(m, n_k)
            assert abs(chern_number(m, n_k=16, bands=[0]) - C) < 1e-6 and np.sign(hall) == np.sign(C) and abs(hall) > 0.5
            assert tol is None or abs(hall - C) < tol


def test_bulk_boundary_correspondence():
    gap = 2 * abs(0.3 - 3 * np.sqrt(3) * 0.1)
    assert edge_crossings(ribbon(haldane(1.0, 0.1, np.pi / 2, 0.3), 40), gap / 4) == {"lower": 1, "upper": 1}
    assert edge_crossings(ribbon(haldane(1.0, 0.1, np.pi / 2, 0.8), 40), 0.1) == {"lower": 0, "upper": 0}
    assert edge_crossings(ribbon(kane_mele(1.0, 0.06, 0.1), 40), 0.05) == {"lower": 2, "upper": 2}   # one per spin


@pytest.mark.convergence
def test_hall_response_is_tknn():
    h = haldane(1.0, 0.1, np.pi / 2, 0.3)
    w, E0 = 0.02, 1e-4
    T = 2 * 2 * np.pi / w

    def f(t):
        return E0 * np.sin(np.pi * np.asarray(t) / T) ** 2 * np.cos(w * np.asarray(t))
    r = sbe_velocity_gauge(h, f, np.linspace(0, T, 6001), direction=[1.0, 0.0], n_k=36, record_every=4)   # 24x24: 10 % off
    jy, Ex = r["current_vector"][:, 1], f(r["t"])
    m = np.abs(Ex) > 0.5 * E0
    sigma = np.sum(jy[m] * Ex[m]) / np.sum(Ex[m] ** 2)
    assert abs(sigma / (-1 * (3 * np.sqrt(3) / 2) / (2 * np.pi)) - 1) < 0.015                 # C A_cell / 2 pi, C = -1


def test_two_dimensional_response_has_a_hall_current():
    from ultrafastq.solids.medium import Material
    from ultrafastq.solids.response import SolidResponse
    mat = Material("haldane", haldane(1.0, 0.1, np.pi / 2, 0.3), 1, direction=(1.0, 0.0))
    w = 0.05
    T = 4 * 2 * np.pi / w
    sr = SolidResponse(mat, w, n_cycles=4, pts_per_cycle=120, orders=[1, 2, 3], n_k=16)
    b = sr.response([lambda t: 0.002 * np.sin(np.pi * np.asarray(t) / T) ** 2 * np.cos(w * np.asarray(t))],
                    ("harmonic_intensities", "perpendicular_intensities"))
    assert b["perpendicular_intensities"][0][0] > 1e-3 * b["harmonic_intensities"][0][0]          # a Hall response at H1
    with pytest.raises(ValueError):
        sr.response([lambda t: 0 * t], ("intraband_intensities",))                                  # no band split in 2D
