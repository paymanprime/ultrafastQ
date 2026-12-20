"""Paths and zones in reciprocal space: solids.driven_path, brillouin_zone and high_symmetry_path, tested against the
SBE, the Bloch-solid medium and the materials' stated gaps."""
import numpy as np
import pytest

from ultrafastq.media import BlochSolid
from ultrafastq.solids import (
    TightBinding,
    brillouin_zone,
    driven_path,
    haldane,
    high_symmetry_path,
    kane_mele,
    material,
    monkhorst_pack,
    qi_wu_zhang,
    rice_mele,
    sbe_velocity_gauge,
    single_band_chain,
)

HARTREE_EV = 27.211386245988
W = 0.0114


def _pulse(t, E0=0.004):
    return E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(W * t)


def _gap_ev(model, k, n_occupied=1):
    E = np.linalg.eigvalsh(model.H(np.atleast_2d(k)))
    return (E[:, n_occupied] - E[:, n_occupied - 1]) * HARTREE_EV


# ----------------------------------------------------------------------------------------------- the driven path
def test_the_sbe_current_of_one_band_is_minus_the_velocity_along_the_driven_path():
    """A single band, one k point: sbe_velocity_gauge's current is -v(k0 + A(t)) at its own vector potential; along
    driven_path's k it is the same to round-off, so the two use one quadrature."""
    m = single_band_chain(a=8.0, t=0.02)
    t = np.linspace(0.0, 2 * 2 * np.pi / W, 700)
    k0 = 0.13
    sbe = sbe_velocity_gauge(m, _pulse, t, k_points=np.array([[k0]]))
    path = driven_path(k0, _pulse, t)
    assert path["k"].shape == (t.size, 1) and path["A"].shape == (t.size, 1) and path["A"][0, 0] == 0.0
    v = np.real(m.grad_H(path["k"])[:, 0, 0, 0])
    assert np.max(np.abs(sbe["current"] + v)) <= 1e-14 * np.max(np.abs(v))
    # the array form of the field is the same path, bit for bit
    same = driven_path([k0], _pulse(t), t)
    assert np.array_equal(same["k"], path["k"]) and np.array_equal(same["A"], path["A"])


def test_a_vector_field_drives_every_component():
    """A 2-D single band driven along a direction e: the SBE's current vector is -grad_k e(k0 + A e) along driven_path's
    k for the field E(t) e."""
    lat = 7.0 * np.eye(2)
    hop = {(0, 0): np.zeros((1, 1)), (1, 0): [[-0.02]], (-1, 0): [[-0.02]], (0, 1): [[-0.015]], (0, -1): [[-0.015]]}
    m = TightBinding(hop, lat)
    e = np.array([np.cos(0.4), np.sin(0.4)])
    t = np.linspace(0.0, 2 * np.pi / W, 400)
    k0 = np.array([0.05, -0.2])
    sbe = sbe_velocity_gauge(m, _pulse, t, direction=e, k_points=k0[None, :])
    path = driven_path(k0, _pulse(t)[:, None] * e[None, :], t)
    v = np.real(m.grad_H(path["k"])[:, :, 0, 0])
    assert np.allclose(sbe["current_vector"], -v, rtol=0.0, atol=1e-13 * np.max(np.abs(v)))
    assert np.allclose(path["A"], path["A"][:, :1] / e[0] * e[None, :], rtol=1e-12, atol=1e-18)    # A along e


def test_the_bloch_solid_current_is_minus_the_band_velocity_along_the_path():
    """media.BlochSolid: J(t) = -(Delta a/2) sin(a A(t)), the current -v(k(t)) of the band e(k) = -(Delta/2) cos(k a)
    (the single-band chain with t = Delta/4) along k(t) = 0 + A(t)."""
    solid = BlochSolid(lattice_a=8.0, bandwidth=0.15)
    t = np.linspace(0.0, 3 * 2 * np.pi / W, 1500)
    E = _pulse(t, 0.006)
    J = solid.current(t, E)
    k = driven_path(0.0, E, t)["k"]
    v = np.real(single_band_chain(a=8.0, t=0.15 / 4).grad_H(k)[:, 0, 0, 0])
    assert np.allclose(J, -v, rtol=0.0, atol=1e-12 * np.max(np.abs(v)))


def test_driven_path_refuses_what_it_cannot_integrate():
    t = np.linspace(0.0, 10.0, 11)
    with pytest.raises(ValueError, match="uniform"):
        driven_path(0.0, np.ones(11), t**1.5)
    with pytest.raises(ValueError, match="components"):
        driven_path([0.0, 0.0], np.ones((11, 3)), t)
    with pytest.raises(ValueError, match="shape"):
        driven_path(0.0, np.ones(10), t)


# -------------------------------------------------------------------------------------- zones and symmetry paths
def test_hbn_gap_at_k_and_its_zone():
    """hBN: the gap at K is the material's stated 3.92 eV, no point of a 60 x 60 Monkhorst-Pack grid has a smaller gap
    (K, at (2/3, 1/3) of the reciprocal basis, is not on that grid, whose coordinates are odd multiples of 1/120: the
    smallest gap there, 0.19 % above, is next to a zone corner), and the zone is a regular hexagon whose six corners are
    the K and K' points, each with that gap."""
    mat = material("hBN")
    m = mat.model
    p = high_symmetry_path(m, 120)
    assert p["lattice"] == "hexagonal" and p["labels"] == ["Γ", "K", "M", "Γ"]
    stated = float(mat.meta["gap_eV"])
    assert stated == 3.92
    gap_K = float(_gap_ev(m, p["points"]["K"])[0])
    assert abs(gap_K - stated) < 1e-9 and abs(float(_gap_ev(m, p["points"]["K'"])[0]) - stated) < 1e-9
    k, _ = monkhorst_pack(m, 60)
    g = _gap_ev(m, k)
    assert g.min() >= gap_K - 1e-12 and g.min() < 1.005 * gap_K
    z = brillouin_zone(m)
    V, b = z["vertices"], z["reciprocal"]
    G = np.array([i * b[0] + j * b[1] for i in (-1, 0, 1) for j in (-1, 0, 1)])        # the corners and their images
    nearest = np.min(np.linalg.norm(k[np.argmin(g)] - (V[:, None, :] + G[None, :, :]), axis=-1))
    assert nearest < np.linalg.norm(b[0]) / 60                                       # within one grid spacing of a corner
    assert z["dim"] == 2 and z["faces"] is None and V.shape == (6, 2) and np.allclose(b, m.reciprocal())
    r = np.linalg.norm(V, axis=1)
    assert np.allclose(r, np.linalg.norm(p["points"]["K"]), rtol=1e-12)
    ang = np.unwrap(np.arctan2(V[:, 1], V[:, 0]))
    assert np.allclose(np.diff(ang), np.pi / 3, rtol=1e-10)                       # counter-clockwise, 60 degrees apart
    assert np.allclose(np.linalg.norm(np.roll(V, -1, axis=0) - V, axis=1), r[0], rtol=1e-10)    # a regular hexagon
    for v in V:                                                                     # every corner is a K or a K'
        frac = [np.linalg.solve(b.T, v - p["points"][name]) for name in ("K", "K'")]
        assert any(np.allclose(f, np.round(f), atol=1e-9) for f in frac)
    assert np.allclose(_gap_ev(m, V), stated, atol=1e-9)
    assert np.allclose(p["k"][0], 0.0) and np.allclose(p["k"][-1], 0.0) and p["k"].shape == (120, 2)


def test_graphene_and_mos2_at_k():
    """Graphene has no gap at K; MoS2 (three-band model) has the material's stated 1.663 eV there."""
    g = material("graphene").model
    assert abs(float(_gap_ev(g, high_symmetry_path(g)["points"]["K"])[0])) < 1e-12
    mo = material("MoS2")
    p = high_symmetry_path(mo.model)
    assert p["lattice"] == "hexagonal"
    assert abs(float(_gap_ev(mo.model, p["points"]["K"])[0]) - mo.meta["gap_at_K_eV"]) < 5e-4


def test_silicon_fcc_path_and_its_indirect_gap():
    """Si (sp3s*): an fcc lattice with the path L-Γ-X-W-K-Γ at the textbook points (2 pi/a units); the valence band
    maximum at Γ and the conduction band minimum at 0.73 of Γ-X with Vogl's indirect gap of 1.171 eV (materials
    docstring); the zone is the truncated octahedron (24 corners, 6 squares and 8 hexagons)."""
    m = material("Si:sp3s*").model
    p = high_symmetry_path(m, 300)
    assert p["lattice"] == "fcc" and p["labels"] == ["L", "Γ", "X", "W", "K", "Γ"]
    u = 2 * np.pi / (m.lattice[0, 1] * 2)                                  # 2 pi / a, a the cube edge
    want = {"L": (0.5, 0.5, 0.5), "X": (1, 0, 0), "W": (1, 0.5, 0), "K": (0.75, 0.75, 0), "U": (1, 0.25, 0.25)}
    for name, x in want.items():
        assert np.allclose(p["points"][name], u * np.array(x), atol=1e-12), name
    E = m.bands(p["k"])[0] * HARTREE_EV
    d, ticks = p["distance"], p["ticks"]
    assert int(np.argmax(E[:, 3])) in np.nonzero(np.isclose(d, ticks[1]) | np.isclose(d, ticks[5]))[0]     # VBM at Γ
    sel = (d >= ticks[1]) & (d <= ticks[2])
    j = int(np.argmin(E[sel, 4]))
    assert abs((d[sel][j] - ticks[1]) / (ticks[2] - ticks[1]) - 0.73) < 0.01
    assert abs(E[sel, 4][j] - E[:, 3].max() - 1.171) < 2e-3
    z = brillouin_zone(m)
    assert z["vertices"].shape == (24, 3) and sorted(len(f) for f in z["faces"]) == [4] * 6 + [6] * 8


def test_the_lattices_of_the_library_models_and_the_refusals():
    for kind, m in (("chain", rice_mele()), ("square", qi_wu_zhang(1.0)), ("hexagonal", haldane()), ("hexagonal", kane_mele())):
        p = high_symmetry_path(m, 64)
        assert p["lattice"] == kind
        assert p["k"].shape == (64, m.dim) and p["distance"][0] == 0.0 and np.all(np.diff(p["distance"]) > 0)
        idx = [int(np.argmin(np.abs(p["distance"] - x))) for x in p["ticks"]]
        assert idx[-1] == 63 and all(np.array_equal(p["k"][i], p["points"][s]) for i, s in zip(idx, p["labels"]))
    assert high_symmetry_path(rice_mele())["labels"] == ["-X", "Γ", "X"]
    assert np.allclose(brillouin_zone(rice_mele())["vertices"][:, 0], [-np.pi / 8, np.pi / 8])
    rect = high_symmetry_path(TightBinding({(0, 0): np.zeros((1, 1))}, np.diag([2.0, 1.0])))
    assert rect["lattice"] == "rectangular" and rect["labels"] == ["Γ", "X", "S", "Y", "Γ"]
    assert np.allclose(rect["points"]["X"], [0.0, np.pi]) and np.allclose(rect["points"]["S"], [np.pi / 2, np.pi])
    one = {(0, 0, 0): np.zeros((1, 1))}
    sc, bcc = TightBinding(one, 3.0 * np.eye(3)), TightBinding(one, 1.5 * np.array([[-1.0, 1, 1], [1, -1, 1], [1, 1, -1]]))
    assert high_symmetry_path(sc)["labels"] == ["Γ", "X", "M", "Γ", "R", "X"]
    assert high_symmetry_path(bcc)["labels"] == ["Γ", "H", "N", "Γ", "P", "H"]
    assert np.allclose(high_symmetry_path(bcc)["points"]["H"], [2 * np.pi / 3.0, 0, 0])
    for m, (n_v, faces) in ((sc, (8, [4] * 6)), (bcc, (14, [4] * 12))):
        z = brillouin_zone(m)
        assert z["vertices"].shape == (n_v, 3) and sorted(len(f) for f in z["faces"]) == faces
        for f in z["faces"]:                                       # each face lies on the bisector plane of a neighbour
            F = z["vertices"][f]
            n = np.cross(F[1] - F[0], F[2] - F[0])
            assert np.allclose((F - F[0]) @ n, 0.0, atol=1e-9) and F.mean(axis=0) @ n > 0     # planar, outward normal
    with pytest.raises(ValueError, match="oblique"):
        high_symmetry_path(TightBinding({(0, 0): np.zeros((1, 1))}, np.array([[1.0, 0.0], [0.3, 1.1]])))
    with pytest.raises(ValueError, match="face-centred cubic"):
        high_symmetry_path(TightBinding(one, np.diag([1.0, 1.0, 2.0])))        # tetragonal: refused, naming the handled ones
