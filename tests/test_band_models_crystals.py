"""Band models with dipoles, the band-basis SBE, crystals as response models, materials."""
import numpy as np
import pytest

from ultrafastq.qo_core.protocols import ResponseModel
from ultrafastq.solids import rice_mele, sbe_velocity_gauge
from ultrafastq.solids.band_models import BandModel
from ultrafastq.solids.materials import list_materials, material
from ultrafastq.solids.response import SolidResponse
from ultrafastq.solids.sbe_bands import sbe_band_basis
from ultrafastq.theory.bloch_quantum_optics import AU_TIME_FS, MidInfraredPulse, solve_bloch, zno_bands

VPA = 1 / 51.422067


def test_band_models():
    bm = BandModel.from_tight_binding(rice_mele(), n_tab=1024)
    D = bm.dipoles
    assert np.allclose(D, np.conj(np.swapaxes(D, 1, 2)), atol=1e-12)                 # Hermitian
    assert np.allclose(np.real(np.diagonal(bm.velocity_matrix(bm.k), axis1=1, axis2=2)), bm.velocities, atol=1e-12)
    e1, _, _ = bm.at(bm.k + bm.period)                                                # periodic
    assert np.allclose(e1, bm.energies, atol=1e-12)
    z = BandModel.from_kp_two_band(zno_bands("x"))
    assert abs(z.gap_range()[0] - 3.3 / 27.211386) < 1e-6 and np.allclose(np.diagonal(z.dipoles, axis1=1, axis2=2), 0)
    from ultrafastq.solids import qi_wu_zhang
    qwz = qi_wu_zhang(1.0)
    assert BandModel.from_tight_binding(qwz, direction=[1.0, 0.0]).n_bands == 2
    with pytest.raises(ValueError):
        BandModel.from_tight_binding(qwz, direction=[1.0, 0.37])                    # not along a reciprocal lattice vector


def test_two_band_limit_and_velocity_gauge():
    pulse = MidInfraredPulse(field_v_per_a=0.5, wavelength_um=3.25, fwhm_cycles=3.0)
    ref = solve_bloch(zno_bands("x"), pulse, t2_fs=1.0, n_k=64, dt=1.0)
    a = sbe_band_basis(BandModel.from_kp_two_band(zno_bands("x")), pulse.field, ref["t"], n_k=64, T2=1.0 / AU_TIME_FS,
                       vector_potential=pulse.vector_potential)
    assert np.linalg.norm(a["j_intra"] - ref["M_tra"]) / np.linalg.norm(ref["M_tra"]) < 1e-5
    assert np.linalg.norm(a["P"] - ref["M_ter"]) / np.linalg.norm(ref["M_ter"]) < 1e-5
    tb = rice_mele()
    bm = BandModel.from_tight_binding(tb, n_tab=2048)
    w, E0, nc = 0.014, 0.004, 4
    T = nc * 2 * np.pi / w
    t = np.linspace(0, T, 3001)

    def f(tt):
        return E0 * np.sin(np.pi * np.asarray(tt) / T) ** 2 * np.cos(w * np.asarray(tt))
    jv = np.asarray(sbe_velocity_gauge(tb, f, t, n_k=64)["current"])
    jl = -sbe_band_basis(bm, f, t, n_k=64)["j_total"] / bm.period
    assert np.max(np.abs(jl - jv)) / np.max(np.abs(jv)) < 1e-3


def test_solid_response_and_materials():
    assert set(list_materials()) >= {"ZnO:Gamma-M", "ZnO:Gamma-K", "ZnO:Gamma-A", "rice-mele"}
    assert all(v["reference"] for v in list_materials().values())
    with pytest.raises(KeyError):
        material("unobtainium")
    zno = material("ZnO:Gamma-M")
    w = 45.56335 / 3250.0
    T = 8 * 2 * np.pi / w
    sr = SolidResponse(zno, w, n_cycles=8, pts_per_cycle=250, orders=[1, 3], n_k=96)
    assert isinstance(sr, ResponseModel)
    fs = [(lambda e: (lambda t: e * np.sin(np.pi * np.asarray(t) / T) ** 2 * np.cos(w * np.asarray(t))))(e) for e in (0.005 * VPA, 0.006 * VPA)]
    b = sr.response(fs, ("harmonic_intensities", "intraband_intensities", "interband_intensities", "ionization"))
    I = b["harmonic_intensities"]
    assert abs(np.log(I[1, 1] / I[0, 1]) / np.log(1.2) / 2 - 3) < 0.03                 # H3 cubic in intensity
    assert b["ionization"].shape == (2,) and np.all(b["ionization"] < 1e-3)
    with pytest.raises(ValueError):
        sr.response(fs[:1], ("dipole",))


def test_solid_response_static_polarization_radiates_nothing():
    """Before, the end point of int P exp(-i W t) dt over the window added P(end) / (i W) to every order, and the
    intraband current seemed to dominate every order. The reproducer: ZnO along Gamma-M, 0.3 V/A, 8-cycle sin^2 at 3.25
    um."""
    zno = material("ZnO:Gamma-M")
    bm = zno.band_model
    w = 45.56335 / 3250.0
    T = 8 * 2 * np.pi / w

    def f(t):
        return 0.3 * VPA * np.sin(np.pi * np.asarray(t) / T) ** 2 * np.cos(w * np.asarray(t))
    orders = np.arange(1, 32, 2)
    sr = SolidResponse(zno, w, n_cycles=8, pts_per_cycle=200, orders=list(orders), n_k=48)
    b = sr.response([f], ("intraband_intensities", "interband_intensities", "ionization"))
    intra, inter = b["intraband_intensities"][0], b["interband_intensities"][0]
    assert b.meta["free_decay"] == pytest.approx(np.log(1e6) * zno.T2) and b.meta["end_current_fraction"] < 1e-9
    # the reference: four more cycles without field, the currents integrated over everything
    tt = np.linspace(0.0, 12 * 2 * np.pi / w, 12 * 200 + 1)
    r = sbe_band_basis(bm, lambda t: np.where(np.asarray(t) <= T, f(np.minimum(t, T)), 0.0), tt, n_k=48, T2=zno.T2)
    om = orders * w

    def full(j):
        return np.abs(np.trapezoid(j[None, :] * np.exp(-1j * np.outer(om, tt)), tt, axis=1) / om) ** 2
    j_intra, j_inter = -r["j_intra"] / bm.period, -r["j_inter"] / bm.period
    n_win = 8 * 200 + 1
    P = np.concatenate([[0.0], np.cumsum(0.5 * (j_intra[1:n_win] + j_intra[:n_win - 1]) * (tt[1] - tt[0]))])
    assert abs(P[-1]) > 0.03 * np.max(np.abs(P)) and abs(j_intra[n_win - 1]) < 1e-10 * np.max(np.abs(j_intra))
    above = orders > bm.gap_range()[0] / w
    assert np.max(np.abs(intra[above] / full(j_intra)[above] - 1)) < 1e-6
    assert np.max(np.abs(inter[above] / full(j_inter)[above] - 1)) < 1e-5
    assert b["ionization"][0] == pytest.approx(r["conduction"][n_win - 1], rel=1e-12)
    floor = np.abs(P[-1] / om) ** 2                       # the end-point term alone
    assert np.all(floor[orders >= 21] > 1e3 * intra[orders >= 21])
    ratio = inter / intra
    q_gap = bm.gap_range()[0] / w
    assert ratio[orders > 1.2 * q_gap].min() > 10 and ratio[orders < 0.9 * q_gap].max() < 1
    # the report's reproducer, 0.5 V/A: interband emission dominates above the gap except at H17, where it has a
    # spectral minimum
    b5 = sr.response([lambda t: f(t) * 0.5 / 0.3], ("intraband_intensities", "interband_intensities"))
    r5 = (b5["interband_intensities"][0] / b5["intraband_intensities"][0])[orders > 1.2 * q_gap]
    assert np.median(r5) > 30 and np.sum(r5 > 10) >= r5.size - 1
    # the window alone misses the free-induction decay of the coherences that still ring at its end
    w0 = SolidResponse(zno, w, n_cycles=8, pts_per_cycle=200, orders=list(orders), n_k=48, free_decay=0.0)
    b0 = w0.response([f], ("interband_intensities",))
    assert b0.meta["free_decay"] == 0.0 and b0.meta["end_current_fraction"] > 1e-6
    assert np.max(np.abs(b0["interband_intensities"][0][above] / full(j_inter)[above] - 1)) > 1e-3
    with pytest.raises(ValueError):
        SolidResponse(zno, w, n_cycles=8, pts_per_cycle=200, orders=[0, 1], n_k=48).response([f], ("harmonic_intensities",))
