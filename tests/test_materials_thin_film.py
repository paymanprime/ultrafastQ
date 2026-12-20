# SPDX-License-Identifier: MIT
"""Published material models (hBN, Si sp3s*, graphene, MoS2) and the Maxwell propagation of the driver through a thin
film (solids.maxwell_film)."""
import numpy as np
import pytest

from ultrafastq.solids.materials import (
    MOS2_LIU2013,
    graphene_model,
    hbn_model,
    list_materials,
    material,
    mos2_model,
    silicon_sp3s_model,
)
from ultrafastq.solids.maxwell_film import C_AU, LorentzMedium, SBEMedium, propagate_film, slab_transmission

EV = 27.211386245988
ANG = 0.529177210903


def test_silicon_sp3s_closed_forms_at_gamma_and_indirect_gap():
    m = silicon_sp3s_model()
    E = np.sort(m.bands(np.zeros((1, 3)))[0][0] * EV)
    # E_s -+ |V(s,s)|, E_p -+ V(x,x) (three-fold), E_s* (two-fold), with V(s,s) = 4 (ss sigma) and
    # V(x,x) = 4/3 (pp sigma) + 8/3 (pp pi) of the two-centre values (Vogl's -8.300 and 1.715 eV, to their rounding)
    vss, vxx = 4 * -2.0750, 4 / 3 * 2.7163 + 8 / 3 * -0.7150
    assert abs(vss + 8.3) < 1e-12 and abs(vxx - 1.715) < 1e-4
    closed = np.sort([-4.2 + vss, -4.2 - vss] + [1.715 - vxx] * 3 + [1.715 + vxx] * 3 + [6.685] * 2)
    assert np.max(np.abs(E - closed)) < 1e-10
    a = 5.431 / ANG
    s = np.linspace(0.0, 1.0, 201)
    k = np.outer(s, [2 * np.pi / a, 0.0, 0.0])                # Gamma to X
    Ek = m.bands(k)[0] * EV
    cb = Ek[:, 4]
    i = int(np.argmin(cb))
    assert 1.1 < cb[i] < 1.25 and 0.65 < s[i] < 0.9            # the indirect gap of Vogl's fit (1.17 eV near 0.73 X)
    assert abs(np.max(Ek[:, 3]) - (1.715 - vxx)) < 1e-10        # the valence band maximum at Gamma (-7e-5 eV)
    assert material("Si:sp3s*").n_occupied == 4


def test_hbn_and_graphene_closed_forms():
    h = hbn_model()
    d = 2.51 / ANG / np.sqrt(3.0)
    K = np.array([[2 * np.pi / (3 * d), 2 * np.pi / (3 * np.sqrt(3.0) * d)]])
    assert np.allclose(h.bands(K)[0][0] * EV, [-1.96, 1.96], atol=1e-10)
    assert np.allclose(h.bands(np.zeros((1, 2)))[0][0] * EV, [-np.hypot(1.96, 3 * 2.33), np.hypot(1.96, 3 * 2.33)], atol=1e-10)
    g = graphene_model()
    dg = 1.42 / ANG
    Kg = np.array([[2 * np.pi / (3 * dg), 2 * np.pi / (3 * np.sqrt(3.0) * dg)]])
    assert np.max(np.abs(g.bands(Kg)[0][0])) * EV < 1e-10
    assert np.allclose(g.bands(np.zeros((1, 2)))[0][0] * EV, [-8.1, 8.1], atol=1e-10)


@pytest.mark.parametrize("functional", ["GGA", "LDA"])
def test_mos2_three_band_model_reproduces_liu2013(functional):
    from ultrafastq.solids.materials import _liu_hk
    p = MOS2_LIU2013[functional]
    m = mos2_model(functional)
    kA = np.random.default_rng(3).normal(size=(40, 2)) * 2.0          # 1/A
    assert np.max(np.abs(m.H(kA * ANG) * EV - _liu_hk(kA, p))) < 1e-12
    s3 = np.sqrt(3.0)
    K = np.array([[4 * np.pi / (3 * p["a"]) * ANG, 0.0]])
    closedK = np.sort([p["e1"] - 3 * p["t0"], p["e2"] - 1.5 * (p["t11"] + p["t22"]) - 3 * s3 * p["t12"],
                       p["e2"] - 1.5 * (p["t11"] + p["t22"]) + 3 * s3 * p["t12"]])
    assert np.max(np.abs(m.bands(K)[0][0] * EV - closedK)) < 1e-12
    closedG = np.sort([p["e1"] + 6 * p["t0"], p["e2"] + 3 * (p["t11"] + p["t22"]), p["e2"] + 3 * (p["t11"] + p["t22"])])
    assert np.max(np.abs(m.bands(np.zeros((1, 2)))[0][0] * EV - closedG)) < 1e-12
    if functional == "GGA":
        assert abs((closedK[1] - closedK[0]) - 1.663) < 1e-3


def test_registry_lists_the_new_materials_with_references():
    reg = list_materials()
    for name in ("hBN", "Si:sp3s*", "graphene", "MoS2"):
        assert name in reg and reg[name]["reference"]
    for absent in ("GaSe", "LiNbO3", "a-Si"):                         # no published parameters available: not invented
        assert absent not in reg


W0 = 0.057


def _pulse(t, t0=600.0, tau=150.0, E0=0.01):
    return E0 * np.exp(-((t - t0) / tau) ** 2) * np.sin(W0 * (t - t0))


def test_lorentz_slab_matches_closed_form_transmission_with_second_order_convergence():
    errs, bal = [], []
    for dz in (40.0, 20.0):
        med = LorentzMedium(0.1, 0.01, 0.05)
        r = propagate_film(med, _pulse, 3000.0, thickness=1000.0, dz=dz)
        f = np.fft.rfftfreq(len(r["t"]), r["dt"]) * 2 * np.pi
        band = (f > 0.04) & (f < 0.075)
        num = np.fft.rfft(r["transmitted"])[band] / np.fft.rfft(r["incident"])[band]
        # numpy's transform is the conjugate of the e^{-i omega t} convention of the closed form
        ex = np.conj(slab_transmission(med.epsilon(f[band]), f[band], r["n_film_nodes"] * dz))
        errs.append(float(np.max(np.abs(num - ex))))
        fl = r["fluence"]
        bal.append(abs(fl["incident"] - fl["transmitted"] - fl["reflected"] - fl["work_on_medium"]) / fl["incident"])
    assert errs[1] < 2e-5 and errs[0] / errs[1] > 3.0           # 4.1e-5 and 8.0e-6: second order
    assert bal[1] < 2e-5 and bal[0] / bal[1] > 2.5                # the energy balance closes to the discretization


def test_vacuum_is_transparent():
    r = propagate_film(LorentzMedium(0.1, 0.01, 0.0), _pulse, 1500.0, thickness=200.0, dz=20.0)
    assert np.max(np.abs(r["transmitted"] - r["incident"])) < 1e-5 * 0.01 * 100
    assert np.max(np.abs(r["reflected"])) < 1e-5 * 0.01 * 100


def test_sbe_film_radiates_its_current_as_a_sheet():
    """A one-node SBE film: the transmitted field minus the vacuum run is the forward radiation -(2 pi / c) J dz of the
    film's own current (to 4e-5 at dz = 20 bohr, second order in dz)."""
    from ultrafastq.solids.tight_binding import rice_mele

    def pulse(t):
        return 0.003 * np.exp(-((t - 300.0) / 80.0) ** 2) * np.sin(W0 * (t - 300.0))
    dz = 20.0
    kw = dict(thickness=dz, dz=dz)
    vac = propagate_film(LorentzMedium(0.1, 0.01, 0.0), pulse, 800.0, **kw)
    r = propagate_film(SBEMedium(rice_mele(), cell_density=1e-4, n_k=8, T2=200.0), pulse, 800.0, record_layers=True, **kw)
    t = r["t"]
    rad = -(2 * np.pi / C_AU) * np.interp(t, t + 0.5 * r["dt"], r["layer_current"][:, 0]) * dz
    D = r["transmitted"] - vac["transmitted"]
    ok = t < t[-1] - (41 * dz) / C_AU - 1.0                       # inside the recorded window
    assert np.max(np.abs(D)) > 1e-4 * 0.003                       # the film radiates
    assert np.max(np.abs(D - rad)[ok]) / np.max(np.abs(rad[ok])) < 2e-4
    fl = r["fluence"]
    assert abs(fl["incident"] - fl["transmitted"] - fl["reflected"] - fl["work_on_medium"]) / fl["incident"] < 1e-4
