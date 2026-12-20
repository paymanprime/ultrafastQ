"""TSURFF with the length-gauge Volkov waves (uniform and FE-DVR solvers, the 3D photoelectron path)."""
import numpy as np
import pytest

from ultrafastq.tdse3d import TDSE3D, Coulomb, FlatTopPulse, TongLin, TruncatedPotential, tsurff_spectrum
from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR

W, T = 0.8, 2 * np.pi / 0.8


def _beta(sp, k):
    x, y = sp["cos_theta"], sp["dPdE_dOmega"][k]
    coef = np.linalg.lstsq(np.vstack([np.ones_like(x), 0.5 * (3 * x**2 - 1)]).T, y, rcond=None)[0]
    return coef[1] / coef[0]


def test_length_gauge_equals_velocity_gauge_for_hydrogen():
    p = FlatTopPulse(0.002, W, 3 * T, 18 * T, ramp_down=True)
    E = np.linspace(0.05, 0.6, 221)
    sp = {}
    for g in ("length", "velocity"):
        s = TDSE3D(TruncatedPotential(Coulomb(), 30.0, 8.0), l_max=3, dr=0.1, r_abs=45.0, width=60.0, gauge=g)
        r = s.run(p, dt=0.025, pts_per_cycle=40, surface=32.0, post_time=150.0)
        sp[g] = tsurff_spectrum(r["surface_record"], E, n_theta=16)
        k = int(np.argmax(sp[g]["dPdE"]))
        assert abs(E[k] - 0.3) < 0.005 and abs(sp[g]["yield"] / (1 - r["bound_population"]) - 1) < 0.01 and abs(_beta(sp[g], k) - 2) < 0.02
    a, b = sp["velocity"]["dPdE"], sp["length"]["dPdE"]
    m = a > 0.05 * a.max()
    assert np.max(np.abs(b[m] / a[m] - 1)) < 1e-2 and sp["length"]["gauge"] == "length"


def test_argon_on_fedvr_in_the_length_gauge():
    s = TDSE3DFEDVR(TruncatedPotential(TongLin("Ar"), 30.0, 8.0), l_max=4, r_abs=45.0, width=60.0)
    assert abs(-s.E_init / 0.5792 - 1) < 1e-3                                      # the deep core is resolved
    # 28 cycles: argon's cross section varies steeply above threshold, so a shorter pulse (wider line) pulls the peak
    r = s.run(FlatTopPulse(0.002, W, 4 * T, 28 * T, ramp_down=True), dt=0.025, pts_per_cycle=40, surface=32.3, post_time=150.0)
    E = np.linspace(0.05, 0.5, 181)
    sp = tsurff_spectrum(r["surface_record"], E, n_theta=16)
    assert abs(E[int(np.argmax(sp["dPdE"]))] - (W + s.E_init)) < 0.005
    assert abs(sp["yield"] / (1 - r["bound_population"]) - 1) < 0.01
    with pytest.raises(ValueError, match="inside an element"):
        s.surface_weights(float(s.grid.bounds[20]))
    with pytest.raises(ValueError, match="absorber"):
        s.run(FlatTopPulse(0.002, W, T, 2 * T), dt=0.05, pts_per_cycle=20, surface=50.0)


def test_the_3d_photoelectron_path():
    from ultrafastq.media.tdse3d import TDSEAtom3D
    from ultrafastq.qo_core.adapters import PhotoelectronResponse
    from ultrafastq.strong_field.photoelectron_spectra import sin2_field
    med = TDSEAtom3D(TruncatedPotential(Coulomb(), 30.0, 8.0), grid={"l_max": 3, "dr": 0.1, "r_abs": 45.0, "width": 60.0, "dt": 0.025},
                     gauge="length")
    en = np.linspace(0.05, 0.6, 111)
    pr = PhotoelectronResponse(W, en, angles=(0.0, np.pi / 4, np.pi / 2), n_cycles=24, pts_per_cycle=40, medium=med, surface_radius=32.0,
                               post_time=150.0)
    d = pr.response([sin2_field(0.002, W, 24)], ("photoelectron_spectrum",)).data["photoelectron_spectrum"][0].reshape(111, 3)
    k = int(np.argmax(d[:, 0]))
    assert abs(en[k] - 0.3) < 0.006 and abs(d[k, 1] / d[k, 0] - 0.5) < 1e-3 and d[k, 2] / d[k, 0] < 1e-10      # cos^2 (beta = 2)
