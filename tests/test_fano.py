""""""
import numpy as np
import pytest

from ultrafastq.atto_interferometry.fano import (
    DOMKE_1996,
    DOMKE_1996_SOURCE,
    FanoHelium,
    FanoResonance,
    absorption_cross_section,
    dressed_kernel_fano,
    fano_phase,
    fano_profile,
    helium_oscillator_strength_sum,
)
from ultrafastq.atto_interferometry.transient_absorption import HeliumModel, dressed_kernel

AU_EV = 27.211386245988
AU_FS = 0.02418884326585747


@pytest.fixture(scope="module")
def base():
    return HeliumModel.build(n_max=4, l_max=2)


def test_continuum_off_is_the_2190_kernel(base):
    w_ir = 1.55 / AU_EV
    kw = dict(omega_ir=w_ir, ir_intensity=2e12, dt=1.0)
    args = (np.array([15.0]) * w_ir, np.array([0.0, 400.0]), np.linspace(20, 26, 61) / AU_EV)
    k0 = dressed_kernel(base, *args, **kw)
    k1 = dressed_kernel_fano(FanoHelium.build(base, continuum=False, background=False), *args, **kw)
    assert np.array_equal(k0["d"], k1["d"]) and np.array_equal(k0["E_in"], k1["E_in"])


def test_fano_phase_inverts_q():
    for q in (-2.77, -2.58, 0.5, 3.0):
        assert abs(-1.0 / np.tan(0.5 * fano_phase(q)) - q) < 1e-12


def test_weak_ir_gives_the_fano_line_with_its_q(base):
    r = DOMKE_1996["sp2+"]
    res = [FanoResonance("sp2+", r["energy_ev"] / AU_EV, r["gamma_mev"] / 1000 / AU_EV, r["q"], DOMKE_1996_SOURCE)]
    m = FanoHelium.build(base, continuum=False, background=True, resonances=res)
    om = np.linspace(59.6, 60.7, 221) / AU_EV
    k = dressed_kernel_fano(m, np.array([r["energy_ev"] / AU_EV]), np.array([0.0]), om, omega_ir=1.55 / AU_EV,
                            ir_intensity=1e-6, dt=0.5, xuv_fwhm=0.3 / AU_FS)
    sig = absorption_cross_section(k)[0]
    from scipy.optimize import curve_fit

    def f(x, s, q, E, G):
        return s * fano_profile(2 * (x - E) / G, q)
    p, _ = curve_fit(f, om, sig, p0=[float(m.background_sigma(om[110:111])[0]), -2.5, 60.1 / AU_EV, 0.03 / AU_EV])
    assert abs(p[1] / r["q"] - 1) < 0.01 and abs(p[2] * AU_EV - r["energy_ev"]) < 1e-3
    assert abs(p[3] * AU_EV * 1000 / r["gamma_mev"] - 1) < 0.03


def test_oscillator_strengths_sum_to_one():
    s = helium_oscillator_strength_sum(n_max=20, e_max=40.0, dE=0.05)
    assert abs(s["total"] - 1.0) < 5e-3 and abs(s["f_2p"] - 0.1761) < 2e-3


def test_continuum_pseudo_states_carry_the_continuum(base):
    """The ground-state dipoles of the l = 1 pseudo-states are the energy-normalized continuum times sqrt(dE): their
    weight 4 pi^2 alpha omega z^2 / dE is the photoionization cross-section of the model, scaled like the bound dipoles;
    with the IR off the pseudo-states absorb above threshold (Lorentzian sum, truncated at the window's edges)."""
    from ultrafastq.tdse3d.continuum import photoionization_cross_section
    from ultrafastq.tdse3d.potentials import TongLin
    m = FanoHelium.build(base, continuum=True, background=False)
    sel = m.cont_l == 1
    w = m.cont_energies[sel]
    weight = 4 * np.pi**2 / 137.035999084 * w * m.cont_zg[sel] ** 2 / (0.1 / AU_EV)
    ref = photoionization_cross_section(TongLin("He"), 1, 0, w)["sigma"] * m.ground_scale**2
    assert np.max(np.abs(weight / ref - 1)) < 2e-3          # NIST threshold against the model's own (0.2 meV)
    om = np.array([27.0]) / AU_EV
    k = dressed_kernel_fano(m, om, np.array([0.0]), om, omega_ir=1.55 / AU_EV, ir_intensity=1e-6, dt=0.5, xuv_fwhm=1.0 / AU_FS)
    sig = absorption_cross_section(k)[0, 0]
    sref = photoionization_cross_section(TongLin("He"), 1, 0, om)["sigma"][0] * m.ground_scale**2
    assert 0.9 < sig / sref < 1.0


def test_two_electron_wave_packet_beats_at_1p2_fs():
    """sp2+ and sp3+ excited together and coupled by a delayed IR through a dark state: the absorption at sp2+ beats with
    the period h / (63.66 - 60.15 eV) = 1.178 fs."""
    small = HeliumModel.build(n_max=2, l_max=1)
    res = [FanoResonance("sp2+", 60.15 / AU_EV, 0.036 / AU_EV, -2.77, DOMKE_1996_SOURCE),
           FanoResonance("sp3+", 63.66 / AU_EV, 0.008 / AU_EV, -2.58, DOMKE_1996_SOURCE),
           FanoResonance("dark", 61.9 / AU_EV, 0.07 / AU_EV, None, "model dark state")]
    C = np.zeros((3, 3))
    C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = 2.0
    m = FanoHelium.build(small, continuum=False, background=True, resonances=res, res_coupling=C)
    delays = np.arange(4.0, 44.0, 0.05) / AU_FS
    k = dressed_kernel_fano(m, np.array([62.0 / AU_EV]), delays, np.array([60.15 / AU_EV]), omega_ir=1.55 / AU_EV,
                            ir_intensity=3e12, ir_fwhm=4.0 / AU_FS, xuv_fwhm=0.25 / AU_FS, dt=0.3)
    s = absorption_cross_section(k)[:, 0]
    s = s - s.mean()
    npad = 16 * s.size
    f = np.fft.rfftfreq(npad, d=delays[1] - delays[0]) * 2 * np.pi
    P = np.abs(np.fft.rfft(s * np.hanning(s.size), n=npad)) ** 2
    band = f * AU_EV > 1.0
    peak = f[np.flatnonzero(band)[np.argmax(P[band])]]
    assert abs(2 * np.pi / peak * AU_FS / (4.135667696 / 3.51) - 1) < 0.005
