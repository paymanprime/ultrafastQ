"""The driver pulse in a gas (envelope propagation with diffraction, dispersion, Kerr, plasma, losses)."""
import numpy as np
import pytest

from ultrafastq.propagation.driver_rzt import AU_INTENSITY_WM2, Gas, cycle_averaged_rate, propagate_driver
from ultrafastq.propagation.hankel import QDHT
from ultrafastq.strong_field.ionization_rates import adk_rate

IP = 0.5792


def test_cycle_averaged_adk_approaches_the_tunnelling_closed_form():
    """CF (asymptotic): the cycle average of the s-state ADK rate (model "adk_s") tends to sqrt(3E/(pi (2Ip)^{3/2})) W(E)
    as E/(2Ip)^{3/2} -> 0."""
    devs = []
    for Iw in (3e17, 1e18, 3e18):
        E = np.sqrt(Iw / AU_INTENSITY_WM2)
        avg = cycle_averaged_rate(np.array([Iw]), IP, 0.057, "adk_s", n_phase=4096)[0] * 2.4188843265857e-17
        cf = np.sqrt(3 * E / (np.pi * (2 * IP) ** 1.5)) * adk_rate(E, IP)
        devs.append((abs(avg / cf - 1), E / (2 * IP) ** 1.5))
    assert all(d < 0.8 * x for d, x in devs) and devs[0][0] < devs[1][0] < devs[2][0]


def test_qdht_broadcasts_along_the_first_axis():
    q = QDHT(32, 1.0)
    f = np.exp(-q.r**2 / 0.04)[:, None] * np.array([1.0, 2.0, -0.5])[None, :]
    F = q.forward(f)
    assert np.allclose(F[:, 1], 2 * q.forward(f[:, 0])) and np.allclose(q.inverse(F), f)


def _gaussian(q, t, T0, I0=1e14, w0=None):
    radial = np.ones(q.n) if w0 is None else np.exp(-q.r**2 / w0**2)
    return (np.sqrt(I0) * radial[:, None] * np.exp(-t**2 / (2 * T0**2))[None, :]).astype(complex)


def test_dispersive_broadening_of_a_gaussian_pulse():
    q = QDHT(8, 5e-3)
    t = np.linspace(-400e-15, 400e-15, 1024)
    T0 = 20e-15
    gas = Gas(n2=0.0, k2=2e-26, plasma=False, losses=False)
    LD = T0**2 / gas.k2
    r = propagate_driver(_gaussian(q, t, T0), t, q, np.linspace(0, 2 * LD, 101), gas, diffraction=False, kerr=False)
    I = np.abs(r["A"][0]) ** 2
    assert np.sqrt(2 * np.sum(I * t**2) / np.sum(I)) == pytest.approx(T0 * np.sqrt(5), rel=1e-5)
    assert abs(r["energy"][-1] / r["energy"][0] - 1) < 1e-12


def test_self_phase_modulation_without_diffraction():
    q = QDHT(8, 5e-3)
    t = np.linspace(-400e-15, 400e-15, 1024)
    T0, L = 20e-15, 0.01
    A0 = _gaussian(q, t, T0, I0=5e17)
    r = propagate_driver(A0, t, q, np.linspace(0, L, 41), Gas(n2=1e-23, k2=0.0, plasma=False, losses=False), diffraction=False)
    expect = 2 * np.pi / 800e-9 * 1e-23 * np.abs(A0[0]) ** 2 * L
    m = np.abs(A0[0]) ** 2 > 1e-3 * np.max(np.abs(A0[0]) ** 2)
    assert np.max(np.abs(np.angle(r["A"][0] / A0[0] * np.exp(-1j * expect)))[m]) < 1e-10
    assert np.max(np.abs(np.abs(r["A"]) - np.abs(A0))) < 1e-10 * np.abs(A0).max()


@pytest.mark.parametrize("losses", [False, True])
def test_energy_conservation_and_ionization_bookkeeping(losses):
    """Without losses the energy is conserved (Kerr and plasma act on the phase); with losses the energy decrease equals
    the energy taken by ionization (U_p per electron)."""
    q = QDHT(64, 400e-6)
    t = np.linspace(-120e-15, 120e-15, 192)
    A0 = _gaussian(q, t, 30e-15 / (2 * np.sqrt(np.log(2))), I0=2e18, w0=100e-6)
    gas = Gas(n2=1e-24, k2=2e-29, rho_nt=2.5e24, Ip=IP, plasma=True, losses=losses)
    r = propagate_driver(A0, t, q, np.linspace(0, 2e-3, 101), gas)
    dE = r["energy"][0] - r["energy"][-1]
    if losses:
        assert r["ionization_energy"][-1] > 1e-5 * r["energy"][0] and abs(dE / r["ionization_energy"][-1] - 1) < 1e-3
    else:
        assert abs(dE) < 1e-10 * r["energy"][0] and r["rho_max"][-1] > 0


def test_cycle_averaged_ppt_equals_the_flat_top_pulse_average():
    """The PPT factor is taken at the row's amplitude (the envelope over one cycle): the cycle average equals the SFA rate
    averaged over a long flat-top pulse, whose analytic-signal envelope is the amplitude."""
    from ultrafastq.strong_field.ionization_rates import instantaneous_rate
    for I_wcm2 in (1e14, 2e14):
        E = np.sqrt(I_wcm2 / 3.50944758e16)
        tt = np.linspace(0, 40 * 2 * np.pi / 0.057, 40 * 512, endpoint=False)
        ref = np.mean(instantaneous_rate(E * np.cos(0.057 * tt), ionization_potential=IP, omega=0.057, model="ppt_p")[5 * 512:-5 * 512])
        avg = cycle_averaged_rate(np.array([I_wcm2 * 1e4]), IP, 0.057, "ppt_p", n_phase=1024)[0] * 2.4188843265857e-17
        assert abs(avg / ref - 1) < 1e-4
    with pytest.raises(KeyError):                       # calibrated maps are supported; this one does not exist
        cycle_averaged_rate(np.array([1e18]), IP, 0.057, "calibrated:x")
    with pytest.raises(ValueError):
        cycle_averaged_rate(np.array([1e18]), IP, 0.057, "nonsense")


def _grid():
    from ultrafastq.propagation.macroscopic_bsv import single_atom_grid
    return single_atom_grid(np.geomspace(1e13, 1e15, 12), Ip=IP, pts_per_cycle=200, rate_model="ppt_p")


def test_propagated_driver_equals_the_analytic_focus_at_vanishing_density():
    """IC: without a medium the propagated driver is the analytic focus (yields within 1e-3), and the analytic focus with
    the propagation's ionization ionizes as the propagated driver (within 1 %)."""
    from ultrafastq.propagation.harmonic_rz import macroscopic_hhg
    g = _grid()
    assert g["rate_model"] == "ppt_p"
    kw = dict(I_peak_wcm2=2e14, w0=50e-6, jet_length=1e-3, jet_position=2e-3, n_z=60, n_r=64, pressure_bar=1e-7)
    ga = macroscopic_hhg(g, driver="gaussian", ionization="propagation", **kw)
    pr = macroscopic_hhg(g, driver="propagated", **kw)
    assert np.max(np.abs(pr["yield"] / ga["yield"] - 1)) < 1e-3
    assert abs(pr["peak_ionization"] / ga["peak_ionization"] - 1) < 0.01


@pytest.mark.crosscheck
def test_bsv_ensemble_through_the_propagation():
    from ultrafastq.propagation.harmonic_rz import macroscopic_hhg_ensemble
    e = macroscopic_hhg_ensemble(_grid(), mean_I_peak_wcm2=1.5e14, n_shots=12, estimator="importance", kappa=4.0, n_boot=50,
                                 driver="propagated", w0=50e-6, jet_length=1e-3, jet_position=2e-3, n_z=40, n_r=48, pressure_bar=0.01)
    assert e["shot_yields"].shape == (12, e["orders"].size) and e["replicas"].shape == (50, e["orders"].size)
    assert np.all(np.isfinite(e["yield"])) and 0 < e["ess"] <= 12


def test_calibrated_maps_in_the_cycle_average():
    """The cycle average of a calibrated map is K(E) times the cycle average of its base (K depends on the envelope)."""
    from ultrafastq.strong_field.calibration import load_rate_calibration
    cal = load_rate_calibration("hydrogen_800nm_8c_ppt_exact")
    I = np.array([1e18, 3e18])
    w = cycle_averaged_rate(I, 0.5, 0.057, "calibrated:hydrogen_800nm_8c_ppt_exact")
    wb = cycle_averaged_rate(I, 0.5, 0.057, cal.base_model)
    assert np.allclose(w / wb, cal.K(np.sqrt(I / AU_INTENSITY_WM2)), rtol=1e-12)


def test_rzt_thin_jet_parseval_and_the_source_phase():
    """macro/rzt: a thin jet radiates the incoherent focal integral of its time-resolved sources (Parseval), and the
    on-axis source phase near the focus follows q times the Gouy phase of the driver (slope -2q/b)."""
    from ultrafastq.propagation.rzt import macroscopic_hhg_rzt
    r = macroscopic_hhg_rzt(I_peak_wcm2=2e14, w0=50e-6, jet_length=20e-6, pressure_bar=0.001, driver="gaussian", n_r=16, n_z=4, n_t=65,
                            pts_per_cycle=100, orders=np.array([15, 21, 27]))
    assert np.all(np.abs(r["yield"] / r["thin_limit"] - 1) < 0.01)
    w0, lam = 50e-6, 800e-9
    b = 2 * np.pi / lam * w0**2
    r2 = macroscopic_hhg_rzt(I_peak_wcm2=1.5e14, w0=w0, jet_length=0.2 * b, pressure_bar=1e-6, driver="gaussian", n_r=8, n_z=10, n_t=65,
                             pts_per_cycle=120, orders=np.array([13, 17]))
    zm = 0.5 * (r2["z"][1:] + r2["z"][:-1])
    for j, q in enumerate(r2["orders"]):
        slope = np.polyfit(zm, np.unwrap(np.angle(r2["sources"][j, :, 0])), 1)[0]
        assert abs(slope / (-2 * q / b) - 1) < 0.03
