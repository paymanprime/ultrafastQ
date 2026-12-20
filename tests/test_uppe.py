"""

Every check states its tolerance before the propagation: exact identities to the grid or step error, closed forms to the
size of the first neglected term, the envelope limit to its leading order in 1 / (omega0 T)."""
import numpy as np
import pytest
import scipy.fft as sfft
from scipy.special import j0, j1

from ultrafastq.propagation import uppe
from ultrafastq.propagation.driver_rzt import (
    AU_INTENSITY_WM2,
    EPS0,
    HARTREE_J,
    ME,
    QE,
    C,
    Gas,
    propagate_driver,
    radial_weights,
)
from ultrafastq.propagation.hankel import QDHT
from ultrafastq.propagation.harmonic_rz import gaussian_driver
from ultrafastq.propagation.phasematching import GAS_DELTA_N_800

LAM = 800e-9
W0 = 2 * np.pi * C / LAM
K0 = W0 / C
PERIOD = LAM / C
IP_AR = 0.5792
RHO_C = EPS0 * ME * W0**2 / QE**2


def _grid(ppc, nt, shift=0.5):
    dt = PERIOD / ppc
    return (np.arange(nt) - int(shift * nt)) * dt


def _pulse(t, T0, amplitude=1.0):
    return amplitude * np.exp(-t**2 / (2 * T0**2)) * np.cos(W0 * t)


def _inst_freq(E, t, band=None):
    """-d arg E_a / dt and |E_a| from the analytic field (spectral derivative)."""
    om = 2 * np.pi * sfft.rfftfreq(t.size, t[1] - t[0])
    Ea = uppe.analytic_signal(E, t, band)
    dEa = uppe.analytic_signal(sfft.irfft(sfft.rfft(E) * (1j * om), n=t.size), t, band)
    a2 = np.abs(Ea) ** 2
    return -np.imag(np.conj(Ea) * dEa) / np.where(a2 > 0, a2, 1.0), np.abs(Ea)


def test_dormand_prince_tableau_is_scipys():
    """Exact identity: the embedded pair is the RK45 of scipy (error weights with the opposite sign)."""
    from scipy.integrate._ivp.rk import RK45
    A = np.zeros((6, 5))
    for i, row in enumerate(uppe._DP_A[:6]):
        A[i, : len(row)] = row
    assert np.array_equal(A, RK45.A) and np.array_equal(np.array(uppe._DP_C[:6]), RK45.C)
    assert np.array_equal(np.array(uppe._DP_B[:6]), RK45.B) and np.array_equal(np.array(uppe._DP_A[6]), RK45.B)
    assert np.allclose(np.array(uppe._DP_E), -RK45.E, rtol=0, atol=1e-16)


def test_sellmeier_index_and_its_closed_form_derivatives():
    """The Borzsonyi index at its own conditions (1 bar, 273.15 K) reproduces the library's refractivities at 800 nm within
    the 5 % of the benchmark borzsonyi2008, is the vacuum at zero density, and its closed-form Taylor coefficients equal central finite
    differences of k(omega) (tolerances: the truncation and round-off of the stencils, 1e-8, 1e-5 and 1e-3 relative)."""
    for gas in ("He", "Ne", "Ar", "Kr"):
        assert abs((uppe.gas_index(W0, gas, uppe.BORZSONYI_DENSITY) - 1) / GAS_DELTA_N_800[gas] - 1) < 0.05
    w = np.array([0.5, 1.0, 2.0]) * W0
    assert np.array_equal(uppe.gas_wavenumber(w, "Ar", 0.0), w / C)
    d0 = uppe.dispersion_coefficients(None, 0.0, LAM)
    assert d0["k"][1] == 1 / C and np.all(d0["k"][2:] == 0.0)
    rho = 3 * uppe.BORZSONYI_DENSITY
    k = uppe.dispersion_coefficients("Ar", rho, LAM, order=3)["k"]

    def dk(x):                                         # k - omega/c: the dispersive part, without the cancellation
        return (uppe.gas_index(x, "Ar", rho) - 1.0) * x / C
    h1, h2, h3 = 1e-3 * W0, 1e-2 * W0, 2e-2 * W0
    k1 = 1 / C + (dk(W0 + h1) - dk(W0 - h1)) / (2 * h1)
    k2 = (dk(W0 + h2) - 2 * dk(W0) + dk(W0 - h2)) / h2**2
    k3 = (dk(W0 + 2 * h3) - 2 * dk(W0 + h3) + 2 * dk(W0 - h3) - dk(W0 - 2 * h3)) / (2 * h3**3)
    assert abs(k1 / k[1] - 1) < 1e-8 and abs(k2 / k[2] - 1) < 1e-5 and abs(k3 / k[3] - 1) < 1e-3
    with pytest.raises(ValueError):
        uppe.gas_index(2.2e16, "Ar", uppe.BORZSONYI_DENSITY)              # beyond the lowest pole (89.8 nm)


def test_instantaneous_rate_averages_to_the_envelope_models_rate():
    """Over one optical cycle at constant amplitude the instantaneous rate of the UPPE (log-log table, the PPT factor at
    the envelope) averages to the cycle-averaged rate of driver_rzt for the same model name (tolerance 1e-5: the
    table's interpolation error, (h^2/8) 2 kappa^3 / 3F with h = ln(F_hi/F_lo)/8191)."""
    from ultrafastq.propagation.driver_rzt import AU_TIME, cycle_averaged_rate
    phase = (np.arange(4096) + 0.5) * np.pi / 4096
    for model in ("adk", "adk_p", "ppt_p"):
        table = uppe._RateTable(model, IP_AR, W0 * AU_TIME, 8192)
        for I in (5e17, 1.5e18, 4e18):
            F0 = np.sqrt(I / AU_INTENSITY_WM2)
            inst = np.mean(table(F0 * np.abs(np.cos(phase)), np.full(phase.size, F0)))
            ref = cycle_averaged_rate(np.array([I]), IP_AR, W0 * AU_TIME, model, n_phase=4096)[0]
            assert abs(inst / ref - 1) < 1e-5


def test_envelope_conversions_round_trip():
    """field_from_envelope and envelope_from_field are inverse for an envelope that vanishes at the window edges
    (to round-off, 1e-12)."""
    t = _grid(16, 2048)
    A = np.sqrt(1e17) * np.exp(-t**2 / (2 * (15e-15) ** 2)) * np.exp(1j * 0.3 + 1j * 1e27 * t**2)
    E = uppe.field_from_envelope(A, t, LAM)
    assert np.max(np.abs(uppe.envelope_from_field(E, t, LAM) - A)) < 1e-12 * np.abs(A).max()
    assert np.max(np.abs(np.real(uppe.analytic_signal(E)) - E)) < 1e-12 * np.abs(E).max()


def test_linear_vacuum_focused_gaussian_beam():
    """A Gaussian beam focused through 4 Rayleigh lengths: every frequency of the pulse follows the exact
    (non-paraxial) angular-spectrum integral on axis to the grid error (1e-8; the QDHT is orthogonal to 2e-9 at 64
    points), and the paraxial width w(z) and Gouy phase q(z0)/q(z) within the first-order non-paraxial bound
    40 / (k w0)^2 (from k_z = k - k_perp^2/2k - k_perp^4/8k^3 averaged over the Gaussian's angular spectrum)."""
    w0 = 50e-6
    zR = np.pi * w0**2 / LAM
    z0 = -2 * zR
    q = QDHT(64, 6 * w0 * np.sqrt(5))
    t = _grid(16, 1024)                                   # 64 periods: the 10 fs pulse vanishes at the window edges
    A = 1e9 * gaussian_driver(q.r, z0, w0, 2 * zR)[:, None] * np.exp(-t**2 / (2 * (10e-15) ** 2))[None, :]
    zs = z0 + np.arange(5) * zR
    r = uppe.propagate_uppe(uppe.field_from_envelope(A, t, LAM), t, q, zs, Gas(n2=0.0, rho_nt=0.0, plasma=False, losses=False),
                            species=None, kerr=False, record_fields=True)
    assert r["steps"] == 0 and np.max(np.abs(r["energy"] / r["energy"][0] - 1)) < 1e-13
    a = 1 / (w0**2 * (1 + 1j * z0 / zR))                    # the input profile exp(-a r^2) / (1 + i z0/zR)
    xg, wg = np.polynomial.legendre.leggauss(24)
    edges = np.linspace(0.0, 12 / (np.pi * w0), 301)

    def angular_spectrum(k, dz):
        nu = 0.5 * (edges[1:, None] - edges[:-1, None]) * (xg[None, :] + 1) + edges[:-1, None]
        ww = 0.5 * (edges[1:, None] - edges[:-1, None]) * wg[None, :]
        F = (np.pi / a) * np.exp(-np.pi**2 * nu**2 / a)
        return np.sum(ww * 2 * np.pi * F * np.exp(1j * (np.sqrt(k**2 - 4 * np.pi**2 * nu**2) - k) * dz) * nu)
    om_all = 2 * np.pi * sfft.rfftfreq(t.size, t[1] - t[0])
    wts = radial_weights(q)
    for f in (0.97, 1.0, 1.03):                               # within the pulse spectrum (1/T0 = 0.04 omega0)
        m = int(np.argmin(np.abs(r["omega"] - f * W0)))
        k = r["omega"][m] / C
        ratio = r["axis_amplitude"][:, m] / r["axis_amplitude"][0, m]
        exact = np.array([angular_spectrum(k, dz) for dz in zs - z0])
        assert np.max(np.abs(ratio - exact / exact[0])) < 1e-8
        qz0 = (k / K0) * (z0 - 1j * zR)                       # the profile is a Gaussian beam of q = (k/k0)(z - i zR)
        bound = 40 / (k * w0) ** 2
        assert np.max(np.abs(ratio - qz0 / (qz0 + zs - z0))) < bound
        mt = int(np.argmin(np.abs(om_all - r["omega"][m])))
        prof = np.abs(np.array([sfft.rfft(f_, axis=1)[:, mt] for f_ in r["fields"]])) ** 2
        w_rms = np.sqrt(2 * np.sum(wts * q.r**2 * prof, axis=1) / np.sum(wts * prof, axis=1))
        w_par = np.sqrt(2 * np.abs(qz0 + zs - z0) ** 2 / (k * (k / K0) * zR))
        assert np.max(np.abs(w_rms / w_par - 1)) < bound


def test_linear_dispersion_group_delay_and_chirp_in_argon():
    """A 6 fs (field 1/e half-width) pulse through 10 cm of argon at 5 bar, in the frame moving at c: the centroid moves
    by (k' - 1/c) L + k''' L <W^2>/2 + k^(5) L <W^4>/24, the time-frequency covariance is k'' L <W^2> + k'''' L <W^4>/6
    and the variance grows by the variance of the group delay (closed-form Sellmeier derivatives; <W^n> of the Gaussian
    spectrum).  Tolerances: ten times the first neglected terms, from the closed-form k^(6), k^(7)."""
    rho, L, T0 = 5 * uppe.BORZSONYI_DENSITY, 0.1, 6e-15
    t = _grid(16, 8192, shift=0.25)
    E0 = _pulse(t, T0, 1e9)
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], Gas(n2=0.0, rho_nt=rho, plasma=False, losses=False), species="Ar",
                            kerr=False, frame_velocity=C)
    k = uppe.dispersion_coefficients("Ar", rho, LAM, order=7)["k"]
    W2, W4, W6 = 1 / (2 * T0**2), 3 / (4 * T0**4), 15 / (8 * T0**6)
    delay = (k[1] - 1 / C) * L + k[3] * L / 2 * W2 + k[5] * L / 24 * W4
    cov = k[2] * L * W2 + k[4] * L / 6 * W4
    dvar = (k[2] * L) ** 2 * W2 + (k[3] * L / 2) ** 2 * (W4 - W2**2) + 2 * (k[2] * L) * (k[4] * L / 6) * W4
    tol_delay = 10 * abs(k[7] * L / 720 * W6)
    tol_cov = 10 * abs(k[6] * L / 120 * W6)
    tol_var = 10 * (abs(k[4] * L / 6) ** 2 * W6 + 2 * abs(k[2] * L * k[6] * L / 120) * W6 + 2 * abs(k[3] * L / 2 * k[5] * L / 24) * W6)

    def moments(E):
        wi, a = _inst_freq(E, t)
        p = a**2 / np.sum(a**2)
        tm, wm = np.sum(t * p), np.sum(wi * p)
        return tm, np.sum((t - tm) ** 2 * p), np.sum((t - tm) * (wi - wm) * p)
    m0, m1 = moments(E0), moments(r["E"])
    assert abs(m1[0] - m0[0] - delay) < tol_delay + 1e-12 * delay
    assert abs(m1[2] - m0[2] - cov) < tol_cov
    assert abs(m1[1] - m0[1] - dvar) < tol_var
    assert abs(m0[1] - T0**2 / 2) < 1e-12 * T0**2


def test_kerr_plane_wave_carrier_steepening_and_self_phase():
    """Kerr only, in vacuum, plane wave: the exact solution of dE/dz = -(1/2 eps0 c) dP/dtau is the steepened carrier
    E(L, tau) = E(0, tau - 2 eps0 n2 E^2 L) (method of characteristics), which the UPPE reproduces within three times the
    exact solution's own amplitude beyond the propagated band plus the step error (rtol 1e-10); the energy is conserved
    (de-aliased band; 1e-9), and the fundamental's phase at the peak is the CW closed form x - atan(J1(x)/J0(x)),
    x = 2 k0 n2 I L, within (omega0 T0)^-2 (the envelope correction at the peak), i.e. n2 I k0 L within that plus phi^2/6."""
    n2, I0, phi = 1e-23, 1e18, 0.02
    L = phi / (K0 * n2 * I0)
    T0 = 30e-15 / (2 * np.sqrt(np.log(2)))
    t = _grid(64, 8192)
    amp = np.sqrt(2 * I0 / (EPS0 * C))
    E0 = _pulse(t, T0, amp)
    beta = 2 * EPS0 * n2
    Ex = E0.copy()
    for _ in range(50):                                   # Newton on E - E0(tau - beta L E^2) = 0
        s = t - beta * L * Ex**2
        dE0 = amp * np.exp(-s**2 / (2 * T0**2)) * (-s / T0**2 * np.cos(W0 * s) - W0 * np.sin(W0 * s))
        step = (Ex - _pulse(s, T0, amp)) / (1 + dE0 * 2 * beta * L * Ex)
        Ex = Ex - step
        if np.max(np.abs(step)) < 1e-14 * amp:
            break
    X = np.abs(sfft.rfft(Ex))
    out_of_band = 2 * np.sum(X[t.size // 4:]) / t.size / amp       # the band stops below a quarter of the sampling rate
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], Gas(n2=n2, rho_nt=0.0, plasma=False, losses=False), species=None, rtol=1e-10)
    assert np.max(np.abs(r["E"] - Ex)) / amp < 3 * out_of_band + 1e-8
    assert abs(r["energy"][1] / r["energy"][0] - 1) < 1e-9 and abs(r["kerr_work"][1]) < 1e-12 * r["energy"][0]
    band = (0.0, 2 * W0)
    Ain = uppe.envelope_from_field(E0, t, LAM, band)
    Aout = uppe.envelope_from_field(r["E"], t, LAM, band)
    i = int(np.argmax(np.abs(Ain)))
    ph = np.angle(Aout[i] / Ain[i])
    x = 2 * K0 * n2 * I0 * L
    tol = 1 / (W0 * T0) ** 2
    assert abs(ph / (x - np.arctan(j1(x) / j0(x))) - 1) < tol
    assert abs(ph / (K0 * n2 * I0 * L) - 1) < tol + phi**2 / 6


def test_self_phase_modulation_against_the_rms_law_and_what_the_full_field_adds():
    """The module docstring: without the third harmonic and without self-steepening (a polarization (3/4) eps0 chi3
    |E_a|^2 E scaled by omega0/omega, kerr off) a plane wave in vacuum broadens by the textbook rms law sqrt(1 + 4 phi^2
    / (3 sqrt 3)) of a Gaussian pulse; the full cubic term in argon falls 10 % below it at 1.5 pi, the third harmonic's
    share, and self-steepening alone adds a few per cent."""
    n2, I0, phi = 1e-23, 1e18, 1.5 * np.pi
    T0 = 30e-15 / (2 * np.sqrt(np.log(2)))
    t = _grid(32, 4096)
    E0 = _pulse(t, T0, np.sqrt(2 * I0 / (EPS0 * C)))
    w = 2 * np.pi * sfft.rfftfreq(t.size, t[1] - t[0])
    chi = EPS0 * (4 / 3) * EPS0 * C * n2

    def spm(E, neutral, tt):                                          # the cubic term without its third harmonic
        return chi * 0.75 * np.abs(uppe.analytic_signal(E, tt)) ** 2 * E

    def spm_no_steepening(E, neutral, tt):
        scale = np.where(w > 0, W0 / np.where(w > 0, w, 1.0), 0.0)
        return sfft.irfft(sfft.rfft(spm(E, neutral, tt), axis=-1) * scale, n=E.shape[-1], axis=-1)

    def rms(E):
        S = np.abs(sfft.rfft(E)) ** 2
        b = (w > 0.5 * W0) & (w < 1.5 * W0)
        p, x = S[b] / S[b].sum(), w[b]
        return np.sqrt(p @ (x - p @ x) ** 2)

    law, L = np.sqrt(1 + 4 * phi**2 / (3 * np.sqrt(3))), phi / (K0 * n2 * I0)
    vac = Gas(n2=n2, rho_nt=0.0, plasma=False, losses=False)
    ar = Gas(n2=n2, rho_nt=2.5e25, plasma=False, losses=False)

    def ratio(gas, species, pol):
        kw = {"kerr": pol is None, "ionization": False, "rtol": 1e-8} | ({} if pol is None else {"polarization": pol})
        return rms(uppe.propagate_uppe(E0, t, None, [0.0, L], gas, species=species, **kw)["E"]) / rms(E0) / law

    assert abs(ratio(vac, None, spm_no_steepening) - 1) < 1e-4
    assert 0.01 < ratio(vac, None, spm) - 1 < 0.03                    # self-steepening alone: +2 %
    full, no_thg = ratio(ar, "Ar", None), ratio(ar, "Ar", spm)
    assert -0.12 < full - 1 < -0.08 and -0.13 < full - no_thg < -0.09    # the third harmonic's feedback: -11 %


def test_plasma_blue_shift_of_a_plane_wave():
    """Ionization (ADK, argon) and the free-electron current only, plane wave in vacuum: the fundamental's instantaneous
    frequency shifts by (k0 / 2 rho_c) d/dtau int_0^L rho_bar dz, rho_bar the cycle-averaged density (the density low-passed
    below omega0), within (omega0 sigma)^-2 + phi_max / (omega0 sigma) of the largest shift, with sigma = T0 (3 F0 /
    2 kappa^3)^(1/2) the duration of the burst train of the rate (the leading envelope corrections)."""
    I0, fwhm, phi_max = 2e18, 60e-15, 0.05
    T0 = fwhm / (2 * np.sqrt(np.log(2)))
    t = _grid(32, 8192)
    E0 = _pulse(t, T0, np.sqrt(2 * I0 / (EPS0 * C)))
    gas = Gas(n2=0.0, rho_nt=2.5e24, Ip=IP_AR, rate_model="adk", plasma=True, losses=False)
    rho_end = uppe.propagate_uppe(E0, t, None, [0.0, 1e-9], gas, species=None, kerr=False)["rho_axis"][0, -1]
    L = phi_max * 2 * RHO_C / (K0 * rho_end)
    zs = np.linspace(0.0, L, 9)
    r = uppe.propagate_uppe(E0, t, None, zs, gas, species=None, kerr=False, rtol=1e-9)
    band = (0.5 * W0, 1.5 * W0)
    w_in, a_in = _inst_freq(E0, t, band)
    w_out, _ = _inst_freq(r["E"], t, band)
    dt = t[1] - t[0]
    rho = r["rho_axis"]
    drho = np.zeros_like(rho)
    drho[:, 1:-1] = (rho[:, 2:] - rho[:, :-2]) / (2 * dt)
    X = sfft.rfft(drho, axis=1)
    X[:, 2 * np.pi * sfft.rfftfreq(t.size, dt) >= W0] = 0.0
    from scipy.integrate import simpson
    shift = K0 / (2 * RHO_C) * simpson(sfft.irfft(X, n=t.size, axis=1), x=zs, axis=0)
    F0 = np.sqrt(I0 / AU_INTENSITY_WM2)                                       # peak field, a.u.
    sigma = T0 * np.sqrt(3 * F0 / (2 * (2 * IP_AR) ** 1.5))
    tol = 1 / (W0 * sigma) ** 2 + phi_max / (W0 * sigma)
    sel = a_in > 0.1 * a_in.max()
    assert np.max(shift[sel]) > 0.5 * phi_max / (np.sqrt(2 * np.pi) * sigma)    # half the shift of a Gaussian density rise
    assert np.max(np.abs(w_out - w_in - shift)[sel]) < tol * np.max(np.abs(shift[sel]))


def test_uniform_collisional_plasma_is_the_exact_transfer_function():
    """A pre-formed uniform plasma (no ionization) with Drude collisions, plane wave in vacuum: every frequency is
    multiplied by exp(-(omega_p^2 L / 2c) / (nu_c - i omega)) exactly (phase 2.25 rad and 1 % absorption at omega0;
    tolerance 1e-8 at rtol 1e-10); without collisions the energy is conserved (1e-9)."""
    t = _grid(16, 2048)
    E0 = _pulse(t, 20e-15, 1e9)
    rho0, tau_c, L = 1e24, 100e-15, 1e-3
    gas = Gas(n2=0.0, rho_nt=2.5e25, plasma=True, losses=False)
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], gas, species=None, kerr=False, ionization=False, electron_density0=rho0,
                            collision_time=tau_c, rtol=1e-10)
    wp2 = QE**2 * rho0 / (EPS0 * ME)
    exact = np.exp(-(wp2 * L / (2 * C)) / (1 / tau_c - 1j * r["omega"]))
    a0 = r["axis_amplitude"][0]
    sel = np.abs(a0) > 1e-3 * np.abs(a0).max()
    assert np.max(np.abs(r["axis_amplitude"][1] / a0 - exact)[sel]) < 1e-8
    r2 = uppe.propagate_uppe(E0, t, None, [0.0, L], gas, species=None, kerr=False, ionization=False, electron_density0=rho0, rtol=1e-10)
    assert abs(r2["energy"][1] / r2["energy"][0] - 1) < 1e-9


def test_additional_polarization_of_a_linear_susceptibility():
    """The hook for further sources (e.g. response tables): P = eps0 dchi E (rho_neutral / rho_nt) without ionization is
    a linear susceptibility, which the UPPE propagates exactly as exp(i omega dchi L / 2c) in vacuum (3.9 rad at omega0;
    tolerance 1e-8 at rtol 1e-10) with no net work (energy within 1e-9)."""
    t = _grid(16, 2048)
    E0 = _pulse(t, 20e-15, 1e9)
    dchi, L, rho_nt = 1e-3, 1e-3, 2.5e25
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], Gas(n2=0.0, rho_nt=rho_nt, plasma=False, losses=False), species=None,
                            kerr=False, rtol=1e-10, polarization=lambda E, neutral, tt: EPS0 * dchi * E * neutral / rho_nt)
    exact = np.exp(1j * r["omega"] * dchi * L / (2 * C))
    a0 = r["axis_amplitude"][0]
    sel = np.abs(a0) > 1e-3 * np.abs(a0).max()
    assert np.max(np.abs(r["axis_amplitude"][1] / a0 - exact)[sel]) < 1e-8
    assert abs(r["energy"][1] / r["energy"][0] - 1) < 1e-9 and abs(r["polarization_work"][1]) < 1e-9 * r["energy"][0]


def test_energy_theorem_and_ionization_bookkeeping():
    """dU/dz = -int int E (dP/dt + J): (a) a focused beam in argon with Kerr, the Sellmeier index and a pre-formed plasma
    conserves its energy (1e-8 at rtol 1e-9); (b) a plane wave with Kerr, ionization, plasma and losses loses exactly the
    works integrated along z (1e-8), the ionization energy is I_p times the electrons created (1e-8: the spectral
    cumulative of the rate), and the work of the free-electron current over a thin slab is the drift energy
    (e^2 / 2 m) int rho' (int_tau^inf E)^2 of electrons born at rest (1e-4, the aliasing of the rate's bursts at 32
    samples per cycle)."""
    w0 = 40e-6
    zR = np.pi * w0**2 / LAM
    q = QDHT(32, 5 * w0 * np.sqrt(2))
    t = _grid(16, 512)
    A = np.sqrt(3e17) * gaussian_driver(q.r, -zR, w0, 2 * zR)[:, None] * np.exp(-t**2 / (2 * (10e-15) ** 2))[None, :]
    gas = Gas(n2=1e-23, rho_nt=2.5e25, plasma=True, losses=False)
    r = uppe.propagate_uppe(uppe.field_from_envelope(A, t, LAM), t, q, [0.0, zR, 2 * zR], gas, species="Ar", ionization=False,
                            electron_density0=1e23, rtol=1e-9)
    assert r["peak_intensity"][1] > 1.5 * r["peak_intensity"][0]          # through the focus
    assert np.max(np.abs(r["energy"] / r["energy"][0] - 1)) < 1e-8
    # (b) plane wave with everything
    T0 = 30e-15 / (2 * np.sqrt(np.log(2)))
    t = _grid(32, 4096)
    I0 = 2e18
    E0 = _pulse(t, T0, np.sqrt(2 * I0 / (EPS0 * C)))
    gas = Gas(n2=1e-24, rho_nt=2.5e24, Ip=IP_AR, rate_model="adk", plasma=True, losses=True)
    L = 2e-4
    r = uppe.propagate_uppe(E0, t, None, [0.0, L / 2, L], gas, species="Ar", rtol=1e-9)
    works = r["kerr_work"] + r["ionization_energy"] + r["plasma_work"]
    assert np.max(np.abs(r["energy"][0] - r["energy"] - works)) < 1e-8 * r["energy"][0]
    assert r["ionization_energy"][-1] > 1e-4 * r["energy"][0]
    assert abs(IP_AR * HARTREE_J * r["electrons"][-1] / r["ionization_energy"][-1] - 1) < 1e-8
    dz = 1e-9
    gp = Gas(n2=0.0, rho_nt=2.5e24, Ip=IP_AR, rate_model="adk", plasma=True, losses=False)
    s = uppe.propagate_uppe(E0, t, None, [0.0, dz], gp, species=None, kerr=False, rtol=1e-12)
    from ultrafastq.semiclassical.sfa import adk_rate_absolute
    w = adk_rate_absolute(np.abs(E0) / uppe.E_AU, IP_AR) / 2.4188843265857e-17
    rho = s["rho_axis"][0]
    om = 2 * np.pi * sfft.rfftfreq(t.size, t[1] - t[0])
    G = np.zeros(om.size, complex)
    G[1:] = sfft.rfft(E0)[1:] / (1j * om[1:])
    G[-1] = 0.0
    prim = sfft.irfft(G, n=t.size)
    tail = prim[-1] - prim                                        # int_tau^end E dt (the field has no zero frequency)
    drift = QE**2 / (2 * ME) * np.sum(w * (2.5e24 - rho) * tail**2) * (t[1] - t[0])
    assert abs(s["plasma_work"][1] / dz / drift - 1) < 1e-4


def _peak(y, t):
    """The maximum of a sampled, locally Gaussian peak: the parabola through log y at the largest sample."""
    i = int(np.argmax(y))
    lm, l0, lp = np.log(y[i - 1]), np.log(y[i]), np.log(y[i + 1])
    return float(np.exp(l0 - (lp - lm) ** 2 / (8 * (lp - 2 * l0 + lm))))


def _envelope_and_driver_runs(fwhm, rho_nt):
    """UPPE (driver band, the envelope model's dispersion) and propagate_driver for a focused argon jet."""
    T0 = fwhm / (2 * np.sqrt(np.log(2)))
    w0, L, I0 = 100e-6, 0.02, 1.2e18
    zR = np.pi * w0**2 / LAM
    q = QDHT(32, 3.5 * w0 * np.sqrt(1 + (L / 2 / zR) ** 2))
    gas = Gas(n2=1e-24, k2=2e-30, rho_nt=rho_nt, Ip=IP_AR, rate_model="adk", plasma=True, losses=True)
    nt = int(2 ** np.ceil(np.log2(12 * T0 / (PERIOD / 16))))
    t = _grid(16, nt)
    prof = np.sqrt(I0) * gaussian_driver(q.r, -L / 2, w0, 2 * zR)
    zo = -L / 2 + np.linspace(0, L, 5)
    u = uppe.propagate_uppe(uppe.field_from_envelope(prof[:, None] * np.exp(-t**2 / (2 * T0**2))[None, :], t, LAM), t, q, zo,
                            gas, dispersion="gvd", omega_window=(0.25 * W0, 1.75 * W0), rtol=1e-6, record_fields=True)
    Iu = np.array([_peak(np.abs(uppe.envelope_from_field(f[0], t, LAM)) ** 2, t) for f in u["fields"]])
    td = (np.arange(nt // 2) - nt // 4) * 2 * (t[1] - t[0])
    d = propagate_driver(prof[:, None] * np.exp(-td**2 / (2 * T0**2))[None, :], td, q, -L / 2 + np.linspace(0, L, 101), gas,
                         wavelength=LAM, record_every=25, record_fields="full")
    Id = np.array([_peak(np.abs(a[0]) ** 2, td) for a in d["A_full"]])
    phases = K0 * L * np.max(d["rho_max"]) / (2 * RHO_C) + K0 * gas.n2 * I0 * L
    return {"dI": np.max(np.abs(Iu / Id - 1)), "bound": phases / (W0 * T0), "U0": u["energy"][0],
            "dU": (u["energy"] - u["energy"][0]) - (d["energy"] - d["energy"][0]) * u["energy"][0] / d["energy"][0],
            "plasma_work": u["plasma_work"], "ion_u": u["ionization_energy"], "ion_d": d["ionization_energy"] * u["energy"][0] / d["energy"][0],
            "wT": W0 * T0}


def test_envelope_limit_against_the_rzt_driver():
    """Cell uppe-envelope-limit (against (r, z, t)): for a focused 0.1-bar argon jet at 1.2e14 W/cm^2 (Kerr, plasma and
    losses), the UPPE in the driver band with the envelope model's dispersion approaches propagate_driver as 1 / (omega0
    T) at fixed nonlinear phases (rho_nt T fixed): the on-axis peak intensity differs by less than (phi_plasma +
    phi_Kerr) / (omega0 T0) and the difference halves (ratio 0.35-0.65) from 20 to 40 fs; the energies differ by the
    free-electron (drift) work, which the envelope model omits, within U_ion / (omega0 T0); the ionization energies
    agree within 1 / (omega0 T0)."""
    a = _envelope_and_driver_runs(20e-15, 5e24)
    b = _envelope_and_driver_runs(40e-15, 2.5e24)
    for c in (a, b):
        assert c["dI"] < c["bound"]
        assert np.max(np.abs(c["dU"] + c["plasma_work"])) < c["ion_u"][-1] / c["wT"]
        assert abs(c["ion_u"][-1] / c["ion_d"][-1] - 1) < 1 / c["wT"]
    assert 0.35 < b["dI"] / a["dI"] < 0.65
