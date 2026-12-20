# %% [markdown]
# The driver changes as it crosses the medium: the gas disperses it, the Kerr effect gives it a nonlinear phase, and the
# electrons it frees refract it, blue-shift it and take its energy. `propagation.uppe` propagates the real field
# $E(r, t)$ of a cylindrically symmetric pulse, carrier included, with the unidirectional pulse propagation equation
# (UPPE; Kolesik and Moloney, PRE 70, 036604 (2004); Couairon et al., Eur. Phys. J. ST 199, 5 (2011)): for every
# transverse wavenumber $k_\perp$ and frequency $\omega$,
#
# $$\partial_z \hat E = i\,(k_z - \omega/v)\,\hat E + \frac{i\omega^2}{2\varepsilon_0 c^2 k_z}\,\hat P
#   - \frac{\omega}{2\varepsilon_0 c^2 k_z}\,\hat J, \qquad k_z = \sqrt{k(\omega)^2 - k_\perp^2},$$
#
# in the frame moving at $v$, with the Kerr polarization $P = \varepsilon_0\chi^{(3)}E^3$, the Drude current of the free
# electrons, and the ionization-loss current. The linear part is exact; the nonlinear part uses an adaptive
# Dormand-Prince step. The scheme keeps the energy theorem
# $U(0) - U(z) = W_\mathrm{Kerr} + W_\mathrm{ionization} + W_\mathrm{plasma}$, which the result books.
#
# **Validation status.** Every closed form below is a check of the validation record `engines_uppe`. Against the
# independent code Luna.jl the UPPE agrees to $1.7\times10^{-3}$ at Luna's tolerance; the decisive comparison at a
# tighter Luna tolerance is pending the requested long runs (`docs/capabilities.md`), so no tighter agreement is
# claimed here.
#
# **You will learn**
# - the dispersion of a gas from its Sellmeier index, and a short pulse broadened by it;
# - self-phase modulation: its closed form at small phase, the rms law, and what the full field adds to it;
# - ionization, the plasma blue shift and the energy books of the UPPE;
# - intensity clamping in a focus;
# - Maker fringes of second-harmonic generation in a thick crystal (`solids.maxwell_thick`) and the grid's own
#   dispersion.
#
# Library modules used: `ultrafastq.propagation` (`uppe`, `driver_rzt`, `hankel`, `harmonic_rz`),
# `ultrafastq.solids` (`maxwell_thick`, `sellmeier`), `ultrafastq.viz`.

# %%
import math
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.propagation import uppe
from ultrafastq.propagation.driver_rzt import C, EPS0, HARTREE_J, Gas
from ultrafastq.propagation.phasematching import GAS_DELTA_N_800
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
lam = 800e-9
w0c = 2 * np.pi * C / lam                                  # carrier frequency (rad/s)
k0 = w0c / C

# %% [markdown]
# The run of section 5 as `viz.setup` draws it: an 800 nm pulse that would reach $10^{15}$ W/cm$^2$ in a vacuum
# focus, focused into argon at 0.1 bar, the UPPE's `Gas` with the Kerr effect ($n_2 = 10^{-24}$ m$^2$/W), ADK
# ionization, the plasma and its losses, and a spectrometer for the driver itself. The focus is drawn for
# orientation (°): the UPPE takes the focused field as its input.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.measure import Spectrometer
from ultrafastq.utils import intensity_wcm2_to_E0_au

viz.setup(CoherentDriver(), viz.optics.focus(), Gas(n2=1e-24, rho_nt=2.5e24, Ip=0.5792, rate_model="adk", plasma=True,
                                                    losses=True),
          Spectrometer(), run={"E0": intensity_wcm2_to_E0_au(1e15), "omega": 45.5634 / 800})

# %% [markdown]
# ## 1. The dispersion of a gas
#
# The UPPE takes the two-term Sellmeier index of Börzsönyi et al. (Appl. Opt. 47, 4856 (2008)) at 1 bar and 273.15 K,
# scaled with the density (`uppe.BORZSONYI_DENSITY` = $2.652\times10^{25}\ \mathrm{m^{-3}}$).
# `dispersion_coefficients` returns the Taylor coefficients $k^{(m)} = d^m k/d\omega^m$ in closed form: $k^{(1)}$ is the
# inverse group velocity and $k^{(2)}$ the group-velocity dispersion (GVD).

# %%
print(f"{'gas':>4s} {'n - 1 (Sellmeier)':>18s} {'library value':>14s} {'ratio - 1':>10s}")
ratios = {}
for g in ("He", "Ne", "Ar", "Kr"):
    n1 = float(uppe.gas_index(w0c, g, uppe.BORZSONYI_DENSITY)) - 1
    ratios[g] = n1 / GAS_DELTA_N_800[g] - 1
    print(f"{g:>4s} {n1:18.4e} {GAS_DELTA_N_800[g]:14.2e} {ratios[g]:+10.4f}")
disp = uppe.dispersion_coefficients("Ar", uppe.BORZSONYI_DENSITY, lam, order=4)
print(f"argon at 1 bar, 800 nm: group index {disp['n_group']:.6f}, GVD k'' = {disp['k'][2] * 1e30:.2f} fs^2/m, "
      f"k''' = {disp['k'][3] * 1e45:.2f} fs^3/m")

# %% [markdown]
# ## 2. A short pulse through 10 cm of argon at 5 bar
#
# A 6 fs pulse (field $\propto e^{-t^2/2T_0^2}$, $T_0 = 6$ fs) crosses 10 cm of argon at 5 bar without nonlinearity,
# in the frame that moves at $c$. The UPPE then reduces to the exact exponential of the dispersion operator. Three
# moments of the pulse follow from the Taylor coefficients: the delay of its centroid behind a pulse in vacuum
# $(k' - 1/c)L$, the time-frequency covariance (the chirp) $k''L\langle\Omega^2\rangle$, and the growth of its
# variance, $(k''L)^2\langle\Omega^2\rangle$ plus third- and fourth-order terms
# ($\langle\Omega^2\rangle = 1/2T_0^2$ for this pulse). We read the moments from the analytic signal.

# %%
def moments(E, t):
    """Centroid, variance and time-frequency covariance of |E_a|^2, with the instantaneous frequency of E_a."""
    om = 2 * np.pi * np.fft.rfftfreq(t.size, t[1] - t[0])
    Ea = uppe.analytic_signal(E, t)
    dEa = uppe.analytic_signal(np.fft.irfft(np.fft.rfft(E) * (1j * om), n=t.size), t)
    a2 = np.abs(Ea) ** 2
    w_inst = -np.imag(np.conj(Ea) * dEa) / np.where(a2 > 0, a2, 1.0)
    p = a2 / a2.sum()
    tm, wm = np.sum(t * p), np.sum(w_inst * p)
    return tm, np.sum((t - tm) ** 2 * p), np.sum((t - tm) * (w_inst - wm) * p)


rho5, L5, T0 = 5 * uppe.BORZSONYI_DENSITY, 0.1, 6e-15
t = (np.arange(8192) - 2048) * lam / C / 16
E_in = 1e9 * np.exp(-t**2 / (2 * T0**2)) * np.cos(w0c * t)
lin = uppe.propagate_uppe(E_in, t, None, [0.0, L5], Gas(n2=0.0, rho_nt=rho5, plasma=False, losses=False), species="Ar",
                          kerr=False, frame_velocity=C)
k = uppe.dispersion_coefficients("Ar", rho5, lam, order=7)["k"]
W2, W4 = 1 / (2 * T0**2), 3 / (4 * T0**4)
delay = (k[1] - 1 / C) * L5 + k[3] * L5 / 2 * W2 + k[5] * L5 / 24 * W4
cov = k[2] * L5 * W2 + k[4] * L5 / 6 * W4
dvar = (k[2] * L5) ** 2 * W2 + (k[3] * L5 / 2) ** 2 * (W4 - W2**2) + 2 * (k[2] * L5) * (k[4] * L5 / 6) * W4
(m0, v0, c0), (m1, v1, c1) = moments(E_in, t), moments(lin["E"], t)
fs = 1e15
print(f"steps of the adaptive integrator: {lin['steps']} (a linear run is one exact exponential)")
print(f"delay:      UPPE {(m1 - m0) * fs:.4f} fs, closed form {delay * fs:.4f} fs")
print(f"covariance: UPPE {c1 - c0:.6f}, closed form {cov:.6f}   (dimensionless)")
print(f"variance:   UPPE {(v1 - v0) * fs**2:.4f} fs^2, closed form {dvar * fs**2:.4f} fs^2   "
      f"(GDD k''L = {k[2] * L5 * fs**2:.2f} fs^2)")

# %% [markdown]
# The pulse falls almost half a picosecond behind a vacuum pulse, and its GDD of 9.8 fs² stretches it only slightly:
# $T_0^2$ = 36 fs² against a variance growth of 1.3 fs². The plot shows the envelope before and after, centred on the
# moving pulse.

# %%
A_in = np.abs(uppe.envelope_from_field(E_in, t, lam)) ** 2
A_out = np.abs(uppe.envelope_from_field(lin["E"], t, lam)) ** 2
fig, ax = plt.subplots()
ax.plot((t - m0) * fs, A_in / A_in.max(), label="input")
ax.plot((t - m1) * fs, A_out / A_in.max(), label=f"after 10 cm (delayed by {(m1 - m0) * fs:.0f} fs)")
ax.set(xlim=(-25, 25), xlabel="time from the centroid (fs)", ylabel="$|A|^2$ (input peak = 1)",
       title="6 fs pulse, 10 cm of argon at 5 bar")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 3. Self-phase modulation
#
# The Kerr effect adds the phase $k_0 n_2 I(t) z$ to the pulse, which broadens its spectrum. For a plane wave in vacuum
# with Kerr alone, the UPPE has an exact solution (the steepened carrier, method of characteristics), and the phase of
# its fundamental at the pulse peak is $x - \arctan[J_1(x)/J_0(x)]$ with $x = 2k_0 n_2 I z$, which tends to
# $k_0 n_2 I z$; the record checks it at a phase of 0.02 rad, to the first neglected order $1/(\omega_0 T_0)^2$.

# %%
from scipy.special import j0, j1

n2, I0 = 1e-23, 1e18                                       # m^2/W (argon at 1 bar); W/m^2 = 1e14 W/cm^2
T0k = 30e-15 / (2 * np.sqrt(np.log(2)))                    # 30 fs FWHM in intensity
tk = (np.arange(4096) - 2048) * lam / C / 32
Ek = np.sqrt(2 * I0 / (EPS0 * C)) * np.exp(-tk**2 / (2 * T0k**2)) * np.cos(w0c * tk)
phi_small = 0.02
Lk = phi_small / (k0 * n2 * I0)
kerr = uppe.propagate_uppe(Ek, tk, None, [0.0, Lk], Gas(n2=n2, rho_nt=0.0, plasma=False, losses=False), species=None,
                           rtol=1e-10)
band = (0.0, 2 * w0c)
A0, A1 = uppe.envelope_from_field(Ek, tk, lam, band), uppe.envelope_from_field(kerr["E"], tk, lam, band)
ipk = int(np.argmax(np.abs(A0)))
phase = float(np.angle(A1[ipk] / A0[ipk]))
x = 2 * k0 * n2 * I0 * Lk
cw = x - math.atan(j1(x) / j0(x))
print(f"nonlinear phase at the peak: UPPE {phase:.8f} rad, closed form {cw:.8f} rad, k0 n2 I z = {phi_small}")
print(f"relative difference {phase / cw - 1:+.1e} (first neglected order {1 / (w0c * T0k) ** 2:.1e})")

# %% [markdown]
# At larger phases the spectrum develops the fringes of self-phase modulation: two frequencies of the pulse carry the
# same instantaneous frequency and interfere, giving about $\phi_\mathrm{max}/\pi + 1/2$ peaks. Here the pulse crosses
# argon at 1 bar (with its dispersion, which keeps the third harmonic phase-mismatched) to peak phases of $1.5\pi$ and
# $2.5\pi$. The Kerr term does no net work, so the energy is conserved to the step tolerance.

# %%
from scipy.signal import find_peaks

tl = (np.arange(16384) - 8192) * lam / C / 32                 # a longer window: finer frequency grid
El = np.sqrt(2 * I0 / (EPS0 * C)) * np.exp(-tl**2 / (2 * T0k**2)) * np.cos(w0c * tl)
fig, ax = plt.subplots()
spm = {}
for phi in (1.5 * np.pi, 2.5 * np.pi):
    run = uppe.propagate_uppe(El, tl, None, [0.0, phi / (k0 * n2 * I0)],
                              Gas(n2=n2, rho_nt=uppe.BORZSONYI_DENSITY, plasma=False, losses=False), species="Ar",
                              ionization=False, rtol=1e-8)
    om = run["omega"]
    sel = (om > 0.8 * w0c) & (om < 1.2 * w0c)
    S = run["spectrum"][1][sel]
    peaks, _ = find_peaks(S, height=0.1 * S.max())
    spm[phi] = {"peaks": len(peaks), "energy": run["energy"][1] / run["energy"][0] - 1,
                "kerr_work": run["kerr_work"][1] / run["energy"][0]}
    ax.plot(om[sel] / w0c, S / S.max(), label=f"$\\phi_\\mathrm{{max}} = {phi / np.pi:.1f}\\pi$ ({phi / (k0 * n2 * I0) * 100:.0f} cm)")
S_in = run["spectrum"][0][sel]
ax.plot(om[sel] / w0c, S_in / S_in.max(), "k:", label="input")
ax.set(xlim=(0.85, 1.15), xlabel="$\\omega / \\omega_0$", ylabel="spectral energy (normalized)",
       title="Self-phase modulation, 30 fs at $10^{14}$ W/cm$^2$ in argon")
ax.legend(fontsize=9)
fig.tight_layout()
for phi, v in spm.items():
    print(f"phi_max = {phi / np.pi:.1f} pi: {v['peaks']} spectral peaks, energy change {v['energy']:+.1e}, "
          f"Kerr work / U = {v['kerr_work']:+.1e}")

# %% [markdown]
# ### The rms broadening against the textbook law
#
# For pure SPM of a Gaussian pulse the rms spectral width grows as
#
# $$\frac{\delta\omega_\mathrm{rms}}{\delta\omega_\mathrm{rms}(0)} = \sqrt{1 + \frac{4}{3\sqrt3}\,\phi_\mathrm{max}^2},$$
#
# where $4/(3\sqrt3)$ is the shape factor of a Gaussian in time. The UPPE carries two terms that this law leaves out:
#
# - the third harmonic of $E^3$, $\tfrac14\mathrm{Re}\,E_a^3$. The gas dispersion puts it out of phase (mismatch
#   $\Delta k_\mathrm{THG} = k(3\omega_0) - 3k(\omega_0)$), and it feeds back on the phase of the fundamental;
# - self-steepening, the factor $\omega$ in the source term.
#
# The `polarization` hook (with `kerr=False`) removes them one at a time. $P = \tfrac34\varepsilon_0\chi^{(3)}|E_a|^2E$
# has no third harmonic, and scaling its spectrum by $\omega_0/\omega$ removes self-steepening. The rms width is taken
# over the band $0.5$-$1.5\,\omega_0$, for the 30 fs pulse above in argon at $2.5\times10^{25}$ m$^{-3}$ and in vacuum.

# %%
from numpy.fft import irfft, rfft, rfftfreq

chi3 = EPS0 * (4 / 3) * EPS0 * C * n2                       # the UPPE's eps0 chi3 for this n2
wk = 2 * np.pi * rfftfreq(tk.size, tk[1] - tk[0])
no_ss = np.where(wk > 0, w0c / np.where(wk > 0, wk, 1.0), 0.0)


def p_no_thg(E, neutral, t):
    """The cubic polarization without its third harmonic: (3/4) eps0 chi3 |E_a|^2 E."""
    return chi3 * 0.75 * np.abs(uppe.analytic_signal(E, t)) ** 2 * E


def p_pure_spm(E, neutral, t):
    """The same with its spectrum scaled by omega0/omega: no self-steepening either."""
    return irfft(rfft(p_no_thg(E, neutral, t), axis=-1) * no_ss, n=E.shape[-1], axis=-1)


def rms_width(E):
    S = np.abs(rfft(E)) ** 2
    b = (wk > 0.5 * w0c) & (wk < 1.5 * w0c)
    p, x = S[b] / S[b].sum(), wk[b]
    return float(np.sqrt(p @ (x - p @ x) ** 2))


def broadening(phi, gas, species, pol=None):
    kw = {"kerr": pol is None, "ionization": False, "rtol": 1e-8} | ({} if pol is None else {"polarization": pol})
    out = uppe.propagate_uppe(Ek, tk, None, [0.0, phi / (k0 * n2 * I0)], gas, species=species, **kw)["E"]
    return rms_width(out) / rms_width(Ek)


def spm_law(phi):
    return np.sqrt(1 + 4 * phi**2 / (3 * np.sqrt(3)))


argon = Gas(n2=n2, rho_nt=2.5e25, plasma=False, losses=False)
vacuum = Gas(n2=n2, rho_nt=0.0, plasma=False, losses=False)
k_thg = uppe.gas_wavenumber(np.array([w0c, 3 * w0c]), "Ar", 2.5e25)
dk_thg = float(np.real(k_thg[1] - 3 * k_thg[0]))
print(f"argon: third-harmonic mismatch {dk_thg:.0f} /m, against k0 n2 I0 = {k0 * n2 * I0:.0f} /m")
print(f"{'phi_max':>8s} {'law':>6s} {'UPPE':>6s} {'UPPE/law-1':>11s} {'third harm.':>12s} {'self-steep.':>12s} {'GVD':>7s} "
      f"{'vacuum, pure SPM/law-1':>23s}")
parts = {}
for phi in (0.5 * np.pi, 1.5 * np.pi, 2.5 * np.pi):
    full, no_thg, pure = (broadening(phi, argon, "Ar", pol) for pol in (None, p_no_thg, p_pure_spm))
    vac = broadening(phi, vacuum, None, p_pure_spm)
    law = spm_law(phi)
    parts[phi] = {"ratios": (full, no_thg, pure, vac), "full": full / law - 1, "thg": (full - no_thg) / law,
                  "ss": (no_thg - pure) / law, "gvd": pure / law - 1, "vacuum": vac / law - 1}
    v = parts[phi]
    print(f"{phi / np.pi:6.1f}pi {law:6.3f} {full:6.3f} {v['full']:+11.1%} {v['thg']:+12.1%} {v['ss']:+12.1%} {v['gvd']:+7.1%} "
          f"{v['vacuum']:+23.1e}")
fig, ax = plt.subplots()
ph = np.linspace(0.0, 2.6 * np.pi, 200)
ax.plot(ph / np.pi, spm_law(ph), "k", lw=1, label="pure SPM law")
for i, (mk, lab) in enumerate((("o", "UPPE, argon"), ("s", "no third harmonic, argon"),
                               ("^", "pure SPM, argon (GVD only)"), ("x", "pure SPM, vacuum"))):
    ax.plot([phi / np.pi for phi in parts], [v["ratios"][i] for v in parts.values()], mk, ms=6, mfc="none", label=lab)
ax.set(xlabel="$\\phi_\\mathrm{max}/\\pi$", ylabel="rms width / input rms width", title="SPM broadening against the law")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Each part is the change when one term is removed, so the parts add up to the deviation. In vacuum, without the third
# harmonic and self-steepening, the UPPE follows the law to $2\times10^{-8}$. In argon the full UPPE broadens
# 6-10 % less than the law, mostly because of the third harmonic: it takes 6 %, 11 % and 13 % off at the three phases.
# Self-steepening adds 0.2 %, 2 % and 5 %, and the gas's group-velocity dispersion takes 0.1 %, 0.9 % and 2.4 % off.
# The third harmonic's part falls roughly as $1/\Delta k_\mathrm{THG}$ when the mismatch is larger (the `uppe` module
# docstring gives 4 % at four times this mismatch). In vacuum with the full cubic term the third harmonic is
# phase-matched, and a plane-wave carrier steepens into a shock at $k_0 n_2 I_0 z = 1/4$, where no envelope law applies.

# %% [markdown]
# ## 4. Ionization, the plasma and the energy books
#
# At $2\times10^{14}$ W/cm² a 30 fs pulse ionizes about 15 % of the argon atoms (ADK rates). The free electrons lower
# the refractive index while their density grows during the pulse, which shifts the light to the blue, and the pulse
# pays the ionization energy $I_p$ per electron plus the drift energy of the electrons. We propagate a plane wave
# through 2 mm of argon at 0.1 bar with Kerr, ionization, plasma and losses, and check the books: the energy lost
# equals the booked works, and the ionization energy is $I_p$ times the electrons created.

# %%
gas_i = Gas(n2=1e-24, rho_nt=2.5e24, Ip=0.5792, rate_model="adk", plasma=True, losses=True)
zs = np.linspace(0.0, 2e-3, 5)
ion = uppe.propagate_uppe(np.sqrt(2 * 2e18 / (EPS0 * C)) * np.exp(-tk**2 / (2 * T0k**2)) * np.cos(w0c * tk), tk, None, zs,
                          gas_i, species="Ar", rtol=1e-9)
U = ion["energy"]
works = ion["kerr_work"] + ion["ionization_energy"] + ion["plasma_work"]
theorem = float(np.max(np.abs(U[0] - U - works)) / U[0])
per_electron = float(ion["ionization_energy"][-1] / (0.5792 * HARTREE_J * ion["electrons"][-1]))
om = ion["omega"]
centroid = [float(np.sum(om * S) / np.sum(S)) for S in ion["spectrum"]]
print(f"{'z (mm)':>7s} {'ionized':>8s} {'U/U0':>9s} {'ionization':>11s} {'plasma work':>12s} {'mean frequency shift':>21s}")
for i, zz in enumerate(zs):
    print(f"{1e3 * zz:7.2f} {float(ion['rho_final'][i].ravel()[0]) / 2.5e24:8.4f} {U[i] / U[0]:9.5f} "
          f"{ion['ionization_energy'][i] / U[0]:11.2e} {ion['plasma_work'][i] / U[0]:12.2e} {(centroid[i] - centroid[0]) / w0c:+20.2%}")
print(f"energy theorem: max |U(0) - U(z) - works| / U(0) = {theorem:.1e}")
print(f"ionization energy / (I_p x electrons) = {per_electron:.9f}")

# %% [markdown]
# The ionized fraction falls along the medium because the pulse loses energy and shifts to the blue; the mean frequency
# rises by 1.6 % of the carrier over 2 mm.
#
# ## 5. Intensity clamping in a focus
#
# Focusing harder does not raise the intensity in a gas without bound: once the gas ionizes, the plasma defocuses the
# beam and the peak intensity clamps near the intensity that ionizes the gas within the pulse. Here a 12 fs pulse
# focused to $w_0 = 40\ \mu$m in 0.1 bar of argon would reach $10^{15}$ W/cm² at the focus in vacuum (and twice that
# with Kerr self-focusing). The radial grid is a quasi-discrete Hankel transform; we compare 48 and 64 radial points to
# see that the clamped intensity is resolved.

# %%
from ultrafastq.propagation.hankel import QDHT
from ultrafastq.propagation.harmonic_rz import gaussian_driver

w0b = 40e-6
zR = np.pi * w0b**2 / lam
tb = (np.arange(512) - 256) * lam / C / 16
zb = np.linspace(0.0, 2 * zR, 9)                           # from z_R before the focus to z_R after it
focus = {}
for label, plasma, n_r in (("Kerr only", False, 48), ("Kerr and plasma", True, 48), ("Kerr and plasma, 64 points", True, 64)):
    qb = QDHT(n_r, 5 * w0b * np.sqrt(2))
    A = np.sqrt(1e19) * gaussian_driver(qb.r, -zR, w0b, 2 * zR)[:, None] * np.exp(-tb**2 / (2 * (12e-15) ** 2))[None, :]
    gas_b = Gas(n2=1e-24, rho_nt=2.5e24, Ip=0.5792, rate_model="adk", plasma=plasma, losses=plasma)
    run = uppe.propagate_uppe(uppe.field_from_envelope(A, tb, lam), tb, qb, zb, gas_b, species="Ar", ionization=plasma,
                              rtol=1e-6)
    books = run["kerr_work"] + run["ionization_energy"] + run["plasma_work"]
    focus[label] = {"peak": np.array(run["peak_intensity"]) / 1e18,
                    "theorem": float(np.max(np.abs(run["energy"][0] - run["energy"] - books)) / run["energy"][0]),
                    "loss": float(1 - run["energy"][-1] / run["energy"][0])}
fig, ax = plt.subplots()
for label, v in focus.items():
    ax.plot((zb - zR) / zR, v["peak"], "o-" if "64" not in label else "x--", ms=4, label=label)
ax.plot((zb - zR) / zR, 10.0 / (1 + ((zb - zR) / zR) ** 2), "k:", label="vacuum focus")
ax.set(yscale="log", xlabel="z / $z_R$ (focus at 0)", ylabel="on-axis peak intensity ($10^{14}$ W/cm$^2$)",
       title="12 fs, $w_0$ = 40 $\\mu$m, argon at 0.1 bar")
ax.legend(fontsize=9, loc="center right")
fig.tight_layout()
for label, v in focus.items():
    print(f"{label:28s}: peak at the focus {v['peak'][4]:6.2f}e14 W/cm^2, energy lost {abs(100 * v['loss']):.1f} %, "
          f"energy theorem {v['theorem']:.1e}")

# %% [markdown]
# ## 6. Thick crystals: Maker fringes of the second harmonic
#
# `solids.maxwell_thick` propagates Maxwell's equations on a Yee grid through crystals of any thickness, with the
# multi-pole dispersion of a Sellmeier formula and instantaneous $\chi^{(2)}$ and $\chi^{(3)}$.
# `harmonic_vs_closed_form` runs the second harmonic of a 1.064 μm plane wave in LiNbO₃ (extraordinary ray, the
# Sellmeier poles of Zelmon et al.; $d_{33}$ = 25.2 pm/V of Shoji et al.) and records it at 41 depths. Undepleted, it
# must follow the grid's exact steady state, and the Maker law $L^2\mathrm{sinc}^2(\Delta k L/2)$ with the phase
# mismatch of the grid. The grid's own dispersion differs from the crystal's at second order in the cell size, so the
# coherence length of the grid approaches the crystal's (3.41 μm) only as the grid is refined: a phase-sensitive
# result needs $|k_\mathrm{grid} - k|\,L \ll 1$.

# %% [markdown]
# The run of this section as `viz.setup` draws it: a 1.064 µm plane wave into 20 µm of LiNbO$_3$ polarized along its
# extraordinary axis ($d_{33}$ = 25.2 pm/V), whose second harmonic the Maxwell solver records at 41 depths; the
# crystal is a modelled element of `maxwell_thick.harmonic_vs_closed_form`, which computes it.

# %%
crystal = viz.modelled("LiNbO₃ crystal", by="ultrafastq.solids.maxwell_thick.harmonic_vs_closed_form",
                       glyph="bulk_crystal", takes=("driver",), gives=("same", "harmonic"), thickness="20 µm",
                       d33="25.2 pm/V", ray="extraordinary")
viz.setup(CoherentDriver(), crystal, Spectrometer(), run={"omega": 45.5634 / 1064})

# %% [markdown]
# The crystal's dispersion as `dielectric` draws it: the extraordinary index of Zelmon et al.'s Sellmeier fit over
# its range, 0.4-5 µm. Its values at 1.064 µm and 0.532 µm set the coherence length of the second harmonic, 3.41 µm.
# The badge reads "? validity unknown": the view checks nothing it draws.

# %%
viz.mechanism(name="dielectric", material="LiNbO3:e-Sellmeier")

# %%
from ultrafastq.solids.maxwell_thick import harmonic_vs_closed_form
from ultrafastq.solids.sellmeier import LINBO3_D_SHOJI, chi2_from_d

chi2 = float(chi2_from_d(LINBO3_D_SHOJI["d33"][1.064]))
shg = {ppw: harmonic_vs_closed_form(2, 1.064, chi2, 2e-5, ppw=ppw) for ppw in (18.0, 36.0)}
for ppw, r in shg.items():
    print(f"{ppw:.0f} points per wavelength: against the grid's exact solution {r['exact']:.1e}, against the Maker law "
          f"(grid dk) {r['law']:.1e}; coherence length grid {r['coherence_length_grid_um']:.3f} um, crystal "
          f"{r['coherence_length_medium_um']:.3f} um")
r = shg[18.0]
fig, ax = plt.subplots()
ax.plot(r["depth_all_um"], r["law_all"], "k:", label="$L^2\\mathrm{sinc}^2(\\Delta k L/2)$, grid $\\Delta k$")
ax.plot(r["depth_all_um"], r["law_medium_all"], "--", color="gray", label="same law, crystal $\\Delta k$")
ax.plot(r["depth_um"], r["intensity"], "o", ms=4, label="Maxwell solver (18 points per wavelength)")
ax.set(xlabel="depth in the crystal (μm)", ylabel="SH intensity (normalized)", title="SHG in LiNbO$_3$ at 1.064 μm")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The Sellmeier refractivities within 5 % of the library's values (record `borzsonyi2008`); the three pulse moments
# against their closed forms; the small-phase Kerr closed form; the SPM fringe count; the rms law in vacuum without the
# third harmonic and self-steepening, and the third harmonic as the main reason the full UPPE falls below it in argon;
# the energy books of the ionizing
# run and of the focus; the clamped intensity resolved on the radial grid; the thick-crystal solver against the grid's
# exact solution and the Maker law, and its coherence length converging to the crystal's at second order.

# %%
assert max(abs(v) for v in ratios.values()) < 0.05
assert abs((m1 - m0) - delay) < 1e-3 * abs(delay)
assert abs((c1 - c0) - cov) < 1e-3 * abs(cov)
assert abs((v1 - v0) - dvar) < 1e-2 * abs(dvar)
assert abs(phase / cw - 1) < 3 / (w0c * T0k) ** 2
assert [v["peaks"] for v in spm.values()] == [2, 3]
assert all(abs(v["energy"]) < 1e-6 and abs(v["kerr_work"]) < 1e-12 for v in spm.values())
assert all(abs(v["vacuum"]) < 1e-4 for v in parts.values()) and -0.12 < parts[1.5 * np.pi]["full"] < -0.08
assert all(v["thg"] < 0 < v["ss"] and v["gvd"] < 0 and abs(v["thg"]) > v["ss"] - v["gvd"] for v in parts.values())
assert theorem < 1e-8 and abs(per_electron - 1) < 1e-6
assert centroid[-1] > centroid[0]                                             # the plasma blue shift
assert all(v["theorem"] < 1e-4 for v in focus.values())
clamped, fine = focus["Kerr and plasma"]["peak"][4], focus["Kerr and plasma, 64 points"]["peak"][4]
assert clamped < 0.2 * focus["Kerr only"]["peak"][4] and abs(fine / clamped - 1) < 0.05
assert all(r["exact"] < 1e-4 and r["law"] < 1e-3 for r in shg.values())
e18 = shg[18.0]["coherence_length_medium_um"] - shg[18.0]["coherence_length_grid_um"]
e36 = shg[36.0]["coherence_length_medium_um"] - shg[36.0]["coherence_length_grid_um"]
assert 3.0 < e18 / e36 < 5.0                                                  # second order in the cell size
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `propagate_uppe` propagates the carrier-resolved field with the Sellmeier index of the gas, Kerr, ionization,
#   plasma and losses, and books every work: the energy theorem holds to the step tolerance.
# - Its linear part reproduces the closed-form dispersion of a pulse, its Kerr part the closed-form phase, and in a
#   focus the plasma clamps the intensity.
# - Without the third harmonic and self-steepening (through the `polarization` hook) the rms broadening follows the
#   pure-SPM law; with them the full UPPE in argon broadens 6-10 % less, mostly because of the third harmonic.
# - Thick crystals follow the Maker law with the grid's phase mismatch; their coherence length converges to the
#   crystal's at second order in the cell size.
# - Against Luna.jl: $1.7\times10^{-3}$ at Luna's tolerance, pending the requested long runs.
# - Next: many emitters radiating together ([5.5](05_collective_emission.ipynb)). Thin films and solids are in
#   chapter 4 ([Solids and quantum materials](../04_solids_and_quantum_materials/README.md)).
