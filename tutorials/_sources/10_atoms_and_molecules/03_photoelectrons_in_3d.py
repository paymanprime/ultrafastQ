# %% [markdown]
# Harmonics are one product of a strong-field interaction; the photoelectrons are the other. This notebook follows
# hydrogen's photoelectrons in the 3D solver from the simplest process to a strong-field one:
#
# 1. the **continuum states** of `tdse3d.continuum` give the one-photon cross-section $\sigma(\omega)$ directly, which
#    for H(1s) has Stobbe's closed form;
# 2. the **TDSE** in a weak flat-top field depletes the ground state at the rate $w = \sigma I/\omega$ (Fermi's golden
#    rule; $I = cF_0^2/8\pi$ in atomic units);
# 3. the **time-dependent surface flux** (tSURFF; Tao and Scrinzi, New J. Phys. 14, 013021 (2012)) records the wave
#    function on a sphere of radius $R$ and projects the flux through it on Volkov waves: the momentum distribution
#    without keeping the electron on the grid;
# 4. at 400 nm and $10^{14}$ W/cm² the same tool shows **above-threshold ionization** (ATI): peaks at
#    $n\hbar\omega - I_p - U_p$, one photon apart.
#
# **You will learn**
# - how to compute photoionization cross-sections from continuum states, and check them;
# - how to record a surface (`surface=R`, `post_time`) and turn it into $dP/dE\,d\Omega$ (`tsurff_spectrum`);
# - why tSURFF needs the potential switched off before $R$ (`TruncatedPotential`), and how to check the result
#   (peak position, yield balance, the angular distribution $1 + \beta P_2(\cos\theta)$ with $\beta = 2$);
# - how the medium `TDSEAtom3D` returns photoelectron spectra next to its harmonics.
#
# Library modules used: `ultrafastq.tdse3d` (`continuum`, `solver`, `pulses`, `potentials`, `tsurff`),
# `ultrafastq.media.tdse3d`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.media import TDSEAtom3D
from ultrafastq.tdse3d import TDSE3D, Coulomb, FlatTopPulse, TruncatedPotential, tsurff_spectrum
from ultrafastq.tdse3d.continuum import photoionization_cross_section
from ultrafastq.utils import HARTREE_EV, intensity_wcm2_to_E0_au
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
C_LIGHT = 137.035999084                     # the speed of light in atomic units


def stobbe(w):
    """Stobbe's cross-section of H(1s) (a.u., bohr^2) at photon energy w > 1/2 hartree."""
    eta = 1 / np.sqrt(2 * (w - 0.5))
    return ((2**9 * np.pi**2 / (3 * C_LIGHT)) * (0.5 / w) ** 4 * np.exp(-4 * eta * np.arctan(1 / eta))
            / (1 - np.exp(-2 * np.pi * eta)))

# %% [markdown]
# The tSURFF run of §3 as a setup: a flat-top field of $F_0 = 0.002$ a.u. at $\omega = 0.8$ a.u. (four cycles up, 24
# flat, ramped down) on hydrogen, whose Coulomb potential is switched off between 22 and 30 bohr, in the 3D TDSE
# `TDSE3D` ($l_{\max} = 3$, a 0.1-bohr grid, the absorber from 45 bohr); the photoelectrons cross the sphere
# $R = 32$ bohr, drawn with the function that turns their flux into $dP/dE\,d\Omega$, `tsurff_spectrum`.

# %%
viz.setup(FlatTopPulse(0.002, 0.8, 4 * 2 * np.pi / 0.8, 28 * 2 * np.pi / 0.8, ramp_down=True),
          TDSE3D(TruncatedPotential(Coulomb(1.0), 30.0, 8.0), l_max=3, dr=0.1, r_abs=45.0, width=60.0, gauge="length"),
          viz.modelled("tSURFF sphere, R = 32 a.u.", by="ultrafastq.tdse3d.tsurff_spectrum", glyph="vmi",
                       takes=("electron",), gives=("signal",), post_time="150 a.u.", n_theta=16))

# %% [markdown]
# ## 1. Cross-sections from continuum states
#
# `photoionization_cross_section(potential, n, l, photon_energies)` solves the radial equation at each photoelectron
# energy on an FE-DVR grid, matches the solution to Coulomb functions of the asymptotic charge (energy normalization)
# and forms $\sigma = (4\pi^2\alpha\omega/3)\,(2l+1)^{-1}\sum_{l'} \max(l,l')\,|R_{l'}|^2$ from the radial dipoles.
# The length and acceleration forms of the dipole must agree, since both use exact eigenstates of one discretized
# Hamiltonian.

# %%
w_ph = np.linspace(0.52, 3.0, 60)
cs = photoionization_cross_section(Coulomb(1.0), 1, 0, w_ph)
cs_acc = photoionization_cross_section(Coulomb(1.0), 1, 0, w_ph, form="acceleration")
dev_stobbe = float(np.max(np.abs(cs["sigma"] / stobbe(w_ph) - 1)))
dev_forms = float(np.max(np.abs(cs_acc["sigma"] / cs["sigma"] - 1)))
AU_MB = 0.529177210903**2 * 100.0            # bohr^2 in megabarn
print(f"bound energy on the continuum grid {cs['bound_energy']:.10f} hartree")
print(f"against Stobbe's closed form: largest relative deviation {dev_stobbe:.1e} over "
      f"{w_ph[0] * HARTREE_EV:.0f}-{w_ph[-1] * HARTREE_EV:.0f} eV")
print(f"length against acceleration form: {dev_forms:.1e}")
print(f"sigma at {w_ph[0] * HARTREE_EV:.2f} eV: {cs['sigma'][0] * AU_MB:.2f} Mb; at {w_ph[-1] * HARTREE_EV:.1f} eV: "
      f"{cs['sigma'][-1] * AU_MB:.3f} Mb")

fig, ax = plt.subplots()
ax.plot(w_ph * HARTREE_EV, cs["sigma"] * AU_MB, label="continuum states (FE-DVR)")
ax.plot(w_ph[::4] * HARTREE_EV, stobbe(w_ph[::4]) * AU_MB, "k.", label="Stobbe's closed form")
ax.set(xlabel="photon energy (eV)", ylabel=r"$\sigma$ (Mb)", title="Photoionization of H(1s)")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The states behind $\sigma$ as the `orbitals` view draws them: hydrogen's bound orbitals, the continuum waves
# $\varepsilon s$ and $\varepsilon p$ at the photoelectron energy of §2 and §3 ($\omega - I_p = 0.3$ hartree, 8.2
# eV), and their Coulomb phases over the photoelectron energies of the cross-section above (0.02 to 2.5 hartree).

# %%
viz.mechanism(name="orbitals", species="H", E_continuum=0.3, l_continuum=1, E_min=0.02, E_max=2.5)

# %% [markdown]
# ## 2. The same rate from the time-dependent solver
#
# A flat-top field $F_0\cos\omega t$ ($F_0 = 0.002$ a.u., $\omega = 0.8$ a.u.) switched on over four cycles ionizes
# the ground state at the constant rate $w = \sigma I/\omega$ once the ramp is over. `record_ground=True` records the
# ground-state population at every output sample; the slope of its logarithm is the rate. Three partial waves are
# enough for one photon from 1s (an s state couples to p, and the field is weak); the box of 250 bohr keeps the
# outgoing electron away from the absorber long enough.

# %%
w, F0 = 0.8, 0.002
ramp = 4 * 2 * np.pi / w
weak = TDSE3D(Coulomb(1.0), l_max=3, dr=0.1, r_abs=150.0, width=100.0)
r1 = weak.run(FlatTopPulse(F0, w, ramp, ramp + 300.0), dt=0.02, pts_per_cycle=40, record_ground=True)
window = (r1["t"] > ramp + 40) & (r1["t"] < ramp + 290)
rate_tdse = -np.polyfit(r1["t"][window], np.log(r1["ground_population_t"][window]), 1)[0]
rate_golden = stobbe(w) * C_LIGHT * F0**2 / (8 * np.pi * w)
print(f"ground-state decay rate {rate_tdse:.5e} a.u.; sigma I/omega = {rate_golden:.5e} a.u.; "
      f"ratio {rate_tdse / rate_golden:.5f}")

# %% [markdown]
# ## 3. The photoelectron spectrum by tSURFF
#
# The flux through a sphere of radius $R$ is projected on Volkov waves, the exact free-electron states in the field;
# that is only exact if the electron is free beyond $R$. `TruncatedPotential(Coulomb(1), r_cut=30, width=8)` switches
# the Coulomb potential off smoothly between 22 and 30 bohr, and the surface sits at $R = 32$ bohr. `surface=R`
# records $\varphi_l(R)$ and $\partial_r\varphi_l(R)$ at every step; `post_time` continues field-free so that the
# slow electrons cross $R$. `tsurff_spectrum` then gives $dP/dE\,d\Omega$ on Gauss-Legendre nodes in $\cos\theta$,
# the angle-integrated $dP/dE$ and the yield. The run is in the length gauge; the method works in either gauge with
# the Volkov waves of the run's gauge.

# %%
Tw = 2 * np.pi / w
flux_run = TDSE3D(TruncatedPotential(Coulomb(1.0), 30.0, 8.0), l_max=3, dr=0.1, r_abs=45.0, width=60.0,
                  gauge="length").run(FlatTopPulse(F0, w, 4 * Tw, 28 * Tw, ramp_down=True), dt=0.05,
                                      pts_per_cycle=40, surface=32.0, post_time=150.0)
E_grid = np.linspace(0.05, 0.6, 221)
spec1 = tsurff_spectrum(flux_run["surface_record"], E_grid, n_theta=16)
k_peak = int(np.argmax(spec1["dPdE"]))
yield_balance = spec1["yield"] / (1 - flux_run["bound_population"])
x, y = spec1["cos_theta"], spec1["dPdE_dOmega"][k_peak]
c0, c2 = np.linalg.lstsq(np.vstack([np.ones_like(x), 0.5 * (3 * x**2 - 1)]).T, y, rcond=None)[0]
beta = c2 / c0
print(f"peak at E = {E_grid[k_peak]:.4f} hartree (omega - Ip = {w - 0.5:.4f})")
print(f"tSURFF yield / (1 - bound population) = {yield_balance:.5f}")
print(f"angular distribution at the peak: beta = {beta:.5f} (a p wave from an s state: beta = 2)")

# %% [markdown]
# ## 4. Above-threshold ionization at 400 nm through the medium
#
# At $\omega = 0.114$ a.u. (400 nm) hydrogen needs five photons to ionize. With $10^{14}$ W/cm² the ponderomotive
# shift is $U_p = 0.055$ a.u. and the peaks lie near $n\omega - I_p - U_p$, spaced by $\omega$. The medium does the
# bookkeeping: `response(..., surface=R, post_time=...)` keeps the surface record, and `photoelectrons(resp,
# energies, angles)` turns it into $dP/dE\,d\Omega$. Twelve partial waves suffice at this wavelength, where the
# excursion is only 4 bohr (in a four-cycle run, $l_{\max} = 16$ changed the yield by 0.4 %); at 800 nm the same
# spectrum needs $l_{\max} \approx 30$ and a few minutes.

# %%
E0_ati, w_ati = intensity_wcm2_to_E0_au(1e14), 0.114
Up_ati = E0_ati**2 / (4 * w_ati**2)
ati_medium = TDSEAtom3D(TruncatedPotential(Coulomb(1.0), 30.0, 8.0),
                        grid={"l_max": 12, "dr": 0.1, "r_abs": 60.0, "width": 60.0, "dt": 0.05})
resp = ati_medium.response(E0_ati, w_ati, n_cycles=8.0, surface=35.0, post_time=200.0)
E_ati = np.linspace(0.005, 1.0, 200)                                   # the projection's cost grows with
theta = np.linspace(0.0, np.pi, 31)                                     # the number of (energy, angle) pairs
dP = ati_medium.photoelectrons(resp, E_ati, theta)                       # (energies, angles)
dPdE = 2 * np.pi * np.trapezoid(dP * np.sin(theta)[None, :], theta, axis=1)
yield_ati = float(np.trapezoid(dPdE, E_ati))
print(f"Up = {Up_ati:.4f} a.u.; ionization {resp['ionization_fraction']:.4f}; tSURFF yield {yield_ati:.4f}")

# the period of the comb: the strongest Fourier component of the detrended log spectrum
logS = np.log(dPdE)
detrended = logS - np.polyval(np.polyfit(E_ati, logS, 3), E_ati)
freqs = np.fft.rfftfreq(16 * E_ati.size, E_ati[1] - E_ati[0])
power = np.abs(np.fft.rfft(detrended * np.hanning(E_ati.size), n=16 * E_ati.size))
spacing = 1 / freqs[1:][np.argmax(power[1:])]
print(f"peak spacing {spacing:.4f} a.u. against omega = {w_ati:.4f} a.u.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6))
ax1.semilogy(E_ati, dPdE, lw=1)
for n in range(5, 14):
    ax1.axvline(n * w_ati - 0.5 - Up_ati, color="k", lw=0.5, ls=":")
ax1.set(xlabel="photoelectron energy (hartree)", ylabel=r"$dP/dE$ (a.u.)", title=r"ATI, 400 nm, $10^{14}$ W/cm$^2$")
im = ax2.pcolormesh(theta * 180 / np.pi, E_ati, np.log10(dP + 1e-12), vmin=np.log10(dP.max()) - 3, shading="gouraud")
ax2.set(xlabel=r"emission angle $\theta$ (degrees)", ylabel="photoelectron energy (hartree)",
        title=r"$\log_{10} dP/dE\,d\Omega$")
fig.colorbar(im, ax=ax2)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# Continuum states against Stobbe's formula (1e-7) and the two dipole forms against each other; the TDSE rate against
# $\sigma I/\omega$ (1 %); tSURFF's peak at $\omega - I_p$, its yield against the probability that left the bound
# states (1 %) and $\beta = 2$; the ATI yield against the medium's ionization and the comb's spacing against
# $\omega$ (5 %).

# %%
assert dev_stobbe < 1e-7 and dev_forms < 1e-7
assert abs(rate_tdse / rate_golden - 1) < 0.01
assert abs(E_grid[k_peak] - (w - 0.5)) < 0.005
assert abs(yield_balance - 1) < 0.01 and abs(beta - 2) < 0.02
assert abs(yield_ati / resp["ionization_fraction"] - 1) < 0.05
assert abs(spacing / w_ati - 1) < 0.05
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Continuum states give Stobbe's cross-section to eight digits; the TDSE reproduces the golden-rule rate within
#   0.03 %.
# - tSURFF turns a surface record into energy and angle distributions without keeping the electron on the grid; the
#   potential must vanish beyond the surface (a truncated Coulomb tail limits the accuracy at the lowest energies).
# - The medium returns photoelectrons next to harmonics (`surface=`, `photoelectrons`).
# - The library goes further: iSURF on irECS grids with the full Coulomb tail (`tdse3d.flux`), backpropagation to the
#   tunnel exit (`tdse3d.attoclock`), and photoelectrons under bright squeezed vacuum
#   (`strong_field.photoelectron_spectra`; see [chapter 6](../06_strong_field_quantum_optics/README.md)).
# - Next: model atoms beyond hydrogen (10.4).
