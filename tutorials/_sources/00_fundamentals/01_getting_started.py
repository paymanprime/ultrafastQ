# %% [markdown]
# ultrafastQ is a library for **quantum-optical strong-field physics**: what happens when the light that drives
# a strong-field process (high-harmonic generation, above-threshold ionization, photoemission from solids and
# tips) is itself quantum, and what quantum state of light those processes emit. This first notebook is a map:
# how the package is organised, the units it works in, and the handful of scales that set the physics of every
# later chapter.
#
# **You will learn**
# - how the package is layered, from numerics and conventions up to scenarios and questions;
# - how to enter lab quantities (W/cm², nm, fs, mbar) and get atomic units back;
# - the strong-field scales: the ponderomotive energy $U_p = E_0^2/4\omega^2$, the Keldysh parameter
#   $\gamma = \omega\sqrt{2I_p}/E_0$ and the harmonic cutoff $I_p + 3.17\,U_p$;
# - the conventions every Gaussian object of the library shares, and how to cite the library.
#
# Library modules used: `ultrafastq.api_stability`, `ultrafastq.units`, `ultrafastq.utils`,
# `ultrafastq.semiclassical.sfa`, `ultrafastq.conventions`, `ultrafastq.citation`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The experiments of these tutorials, drawn with the library's own objects: a driver focused into an argon jet,
# an aluminium filter that keeps the harmonics and removes the driving light, and a spectrometer. The objects exist
# only for this drawing; nothing below computes with them. The focus and the filter are drawn in grey: no
# computation of the library models them.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.measure import Spectrometer
from ultrafastq.media import GasJet

viz.setup(CoherentDriver(), viz.optics.focus(), GasJet(Ip=0.579), viz.optics.filter("Al", blocks=("driver",)),
          Spectrometer())

# %% [markdown]
# ## 1. How the package is organised
#
# The subpackages sit on five layers. Each layer imports only from the layers below it, which the test suite
# enforces: level 0 holds the foundations (conventions, numerics, the states of light, the semiclassical and QED
# theory and the ab initio solvers); level 1 the shared algebra of modes,
# channels, measurements (POVMs) and phase space; level 2 the physical cores and sources; level 3 the engines that
# combine them; level 4 the scenarios, questions, benchmarks and design tools that use everything else.

# %%
from ultrafastq.api_stability import CORE, LAYERS

names = {0: "foundations: conventions, numerics, states, solvers", 1: "shared algebra", 2: "cores and sources",
         3: "engines", 4: "scenarios, questions, evidence"}
for level, packages in LAYERS.items():
    print(f"level {level} ({names[level]}, {len(packages)} subpackages):")
    print("    " + ", ".join(sorted(packages)))
print(f"\n{len(CORE)} namespaces are 'core' (stable within a major version); the others are experimental.")

# %% [markdown]
# ## 2. Lab units in, atomic units out
#
# Internally everything is in atomic units (a.u.): $\hbar = m_e = e = 1$. The field unit is
# $5.142\times10^{11}$ V/m, the intensity unit $3.509\times10^{16}$ W/cm², the energy unit (Hartree) 27.211 eV and the
# time unit 24.19 as. At the lab interface, `ultrafastq.units` parses quantities given as strings or
# `(value, unit)` pairs, and `lab_to_au` converts a whole set at once (a pressure becomes a number density).

# %%
from ultrafastq import units

lab = units.lab_to_au(intensity="1.5e14 W/cm^2", wavelength="800 nm", length="2 mm", pressure="10 mbar")
for key, given in (("E0", "intensity"), ("omega", "wavelength"), ("length", "length"), ("density", "pressure")):
    print(f"{key:8s} = {lab[key]:.6g} a.u.   (the {given}, given in {lab['units'][given]})")
print("conversions by:", lab["backend"])

period_fs = 2 * np.pi / lab["omega"] * units.AU_TIME_S * 1e15
print(f"\noptical period at 800 nm: {period_fs:.3f} fs")
print("parse() keeps the unit it read:", units.parse("25 fs"), units.parse((3.0, "eV")))

# %% [markdown]
# ## 3. The strong-field scales
#
# An electron freed by a field $E(t) = E_0\cos\omega t$ quivers with the mean kinetic energy $U_p = E_0^2/4\omega^2$.
# The Keldysh parameter $\gamma = \omega\sqrt{2I_p}/E_0$ compares the tunnelling time with the optical period:
# $\gamma \ll 1$ is the tunnelling regime, $\gamma \gg 1$ the multiphoton regime. Electrons that return to the ion
# radiate harmonics up to the three-step cutoff $\hbar\omega_{\max} = I_p + 3.17\,U_p$. `ultrafastq.utils` and
# `ultrafastq.semiclassical.sfa` provide these numbers; here they are for argon ($I_p = 15.76$ eV $= 0.579$ a.u.).

# %%
from ultrafastq.semiclassical.sfa import cutoff_energy, ponderomotive_energy
from ultrafastq.utils import HARTREE_EV, intensity_wcm2_to_E0_au, keldysh_gamma, wavelength_nm_to_omega_au

Ip_ar = 0.579                                   # argon, atomic units
omega = wavelength_nm_to_omega_au(800.0)
print(f"{'I (W/cm^2)':>12s} {'E0 (a.u.)':>10s} {'Up (eV)':>8s} {'gamma':>6s} {'cutoff (eV)':>11s} {'cutoff order':>12s}")
for I in (5e13, 1e14, 2e14, 4e14):
    E0 = intensity_wcm2_to_E0_au(I)
    Up = ponderomotive_energy(E0, omega)
    Ec = cutoff_energy(Ip_ar, E0, omega)
    print(f"{I:12.2e} {E0:10.4f} {Up * HARTREE_EV:8.2f} {keldysh_gamma(Ip_ar, E0, omega):6.2f} "
          f"{Ec * HARTREE_EV:11.1f} {Ec / omega:12.1f}")

# %% [markdown]
# The model behind the cutoff, for argon at 1.5 × 10¹⁴ W/cm² and 800 nm: the potential bent by the field, where the
# electron tunnels out; the energies with which it returns, at most $3.17\,U_p$; and its trajectories, with no
# Coulomb force on the way. The badge reads "caution": the Keldysh parameter, $\gamma = 0.94$, is within 10 % of 1,
# the border of the tunnelling regime the model assumes (the field is below barrier suppression).

# %%
viz.mechanism(name="three_step", intensity_wcm2=1.5e14, omega=omega, Ip=Ip_ar)

# %% [markdown]
# The cutoff grows linearly with intensity and with the square of the wavelength, which is why mid-infrared drivers
# reach the soft X-ray range. The plot shows the cutoff harmonic order $(I_p + 3.17U_p)/\omega$ for argon at three
# wavelengths; the dotted line marks $\gamma = 1$ at 800 nm.

# %%
intensities = np.logspace(13.5, 14.8, 60)
fig, ax = plt.subplots()
for lam in (800.0, 1300.0, 1800.0):
    w = wavelength_nm_to_omega_au(lam)
    orders = [cutoff_energy(Ip_ar, intensity_wcm2_to_E0_au(I), w) / w for I in intensities]
    ax.plot(intensities, orders, label=f"{lam:.0f} nm")
E_gamma1 = omega * np.sqrt(2 * Ip_ar)                 # the field at which gamma = 1 at 800 nm
I_gamma1 = (E_gamma1 / intensity_wcm2_to_E0_au(1.0)) ** 2
ax.axvline(I_gamma1, ls=":", color="k", label=r"$\gamma = 1$ (800 nm)")
ax.set(xscale="log", yscale="log", xlabel="peak intensity (W/cm$^2$)", ylabel="cutoff harmonic order",
       title="Three-step cutoff of argon")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. Conventions shared by every Gaussian object
#
# Quantum states of light are described by quadratures $x, p$ with $a = (x + ip)/\sqrt{2}$, ordered
# $(x_1, p_1, x_2, p_2, \dots)$ ("xpxp"), with vacuum variance $1/2$ and symplectic form
# $\Omega = \oplus_k \begin{pmatrix}0&1\\-1&0\end{pmatrix}$. A covariance matrix $\sigma$ is physical when
# $\sigma + i\Omega/2 \succeq 0$ (the uncertainty principle). `ultrafastq.conventions` holds these definitions and
# a machine-readable record that results carry as provenance. Note the two decibel conventions it records: the
# Gaussian-state modules quote squeezing as $-10\log_{10}(2V_{\min})$, positive below vacuum, while `measure` quotes
# a variance as $10\log_{10}(V/0.5)$, negative below vacuum; a result says which one it uses.

# %%
from ultrafastq import conventions

for key, value in conventions.describe().items():
    print(f"{key:16s} {value}")
Om = conventions.omega(2)
vac = conventions.vacuum_covariance(2)
print("\nOmega (two modes):\n", Om.astype(int))
print("smallest eigenvalue of sigma_vac + i Omega/2:", np.linalg.eigvalsh(vac + 0.5j * Om).min().round(12))

# %% [markdown]
# ## 5. Citing what you used
#
# `uq.cite()` lists the references for the work of a session: the article on the library, the release, and the
# papers behind the validation records and datasets that the session used.

# %%
print(uq.cite())

# %% [markdown]
# ## Checks
#
# The numbers above against their closed forms: $U_p = I/(4\omega^2)$ in atomic units, the cutoff law, the Keldysh
# formula, the 800 nm period (2.6685 fs), and the vacuum of the conventions saturating the uncertainty principle.

# %%
E0 = intensity_wcm2_to_E0_au(1.5e14)
assert abs(E0 - lab["E0"]) < 1e-12
assert abs(ponderomotive_energy(E0, omega) - E0**2 / (4 * omega**2)) < 1e-15
assert abs(cutoff_energy(Ip_ar, E0, omega) - (Ip_ar + 3.17 * E0**2 / (4 * omega**2))) < 1e-12
assert abs(keldysh_gamma(Ip_ar, E0, omega) - omega * np.sqrt(2 * Ip_ar) / E0) < 1e-12
assert abs(period_fs - 2.6685) < 1e-3
assert abs(lab["omega"] - 45.5633525 / 800.0) < 1e-9
assert np.allclose(Om.T, -Om) and np.isclose(np.linalg.eigvalsh(vac + 0.5j * Om).min(), 0.0, atol=1e-12)
assert sum(len(v) for v in LAYERS.values()) > 50
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The package is layered: conventions and solvers (0), shared algebra (1), cores and sources (2), engines (3),
#   scenarios, questions and evidence (4).
# - Lab quantities go in with their units; the library works in atomic units and records the units it parsed.
# - $U_p$, $\gamma$ and the cutoff $I_p + 3.17U_p$ set the scale of every strong-field process in this set of
#   tutorials.
# - Next: the quantum states of light that drive these processes and that they emit (notebook 0.2).
