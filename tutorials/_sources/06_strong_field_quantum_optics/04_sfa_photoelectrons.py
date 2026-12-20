# %% [markdown]
# The same strong-field approximation that gives harmonics ([6.2](02_sfa_harmonics_and_depletion.ipynb)) gives the
# photoelectrons. An electron that leaves without returning is a **direct** electron:
#
# $$M_0(\mathbf p) = -i\int dt\,\mathbf E(t)\cdot\mathbf d\big(\mathbf p + \mathbf A(t)\big)\,e^{iS_{\mathbf p}(t)},\qquad
#   S_{\mathbf p}(t) = \int_0^t\big[\tfrac12(\mathbf p + \mathbf A)^2 + I_p\big].$$
#
# An electron that returns and scatters once on the ion (first order in the core potential $V$) is a **rescattered**
# electron, $M_1$, with the intermediate momentum at its saddle (the "improved SFA"). The spectrum is
# $dP/dE\,d\Omega = p\,|M_0 + M_1|^2$. Direct electrons form a comb of above-threshold-ionization (ATI) peaks at
# $n\omega - I_p - U_p$ that ends near $2U_p$; rescattered electrons form a plateau up to about $10U_p$
# ([6.1](01_three_step_model.ipynb)).
#
# **You will learn**
# - how to compute direct and rescattered SFA spectra on any energy-angle grid;
# - how the ATI comb moves with the ponderomotive energy, and where the rescattering plateau ends;
# - how the library guards the time grid against alias images;
# - how the saddle-point (quantum-orbit) evaluation compares with the numerical integral.
#
# Library modules used: `ultrafastq.semiclassical.sfa_photoelectrons`, `ultrafastq.strong_field.orbits`,
# `ultrafastq.viz`.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The measurement this notebook models, as a setup: a laser pulse on a hydrogen atom, whose photoelectrons an
# electron spectrometer records by energy and angle. The atom is drawn as an element that
# `sfa_photoelectron_amplitudes`, the function this notebook calls, models; the pulse is the 8-cycle sin² pulse of
# $10^{14}$ W/cm² at ω = 0.057 a.u. of sections 2 and 3 (section 1 uses a flat-top pulse to sharpen the comb,
# sections 4 and 5 shorter pulses). The spectra's ends at $2U_p$ and $10U_p$ are drawn by the notebook's own
# figures: no view of the library draws them.

# %%
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.strong_field.orbits import Sin2Pulse

atom = viz.modelled("hydrogen atom", by="ultrafastq.semiclassical.sfa_photoelectrons.sfa_photoelectron_amplitudes",
                    glyph="atom", takes=("driver",), gives=("electron",), Ip="0.5 a.u. (13.6 eV)",
                    rescattering="first order, Yukawa core")
viz.setup(Sin2Pulse(np.sqrt(1e14 / 3.50944758e16), 0.057, 8), atom, ElectronSpectrometer())

# %% [markdown]
# ## 1. Direct electrons and the ATI comb
#
# `sfa_photoelectron_amplitudes(field, t, Ip, energies, angles, ...)` takes a sampled field on a uniform grid, the
# final energies (a.u.) and the emission angles from the polarization axis (rad). Hydrogen at 800 nm; a flat-top pulse
# (8 cycles between two-cycle ramps) makes the comb sharp. In a flat-top pulse the peaks sit at $n\omega - I_p - U_p$:
# the electron must pay the quiver energy $U_p$ to leave the field. `ati_comb_phase` measures the position of the comb
# relative to these energies, in units of $\omega$.

# %%
from ultrafastq.semiclassical.sfa_photoelectrons import ati_comb_phase, sfa_photoelectron_amplitudes

Ip, omega = 0.5, 0.057
T = 2 * np.pi / omega
t_ft = np.linspace(0, 12 * T, 12 * 300 + 1)
env = np.ones_like(t_ft)
env[t_ft < 2 * T] = np.sin(0.25 * np.pi * t_ft[t_ft < 2 * T] / T) ** 2
env[t_ft > 10 * T] = np.sin(0.25 * np.pi * (t_ft[-1] - t_ft[t_ft > 10 * T]) / T) ** 2

combs = {}
for I in (5e13, 6.3e13):
    E0 = np.sqrt(I / 3.50944758e16)
    up = E0**2 / (4 * omega**2)
    en = np.linspace(0.005, 1.8 * up, 700)
    res = sfa_photoelectron_amplitudes(E0 * env * np.cos(omega * t_ft), t_ft, Ip, en, np.array([0.0]),
                                       rescattering=False, omega=omega)
    dens = res["density_direct"][:, 0]
    combs[I] = (en, dens, up, ati_comb_phase(en, dens, omega, Ip + up), ati_comb_phase(en, dens, omega, Ip))
    print(f"{I:.1e} W/cm^2: Up = {up / omega:.2f} omega; comb phase {combs[I][3][0]:+.3f} omega relative to "
          f"n omega - Ip - Up, {combs[I][4][0]:+.3f} omega relative to n omega - Ip")
dU = (combs[6.3e13][2] - combs[5e13][2]) / omega
print(f"the two Up differ by {dU:.2f} omega: a comb that did not move with Up would be off by "
      f"{abs(((dU + 0.5) % 1.0) - 0.5):.2f} omega at one of them")

# %%
fig, ax = plt.subplots()
for I, c in ((5e13, "C0"), (6.3e13, "C3")):
    en, dens, up = combs[I][:3]
    ax.semilogy((en + Ip + up) / omega, dens / dens.max(), color=c, lw=0.8, label=f"{I:.1e} W/cm$^2$")
ax.set(xlim=(10.5, 16), ylim=(1e-4, 2), xlabel="$(E + I_p + U_p)/\\omega$ (photons absorbed)",
       ylabel="dP/dE d$\\Omega$ (normalized)", title="ATI peaks at integer photon numbers")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Plotted against the number of absorbed photons, $(E + I_p + U_p)/\omega$, both combs peak at integers although
# their energies differ: the ponderomotive shift.
#
# ## 2. The rescattering plateau
#
# Now an 8-cycle $\sin^2$ pulse at $10^{14}$ W/cm² with `rescattering=True` (Yukawa core of unit charge and unit
# screening length by default; `core="zero_range"` or a Tong-Lin potential are the alternatives). The electrons
# emitted along the polarization axis in both directions ($\theta = 0$ and $\pi$). `classical_cutoffs` gives the
# simple-man ends of the same pulse; `plateau_end` fits a plateau and an exponential decay to the comb-averaged log
# spectrum and returns their break point, to compare with the quantum-orbit law $10.007\,U_p + 0.538\,I_p$
# (Busuladžić, Gazibegović-Busuladžić and Milošević, Laser Phys. 16, 289 (2006)).

# %%
from ultrafastq.semiclassical.sfa_photoelectrons import classical_cutoffs, plateau_end

E0 = np.sqrt(1e14 / 3.50944758e16)
Up = E0**2 / (4 * omega**2)
t = np.linspace(0, 8 * T, 8 * 300 + 1)
F = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
cc = classical_cutoffs(F, t, omega=omega)
energies = np.linspace(0.01, 14 * Up, 600)
pe = sfa_photoelectron_amplitudes(F, t, Ip, energies, np.array([0.0, np.pi]), rescattering=True, omega=omega)
print("alias check of the grid:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in pe["alias"].items()})
end = plateau_end(energies, pe["density"][:, 0], omega, (0.5 * cc["rescattered_end"], 1.4 * cc["rescattered_end"]))
law = 10.007 * Up + 0.538 * Ip
print(f"classical ends of the pulse: direct {cc['direct_end'] / Up:.2f} Up, backscattered {cc['rescattered_end'] / Up:.2f} Up")
print(f"plateau end {end / Up:.2f} Up against 10.007 Up + 0.538 Ip = {law / Up:.2f} Up ({100 * (end / law - 1):+.1f} %)")

# %%
direct = pe["density_direct"][:, 0]
total = pe["density"][:, 0]
k2, k5 = np.argmin(np.abs(energies - 2 * Up)), np.argmin(np.abs(energies - 5 * Up))
direct_fall = np.log10(direct[k2] / direct[k5])
fig, ax = plt.subplots()
ax.semilogy(energies / Up, total, lw=0.6, color="C0", label="direct + rescattered, $\\theta = 0$")
ax.semilogy(energies / Up, pe["density"][:, 1], lw=0.6, color="C1", alpha=0.7, label="direct + rescattered, $\\theta = \\pi$")
ax.semilogy(energies / Up, direct, lw=0.8, color="k", ls="--", label="direct only, $\\theta = 0$")
for x, s in ((2, "2 $U_p$"), (law / Up, "end law")):
    ax.axvline(x, ls=":", color="k")
ax.axvline(end / Up, ls="-", color="C3", lw=1, label=f"plateau_end {end / Up:.1f} $U_p$")
ax.set(ylim=(total.max() * 1e-12, total.max() * 3), xlabel="energy / $U_p$", ylabel="dP/dE d$\\Omega$ (a.u.)",
       title="hydrogen, 800 nm, 1e14 W/cm$^2$, 8 cycles")
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()

# %% [markdown]
# Direct electrons fall by orders of magnitude beyond $2U_p$; the rescattered electrons form a plateau many decades
# lower that ends near $10U_p$. The two directions differ because the $\sin^2$ pulse with zero carrier-envelope phase
# is not symmetric under the half-cycle shift.
#
# ## 3. The energy-angle map
#
# The same call on a grid of angles gives the full map. The rescattered electrons concentrate along the axis; their
# angular structure comes from the momentum transfer at the backscattering.

# %%
en_map = np.linspace(0.02, 12 * Up, 120)
th_map = np.linspace(0.0, np.pi, 25)
pm = sfa_photoelectron_amplitudes(F, t, Ip, en_map, th_map, rescattering=True, omega=omega)
fig, ax = plt.subplots()
im = ax.pcolormesh(np.degrees(th_map), en_map / Up, np.log10(pm["density"] / pm["density"].max()), vmin=-9, vmax=0,
                   shading="nearest", cmap="viridis")
fig.colorbar(im, ax=ax, label="log$_{10}$ density (normalized)")
ax.grid(False)
ax.set(xlabel="angle from the polarization axis (deg)", ylabel="energy / $U_p$", title="SFA with rescattering")
fig.tight_layout()

# %% [markdown]
# ## 4. The alias guard of the time grid
#
# The integrals use a local-frequency Filon rule on the uniform time grid. Above the energy where the local frequency
# of the integrand, $(\sqrt{2E} + A_{\max})^2/2 + I_p$, reaches $2\pi/\Delta t$, the spectrum would carry alias
# images of the plateau that move with $\Delta t$. The library checks every call: the `alias` record of the result
# says up to which energy the grid is free of images, and an energy grid beyond it raises an `SFAAliasWarning`
# (here caught and printed) with the number of points that would be needed. `alias_free_points` gives that number
# in advance from the peak vector potential; with $E_0/\omega$, slightly above the peak of this pulse's $A(t)$ that the
# record uses, it asks for two points more.

# %%
from ultrafastq.semiclassical.sfa_photoelectrons import SFAAliasWarning, alias_free_points

t_coarse = np.linspace(0, 4 * T, 4 * 40 + 1)                  # 40 points per cycle: far too coarse
F_coarse = E0 * np.sin(np.pi * t_coarse / t_coarse[-1]) ** 2 * np.cos(omega * t_coarse)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", SFAAliasWarning)
    bad = sfa_photoelectron_amplitudes(F_coarse, t_coarse, Ip, np.linspace(0.01, 12 * Up, 50), np.array([0.0]),
                                       rescattering=False, omega=omega)
print("alias record:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in bad["alias"].items()})
print("warnings raised:", [c.category.__name__ for c in caught])
need = alias_free_points(t_coarse[-1], E0 / omega, Ip, 12 * Up)
print(f"alias_free_points for 12 Up over this pulse: {need} points ({need / 4:.0f} per cycle)")

# %% [markdown]
# ## 5. Quantum orbits for photoelectrons
#
# The direct amplitude is also a sum over saddle points, one per half-cycle, at $(\mathbf p + \mathbf A(t_s))^2 =
# -2I_p$. `strong_field.orbits.sfa_saddle_amplitudes` evaluates it for the library's $\sin^2$ pulse (`Sin2Pulse`,
# continued to complex times in closed form). The hydrogenic dipole has a pole at the saddle; the library integrates
# it by parts and adds the first correction in the asymptotic parameter
# $\varepsilon = \sqrt{(1 + \gamma^2)F/\kappa^3}$ (`order=1`). Against the numerical SFA, three cycles:

# %%
from ultrafastq.strong_field.orbits import Sin2Pulse, sfa_saddle_amplitudes

pulse = Sin2Pulse(E0, omega, 3)
t3 = np.linspace(0, pulse.t_end, 12001)
en3 = np.linspace(0.05, 1.6, 10) * pulse.Up
an3 = np.array([0.0, 1.0, np.pi])
M_num = sfa_photoelectron_amplitudes(pulse.Ez(t3), t3, Ip, en3, an3, rescattering=False)["M0"]
p3 = np.sqrt(2 * en3)[:, None]
err = {}
for order in (0, 1):
    M_spa = sfa_saddle_amplitudes(pulse, Ip, p3 * np.cos(an3), p3 * np.sin(an3), order=order)["M"]
    err[order] = float(np.sqrt(np.sum(np.abs(M_spa - M_num) ** 2) / np.sum(np.abs(M_num) ** 2)))
eps = np.sqrt((1 + (omega / E0) ** 2) * E0)        # gamma = omega kappa / E0 and kappa = 1 for hydrogen
print(f"relative L2 deviation from the numerical SFA: order 0 {err[0]:.4f} (eps = {eps:.3f}), "
      f"order 1 {err[1]:.4f} (eps^2/2 = {eps**2 / 2:.3f})")

# %% [markdown]
# ## Checks
#
# The comb sits at $n\omega - I_p - U_p$ at both intensities (within 0.03 $\omega$, while a comb that ignored $U_p$ would
# be off by half a photon at one of them); the direct electrons fall by more than three decades from $2U_p$ to $5U_p$; the plateau ends within
# 6 % of $10.007\,U_p + 0.538\,I_p$; the production grid is alias-free and the coarse one is flagged with a warning;
# the saddle-point SFA is within $\varepsilon$ at order 0 and within $\varepsilon^2/2$ with the first correction.

# %%
assert all(abs(v[3][0]) < 0.03 for v in combs.values()) and abs(((dU + 0.5) % 1.0) - 0.5) > 0.4
assert direct_fall > 3
assert abs(end / law - 1) < 0.06
assert pe["alias"]["ok"] and not bad["alias"]["ok"] and any(c.category is SFAAliasWarning for c in caught)
assert need > len(t_coarse)
assert err[0] < eps and err[1] < eps**2 / 2 and err[1] < err[0] / 5
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `sfa_photoelectron_amplitudes` gives direct and rescattered amplitudes and the density on any energy-angle grid;
#   its `alias` record and `SFAAliasWarning` guard the time step.
# - The ATI comb sits at $n\omega - I_p - U_p$; direct electrons end near $2U_p$, the rescattering plateau near
#   $10.007\,U_p + 0.538\,I_p$.
# - `sfa_saddle_amplitudes` is the quantum-orbit evaluation of the same amplitude.
# - Next: what the Coulomb field of the ion changes (6.5); the same spectra from the time-dependent Schrödinger
#   equation (6.6); the plateau end under bright squeezed vacuum (6.12).
