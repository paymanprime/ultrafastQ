# %% [markdown]
# Every strong-field process of this chapter starts with the **three-step model** (Corkum 1993; Kulander, Schafer and
# Krause 1993). An electron tunnels out of the atom near a crest of the field $E(t) = E_0\cos\omega t$, moves as a
# classical particle in the field, and may come back to the ion. At the return it can recombine and emit a photon
# of energy $I_p + E_{\rm kin}$ (high-harmonic generation), or scatter elastically and leave with a much higher drift
# energy (the rescattering plateau of photoelectrons). The model is classical, but it fixes the energy scales that the
# quantum calculations of the next notebooks reproduce: the harmonic cutoff $I_p + 3.17\,U_p$ and the photoelectron
# cutoffs $2\,U_p$ (direct) and $10\,U_p$ (backscattered), with $U_p = E_0^2/4\omega^2$.
#
# **You will learn**
# - how the return energy depends on the birth phase, and why each energy below the cutoff has a short and a long orbit;
# - where the numbers 3.17, 2 and 10 come from, and how a finite pulse lowers them;
# - how to get these scales from `ultrafastq.semiclassical` for a monochromatic field and for any pulse.
#
# Library modules used: `ultrafastq.semiclassical` (`sfa`, `saddlepoint`), `ultrafastq.semiclassical.sfa_photoelectrons`,
# `ultrafastq.utils`, `ultrafastq.viz`.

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
# ## 1. The field and its scales
#
# Atomic units throughout. The library's convention is $E(t) = E_0\cos\omega t$ with the vector potential
# $A(t) = -\int E\,dt = -(E_0/\omega)\sin\omega t$. An electron (charge $-1$) born at rest at $t_0$ has the velocity
# $v(t) = A(t) - A(t_0)$ and the drift momentum $p = -A(t_0)$. We take hydrogen ($I_p = 0.5$) at 800 nm and
# $1.5\times10^{14}$ W/cm²; the Keldysh parameter $\gamma = \omega\sqrt{2I_p}/E_0$ below one puts us in the
# strong-field regime, where the model applies (see [0.1 Getting
# started](../00_fundamentals/01_getting_started.ipynb)). At this intensity hydrogen's barrier is in fact suppressed
# at the crest: the barrier-suppression field $F_{\rm BSI} = I_p^2/4Z = 0.0625$ a.u. ($1.37\times10^{14}$ W/cm²)
# lies below the peak field, $E_0 = 1.046\,F_{\rm BSI}$, so near the crest the electron leaves over the barrier
# rather than through it. That changes the rate of the first step (tunnel rates such as ADK leave their regime
# there, notebook 6.2), not the classical motion of the second and the third that this notebook follows.

# %%
from ultrafastq.semiclassical import cutoff_energy, ponderomotive_energy
from ultrafastq.utils import HARTREE_EV, intensity_wcm2_to_E0_au, keldysh_gamma, wavelength_nm_to_omega_au

Ip = 0.5
omega = wavelength_nm_to_omega_au(800.0)
intensity = 1.5e14                                # W/cm²
E0 = intensity_wcm2_to_E0_au(intensity)
Up = ponderomotive_energy(E0, omega)
T = 2 * np.pi / omega
print(f"omega = {omega:.4f} a.u., E0 = {E0:.4f} a.u., optical period T = {T:.1f} a.u.")
print(f"Up = {Up:.4f} a.u. = {Up * HARTREE_EV:.2f} eV, Keldysh gamma = {keldysh_gamma(Ip, E0, omega):.2f}")
print(f"harmonic cutoff Ip + 3.17 Up = {cutoff_energy(Ip, E0, omega) * HARTREE_EV:.1f} eV "
      f"(harmonic order {cutoff_energy(Ip, E0, omega) / omega:.1f})")
print(f"quiver amplitude E0/omega^2 = {E0 / omega**2:.1f} bohr = {E0 / omega**2 * 0.0529:.2f} nm")

# %% [markdown]
# The three-step model at this field as `viz.mechanism(name="three_step", ...)` draws it: the potential bent by the
# peak field with the bound level $-I_p$, the return energies of 200 classical trajectories against their birth
# phase with the cutoff law, and 16 of the paths coloured by their return energy. The badge reads "outside
# validity": of its two checks the Keldysh parameter (0.871) passes and $E_0/F_{\rm BSI}$ = 1.046 does not, the
# barrier suppression of the paragraph above, which the left panel shows: the bound level lies above the bent
# barrier, so no tunnel exit is drawn. The cutoff $I_p + 3.17\,U_p$ = 42.0 eV comes from the second and third steps,
# however the first one goes.

# %%
viz.mechanism(name="three_step", intensity_wcm2=intensity, omega=omega, Ip=Ip)

# %% [markdown]
# ## 2. Return energy against birth phase
#
# `classical_trajectories` launches electrons at rest at birth phases $\phi_0 = \omega t_0$ over half a cycle, follows
# $x(t) = (E_0/\omega^2)(\cos\omega t - \cos\omega t_0) + (E_0/\omega)\sin\omega t_0\,(t - t_0)$ and records the
# kinetic energy and the travel time at the first return to $x = 0$. Only electrons born in the quarter cycle after a
# crest ($0 < \phi_0 < 90°$) come back.

# %%
from ultrafastq.semiclassical import classical_trajectories

traj = classical_trajectories(E0, omega, n_phases=2000)
phase = traj["phase"]
E_ret = traj["return_energy"]                     # nan for electrons that never return
tau = traj["return_time"]                         # travel time from birth to the first return
back = np.isfinite(E_ret)
k_max = int(np.nanargmax(E_ret))
long_ = back & (phase < phase[k_max])             # born before the most energetic return
short = back & (phase > phase[k_max])             # born after it
print(f"{back.mean():.0%} of the birth phases return; all of them lie between 0 and "
      f"{np.degrees(phase[back].max()):.1f} degrees after the crest")
print(f"largest return energy {traj['max_return_energy'] / Up:.4f} Up, for birth at {np.degrees(phase[k_max]):.1f} deg "
      f"and a travel time of {tau[k_max] / T:.3f} T")

# %% [markdown]
# The return energy has one maximum. Electrons born before it travel longer (**long orbits**), electrons born after
# it travel shorter (**short orbits**): every energy below the cutoff is reached twice. The two families are the
# origin of the two quantum orbits of the next notebooks, and of the opposite chirps of the attosecond bursts (see
# [Chapter 3](../03_attosecond_quantum_optics/README.md)).
#
# The returns as `viz.draw` draws the dict of `classical_trajectories`, with the notebook's $E_0$ and $\omega$ for
# the unit $U_p$: against the birth phase and against the travel time, the long orbits dashed and the short ones
# solid. The most energetic return, 3.176 $U_p$ on this time grid, is born 18.3° (0.319 rad) after the crest and
# travels 0.647 T. The badge reads "? no validity statement": the dict states none.

# %%
viz.draw(traj, E0=E0, omega=omega)

# %% [markdown]
# ## 3. Orbits in space
#
# A few of the orbits themselves, from the closed form of $x(t)$ above, in units of the quiver amplitude
# $E_0/\omega^2$ (about 1 nm here: the electron travels far beyond the atom before it comes back).

# %%
fig, ax = plt.subplots()
for deg, c, kind in ((5, "C0", "long"), (12, "C0", "long"), (18.3, "k", "cutoff"), (30, "C1", "short"),
                     (50, "C1", "short"), (95, "C2", "no return")):
    p0 = np.radians(deg)
    t = np.linspace(p0 / omega, p0 / omega + 1.1 * T, 600)
    x = (E0 / omega**2) * (np.cos(omega * t) - np.cos(p0)) + (E0 / omega) * np.sin(p0) * (t - p0 / omega)
    ax.plot(omega * t / (2 * np.pi), x / (E0 / omega**2), color=c, lw=1.2, label=f"{deg:g} deg ({kind})")
ax.axhline(0.0, color="k", lw=0.8)
ax.set(xlabel="time (optical cycles)", ylabel="x / ($E_0/\\omega^2$)", title="orbits born after the crest at t = 0",
       ylim=(-2.0, 2.0))
ax.legend(ncol=2, fontsize=8, loc="upper left")
fig.tight_layout()

# %% [markdown]
# The orbit born at 95 degrees drifts away for good (it contributes to direct electrons only); the black one, born
# at about 18 degrees, returns with the largest energy.
#
# The same motion over one optical cycle as the `three_step` animation draws it: four of its thirty frames, with
# twelve electrons born across the quarter cycle after the crest, each path drawn up to the frame's time and the
# electrons on their way as points; after the last frame, their return energies on the curve of §2, whose top is the
# exact 3.173 $U_p$. The strip carries the badge of its frames, "outside validity" as the view of §1: the field lies
# above hydrogen's barrier suppression ($E_0/F_{\rm BSI}$ = 1.046). In a notebook `viz.animate(name="three_step", ...)`
# plays the thirty frames itself, and `.save` writes them as HTML.

# %%
viz.animate(name="three_step", intensity_wcm2=intensity, omega=omega, Ip=Ip).strip(4)

# %% [markdown]
# ## 4. The cutoff in closed form
#
# With $\phi_1$ the return phase, the return condition is
# $\cos\phi_1 - \cos\phi_0 + \sin\phi_0(\phi_1 - \phi_0) = 0$ and the return energy is
# $2U_p(\sin\phi_1 - \sin\phi_0)^2$. The library's `classical_return_map` solves the return condition for this
# dimensionless map on a fine grid of birth phases; its maximum is the 3.17 of the cutoff law. If the electron is
# instead backscattered elastically at the return, its velocity flips, its drift momentum becomes $A(t_0) - 2A(t_1)$
# and its final energy is $2U_p(\sin\phi_0 - 2\sin\phi_1)^2$, up to about $10\,U_p$.

# %%
from ultrafastq.semiclassical import classical_return_map

rmap = classical_return_map()
print(f"classical return map: cutoff {rmap['cutoff_over_up']:.4f} Up")

phi0 = phase[back]
phi1 = phi0 + omega * tau[back]                   # return phase
x1 = (E0 / omega**2) * (np.cos(phi1) - np.cos(phi0)) + (E0 / omega) * np.sin(phi0) * tau[back]
miss = np.max(np.abs(x1)) / (E0 / omega**2)
E_back = 2 * Up * (np.sin(phi0) - 2 * np.sin(phi1)) ** 2
print(f"return condition x(t1) = 0 at the recorded returns: largest |x(t1)| = {miss:.1e} E0/omega^2 (the time grid)")
print(f"largest backscattered energy {E_back.max() / Up:.3f} Up, for birth at {np.degrees(phi0[np.argmax(E_back)]):.1f} deg")
print(f"largest direct (drift) energy A(t0)^2/2 over all births: {2 * np.max(np.sin(phase)) ** 2:.3f} Up")

# %% [markdown]
# ## 5. Photoelectron cutoffs of a real pulse
#
# A monochromatic field is an idealization. `classical_cutoffs` (in `semiclassical.sfa_photoelectrons`) takes any
# sampled field $E(t)$, builds $A(t)$ with $A(t_{\rm end}) = 0$ and maximizes the direct energy $A(t_0)^2/2$ and the
# backscattered energy over every birth time and every return within 1.5 cycles; with `interpolate=True` each return
# is located between the two time samples that bracket it (by default it is read at the sample before, which
# leaves an error of first order in the time step, 0.5 % at 16 cycles on this grid). For $\sin^2$ pulses the cutoffs
# fall slightly below $2U_p$ and $10U_p$ of the peak field, because the field changes between birth and return, and
# approach them with the pulse length (the table: 4, 8 and 16 cycles); a flat-top pulse recovers the monochromatic
# values.

# %%
from ultrafastq.semiclassical.sfa_photoelectrons import classical_cutoffs

rows = {}
for n_cycles in (4, 8, 16):
    t = np.linspace(0, n_cycles * T, n_cycles * 300 + 1)
    field = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
    rows[f"sin^2, {n_cycles} cycles"] = classical_cutoffs(field, t, omega=omega, interpolate=True)
t = np.linspace(0, 12 * T, 12 * 300 + 1)                      # 2-cycle ramps around 8 flat cycles
env = np.ones_like(t)
env[t < 2 * T] = np.sin(0.25 * np.pi * t[t < 2 * T] / T) ** 2
env[t > 10 * T] = np.sin(0.25 * np.pi * (t[-1] - t[t > 10 * T]) / T) ** 2
rows["flat top, 8 + 2 x 2 cycles"] = classical_cutoffs(E0 * env * np.cos(omega * t), t, omega=omega, interpolate=True)
print(f"{'pulse':28s} {'direct end / Up':>16s} {'backscattered end / Up':>23s}")
for name, cc in rows.items():
    print(f"{name:28s} {cc['direct_end'] / Up:16.3f} {cc['rescattered_end'] / Up:23.3f}")

# %% [markdown]
# ## Checks
#
# The integrated orbits against the closed forms: the largest return energy is 3.17 $U_p$ (3.1731 from the fine
# return map), the recorded returns satisfy $x(t_1) = 0$ to the accuracy of the time grid, the backscattered maximum is about
# 10.0 $U_p$, the direct maximum is 2 $U_p$, every energy below the cutoff is reached by one short and one long orbit,
# and the flat-top pulse reproduces 2 and 10 $U_p$.

# %%
assert abs(rmap["cutoff_over_up"] - 3.1731) < 1e-3
assert abs(traj["max_return_energy"] / Up - 3.1731) < 5e-3
assert miss < 1e-2
assert abs(E_back.max() / Up - 10.007) < 0.03
assert abs(2 * np.max(np.sin(phase)) ** 2 - 2.0) < 1e-4
assert abs(np.degrees(phase[k_max]) - 18.0) < 1.0 and abs(tau[k_max] / T - 0.65) < 0.02    # birth ~18 deg, travel ~0.65 T
for level in (0.5, 1.5, 2.5, 3.0):                                          # two orbits per energy below the cutoff
    assert (np.any(E_ret[long_] / Up > level) and np.any(E_ret[short] / Up > level)
            and np.any(E_ret[long_] / Up < level) and np.any(E_ret[short] / Up < level))
flat = rows["flat top, 8 + 2 x 2 cycles"]
assert abs(flat["direct_end"] / Up - 2.0) < 0.01 and abs(flat["rescattered_end"] / Up - 10.0) < 0.1
assert all(cc["rescattered_end"] / Up < 10.05 for cc in rows.values())
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Electrons born in the quarter cycle after a crest return; the return energy peaks at $3.17\,U_p$ for birth about
#   18 degrees after the crest and a travel time of 0.65 cycles.
# - Each lower energy is reached by a short and a long orbit; elastic backscattering at the return raises the drift
#   energy to $10\,U_p$, direct electrons stop at $2\,U_p$.
# - Finite pulses lower these numbers slightly; `classical_cutoffs` gives them for any sampled field.
# - Next: the quantum version of the same picture, the Lewenstein SFA, and what ground-state depletion does to it
#   (6.2). The orbits become complex saddle points in 6.3.
