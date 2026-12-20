# %% [markdown]
# The SFA dipole of [6.2](02_sfa_harmonics_and_depletion.ipynb) is an integral over the ionization time $t'$, the
# recombination time $t$ and the momentum $p$ of a rapidly oscillating exponential $e^{i(\Omega t - S)}$. Where the
# action is large compared with $\hbar$ ($U_p/\omega \gg 1$), the integral is dominated by its **saddle points**,
#
# $$\tfrac12[p + A(t')]^2 + I_p = 0, \qquad \int_{t'}^{t}[p + A(\tau)]\,d\tau = 0, \qquad \tfrac12[p + A(t)]^2 + I_p = \Omega,$$
#
# the **quantum orbits**: tunnelling with negative kinetic energy (so $t'$ is complex), return to the ion, and
# recombination with the photon energy $\Omega$. Each harmonic has a short and a long orbit, the quantum versions of
# the classical ones of [6.1](01_three_step_model.ipynb). At the cutoff the two saddles coalesce, the Hessian of the
# action vanishes and the stationary-phase sum diverges: a **caustic**. The uniform (Airy) approximation of Figueira de
# Morisson Faria, Schomerus and Becker (PRA 66, 043413 (2002)) repairs it.
#
# **You will learn**
# - how to find the quantum orbits of a harmonic and compare them with the classical orbits;
# - how the harmonic phase of each orbit depends on the intensity (the trajectory-phase coefficients), and how much of
#   it survives a fluctuating quantum driver;
# - where the short and long saddles coalesce (the complex cutoff) and how the uniform sum stays finite there.
#
# Library modules used: `ultrafastq.semiclassical.saddlepoint`, `ultrafastq.semiclassical.uniform` (both through
# `ultrafastq.semiclassical`), `ultrafastq.drivers`, `ultrafastq.viz`.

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
# ## 1. The quantum orbits of one harmonic
#
# The stationary phase needs $U_p/\omega \gg 1$, so we take krypton ($I_p = 0.5145$ a.u.) at 1600 nm and
# $10^{14}$ W/cm², where $U_p/\omega \approx 31$ (the configuration of the library's uniform-asymptotics record).
# `quantum_orbits` solves the saddle-point equations for one harmonic order, starting from the classical orbits.

# %%
from ultrafastq.semiclassical import quantum_orbits

Ip = 0.5145
omega = 45.5633525 / 1600.0                     # 1600 nm in atomic units
E0 = np.sqrt(1e14 / 3.50944758e16)
Up = E0**2 / (4 * omega**2)
T = 2 * np.pi / omega
print(f"Up / omega = {Up / omega:.1f}, classical cutoff H{(Ip + 3.17 * Up) / omega:.1f}")
q0 = 81
orbs = quantum_orbits(E0, omega, Ip, q0)
for o in orbs:
    print(f"H{q0} {o['label']:5s}: t' = {o['t_ion'] / T:.3f} T, t = {o['t_rec'] / T:.3f} T, "
          f"travel time {o['travel_time'] / T:.3f} T, converged {o['converged']} (residual {o['residual']:.0e})")

# %% [markdown]
# The configuration as a setup: a coherent driver of $10^{14}$ W/cm² at 1600 nm (the run values the notebook passes)
# on krypton, `GasJet(Ip=0.5145)`. The objects stand for the configuration; the functions of this notebook take its
# numbers, and no pulse length enters: their saddle points are those of the monochromatic field.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.media import GasJet

viz.setup(CoherentDriver(), GasJet(Ip=Ip), run={"E0": E0, "omega": omega})

# %% [markdown]
# The ionization times are complex: their imaginary part, of order $\kappa/E_0$ with $\kappa = \sqrt{2I_p}$, is the
# time spent under the barrier, and sets the tunnelling factor $e^{-\mathrm{Im}\,\Phi}$ of each orbit. The
# recombination times are almost real.
#
# ## 2. Quantum against classical orbits across the plateau
#
# `saddle_point_spectrum` follows both orbits over a list of orders with Lewenstein's Gaussian bound state
# (`GaussianBound`, the model whose amplitudes the library validates against the grid SFA) and returns their
# amplitudes and travel times. The classical travel times come from `classical_return_map`.

# %%
from ultrafastq.semiclassical import GaussianBound, classical_return_map, saddle_point_spectrum

orders = np.arange(41, 126, 2)
sp = saddle_point_spectrum(E0, omega, GaussianBound(Ip), orders)
rmap = classical_return_map()
K, tau_cl = rmap["kinetic_over_up"], (rmap["phase_return"] - rmap["phase_ionization"]) / (2 * np.pi)
i_max = int(np.nanargmax(K))
K_q = (orders * omega - Ip) / Up                 # classical return energy of each order, in Up


def classical_tau(sl):
    kk, tt = K[sl], tau_cl[sl]
    o = np.argsort(kk)
    return np.where(K_q < K[i_max], np.interp(K_q, kk[o], tt[o]), np.nan)


tau_short_cl, tau_long_cl = classical_tau(slice(i_max, None)), classical_tau(slice(0, i_max + 1))
low = K_q <= 2.0
dev_low = max(np.nanmax(np.abs(sp["travel_short"][low] / T - tau_short_cl[low])),
              np.nanmax(np.abs(sp["travel_long"][low] / T - tau_long_cl[low])))
print(f"orders with a converged short orbit: {np.isfinite(sp['travel_short']).sum()} of {orders.size}; "
      f"long orbit: {np.isfinite(sp['travel_long']).sum()}")
print(f"quantum minus classical travel time up to 2 Up: at most {dev_low:.3f} T")

fig, ax = plt.subplots()
ax.plot(orders, sp["travel_short"] / T, "o", ms=3, color="C1", label="quantum, short")
ax.plot(orders, sp["travel_long"] / T, "o", ms=3, color="C0", label="quantum, long")
ax.plot(orders, tau_short_cl, "-", color="C1", lw=1, label="classical")
ax.plot(orders, tau_long_cl, "-", color="C0", lw=1)
ax.axvline((Ip + 3.1731 * Up) / omega, ls=":", color="k", label="classical cutoff")
ax.set(xlabel="harmonic order", ylabel="travel time / T", title="Kr, 1600 nm, 1e14 W/cm$^2$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The quantum orbits follow the classical ones on the plateau and stay apart a few orders beyond the classical
# cutoff, where the classical orbits have already merged. From the classical cutoff on `saddle_point_spectrum` keeps
# one orbit, the one whose contribution decays, and returns it in the short orbit's entries; the other one grows
# exponentially beyond the coalescence of the two and is dropped (a Stokes switch).
#
# The same orbits as the `quantum_orbits` view draws them for krypton at 1600 nm, from H41 (a return energy of 0.743
# $U_p$, passed as `low_up`) to five orders beyond the quantum cutoff: the real parts of the birth and return times
# of both orbits, and on the right the imaginary parts of the birth times (the time under the barrier) with the
# distance between the two return times. The two saddles come closest at q = 121.40, at the quantum cutoff Re $q_c$
# = 121.44, above the classical H115.9, and never meet on the real axis; section 5 computes the same complex cutoff.

# %%
viz.mechanism(GasJet(Ip=Ip), "quantum_orbits", intensity_wcm2=1e14, omega=omega, low_up=(41 * omega - Ip) / Up)

# %% [markdown]
# ## 3. The intensity-dependent phase of each orbit
#
# The harmonic phase of orbit $s$ changes with the intensity as $\Phi_s \approx \Phi_s(0) - \alpha_s I$. The
# trajectory-phase coefficients $\alpha_s$ govern phase matching, the chirp of the attosecond pulses and, under a
# fluctuating quantum driver, how fast each orbit's emission loses its phase (section 4).
# `harmonic_phase_derivative` takes them by central differences of the orbit amplitudes over $\pm1$ % of the
# intensity and compares them with the estimate $\tau_s/4\omega^2$ (the derivative of $U_p\tau_s$). Where the long
# orbit's phase turns by more than $\pi$ over that step, as at 1600 nm, the difference of the two phases is
# unwrapped against the intensity slope of the orbit's action, $\partial S/\partial I$, and `wraps` reports the
# turns added. Krypton at $10^{14}$ W/cm², H17 at 800 nm and H79 at 1600 nm:

# %%
from ultrafastq.semiclassical import harmonic_phase_derivative

omega8 = 45.5633525 / 800.0
pd = {}
for lam, q in ((800, 17), (1600, 79)):
    pd[lam] = harmonic_phase_derivative(E0, 45.5633525 / lam, GaussianBound(Ip), q)
    for lab, v in pd[lam].items():
        print(f"{lam} nm, H{q}, {lab:5s}: alpha = {v['alpha_1e-14_cm2_W']:7.2f} x 1e-14 cm^2/W, "
              f"tau/(4 omega^2) = {v['semiclassical_1e-14_cm2_W']:7.2f} x 1e-14 cm^2/W, turns added {v['wraps']:+d}")
fine = harmonic_phase_derivative(E0, omega, GaussianBound(Ip), 79, rel_step=0.002)
print(f"1600 nm, H79, a five times smaller step: long {fine['long']['alpha_1e-14_cm2_W']:.2f}, "
      f"short {fine['short']['alpha_1e-14_cm2_W']:.2f} x 1e-14 cm^2/W, turns added {fine['long']['wraps']:+d}")

# %% [markdown]
# At 800 nm the long orbit's coefficient is about 13 times the short one's and close to the estimate $\tau/4\omega^2$
# (the familiar values of about 1-2 and 20-25 $\times10^{-14}$ cm²/W). At 1600 nm both are much larger, and the long
# orbit's phase turns by more than $\pi$ over the $\pm1$ % step: the unwrapping restores one turn (`wraps` = −1), and
# a five times smaller step, which needs none, gives the same value. The estimate overstates the short orbit, whose kinetic energy stays small during most of its
# short excursion.
#
# ## 4. Phase coherence under a quantum driver
#
# Under a fluctuating driver every shot has its own intensity, so every shot emits each orbit with its own phase.
# `harmonic_phase_coherence(driver, mean_E0, omega, bound, order)` gives the ensemble coherence of each orbit's
# emission, $C_s = |\int P(E)A_s(E)\,dE| / \int P(E)|A_s(E)|\,dE$ over the driver's field-amplitude law, on points
# spaced so that neither orbit's phase moves by more than $\pi/4$ between neighbours. Shots in which the harmonic lies
# beyond the cutoff have no short or long orbit; `probability_beyond_cutoff` is their share. Krypton, 800 nm,
# $1.5\times10^{14}$ W/cm², H21 (mid-plateau):

# %%
from ultrafastq.drivers import BSVDriver, CoherentDriver, ThermalDriver
from ultrafastq.semiclassical import harmonic_phase_coherence

E15 = np.sqrt(1.5e14 / 3.50944758e16)
coh = {}
for name, drv in (("coherent", CoherentDriver()), ("BSV, 100 modes", BSVDriver(100)), ("BSV, 10 modes", BSVDriver(10)),
                  ("BSV, 1 mode", BSVDriver(1)), ("thermal", ThermalDriver())):
    coh[name] = harmonic_phase_coherence(drv, E15, omega8, GaussianBound(Ip), 21)
    o = coh[name]["orbits"]
    print(f"{name:15s}: coherence short {o['short']['coherence']:.3f}, long {o['long']['coherence']:.4f}; "
          f"H21 beyond the cutoff in {coh[name]['probability_beyond_cutoff']:.0%} of the shots; "
          f"{coh[name]['nodes'].size} points, resolved {coh[name]['resolved']}")

# %% [markdown]
# The laws `harmonic_phase_coherence` averages over, as intensity laws: the `intensity_law` view of BSV with 1, 10
# and 100 modes and of thermal light, with coherent light's single intensity marked. The 100-mode law is the 14 %
# spread of the next paragraph (its standard deviation is $\sqrt{2/M}$ of the mean). The badge reads "caution": the
# BSV laws are the bright-limit gamma laws, exact for a large mean photon number, which a strong-field driver has.

# %%
viz.mechanism(name="intensity_law", modes=(1, 10, 100), thermal=True, y_max=3.0)

# %% [markdown]
# A coherent driver keeps both orbits fully coherent. Under a quantum driver the long orbit, whose phase moves an order
# of magnitude faster with the intensity, loses its phase almost entirely, already with 100 modes, where the intensity
# fluctuates by only 14 % from shot to shot; the short orbit keeps most of its phase there and about half of it under
# single-mode BSV or thermal light. A quantum driver acts as a filter on the orbits. Under single-mode BSV the
# harmonic lies beyond the cutoff in about 60 % of the shots.
#
# ## 5. The complex cutoff
#
# The two saddles coalesce where the Hessian of the action vanishes on the saddle. `complex_cutoff` solves for that
# point with a complex harmonic energy $\Omega_c$ (Pisanty, Ciappina and Lewenstein, J. Phys. Photonics 2, 034013
# (2020)). Its real part is the quantum cutoff, $F(I_p/U_p)\,I_p + 3.17\,U_p$ with Lewenstein's $F \to 1.32$ as
# $I_p/U_p \to 0$; its imaginary part measures the distance of the caustic from the real axis.

# %%
from ultrafastq.semiclassical import complex_cutoff

cc = complex_cutoff(E0, omega, Ip)
print(f"1600 nm: Omega_c / omega = {cc['order_c'].real:.2f} + {cc['order_c'].imag:.2f}i "
      f"(classical cutoff H{(Ip + 3.1731 * Up) / omega:.2f}), F = {cc['F']:.4f}, residual {cc['residual']:.0e}")
F_of = {}
for ratio in (0.05, 0.25, 0.5, 1.0, 2.0):
    e = np.sqrt(4 * omega**2 * Ip / ratio)       # the field that gives this Ip/Up
    F_of[ratio] = complex_cutoff(e, omega, Ip)
    print(f"Ip/Up = {ratio:4.2f}: F = {F_of[ratio]['F']:.4f}, Im Omega_c / omega = {F_of[ratio]['order_c'].imag:.3f}, "
          f"converged {F_of[ratio]['converged']}")

# %% [markdown]
# ## 6. The uniform sum through the cutoff
#
# `uniform_spectrum` continues both saddles through the cutoff and combines their contributions
# $g_\pm e^{i\varphi_\pm}$ with the Airy function of the uniform variable $\zeta$, $(4/3)\zeta^{3/2} =
# \varphi_- - \varphi_+$: on the plateau it equals the stationary-phase pair, at the coalescence it stays finite, and
# beyond it only the decaying orbit survives. `uniform_vs_grid` compares the uniform lines and the stationary-phase
# pair with the grid lines of the same periodic Lewenstein model (`periodic_sfa_amplitudes`, the first returns of
# both orbits), by the complex deviation of each line over the local amplitude of the grid.

# %%
from ultrafastq.semiclassical import uniform_vs_grid

uvg = uniform_vs_grid(E0, omega, Ip)
q = np.array(uvg["orders"])
used = np.array(uvg["used"])
for name in ("uniform", "spa"):
    s = uvg[name]
    print(f"{name:8s}: rms deviation {s['window']['rms']:.3f} over {s['window']['n']} lines, "
          f"near and beyond the cutoff max {s['cutoff']['max']:.3f}")

fig, ax = plt.subplots()
ax.plot(q, uvg["grid_db"], "k-", lw=1.5, label="grid (periodic SFA)")
ax.plot(q, uvg["uniform_db"], "o", ms=3, color="C2", label="uniform (Airy) pair")
ax.plot(q, uvg["spa_db"], "x", ms=4, color="C3", label="stationary-phase pair")
ax.axvline(uvg["classical_cutoff_order"], ls=":", color="k")
ax.axvline(cc["order_c"].real, ls="--", color="C2", lw=1)
top = max(uvg["grid_db"])
ax.set(ylim=(top - 60, top + 15), xlabel="harmonic order", ylabel="line intensity (dB)",
       title="through the cutoff (dotted: classical, dashed: Re $\\Omega_c$)")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()

# %% [markdown]
# The stationary-phase pair blows up at the cutoff, where its Hessian vanishes; the uniform pair follows the grid
# through the plateau, the cutoff and the exponential tail. The library uses the same construction for the fold
# caustics of photoelectron momentum maps ([6.5](05_coulomb_orbits.ipynb)).
#
# ## Checks
#
# Quantum and classical travel times agree on the lower plateau; the long orbit's phase coefficient is the larger one
# and close to $\tau/4\omega^2$, and at 1600 nm its unwrapped value does not depend on the step; the coherent driver
# keeps both orbits coherent, every quantum driver here keeps the short orbit more coherent than the long one, and the
# share of shots beyond the cutoff grows with the fluctuations; $F$ approaches Lewenstein's 1.32 as $I_p/U_p \to 0$ and
# falls with $I_p/U_p$; the
# complex cutoff lies above the classical one; the uniform lines follow the grid within 15 % rms (and 20 % beyond the
# cutoff) where the stationary-phase pair fails by more than 100 %.

# %%
assert all(o["converged"] for o in orbs) and len(orbs) == 2
assert dev_low < 0.02
assert pd[800]["long"]["alpha_1e-14_cm2_W"] > 5 * pd[800]["short"]["alpha_1e-14_cm2_W"] > 0
assert abs(pd[800]["long"]["alpha_1e-14_cm2_W"] / pd[800]["long"]["semiclassical_1e-14_cm2_W"] - 1) < 0.2
assert pd[1600]["long"]["wraps"] != 0 and fine["long"]["wraps"] == 0
assert abs(pd[1600]["long"]["alpha_1e-14_cm2_W"] / fine["long"]["alpha_1e-14_cm2_W"] - 1) < 0.01
assert abs(pd[1600]["long"]["alpha_1e-14_cm2_W"] / pd[1600]["long"]["semiclassical_1e-14_cm2_W"] - 1) < 0.2
assert all(abs(coh["coherent"]["orbits"][k]["coherence"] - 1) < 1e-12 for k in ("short", "long"))
quantum = [n for n in coh if n != "coherent"]
assert all(coh[n]["resolved"] and coh[n]["orbits"]["short"]["coherence"] > coh[n]["orbits"]["long"]["coherence"] for n in quantum)
assert coh["BSV, 100 modes"]["orbits"]["short"]["coherence"] > coh["BSV, 10 modes"]["orbits"]["short"]["coherence"]
pb = [coh[n]["probability_beyond_cutoff"] for n in ("coherent", "BSV, 100 modes", "BSV, 10 modes", "BSV, 1 mode")]
assert all(a <= b for a, b in zip(pb, pb[1:])) and pb[-1] > 0.3
assert cc["converged"] and cc["residual"] < 1e-8 and cc["order_c"].real > (Ip + 3.1731 * Up) / omega
assert 1.31 < F_of[0.05]["F"] < 1.335
Fs = [F_of[r]["F"] for r in (0.05, 0.25, 0.5, 1.0, 2.0)]
assert all(a > b for a, b in zip(Fs, Fs[1:])) and Fs[-1] > 1.2
assert uvg["uniform"]["window"]["rms"] < 0.15 and uvg["uniform"]["cutoff"]["max"] < 0.2
assert uvg["spa"]["cutoff"]["max"] > 1.0
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `quantum_orbits` and `saddle_point_spectrum` give the complex short and long orbits; they follow the classical
#   orbits on the plateau.
# - `harmonic_phase_derivative` gives the trajectory-phase coefficients, unwrapped where the long orbit's phase turns
#   by more than $\pi$ over the step; `harmonic_phase_coherence` gives how much of each orbit's phase survives a
#   quantum driver.
# - `complex_cutoff` locates the caustic: the quantum cutoff $F I_p + 3.17 U_p$ with $F \approx 1.3$.
# - `uniform_spectrum` and `uniform_vs_grid` replace the divergent pair by the uniform Airy sum.
# - Next: photoelectrons in the same model, direct and rescattered (6.4); quantum orbits with the Coulomb field of the
#   ion (6.5). The phase of the orbits under quantum drivers: [Chapter 3](../03_attosecond_quantum_optics/README.md).
