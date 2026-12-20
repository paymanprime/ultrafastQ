# %% [markdown]
# The Lewenstein model (Lewenstein, Balcou, Ivanov, L'Huillier and Corkum, PRA 49, 2117 (1994)), or strong-field
# approximation (SFA), turns the three-step model of [6.1](01_three_step_model.ipynb) into a quantum amplitude. One
# bound state, a continuum of plane waves that feel the laser field only, and no excitation of other bound states give
# the time-dependent dipole
#
# $$d(t) = i\int_0^t dt'\, d^*\big(p_s + A(t)\big)\,E(t')\,d\big(p_s + A(t')\big)\,
#   \Big(\frac{\pi}{\varepsilon + i(t-t')/2}\Big)^{3/2} e^{-iS(p_s,t,t')} + \text{c.c.},$$
#
# with the action $S = \int_{t'}^{t}[\tfrac12(p+A)^2 + I_p]$ at the stationary momentum
# $p_s = -\int_{t'}^{t}A/(t-t')$. The harmonic spectrum is $|\ddot d(\Omega)|^2$. Ground-state **depletion** multiplies
# the integrand by the survival amplitudes $a(t')a(t)$, $a(t) = \exp(-\tfrac12\int_0^t\Gamma[E])$, with the tunnelling
# rate $\Gamma$: an atom that is already ionized no longer radiates.
#
# **You will learn**
# - how to compute an SFA spectrum and read its cutoff with two estimators;
# - how to separate the short and the long orbits with a smooth weight on the excursion time;
# - what depletion does to the emission of strong pulses, and how to drive the SFA with any waveform.
#
# Library modules used: `ultrafastq.semiclassical.sfa` (through `ultrafastq.semiclassical`), `ultrafastq.utils`,
# `ultrafastq.viz`.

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
# ## 1. One SFA spectrum
#
# `sfa_dipole_response` integrates the dipole on a uniform grid (`pts_per_cycle` samples per optical cycle, a
# $\sin^2$ envelope of `n_cycles` cycles) with the hydrogenic 1s matrix elements, and returns the spectrum, its complex
# amplitude, the dipole $d(t)$ and the survival amplitude. Hydrogen at 800 nm and $1.5\times10^{14}$ W/cm², 8 cycles.

# %%
from ultrafastq.semiclassical import cutoff_energy, ponderomotive_energy, sfa_dipole_response
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

Ip = 0.5
omega = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
Up = ponderomotive_energy(E0, omega)
r = sfa_dipole_response(E0, omega, Ip, n_cycles=8, pts_per_cycle=220)
h, S = r["harmonics"], r["spectrum"]
print(f"{len(r['t'])} time points, harmonic orders up to {h.max():.0f}")
print(f"classical cutoff law (Ip + 3.17 Up)/omega = H{cutoff_energy(Ip, E0, omega) / omega:.1f}")

# %% [markdown]
# The run of this section as a setup: a coherent driver of $1.5\times10^{14}$ W/cm² at 800 nm and 8 cycles (the run
# values the notebook passes), on a hydrogen jet, `GasJet(Ip=0.5)` with `depletion=False`: the undepleted Lewenstein
# model of sections 1 to 3. Section 4 switches depletion on.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.media import GasJet

viz.setup(CoherentDriver(), GasJet(Ip=Ip, depletion=False), run={"E0": E0, "omega": omega, "n_cycles": 8})

# %% [markdown]
# Two cutoff estimators measure different things. `plateau_knee` fits the odd-harmonic peak envelope (in dB) with
# two straight lines and returns their intersection, the end of the plateau. `spectrum_cutoff` (the default "drop"
# method) returns the order where the smoothed spectrum falls 25 dB below the plateau and stays there: the end of the
# fall-off, several orders further out. Report the one your comparison needs.

# %%
from ultrafastq.semiclassical import plateau_knee, spectrum_cutoff

knee = plateau_knee(h, S, details=True)
drop = spectrum_cutoff(h, S)
print(f"plateau knee   H{knee['knee']:.1f}  (plateau slope {knee['slope_plateau']:+.2f} dB/order, "
      f"fall-off {knee['slope_falloff']:+.2f} dB/order)")
print(f"-25 dB end     H{drop:.1f}")

fig, ax = plt.subplots()
ax.semilogy(h, S / S.max(), lw=0.7, color="C0")
ax.axvline(cutoff_energy(Ip, E0, omega) / omega, ls=":", color="k", label="$I_p + 3.17\\,U_p$")
ax.axvline(knee["knee"], ls="--", color="C3", label="plateau knee")
ax.axvline(drop, ls="--", color="C2", label="-25 dB end")
ax.set(xlim=(0, 45), ylim=(1e-14, 2), xlabel="harmonic order", ylabel="spectrum (normalized)",
       title="hydrogen, 800 nm, 1.5e14 W/cm$^2$, 8 cycles")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. The cutoff law and its quantum correction
#
# Over a range of intensities the knee lies a few orders above $I_p + 3.17\,U_p$. Tunnelling makes the electron
# leave at a finite distance with a finite momentum, which raises the cutoff to $F(I_p/U_p)\,I_p + 3.17\,U_p$ with
# $F \approx 1.3$ (Lewenstein et al. 1994; [6.3](03_quantum_orbits_and_caustics.ipynb) computes $F$ from the complex
# saddle points). The SFA is fast (about 0.1 s per shot with numba), so a scan costs little.

# %%
print(f"{'I (W/cm^2)':>11s} {'Up (a.u.)':>9s} {'knee':>6s} {'classical':>9s} {'1.3 Ip + 3.17 Up':>17s}")
knees = {}
for I in (1e14, 1.5e14, 2e14, 3e14):
    e0 = intensity_wcm2_to_E0_au(I)
    rr = sfa_dipole_response(e0, omega, Ip, n_cycles=8, pts_per_cycle=220)
    up = ponderomotive_energy(e0, omega)
    knees[I] = (plateau_knee(rr["harmonics"], rr["spectrum"]), (Ip + 3.17 * up) / omega, (1.3 * Ip + 3.17 * up) / omega)
    print(f"{I:11.1e} {up:9.3f} {knees[I][0]:6.1f} {knees[I][1]:9.1f} {knees[I][2]:17.1f}")

# %% [markdown]
# The estimator needs the knee inside the computed orders: the highest order is half the number of time points per
# cycle. At $8\times10^{14}$ W/cm² the quantum cutoff (H109) lies at the top of what 220 points per cycle resolve
# (H110). The two fitted lines then cross outside the range and the knee comes out at a boundary of the fitted orders,
# which `details=True` reports as `at_boundary`. Twice the time points move the top order up and
# the knee back to the law.

# %%
E8 = intensity_wcm2_to_E0_au(8e14)
law8 = (1.3 * Ip + 3.17 * ponderomotive_energy(E8, omega)) / omega
knee8 = {}
for pts in (220, 440):
    rr = sfa_dipole_response(E8, omega, Ip, n_cycles=8, pts_per_cycle=pts)
    knee8[pts] = plateau_knee(rr["harmonics"], rr["spectrum"], details=True)
    print(f"8e14 W/cm^2, {pts} points per cycle: orders up to H{rr['harmonics'].max():.0f}, knee H{knee8[pts]['knee']:.1f}, "
          f"at_boundary {knee8[pts]['at_boundary']!r} (1.3 Ip + 3.17 Up = H{law8:.1f})")

# %% [markdown]
# ## 3. Short and long orbits
#
# The excursion time $\tau = t - t'$ labels the orbits: short ones return within about 0.65 cycles, long ones later
# ([6.1](01_three_step_model.ipynb)). `orbit_partition` returns smooth weights $w_{\rm short}(\tau)$ and
# $w_{\rm long}(\tau)$ that sum to one up to a common end. With `Ip` and `E0` given, their edges are error functions
# whose width suppresses the spurious edge emission of a hard window below the tunnelling factor of the orbits. The
# weights enter through `excursion_weight`.

# %%
from ultrafastq.semiclassical import orbit_partition

part = orbit_partition(omega, Ip=Ip, E0=E0)
tau = np.linspace(0.0, part["tau_max"], 400)
sum_dev = float(np.max(np.abs(part["short"](tau) + part["long"](tau) - part["total"](tau))))
print(f"edge width {part['width']:.3f} T, partition ends at {part['tau_max'] / (2 * np.pi / omega):.2f} T; "
      f"short + long - total = {sum_dev:.1e}")

orbits = {lab: sfa_dipole_response(E0, omega, Ip, n_cycles=8, pts_per_cycle=220, excursion_weight=part[lab])
          for lab in ("short", "long")}


def comb_contrast(hh, ss, lo=15, hi=27):
    """Median ratio of the odd-harmonic peaks to the minima half-way between them."""
    peaks = [ss[(hh > q - 0.3) & (hh < q + 0.3)].max() for q in range(lo, hi, 2)]
    dips = [ss[(hh > q + 0.7) & (hh < q + 1.3)].min() for q in range(lo, hi, 2)]
    return float(np.median(np.array(peaks) / np.array(dips)))


contrast = {lab: comb_contrast(o["harmonics"], o["spectrum"]) for lab, o in orbits.items()}
for lab, o in orbits.items():
    print(f"{lab:5s} orbits: knee H{plateau_knee(o['harmonics'], o['spectrum']):.1f}, "
          f"comb contrast H15-H27 {contrast[lab]:.1f}")

# %% [markdown]
# Both families reach the same cutoff, but only the short orbits keep a clean comb of odd harmonics. The phase of a
# long orbit changes fast with the intensity, which sweeps along the pulse envelope: its harmonics are chirped and
# broadened into a continuum. This is why phase matching, which favours the short orbits, gives clean harmonics.

# %%
fig, ax = plt.subplots()
for lab, c in (("long", "C0"), ("short", "C1")):
    o = orbits[lab]
    ax.semilogy(o["harmonics"], o["spectrum"], lw=0.7, color=c, label=f"{lab} orbits")
ax.set(xlim=(10, 40), ylim=(1e-12, 1e-5), xlabel="harmonic order", ylabel="spectrum (a.u.)",
       title="orbit-resolved SFA spectra")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. Ground-state depletion
#
# `ground_state_survival` integrates the absolute ADK rate of a hydrogen-like 1s state,
# $\Gamma(E) = 4\kappa^5/|E|\,\exp(-2\kappa^3/3|E|)$ with $\kappa = \sqrt{2I_p}$, along the instantaneous field. In a
# constant field the population decays exactly as $e^{-\Gamma t}$ (a regression anchor of the library). Over a pulse,
# the ionized fraction grows quickly with the peak intensity.

# %%
from ultrafastq.semiclassical import adk_rate_absolute, ground_state_survival

t_c = np.linspace(0.0, 200.0, 2001)
const = ground_state_survival(t_c, np.full_like(t_c, 0.06), Ip)
decay_dev = abs(const["population"][-1] / np.exp(-adk_rate_absolute(np.array([0.06]), Ip)[0] * t_c[-1]) - 1)
print(f"constant field 0.06 a.u.: population after 200 a.u. {const['population'][-1]:.6f}, "
      f"relative deviation from exp(-Gamma t) {decay_dev:.1e}")

surv = {}
for I in (1.5e14, 3e14, 5e14):
    rr = sfa_dipole_response(intensity_wcm2_to_E0_au(I), omega, Ip, n_cycles=8, pts_per_cycle=220, depletion=True)
    surv[I] = rr
    print(f"{I:.1e} W/cm^2: ionized fraction at the end of the pulse {rr['ionization_fraction']:.3f}")

# %% [markdown]
# With depletion on, the atom radiates only while its ground state lasts. `cycle_emission_weights` gives the share of
# the dipole emitted in each optical cycle: at $5\times10^{14}$ W/cm² the emission moves to the leading edge of the
# pulse, before the peak, and the plateau drops. This single-atom clamp is what bounds the cutoff extension of
# quantum drivers ([Chapter 2](../02_quantum_hhg/README.md); for photoelectrons, [6.12](12_showcase_electron_clamp.ipynb)).

# %%
E5 = intensity_wcm2_to_E0_au(5e14)
free5 = sfa_dipole_response(E5, omega, Ip, n_cycles=8, pts_per_cycle=220, depletion=False)
dep5 = surv[5e14]
cycles = np.arange(len(dep5["cycle_emission_weights"]))
mean_cycle = {name: float(np.sum((cycles + 0.5) * x["cycle_emission_weights"])) for name, x in (("free", free5), ("depleted", dep5))}
band = (free5["harmonics"] > 15) & (free5["harmonics"] < 25)
plateau_drop = float(np.mean(dep5["spectrum"][band]) / np.mean(free5["spectrum"][band]))
print(f"emission-weighted time: {mean_cycle['free']:.2f} cycles without depletion, {mean_cycle['depleted']:.2f} with it "
      f"(the pulse peaks at 4 cycles)")
print(f"plateau H15-H25 with depletion / without: {plateau_drop:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
for I, c in ((1.5e14, "C0"), (3e14, "C1"), (5e14, "C3")):
    rr = surv[I]
    ax1.plot(rr["t"] * omega / (2 * np.pi), np.abs(rr["survival_amplitude"]) ** 2, color=c, label=f"{I:.1e} W/cm$^2$")
ax1.set(xlabel="time (cycles)", ylabel="ground-state population", title="depletion over the pulse")
ax1.legend(fontsize=8)
ax2.bar(cycles - 0.2, free5["cycle_emission_weights"], width=0.4, label="no depletion")
ax2.bar(cycles + 0.2, dep5["cycle_emission_weights"], width=0.4, label="depletion")
ax2.set(xlabel="optical cycle", ylabel="share of the emission", title="5e14 W/cm$^2$")
ax2.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The rates are ADK's tunnel rates. Hydrogen's barrier-suppression field, $F_{\rm BSI} = I_p^2/4Z = 0.0625$ a.u.,
# corresponds to $1.37\times10^{14}$ W/cm², and every intensity of this section lies above it (sections 1 to 3 run
# without depletion, so no rate enters there). At the crests of such a field the barrier lies below the bound level
# and the electron leaves over it, where a tunnel formula leaves its regime: ADK's rates are those of the weak-field
# limit, and for hydrogen, whose exact static rates are known, they are too large here. The ionized fractions above
# are therefore the ADK model's, not hydrogen's; the conclusion drawn from them, that a pulse which empties the
# ground state emits on its leading edge, holds for any rate that empties it.
#
# The `depletion` view at $5\times10^{14}$ W/cm² draws this: the 8-cycle sin² pulse with the barrier-suppression
# field marked, which the central cycles cross; the instantaneous rate; and the ground-state population, each with
# ADK (solid) against hydrogen's exact static rates (dashed). ADK ionizes 100.0 % of the atoms, the exact static
# rates 92.1 %. The badge reads "outside validity": its check, $E_0/F_{\rm BSI}$ = 1.91, lies outside the range
# below one where the ADK model holds.

# %%
viz.mechanism(GasJet(Ip=Ip), "depletion", intensity_wcm2=5e14, omega=omega, n_cycles=8)

# %% [markdown]
# ## 5. Any waveform: a two-colour field
#
# `field_fn` replaces the built-in pulse by any sampled field $E(t)$ on the internal grid; `E0` then only sets the
# scale of the grid heuristics. Adding a second harmonic, $E(t) = E_0 f(t)[\cos\omega t + 0.2\cos 2\omega t]$, breaks
# the half-cycle symmetry $d(t + T/2) = -d(t)$ that forbids even harmonics. Below the plateau, where the comb is clean,
# the even orders rise to the level of the odd ones. A longer pulse (16 cycles) sharpens the lines.

# %%
from ultrafastq.semiclassical import sfa_dipole_spectrum

n_cyc = 16
t_end = n_cyc * 2 * np.pi / omega


def two_colour(t):
    return E0 * np.sin(np.pi * t / t_end) ** 2 * (np.cos(omega * t) + 0.2 * np.cos(2 * omega * t))


h1, s1 = sfa_dipole_spectrum(E0, omega, Ip, n_cycles=n_cyc, pts_per_cycle=220)
h2, s2 = sfa_dipole_spectrum(E0, omega, Ip, n_cycles=n_cyc, pts_per_cycle=220, field_fn=two_colour)


def line(hh, ss, q, hw=0.3):
    m = (hh > q - hw) & (hh < q + hw)
    return float(np.trapezoid(ss[m], hh[m]))


even_odd = {}
for name, (hh, ss) in (("one colour", (h1, s1)), ("two colour", (h2, s2))):
    even = np.mean([line(hh, ss, q) for q in (4, 6, 8, 10)])
    odd = np.mean([line(hh, ss, q) for q in (3, 5, 7, 9, 11)])
    even_odd[name] = even / odd
    print(f"{name}: even/odd line power, H3-H11 = {even_odd[name]:.2e}")

fig, ax = plt.subplots()
ax.semilogy(h1, s1, lw=0.7, label="$\\omega$")
ax.semilogy(h2, s2, lw=0.7, label="$\\omega + 2\\omega$ (20 % field)")
ax.set(xlim=(2, 14), ylim=(1e-12, 1e-4), xticks=range(2, 15), xlabel="harmonic order", ylabel="spectrum (a.u.)",
       title="even harmonics from a broken symmetry")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The knee lies within 5 % of the quantum cutoff $1.3\,I_p + 3.17\,U_p$ at every intensity and above the classical
# law; a knee at the boundary of the computed orders is flagged, and a finer time grid brings it back to the law; the
# orbit weights add up to the total; the short orbits keep a comb at least five times cleaner than the long
# ones and both share the cutoff; constant-field depletion is exactly exponential; the ionized fraction grows with
# the intensity; strong-field emission moves to the leading edge and the plateau drops; the second colour switches
# on even harmonics.

# %%
for I, (k, classical, quantum) in knees.items():
    assert abs(k / quantum - 1) < 0.05 and k > classical
assert knee8[220]["at_boundary"] == "low" and knee8[440]["at_boundary"] is None and abs(knee8[440]["knee"] / law8 - 1) < 0.05
assert sum_dev < 1e-12
assert contrast["short"] > 5 * contrast["long"]
assert abs(plateau_knee(orbits["short"]["harmonics"], orbits["short"]["spectrum"]) - knee["knee"]) < 2.0
assert decay_dev < 1e-10
fr = [surv[I]["ionization_fraction"] for I in (1.5e14, 3e14, 5e14)]
assert fr[0] < fr[1] < fr[2] and fr[2] > 0.99
assert mean_cycle["depleted"] < mean_cycle["free"] - 1.0 and plateau_drop < 0.1
assert even_odd["one colour"] < 1e-2 and even_odd["two colour"] > 0.1
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `sfa_dipole_response` gives the Lewenstein spectrum in a fraction of a second; `plateau_knee` reads the plateau
#   end (with `details=True` it flags a knee at the boundary of the computed orders), `spectrum_cutoff` the -25 dB
#   end of the fall-off.
# - The knee follows $\approx 1.3\,I_p + 3.17\,U_p$; short and long orbits share it, but only the short ones keep a
#   comb.
# - Depletion (`depletion=True`) confines the emission of strong pulses to the leading edge and lowers the plateau;
#   `field_fn` drives the same model with any waveform.
# - Next: the orbits as complex saddle points, and what happens to them at the cutoff (6.3). Photoelectrons of the same
#   model: 6.4.
