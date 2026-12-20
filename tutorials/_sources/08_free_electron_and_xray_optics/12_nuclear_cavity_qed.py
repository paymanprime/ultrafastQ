# %% [markdown]
# The 14.4 keV Mössbauer transition of $^{57}$Fe has a natural linewidth of only $\Gamma_0 = 4.7$ neV (a lifetime of
# about 140 ns). Put a thin layer of these nuclei into an X-ray thin-film cavity, a stack of nanometre layers probed at grazing
# incidence, and a single X-ray photon is shared by the whole ensemble as a collective excitation. Coupled to a lossy
# cavity mode it decays faster than one nucleus would (superradiance) and its line moves (the collective Lamb shift).
# When the mode decays much faster than it exchanges energy with the nuclei it can be eliminated adiabatically, which
# gives the Heeg-Evers formulas (Phys. Rev. A 88, 043828 (2013)): for $N$ nuclei with coupling $g$, a mode of linewidth
# $\kappa$ detuned by $\Delta_c$,
#
# $$\delta_{\rm CLS} = \frac{N g^2 \Delta_c}{\Delta_c^2 + \kappa^2/4}, \qquad \Gamma_{\rm SR} = \frac{N g^2 \kappa}{\Delta_c^2 + \kappa^2/4},$$
#
# with the line at $\delta_{\rm CLS}$ and of width $\Gamma_0 + \Gamma_{\rm SR}$. Röhlsberger et al. observed both
# (Science 328, 1248 (2010)).
#
# **You will learn**
# - the adiabatic formulas of `NuclearCavity` and their dependence on $N$ and on the cavity detuning;
# - the single-excitation model on the open-system core (`collective_lamb_shift`, `nuclear_cavity_generator`) and a
#   QuTiP master equation (`NuclearCavity.mesolve_decay`) as two further routes, and where the adiabatic formulas fail;
# - a fit of the collective coupling to the superradiant enhancement Röhlsberger et al. report;
# - why a 14.4 keV transition with a neV linewidth cannot be integrated in the lab frame, and the frame and units the
#   library asks for instead.
#
# Library modules used: `ultrafastq.xray_qo`, `ultrafastq.open_systems`, `ultrafastq.benchmarks`. Energies and rates
# are in units of $\Gamma_0$ unless stated, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import ultrafastq as uq
from ultrafastq import units
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.capability import RegimeViolation
from ultrafastq.open_systems import LindbladGenerator, UnitScaling, require_tractable, rotating_frame, stiffness
from ultrafastq.xray_qo import NuclearCavity, collective_lamb_shift, nuclear_cavity_generator, single_excitation_eigenvalue
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The measurement of this notebook as a setup: X-rays at the 14.4 keV Mössbauer line (grey: the notebook sets their
# detuning, not a source) probe a thin-film cavity of nuclei, here §1's $N = 400$, $g = 0.5$, $\kappa = 40$ and
# $\Delta_c = 20$ (in units of $\Gamma_0$), and an avalanche photodiode records the reflection (grey). The cavity
# prints $\kappa/(g\sqrt N) = 4$ (the $g = 0.5$ it rests on equals the class's default, and a setup prints the
# values that differ from their defaults): its collective Lamb shift and superradiant rate eliminate the cavity
# adiabatically, for which the capability registry asks $\kappa/(g\sqrt N) \ge 10$; §2 shows how far the formulas
# hold.

# %%
viz.setup(viz.optics.element("X-rays, 14.4 keV", glyph="xray_source", gives=("harmonic",)),
          NuclearCavity(n_nuclei=400, g=0.5, kappa=40.0, delta_c=20.0), viz.optics.photodiode(label="APD"))

# %% [markdown]
# ## 1. Collective Lamb shift and superradiance in the adiabatic limit
#
# `NuclearCavity(n_nuclei, g, kappa, delta_c, gamma)` evaluates the formulas. Both effects grow linearly with the number
# of nuclei; against the cavity detuning the shift is dispersive and the broadening absorptive, so their ratio is
# $\Delta_c/\kappa$. `reflection_spectrum` gives the resulting Lorentzian line.

# %%
for N in (1, 100, 400, 1600):
    nc = NuclearCavity(n_nuclei=N, g=0.5, kappa=40.0, delta_c=20.0)
    print(f"N = {N:5d}: collective Lamb shift {nc.collective_lamb_shift:8.3f}, superradiant rate {nc.superradiant_rate:8.3f}, "
          f"total linewidth {nc.total_linewidth:8.3f}")
single = NuclearCavity(n_nuclei=1, g=0.0, kappa=40.0)
print(f"one nucleus, no coupling: linewidth {single.total_linewidth} (the natural width)")

dc = np.linspace(-120.0, 120.0, 241)
cls = np.array([NuclearCavity(400, 0.5, 40.0, d).collective_lamb_shift for d in dc])
gsr = np.array([NuclearCavity(400, 0.5, 40.0, d).superradiant_rate for d in dc])
detuning = np.linspace(-15.0, 15.0, 601)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
axes[0].plot(dc / 40.0, cls, label=r"$\delta_{\rm CLS}$")
axes[0].plot(dc / 40.0, gsr, label=r"$\Gamma_{\rm SR}$")
axes[0].set(xlabel=r"cavity detuning $\Delta_c/\kappa$", ylabel=r"units of $\Gamma_0$", title="N = 400, g = 0.5, $\\kappa$ = 40")
axes[0].legend(fontsize=8)
for d in (-20.0, 0.0, 20.0):
    nc = NuclearCavity(400, 0.5, 40.0, d)
    axes[1].plot(detuning, nc.reflection_spectrum(detuning), label=fr"$\Delta_c$ = {d:+.0f}: line at {nc.collective_lamb_shift:+.2f}")
axes[1].set(xlabel=r"X-ray detuning from the nuclear resonance ($\Gamma_0$)", ylabel="reflection (normalized)",
            title="the collective line")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. Three routes and the domain of the adiabatic formulas
#
# The single-excitation model keeps the mode: a basis of no excitation $|G\rangle$, the collective nuclear excitation
# $|E\rangle$ (coupled with $g\sqrt N$) and one photon in the mode $|1_c\rangle$, with nuclear decay $\Gamma_0$ and mode decay
# $\kappa$. `nuclear_cavity_generator` builds this Lindblad generator on the open-system core, and `collective_lamb_shift`
# reads the shift and the width from the eigenvalue of its effective non-Hermitian Hamiltonian that lives on the nuclei.
# `NuclearCavity.mesolve_decay` integrates the master equation in QuTiP and fits the decay rate of the excited
# population and the frequency of its coherence with the ground state, the line's shift. Deep in the bad-cavity
# regime, $\kappa \gg g\sqrt N$, all three agree, in size and in sign: with $\Delta_c = \omega_{\rm nuclear} -
# \omega_{\rm mode}$, the convention of all three, a mode below the nuclear transition shifts the line up.

# %%
deep = dict(n_nuclei=1e4, g=0.5, kappa=5000.0, delta_c=20.0, gamma=1.0)
r_deep = collective_lamb_shift(**deep)
nc_deep = NuclearCavity(**deep)
print(f"kappa/(g sqrt N) = {deep['kappa'] / (deep['g'] * np.sqrt(deep['n_nuclei'])):.0f}: shift {r_deep['collective_lamb_shift']:.6f} "
      f"(adiabatic {nc_deep.collective_lamb_shift:.6f}), width {r_deep['total_width']:.5f} (adiabatic {nc_deep.total_linewidth:.5f})")
lam = single_excitation_eigenvalue(nuclear_cavity_generator(**deep))
print(f"the eigenvalue itself: {lam:.6f}  (real part = shift, -2 x imaginary part = width)")
nc_me = NuclearCavity(n_nuclei=25, g=0.4, kappa=60.0, delta_c=0.0)
me = nc_me.mesolve_decay(t_final=3.0, n_t=400)
r_me = collective_lamb_shift(25, 0.4, 60.0, 0.0, 1.0)
print(f"QuTiP master equation (N = 25, g = 0.4, kappa = 60): fitted decay rate {me['fitted_rate']:.4f}; "
      f"adiabatic width {nc_me.total_linewidth:.4f}; single-excitation width {r_me['total_width']:.4f}")
shifts = {}
for dc in (40.0, -40.0):
    nc_dc = NuclearCavity(n_nuclei=25, g=0.4, kappa=60.0, delta_c=dc)
    shifts[dc] = (nc_dc.mesolve_decay(t_final=3.0, n_t=400)["fitted_shift"],
                  collective_lamb_shift(25, 0.4, 60.0, dc, 1.0)["collective_lamb_shift"], nc_dc.collective_lamb_shift)
    print(f"Delta_c = {dc:+.0f}: shift from the master equation {shifts[dc][0]:+.4f}, from the eigenvalue "
          f"{shifts[dc][1]:+.4f}, adiabatic {shifts[dc][2]:+.4f}")

# %% [markdown]
# Shrinking $\kappa$ at fixed $g\sqrt N$ (and $\Delta_c = 0.2\kappa$) leaves the domain of the elimination. The shift is
# the first to go wrong; once $2g\sqrt N$ exceeds $(\kappa + \Gamma_0)/2$ the mode and the nuclei hybridise into
# vacuum-Rabi-split states, and `collective_lamb_shift` raises its `strong_coupling` flag. The returned `scope` states the
# condition.

# %%
gN = 50.0
ratios = np.array([300, 100, 30, 10, 6, 4, 3, 2, 1.5, 1.0])
rows = []
for q in ratios:
    kappa = q * gN
    r = collective_lamb_shift(1.0, gN, kappa, delta_c=0.2 * kappa, gamma=1.0)
    rows.append((q, r["collective_lamb_shift"] / r["adiabatic_lamb_shift"], r["total_width"] / r["adiabatic_width"],
                 r["strong_coupling"]))
    print(f"kappa/(g sqrt N) = {q:5.1f}: shift ratio {rows[-1][1]:.3f}, width ratio {rows[-1][2]:.3f}, strong coupling {r['strong_coupling']}")
print("scope:", r["scope"])
rows = np.array(rows)

fig, ax = plt.subplots()
ax.semilogx(rows[:, 0], rows[:, 1], "o-", label="shift: full model / adiabatic")
ax.semilogx(rows[:, 0], rows[:, 2], "s-", label="width: full model / adiabatic")
ax.axvline(4.0, color="k", ls=":", lw=1, label=r"$2g\sqrt{N} = \kappa/2$")
ax.axhline(1.0, color="0.5", lw=0.8)
ax.set(xlabel=r"$\kappa/(g\sqrt{N})$", ylabel="ratio", title="validity of the adiabatic elimination")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 3. The Röhlsberger experiment
#
# The validation suite holds the two numbers of the 2010 experiment: a superradiant width of about 60 $\Gamma_0$ and a
# collective Lamb shift of more than 10 $\Gamma_0$. The ratio of the two is $\Delta_c/\kappa$, so a cavity detuned by
# $0.2\kappa$ realizes both; we fit the collective coupling $Ng^2$ that gives the width, with $\kappa = 2000\,\Gamma_0$.

# %%
ds = get_benchmark("rohlsberger2010")
q = ds.quantities
target = q["superradiant_enhancement"]["value"]
kappa_r, delta_r = 2000.0, 400.0
Ng2 = brentq(lambda x: collective_lamb_shift(1.0, np.sqrt(x), kappa_r, delta_r, 1.0)["total_width"] - target, 1.0, 1e7)
fit = collective_lamb_shift(1.0, np.sqrt(Ng2), kappa_r, delta_r, 1.0)
print(f"{ds.paper}")
print(f"fitted N g^2 = {Ng2:.4g} Gamma0^2: width {fit['total_width']:.3f} Gamma0 (target {target:.0f}), "
      f"collective Lamb shift {fit['collective_lamb_shift']:.2f} Gamma0 (reported > {q['collective_lamb_shift_gamma0']['value']:.0f}), "
      f"strong coupling {fit['strong_coupling']}, kappa/(g sqrt N) = {kappa_r / np.sqrt(Ng2):.0f}")
gamma0_ev = q["gamma0_nev"]["value"] * 1e-9
print(f"in physical units: shift {fit['collective_lamb_shift'] * gamma0_ev * 1e9:.0f} neV, width {fit['total_width'] * gamma0_ev * 1e9:.0f} neV")

# %% [markdown]
# ## 4. Twelve orders of magnitude: frames and units
#
# The transition energy is $14.4\,{\rm keV}/4.7\,{\rm neV} \approx 3\times10^{12}$ natural linewidths. A Lindblad generator
# written in the lab frame would make an integrator resolve the 14.4 keV oscillation over the 140 ns lifetime.
# `open_systems.require_tractable` measures that stiffness (the fastest Hamiltonian frequency over the slowest decay rate)
# and refuses with the remedy; `rotating_frame` removes $\omega_0$ times the excitation number, and `UnitScaling` puts times
# in $1/\Gamma_0$ and energies in $\Gamma_0$, the units of this notebook. In the rotating frame the physics is unchanged:
# the same collective eigenvalue comes back.

# %%
e_au = units.energy_to_au("14.4 keV")[0]
g0_au = units.energy_to_au("4.7e-9 eV")[0]
scale = UnitScaling(gamma0=g0_au)
omega0 = scale.to_scaled(e_au, "energy")
lifetime_ns = scale.to_atomic(1.0, "time") * units.AU_TIME_S * 1e9
print(f"transition energy in units of Gamma0: {omega0:.3e}; one unit of time 1/Gamma0 = {lifetime_ns:.0f} ns")

gen_rot = nuclear_cavity_generator(n_nuclei=400, g=0.5, kappa=40.0, delta_c=20.0)
excitations = np.diag([0.0, 1.0, 1.0])
gen_lab = LindbladGenerator(gen_rot.hamiltonian(0.0) + omega0 * excitations, gen_rot.c_ops, dims=gen_rot.dims)
try:
    require_tractable(gen_lab)
except RegimeViolation as exc:
    print(f"lab frame refused: {exc}")
gen_back = rotating_frame(gen_lab, excitations, omega0)
print(f"stiffness: lab frame {stiffness(gen_lab):.2e}, rotating frame {require_tractable(gen_back):.1f}")
lam_rot = single_excitation_eigenvalue(gen_rot)
lam_back = single_excitation_eigenvalue(gen_back)
print(f"collective eigenvalue: original {lam_rot:.8f}, after lab -> rotating frame {lam_back:.8f}")

# %% [markdown]
# ## Checks
#
# Linear scaling with $N$ and the natural width for one uncoupled nucleus; the adiabatic, single-excitation and
# master-equation routes agree in the bad-cavity limit; the adiabatic formulas drift once $\kappa/(g\sqrt N)$ falls to a
# few, and the strong-coupling flag switches on below 4; the fit reproduces both Röhlsberger numbers in the adiabatic
# regime; the lab-frame generator is refused and the rotating frame returns the same eigenvalue.

# %%
a1, a2 = NuclearCavity(100, 0.5, 40.0, 20.0), NuclearCavity(200, 0.5, 40.0, 20.0)
assert abs(a2.collective_lamb_shift / a1.collective_lamb_shift - 2) < 1e-12 and abs(a2.superradiant_rate / a1.superradiant_rate - 2) < 1e-12
assert single.total_linewidth == 1.0
assert abs(NuclearCavity(400, 0.5, 40.0, 20.0).collective_lamb_shift / NuclearCavity(400, 0.5, 40.0, 20.0).superradiant_rate - 0.5) < 1e-12
nc = NuclearCavity(400, 0.5, 40.0, 20.0)
assert abs(detuning[np.argmax(nc.reflection_spectrum(detuning))] - nc.collective_lamb_shift) < 0.03
assert abs(r_deep["total_width"] - nc_deep.total_linewidth) < 5e-3 and abs(r_deep["collective_lamb_shift"] - nc_deep.collective_lamb_shift) < 1e-4
assert abs(me["fitted_rate"] / nc_me.total_linewidth - 1) < 0.05 and abs(r_me["total_width"] / nc_me.total_linewidth - 1) < 0.02
assert all(np.sign(v) == np.sign(dc) for dc, vals in shifts.items() for v in vals)
assert all(abs(vals[0] / vals[1] - 1) < 0.02 and abs(vals[2] / vals[1] - 1) < 0.05 for vals in shifts.values())
assert abs(rows[0, 1] - 1) < 0.01 and abs(rows[0, 2] - 1) < 0.01 and abs(rows[ratios == 4.0, 1][0] - 1) > 0.3
assert not rows[ratios >= 6, 3].any() and rows[ratios <= 3, 3].all()
assert abs(fit["total_width"] - target) < 1e-6 and fit["collective_lamb_shift"] > q["collective_lamb_shift_gamma0"]["value"]
assert not fit["strong_coupling"] and kappa_r / np.sqrt(Ng2) > 10 and abs(Ng2 / 3.38e4 - 1) < 0.01
assert stiffness(gen_lab) > 1e12 and require_tractable(gen_back) < 1e3 and abs(lam_back - lam_rot) < 1e-6
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A nuclear ensemble in a lossy X-ray cavity mode shows a collective Lamb shift and superradiant broadening, both
#   linear in $N$, dispersive and absorptive in the cavity detuning.
# - The adiabatic formulas, the single-excitation model and the master equation agree for $\kappa \gg g\sqrt N$; the
#   formulas fail first in the shift as the coupling grows, and the library flags the onset of strong coupling.
# - A coupling of $Ng^2 \approx 3.4\times10^4\,\Gamma_0^2$ with a cavity detuned by $0.2\kappa$ reproduces the reported
#   superradiant width of 60 $\Gamma_0$ and a collective Lamb shift above 10 $\Gamma_0$.
# - The library refuses a lab-frame integration across twelve orders of magnitude and asks for the rotating frame.
# - Next: dynamics and control of nuclear excitations ([8.13](13_nuclear_quantum_control.ipynb)). Open systems in general:
#   [chapter 5](../05_propagation_and_decoherence/README.md).
