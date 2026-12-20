# %% [markdown]
# After a PINEM interaction the electron is in a coherent superposition of energy sidebands, $c_n = J_n(2|g|)e^{in\phi}$
# (notebook 8.1). The variable conjugate to the sideband index $n$ is the optical phase $\theta$, the electron's arrival
# time within the optical cycle, so the state lives on a cylinder. Its Wigner function there is
#
# $$W(\theta, m) = \frac{1}{2\pi}\sum_d \rho_{m+d/2,\,m-d/2}\, e^{-id\theta},$$
#
# with $m$ on the half-integer lattice. Its energy marginal $\int d\theta\, W(\theta, m)$ is the spectrum $\rho_{mm}$ on
# the integers and its phase marginal $\sum_m W(\theta, m)$ is the temporal profile $|\psi(\theta)|^2/2\pi$.
#
# Straight after the interaction the electron carries pure phase, $\psi(\theta) = e^{2i|g|\sin(\phi - \theta)}$ (the
# Jacobi-Anger identity): its temporal profile is flat while the Wigner ridge follows $n(\theta) = 2|g|\cos(\phi - \theta)$,
# the acceleration and deceleration by the field. Free propagation then adds the phase $e^{i\beta n^2/2}$, a shear
# $\theta \to \theta + \beta n$ of the cylinder. Near $\beta \approx 1/(2|g|)$ the shear straightens the sinusoid about its
# zero crossing and the electron bunches into a train of attosecond pulses. Jeng and Ropers reconstructed such a train
# from archival data and quote 224 as at 800 nm (arXiv:2508.17594, a preprint).
#
# **You will learn**
# - the electron's Wigner function on the energy-phase cylinder (`electron_wigner`) and its two marginals;
# - why the profile is flat right after the interaction, and how `pulse_fwhm_fraction` refuses to quote a width then;
# - free propagation as a shear (`dispersion_operator`) and the distance it takes at 100 keV;
# - the optimal compression into attosecond trains (`optimal_compression`) and how a reported train width reads as a
#   coupling (`coupling_from_pulse_duration`).
#
# Library modules used: `ultrafastq.dynamics` (`electron_tomography`), `ultrafastq.provenance`, `ultrafastq.benchmarks`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import provenance
from ultrafastq.benchmarks import get_benchmark, run_validation_suite
from ultrafastq.dynamics import (coupling_from_pulse_duration, density_matrix, dispersion_operator, duration_from_fraction,
                                 electron_wigner, optimal_compression, pinem_amplitudes, pulse_fwhm_fraction)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The Wigner function right after the interaction
#
# For $|g| = 2$ (real, so $\phi = 0$) we build the density matrix of the comb and its Wigner function on 361 phases.
# The ridge returned by `electron_wigner` is the first moment of $W$ at each phase, the instantaneous energy.

# %%
G, N_MAX = 2.0, 20
rho0 = density_matrix(pinem_amplitudes(G, N_MAX))
w0 = electron_wigner(rho0, n_theta=361)
theta = w0["theta"]
slope, offset = np.polyfit(np.cos(theta), w0["ridge"], 1)
width0 = pulse_fwhm_fraction(theta, w0["intensity"])
print(f"normalisation: {w0['norm']:.12f}; energy marginal vs populations: {np.max(np.abs(w0['energy_marginal'] - w0['populations'])):.1e}")
print(f"ridge = {slope:.6f} cos(theta) + {offset:.1e}   (2|g| = {2 * G})")
print(f"temporal profile: max/min = {w0['intensity'].max() / w0['intensity'].min():.12f}, modulation {width0['modulation']:.1e}")
print(f"pulse_fwhm_fraction: {width0['fraction']} (no modulation, so no width is reported)")

# %% [markdown]
# The electron's path as a setup: an electron on its zero-loss level crosses a near field of $|g| = 2$ and then
# drifts freely, the quadratic phase $\beta n^2/2$ of `dispersion_operator` (§2 shears it by $\beta$ = 0.12 to 0.6,
# about 0.085 per millimetre at 100 keV; §3 finds the optimum). No detector closes the path: the notebook computes
# the electron's Wigner function and its temporal profile, which an energy spectrometer would not see, since the
# drift leaves the spectrum unchanged.

# %%
viz.setup(viz.modelled("electrons", by="ultrafastq.dynamics.pinem_amplitudes", glyph="electron_gun",
                       gives=("electron",), start="zero-loss level"),
          viz.modelled("near field", by="ultrafastq.dynamics.pinem_amplitudes", glyph="near_field_structure",
                       takes=("electron",), gives=("electron",), g=G, n_max=N_MAX),
          viz.modelled("free drift", by="ultrafastq.dynamics.dispersion_operator", glyph="pass", takes=("electron",),
                       gives=("electron",), beta="0.12 to 0.6 (§2); the optimum (§3)"))

# %%
def show_wigner(ax, w, title):
    vmax = np.abs(w["W"]).max()
    ax.pcolormesh(w["theta"] / (2 * np.pi), w["m"], w["W"].T, shading="nearest", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set(xlabel=r"phase $\theta/2\pi$ (optical cycles)", ylabel="energy index $m$", ylim=(-8, 8), title=title)


fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
show_wigner(axes[0], w0, f"$W(\\theta, m)$ after PINEM, $|g| = {G}$")
axes[0].plot(theta / (2 * np.pi), 2 * G * np.cos(theta), "k--", lw=1, label=r"$2|g|\cos\theta$")
axes[0].legend(fontsize=8, loc="upper right")
axes[1].bar(np.arange(-N_MAX, N_MAX + 1), w0["energy_marginal"], color="C0", label="energy marginal")
axes[1].set(xlabel="sideband index $n$", ylabel="probability", xlim=(-9, 9), title="the spectrum is the energy marginal")
fig.tight_layout()

# %% [markdown]
# ## 2. Free propagation is a shear
#
# Each energy component moves at its own speed. Over a drift length $L$ the quadratic part of the phase is
# $\beta n^2/2$ with $|\beta| = \omega^2 L/(\gamma^3 v^3)$ in atomic units, from $d^2p/dE^2 = -1/(\gamma^3 m v^3)$.
# For 100 keV electrons and 800 nm light that is about 0.085 per millimetre. `dispersion_operator(beta)` applies the
# phase; on the cylinder it shears the Wigner function, and the flat temporal profile develops peaks.

# %%
C_AU = 137.035999
gamma_e = 1.0 + 100.0 / 510.99895
v = C_AU * np.sqrt(1 - 1 / gamma_e**2)
omega = 1.5498 / uq.units.AU_ENERGY_EV
mm = uq.units.length_to_au("1 mm")[0]
beta_per_mm = omega**2 * mm / (gamma_e * v) ** 3
print(f"beta per millimetre of drift at 100 keV, 800 nm: {beta_per_mm:.4f}")

betas = (0.0, 0.12, 0.27, 0.6)
sheared = {}
for b in betas:
    c_b = np.diag(dispersion_operator(b, N_MAX)) * pinem_amplitudes(G, N_MAX)
    sheared[b] = electron_wigner(density_matrix(c_b), n_theta=361)
    f = pulse_fwhm_fraction(theta, sheared[b]["intensity"])["fraction"]
    print(f"beta = {b:4.2f} (drift {b / beta_per_mm:4.1f} mm): peak/mean intensity "
          f"{sheared[b]['intensity'].max() / sheared[b]['intensity'].mean():5.2f}, FWHM fraction {f:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.4), sharey=True)
for ax, b in zip(axes, betas[1:]):
    show_wigner(ax, sheared[b], fr"$\beta = {b}$ ({b / beta_per_mm:.1f} mm)")
fig.tight_layout()

# %%
fig, ax = plt.subplots()
for b in betas:
    ax.plot(theta / (2 * np.pi), sheared[b]["intensity"] * 2 * np.pi, label=fr"$\beta = {b}$")
ax.set(xlabel=r"phase $\theta/2\pi$ (optical cycles)", ylabel=r"temporal profile $|\psi(\theta)|^2$",
       title=f"bunching by free propagation, $|g| = {G}$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The compression at this section's coupling, as the `electron_bunching` view draws it on the grid of §3 (±30
# sidebands, 81 shears, 361 phases): the Wigner function after the near field, and after the shear $\beta = 0.27$
# that §3 finds optimal, where the density over one optical period peaks to a width of 0.078 of the period (207 as
# at 800 nm), §3's value for $|g| = 2$.

# %%
viz.mechanism(name="electron_bunching", coupling=G, n_max=30, n_beta=81, n_theta=361)

# %% [markdown]
# ## 3. The optimal compression
#
# `optimal_compression(g)` scans the shear and returns the narrowest profile with a single peak above half maximum
# per period, its full width at half maximum as a fraction of the optical period. The optimum sits near the estimate
# $1/(2|g|)$, and stronger couplings give shorter trains. Beyond the classical focus the profile splits into caustic
# fringes: several peaks above half maximum, each narrower than the focused bunch but holding a small part of the
# electron. `pulse_fwhm_fraction` counts them (`n_peaks`), `optimal_compression` returns the count at every shear
# (`peaks`), and those shears are not candidates (dotted below). `duration_from_fraction` converts a fraction into
# attoseconds at a given wavelength (the 800 nm period is 2.669 fs). The width is read on the grid of 361 phases, so
# it moves in steps of 1/361 of the period (7 as at 800 nm), which is why the curves are jagged.

# %%
compression = {gg: optimal_compression(gg, n_max=30, n_beta=81) for gg in (2.0, 4.0, 6.0)}
fig, ax = plt.subplots()
for (gg, oc), col in zip(compression.items(), ("C0", "C1", "C2")):
    one = oc["peaks"] == 1
    ax.plot(oc["betas"], np.where(one, oc["fractions"], np.nan), color=col, label=f"$|g| = {gg:.0f}$")
    ax.plot(oc["betas"], np.where(one, np.nan, oc["fractions"]), ":", color=col, lw=1)     # several peaks
    ax.plot(oc["beta"], oc["fwhm_fraction"], "ko", ms=4)
    fringes = oc["fractions"][oc["peaks"] > 1]
    print(f"|g| = {gg:.0f}: optimal beta {oc['beta']:.4f} (1/(2|g|) = {oc['beta_estimate']:.4f}, drift {oc['beta'] / beta_per_mm:.2f} mm), "
          f"FWHM {oc['fwhm_fraction']:.4f} of the period = {duration_from_fraction(oc['fwhm_fraction']):.0f} as at 800 nm, "
          f"{oc['n_peaks']} peak; narrowest fringe of a profile with several peaks {np.nanmin(fringes):.4f}")
ax.set(xlabel=r"shear $\beta$", ylabel="FWHM / optical period", yscale="log", title="compression against the shear")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. A reported train width read as a coupling
#
# Jeng and Ropers reconstruct the electron state of an earlier experiment and report a train of 8.6 % of the 800 nm
# period by maximum likelihood. The validation suite holds the numbers they quote. Inverting the compression law turns
# the width into the coupling that produces it; `coupling_from_pulse_duration` does it by root finding on
# `optimal_compression`, at its defaults ($\pm30$ sidebands, couplings bracketed between 0.5 and 20). The search takes
# about a second: each shear's temporal profile is the Wigner function's phase marginal, which for a pure comb is
# exactly $|\sum_n c'_n e^{-in\theta}|^2/2\pi$, so the scan evaluates that sum and builds the full Wigner function only
# at the optimum.

# %%
ref = provenance.PREPRINTS["2508.17594"]
print(f"reference: {ref['authors']}, '{ref['title']}' (arXiv:2508.17594, {ref['status']})")
data = get_benchmark("jeng2025").quantities
for key in ("mle_pulse_duration", "bayesian_pulse_duration", "neural_network_pulse_duration", "original_estimate"):
    print(f"  {key:30s} {data[key]['value']:6.0f} {data[key]['unit']}  ({data[key]['note']})")
d_as = duration_from_fraction(0.086, 800.0)
print(f"8.6 % of the 800 nm period: {d_as:.1f} as, {100 * (d_as / 224.0 - 1):.1f} % above the quoted 224 as")
inv = coupling_from_pulse_duration(0.086)
back = optimal_compression(inv["coupling"], n_max=30, n_beta=81)
jeng = {r.check: r.computed for r in run_validation_suite(["jeng2025"])["results"]}
print(f"coupling that compresses to 8.6 % of the period: |g| = {inv['coupling']:.4f} "
      f"(record jeng2025: {jeng['coupling_inferred_from_the_reported_width']:.4f})")
print(f"round trip: optimal_compression(|g| = {inv['coupling']:.3f}) gives {back['fwhm_fraction']:.4f} of the period at beta = {back['beta']:.3f}")

# %% [markdown]
# ## Checks
#
# The Wigner function is normalised and its energy marginal is the spectrum; right after the interaction the profile is
# flat (no width reported) and the ridge is $2|g|\cos\theta$; the shear first narrows the train, then over-shears it;
# the optimal shear lies within a factor of two of $1/(2|g|)$, its profile has one peak and the width falls with the
# coupling, while at $|g| = 6$ a fringe of an over-sheared profile is narrower than the bunch; the inversion
# returns a coupling between 1 and 3 that reproduces the width, the value record jeng2025 holds.

# %%
assert abs(w0["norm"] - 1) < 1e-9 and np.max(np.abs(w0["energy_marginal"] - w0["populations"])) < 1e-9
assert np.isnan(width0["fraction"]) and width0["modulation"] < 1e-10
assert abs(slope - 2 * G) < 1e-6 and abs(offset) < 1e-6
fr = {b: pulse_fwhm_fraction(theta, sheared[b]["intensity"])["fraction"] for b in betas[1:]}
assert fr[0.27] < fr[0.12] and fr[0.27] < fr[0.6]
ratios = [oc["beta"] / oc["beta_estimate"] for oc in compression.values()]
widths = [oc["fwhm_fraction"] for oc in compression.values()]
assert all(0.5 < r < 2.0 for r in ratios) and widths[0] > widths[1] > widths[2]
assert all(oc["n_peaks"] == 1 for oc in compression.values())
six = compression[6.0]
assert np.nanmin(six["fractions"][six["peaks"] > 1]) < six["fwhm_fraction"]     # a fringe is narrower than the bunch
assert abs(d_as - 0.086 * 800e-9 / 2.99792458e8 * 1e18) < 1e-9 and abs(d_as / 224.0 - 1) < 0.03
assert 1.0 < inv["coupling"] < 3.0 and abs(back["fwhm_fraction"] - 0.086) < 0.003
assert abs(inv["coupling"] - jeng["coupling_inferred_from_the_reported_width"]) < 1e-9
assert abs(beta_per_mm - 0.0845) < 0.002
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The electron's state on the energy-phase cylinder has a Wigner function whose marginals are the energy spectrum and
#   the temporal profile; right after PINEM the profile is flat and the ridge is the classical energy change
#   $2|g|\cos\theta$.
# - Free propagation shears the cylinder; at 100 keV and 800 nm a shear of 0.1 takes about a millimetre, and the
#   optimum near $1/(2|g|)$ bunches the electron into attosecond trains that shorten as the coupling grows.
# - A reported train width converts into the coupling of the interaction that made it.
# - Next: measuring the electron's density matrix, and how stable that inverse problem is ([8.4](04_electron_state_tomography.ipynb)).
