# %% [markdown]
# An inverted medium of two-level emitters amplifies its own spontaneous emission: amplified spontaneous emission
# (ASE) and, for strong collective coupling, superfluorescence, the light of X-ray lasers pumped by inner-shell
# ionization. `propagation.maxwell_bloch` integrates the stochastic Maxwell-Bloch equations in one dimension: emitters
# (upper level $u$, lower level $l$) in $N_z$ slices along $z$, in the retarded time $\tau = t - z/c$, coupled with the
# rate $\gamma$ to one forward-propagating mode whose field $E$ is in units of $\sqrt{\text{photons per unit time}}$:
#
# $$E_{k+1} = E_k + \sqrt\gamma\,(N_k s_k + P_k), \qquad
#   \frac{ds}{d\tau} = -\frac{\Gamma_2}{2}s + \sqrt\gamma\,(\rho_{uu} - \rho_{ll})\,F_k,$$
#
# with $s = \langle\sigma\rangle$ the coherence of slice $k$ ($N_k$ emitters), $F_k$ the field they see, populations
# that exchange energy with the field, and decay rates $\Gamma_u, \Gamma_l$ and $\Gamma_2$ (twice the decay of the
# coherence). Spontaneous emission enters as a stochastic polarization $P_k$, an Ornstein-Uhlenbeck process (Chuchurka
# et al., PRA 109, 033725 (2024)), with one of two noise multipliers: `"phenomenological"` (the default) or
# `"hermitian"`, the Hermitian stochastic methodology of Chuchurka, Sukharnikov and Rohringer (arXiv:2402.04069, a
# preprint). Normally ordered moments of the field are averages over trajectories.
#
# **The documented domain.** The equations are exact in two limits that the library checks: one emitter (Hermitian
# noise, against the exact cascaded master equation) and the linear regime of many emitters per slice (both noises,
# against the two-point closure). For a cascade of a few single emitters the Hermitian noise overestimates
# the emitted photons by 2.8 % (two emitters) to 5-8 % (four to seven): a property of the equations' closure of the
# emitters' correlations, the same at every step size (record `maxwell_bloch_cascade_domain`); the phenomenological
# noise overestimates them by 60-85 %. The equations are not a few-emitter method, so this notebook keeps to the two
# valid limits and uses the exact master equation for the cascades.
#
# **You will learn**
# - how to set up a medium and run batched trajectories, with their diagnostics;
# - that the linear regime meets the two-point closure, with the Gaussian statistics $g^{(2)} = 2$ of ASE;
# - that one emitter needs the Hermitian noise, and what the exact cascade of a few emitters looks like.
#
# Library modules used: `ultrafastq.propagation.maxwell_bloch`, `ultrafastq.fields`, `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.propagation import maxwell_bloch as MB
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
print("noise variants:", MB.VARIANTS)
print("the Hermitian methodology in the provenance registry:", uq.provenance.status_of("2402.04069"))

# %% [markdown]
# ## 1. The linear regime: amplified spontaneous emission
#
# The medium of cell maxwell-bloch-linear-closure: 40 slices of 200 emitters, all inverted ($\rho_{uu} = 1$), coupling
# $\gamma = 10^{-3}$, upper
# decay $\Gamma_u = 1$ and a fast lower-level decay $\Gamma_l = 5$; the gain of the whole medium is $\gamma n = 8$ with
# $n = \sum_k N_k = 8000$ emitters. The field stays weak enough that the populations follow their field-free decay
# (no depletion), and the equations are linear in the field. Their mean output flux then has a closed integral form,
# the two-point closure `linear_closure` (the Green's function of the linear equations driven by the same noise), and
# the output is a Gaussian field with $g^{(2)} = 2$: the cumulant ladder stops at its second rung. We run 16,000
# trajectories of each noise variant (`seed` fixes them).

# %%
tau = np.linspace(0.0, 2.0, 11)
medium = MB.MaxwellBlochMedium(atoms=200.0, gamma=8.0 / 8000.0, gamma_u=1.0, gamma_l=5.0, n_slices=40)
lin = {}
for variant in MB.VARIANTS:
    run = MB.simulate(medium, tau, 16000, variant=variant, seed=13, substeps=8)
    closure = MB.linear_closure(medium, tau, variant=variant)
    z = (run["flux"] - closure) / run["flux_err"]
    depletion = float(np.max(np.abs(run["pop_u"][:, -1] / np.exp(-tau) - 1)))
    lin[variant] = {"run": run, "closure": closure, "z": z, "depletion": depletion}
    print(f"{variant:16s}: largest |simulation - closure| = {np.max(np.abs(z)):.2f} standard errors, mean ratio "
          f"{np.mean(run['flux'][1:] / closure[1:]):.4f}, depletion of the last slice {depletion:.1e}")
    print(f"{'':16s}  g2 = {np.round(run['g2'][1:], 3)}")
print("diagnostics (Hermitian):", lin["hermitian"]["run"]["diagnostics"])

# %% [markdown]
# The medium of this section as `viz.setup` draws it: 40 slices of 200 inverted emitters coupled at
# $\gamma = 10^{-3}$ to one forward mode, whose photons a photon-number-resolving detector counts; the moments the
# trajectories average are what such a detector measures.

# %%
from ultrafastq.measure.detectors import PNRDetector

viz.setup(medium, PNRDetector())

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
for variant, color in (("phenomenological", "C0"), ("hermitian", "C1")):
    v = lin[variant]
    ax1.errorbar(tau, v["run"]["flux"], yerr=2 * v["run"]["flux_err"], fmt="o", ms=3, color=color, label=f"{variant} (16,000 traj.)")
    ax1.plot(tau, v["closure"], "-", color=color, lw=1)
    ax2.plot(tau[1:], v["run"]["g2"][1:], "o-", ms=3, color=color, label=variant)
ax1.plot([], [], "k-", lw=1, label="two-point closure")
ax1.set(xlabel="$\\Gamma_u \\tau$", ylabel="output flux (photons per unit time)", title="ASE in the linear regime")
ax1.legend(fontsize=8)
ax2.axhline(2.0, color="k", lw=0.8)
ax2.set(xlabel="$\\Gamma_u \\tau$", ylabel="$g^{(2)}$", ylim=(1.8, 2.2), title="Gaussian (thermal) statistics")
ax2.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The two noise models give different fluxes (the phenomenological one radiates more), and each meets its own closure:
# in the linear regime the equations are exact for either noise model, and the closure decides between them only
# through the physics of the noise. The output trajectories also make a field object (`to_field_object`):
# one mode per time point, a non-Gaussian part of samples in the P representation, and the moment-matched Gaussian
# part, whose normally ordered photon numbers are the mean fluxes.

# %%
small = MB.simulate(medium, tau, 2000, variant="hermitian", seed=5, substeps=8, keep_fields=True)
field = MB.to_field_object(small)
N_diag = field.state.nbar                                  # <a^dag a> per time-point mode: |mu|^2 + diag(N)
print(f"{type(field).__name__}: {field.n_modes} modes on the time grid, label {field.label!r}")
print(f"largest |<a^dag a> of the Gaussian part - mean flux| = {np.max(np.abs(N_diag - small['flux'])):.1e}")

# %% [markdown]
# The output as `field_object` draws a `FieldObject`: its Gaussian part on the 11 time points, the mean field (zero:
# ASE has no phase), the band of one standard deviation and six shots sampled from it, and the covariance of the
# field between times, largest near the flux maximum. The badge reads "? validity unknown": the view draws the
# Gaussian part only and checks nothing beyond its own consistency (the diagonal of the covariance is the variance).

# %%
viz.mechanism(field, "field_object")

# %% [markdown]
# ## 2. One emitter: the Hermitian noise is exact
#
# A single emitter ($\gamma = 0.3$, $\Gamma_u = 1$, initially excited) radiates into the mode as
# $E_\mathrm{out} = E_\mathrm{in} + \sqrt\gamma\,\sigma$: the input-output relation of a chiral waveguide. The exact
# cascaded master equation (`cascaded_exact`, Gardiner PRL 70, 2269 (1993); Carmichael PRL 70, 2273 (1993)) gives
# the output flux; the Hermitian noise reproduces it within the sampling error, the phenomenological noise does not.

# %%
tau1 = np.linspace(0.0, 2.0, 21)
exact1 = MB.cascaded_exact(1, 0.3, 1.0, tau1)
one = MB.MaxwellBlochMedium(atoms=1.0, gamma=0.3, gamma_u=1.0, n_slices=1)
herm = MB.simulate(one, tau1, 40000, variant="hermitian", seed=1, substeps=4)
phen = MB.simulate(one, tau1, 8000, variant="phenomenological", seed=1, substeps=4)
z_one = np.abs(herm["flux"] - exact1["flux"]) / (herm["flux_err"] + 1e-300)
photons = np.trapezoid(herm["flux"], tau1) / np.trapezoid(exact1["flux"], tau1)
print(f"Hermitian noise: largest deviation {np.max(z_one):.2f} standard errors; emitted photons / exact = {photons:.4f}")
print(f"phenomenological noise at tau = 1: {phen['flux'][10] / exact1['flux'][10]:.2f} times the exact flux")
fig, ax = plt.subplots()
ax.plot(tau1, exact1["flux"], "k-", label="exact cascaded master equation")
ax.errorbar(tau1, herm["flux"], yerr=2 * herm["flux_err"], fmt="o", ms=3, label="Hermitian noise (40,000 traj.)")
ax.plot(tau1, phen["flux"], "s", ms=3, label="phenomenological noise (8,000 traj.)")
ax.set(xlabel="$\\Gamma_u \\tau$", ylabel="output flux", title="One emitter, $\\gamma = 0.3$, $\\Gamma_u = 1$")
ax.legend(fontsize=9)
fig.tight_layout()

# %% [markdown]
# Both limits as `maxwell_bloch` draws them: the one emitter of this section, the notebook's 40,000 Hermitian
# trajectories (`few_run`) against the exact cascade, and the dense medium of section 1 in the linear regime, the
# view's own 4,000 Hermitian trajectories against the two-point closure. Its checks: the emitted photons within 0.5
# % of the exact cascade, the dense flux within 2.3 % of the closure (the view's default of 400 trajectories leaves
# a sampling error of several per cent on this medium).

# %%
viz.mechanism(medium, "maxwell_bloch", n_atoms=1, gamma=0.3, gamma_u=1.0, tau_max=2.0, n_tau=21, few_run=herm,
              n_traj=4000)

# %% [markdown]
# ## 3. Cascades of a few emitters: the exact master equation
#
# For a few emitters in a row, one per slice, the dense cascaded master equation is the reference ($2^n$ states, up to
# seven emitters). Each emitter is driven by the light of those upstream, so the emission becomes collective: from
# three emitters on the flux rises before it decays, a superradiant burst that peaks later and higher with every
# emitter added, and more photons per emitter go into the mode than the 0.59 an isolated emitter radiates in this
# window. These are the configurations where the stochastic equations carry their documented excess, so we show the
# exact results alone.

# %%
tau_c = np.linspace(0.0, 4.0, 81)
fig, ax = plt.subplots()
casc = {}
for n in (1, 2, 3, 4, 5):
    ex = MB.cascaded_exact(n, 0.6, 1.0, tau_c)
    casc[n] = {"photons": float(np.trapezoid(ex["flux"], tau_c)), "peak": float(ex["flux"].max()),
               "t_peak": float(tau_c[np.argmax(ex["flux"])]), "g2_0": float(ex["flux2"][0] / max(ex["flux"][0], 1e-300) ** 2)}
    ax.plot(tau_c, ex["flux"], label=f"{n} emitter{'s' if n > 1 else ''}")
ax.set(xlabel="$\\Gamma_u \\tau$", ylabel="output flux", title="Exact cascades, $\\gamma = 0.6$, $\\Gamma_u = 1$, all excited")
ax.legend(fontsize=9)
fig.tight_layout()
print(f"{'n':>2s} {'photons':>8s} {'per emitter':>12s} {'peak flux':>10s} {'peak time':>10s} {'g2(0)':>7s}")
for n, v in casc.items():
    print(f"{n:2d} {v['photons']:8.4f} {v['photons'] / n:12.4f} {v['peak']:10.4f} {v['t_peak']:10.2f} {v['g2_0']:7.3f}")

# %% [markdown]
# At $\tau = 0$ the output is the vacuum-seeded spontaneous emission of fully excited emitters, with
# $g^{(2)}(0) = 2(n-1)/n$: antibunched for one emitter, approaching the thermal value 2 for many, the statistics the
# linear regime of section 1 reaches. One emitter radiates $\gamma/\Gamma_u = 0.6$ photons in total; the exact
# cascade shows how the collective emission grows.
#
# ## Checks
#
# The linear regime against the two-point closure within 3.5 standard errors and 3 % in the mean, with the populations
# undepleted and $g^{(2)} = 2$ within its error; the field object carrying the fluxes; one emitter with the Hermitian
# noise within four standard errors and its photons within 2 %, the phenomenological noise far off; the exact cascade's
# photons and $g^{(2)}(0)$ against their closed forms, and its burst growing with the number of emitters.

# %%
for variant, v in lin.items():
    run = v["run"]
    g2_err = 2 * run["flux2_err"] / run["flux"] ** 2 + 4 * run["flux_err"] / run["flux"]
    assert np.max(np.abs(v["z"])) < 3.5 and abs(np.mean(run["flux"][1:] / v["closure"][1:]) - 1) < 0.03
    assert v["depletion"] < 0.01
    assert np.max(np.abs(run["g2"] - 2.0) / g2_err) < 3.0
assert lin["phenomenological"]["closure"][5] > lin["hermitian"]["closure"][5]
assert np.max(np.abs(N_diag - small["flux"])) < 1e-6 * small["flux"].max()
assert np.max(z_one) < 4.0 and abs(photons - 1) < 0.02
assert phen["flux"][10] / exact1["flux"][10] > 1.5
assert abs(casc[1]["photons"] - 0.6 * (1 - np.exp(-4.0))) < 1e-3
for n, v in casc.items():
    assert abs(v["g2_0"] - 2 * (n - 1) / n) < 1e-9
assert all(casc[n + 1]["peak"] > casc[n]["peak"] and casc[n + 1]["t_peak"] >= casc[n]["t_peak"] for n in (1, 2, 3, 4))
assert casc[5]["photons"] / 5 > casc[1]["photons"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `maxwell_bloch.simulate` runs batched stochastic trajectories with an explicit Heun step that resolves the fastest
#   rate, and reports diagnostics (clipped noise multipliers, tail index, drift, step counts).
# - In the linear regime of many emitters per slice both noise models meet the two-point closure, with $g^{(2)} = 2$.
# - For one emitter the Hermitian noise is exact; for cascades of a few emitters the equations overestimate the photons
#   by 3-8 % (documented), and `cascaded_exact` is the reference.
# - Next: the direction showcase of this chapter, the certified photon statistics of a macroscopic harmonic
#   ([5.11](11_showcase_macroscopic_g2.ipynb)). X-ray quantum optics is in chapter 8
#   ([Free-electron and X-ray optics](../08_free_electron_and_xray_optics/README.md)).
