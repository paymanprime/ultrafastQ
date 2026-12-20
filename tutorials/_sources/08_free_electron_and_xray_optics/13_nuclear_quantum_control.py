# %% [markdown]
# Notebook 8.12 looked at the collective nuclear line in the bad-cavity limit, where the mode only shifts and broadens
# it. This notebook works in the single-excitation model on the open-system core (basis $|G\rangle$, the collective
# nuclear excitations, one photon in the mode $|1_c\rangle$, with decay rates $\Gamma_0$ and $\kappa$). Four topics, three
# of them with records in the validation suite:
#
# - **Rabi oscillations.** When $2g\sqrt N$ exceeds the loss, an excitation oscillates between the nuclei and the mode
#   at $\Omega \approx 2g\sqrt N$ (Haber et al., Rabi oscillations of X-ray radiation between two nuclear ensembles, 2017).
# - **Superradiance up to strong coupling.** Below that threshold the excitation decays superradiantly, at
#   $\Gamma_0 + 4g^2N/\kappa$ while the coupling is weak, faster and faster as the coupling grows, until the decay
#   saturates at the cavity-limited rate where the two decay channels merge (an exceptional point).
# - **Electromagnetically induced transparency.** A superradiant ensemble at an antinode of the cavity field and a
#   subradiant one at a node, coupled by the cavity field, open a transparency window in the nuclear line (Röhlsberger
#   et al., Nature 482, 199 (2012)).
# - **A nuclear memory.** Switching the coupling of the ensemble off stores an excitation that arrived as a photon, for
#   up to the natural lifetime, and switching it on releases it (Bocklage et al. 2024).
#
# **You will learn**
# - strong and weak coupling of a nuclear ensemble to a cavity mode with `nuclear_rabi_oscillations`;
# - the superradiant decay rate across the exceptional point, against its closed form;
# - the transparency window of two ensembles with `nuclear_eit_spectrum`, and why one cavity mode cannot open it;
# - storage and retrieval with `nuclear_memory`, and what limits the storage.
#
# Library modules used: `ultrafastq.xray_qo` (`nuclear_dynamics`), `ultrafastq.open_systems` (through the models),
# `ultrafastq.benchmarks`, `ultrafastq.viz`. Rates are in units of $\Gamma_0$ and times in $1/\Gamma_0$ (about 140 ns).

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.xray_qo import nuclear_eit_spectrum, nuclear_memory, nuclear_rabi_oscillations
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
for key in ("haber2017", "rohlsberger2012", "bocklage2024"):
    ds = get_benchmark(key)
    print(f"{key}: {ds.paper}, {ds.reference}")

# %% [markdown]
# The EIT measurement of §3 as a setup: an X-ray probe at the Mössbauer line (grey: the notebook sets its detuning)
# is reflected by a thin-film cavity that holds two ⁵⁷Fe ensembles, one at an antinode of the probed mode
# ($N = 10^4$, $g = 0.3$: $g\sqrt N = 30$) and one at a node, coupled by the control $\Omega$ that §3 scans from 0.5
# to 6 $\Gamma_0$, with $\kappa = 500$; an avalanche photodiode records the reflectivity (grey). The cavity with its
# two ensembles is drawn in colour with the function that models it, `nuclear_eit_spectrum`.

# %%
viz.setup(viz.optics.element("X-ray probe, 14.4 keV", glyph="xray_source", gives=("harmonic",)),
          viz.modelled("thin-film cavity, two ensembles", by="ultrafastq.xray_qo.nuclear_eit_spectrum",
                       glyph="nuclear_film", takes=("harmonic",), gives=("harmonic",), n_nuclei=1e4, g=0.3,
                       kappa=500.0, control_coupling="0.5 to 6"),
          viz.optics.photodiode(label="APD"))

# %% [markdown]
# ## 1. Rabi oscillations between nuclei and mode
#
# `nuclear_rabi_oscillations(n_nuclei, g, kappa, gamma, t)` prepares the collective excitation at $t = 0$ and returns its
# population, a strong-coupling flag ($2g\sqrt N > |\kappa - \Gamma_0|/2$, the onset of oscillations; the flag of notebook
# 8.12 asks for a resolved splitting, $2g\sqrt N > (\kappa + \Gamma_0)/2$), the Rabi frequency $2g\sqrt N$ and the number of
# oscillation minima. In the strong case below ($g\sqrt N = 50$, $\kappa = 20$) the population oscillates with period
# $\pi/\Omega'$, $\Omega' = \sqrt{g^2N - (\kappa - \Gamma_0)^2/16}$, under the envelope $e^{-(\kappa + \Gamma_0)t/2}$; in the weak
# case ($g\sqrt N = 5$, $\kappa = 200$) it decays monotonically at the superradiant rate.

# %%
t = np.linspace(0.0, 4.0, 4001)
strong = nuclear_rabi_oscillations(1e4, 0.5, kappa=20.0, gamma=1.0, t=t)
weak = nuclear_rabi_oscillations(1e2, 0.5, kappa=200.0, gamma=1.0, t=t)
for name, r in (("strong", strong), ("weak", weak)):
    print(f"{name:6s}: strong coupling {r['strong_coupling']}, Rabi frequency 2 g sqrt(N) = {r['rabi_frequency']:.0f}, "
          f"oscillation minima {r['n_oscillation_minima']}")
pop = strong["population"]
minima = t[1:-1][(pop[1:-1] < pop[:-2]) & (pop[1:-1] < pop[2:])]
omega_p = np.sqrt(50.0**2 - ((20.0 - 1.0) / 4) ** 2)
print(f"strong: spacing of the minima {np.mean(np.diff(minima[:10])):.5f}, pi/Omega' = {np.pi / omega_p:.5f}")
print(f"strong: population at the first maxima vs exp(-(kappa + Gamma0) t/2): "
      f"{pop[np.argmin(np.abs(t - np.pi / omega_p))]:.4f} vs {np.exp(-21.0 / 2 * np.pi / omega_p):.4f}")
gsr_weak = 4 * (0.5**2 * 1e2) / 200.0
fit_weak = -np.polyfit(t[(t > 0.1) & (t < 2.0)], np.log(weak["population"][(t > 0.1) & (t < 2.0)]), 1)[0]
print(f"weak: fitted decay rate {fit_weak:.3f}, Gamma0 + 4 g^2 N/kappa = {1 + gsr_weak:.3f}")

fig, ax = plt.subplots()
ax.semilogy(t, strong["population"] + 1e-12, label=fr"strong: $g\sqrt{{N}}$ = 50, $\kappa$ = 20")
ax.semilogy(t, weak["population"], label=fr"weak: $g\sqrt{{N}}$ = 5, $\kappa$ = 200")
ax.semilogy(t, np.exp(-21.0 * t / 2), "k:", lw=1, label=r"$e^{-(\kappa + \Gamma_0)t/2}$")
ax.set(xlabel=r"time ($1/\Gamma_0$)", ylabel="nuclear excitation", ylim=(1e-6, 1.5), xlim=(0, 1.2),
       title="a collective nuclear excitation in a cavity")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. Superradiance up to the exceptional point
#
# The two-level problem of nucleus and mode has the decay eigenvalues $\lambda_\pm = -(\kappa+\Gamma_0)/4 \pm
# \sqrt{(\kappa-\Gamma_0)^2/16 - g^2N}$. Below $g\sqrt N = |\kappa - \Gamma_0|/4$ both are real: the population decays without
# oscillating, at the rate $\Gamma = -2\lambda_+$, which starts as the superradiant $\Gamma_0 + 4g^2N/\kappa$ and grows faster
# than that formula as the coupling rises. At the threshold the two eigenvalues merge (an exceptional point) and the
# decay saturates at $(\kappa + \Gamma_0)/2$; beyond it the excitation oscillates, and this is where
# `nuclear_rabi_oscillations` sets its `strong_coupling` flag. We scan $g\sqrt N$ at $\kappa = 20$ and fit the late-time
# decay of the population.

# %%
kappa, gamma0 = 20.0, 1.0
g_ep = abs(kappa - gamma0) / 4
tt = np.linspace(0.0, 6.0, 2401)
scan_g = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
i1, i2 = np.searchsorted(tt, 1.0), np.searchsorted(tt, 2.0)
rates, closed = [], []
for gN in scan_g:
    pop_g = nuclear_rabi_oscillations(gN**2, 1.0, kappa=kappa, gamma=gamma0, t=tt)["population"]
    rates.append(np.log(pop_g[i1] / pop_g[i2]))
    closed.append((kappa + gamma0) / 2 - 2 * np.sqrt(((kappa - gamma0) / 4) ** 2 - gN**2))
rates, closed = np.array(rates), np.array(closed)
for gN, r_fit, r_cl in zip(scan_g, rates, closed):
    print(f"g sqrt(N) = {gN:3.1f}: fitted decay rate {r_fit:6.3f}, closed form {r_cl:6.3f}, "
          f"adiabatic Gamma0 + 4 g^2 N/kappa = {gamma0 + 4 * gN**2 / kappa:6.3f}")
flags = {gN: nuclear_rabi_oscillations(gN**2, 1.0, kappa=kappa, gamma=gamma0, t=tt) for gN in (4.6, 4.9, 6.0)}
for gN, r in flags.items():
    print(f"g sqrt(N) = {gN} ({'above' if gN > g_ep else 'below'} the exceptional point {g_ep}): strong coupling "
          f"{r['strong_coupling']}, oscillation minima {r['n_oscillation_minima']}")

g_line = np.linspace(0.0, 6.0, 301)
rate_line = np.where(g_line < g_ep, (kappa + gamma0) / 2 - 2 * np.sqrt(np.clip(((kappa - gamma0) / 4) ** 2 - g_line**2, 0, None)),
                     (kappa + gamma0) / 2)
fig, ax = plt.subplots()
ax.plot(g_line, rate_line, lw=2, label="closed form, slowest decay")
ax.plot(g_line, gamma0 + 4 * g_line**2 / kappa, "k--", lw=1, label=r"adiabatic $\Gamma_0 + 4g^2N/\kappa$")
ax.plot(scan_g, rates, "o", label="fitted from nuclear_rabi_oscillations")
ax.axvline(g_ep, color="C3", ls=":", label=r"exceptional point $|\kappa - \Gamma_0|/4$")
ax.set(xlabel=r"collective coupling $g\sqrt{N}$ ($\Gamma_0$)", ylabel=r"decay rate ($\Gamma_0$)", ylim=(0, 14),
       title=r"superradiant decay, $\kappa = 20\,\Gamma_0$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 3. Electromagnetically induced transparency with two ensembles
#
# Röhlsberger et al. placed two 57Fe layers in one cavity: one at an antinode of the probed mode (strongly coupled,
# superradiant) and one at a node (subradiant). A narrow transparency window opened in the superradiant line. The nuclei
# act as a three-level $\Lambda$ scheme with two degenerate excited levels, and the cavity field, which couples the two
# ensembles, plays the control field.
#
# `nuclear_eit_spectrum(n_nuclei, g, kappa, gamma, control_coupling, detunings)` builds this scheme. Ensemble 1 couples
# to the mode with $g\sqrt N$, and ensemble 2 sits at the node (`node_coupling` 0). The two ensembles are coupled by
# $\Omega$, the `control_coupling`. The function returns, without and with $\Omega$:
#
# - the nuclear absorption $-\mathrm{Im}\,\Sigma(\Delta)$;
# - the reflectivity $|1 - i\kappa_R G_{cc}|^2$ of the critically coupled cavity;
# - two transparency measures: the suppression of the absorption, $4\Omega^2/(\Gamma_0^2 + 4\Omega^2)$, and the share of the
#   nuclear reflection removed at resonance.
#
# Why is $\Omega$ an input? In one cavity mode alone, the coupling of the two ensembles would be the product of their
# couplings to that mode, which vanishes at the node; a second ensemble in the same mode only joins the superradiant
# state, and no window opens. $\Omega$ therefore stands for the part of the coupling carried by the cavity's other
# modes; it is an input here, not computed from a layer structure.
#
# We take $g\sqrt N = 30$ and $\kappa = 500$, which give a superradiant width of $8.2\,\Gamma_0$, and scan $\Omega$ from
# the EIT regime ($2\Omega$ below that width) into the Autler-Townes regime.

# %%
det = np.linspace(-15.0, 15.0, 1201)
k_res = np.argmin(np.abs(det))
eit = {om: nuclear_eit_spectrum(1e4, 0.3, kappa=500.0, gamma=1.0, control_coupling=om, detunings=det)
       for om in (0.5, 1.0, 2.0, 6.0)}
print(f"superradiant width {eit[1.0]['superradiant_width']:.1f} Gamma0; reflectivity at resonance without control "
      f"{eit[1.0]['reflectivity_without_control'][k_res]:.3f}, empty cavity {eit[1.0]['reflectivity_empty_cavity'][k_res]:.1e}")
peaks = {}
for om, r in eit.items():
    refl = r["reflectivity_with_control"]
    peaks[om] = det[1:-1][(refl[1:-1] > refl[:-2]) & (refl[1:-1] > refl[2:])]
    print(f"Omega = {om:3.1f}: transparency {r['transparency']:.4f} (4 Omega^2/(1 + 4 Omega^2) = {4 * om**2 / (1 + 4 * om**2):.4f}), "
          f"nuclear reflection removed {r['reflection_transparency']:.3f}, R(0) = {refl[k_res]:.4f}, peaks at {np.round(peaks[om], 2)}")
same_mode = nuclear_eit_spectrum(1e4, 0.3, kappa=500.0, gamma=1.0, control_coupling=0.0, detunings=det, node_coupling=30.0)
one_ensemble = nuclear_eit_spectrum(2e4, 0.3, kappa=500.0, gamma=1.0, control_coupling=0.0, detunings=det)
same_diff = np.max(np.abs(same_mode["reflectivity_without_control"] - one_ensemble["reflectivity_without_control"]))
print(f"second ensemble in the probed mode instead (node_coupling 30, Omega 0) against one ensemble with "
      f"g sqrt(N) = sqrt(30^2 + 30^2): largest difference {same_diff:.1e}")

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
axes[0].plot(det, eit[1.0]["reflectivity_without_control"], "k", lw=2, label=r"no control ($\Omega = 0$)")
for om in (0.5, 1.0, 2.0, 6.0):
    axes[0].plot(det, eit[om]["reflectivity_with_control"], label=fr"$\Omega = {om}\,\Gamma_0$")
axes[0].set(xlabel=r"detuning $\Delta$ ($\Gamma_0$)", ylabel="reflectivity", title="the window in the superradiant line")
axes[0].legend(fontsize=8)
axes[1].semilogy(det, eit[1.0]["absorption_without_control"], "k", lw=2, label=r"no control")
for om in (0.5, 1.0, 2.0):
    axes[1].semilogy(det, eit[om]["absorption_with_control"], label=fr"$\Omega = {om}\,\Gamma_0$")
axes[1].set(xlabel=r"detuning $\Delta$ ($\Gamma_0$)", ylabel=r"nuclear absorption $-\mathrm{Im}\,\Sigma$", xlim=(-6, 6),
            title="the nuclear absorption")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The two ensembles as the `nuclear_lambda` view draws them with this section's values ($N = 10^4$, $g = 0.3$,
# $\kappa = 500$, $\Omega = 1$, on its 1201 detunings): the $\Lambda$ scheme of the superradiant and the subradiant
# excitation coupled by $\Omega$, the window that opens in the superradiant line of width $8.2\,\Gamma_0$, and the
# nuclear absorption, suppressed at resonance to $1/(1 + 4\Omega^2) = 0.2$ of its value without control
# (transparency 0.8). The badge reads $\kappa/(g\sqrt N) = 16.7$ against the capability's $\ge 10$.

# %%
viz.mechanism(name="nuclear_lambda", n_nuclei=1e4, g=0.3, kappa=500.0, gamma=1.0, control_coupling=1.0,
              detuning_range=15.0, n_detunings=det.size)

# %% [markdown]
# Without control the reflectivity shows the superradiant line, $8.2\,\Gamma_0$ wide. A coupling of half a natural width
# already opens a window at resonance. Once $2\Omega$ exceeds the line width, the window has become two peaks at
# $\pm\Omega$, the Autler-Townes doublet ($\Omega = 6$). The absorption is suppressed by $4\Omega^2/(\Gamma_0^2 + 4\Omega^2)$ at
# resonance. As $\Omega$ grows, the reflectivity there returns to that of the empty cavity, which is zero at critical
# coupling. A second ensemble in the probed mode itself gives the response of one ensemble with the summed coupling, to
# machine precision, and no window.
#
# ## 4. Storing and retrieving an X-ray excitation
#
# `nuclear_memory(n_nuclei, g, kappa, gamma, t, store_at, retrieve_at)` starts with one photon in the mode
# ($g\sqrt N = 50$, $\kappa = 20$, a reduced nuclear decay $\Gamma = 0.05$ to make the storage visible). The nuclei absorb it
# within $\pi/(2g\sqrt N)$; switching their coupling off at `store_at` freezes the excitation in the ensemble, where it
# decays only at $\Gamma$; switching it on at `retrieve_at` returns it to the mode. The retention is the fraction of the
# stored population still there at retrieval.

# %%
tm = np.linspace(0.0, 6.0, 601)
mem = nuclear_memory(1e4, 0.5, kappa=20.0, gamma=0.05, t=tm, store_at=0.03, retrieve_at=3.0)
print(f"nuclear population when stored: {mem['held_population'][0]:.4f}; retention after {3.0 - 0.03:.2f}/Gamma0: "
      f"{mem['retention']:.4f} (exp(-Gamma t) = {np.exp(-0.05 * (3.0 - 0.03)):.4f}); retrieved: {mem['retrieved']}")
print(f"largest mode population after retrieval: {mem['mode_population'][tm >= 3.0].max():.4f}")
for t_store in (1.0, 3.0, 5.0):
    m = nuclear_memory(1e4, 0.5, kappa=20.0, gamma=0.05, t=tm, store_at=0.03, retrieve_at=t_store)
    print(f"  retrieve at {t_store:.0f}/Gamma0: retention {m['retention']:.4f}")

fig, ax = plt.subplots()
ax.plot(tm, mem["nuclear_population"], label="nuclear excitation")
ax.plot(tm, mem["mode_population"], label="photon in the mode")
ax.axvspan(0.03, 3.0, color="0.85", label="coupling off (storage)")
ax.set(xlabel=r"time ($1/\Gamma_0$)", ylabel="population", title="a nuclear quantum memory", xlim=(0, 3.4))
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# Strong coupling oscillates with the predicted period and envelope while weak coupling decays monotonically at the
# superradiant rate; the decay rate follows its closed form up to the exceptional point, where the strong-coupling flag
# switches on; the cavity-mediated coupling opens a transparency window with the closed-form suppression, turns into an
# Autler-Townes doublet at large $\Omega$, and a second ensemble in the probed mode opens none; the stored excitation
# decays at the nuclear rate alone and is released into the mode.

# %%
assert strong["strong_coupling"] and strong["n_oscillation_minima"] > 5 and abs(strong["rabi_frequency"] - 100.0) < 1e-9
assert not weak["strong_coupling"] and weak["n_oscillation_minima"] == 0
assert abs(np.mean(np.diff(minima[:10])) - np.pi / omega_p) < 2e-3
assert abs(fit_weak / (1 + gsr_weak) - 1) < 0.05
assert np.max(np.abs(rates / closed - 1)) < 0.01 and abs(rates[0] - (gamma0 + 4 * 0.25 / kappa)) < 0.01
assert np.all(np.diff(rates) > 0) and rates[-1] > 1.2 * (gamma0 + 4 * 16 / kappa)
assert not flags[4.6]["strong_coupling"] and flags[4.9]["strong_coupling"] and flags[6.0]["n_oscillation_minima"] > 0
assert flags[4.6]["n_oscillation_minima"] == 0
for om, r in eit.items():
    refl = r["reflectivity_with_control"]
    assert abs(r["transparency"] - 4 * om**2 / (1 + 4 * om**2)) < 1e-12 and r["dip_at_resonance"] and r["reflectivity_window"]
    assert refl[k_res] < refl[k_res - 1] and refl[k_res] < refl[k_res + 1] and refl[k_res] < r["reflectivity_without_control"][k_res]
    assert peaks[om].size == 2 and abs(peaks[om][0] + peaks[om][1]) < 1e-9
assert np.argmax(eit[1.0]["reflectivity_without_control"]) == k_res and abs(eit[1.0]["superradiant_width"] - 8.2) < 1e-12
assert np.ptp(peaks[1.0]) < eit[1.0]["superradiant_width"] and abs(peaks[6.0][1] / 6.0 - 1) < 0.05
assert eit[6.0]["reflectivity_with_control"][k_res] < 0.01 < 0.7 < eit[6.0]["reflectivity_without_control"][k_res]
assert same_diff < 1e-12 and np.argmax(same_mode["reflectivity_without_control"]) == k_res
assert abs(mem["retention"] - np.exp(-0.05 * (3.0 - 0.03))) < 0.01 and mem["retrieved"]
assert mem["held_population"][0] > 0.5
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Above $2g\sqrt N \approx \kappa/2$ an X-ray excitation oscillates between a nuclear ensemble and the cavity mode; below it
#   decays superradiantly at $\Gamma_0 + 4g^2N/\kappa$.
# - Between the two regimes the superradiant rate outgrows the adiabatic formula and saturates at $(\kappa + \Gamma_0)/2$
#   at the exceptional point, where oscillations set in.
# - A superradiant and a subradiant ensemble coupled by the cavity field form a $\Lambda$ scheme: the coupling opens a
#   transparency window in the superradiant line, an Autler-Townes doublet when it is strong. One cavity mode alone
#   cannot do it.
# - Switching the nuclear coupling off and on stores and releases an X-ray excitation; while stored it decays at the
#   nuclear rate only.
# - These are single-excitation models: they describe one X-ray photon at a time, which is the regime of the
#   synchrotron experiments.
# - Back to the start of the chapter: [8.1 PINEM](01_pinem_photon_exchange.ipynb). Open-system methods:
#   [chapter 5](../05_propagation_and_decoherence/README.md).
