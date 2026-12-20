# %% [markdown]
# Inverse design runs the library backwards: from a target figure of merit to the source parameters that reach it.
# `ultrafastq.optimize` keeps a registry of objectives built on the library's engines, a bounded and seeded global
# optimizer (`optimize_design`, differential evolution by default), two-objective Pareto scans and local robustness
# scans. Its anchors are *known-optimum recovery*: on problems whose answer the library already knows, the optimizer
# has to find it. For a BSV source the knobs are the parameters of the double-Gaussian joint spectral amplitude of
# [1.2](02_schmidt_modes_and_gain_narrowing.ipynb): the gain $G$ (set by the pump energy), the pump bandwidth
# $\sigma_p$ and the phase-matching width $\sigma_{pm}$ (set by the crystal length and dispersion). Mapping them onto
# a particular crystal and laser is a calibration of each apparatus; the design returns the dimensionless point.
#
# **You will learn**
# - the objective registry and a first design whose answer is known exactly;
# - custom objectives: a source with a prescribed photon number **and** mode number, checked independently;
# - feasibility: how much Schmidt number a source needs to stay multimode at HHG-grade brightness;
# - Pareto fronts between brightness and single-mode purity, and robustness scans around an optimum;
# - a downstream objective: the gain unbalance of an SU(1,1) interferometer under detection loss.
#
# Library modules used: `ultrafastq.optimize`, `ultrafastq.bsv_source`, `ultrafastq.su11_interferometer`,
# `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The registry and a known answer
#
# Each registered objective is a maximized scalar with default parameter bounds. `bsv_mode_target` is
# $-|M - M_{\rm target}|$ of the source, $M$ its participation (effective mode number) at the given gain. Fixing the
# gain and leaving one knob free makes the answer unique: the phase-matching width at which $M = 1.5$ at $G = 2$, which
# root finding also gives.

# %%
from ultrafastq.bsv_source import schmidt_spectrum
from ultrafastq.optimize import OBJECTIVES, optimize_design

for name, entry in OBJECTIVES.items():
    print(f"{name:18s} {entry['description']:56s} bounds {entry['default_bounds']}")

res1 = optimize_design("bsv_mode_target", bounds={"phasematch_sigma": (0.05, 0.95)},
                       fixed={"target_m": 1.5, "gain": 2.0}, seed=1, maxiter=30)
root = brentq(lambda s: schmidt_spectrum(2.0, 1.0, s)["m_eff"] - 1.5, 0.05, 0.95, xtol=1e-12)
print(f"\noptimizer: sigma_pm = {res1['best_params']['phasematch_sigma']:.8f} after {res1['n_evaluations']} evaluations "
      f"(objective {res1['best_value']:.1e});  root finding: {root:.8f}")

# %% [markdown]
# The designed source on its card: gain 2 and the phase-matching width the optimizer found, with the effective mode
# number that `schmidt_spectrum` computes for it, 1.5 as asked.

# %%
viz.draw(viz.sources.pdc(2.0, phasematch_sigma=res1["best_params"]["phasematch_sigma"]))

# %% [markdown]
# ## 2. Two targets at once
#
# Any function of a parameter dictionary can be an objective. The design asks for a source with $10^6$ photons per
# pulse **and** an effective mode number of 1.3, over the gain and the phase-matching width. Two equations in two
# unknowns: the objective is minus the squared distance in $(\log_{10}N, M)$. The map shows the two contour lines whose
# crossing is the answer, and the optimizer's point; `schmidt_spectrum` is evaluated again at the optimum as an
# independent check. The Schmidt series is held to 200 modes, enough for the narrowest phase matching in the bounds.

# %%
from ultrafastq.bsv_source import photons_per_pulse

N_MODES = 200


def source(gain, spm):
    s = schmidt_spectrum(gain, 1.0, spm, n_modes=N_MODES)
    return photons_per_pulse(s["r_k"]), s["m_eff"]


def two_targets(p):
    N, M = source(p["gain"], p["phasematch_sigma"])
    return -((np.log10(N) - 6.0) ** 2 + (M - 1.3) ** 2)


bounds2 = {"gain": (2.0, 12.0), "phasematch_sigma": (0.03, 0.95)}
res2 = optimize_design(two_targets, bounds=bounds2, seed=2, maxiter=60, popsize=12)
p2 = res2["best_params"]
N2, M2 = source(p2["gain"], p2["phasematch_sigma"])
K2 = schmidt_spectrum(p2["gain"], 1.0, p2["phasematch_sigma"], n_modes=N_MODES)["schmidt_K"]
print(f"design: gain {p2['gain']:.4f}, sigma_pm {p2['phasematch_sigma']:.5f} (Schmidt number K = {K2:.2f}), "
      f"{res2['n_evaluations']} evaluations")
print(f"check : N = {N2:.6e} photons (target 1e6),  M = {M2:.6f} (target 1.3)")

G_ax = np.linspace(2.0, 12.0, 61)
S_ax = np.geomspace(0.03, 0.95, 61)
logN = np.zeros((S_ax.size, G_ax.size))
Mmap = np.zeros_like(logN)
for i, spm in enumerate(S_ax):
    for j, g in enumerate(G_ax):
        N, M = source(g, spm)
        logN[i, j], Mmap[i, j] = np.log10(N), M
fig, ax = plt.subplots()
c1 = ax.contour(G_ax, S_ax, logN, levels=[3, 6, 9, 12], colors="C0")
ax.clabel(c1, fmt=r"$10^{%d}$ ph")
c2 = ax.contour(G_ax, S_ax, Mmap, levels=[1.05, 1.3, 2, 4], colors="C1", linestyles="--")
ax.clabel(c2, fmt="M = %.2f")
ax.plot(p2["gain"], p2["phasematch_sigma"], "k*", ms=12, label="design")
ax.set(yscale="log", xlabel="gain G", ylabel=r"$\sigma_{pm}$ (units of $\sigma_p$)",
       title="photons per pulse (solid) and mode number (dashed)")
ax.legend(loc="lower right")
fig.tight_layout()

# %% [markdown]
# ## 3. Feasibility at HHG-grade brightness
#
# Gain narrowing ([1.2](02_schmidt_modes_and_gain_narrowing.ipynb)) couples brightness and mode number: the brighter
# the source, the closer $M$ comes to 1. The `schmidt_modes` view draws it for the two-target design of section 2,
# with the gain-dependent solver (`bsv_source.gain_dependent_modes`) at the design's gain and phase-matching width,
# on a grid of 161 points that resolves $\sigma_{pm}$: the low-gain Schmidt number 6.72 narrows to 1.3 with the mode
# shapes unchanged, the photon spectrum to 0.44 of its low-gain width.

# %%
viz.mechanism(name="schmidt_modes", gain=p2["gain"], pump_sigma=1.0, phasematch_sigma=p2["phasematch_sigma"],
              n_grid=161, omega_max=4.0)

# %% [markdown]
# How many modes can a source keep at $10^{12}$ photons per pulse? For each phase-matching width, root finding sets
# the gain that gives $10^{12}$ photons and reads the participation number. A multimode HHG-grade source needs a
# low-gain Schmidt number of tens: the answer to a design request such as "$10^{12}$ photons with $M = 2$" is a
# crystal with $K \gtrsim 25$, not a different gain. The narrowest phase matching needs the Schmidt series to 2000
# terms.

# %%
feas = []
print(f"{'sigma_pm':>9s} {'K':>7s} | {'G for 1e6':>9s} {'M':>7s} | {'G for 1e12':>10s} {'M':>7s}")
for spm in (0.01, 0.02, 0.05, 0.1, 0.25, 0.5):
    row = [spm, schmidt_spectrum(1.0, 1.0, spm, n_modes=2000)["schmidt_K"]]
    for target in (6.0, 12.0):
        G = brentq(lambda g: np.log10(photons_per_pulse(schmidt_spectrum(g, 1.0, spm, n_modes=2000)["r_k"])) - target,
                   0.5, 40.0)
        row += [G, schmidt_spectrum(G, 1.0, spm, n_modes=2000)["m_eff"]]
    feas.append(row)
    print(f"{row[0]:9.2f} {row[1]:7.2f} | {row[2]:9.3f} {row[3]:7.3f} | {row[4]:10.3f} {row[5]:7.4f}")
feas = np.array(feas)

# %% [markdown]
# ## 4. Trade-offs and robustness
#
# `pareto_front(objective_a, objective_b, bounds, n_grid)` evaluates two objectives on a grid and returns the
# non-dominated designs: those that no other design beats in both. Here the two are brightness ($\log_{10}N$) and
# single-mode purity ($-(M - 1)$). `sensitivity_scan(objective, best_params)` scans each parameter around an optimum
# and returns the local curvature of the objective, in the units of each parameter; multiplied by the parameter's
# square it becomes the curvature per relative change, which compares knobs of different scales. Around the
# two-target design of section 2 the gain is the critical knob: the photon number grows as $e^{2G}$, so a 1 % change
# of $G$ moves it by about 15 %.

# %%
from ultrafastq.optimize import pareto_front, sensitivity_scan


def brightness(p):
    return np.log10(source(p["gain"], p["phasematch_sigma"])[0])


def purity(p):
    return -(source(p["gain"], p["phasematch_sigma"])[1] - 1.0)


pf = pareto_front(brightness, purity, bounds={"gain": (1.0, 15.0), "phasematch_sigma": (0.05, 0.95)}, n_grid=14)
print(f"{pf['pareto_mask'].sum()} non-dominated designs out of {pf['values_a'].size}")
sens = sensitivity_scan(two_targets, p2, rel_span=0.05, n_points=11)
rel_curv = {k: sc["curvature"] * p2[k] ** 2 for k, sc in sens["scans"].items()}
for k, sc in sens["scans"].items():
    print(f"curvature along {k:16s}: {sc['curvature']:10.2f} per unit, {rel_curv[k]:9.2f} per relative change")
N_plus = source(1.01 * p2["gain"], p2["phasematch_sigma"])[0]
print(f"a 1 % larger gain changes the photon number by {N_plus / N2 - 1:+.1%}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(pf["values_a"], -pf["values_b"], ".", ms=3, alpha=0.4, label="all designs")
axes[0].plot(pf["pareto_a"], -pf["pareto_b"], "o-", color="C3", ms=4, label="Pareto front")
axes[0].set(xlabel=r"$\log_{10}$ photons per pulse", ylabel="M - 1", yscale="log", title="brightness against purity")
axes[0].legend(fontsize=8)
for k, sc in sens["scans"].items():
    axes[1].plot((sc["values"] - p2[k]) / p2[k] * 100, sc["objective"], "o-", ms=3, label=k)
axes[1].set(xlabel="relative change of the parameter (%)", ylabel="two-target objective", title="robustness")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. A downstream objective: SU(1,1) under detection loss
#
# Objectives need not be source properties. `su11_qfi_lossy` is the quantum Fisher information of the detected light
# of an SU(1,1) interferometer ([1.9](09_su11_interferometry.ipynb)), with the working point optimized. At 80 %
# detection loss and $r_1 = 0.7$, which gain unbalance $k$ is best? The library already knows that the protection
# grows monotonically with $k$, so the optimum must sit on the upper bound, below the loss-free QFI. A well-posed
# question asks instead for the *smallest* $k$ that reaches a target, here 80 % of the loss-free QFI.

# %%
from ultrafastq.su11_interferometer import quantum_fisher_information

res3 = optimize_design("su11_qfi_lossy", bounds={"unbalance": (1.0, 4.0)}, fixed={"r1": 0.7, "eta_detection": 0.2},
                       seed=3, maxiter=20)
probe = quantum_fisher_information(0.7)["qfi"]
print(f"best unbalance k = {res3['best_params']['unbalance']:.4f} (bound 4), QFI {res3['best_value']:.3f}; "
      f"loss-free QFI {probe:.3f}")


def qfi_at(k):
    return quantum_fisher_information(0.7, unbalance=k, eta_detection=0.2, stage="at_detector", scan_phi=True)["qfi"]


k_80 = brentq(lambda k: qfi_at(k) - 0.8 * probe, 1.0, 20.0, xtol=1e-6)
print(f"smallest k reaching 80 % of the loss-free QFI: k = {k_80:.3f} (QFI {qfi_at(k_80):.3f})")

# %% [markdown]
# ## Checks
#
# The optimizer recovers the root of the one-knob design; the two-target design meets both targets and sits where
# the two contour lines cross; the mode number at $10^{12}$ photons grows with the Schmidt number and stays near 1 for
# $K \lesssim 5$; the Pareto designs are mutually non-dominated; the curvatures are negative at the maximum; and the
# SU(1,1) design goes to the bound, below the loss-free QFI, while the 80 % design is interior.

# %%
assert abs(res1["best_params"]["phasematch_sigma"] - root) < 1e-6 and res1["best_value"] > -1e-6
assert abs(N2 / 1e6 - 1) < 1e-3 and abs(M2 - 1.3) < 1e-4
assert np.all(np.diff(feas[:, 5]) < 0) and feas[0, 5] > 3 and feas[3, 5] < 1.02 and np.all(feas[:, 3] >= feas[:, 5])
fa, fb = pf["pareto_a"], pf["pareto_b"]
for i in range(fa.size):
    assert not np.any((fa >= fa[i]) & (fb >= fb[i]) & ((fa > fa[i]) | (fb > fb[i])))
assert all(sc["curvature"] < 0 for sc in sens["scans"].values())
assert abs(rel_curv["gain"]) > 10 * abs(rel_curv["phasematch_sigma"]) and 0.1 < N_plus / N2 - 1 < 0.2
assert res3["best_params"]["unbalance"] > 3.99 and res3["best_value"] < probe
assert 1.0 < k_80 < 4.0 and abs(qfi_at(k_80) / (0.8 * probe) - 1) < 1e-4
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `optimize_design` maximizes a registered or custom objective over bounded, named parameters, deterministically for
#   a given seed; check a design by evaluating the engine again at the optimum.
# - Two targets need two knobs; a map of the contour lines shows whether the crossing exists and is unique.
# - At HHG-grade brightness gain narrowing leaves a source single-mode unless its Schmidt number is tens: feasibility
#   is a property of the crystal, not of the gain.
# - Pareto fronts show the trade-offs, sensitivity scans the tolerances; an optimum on a bound is the right answer when
#   the figure of merit is monotonic, and a target turns it into a well-posed design.
# - The scenario and question layer, with certified answers:
#   [0.9 Scenarios, presets and questions](../00_fundamentals/09_scenarios_questions.ipynb); BSV-driven harmonics:
#   [2.2 BSV-driven HHG](../02_quantum_hhg/02_bsv_cutoff_and_force.ipynb).
