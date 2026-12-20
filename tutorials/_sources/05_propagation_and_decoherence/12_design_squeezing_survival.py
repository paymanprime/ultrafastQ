# %% [markdown]
# Squeezed light that crosses an ionizing medium meets two enemies. Loss (absorption, energy spent on ionization) mixes
# it with vacuum: it reduces squeezing but never removes all of it ([5.3](03_covariance_propagator.ipynb)). Phase
# diffusion (the shot-to-shot plasma phase of [5.6](06_quantized_propagation.ipynb)) is worse: averaging over a random
# rotation mixes the anti-squeezed quadrature into the squeezed one, so a strongly squeezed state loses its squeezing
# entirely after a finite length. This notebook turns that into a design problem: for a given medium, how long can the
# squeezing survive, which source squeezing is best, and what is the longest medium that still delivers 1 dB?
#
# The medium is a stack of slabs, each a `propagation.ionization_gated_channel(f, loss_per_fraction=a,
# dephasing_per_fraction=b)`: an ionization fraction $f$ per slab gives the loss $\eta_1 = e^{-af}$ and a random phase of
# variance $\sigma_1^2 = bf$, represented as a stochastic mixture of rotations at 16 phase nodes by default (a mixture
# of Gaussian channels, not a Gaussian channel). The nodes are `numerics.gaussian_phase_nodes`: Gauss-Hermite nodes,
# exact for the phase averages the mixture's moments depend on. `propagate_open` carries the first and second moments
# of the mixture through any number of slabs. The numbers below are a model chosen for illustration: 1 % of the
# atoms ionized per slab, $a = 2$, $b = 0.5$ rad² (a phase noise of 0.07 rad rms per slab).
#
# **You will learn**
# - the closed form of a squeezed vacuum under loss and phase diffusion, and why the library's 16 phase nodes reproduce
#   it exactly;
# - why the survival length of a fixed source does not depend on the loss;
# - the optimal source squeezing for a given medium, with `optimize.optimize_design`, against its closed form;
# - the longest medium that still delivers 1 dB, and how flat the optimum is (`sensitivity_scan`).
#
# Library modules used: `ultrafastq.propagation` (`quantum_open`), `ultrafastq.channels`, `ultrafastq.optimize`,
# `ultrafastq.states`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import ultrafastq as uq
from ultrafastq.numerics import gaussian_phase_nodes
from ultrafastq.optimize import optimize_design, sensitivity_scan
from ultrafastq.propagation import ionization_gated_channel, mixture_moments, nonclassicality_length, propagate_open
from ultrafastq.states import GaussianState
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

f_ion, a_loss, b_deph = 0.01, 2.0, 0.5                     # per slab: ionization fraction; loss and dephasing per fraction
eta1, s2_1 = np.exp(-a_loss * f_ion), b_deph * f_ion       # loss and phase variance of one slab


def slab(k=0, n_nodes=16):
    """One slab of the medium (the same at every k)."""
    return ionization_gated_channel(f_ion, loss_per_fraction=a_loss, dephasing_per_fraction=b_deph, n_phase_nodes=n_nodes)


def v_min(r, n_slabs, n_nodes=16):
    """Smallest quadrature variance of a squeezed vacuum of parameter r after n slabs (the library's route)."""
    _, cov = mixture_moments(propagate_open(GaussianState.squeezed_vacuum(r), [slab(k, n_nodes) for k in range(int(n_slabs))]))
    return float(np.linalg.eigvalsh(cov)[0])


ch = slab()
print(f"{type(ch).__name__} with {len(ch.members)} members; loss per slab {1 - eta1:.4f}, phase variance per slab {s2_1:.4f} rad^2")

# %% [markdown]
# The design as `viz.setup` draws it: a squeezed vacuum through one slab of the medium, the ionization-gated
# stochastic channel of 16 phase nodes (the notebook stacks up to hundreds), and a homodyne detector, which reads
# the smallest quadrature variance of the mixture's moments; the homodyne is a modelled element of
# `propagation.mixture_moments`.

# %%
hom = viz.modelled("homodyne", by="ultrafastq.propagation.mixture_moments", glyph="balanced_homodyne",
                   takes=("quantum",), gives=("signal",))
viz.setup(viz.sources.state(GaussianState.squeezed_vacuum(1.0), label="squeezed vacuum"), slab(), hom)

# %% [markdown]
# ## 1. The closed form, and the phase nodes that reproduce it
#
# A rotation by $\phi$ turns the covariance $\mathrm{diag}(V_s, V_a)$ of a squeezed vacuum ($V_s = \tfrac12 e^{-2r}$,
# $V_a = \tfrac12 e^{2r}$) into $V_s\cos^2\phi + V_a\sin^2\phi$ along the squeezed axis. Isotropic loss commutes with
# the rotation, and the slabs' phases are independent, so after $n$ slabs
#
# $$V_\mathrm{min} = \eta\left[V_s\frac{1 + c^n}{2} + V_a\frac{1 - c^n}{2}\right] + \frac{1-\eta}{2},
#   \qquad \eta = \eta_1^n, \qquad c = \langle\cos 2\phi\rangle_\text{one slab}.$$
#
# For a Gaussian phase $c = e^{-2\sigma_1^2}$. The library's slab carries a finite set of phase nodes, and its own $c$ is
# the weighted average of $\cos 2\phi$ over them, which we read from the members of the stochastic channel (each is
# $\sqrt{\eta_1}R(\phi)$). The 16 Gauss-Hermite nodes are exact for the moments $\langle\phi^k\rangle$ of the Gaussian up
# to $k = 31$, so $\langle\cos 2\phi\rangle$ comes out as $e^{-2\sigma_1^2}$ to round-off.
#
# Only $\langle\cos\phi\rangle$ and $\langle\cos 2\phi\rangle$ enter the first and second moments of the mixture, so even
# three nodes give the same result. The 3-point Hermite rule would miss $\langle\cos 2\phi\rangle$ slightly, and the
# function then takes the 3-point Gauss rule of the phase on the circle (`wrapped_gauss`). That rule reproduces every
# $\langle e^{ik\phi}\rangle$ with $|k| < 3$ exactly; it is also what a phase too broad for the Hermite nodes gets.

# %%
def node_c(channel):
    """<cos 2 phi> over the members of an ionization-gated slab (each member is sqrt(eta1) R(phi))."""
    w = np.asarray(channel.weights, float)
    return float(w @ np.array([(m.X[0, 0] ** 2 - m.X[1, 0] ** 2) / eta1 for m in channel.members]))


def v_closed(r, n, c):
    eta = eta1**n
    return eta * (0.5 * np.exp(-2 * r) * (1 + c**n) / 2 + 0.5 * np.exp(2 * r) * (1 - c**n) / 2) + 0.5 * (1 - eta)


c_gauss = np.exp(-2 * s2_1)
phis, weights, info = gaussian_phase_nodes(s2_1, 16)
print(f"the slab's phase nodes: {info['scheme']}; variance {weights @ phis**2:.6e} rad^2 against sigma_1^2 = {s2_1:.6e}")
exact_rows = {}
for n_nodes in (3, 16):
    v = v_min(1.0, 20, n_nodes)
    exact_rows[n_nodes] = (node_c(slab(0, n_nodes)) - c_gauss, v - v_closed(1.0, 20, c_gauss))
    print(f"{n_nodes:2d} nodes ({gaussian_phase_nodes(s2_1, n_nodes)[2]['scheme']}): <cos 2 phi> - exp(-2 sigma_1^2) = "
          f"{exact_rows[n_nodes][0]:+.1e}; V_min after 20 slabs (r = 1) = {v:.6f}, minus the closed form {exact_rows[n_nodes][1]:+.1e}")
x3, w3 = np.polynomial.hermite.hermgauss(3)
miss3 = abs(w3 @ np.cos(2 * np.sqrt(2 * s2_1) * x3) / np.sqrt(np.pi) - c_gauss)
print(f"the 3-point Hermite rule alone would miss <cos 2 phi> by {miss3:.1e}")

# %% [markdown]
# The squeezed vacuum of $r = 1$ after 20 slabs as `viz.draw` draws the `MixtureMoments` of `propagate_open`: the
# covariance a measurement sees, smallest variance 0.4305, still below the vacuum's 1/2, stretched along $p$ by the
# source's anti-squeezing (3.69 before the loss, 2.42 after it), part of which the phase diffusion has turned into
# $x$ (from 0.068 to 0.43), and a member's average covariance at the members' rms distance from the origin (here
# zero, so the two coincide). The badge reads "? no validity statement": the result states none.

# %%
viz.draw(propagate_open(GaussianState.squeezed_vacuum(1.0), [slab(k) for k in range(20)]))

# %% [markdown]
# ## 2. The survival length of a fixed source
#
# `nonclassicality_length(state, slab, n_slabs)` adds slabs until the witness is lost (the smallest variance reaches
# $\tfrac12$) and returns the number of slabs. Setting the closed form to $\tfrac12$ gives a striking condition:
#
# $$c^{\,n} = \tanh r \quad\Longrightarrow\quad n^\ast = \frac{\ln\tanh r}{\ln c} = \frac{-\ln\tanh r}{2\sigma_1^2},$$
#
# independent of the loss. Pure loss only pulls the variance towards $\tfrac12$; phase diffusion pushes it above. The
# more squeezed the source, the sooner its anti-squeezing leaks in. The library counts whole slabs, so it returns the
# first integer at or above $n^\ast$.

# %%
rs = (0.5, 1.0, 1.5)
survival = {}
for r in rs:
    res = nonclassicality_length(GaussianState.squeezed_vacuum(r), slab, 300)
    survival[r] = (res["length_slabs"], -np.log(np.tanh(r)) / (2 * s2_1))
    print(f"r = {r:3.1f} ({20 * r / np.log(10):4.1f} dB at the source): lost after {res['length_slabs']:3d} slabs; "
          f"closed form n* = {survival[r][1]:6.2f}")
no_loss = nonclassicality_length(GaussianState.squeezed_vacuum(1.0),
                                 lambda k: ionization_gated_channel(f_ion, loss_per_fraction=0.0, dephasing_per_fraction=b_deph), 300)
print(f"without any loss, r = 1 is lost after {no_loss['length_slabs']} slabs as well")
ns = np.arange(0, 81)
fig, ax = plt.subplots()
for r in rs:
    ax.plot(ns, [-10 * np.log10(2 * v_closed(r, n, c_gauss)) for n in ns], label=f"r = {r}")
    ax.plot(ns[::8], [-10 * np.log10(2 * v_min(r, n)) for n in ns[::8]], "k.", ms=4)
ax.axhline(0.0, color="k", lw=0.8)
ax.plot([], [], "k.", ms=4, label="library (propagate_open)")
ax.set(xlabel="number of slabs", ylabel="squeezing (dB below vacuum)", ylim=(-6, 13), title="A fixed source through the medium")
ax.legend(fontsize=9)
fig.tight_layout()

# %% [markdown]
# ## 3. The best source for a given medium
#
# Since too much squeezing hurts, each length has an optimal source. Minimizing the closed form over $r$:
#
# $$r^\ast = \tfrac14\ln\frac{1 + c^n}{1 - c^n}\;\Big(= \tfrac14\ln\coth\sigma^2\Big), \qquad
#   V^\ast = \frac{\eta}{2}\sqrt{1 - c^{2n}} + \frac{1-\eta}{2} < \frac12 .$$
#
# With the source matched to the medium some squeezing survives at any length; the question becomes how much.
# `optimize.optimize_design(objective, bounds=...)` maximizes any callable of a parameter dictionary with SciPy's
# differential evolution (deterministic for a fixed `seed`); here the objective is the output squeezing in dB from the
# library's mixture moments.

# %%
def best_source(n_slabs):
    return optimize_design(lambda p: -10 * np.log10(2 * v_min(p["r"], n_slabs)), bounds={"r": (0.0, 3.0)}, seed=3,
                           maxiter=15, popsize=8)


def r_star(n, c):
    return 0.25 * np.log((1 + c**n) / (1 - c**n))


def v_star(n, c):
    return 0.5 * eta1**n * np.sqrt(1 - c ** (2 * n)) + 0.5 * (1 - eta1**n)


designs = {}
for n in (5, 10, 20, 40):
    d = best_source(n)
    designs[n] = d
    print(f"{n:3d} slabs: optimal r = {d['best_params']['r']:.4f} (closed form {r_star(n, c_gauss):.4f}); best squeezing "
          f"{d['best_value']:.4f} dB (closed form {-10 * np.log10(2 * v_star(n, c_gauss)):.4f} dB); {d['n_evaluations']} evaluations")

# %% [markdown]
# ## 4. The longest medium that still delivers 1 dB
#
# The best squeezing falls with length; where it crosses 1 dB is the longest useful medium. In closed form it is the
# root of $V^\ast(n) = \tfrac12\cdot10^{-0.1}$, continuous in $n$. The library route checks the two integers around it:
# with the optimal source, the last slab count still gives at least 1 dB, the next one cannot, however the source is
# chosen. The plot compares the optimized source with fixed ones.

# %%
target = 0.5 * 10 ** -0.1
n_cross = brentq(lambda n: v_star(n, c_gauss) - target, 1.0, 200.0)
n_last = int(np.floor(n_cross))
at_last, beyond = best_source(n_last), best_source(n_last + 1)
print(f"closed form: 1 dB survives up to n = {n_cross:.2f} slabs")
print(f"library: {n_last} slabs give {at_last['best_value']:.4f} dB at r = {at_last['best_params']['r']:.3f}; "
      f"{n_last + 1} slabs give at most {beyond['best_value']:.4f} dB")
fig, ax = plt.subplots()
nn = np.arange(1, 81)
ax.plot(nn, -10 * np.log10(2 * v_star(nn, c_gauss)), "k", lw=2, label="optimal source $r^*(n)$")
for r in (0.5, 1.0, 1.5):
    ax.plot(nn, -10 * np.log10(2 * v_closed(r, nn, c_gauss)), "--", lw=1, label=f"fixed r = {r}")
ax.plot(list(designs), [d["best_value"] for d in designs.values()], "o", label="optimize_design (library)")
ax.axhline(1.0, color="gray", ls=":")
ax.axvline(n_cross, color="gray", ls=":")
ax.set(xlabel="number of slabs", ylabel="output squeezing (dB)", ylim=(-1, 8), title="Designing against loss and phase diffusion")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. How flat is the optimum?
#
# `sensitivity_scan(objective, best_params)` scans each parameter around the optimum and fits its curvature: a flat
# optimum forgives a source that misses $r^\ast$. At the longest medium the squeezing changes by only a few hundredths of
# a dB when $r$ misses its optimum by 20 %.

# %%
scan = sensitivity_scan(lambda p: -10 * np.log10(2 * v_min(p["r"], n_last)), at_last["best_params"], n_points=9, rel_span=0.2)
curve = scan["scans"]["r"]
print(f"at r* = {at_last['best_params']['r']:.3f}: {scan['value_at_optimum']:.4f} dB; curvature {curve['curvature']:.3f} dB per unit r^2")
print("r:      ", np.round(curve["values"], 3))
print("dB:     ", np.round(curve["objective"], 4))

# %% [markdown]
# ## Checks
#
# The phase nodes keep the variance and reproduce $e^{-2\sigma_1^2}$, and the library's mixture moments equal the
# Gaussian-phase closed form at 3 and 16 nodes. The survival length is the closed form's, and the loss does not change
# it. The optimizer finds the closed-form $r^\ast$ and $V^\ast$, the library brackets the longest medium, and the
# optimum is a maximum.

# %%
assert info["scheme"] == "gauss_hermite" and abs(weights @ phis**2 / s2_1 - 1) < 1e-12
assert all(abs(dc) < 1e-14 and abs(dv) < 1e-12 for dc, dv in exact_rows.values()) and miss3 > 1e-12
for r, (n_lib, n_star) in survival.items():
    assert n_lib == int(np.ceil(n_star))
assert no_loss["length_slabs"] == survival[1.0][0]
for n, d in designs.items():
    assert abs(d["best_params"]["r"] - r_star(n, c_gauss)) < 2e-3 and abs(d["best_value"] + 10 * np.log10(2 * v_star(n, c_gauss))) < 1e-5
assert at_last["best_value"] >= 1.0 and beyond["best_value"] < 1.0
assert curve["curvature"] < 0 and scan["value_at_optimum"] >= curve["objective"].max() - 1e-6
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Loss and phase diffusion through ionization-gated slabs form a stochastic mixture of Gaussian channels whose moments
#   `propagate_open` carries exactly. The Gauss-Hermite phase nodes reproduce the Gaussian phase averages, so the
#   library's survival lengths are those of the closed form.
# - A fixed source loses its squeezing after $n^\ast = \ln\tanh r/\ln c$ slabs, whatever the loss.
# - Matching the source to the medium keeps some squeezing at any length; `optimize_design` finds $r^\ast$, and the
#   longest medium delivering 1 dB follows.
# - Related: the harmonics' own witnesses along a medium ([5.6](06_quantized_propagation.ipynb)); squeezing as a
#   resource for detection is chapter 7 ([Detection, inference and evidence](../07_detection_inference_evidence/README.md)).
