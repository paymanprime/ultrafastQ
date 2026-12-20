# %% [markdown]
# Light can be structured in space and time together. A **spatiotemporal optical vortex** (STOV) has its phase winding
# not around the propagation axis but in the plane of one transverse coordinate $x$ and time $t$,
#
# $$u_\ell(x, t) \propto \left(\frac{x}{w_x} + i\,\mathrm{sgn}(\ell)\frac{t}{w_t}\right)^{|\ell|}
#   e^{-x^2/2w_x^2 - t^2/2w_t^2},$$
#
# and carries **transverse** orbital angular momentum (Chong et al., Nat. Photonics 14, 350 (2020)); its second
# harmonic carries twice the charge (Gui et al., Nat. Photonics 15, 608 (2021)). Such a mode cannot be written as a
# product $f(x)\,g(t)$: space and time are coupled. `ultrafastq.modes.spatiotemporal` registers a mode carrier for these
# functions, with the rule that the overlap of two separable modes factorizes, so that STOVs and other space-time
# couplings enter the library's Schmidt machinery unchanged. The Schmidt number $K$ of the (space | time) decomposition
# measures the coupling: $K = 1$ for a separable mode.
#
# **You will learn**
# - how to build STOVs and separable modes on a space-time grid and inspect them as library `Mode` objects;
# - the space-time Schmidt number of a STOV, $K_\ell = 4^{|\ell|}/\binom{2|\ell|}{|\ell|}$, and why;
# - why the $q$-th harmonic of a STOV is a STOV of charge $q\ell$;
# - that a pulse-front tilt couples space and time without any vortex, and how the carrier's overlap rule works.
#
# Library modules used: `ultrafastq.modes` (`spatiotemporal`, `algebra`), `ultrafastq.benchmarks`, `ultrafastq.viz`.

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
# The space-time vortex of charge $\ell = 1$ that §1 builds, on its grid of 161 × 161 points over ±8 widths, as its
# card: a `Mode` on the `spatiotemporal` carrier, of basis `stov`, with its transverse OAM and, in the inset,
# $|u(x, t)|^2$: the ring around the phase singularity in the $(x, t)$ plane.

# %%
from ultrafastq.modes import stov_mode

viz.draw(stov_mode(np.linspace(-8, 8, 161), np.linspace(-8, 8, 161), transverse_oam=1))

# %% [markdown]
# ## 1. A STOV as a library mode
#
# `stov_mode(x, t, transverse_oam=l, width_x, width_t)` returns a `Mode` on the `spatiotemporal` carrier, whose
# `meta["function"]` holds the normalized mode function on the $(x, t)$ grid (in units of the widths here). A `Mode`
# also carries a label and a basis name; its function is a large array, so print its fields rather than the object.

# %%
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.modes import carrier_rule, stov_mode

x = np.linspace(-8, 8, 161)
t = np.linspace(-8, 8, 161)
stovs = {l: stov_mode(x, t, transverse_oam=l) for l in range(-2, 6)}
m = stovs[1]
print(f"carrier {m.carrier!r}, label {m.label}, basis {m.basis!r}, transverse OAM {m.meta['transverse_oam']}, "
      f"function {m.meta['function'].shape} with norm {np.linalg.norm(m.meta['function']):.12f}")
print(f"the carrier's rule: {carrier_rule('spatiotemporal')}")
print(f"reference: {get_benchmark('chong2020').paper}")

fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.0))
ext = (t[0], t[-1], x[0], x[-1])
for col, l in enumerate((1, 2, -1)):
    u = stovs[l].meta["function"]
    axes[0, col].imshow(np.abs(u) ** 2, origin="lower", extent=ext, cmap="magma")
    axes[1, col].imshow(np.angle(u), origin="lower", extent=ext, cmap="twilight")
    axes[0, col].set_title(f"$\\ell = {l}$: $|u(x, t)|^2$", fontsize=9)
    axes[1, col].set_title("phase", fontsize=9)
    for ax in axes[:, col]:
        ax.set(xlim=(-4, 4), ylim=(-4, 4), xlabel="$t / w_t$", ylabel="$x / w_x$")
        ax.grid(False)
fig.tight_layout()

# %% [markdown]
# ## 2. Space-time Schmidt numbers in closed form
#
# `stov_schmidt(modes)` returns the Schmidt numbers of the (space | time) decomposition of each mode function; the
# general routine `modes.schmidt(kernel, carrier)` gives the same from the function as a two-index amplitude. The
# closed form follows from the harmonic-oscillator structure of the Gaussian: $(x + it)^\ell e^{-(x^2+t^2)/2}$ expands in
# Hermite-Gauss products $\psi_{\ell-k}(x)\psi_k(t)$ with weights $\binom{\ell}{k}/2^\ell$, which is already a Schmidt
# form, so
#
# $$K_\ell = \Big[\sum_k \binom{\ell}{k}^2 / 4^\ell\Big]^{-1} = \frac{4^{\ell}}{\binom{2\ell}{\ell}}
#   \approx \sqrt{\pi \ell}\quad(\ell \gg 1).$$
#
# The widths only rescale the axes, so they do not change $K$.

# %%
from math import comb

from ultrafastq.modes import schmidt, stov_schmidt

K_lib = stov_schmidt([stovs[l] for l in range(0, 6)])
K_closed = np.array([4**l / comb(2 * l, l) for l in range(0, 6)])
K_general = np.array([schmidt(stovs[l].meta["function"], "spatiotemporal").K for l in range(0, 6)])
K_aniso = stov_schmidt([stov_mode(x, t, transverse_oam=3, width_x=0.6, width_t=1.7)])["schmidt_numbers"][0]
for l in range(0, 6):
    print(f"l = {l}: K = {K_lib['schmidt_numbers'][l]:.10f} (modes.schmidt {K_general[l]:.10f}, closed form "
          f"{K_closed[l]:.10f}), separable: {K_lib['separable'][l]}")
print(f"l = 3 with widths 0.6 and 1.7: K = {K_aniso:.10f}")
print(f"Schmidt weights of l = 2: {np.round(schmidt(stovs[2].meta['function'], 'spatiotemporal').weights[:4], 12).tolist()}")

# %% [markdown]
# The (space | time) decomposition of the $\ell = 2$ STOV as the `schmidt_modes` view draws it from `modes.schmidt`:
# the weights 1/2, 1/4 and 1/4 ($K = 8/3$) and the space modes on the grid of $x$. The two modes of weight 1/4 are
# degenerate, so the decomposition fixes them only up to a rotation between them (in the closed form they are
# $\psi_0$ and $\psi_2$, but any orthonormal pair of their combinations is as good), and the view draws their joint
# profile.

# %%
viz.mechanism(schmidt(stovs[2].meta["function"], "spatiotemporal"), "schmidt_modes", n_modes=3, grid=x,
              grid_label="x / w_x")

# %% [markdown]
# ## 3. The harmonics of a STOV
#
# In a perturbative medium the $q$-th harmonic field is $u^q$. For a STOV this is again a STOV:
# $(x + it)^{q\ell} e^{-q(x^2+t^2)/2}$ has charge $q\ell$ and widths smaller by $\sqrt q$. The cell compares the normalized
# $u_1^q$ with `stov_mode(..., transverse_oam=q, width=1/sqrt(q))`: the overlap is one, so the transverse OAM of the
# harmonic is $q$ times the driver's (Gui et al. measured it for $q = 2$), and its space-time Schmidt number grows.

# %%
from ultrafastq.modes import spatiotemporal_overlap

harmonic_overlap = {}
for q in (2, 3, 4):
    h = stovs[1].meta["function"] ** q
    h = h / np.linalg.norm(h)
    target = stov_mode(x, t, transverse_oam=q, width_x=1 / np.sqrt(q), width_t=1 / np.sqrt(q))
    harmonic_overlap[q] = abs(np.vdot(target.meta["function"].ravel(), h.ravel()))
    print(f"q = {q}: |<STOV(l = {q}, w / sqrt({q})) | u_1^{q}>| = {harmonic_overlap[q]:.12f}, "
          f"K = {stov_schmidt([target])['schmidt_numbers'][0]:.4f}")

# %% [markdown]
# ## 4. Space-time coupling without a vortex: pulse-front tilt
#
# A pulse whose arrival time depends on $x$, $u(x, t) \propto e^{-x^2/2 - (t - \beta x)^2/2}$, is not separable either.
# For a Gaussian $e^{-(a x^2 - 2b x t + c t^2)/2}$ the reduced state of either variable has purity
# $\sqrt{(ac - b^2)/ac}$, so here ($a = 1 + \beta^2$, $b = \beta$, $c = 1$) the Schmidt number is $K = \sqrt{1 + \beta^2}$.
# Any mode function on the grid can be wrapped as a `Mode` of the carrier to use the same tools.

# %%
from ultrafastq.modes import Mode

X, T = np.meshgrid(x, t, indexing="ij")
betas = np.linspace(0.0, 2.0, 11)
K_tilt = []
for beta in betas:
    u = np.exp(-X**2 / 2 - (T - beta * X) ** 2 / 2)
    K_tilt.append(stov_schmidt([Mode("spatiotemporal", f"tilt {beta:.2f}", basis="product",
                                     meta={"function": u / np.linalg.norm(u)})])["schmidt_numbers"][0])
K_tilt = np.array(K_tilt)

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
ls = np.arange(0, 6)
axes[0].plot(ls, K_lib["schmidt_numbers"], "o", label="stov_schmidt")
axes[0].plot(ls, K_closed, "k:", label=r"$4^\ell/\binom{2\ell}{\ell}$")
axes[0].plot(ls[1:], np.sqrt(np.pi * ls[1:]), "--", lw=1, label=r"$\sqrt{\pi\ell}$")
axes[0].set(xlabel=r"transverse OAM $\ell$", ylabel="space-time Schmidt number $K$", title="STOVs")
axes[0].legend(fontsize=8)
axes[1].plot(betas, K_tilt, "o", label="stov_schmidt")
axes[1].plot(betas, np.sqrt(1 + betas**2), "k:", label=r"$\sqrt{1+\beta^2}$")
axes[1].set(xlabel=r"pulse-front tilt $\beta$", ylabel="$K$", title="Tilted pulse")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. The carrier's overlap rule
#
# `separable_mode(f, g)` builds $u(x, t) = f(x)\,g(t)$ (normalized). The carrier's rule, `separable_product`, states that
# the overlap of two such modes is the product of the overlaps of their factors; `spatiotemporal_overlap` computes the
# overlap on the grid, so the rule can be checked directly. STOVs of different charge are orthogonal.

# %%
from ultrafastq.modes import separable_mode

f1, g1 = np.exp(-x**2 / 2), np.exp(-(t - 0.5) ** 2 / 2) * np.exp(0.3j * t)
f2, g2 = np.exp(-(x - 1.0) ** 2 / 2), np.exp(-(t**2) / 2)
a, b = separable_mode(f1, g1), separable_mode(f2, g2)


def unit(v):
    return v / np.linalg.norm(v)


product_rule = np.vdot(unit(f1), unit(f2)) * np.vdot(unit(g1), unit(g2))
print(f"grid overlap {spatiotemporal_overlap(a, b):.12f}, product of factor overlaps {product_rule:.12f}")
gram = np.array([[abs(spatiotemporal_overlap(stovs[i], stovs[j])) for j in range(-2, 4)] for i in range(-2, 4)])
print(f"STOVs l = -2..3: largest off-diagonal overlap {np.max(gram - np.diag(np.diag(gram))):.1e}")

# %% [markdown]
# ## Checks
#
# Unit-norm modes; the Schmidt numbers of the STOVs against the closed form and the general routine (the validation
# record `chong2020` holds $K = 1$ for $\ell = 0$ and $K = 2$ for $\ell = 1$), independent of the widths; the
# harmonics of a STOV are STOVs of charge $q$; the tilt law $\sqrt{1 + \beta^2}$; the factorized overlap; orthogonality.

# %%
assert all(abs(np.linalg.norm(s.meta["function"]) - 1) < 1e-12 for s in stovs.values())
assert np.allclose(K_lib["schmidt_numbers"], K_closed, rtol=1e-8) and np.allclose(K_general, K_closed, rtol=1e-8)
assert K_lib["separable"][0] and not any(K_lib["separable"][1:])
assert abs(K_aniso - K_closed[3]) < 1e-6
assert all(abs(v - 1) < 1e-10 for v in harmonic_overlap.values())
assert np.allclose(K_tilt, np.sqrt(1 + betas**2), rtol=1e-4)
assert abs(spatiotemporal_overlap(a, b) - product_rule) < 1e-12
assert np.max(gram - np.diag(np.diag(gram))) < 1e-12
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `stov_mode`, `separable_mode` and `Mode` objects on the `spatiotemporal` carrier hold space-time mode functions;
#   `stov_schmidt` and `modes.schmidt` measure their space-time coupling.
# - A STOV of charge $\ell$ has $K_\ell = 4^\ell/\binom{2\ell}{\ell}$; its $q$-th harmonic is a STOV of charge $q\ell$; a
#   pulse-front tilt $\beta$ couples space and time with $K = \sqrt{1 + \beta^2}$.
# - The basics of mode carriers and Schmidt decompositions: [0.4](../00_fundamentals/04_modes.ipynb). Next: OAM in the
#   quantum state of harmonic pairs ([9.8](08_oam_pairs_chsh.ipynb)).
