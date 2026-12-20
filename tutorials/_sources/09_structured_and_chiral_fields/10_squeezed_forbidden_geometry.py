# %% [markdown]
# A single circularly polarized colour drives no harmonics in a gas: its rotational symmetry forbids every order but the
# fundamental (notebooks 9.1 and 9.2), and physically the electron is carried away from the ion and never recollides.
# Rivera-Dean, Stammer, Ciappina and Lewenstein showed that this **classically forbidden geometry** opens when the
# orthogonal circular polarization is not empty but carries squeezed vacuum (Phys. Rev. Lett. 135, 013801 (2025)): the
# fluctuations of that mode make every shot slightly elliptical, so recollisions, and harmonics, become possible. The
# symmetry still holds on average, since the orthogonal field has zero mean, but not shot by shot.
#
# `ultrafastq.chiral_qhhg` models this with the library's ensemble picture, generalized to two polarization modes
# $\sigma_\pm$: each shot draws a Jones vector $(E_+, E_-)$ from the driver's Husimi distribution; the shot's ellipticity
# $e = (I_+ - I_-)/(I_+ + I_-)$ ($|e| = 1$ circular, $0$ linear) sets a semiclassical single-shot yield
# $Y^{\rm cl} = I^p e^{-e^2/\Delta\varepsilon^2}$ (recollisions suppressed toward circular polarization); the quantum yield
# is the ensemble average. The width $\Delta\varepsilon$ of the ellipticity response is a semiclassical input that
# depends on the gas and the intensity, so the meaningful outputs are scalings and on/off contrasts, not absolute rates.
#
# **You will learn**
# - how to sample the two-polarization Husimi ensemble and read the per-shot ellipticity;
# - how the forbidden yield grows with the squeezing and fades with the brightness, with a closed bright-limit law;
# - the mean-free witness that certifies the breaking as fluctuation-induced;
# - the handedness of each shot, with the chirality tools of `structured_light`.
#
# Library modules used: `ultrafastq.chiral_qhhg`, `ultrafastq.structured_light`, `ultrafastq.ensembles`, `ultrafastq.viz`.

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
# The experiment of this notebook as a setup: a bright coherent $\sigma_+$ driver of $\bar n = 25$ photons (in the
# units of the model) and the orthogonal $\sigma_-$ mode in squeezed vacuum ($r = 1$), drawn as the states they are,
# drive a gas, drawn with the function that averages its single-shot yield over their Husimi ensemble,
# `forbidden_geometry_yield` (width of the ellipticity response $\Delta\varepsilon = 0.3$, order $p = 3$).

# %%
viz.setup((viz.sources.state(cov=np.eye(2) / 2, mean=[5.0 * np.sqrt(2), 0.0], label="σ+ coherent, n̄ = 25"),
           viz.sources.state(cov=np.diag([np.exp(-2.0), np.exp(2.0)]) / 2, mean=[0.0, 0.0],
                             label="σ− squeezed vacuum, r = 1")),
          viz.modelled("gas", by="ultrafastq.chiral_qhhg.forbidden_geometry_yield", glyph="gas_jet", takes=("quantum",),
                       gives=("harmonic",), ellipticity_width=0.3, order_p=3))

# %% [markdown]
# ## 1. The two-polarization Husimi ensemble
#
# `polarization_husimi_ensemble(alpha_plus, alpha_minus, r_plus, r_minus, ...)` samples the $\sigma_+$ and $\sigma_-$
# modes, each a displaced squeezed state in units of its coherent amplitude: per axis the Husimi variance is
# $(e^{\mp 2r} + 1)/4$, so vacuum has a total complex variance of one (the $Q$ function). It returns the per-shot
# components, intensities, total intensity and ellipticity. Below, a bright coherent $\sigma_+$ driver of
# $\bar n = 25$ photons (in the units of the model) with the $\sigma_-$ mode in vacuum or squeezed by $r = 1$.

# %%
from ultrafastq.chiral_qhhg import polarization_husimi_ensemble

n_bar = 25.0
ens = {r: polarization_husimi_ensemble(np.sqrt(n_bar), 0.0, r_minus=r, n_samples=60_000, rng=np.random.default_rng(1))
       for r in (0.0, 1.0)}
for r, e in ens.items():
    print(f"r = {r}: <I+> = {e['I_plus'].mean():.3f} (n + 1 = {n_bar + 1}), <I-> = {e['I_minus'].mean():.3f} "
          f"(sinh^2 r + 1 = {np.sinh(r) ** 2 + 1:.3f}), mean |e| = {np.abs(e['ellipticity']).mean():.4f}, "
          f"shots with |e| < 0.8: {np.mean(np.abs(e['ellipticity']) < 0.8):.3f}")

fig, ax = plt.subplots(figsize=(6.0, 3.4))
bins = np.linspace(-0.2, 1.0, 97)
for r, e in ens.items():
    ax.hist(e["ellipticity"], bins=bins, density=True, histtype="step", lw=1.4,
            label=f"$\\sigma_-$ mode: {'vacuum' if r == 0 else f'squeezed vacuum, r = {r}'}")
ax.set(yscale="log", xlabel="per-shot ellipticity $e$", ylabel="probability density",
       title=r"Circular $\sigma_+$ driver, $\bar n = 25$: shots are not all circular")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The classical rule that the squeezed mode breaks, as the `selection_rules` view draws it: one circular colour is
# symmetric under every rotation combined with its time shift, so it allows the fundamental alone and forbids every
# harmonic.

# %%
viz.mechanism(name="selection_rules", components=((1, +1),), n_max=9)

# %% [markdown]
# The $\sigma_-$ mode's state, squeezed vacuum with $r = 1$ ($\sinh^2 r = 1.38$ photons), as the `phase_space` view
# draws its Wigner function; the Husimi function that the ensemble samples is this Wigner function smoothed by the
# vacuum.

# %%
viz.mechanism(name="phase_space", state="squeezed", r=1.0)

# %% [markdown]
# ## 2. Activating the forbidden geometry: squeezing against brightness
#
# `forbidden_geometry_yield(n_bar, r_orth, ellipticity_width, order_p)` averages the single-shot yield over the
# ensemble and compares it with the classical floor $\bar n^p e^{-1/\Delta\varepsilon^2}$ of a driver that is circular in
# every shot. The enhancement grows with the squeezing of the orthogonal mode and fades as the driver brightens,
# because what matters is the size of the fluctuations relative to the driver.

# %%
from ultrafastq.chiral_qhhg import forbidden_geometry_yield

r_grid = np.linspace(0.0, 1.5, 7)
n_grid = (25.0, 100.0, 400.0)
log_enh = {n: np.array([forbidden_geometry_yield(n, r_orth=r, rng=np.random.default_rng(2))["log_enhancement"]
                        for r in r_grid]) for n in n_grid}
ref = forbidden_geometry_yield(25.0, r_orth=1.0, rng=np.random.default_rng(2))
print(f"n = 25, r = 1: quantum yield {ref['yield_quantum']:.4g}, classical floor {ref['yield_classical_floor']:.4g} "
      f"(25^3 exp(-1/0.3^2) = {25.0**3 * np.exp(-1 / 0.09):.4g}), enhancement {ref['enhancement']:.4g}; "
      f"provenance {ref['provenance']}")

fig, ax = plt.subplots(figsize=(6.0, 3.6))
for n in n_grid:
    ax.semilogy(r_grid, np.exp(log_enh[n]), "o-", label=rf"$\bar n = {n:.0f}$")
ax.axhline(1, color="k", ls=":", label="classical floor")
ax.set(xlabel="squeezing of the orthogonal mode $r$", ylabel="yield / classical floor",
       title=r"Forbidden-geometry activation ($\Delta\varepsilon = 0.3$, $p = 3$)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# **The bright limit.** For $\bar n \gg 1$ the expansion $e^2 \approx 1 - 4|E_-|^2/I_+$ and
# $\langle (I_+/\bar n)^p\rangle \approx 1 + p^2/\bar n$ give
#
# $$\ln\frac{Y_q}{Y_{\rm cl}} \approx \frac{1}{\bar n}\left[\frac{4\langle|E_-|^2\rangle}{\Delta\varepsilon^2}
#   + p^2 + p\,\langle|E_-|^2\rangle\right], \qquad \langle|E_-|^2\rangle = \sinh^2 r + 1 ,$$
#
# so the activation falls as $1/\bar n$ with a slope set by the Husimi variance of the orthogonal mode.

# %%
law = {}
for n in (1e3, 1e4):
    for r in (0.0, 1.0):
        u = np.sinh(r) ** 2 + 1
        sampled = forbidden_geometry_yield(n, r_orth=r, n_samples=400_000, rng=np.random.default_rng(5))["log_enhancement"]
        law[(n, r)] = (sampled, (4 * u / 0.3**2 + 9 + 3 * u) / n)
        print(f"n = {n:.0e}, r = {r}: ln(enhancement) = {sampled:.5f}, bright-limit law {law[(n, r)][1]:.5f}")

# %% [markdown]
# ## 3. The witness: the symmetry is broken by fluctuations, not by a mean field
#
# `symmetry_breaking_witness(ensemble)` returns the mean and the variance of the orthogonal field $E_-$ over the shots.
# With squeezed vacuum the mean vanishes while the variance is $\sinh^2 r + 1$ (the vacuum floor is 1): the yield is driven
# by $\langle|\delta E|^2\rangle$, not $|\langle\delta E\rangle|^2$. A weak coherent $\sigma_-$ component, by contrast, breaks
# the symmetry classically, through its mean; the witness says so.

# %%
from ultrafastq.chiral_qhhg import symmetry_breaking_witness

witness = {}
for r in (0.0, 0.5, 1.0, 1.5):
    w = symmetry_breaking_witness(polarization_husimi_ensemble(5.0, 0.0, r_minus=r, rng=np.random.default_rng(3)))
    witness[r] = w
    print(f"squeezed vacuum r = {r}: |mean| = {abs(w['mean_breaking']):.4f}, variance {w['var_breaking']:.4f} "
          f"(sinh^2 r + 1 = {np.sinh(r) ** 2 + 1:.4f}), fluctuation-induced: {w['fluctuation_induced']}")
w_coh = symmetry_breaking_witness(polarization_husimi_ensemble(5.0, 0.5, rng=np.random.default_rng(3)))
print(f"coherent sigma- amplitude 0.5: |mean| = {abs(w_coh['mean_breaking']):.4f}, variance {w_coh['var_breaking']:.4f}, "
      f"fluctuation-induced: {w_coh['fluctuation_induced']}")

# %% [markdown]
# ## 4. The handedness of each shot
#
# `structured_light.polarization_ensemble_from_husimi` turns the samples into a library `Ensemble` of Jones vectors
# $(E_x, E_y) = ((E_+ + E_-)/\sqrt2,\ i(E_+ - E_-)/\sqrt2)$, and `chirality_distribution` computes the degree of optical
# chirality $C/C_{\max}$ of every member ($\pm 1$ circular, 0 linear) with its mean, spread and the fraction of shots of
# the wrong handedness. For a plane wave it equals the per-shot ellipticity of section 1, which the cell checks. A dim
# driver ($\bar n = 5$) shows the spread well.

# %%
from ultrafastq.structured_light import chirality_distribution, polarization_ensemble_from_husimi

chirality = {}
for r in (0.0, 1.5):
    samples = polarization_husimi_ensemble(np.sqrt(5.0), 0.0, r_minus=r, n_samples=3000, rng=np.random.default_rng(4))
    ensemble = polarization_ensemble_from_husimi(samples)
    cd = chirality_distribution(ensemble)
    chirality[r] = (cd, samples)
    print(f"r = {r}: {type(ensemble).__name__} of {len(ensemble.members)} Jones vectors; degree of chirality "
          f"{cd['mean']:.3f} +- {cd['std']:.3f}, wrong handedness in {100 * cd['wrong_sign_fraction']:.2f} % of the shots")

fig, ax = plt.subplots(figsize=(6.0, 3.2))
for r, (cd, _) in chirality.items():
    ax.hist(cd["values"], bins=np.linspace(-1, 1, 81), density=True, histtype="step", lw=1.4, label=f"r = {r}")
ax.set(xlabel="degree of optical chirality $C/C_{\\max}$", ylabel="probability density", yscale="log",
       title=r"Per-shot handedness, $\bar n = 5$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The Husimi moments $\langle I_+\rangle = \bar n + 1$ and $\langle I_-\rangle = \sinh^2 r + 1$; the classical floor in closed
# form; the enhancement growing with $r$ and fading with $\bar n$; the bright-limit law within 5 % at $\bar n = 10^4$; the
# witness variance within 2 % of $\sinh^2 r + 1$ with a mean-free orthogonal field, and the coherent case flagged as not
# fluctuation-induced; the per-shot degree of chirality equal to the per-shot ellipticity.

# %%
for r, e in ens.items():
    assert abs(e["I_plus"].mean() / (n_bar + 1) - 1) < 0.01 and abs(e["I_minus"].mean() / (np.sinh(r) ** 2 + 1) - 1) < 0.02
assert np.isclose(ref["yield_classical_floor"], 25.0**3 * np.exp(-1 / 0.09), rtol=1e-12)
for n in n_grid:
    assert np.all(np.diff(log_enh[n]) > 0) and log_enh[n][0] > 0
assert np.all(log_enh[25.0] > log_enh[100.0]) and np.all(log_enh[100.0] > log_enh[400.0])
assert all(abs(s / l - 1) < 0.05 for (n, r), (s, l) in law.items() if n == 1e4)
for r, w in witness.items():
    assert abs(w["var_breaking"] / (np.sinh(r) ** 2 + 1) - 1) < 0.02 and w["fluctuation_induced"]
assert not w_coh["fluctuation_induced"]
for r, (cd, samples) in chirality.items():
    assert np.allclose(cd["values"], samples["ellipticity"], atol=1e-12)
assert chirality[1.5][0]["std"] > chirality[0.0][0]["std"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A squeezed orthogonal mode makes a circularly polarized driver elliptical shot by shot; the ensemble yield in the
#   forbidden geometry grows with the squeezing and fades as $1/\bar n$ with the brightness (PRL 135, 013801 (2025),
#   in the library's semiclassical ensemble model with $\Delta\varepsilon$ as an input).
# - The breaking is fluctuation-induced: the orthogonal field has zero mean and the Husimi variance $\sinh^2 r + 1$.
# - Each shot has its own handedness; strong squeezing even flips it in some shots.
# - Next: the bicircular field with quantum fluctuations, where the forbidden lines are the $3n$ harmonics
#   ([9.11](11_bicircular_quantum_leakage.ipynb)); designing the squeezing for a target activation
#   ([9.13](13_designing_with_selection_rules.ipynb)).
