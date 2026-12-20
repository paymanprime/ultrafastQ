# %% [markdown]
# Bright squeezed vacuum is made by parametric down-conversion (PDC) at high gain: a strong pump photon of frequency
# $2\omega_0$ splits into a signal and an idler photon, $\omega_s + \omega_i = 2\omega_0$. At low gain this gives
# photon pairs; at high gain the same interaction amplifies its own output and the beam holds $10^{6}$ to $10^{13}$
# photons per pulse. The pairs are correlated in frequency through the **joint spectral amplitude** (JSA)
# $F(\omega_s, \omega_i)$: energy conservation confines $\omega_s + \omega_i$ to the pump bandwidth $\sigma_p$, phase
# matching confines $\omega_s - \omega_i$ to a width $\sigma_{pm}$. The Schmidt decomposition
# $F = \sum_k \sqrt{\lambda_k}\,\psi_k(\omega_s)\phi_k(\omega_i)$ splits the source into independent modes, and each
# Schmidt pair is a two-mode squeezer of its own gain $r_k$ (Bogoliubov transformation
# $a_k \to \cosh r_k\, a_k + \sinh r_k\, b_k^\dagger$). This is the picture of Sharapova et al., Phys. Rev. A 91,
# 043816 (2015), which `ultrafastq.bsv_source` implements.
#
# **You will learn**
# - the double-Gaussian JSA, its exact geometric Schmidt law $\lambda_n = (1-\mu)\mu^n$ and the Schmidt number $K$;
# - how per-mode squeezing $r_k$ turns into a multimode Gaussian state (twin-beam pairs or degenerate squeezers);
# - **gain narrowing**: the effective mode number falls from $K$ to 1 as the gain grows;
# - two numerical solvers of the coupled-mode equations, checked against the closed form;
# - how the photon number grows from pairs to the $10^{12}$ photons of an HHG-grade source.
#
# Library modules used: `ultrafastq.bsv_source`, `ultrafastq.modes`, `ultrafastq.gaussian_multimode`, `ultrafastq.viz`.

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
# The source of this notebook as a card: high-gain PDC at gain 2 with the double-Gaussian joint spectrum of section
# 1 (pump width 1, phase-matching width 0.25, the defaults of `schmidt_spectrum`), its Schmidt number $K = 2.125$
# and its effective mode number at this gain.

# %%
viz.draw(viz.sources.pdc(2.0))

# %% [markdown]
# ## 1. The joint spectral amplitude and its Schmidt modes
#
# A Gaussian pump and a Gaussian approximation of the phase matching give the double-Gaussian JSA
# $$F(\omega_s, \omega_i) \propto \exp\!\left[-\frac{(\omega_s+\omega_i)^2}{4\sigma_p^2}\right]
# \exp\!\left[-\frac{(\omega_s-\omega_i)^2}{4\sigma_{pm}^2}\right],$$
# frequencies measured from the degenerate point $\omega_0$ in units of the pump bandwidth ($\sigma_p = 1$). Its Schmidt
# weights are exactly geometric, $\lambda_n = (1-\mu)\mu^n$ with
# $\mu = \left(\frac{\sigma_p - \sigma_{pm}}{\sigma_p + \sigma_{pm}}\right)^2$, and the Schmidt number is
# $K = 1/\sum_n\lambda_n^2 = \tfrac12(\sigma_p/\sigma_{pm} + \sigma_{pm}/\sigma_p)$. Here $\sigma_{pm} = 0.25$ gives
# $K = 2.125$. `double_gaussian_jsa` returns the JSA on a grid, `modes.schmidt` decomposes any two-index kernel
# numerically, and `schmidt_spectrum` holds the closed form.

# %%
from ultrafastq.bsv_source import double_gaussian_jsa, schmidt_spectrum
from ultrafastq.modes import schmidt

om = np.linspace(-4, 4, 81)
dw = om[1] - om[0]
F = double_gaussian_jsa(om, pump_sigma=1.0, phasematch_sigma=0.25)
numeric = schmidt(F.envelope, "frequency", n_modes=8)
closed = schmidt_spectrum(1e-3, pump_sigma=1.0, phasematch_sigma=0.25)
print(f"mu = {closed['mu']:.4f},  K closed form = {closed['schmidt_K']:.6f},  K from modes.schmidt = {numeric.K:.6f}")
print("lambda_n closed form :", closed["lambdas"][:5].round(6))
print("lambda_n modes.schmidt:", numeric.weights[:5].round(6))
print("first Schmidt modes as library Mode objects:", numeric.modes[0], sep="\n  ")

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
axes[0].imshow(np.abs(F.envelope), origin="lower", extent=(om[0], om[-1], om[0], om[-1]), cmap="magma")
axes[0].set(xlabel=r"$\omega_i$ (units of $\sigma_p$)", ylabel=r"$\omega_s$", title="|JSA|")
axes[0].grid(False)
for k in range(3):
    psi = numeric.left[:, k] * np.sign(numeric.left[np.argmax(np.abs(numeric.left[:, k])), k])
    axes[1].plot(om, psi / np.sqrt(dw), label=fr"$\psi_{k}$, $\lambda_{k}$ = {numeric.weights[k]:.3f}")
axes[1].set(xlabel=r"$\omega_s$ (units of $\sigma_p$)", ylabel="mode amplitude", title="signal Schmidt modes")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The same amplitude in the view of its mode shapes: the signal Schmidt modes, their weights against the geometric
# law $(1-\mu)\mu^n$, and the same modes in time, their Fourier transforms, on the view's own grid of 121
# frequencies.

# %%
viz.mechanism(name="mode_shapes", pump_sigma=1.0, phasematch_sigma=0.25)

# %% [markdown]
# ## 2. One squeezer per Schmidt mode
#
# At gain $G$ the dominant mode is squeezed by $r_0 = G$ and the others by $r_k = G\sqrt{\lambda_k/\lambda_0}$; each
# holds $n_k = \sinh^2 r_k$ photons. `bogoliubov_evolve` builds the exact multimode Gaussian state from the $r_k$:
# `kind="twin_beam"` gives one two-mode squeezer per Schmidt pair (signal and idler in different beams, $2K$ modes),
# `kind="degenerate"` one single-mode squeezer per mode (signal and idler in the same beam). Each Schmidt pair is a pure
# two-mode squeezed vacuum with log-negativity $E_N = 2r_k/\ln 2$; different pairs are not entangled with each other,
# and one arm alone is thermal (mixed).

# %%
from ultrafastq.bsv_source import bogoliubov_evolve

spec = schmidt_spectrum(2.0, pump_sigma=1.0, phasematch_sigma=0.25)
r_k = spec["r_k"][:6]
twin = bogoliubov_evolve(r_k, kind="twin_beam")
print(f"gain G = 2: r_k = {r_k.round(4)},  n_k = {np.sinh(r_k[:3]) ** 2}")
print(f"twin-beam state: {twin.n_modes} modes, labels {[m.label for m in twin.modes[:4]]} ...")
print(f"  photons per mode {twin.mean_photon_numbers()[:4].round(4)};  purity of the whole state {twin.purity:.6f}")
print(f"  E_N(signal_0 | idler_0) = {twin.reduced([0, 1]).log_negativity([0]):.6f}  (2 r_0/ln 2 = {2 * r_k[0] / np.log(2):.6f})")
print(f"  E_N(signal_0 | idler_1) = {twin.reduced([0, 3]).log_negativity([0]):.2e}  (different pairs)")
print(f"  purity of the signal arm alone {twin.reduced([0, 2, 4, 6, 8, 10]).purity:.5f}  (thermal: mixed)")
degen = bogoliubov_evolve(r_k, kind="degenerate")
print(f"degenerate source: {degen.n_modes} single-mode squeezers, purity {degen.purity:.6f}, "
      f"photons {degen.mean_photon_numbers()[:3].round(4)}")

# %% [markdown]
# ## 3. Gain narrowing
#
# The photon numbers grow as $\sinh^2 r_k \approx e^{2r_k}/4$, exponentially in the gain, so the dominant mode wins.
# The effective (participation) mode number of the beam,
# $$M = \frac{(\sum_k n_k)^2}{\sum_k n_k^2},$$
# equals the Schmidt number $K$ at low gain ($n_k \propto \lambda_k$) and falls towards 1 at high gain. A bright source
# is therefore effectively fewer-mode than the same crystal at low gain. The left panel shows $M(G)$ for four phase
# matching widths; `schmidt_spectrum` holds the Schmidt series to `n_modes` terms, set large enough here that the
# truncated weight is below $10^{-12}$ for the narrowest phase matching.
#
# The spectrum narrows with the mode number. The right panel shows the spectral marginal of the signal beam,
# $\sum_k n_k|\psi_k(\omega)|^2/\sum_k n_k$, at low gain and at a dominant-mode squeezing $r_0 = 3.2$, from
# `gain_dependent_modes` (the solver of section 4). For this JSA the mode *shapes* do not change with gain, only their
# weights, so the marginal tends to the dominant mode's spectrum. The solver reports the ratio of the marginal widths
# as `broadening`; the width is the half-width of the central 68 % of the marginal, $\sigma$ for a Gaussian one.

# %%
from ultrafastq.bsv_source import gain_dependent_modes

gains = np.linspace(0.02, 8.0, 120)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
for spm in (0.5, 0.25, 0.1, 0.05):
    s0 = schmidt_spectrum(1e-3, 1.0, spm, n_modes=200)
    M = [schmidt_spectrum(G, 1.0, spm, n_modes=200)["m_eff"] for G in gains]
    axes[0].plot(gains, M, label=fr"$\sigma_{{pm}}$ = {spm}, K = {s0['schmidt_K']:.2f}")
axes[0].axhline(1.0, color="k", lw=0.8, ls=":")
axes[0].set(xlabel=r"gain $G = r_0$", ylabel="effective mode number M", yscale="log", title="gain narrowing")
axes[0].legend(fontsize=8)

low = gain_dependent_modes(F, 1e-3, n_z=4)
high = gain_dependent_modes(F, 3.2, n_z=4)
for res, label in ((low, "low gain"), (high, f"$r_0$ = {high['r_k'][-1].max():.1f}")):
    nk, psi = res["n_k"][-1], res["modes"][-1]
    marginal = (np.abs(psi) ** 2 @ nk) / nk.sum() / dw
    axes[1].plot(om, marginal, label=f"{label}: M = {res['mode_number'][-1]:.3f}")
axes[1].set(xlabel=r"$\omega_s$ (units of $\sigma_p$)", ylabel="spectral density", title="signal spectrum")
axes[1].legend(fontsize=8)
fig.tight_layout()
print(f"marginal width: low gain {low['marginal_width'][-1]:.4f}, high gain {high['marginal_width'][-1]:.4f}; "
      f"broadening = {high['broadening']:.4f} (< 1: the spectrum narrows)")

# %% [markdown]
# The gain narrowing of this amplitude as the Schmidt-mode view draws it, on the notebook's grid (81 frequencies to
# $\pm4\sigma_p$, 4 steps along the crystal) at $r_0 = 3.2$: the weights at low gain and at gain 3.2, the mode
# shapes, which do not change, and the photon spectrum, which narrows.

# %%
viz.mechanism(name="schmidt_modes", gain=3.2, pump_sigma=1.0, phasematch_sigma=0.25, omega_max=4.0, n_grid=81,
              n_z=4)

# %% [markdown]
# ## 4. Two numerical solvers against the closed form
#
# The library also integrates the coupled-mode equations $da/dz = \Gamma F(z)\, b^\dagger$,
# $db^\dagger/dz = \Gamma F^*(z)^{T} a$ on the frequency grid, with no Schmidt decomposition put in by hand:
#
# - `gain_dependent_modes`: the transfer matrix $a(z) = U a(0) + V b^\dagger(0)$; the singular values of $V$ are
#   $\sinh r_k$, and $UU^\dagger - VV^\dagger = 1$ is returned as a residual;
# - `high_gain_pdc`: the $z$-ordered product of symplectic maps on the $4N$ quadratures, decomposed by Bloch-Messiah.
#
# Both take $G$ as the squeezing parameter of the dominant Schmidt mode of the first-order solution: the coupling is set
# so that $\Gamma\int F\,dz$ has leading singular value $G$ (a rank-one JSA gives $r = G$). For the double-Gaussian
# JSA, whose amplitude does not depend on $z$, that is $r_k = G\sqrt{\lambda_k/\lambda_0}$ at every gain, the convention
# of `schmidt_spectrum`, so the three routes take the same $G$. The table compares them.

# %%
from ultrafastq.bsv_source import high_gain_pdc

table = []
print(f"{'G':>4s} | {'r0 closed':>9s} {'r0 transfer':>11s} {'r0 symplectic':>13s} | "
      f"{'M closed':>8s} {'M transfer':>10s} {'M symplectic':>12s} | {'U U+ - V V+ - 1':>15s}")
for G in (0.5, 1.0, 2.0, 3.0):
    cf = schmidt_spectrum(G, 1.0, 0.25)
    tr = gain_dependent_modes(F, G, n_z=4)
    sy = high_gain_pdc(F, G, n_z=4)
    r_tr = np.sort(tr["r_k"][-1])[::-1]
    table.append((cf["r_k"][:4], r_tr[:4], sy["r_k"][:4], cf["m_eff"], tr["mode_number"][-1], sy["mode_number"]))
    print(f"{G:4.1f} | {cf['r_k'][0]:9.6f} {r_tr[0]:11.6f} {sy['r_k'][0]:13.6f} | {cf['m_eff']:8.5f} "
          f"{tr['mode_number'][-1]:10.5f} {sy['mode_number']:12.5f} | {tr['bogoliubov_residual']:15.1e}")

# %% [markdown]
# ## 5. From photon pairs to an HHG-grade beam
#
# `photons_per_pulse` sums $\sinh^2 r_k$ over the modes: the photons of the whole beam of a degenerate source, or of
# one arm of a twin beam. At low gain the number grows as $G^2$ (pair generation); above $G \approx 1$ it grows as
# $e^{2G}$. A dominant-mode gain $G \approx 15$ gives the $10^{12}$-$10^{13}$ photons per pulse of the BSV sources used
# for high-harmonic generation, at which $M$ exceeds 1 by only $10^{-5}$: the beam is a single mode.

# %%
from ultrafastq.bsv_source import photons_per_pulse

print(f"{'G':>5s} {'photons per pulse':>18s} {'G^2 sum(lambda/lambda0)':>24s} {'M':>10s}")
for G in (0.05, 0.3, 1.0, 3.0, 6.0, 10.0, 15.0):
    s = schmidt_spectrum(G, 1.0, 0.25)
    pairs = G**2 * np.sum(s["lambdas"] / s["lambdas"][0])
    print(f"{G:5.2f} {photons_per_pulse(s['r_k']):18.4e} {pairs:24.4e} {s['m_eff']:10.6f}")
N15 = photons_per_pulse(schmidt_spectrum(15.0, 1.0, 0.25)["r_k"])

# %% [markdown]
# ## Checks
#
# The numerical Schmidt decomposition reproduces the geometric law; each Schmidt pair carries $E_N = 2r/\ln 2$, and
# different pairs none; the participation number tends to $K$ at low gain and to 1 at high gain; the two numerical
# solvers agree with the closed form to round-off and conserve the Bogoliubov identity; the photon number at $G = 15$
# is $2.7\times10^{12}$.

# %%
assert np.allclose(numeric.weights[:6], closed["lambdas"][:6], atol=1e-12)
assert abs(numeric.K - closed["schmidt_K"]) < 1e-9 and abs(closed["schmidt_K"] - 0.5 * (4 + 0.25)) < 1e-12
assert abs(twin.reduced([0, 1]).log_negativity([0]) - 2 * r_k[0] / np.log(2)) < 1e-9
assert twin.reduced([0, 3]).log_negativity([0]) < 1e-12 and abs(twin.purity - 1) < 1e-9
assert np.allclose(twin.mean_photon_numbers()[::2], np.sinh(r_k) ** 2, rtol=1e-10)
assert abs(schmidt_spectrum(1e-4, 1.0, 0.25)["m_eff"] - closed["schmidt_K"]) < 1e-6
assert schmidt_spectrum(8.0, 1.0, 0.25)["m_eff"] < 1.01
for cf_r, tr_r, sy_r, m_cf, m_tr, m_sy in table:
    assert np.allclose(cf_r, tr_r, atol=1e-9) and np.allclose(cf_r, sy_r, atol=1e-9)
    assert abs(m_tr / m_cf - 1) < 1e-9 and abs(m_sy / m_cf - 1) < 1e-9
assert high["bogoliubov_residual"] < 1e-10 and high["broadening"] < 1.0
assert 2.6e12 < N15 < 2.8e12
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The double-Gaussian JSA has the exact geometric Schmidt law; the Schmidt number $K$ counts the modes of the pairs.
# - Each Schmidt mode is an independent squeezer, $r_k = G\sqrt{\lambda_k/\lambda_0}$: a twin-beam pair or a
#   single-mode squeezer, pure and Gaussian.
# - Gain narrowing: a bright source has an effective mode number $M$ between $K$ (low gain) and 1 (HHG-grade gain).
# - In this picture the mode *shapes* are fixed by the low-gain JSA. When the phase matching changes along the crystal
#   they change with gain too: [1.3](03_gain_dependent_modes_and_time_ordering.ipynb) treats that regime, where
#   the library also tells you when the fixed-shape picture fails.
# - The photon statistics of a multimode beam, and what $g^{(2)}$ says about $M$: [1.4](04_g2_conventions.ipynb).
#   Schmidt decompositions on any mode carrier: [0.4 Modes](../00_fundamentals/04_modes.ipynb).
