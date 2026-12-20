# %% [markdown]
# The normalized intensity correlation $g^{(2)} = \langle :\!N^2\!:\rangle/\langle N\rangle^2$ is the standard way to
# count the modes of a BSV source: a single mode is maximally bunched, and many modes average the fluctuations towards
# $g^{(2)} = 1$. But the same Schmidt modes give **different** $g^{(2)}$ depending on what reaches the detector. In a
# degenerate source signal and idler share one beam and each Schmidt mode is a single-mode squeezed vacuum; one arm of
# a twin beam holds one half of each two-mode squeezed pair, which is thermal light. With $M = (\sum n_k)^2/\sum n_k^2$
# the participation number and $N$ the photons on the detector:
# $$g^{(2)}_{\rm degenerate} = 1 + \frac{2}{M} + \frac{1}{N}, \qquad g^{(2)}_{\rm one\ arm} = 1 + \frac{1}{M}.$$
# Inverting a measured $g^{(2)}$ with the wrong formula gets the mode number wrong by a factor of two: this is the
# convention trap that `bsv_source.g2_and_modenumber` makes explicit.
#
# **You will learn**
# - the two conventions, and how a wrong inversion doubles or halves the mode number;
# - the exact $g^{(2)}$ of three detection schemes from the photon-number covariance of the Gaussian state;
# - the bright-limit photon-number law `multimode_bsv_pn` and where it differs from the exact single-mode $P(n)$;
# - the higher orders $g^{(n)}$ of unequal Schmidt weights, and their finite-$\bar n$ corrections;
# - fitting a source to a measured $g^{(2)}$ and predicting $g^{(3)}$ and $g^{(4)}$, against Spasibko et al., Phys.
#   Rev. Lett. 119, 223603 (2017).
#
# Library modules used: `ultrafastq.bsv_source`, `ultrafastq.states`, `ultrafastq.gaussian_multimode`,
# `ultrafastq.benchmarks`, `ultrafastq.viz`.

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
# ## 1. Same Schmidt modes, two conventions
#
# Take the Schmidt occupations $n_k$ of the double-Gaussian source of [1.2](02_schmidt_modes_and_gain_narrowing.ipynb)
# at gain $G = 1.5$ ($M = 1.70$). `g2_and_modenumber(n_k, convention)` returns $g^{(2)}$ in either convention and the
# mode number inverted from it (`m_from_g2`), which returns $M$ when the convention matches the experiment. The last
# column shows the trap: a one-arm measurement inverted with the degenerate formula $M = 2/(g^{(2)} - 1)$.

# %%
from ultrafastq.bsv_source import g2_and_modenumber, schmidt_spectrum

spec = schmidt_spectrum(1.5, pump_sigma=1.0, phasematch_sigma=0.25, n_modes=12)
n_k = spec["n_k"]
deg = g2_and_modenumber(n_k, "degenerate")
arm = g2_and_modenumber(n_k, "twin_beam")
wrong = 2.0 / (arm["g2"] - 1.0)
print(f"n_k = {n_k[:4].round(4)} ...;  N = {deg['n_total']:.4f} photons,  M = {deg['m_eff']:.4f}")
print(f"degenerate beam : g2 = {deg['g2']:.4f}  -> M from g2 = {deg['m_from_g2']:.4f}")
print(f"one arm         : g2 = {arm['g2']:.4f}  -> M from g2 = {arm['m_from_g2']:.4f}")
print(f"one-arm g2 inverted with the degenerate formula: M = {wrong:.4f}  ({wrong / deg['m_eff']:.2f} x the true M)")

print(f"\nequal bright modes (N = 1e6):  {'M':>3s} {'degenerate':>11s} {'1 + 2/M':>8s} {'one arm':>8s} {'1 + 1/M':>8s}")
equal_rows = []
for M in (1, 2, 5, 20):
    nk_eq = np.full(M, 1e6 / M)
    a, b = g2_and_modenumber(nk_eq, "degenerate")["g2"], g2_and_modenumber(nk_eq, "twin_beam")["g2"]
    equal_rows.append((M, a, b))
    print(f"{'':31s} {M:3d} {a:11.6f} {1 + 2 / M:8.4f} {b:8.4f} {1 + 1 / M:8.4f}")

# %% [markdown]
# The measurement of this section as a setup: high-gain PDC at $G = 1.5$ with 12 Schmidt modes, its signal arm on a
# photodiode, its idler dumped. The photodiode and the dump are drawn for orientation: the notebook computes
# $g^{(2)}$ from the occupations $n_k$.

# %%
viz.setup(viz.sources.pdc(1.5, n_modes=12), [viz.arm(viz.optics.photodiode(label="one arm")),
                                            viz.arm(viz.optics.beam_dump())])

# %% [markdown]
# ## 2. Exact values from the Gaussian state
#
# The formulas above follow from the photon-number covariance of the Gaussian state, which
# `gaussian_multimode.intensity_covariance` computes exactly (shot noise included):
# $g^{(2)} = 1 + (\mathrm{Var}\,N - \langle N\rangle)/\langle N\rangle^2$ for the photons $N$ summed over the detected
# modes. Three detection schemes on the states of `bogoliubov_evolve`: a degenerate beam, one arm of a twin beam, and
# both arms of a twin beam on one detector, for which $N = 2N_{\rm arm}$ exactly in every shot and
# $g^{(2)} = 1 + 1/M + 1/N$.

# %%
from ultrafastq.bsv_source import bogoliubov_evolve
from ultrafastq.gaussian_multimode import intensity_covariance


def g2_of_modes(state, modes):
    C = intensity_covariance(state)[np.ix_(modes, modes)]
    N = state.mean_photon_numbers()[modes].sum()
    return 1.0 + (C.sum() - N) / N**2, N


r_k = spec["r_k"]
K = len(r_k)
deg_state = bogoliubov_evolve(r_k, "degenerate")
twin_state = bogoliubov_evolve(r_k, "twin_beam")
g2_deg, N_deg = g2_of_modes(deg_state, list(range(K)))
g2_arm, N_arm = g2_of_modes(twin_state, list(range(0, 2 * K, 2)))
g2_both, N_both = g2_of_modes(twin_state, list(range(2 * K)))
M = deg["m_eff"]
print(f"{'scheme':28s} {'g2 exact':>9s} {'closed form':>12s}")
print(f"{'degenerate beam':28s} {g2_deg:9.6f} {1 + 2 / M + 1 / N_deg:12.6f}   (1 + 2/M + 1/N)")
print(f"{'one arm of a twin beam':28s} {g2_arm:9.6f} {1 + 1 / M:12.6f}   (1 + 1/M)")
print(f"{'both arms on one detector':28s} {g2_both:9.6f} {1 + 1 / M + 1 / N_both:12.6f}   (1 + 1/M + 1/N)")

# %% [markdown]
# ## 3. The photon-number law of a multimode beam, and its domain
#
# `states.multimode_bsv_pn(nbar, M, n_max)` is the bright-limit model of the photon counts of $M$ equal degenerate
# modes: a negative binomial with $M/2$ degrees of freedom, whose $g^{(2)} = 1 + 2/M$ has no $1/N$ term. It is the law
# behind the measured statistics of bright beams. At a few photons it is not the exact state: for one mode it puts
# weight on odd photon numbers, which squeezed vacuum never has, and it misses the $1/\bar n$ term of $g^{(2)}$. Use the
# exact `squeezed_vacuum_pn` for dim light; at $\bar n \gtrsim 100$ the two agree to within $1/\bar n$.

# %%
from ultrafastq.states import g2_from_pn, multimode_bsv_pn, squeezed_vacuum_pn

print(f"{'nbar':>6s} {'g2 exact':>9s} {'g2 neg. binomial':>17s} {'odd-n weight exact':>19s} {'neg. binomial':>14s}")
law_rows = []
for nb in (0.5, 5.0, 100.0):
    n_max = int(80 * nb) + 200
    exact = squeezed_vacuum_pn(np.arcsinh(np.sqrt(nb)), n_max)
    nbin = multimode_bsv_pn(nb, 1, n_max)
    law_rows.append((nb, g2_from_pn(exact), g2_from_pn(nbin), exact[1::2].sum(), nbin[1::2].sum()))
    print(f"{nb:6.1f} {law_rows[-1][1]:9.4f} {law_rows[-1][2]:17.4f} {law_rows[-1][3]:19.2e} {law_rows[-1][4]:14.3f}")

# %% [markdown]
# One mode at $\bar n = 5$ in the photon-ladder view: the bright-limit negative binomial (bars), its $g^{(2)} = 3$
# and its weight on odd $n$, beside the exact law (dashed), $g^{(2)} = 3.2$, even $n$ only. The badge reads
# "caution": the negative binomial is the bright limit.

# %%
viz.mechanism(name="photon_ladder", kind="multimode_bsv", nbar=5.0, n_modes=1, law="bright_limit")

# %% [markdown]
# ## 4. Higher orders
#
# The $n$-th order correlation $g^{(n)} = \langle :\!N^n\!:\rangle/\langle N\rangle^n$ weighs the tail of the intensity
# law more and more. For equal bright modes the law is a gamma law with shape $k = M/2$ (degenerate) or $k = M$ (one
# arm), and $g^{(n)} = \Gamma(k+n)/[\Gamma(k)k^n]$ (`states.intensity_correlation_orders`). Unequal Schmidt weights
# give a generalized $\chi^2$ law whose cumulants add (`bsv_source.bright_intensity_correlations`); at equal $M$ its
# higher orders exceed the gamma law's, because the dominant mode carries the tail. The finite-$\bar n$ corrections
# are exact in `intensity_correlation_orders(..., nbar=...)` for equal degenerate modes.

# %%
from ultrafastq.bsv_source import bright_intensity_correlations
from ultrafastq.states import intensity_correlation_orders

orders = (2, 3, 4)
print(f"{'source':38s} " + " ".join(f"{'g' + str(k):>9s}" for k in orders))
tail_rows = []
for G in (0.5, 1.5, 3.0):
    s = schmidt_spectrum(G, 1.0, 0.25, n_modes=40)
    g_unequal = bright_intensity_correlations(s["n_k"], orders)
    g_gamma = intensity_correlation_orders(list(orders), n_modes=s["m_eff"])
    tail_rows.append(([g_unequal[k] for k in orders], g_gamma))
    label = f"Schmidt weights, G = {G} (M = {s['m_eff']:.3f})"
    print(f"{label:38s} " + " ".join(f"{g_unequal[k]:9.3f}" for k in orders))
    print(f"{'  gamma law of the same M':38s} " + " ".join(f"{v:9.3f}" for v in g_gamma))
for nb in (3.0, 30.0, 3e5):
    vals = intensity_correlation_orders(list(orders), n_modes=2, nbar=nb)
    print(f"{f'two equal modes, nbar = {nb:g}':38s} " + " ".join(f"{v:9.3f}" for v in vals))
bright2 = intensity_correlation_orders(list(orders), n_modes=2)
print(f"{'two equal modes, bright limit':38s} " + " ".join(f"{v:9.3f}" for v in bright2))

# %% [markdown]
# The gamma laws of shape $M/2$ for the equal modes of section 1 ($M$ = 1, 2, 5, 20), as the intensity-law view
# draws them: the single mode's law diverges at zero intensity and carries the heaviest tail. The badge reads
# "caution": these are the bright-limit laws.

# %%
viz.mechanism(name="intensity_law", modes=(1, 2, 5, 20))

# %% [markdown]
# ## 5. A source fitted to a measured $g^{(2)}$
#
# Spasibko et al. measured the intensity correlations of a bright, spectrally filtered BSV beam:
# $g^{(2)} = 2.97 \pm 0.06$, $g^{(3)} = 14.8 \pm 0.6$, $g^{(4)} = 108 \pm 9$. The values are in the library's
# benchmark registry. `fit_source_to_g2(g2, gain)` finds the phase-matching width of the double-Gaussian source whose
# bright-limit $g^{(2)}$ equals the measured one at the given gain, and predicts the higher orders. The fit fixes the
# participation number $M = 1.015$, not the Schmidt number: crystals with $K$ from 1.7 to 5.7 at gains 5 to 15 give the
# same predictions. The band shows the prediction across the $\pm 1\sigma$ range of $g^{(2)}$ (bounded above by the
# single-mode value 3).

# %%
from ultrafastq.benchmarks.datasets import get_benchmark
from ultrafastq.bsv_source import fit_source_to_g2

ds = get_benchmark("spasibko2017")
meas = {k: (ds.quantities[f"g{k}_bsv"]["value"], ds.quantities[f"g{k}_bsv"]["uncertainty"]) for k in orders}
print(f"{ds.paper}\n{ds.reference}, doi:{ds.doi}")
print("measured:", {k: f"{v} +- {e}" for k, (v, e) in meas.items()})
fits = {G: fit_source_to_g2(meas[2][0], G) for G in (5.0, 10.0, 15.0)}
for G, f in fits.items():
    print(f"gain {G:4.1f}: sigma_pm = {f['phasematch_sigma']:.4f}, K = {f['schmidt_K']:.3f}, M = {f['m_eff']:.5f}, "
          f"g3 = {f['g'][3]:.3f}, g4 = {f['g'][4]:.2f}")
f10 = fits[10.0]
low = fit_source_to_g2(meas[2][0] - meas[2][1], 10.0)["g"]
high = bright_intensity_correlations([1.0], orders)                 # the single-mode bound (2n - 1)!!
chi2 = sum(((f10["g"][k] - meas[k][0]) / meas[k][1]) ** 2 for k in (3, 4))
print(f"prediction band for g3: {low[3]:.2f} - {high[3]:.2f}; for g4: {low[4]:.1f} - {high[4]:.1f};  "
      f"chi2 of (g3, g4) at the central fit = {chi2:.3f} (2 degrees of freedom)")

fig, ax = plt.subplots()
ks = np.array(orders)
dfact = {k: high[k] for k in orders}                                  # (2n - 1)!!: 3, 15, 105
ax.errorbar(ks, [meas[k][0] / dfact[k] for k in ks], yerr=[meas[k][1] / dfact[k] for k in ks], fmt="o", capsize=4,
            label="Spasibko et al. 2017")
ax.plot(ks, [f10["g"][k] / dfact[k] for k in ks], "s--", mfc="none", label="source fitted to g2")
ax.fill_between(ks, [low[k] / dfact[k] for k in ks], [1.0] * len(ks), alpha=0.25,
                label=r"prediction for g2 within $\pm1\sigma$")
ax.axhline(1.0, color="k", lw=0.8, ls=":", label="one mode, bright limit")
ax.set(xticks=ks, xlabel="order n", ylabel=r"$g^{(n)} / (2n-1)!!$", title="intensity correlations of BSV")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The experiment as the preset `spasibko2017` records it: spectrally filtered single-mode BSV at 1600 nm generating
# the second to fourth harmonics in LiNbO$_3$, each value with its source note; the intensity and the pulse length
# are unstated, and the record names no detector.

# %%
from ultrafastq.scenario import Scenario

Scenario.preset("spasibko2017").draw()

# %% [markdown]
# The higher orders follow from $g^{(2)}$ through the source model, and both measured values lie within one standard
# deviation of the prediction. Spasibko et al. used these statistics to enhance $n$-photon processes by up to
# $g^{(n)}$; for BSV-driven harmonic generation see [2.2 BSV-driven HHG](../02_quantum_hhg/02_bsv_cutoff_and_force.ipynb).
#
# ## Checks
#
# Each convention returns its closed form and inverts to the true $M$, and the wrong inversion is off by about a factor
# of two; the exact photon-number covariance of the Gaussian states reproduces all three schemes; the negative binomial
# has $g^{(2)} = 1 + 2/M$ and odd photon numbers, the exact law neither; the higher orders reduce to $(2n-1)!!$ for
# one mode; and the fitted source reproduces the measured $g^{(2)}$ and predicts $g^{(3)}$ and $g^{(4)}$ within
# one standard deviation, nearly independently of the gain.

# %%
assert abs(deg["g2"] - (1 + 2 / deg["m_eff"] + 1 / deg["n_total"])) < 1e-12 and abs(deg["m_from_g2"] / M - 1) < 1e-9
assert abs(arm["g2"] - (1 + 1 / M)) < 1e-12 and abs(arm["m_from_g2"] / M - 1) < 1e-9
assert abs(wrong / M - 2.0) < 1e-9                 # one-arm g2 = 1 + 1/M read as 1 + 2/M doubles M
for M_eq, a, b in equal_rows:
    assert abs(a - (1 + 2 / M_eq)) < 2e-6 and abs(b - (1 + 1 / M_eq)) < 1e-12
assert abs(g2_deg - deg["g2"]) < 1e-10 and abs(g2_arm - arm["g2"]) < 1e-10
assert abs(g2_both - (1 + 1 / M + 1 / N_both)) < 1e-10
for nb, g_ex, g_nb, odd_ex, odd_nb in law_rows:
    assert abs(g_ex - (3 + 1 / nb)) < 1e-8 and abs(g_nb - 3) < 1e-8 and odd_ex == 0.0 and odd_nb > 0.2
assert np.allclose([bright_intensity_correlations([7.0], orders)[k] for k in orders], [3, 15, 105])
for g_unequal, g_gamma in tail_rows:
    assert abs(g_unequal[0] - g_gamma[0]) < 1e-9 and g_unequal[1] > g_gamma[1] and g_unequal[2] > g_gamma[2]
assert np.allclose(intensity_correlation_orders(list(orders), n_modes=2, nbar=3e5), bright2, rtol=1e-4)
assert all(abs(f["g"][2] - 2.97) < 1e-9 for f in fits.values())
assert all(abs(f["g"][k] - meas[k][0]) < meas[k][1] for f in fits.values() for k in (3, 4))
assert max(abs(f["g"][4] - f10["g"][4]) for f in fits.values()) < 0.01 and chi2 < 1.0
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Before inverting a $g^{(2)}$ into a mode number, say what was detected: a degenerate beam
#   ($g^{(2)} = 1 + 2/M + 1/N$), one arm of a twin beam ($1 + 1/M$), or both arms ($1 + 1/M + 1/N$).
# - `intensity_covariance` of the Gaussian state gives the exact value of any detection scheme.
# - `multimode_bsv_pn` is a bright-limit law; dim single-mode light needs the exact `squeezed_vacuum_pn`.
# - A source fitted to $g^{(2)}$ predicts the higher orders; the measured $g^{(3)}$ and $g^{(4)}$ of Spasibko et al.
#   agree with the prediction.
# - Next: the time structure of single BSV shots ([1.5](05_single_shot_pulses.ipynb)); detection of quantum light in
#   general is the subject of [chapter 7](../07_detection_inference_evidence/README.md).
