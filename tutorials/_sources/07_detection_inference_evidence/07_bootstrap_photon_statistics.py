# %% [markdown]
# A photon-statistics claim, "$g^{(2)} < 1$", "the Cauchy-Schwarz inequality is violated", is only as good as its error
# bar. The estimators are ratios of sample moments of per-shot counts $n_i$,
# $$\hat g^{(2)} = \frac{\overline{n(n-1)}}{\bar n^{\,2}}, \qquad \hat Q = \frac{\widehat{\mathrm{Var}}\,n - \bar n}{\bar n},
# \qquad \hat R = \frac{\overline{n_a n_b}/(\bar n_a \bar n_b)}{\sqrt{\hat g^{(2)}_{aa}\hat g^{(2)}_{bb}}},$$
# nonlinear and correlated, so `ultrafastq.analysis` gives them **bootstrap** intervals: resample the shots with
# replacement, recompute, and read the 16-84 % and 2.5-97.5 % percentiles. For two channels the shots are resampled
# *jointly*, so the correlations between the channels, which the Cauchy-Schwarz ratio is about, are kept.
#
# An interval method must also be *calibrated*: a 95 % interval should contain the truth in 95 % of repeated
# experiments. This notebook measures that coverage on synthetic records with a known truth, the same kind of test the
# library runs on its own uncertainties (record `statistical_protocols`, notebook 7.15).
#
# **You will learn**
# - to put bootstrap intervals on $g^{(2)}$, Mandel $Q$ and the Cauchy-Schwarz ratio from shot records;
# - that the interval shrinks as $1/\sqrt N$, and how many shots a given precision costs;
# - to measure the coverage of an interval method, with its binomial uncertainty;
# - why correlated estimation errors matter for the Cauchy-Schwarz witness.
#
# Library modules used: `ultrafastq.analysis`, `ultrafastq.expdesign`, `ultrafastq.benchmarks.statistical_protocols`,
# `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.analysis import cross_g2_estimate, g2_estimate, mandel_q_estimate
from ultrafastq.benchmarks.statistical_protocols import binomial_band
from ultrafastq.expdesign import cauchy_schwarz_witness
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Three records, three intervals
#
# Synthetic per-shot counts stand in for a measurement: a single thermal mode with $\bar n = 4$ (geometric counts,
# $g^{(2)} = 2$), a sub-Poissonian source whose counts are binomial, $\mathrm{Bin}(4, 0.9)$ (so $Q = -0.9$), and a twin
# beam: thermal pair numbers ($\bar n = 0.5$) detected with 30 % efficiency in each arm, for which $g^{(2)}_{aa} =
# g^{(2)}_{bb} = 2$ and $g^{(2)}_{ab} = 2 + 1/\bar n = 4$, so $R = 2$ whatever the losses.

# %%
rng = np.random.default_rng(4)
N = 20000
thermal = rng.geometric(1 / (1 + 4.0), N) - 1
sub = rng.binomial(4, 0.9, N)
pairs = rng.geometric(1 / (1 + 0.5), N) - 1
arm_a, arm_b = rng.binomial(pairs, 0.3), rng.binomial(pairs, 0.3)

g2 = g2_estimate(thermal, n_bootstrap=400, rng=np.random.default_rng(1))
mq = mandel_q_estimate(sub, n_bootstrap=400, rng=np.random.default_rng(2))
cs = cross_g2_estimate(arm_a, arm_b, n_bootstrap=400, rng=np.random.default_rng(3))
print(f"thermal:    g2 = {g2['g2']:.4f}, 68 % [{g2['ci68'][0]:.4f}, {g2['ci68'][1]:.4f}], 95 % [{g2['ci95'][0]:.4f}, {g2['ci95'][1]:.4f}]  (truth 2)")
print(f"binomial:   Q  = {mq['mandel_q']:+.4f} +- {mq['std']:.4f}, 95 % [{mq['ci95'][0]:+.4f}, {mq['ci95'][1]:+.4f}], "
      f"nonclassical (whole 95 % interval below 0): {mq['nonclassical']}  (truth -0.9)")
print(f"twin beam:  g2_ab = {cs['g2_cross']:.3f}, g2_aa = {cs['g2_auto_a']:.3f}, g2_bb = {cs['g2_auto_b']:.3f}; "
      f"R = {float(cs['cs_ratio']):.3f}, 95 % [{cs['ci95'][0]:.3f}, {cs['ci95'][1]:.3f}], violated (lower bound > 1): {cs['cs_violated']}")

# %% [markdown]
# The first record's true law as the `photon_ladder` view draws thermal light of $\bar n = 4$: the geometric law
# $P(n) = \bar n^n/(1 + \bar n)^{n+1}$ that the counts are drawn from, with $g^{(2)} = 2$, the value the interval
# above contains.

# %%
viz.mechanism(name="photon_ladder", kind="thermal", nbar=4.0)

# %% [markdown]
# ## 2. The interval shrinks as $1/\sqrt N$
#
# The bootstrap standard deviation of $\hat g^{(2)}$ for thermal light, against the number of shots, follows the
# $N^{-1/2}$ law: four times the shots halve the error. The fitted slope says how many shots a target precision costs.

# %%
Ns = np.array([1000, 4000, 16000, 64000])
stds = np.array([g2_estimate(rng.geometric(1 / 3.0, n) - 1, n_bootstrap=300, rng=np.random.default_rng(5))["std"] for n in Ns])
slope = np.polyfit(np.log(Ns), np.log(stds), 1)[0]
print("shots:", Ns, "bootstrap std of g2:", np.round(stds, 4))
print(f"fitted exponent {slope:.3f} (expected -0.5); shots for a 1 % error on g2 = 2: "
      f"{(stds[-1] * np.sqrt(Ns[-1]) / 0.02) ** 2:.0f}")

fig, ax = plt.subplots()
ax.loglog(Ns, stds, "o-", label="bootstrap std")
ax.loglog(Ns, stds[0] * np.sqrt(Ns[0] / Ns), "k:", label=r"$\propto N^{-1/2}$")
ax.set(xlabel="number of shots N", ylabel=r"std of $\hat g^{(2)}$", title=r"Thermal light, $\bar n$ = 2")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 3. Coverage: do the intervals contain the truth as often as they claim?
#
# Synthetic experiments of thermal light ($\bar n = 2$, true $g^{(2)} = 2$), each analysed with 200 bootstrap
# resamples: 2 000 experiments of 3 000 shots and 300 experiments of 20 000 shots. The fraction of 68 % and 95 % intervals
# that contain 2 is compared with the nominal rate, within three binomial standard errors
# (`statistical_protocols.binomial_band`, the rule the library's own coverage tests use). The 3 000-shot experiments
# are also analysed with bias-corrected and accelerated intervals (`method="bca"`), which correct the percentiles for
# the bias and the skew of the bootstrap distribution.

# %%
coverage, bands, se_cov = {}, {}, {}
for n_shots, M in ((3000, 2000), (20000, 300)):
    cov_rng = np.random.default_rng(100 + n_shots)
    hits = np.zeros((M, 2), bool)
    hits_bca = np.zeros((M, 2), bool)
    for k in range(M):
        record = cov_rng.geometric(1 / 3.0, n_shots) - 1
        est = g2_estimate(record, n_bootstrap=200, rng=cov_rng)
        hits[k] = (est["ci68"][0] <= 2.0 <= est["ci68"][1], est["ci95"][0] <= 2.0 <= est["ci95"][1])
        if n_shots == 3000:
            bca = g2_estimate(record, n_bootstrap=200, rng=np.random.default_rng(k), method="bca")
            hits_bca[k] = (bca["ci68"][0] <= 2.0 <= bca["ci68"][1], bca["ci95"][0] <= 2.0 <= bca["ci95"][1])
    coverage[n_shots] = hits.mean(axis=0)
    bands[n_shots] = [binomial_band(0.6827, M), binomial_band(0.9545, M)]
    se_cov[n_shots] = np.sqrt(coverage[n_shots] * (1 - coverage[n_shots]) / M)
    for nominal, obs, band, se in zip((0.6827, 0.9545), coverage[n_shots], bands[n_shots], se_cov[n_shots]):
        print(f"{n_shots:6d} shots, {M:4d} experiments, nominal {nominal:.3f}: observed {obs:.3f} +- {se:.3f} "
              f"(band +-{band:.3f}): {'within' if abs(obs - nominal) <= band else 'outside'}")
    if n_shots == 3000:
        coverage_bca = hits_bca.mean(axis=0)
        print(f"{'':6s} the same experiments with BCa intervals ({bca['interval_method']}): 68 % {coverage_bca[0]:.3f}, "
              f"95 % {coverage_bca[1]:.3f}")

# %% [markdown]
# At 20 000 shots both levels lie within the band. At 3 000 shots the 95 % interval covers the truth only about 93 % of
# the time, several binomial standard errors below its nominal level: the percentile bootstrap of a ratio of moments of
# heavy-tailed counts is too narrow at modest $N$. BCa intervals do no better on the same experiments (about 92 %).
# The shortfall belongs to the estimator at this $N$, not to how the percentiles are read, and the documentation of
# `analysis.estimators` states it with its measured coverage. The coverage approaches nominal as the record grows. A
# 95 % claim from a few thousand shots of bunched light should be checked this way, or quoted with a wider interval.
#
# ## 4. Correlated errors in the Cauchy-Schwarz witness
#
# The three correlation functions of the Cauchy-Schwarz test come from the same shots, so their errors are correlated.
# `expdesign.cauchy_schwarz_witness` propagates either independent standard errors or their full covariance (here
# from the joint bootstrap) to the margin $g^{(2)}_{ab} - \sqrt{g^{(2)}_{aa}g^{(2)}_{bb}}$. The errors are positively
# correlated, so treating them as independent overstates the margin's error: conservative here, but not in general.

# %%
def g2_auto(c):
    return (c * (c - 1)).mean() / c.mean() ** 2


boot_rng = np.random.default_rng(6)
reps = []
for _ in range(400):
    i = boot_rng.integers(0, N, N)
    a_i, b_i = arm_a[i], arm_b[i]
    reps.append((g2_auto(a_i), g2_auto(b_i), (a_i * b_i).mean() / (a_i.mean() * b_i.mean())))
C3 = np.cov(np.array(reps).T)
w_ind = cauchy_schwarz_witness(cs["g2_auto_a"], cs["g2_auto_b"], cs["g2_cross"], *np.sqrt(np.diag(C3)))
w_cov = cauchy_schwarz_witness(cs["g2_auto_a"], cs["g2_auto_b"], cs["g2_cross"], cov=C3)
print("correlation matrix of (g2_aa, g2_bb, g2_ab) estimates:\n", np.round(np.corrcoef(np.array(reps).T), 3))
print(f"margin {w_cov['margin']:.3f}: SE {w_ind['margin_se']:.4f} treated as independent (z = {w_ind['z']:.1f}), "
      f"{w_cov['margin_se']:.4f} with the covariance (z = {w_cov['z']:.1f})")

# %% [markdown]
# ## Checks
#
# The intervals contain the truth for the three records, the error falls as $N^{-1/2}$, the coverage at 20 000 shots
# lies within three binomial standard errors of both nominal levels (and the 68 % level at 3 000 shots too), the 95 %
# shortfall at 3 000 shots is what the text states and BCa intervals share it, and the full covariance gives a smaller
# margin error than the independent treatment for these positively correlated estimates.

# %%
assert g2["ci95"][0] <= 2.0 <= g2["ci95"][1]
assert mq["ci95"][0] <= -0.9 <= mq["ci95"][1] and mq["nonclassical"]
assert cs["ci95"][0] <= 2.0 <= cs["ci95"][1] and cs["cs_violated"]
assert abs(slope + 0.5) < 0.08
for nominal, obs, band in zip((0.6827, 0.9545), coverage[20000], bands[20000]):
    assert abs(obs - nominal) <= band
assert abs(coverage[3000][0] - 0.6827) <= bands[3000][0]
assert 0.90 < coverage[3000][1] < 0.9545 - 3 * se_cov[3000][1]          # the documented shortfall at 3 000 shots
assert 0.90 < coverage_bca[1] < 0.9545 - 3 * se_cov[3000][1] and abs(coverage_bca[1] - coverage[3000][1]) < 0.02
assert w_cov["margin_se"] < w_ind["margin_se"] and w_cov["errors_correlated"] and w_cov["violated"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `analysis.g2_estimate`, `mandel_q_estimate` and `cross_g2_estimate` return point estimates with 68 % and 95 % bootstrap
#   intervals; a claim of nonclassicality requires the whole interval beyond the classical bound.
# - The error falls as $N^{-1/2}$; an interval method earns trust by its measured coverage: within the binomial band at
#   20 000 shots, about 93 % for a nominal 95 % at 3 000 shots of thermal light, with percentile and BCa intervals
#   (`method="bca"`) alike.
# - Correlated estimation errors change the error of a witness: propagate their covariance, or resample jointly.
# - Next: Bayesian inference, likelihood intervals and Bayes factors (7.8).
