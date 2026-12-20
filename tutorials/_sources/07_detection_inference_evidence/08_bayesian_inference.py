# %% [markdown]
# Bayesian inference turns a forward model and data into a posterior distribution of the model's parameters,
# $p(\theta \mid d) \propto p(d \mid \theta)\,p(\theta)$. Any forward model of the library can serve: a homodyne
# variance against the local-oscillator phase, a photoelectron trace against delay, a harmonic yield against intensity.
# This notebook works through the three tools of the library on two measurements:
#
# - `analysis.bayesian_inference`: the posterior on a grid of one or two parameters, with marginals and credible
#   intervals, for any `forward(**params)`;
# - `analysis.InverseProblem`: the maximum a posteriori point by least squares, the Laplace (Gaussian) approximation of
#   the posterior, and Metropolis sampling;
# - `expdata.likelihood`: the exact likelihood of a photoelectron streaking trace, with Fisher (Wald), profile-likelihood
#   and posterior intervals, and the **Bayes factor** of squeezed light against every classical alternative, by three
#   routes under one stated prior.
#
# **You will learn**
# - to set up a likelihood with honest noise: the sample variance of $n$ Gaussian shots has a relative error
#   $\sqrt{2/(n-1)}$, so its logarithm has a constant one;
# - to read a two-parameter posterior, its correlation and its marginals, and to check it against the Laplace
#   approximation and a Markov chain;
# - how the Fisher, profile and posterior intervals compare, and what a Bayes factor says that a p-value does not.
#
# Library modules used: `ultrafastq.analysis`, `ultrafastq.expdata`, `ultrafastq.povm`, `ultrafastq.channels`,
# `ultrafastq.quantum_streaking`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import povm
from ultrafastq.analysis import InverseProblem, bayesian_inference, recovery
from ultrafastq.channels import GaussianChannel
from ultrafastq.expdata import bayes_factor_report, mle_fit, posterior_sample, profile_likelihood_interval, sample_streaking_counts
from ultrafastq.measure import quadrature_variance
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The data: phase-resolved homodyne variances
#
# A squeezed vacuum ($r = 0.7$) reaches the homodyne detector through a loss ($\eta = 0.75$); 2 000 shots are recorded at
# each of 12 phases. The data are the logarithms of the 12 sample variances: each has the standard error
# $\sqrt{2/(n-1)}$ whatever the variance, so one noise level describes all of them. The forward model is the library's
# lossy squeezed state, measured by `measure.quadrature_variance`.

# %%
r_true, eta_true, n_shots = 0.7, 0.75, 2000
lab_state = GaussianChannel.loss([eta_true]).on(GaussianState.squeezed_vacuum(r_true))
phases = np.linspace(0, np.pi, 12, endpoint=False)
xg = np.linspace(-8, 8, 1601)
rng = np.random.default_rng(11)
s2 = np.array([np.var(povm.from_homodyne(th, xg).sample(lab_state, n_shots, rng), ddof=1) for th in phases])
sigma_log = np.sqrt(2 / (n_shots - 1))


def log_variances(r, eta):
    state = GaussianChannel.loss([eta]).on(GaussianState.squeezed_vacuum(r))
    return np.log([quadrature_variance(state, th) for th in phases])


print("sample variances:", np.round(s2, 4))
print(f"noise of each log-variance: {sigma_log:.4f}")

# %% [markdown]
# The measurement as a setup: the squeezed vacuum of $r = 0.7$ as a source, the loss of $\eta = 0.75$ (a Gaussian
# channel) and the homodyne POVM of the library, here at the phase 0 of its 12 settings.

# %%
viz.setup(viz.sources.state(GaussianState.squeezed_vacuum(r_true), label="squeezed vacuum"),
          GaussianChannel.loss([eta_true]), povm.from_homodyne(0.0, xg))

# %% [markdown]
# ## 2. A grid posterior in $(r, \eta)$
#
# With a flat prior on the grid (chosen wide enough to hold the whole posterior), the posterior is the normalized
# likelihood. Squeezing and efficiency trade off: more
# squeezing behind more loss gives similar variances, so the posterior is a tilted ellipse, and each marginal is wider
# than the conditional at fixed partner.

# %%
grids = {"r": np.linspace(0.62, 0.78, 81), "eta": np.linspace(0.66, 0.88, 89)}
post = bayesian_inference(np.log(s2), log_variances, grids, noise_sigma=sigma_log)
for k, truth in (("r", r_true), ("eta", eta_true)):
    lo, hi = post["ci95"][k]
    print(f"{k:4s}: MAP {post['map'][k]:.3f}, posterior mean {post['mean'][k]:.4f}, 95 % credible interval "
          f"[{lo:.3f}, {hi:.3f}] (truth {truth})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
ax1.contourf(grids["eta"], grids["r"], post["posterior"], 30, cmap="Blues")
ax1.plot(eta_true, r_true, "r+", ms=14, mew=2, label="truth")
ax1.set(xlabel=r"efficiency $\eta$", ylabel="squeezing r", title="Posterior (flat prior)")
ax1.legend()
ax2.plot(grids["r"], post["marginals"]["r"] / post["marginals"]["r"].max(), label="marginal of r")
ax2.axvline(r_true, color="r", ls=":", label="truth")
ax2.axvspan(*post["ci95"]["r"], color="C0", alpha=0.15, label="95 % credible interval")
ax2.set(xlabel="squeezing r", ylabel="posterior (scaled)", title="Marginal posterior")
ax2.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 3. The same problem as an `InverseProblem`: Laplace and Metropolis
#
# `InverseProblem` takes the forward model as a function of a parameter vector, the noise, and a Gaussian prior (here
# wide: mean $(0.6, 0.8)$, standard deviations $(0.5, 0.5)$) with bounds. `map` finds the maximum a posteriori point by
# trust-region least squares and returns the Laplace covariance $(J^T J)^{-1}$; `sample` runs random-walk Metropolis
# with that covariance as its proposal. For this nearly Gaussian posterior the three agree.

# %%
ip = InverseProblem(lambda th: log_variances(th[0], th[1]), np.log(s2), sigma_log, prior_mean=[0.6, 0.8],
                    prior_std=[0.5, 0.5], names=("r", "eta"), bounds=(np.array([0.0, 0.05]), np.array([2.0, 1.0])))
fit = ip.map([0.6, 0.8])
chain = ip.sample(fit["theta"], fit["cov"], 4000, np.random.default_rng(3), burn=500)
corr = fit["cov"][0, 1] / np.sqrt(fit["cov"][0, 0] * fit["cov"][1, 1])
print(f"MAP r = {fit['theta'][0]:.4f} +- {fit['std'][0]:.4f}, eta = {fit['theta'][1]:.4f} +- {fit['std'][1]:.4f} "
      f"(Laplace); correlation {corr:+.2f}; chi2 = {fit['chi2']:.1f} for {fit['dof']} degrees of freedom")
print(f"Metropolis: r = {chain['mean'][0]:.4f} +- {chain['std'][0]:.4f}, eta = {chain['mean'][1]:.4f} +- {chain['std'][1]:.4f}, "
      f"acceptance {chain['acceptance']:.2f}")
rec = recovery(np.array([r_true, eta_true]), fit)
print(f"|MAP - truth| / sigma: {np.round(rec['z'], 2)}")

# %% [markdown]
# The inverse problem as `viz.draw` draws it, at the posterior mode its `map` found: the 12 log-variances against
# the homodyne phase, with the forward model there, and the Laplace intervals of $r$ and $\eta$ ($\chi^2$ = 8.65 for
# 10 degrees of freedom). The badge reads "? no validity statement": the problem states none.

# %%
viz.draw(ip, x=phases, xlabel="homodyne phase θ (rad)", ylabel="log Var x_θ")

# %% [markdown]
# ## 4. Likelihood intervals on a photoelectron streaking trace
#
# In quantum streaking a photoelectron is kicked by the quantum field; the variance of its momentum at delay $\tau$ is
# $V(\tau) = \sigma_0^2 + \kappa^2\,\mathrm{Var}\,x_{2\omega\tau}$, so the trace oscillates at $2\omega$ with a minimum set by
# the field's smallest quadrature variance $V_{\min}$ (the physics is in [chapter 3](../03_attosecond_quantum_optics/README.md)).
# `expdata.sample_streaking_counts` draws 300 electrons per delay at 96 delays. The per-delay sample variances obey
# $(n-1)s^2/V \sim \chi^2_{n-1}$ exactly, and the likelihood tools of `expdata` use that. Here the dressing field is a
# weakly squeezed coherent state, $r = 0.05$, so $V_{\min} = e^{-0.1}/2 = 0.452$, close to the vacuum level $1/2$.

# %%
w = 0.057
tau = np.linspace(0, 4 * 2 * np.pi / w, 96)
sq_trace = sample_streaking_counts(streaking_trace(GaussianState.squeezed_vacuum(0.05).displaced(2.0), tau, omega=w),
                                   300, np.random.default_rng(3))
co_trace = sample_streaking_counts(streaking_trace(GaussianState.coherent(2.0), tau, omega=w), 300, np.random.default_rng(4))
v_true = 0.5 * np.exp(-0.1)
intervals = {}
for name, tr in (("squeezed, r = 0.05", sq_trace), ("coherent", co_trace)):
    f = mle_fit(tr)
    pl = profile_likelihood_interval(tr, n_grid=31)
    ps = posterior_sample(tr, n_samples=4000, burn=1000, rng=np.random.default_rng(1))
    intervals[name] = (f, pl, ps)
    print(f"{name}: V_min MLE {f['v_min']:.4f} +- {f['se_v_min']:.4f}")
    print(f"   95 % Fisher  [{f['v_min_ci_fisher'][0]:.4f}, {f['v_min_ci_fisher'][1]:.4f}]")
    print(f"   95 % profile [{pl['interval'][0]:.4f}, {pl['interval'][1]:.4f}], excludes the vacuum level: {pl['excludes_vacuum']}")
    print(f"   95 % posterior [{ps['v_min_ci_95'][0]:.4f}, {ps['v_min_ci_95'][1]:.4f}] (flat prior on the coefficients; "
          f"acceptance {ps['acceptance']:.2f}, effective samples {ps['ess_v_min']:.0f})")

# %% [markdown]
# The squeezed trace's chain from data to a certificate, as the `inference_chain` view draws it with this section's
# parameters (r = 0.05 on the displacement 2, 96 delays over four periods, 300 electrons per delay, the trace's
# $\sigma_0^2 = 2\times10^{-4}$ and the same seed): the sample variances against the exact trace, the posterior of
# $V_{\min}$ with its 95 % interval, and the certificates. The badge reads "outside validity", and it is about the
# model rather than the statistics: with $\sigma_0^2 = 2\times10^{-4}$ a.u. the vacuum kick is $\rho$ = 16 times the
# electron's own momentum width, beyond the range its checks cover, and a transform-limited photoelectron that
# narrow in momentum lasts 428 as, too long for the impulsive model of `streaking_trace`, which would overstate
# $V_{\min}$ for it several times. The intervals of this section are those of the impulsive model, which is what
# they test.

# %%
viz.mechanism(GaussianState.squeezed_vacuum(0.05).displaced(2.0), "inference_chain", r=0.05, alpha=2.0, omega=w,
              sigma0_sq=2e-4, n_delays=96, n_periods=4.0, electrons_per_delay=300, seed=3)

# %% [markdown]
# For the squeezed trace the three intervals agree and exclude the vacuum level. The coherent trace is the instructive
# case: its true $V_{\min}$ is exactly $1/2$, yet its estimate lies below it and the posterior interval excludes it.
# At the classical boundary the $2\omega$ modulation amplitude cannot be negative, so its estimate and its posterior are
# pushed away from zero (the Rayleigh bias of an amplitude), and that pulls $V_{\min}$ below the vacuum level. An
# interval of $V_{\min}$ is therefore the wrong tool to decide "squeezed or classical" near the boundary; a comparison of
# the two models is the right one.
#
# ## 5. The Bayes factor of squeezing against the classical family
#
# A p-value asks how surprising the data are if the light is classical; the Bayes factor
# $B_{10} = p(d \mid H_1)/p(d \mid H_0)$ weighs the evidence for the squeezed model $H_1$ (any $V_{\min} > 0$) against the
# classical one $H_0$ ($V_{\min} = \tfrac12$ plus any non-negative classical modulation). `bayes_factor_report` computes
# it under one explicit prior by three routes: the BIC (Schwarz) approximation, the Laplace approximation of both
# marginal likelihoods, and their quadrature on a local grid. On the Jeffreys scale $\log_{10}B > 2$ is decisive.

# %%
bf = {}
for name, tr in (("squeezed, r = 0.05", sq_trace), ("coherent", co_trace)):
    rep = bayes_factor_report(tr, n_grid=41)
    bf[name] = rep
    print(f"{name:18s}: log10 B10  quadrature {rep['log10_bf_quadrature']:+7.2f}   Laplace {rep['log10_bf_laplace']:+7.2f}   "
          f"BIC {rep['log10_bf_bic']:+7.2f}")
print("prior:", bf["coherent"]["prior"])

# %% [markdown]
# ## Checks
#
# The grid posterior, the Laplace approximation and the chain agree with each other and contain the truth; the three
# likelihood intervals of the squeezed trace contain $V_{\min}$ and exclude the vacuum; the coherent trace's Fisher and
# profile intervals contain $1/2$ while its estimate and posterior show the boundary bias; the three Bayes-factor routes
# agree within 0.2 decades, decisive for the squeezed trace and against it for the coherent one.

# %%
for k, truth in (("r", r_true), ("eta", eta_true)):
    assert post["ci95"][k][0] <= truth <= post["ci95"][k][1]
assert np.allclose(fit["theta"], [post["mean"]["r"], post["mean"]["eta"]], atol=0.01)
assert np.allclose(chain["std"], fit["std"], rtol=0.15) and np.allclose(chain["mean"], fit["theta"], atol=0.01)
assert rec["z_max"] < 3 and corr < -0.5
f, pl, ps = intervals["squeezed, r = 0.05"]
assert f["v_min_ci_fisher"][0] <= v_true <= f["v_min_ci_fisher"][1] and pl["interval"][0] <= v_true <= pl["interval"][1]
assert ps["v_min_ci_95"][0] <= v_true <= ps["v_min_ci_95"][1] and pl["excludes_vacuum"]
f0, pl0, ps0 = intervals["coherent"]
assert not pl0["excludes_vacuum"] and f0["v_min_ci_fisher"][0] <= 0.5 <= f0["v_min_ci_fisher"][1]
assert f0["v_min"] < 0.5 and ps0["v_min_ci_95"][1] < 0.5          # the boundary bias described in the text
for rep in bf.values():
    vals = [rep["log10_bf_quadrature"], rep["log10_bf_laplace"], rep["log10_bf_bic"]]
    assert max(vals) - min(vals) < 0.2
assert bf["squeezed, r = 0.05"]["log10_bf_quadrature"] > 2 and bf["coherent"]["log10_bf_quadrature"] < 0
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `analysis.bayesian_inference` turns any forward model into a grid posterior with marginals and credible intervals;
#   `InverseProblem` gives the MAP point, the Laplace covariance and a Metropolis chain for larger problems.
# - Honest noise is part of the model: for sample variances, use their logarithm, whose error is $\sqrt{2/(n-1)}$.
# - For streaking traces `expdata` has the exact likelihood: Fisher, profile and posterior intervals, and Bayes factors
#   of squeezing against the classical family that agree across three routes under a stated prior. Near the classical
#   boundary an interval of $V_{\min}$ is biased low; the Bayes factor is the test.
# - Next: from files of lab data to a certified claim, with the size of the test measured (7.9).
