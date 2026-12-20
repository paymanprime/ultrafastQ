# %% [markdown]
# A result of the library, or of a measurement analysed with it, is a value with a **budget**: named contributions of
# different kinds, which `ultrafastq.uq` keeps apart because they mean different things.
#
# | Kind | What it is | Combined? |
# |---|---|---|
# | `statistical` | sampling noise (shots, Monte Carlo, bootstrap) | in quadrature (or linearly, worst case) |
# | `numerical` | grids, steps, truncations, with a convergence certificate | in quadrature with the above |
# | `model` | a choice between models | never: reported as a range |
# | `definition` | a measure or threshold chosen by convention | never: reported as a range |
#
# Propagation is explicit (`propagate_linear`, `propagate_sampling`), so correlations are never dropped silently, and a
# number whose convergence was not certified is refused where a manuscript would quote it. When the model is
# expensive, **emulators** stand in for it: polynomial chaos (with Sobol sensitivity indices in closed form), Gaussian
# processes (Bayesian quadrature of averages, with a calibrated error), and co-kriging, which corrects a cheap model with
# a few expensive runs.
#
# **You will learn**
# - to build a budget, certify a numerical parameter, print a budget table and see the guard on uncertified values;
# - why linear propagation fails for a strongly nonlinear quantity (the squeezing *generated* behind a loss, inferred from
#   the squeezing *measured*) and what sampling gives instead;
# - to rank the calibrations of a homodyne detector by their Sobol indices;
# - to emulate an average with a certificate over design sizes, and to co-krige a cheap and an expensive click model.
#
# Library modules used: `ultrafastq.uq`, `ultrafastq.povm`, `ultrafastq.applications`, `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import povm, provenance
from ultrafastq.applications.pulsed_squeezed_microscopy import efficiency_band, generated_from_measured, inferred_efficiency
from ultrafastq.states import GaussianState
from ultrafastq.uq import (Budget, CoKriging, Contribution, GaussianProcess, Input, PolynomialChaos, UncertainValue,
                           UncertifiedValueError, budget_table, converge, emulated_average, latin_hypercube,
                           propagate_linear, propagate_sampling, require_certified)
from ultrafastq.uq.emulators import ISHIGAMI_SOBOL, ishigami, saltelli_sobol
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. A budget with a convergence certificate
#
# The measured squeezing of a source ($r = 1$, 8.7 dB) behind a detector of efficiency 0.9, mode overlap 0.95 and
# electronic noise 0.05 is computed by integrating the homodyne POVM's distribution on a grid. `uq.converge` refines the
# grid until two successive values agree within the tolerance and returns the value with its **certificate**. The
# budget then collects:
# - a statistical error, that of the fit of the trace;
# - the numerical error of the grid;
# - a detector error, the calibration of the electronic noise (propagated through the closed form);
# - a definition range, the shot-noise level taken from a measured vacuum trace or from the electronics-corrected one.
#
# The statistical, numerical and detector errors combine. The definition range stays apart.

# %%
src = GaussianState.squeezed_vacuum(1.0)


def measured_db(n_grid, eps=0.05):
    x = np.linspace(-6, 6, int(n_grid))
    p = povm.from_homodyne(0.0, x, efficiency=0.9, mode_overlap=0.95, excess_noise=eps).probability(src)
    return 10 * np.log10(np.trapezoid(x**2 * p, x) / 0.5)


value, cert = converge(measured_db, "grid points", [11, 16, 21, 31, 41, 61, 81], tolerance=1e-6)
print(f"value {value:.5f} dB; certificate: {cert.parameter} {list(cert.schedule)}, converged {cert.converged}, "
      f"last change {cert.last_change:.1e} (tolerance {cert.tolerance})")
d_eps = (measured_db(161, 0.07) - measured_db(161, 0.03)) / 0.04            # sensitivity to the electronic noise
budget = Budget((Contribution.symmetric("fit of the trace", "statistical", 0.08),
                 Contribution.symmetric("grid", "numerical", cert.last_change),
                 Contribution.symmetric("electronic noise 0.05 +- 0.02", "detector", abs(d_eps) * 0.02),
                 Contribution("shot-noise reference: measured or corrected", "definition", 0.0, 0.25)))
level = UncertainValue(value, budget, (cert,), "measured squeezing (dB)")
print(level, "| combined (quadrature):", np.round(level.budget.total(), 4), "| linear:", np.round(level.budget.total("linear"), 4))
print("dominant:", level.budget.dominant().name, "| ranges kept apart:", level.budget.ranges())
print(budget_table([("measured squeezing (dB)", level)]))

# %% [markdown]
# The detector of this budget as its card, on the grid at which the certificate converged (41 points of $[-6, 6]$):
# the homodyne POVM at $\theta = 0$ with efficiency 0.9, mode overlap 0.95 and electronic noise 0.05 (in vacuum
# units), and its two pre-channels as cards under it: the loss $\eta\xi^2$ = 0.812, in which the mode mismatch acts,
# and the added electronic noise.

# %%
hd = povm.from_homodyne(0.0, np.linspace(-6, 6, int(cert.schedule[-1])), efficiency=0.9, mode_overlap=0.95,
                       excess_noise=0.05)
viz.draw(hd)

# %% [markdown]
# A number without a converged certificate is refused where a quoted result is generated: `require_certified` raises,
# or relabels the value as unconverged.

# %%
v2, cert2 = converge(measured_db, "grid points", [11, 21], tolerance=1e-6)
rough = UncertainValue(v2, Budget(), (cert2,), "on a rough grid")
try:
    require_certified(rough)
except UncertifiedValueError as err:
    print("refused:", err)
print("relabelled:", require_certified(rough, strict=False).label)

# %% [markdown]
# ## 2. Linear propagation fails when the function bends: inferred generated squeezing
#
# Terrasson, Madsen, Grim and Bowen (arXiv:2601.15565, a preprint) measured 3.6 dB of vacuum squeezing behind an overall
# efficiency $\eta \approx 0.58$ and inferred about 15.4 dB generated in the waveguide. Inverting
# $V_{\rm meas} = \eta V_{\rm gen} + 1 - \eta$ diverges as $\eta \to 1 - V_{\rm meas}$, so an efficiency known to
# $\pm 0.015$ (a range) gives a strongly asymmetric band. Linear propagation replaces the curve by its tangent and
# reports a symmetric error; sampling the range follows the curve.

# %%
entry = provenance.PREPRINTS["2601.15565"]
print(f"model from: {entry['authors']}, '{entry['title']}' ({entry['year']}), status: {entry['status']}")
eta0 = inferred_efficiency(3.6, 15.4)
band = efficiency_band(3.6, 15.4, 0.015)
f_gen = lambda e: generated_from_measured(3.6, float(np.atleast_1d(e)[0]))           # noqa: E731
lin = propagate_linear(f_gen, [eta0], [[(0.015 / np.sqrt(3)) ** 2]], name="efficiency (uniform +-0.015)")
smp = propagate_sampling(f_gen, lambda g: g.uniform(eta0 - 0.015, eta0 + 0.015), n=4000, rng=np.random.default_rng(1),
                         name="efficiency (uniform +-0.015)")
smp95 = propagate_sampling(f_gen, lambda g: g.uniform(eta0 - 0.015, eta0 + 0.015), n=4000, rng=np.random.default_rng(1),
                           coverage=0.95, name="efficiency (uniform +-0.015)")
lo_s, hi_s = smp.budget.contributions[0].low, smp.budget.contributions[0].high
lo95, hi95 = smp95.budget.contributions[0].low, smp95.budget.contributions[0].high
print(f"efficiency implied by the two levels: {eta0:.4f}")
print(f"range of eta +-0.015: generated squeezing {band['least_db']:.1f} to {band['most_db']:.1f} dB")
print(f"linear propagation: {lin.value:.2f} +- {lin.error:.2f} dB (symmetric)")
print(f"sampling: mean {smp.value:.2f} dB, 68 % interval -{lo_s:.2f}/+{hi_s:.2f} dB, 95 % interval -{lo95:.2f}/+{hi95:.2f} dB")

etas = np.linspace(eta0 - 0.02, eta0 + 0.02, 200)
fig, ax = plt.subplots()
ax.plot(etas, [f_gen(e) for e in etas], label="generated from 3.6 dB measured")
ax.axvspan(eta0 - 0.015, eta0 + 0.015, color="C1", alpha=0.15, label=r"$\eta$ range $\pm$0.015")
slope = (f_gen(eta0 + 1e-5) - f_gen(eta0 - 1e-5)) / 2e-5
ax.plot(etas, f_gen(eta0) + slope * (etas - eta0), "k:", label="tangent (linear propagation)")
ax.set(xlabel=r"overall efficiency $\eta$", ylabel="generated squeezing (dB)", ylim=(8, 30),
       title="Inferred generated squeezing (Terrasson et al., preprint)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 3. Which calibration matters? Sobol indices by polynomial chaos
#
# A polynomial chaos expansion $f(x) \approx \sum_\alpha c_\alpha \Psi_\alpha(x)$ in polynomials orthonormal under the inputs'
# distributions gives the mean ($c_0$), the variance ($\sum c_\alpha^2$) and the Sobol indices, the shares of the
# variance due to each input alone (first order) or with any others (total), in closed form. First the Ishigami
# function, whose indices are known exactly, then the measured squeezing of section 1 with four uncertain inputs: the
# source's $r = 1.0 \pm 0.03$, the efficiency in $[0.85, 0.95]$, the mode overlap in $[0.90, 1.0]$ and the electronic
# noise in $[0, 0.1]$. A Monte Carlo (Saltelli) estimate with $n(d+2)$ evaluations is the check.

# %%
ins_ish = [Input("uniform", -np.pi, np.pi, f"x{i + 1}") for i in range(3)]
X = latin_hypercube(ins_ish, 400, np.random.default_rng(0))
pc_ish = PolynomialChaos(ins_ish, 8).fit(X, ishigami(X))
print(f"Ishigami: {pc_ish.alphas.shape[0]} terms; mean {pc_ish.mean:.4f} (exact {ISHIGAMI_SOBOL['mean']}), "
      f"variance {pc_ish.variance:.3f} (exact {ISHIGAMI_SOBOL['variance']:.3f})")
print("  first-order", np.round(pc_ish.sobol()["first"], 3), "exact", np.round(ISHIGAMI_SOBOL["first"], 3))
print("  total      ", np.round(pc_ish.sobol()["total"], 3), "exact", np.round(ISHIGAMI_SOBOL["total"], 3))


def chain_db(X):
    X = np.atleast_2d(X)
    r, eta, xi, eps = X.T
    e2 = eta * xi**2
    return 10 * np.log10(e2 * np.exp(-2 * r) + (1 - e2) + eps)


ins_det = [Input("normal", 1.0, 0.03, "source r"), Input("uniform", 0.85, 0.95, "efficiency"),
           Input("uniform", 0.90, 1.0, "mode overlap"), Input("uniform", 0.0, 0.1, "electronic noise")]
Xd = latin_hypercube(ins_det, 200, np.random.default_rng(1))
pc_det = PolynomialChaos(ins_det, 3).fit(Xd, chain_db(Xd))
sob = pc_det.sobol()
mc = saltelli_sobol(chain_db, ins_det, 20000, np.random.default_rng(2))
print(f"\nmeasured squeezing: mean {pc_det.mean:.3f} dB, standard deviation {np.sqrt(pc_det.variance):.3f} dB, "
      f"leave-one-out error {pc_det.loo_relative:.1e} of the spread")
for i, inp in enumerate(ins_det):
    print(f"  {inp.name:16s} first {sob['first'][i]:.3f} (Monte Carlo {mc['first'][i]:.3f})   total {sob['total'][i]:.3f} "
          f"(Monte Carlo {mc['total'][i]:.3f})")

# %% [markdown]
# The mode overlap dominates, then the electronic noise; the efficiency follows and the source's own spread hardly
# matters. The indices sum to almost one: the inputs act nearly additively.
#
# ## 4. An emulated average with a certificate
#
# `emulated_average` fits an emulator on Latin-hypercube designs of growing size and returns the average over the inputs'
# distribution as an `UncertainValue`, with the emulator's error as a numerical contribution and a certificate over the
# design sizes. Here the click probability of thermal light, $1 - 1/(1 + \eta\bar n)$, averaged over an efficiency
# uniform in $[0.5, 0.9]$ and a log-normal mean photon number (the log of $\bar n$ normal around $\ln 0.5$, width 0.5),
# by a Gaussian process and by polynomial chaos; the exact average comes from a tensor Gauss quadrature.

# %%
ins_avg = [Input("uniform", 0.5, 0.9, "efficiency"), Input("normal", np.log(0.5), 0.5, "ln nbar")]


def click_thermal(X):
    X = np.atleast_2d(X)
    return 1 - 1 / (1 + X[:, 0] * np.exp(X[:, 1]))


xq, wq = ins_avg[0].quadrature(40)
yq, vq = ins_avg[1].quadrature(40)
exact_avg = float(np.sum(np.outer(wq, vq) * click_thermal(np.array([[a, b] for a in xq for b in yq])).reshape(40, 40)))
averages = {}
for method in ("gp", "pce"):
    av, det = emulated_average(click_thermal, ins_avg, designs=(8, 16, 32), method=method, seed=1, tolerance=0.005)
    averages[method] = av
    print(f"{method:3s}: {av} (exact {exact_avg:.5f}); certificate over designs {list(av.certificates[0].schedule)}: "
          f"values {np.round(av.certificates[0].observable, 5).tolist()}, converged {av.certificates[0].converged}")

# %% [markdown]
# ## 5. Co-kriging: a cheap model corrected by a few expensive runs
#
# Co-kriging (Kennedy and O'Hagan 2000) models the expensive level as $f_{\rm hi}(x) = \rho f_{\rm lo}(x) + \delta(x)$,
# with independent Gaussian processes for the cheap level and the discrepancy. The cheap model here is the click
# probability of Poisson light, $1 - e^{-\mu}$, known at 25 points; the expensive one is that of thermal light,
# $1 - 1/(1 + \mu)$, "run" at only 4 points of $\mu \in [0, 4]$. Both are closed forms, so the truth is known everywhere.

# %%
ins_ck = [Input("uniform", 0.0, 4.0, "mu")]
p_hi = lambda X: 1 - 1 / (1 + np.atleast_2d(X)[:, 0])         # noqa: E731
p_lo = lambda X: 1 - np.exp(-np.atleast_2d(X)[:, 0])          # noqa: E731
X_hi, X_lo = np.linspace(0, 4, 4)[:, None], np.linspace(0, 4, 25)[:, None]
ck = CoKriging(ins_ck, seed=0).fit(X_lo, p_lo(X_lo), X_hi, p_hi(X_hi))
gp_hi = GaussianProcess(ins_ck, seed=0).fit(X_hi, p_hi(X_hi))
mu = np.linspace(0, 4, 201)[:, None]
m_ck, s_ck = ck.predict(mu, return_std=True)
m_gp = gp_hi.predict(mu)
nodes, weights = ins_ck[0].quadrature(40)
avg_ck, avg_ck_err = ck.integral(nodes[:, None], weights)
avg_exact = float(weights @ p_hi(nodes[:, None]))
print(f"rho = {ck.rho:.3f}; largest error: co-kriging {np.abs(m_ck - p_hi(mu)).max():.4f}, "
      f"GP on the 4 expensive points alone {np.abs(m_gp - p_hi(mu)).max():.4f}")
print(f"average over mu: co-kriging {avg_ck:.5f} +- {avg_ck_err:.5f}, exact {avg_exact:.5f} "
      f"(pull {(avg_ck - avg_exact) / avg_ck_err:+.2f})")

fig, ax = plt.subplots()
ax.plot(mu, p_hi(mu), "k-", lw=1, label="expensive model (thermal)")
ax.plot(mu, p_lo(mu), "k:", lw=1, label="cheap model (Poisson)")
ax.plot(mu, m_gp, "C1--", label="GP on 4 expensive runs")
ax.plot(mu, m_ck, "C0", label="co-kriging")
ax.fill_between(mu[:, 0], m_ck - 2 * s_ck, m_ck + 2 * s_ck, color="C0", alpha=0.2)
ax.plot(X_hi, p_hi(X_hi), "ko", label="expensive runs")
ax.set(xlabel=r"mean photon number $\mu$", ylabel="click probability", title="Co-kriging a click model")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The certificate converged and the budget combines the statistical, numerical and detector contributions, keeping the
# definition range apart; the uncertified value is refused; the sampled interval is asymmetric and inside the efficiency
# band while the linear one is symmetric; the Ishigami indices within 0.02 of their closed forms and the detector
# indices consistent between polynomial chaos and Monte Carlo; the emulated averages within their stated errors of the
# exact one; co-kriging far better than the GP alone and its average within two of its standard deviations.

# %%
assert cert.converged and abs(level.error - np.hypot(np.hypot(0.08, cert.last_change), abs(d_eps) * 0.02)) < 1e-12
assert "shot-noise reference: measured or corrected" in level.budget.ranges() and level.certified
try:
    require_certified(rough)
    refused = False
except UncertifiedValueError:
    refused = True
assert refused and not cert2.converged
assert hi95 > 2 * lo95 and hi_s > lo_s and band["least_db"] < smp.value < band["most_db"] and abs(lin.value - 15.4) < 0.05
assert np.allclose(pc_ish.sobol()["first"], ISHIGAMI_SOBOL["first"], atol=0.02)
assert np.allclose(pc_ish.sobol()["total"], ISHIGAMI_SOBOL["total"], atol=0.02)
assert np.argmax(sob["total"]) == 2 and np.allclose(sob["total"], mc["total"], atol=0.05)
for av in averages.values():
    assert abs(av.value - exact_avg) <= av.error + 1e-4 and av.certified
assert np.abs(m_ck - p_hi(mu)).max() < 0.5 * np.abs(m_gp - p_hi(mu)).max() and abs(avg_ck - avg_exact) < 2 * avg_ck_err
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `uq.Contribution`, `Budget` and `UncertainValue` keep statistical, numerical and detector errors (combined) apart
#   from model and definition ranges (never combined); `converge` certifies a numerical parameter and
#   `require_certified` refuses what is not certified.
# - `propagate_linear` is exact for linear functions only; `propagate_sampling` follows a bending function and gives
#   asymmetric intervals, as for the squeezing inferred behind a loss.
# - `PolynomialChaos` gives Sobol indices in closed form: for a homodyne detector the mode overlap is the calibration that
#   matters most. `emulated_average` returns certified averages; `CoKriging` lets a few expensive runs correct a cheap model.
#   Its stated error takes $\rho$ and the discrepancy's kernel as known: when the expensive runs do not resolve the
#   discrepancy it is too small (record `emulators`: six TDSE points on an ADK trend lie 3.3 standard deviations from
#   the direct average, a limit of validity), so check it on more expensive points before relying on it.
# - Next: what detection buys, in metrology and sensing (7.12).
