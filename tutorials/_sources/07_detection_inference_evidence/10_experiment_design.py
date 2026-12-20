# %% [markdown]
# Before an experiment runs, two numbers decide whether it can succeed: how many shots (or electrons) the claim needs at
# the stated **confidence** (one minus the false-positive rate) and **power** (the probability of certifying when the
# effect is real), and how that cost scales with the apparatus. For a one-sided test of an effect of size $\Delta$
# measured with a per-shot standard deviation $\sigma_1$,
# $$N \approx \left(\frac{(z_{1-\alpha} + z_{1-\beta})\,\sigma_1}{\Delta}\right)^2 ,$$
# and the library computes $\sigma_1$ from the actual estimator. This notebook designs four experiments and confirms
# each design by simulation, because a design formula is an approximation until a simulation agrees with it.
#
# **You will learn**
# - how many electrons per delay a streaking measurement needs to certify squeezing, how that scales with the
#   vacuum-to-width ratio $\rho = \kappa^2/2\sigma_0^2$, and how to confirm the design by the power of the real test;
# - to budget shots from the Fisher information of a measurement plan, and check the Cramer-Rao bound by simulation;
# - how many shots an entanglement witness needs;
# - how sequential tests stop early, and why stopping "when significant" needs anytime-valid inference.
#
# Library modules used: `ultrafastq.expdata` (statistics, inference, plans, anytime), `ultrafastq.quantum_streaking`,
# `ultrafastq.qhhg.entangled_xuv`, `ultrafastq.povm`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import povm
from ultrafastq.expdata import (MeasurementPlan, optional_stopping_report, power_curve, required_electrons,
                                sample_streaking_counts, sequential_test)
from ultrafastq.expdata.anytime import sequential_budget
from ultrafastq.qhhg.entangled_xuv import certification_rate, two_mode_squeezed_covariance, witness_shot_budget
from ultrafastq.quantum_streaking import certification_regime, streaking_trace
from ultrafastq.states import GaussianState
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Electrons per delay to certify squeezing
#
# `expdata.required_electrons` solves the design condition $(\tfrac12 - V_{\min})/\mathrm{SE} \ge z_{0.95} + z_{0.90}$ with
# the standard error of the weighted fit on the exact trace (96 delays over four periods). The cost is set by the
# squeezing and by the regime $\rho = \kappa^2/2\sigma_0^2$, the vacuum kick against the electrons' intrinsic momentum
# width: at fixed $r$ it scales as $(1 + 1/\rho)^2$.

# %%
w = 0.057
tau = np.linspace(0, 4 * 2 * np.pi / w, 96, endpoint=False)
print(f"{'r':>5s} " + " ".join(f"{'rho = ' + format(k**2 / (2 * s), '.2f'):>12s}" for k, s in ((0.08, 2e-4), (0.08, 0.01), (0.02, 0.01))))
design = {}
for r in (0.05, 0.1, 0.2, 0.4):
    row = []
    for kappa, s0 in ((0.08, 2e-4), (0.08, 0.01), (0.02, 0.01)):
        req = required_electrons(r, tau, omega=w, coupling=kappa, sigma0_sq=s0, confidence=0.95, power=0.9)
        design[(r, kappa, s0)] = req["electrons_per_delay"]
        row.append(req["electrons_per_delay"])
    print(f"{r:5.2f} " + " ".join(f"{n:12d}" for n in row))
print("(30 electrons per delay is the floor of the Gaussian standard-error approximation)")

# %% [markdown]
# The measurement this section designs, at the point §2 confirms, as the `streaking_map` view draws it: squeezed
# vacuum with $r = 0.2$ streaking electrons through $\kappa = 0.08$ with $\sigma_0^2 = 0.01$ a.u. ($\rho = 0.32$),
# over two IR periods. The spectrogram's mean stays at $p_0$ (the state has no displacement); the momentum variance
# oscillates at $2\omega$ about the shot noise of coherent light, $\sigma_0^2 + \kappa^2/2$, and twice per period
# dips 8 % below it. That dip, resolved against the sampling error of the per-delay variances, is what costs the 76
# electrons per delay of the table.

# %%
viz.mechanism(GaussianState.squeezed_vacuum(0.2), "streaking_map", omega=w, coupling=0.08, sigma0_sq=0.01)

# %% [markdown]
# What does $\kappa = 0.08$ mean? `certification_regime` translates the coupling into the mode volume of the quantized
# dressing field: a few cubic nanometres, a strongly confined field. In a free-space focus of 1000 µm³ the ratio $\rho$
# collapses and the electron budget explodes, which the function also reports.

# %%
reg = certification_regime(kappa=0.08, sigma0_sq=0.01)
print(f"kappa = 0.08: rho = {reg['vacuum_to_width_ratio']:.2f}, mode volume {reg['mode_volume_nm3']:.1f} nm^3")
print(f"a {reg['reference']['volume_um3']:.0f} um^3 mode: kappa = {reg['reference']['kappa']:.1e}, rho = "
      f"{reg['reference']['vacuum_to_width_ratio']:.1e}, electron budget x{reg['reference']['electron_budget_factor']:.1e}")
print("scope:", reg["scope"])

# %% [markdown]
# ## 2. Confirm the design with the power of the real test
#
# The design uses the asymptotic delta-method error; the size-controlled test of notebook 7.9 (`z_bootstrap`) has a
# slightly larger critical value at small samples, so the formula is a lower bound. `power_curve` simulates 100
# experiments at the designed electron number (and at a third of it) and counts the certifications.

# %%
kappa, s0, r_design = 0.08, 0.01, 0.2
n_design = design[(r_design, kappa, s0)]
alt = streaking_trace(GaussianState.squeezed_vacuum(r_design), tau, omega=w, coupling=kappa, sigma0_sq=s0)
power = {}
for n in (n_design // 3, n_design):
    power[n] = power_curve(alt, n, methods=("z", "z_bootstrap"), n_datasets=100, n_boot=100, rng=np.random.default_rng(1))
    print(f"{n:4d} electrons per delay: power of the z test {power[n]['z']:.2f}, of the size-controlled z_bootstrap "
          f"{power[n]['z_bootstrap']:.2f} (designed for 0.90)")

# %% [markdown]
# ## 3. A Fisher-information budget for any POVM
#
# `expdata.MeasurementPlan` joins a state family, a POVM (notebook 7.1), a number of shots and a parameter. Its Fisher
# information per shot gives the Cramer-Rao bound $1/\sqrt{MF}$, `budget` the shots for a target precision at the stated
# size and power, and `simulate` draws a whole experiment and estimates the parameter. Here: the amplitude
# $\alpha = 0.3$ of a weak coherent field, measured by homodyne at 80 % efficiency ($F = 4\eta$).

# %%
hd = povm.from_homodyne(0.0, np.linspace(-8, 8, 1601), efficiency=0.8)
plan = MeasurementPlan(lambda a: GaussianState.coherent(a), hd, shots=2000, parameter=0.3)
F = plan.fisher()
bud = plan.budget(target_precision=0.01)
sims = np.array([plan.simulate(np.random.default_rng(100 + k)).estimate for k in range(200)])
print(f"Fisher information per shot {F:.4f} (4 eta = 3.2); Cramer-Rao bound for 2000 shots {plan.cramer_rao():.5f}")
print(f"200 simulated experiments: mean estimate {sims.mean():.4f}, spread {sims.std():.5f}")
print(f"shots to resolve 0.01 at size 0.05 and power 0.9: {bud['shots']}")
print("p-value of one experiment, with its assumption class:", plan.simulate(np.random.default_rng(7)).p_value)

# %% [markdown]
# The plan's detector as its card: the homodyne POVM at $\theta = 0$ on 1601 points of the quadrature, with
# efficiency 0.8 (unit mode overlap, no excess noise), and its pre-channel, the loss of 0.8, a Gaussian channel that
# adds the vacuum noise $1 - \eta = 0.2$. The Fisher information $4\eta$ of this section is that loss's.

# %%
viz.draw(hd)

# %% [markdown]
# ## 4. How many shots for an entanglement witness?
#
# The Duan-Simon violation of a two-mode squeezed vacuum ($r = 0.3$, 40 % loss in both arms) is $2 - S = 0.54$.
# `witness_shot_budget` gives the shots per measurement setting that put it $5\sigma$ beyond the bound, from the sampling
# variance $2\sigma^4/(n-1)$ of each sample variance; `certification_rate` simulates experiments of a given size and
# counts how often the estimated sum falls below 2.

# %%
cov = two_mode_squeezed_covariance(0.3, transmission=0.6)
wb = witness_shot_budget(cov, n_sigma=5.0)
print(f"violation {wb['violation']:.3f}; shots per setting for 5 sigma: {wb['shots_per_setting']:.0f} "
      f"(two settings, {wb['total_shots']:.0f} in total)")
shots = np.array([10, 20, 40, 80, 160, 320])
rates = np.array([certification_rate(cov, int(n), n_trials=400, seed=1) for n in shots])
for n, rt in zip(shots, rates):
    print(f"{n:4d} shots per setting: estimated sum below 2 in {rt:.3f} of 400 experiments")

fig, ax = plt.subplots()
ax.semilogx(shots, rates, "o-", label="simulated certification rate")
ax.axvline(wb["shots_per_setting"], color="k", ls=":", label="5-sigma budget")
ax.set(xlabel="shots per setting", ylabel="fraction of experiments below the bound",
       title="Duan-Simon witness, r = 0.3, 40 % loss")
ax.legend()
fig.tight_layout()

# %% [markdown]
# A point estimate below the bound is not yet a certification: the budget asks for the estimate to lie five standard
# errors below 2, where it falls below the bound in essentially every experiment.
#
# ## 5. Sequential tests: stop when the data have decided
#
# Wald's sequential probability-ratio test (`expdata.sequential_test`) accumulates the exact log-likelihood ratio of the
# squeezed alternative ($r = 0.2$) against the vacuum, batch by batch (20 electrons per delay per batch), and stops when
# it crosses $\ln[(1-\beta)/\alpha]$ or $\ln[\beta/(1-\alpha)]$, with $\alpha = 0.05$, $\beta = 0.1$. On average it stops far
# earlier than the fixed design of section 1, at the same error rates.

# %%
null = streaking_trace(GaussianState.vacuum(), tau, omega=w, coupling=kappa, sigma0_sq=s0)
sprt = {}
for name, truth in (("squeezed r = 0.2", alt), ("vacuum", null)):
    out = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        res = sequential_test(lambda k: sample_streaking_counts(truth, 20, rng), alt, null, alpha=0.05, beta=0.1,
                              electrons_per_batch=20, max_batches=50)
        out.append((res["decision"], res["electrons_per_delay"]))
    sprt[name] = out
    dec = [d for d, _ in out]
    print(f"{name:16s}: decisions {dict((k, dec.count(k)) for k in sorted(set(dec)))} in 40 runs, mean "
          f"{np.mean([n for _, n in out]):.0f} electrons per delay (fixed design: {n_design})")

# %% [markdown]
# A fixed-sample test must not be used that way: looking at the data every 10 shots and stopping at the first
# significant result inflates its false-positive rate. Anytime-valid tests (`expdata.anytime`) bet against the null with
# a test martingale, whose crossing of $1/\alpha$ has probability at most $\alpha$ at any stopping time (Ville's
# inequality). `optional_stopping_report` measures both under the null; `sequential_budget` gives the price of that
# validity in expected samples.

# %%
osr = optional_stopping_report(0.0, 1.0, 200, 0.05, 400, np.random.default_rng(5), look_every=10)
print(f"under the null, stopping at the first significant look (every 10 of 200 samples, 400 runs): size of the fixed-n "
      f"z test {osr['naive_size_under_optional_stopping']:.3f}, of the anytime-valid test {osr['anytime_size_under_optional_stopping']:.3f}")
sb = sequential_budget(0.2, 0.05, 0.9)
print(f"effect of 0.2 sigma: the e-process rejects after about {sb['expected_samples_anytime']} samples, the fixed test needs "
      f"{sb['fixed_n_for_power']} planned in advance (price {sb['price_of_anytime_validity']:.2f})")

# %% [markdown]
# ## Checks
#
# The design's scaling with $\rho$, the size-controlled power near the design target and the halved power at a third
# of it, the Fisher information $4\eta$ and the simulated spread at the Cramer-Rao bound, the witness certified at its
# budget, the sequential test's error rates and savings, and the size of the two tests under optional stopping.

# %%
assert design[(0.2, 0.08, 0.01)] < design[(0.1, 0.08, 0.01)] < design[(0.05, 0.08, 0.01)]
assert design[(0.05, 0.02, 0.01)] > 10 * design[(0.05, 0.08, 0.01)]
assert power[n_design]["z_bootstrap"] >= 0.7 and power[n_design]["z"] >= 0.8
assert power[n_design // 3]["z_bootstrap"] < power[n_design]["z_bootstrap"] - 0.2
assert abs(F - 3.2) < 1e-6 and abs(sims.std() / plan.cramer_rao() - 1) < 0.15 and abs(sims.mean() - 0.3) < 0.003
assert rates[-1] >= 0.995 and wb["shots_per_setting"] < 400 and rates[0] < rates[-1]
for name, out in sprt.items():
    wrong = sum(d != ("squeezed" if name.startswith("squeezed") else "classical") for d, _ in out)
    assert wrong <= 4 and np.mean([n for _, n in out]) < n_design
assert osr["naive_size_under_optional_stopping"] > 0.1 and osr["anytime_size_under_optional_stopping"] <= 0.05
assert sb["price_of_anytime_validity"] > 1
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `required_electrons` designs a streaking certification at a stated confidence and power; the cost grows as
#   $(1 + 1/\rho)^2$, and `power_curve` confirms (and slightly corrects) the design with the real, size-controlled test.
# - `MeasurementPlan` budgets any POVM from its Fisher information; the simulated estimator reaches the Cramer-Rao bound.
# - `witness_shot_budget` and `certification_rate` size an entanglement witness.
# - Sequential tests stop early at the same error rates; stopping a fixed-sample test at will is invalid, and the
#   anytime-valid e-process is the remedy.
# - Next: the uncertainty budget of a result, its propagation, and emulators of expensive models (7.11).
