# %% [markdown]
# Most strong-field observables under a quantum driver are computed in the **intensity ensemble**: the medium's
# response $S(I)$ is computed at fixed intensities and averaged over the driver's intensity law,
# $\langle S\rangle = \int dI\,P(I)\,S(I)$ (Gorlach et al., Nat. Phys. 2023; Even Tzur et al., Nat. Photon. 17, 501
# (2023)). For BSV this average is dominated by a heavy tail: a single mode has the $\chi^2_1$ law, and a response that
# grows like $I^8$ takes almost all of its average from shots ten or more times brighter than the mean. This notebook
# is about doing that average right: where to put the intensity nodes, what error the classical-field picture itself
# makes, how to estimate tail-dominated moments with honest error bars, how the tail depends on the source, and when
# the library refuses to average at all.
#
# **You will learn**
# - the gamma laws of BSV drivers and how unequal Schmidt weights and pump depletion reshape the tail at equal $g^{(2)}$;
# - CDF-midpoint nodes against Gauss-Laguerre nodes (`ensembles.gauss_gamma_nodes`), exact for polynomial responses;
# - the node error against the model error of the classical-field picture (`experiment.ensemble_node_statistics_error`);
# - variance-reduction designs for a tail moment, and which of them give error bars you can trust;
# - the refusal of a power-law driver whose mean does not exist (Manceau et al., Phys. Rev. Lett. 123, 123606 (2019)).
#
# Library modules used: `ultrafastq.drivers`, `ultrafastq.ensembles`, `ultrafastq.experiment`, `ultrafastq.states`,
# `ultrafastq.bsv_source`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from math import gamma as gamma_fn
from scipy.integrate import quad
from scipy.special import gammaincc
from scipy.stats import norm
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")


def gamma_moment(p, shape):
    """<I^p> of the gamma law of the given shape and unit mean."""
    return gamma_fn(shape + p) / gamma_fn(shape) / shape**p

# %% [markdown]
# ## 1. Intensity laws and their tails
#
# $M$ equal degenerate BSV modes give a gamma law of shape $k = M/2$ (unit mean): $P(I) \propto I^{k-1}e^{-kI}$. The
# $n$-th moment is $\Gamma(k+n)/[\Gamma(k)k^n]$, which for one mode is $(2n-1)!!$: an eight-photon process driven by
# single-mode BSV is $15!! \approx 2\times10^6$ times stronger than under a coherent drive of the same mean
# intensity. The `intensity_law` view draws these laws for one, two, four and sixteen modes; its badge reads
# "caution" because a gamma law is the bright limit of BSV's photon-number law, which adds $1/\bar n$ to $g^{(2)}$
# (§3 weighs that term).

# %%
viz.mechanism(name="intensity_law", modes=(1, 2, 4, 16))

# %% [markdown]
# One mode puts two thirds of its shots below the mean and the rest far above it; sixteen modes narrow towards the
# coherent line at $\langle I\rangle$. A response that grows like $I^8$ sees only the tail, which a density hides
# and a survival function shows: the left panel below draws $P(\text{shot} > I)$ of these laws on a logarithmic axis
# (`BSVDriver(M)` tabulates them for the ensemble on a grid up to 12 times the mean, 30 for one mode). The source
# fixes more than $g^{(2)}$, though. `bsv_source.statistics.intensity_samples` draws the law of geometric Schmidt
# weights, a weighted $\chi^2$ sum, and `saturate` models pump depletion, which compresses the brightest shots; at
# equal $g^{(2)}$ these laws have different tails.

# %%
from ultrafastq.bsv_source import g2_of, intensity_samples, saturate, saturation_scale_for_g2
from ultrafastq.drivers import BSVDriver
from ultrafastq.states import intensity_correlation_orders

print(f"{'M':>3s} " + " ".join(f"{'g' + str(n):>12s}" for n in (2, 4, 8)) + f" {'P(I > 10<I>)':>14s}")
x = np.linspace(0, 12, 601)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for M in (1, 2, 4, 16):
    k = M / 2                                            # gamma shape of M degenerate modes, unit mean
    axes[0].plot(x, gammaincc(k, k * x), label=f"BSVDriver({M}): shape {k:g}")
    g = intensity_correlation_orders([2, 4, 8], n_modes=M)
    print(f"{M:3d} " + " ".join(f"{v:12.4g}" for v in g) + f" {gammaincc(k, 10 * k):14.2e}")
axes[0].set(yscale="log", xlim=(0, 12), ylim=(1e-8, 1), xlabel=r"$I/\langle I\rangle$", ylabel="P(shot > I)",
            title="equal modes: gamma laws")
axes[0].legend(fontsize=8)

equal = intensity_samples(1.0, k_eff=2.0, weights="equal", n=200000)
geometric = intensity_samples(1.0, k_eff=2.0, weights="geometric", n=200000, seed=3)
single = intensity_samples(1.0, k_eff=1.0, weights="equal", n=200000)
i_s = saturation_scale_for_g2(2.5, single)
depleted = saturate(single, i_s)
laws = {"two equal modes": equal, "geometric weights, K_eff = 2": geometric,
        "one mode, depleted to g2 = 2.5": depleted, "one mode": single}
print(f"\n{'law':32s} {'<I>':>6s} {'g2':>6s} {'g4':>7s} {'P(I > 6<I>)':>12s}")
tail = {}
for name, X in laws.items():
    tail[name] = (X.mean(), g2_of(X), np.mean(X**4) / X.mean() ** 4, np.mean(X > 6))
    print(f"{name:32s} {tail[name][0]:6.3f} {tail[name][1]:6.3f} {tail[name][2]:7.2f} {tail[name][3]:12.2e}")
    xs = np.sort(X)
    axes[1].plot(xs[::50], 1 - np.arange(xs.size)[::50] / xs.size, label=name)
axes[1].set(yscale="log", xlim=(0, 12), ylim=(1e-5, 1), xlabel=r"$I/\langle I\rangle$", ylabel="P(shot > I)",
            title=r"equal $g^{(2)}$, different tails")
axes[1].legend(fontsize=8)
fig.tight_layout()
print(f"depletion scale I_s = {i_s:.3f} <I> brings g2 from {g2_of(single):.3f} to {g2_of(depleted):.3f}")

# %% [markdown]
# Geometric Schmidt weights keep $g^{(2)} = 2$ but carry about 50 % more shots above six times the mean than two equal
# modes, and a fourth moment about 20 % larger: the dominant mode carries the tail. Depletion does the opposite: it removes the
# brightest shots. A response dominated by the tail therefore needs the source's actual mode content, not only its
# $g^{(2)}$ ([1.4](04_g2_conventions.ipynb) and [1.12](12_source_engineering.ipynb)).
#
# ## 2. Where to put the intensity nodes
#
# The ensemble average is a one-dimensional integral over the law. Two node schemes of `ultrafastq.ensembles`:
#
# - `stratified_nodes(grid, density, n)`: the midpoints of $n$ equal-probability strata of the CDF, equal weights.
#   Robust for any law and any response, but the highest node sits at the $1 - 1/2n$ quantile, so the tail beyond it
#   is lost: the error of a high moment falls only as $n$ grows large.
# - `gauss_gamma_nodes(shape, mean, n)`: Gauss-generalized-Laguerre nodes of the gamma law, built by Golub-Welsch on the
#   normalized weight. They reach far into the tail with tiny weights and are exact for polynomial responses of degree
#   below $2n$.
#
# The test responses are the moments $\langle I^p\rangle$ and a steep, saturating response
# $S(I) = 1 - \exp[-(I/3)^4]$ (an ionization-like probability), whose exact average is a one-dimensional integral
# computed here with `scipy.integrate.quad`.

# %%
from ultrafastq.ensembles import gauss_gamma_nodes, stratified_nodes
from ultrafastq.states import intensity_distribution


def response(I):
    return 1.0 - np.exp(-((np.asarray(I) / 3.0) ** 4))


exact_sat = quad(lambda u: response(u * u) * 2 * norm.pdf(u), 0, np.inf, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
I_grid, P_grid = intensity_distribution("bsv", 1.0, n_modes=1, n_points=20000)
counts = (4, 8, 16, 32, 64, 128)
err = {("strata", "I^4"): [], ("gauss", "I^4"): [], ("strata", "S"): [], ("gauss", "S"): []}
print(f"{'nodes':>5s} {'strata <I^4>':>13s} {'gauss <I^4>':>12s} {'strata <S>':>11s} {'gauss <S>':>10s}   "
      f"(relative errors; exact <I^4> = 105, <S> = {exact_sat:.6f})")
for n in counts:
    for scheme, ens in (("strata", stratified_nodes(I_grid, P_grid, n, key="intensity")),
                        ("gauss", gauss_gamma_nodes(0.5, 1.0, n))):
        nodes = np.array([m["intensity"] for m in ens.members])
        err[(scheme, "I^4")].append(abs(np.sum(ens.weights * nodes**4) / gamma_moment(4, 0.5) - 1))
        err[(scheme, "S")].append(abs(ens.average(lambda m: response(m["intensity"])) / exact_sat - 1))
    print(f"{n:5d} {err[('strata', 'I^4')][-1]:13.2e} {err[('gauss', 'I^4')][-1]:12.2e} "
          f"{err[('strata', 'S')][-1]:11.2e} {err[('gauss', 'S')][-1]:10.2e}")
gn8 = gauss_gamma_nodes(0.5, 1.0, 8)
print("8 Gauss-Laguerre nodes (I/<I>):", np.round([m["intensity"] for m in gn8.members], 3))
print("validity report of the node ensemble:", gn8.validity())

fig, ax = plt.subplots()
for (scheme, obs), e in err.items():
    ax.plot(counts, np.maximum(e, 1e-16), "o-" if scheme == "gauss" else "s--",
            label=f"{'Gauss-Laguerre' if scheme == 'gauss' else 'CDF strata'}, " + (r"$\langle I^4\rangle$"
                                                                               if obs == "I^4" else r"$\langle S\rangle$"))
ax.set(xscale="log", yscale="log", xlabel="number of nodes", ylabel="relative error",
       title="single-mode BSV: node schemes")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The CDF strata still miss 39 % of $\langle I^4\rangle$ with 64 nodes, and their error on the saturating response
# stops at $10^{-4}$, the resolution of the tabulated CDF. Gauss-Laguerre nodes give $\langle I^4\rangle$ exactly
# from three nodes on and the saturating response to $10^{-7}$ with 128. `experiment.set_node_scheme("gauss")`
# switches the intensity ensemble of `run_experiment` to these nodes for gamma-law drivers
# ([2.1](../02_quantum_hhg/01_quantum_driven_spectra.ipynb) runs harmonic spectra on it). The default stays the CDF
# strata; the docstring of `set_node_scheme` states their slow convergence for tail-dominated moments, and the
# certificates of the question layer repeat an answer with twice the nodes to catch it.
#
# The nodes show why. Drawn from the two eight-node ensembles by the `intensity_ensemble` view, with each ensemble's
# own weighted mean intensity marked (`Ensemble.validity()`), the Gauss-Laguerre weights fall over nine decades to a
# node at 44 times the mean, while the eight equal strata end at 3.5 times the mean and carry only 92 % of it.

# %%
display(viz.draw(gn8), viz.draw(stratified_nodes(I_grid, P_grid, 8, key="intensity")))

# %% [markdown]
# ## 3. Node error against model error
#
# The intensity ensemble treats each shot as a classical field. For a degenerate BSV driver that is a model: the
# exact normally ordered $g^{(2)} = 1 + 2/M + 1/\bar n$ has a $1/\bar n$ term the classical gamma law lacks. For
# thermal light and one arm of a twin beam (P-representable states) the classical picture is exact.
# `experiment.ensemble_node_statistics_error` puts the two errors side by side: the $g^{(2)}$ of the nodes of both
# schemes, and the relative model error at several photon numbers.

# %%
from ultrafastq.experiment import ensemble_node_statistics_error

report = ensemble_node_statistics_error(BSVDriver(1), n_samples_list=(8, 32, 128), nbar_list=(10.0, 1e4, 1e12))
print(f"classical g2 = {report['g2_classical']}, gamma shape {report['gamma_shape']}")
for row in report["rows"]:
    print(f"  {row['n_samples']:4d} nodes: stratified g2 = {row['g2_stratified']:.4f} "
          f"({row['residual_stratified']:+.2e}),  Gauss g2 = {row['g2_gauss']:.12f}")
for m in report["model_error"]:
    print(f"  nbar = {m['nbar']:7.0e}: exact quantum g2 = {m['g2_exact_quantum']:.12f}, "
          f"relative model error {m['relative_model_error']:.1e}")
arm = ensemble_node_statistics_error(BSVDriver(2, statistics="twin_beam"), n_samples_list=(8,), nbar_list=(10.0,))
print(f"one arm of a two-mode twin beam: model error {arm['model_error'][0]['relative_model_error']:.1e} (exact)")

# %% [markdown]
# For HHG-grade BSV ($\bar n \sim 10^{12}$) the model error is $10^{-13}$: the node scheme, not the classical picture,
# limits the accuracy.
#
# ## 4. Monte Carlo estimates of a tail moment, with honest error bars
#
# When the response is not a cheap function of $I$ (each node a full strong-field simulation), the shots are drawn
# rather than integrated by nodes. `sample_drive` offers designs on the radial (energy) variable; `estimate` returns the
# weighted mean and its standard error. The test is $\langle X^4\rangle = 105$ of single-mode BSV from 400 draws,
# repeated with 40 seeds: an honest error bar contains the exact value in about 95 % of the runs at two standard errors.

# %%
from ultrafastq.drivers import estimate, sample_drive

designs = {"plain": {}, "stratified": {}, "importance": {"kappa": 3.0}, "log-strata": {}}
mc = {}
for method, kw in designs.items():
    vals, ses = [], []
    for k in range(40):
        s = sample_drive(BSVDriver(1), "temporal-mode", 400, method=method, rng=100 + k, **kw)
        e = estimate(s, s.intensities**4)
        vals.append(e.value)
        ses.append(e.standard_error)
    vals, ses = np.array(vals), np.array(ses)
    mc[method] = (vals, ses)
    print(f"{method:11s}: mean of 40 runs {vals.mean():7.2f}, spread {vals.std():6.2f}, median standard error "
          f"{np.median(ses):6.2f}, within 2 SE: {np.mean(np.abs(vals - 105) < 2 * ses):.0%}")

fig, ax = plt.subplots()
for j, (method, (vals, ses)) in enumerate(mc.items()):
    ax.errorbar(j + np.linspace(-0.3, 0.3, vals.size), vals, yerr=ses, fmt=".", ms=3, lw=0.6)
ax.axhline(105, color="k", ls=":", label="exact 105")
ax.set(xticks=range(len(mc)), xticklabels=list(mc), ylabel=r"estimate of $\langle X^4\rangle$", ylim=(0, 250),
       title="40 runs of 400 draws, single-mode BSV")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Plain draws and equal-probability strata leave the tail to a handful of draws: their estimates scatter by 40 % and
# their error bars are too small in most runs, with nothing in the draws to show it. Log-strata, uniform in the
# logarithm of the energy, put as many strata into each decade of the tail as into the bulk: the spread falls
# 35-fold and the error bars cover the exact value at the nominal rate. Importance draws from a wider law sit in
# between.
#
# The last log-strata run, drawn by the `drive_samples` view with the driver it came from: its 400 draws reach
# $|\alpha|^2 \approx 55$, fifty-five times the mean, each with the small weight its stratum's probability gives it,
# and the weighted intensities return the law's mean; the badge reads "? no validity statement" because
# `sample_drive` states none for its draws.

# %%
viz.draw(s, setup=BSVDriver(1))

# %% [markdown]
# ## 5. A law without moments is refused
#
# When BSV pumps a further nonlinearity (supercontinuum generation), the output photon number follows a power law
# $P(N) \propto N^{-\beta}$; Manceau et al. measured $\beta = 1.31$. A moment of order $m$ exists only for
# $\beta > m + 1$, so here not even the mean exists: any finite average comes from the truncation and grows with the
# sample. `HeavyTailDriver` flags this (`moments_finite`), and the samplers and node schemes refuse it; the
# `bsv_source.heavy_tail` tools quantify the law instead: the existence of its moments, the drift of sample means,
# and the Hill estimator of the exponent.

# %%
from ultrafastq.bsv_source import (empirical_mean_instability, fit_tail_exponent, moment_existence,
                                   sample_pareto_photons)
from ultrafastq.drivers import HeavyTailDriver

heavy = HeavyTailDriver(exponent=1.31)
print(f"{heavy.name}: moments_finite = {heavy.moments_finite};  {moment_existence(1.31, 1)['reason']}")
for call, label in ((lambda: sample_drive(heavy, "temporal-mode", 100), "sample_drive"),
                    (lambda: ensemble_node_statistics_error(heavy), "intensity nodes")):
    try:
        call()
    except ValueError as exc:
        print(f"{label} refused: {str(exc)[:150]}...")

rng = np.random.default_rng(1)
hill = fit_tail_exponent(sample_pareto_photons(1.31, 1.0, 1e14, 200000, rng))
print(f"Hill estimate from 2e5 draws: beta = {hill['exponent']:.4f} +- {hill['tail_index_stderr']:.4f};  "
      f"mean exists: {hill['mean_exists']}")
unstable = empirical_mean_instability(1.31, (10**3, 10**4, 10**5), n_repeats=12, rng=rng)
stable = empirical_mean_instability(4.0, (10**3, 10**4, 10**5), n_repeats=12, rng=rng)
print(f"median sample mean from 1e3 to 1e5 draws grows x{unstable['growth']:.1f} at beta = 1.31 "
      f"and x{stable['growth']:.3f} at beta = 4")
finite = HeavyTailDriver(exponent=4.0)
s_ok = sample_drive(finite, "temporal-mode", 2000, method="log-strata", rng=5)
print(f"{finite.name}: moments_finite = {finite.moments_finite}; log-strata draws accepted, "
      f"<X> = {estimate(s_ok, s_ok.intensities).value:.3f} (median-normalized law)")

# %% [markdown]
# The driver's card shows what the samplers refuse: a power law of exponent 1.31 normalized to its median amplitude,
# `moments_finite` computed as False, and no $g^{(2)}$.

# %%
viz.draw(heavy)

# %% [markdown]
# ## Checks
#
# The gamma moments reproduce $(2n-1)!!$; equal and geometric weights share $g^{(2)} = 2$ with a heavier geometric
# tail, and the depletion model reaches its target $g^{(2)}$ at fixed mean; Gauss-Laguerre nodes are exact for
# polynomial moments and converge on the saturating response, while CDF strata underestimate the moments; the model
# error is $1/(3\bar n + 1)$; log-strata cover the exact tail moment at the nominal rate where equal strata do not; and
# the power law without a mean is refused while its exponent is recovered.

# %%
assert np.allclose(intensity_correlation_orders([2, 4, 8], n_modes=1), [3, 105, 2027025])
assert abs(tail["two equal modes"][1] - 2) < 1e-3 and abs(tail["geometric weights, K_eff = 2"][1] - 2) < 0.02
assert tail["geometric weights, K_eff = 2"][3] > 1.2 * tail["two equal modes"][3]
assert abs(tail["one mode, depleted to g2 = 2.5"][1] - 2.5) < 1e-6 and abs(tail["one mode, depleted to g2 = 2.5"][0] - 1) < 1e-9
assert all(e < 1e-10 for e in err[("gauss", "I^4")][1:]) and err[("gauss", "S")][-1] < 1e-6
assert all(e > 0.3 for e in err[("strata", "I^4")][:5]) and err[("strata", "S")][-1] < 1e-3
assert all(abs(row["residual_gauss"]) < 1e-10 for row in report["rows"])
assert all(row["residual_stratified"] < -0.01 for row in report["rows"])
for m in report["model_error"]:
    assert abs(m["relative_model_error"] - 1 / (3 * m["nbar"] + 1)) < 1e-9
assert arm["model_error"][0]["relative_model_error"] == 0.0
vals, ses = mc["log-strata"]
assert np.mean(np.abs(vals - 105) < 2 * ses) >= 0.9 and vals.std() < 0.1 * mc["plain"][0].std()
assert np.mean(np.abs(mc["stratified"][0] - 105) < 2 * mc["stratified"][1]) < 0.8
assert not heavy.moments_finite and abs(hill["exponent"] - 1.31) < 0.02 and not hill["mean_exists"]
assert unstable["growth"] > 10 and abs(stable["growth"] - 1) < 0.1 and finite.moments_finite
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - BSV's intensity law is heavy-tailed, and the tail depends on the Schmidt weights and on pump depletion, not only
#   on $g^{(2)}$.
# - For gamma-law drivers use Gauss-Laguerre nodes (`gauss_gamma_nodes`, or `set_node_scheme("gauss")` in
#   `run_experiment`); CDF strata lose the tail.
# - At HHG-grade photon numbers the classical-field picture is exact to $10^{-13}$; at a few photons per mode it is not.
# - Draw tail-dominated averages with log-strata and trust the error bars they return; plain draws hide their error.
# - A power law without a finite mean is refused by the ensemble machinery and quantified by `bsv_source.heavy_tail`.
# - Next: BSV through a Kerr medium ([1.8](08_kerr_nongaussianity.ipynb)); harmonic spectra on these ensembles:
#   [2.1 HHG with classical and quantum drivers](../02_quantum_hhg/01_quantum_driven_spectra.ipynb).
