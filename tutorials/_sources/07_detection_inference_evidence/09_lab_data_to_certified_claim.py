# %% [markdown]
# This notebook follows a measurement from its files to a claim that can be defended: "the light is squeezed below the
# shot-noise level, at 95 % confidence". The measurement is quantum streaking (the photoelectron as a sensor of the
# field's quadrature variance, [chapter 3](../03_attosecond_quantum_optics/README.md)): at each delay $\tau$ one records the
# momenta of $n$ electrons, whose variance oscillates as
# $$V(\tau) = \sigma_0^2 + c_0 + c_2\cos 2\omega\tau + s_2\sin 2\omega\tau, \qquad V_{\min} = \frac{c_0 - \sqrt{c_2^2+s_2^2}}{\kappa^2},$$
# with the field's minimum quadrature variance $V_{\min}$ in vacuum units ($1/2$ for coherent light). `ultrafastq.expdata`
# carries the chain:
#
# 1. loaders from CSV or NumPy files into the **standard trace dict** (per-delay mean, variance and electron number) and
#    the **click dict** (click-number frequencies);
# 2. **weighted moment fits** with standard errors propagated to $|\alpha|$, $V_{\min}$, $r$ and the phases;
# 3. **certification as a hypothesis test** with a stated confidence, whose *size* (false-certification rate under the
#    classical null) is measured, not assumed;
# 4. a **measured shot-noise reference** for real data, where the coupling $\kappa$ is not known;
# 5. **blind analysis**, and click witnesses with confidence intervals.
#
# **You will learn**
# - the file layouts the loaders read and the dicts they return;
# - to fit a trace and read its error bars;
# - why the fast delta-method test certifies too often near the threshold, and which tests are size-controlled;
# - to certify against a measured coherent reference, through a realistic electron analyser, and blind.
#
# Library modules used: `ultrafastq.expdata`, `ultrafastq.quantum_streaking`, `ultrafastq.povm`, `ultrafastq.measure`, `ultrafastq.viz`.

# %%
import os
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.expdata import (blind_trace, calibration_reference, certify_against_calibration, certify_squeezing_calibrated,
                                certify_squeezing_with_confidence, click_witness_with_uncertainty, empirical_trace,
                                false_certification_rate, fit_moments_with_uncertainty, load_click_records_csv,
                                load_streaking_csv, load_trace_npz, sample_streaking_counts, save_trace_csv, save_trace_npz,
                                size_calibration_curve, unblind)
from ultrafastq.expdata.calibration import certification_budget
from ultrafastq.measure import ClickDetector, multiplexed_clicks
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.results import Certification
from ultrafastq.states import GaussianState
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. From files to the standard dicts
#
# The "experiment" is simulated: a squeezed coherent field ($r = 0.5$ at squeeze angle $1.572$, displacement
# $2e^{0.786i}$) streaks 300 electrons per delay at 300 delays. `save_trace_csv` writes the summary layout
# (`delay,mean,var,n`); the loaders detect the layout from the header, and a long layout (`delay,p`, one row per
# electron) is grouped into per-delay statistics by `empirical_trace`. The NumPy route is lossless.

# %%
omega = 0.057
tau = np.linspace(0, 6 * 2 * np.pi / omega, 300)
truth = GaussianState.squeezed_vacuum(0.5, phi=1.572 / 2).displaced(2.0 * np.exp(1j * 0.786))
data = sample_streaking_counts(streaking_trace(truth, tau), electrons_per_delay=300, rng=np.random.default_rng(1))
os.makedirs("lab_data", exist_ok=True)
save_trace_csv(data, "lab_data/run1.csv")
save_trace_npz(data, "lab_data/run1.npz")
trace = load_streaking_csv("lab_data/run1.csv")
same = load_trace_npz("lab_data/run1.npz")
print("keys of the trace dict:", sorted(trace))
print(f"provenance {trace['provenance']!r}; {trace['delays'].size} delays, {int(trace['n_per_delay'][0])} electrons each; "
      f"npz round trip exact: {np.array_equal(same['var_p'], data['var_p'])}")
lab = "lab_data/raw_electrons.csv"
with open(lab, "w") as fh:
    fh.write("delay,p\n")
    raw_rng = np.random.default_rng(2)
    for d in tau[:3]:
        for p in raw_rng.normal(2.0, 0.02, 50):
            fh.write(f"{d},{p}\n")
raw = load_streaking_csv(lab)
print(f"long layout: {raw['delays'].size} delays, electrons per delay {raw['n_per_delay'].tolist()}, provenance {raw['provenance']!r}")

# %% [markdown]
# The chain this notebook follows, as the `inference_chain` view draws it for this run: the squeezed coherent state
# above, 300 electrons drawn at each of the 300 delays from its exact spectrogram with this cell's seed (the view's
# data are this cell's `data`), the exact-likelihood fit and its posterior ($V_{\min}$ = 0.1818 ± 0.0025 against the
# true 0.1839), and the certificate of §3, 4.39 dB below shot noise. The badge reads "outside validity", and it is
# about the model rather than the statistics: at the photoelectron width of `streaking_trace`'s default,
# $\sigma_0^2 = 2\times10^{-4}$ a.u., the vacuum kick is $\rho$ = 16 times the electron's own momentum width, beyond
# the range its checks cover, and a transform-limited photoelectron that narrow in momentum lasts 428 as, too long
# for the impulsive model: with the mean field of $|\alpha| = 2$ it would see $V_{\min}$ = 2.32, not 0.18. The tests
# of this notebook examine the statistics of the impulsive model.

# %%
viz.mechanism(truth, "inference_chain", omega=omega, sigma0_sq=2e-4, n_delays=300, n_periods=6.0,
              electrons_per_delay=300, seed=1)

# %% [markdown]
# What the electrons sample, as the `streaking_map` view draws the same state over two IR periods: the spectrogram,
# whose mean momentum follows the field's displacement, and the momentum variance, which dips below the shot noise
# of coherent light, $\sigma_0^2 + \kappa^2/2$, twice per period; almost all of it is the field's quantum part. The
# badge reads "outside validity" for the same reason, $\rho$ = 16.

# %%
viz.mechanism(truth, "streaking_map", omega=omega, coupling=0.08, p0=2.0, sigma0_sq=2e-4)

# %% [markdown]
# ## 2. Weighted moment fits with error bars
#
# `fit_moments_with_uncertainty` fits the first moment (the coherent amplitude) and the second (the variance
# modulation) by weighted least squares, the weights from the per-delay standard errors $\sqrt{V/n}$ and
# $V\sqrt{2/(n-1)}$, and propagates the parameter covariance to the physical quantities by the delta method. The
# variance fit iterates its weights on the model, and removes the upward (Rayleigh) bias of the fitted $2\omega$ amplitude.

# %%
fit = fit_moments_with_uncertainty(trace)
truths = {"alpha_abs": 2.0, "coherent_phase": 0.786, "var_min": 0.5 * np.exp(-1.0), "r": 0.5, "squeeze_phase": 1.572}
ses = {"alpha_abs": "se_alpha", "coherent_phase": "se_coherent_phase", "var_min": "se_var_min", "r": "se_r",
       "squeeze_phase": "se_squeeze_phase"}
pulls = {}
for k, t in truths.items():
    pulls[k] = (fit[k] - t) / fit[ses[k]]
    print(f"{k:15s} = {fit[k]:.4f} +- {fit[ses[k]]:.4f}   (truth {t:.4f}, pull {pulls[k]:+.2f})")

# %% [markdown]
# ## 3. Certification is a test, and a test has a size
#
# `certify_squeezing_with_confidence` asks whether $V_{\min} < 1/2$ by the one-sided statistic
# $z = (1/2 - \hat V_{\min})/\mathrm{SE}$. Its answer here is beyond doubt. But near the threshold the delta-method $z$
# is not normally distributed under the classical null: the fitted modulation amplitude cannot be negative, so its
# null distribution has a heavy upper tail, and the test certifies coherent light too often. The library says so in the
# result, and `size_calibration_curve` measures it: 200 simulated coherent runs, each tested at five nominal levels.
# `certify_squeezing_calibrated` refers the same $z$ to its parametric-bootstrap distribution under the least
# favourable null (`method="z_bootstrap"`), which restores the nominal size.

# %%
cert = certify_squeezing_with_confidence(trace, confidence=0.95)
print(f"certified at 95 %: {cert['certified']} (z = {cert['z']:.1f}); {cert['db_below_shot_noise']:.2f} dB below shot noise, "
      f"one-sided 95 % lower bound {cert['db_lower_bound']:.2f} dB")
print("the result's own note:", cert["calibration_note"])
null_trace = streaking_trace(GaussianState.coherent(2.0), tau)
size = size_calibration_curve(null_trace, 300, methods=("z", "z_bootstrap"), n_datasets=200, n_boot=100,
                              rng=np.random.default_rng(9))
for m in ("z", "z_bootstrap"):
    print(f"{m:12s} empirical size at nominal {size['nominal'].tolist()}: {np.round(size['size'][m], 3).tolist()}")

# %% [markdown]
# This run's certificate as `viz.draw` draws the test's output (`results.Certification.from_test`): $z$ = 127.9, a
# p-value below double precision against $\alpha$ = 0.05, and the test's own note under it: anticonservative at
# small $n$. The badge reads "certified at 95 %"; the size curve below measures what the note says.

# %%
viz.draw(Certification.from_test(cert, trace=trace))

# %%
fig, ax = plt.subplots()
for m, mk in (("z", "o"), ("z_bootstrap", "s")):
    ax.errorbar(size["nominal"], size["size"][m], yerr=size["se"][m], fmt=mk + "-", capsize=3, label=m)
ax.plot([0, 0.22], [0, 0.22], "k:", label="calibrated")
ax.set(xlabel="nominal size (1 - confidence)", ylabel="empirical false-certification rate",
       title="Size of the certification test under coherent light")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. A weak signal, certified with a size-controlled test
#
# Weak squeezing ($r = 0.03$, 0.26 dB) at 300 electrons per delay is where the choice of test matters. The calibrated
# z test and the parametric-bootstrap likelihood-ratio test both certify it; the coherent control is certified by
# neither.

# %%
weak = sample_streaking_counts(streaking_trace(GaussianState.squeezed_vacuum(0.03).displaced(2.0), tau), 300,
                               np.random.default_rng(2))
control = sample_streaking_counts(null_trace, 300, np.random.default_rng(4))
calibrated = {}
for name, tr in (("r = 0.03", weak), ("coherent control", control)):
    for m in ("z_bootstrap", "lr_bootstrap"):
        out = certify_squeezing_calibrated(tr, method=m, n_boot=200, rng=np.random.default_rng(3))
        calibrated[(name, m)] = out
        print(f"{name:16s} {m:12s}: p = {out['p_value']:.4f}, certified at 95 %: {out['certified']}, V_min = {out['v_min']:.4f}")

# %% [markdown]
# ## 5. A measured shot-noise reference
#
# The vacuum-units fit above divides by the coupling $\kappa$ of the simulation, which a real experiment does not know.
# With a calibration run, a coherent dressing field in the same mode and with the same electron source,
# `calibration_reference` measures the shot-noise level $\kappa^2/2$ itself, and `certify_against_calibration` tests the
# *difference* of the two runs, in which $\kappa$ and $\sigma_0^2$ cancel. The ratio $V_{\min}/V_{\rm vac}$ then needs no
# outside number.
#
# Its decision is a $z$ test again, and $z$ has the same heavy null tail: the debiased $2\omega$ amplitude of the
# difference is never negative. The test therefore takes its critical value from the distribution of $z$ at the least
# favourable classical null, a coherent run tested against its own calibration. It computes that distribution from the
# run's own fitted covariance (`z_critical`), so the value depends on the run. It is 1.81 for this squeezed run and 1.91
# for a coherent run against the same calibration, against the normal 1.645.
#
# `false_certification_rate` measures the whole chain, calibration noise included, and returns the null distribution
# of $z$. It uses 2400 coherent runs, each with its own calibration run. The rate is 0.048 +- 0.004 at a nominal 0.05.
# The normal thresholds would certify too often: 0.077, 0.023 and 0.0025 of the runs at nominal 0.05, 0.01 and
# 0.00135. The 95th percentile of these null $z$ values (1.88) agrees with the critical value of a coherent run.

# %%
cal_trace = sample_streaking_counts(null_trace, 300, np.random.default_rng(5))
cal = calibration_reference(cal_trace)
res = certify_against_calibration(trace, cal)
print(f"identified kappa^2 = {cal['kappa_sq_est']:.6f} (simulation 0.0064); V_min/V_vac = {res['v_min_over_vacuum']:.4f} "
      f"+- {res['se_v_min_over_vacuum']:.4f} (true {np.exp(-1.0):.4f}); {res['db_below_shot_noise']:.2f} dB, "
      f"lower bound {res['db_lower_bound']:.2f} dB")
print(f"this run: z = {res['z']:.1f} against its critical value {res['z_critical']:.2f} (normal {res['z_critical_normal']:.3f})")
control_run = certify_against_calibration(sample_streaking_counts(null_trace, 300, np.random.default_rng(8)), cal)
print(f"a coherent run against the same calibration: z = {control_run['z']:.2f} against its critical value "
      f"{control_run['z_critical']:.2f}, certified {control_run['certified']}")
fc = false_certification_rate(null_trace, null_trace, 300, n_runs=2400, confidence=0.95, rng=np.random.default_rng(123))
z_null = fc["z_values"]
print(f"2400 coherent runs at a nominal 0.05: false-certification rate {fc['rate']:.3f} +- {fc['se']:.3f}")
normal_rates = {}
for z_c, nominal in ((1.645, 0.05), (2.326, 0.01), (3.0, 0.00135)):
    normal_rates[nominal] = float(np.mean(z_null > z_c))
    r_ = normal_rates[nominal]
    print(f"  the normal threshold z > {z_c} (nominal {nominal:.3g}) would give {r_:.4f} +- {np.sqrt(r_ * (1 - r_) / z_null.size):.4f}")
z_95 = float(np.quantile(z_null, 0.95))
print(f"95th percentile of the null z: {z_95:.2f} (critical value of a coherent run: {control_run['z_critical']:.2f})")

# %% [markdown]
# ## 6. Through a realistic electron analyser
#
# The electrons pass an analyser (notebook 7.3) before they are counted: efficiency 0.5, resolution 0.03 a.u. and 1 % in
# energy, and 0.5 background counts per delay in a window of 0.5-3.5 a.u. (here 96 delays, $|\alpha| = 10$,
# $r = 0.5$, 2 000 electrons per delay). Background makes the momentum counts non-Gaussian, so the analysis switches to
# fourth-moment standard errors; `certification_budget` predicts the error and the electrons needed. With 3 background
# counts per delay the fourth-moment weights fail, and the certification refuses to certify and flags the run as
# background-limited.

# %%
w96 = np.linspace(0.0, 3 * 2 * np.pi / omega, 240)[:96]
sq96 = streaking_trace(GaussianState.squeezed_vacuum(0.5, phi=0.2).displaced(10.0), w96)
co96 = streaking_trace(GaussianState.vacuum().displaced(10.0), w96)
analysers = {"ideal": ElectronSpectrometer(),
             "realistic": ElectronSpectrometer(efficiency=0.5, resolution=0.03, relative_resolution=0.01,
                                               background_per_delay=0.5, window=(0.5, 3.5)),
             "background 3/delay": ElectronSpectrometer(efficiency=0.5, resolution=0.03, background_per_delay=3.0,
                                                        window=(0.5, 3.5))}
through = {}
for name, an in analysers.items():
    rng = np.random.default_rng(11)
    c = certify_against_calibration(sample_streaking_counts(sq96, 2000, rng, spectrometer=an),
                                    calibration_reference(sample_streaking_counts(co96, 2000, rng, spectrometer=an)))
    through[name] = c
    extra = ""
    if not an.is_ideal:
        b = certification_budget(sq96, co96, 2000, an)
        extra = f"; budget SE {b['se']:.1e} (ideal analyser {b['se_ideal_detector']:.1e}), background-limited: {b['background_limited']}"
    print(f"{name:18s}: certified {c['certified']}, z = {c['z']:.1f}, SE {c['se_excess_min']:.1e}{extra}")

# %% [markdown]
# ## 7. Blind analysis
#
# To keep the analyst from tuning cuts towards the hoped-for result, `blind_trace` multiplies the variance trace by a
# hidden factor drawn from a seed and stores only a hash of it. The analysis runs on the blinded trace; `unblind`
# restores the data only with the right seed.

# %%
blinded = blind_trace(trace, seed=42)
print(f"blinded: {certify_squeezing_with_confidence(blinded)['db_below_shot_noise']:.2f} dB (meaningless until unblinded), "
      f"hash {blinded['blind_hash']}")
try:
    unblind(blinded, seed=41)
except ValueError as err:
    print("wrong seed:", err)
opened = unblind(blinded, seed=42)
print(f"unblinded: {certify_squeezing_with_confidence(opened)['db_below_shot_noise']:.2f} dB (factor {opened['blind_factor']:.4f})")

# %% [markdown]
# ## 8. Click records with a confidence interval
#
# A click CSV (`clicks,count`, pre-tallied) of an 8-element array fed by a single photon at 60 % efficiency, 20 000 shots,
# loads into the click dict. `click_witness_with_uncertainty` gives the sub-binomial parameter $Q_B$ with a multinomial
# bootstrap interval; certification needs the upper bound below zero.

# %%
fock1 = np.array([0.0, 1.0, 0.0, 0.0])
counts = np.random.default_rng(4).multinomial(20000, multiplexed_clicks(fock1, 8, ClickDetector(efficiency=0.6))["pk"])
with open("lab_data/clicks.csv", "w") as fh:
    fh.write("clicks,count\n" + "".join(f"{k},{c}\n" for k, c in enumerate(counts)))
rec = load_click_records_csv("lab_data/clicks.csv", n_detectors=8)
qb = click_witness_with_uncertainty(rec, confidence=0.95, rng=np.random.default_rng(5))
print(f"{rec['n_shots']} shots: Q_B = {qb['q_binomial']:.4f} +- {qb['se_q_binomial']:.4f}, 95 % interval "
      f"[{qb['ci'][0]:.4f}, {qb['ci'][1]:.4f}], sub-binomial certified: {qb['sub_binomial_certified']}")

# %% [markdown]
# ## Checks
#
# The round trips through the files, the fitted parameters within three standard errors of the truth, the delta-method
# test's excess size and the bootstrap test's nominal size, the weak signal certified and the control not, the measured
# reference's ratio, its false-certification rate within two standard errors of the nominal 5 % (the normal threshold's
# well above it) and the null's 95th percentile at the test's critical value, the analyser cases, the blinding hash, and
# the click witness.

# %%
assert np.allclose(trace["var_p"], data["var_p"]) and np.array_equal(same["var_p"], data["var_p"])
assert raw["n_per_delay"].tolist() == [50, 50, 50]
assert all(abs(p) < 3 for p in pulls.values())
assert cert["certified"] and cert["db_lower_bound"] > 4.0
assert np.all(size["size"]["z"] >= size["nominal"]) and size["size"]["z"][-1] > 0.2 + 2 * size["se"]["z"][-1]   # too often
assert np.all(np.abs(size["size"]["z_bootstrap"] - size["nominal"]) <= 3 * size["se"]["z_bootstrap"] + 0.005)
assert calibrated[("r = 0.03", "z_bootstrap")]["certified"] and calibrated[("r = 0.03", "lr_bootstrap")]["certified"]
assert not calibrated[("coherent control", "z_bootstrap")]["certified"] and not calibrated[("coherent control", "lr_bootstrap")]["certified"]
assert abs(res["v_min_over_vacuum"] - np.exp(-1.0)) < 3 * res["se_v_min_over_vacuum"] and res["certified"]
assert abs(cal["kappa_sq_est"] / 0.0064 - 1) < 0.02
assert abs(fc["rate"] - 0.05) < 2 * fc["se"] and normal_rates[0.05] > 0.05 + 2 * fc["se"]
assert control_run["z_critical"] > res["z_critical"] > res["z_critical_normal"]
assert abs(z_95 - control_run["z_critical"]) < 0.15 and not control_run["certified"]
assert through["ideal"]["certified"] and through["realistic"]["certified"]
assert through["background 3/delay"]["background_limited"] and not through["background 3/delay"]["certified"]
assert abs(opened["blind_factor"] - 1) <= 0.2 and np.allclose(opened["var_p"], trace["var_p"])
assert qb["sub_binomial_certified"] and qb["ci"][1] < 0
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `expdata` loads traces and click records from CSV and NumPy files into standard dicts, and fits traces by weighted
#   least squares with propagated errors.
# - A certification is a hypothesis test; measure its size. The delta-method z test certifies coherent light too
#   often near the threshold (as the library's own note says); `certify_squeezing_calibrated` with a bootstrap null is
#   size-controlled.
# - With a measured coherent reference no outside value of $\kappa$ is needed. That test takes its critical value from
#   the distribution of $z$ at the least favourable classical null. Its measured false-certification rate, 0.048 +- 0.004
#   over 2400 runs, is the nominal 5 %; the normal threshold would give about 0.08.
# - Realistic analysers enlarge the errors and, past a background level, are refused; blinding and click witnesses
#   complete the chain.
# - Next: how many electrons or shots a certification needs, before the experiment (7.10).
