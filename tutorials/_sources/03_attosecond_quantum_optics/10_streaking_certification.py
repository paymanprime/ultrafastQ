# %% [markdown]
# Notebook [3.9](09_quantum_streaking.ipynb) certified squeezing from exact moments, in vacuum units that used the
# coupling $\kappa$ of the simulation. A measurement has neither. It has a finite number of electrons per delay, and
# a trace alone does not fix $\kappa$: the first moment gives $\kappa\sqrt2|\alpha|$ and the second $\kappa^2\mathrm{Var}\,\hat X$.
# The vacuum reference $\kappa^2/2$ must therefore be **measured**, by a calibration run with a coherent field in the
# same mode and the same photoelectron source. Its statistical error then enters the test. This notebook runs that
# chain on simulated electron counts and asks what it costs.
#
# One number sets the cost: the ratio of the vacuum term to the intrinsic photoelectron width,
#
# $$\rho = \frac{\kappa^2}{2\sigma_0^2},\qquad \text{electrons per delay} \propto \left(1 + \frac1\rho\right)^2 .$$
#
# **You will learn**
# - what coupling, and so what mode volume, a given $\rho$ means, and what a free-space focus costs;
# - the electron budget of a design, and the power of the calibrated test on simulated campaigns;
# - how the test against the best classical mixture separates squeezing from classical noise;
# - how the question layer answers the same budget question, with a Monte-Carlo certificate.
#
# Library modules used: `ultrafastq.quantum_streaking`, `ultrafastq.expdata`, `ultrafastq.casestudies`,
# `ultrafastq.questions`, `ultrafastq.scenario`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

W = 0.057
T_IR = 2 * np.pi / W
DELAYS = np.linspace(0.0, 2 * T_IR, 48)          # 48 delays over two IR cycles

# %% [markdown]
# The beamline of [3.9](09_quantum_streaking.ipynb) with its calibration, as `viz.setup` draws it: the XUV pulse
# ($\sigma_0^2$ = 0.01) and the IR field, squeezed ($r = 0.3$) in the run and coherent in the calibration run, both
# of $|\alpha| = 2$, meet on the target atom ($\kappa$ = 0.08 a.u., so $\rho = 0.32$), whose photoelectrons the
# electron spectrometer counts delay by delay.

# %%
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer

xuv = viz.modelled("XUV pulse", by="ultrafastq.quantum_streaking.streaking_trace", glyph="attosecond_pulse",
                   gives=("harmonic",), sigma0_sq="0.01")
ir = viz.modelled("IR field", by="ultrafastq.quantum_streaking.streaking_trace", glyph="phase_space_ellipse",
                  gives=("quantum",), run="squeezed, r = 0.3", calibration="coherent", amplitude="|α| = 2")
atom = viz.modelled("target atom", by="ultrafastq.quantum_streaking.streaking_trace", glyph="atom",
                    takes=("harmonic", "quantum"), gives=("electron",), coupling="0.08 a.u.")
viz.setup((xuv, ir), atom, ElectronSpectrometer())

# %% [markdown]
# ## 1. The coupling regime
#
# The single-photon field of a mode of volume $V$ is $E_1 = \sqrt{2\pi\omega/V}$ in atomic units, and the kick per
# unit quadrature is $\kappa = \sqrt2 E_1/\omega = \sqrt{4\pi/(\omega V)}$. `certification_regime` converts. The
# case studies use $\kappa = 0.08$ a.u. with $\sigma_0^2 = 0.01$ a.u. ($\rho = 0.32$): a mode confined to a cube of
# 1.7 nm side, such as a plasmonic gap. A free-space focus of $(10\ \mu\mathrm m)^3$ gives
# $\kappa = 1.8\times10^{-7}$ a.u. and $\rho \approx 10^{-12}$. The electron budget then grows by a factor of
# $10^{22}$. Squeezing certification by streaking needs confined fields. A finite photoelectron wavepacket also
# bounds $\sigma_0^2$ from below (energy-time uncertainty), and with it the largest reachable $\rho$.

# %%
from ultrafastq.quantum_streaking import certification_regime

reg = certification_regime(kappa=0.08, sigma0_sq=0.01, omega=W, tau_e=5.0)
print(f"kappa 0.08 a.u., sigma0^2 0.01 a.u.: rho = {reg['vacuum_to_width_ratio']:.2f}; mode volume {reg['mode_volume_nm3']:.2f} nm^3 "
      f"(a cube of {reg['mode_side_nm']:.2f} nm)")
ref = reg["reference"]
print(f"free-space focus of {ref['volume_um3']:.0f} um^3: kappa = {ref['kappa']:.2e} a.u., rho = {ref['vacuum_to_width_ratio']:.1e}; "
      f"electrons x{ref['electron_budget_factor']:.1e}")
fb = reg["fourier_bound"]
print(f"a {fb['tau_e_as']:.0f} as wavepacket allows sigma0^2 >= {fb['sigma0_sq_min']:.4f} a.u. (consistent: {fb['sigma0_sq_consistent']}), "
      f"so rho <= {fb['ratio_max']:.2f} at this coupling")

# %% [markdown]
# ## 2. The electron budget of a design
#
# `expdata.required_electrons` solves for the electrons per delay that certify a squeezing $r$ at 95 % confidence
# with 90 % power, from the fit covariance of the exact trace, with $\kappa$ known (a design estimate).
# `casestudies.certification_budget_vs_ratio` repeats it at fixed $r = 0.3$ while $\rho$ falls from 0.32 to the
# free-space value, against the $(1 + 1/\rho)^2$ law.

# %%
from ultrafastq.casestudies import certification_budget_vs_ratio
from ultrafastq.expdata import required_electrons

design = {}
for r in (0.1, 0.2, 0.3, 0.5):
    design[r] = required_electrons(r, DELAYS, omega=W, coupling=0.08, sigma0_sq=0.01)
    print(f"r = {r}: {design[r]['electrons_per_delay']:4d} electrons per delay, {design[r]['total_electrons']:6d} in all "
          f"(rho = {design[r]['vacuum_to_width_ratio']:.2f})")

scan = certification_budget_vs_ratio(0.3)
rows = scan["rows"]
fig, ax = plt.subplots()
ax.plot([x["ratio"] for x in rows], [x["electrons_per_delay"] for x in rows], "o", label="required_electrons")
ax.plot([x["ratio"] for x in rows], [x["law_electrons_per_delay"] for x in rows], "k:", label="$(1 + 1/\\rho)^2$ law")
ax.set(xscale="log", yscale="log", xlabel="vacuum-to-width ratio $\\rho$", ylabel="electrons per delay (r = 0.3)",
       title="Electron budget against the coupling regime")
ax.legend(fontsize=8)
fig.tight_layout()
print(f"free-space ratio {rows[-1]['ratio']:.1e}: {rows[-1]['electrons_per_delay']:.1e} electrons per delay "
      f"({rows[-1]['ratio_to_law']:.3f} of the law)")

# %% [markdown]
# ## 3. Campaigns with a measured reference
#
# `sample_streaking_counts` draws $n$ electrons per delay from a trace. `calibration_reference` fits the coherent
# calibration run, and `certify_against_calibration` tests the difference of the two runs' variance coefficients. In
# that difference $\kappa$ and $\sigma_0^2$ cancel, so no independent knowledge of them is needed. The test reports
# $z$, a p-value and the ratio $V_{\rm min}/V_{\rm vac}$ with its error.
#
# Its critical value is not the normal 1.645. It is the 95 % point of $z$ for a coherent run tested against its own
# calibration, the least favourable classical case: 1.91 here. Notebook
# [7.9](../07_detection_inference_evidence/09_lab_data_to_certified_claim.ipynb) measures why.
#
# With a squeezed field ($r = 0.3$, $|\alpha| = 2$), the power of the test over 60 seeded campaigns grows with the
# electrons per delay:
#
# | electrons per delay | 75 | 150 | 300 | 600 |
# |---|---|---|---|---|
# | power | 35 % | 83 % | 97 % (58 of 60 campaigns) | 100 % |
#
# The design estimate of section 2 is not enough. It asks for 75 electrons per delay for 90 % power, assuming that
# $\kappa$ is known and the critical value is normal. In these campaigns 90 % power takes about 225 electrons per
# delay, 3.0 times the design, for two reasons:
# - the calibration run's own noise about doubles the variance of the difference;
# - the critical value lies above the normal one.
#
# A classical mixture with 10 % amplitude and 0.1 rad phase noise, tested the same way, is certified in at most 5 %
# of the campaigns, the nominal rate (in none of these 60 at any of the four counts).

# %% [markdown]
# The squeezed run's spectrogram as `streaking_map` draws it ($r = 0.3$, $|\alpha| = 2$, $\kappa = 0.08$,
# $\sigma_0^2 = 0.01$): at $\rho = 0.32$ the variance dips only a little below the shot noise
# $\sigma_0^2 + \kappa^2/2$, since the intrinsic width carries most of it; the dashed curve is its quantum part,
# $\kappa^2\,\mathrm{Var}\,\hat X$. The badge reads "valid": $\rho$ lies inside the capability's range.

# %%
from ultrafastq.states import GaussianState

viz.mechanism(GaussianState.squeezed_vacuum(0.3).displaced(2.0), "streaking_map", omega=W, coupling=0.08,
              sigma0_sq=0.01)

# %%
from ultrafastq.expdata import calibration_reference, certify_against_calibration, sample_streaking_counts
from ultrafastq.quantum_streaking import classical_noise_trace, streaking_trace
from ultrafastq.states import GaussianState

kw = dict(omega=W, coupling=0.08, sigma0_sq=0.01)
squeezed = streaking_trace(GaussianState.squeezed_vacuum(0.3).displaced(2.0), DELAYS, **kw)
coherent = streaking_trace(GaussianState.vacuum().displaced(2.0), DELAYS, **kw)
classical = classical_noise_trace(2.0, DELAYS, amplitude_noise=0.1, phase_noise=0.1, **kw)

rng = np.random.default_rng(3)
n_grid = [75, 150, 300, 600]
power, false = [], []
for n in n_grid:
    power.append(np.mean([certify_against_calibration(sample_streaking_counts(squeezed, n, rng),
                                                      calibration_reference(sample_streaking_counts(coherent, n, rng)))["certified"]
                          for _ in range(60)]))
    false.append(np.mean([certify_against_calibration(sample_streaking_counts(classical, n, rng),
                                                      calibration_reference(sample_streaking_counts(coherent, n, rng)))["certified"]
                          for _ in range(60)]))
    print(f"{n:4d} electrons per delay: squeezed certified in {100 * power[-1]:5.1f} % of campaigns, classical mixture in {100 * false[-1]:4.1f} %")
n90 = float(np.interp(0.9, power, n_grid))
print(f"90 % power at about {n90:.0f} electrons per delay, {n90 / design[0.3]['electrons_per_delay']:.1f} times the design of section 2")

cal = calibration_reference(sample_streaking_counts(coherent, 300, rng))
one = certify_against_calibration(sample_streaking_counts(squeezed, 300, rng), cal)
print(f"\none campaign at 300 electrons per delay: z = {one['z']:.2f} against a critical {one['z_critical']:.2f}, "
      f"p = {one['p_value']:.1e}, V_min/V_vac = "
      f"{one['v_min_over_vacuum']:.3f} +- {one['se_v_min_over_vacuum']:.3f} (true e^-0.6 = {np.exp(-0.6):.3f}); "
      f"{one['db_below_shot_noise']:.2f} dB, at least {one['db_lower_bound']:.2f} dB at 95 %")
null = certify_against_calibration(sample_streaking_counts(coherent, 300, rng), cal)
print(f"vacuum control (a second coherent run): z = {null['z']:.2f}, certified {null['certified']}")

# %% [markdown]
# The campaign at 300 electrons per delay as `viz.draw` draws it (`results.Certification.from_test` of its result):
# $z$ = 2.74 against the test's own critical value, 1.91, not the normal 1.645. The badge reads "certified at 95 %".

# %%
from ultrafastq.results import Certification

viz.draw(Certification.from_test(one, test="certify_against_calibration"))

# %% [markdown]
# The chain from counts to a certificate as `inference_chain` draws it, for the same squeezed state at 300 electrons
# per delay over 48 delays: the sample variances against the exact trace, the exact-likelihood fit and its posterior
# around the true $V_{\rm min} = 0.274$, and the $z$ test of a known $\kappa$. Its badge reads "caution": that $z$
# test is anticonservative at small counts (its note gives an empirical size of 0.09 at a nominal 0.05), which is
# why this section tests against a measured calibration with its own critical value instead.

# %%
viz.mechanism(GaussianState.squeezed_vacuum(0.3).displaced(2.0), "inference_chain", omega=W, coupling=0.08,
              sigma0_sq=0.01, electrons_per_delay=300, n_delays=48, n_periods=2.0)

# %% [markdown]
# ## 4. Against the best classical mixture
#
# A dip below the reference could still come from a miscalibrated reference plus classical noise.
# `classical_alternative_test` compares the squeezed run with the best member of the classical family (calibration
# plus a non-negative classical excess with a $2\omega$ modulation). It uses a likelihood-ratio statistic and a
# parametric-bootstrap p-value (100 bootstrap samples here). Both runs take 600 electrons per delay, against a
# calibration run of the same size.

# %%
from ultrafastq.expdata import classical_alternative_test

rng_lr = np.random.default_rng(4)
cal_lr = calibration_reference(sample_streaking_counts(coherent, 600, rng_lr))
lr_sq = classical_alternative_test(sample_streaking_counts(squeezed, 600, rng_lr), cal_lr, n_boot=100, rng=rng_lr)
lr_cl = classical_alternative_test(sample_streaking_counts(classical, 600, rng_lr), cal_lr, n_boot=100, rng=rng_lr)
for name, lr in (("squeezed run", lr_sq), ("classical mixture", lr_cl)):
    print(f"{name:17s}: delta chi2 {lr['delta_chi2']:7.2f}, bootstrap p = {lr['p_value_bootstrap']:.3f}, "
          f"rejects the classical family: {lr['rejects_classical']}")

# %% [markdown]
# ## 5. The same budget through the question layer
#
# The attosecond-metrology direction registers the general question behind these budgets, `certification_budget`: the
# events needed to
# certify a variance reduction when each event adds intrinsic, state-independent noise. It covers quadrature
# variances, momentum widths and covariances alike. Its answer is a closed form, $(1 + 1/\rho)^2$ times the
# noiseless count for small signals. Its certificate repeats the certification in 400 Monte-Carlo trials and accepts
# the closed form within 15 %.

# %%
from ultrafastq.questions import ask
from ultrafastq.scenario import Scenario

sc = Scenario.preset("argon-bsv")
budget = ask("certification_budget", sc, rho=0.32, squeezing_fraction=0.3, certify=True)
print(budget.summary())
for c in budget.certificates:
    print(f"certificate: {c.parameter} {list(c.schedule)} -> {[round(x) for x in c.observable]}, tolerance {c.tolerance:.0f}, "
          f"converged {c.converged}")
print(f"validity {budget.validity.verdict}; noiseless count {budget.extra['noiseless_events']:.0f}, ratio "
      f"{budget.extra['ratio_to_noiseless']:.2f}, small-signal asymptote (1 + 1/rho)^2 = {budget.extra['asymptote']:.2f}")

# %% [markdown]
# ## Checks
#
# The regime: $\kappa = 0.08$ a.u. is a 1.7 nm mode and free space costs more than $10^{20}$ times the electrons;
# the budget follows $(1 + 1/\rho)^2$ within 15 %; the calibrated test gains power with electrons and certifies at
# least 95 % of the campaigns at 300 per delay (58 of 60), never the vacuum control; classical mixtures are certified
# at most at the nominal 5 % rate and are not distinguished from the classical family, while squeezing is; the
# question's closed form agrees with its Monte-Carlo certificate.

# %%
assert abs(reg["mode_side_nm"] - 1.72) < 0.01 and ref["electron_budget_factor"] > 1e20
assert fb["sigma0_sq_consistent"]
assert all(abs(x["ratio_to_law"] - 1) < 0.15 for x in rows)
assert design[0.1]["electrons_per_delay"] > design[0.3]["electrons_per_delay"] > design[0.5]["electrons_per_delay"]
assert power[0] < power[1] < power[2] and power[2] >= 0.95 and power[0] < 0.9
assert max(false) <= 0.05 + 2 * np.sqrt(0.05 * 0.95 / 60)
assert one["certified"] and not null["certified"]
assert lr_sq["rejects_classical"] and not lr_cl["rejects_classical"]
assert budget.certificates[0].converged and budget.validity.verdict == "valid"
assert abs(budget.extra["asymptote"] - (1 + 1 / 0.32) ** 2) < 1e-9
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A streaking certification needs a measured shot-noise reference: a coherent calibration run in the same mode, whose
#   error enters the test. $\kappa$ and $\sigma_0^2$ then cancel.
# - The electrons per delay grow as $(1 + 1/\rho)^2$; at $\rho = 0.32$ (a nanometre-scale mode) a few hundred
#   electrons per delay certify $r = 0.3$, in free space about $10^{24}$ would be needed.
# - The test against the best classical mixture rejects the classical family for squeezed light and not for classical
#   noise.
# - Next: the quantum state of the photoelectron itself ([3.11](11_kraken_tomography.ipynb)).
# - Related: statistical inference and evidence in general, [chapter 7](../07_detection_inference_evidence/README.md).
