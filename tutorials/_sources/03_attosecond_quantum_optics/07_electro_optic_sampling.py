# %% [markdown]
# Electro-optic sampling (EOS) measures an electric field in the time domain. A femtosecond gate pulse with $N$
# photons crosses a thin crystal together with the field. The Pockels effect rotates the gate's polarization in
# proportion to the field at the gate's arrival time, and a balanced detector reads the rotation. Because the gate is
# shorter than a cycle of a terahertz (THz) or mid-infrared field, EOS resolves the field within a cycle. With a strong
# enough gate it resolves even the field's quantum fluctuations: the vacuum field (Riek et al., Science 2015), its
# correlations in space and time (Benea-Chelmus et al., Nature 568, 202 (2019)), and the sub-cycle noise of a
# squeezed field (Kizmann et al., Nature Physics 15, 960 (2019)). This lineage is peer-reviewed; the library uses it
# as its highest-confidence anchor for sub-cycle quantum fluctuations.
#
# For a squeezed THz mode with $M = \sinh^2 r$ photons, the EOS variance relative to vacuum oscillates at twice the
# carrier frequency (Moskalenko et al., PRL 115, 263601 (2015)):
#
# $$R(\tau) = 1 + 2aM - 2a\sqrt{M(M+1)}\,\cos(2\Omega_c\tau - \theta),$$
#
# where $a$ is the overlap of the sampled mode with the squeezed one (0.712 in that geometry). At $M = 2$ the minimum
# is $R = 0.36$: the field noise drops to 36 % of the vacuum's.
#
# **You will learn**
# - the shot noise and the vacuum term of an EOS measurement, and the 0.36 anchor of squeezed-field sampling;
# - the two-time correlation of thermal and vacuum fields, and what the operator ordering means for it;
# - the sub-cycle squeezing of a half-cycle pump (Kizmann et al.);
# - how a real balanced detector certifies a sub-vacuum minimum, and why squeezing helps sensing only when the field
#   noise rivals the shot noise.
#
# Library modules used: `ultrafastq.atto_interferometry`, `ultrafastq.atto_interferometry.eos_detection`, `ultrafastq.uq`, `ultrafastq.viz`.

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
# The measurement as `viz.setup` draws it: the squeezed 40 THz field ($M = 2$, a state as a source) and a gate pulse
# of $10^8$ photons cross in the electro-optic crystal (7 µm long, focused to 3 µm), both modelled by
# `eos_sampling_variance`; a quarter-wave plate and a Wollaston prism split the gate's polarization onto the two
# photodiodes of the balanced detector of section 4 (`BalancedDetector`). Elements marked ° are drawn for
# orientation and not modelled.

# %%
from ultrafastq.atto_interferometry.eos_detection import BalancedDetector
from ultrafastq.states import GaussianState

det = BalancedDetector(efficiency=0.8, electronic_noise=0.05, common_mode_rejection=1e-3, laser_rin=1e-3,
                       shot_noise_calibration=1e-3)
thz = viz.sources.state(GaussianState.squeezed_vacuum(np.arcsinh(np.sqrt(2.0))), label="squeezed 40 THz field (M = 2)")
gate = viz.modelled("gate pulse", by="ultrafastq.atto_interferometry.eos_sampling_variance", glyph="laser_pulse",
                    gives=("driver",), photons="1e8")
crystal = viz.modelled("EO crystal", by="ultrafastq.atto_interferometry.eos_sampling_variance", glyph="eo_crystal",
                       takes=("driver", "quantum"), gives=("driver",), length="7 µm", waist="3 µm")
wollaston = viz.optics.element("Wollaston prism", glyph="wollaston_prism", takes=("driver",), gives=("same",),
                               outputs=2)
viz.setup((thz, gate), crystal, viz.optics.quarter_wave_plate(), wollaston, [viz.arm(), viz.arm()], det)

# %% [markdown]
# ## 1. Shot noise, vacuum and a squeezed field
#
# `eos_sampling_variance` returns the three parts of an EOS variance. The shot noise of the gate is exactly $N$.
# The vacuum term grows as $N^2 l^2/w_0^2$ with the crystal length $l$ and the focal waist $w_0$; it is reported
# relative to the reference geometry $l = 7$ µm, $w_0 = 3$ µm. A stronger gate, a longer crystal and a tighter focus
# therefore raise the vacuum term above the shot noise. The squeezed-to-vacuum ratio $R(\tau)$ follows the formula
# above, at the 40 THz carrier of the reference.

# %%
from ultrafastq.atto_interferometry import eos_sampling_variance

ref = eos_sampling_variance(1e8)
longer = eos_sampling_variance(1e8, crystal_length_um=14.0)
tighter = eos_sampling_variance(1e8, waist_um=1.5)
print(f"N = 1e8 gate photons: shot noise {ref['shot_noise']:.3g}; vacuum term (reference units) {ref['eo_vacuum']:.3g}, "
      f"x{longer['eo_vacuum'] / ref['eo_vacuum']:.0f} for a crystal twice as long, x{tighter['eo_vacuum'] / ref['eo_vacuum']:.0f} "
      f"for half the waist")

tau = np.linspace(0, 1 / 40e12, 200)                     # one period of the 40 THz carrier (s)
fig, ax = plt.subplots()
ratio_min = {}
for M in (0.5, 2.0, 4.0):
    e = eos_sampling_variance(1e8, squeeze_M=M, tau=tau)
    ratio_min[M] = e["ratio_min"]
    ax.plot(tau * 1e15, e["ratio"], label=f"M = {M}: minimum {e['ratio_min']:.3f}")
    print(f"M = {M}: R from {e['ratio_min']:.4f} to {e['ratio_max']:.4f}, modulated at 2 Omega_c = "
          f"{e['modulation_frequency'] / (2 * np.pi) / 1e12:.0f} THz")
ax.axhline(1.0, color="k", ls=":", label="vacuum")
ax.axhline(0.36, color="k", ls="--", lw=0.8, label="0.36")
ax.set(yscale="log", xlabel="gate delay (fs)", ylabel="squeezed / vacuum EOS variance",
       title="Electro-optic sampling of a squeezed 40 THz mode (overlap 0.712)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The squeezed mode itself as a field object, built for the drawing at the notebook's $M = 2$ and 40 THz
# (`fields.from_mode_state`, with a Gaussian envelope of a few cycles; one period is 25 fs, 1034 a.u.): its mean
# field is zero, and the $\pm1\sigma$ band of the field narrows twice per cycle, where the squeezed quadrature is
# sampled, as the shots of its Wigner ensemble and the covariance show. The drawing is the field itself, overlap 1,
# so its noise there dips to $e^{-2r}$ = 0.10 of the vacuum's, not to the 0.36 that EOS samples with an overlap of
# 0.712.

# %%
from ultrafastq.fields import from_mode_state
from ultrafastq.gaussian_multimode import MultimodeGaussianState

r_thz = np.arcsinh(np.sqrt(2.0))
w_thz = 2 * np.pi * 40e12 * 2.4188843265857e-17            # 40 THz in atomic units
t_au = np.linspace(-3, 3, 240) * 2 * np.pi / w_thz
mode_thz = MultimodeGaussianState(np.zeros(2), np.diag([0.5 * np.exp(-2 * r_thz), 0.5 * np.exp(2 * r_thz)]))
field = from_mode_state(t_au, mode_thz, np.exp(-(t_au * w_thz / (2 * np.pi * 1.2)) ** 2)[None, :], [1.0], w_thz,
                        label="squeezed 40 THz mode")
viz.mechanism(field, "field_object", n_shots=4)

# %% [markdown]
# With perfect overlap ($a = 1$) the minimum is $(\sqrt{M+1}-\sqrt M)^2 = e^{-2r}$, the full squeezing of the mode.
# The overlap 0.712 caps the attainable minimum: it approaches $1 - a = 0.288$ as $M$ grows.

# %%
for M in (0.5, 2.0, 4.0, 50.0):
    full = eos_sampling_variance(1e8, squeeze_M=M, mode_overlap=1.0)["ratio_min"]
    real = eos_sampling_variance(1e8, squeeze_M=M)["ratio_min"]
    print(f"M = {M:5.1f}: minimum {full:.4f} with a = 1 (e^-2r = {np.exp(-2 * np.arcsinh(np.sqrt(M))):.4f}), {real:.4f} with a = 0.712")

# %% [markdown]
# ## 2. Field correlations of thermal light and of the vacuum
#
# Benea-Chelmus et al. measured the two-time correlation of the field with two gates,
# $G^{(1)}(\tau) \propto \int d\Omega\,\Omega F(\Omega)\,w(\Omega)\cos\Omega\tau$, through a detector filter
# $F(\Omega)$ (here centred at 1 THz with a 0.5 THz width). Symmetric ordering, what the measurement sees, has
# $w = 1 + 2\bar n(\Omega, T)$ and keeps a vacuum part at zero temperature. Normal ordering, $w = 2\bar n$, removes
# it. At 1 THz and 300 K the Bose occupation is $\bar n = 5.76$, so the thermal part dominates. At 0 K only the vacuum
# correlation remains: a few-cycle oscillation of the field correlation in empty space.

# %%
from ultrafastq.atto_interferometry import bose_occupation, field_correlation_function

print(f"Bose occupation at 1 THz: {bose_occupation(1e12, 300):.3f} (300 K), {bose_occupation(1e12, 4):.2e} (4 K)")
taus = np.linspace(-3e-12, 3e-12, 601)
corr = {(T, o): field_correlation_function(taus, temperature_k=T, ordering=o) for T in (0, 300) for o in ("symmetric", "normal")}
fig, ax = plt.subplots()
for (T, o), g in corr.items():
    ax.plot(taus * 1e12, g["g1"], label=f"{T} K, {o} ordering: peak {g['peak']:.2f}")
ax.set(xlabel="delay between the two gates (ps)", ylabel="$G^{(1)}(\\tau)$ (vacuum peak = 1)",
       title="Two-time field correlation, 1 THz detection band")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 3. Sub-cycle squeezing by a half-cycle pump
#
# A single-cycle pump in a nonlinear crystal squeezes the vacuum only during part of a field cycle. Kizmann et al.
# derived the relative detected variance for a half-cycle pump, to first order in the squeezing $r$:
#
# $$\mathrm{RDV}(t_d) = \frac{r}{6}\left[\tanh^3 u\,\mathrm{sech}\,u - 5\tanh u\,\mathrm{sech}^3 u\right],\qquad u = \Gamma_0 t_d.$$
#
# It is odd in the delay and linear in $r$, with a sub-vacuum dip on one side. The asymmetry between squeezing and
# anti-squeezing that the paper reports for a single-cycle pump (49.6 % against 35 %) is a numerical result beyond
# this closed form, so the function does not reproduce it.

# %%
from ultrafastq.atto_interferometry import subcycle_squeezed_variance

td = np.linspace(-6, 6, 1201)
kiz = {r: subcycle_squeezed_variance(td, r) for r in (0.1, 0.3, 0.5)}
fig, ax = plt.subplots()
for r, k in kiz.items():
    ax.plot(td, k["rdv"], label=f"r = {r}: min {k['min']:+.4f}, max {k['max']:+.4f}")
ax.axhline(0.0, color="k", lw=0.5)
ax.set(xlabel="$\\Gamma_0 t_d$", ylabel="relative detected variance",
       title="Sub-cycle squeezing, half-cycle pump (Kizmann et al.)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. Certifying the sub-vacuum minimum through a balanced detector
#
# In a measurement the ratio rides on the detector (`eos_detection`). Each gate pulse gives a balanced signal whose
# variance, in units of the detected shot noise, is
#
# $$V(\tau) = 1 + \rho\,\eta\,R(\tau) + v_{\rm el} + (\epsilon\,\mathrm{RIN})^2\eta N,$$
#
# with $\rho$ the vacuum-to-shot-noise ratio, $\eta$ the efficiency, $v_{\rm el}$ the electronic noise and the
# laser's intensity noise RIN left by a common-mode rejection $\epsilon$. A campaign (`sample_eos_run`) calibrates
# the shot noise, takes a dark run and a vacuum reference, then the squeezed run at 64 delays with $10^6$ pulses each.
# The vacuum term is taken as 2 % of the shot noise, of the order of the measured one. `certify_eos` fits the expected
# $2\Omega_c$ modulation over all delays. Taking the smallest of the 64 noisy per-delay estimates instead would land
# far below the true minimum (a look-elsewhere bias).

# %%
from ultrafastq.atto_interferometry.eos_detection import (
    BalancedDetector, certify_eos, detected_variance, eos_certification_budget, sample_eos_run)

ev = eos_sampling_variance(1e8, squeeze_M=2.0, tau=np.linspace(0, 1 / 40e12, 64, endpoint=False))
R, tau_s, mod_f = ev["ratio"], ev["tau"], ev["modulation_frequency"]
det = BalancedDetector(efficiency=0.8, electronic_noise=0.05, common_mode_rejection=1e-3, laser_rin=1e-3,
                       shot_noise_calibration=1e-3)
parts = detected_variance(R, 0.02, 1e8, det)
print(f"per-pulse variance at the minimum: shot 1, field {parts['field'].min():.4f}, electronic {parts['electronic']:.3f}, "
      f"classical {parts['classical']:.1e}")

rng = np.random.default_rng(4)
run = sample_eos_run(R, 0.02, 1e8, 10**6, rng, det)
cert = certify_eos(run, tau_s, mod_f)
print(f"one campaign: fitted minimum {cert['ratio_min']:.3f} +- {cert['se']:.3f} (true {R.min():.3f}), z = {cert['z']:.1f} "
      f"against a critical {cert['z_critical']:.2f}, certified {cert['certified']}; smallest per-delay estimate "
      f"{run['ratio_hat'].min():.3f}")

fig, ax = plt.subplots()
ax.plot(tau_s * 1e15, run["ratio_hat"], "o", ms=3, label="per-delay estimates")
A = np.column_stack([np.ones_like(tau_s), np.cos(mod_f * tau_s), np.sin(mod_f * tau_s)])
ax.plot(tau_s * 1e15, A @ np.linalg.lstsq(A, run["ratio_hat"], rcond=None)[0], label="fit of the $2\\Omega_c$ modulation")
ax.plot(tau_s * 1e15, R, "k:", label="true $R(\\tau)$")
ax.axhline(1.0, color="k", lw=0.5)
ax.set(xlabel="gate delay (fs)", ylabel="$\\hat R(\\tau)$", title="One EOS campaign, M = 2, vacuum excess 2 % of shot noise")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The certification as `viz.draw` draws it (`results.Certification.from_test` of the campaign's result): the
# statistic $z$ = 17.4 against the test's own critical value, 2.02 (not the normal 1.645), and the p-value at the
# floor that the null sample resolves. The badge reads "certified at 95 %".

# %%
from ultrafastq.results import Certification

viz.draw(Certification.from_test(cert, test="certify_eos"))

# %% [markdown]
# `certify_eos` does not compare $z$ with the normal 1.645. For a vacuum field $z$ is shifted up for two reasons:
# - the debiased amplitude is never negative;
# - the reference's error enters at the fitted minimum, so a low minimum also gets a smaller error.
#
# The test therefore takes its critical value from the distribution of $z$ for a vacuum field, the least favourable
# classical case, computed from the campaign's own errors: 2.02 for this campaign.
#
# `eos_certification_budget` predicts the certification before any campaign. It returns the fitted minimum as an
# uncertain value whose budget lists each contribution, and the pulses per delay needed to reach that critical value,
# with this detector and with an ideal one. Repeating the campaign 400 times (seeded) tests the prediction.
#
# A vacuum field measured through a much noisier detector tests the guard rail. Classical noise adds the same variance
# at every delay and to the reference, so it cannot fake a dip. The false-certification rate over 1000 campaigns
# (4.4 %) lies within its standard error of 0.7 % of the nominal 5 %.

# %%
bud = eos_certification_budget(R, 0.02, 1e8, 10**6, tau_s, mod_f, det)
print(bud["ratio_min"])
for c in bud["ratio_min"].budget.contributions:
    print(f"  {c.name:70s} {c.low:.4f}")
print(f"expected z {bud['z_expected']:.1f} against a critical {bud['z_critical']:.2f}; pulses per delay for a 95 % "
      f"certification: {bud['pulses_needed']:.0f} (ideal detector {bud['pulses_needed_ideal_detector']:.0f})")

mins = np.array([certify_eos(sample_eos_run(R, 0.02, 1e8, 10**6, rng, det), tau_s, mod_f)["ratio_min"] for _ in range(400)])
predicted = float(np.hypot(bud["se_statistical"], bud["se_calibration"]))
print(f"400 campaigns: minimum {mins.mean():.3f} +- {mins.std(ddof=1):.3f}; predicted +- {predicted:.3f}")

noisy = BalancedDetector(efficiency=0.8, electronic_noise=0.5, common_mode_rejection=1e-2, laser_rin=1e-2)
false_rate = np.mean([certify_eos(sample_eos_run(np.ones(64), 0.02, 1e8, 10**6, rng, noisy), tau_s, mod_f)["certified"]
                      for _ in range(1000)])
print(f"vacuum field, heavy classical noise: {100 * false_rate:.1f} % of 1000 campaigns certified "
      f"(nominal 5 %, standard error {100 * np.sqrt(0.05 * 0.95 / 1000):.1f} %)")

# %% [markdown]
# ## 5. When does a squeezed gate help sensing?
#
# For a sensing measurement the noise per pulse matters. Squeezing lowers the field part $\rho\eta R_{\rm min}$ but
# not the shot noise, so the advantage in pulses needed is $(1 + \rho\eta + \dots)/(1 + \rho\eta R_{\rm min} + \dots)$.
# It reaches the undetected $1/R_{\rm min}$ only when the field noise dominates (`eos_sensing_budget_detected`).

# %%
from ultrafastq.atto_interferometry.eos_detection import eos_sensing_budget_detected

adv = {}
for rho in (0.02, 1.0, 1e9):
    adv[rho] = eos_sensing_budget_detected(0.5, rho, 1e8, squeeze_M=2.0)
    a = adv[rho]
    print(f"vacuum-to-shot ratio {rho:8.2g}: {a['shots_required']:5d} pulses with the squeezed field, {a['shots_vacuum_gate']:5d} "
          f"with vacuum; advantage {a['advantage']:.3f} (undetected limit {a['advantage_undetected']:.3f})")

# %% [markdown]
# ## Checks
#
# The shot noise is $N$ and the vacuum term scales as $l^2/w_0^2$; $R_{\rm min} = 0.36$ at $M = 2$ (the anchor);
# $e^{-2r}$ for perfect overlap; the Bose occupation 5.76 at 1 THz and 300 K; a zero normally ordered vacuum
# correlation, and a symmetric-normal difference of exactly the vacuum term; the Kizmann form odd and linear in $r$
# with a sub-vacuum dip. The campaign certifies the squeezed field. The 400-campaign spread matches the budget within
# 15 % (the record `detector_metrology`). False certifications of a vacuum field stay within two standard errors of the
# nominal 5 %, at a critical value above 1.645. The sensing advantage stays below 1.05 at a 2 % vacuum term and
# reaches $1/R_{\rm min}$ when the field noise dominates.

# %%
assert ref["shot_noise"] == 1e8 and abs(longer["eo_vacuum"] / ref["eo_vacuum"] - 4) < 1e-12
assert abs(tighter["eo_vacuum"] / ref["eo_vacuum"] - 4) < 1e-12
assert abs(ratio_min[2.0] - 0.36) < 0.005
for M in (0.5, 2.0, 4.0):
    assert abs(eos_sampling_variance(1e8, squeeze_M=M, mode_overlap=1.0)["ratio_min"] - (np.sqrt(M + 1) - np.sqrt(M)) ** 2) < 1e-12
assert abs(bose_occupation(1e12, 300) - 5.76) < 0.01
assert np.all(corr[(0, "normal")]["g1"] == 0.0) and abs(corr[(0, "symmetric")]["peak"] - 1) < 1e-9
assert np.allclose(corr[(300, "symmetric")]["g1"] - corr[(300, "normal")]["g1"], corr[(0, "symmetric")]["g1"], atol=1e-9)
for r, k in kiz.items():
    assert np.allclose(k["rdv"], -k["rdv"][::-1], atol=1e-12) and k["sub_vacuum"]
assert np.allclose(kiz[0.5]["rdv"], 5 * kiz[0.1]["rdv"], atol=1e-12)
assert cert["certified"] and not cert["reference_limited"] and abs(cert["ratio_min"] - R.min()) < 3 * cert["se"]
assert run["ratio_hat"].min() < cert["ratio_min"]
assert abs(mins.std(ddof=1) / predicted - 1) < 0.15 and abs(mins.mean() - R.min()) < 3 * mins.std(ddof=1) / np.sqrt(mins.size)
assert abs(false_rate - 0.05) < 2 * np.sqrt(0.05 * 0.95 / 1000) and cert["z_critical"] > 1.645
assert adv[0.02]["advantage"] < 1.05 and abs(adv[1e9]["advantage"] / adv[1e9]["advantage_undetected"] - 1) < 1e-3
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - EOS samples the field within a cycle; its variance holds the gate's shot noise, the vacuum field and any excess.
#   A squeezed mode gives a $2\Omega_c$ modulation whose minimum, at $M = 2$ and overlap 0.712, is 36 % of vacuum.
# - Symmetric ordering keeps the vacuum's correlation; normal ordering removes it. Half-cycle pumping squeezes within
#   a cycle (Kizmann et al.).
# - Through a real detector, a fit of the modulation certifies the minimum, with a budget that Monte Carlo confirms.
#   The critical value comes from a vacuum field's own distribution of $z$, so classical noise neither fakes a dip nor
#   certifies more often than the nominal rate.
# - Squeezing pays for sensing only when the field noise rivals the shot noise.
# - Next: quantum limits of timing ([3.8](08_quantum_timing.ipynb)).
# - Related: detectors and statistical inference, [chapter 7](../07_detection_inference_evidence/README.md).
