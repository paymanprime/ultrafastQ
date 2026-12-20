# %% [markdown]
# How precisely can an attosecond pulse train mark time? Classically, as precisely as the carrier phase is known.
# Quantum mechanically, the phase of a light field with $\bar n$ photons cannot be known better than the number-phase
# limit $\Delta\varphi = 1/(2\sqrt{\bar n})$ for coherent light. A train of harmonics $q\omega$ therefore has a
# quantum-limited timing jitter. The harmonics share one composite pulse mode $b \propto \sum_q \alpha_q a_q$, and
# its phase quadrature sets the timing:
#
# $$\Delta t = \frac{\Delta P_b}{\sqrt2\,|\beta|\,\omega_{\rm eff}},\qquad
# \omega_{\rm eff} = \frac{\sum_q q\omega|\alpha_q|^2}{\sum_q|\alpha_q|^2},\qquad |\beta|^2 = \sum_q|\alpha_q|^2,$$
#
# which for coherent harmonics ($\Delta P_b^2 = 1/2$) is $\Delta t = 1/(2|\beta|\omega_{\rm eff})$. Squeezing the phase
# of the composite mode lowers it by $e^{-r}$, at the cost of the train's intensity noise. This notebook computes
# these limits (`comb_timing_jitter`), then two other quantum-noise protocols of attosecond science: Hong-Ou-Mandel
# timing of two sources, and transient absorption of a stochastic XUV field.
#
# **You will learn**
# - the timing jitter of a harmonic comb at the number-phase limit, and its scaling with photon number and frequency;
# - how phase or amplitude squeezing of the pulse mode trades timing noise against intensity noise in each burst;
# - the visibility of an attosecond Hong-Ou-Mandel dip for single photons, coherent and thermal light;
# - how transient absorption retrieves the generated field of a zero-mean XUV field (Mor et al., preprint).
#
# Library modules used: `ultrafastq.atto_interferometry`, `ultrafastq.gaussian_multimode`, `ultrafastq.states`,
# `ultrafastq.measure`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

W = 0.057                   # driver frequency, 800 nm (a.u.)
AU_AS = 24.188843

# %% [markdown]
# ## 1. One harmonic at the number-phase limit
#
# A single coherent harmonic H17 with $|\alpha| = 3$ (9 photons). `comb_timing_jitter` returns
# $1/(2|\alpha|\,17\omega)$. An independent route samples the Wigner function of the same state, reads the phase of
# each sample, and converts the spread of the phase into time.

# %%
from ultrafastq.atto_interferometry import comb_timing_jitter
from ultrafastq.gaussian_multimode import MultimodeGaussianState

single = MultimodeGaussianState.vacuum(1).displace([3.0])
dt1 = comb_timing_jitter(single, W, [17])["timing_jitter"]
rng = np.random.default_rng(0)
xs = rng.multivariate_normal(single.mean, single.cov, size=400000)
phase_rms = float(np.std(np.arctan2(xs[:, 1], xs[:, 0])))
print(f"H17, |alpha| = 3: timing jitter {dt1 * AU_AS:.3f} as; number-phase limit 1/(2|alpha| 17 omega) = "
      f"{AU_AS / (2 * 3 * 17 * W):.3f} as; Wigner samples: phase rms {phase_rms:.4f} rad -> {phase_rms / (17 * W) * AU_AS:.3f} as")

# %% [markdown]
# The harmonic's state as `phase_space` draws it: the coherent state of H17 with $|\alpha| = 3$, a disc of the
# vacuum's size centred at $x = 3\sqrt2$. Its angular width, the phase spread $1/(2|\alpha|) = 0.17$ rad, is the
# number-phase limit that the timing jitter converts into time.

# %%
viz.mechanism(single, "phase_space")

# %% [markdown]
# ## 2. A comb of harmonics
#
# Five coherent harmonics H11-H19 with amplitudes 3, 4, 4, 3, 2. The timing jitter follows
# $1/(2|\beta|\omega_{\rm eff})$: it falls as $1/\sqrt{\bar n}$ with the total photon number, and the highest orders
# help most because $\omega_{\rm eff}$ weights them by intensity.

# %%
orders = np.array([11, 13, 15, 17, 19])
amps = np.array([3.0, 4.0, 4.0, 3.0, 2.0])
comb = MultimodeGaussianState.vacuum(5).displace(amps)
res = comb_timing_jitter(comb, W, orders)
w_eff = float(np.sum(orders * W * amps**2) / np.sum(amps**2))
print(f"comb H11-H19: {np.sum(amps**2):.0f} photons, omega_eff = {res['omega_eff'] / W:.3f} omega (closed form "
      f"{w_eff / W:.3f}), |beta| = {res['mean_amplitude']:.3f}; jitter {res['timing_jitter'] * AU_AS:.3f} as "
      f"(closed form {AU_AS / (2 * np.sqrt(np.sum(amps**2)) * w_eff):.3f} as)")

scale = np.logspace(0, 3, 13)
jit = np.array([comb_timing_jitter(MultimodeGaussianState.vacuum(5).displace(s * amps), W, orders)["timing_jitter"] for s in scale])
n_tot = scale**2 * np.sum(amps**2)
slope = float(np.polyfit(np.log(n_tot), np.log(jit), 1)[0])
fig, ax = plt.subplots()
ax.plot(n_tot, jit * AU_AS, "o-", label="comb_timing_jitter")
ax.plot(n_tot, AU_AS / (2 * np.sqrt(n_tot) * w_eff), "k:", label="$1/(2\\sqrt{\\bar n}\\,\\omega_{eff})$")
ax.set(xscale="log", yscale="log", xlabel="photons in the comb", ylabel="timing jitter (as)",
       title="Quantum-limited timing of a coherent harmonic comb")
ax.legend(fontsize=8)
fig.tight_layout()
print(f"log-log slope {slope:.4f}")

# %% [markdown]
# ## 3. Squeezing the pulse mode
#
# Squeezing each harmonic in its phase quadrature squeezes the composite mode too. The timing jitter falls by $e^{-r}$;
# squeezing the amplitude instead raises it by $e^{r}$. The price shows in the intensity of the train. With
# `times`, the function also returns the mean photon number $\bar n(t)$ of the comb's field and its variance at each
# time. A coherent comb is Poissonian at every time, $\mathrm{Var}\,n(t) = \bar n(t)$. An amplitude-squeezed comb is
# sub-Poissonian at the burst; a phase-squeezed one is super-Poissonian there. Number and phase cannot both be quiet.

# %%
from ultrafastq.states import GaussianState


def squeezed_comb(r, quadrature):
    phi = np.pi / 2 if quadrature == "phase" else 0.0                       # squeeze p (phase) or x (amplitude)
    return MultimodeGaussianState.from_single_modes([GaussianState.squeezed_vacuum(r, phi=phi).displaced(a) for a in amps])


r_grid = np.linspace(0, 1.0, 11)
ratio_phase = [comb_timing_jitter(squeezed_comb(r, "phase"), W, orders)["timing_jitter"] / res["timing_jitter"] for r in r_grid]
ratio_amp = [comb_timing_jitter(squeezed_comb(r, "amplitude"), W, orders)["timing_jitter"] / res["timing_jitter"] for r in r_grid]
print(f"r = 0.7: phase squeezing x{ratio_phase[7]:.4f} (e^-r = {np.exp(-0.7):.4f}), amplitude squeezing x{ratio_amp[7]:.4f} "
      f"(e^r = {np.exp(0.7):.4f})")

times = np.linspace(-0.5 * np.pi / W, 0.5 * np.pi / W, 201)                 # one half-cycle around a burst
fano = {}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
axes[0].plot(r_grid, ratio_phase, "o-", label="phase squeezed")
axes[0].plot(r_grid, ratio_amp, "s-", label="amplitude squeezed")
axes[0].plot(r_grid, np.exp(-r_grid), "k:", lw=1)
axes[0].plot(r_grid, np.exp(r_grid), "k:", lw=1)
axes[0].set(yscale="log", xlabel="squeezing r of each harmonic", ylabel="jitter / coherent jitter", title="Timing jitter")
axes[0].legend(fontsize=8)
for name, st in (("coherent", comb), ("amplitude squeezed, r = 0.7", squeezed_comb(0.7, "amplitude")),
                 ("phase squeezed, r = 0.7", squeezed_comb(0.7, "phase"))):
    out = comb_timing_jitter(st, W, orders, times=times)
    fano[name] = (out["intensity_var"] / out["intensity_mean"], out["intensity_mean"])
    axes[1].plot(times * AU_AS, fano[name][0], label=name)
ax2 = axes[1].twinx()
ax2.plot(times * AU_AS, fano["coherent"][1], "k:", lw=0.8)
ax2.set_ylabel("mean photons $\\bar n(t)$ (dotted)")
ax2.grid(False)
axes[1].set(yscale="log", xlabel="time from the burst (as)", ylabel="Fano factor Var $n$/$\\bar n$", title="Intensity noise of the burst")
axes[1].legend(fontsize=7, loc="lower left")
fig.tight_layout()
k0 = int(np.argmin(np.abs(times)))
print("Fano factor at the burst peak: " + ", ".join(f"{k} {v[0][k0]:.3f}" for k, v in fano.items()))

# %% [markdown]
# One harmonic of the phase-squeezed comb, H17 at $r = 0.7$ (mode 3 of the five), as `phase_space` draws it:
# narrowed in phase by $e^{-0.7} = 0.50$ and stretched in amplitude by $e^{0.7}$, the trade that the
# super-Poissonian burst above shows.

# %%
viz.mechanism(squeezed_comb(0.7, "phase"), "phase_space", mode=3)

# %% [markdown]
# ## 4. Attosecond Hong-Ou-Mandel timing
#
# Two sources meet on a beam splitter. If their photons are indistinguishable, they leave together and the
# coincidences vanish: the Hong-Ou-Mandel dip. Its width is the coherence time, and its steepest slope sets the
# timing sensitivity (Lyons et al., 2018). `attosecond_hom` takes the photon-number distributions of the two sources
# and a mode overlap that falls as $e^{-(\tau/\tau_c)^2}$, here with $\tau_c = 300$ as. Its visibility separates the
# light: 1 for single photons, at most 1/2 for coherent light, 1/3 for thermal light. A visibility above 1/2
# certifies non-classical light.

# %% [markdown]
# The interferometer as `viz.setup` draws it, in the single-photon case: two sources of one photon each, one delayed
# by $\tau$, meet on a beam splitter whose outputs go to two click detectors, and the coincidence unit is the model
# of `attosecond_hom` (coherence time $\tau_c$ = 300 as). Elements marked ° are drawn for orientation and not
# modelled.

# %%
from ultrafastq.measure import ClickDetector

coincidences = viz.modelled("coincidences", by="ultrafastq.atto_interferometry.attosecond_hom", glyph="unit",
                            takes=("signal",), tau_c="300 as")
viz.setup((viz.sources.state(pn=[0.0, 1.0], label="source A"),
           viz.arm(viz.sources.state(pn=[0.0, 1.0], label="source B"), viz.optics.delay_stage(label="τ"))),
          viz.optics.beam_splitter(), [viz.arm(ClickDetector()), viz.arm(ClickDetector())], coincidences)

# %%
from ultrafastq.atto_interferometry import attosecond_hom

delays = np.linspace(-1000, 1000, 401) / AU_AS
n_max = 30
poisson = np.exp(-0.1) * np.array([0.1**n / np.prod(np.arange(1, n + 1)) for n in range(n_max)])
thermal = (1 / 1.1) * (0.1 / 1.1) ** np.arange(n_max)
sources = {"single photons": np.array([0.0, 1.0]), "coherent, 0.1 photons": poisson, "thermal, 0.1 photons": thermal}
hom = {}
fig, ax = plt.subplots()
for name, pn in sources.items():
    hom[name] = attosecond_hom(pn, pn, delays, 300.0 / AU_AS)
    h = hom[name]
    ax.plot(delays * AU_AS, h["coincidence"] / h["baseline"], label=f"{name}: V = {h['visibility']:.3f}")
    print(f"{name:22s}: visibility {h['visibility']:.4f}; steepest slope {h['max_slope'] / h['baseline'] / AU_AS * 100:.3f} % per as")
ax.set(xlabel="delay between the sources (as)", ylabel="coincidences / distinguishable", title="Attosecond Hong-Ou-Mandel dip")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. Transient absorption of a stochastic XUV field
#
# BSV-perturbed harmonics give half-integer XUV lines whose field has zero mean: every shot has a random phase.
# Mor et al. (a preprint) show that attosecond transient absorption still sees them. The IR-dressed medium makes a
# generated field $E_{\rm gen} = \alpha(\Delta t)E_{\rm in}$ that copies the input on every shot, with
# $\alpha = \alpha_0 e^{i(2\omega_{\rm IR}\Delta t + \varphi_0)}$. So the measured
# $\langle|E_{\rm in} + E_{\rm gen}|^2\rangle$ oscillates with the delay through the field-field covariance. From the
# fitted mean $D$ and $2\omega_{\rm IR}$ amplitude $A$ of the signal, the generated power follows exactly:
# $\langle|E_{\rm gen}|^2\rangle = \tfrac12\left(D - \sqrt{D^2 - A^2}\right) = P_{\rm in}\alpha_0^2$.
# `stochastic_ata` is the analytic limit of the shot-resolved simulation with dressed helium in
# `atto_interferometry.transient_absorption`. A six-wave-mixing term adds a $4\omega_{\rm IR}$ line. In time, the
# half-integer comb is a train of bursts that repeats with the inverse tooth spacing.

# %%
from ultrafastq.atto_interferometry import stochastic_ata

dt = np.linspace(0, 4 * 2 * np.pi / W, 400)
four = stochastic_ata(dt, W, alpha0=0.15, power_in=1.0)
six = stochastic_ata(dt, W, alpha0=0.15, power_in=1.0, six_wave=0.03)
print(f"four-wave mixing: 2w amplitude {four['amp_2w']:.4f} (2 P alpha0 = 0.3), 4w amplitude {four['amp_4w']:.1e}; "
      f"generated power retrieved {four['e_gen_power_retrieved']:.6f} (P alpha0^2 = {four['e_gen_power_true']:.6f})")
print(f"with six-wave mixing: 4w amplitude {six['amp_4w']:.4f} (2 P alpha6 = 0.06); provenance {four['provenance']}")
comb_ata = stochastic_ata(dt, W, comb_orders=[12.5, 13.5, 14.5, 15.5, 16.5], omega0=W)
print(f"half-integer comb H12.5-H16.5: the burst train repeats every {comb_ata['train_period']:.3f} a.u. "
      f"(2 pi / tooth spacing = {comb_ata['train_period_expected']:.3f} a.u., one IR cycle)")
fig, ax = plt.subplots()
ax.plot(dt / (2 * np.pi / W), four["signal"], label="four-wave mixing")
ax.plot(dt / (2 * np.pi / W), six["signal"], "--", label="with six-wave mixing ($\\alpha_6$ = 0.03)")
ax.set(xlabel="XUV-IR delay (IR cycles)", ylabel="transmitted XUV (units of $P_{in}$)", title="Stochastic transient absorption")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The single-harmonic jitter at the number-phase limit (and within 2 % of the Wigner-sampled phase spread), the comb's
# closed form and its $\bar n^{-1/2}$ scaling, the squeezing factors $e^{\mp r}$, a Poissonian coherent comb with a
# sub-Poissonian amplitude-squeezed burst, the Hong-Ou-Mandel visibilities 1, 1/2 and 1/3, and the exact retrieval of
# the generated power.

# %%
assert abs(dt1 - 1 / (2 * 3 * 17 * W)) < 1e-12
assert abs(phase_rms / (17 * W) / dt1 - 1) < 0.02
assert abs(res["omega_eff"] - w_eff) < 1e-12 and abs(res["timing_jitter"] - 1 / (2 * np.sqrt(np.sum(amps**2)) * w_eff)) < 1e-12
assert abs(slope + 0.5) < 1e-6
assert np.allclose(ratio_phase, np.exp(-r_grid), atol=1e-9) and np.allclose(ratio_amp, np.exp(r_grid), atol=1e-9)
assert np.allclose(fano["coherent"][0], 1.0, atol=1e-9)
assert fano["amplitude squeezed, r = 0.7"][0][k0] < 0.5 < 2 < fano["phase squeezed, r = 0.7"][0][k0]
assert abs(hom["single photons"]["visibility"] - 1) < 1e-12
assert abs(hom["coherent, 0.1 photons"]["visibility"] - 0.5) < 0.01 and abs(hom["thermal, 0.1 photons"]["visibility"] - 1 / 3) < 0.01
assert abs(four["e_gen_power_retrieved"] - 0.15**2) < 1e-12 and abs(four["amp_2w"] - 0.3) < 1e-9
assert abs(six["amp_4w"] - 0.06) < 1e-9
assert abs(comb_ata["train_period"] - 2 * np.pi / W) < 1e-3
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A coherent harmonic comb has a timing jitter $1/(2|\beta|\omega_{\rm eff})$: the number-phase limit of its
#   composite pulse mode. It falls as $\bar n^{-1/2}$.
# - Phase squeezing the pulse mode lowers the jitter by $e^{-r}$ and makes each burst's intensity super-Poissonian;
#   amplitude squeezing does the opposite.
# - Hong-Ou-Mandel visibilities above 1/2 certify non-classical sources; the dip's slope is the timing handle.
# - Transient absorption retrieves the generated field of a zero-mean XUV field from the delay oscillation.
# - Next: streaking, which reads the quadratures of the dressing field from photoelectron momenta
#   ([3.9](09_quantum_streaking.ipynb)).
# - Related: the shot-to-shot jitter of bursts from a fluctuating driver, the showcase [3.13](13_showcase_attosecond_metrology.ipynb).
