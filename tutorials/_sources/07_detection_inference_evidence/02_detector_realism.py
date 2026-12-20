# %% [markdown]
# A detector that is only lossy is a kind detector: loss leaves $g^{(2)}$ unchanged and never fakes a quantum
# signature. Real counters and homodyne detectors do more. The library puts their main imperfections into the
# POVMs of `ultrafastq.povm`, each as a channel in the place the physics puts it:
#
# - **prompt optical crosstalk**: a detected photon triggers a neighbouring pixel with probability $p$, so the count is
#   $K = N + \mathrm{Bin}(N, p)$;
# - **saturation and pile-up**: counts above a ceiling are reported at the ceiling; an electron counter with a finite
#   dead time registers $N$ arriving particles with efficiency $\eta_N = 1/[1 + (N-1)/N_d]$;
# - **finite resolution**: a photon-number-resolving detector assigns $n$ photons to $m$ counts with a confusion matrix
#   $A_{nm}$, which can sometimes be inverted (unfolded) and sometimes cannot;
# - **homodyne mode mismatch and electronic noise**: a local oscillator with amplitude overlap $\xi$ is a loss
#   $\eta\xi^2$, and the electronics add a variance $\epsilon/2$.
#
# The lesson of this notebook: crosstalk makes classical light look *more* noisy, saturation makes it look *less*
# noisy than Poisson, a false sign of nonclassicality, so the detector model belongs in every witness.
#
# **You will learn**
# - the closed forms of crosstalk and saturation and how they bias the Mandel parameter $Q = (\mathrm{Var}\,n - \bar n)/\bar n$;
# - how the full PNR chain is ordered (efficiency, crosstalk, saturation, resolution) and where it refuses;
# - how to unfold a confusion matrix, and why a saturating detector cannot be unfolded;
# - how mode mismatch and electronic noise cap the squeezing a homodyne detector can report.
#
# Library modules used: `ultrafastq.povm`, `ultrafastq.measure` (`response`, `detectors`, `schemes`), `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson
import ultrafastq as uq
from ultrafastq import povm
from ultrafastq.capability import UnsupportedCapability
from ultrafastq.measure import PNRDetector, SNSPDResponse, SPADResponse, TESResponse, squeezing_measurement
from ultrafastq.states import GaussianState, coherent_pn
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")


def mandel_q(p):
    """Mandel Q of a count distribution p(k), k = 0, 1, 2, ..."""
    k = np.arange(p.size)
    m = k @ p
    return float((k**2 @ p - m * m - m) / m)

# %% [markdown]
# The detector this notebook builds up to, as its card: a photon-number-resolving detector of efficiency 0.9 and
# resolution $\sigma$ = 0.25, with crosstalk 0.1 and a saturation at 6 counts, read out to 30 counts
# (`povm.from_pnr`; §3 measures coherent light with it). The card prints the detector and the two imperfections as
# `from_pnr` recorded them, and its one pre-channel, the efficiency, a loss on the state; crosstalk, saturation and
# the resolution act in its kernel, in that order.

# %%
pnr_det = PNRDetector(efficiency=0.9, resolution_sigma=0.25)
pnr_chain = povm.from_pnr(pnr_det, 30, crosstalk=0.1, saturation=6)
viz.draw(pnr_chain)

# %% [markdown]
# ## 1. Crosstalk: a Poisson count turns super-Poissonian
#
# With $K = N + \mathrm{Bin}(N, p)$ the moments are $\langle K\rangle = (1+p)\langle N\rangle$ and
# $\mathrm{Var}\,K = (1+p)^2\,\mathrm{Var}\,N + p(1-p)\langle N\rangle$. For Poisson light the Mandel parameter becomes
# $Q = 2p/(1+p)$, whatever the mean: a classical source looks bunched.

# %%
lam = 3.0
pn = poisson.pmf(np.arange(60), lam)
print(f"{'p_ct':>5s} {'<K>':>8s} {'(1+p)lam':>9s} {'Var K':>8s} {'closed form':>11s} {'Q':>7s} {'2p/(1+p)':>9s}")
for p_ct in (0.0, 0.05, 0.15, 0.3):
    pk = povm.crosstalk_channel(pn, p_ct)
    k = np.arange(pk.size)
    m, v = k @ pk, k**2 @ pk - (k @ pk) ** 2
    print(f"{p_ct:5.2f} {m:8.4f} {(1 + p_ct) * lam:9.4f} {v:8.4f} {(1 + p_ct)**2 * lam + p_ct * (1 - p_ct) * lam:11.4f} "
          f"{round(mandel_q(pk), 10) + 0.0:7.4f} {2 * p_ct / (1 + p_ct):9.4f}")

# %% [markdown]
# ## 2. Saturation and pile-up: a Poisson count turns sub-Poissonian
#
# A counter that reports every count at or above $n_{\rm sat}$ as $n_{\rm sat}$ keeps the total probability but
# compresses the upper tail, which lowers the variance below the mean. An electron counter with pile-up
# (`povm.from_electron_counter`, the multi-hit model of a delay-line detector, saturating near $N_d$ detected
# particles) does the same smoothly. Both give a Fano factor $\mathrm{Var}/\mathrm{mean} < 1$ for Poisson input,
# which without the detector model would read as antibunched, nonclassical light.

# %%
print("saturation of a Poisson count:")
for n_sat in (8, 6, 4):
    for lam_s in (2.0, 4.0):
        ps = povm.saturate(poisson.pmf(np.arange(60), lam_s), n_sat)
        print(f"  n_sat = {n_sat}, mean {lam_s}: total probability {ps.sum():.12f}, reported mean "
              f"{np.arange(ps.size) @ ps:.3f}, Q = {mandel_q(ps):+.3f}")

lams = np.linspace(1, 120, 40)
fano, counters = {}, {}
for Nd in (10.0, 30.0, 100.0):
    counter = counters[Nd] = povm.from_electron_counter(400, multi_hit=Nd)
    fano[Nd] = [povm.count_moments(counter.probability(poisson.pmf(np.arange(401), lm)))["fano"] for lm in lams]
print("pile-up, mean 60 arriving electrons: Fano factor",
      ", ".join(f"{f[int(np.argmin(abs(lams - 60)))]:.3f} (N_d = {Nd:g})" for Nd, f in fano.items()))

# %%
fig, ax = plt.subplots()
for Nd, f in fano.items():
    ax.plot(lams, f, label=f"$N_d$ = {Nd:g}")
ax.axhline(1.0, color="k", ls="--", lw=1, label="Poisson (no pile-up)")
ax.set(xlabel="mean number of arriving electrons", ylabel="Fano factor of the recorded counts",
       title="Pile-up makes Poisson input look sub-Poissonian")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The counter of $N_d$ = 30 as the `povm_elements` view draws its elements, for up to 60 arriving electrons (the
# mean printed above). The recorded count follows the arrivals at first and then bends over: 7.7 on average for 10
# electrons, 15.3 for 30 and 20.2 for 60. Each recorded count also spreads over more arrival numbers: the
# probability of recording 16 exceeds 5 % for every arrival number from 21 to 60. These compressed upper counts are
# the narrowed distributions of the plot above.

# %%
viz.mechanism(counters[30.0], "povm_elements", n_max=60)

# %% [markdown]
# ## 3. The photon-number-resolving chain and where it refuses
#
# `povm.from_pnr` orders the imperfections as the physics does: efficiency (a loss on the state), then crosstalk on
# the detected photons, then saturation of the counts, then the resolution's assignment matrix on what is read out.
# Without a saturation, counts that crosstalk pushes above the detector's range would be silently lost; the POVM
# refuses instead and names the fix.

# %%
coh = coherent_pn(np.sqrt(3.0), 14)
coh = coh / coh.sum()
for ct, sat in ((0.0, None), (0.1, None), (0.1, 6)):
    q = povm.from_pnr(pnr_det, 30, crosstalk=ct, saturation=sat).probability(coh)
    print(f"crosstalk {ct:.1f}, saturation {str(sat):>4s}: mean count {np.arange(q.size) @ q:.3f}, Q = {mandel_q(q):+.3f}")
try:
    povm.from_pnr(pnr_det, 8, crosstalk=0.3).probability(coherent_pn(2.0, 8) / coherent_pn(2.0, 8).sum())
except ValueError as err:
    print("refused:", err)

R = povm.pnr_response_matrix(PNRDetector(efficiency=1.0, resolution_sigma=0.3), 12, crosstalk=0.05, saturation=8)
print(f"response matrix R[observed, true] for heralding: shape {R.shape}, columns sum to one within "
      f"{np.abs(R.sum(axis=0) - 1).max():.1e}")

# %% [markdown]
# The chain of the third line, `pnr_chain` of the opening card, as the `povm_elements` view draws it for the photon
# numbers of the coherent state ($n \le 14$). Up to $n = 5$ the reported count follows $n$, spread by the resolution
# and pushed up by crosstalk. From $n = 6$ on the counts pile into the saturation: $\Pi_6(n)$ is about 0.95 from
# $n = 9$ on, and the resolution reads the rest as 5 or 7. For this coherent light (mean 3) crosstalk's excess and
# saturation's deficit nearly cancel: $Q = +0.007$.

# %%
viz.mechanism(pnr_chain, "povm_elements", n_max=14)

# %% [markdown]
# ## 4. Finite resolution: confusion matrices and unfolding
#
# A transition-edge sensor (TES) measures the energy of the absorbed photons; its resolution blurs the assignment as
# $\Delta E\sqrt n$. `TESResponse.confusion` returns the row-stochastic matrix $P(m \mid n)$, `bias` the distortion of
# the reported mean, variance and $g^{(2)}$, and `invert` unfolds measured frequencies back to the incident
# distribution (non-negative regularized least squares, or expectation maximization) with a report of the condition
# number and the residual. Here the input is Poisson with mean 2, and the "measurement" is 20 000 sampled shots.

# %%
pin = poisson.pmf(np.arange(13), 2.0)
pin = pin / pin.sum()
rng = np.random.default_rng(0)
unfolded, reports = {}, {}
print(f"{'dE/E':>5s} {'g2 bias':>8s} {'cond':>6s} {'unfolded max error':>19s} {'raw max error':>14s}")
for res in (0.08, 0.15, 0.25):
    C = TESResponse(efficiency=0.95, energy_resolution=res).confusion(12)
    counts = rng.multinomial(20000, C.apply(pin)) / 20000
    est, rep = C.invert(counts, method="tikhonov", regularization=1e-6)
    unfolded[res], reports[res] = est, rep
    print(f"{res:5.2f} {C.bias(pin)['g2_bias']:+8.4f} {rep.condition_number:6.2f} {np.abs(est - pin).max():19.4f} "
          f"{np.abs(counts - pin).max():14.4f}")

tes_sat = TESResponse(efficiency=0.95, energy_resolution=0.08, saturation_n=6, compression=0.5)
saturating = tes_sat.confusion(12)
try:
    saturating.invert(saturating.apply(pin))
except UnsupportedCapability as err:
    print("refused:", err)
print(f"what can be reported instead, the bias: g2 {saturating.bias(pin)['g2_in']:.4f} -> "
      f"{saturating.bias(pin)['g2_out']:.4f}")

# %% [markdown]
# The unfolding at $\Delta E/E$ = 0.25 as `viz.draw` draws its report: the frequencies of the 20 000 sampled shots
# (bars), the unfolded distribution (points) and the incident Poisson(2) (dashed), with the report's condition
# number 9.65 and residual $5.7\times10^{-5}$, and the largest deviation from the truth, 0.0052. The badge reads "?
# no validity statement": `ConfusionMatrix.invert` states none.

# %%
viz.draw(reports[0.25], truth=pin, truth_label="incident Poisson(2)")

# %% [markdown]
# The saturating sensor as its card: $\Delta E/E$ = 0.08 and a saturation from $n = 6$ with compression 0.5. Its
# inset, the confusion matrix to $n = 10$ (the card's own range), shows why `invert` refuses: above $n = 6$ each
# further photon adds half a count, so two incident numbers share one reported count, and the matrix to $n = 12$ has
# rank 11 of 13. The calibrations under it are the TES's of §6.

# %%
viz.draw(tes_sat)

# %% [markdown]
# ## 5. Homodyne: mode mismatch is loss, electronic noise adds variance
#
# A local oscillator whose mode overlaps the signal's with amplitude $\xi$ measures only the matched part; the rest
# beats with nothing and adds vacuum, so mismatch acts as the loss $\eta\xi^2$. The electronics add
# $\epsilon\times\tfrac12$ (in vacuum units) on top:
# $$V_{\rm meas} = \eta\xi^2 V + \tfrac12(1 - \eta\xi^2) + \tfrac12\epsilon .$$
# Two routes of the library compute the mismatch: the POVM `from_homodyne(..., mode_overlap=xi)` and
# `measure.squeezing_measurement(state, mode_overlap=xi)` through the mode filter of `ultrafastq.modes`, with the same
# amplitude overlap $\xi$ (its `lo_overlap` is the power overlap $\xi^2$). The plot shows
# how much of a 10 dB squeezed source survives.

# %%
r10 = np.log(10) / 2                                      # e^{-2r} = 0.1: 10 dB of squeezing
src = GaussianState.squeezed_vacuum(r10)
xg = np.linspace(-10, 10, 4001)


def measured_db(eta, xi, eps):
    p = povm.from_homodyne(0.0, xg, efficiency=eta, mode_overlap=xi, excess_noise=eps).probability(src)
    return 10 * np.log10(np.trapezoid(xg**2 * p, xg) / 0.5)


def closed_db(eta, xi, eps):
    e2 = eta * xi**2
    return 10 * np.log10((e2 * 0.5 * np.exp(-2 * r10) + 0.5 * (1 - e2) + 0.5 * eps) / 0.5)


route_a = measured_db(0.9, 0.95, 0.0)
route_b = squeezing_measurement(src, mode_overlap=0.95, efficiency=0.9)["squeezing_db"]
print(f"eta 0.9, overlap 0.95: POVM {route_a:.4f} dB, squeezing_measurement {route_b:.4f} dB, "
      f"closed form {closed_db(0.9, 0.95, 0.0):.4f} dB")
print(f"... with electronic noise eps = 0.1 (the electronics 10 dB below shot noise): {measured_db(0.9, 0.95, 0.1):.3f} dB")

xis = np.linspace(0.8, 1.0, 21)
fig, ax = plt.subplots()
for eps, ls in ((0.0, "-"), (0.05, "--"), (0.1, ":")):
    ax.plot(xis, [measured_db(0.95, xi, eps) for xi in xis], ls, label=rf"$\epsilon$ = {eps}")
ax.axhline(-10, color="k", lw=0.8)
ax.set(xlabel=r"local-oscillator amplitude overlap $\xi$", ylabel="measured squeezing (dB)",
       title=r"10 dB source, $\eta$ = 0.95: what the detector reports")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 6. Every parameter needs its calibration
#
# The response models of `ultrafastq.measure` declare which parameters must be calibrated, by which route and to
# what accuracy; the next notebook carries out two of these calibrations.

# %%
for model in (TESResponse(), SPADResponse(), SNSPDResponse()):
    for c in model.calibration_requirements():
        print(f"{type(model).__name__:14s} {c.parameter:24s} {c.accuracy:>14s}  via {c.route}")

# %% [markdown]
# The SPAD and SNSPD models as their cards, at the defaults the loop uses: each prints its parameters (times in ns
# and ps, rates in Hz) and the calibrations they need; the TES's are on its card in §4.

# %%
display(viz.draw(SPADResponse()), viz.draw(SNSPDResponse()))

# %% [markdown]
# ## Checks
#
# The crosstalk moments and $Q = 2p/(1+p)$, probability conservation and the negative $Q$ of saturation, the pile-up
# Fano factor below one, the PNR refusal, the unfolding within the shot noise, the refusal of the saturating TES, and
# the homodyne mismatch by two routes against the closed form.

# %%
for p_ct in (0.05, 0.15, 0.3):
    pk = povm.crosstalk_channel(pn, p_ct)
    k = np.arange(pk.size)
    assert abs(k @ pk - (1 + p_ct) * lam) < 1e-10 and abs(pk.sum() - 1) < 1e-12
    assert abs(k**2 @ pk - (k @ pk) ** 2 - ((1 + p_ct) ** 2 * lam + p_ct * (1 - p_ct) * lam)) < 1e-9
    assert abs(mandel_q(pk) - 2 * p_ct / (1 + p_ct)) < 1e-9
ps = povm.saturate(poisson.pmf(np.arange(60), 4.0), 6)
assert abs(ps.sum() - 1) < 1e-12 and ps.size == 7 and mandel_q(ps) < -0.2
assert all(max(f) < 1.0 for f in fano.values())
assert np.abs(R.sum(axis=0) - 1).max() < 1e-9
for res, est in unfolded.items():
    assert np.abs(est - pin).max() < 0.01                       # within the multinomial noise of 20 000 shots
try:
    saturating.invert(saturating.apply(pin))
    refused = False
except UnsupportedCapability:
    refused = True
assert refused
assert abs(route_a - route_b) < 1e-9 and abs(route_a - closed_db(0.9, 0.95, 0.0)) < 1e-9
assert abs(measured_db(0.9, 0.95, 0.1) - closed_db(0.9, 0.95, 0.1)) < 1e-9
assert measured_db(1.0, 1.0, 0.0) < -9.99
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Crosstalk adds counts: Poisson light gets $Q = 2p/(1+p) > 0$. Saturation and pile-up remove counts from the top:
#   Poisson light gets $Q < 0$, a false nonclassicality signal unless the detector is modelled.
# - `povm.from_pnr` orders efficiency, crosstalk, saturation and resolution, and refuses to lose counts silently;
#   `pnr_response_matrix` gives the counter's response for heralding (notebook 7.4).
# - A confusion matrix of good condition can be unfolded; a saturating one cannot, and the library says so and
#   reports the bias instead.
# - Mode mismatch is loss $\eta\xi^2$ and electronic noise adds $\epsilon/2$: a 10 dB source reads below 6 dB at 90 %
#   efficiency and 95 % overlap.
# - Next: spectrometers as detectors, absolute calibration and detector tomography (7.3).
