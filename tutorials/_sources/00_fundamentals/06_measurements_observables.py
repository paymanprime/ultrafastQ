# %% [markdown]
# A measurement in ultrafastQ is a `POVM`: an ordered tuple of *pre-channels* (efficiency, mode mismatch, timing
# jitter, electronic noise) followed by an *outcome kernel* that turns what reaches the detector into probabilities.
# The order of the pre-channels is part of the physics, so it is data, not a convention. An *observable* is a named
# quantity that declares what it needs (a representation, a number of modes) and refuses a state that cannot supply
# it. This notebook covers the algebra; detector physics in depth (dark counts, afterpulsing, cameras, calibration,
# inference) is chapter 7.
#
# **You will learn**
# - click, photon-number-resolving and homodyne POVMs built from detector models, their pre-channels and sampling;
# - what loss does to photon statistics: $g^{(2)}$ is unchanged, Mandel's $Q$ scales with the efficiency;
# - why jitter must act on photons before the click threshold, not on click probabilities after it;
# - the classical Fisher information of a measurement;
# - the observable registry, its refusals, a user-defined observable, and the moment-matrix nonclassicality witness.
#
# Library modules used: `ultrafastq.povm`, `ultrafastq.measure`, `ultrafastq.observables`, `ultrafastq.states`,
# `ultrafastq.gaussian_multimode`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import povm
from ultrafastq.measure import ClickDetector, PNRDetector
from ultrafastq.states import GaussianState, coherent_pn, g2_from_pn, mandel_q, mean_n, squeezed_vacuum_pn, thermal_pn
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. A multiplexed click detector as a POVM
#
# Four on/off detectors behind a balanced splitter count how many of them click. `from_click_detector` turns a
# `measure.ClickDetector` into a POVM on photon-number distributions: its efficiency becomes the first pre-channel
# (`EfficiencyChannel`) and the kernel thresholds what is left. For coherent light the detectors are independent, so
# the number of clicks is binomial with $q = 1 - e^{-\eta\bar n/4}$.

# %%
detector = ClickDetector(efficiency=0.6, dark_count_prob=0.0)
clicks = povm.from_click_detector(detector, n_detectors=4)
print(f"POVM {clicks.name!r}: outcomes {clicks.outcomes.kind}, {clicks.outcomes.size} of them; pre-channels "
      f"{[ch.name for ch in clicks.pre]}")
nbar = 4.0
p_coh = clicks.probability(coherent_pn(np.sqrt(nbar), 80))
from scipy.stats import binom

q = 1 - np.exp(-0.6 * nbar / 4)
print("coherent light, P(k clicks): ", p_coh.round(5))
print("binomial(4, 1 - e^(-eta n/4)):", binom.pmf(np.arange(5), 4, q).round(5))
p_th = clicks.probability(thermal_pn(nbar, 200))
print("thermal light, P(k clicks):  ", p_th.round(5))
shots = clicks.sample(coherent_pn(np.sqrt(nbar), 80), 20_000, np.random.default_rng(5))
print("20 000 sampled shots:        ", (np.bincount(shots, minlength=5) / shots.size).round(5))

# %% [markdown]
# The measurement of this section as a setup: coherent light of $\bar n = 4$, given by its photon-number law, on the
# four-detector click POVM (efficiency 0.6, no dark counts).

# %%
viz.setup(viz.sources.state(pn=coherent_pn(np.sqrt(nbar), 80), label="coherent light, n̄ = 4"), clicks)

# %% [markdown]
# The POVM's elements, the probability of each number of clicks as a function of the photon number: the efficiency
# pre-channel thins the photons, then four detectors share them.

# %%
viz.mechanism(clicks, "povm_elements")

# %% [markdown]
# ## 2. Loss and photon statistics
#
# The efficiency pre-channel is binomial thinning (`povm.thin`): each photon survives with probability $\eta$. Thinning
# leaves $g^{(2)}$ unchanged and multiplies Mandel's $Q$ by $\eta$. A Fock state stays sub-Poissonian at any
# efficiency, but its $Q = -\eta$ approaches zero, which is why antibunching needs efficient detection.

# %%
fock3 = np.eye(41)[3]
print(f"{'state':16s} {'eta':>5s} {'<n>':>7s} {'g2':>8s} {'Q':>8s}")
thin_rows = []
for name, pn in (("thermal", thermal_pn(2.0, 300)), ("squeezed vacuum", squeezed_vacuum_pn(np.arcsinh(np.sqrt(2.0)), 400)),
                 ("Fock |3>", fock3)):
    for eta in (1.0, 0.5, 0.1):
        t = povm.thin(pn, eta)
        thin_rows.append((name, eta, mean_n(t), g2_from_pn(t), mandel_q(t), g2_from_pn(pn), mandel_q(pn)))
        print(f"{name:16s} {eta:5.2f} {mean_n(t):7.3f} {g2_from_pn(t):8.4f} {mandel_q(t):8.4f}")

# %% [markdown]
# ## 3. The order of the pre-channels is physics
#
# Timing jitter moves photons between time bins *before* a detector decides whether to click. A detector with jitter
# of 0.6 bins sees a bright pulse ($\bar n = 4$) in bin 0 and nothing in bins 1 and 2. `time_binned_click_povm`
# applies efficiency, then jitter as photon redistribution, then the threshold; `jitter_on_clicks=True` builds the
# other chain, which mixes the click *probabilities* after thresholding. The two agree for weak light, where a click is
# linear in the photon number, and differ for bright light.

# %%
jittery = ClickDetector(efficiency=0.8, dark_count_prob=0.0, jitter_sigma=0.6)
right = povm.time_binned_click_povm(jittery, 3)
on_clicks = povm.time_binned_click_povm(jittery, 3, jitter_on_clicks=True)
print("pre-channels, physical order:", [ch.name for ch in right.pre], "| jitter on clicks:",
      [ch.name for ch in on_clicks.pre])
empty = np.eye(61)[0]
order_rows = {}
for label, nb in (("bright, nbar = 4", 4.0), ("weak, nbar = 0.05", 0.05)):
    bins = [coherent_pn(np.sqrt(nb), 60), empty, empty]
    order_rows[label] = (right.probability(bins), on_clicks.probability(bins))
    print(f"{label:18s} click probability per bin: jitter on photons {order_rows[label][0].round(4)}, "
          f"on clicks {order_rows[label][1].round(4)}")

# %% [markdown]
# The two POVMs as cards, which list their pre-channels in the order they act: efficiency, then jitter on the
# photons, then the threshold (`right`); and the chain with jitter on the clicks, whose card lists its efficiency
# only: its jitter acts inside its kernel, which the card does not draw.

# %%
display(viz.draw(right), viz.draw(on_clicks))

# %% [markdown]
# ## 4. Photon-number resolution and homodyne detection
#
# `from_pnr` wraps a photon-number-resolving detector: efficiency first, then (optionally) crosstalk and saturation,
# then the resolution's confusion matrix. With a sharp resolution it reports the thinned distribution, mean
# $\eta\bar n$ and $g^{(2)}$ unchanged.
#
# `from_homodyne(theta, efficiency=..., mode_overlap=...)` measures a quadrature of a Gaussian state; inefficiency and
# a mismatch $\xi$ between the local oscillator and the signal mode both act as loss, $\eta_{\rm eff} = \eta\,\xi^2$,
# before the kernel. A squeezed vacuum ($r = 0.8$) shows the variance $\eta_{\rm eff}e^{-2r}/2 + (1 - \eta_{\rm eff})/2$.

# %%
pnr = povm.from_pnr(PNRDetector(efficiency=0.8, resolution_sigma=0.01), 40)
reported = pnr.probability(thermal_pn(2.0, 40))
print(f"PNR on thermal light (nbar = 2): reported mean {mean_n(reported):.4f} (eta nbar = 1.6), "
      f"g2 {g2_from_pn(reported):.4f}")

# %% [markdown]
# The PNR detector's POVM elements: at efficiency 0.8 a reported count $k$ comes from $n \ge k$ photons, so each
# element spreads to the right of its own number.

# %%
viz.mechanism(pnr, "povm_elements")

# %% [markdown]
# Homodyne detection of squeezed vacuum ($r = 0.8$): at efficiency $\eta$ and mode overlap $\xi$ the measured
# variance rises from $e^{-2r}/2$ towards the vacuum's $1/2$ as $\eta\xi^2 e^{-2r}/2 + (1 - \eta\xi^2)/2$.

# %%
sq = GaussianState.squeezed_vacuum(0.8)
fig, ax = plt.subplots()
hom_rows = []
for eff, xi in ((1.0, 1.0), (0.7, 1.0), (0.9, 0.8)):
    hd = povm.from_homodyne(0.0, efficiency=eff, mode_overlap=xi)
    p = hd.probability(sq)
    x = hd.outcomes.grid
    var = np.sum(p * x**2) / np.sum(p)
    e = hd.meta["effective_efficiency"]
    hom_rows.append((var, e * np.exp(-1.6) / 2 + (1 - e) / 2))
    ax.plot(x, p / (np.sum(p) * (x[1] - x[0])), label=f"eta = {eff}, overlap = {xi}: Var x = {var:.4f}")
ax.plot(x, np.exp(-x**2) / np.sqrt(np.pi), "k:", label="vacuum (Var x = 0.5)")
ax.set(xlim=(-3, 3), xlabel="quadrature $x$", ylabel="probability density", title="Homodyne of squeezed vacuum, r = 0.8")
ax.legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# ## 5. Fisher information of a measurement
#
# `POVM.fisher(state_fn, parameter)` is the classical Fisher information $F = \sum_k (\partial_\theta p_k)^2/p_k$ of the
# measurement about a parameter of the state, by central differences. For homodyne detection of a displacement
# $\alpha$ of the vacuum along $x$, $\langle x\rangle = \sqrt2\,\alpha$ and $\mathrm{Var}\,x = 1/2$ give $F = 4$; an
# efficiency $\eta$ before the detector scales it to $4\eta$. The Cramér-Rao bound $1/\sqrt{nF}$ then sets the
# precision of $n$ shots.

# %%
def displaced(a):
    return GaussianState.vacuum().displaced(a)


F_ideal = povm.from_homodyne(0.0).fisher(displaced, 1.0)
F_half = povm.from_homodyne(0.0, efficiency=0.5).fisher(displaced, 1.0)
print(f"Fisher information: ideal {F_ideal:.5f} (closed form 4), efficiency 0.5 {F_half:.5f} (closed form 2)")
print(f"Cramer-Rao bound for 10 000 shots: {1 / np.sqrt(1e4 * F_ideal):.5f} in alpha")

# %% [markdown]
# ## 6. Observables that declare what they need
#
# The registry `observables.OBSERVABLES` holds named observables, each with its `Requirements`: the order of the
# moments, the representations that can supply them, the number of modes. `evaluate(name, state)` checks them before
# computing, and returns the value with the representation it was computed in.

# %%
from ultrafastq.capability import UnsupportedCapability
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.observables import OBSERVABLES, Observable, Requirements, evaluate, register_observable

for name, obs in sorted(OBSERVABLES.items()):
    print(f"  {name:22s} representations {obs.requires.representations}, min modes {obs.requires.min_modes}: "
          f"{obs.description}")
sq_obs = {name: evaluate(name, sq).value for name in ("mean_photons", "g2", "min_variance", "squeezing_coefficient")}
print("\nsqueezed vacuum, r = 0.8:", {k: float(np.round(np.ravel(v)[0], 6)) for k, v in sq_obs.items()})
tmsv = MultimodeGaussianState.two_mode_squeezed(0.5)
print("TMSV, r = 0.5: log-negativity", round(evaluate("log_negativity", tmsv).value, 6), "bits")
for name, state in (("log_negativity", sq), ("entanglement", sq)):
    try:
        evaluate(name, state)
    except UnsupportedCapability as exc:
        print(f"refused {name!r}: {exc}")

# %% [markdown]
# One of these evaluations as a result: $g^{(2)}$ of the squeezed vacuum, $3 + 1/\sinh^2 0.8$, with the
# representation it was computed in. `evaluate` states no validity, so the badge reads "? no validity statement".

# %%
viz.draw(evaluate("g2", sq))

# %% [markdown]
# A new observable is an `Observable` with its requirements and an evaluation function, registered once. Here the
# Fano factor $\mathrm{Var}\,n/\langle n\rangle$ of a single-mode Gaussian state, from the closed form
# $\mathrm{Var}\,n = \tfrac12\mathrm{Tr}\,\sigma^2 + \mu^{\mathsf T}\sigma\mu - \tfrac14$ (quadrature convention, vacuum 1/2).

# %%
def fano_factor(state):
    mu, cov = np.asarray(state.mean, float), np.asarray(state.cov, float)
    nbar_ = 0.5 * (mu @ mu + np.trace(cov)) - 0.5
    var_n = 0.5 * np.trace(cov @ cov) + mu @ cov @ mu - 0.25
    return var_n / nbar_


if "fano_factor" not in OBSERVABLES:
    register_observable(Observable("fano_factor", Requirements(2, ("G",)), fano_factor, "Var n / <n> of one mode"))
fano = {"coherent": evaluate("fano_factor", GaussianState.coherent(2.0)).value,
        "thermal, nbar = 2": evaluate("fano_factor", GaussianState(np.zeros(2), 2.5 * np.eye(2))).value,
        "squeezed vacuum, r = 0.8": evaluate("fano_factor", sq).value}
print({k: round(float(v), 6) for k, v in fano.items()}, "| closed forms 1, 1 + nbar = 3, 2 sinh^2 r + 2 =",
      round(2 * np.sinh(0.8) ** 2 + 2, 6))

# %% [markdown]
# ## 7. The moment-matrix witness of nonclassicality
#
# A state has a positive $P$ function only if every matrix of normally ordered moments $\langle{:}f^\dagger f{:}\rangle$
# is positive semidefinite (Vogel 2000; Shchukin and Vogel 2005). At second order, over $f \in (1, a, a^\dagger)$, the
# $3\times3$ determinant of a Gaussian state is $N^2 - |M|^2$, independent of the displacement: zero for coherent
# light, $\bar n^2$ for thermal light, and $-\sinh^2 r$ for squeezed vacuum. A negative determinant certifies
# nonclassicality.

# %%
from ultrafastq.observables import moment_matrix_witness

wit_states = {"coherent, alpha = 2": GaussianState.coherent(2.0),
              "thermal, nbar = 1": GaussianState(np.zeros(2), 1.5 * np.eye(2)),
              "squeezed vacuum, r = 0.8": sq,
              "displaced squeezed": GaussianState.squeezed_vacuum(0.8).displaced(1.5 - 0.5j)}
witness = {}
for name, st in wit_states.items():
    witness[name] = moment_matrix_witness(st)
    print(f"{name:26s} det = {np.round(witness[name]['determinant'], 10) + 0.0:+.6f}  "
          f"nonclassical: {witness[name]['nonclassical']}")
print(f"-sinh^2(0.8) = {-np.sinh(0.8) ** 2:+.6f}")

# %% [markdown]
# ## Checks
#
# Binomial clicks of coherent light (computed and sampled), the thinning laws, the effect of the order of the
# pre-channels on bright light only, the PNR and homodyne laws, the Fisher information $4\eta$, the registry's values
# and refusals, the Fano factors, and the moment-matrix determinants.

# %%
assert np.allclose(p_coh, binom.pmf(np.arange(5), 4, q), atol=1e-12)
assert np.abs(np.bincount(shots, minlength=5) / shots.size - p_coh).max() < 0.01
assert p_th[0] > p_coh[0]                          # thermal light: more shots with no click at the same mean
for name, eta, m, g2, Q, g2_0, Q_0 in thin_rows:
    assert abs(g2 - g2_0) < 1e-9 and abs(Q - eta * Q_0) < 1e-9, (name, eta)
bright, weak = order_rows["bright, nbar = 4"], order_rows["weak, nbar = 0.05"]
assert np.all(bright[0][:2] - bright[1][:2] > 0.1) and np.abs(weak[0] - weak[1]).max() < 1e-3
assert abs(mean_n(reported) - 1.6) < 1e-4 and abs(g2_from_pn(reported) - 2) < 1e-3
for measured, law in hom_rows:
    assert abs(measured - law) < 1e-6
assert abs(F_ideal - 4) < 1e-4 and abs(F_half - 2) < 1e-4
assert abs(sq_obs["g2"] - (3 + 1 / np.sinh(0.8) ** 2)) < 1e-10
assert abs(sq_obs["min_variance"] - np.exp(-1.6) / 2) < 1e-12
assert abs(sq_obs["squeezing_coefficient"] - (0.5 - np.exp(-1.6) / 2)) < 1e-12
assert abs(fano["coherent"] - 1) < 1e-12 and abs(fano["thermal, nbar = 2"] - 3) < 1e-12
assert abs(fano["squeezed vacuum, r = 0.8"] - (2 * np.sinh(0.8) ** 2 + 2)) < 1e-12
assert abs(witness["coherent, alpha = 2"]["determinant"]) < 1e-10 and not witness["coherent, alpha = 2"]["nonclassical"]
assert abs(witness["thermal, nbar = 1"]["determinant"] - 1) < 1e-10
for name in ("squeezed vacuum, r = 0.8", "displaced squeezed"):
    assert abs(witness[name]["determinant"] + np.sinh(0.8) ** 2) < 1e-9 and witness[name]["nonclassical"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A `POVM` is pre-channels in order plus a kernel: `probability`, `sample`, `fisher` and `with_pre` work on every
#   measurement; adapters (`from_click_detector`, `from_pnr`, `from_homodyne`, `from_heterodyne`,
#   `time_binned_click_povm`, ...) build them from detector models.
# - Loss keeps $g^{(2)}$ and scales $Q$ by $\eta$; jitter acts on photons before the threshold.
# - Observables declare their requirements; `evaluate` refuses a state that cannot supply them, and
#   `register_observable` adds your own. The moment-matrix determinant witnesses squeezing.
# - Detector realism, calibration and certification are chapter 7
#   ([Detection, inference and evidence](../07_detection_inference_evidence/README.md)). Next: the field object that
#   carries a driver's carrier and fluctuations in time (notebook 0.7).
