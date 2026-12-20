# %% [markdown]
# Every number an experiment reports comes out of a detector, so the library treats a measurement as an object in
# its own right: a **POVM** (positive operator-valued measure), a set of positive operators $\{\Pi_k\}$ with
# $\sum_k \Pi_k = \mathbb{1}$, whose outcome probabilities are $P(k) = \mathrm{Tr}(\rho\,\Pi_k)$. In
# `ultrafastq.povm` a POVM is a kernel that maps a state (or a photon-number distribution) to outcome probabilities,
# preceded by an **ordered list of pre-channels**: detection loss, timing jitter, excess noise. The order is part of
# the physics: losing photons and then thresholding is not the same detector as thresholding and then mixing bins.
#
# This notebook builds the standard detectors of quantum optics and checks each against its closed form.
#
# **You will learn**
# - how to build homodyne, heterodyne, photon-number-resolving (PNR) and multiplexed click detectors as POVMs, and
#   to evaluate and sample them;
# - why loss is binomial thinning, $P_\eta(m) = \sum_n P(n)\binom{n}{m}\eta^m(1-\eta)^{n-m}$, which keeps Poisson
#   light Poissonian and leaves $g^{(2)}$ unchanged;
# - how dark counts, multiplexing and EMCCD gain noise enter the recorded statistics, and what Hong-Ou-Mandel
#   interference separates;
# - why the order of the pre-channels matters, and how much a measurement tells about a parameter (its classical
#   Fisher information against the quantum bound).
#
# Basics of states, channels and measurements: [chapter 0](../00_fundamentals/README.md). Library modules used:
# `ultrafastq.povm`, `ultrafastq.measure`, `ultrafastq.states`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import povm
from ultrafastq.measure import (ClickDetector, EMCCDCamera, PNRDetector, emccd_detection, heterodyne_covariance,
                                hom_coincidence, loss_channel, multiplexed_clicks)
from ultrafastq.states import GaussianState, coherent_pn, g2_from_pn, mean_n, thermal_pn
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. A homodyne detector as a POVM
#
# A balanced homodyne detector with local-oscillator phase $\theta$ measures the quadrature
# $x_\theta = x\cos\theta + p\sin\theta$, with $x = (a + a^\dagger)/\sqrt 2$ (vacuum variance $1/2$). `from_homodyne`
# returns a POVM with continuous outcomes on a grid; a detection efficiency $\eta < 1$ becomes a loss pre-channel, so
# the measured variance is $\eta V + (1-\eta)/2$. Here it acts on a squeezed vacuum with $r = 0.6$. The figure shows the
# distributions at the squeezed and the anti-squeezed phase; loss pulls both towards the vacuum distribution (dashed).

# %%
r = 0.6
sq = GaussianState.squeezed_vacuum(r)                       # Var x = e^{-2r}/2, Var p = e^{2r}/2
x = np.linspace(-6, 6, 1201)
ideal = povm.from_homodyne(0.0, x)
lossy = povm.from_homodyne(0.0, x, efficiency=0.7)
print(f"POVM {lossy.name!r}: outcomes {lossy.outcomes.kind} on {lossy.outcomes.size} points, "
      f"pre-channels: {[c.name for c in lossy.pre]}")

for det, eta in ((ideal, 1.0), (lossy, 0.7)):
    p = det.probability(sq)
    var = np.trapezoid(x**2 * p, x)
    want = eta * 0.5 * np.exp(-2 * r) + (1 - eta) * 0.5
    print(f"eta = {eta}: norm {np.trapezoid(p, x):.6f}, Var x = {var:.5f} (closed form {want:.5f}), "
          f"{10 * np.log10(var / 0.5):+.2f} dB relative to vacuum")

shots = lossy.sample(sq, 20000, np.random.default_rng(1))
print(f"20000 sampled shots: sample variance {shots.var():.4f}")

# %% [markdown]
# The lossy homodyne POVM as its card: its phase, efficiency, mode overlap and excess noise as `from_homodyne`
# recorded them, its outcomes (1201 points of the quadrature), and its pre-channel, the loss of efficiency 0.7, a
# Gaussian channel whose card prints its transmission and the vacuum noise it adds.

# %%
viz.draw(lossy)

# %% [markdown]
# The squeezed vacuum it measures, as the `phase_space` view draws its Wigner function: the ellipse of $r = 0.6$,
# narrow along $x$, against the vacuum's circle (dashed).

# %%
viz.mechanism(sq, "phase_space")

# %%
fig, ax = plt.subplots()
vac = povm.from_homodyne(0.0, x).probability(GaussianState.vacuum())
for theta, ls in ((0.0, "-"), (np.pi / 2, "-.")):
    for eta, color in ((1.0, "C0"), (0.7, "C1")):
        p = povm.from_homodyne(theta, x, efficiency=eta).probability(sq)
        ax.plot(x, p, ls, color=color, label=rf"$\theta$ = {theta:.2f}, $\eta$ = {eta}")
ax.plot(x, vac, "k--", lw=1, label="vacuum")
ax.set(xlabel=r"quadrature $x_\theta$", ylabel="probability density", title="Homodyne of a squeezed vacuum (r = 0.6)",
       xlim=(-4, 4))
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. Heterodyne: both quadratures for one extra unit of vacuum
#
# Heterodyne (double-homodyne) detection measures $x$ and $p$ at once; its outcome density is the Husimi function
# $Q(x, p)$, a Gaussian whose covariance is the state's plus $\tfrac12\mathbb{1}$. The POVM returns $Q$ on a 2D grid.

# %%
g = np.linspace(-8, 8, 161)
het = povm.from_heterodyne(g)
Q = het.probability(sq)
dA = (g[1] - g[0]) ** 2
X, P = np.meshgrid(g, g, indexing="ij")
cov_grid = np.array([[np.sum(X * X * Q), np.sum(X * P * Q)], [np.sum(X * P * Q), np.sum(P * P * Q)]]) * dA
print(f"Q normalisation on the grid: {Q.sum() * dA:.5f}")
print("covariance of the outcomes (grid):\n", cov_grid.round(4) + 0.0)
print("state covariance + I/2 (heterodyne_covariance):\n", heterodyne_covariance(sq).round(4))

# %% [markdown]
# ## 3. Photon counting: loss is binomial thinning
#
# Every photon survives a loss $\eta$ independently, so the photon-number distribution is thinned binomially. A
# Poisson distribution stays Poisson with mean $\eta\bar n$, a thermal one stays thermal, and the normalized
# correlation $g^{(2)} = \langle n(n-1)\rangle/\langle n\rangle^2$ does not change: loss cannot turn bunched light into
# antibunched light, or the reverse.

# %%
from scipy.stats import poisson

pc, pt = coherent_pn(2.0, 60), thermal_pn(4.0, 300)          # both have a mean of 4 photons
print(f"{'eta':>5s} {'coherent <n>':>13s} {'g2':>6s} {'thermal <n>':>12s} {'g2':>6s} {'|P - Poisson(4 eta)|':>21s}")
for eta in (1.0, 0.5, 0.1):
    a, b = loss_channel(pc, eta), loss_channel(pt, eta)
    dev = np.abs(a - poisson.pmf(np.arange(a.size), 4 * eta)).max()
    print(f"{eta:5.2f} {mean_n(a):13.4f} {g2_from_pn(a):6.3f} {mean_n(b):12.4f} {g2_from_pn(b):6.3f} {dev:21.1e}")

# %% [markdown]
# ## 4. Photon-number-resolving and click detectors
#
# A PNR detector (a transition-edge sensor, a multiplexed SNSPD) reports photon numbers with efficiency $\eta$ and a
# Gaussian resolution in photon units. A click detector only says "something" or "nothing"; spatially multiplexing
# it over $N$ elements gives a click number $0\ldots N$. For a click array the sub-binomial parameter
# $Q_B = N\,\mathrm{Var}(c)/[\langle c\rangle(N - \langle c\rangle)] - 1$ is zero for coherent light and negative only
# for nonclassical light. Each element here has a dark-count probability of 1 % per gate.

# %%
pnr = povm.from_pnr(PNRDetector(efficiency=0.8, resolution_sigma=0.2), 30)
q = pnr.probability(coherent_pn(2.0, 30))
print(f"PNR (eta 0.8, resolution 0.2 photons) on a coherent state of 4 photons: mean count {np.arange(q.size) @ q:.4f} "
      f"(eta n = 3.2; the resolution tail below zero counts is folded into the zero bin)")

clicks = povm.from_click_detector(ClickDetector(efficiency=0.6, dark_count_prob=0.01), n_detectors=8)
fock2 = np.zeros(6)
fock2[2] = 1.0
inputs = {"Fock |2>": fock2, "coherent, 2 photons": coherent_pn(np.sqrt(2.0), 40), "thermal, 2 photons": thermal_pn(2.0, 200)}
pk = {name: clicks.probability(p) for name, p in inputs.items()}
for name, p in inputs.items():
    qb = round(multiplexed_clicks(p, 8, ClickDetector(efficiency=0.6, dark_count_prob=0.01))["q_binomial"], 9) + 0.0
    print(f"{name:20s}: P(0 clicks) = {pk[name][0]:.4f}, mean clicks {np.arange(9) @ pk[name]:.3f}, Q_B = {qb:+.4f}")

# %% [markdown]
# The click array's POVM as the `povm_elements` view draws it: the probability $\Pi_k(n)$ that $n$ photons give $k$
# clicks of the 8 elements, through the efficiency 0.6 and the dark counts, and the elements of 0, 2, 5 and 7
# clicks, with the sum of all nine, one at every $n$.

# %%
viz.mechanism(clicks, "povm_elements")

# %% [markdown]
# The same three states through the same array, as the `click_statistics` view draws them: the click distributions
# with the dark counts of 1 % per element, and their $Q_B$, $-0.508$ for the Fock state, 0 for coherent light and
# $+0.750$ for thermal light. The dark counts give the Fock state its small probability of three clicks.

# %%
viz.mechanism(name="click_statistics", laws=inputs, n_detectors=8, efficiency=0.6, dark_count_prob=0.01)

# %% [markdown]
# ## 5. The order of the pre-channels is physics
#
# Timing jitter moves *photons* between neighbouring time bins before the detector decides to click. The physical
# order (efficiency, then jitter as photon redistribution, then the threshold) differs from jitter on the clicks,
# which mixes the *click probabilities* after thresholding, wherever a bin is bright enough for the click probability to be
# nonlinear in the photon number. Here a bright bin (5 photons) sits between dark bins, with a jitter of 0.6 bins.

# %%
det = ClickDetector(efficiency=0.8, jitter_sigma=0.6)
bins = [coherent_pn(np.sqrt(m), 40) for m in (0.0, 5.0, 0.0, 0.2)]
right = povm.time_binned_click_povm(det, 4)
on_clicks = povm.time_binned_click_povm(det, 4, jitter_on_clicks=True)
print("pre-channels, physical order:", [c.name for c in right.pre], "| jitter on clicks:",
      [c.name for c in on_clicks.pre])
print("mean photons per bin             :", [0.0, 5.0, 0.0, 0.2])
print("click probability, physical order:", right.probability(bins).round(4))
print("click probability, jitter on clicks:", on_clicks.probability(bins).round(4))

# %% [markdown]
# ## 6. EMCCD cameras: gain noise and thresholding
#
# An electron-multiplying CCD amplifies each photoelectron by a random gain (a Gamma distribution of mean $g$ and
# variance $g^2$), so the output variance is doubled: the **excess noise factor** $F^2 = 2$ halves the effective
# quantum efficiency of a shot-noise measurement. Counting photons by thresholding the output instead loses the
# events below the threshold $T$, a fraction $e^{-T/g}$ for single electrons.

# %%
cam = EMCCDCamera(gain=100.0, read_noise_e=3.0, quantum_efficiency=0.9)

# %% [markdown]
# The camera as its card: the gain, the read noise and the quantum efficiency, and the output distribution of one
# incident photon at the quantum efficiency 0.9 (its spike at zero is the undetected tenth), with those of zero and
# two photons dashed, whose spread is the excess noise.

# %%
viz.draw(cam)

# %%
st = cam.statistics(coherent_pn(np.sqrt(2.0), 40))
print(f"coherent, 2 photons: output Fano factor {st['fano_output']:.3f}, excess noise factor F^2 = "
      f"{st['excess_noise_factor']}, effective QE for shot noise {st['effective_qe_shot_noise']:.3f} (QE 0.9)")
weak = coherent_pn(np.sqrt(0.2), 20)
p_thr = cam.thresholded_click_probability(weak, threshold_adu=30.0)
p_ideal = 1 - np.exp(-0.9 * 0.2)
print(f"weak light (0.2 photons): thresholded click probability {p_thr:.4f} at T = 30 ADU against "
      f"1 - exp(-eta n) = {p_ideal:.4f} for an ideal threshold")
print(f"single-electron survival exp(-T/g) = {np.exp(-0.3):.3f}")
simple = emccd_detection(coherent_pn(np.sqrt(3.0), 80), efficiency=0.7, dark_counts=0.05)
print(f"emccd_detection (thinning + Poisson dark counts): click probability {simple['click_probability']:.4f} "
      f"= 1 - exp(-(0.7*3 + 0.05)) = {1 - np.exp(-2.15):.4f}")

# %% [markdown]
# ## 7. Hong-Ou-Mandel interference
#
# Two indistinguishable single photons meeting on a 50:50 beam splitter always leave through the same port, so
# threshold detectors on the two outputs never fire together. The visibility $V = 1 - P_c/P_c^{\rm dist}$ falls with
# the photons' distinguishability. Classical light cannot exceed $V = 1/2$: phase-averaged coherent states reach it,
# thermal light gives $1/3$.

# %%
fock1 = np.zeros(4)
fock1[1] = 1.0
overlaps = np.linspace(0, 1, 11)
vis_fock = [hom_coincidence(fock1, fock1, indistinguishability=o)["visibility"] for o in overlaps]
v_coh = hom_coincidence(coherent_pn(np.sqrt(0.5), 20), coherent_pn(np.sqrt(0.5), 20))["visibility"]
v_th = hom_coincidence(thermal_pn(0.5, 60), thermal_pn(0.5, 60))["visibility"]
print(f"single photons, full overlap: P_c = {hom_coincidence(fock1, fock1)['p_coincidence']:.2e}, V = {vis_fock[-1]:.3f}")
print(f"coherent states (0.5 photons each): V = {v_coh:.4f}; thermal (0.5 photons each): V = {v_th:.4f}")

fig, ax = plt.subplots()
ax.plot(overlaps, vis_fock, "o-", label="single photons")
ax.axhline(v_coh, color="C1", ls="--", label="coherent states")
ax.axhline(v_th, color="C2", ls=":", label="thermal light")
ax.axhline(0.5, color="k", lw=0.8)
ax.set(xlabel="mode overlap (indistinguishability)", ylabel="HOM visibility", title="Hong-Ou-Mandel dip depth")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 8. How much does a measurement tell? Fisher information
#
# The classical Fisher information $F(\phi) = \sum_k (\partial_\phi P_k)^2/P_k$ of a POVM bounds the precision of any
# unbiased estimate from $M$ shots, $\delta\phi \ge 1/\sqrt{MF}$. For the phase of a coherent state $|\alpha e^{i\phi}\rangle$
# the quantum bound (the quantum Fisher information) is $4|\alpha|^2$. Homodyne of the right quadrature reaches it,
# the wrong quadrature and photon counting see nothing, and heterodyne gets half: for a Gaussian outcome of fixed
# covariance $\Sigma$, $F = \mu'^{T}\Sigma^{-1}\mu'$, and heterodyne's $\Sigma$ carries an extra half unit of vacuum.
# `POVM.fisher` computes each one from the outcome probabilities. For a density on a grid it multiplies the sum by the
# grid step (homodyne) or by the cell area (heterodyne's $Q(x, p)$ on the grid of section 2). The Gaussian formula
# checks the heterodyne value.

# %%
alpha = 1.5
state_of_phase = lambda phi: GaussianState.coherent(alpha * np.exp(1j * phi))      # noqa: E731
x8 = np.linspace(-8, 8, 1601)
F_p = povm.from_homodyne(np.pi / 2, x8).fisher(state_of_phase, 0.0)
F_x = povm.from_homodyne(0.0, x8).fisher(state_of_phase, 0.0)
pn_of_phase = lambda phi: coherent_pn(alpha * np.exp(1j * phi), 40)                 # noqa: E731
F_n = povm.from_pnr(PNRDetector(efficiency=1.0, resolution_sigma=0.0), 40).fisher(pn_of_phase, 0.0)
F_het = povm.from_heterodyne(g).fisher(state_of_phase, 0.0)
dmu = (state_of_phase(1e-6).mean - state_of_phase(-1e-6).mean) / 2e-6
F_het_gauss = float(dmu @ np.linalg.solve(heterodyne_covariance(state_of_phase(0.0)), dmu))
print(f"quantum Fisher information 4|alpha|^2 = {4 * alpha**2:.4f}")
print(f"homodyne of p: {F_p:.4f}   homodyne of x: {F_x:.2e}   photon counting: {F_n:.2e}   heterodyne: {F_het:.4f} "
      f"(Gaussian formula {F_het_gauss:.4f})")
print(f"best phase error from 1000 shots: {1 / np.sqrt(1000 * F_p):.4f} rad")

# %% [markdown]
# ## Checks
#
# Every detector against its closed form: the homodyne variance $\eta V + (1-\eta)/2$, heterodyne's added half unit
# of vacuum, Poisson and thermal statistics under thinning, the PNR mean $\eta\bar n$, coherent light's $Q_B = 0$ and a
# Fock state's negative $Q_B$, the EMCCD excess noise and click probability, the HOM limits and the Fisher information
# of the four phase measurements.

# %%
for eta in (1.0, 0.7):
    p = povm.from_homodyne(0.0, x, efficiency=eta).probability(sq)
    assert abs(np.trapezoid(x**2 * p, x) - (eta * 0.5 * np.exp(-2 * r) + (1 - eta) * 0.5)) < 1e-9
assert abs(shots.var() - (0.7 * 0.5 * np.exp(-2 * r) + 0.15)) < 0.01
assert np.allclose(cov_grid, heterodyne_covariance(sq), atol=2e-3)
for eta in (1.0, 0.5, 0.1):
    a = loss_channel(pc, eta)
    assert np.abs(a - poisson.pmf(np.arange(a.size), 4 * eta)).max() < 1e-12
    assert abs(g2_from_pn(a) - 1.0) < 1e-9 and abs(g2_from_pn(loss_channel(pt, eta)) - 2.0) < 1e-6
assert abs(np.arange(q.size) @ q - 0.8 * 4.0) < 1e-3
qb = {name: multiplexed_clicks(p, 8, ClickDetector(efficiency=0.6, dark_count_prob=0.01))["q_binomial"] for name, p in inputs.items()}
assert qb["Fock |2>"] < -0.05 and abs(qb["coherent, 2 photons"]) < 1e-9 and qb["thermal, 2 photons"] > 0
assert all(abs(p.sum() - 1) < 1e-9 for p in pk.values())
p_photons, p_clicks = right.probability(bins), on_clicks.probability(bins)
assert p_photons[0] > p_clicks[0] + 0.2 and p_photons[2] > p_clicks[2] + 0.2   # photons jitter into the dark neighbours
assert abs(st["fano_output"] - 2.0) < 0.01 and p_thr < p_ideal
assert abs(simple["click_probability"] - (1 - np.exp(-2.15))) < 1e-9
assert abs(vis_fock[-1] - 1.0) < 1e-12 and abs(vis_fock[0]) < 1e-12 and np.allclose(vis_fock, overlaps)
assert abs(v_coh - 0.5) < 0.01 and abs(v_th - 1 / 3) < 0.02 and v_coh < 0.5 + 1e-9
assert abs(F_p - 4 * alpha**2) < 1e-6 and F_x < 1e-6 and F_n < 1e-6
assert abs(F_het - 2 * alpha**2) < 1e-6 and abs(F_het_gauss - 2 * alpha**2) < 1e-6
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A POVM is a kernel behind an ordered list of pre-channels; `povm.from_homodyne`, `from_heterodyne`, `from_pnr`,
#   `from_click_detector` and `time_binned_click_povm` build the standard detectors, `probability` evaluates them and
#   `sample` draws shots.
# - Loss is binomial thinning: Poisson stays Poisson and $g^{(2)}$ is unchanged; dark counts, multiplexing, EMCCD
#   gain noise and thresholding each leave their own trace in the recorded statistics.
# - Hong-Ou-Mandel visibilities above $1/2$ need nonclassical light; the Fisher information says which measurement
#   can estimate a parameter at all, and how close it comes to the quantum bound.
# - Next: what real detectors add, crosstalk, saturation, finite resolution, mode mismatch and electronic noise
#   (7.2). The click statistics of high harmonics are in [chapter 2](../02_quantum_hhg/README.md).
