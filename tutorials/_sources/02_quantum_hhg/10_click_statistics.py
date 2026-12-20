# %% [markdown]
# Photon-number-resolving detectors are rare in the extreme ultraviolet; clicks are not. A multiplexed detector splits
# the light over $N$ on-off detectors and counts how many click. `ultrafastq.hhg_click_statistics` is the
# experiment-facing layer that turns a photon-number law $P(n)$ into click statistics and into witnesses of
# non-classical and non-Gaussian light: the sub-binomial parameter of the clicks, interorder heralding on the shared
# supermode of two harmonics, the quantum non-Gaussianity (QNG) criterion with its attenuation depth, and the
# Duan-Simon entanglement test. The protocols follow Theidel et al., arXiv:2602.10882 (preprint), who observed
# sub-Poissonian statistics and QNG from high-harmonic generation (HHG); the anti-bunching tools follow Stammer,
# Rivera-Dean and Lewenstein,
# arXiv:2606.17620 (preprint). The mathematics of twin beams, binomial thinning and Gaussian states is exact.
#
# **You will learn**
# - how clicks of a multiplexed detector certify non-classical light without photon-number resolution;
# - the photon statistics of Gaussian harmonic states (squeezed, displaced-squeezed, coherent);
# - how detecting photons in one harmonic heralds a sub-Poissonian state in another;
# - the Gaussian-mixture boundary in the $(P_0, P_1)$ plane, and how much loss a QNG state survives;
# - the Duan-Simon test, and anti-bunching with its dilution by many emitters.
#
# Library modules used: `ultrafastq.hhg_click_statistics`, `ultrafastq.states`, `ultrafastq.gaussian_multimode`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")


def poisson_pn(nbar, n_max=80):
    n = np.arange(n_max + 1)
    p = np.exp(-nbar + n * np.log(nbar) - gammaln(n + 1))
    return p / p.sum()


def thermal_pn(nbar, n_max=200):
    p = (nbar / (1 + nbar)) ** np.arange(n_max + 1) / (1 + nbar)
    return p / p.sum()


def fock_pn(n, n_max=10):
    p = np.zeros(n_max + 1)
    p[n] = 1.0
    return p

# %% [markdown]
# The measurement as a setup: harmonic light, here the amplitude-squeezed state of section 2, on eight multiplexed
# click detectors, which `click_histogram` models at the efficiency of section 1.

# %%
from ultrafastq.states import GaussianState

detectors = viz.modelled("8 click detectors", by="ultrafastq.hhg_click_statistics.click_histogram",
                         glyph="spad_array", takes=("quantum",), gives=("signal",), n_detectors=8, efficiency=1.0)
viz.setup(GaussianState.squeezed_vacuum(0.25, phi=0.0).displaced(1.08), detectors)

# %% [markdown]
# ## 1. Clicks certify non-classical light
#
# With $N$ detectors and efficiency $\eta$, coherent light gives exactly binomial click statistics. The sub-binomial
# parameter of Sperling, Vogel and Agarwal, $Q_B = N\,{\rm Var}(c)/[\langle c\rangle(N - \langle c\rangle)] - 1$, is
# zero for coherent light, positive for thermal light and negative only for non-classical light, here a Fock state
# $|3\rangle$. `click_histogram` applies the detector to a photon-number law (`binomial_thinning` is the efficiency).

# %%
from ultrafastq.hhg_click_statistics import click_histogram, sub_binomial_witness

cases = {"coherent, n = 3": poisson_pn(3.0), "thermal, n = 3": thermal_pn(3.0), "Fock |3>": fock_pn(3)}
qb = {}
for label, pn in cases.items():
    out = click_histogram(pn, n_detectors=8)
    qb[label] = out["q_binomial"]
    shown = 0.0 if abs(out["q_binomial"]) < 1e-12 else out["q_binomial"]          # round-off of an exact zero
    print(f"{label:16s} mean clicks {out['mean_clicks']:.3f}, Q_B = {shown:+.4f}")
eff = {e: sub_binomial_witness(click_histogram(fock_pn(3), 8, efficiency=e)["pk"], 8) for e in (1.0, 0.5, 0.1)}
print("Fock |3> at detection efficiencies 1, 0.5, 0.1: Q_B =", {k: round(v, 4) for k, v in eff.items()})

# %% [markdown]
# The three laws through the eight detectors, drawn by the `click_statistics` view from the laws above: the coherent
# light's binomial clicks, the thermal light's broader ones, and the Fock state's narrower than binomial, $Q_B < 0$;
# the view checks the normalization of each law and of its clicks.

# %%
viz.mechanism(name="click_statistics", laws=cases, n_detectors=8, efficiency=1.0)

# %% [markdown]
# The detector's side of the same computation: the `povm_elements` view of the eight click detectors at that
# efficiency and without dark counts, $\Pi_k(n)$, the probability of $k$ clicks given $n$ photons, through which
# each law becomes its clicks.

# %%
from ultrafastq.measure import ClickDetector

viz.mechanism(ClickDetector(efficiency=1.0, dark_count_prob=0.0), "povm_elements", n_detectors=8)

# %% [markdown]
# ## 2. Photon statistics of Gaussian harmonic states
#
# `gaussian_photon_statistics` returns the exact photon statistics of a single-mode Gaussian state. Squeezed vacuum is
# super-bunched, $g^{(2)} = 3 + 1/\sinh^2 r$; a coherent state displaced along its squeezed (amplitude) quadrature is
# sub-Poissonian, Mandel $Q < 0$: the displaced squeezed states that HHG produces can be non-classical in photon number.

# %%
from ultrafastq.hhg_click_statistics import gaussian_photon_statistics
from ultrafastq.states import GaussianState

r = 0.25
stats = {"squeezed vacuum r = 2.5": gaussian_photon_statistics(GaussianState.squeezed_vacuum(2.5)),
         "coherent alpha = 1.08": gaussian_photon_statistics(GaussianState.squeezed_vacuum(0.0).displaced(1.08)),
         "amplitude-squeezed, alpha = 1.08, r = 0.25":
             gaussian_photon_statistics(GaussianState.squeezed_vacuum(r, phi=0.0).displaced(1.08))}
for label, s in stats.items():
    print(f"{label:42s} <n> = {s['mean_n']:8.4f}, g2 = {s['g2']:.4f}, Mandel Q = {s['mandel_q']:+.4f}")
print(f"closed form for the squeezed vacuum: 3 + 1/sinh^2(2.5) = {3 + 1 / np.sinh(2.5)**2:.4f}")

# %% [markdown]
# ## 3. Interorder heralding
#
# Two harmonic orders fed by one squeezed supermode form a twin beam, a two-mode squeezed vacuum (TMSV): their photon
# numbers are perfectly correlated,
# $P(n_A, n_B) = \sum_k P_{\rm TMSV}(k)\,B(n_A|k, \eta_A)\,B(n_B|k, \eta_B)$ with $P_{\rm TMSV}(k) = (1-\lambda)\lambda^k$,
# $\lambda = \tanh^2 r$. Detecting $n_B$ photons in order B projects order A onto a loss-smeared Fock state: with an
# ideal herald its Mandel parameter is exactly $Q = -\eta_A$, while the unheralded marginal of A is thermal, $Q = \bar n_A$
# (`heralded_interorder_stats`).

# %%
from ultrafastq.hhg_click_statistics import heralded_interorder_stats

etas = np.linspace(0.2, 1.0, 9)
q_her = np.array([heralded_interorder_stats(0.8, herald_n=1, eta_a=e)["mandel_q"] for e in etas])
her06 = heralded_interorder_stats(0.8, herald_n=1, eta_a=0.6)
print(f"r = 0.8, eta_A = 0.6: herald probability {her06['herald_probability']:.4f}, heralded Q = {her06['mandel_q']:+.4f}, "
      f"unheralded marginal Q = {her06['marginal']['mandel_q']:+.4f} (thermal, g2 = {her06['marginal']['g2']:.3f})")

fig, ax = plt.subplots()
ax.plot(etas, q_her, "o", label="heralded on one photon of order B")
ax.plot(etas, -etas, "k:", label=r"exact $Q = -\eta_A$")
ax.axhline(her06["marginal"]["mandel_q"], color="gray", ls="--", label=r"unheralded marginal ($\eta_A = 0.6$)")
ax.set(xlabel=r"efficiency of order A, $\eta_A$", ylabel="Mandel Q", title="Interorder heralding on a twin beam")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. Quantum non-Gaussianity and its depth
#
# A state is quantum non-Gaussian when its vacuum and single-photon probabilities $(P_0, P_1)$ lie above the boundary
# that every mixture of Gaussian states obeys (Filip and Mišta, Phys. Rev. Lett. 106, 200401 (2011);
# `gaussian_boundary`, `is_quantum_non_gaussian`). The displaced squeezed states that reach the boundary give it in
# closed form: at fixed $P_0$ the largest $P_1$ is $\max_r[-P_0(1+\tanh r)\ln(P_0\cosh r)]$. Near the vacuum a
# mixture of Gaussian states therefore carries a multi-photon probability $P(n \ge 2)$ of at least
# $\tfrac23(1-P_0)^3$ (`qng.gaussian_deficit`). The QNG depth is the attenuation (in dB) the state survives before it
# falls below the boundary (`qng_depth`, which scans to 40 dB). Loss never gives a single photon a multi-photon
# component, so it stays QNG at any loss and its depth is open-ended. A heralded state carries multi-photon
# contamination, which grows with the squeezing of the supermode. Under loss that contamination falls as the square of
# the transmission and the Gaussian floor as its cube, so the depth is finite. Here the herald is lossy
# ($\eta_B = 0.35$), as in experiments. The right panel shows this in the multi-photon probability: the heralded
# state's curve crosses the Gaussian floor at its depth, and the single photon, with none at all, never meets it.

# %%
from ultrafastq.hhg_click_statistics import binomial_thinning, gaussian_boundary, is_quantum_non_gaussian, qng_depth
from ultrafastq.hhg_click_statistics.qng import gaussian_deficit

p0g, p1g = gaussian_boundary()
floor = {x: gaussian_deficit(x) / x**3 for x in (1e-1, 1e-2, 1e-4)}
print("Gaussian floor of P(n >= 2), in units of (1 - P0)^3:", {x: round(v, 4) for x, v in floor.items()})
d1 = qng_depth(fock_pn(1, 4))
print(f"|1>: QNG depth {d1['depth_db']:.1f} dB (open-ended: {d1['open_ended']})")
depth = {}
for rr in (0.35, 0.7, 1.05):
    her = heralded_interorder_stats(rr, 1, eta_a=1.0, eta_b=0.35)
    d = qng_depth(her["p_conditional"][:30])
    depth[rr] = d["depth_db"] if d["qng_input"] else 0.0
    print(f"heralded state, r = {rr}: P0 = {her['p_conditional'][0]:.4f}, P1 = {her['p_conditional'][1]:.4f}, "
          f"QNG depth {depth[rr]:.2f} dB")

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
ax.plot(p0g, p1g, "k-", label="boundary of Gaussian mixtures")
for T in (1.0, 0.5, 0.2):
    pt = binomial_thinning(fock_pn(1, 4), T)
    ax.plot(pt[0], pt[1], "o", ms=8, label=f"|1> through transmission {T}")
th = thermal_pn(1.5)
ax.plot(th[0], th[1], "s", color="gray", label="thermal light (not QNG)")
ax.set(xlabel="$P_0$", ylabel="$P_1$", title="The QNG criterion")
ax.legend(fontsize=8)
xs = np.logspace(-3.5, -0.2, 60)
ax2.loglog(xs, [gaussian_deficit(x) for x in xs], "k-", label=r"Gaussian floor of $P(n \geq 2)$")
ax2.loglog(xs, 2.0 / 3.0 * xs**3, ":", color="gray", label=r"$\frac{2}{3}(1 - P_0)^3$")
her07 = heralded_interorder_stats(0.7, 1, eta_a=1.0, eta_b=0.35)["p_conditional"][:30]
thinned = [binomial_thinning(her07, T) for T in np.logspace(-3.5, 0.0, 80)]
ax2.loglog([q[1:].sum() for q in thinned], [q[2:].sum() for q in thinned], "-", color="C1",
           label="heralded state, r = 0.7, under loss")
ax2.set(xlabel=r"$1 - P_0$", ylabel=r"$P(n \geq 2)$", title="Near the vacuum (the single photon has none)")
ax2.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. The Duan-Simon test
#
# For two modes, the sum of the Einstein-Podolsky-Rosen (EPR) variances ${\rm Var}(x_1 - x_2) + {\rm Var}(p_1 + p_2)$ (with the best sign
# pairing) is at least 2 for every separable state (vacuum variance 1/2). A two-mode squeezed vacuum gives $2e^{-2r}$
# (`duan_simon_criterion`).

# %%
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.hhg_click_statistics import duan_simon_criterion

vac = duan_simon_criterion(MultimodeGaussianState.vacuum(2).cov)
tms = duan_simon_criterion(MultimodeGaussianState.two_mode_squeezed(0.8).cov)
print(f"vacuum: {vac['value']:.4f} (bound {vac['bound']}, violated {vac['violated']})")
print(f"two-mode squeezed, r = 0.8: {tms['value']:.4f} = 2 e^-2r = {2 * np.exp(-1.6):.4f} (violated {tms['violated']})")

# %% [markdown]
# ## 6. Anti-bunching, and its dilution by many emitters
#
# Anti-bunching, $g^{(2)} < 1$, needs no heralding. `antibunching_witness` estimates $g^{(2)}$ and its standard error
# for a shot budget; `fock_reference` gives the closed forms of a Fock state behind loss ($g^{(2)} = 1 - 1/n$ is
# unchanged by loss, the Mandel parameter scales with $\eta$). The catch is the number of emitters: $N$ independent
# emitters dilute any single-emitter $g^{(2)}$ towards one, $g^{(2)}_N = 1 + (g^{(2)}_1 - 1)/N$ (`diluted_g2`), so a
# certification needs $N^2$ times more shots; `emitter_number_crossover` finds the largest $N$ a shot budget can still
# certify.

# %%
from ultrafastq.hhg_click_statistics import antibunching_witness, diluted_g2, emitter_number_crossover, fock_reference

aw = antibunching_witness(pn=binomial_thinning(fock_pn(3), 0.5), shots=10_000)
ref3 = fock_reference(3, 0.5)
print(f"Fock |3> behind 50 % loss: g2 = {aw['g2']:.4f} +- {aw['g2_stderr']:.4f} ({aw['significance']:.0f} sigma below one), "
      f"Mandel Q = {aw['mandel_q']:+.3f}; closed forms g2 = {ref3['g2']:.4f}, Q = {ref3['mandel_q']:+.3f}")
dl = diluted_g2(0.5, [1, 2, 5, 10, 100])
print("g2 = 0.5 per emitter, diluted over N = 1, 2, 5, 10, 100:", np.round(dl["g2"], 4))
cross = emitter_number_crossover(0.5, shots=100_000)
print(f"largest emitter number certifiable with 1e5 shots: N* = {cross['n_star']:.1f}")

# %% [markdown]
# ## Checks
#
# The click witnesses of coherent, thermal and Fock light; the squeezed-vacuum $g^{(2)}$; the sub-Poissonian displaced
# squeezed state; $Q = -\eta_A$ for ideal heralding and the thermal marginal; the Gaussian floor $\tfrac23(1-P_0)^3$
# near the vacuum, the open-ended QNG of $|1\rangle$ and the depth falling with the supermode squeezing; Duan-Simon;
# and the anti-bunching closed forms and dilution law.

# %%
assert abs(qb["coherent, n = 3"]) < 1e-9 and qb["thermal, n = 3"] > 0 and qb["Fock |3>"] < 0
assert all(v < 0 for v in eff.values()) and eff[0.1] > eff[0.5] > eff[1.0]
assert abs(stats["squeezed vacuum r = 2.5"]["g2"] - (3 + 1 / np.sinh(2.5) ** 2)) < 1e-9
assert abs(stats["coherent alpha = 1.08"]["mandel_q"]) < 1e-9 and stats["amplitude-squeezed, alpha = 1.08, r = 0.25"]["mandel_q"] < 0
assert np.allclose(q_her, -etas, atol=1e-9)
nbar_a = 0.6 * np.sinh(0.8) ** 2
assert abs(her06["marginal"]["mandel_q"] - nbar_a) < 1e-6 and abs(her06["marginal"]["g2"] - 2) < 1e-9
assert d1["open_ended"] and d1["depth_db"] == 40.0 and depth[0.35] > depth[0.7] > depth[1.05] > 0
assert abs(floor[1e-4] - 2 / 3) < 1e-3 and floor[1e-1] < floor[1e-2] < floor[1e-4]
assert is_quantum_non_gaussian(0.0, 1.0) and not is_quantum_non_gaussian(th[0], th[1])
assert abs(vac["value"] - 2) < 1e-12 and not vac["violated"]
assert abs(tms["value"] - 2 * np.exp(-1.6)) < 1e-12 and tms["violated"]
assert abs(aw["g2"] - (1 - 1 / 3)) < 1e-9 and abs(ref3["mandel_q"] + 0.5) < 1e-12 and aw["antibunched"]
assert np.allclose(dl["g2"], 1 + (0.5 - 1) / np.array([1, 2, 5, 10, 100]))
assert cross["certifiable"] and cross["n_star"] > 10
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Clicks of a multiplexed detector certify non-classical light through the sub-binomial parameter $Q_B < 0$.
# - Two harmonics on one squeezed supermode form a twin beam: heralding one of them makes the other sub-Poissonian,
#   $Q = -\eta_A$.
# - QNG places $(P_0, P_1)$ above the Gaussian-mixture boundary, which follows in closed form from displaced squeezed
#   states; the single photon stays QNG at any loss, and multi-photon contamination makes the depth finite.
# - Anti-bunching is diluted by the number of emitters as $1/N$: a macroscopic medium needs heralding or very few
#   emitters.
# - Next: entangled harmonic combs from resonant media ([2.11](11_resonant_entangler.ipynb)).
#   Detection and inference at large, with finite shots, are
#   in [chapter 7](../07_detection_inference_evidence/README.md).
