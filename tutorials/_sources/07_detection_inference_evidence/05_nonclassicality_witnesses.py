# %% [markdown]
# A **witness** is a quantity with a classical bound: any state whose Glauber-Sudarshan $P$ function is a probability
# distribution (a mixture of coherent states) respects it, so a violation proves nonclassicality; for two modes, any
# separable state respects an entanglement witness. Each witness sees some nonclassical states and is blind to others,
# and each degrades differently under loss and noise. This notebook puts the witnesses of the library side by side:
#
# | Witness | Classical (separable) bound | Library |
# |---|---|---|
# | Mandel $Q = (\mathrm{Var}\,n - \bar n)/\bar n$, $g^{(2)} = \langle n(n-1)\rangle/\bar n^2$ | $Q \ge 0$, $g^{(2)} \ge 1$ | `states.mandel_q`, `measure.g2_inequality` |
# | sub-binomial $Q_B$ of a click array | $Q_B \ge 0$ | `measure.multiplexed_clicks` |
# | Klyshko $K_n = (n+1)p_{n-1}p_{n+1} - n p_n^2$ of the photon-number distribution | $K_n \ge 0$ | computed here from `states.squeezed_vacuum_pn` and `measure.loss_channel` |
# | second-order moment matrix $D = \langle :f^\dagger f:\rangle$, $f \in (1, a, a^\dagger)$ | $\det D \ge 0$ | `observables.moment_matrix_witness` |
# | Cauchy-Schwarz $R = g^{(2)}_{12}/\sqrt{g^{(2)}_{11}g^{(2)}_{22}}$ | $R \le 1$ | `gaussian_multimode.cross_g2`, `expdesign.cauchy_schwarz_witness` |
# | Duan-Simon $S = \min_\pm[\mathrm{Var}(x_A \pm x_B) + \mathrm{Var}(p_A \mp p_B)]$ | $S \ge 2$ (separable) | `hhg_click_statistics.duan_simon_criterion` |
# | PPT: smallest symplectic eigenvalue $\tilde\nu_-$ of the partial transpose | $\tilde\nu_- \ge 1/2$ (separable) | `qhhg.entangled_xuv.entanglement_witnesses` |
#
# (Vacuum variance $1/2$ throughout.) For two-mode Gaussian states the PPT test is necessary and sufficient; Duan-Simon
# with unit weights is only sufficient; Cauchy-Schwarz certifies nonclassical correlations, not entanglement.
#
# **You will learn**
# - which witness fires for Fock, coherent, thermal, squeezed and heralded states, and why squeezed vacuum escapes the
#   witnesses built on the second moments of the counts, while Klyshko's criterion on its photon-number distribution
#   sees it down to a finite transmission and the moment matrix at any loss;
# - how loss scales $Q$ but leaves $g^{(2)}$ and the Cauchy-Schwarz ratio unchanged;
# - where Duan-Simon misses entanglement that the PPT test finds, and how added noise destroys both.
#
# Library modules used: `ultrafastq.states`, `ultrafastq.measure`, `ultrafastq.observables`,
# `ultrafastq.gaussian_multimode`, `ultrafastq.hhg_click_statistics`, `ultrafastq.qhhg.entangled_xuv`, `ultrafastq.channels`,
# `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import ultrafastq as uq
from ultrafastq.channels import GaussianChannel
from ultrafastq.gaussian_multimode import MultimodeGaussianState, cross_g2
from ultrafastq.hhg_click_statistics import duan_simon_criterion
from ultrafastq.measure import ClickDetector, g2_inequality, loss_channel, multiplexed_clicks
from ultrafastq.observables import evaluate, moment_matrix, moment_matrix_witness
from ultrafastq.qhhg.entangled_xuv import entanglement_witnesses, two_mode_squeezed_covariance
from ultrafastq.states import GaussianState, coherent_pn, mandel_q, squeezed_vacuum_pn, thermal_pn
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")


def fock(n, n_max=12):
    p = np.zeros(n_max + 1)
    p[n] = 1.0
    return p

# %% [markdown]
# ## 1. Photon-number witnesses on five states
#
# Sub-Poissonian statistics ($Q < 0$, $g^{(2)} < 1$) need a nonclassical state. Fock states are the extreme case;
# coherent light sits on the bound, thermal light above it. Squeezed vacuum is nonclassical too, but its photons come in
# pairs: it is *super*-Poissonian, $g^{(2)} = 3 + 1/\bar n$, and no witness built on the second moments of the counts
# ($Q$, $g^{(2)}$, $Q_B$) can see it. (Its moments come from the observable registry, `observables.evaluate`.)
#
# Photon counting is not blind to it, though. Every classical state obeys Klyshko's criterion
# $K_n = (n+1)p_{n-1}p_{n+1} - n p_n^2 \ge 0$ for all $n \ge 1$ (Klyshko, Phys. Lett. A 213, 7 (1996)): Poissonian light
# sits on the bound for every $n$. The even-odd structure of the squeezed vacuum violates it: with the odd numbers
# empty, $K_2 = -2p_2^2$. A photon-number-resolving detector therefore sees the squeezing; section 3 follows the
# criterion under loss.
#
# `measure.g2_inequality` calls a distribution nonclassical only when $g^{(2)}$ falls below 1 by more than the precision
# of its moments. That precision covers the floating-point round-off and the probability that a truncated
# distribution leaves out. Coherent light, exactly on the bound, is therefore not called nonclassical, although its
# computed $g^{(2)}$ differs from 1 in the last digits.

# %%
sq = GaussianState.squeezed_vacuum(0.5)
print(f"{'state':18s} {'mean n':>7s} {'g2':>8s} {'Q':>8s}  nonclassical (tolerance)")
witness = {}
for name, pn in (("Fock |1>", fock(1)), ("Fock |2>", fock(2)), ("coherent", coherent_pn(1.0, 40)), ("thermal", thermal_pn(1.0, 200))):
    witness[name] = w = g2_inequality(pn)
    q = round(mandel_q(pn), 12) + 0.0
    print(f"{name:18s} {w['mean_n']:7.3f} {w['g2']:8.4f} {q:+8.4f}  {w['nonclassical']} ({w['tolerance']:.0e})")
n_sq, g2_sq = evaluate("mean_photons", sq).value[0], evaluate("g2", sq).value
print(f"{'squeezed vacuum':18s} {n_sq:7.3f} {g2_sq:8.4f} {n_sq * (g2_sq - 1):+8.4f}  {g2_sq < 1}   "
      f"(3 + 1/n = {3 + 1 / n_sq:.4f})")


def klyshko(pn, n):
    """K_n = (n+1) p_{n-1} p_{n+1} - n p_n^2, non-negative for every classical state."""
    return (n + 1) * pn[n - 1] * pn[n + 1] - n * pn[n] ** 2


sq_pn = squeezed_vacuum_pn(0.5, 80)
k_min = {name: min(klyshko(pn, n) for n in (1, 2, 3))
         for name, pn in (("Fock |1>", fock(1)), ("Fock |2>", fock(2)), ("coherent", coherent_pn(1.0, 40)),
                          ("thermal", thermal_pn(1.0, 200)), ("squeezed vacuum", sq_pn))}
print("smallest Klyshko K_n, n = 1 to 3: " + ", ".join(f"{name} {round(k, 12) + 0.0:+.4f}" for name, k in k_min.items()))
print(f"squeezed vacuum: K_2 = {klyshko(sq_pn, 2):+.5f} = -2 p_2^2 = {-2 * sq_pn[2] ** 2:+.5f}")

# %% [markdown]
# The squeezed vacuum's photon-number law as the `photon_ladder` view draws it on a logarithmic axis: only even
# numbers, the photons of a squeezed vacuum come in pairs, which makes its counts super-Poissonian ($Q$ = 1.543,
# $g^{(2)}$ = 6.683) although the state is nonclassical. The empty odd rungs are what Klyshko's criterion detects.

# %%
viz.mechanism(name="photon_ladder", kind="squeezed_vacuum", nbar=float(n_sq), log=True)

# %% [markdown]
# The registry's $g^{(2)}$ of the state as `viz.draw` draws the `ObservableResult` that `observables.evaluate`
# returns: 6.683 = 3 + 1/0.2715, in the Gaussian representation. The badge reads "? no validity statement": the
# result states none.

# %%
viz.draw(evaluate("g2", sq))

# %% [markdown]
# ## 2. Loss scales $Q$ but not $g^{(2)}$
#
# Behind a loss $\eta$ a Fock state $|n\rangle$ becomes binomial, with mean $n\eta$ and variance $n\eta(1-\eta)$:
# $g^{(2)} = 1 - 1/n$ stays, while $Q = -\eta$ for every $n$ shrinks towards the classical bound. A click array of 8
# elements sees the same through $Q_B$, which also shrinks with the efficiency but stays negative.

# %%
etas = np.linspace(0.05, 1.0, 20)
q1 = [mandel_q(loss_channel(fock(1), e)) for e in etas]
q2 = [mandel_q(loss_channel(fock(2), e)) for e in etas]
g2_1 = [g2_inequality(loss_channel(fock(2), e))["g2"] for e in etas]
qb1 = [multiplexed_clicks(fock(1), 8, ClickDetector(efficiency=e))["q_binomial"] for e in etas]
qb2 = [multiplexed_clicks(fock(2), 8, ClickDetector(efficiency=e))["q_binomial"] for e in etas]
print(f"Fock |2> behind loss: g2 = {min(g2_1):.6f} ... {max(g2_1):.6f} for every eta")
print(f"Fock |1> at eta = 0.5: Q = {mandel_q(loss_channel(fock(1), 0.5)):+.4f}, Q_B = "
      f"{multiplexed_clicks(fock(1), 8, ClickDetector(efficiency=0.5))['q_binomial']:+.4f}")

fig, ax = plt.subplots()
ax.plot(etas, q1, label=r"$Q$, any Fock state")
ax.plot(etas, qb1, "--", label=r"$Q_B$ (8 clicks), Fock $|1\rangle$")
ax.plot(etas, qb2, ":", label=r"$Q_B$ (8 clicks), Fock $|2\rangle$")
ax.axhline(0, color="k", lw=0.8)
ax.set(xlabel=r"detection efficiency $\eta$", ylabel="witness value", title="Photon-number witnesses under loss")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The click distributions behind the $Q_B$ curves, at $\eta = 0.5$, as the `click_statistics` view draws Fock
# $|1\rangle$ and $|2\rangle$ through the 8 elements: one photon gives at most one click and $Q_B = -0.467$, two
# give $Q_B = -0.451$, both below the binomial bound of classical light.

# %%
viz.mechanism(name="click_statistics", laws={"Fock |1>": fock(1), "Fock |2>": fock(2)}, n_detectors=8,
              efficiency=0.5)

# %% [markdown]
# ## 3. The moment matrix sees squeezing at any loss
#
# The matrix of normally ordered moments over $(1, a, a^\dagger)$ is positive semidefinite for every classical state;
# a negative determinant witnesses nonclassicality, and for Gaussian states it is negative exactly when the state is
# squeezed. For squeezed vacuum $\det D = \bar n^2 - |\langle a^2\rangle|^2 = -\eta^2\sinh^2 r$ behind a loss $\eta$:
# smaller, never zero. Coherent light gives exactly zero, thermal light a positive determinant.
#
# Klyshko's criterion on the counts does not reach as far. Loss fills the odd numbers, and for strong loss $K_2$ takes
# the sign of $6\sinh^4 r + 3\sinh^2 r - 1$: negative at any loss only for $\sinh^2 r < 0.229$. For $r = 0.5$
# ($\sinh^2 r = 0.272$) the violation ends at a transmission of 0.066.

# %%
print("moment matrix of the squeezed vacuum (r = 0.5), real here:\n", np.round(moment_matrix(sq).real, 4) + 0.0)
dets = []
for eta in (1.0, 0.5, 0.1, 0.01):
    st = GaussianChannel.loss([eta]).on(sq)
    w = moment_matrix_witness(st)
    dets.append(w["determinant"])
    print(f"eta = {eta:5.2f}: det D = {w['determinant']:+.3e} (-eta^2 sinh^2 r = {-eta**2 * np.sinh(0.5)**2:+.3e}), "
          f"nonclassical: {w['nonclassical']}, g2 = {evaluate('g2', st).value:.3f}, min variance {evaluate('min_variance', st).value:.4f}")
thermal_state = GaussianState(np.zeros(2), 1.5 * np.eye(2))
for name, st in (("coherent", GaussianState.coherent(1.2)), ("thermal (1 photon)", thermal_state)):
    print(f"{name:18s}: det D = {moment_matrix_witness(st)['determinant']:+.3e}")


def k2_relative(eta, pn=sq_pn):
    lossy = loss_channel(pn, eta)
    return klyshko(lossy, 2) / lossy[2] ** 2


k2_loss = {eta: k2_relative(eta) for eta in (1.0, 0.5, 0.1, 0.01)}
eta_klyshko = brentq(k2_relative, 1e-3, 0.5)
print("Klyshko K_2/p_2^2 of the squeezed vacuum behind loss: " + ", ".join(f"eta = {e}: {k:+.3f}" for e, k in k2_loss.items()))
print(f"violated down to eta = {eta_klyshko:.3f}; strong-loss limit 2 (6 s^4 + 3 s^2 - 1)/(3 s^2 + 1)^2 = "
      f"{2 * (6 * n_sq**2 + 3 * n_sq - 1) / (3 * n_sq + 1) ** 2:+.3f} with s^2 = sinh^2 r = {n_sq:.3f}")

# %% [markdown]
# ## 4. Two modes: Cauchy-Schwarz, Duan-Simon and PPT under symmetric loss
#
# For a two-mode squeezed vacuum each mode alone is thermal ($g^{(2)} = 2$), but the cross-correlation exceeds the
# Cauchy-Schwarz bound, $R = 1 + 1/(2\sinh^2 r)$, and does so at any loss, because $g^{(2)}$ ratios are loss invariant.
# The entanglement witnesses weaken with the transmission $T$: $S = 2(Te^{-2r} + 1 - T)$ and
# $\tilde\nu_- = S/4$, but both stay below their bounds for every $T > 0$.

# %%
r = 0.7
print(f"{'T':>5s} {'Cauchy-Schwarz R':>17s} {'Duan S':>8s} {'PPT nu':>8s} {'log-neg (ln)':>12s}")
for T in (1.0, 0.5, 0.1):
    cov = two_mode_squeezed_covariance(r, transmission=T)
    cs = cross_g2(MultimodeGaussianState(np.zeros(4), cov), 0, 1)
    ew = entanglement_witnesses(cov)
    print(f"{T:5.2f} {cs['cs_ratio']:17.4f} {ew['duan']:8.4f} {ew['ppt_eigenvalue']:8.4f} {ew['log_negativity']:12.4f}")
print(f"closed forms: R = {1 + 1 / (2 * np.sinh(r)**2):.4f}; S(T = 0.5) = {2 * (0.5 * np.exp(-2 * r) + 0.5):.4f}")

# %% [markdown]
# The two-mode state at $T = 0.5$ as the `phase_space` view draws the joint distribution of $x_A$ and $x_B$: each
# mode alone is thermal, a broad circle, but their quadratures are correlated, corr$(x_A, x_B)$ = 0.604, which a
# one-mode view of either hides. The correlated $x$ make $\mathrm{Var}(x_A - x_B)$ small and the anticorrelated $p$
# make $\mathrm{Var}(p_A + p_B)$ small: the pairing of the Duan-Simon sum that `duan_simon_criterion` takes, the
# smaller of the two.

# %%
viz.mechanism(MultimodeGaussianState(np.zeros(4), two_mode_squeezed_covariance(r, transmission=0.5)), "phase_space",
              joint="x")

# %% [markdown]
# ## 5. Added noise destroys both, and Cauchy-Schwarz is not an entanglement test
#
# Thermal noise added to both arms (in photons per mode, at $T = 0.5$) raises every variance. For this phase-insensitive
# family (covariance blocks $a\mathbb 1$, $b\mathbb 1$ and correlations $\pm c$) the PPT test and the Cauchy-Schwarz ratio
# fail at exactly the same noise, because both reduce to $c^2 > (a - \tfrac12)(b - \tfrac12)$. In general they answer
# different questions, as the second cell shows.

# %%
noise = np.linspace(0.0, 0.4, 41)
ppt, duan, csr = [], [], []
for nth in noise:
    cov = two_mode_squeezed_covariance(r, transmission=0.5, thermal=nth)
    ew = entanglement_witnesses(cov)
    ppt.append(ew["ppt_eigenvalue"])
    duan.append(ew["duan"] / 4)
    csr.append(cross_g2(MultimodeGaussianState(np.zeros(4), cov), 0, 1)["cs_ratio"])
ppt, duan, csr = map(np.asarray, (ppt, duan, csr))
print(f"on the grid: PPT entangled up to {noise[ppt < 0.5].max():.2f} photons of added noise; Cauchy-Schwarz violated up "
      f"to {noise[csr > 1].max():.2f}")

fig, ax = plt.subplots()
ax.plot(noise, 2 * ppt, label=r"$2\tilde\nu_-$ (PPT; entangled below 1)")
ax.plot(noise, 2 * duan, "--", label=r"$S/2$ (Duan-Simon; entangled below 1)")
ax.plot(noise, 1 / csr, ":", label=r"$1/R$ (Cauchy-Schwarz; violated below 1)")
ax.axhline(1.0, color="k", lw=0.8)
ax.set(xlabel="added thermal noise (photons per mode)", ylabel="witness / bound",
       title=r"Two-mode squeezed vacuum, $r$ = 0.7, $T$ = 0.5")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# A squeezed vacuum split on a 50:50 beam splitter is entangled (its log-negativity is $r$) and phase-sensitive. Its
# intensity correlations sit exactly on the Cauchy-Schwarz bound, $R = 1$, so that witness reports nothing.

# %%
from ultrafastq.gaussian_multimode import beamsplitter_symplectic, squeezer_symplectic

S_bs = beamsplitter_symplectic(2, 0, 1, np.pi / 4) @ squeezer_symplectic([r, 0.0])
cov_bs = S_bs @ (0.5 * np.eye(4)) @ S_bs.T
cs_bs = cross_g2(MultimodeGaussianState(np.zeros(4), cov_bs), 0, 1)
ew_bs = entanglement_witnesses(cov_bs)
print(f"split squeezed vacuum (r = {r}): Cauchy-Schwarz R = {cs_bs['cs_ratio']:.6f} (violated: {cs_bs['cs_violated']}), "
      f"PPT nu = {ew_bs['ppt_eigenvalue']:.4f} (entangled: {ew_bs['entangled']}), log-negativity {ew_bs['log_negativity']:.4f}")

# %% [markdown]
# ## 6. Unbalanced loss: Duan-Simon misses what the PPT test finds
#
# The Duan-Simon sum with unit weights is tuned to symmetric states. When only one arm is lossy (transmission $T_B$ on
# mode B), the state stays entangled for any $T_B > 0$, as the PPT test shows, but the unweighted sum crosses its bound.

# %%
def one_arm_loss(cov, t_b):
    g = np.array([1.0, 1.0, np.sqrt(t_b), np.sqrt(t_b)])
    return cov * np.outer(g, g) + np.diag([0.0, 0.0, 0.5 * (1 - t_b), 0.5 * (1 - t_b)])


unbalanced = {}
for t_b in (1.0, 0.5, 0.2, 0.05):
    cov = one_arm_loss(two_mode_squeezed_covariance(r), t_b)
    ew = entanglement_witnesses(cov)
    ds = duan_simon_criterion(cov)
    unbalanced[t_b] = (ds, ew)
    print(f"T_B = {t_b:4.2f}: Duan S = {ds['value']:.3f} (violated: {ds['violated']}), PPT nu = {ew['ppt_eigenvalue']:.4f} "
          f"(entangled: {ew['entangled']}), log-negativity {ew['log_negativity']:.3f}")

# %% [markdown]
# ## Checks
#
# The verdicts of `g2_inequality` (Fock states nonclassical; coherent light within its tolerance of the bound and
# thermal light above it), and the closed forms of every witness: Fock $g^{(2)} = 1 - 1/n$ at any loss and $Q = -\eta$,
# squeezed vacuum's $g^{(2)} = 3 + 1/\bar n$ and $\det D = -\eta^2\sinh^2 r$, coherent $\det D = 0$, Klyshko's criterion
# (violated by the Fock states and by squeezed vacuum down to a transmission of 0.066, on the bound for coherent
# light, respected by thermal light, with the strong-loss limit of $K_2$), the Cauchy-Schwarz
# ratio and the Duan sum of the lossy two-mode squeezed vacuum, the coinciding thresholds of the phase-insensitive
# family, the split squeezed vacuum on the Cauchy-Schwarz bound, and the PPT verdict under unbalanced loss.

# %%
assert witness["Fock |1>"]["nonclassical"] and witness["Fock |2>"]["nonclassical"]
assert not witness["coherent"]["nonclassical"] and not witness["thermal"]["nonclassical"]
assert abs(witness["coherent"]["g2"] - 1) < witness["coherent"]["tolerance"]
assert np.allclose(g2_1, 0.5, atol=1e-12)
assert np.allclose(q1, -etas, atol=1e-12) and np.allclose(q2, -etas, atol=1e-12)
assert all(q < 0 for q in qb1 + qb2) and abs(multiplexed_clicks(coherent_pn(1.0, 40), 8, ClickDetector(efficiency=0.5))["q_binomial"]) < 1e-9
assert abs(g2_sq - (3 + 1 / n_sq)) < 1e-9 and abs(n_sq - np.sinh(0.5) ** 2) < 1e-12
for eta, d in zip((1.0, 0.5, 0.1, 0.01), dets):
    assert abs(d + eta**2 * np.sinh(0.5) ** 2) < 1e-12 and d < 0
assert abs(moment_matrix_witness(GaussianState.coherent(1.2))["determinant"]) < 1e-12
assert moment_matrix_witness(thermal_state)["determinant"] > 0
assert k_min["Fock |1>"] == -1.0 and k_min["Fock |2>"] == -2.0 and abs(k_min["coherent"]) < 1e-15 and k_min["thermal"] > 0
assert abs(klyshko(sq_pn, 2) + 2 * sq_pn[2] ** 2) < 1e-15 and k_min["squeezed vacuum"] < 0
assert k2_loss[1.0] < k2_loss[0.5] < k2_loss[0.1] < 0 < k2_loss[0.01] and 0.06 < eta_klyshko < 0.07
assert abs(k2_relative(1e-4) - 2 * (6 * n_sq**2 + 3 * n_sq - 1) / (3 * n_sq + 1) ** 2) < 1e-3
assert k2_relative(1e-4, squeezed_vacuum_pn(0.45, 80)) < 0 < 0.229 - np.sinh(0.45) ** 2
for T in (1.0, 0.5, 0.1):
    cov = two_mode_squeezed_covariance(r, transmission=T)
    assert abs(cross_g2(MultimodeGaussianState(np.zeros(4), cov), 0, 1)["cs_ratio"] - (1 + 1 / (2 * np.sinh(r) ** 2))) < 1e-9
    S = 2 * (T * np.exp(-2 * r) + 1 - T)
    assert abs(entanglement_witnesses(cov)["duan"] - S) < 1e-12 and abs(entanglement_witnesses(cov)["ppt_eigenvalue"] - S / 4) < 1e-12
assert ppt[0] < 0.5 and ppt[-1] > 0.5 and csr[0] > 1 and csr[-1] < 1 and np.array_equal(ppt < 0.5, csr > 1)
assert abs(cs_bs["cs_ratio"] - 1) < 1e-9 and not cs_bs["cs_violated"] and ew_bs["entangled"] and abs(ew_bs["log_negativity"] - r) < 1e-9
ds, ew = unbalanced[0.05]
assert not ds["violated"] and ew["entangled"] and ew["log_negativity"] > 0
assert all(unbalanced[t][1]["entangled"] for t in unbalanced)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Photon-number witnesses ($Q$, $g^{(2)}$, $Q_B$) certify sub-Poissonian light; loss scales $Q$ and $Q_B$ towards zero
#   but leaves $g^{(2)}$ unchanged. Squeezed vacuum escapes these second-moment witnesses. Klyshko's criterion on its
#   photon-number distribution sees it down to a transmission set by the squeezing (0.066 for $r = 0.5$, any loss for
#   $\sinh^2 r < 0.229$), and the moment-matrix determinant (`observables.moment_matrix_witness`) at any loss.
# - For two modes, the Cauchy-Schwarz ratio is loss invariant and certifies nonclassical correlations; Duan-Simon and
#   the PPT eigenvalue certify entanglement, and only PPT is complete for two-mode Gaussian states (it survives
#   unbalanced loss where the unweighted Duan sum fails). An entangled split squeezed vacuum sits on the Cauchy-Schwarz
#   bound. Added noise destroys all of them.
# - A witness computed from a model is a statement about a state; from data it needs error bars: notebooks 7.7
#   (bootstrap) and 7.10 (the shots a witness needs).
