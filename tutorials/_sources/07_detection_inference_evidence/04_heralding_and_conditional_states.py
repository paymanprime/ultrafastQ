# %% [markdown]
# A measurement on one mode of an entangled pair changes the state of the other: the partner is **heralded** by the
# outcome. This is how single photons, cat-like states and squeezed states are prepared from Gaussian resources, and
# how the library conditions the state of one harmonic on a measurement of another harmonic or of the
# driver. For a measurement element $\Pi$ on mode B the heralded state of mode A is
# $$\rho_A^{(\Pi)} = \frac{\mathrm{Tr}_B[\rho_{AB}\,(\mathbb 1\otimes\Pi)]}{\mathrm{Tr}[\rho_{AB}\,(\mathbb 1\otimes\Pi)]},$$
# and the denominator is the probability of the herald. `nongaussian.heralding.condition_mixture` applies this to a sum
# of Gaussians in phase space, component by component, for three kinds of $\Pi$: a photon count $n$ (through any
# efficiency and counter response), a click ($\mathbb 1 - |0\rangle\langle 0|$) and a quadrature value. A count leaves a
# polynomial times a Gaussian, a click a signed sum of Gaussians, a quadrature a Gaussian (the Schur complement).
#
# The resource here is the two-mode squeezed vacuum $|\psi\rangle = \sum_k \tanh^k r/\cosh r\,|k\rangle|k\rangle$ with
# $r = 0.6$.
#
# **You will learn**
# - the photon-number posterior after a click, and why heralding raises the mean of fluctuating light;
# - how counting $n$ photons in one mode leaves the other in the Fock state $|n\rangle$ with probability
#   $(1-t^2)t^{2n}$, $t = \tanh r$, and what an inefficient herald does to its Wigner negativity;
# - heralding on a click by two routes, and on a quadrature (remote preparation of squeezing);
# - heralding through a realistic counter (crosstalk, saturation, resolution), checked against QuTiP.
#
# Conditioning the harmonics of a strong-field source on a measured driver is the subject of
# [chapter 2](../02_quantum_hhg/README.md). Library modules used: `ultrafastq.nongaussian.heralding`,
# `ultrafastq.theory.harmonic_state`, `ultrafastq.povm`, `ultrafastq.measure`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import povm
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.measure import PNRDetector, condition_on_click
from ultrafastq.nongaussian.heralding import condition_mixture, herald_click, heralded_tmsv_reference
from ultrafastq.qhhg.entangled_xuv import two_mode_squeezed_covariance
from ultrafastq.states import coherent_pn, mean_n, thermal_pn
from ultrafastq.theory.harmonic_state import HarmonicMixture
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. A click in a weak tap
#
# Before any entanglement: tapping a fraction $\eta$ of a beam onto a click detector and keeping the shots with a click
# reweights the photon-number distribution, $P(n \mid \text{click}) \propto P(n)\,[1 - (1-\eta)^n]$. For a weak tap the
# weight is $\approx\eta n$, so the conditional mean is $\langle n^2\rangle/\langle n\rangle$: $2\bar n + 1$ for thermal
# light, $\bar n + 1$ for coherent light. Post-selection on a click favours the bright shots of a fluctuating source.

# %%
for name, pn, nbar, want in (("thermal", thermal_pn(4.0, 600), 4.0, 9.0), ("coherent", coherent_pn(2.0, 80), 4.0, 5.0)):
    post = condition_on_click(pn, efficiency=0.001)
    print(f"{name:8s} light, mean {nbar}: mean given a click {mean_n(post):.3f} (weak-tap limit {want})")

# %% [markdown]
# ## 2. Counting photons in one arm prepares Fock states in the other
#
# The two-mode squeezed vacuum is a single Gaussian component, entered as a `HarmonicMixture` over two modes (the
# labels 0 and 1 stand for any two modes, two harmonics in the library's use). Counting $n$ photons in mode 1 with an
# ideal detector leaves mode 0 in $|n\rangle$.

# %%
r = 0.6
t2 = np.tanh(r) ** 2
cov = two_mode_squeezed_covariance(r)
tmsv = HarmonicMixture((0, 1), np.array([1.0]), np.zeros((1, 4)), cov[None])
fock_results = {}
print(f"{'count n':>7s} {'P(n)':>10s} {'(1-t^2) t^2n':>13s}  heralded photon distribution P(k), k = 0..5")
for n in range(5):
    res = condition_mixture(tmsv, 1, "pnr", n)
    fock_results[n] = res
    pk = res["state"].photon_distribution(5)
    print(f"{n:7d} {res['probability']:10.6f} {(1 - t2) * t2**n:13.6f}  {np.round(pk, 6) + 0.0}")
print("type of the heralded state:", type(fock_results[1]["state"]).__name__)

# %% [markdown]
# The heralding scheme as a setup: the two-mode squeezed vacuum of $r = 0.6$ as a source of two modes
# (`viz.sources.state` of its Gaussian state), mode 0 read by an ideal photon-number-resolving counter and mode 1,
# the herald, counted by a second one, drawn with the efficiency 0.7 of the middle case of section 3 and, as there,
# no number resolution added.

# %%
viz.setup(viz.sources.state(MultimodeGaussianState(np.zeros(4), cov), label="two-mode squeezed vacuum"),
          [PNRDetector(efficiency=1.0, resolution_sigma=0.0), PNRDetector(efficiency=0.7, resolution_sigma=0.0)])

# %% [markdown]
# ## 3. An inefficient herald and the Wigner negativity
#
# A detector of efficiency $\eta$ that reports one photon may have missed others, so the heralded state is a mixture of
# $|1\rangle, |2\rangle, \dots$. Its Wigner function stays negative at the origin (the heralded state never contains
# vacuum, because a count needs at least one photon), but the negativity shrinks with $\eta$. For an ideal herald,
# $W_{|1\rangle}(0, 0) = -1/\pi$ and the Mandel parameter is $Q = -1$.

# %%
xs = np.linspace(-3, 3, 241)
etas = (1.0, 0.7, 0.4, 0.2)
cuts, stats = {}, {}
for eta in etas:
    s1 = condition_mixture(tmsv, 1, "pnr", 1, efficiency=eta)["state"]
    cuts[eta] = np.asarray(s1.wigner(xs, np.array([0.0]))).ravel()
    ph = s1.photon_statistics()
    stats[eta] = (float(cuts[eta][120]), s1.negativity_volume(), ph["mandel_q"], s1.photon_distribution(4))
    print(f"eta = {eta:3.1f}: W(0,0) = {stats[eta][0]:+.4f}, negativity volume {stats[eta][1]:.4f}, "
          f"Mandel Q = {ph['mandel_q']:+.3f}, P(k) = {np.round(stats[eta][3], 4) + 0.0}")

fig, ax = plt.subplots()
for eta in etas:
    ax.plot(xs, cuts[eta], label=rf"$\eta$ = {eta}")
ax.axhline(-1 / np.pi, color="k", ls=":", lw=1, label=r"$-1/\pi$")
ax.set(xlabel="x (p = 0)", ylabel="W(x, 0)", title="Heralded on one count: the Wigner function at p = 0")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The state heralded by one count at $\eta = 0.7$, as the `phase_space` view draws its Wigner function: negative at
# the origin, $\pi W(0, 0) = -0.707$ against the $-1$ of an ideal herald, because the photons the herald missed
# leave a mixture of $|1\rangle, |2\rangle, \dots$ with a shallower dip.

# %%
viz.mechanism(condition_mixture(tmsv, 1, "pnr", 1, efficiency=0.7)["state"], "phase_space")

# %% [markdown]
# ## 4. Heralding on a click, by two routes
#
# A click (one or more photons) leaves the other mode in the thermal distribution with its vacuum removed, with
# probability $\tanh^2 r$ and mean photon number $\cosh^2 r$ (`heralded_tmsv_reference` holds the closed form). The
# library has two routes: `condition_mixture(..., "click")` on the mixture, and `herald_click` on a Gaussian state, which
# returns the signed sum of the unconditioned state and the state conditioned on idler vacuum.

# %%
ref = heralded_tmsv_reference(r)
via_mixture = condition_mixture(tmsv, 1, "click")
via_gaussian = herald_click(MultimodeGaussianState(np.zeros(4), cov), signal=[0], idler=[1])
pts = np.linspace(-2.5, 2.5, 11)
w_mix = np.asarray(via_mixture["state"].wigner(pts, np.array([0.3]))).ravel()
w_gau = np.asarray(via_gaussian["state"].wigner(pts, np.array([0.3]))).ravel()
print(f"click probability: mixture {via_mixture['probability']:.6f}, herald_click {via_gaussian['herald_probability']:.6f}, "
      f"tanh^2 r = {t2:.6f}")
print(f"mean photon number: {via_mixture['state'].photon_statistics()['mean_n']:.6f} (cosh^2 r = {np.cosh(r)**2:.6f})")
print(f"largest difference of the two routes' Wigner functions on a line: {np.abs(w_mix - w_gau).max():.1e}")
print(f"W(0,0) after a click: {float(np.asarray(via_mixture['state'].wigner(np.array([0.0]), np.array([0.0]))).ravel()[0]):+.4f} "
      f"(closed form {ref['wigner_origin']:+.4f})")

# %% [markdown]
# ## 5. Heralding on a quadrature: remote squeezing
#
# Measuring $x_B = x_0$ on mode B projects mode A onto a Gaussian with the Schur complement of the covariance:
# $\mathrm{Var}(x_A) = 1/(2\cosh 2r)$, $\mathrm{Var}(p_A) = \cosh(2r)/2$ and mean $\tanh(2r)\,x_0$. Every outcome
# leaves mode A squeezed below the vacuum level, although mode A alone is thermal. Detector efficiency and electronic
# noise enter as in the homodyne POVM.

# %%
for x0, eta, eps in ((0.7, 1.0, 0.0), (0.7, 0.8, 0.0), (0.7, 0.8, 0.1)):
    res = condition_mixture(tmsv, 1, "homodyne", x0, efficiency=eta, excess_noise=eps)
    c, mu = res["state"].covs[0], res["state"].means[0]
    print(f"x_B = {x0}, eta = {eta}, eps = {eps}: Var x_A = {c[0, 0]:.4f}, Var p_A = {c[1, 1]:.4f}, <x_A> = {mu[0]:.4f}, "
          f"density of the outcome {res['probability']:.4f}")
print(f"closed forms (ideal): {0.5 / np.cosh(2 * r):.4f}, {0.5 * np.cosh(2 * r):.4f}, {np.tanh(2 * r) * 0.7:.4f}")
home = condition_mixture(tmsv, 1, "homodyne", 0.7)

# %% [markdown]
# ## 6. Heralding through a realistic counter, against QuTiP
#
# A real counter has an efficiency, prompt crosstalk, a saturation and a finite resolution. `povm.pnr_response_matrix`
# gives its response $R[m, k] = P(m \text{ reported} \mid k \text{ detected})$, and `condition_mixture(..., response=R)`
# heralds on the *reported* count. Here: efficiency 0.8, crosstalk 0.05,
# saturation at 8 counts and a resolution of 0.3 photons. The resolution lets the vacuum report "1" now and then, so
# the heralded "single photon" carries a vacuum component. QuTiP, in a truncated Fock basis of 30 states per mode, is
# the independent check.

# %%
import qutip as qt

R = povm.pnr_response_matrix(PNRDetector(efficiency=1.0, resolution_sigma=0.3), 12, crosstalk=0.05, saturation=8)
eta_c = 0.8


def qutip_heralded(r, eta, R, n_rep, N=30):
    """Mode A's photon distribution and the count's probability, given n_rep reported counts on mode B."""
    ket = sum(np.tanh(r) ** k / np.cosh(r) * qt.tensor(qt.basis(N, k), qt.basis(N, k)) for k in range(N))
    rho = ket * ket.dag()
    from scipy.stats import binom
    weights = [sum(binom.pmf(j, k, eta) * R[n_rep, j] for j in range(min(k, R.shape[1] - 1) + 1)) for k in range(N)]
    E = qt.Qobj(np.diag(weights))
    M = qt.tensor(qt.qeye(N), E)
    p = float((rho * M).tr().real)
    return p, np.real((rho * M).ptrace(0).diag()) / p


realistic = {}
for n_rep in (1, 2):
    res = condition_mixture(tmsv, 1, "pnr", n_rep, efficiency=eta_c, response=R)
    p_q, P_q = qutip_heralded(r, eta_c, R, n_rep)
    P_l = res["state"].photon_distribution(10)
    realistic[n_rep] = (res, p_q, P_q)
    print(f"reported {n_rep}: probability {res['probability']:.6f} (QuTiP {p_q:.6f}); P(k), k = 0..4: "
          f"{', '.join(f'{v:.4f}' for v in P_l[:5])}; largest difference from QuTiP {np.abs(P_l - P_q[:11]).max():.1e}")

# %%
fig, ax = plt.subplots()
k = np.arange(6)
ideal1 = fock_results[1]["state"].photon_distribution(5)
real1 = realistic[1][0]["state"].photon_distribution(5)
ax.bar(k - 0.2, ideal1, width=0.4, label="ideal counter")
ax.bar(k + 0.2, real1, width=0.4, label="realistic counter")
ax.plot(k, realistic[1][2][:6], "k_", ms=14, mew=2, label="QuTiP")
ax.set(xlabel="photon number k of the heralded mode", ylabel="P(k)", title="Heralded on one reported count")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The weak-tap posterior means, Fock states and their probabilities from photon counting, $W(0,0) = -1/\pi$ and the
# negativity shrinking with the herald's efficiency, the two click routes against each other and the closed form,
# the Schur complement, and the realistic counter against QuTiP.

# %%
assert abs(mean_n(condition_on_click(thermal_pn(4.0, 600), 0.001)) - 9.0) < 0.05
assert abs(mean_n(condition_on_click(coherent_pn(2.0, 80), 0.001)) - 5.0) < 0.01
for n, res in fock_results.items():
    target = np.zeros(6)
    target[n] = 1.0
    assert np.abs(res["state"].photon_distribution(5) - target).max() < 1e-9
    assert abs(res["probability"] - (1 - t2) * t2**n) < 1e-12
assert abs(stats[1.0][0] + 1 / np.pi) < 1e-9 and abs(stats[1.0][2] + 1.0) < 1e-9
negs = [stats[e][1] for e in etas]
assert all(a > b > 0 for a, b in zip(negs, negs[1:])) and all(stats[e][0] < 0 for e in etas)
assert abs(via_mixture["probability"] - t2) < 1e-12 and abs(via_gaussian["herald_probability"] - t2) < 1e-12
assert abs(via_mixture["state"].photon_statistics()["mean_n"] - np.cosh(r) ** 2) < 1e-9
assert np.abs(w_mix - w_gau).max() < 1e-10
c, mu = home["state"].covs[0], home["state"].means[0]
assert abs(c[0, 0] - 0.5 / np.cosh(2 * r)) < 1e-12 and abs(c[1, 1] - 0.5 * np.cosh(2 * r)) < 1e-12
assert abs(mu[0] - np.tanh(2 * r) * 0.7) < 1e-12
for n_rep, (res, p_q, P_q) in realistic.items():
    assert abs(res["probability"] - p_q) < 1e-6
    assert np.abs(res["state"].photon_distribution(10) - P_q[:11]).max() < 1e-6
assert realistic[1][0]["state"].photon_distribution(3)[0] > 0.05          # the resolution heralds some vacuum
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `measure.condition_on_click` reweights a photon-number distribution by a click; `nongaussian.heralding.condition_mixture`
#   conditions any mixture of Gaussians on a count, a click or a quadrature of one of its modes, exactly.
# - Counting $n$ photons on a two-mode squeezed vacuum heralds $|n\rangle$; an inefficient herald keeps the Wigner
#   function negative at the origin but shrinks the negativity; a click heralds the thermal state without its vacuum,
#   identically by the mixture route and by `herald_click`.
# - A quadrature outcome heralds a squeezed state (the Schur complement); a realistic counter's response matrix lets
#   vacuum and multi-photon terms into the heralded state, as QuTiP confirms to $10^{-6}$.
# - Next: the witnesses that certify such states as nonclassical or entangled (7.5).
