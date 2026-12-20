# %% [markdown]
# Photon-number distributions (notebook 0.2) forget the phase. Phase space keeps it: a state of one mode becomes a
# quasi-probability over the quadratures $x = (a + a^\dagger)/\sqrt2$ and $p = (a - a^\dagger)/(i\sqrt2)$, or over
# the complex amplitude $\alpha$. Gaussian states, the workhorse of the library, are fixed by a mean vector and a
# covariance matrix $\sigma$; the vacuum has $\sigma = \mathbb 1/2$, and every physical state obeys the uncertainty
# principle $\sigma + i\Omega/2 \succeq 0$.
#
# There is more than one quasi-probability. The Glauber-Sudarshan $P$, the Wigner $W$ and the Husimi $Q$ function
# average to the normally, symmetrically and anti-normally ordered moments, and the positive-$P$ representation exists
# for every state. Which one an engine samples decides which moments it gets right, so the library names the
# representation everywhere and converts between representations only where it can say how well.
#
# **You will learn**
# - Gaussian states as mean vectors and covariance matrices, one mode and two;
# - Wigner functions, and the negativity of a Schrödinger cat;
# - the $P$, $W$, $Q$ and positive-$P$ representations of `ultrafastq.phasespace`, their samplers and Gauss-Hermite
#   quadrature, and the ordering each one reproduces;
# - the moment record of the state protocol and the conversion lattice `states.convert`, with its refusals.
#
# Library modules used: `ultrafastq.states`, `ultrafastq.phasespace`, `ultrafastq.gaussian_multimode`,
# `ultrafastq.states.protocol`, `ultrafastq.states.convert`, `ultrafastq.capability`, `ultrafastq.viz`.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import phasespace as ps
from ultrafastq.states import GaussianState, cat_state_wigner, wigner_negativity
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. One mode: mean vector and covariance matrix
#
# `states.GaussianState` holds $(\langle x\rangle, \langle p\rangle)$ and the $2\times2$ covariance. A coherent state
# $|\alpha\rangle$ is the vacuum displaced to $\langle x\rangle = \sqrt2\,\mathrm{Re}\,\alpha$; squeezed vacuum has the
# variances $e^{\mp 2r}/2$ along its axes; a thermal state has $(\bar n + 1/2)\mathbb 1$. The mean photon number is
# $\bar n = (\langle x\rangle^2 + \langle p\rangle^2 + \mathrm{Tr}\,\sigma)/2 - 1/2$ and the purity
# $\mathrm{Tr}\rho^2 = 1/(2\sqrt{\det\sigma})$: pure states saturate $\det\sigma \ge 1/4$.

# %%
r = 0.6
one_mode = {"vacuum": GaussianState.vacuum(),
            "coherent, alpha = 1.5": GaussianState.coherent(1.5),
            "squeezed vacuum, r = 0.6": GaussianState.squeezed_vacuum(r),
            "thermal, nbar = 1": GaussianState(np.zeros(2), 1.5 * np.eye(2)),
            "displaced squeezed": GaussianState.squeezed_vacuum(r).displaced(1.0 + 0.5j)}
print(f"{'state':26s} {'<x>':>6s} {'<p>':>6s} {'Var x':>7s} {'Var p':>7s} {'det':>7s} {'purity':>7s} {'nbar':>7s}")
for name, s in one_mode.items():
    print(f"{name:26s} {s.mean[0]:6.3f} {s.mean[1]:6.3f} {s.cov[0, 0]:7.4f} {s.cov[1, 1]:7.4f} "
          f"{np.linalg.det(s.cov):7.4f} {s.purity:7.4f} {s.mean_photon_number:7.4f}")

# %% [markdown]
# The most general of the five, the displaced squeezed state, drawn from its own mean and covariance: its Wigner
# function, squeezed along $x$ and displaced to $\alpha = 1 + 0.5i$, with the vacuum's $1/e$ contour dashed for
# scale.

# %%
viz.mechanism(one_mode["displaced squeezed"], "phase_space")

# %% [markdown]
# ## 2. Wigner functions and cats
#
# The Wigner function of a Gaussian state is the Gaussian density of its mean and covariance: positive everywhere. A
# Schrödinger cat $|\alpha\rangle \pm |-\alpha\rangle$ (the states that conditioning on high-harmonic emission
# produces; chapter 2) has interference fringes between its two components, and they dip below zero; the odd cat
# reaches $W(0,0) = -1/\pi$. `wigner_negativity` integrates $\int|W| - 1$, zero for every positive function.

# %%
x = np.linspace(-8, 8, 321)                          # wide enough for the tails: the integrals are 1 to 1e-6
W_gauss = one_mode["displaced squeezed"].wigner(x, x)
W_even = cat_state_wigner(2.0 + 0j, x, x, parity="even")
W_odd = cat_state_wigner(2.0 + 0j, x, x, parity="odd")
dx = x[1] - x[0]
i0 = np.argmin(np.abs(x))                            # the grid point x = p = 0
for W, title in zip((W_gauss, W_even, W_odd), ("displaced squeezed", "even cat, alpha = 2", "odd cat, alpha = 2")):
    neg = np.round(wigner_negativity(W, x, x), 4) + 0.0
    print(f"{title:20s} integral {W.sum() * dx * dx:.6f}   min W {W.min():+.4f}   negativity {neg:.4f}")
print(f"odd cat W(0, 0) = {W_odd[i0, i0]:.6f}, -1/pi = {-1 / np.pi:.6f}")

# %% [markdown]
# The even and odd cats of $\alpha = 2$, drawn by the same view: two Gaussians at $x = \pm2\sqrt2$ and the fringes
# between them, negative in blue, which the odd cat's centre takes to $-1/\pi$.

# %%
display(viz.mechanism(name="phase_space", state="cat", alpha=2.0, parity="even"),
        viz.mechanism(name="phase_space", state="cat", alpha=2.0, parity="odd"))

# %% [markdown]
# ## 3. Two modes: covariance matrices and entanglement
#
# Several modes are ordered $(x_1, p_1, x_2, p_2, \dots)$ (notebook 0.1). `gaussian_multimode.MultimodeGaussianState`
# is the multimode Gaussian state that channels, measurements and the field object use. The two-mode squeezed vacuum
# (TMSV) is pure, yet each of its halves alone is thermal with $\bar n = \sinh^2 r$: the information is in the
# correlations. Its logarithmic negativity is $E_N = 2r/\ln 2$ (in bits), and the symplectic eigenvalues of a pure
# state are all $1/2$. A covariance matrix that violates the uncertainty principle is caught by `is_physical()`.

# %%
from ultrafastq.gaussian_multimode import MultimodeGaussianState

tmsv = MultimodeGaussianState.two_mode_squeezed(r)
half = tmsv.reduced([0])
print("TMSV covariance (xpxp):\n", tmsv.cov.round(4))
print(f"purity {tmsv.purity:.6f}, symplectic eigenvalues {tmsv.symplectic_eigenvalues().round(6)}")
print(f"one half: covariance diagonal {np.diag(half.cov).round(6)}, sinh^2 r + 1/2 = {np.sinh(r) ** 2 + 0.5:.6f}")
print(f"log-negativity {tmsv.log_negativity([0]):.6f} bits, 2r/ln 2 = {2 * r / np.log(2):.6f}")
print(f"entanglement entropy of one half {tmsv.entanglement_entropy([0]):.4f}")
too_narrow = MultimodeGaussianState(np.zeros(2), np.diag([0.2, 0.5]))      # Var x Var p = 0.1 < 1/4
print("diag(0.2, 0.5) is physical:", too_narrow.is_physical())

# %% [markdown]
# The correlations of the TMSV in one figure: the joint distribution of $x_1$ and $x_2$, the marginal of its Wigner
# function over $p_1$ and $p_2$. Each mode alone is a thermal disc; together they lie along $x_1 = x_2$, with the
# correlation $\tanh 2r$.

# %%
viz.mechanism(tmsv, "phase_space", joint="x")

# %% [markdown]
# ## 4. The quasi-probabilities $P$, $W$, $Q$ and positive-$P$
#
# `ultrafastq.phasespace` describes Gaussian states over complex amplitudes $\alpha = x_\alpha + i y_\alpha$ in photon
# units (the normally ordered $\langle|\alpha|^2\rangle$ counts photons), by the mean $\mu = \langle a\rangle$ and the
# normally ordered moments $N = \langle \delta a^\dagger \delta a\rangle$ and $M = \langle \delta a\,\delta a\rangle$. The
# three classic representations are Gaussians whose real variances differ by a constant: $W = P * G_{1/4}$ and
# $Q = P * G_{1/2}$ add $1/4$ and $1/2$ to every real variance. $P$ is a positive density only when its covariance is
# positive semidefinite (coherent and thermal states, not squeezed ones); positive-$P$, $W$ and $Q$ always are.
#
# A convention to remember: `phasespace.squeezed_vacuum(r)` follows the drivers and is *anti-squeezed* along the real
# axis by default ($\theta = \pi$), while `states.GaussianState.squeezed_vacuum(r)` squeezes $x$.
# `phasespace.from_quadratures` translates any quadrature-convention state.

# %%
nbar = 2.0
rs = ps.squeezing_for_nbar(nbar)                 # sinh^2 r = nbar
pss = {"coherent": ps.coherent(np.sqrt(nbar)), "thermal": ps.thermal(nbar), "squeezed vacuum": ps.squeezed_vacuum(rs)}
print(f"{'state':16s} {'nbar':>5s}   eigenvalues of the real covariance in P, W and Q        positive densities")
for name, s in pss.items():
    eig = {rep: np.linalg.eigvalsh(s.cov_real(rep)).round(4) for rep in ("P", "W", "Q")}
    pos = ", ".join(rep for rep in ps.REPRESENTATIONS if s.is_positive(rep))
    print(f"{name:16s} {s.nbar[0]:5.2f}   P {eig['P']}  W {eig['W']}  Q {eig['Q']}   {pos}")

sv_quad = ps.from_quadratures(GaussianState.squeezed_vacuum(rs).mean, GaussianState.squeezed_vacuum(rs).cov)
print(f"\nM of phasespace.squeezed_vacuum: {pss['squeezed vacuum'].Mm[0, 0].real:+.4f};  "
      f"M of states.GaussianState.squeezed_vacuum: {sv_quad.Mm[0, 0].real:+.4f}")

# %% [markdown]
# The squeezed vacuum of `phasespace` at $\bar n = 2$, anti-squeezed along the real axis by this module's
# convention: its $W$, the representation the view draws for every state.

# %%
viz.mechanism(pss["squeezed vacuum"], "phase_space")

# %% [markdown]
# Asking for a density that does not exist is refused, with the reason:

# %%
try:
    pss["squeezed vacuum"].sample("P", 100)
except ValueError as exc:
    print("refused:", exc)

# %% [markdown]
# ## 5. Orderings: what each representation averages to
#
# An average over $W$ gives symmetrically ordered moments, over $Q$ anti-normally ordered ones:
# $\langle|\alpha|^2\rangle_W = \bar n + 1/2$, $\langle|\alpha|^2\rangle_Q = \bar n + 1$. Monte Carlo draws converge as
# $1/\sqrt{n}$; Gauss-Hermite quadrature (`quadrature`) is exact for every polynomial moment of degree below
# $2\times$ the nodes per direction, so 8 nodes per direction reproduce these moments to round-off.

# %%
sv = pss["squeezed vacuum"]
rng = np.random.default_rng(7)
print(f"{'rep':>3s} {'exact':>7s} {'Monte Carlo (40 000)':>21s} {'Gauss-Hermite (8 x 8)':>22s}")
for rep, shift in (("W", 0.5), ("Q", 1.0)):
    a = sv.sample(rep, 40_000, rng=rng)[:, 0]
    nodes, weights = sv.quadrature(rep, n_per_dim=8)
    mc = np.mean(np.abs(a) ** 2)
    se = np.std(np.abs(a) ** 2) / np.sqrt(a.size)
    print(f"{rep:>3s} {nbar + shift:7.4f} {mc:13.4f} +- {se:.4f} {np.sum(weights * np.abs(nodes[:, 0]) ** 2):22.12f}")

# %% [markdown]
# Photon counting asks for *normally* ordered moments, such as $\langle a^{\dagger2}a^2\rangle$ in $g^{(2)}$. For
# squeezed light no positive $P$ exists, but the positive-$P$ representation does: pairs $(\alpha, \beta)$ with
# $\langle a^{\dagger m}a^n\rangle = \mathrm E[\beta^m\alpha^n]$ exactly. The minimal gauge (the Takagi factor, the
# least spread of the samples) is used here; `normal_moment` gives the exact value,
# $\langle a^{\dagger2}a^2\rangle = 3\bar n^2 + \bar n$, and positive-$P$ quadrature reproduces it with a handful of
# nodes. The plot shows the Monte Carlo estimate of $g^{(2)} = \langle a^{\dagger2}a^2\rangle/\bar n^2$ converging
# to $3 + 1/\bar n$.

# %%
exact22 = sv.normal_moment(2, 2).real
alpha, beta, w_pp, _ = sv.positive_p_quadrature(n_per_dim=6, gauge="minimal")
quad22 = np.sum(w_pp * beta[:, 0] ** 2 * alpha[:, 0] ** 2).real
print(f"<a+^2 a^2>: exact {exact22:.10f}, 3 nbar^2 + nbar = {3 * nbar**2 + nbar:.1f}, "
      f"positive-P quadrature ({w_pp.size} nodes) {quad22:.10f}")

alpha, beta, _ = sv.sample_positive_p(200_000, rng=np.random.default_rng(11), gauge="minimal")
f = (beta[:, 0] ** 2 * alpha[:, 0] ** 2).real / nbar**2
sizes = np.array([1_000, 3_000, 10_000, 30_000, 100_000, 200_000])
est = np.array([f[:k].mean() for k in sizes])
sem = np.array([f[:k].std() / np.sqrt(k) for k in sizes])
fig, ax = plt.subplots()
ax.errorbar(sizes, est, yerr=sem, fmt="o-", capsize=3, label="positive-P draws, mean +- 1 s.e.")
ax.axhline(3 + 1 / nbar, color="k", ls=":", label=r"$3 + 1/\bar n$")
ax.set(xscale="log", xlabel="number of positive-P samples", ylabel="$g^{(2)}$ estimate",
       title=r"Squeezed vacuum, $\bar n = 2$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 6. The moment record and the conversion lattice
#
# Every representation of the library exchanges its first and second moments through one record,
# `states.protocol.Moments`: $\alpha_i = \langle a_i\rangle$, $N_{ij} = \langle\delta a_i^\dagger\delta a_j\rangle$,
# $M_{ij} = \langle\delta a_i\delta a_j\rangle$. Its squeezing coefficient $|M_{ii}| - N_{ii}$ equals
# $1/2 - V_{\min}$ for a Gaussian mode. (`states.protocol.StateProtocol` names the interface a representation offers:
# moments, reduction, channels, measurement and conversion; the library's representations provide parts of it,
# and the conversion step is the lattice below.) The same moments rebuild the quadrature covariance.

# %%
from ultrafastq.states.protocol import Moments

mom = Moments(alpha=sv.mu, normal=sv.N, pair=sv.Mm)
rebuilt = MultimodeGaussianState.from_moments(mom.alpha, mom.normal, mom.pair)
v_min = np.linalg.eigvalsh(rebuilt.cov).min()
print(f"squeezing coefficient {mom.squeezing_coefficient():.6f}; 1/2 - V_min = {0.5 - v_min:.6f}; "
      f"e^(-2r)/2 = {np.exp(-2 * rs) / 2:.6f} = V_min {v_min:.6f}")

# %% [markdown]
# `states.convert` holds the edges between representations: G (Gaussian), L (linear combinations of Gaussians,
# `ultrafastq.nongaussian`), F (a Fock-space density matrix, through QuTiP), H (the hybrid matter-field state of
# notebook 0.11) and K (cumulants of an emission source). `convert(state, rep, budget)` follows an edge, and the
# Fock edge reports the truncation it made. Here a displaced squeezed state goes to L and to F. The Fock route is
# checked against the Gaussian closed forms: the mean photon number, and the Wigner function of the density matrix
# (computed by QuTiP) against that of section 2. The difference falls fast with the number of Fock levels.

# %%
import qutip as qt
from ultrafastq.states.convert import CONVERSIONS, convert, representation_of

g = one_mode["displaced squeezed"]
print("registered edges:", sorted(CONVERSIONS))
lcog = convert(g, "L")
print(f"{representation_of(g)} -> {representation_of(lcog)}: {type(lcog).__name__} with {len(lcog.components)} component")
xg = np.linspace(-4, 4, 81)
W_closed = g.wigner(xg, xg)
print(f"\n{'Fock levels':>11s} {'<n> - nbar':>11s} {'max |W_Fock - W_Gauss|':>23s}")
for levels in (30, 45, 60):
    fock = convert(g, "F", n_max=levels)
    a_op = qt.destroy(levels)
    n_fock = qt.expect(a_op.dag() * a_op, fock)
    W_fock = qt.wigner(fock, xg, xg, g=np.sqrt(2))   # g = sqrt(2): QuTiP's x is x = (a + a^dag)/sqrt(2)
    print(f"{levels:11d} {n_fock - g.mean_photon_number:11.1e} {np.abs(W_fock - W_closed).max():23.1e}")
print(f"(peak of W: {W_closed.max():.4f})")

# %% [markdown]
# A conversion that cannot meet its tolerance is refused, never silently approximated. Three refusals: a Fock
# truncation that leaves weight in the highest level, a request beyond the stated `Budget`, and an edge that does not
# exist (an L state is not Gaussian in general, so there is no L $\to$ G edge).

# %%
from ultrafastq.capability import Budget, BudgetExceeded, UnsupportedCapability

with warnings.catch_warnings():
    # the QuTiP bridge also warns about the same top-level population; the refusal below states it
    warnings.filterwarnings("ignore", message="Fock truncation suspect")
    try:
        convert(GaussianState.coherent(3.0), "F", n_max=12)
    except BudgetExceeded as exc:
        print("refused (truncation):", exc)
try:
    convert(g, "F", budget=Budget(fock_dimension=20), n_max=40)
except BudgetExceeded as exc:
    print("refused (budget):    ", exc)
try:
    convert(lcog, "G")
except UnsupportedCapability as exc:
    print("refused (no edge):   ", str(exc).split(";")[0])

# %% [markdown]
# ## Checks
#
# Pure states saturate $\det\sigma = 1/4$; the Wigner functions are normalized and the odd cat reaches $-1/\pi$; the
# TMSV laws $\bar n = \sinh^2 r$ and $E_N = 2r/\ln 2$; the variance shifts $1/4$ and $1/2$ of $W$ and $Q$; the exact
# orderings from quadrature; the positive-$P$ estimate of $g^{(2)}$ within four standard errors; the squeezing
# coefficient against $1/2 - V_{\min}$; and the Fock route against the Gaussian closed forms.

# %%
for name in ("vacuum", "coherent, alpha = 1.5", "squeezed vacuum, r = 0.6", "displaced squeezed"):
    assert abs(np.linalg.det(one_mode[name].cov) - 0.25) < 1e-12 and abs(one_mode[name].purity - 1) < 1e-12
assert abs(one_mode["thermal, nbar = 1"].mean_photon_number - 1) < 1e-12
assert abs(W_odd[i0, i0] + 1 / np.pi) < 1e-12
assert all(abs(W.sum() * dx * dx - 1) < 1e-6 for W in (W_gauss, W_even, W_odd))
assert abs(wigner_negativity(W_gauss, x, x)) < 1e-6 < wigner_negativity(W_odd, x, x)
assert np.allclose(tmsv.symplectic_eigenvalues(), 0.5) and abs(tmsv.log_negativity([0]) - 2 * r / np.log(2)) < 1e-12
assert np.allclose(np.diag(half.cov), np.sinh(r) ** 2 + 0.5) and not too_narrow.is_physical()
for s in pss.values():
    assert np.allclose(s.cov_real("W") - s.cov_real("P"), 0.25 * np.eye(2))
    assert np.allclose(s.cov_real("Q") - s.cov_real("P"), 0.5 * np.eye(2))
assert not pss["squeezed vacuum"].is_positive("P") and pss["thermal"].is_positive("P")
for rep, shift in (("W", 0.5), ("Q", 1.0)):
    nodes, weights = sv.quadrature(rep, n_per_dim=8)
    assert abs(np.sum(weights * np.abs(nodes[:, 0]) ** 2) - (nbar + shift)) < 1e-10
assert abs(exact22 - (3 * nbar**2 + nbar)) < 1e-10 and abs(quad22 - exact22) < 1e-9
assert abs(est[-1] - (3 + 1 / nbar)) < 4 * sem[-1]
assert abs(mom.squeezing_coefficient() - (0.5 - v_min)) < 1e-12 and abs(v_min - np.exp(-2 * rs) / 2) < 1e-12
assert abs(n_fock - g.mean_photon_number) < 1e-9 and np.abs(W_fock - W_closed).max() < 1e-7   # 60 Fock levels
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Gaussian states are a mean vector and a covariance matrix with vacuum $\mathbb 1/2$ (`states.GaussianState`,
#   `gaussian_multimode.MultimodeGaussianState`); `is_physical()` checks the uncertainty principle.
# - Wigner functions of Gaussian states are positive; cats are not (`cat_state_wigner`, `wigner_negativity`).
# - `ultrafastq.phasespace` samples $P$ (where it exists), $W$, $Q$ and positive-$P$, with exact Gauss-Hermite
#   quadrature: $W$ and $Q$ give symmetric and anti-normal order, positive-$P$ the normal order of photon counting.
# - `Moments` is the record every representation exchanges; `states.convert` moves between G, L, F, H and K and refuses
#   what it cannot do within a tolerance or a `Budget`.
# - Next: the modes these states live in (notebook 0.4). Non-Gaussian states of the harmonics are in chapter 2
#   ([Quantum high-harmonic generation](../02_quantum_hhg/README.md)).
