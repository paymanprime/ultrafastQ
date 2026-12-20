# %% [markdown]
# Bright squeezed vacuum (BSV) is squeezed vacuum with a macroscopic photon number. The squeeze operator
# $S(\xi) = \exp[(\xi^* a^2 - \xi a^{\dagger 2})/2]$, $\xi = r e^{i\theta}$, acting on the vacuum shrinks the noise of one
# quadrature to $e^{-2r}/2$ and stretches the other to $e^{+2r}/2$ (the vacuum has $1/2$ in both). The state stays pure
# and its mean is zero, yet it holds $\bar n = \sinh^2 r$ photons: $r = 15$ gives $2.7\times10^{12}$ photons, the scale
# of the BSV pulses that drive high-harmonic generation. This notebook takes one squeezed mode from a few photons to
# that bright limit and shows the statistics that make it unusual: photons come in pairs, the intensity is
# super-bunched ($g^{(2)} = 3 + 1/\bar n$), and its distribution has a heavy tail.
#
# **You will learn**
# - the phase-space picture of squeezed vacuum: variances, purity and the Wigner function;
# - why only even photon numbers occur, and how $P(n)$ compares with thermal and coherent light of the same mean;
# - the super-bunching $g^{(2)} = 3 + 1/\bar n$ and the Mandel parameter $Q = 2\bar n + 1$;
# - the bright limit: a $\chi^2$ intensity law with one degree of freedom (thermal light has two) and its heavy tail;
# - the normally ordered moments $g^{(n)}$, computed by three independent routes of the library.
#
# Library modules used: `ultrafastq.states`, `ultrafastq.phasespace`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc
import ultrafastq as uq
from ultrafastq.drivers import CoherentDriver
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The source of this notebook's light as a setup: a pump at twice the signal frequency drives degenerate parametric
# down-conversion at gain 1 in one mode, which leaves squeezed vacuum with $r = 1$, the state of section 1 (a
# drawing for orientation: the notebook computes the state, not the crystal).

# %%
viz.setup(CoherentDriver(name="pump"), viz.sources.pdc(1.0, n_modes=1, degenerate=True))

# %% [markdown]
# ## 1. Squeezed vacuum in phase space
#
# `states.GaussianState` describes one mode by the mean and covariance of the quadratures $x = (a + a^\dagger)/\sqrt2$
# and $p = (a - a^\dagger)/(i\sqrt2)$. `squeezed_vacuum(r, phi)` squeezes along the angle `phi`: with `phi = 0` the
# $x$ quadrature carries $e^{-2r}/2$ and $p$ carries $e^{+2r}/2$. The determinant of the covariance stays $1/4$, so the
# state is pure, and the Wigner function is a Gaussian ellipse of the same area as the vacuum's circle.

# %%
from ultrafastq.states import GaussianState

r = 1.0
sv = GaussianState.squeezed_vacuum(r, phi=0.0)
print("covariance of squeezed vacuum (r = 1):\n", sv.cov.round(5))
print(f"Var x = {sv.cov[0, 0]:.5f} (e^-2r/2 = {np.exp(-2 * r) / 2:.5f}),  "
      f"Var p = {sv.cov[1, 1]:.5f} (e^+2r/2 = {np.exp(2 * r) / 2:.5f})")
print(f"mean photon number {sv.mean_photon_number:.5f} = sinh^2 r = {np.sinh(r) ** 2:.5f}; purity {sv.purity:.6f}")

# %% [markdown]
# Squeezed vacuum with $r = 1$ as `viz.mechanism` draws a state: its Wigner function, a Gaussian ellipse squeezed
# along $x$, against the vacuum's $1/e$ contour (dashed), whose area it keeps.

# %%
viz.mechanism(sv)

# %% [markdown]
# ## 2. Photons come in pairs
#
# The generator of $S(\xi)$ creates and destroys photons two at a time, so squeezed vacuum holds only even photon
# numbers:
# $$P(2m) = \frac{(2m)!}{(2^m m!)^2}\,\frac{\tanh^{2m} r}{\cosh r}, \qquad P(2m+1) = 0 .$$
# `states.squeezed_vacuum_pn` evaluates this in log space. The plot compares it with a thermal state (geometric
# $P(n)$) and a coherent state (Poissonian $P(n)$) of the same mean $\bar n = 4$. Squeezed vacuum is the most likely
# to be found empty, and it keeps a long tail of large even photon numbers.

# %%
from ultrafastq.states import coherent_pn, mean_n, squeezed_vacuum_pn, thermal_pn

nbar = 4.0
r4 = np.arcsinh(np.sqrt(nbar))                       # sinh^2 r = nbar
n_max = 400
pn = {"squeezed vacuum": squeezed_vacuum_pn(r4, n_max),
      "thermal": thermal_pn(nbar, n_max),
      "coherent": coherent_pn(np.sqrt(nbar), n_max)}
for name, p in pn.items():
    print(f"{name:16s} sum P = {p.sum():.12f}   <n> = {mean_n(p):.6f}   P(0) = {p[0]:.4f}   "
          f"P(odd) = {p[1::2].sum():.2e}")

n = np.arange(25)
fig, ax = plt.subplots()
for k, (name, p) in enumerate(pn.items()):
    ax.bar(n + (k - 1) * 0.28, p[:25], width=0.28, label=name)
ax.set(xlabel="photon number n", ylabel="P(n)", title=r"three states with $\bar n = 4$")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The squeezed-vacuum law alone, as the photon-ladder view draws it: even photon numbers only, with the
# $g^{(2)} = 3 + 1/\bar n = 3.25$ and $Q = 2\bar n + 1 = 9$ it computes from $P(n)$ (section 3).

# %%
viz.mechanism(name="photon_ladder", kind="squeezed_vacuum", nbar=nbar, n_max=n_max)

# %% [markdown]
# ## 3. Super-bunching
#
# The normalized second-order correlation $g^{(2)} = \langle n(n-1)\rangle/\langle n\rangle^2$ is 1 for coherent light
# and 2 for thermal light. For squeezed vacuum $\langle n(n-1)\rangle = 3\bar n^2 + \bar n$, so
# $g^{(2)} = 3 + 1/\bar n$: it is super-bunched, and it stays above 3 at every brightness. The Mandel parameter
# $Q = (\mathrm{Var}\,n - \bar n)/\bar n = 2\bar n + 1$ grows with the brightness, because the photon number of a
# squeezed vacuum fluctuates by about $\sqrt2$ times its own mean. `g2_from_pn` and `mandel_q` read both from $P(n)$;
# the Fock grid has to hold the tail, so it is set to 60 times the mean.

# %%
from ultrafastq.states import g2_from_pn, mandel_q

rows = []
print(f"{'nbar':>8s} {'g2 from P(n)':>13s} {'3 + 1/nbar':>11s} {'Q from P(n)':>12s} {'2 nbar + 1':>11s}")
for nb in (0.1, 1.0, 10.0, 100.0, 1000.0):
    p = squeezed_vacuum_pn(np.arcsinh(np.sqrt(nb)), int(60 * nb) + 400)
    rows.append((nb, g2_from_pn(p), mandel_q(p)))
    print(f"{nb:8.1f} {rows[-1][1]:13.6f} {3 + 1 / nb:11.6f} {rows[-1][2]:12.4f} {2 * nb + 1:11.4f}")

# %% [markdown]
# ## 4. The bright limit: a $\chi^2_1$ intensity law
#
# At $\bar n \gg 1$ the photon number of a shot becomes a continuous intensity $I = n/\bar n$ in units of the mean.
# Squeezed vacuum is a Gaussian in the anti-squeezed quadrature alone, and the intensity is the square of that one
# Gaussian variable: a $\chi^2$ law with **one** degree of freedom,
# $$P(I) = \frac{e^{-I/2}}{\sqrt{2\pi I}}, \qquad \langle I\rangle = 1,\ \langle I^2\rangle = 3 .$$
# Thermal light has two independent quadratures, a $\chi^2$ law with two degrees of freedom: the exponential $e^{-I}$.
# BSV is "thermal-like" in that it is a $\chi^2$ law, but with half the degrees of freedom: it diverges at $I \to 0$
# (most shots are dim) and has a heavier tail. `states.intensity_distribution` is the continuous law that the
# ensemble layer of the library averages over; the markers are the discrete $P(n)$ at $\bar n = 200$, as a density in
# $I$ (only even $n$ for squeezed vacuum, hence the factor $1/2$ of the density per unit $n$).

# %%
from ultrafastq.states import intensity_distribution

nb = 200.0
p_sv = squeezed_vacuum_pn(np.arcsinh(np.sqrt(nb)), 6000)
p_th = thermal_pn(nb, 6000)
I_bsv, P_bsv = intensity_distribution("bsv", 1.0, n_modes=1, n_points=4000)
I_th, P_th = intensity_distribution("thermal", 1.0, n_points=4000)

m = np.arange(0, 6001, 2)
fig, ax = plt.subplots()
ax.plot(I_bsv[1:], P_bsv[1:], label=r"BSV, $\chi^2_1$ (intensity_distribution)")
ax.plot(I_th, P_th, label=r"thermal, $\chi^2_2$")
ax.plot(m[1::40] / nb, nb * p_sv[::2][1::40] / 2, "o", mfc="none", color="C0",
        label=r"squeezed vacuum P(n), $\bar n$ = 200")
ax.plot(np.arange(6001)[2::80] / nb, nb * p_th[2::80], "s", mfc="none", color="C1",
        label=r"thermal P(n), $\bar n$ = 200")
ax.set(yscale="log", xlim=(0, 10), ylim=(1e-5, 10), xlabel=r"shot intensity $I/\langle I\rangle$",
       ylabel="probability density")
ax.legend(fontsize=8)
fig.tight_layout()

mean_I = np.trapezoid(I_bsv * P_bsv, I_bsv)
g2_I = np.trapezoid(I_bsv**2 * P_bsv, I_bsv) / mean_I**2
print(f"continuous BSV law: <I> = {mean_I:.4f}, <I^2>/<I>^2 = {g2_I:.4f} (exact 1 and 3)")
print("probability that a shot exceeds x times the mean intensity:")
for xth in (3.0, 5.0, 10.0):
    print(f"  x = {xth:4.1f}:  BSV {erfc(np.sqrt(xth / 2)):.2e}   thermal {np.exp(-xth):.2e}   "
          f"(from the discrete P(n): {p_sv[int(xth * nb) + 1:].sum():.2e}, {p_th[int(xth * nb) + 1:].sum():.2e})")

# %% [markdown]
# The same law as the intensity-law view draws a driver's: the $\chi^2_1$ law of one-mode BSV against coherent
# light, a line at $\langle I\rangle$. The badge reads "caution": this is the bright limit, which drops the
# $1/\bar n$ of $g^{(2)} = 3 + 1/\bar n$.

# %%
viz.mechanism(name="intensity_law", driver_kind="bsv", n_modes=1)

# %% [markdown]
# A BSV shot exceeds ten times the mean intensity about 35 times more often than a thermal shot. Strong-field
# processes respond very nonlinearly to the intensity, so these rare bright shots dominate what a BSV driver does:
# this is the origin of the extended harmonic cutoff of BSV-driven high-harmonic generation
# ([2.2 BSV-driven HHG](../02_quantum_hhg/02_bsv_cutoff_and_force.ipynb)).
#
# ## 5. Higher orders: three routes to $g^{(n)}$
#
# An $n$-photon process driven by the mode scales as the normally ordered moment
# $\langle a^{\dagger n} a^n\rangle$, and its enhancement over a coherent drive is
# $g^{(n)} = \langle a^{\dagger n} a^n\rangle/\bar n^n$. In the bright limit $g^{(n)}$ is the moment of the
# $\chi^2_1$ law, $(2n-1)!! = 3, 15, 105$; at finite $\bar n$ it carries corrections, e.g.
# $g^{(3)} = 15 + 9/\bar n$. The library gives it three ways, from three different representations of the same state:
#
# - the factorial moments $\langle n(n-1)\cdots(n-k+1)\rangle$ of $P(n)$ (Fock space);
# - `states.intensity_correlation_orders(..., nbar=...)`, from the normally ordered generating function;
# - `phasespace.squeezed_vacuum(r).normal_moment(k, k)`, the Isserlis-Wick expansion of the Gaussian state.

# %%
from ultrafastq.phasespace import squeezed_vacuum, squeezing_for_nbar
from ultrafastq.states import intensity_correlation_orders

nb = 2.0
orders = [2, 3, 4]
p = squeezed_vacuum_pn(np.arcsinh(np.sqrt(nb)), 1500)
nn = np.arange(p.size, dtype=float)


def factorial_moment(k):
    falling = np.ones_like(nn)
    for j in range(k):
        falling *= nn - j
    return float(np.sum(falling * p))


route_fock = np.array([factorial_moment(k) / nb**k for k in orders])
route_gf = intensity_correlation_orders(orders, n_modes=1, nbar=nb)
ps_state = squeezed_vacuum(squeezing_for_nbar(nb))
route_wick = np.array([ps_state.normal_moment(k, k).real / nb**k for k in orders])
closed = np.array([3 + 1 / nb, 15 + 9 / nb, 105 + 90 / nb + 9 / nb**2])
bright = intensity_correlation_orders(orders, n_modes=1)
print(f"nbar = {nb}:  {'order':>5s} {'Fock P(n)':>11s} {'gen. function':>14s} {'Isserlis-Wick':>14s} "
      f"{'closed form':>12s} {'bright limit':>13s}")
for k, a, b, c, d, e in zip(orders, route_fock, route_gf, route_wick, closed, bright):
    print(f"{'':12s} {k:5d} {a:11.6f} {b:14.6f} {c:14.6f} {d:12.6f} {e:13.1f}")

# %% [markdown]
# ## Checks
#
# The distribution is normalized with no odd photon numbers and the mean $\sinh^2 r$; $g^{(2)}$ and $Q$ follow their
# closed forms at every brightness; the three routes to $g^{(n)}$ agree with each other and with the closed forms;
# the bright-limit law has mean 1, $g^{(2)} = 3$ and the $\chi^2_1$ tail; and the squeezed state is pure with a
# normalized Wigner function.

# %%
p4 = pn["squeezed vacuum"]
assert abs(p4.sum() - 1) < 1e-12 and np.all(p4[1::2] == 0.0)
assert abs(mean_n(p4) - np.sinh(r4) ** 2) < 1e-10
for nb_, g2_, q_ in rows:
    assert abs(g2_ - (3 + 1 / nb_)) < 1e-8 and abs(q_ - (2 * nb_ + 1)) < 1e-6 * (2 * nb_ + 1)
assert np.allclose(route_fock, closed, rtol=1e-10) and np.allclose(route_gf, closed, rtol=1e-10)
assert np.allclose(route_wick, closed, rtol=1e-10) and np.allclose(bright, [3, 15, 105])
assert abs(mean_I - 1) < 2e-3 and abs(g2_I - 3) < 3e-3
assert abs(p_sv[int(5 * 200) + 1:].sum() - erfc(np.sqrt(2.5))) < 2e-3
assert abs(np.linalg.det(sv.cov) - 0.25) < 1e-12 and abs(sv.purity - 1) < 1e-12
xw = np.linspace(-12, 12, 481)
assert abs(np.trapezoid(np.trapezoid(sv.wigner(xw, xw), xw, axis=1), xw) - 1) < 1e-6
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Squeezed vacuum is a pure Gaussian state with quadrature variances $e^{\mp 2r}/2$ and $\bar n = \sinh^2 r$
#   photons; BSV is the same state at $\bar n \gg 1$.
# - Photons come in pairs ($P(2m+1) = 0$), the light is super-bunched, $g^{(2)} = 3 + 1/\bar n$, and
#   $g^{(n)} \to (2n-1)!!$ in the bright limit.
# - The shot intensity follows a $\chi^2_1$ law: most shots are dim, a few are very bright, far more often than for
#   thermal light.
# - A real source emits BSV in many modes at once. Next, [1.2](02_schmidt_modes_and_gain_narrowing.ipynb) builds it
#   from high-gain parametric down-conversion and its Schmidt modes; the $g^{(2)}$ of many modes and its conventions
#   are in [1.4](04_g2_conventions.ipynb).
# - Background: [0.2 Quantum states of light and their photon statistics](../00_fundamentals/02_photon_statistics.ipynb)
#   and [0.3 Phase space](../00_fundamentals/03_phase_space.ipynb).
