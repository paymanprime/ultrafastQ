# %% [markdown]
# Two light pulses with the same mean photon number can have very different fluctuations, and in strong-field
# physics the fluctuations decide the outcome: a yield that grows as $I^q$ is set by the high moments of the
# intensity, not by its mean. This notebook introduces the photon-number distributions $P(n)$ of the states that
# drive and leave the processes of later chapters, and the two numbers that summarize them,
#
# $$g^{(2)}(0) = \frac{\langle n(n-1)\rangle}{\langle n\rangle^2}, \qquad
#   Q = \frac{\operatorname{Var} n - \langle n\rangle}{\langle n\rangle}.$$
#
# Light with a positive Glauber-Sudarshan P function (coherent, thermal and their mixtures) has $g^{(2)} \ge 1$ and
# $Q \ge 0$; a negative $Q$ (sub-Poissonian light) is nonclassical.
#
# **You will learn**
# - the photon-number distributions of Fock, coherent, thermal, squeezed-vacuum and multimode bright squeezed vacuum
#   (BSV) light, and their $g^{(2)}$ and Mandel $Q$;
# - why a truncated distribution must be checked for the weight it drops;
# - the intensity laws $P(I)$ that the ensemble engines average over, and their moments
#   $g^{(n)} = \langle I^n\rangle / \langle I\rangle^n$, exact and in the bright limit.
#
# Library modules used: `ultrafastq.states`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import states
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Five states with the same mean photon number
#
# `ultrafastq.states` gives each distribution on the Fock levels $n = 0 \dots n_{\max}$:
#
# - a coherent state $|\alpha\rangle$ (an ideal laser): Poissonian, $P(n) = e^{-\bar n}\bar n^n/n!$ with $\bar n = |\alpha|^2$;
# - a thermal state: geometric, $P(n) = \bar n^n/(1+\bar n)^{n+1}$;
# - squeezed vacuum $S(r)|0\rangle$: only even $n$, with $\bar n = \sinh^2 r$;
# - multimode BSV with $M$ Schmidt modes, in the bright-limit model of the library (a negative binomial with $M/2$
#   degrees of freedom, the model of the measured BSV statistics of Spasibko et al., PRL 119, 223603 (2017));
# - a Fock state $|k\rangle$, for which $P(n) = \delta_{nk}$ (built by hand).
#
# All five below have $\bar n = 4$.

# %%
nbar, n_max = 4.0, 400
r = np.arcsinh(np.sqrt(nbar))                          # sinh^2 r = nbar
fock = np.zeros(n_max + 1)
fock[4] = 1.0
pn = {"coherent": states.coherent_pn(np.sqrt(nbar), n_max),
      "thermal": states.thermal_pn(nbar, n_max),
      "squeezed vacuum": states.squeezed_vacuum_pn(r, n_max),
      "BSV, M = 4": states.multimode_bsv_pn(nbar, 4, n_max),
      "Fock |4>": fock}
closed_g2 = {"coherent": 1.0, "thermal": 2.0, "squeezed vacuum": 3 + 1 / nbar, "BSV, M = 4": 1 + 2 / 4,
             "Fock |4>": 1 - 1 / 4}

print(f"{'state':16s} {'sum P':>8s} {'<n>':>6s} {'g2':>7s} {'g2 closed form':>15s} {'Mandel Q':>9s}")
for name, p in pn.items():
    print(f"{name:16s} {p.sum():8.6f} {states.mean_n(p):6.3f} {states.g2_from_pn(p):7.4f} {closed_g2[name]:15.4f} "
          f"{states.mandel_q(p):9.4f}")

# %% [markdown]
# Squeezed vacuum at $\bar n = 4$, the state of the five with the most structure: only even photon numbers, a long
# tail, $g^{(2)} = 3 + 1/\bar n$ and $Q = 2\bar n + 1$, all computed from the distribution the cell above built
# (`squeezed_vacuum_pn` on $n \le 400$). The plot after it puts the five side by side.

# %%
viz.mechanism(name="photon_ladder", kind="squeezed_vacuum", nbar=nbar, n_max=n_max)

# %% [markdown]
# The same mean hides everything from a Fock state, which has no photon-number noise at all ($Q = -1$), to squeezed
# vacuum, whose even-only distribution is *superbunched*, $g^{(2)} = 3 + 1/\bar n$. On a logarithmic scale the
# difference in the tails is plain: the thermal and squeezed tails fall exponentially in $n$, the Poissonian one
# faster than exponentially.

# %%
fig, ax = plt.subplots()
n = np.arange(n_max + 1)
for name, p in pn.items():
    if name.startswith("Fock"):
        ax.plot([4], [1.0], "k*", ms=10, label=name)
    elif name == "squeezed vacuum":                  # odd levels are empty: draw the even ones
        ax.plot(n[::2], p[::2], ".-", ms=4, lw=0.8, label=name + " (even n)")
    else:
        ax.plot(n, p, ".-", ms=4, lw=0.8, label=name)
ax.set(yscale="log", xlim=(0, 45), ylim=(1e-12, 1.5), xlabel="photon number $n$", ylabel="$P(n)$",
       title=r"Photon statistics at $\bar n = 4$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. Truncation: count the weight you drop
#
# A distribution on $0 \dots n_{\max}$ is a truncation, and the moments feel the tail first. For thermal light the
# dropped weight is $(\bar n/(1+\bar n))^{n_{\max}+1}$ in closed form. Squeezed vacuum at the same mean needs about
# twice the cutoff: its tail falls by $\tanh^2 r = \bar n/(1+\bar n)$ per *pair* of photons. The cell prints the
# dropped weight and the error of $g^{(2)}$ for four cutoffs (section 1 used $n_{\max} = 400$).

# %%
print(f"{'n_max':>6s} {'thermal: dropped':>17s} {'closed form':>12s} {'g2 - 2':>10s}   "
      f"{'squeezed: dropped':>18s} {'g2 - (3 + 1/nbar)':>18s}")
for cut in (20, 40, 80, 160):
    p = states.thermal_pn(nbar, cut)
    q = states.squeezed_vacuum_pn(r, cut)
    print(f"{cut:6d} {max(1 - p.sum(), 0):17.3e} {(nbar / (1 + nbar)) ** (cut + 1):12.3e} "
          f"{states.g2_from_pn(p) - 2:10.2e}   {max(1 - q.sum(), 0):18.3e} {states.g2_from_pn(q) - (3 + 1 / nbar):18.2e}")

# %% [markdown]
# ## 3. How $g^{(2)}$ and $Q$ depend on the mean photon number
#
# For a Fock state $g^{(2)} = 1 - 1/n$ approaches the coherent value from below; for squeezed vacuum
# $g^{(2)} = 3 + 1/\bar n$ diverges at low photon number, where the state is mostly vacuum with rare pairs. Mandel's
# $Q$ grows with $\bar n$ for thermal ($Q = \bar n$) and squeezed light ($Q = 2\bar n + 1$), and is $-1$ for every Fock
# state.

# %%
means = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
rows = {"coherent": [], "thermal": [], "squeezed vacuum": [], "Fock": []}
for m in means:
    cut = int(100 + 80 * m)                            # well beyond the tail of every state at this mean
    rows["coherent"].append(states.coherent_pn(np.sqrt(m), cut))
    rows["thermal"].append(states.thermal_pn(m, cut))
    rows["squeezed vacuum"].append(states.squeezed_vacuum_pn(np.arcsinh(np.sqrt(m)), cut))
fock_n = np.arange(1, 31)
fock_pn = [np.eye(32)[k] for k in fock_n]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.6))
for name, ps in rows.items():
    if name == "Fock":
        a1.plot(fock_n, [states.g2_from_pn(p) for p in fock_pn], "k.", label="Fock $|n\\rangle$")
        a2.plot(fock_n, [states.mandel_q(p) for p in fock_pn], "k.", label="Fock $|n\\rangle$")
        continue
    a1.plot(means, [states.g2_from_pn(p) for p in ps], "o-", label=name)
    a2.plot(means, [states.mandel_q(p) for p in ps], "o-", label=name)
a1.plot(means, 3 + 1 / means, "k:", lw=1, label=r"$3 + 1/\bar n$")
a1.set(xscale="log", ylim=(-0.3, 14), xlabel=r"mean photon number $\bar n$", ylabel="$g^{(2)}(0)$")
a2.set(xscale="log", xlabel=r"mean photon number $\bar n$", ylabel="Mandel $Q$")
a1.legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# ## 4. Multimode bright squeezed vacuum
#
# BSV from high-gain parametric down-conversion is spread over $M$ Schmidt modes. Detected together, the modes
# average out: in the bright limit $g^{(2)} = 1 + 2/M$, from 3 at $M = 1$ toward the coherent value 1.
# `intensity_correlation_orders` gives the normalized moments of the intensity law, in the bright limit or, with the
# total photon number `nbar`, exactly: for $M$ equal squeezed-vacuum modes $g^{(2)} = 1 + 2/M + 1/\bar n$. The
# negative binomial of `multimode_bsv_pn` is the bright-limit model, so it misses the $1/\bar n$ term.

# %%
Ms = np.array([1, 2, 4, 8, 16, 32, 64])
g2_nb = [states.g2_from_pn(states.multimode_bsv_pn(nbar, int(M), 400)) for M in Ms]
g2_bright = [states.intensity_correlation_orders([2], n_modes=int(M))[0] for M in Ms]
g2_exact = [states.intensity_correlation_orders([2], n_modes=int(M), nbar=nbar)[0] for M in Ms]
print(f"{'M':>3s} {'negative binomial':>18s} {'bright limit 1+2/M':>19s} {'exact, nbar = 4':>16s}")
for M, a, b, c in zip(Ms, g2_nb, g2_bright, g2_exact):
    print(f"{M:3d} {a:18.4f} {b:19.4f} {c:16.4f}")

# %% [markdown]
# ## 5. Intensity laws and their high moments
#
# The ensemble engines (chapters 1 and 2) average a classical response over the shot-to-shot intensity $I$ of the
# driver. `intensity_distribution` returns that law, normalized to $\int P\,dI = 1$: a narrow peak for coherent light,
# an exponential for thermal light, and for degenerate BSV a gamma law of shape $M/2$, with an integrable $1/\sqrt{I}$
# divergence and a heavy tail for $M = 1$.

# %% [markdown]
# The four laws as the `intensity_law` view draws them, on a logarithmic axis to $12\langle I\rangle$: thermal
# light's exponential, the gamma laws of single-mode (shape $1/2$) and eight-mode (shape 4) BSV, and coherent light,
# whose law is the line at $\langle I\rangle$. Its badge reads "caution" because the BSV laws are the bright limit,
# as section 4 measured: they miss the $1/\bar n$ term of the exact
# $g^{(2)} = 1 + 2/M + 1/\bar n$, small for the bright drivers of chapters 1 and 2.

# %%
viz.mechanism(name="intensity_law", modes=(1, 8), thermal=True, log=True, x_max=12.0, y_min=1e-5)

# %% [markdown]
# Its normalized moments grow fast. For single-mode BSV the bright-limit values are $(2n-1)!! = 3, 15, 105$ and for
# thermal light $n! = 2, 6, 24$: a perturbative process of photon order $q$ (yield $\propto I^q$) is enhanced by
# $g^{(q)}$ over a coherent drive of the same mean. At finite photon number the exact normally ordered moments of squeezed vacuum carry corrections in
# $1/\bar n$ ($g^{(3)} = 15 + 9/\bar n$, $g^{(4)} = 105 + 90/\bar n + 9/\bar n^2$). The cell computes them two ways:
# from the closed form, and as factorial moments $\langle n(n-1)\cdots(n-k+1)\rangle/\bar n^k$ of the distribution of
# section 1.

# %%
orders = [2, 3, 4]
bright_bsv = states.intensity_correlation_orders(orders, n_modes=1)
bright_thermal = states.intensity_correlation_orders(orders, n_modes=1, statistics="twin_beam")
exact_bsv = states.intensity_correlation_orders(orders, n_modes=1, nbar=nbar)
p_sv = pn["squeezed vacuum"]
levels = np.arange(p_sv.size)
factorial = [float(np.sum(p_sv * np.prod([levels - j for j in range(k)], axis=0))) / nbar**k for k in orders]
print(f"{'order':>5s} {'BSV bright':>11s} {'thermal':>8s} {'BSV exact (nbar=4)':>19s} {'from P(n)':>10s}")
for k, a, b, c, d in zip(orders, bright_bsv, bright_thermal, exact_bsv, factorial):
    print(f"{k:5d} {a:11.3f} {b:8.3f} {c:19.4f} {d:10.4f}")

# %% [markdown]
# ## Checks
#
# The table of section 1 against the closed forms ($g^{(2)}$, Mandel $Q$ and the normalization), the truncation law,
# the bright-limit moments $(2n-1)!!$ and $n!$, the exact finite-$\bar n$ moments against the factorial moments of the
# distribution, and the multimode law $1 + 2/M + 1/\bar n$.

# %%
for name, p in pn.items():
    assert abs(p.sum() - 1) < 1e-12 and abs(states.mean_n(p) - nbar) < 1e-10, name
    assert abs(states.g2_from_pn(p) - closed_g2[name]) < 1e-10, name
assert abs(states.mandel_q(pn["coherent"])) < 1e-10
assert abs(states.mandel_q(pn["thermal"]) - nbar) < 1e-10
assert abs(states.mandel_q(pn["squeezed vacuum"]) - (2 * nbar + 1)) < 1e-10
assert states.mandel_q(pn["Fock |4>"]) == -1.0
assert abs(states.mandel_q(pn["BSV, M = 4"]) - 2 * nbar / 4) < 1e-10
assert np.all(pn["squeezed vacuum"][1::2] == 0)
assert abs((1 - states.thermal_pn(nbar, 40).sum()) - (nbar / (1 + nbar)) ** 41) < 1e-12
assert np.allclose(bright_bsv, [3, 15, 105]) and np.allclose(bright_thermal, [2, 6, 24])
assert np.allclose(exact_bsv, [3 + 1 / nbar, 15 + 9 / nbar, 105 + 90 / nbar + 9 / nbar**2], rtol=1e-12)
assert np.allclose(factorial, exact_bsv, rtol=1e-9)
assert np.allclose(g2_exact, 1 + 2 / Ms + 1 / nbar) and np.allclose(g2_bright, 1 + 2 / Ms)
assert np.allclose(g2_nb, 1 + 2 / Ms, atol=1e-6)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `states.coherent_pn`, `thermal_pn`, `squeezed_vacuum_pn` and `multimode_bsv_pn` give $P(n)$ on a stated cutoff;
#   `g2_from_pn`, `mandel_q` and `mean_n` summarize it. Check the dropped weight of a truncation.
# - $g^{(2)}$: 1 coherent, 2 thermal, $3 + 1/\bar n$ squeezed vacuum, $1 - 1/n$ Fock, $1 + 2/M$ multimode BSV.
#   $Q < 0$ certifies nonclassical light.
# - `intensity_distribution` and `intensity_correlation_orders` give the shot-intensity law and its moments, the
#   input of every ensemble average; BSV physics in depth is chapter 1
#   ([Bright squeezed vacuum](../01_bright_squeezed_vacuum/README.md)).
# - Next: the same states in phase space, and the quasi-probabilities that the ensemble engines sample (notebook 0.3).
