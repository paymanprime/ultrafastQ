# %% [markdown]
# Gaussian states lose their quantumness gradually under loss ([5.3](03_covariance_propagator.ipynb)). Superpositions
# of distinguishable coherent states, the Schrödinger cats that conditioning on high-harmonic generation produces
# (chapter 2), are much more fragile: their interference fringes decay as $e^{-2|\alpha|^2(1-\eta)}$, so a large cat
# decoheres after losing a tiny fraction of its photons. This notebook follows a cat through loss in two independent
# representations, the exact phase-space sum of Gaussians of `ultrafastq.nongaussian` and the Fock-space master
# equation of QuTiP, then uses the QuTiP-backed engines of `ultrafastq.dynamics` for two more dissipative processes:
# the build-up of a squeezed harmonic mode in a lossy cavity, and the dephasing of an entangled ion-photoelectron pair.
#
# **You will learn**
# - how to move a cat state between the library's phase space and QuTiP (`qutip_bridge`);
# - the closed form of a cat's parity under loss, and why every Wigner negativity is gone at 50 % loss;
# - the squeezing a lossy cavity builds up, and how it meets the intracavity limit of [5.9](09_leaky_cavities_nla.ipynb);
# - how local dephasing destroys entanglement and purity at the rates of a closed form.
#
# Library modules used: `ultrafastq.qutip_bridge`, `ultrafastq.dynamics`, `ultrafastq.nongaussian`,
# `ultrafastq.qed.conditioning`, `ultrafastq.channels`; QuTiP 5, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
import ultrafastq as uq
from ultrafastq.nongaussian import SumOfGaussians, negativity_volume
from ultrafastq.qed.conditioning import CoherentSuperposition
from ultrafastq.qutip_bridge import qobj_to_gaussian, superposition_to_qobj
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}, qutip {qt.__version__}")

# %% [markdown]
# ## 1. One cat, two representations
#
# The odd cat $|\alpha\rangle - |{-\alpha}\rangle$ (normalized). `SumOfGaussians.coherent_superposition` writes its
# Wigner function exactly as a sum of Gaussians with complex means (the cross terms carry the fringes);
# `qutip_bridge.superposition_to_qobj` turns a `CoherentSuperposition` into a QuTiP ket on a truncated Fock space
# (and checks the truncation). Both use quadratures with vacuum variance $\tfrac12$, so their Wigner functions must
# coincide.

# %%
alpha, n_max = 2.0, 40
cat_ps = SumOfGaussians.coherent_superposition([alpha, -alpha], [1.0, -1.0])
cat_ket = superposition_to_qobj(CoherentSuperposition([alpha, -alpha], [1.0, -1.0]), n_max=n_max)
x = np.linspace(-5.0, 5.0, 101)
W_ps = cat_ps.wigner(x, x).T                              # the library: W[x, p]; QuTiP: W[p, x]
W_qt = qt.wigner(cat_ket, x, x)
print(f"max |W_library - W_qutip| = {np.max(np.abs(W_ps - W_qt)):.1e}; W(0, 0) = {W_ps[50, 50]:.6f} "
      f"(odd cat: -1/pi = {-1 / np.pi:.6f})")

# %% [markdown]
# The cat as `phase_space` draws it from its sum of Gaussians: the two coherent states at $x = \pm2\sqrt2$ and the
# fringes between them, negative at the origin, $\pi W(0, 0) = -1$ (an odd cat). Its check: the Wigner function
# integrates to one on the drawn grid.

# %%
viz.mechanism(cat_ps, "phase_space")

# %% [markdown]
# ## 2. Loss: the parity and the fringes
#
# Photon loss at rate $\kappa$ (collapse operator $\sqrt\kappa\,a$) is a beam splitter of transmission
# $\eta = e^{-\kappa t}$. The cat becomes a mixture of $|\pm\sqrt\eta\,\alpha\rangle$ whose coherence is multiplied by
# $e^{-2|\alpha|^2(1-\eta)}$. Its parity $\langle\Pi\rangle = \pi W(0,0)$ then has the closed form
#
# $$\langle\Pi\rangle(\eta) = \frac{e^{-2\eta|\alpha|^2} - e^{-2(1-\eta)|\alpha|^2}}{1 - e^{-2|\alpha|^2}},$$
#
# negative (a quantum signature) for $\eta > 1/2$ and zero at $\eta = 1/2$ for any $\alpha$. QuTiP's `mesolve` integrates
# the master equation; `SumOfGaussians.loss(eta)` applies the loss channel exactly in phase space.

# %%
P_op = (1j * np.pi * qt.num(n_max)).expm()                # the parity operator
kappa = 1.0
tt = np.linspace(0.0, 1.5, 31)
fig, ax = plt.subplots()
dev_qt, dev_ps = 0.0, 0.0
for a_cat, color in ((1.0, "C0"), (2.0, "C1"), (3.0, "C2")):
    ket = superposition_to_qobj(CoherentSuperposition([a_cat, -a_cat], [1.0, -1.0]), n_max=n_max)
    me = qt.mesolve(qt.qzero(n_max), ket, tt, c_ops=[np.sqrt(kappa) * qt.destroy(n_max)], e_ops=[P_op])
    eta = np.exp(-kappa * tt)
    closed = (np.exp(-2 * eta * a_cat**2) - np.exp(-2 * (1 - eta) * a_cat**2)) / (1 - np.exp(-2 * a_cat**2))
    ps = SumOfGaussians.coherent_superposition([a_cat, -a_cat], [1.0, -1.0])
    phase_space = np.array([np.pi * (ps.loss(e) if e < 1 else ps).wigner(np.zeros(1), np.zeros(1))[0, 0] for e in eta])
    dev_qt = max(dev_qt, float(np.max(np.abs(np.real(me.expect[0]) - closed))))
    dev_ps = max(dev_ps, float(np.max(np.abs(phase_space - closed))))
    ax.plot(eta, closed, color=color, label=f"$\\alpha$ = {a_cat:g}")
    ax.plot(eta[::3], np.real(me.expect[0])[::3], "o", ms=8, mfc="none", color=color)
    ax.plot(eta[::3], phase_space[::3], "x", ms=5, color="k")
ax.plot([], [], "ko", ms=8, mfc="none", label="QuTiP mesolve")
ax.plot([], [], "kx", ms=5, label="SumOfGaussians.loss")
ax.axvline(0.5, color="gray", ls=":")
ax.axhline(0.0, color="k", lw=0.8)
ax.invert_xaxis()
ax.set(xlabel="transmission $\\eta = e^{-\\kappa t}$", ylabel="parity $\\langle\\Pi\\rangle = \\pi W(0, 0)$",
       title="Odd cats under photon loss")
ax.legend(fontsize=9)
fig.tight_layout()
print(f"largest deviation from the closed form: QuTiP {dev_qt:.1e}, phase space {dev_ps:.1e}")

# %% [markdown]
# The larger the cat, the faster its parity decays: at $\alpha = 3$ losing 10 % of the photons leaves a sixth of the
# parity, and losing 20 % leaves 3 % of it. The parity of any state reaches zero at $\eta = 1/2$, and so does every negativity: at 50 % loss the output
# Wigner function is a rescaled Husimi function of the input, which is never negative. `negativity_volume` integrates
# the negative part of the Wigner function on a grid; the snapshots show the fringes fading.

# %%
etas = (1.0, 0.8, 0.6, 0.5)
neg = {}
for e in etas:
    st = cat_ps.loss(e) if e < 1 else cat_ps
    neg[e] = negativity_volume(st)["negativity_volume"]
print("negativity volume N_V:", {e: round(float(v), 4) for e, v in neg.items()})

# %% [markdown]
# The cat through the loss channel as the `wigner_loss` animation draws it: four evenly spaced frames of its thirty,
# at $\eta$ = 1, 0.83, 0.67 and 0.5 (the numbers printed above are at 0.8 and 0.6), on one colour scale, beside
# $\pi W(0, 0)$ against $\eta$, which rises from $-1$ to zero at $\eta = 1/2$, where no negativity is left. In a
# notebook `viz.animate(cat_ps)` plays all thirty frames.

# %%
viz.animate(cat_ps).strip(4)

# %% [markdown]
# ## 3. A harmonic mode squeezed in a lossy cavity
#
# `dynamics.harmonic_buildup(B, C, D, kappa)` evolves one harmonic mode under the squeeze-plus-number generator
# abstracted from the quantized-field strong-field approximation (Lange and Madsen, PRA 111, 013113 (2025)),
# $H = B\,a^{\dagger2} + B^* a^2 + C\,a^\dagger a + D\,a a^\dagger$, with photon loss $\sqrt\kappa\,a$, in QuTiP. With
# $C = D = 0$ the quadratures $u, v$ at $45°$ obey $\dot u = -(2B + \kappa/2)u$, $\dot v = (2B - \kappa/2)v$ plus the
# loss noise, so:
#
# - without loss the squeezing parameter grows as $r = 2|B|t$ ($8.69\,r$ dB);
# - with loss below threshold ($\kappa > 4B$) the squeezed variance relaxes as
#   $V(t) = V_\infty + (\tfrac12 - V_\infty)e^{-(4B+\kappa)t}$ to $V_\infty = \kappa/[2(\kappa + 4B)]$, the intracavity
#   limit of a degenerate parametric oscillator at pump parameter $x = 4B/\kappa$ (`channels.intracavity_squeezing`),
#   never more than 3 dB.
#
# The engine reports the squeezing on a grid of 45 local-oscillator angles; `qobj_to_gaussian` reads the exact
# covariance of the final state by moment matching.

# %%
from ultrafastq.channels import intracavity_squeezing
from ultrafastq.dynamics import harmonic_buildup

B = 0.15
unitary = harmonic_buildup(B=B, C=0.0, D=0.0, kappa=0.0, n_max=50, t_final=1.0, n_t=41)
lossy = {kap: harmonic_buildup(B=B, C=0.0, D=0.0, kappa=kap, n_max=40, t_final=6.0, n_t=61) for kap in (0.9, 3.0)}
V_unit = np.linalg.eigvalsh(qobj_to_gaussian(unitary["final_state"]).cov)[0]
print(f"no loss, t = 1: {unitary['squeezing_db'][-1]:.3f} dB on the angle grid, exact {-10 * np.log10(2 * V_unit):.4f} dB, "
      f"closed form 2|B|t -> {20 * 2 * B / np.log(10):.4f} dB")
fig, ax = plt.subplots()
time_dev = 0.0
for kap, out in lossy.items():
    Vss = kap / (2 * (kap + 4 * B))
    Vt = Vss + (0.5 - Vss) * np.exp(-(4 * B + kap) * out["times"])
    time_dev = max(time_dev, float(np.max(np.abs(out["squeezing_db"] + 10 * np.log10(2 * Vt)))))
    line, = ax.plot(out["times"], out["squeezing_db"], label=f"$\\kappa$ = {kap:g}, x = 4B/$\\kappa$ = {4 * B / kap:.2f}")
    ax.plot(out["times"], -10 * np.log10(2 * Vt), "k:", lw=1)
    ax.axhline(intracavity_squeezing(4 * B / kap)["squeezing_db"], color=line.get_color(), ls="--", lw=0.8)
ax.plot(unitary["times"], unitary["squeezing_db"], label="no loss")
ax.set(xlabel="time (inverse units of B and $\\kappa$)", ylabel="squeezing (dB)", ylim=(0, 3.5), title="Squeezing built up in a lossy cavity, B = 0.15")
ax.legend(fontsize=9)
fig.tight_layout()
final = {kap: np.linalg.eigvalsh(qobj_to_gaussian(out["final_state"]).cov)[0] for kap, out in lossy.items()}
for kap in lossy:
    print(f"kappa = {kap}: final variance {final[kap]:.5f}, steady state kappa/(2(kappa+4B)) = {kap / (2 * (kap + 4 * B)):.5f}, "
          f"intracavity limit {intracavity_squeezing(4 * B / kap)['squeezing_db']:.3f} dB; g2 = {lossy[kap]['g2'][-1]:.2f}")
print(f"largest deviation of the time evolution from the closed form: {time_dev:.3f} dB (the 45-angle grid)")

# %% [markdown]
# The lossy cavity of $\kappa$ = 0.9 as `squeeze_buildup` draws it, with its own run of the same engine: the photon
# number, $g^{(2)}$, the squeezing, which relaxes to the intracavity limit of 2.22 dB at the pump parameter
# $x = 4B/\kappa = 0.67$ (at most 3 dB), and the photon ladder at the end, odd numbers included, since the loss
# mixes the state. Its check: the Fock basis holds the state (the top two levels carry $6\times10^{-11}$).

# %%
viz.mechanism(name="squeeze_buildup", B=B, kappa=0.9, n_max=40, t_final=6.0, n_t=61)

# %% [markdown]
# The notebook's own run of $\kappa$ = 0.9 as `viz.draw` draws the result of `harmonic_buildup`: $\langle n\rangle$,
# $g^{(2)}(0)$ against the pure squeezed vacuum's $3 + 1/\langle n\rangle$ (the loss pulls it below), and the
# squeezing. The badge reads "? no validity statement": the result states none.

# %%
viz.draw(lossy[0.9])

# %% [markdown]
# The squeezed states have $g^{(2)}$ far above 2: squeezed light is bunched. Loss caps the intracavity squeezing; the
# field that leaves the cavity can do better, as [5.9](09_leaky_cavities_nla.ipynb) shows.
#
# A third route needs no Fock space: `dynamics.truncated_wigner` integrates stochastic trajectories of the Wigner
# function, $d\alpha = [g\alpha^* - (\kappa/2)\alpha]\,dt + \sqrt{\kappa/2}\,dW$, which is exact for quadratic dynamics
# such as parametric gain and loss (its `scope` says so; with a Kerr term it is approximate). The same cavity
# corresponds to $g = 2B$; the covariance of the samples carries a sampling error of about $V\sqrt{2/N}$.

# %%
from ultrafastq.dynamics import truncated_wigner

tw = truncated_wigner(0.0, 0.5 * np.eye(2), 6.0, parametric_gain=2 * B, loss_rate=0.9, n_traj=20000, n_steps=600,
                      rng=np.random.default_rng(3))
V_tw = float(np.linalg.eigvalsh(tw["cov"])[0])
V_cf = 0.9 / (2 * (0.9 + 4 * B)) + (0.5 - 0.9 / (2 * (0.9 + 4 * B))) * np.exp(-(4 * B + 0.9) * 6.0)
se_tw = V_cf * np.sqrt(2 / 20000)
print(f"truncated Wigner (20,000 trajectories): V_min = {V_tw:.4f} +- {se_tw:.4f}; closed form {V_cf:.4f}; QuTiP {final[0.9]:.4f}")
print("scope:", tw["scope"])

# %% [markdown]
#
# ## 4. An entangled ion-photoelectron pair under dephasing
#
# Photoionization leaves the ion and the photoelectron entangled; `dynamics.ion_photoelectron_decoherence` follows a
# two-qubit model of the pair (the ion's spin-orbit doublet and two energy bins of the electron), started in
# $\cos\theta|01\rangle + \sin\theta|10\rangle$, under local $\sigma_z$ dephasing at rates $\gamma_1, \gamma_2$
# (collapse operators $\sqrt{\gamma_j}\sigma_z^{(j)}$). The coherence between $|01\rangle$ and $|10\rangle$ decays as
# $e^{-2(\gamma_1+\gamma_2)t}$, so for the Bell state ($\theta = \pi/4$) the concurrence is $e^{-2(\gamma_1+\gamma_2)t}$
# and the purity $\tfrac12[1 + e^{-4(\gamma_1+\gamma_2)t}]$, which tends to $\tfrac12$: a classical mixture.

# %%
from ultrafastq.dynamics import ion_photoelectron_decoherence

g1, g2r = 0.1, 0.05
dec = ion_photoelectron_decoherence(dephasing_rates=(g1, g2r), t_final=10.0, n_t=101)
td = dec["times"]
conc_closed = np.exp(-2 * (g1 + g2r) * td)
pur_closed = 0.5 * (1 + np.exp(-4 * (g1 + g2r) * td))
fig, ax = plt.subplots()
ax.plot(td, dec["concurrence"], label="concurrence")
ax.plot(td, dec["purity"], label="purity")
ax.plot(td[::5], conc_closed[::5], "k.", ms=4)
ax.plot(td[::5], pur_closed[::5], "k.", ms=4, label="closed forms")
ax.set(xlabel="time (inverse units of the rates)", ylabel="value", title=f"Bell pair, $\\gamma_1$ = {g1}, $\\gamma_2$ = {g2r}")
ax.legend()
fig.tight_layout()
print(f"max deviation: concurrence {np.max(np.abs(dec['concurrence'] - conc_closed)):.1e}, "
      f"purity {np.max(np.abs(dec['purity'] - pur_closed)):.1e}")

# %% [markdown]
# ## Checks
#
# The two representations of the cat agree; QuTiP and the phase-space loss follow the closed-form parity; the
# negativity vanishes at 50 % loss; the unitary squeezing is $2|B|t$; the lossy cavity reaches its steady state, the
# intracavity limit, and the truncated-Wigner samples agree within three standard errors; the dephasing closed forms
# hold.

# %%
assert np.max(np.abs(W_ps - W_qt)) < 1e-10 and abs(np.pi * W_ps[50, 50] + 1) < 1e-10
assert dev_qt < 1e-5 and dev_ps < 1e-10
assert neg[1.0] > neg[0.8] > neg[0.6] > 0 and abs(neg[0.5]) < 1e-6
assert abs(-10 * np.log10(2 * V_unit) - 20 * 2 * B / np.log(10)) < 1e-3
assert time_dev < 0.03
for kap in lossy:
    assert abs(final[kap] / (kap / (2 * (kap + 4 * B))) - 1) < 2e-3
    assert lossy[kap]["g2"][-1] > 2
assert np.max(np.abs(dec["concurrence"] - conc_closed)) < 1e-4 and np.max(np.abs(dec["purity"] - pur_closed)) < 1e-4
assert abs(V_tw - V_cf) < 3 * se_tw
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The library's sum-of-Gaussians states and QuTiP agree on cats; loss destroys a cat's parity at the rate
#   $2|\alpha|^2$ per unit of lost transmission, and every Wigner negativity at $\eta = 1/2$.
# - `harmonic_buildup` grows a squeezed harmonic mode; loss caps it at the intracavity limit of 3 dB.
# - Local dephasing turns an entangled pair into a classical mixture at closed-form rates.
# - Next: what leaves a leaky cavity, and how a noiseless amplifier undoes loss ([5.9](09_leaky_cavities_nla.ipynb)).
#   Cats from conditioning on harmonic generation are the subject of chapter 2
#   ([Quantum high-harmonic generation](../02_quantum_hhg/README.md)).
