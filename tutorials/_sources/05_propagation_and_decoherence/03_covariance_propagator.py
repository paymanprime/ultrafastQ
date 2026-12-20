# %% [markdown]
# The harmonic that leaves a medium is a quantum state of light, not only a classical field. When it is Gaussian
# (a displaced, squeezed, thermal state) it is fully described by its mean quadratures $\mu$ and its covariance matrix
# $\sigma$ (vacuum $\sigma = \tfrac12\mathbb 1$, see [0.3](../00_fundamentals/03_phase_space.ipynb)). Along the medium
# three processes act on it: parametric gain $g$ squeezes one quadrature and stretches the other, absorption at the
# intensity rate $\kappa$ removes photons and lets vacuum noise in, and the phase mismatch $\Delta k$ rotates the
# squeezing ellipse. Together they give a linear Langevin equation for the covariance,
#
# $$\frac{d\sigma}{dz} = A\sigma + \sigma A^{T} + D, \qquad
#   A = R(\theta)\begin{pmatrix}-g & 0\\ 0 & g\end{pmatrix}R(\theta)^{T} - \frac{\kappa}{2}\mathbb 1, \qquad
#   D = \frac{\kappa}{2}\mathbb 1, \qquad \frac{d\theta}{dz} = \frac{\Delta k}{2},$$
#
# which `propagation.covariance_spatial_propagator` integrates (fourth-order Runge-Kutta). This notebook checks it
# against its fixed points and against the first-order law of phase-mismatched squeezing, builds a harmonic's state up
# slab by slab with `channels.propagate`, and follows squeezing and entanglement through loss.
#
# **You will learn**
# - the squeezing a distributed gain can reach against distributed loss, in closed form;
# - how a phase mismatch stops squeezing from accumulating, and the domain of the $\mathrm{sinc}$ law;
# - that the quantum state of a harmonic builds up with the same Maker fringes as its field;
# - why loss alone caps squeezing at $10\log_{10}[1/(1-\eta)]$ dB and never kills two-mode entanglement, while thermal
#   noise does.
#
# Library modules used: `ultrafastq.propagation` (`quantum`), `ultrafastq.channels`, `ultrafastq.sources`,
# `ultrafastq.states`, `ultrafastq.gaussian_multimode`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.propagation import (absorption_channel, covariance_spatial_propagator, phase_mismatch_squeezing,
                                    two_mode_entanglement_after_loss)
from ultrafastq.states import GaussianState
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The medium of section 3 as `viz.setup` draws it: three slabs, each a driven two-level emitter
# (`sources.two_level_source`) that adds its light to the harmonic, then the slab's mismatch phase, a rotation of
# 0.3 rad; section 3 stacks up to 40 such slabs, in phase and at 0.3 rad. (Its slabs absorb nothing: section 4 takes
# absorption on its own.) A source placed after an element adds its light to the beam it receives.

# %%
from ultrafastq.channels import slab_layout
from ultrafastq.sources import two_level_source

viz.setup(*slab_layout(two_level_source(), 3, rotation=0.3))

# %% [markdown]
# ## 1. Gain against loss: the fixed points
#
# Without loss the squeezed variance falls as $\tfrac12 e^{-2gz}$. With loss below threshold ($\kappa > 2g$) the
# vacuum noise let in balances the gain at the steady state
#
# $$\sigma_X^\infty = \frac{\kappa}{2(\kappa + 2g)}, \qquad r_\mathrm{max} = \tfrac12\ln\!\left(1 + \frac{2g}{\kappa}\right),$$
#
# whatever the length of the medium. A mismatch $\Delta k$ rotates the ellipse while the gain acts on a fixed axis, so
# squeezing no longer accumulates. The functions take $g(z)$, $\kappa(z)$ and $\Delta k(z)$ as callables (here
# constants, in 1/m).

# %%
z = np.linspace(0.0, 8e-3, 4001)
g, kap = 600.0, 1500.0
runs = {"lossless": covariance_spatial_propagator(z, lambda zz: g, lambda zz: 0.0),
        "with loss": covariance_spatial_propagator(z, lambda zz: g, lambda zz: kap),
        "with loss and mismatch": covariance_spatial_propagator(z, lambda zz: g, lambda zz: kap,
                                                                delta_k_fn=lambda zz: 1500.0)}
ss = kap / (2 * (kap + 2 * g))
fig, ax = plt.subplots()
for label, out in runs.items():
    ax.plot(1e3 * out["z"], out["squeezing_db"], label=label)
ax.plot(1e3 * z, 10 * np.log10(np.exp(2 * g * z)), "k:", lw=1, label="$\\frac{1}{2}e^{-2gz}$")
ax.axhline(-10 * np.log10(2 * ss), color="gray", ls="--", lw=1, label="steady state $\\kappa/(2(\\kappa + 2g))$")
ax.set(xlabel="z (mm)", ylabel="squeezing (dB below vacuum)", ylim=(0, 12),
       title=f"g = {g:.0f}/m, $\\kappa$ = {kap:.0f}/m, $\\Delta k$ = 1500/m")
ax.legend(fontsize=9)
fig.tight_layout()
lossy = runs["with loss"]
print(f"lossless at 8 mm: var_min = {runs['lossless']['var_min'][-1]:.6e}  (closed form {0.5 * np.exp(-2 * g * z[-1]):.6e})")
print(f"with loss: var_min = {lossy['var_min'][-1]:.6f}  (steady state {ss:.6f}), "
      f"r = {-0.5 * np.log(2 * lossy['var_min'][-1]):.4f} (r_max = {0.5 * np.log(1 + 2 * g / kap):.4f})")

# %% [markdown]
# The state at the exit of the lossy medium (8 mm, $g$ = 600/m, $\kappa$ = 1500/m) as `phase_space` draws it: the
# Wigner function at the steady state, $\sigma_X = 0.278$, 2.6 dB below the vacuum (the dashed circle), with
# $\langle n\rangle$ = 0.80 photons and a purity of 0.62: the loss has made it mixed. Its check: the Wigner function
# integrates to one.

# %%
viz.mechanism(lossy["state"], "phase_space")

# %% [markdown]
# ## 2. Phase-mismatched squeezing and the domain of the sinc law
#
# `phase_mismatch_squeezing(r, delta_k_L)` is the model of imperfectly phase-matched parametric squeezing imported from
# the optical-parametric-amplifier literature (the module flags it as not derived for HHG): the squeezing parameter is
# reduced to $r\,|\mathrm{sinc}(\Delta k L/2)|$ and the ellipse turns by $\Delta k L/2$. It is a first-order law: the
# squeezing amplitude $\int_0^L g\, e^{i\Delta k z} dz$. The propagator integrates the same physics to all orders, so the
# two must agree at weak gain and part at strong gain.

# %%
L = 1.0e-3
dkL = np.linspace(0.0, 4 * np.pi, 33)
r_prop = {}
for r in (0.05, 1.0):
    vals = []
    for x in dkL:
        out = covariance_spatial_propagator(np.linspace(0.0, L, 1001), lambda zz, r=r: r / L, lambda zz: 0.0,
                                            delta_k_fn=lambda zz, x=x: x / L)
        ev = np.linalg.eigvalsh(out["state"].cov)
        vals.append(0.25 * np.log(ev[1] / ev[0]))                  # pure state: V_max / V_min = e^{4r}
    r_prop[r] = np.array(vals)
fig, ax = plt.subplots()
for r, color in ((0.05, "C0"), (1.0, "C1")):
    ax.plot(dkL / np.pi, r_prop[r] / r, color=color, label=f"covariance propagator, gL = {r}")
ax.plot(dkL / np.pi, [phase_mismatch_squeezing(1.0, x)["r_effective"] for x in dkL], "k:",
        label="$|\\mathrm{sinc}(\\Delta k L/2)|$ (first order)")
ax.set(xlabel="$\\Delta k L / \\pi$", ylabel="$r_\\mathrm{eff} / gL$", title="Squeezing under a phase mismatch")
ax.legend()
fig.tight_layout()
weak_dev = np.max(np.abs(r_prop[0.05] - [phase_mismatch_squeezing(0.05, x)["r_effective"] for x in dkL])) / 0.05
print(f"weak gain (gL = 0.05): largest |r_prop - r sinc| / r = {weak_dev:.1e}")
print(f"strong gain (gL = 1) at dk L = pi: propagator {r_prop[1.0][8]:.3f}, sinc law {phase_mismatch_squeezing(1.0, np.pi)['r_effective']:.3f}")

# %% [markdown]
# ## 3. The quantum state of a harmonic, built up slab by slab
#
# `channels.propagate(state, layout)` applies a layout of sources and channels in order; a source adds the Gaussian
# moments it emits. `channels.slab_layout(source, n_slabs, loss_per_slab, rotation)` is the layout of a medium:
# `[source, rotation, loss] * n_slabs`, with the rotation the mismatch phase of one slab. The source here is a driven
# two-level emitter with its exact two-time correlations (`sources.two_level_source`, the oracle of the library's
# identity registry). Its emitted state has a small coherent amplitude $\alpha_1$ and a slightly squeezed quadrature.
#
# In phase, the amplitudes add, so $|\alpha_n|^2 = n^2|\alpha_1|^2$, and the excess variances add, so the squeezing
# grows linearly with $n$. With a phase $\varphi$ per slab both follow Maker fringes,
# $|\alpha_n|^2 = |\alpha_1|^2 \sin^2(n\varphi/2)/\sin^2(\varphi/2)$, and the rotated ellipses add up to excess noise.

# %%
from ultrafastq.channels import propagate, slab_layout
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.sources import two_level_source

src = two_level_source()
one = src.cumulants(2).to_state("G")
a1 = (one.mean[0] + 1j * one.mean[1]) / np.sqrt(2)
dV1 = np.linalg.eigvalsh(one.cov)[0] - 0.5
print(f"one emitter: |alpha_1|^2 = {abs(a1)**2:.4e}, excess variance of the squeezed quadrature {dV1:+.3e}")
vac = MultimodeGaussianState.vacuum(1)
ns = np.arange(1, 41)
slabs = {}
for phi in (0.0, 0.3):
    rows = []
    for n in ns:
        st = propagate(vac, slab_layout(src, int(n), rotation=phi)).state
        an = (st.mean[0] + 1j * st.mean[1]) / np.sqrt(2)
        rows.append((abs(an) ** 2, np.linalg.eigvalsh(st.cov)[0]))
    slabs[phi] = np.array(rows)
fringe = abs(a1) ** 2 * np.sin(ns * 0.3 / 2) ** 2 / np.sin(0.3 / 2) ** 2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
ax1.plot(ns, slabs[0.0][:, 0], "o", ms=3, label="in phase")
ax1.plot(ns, abs(a1) ** 2 * ns**2, "k:", lw=1)
ax1.plot(ns, slabs[0.3][:, 0], "s", ms=3, label="0.3 rad per slab")
ax1.plot(ns, fringe, "k:", lw=1, label="closed forms")
ax1.set(xlabel="number of slabs n", ylabel="$|\\alpha_n|^2$", yscale="log", title="coherent photons")
ax1.legend(fontsize=9)
ax2.plot(ns, 1e3 * (slabs[0.0][:, 1] - 0.5), "o", ms=3, label="in phase")
ax2.plot(ns, 1e3 * ns * dV1, "k:", lw=1, label="$n\\,\\Delta V_1$")
ax2.plot(ns, 1e3 * (slabs[0.3][:, 1] - 0.5), "s", ms=3, label="0.3 rad per slab")
ax2.axhline(0.0, color="k", lw=0.8)
ax2.set(xlabel="number of slabs n", ylabel="$(V_\\mathrm{min} - 1/2) \\times 10^3$", title="smallest quadrature variance")
ax2.legend(fontsize=9)
fig.tight_layout()

# %% [markdown]
# The in-phase medium of 40 slabs as `viz.draw` draws the `PropagationResult` of `channels.propagate`: its layout as
# a strip (the forty sources, the middle ones counted) and mode 0 after the chain against the vacuum circle. The
# state is displaced by its coherent amplitude, $|\alpha_{40}|^2 = 40^2|\alpha_1|^2 = 0.84$ photons, and its
# smallest variance, 0.4976, lies $40 \times 5.9\times10^{-5}$ below the vacuum's 1/2, forty times one emitter's.
# The badge reads "? no validity statement": the result states none.

# %%
viz.draw(propagate(vac, slab_layout(src, 40)))

# %% [markdown]
# The phase-matched medium squeezes its harmonic $n$ times more than one emitter: the enhancement law of
# `propagation.n_emitter_scaling` (notebook [5.5](05_collective_emission.ipynb)). The mismatched medium loses the
# squeezing after a few slabs, as it loses the coherent photons.
#
# ## 4. Absorption as a beam splitter
#
# Absorption mixes the harmonic with the vacuum like a beam splitter of transmission $\eta$:
# $\sigma \to \eta\sigma + \tfrac{1-\eta}{2}\mathbb 1$, $\mu \to \sqrt\eta\,\mu$ (`absorption_channel`, the same map as
# `channels.absorption`). For a squeezed vacuum of parameter $r$ the output squeezing is
# $r_\mathrm{eff} = -\tfrac12\ln(\eta e^{-2r} + 1 - \eta)$, and however strong the source, the output stays above
# $\tfrac{1-\eta}{2}$: loss sets a ceiling of $10\log_{10}[1/(1-\eta)]$ dB.

# %%
from ultrafastq.channels import absorption

rs = np.linspace(0.0, 3.0, 61)
fig, ax = plt.subplots()
ceiling_dev = []
for eta in (0.9, 0.6, 0.4):
    out_db = []
    for r in rs:
        st = absorption_channel(GaussianState.squeezed_vacuum(r), eta)
        out_db.append(-10 * np.log10(2 * np.linalg.eigvalsh(st.cov)[0]))
    line, = ax.plot(rs, out_db, label=f"$\\eta$ = {eta}")
    ax.axhline(10 * np.log10(1 / (1 - eta)), color=line.get_color(), ls=":", lw=1)
    ceiling_dev.append(10 * np.log10(1 / (1 - eta)) - out_db[-1])
ax.plot(rs, 20 * rs / np.log(10), "k--", lw=1, label="no loss")
ax.set(xlabel="source squeezing r", ylabel="output squeezing (dB)", ylim=(0, 12),
       title="Squeezing through absorption (dotted: the ceilings)")
ax.legend()
fig.tight_layout()
st_q = absorption_channel(GaussianState.squeezed_vacuum(1.0), 0.6)
st_c = absorption(0.6).on(GaussianState.squeezed_vacuum(1.0))
print("absorption_channel and channels.absorption agree:", np.allclose(st_q.cov, st_c.cov, atol=1e-14))

# %% [markdown]
# The squeezed vacuum of $r = 1$ after an absorption of $\eta = 0.6$ (`st_q` above) as `phase_space` draws it:
# $V_\mathrm{min} = \eta e^{-2r}/2 + (1-\eta)/2 = 0.241$, 3.2 dB below the vacuum where the source held 8.7 dB, with
# a purity of 0.66 and $\langle n\rangle = \eta\sinh^2 r$ = 0.83. Its check: the Wigner function integrates to one.

# %%
viz.mechanism(st_q, "phase_space")

# %% [markdown]
# ## 5. Two-mode entanglement through loss and noise
#
# Pairs of harmonics can be entangled; a two-mode squeezed vacuum (TMSV) of parameter $r$ is the Gaussian model.
# `two_mode_entanglement_after_loss(r, eta, n_thermal)` gives its logarithmic negativity
# $E_N = \max(0, -\log_2 2\tilde\nu_-)$ after both modes cross a loss channel of transmission $\eta$ whose environment
# holds $n_\mathrm{th}$ thermal photons, with $\tilde\nu_- = \eta e^{-2r}/2 + (1-\eta)(n_\mathrm{th} + \tfrac12)$. Pure
# loss never destroys the entanglement; thermal noise does, at
# $\eta e^{-2r} + (1-\eta)(2n_\mathrm{th}+1) = 1$ (sudden death). The same numbers come from the multimode Gaussian
# state sent through `channels.GaussianChannel.loss(..., thermal=n_th)`.

# %%
from ultrafastq.channels import GaussianChannel
from ultrafastq.gaussian_multimode import two_mode_squeezer_symplectic

r0 = 0.8
tmsv = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r0))
etas = np.linspace(0.01, 1.0, 100)
fig, ax = plt.subplots()
route_dev, deaths = 0.0, {}
for nth in (0.0, 0.1, 0.3):
    en = np.array([two_mode_entanglement_after_loss(r0, e, nth)["log_negativity"] for e in etas])
    ax.plot(etas, en, label=f"$n_\\mathrm{{th}}$ = {nth}")
    for e in etas[::9]:
        alt = GaussianChannel.loss([e, e], thermal=nth).on(tmsv).log_negativity([0])
        route_dev = max(route_dev, abs(alt - two_mode_entanglement_after_loss(r0, e, nth)["log_negativity"]))
    if nth > 0:
        deaths[nth] = 2 * nth / (2 * nth + 1 - np.exp(-2 * r0))       # eta where the negativity vanishes
        ax.axvline(deaths[nth], color="gray", ls=":", lw=1)
ax.set(xlabel="transmission $\\eta$", ylabel="$E_N$", title=f"TMSV, r = {r0}: sudden death with thermal noise")
ax.legend()
fig.tight_layout()
print("thresholds of sudden death (closed form):", {k: round(float(v), 4) for k, v in deaths.items()})
print(f"largest difference between the two routes: {route_dev:.1e}")

# %% [markdown]
# ## Checks
#
# The lossless law and the steady state of the propagator, the sinc law at weak gain, the slab buildup against its
# closed forms, the absorption ceiling and the agreement of the two channel routes, and the two routes and the
# sudden-death threshold of the entanglement.

# %%
assert abs(runs["lossless"]["var_min"][-1] / (0.5 * np.exp(-2 * g * z[-1])) - 1) < 1e-6
assert abs(lossy["var_min"][-1] / ss - 1) < 1e-6
assert weak_dev < 2e-3
assert abs(r_prop[1.0][8] - phase_mismatch_squeezing(1.0, np.pi)["r_effective"]) > 0.05       # the first-order law fails
assert np.allclose(slabs[0.0][:, 0], abs(a1) ** 2 * ns**2, rtol=1e-9)
assert np.allclose(slabs[0.3][:, 0], fringe, rtol=1e-9)
assert np.allclose(slabs[0.0][:, 1] - 0.5, ns * dV1, rtol=1e-6)
assert slabs[0.3][-1, 1] > 0.5                                                            # mismatch: no squeezing left
assert min(ceiling_dev) > 0 and max(ceiling_dev) < 0.1                                    # approaches but never exceeds
assert np.allclose(st_q.cov, st_c.cov, atol=1e-14)
assert route_dev < 1e-10
for nth, eta_d in deaths.items():
    assert two_mode_entanglement_after_loss(r0, eta_d * 1.001, nth)["entangled"]
    assert not two_mode_entanglement_after_loss(r0, eta_d * 0.999, nth)["entangled"]
assert all(two_mode_entanglement_after_loss(r0, e, 0.0)["entangled"] for e in etas)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `covariance_spatial_propagator` carries a Gaussian state through gain, loss and mismatch; its steady state
#   $\kappa/(2(\kappa+2g))$ is the best squeezing a lossy gain medium gives.
# - The sinc law of mismatched squeezing is first order: it holds at weak gain only.
# - `channels.propagate` with `slab_layout` builds the quantum state of a harmonic up slab by slab: in phase its
#   coherent photons grow as $n^2$ and its squeezing as $n$, out of phase both fringe.
# - Loss caps squeezing and leaves two-mode entanglement alive; thermal noise kills it at a finite transmission.
# - Next: the driver itself propagated as a field, carrier and all ([5.4](04_uppe_thick_crystals.ipynb)); the design of
#   media against loss and dephasing is [5.12](12_design_squeezing_survival.ipynb); channels in general are
#   [0.5](../00_fundamentals/05_channels.ipynb).
