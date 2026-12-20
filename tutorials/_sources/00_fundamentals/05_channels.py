# %% [markdown]
# Between a source and a detector, light is lost, amplified, phase-shifted and mixed with noise. For Gaussian states
# every such process is a *Gaussian channel*: the mean vector and the covariance matrix transform as
#
# $$\mu \to X\mu + d, \qquad \sigma \to X\sigma X^{\mathsf T} + Y,$$
#
# and the channel is physical when $Y + \tfrac i2(\Omega - X\Omega X^{\mathsf T}) \succeq 0$, the uncertainty principle
# for maps. `ultrafastq.channels` builds the standard channels, classifies them, composes them, and propagates a state
# through a *layout* of sources and channels with a record of what was applied: the one propagator that the
# propagation and detection chapters build on.
#
# **You will learn**
# - loss, amplification, rotation, squeezing and thermal noise as channels, and how each is classified;
# - how loss degrades squeezing and entanglement, and when a noisy channel breaks entanglement altogether;
# - composition, channel-theory bounds, and `channels.propagate` with its record;
# - stochastic channels (a fluctuating phase) carried exactly as mixtures, and non-Gaussian and heralded maps.
#
# Library modules used: `ultrafastq.channels`, `ultrafastq.states`, `ultrafastq.gaussian_multimode`,
# `ultrafastq.numerics`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import numerics
from ultrafastq.channels import GaussianChannel, KrausChannel, compose, fibre, noiseless_amplifier, propagate
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.states import GaussianState
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The layout that section 4 propagates, as a setup: squeezed vacuum ($r = 1$) through losses of 0.9 and 0.8, a
# squeezer ($r = 0.3$) and a final loss of 0.95. Each channel shows the value its matrices apply, the transmissivity
# $\eta$ of a loss and the $r$ of the squeezer; the beam carries quantum light from start to end.

# %%
viz.setup(viz.sources.state(GaussianState.squeezed_vacuum(1.0)), GaussianChannel.loss([0.9]),
          GaussianChannel.loss([0.8]), GaussianChannel.squeezer([0.3]), GaussianChannel.loss([0.95]))

# %% [markdown]
# ## 1. The standard channels and their classification
#
# - loss with transmissivity $\eta$: $X = \sqrt\eta\,\mathbb 1$, $Y = (1-\eta)(\tfrac12 + N_{\rm th})\mathbb 1$, a beam
#   splitter with vacuum ($N_{\rm th} = 0$) or thermal light in the other port;
# - a phase-insensitive amplifier of gain $G$: $X = \sqrt G\,\mathbb 1$ with the minimal added noise $Y = \tfrac{G-1}2\mathbb 1$;
# - rotation and squeezing: symplectic $X$ and no noise (unitary).
#
# `classify()` names the kind, says whether the channel is physical and entanglement breaking, and gives the added
# noise per mode. The last row is a "noiseless phase-insensitive amplifier" ($Y = 0$): quantum mechanics forbids it,
# and the physicality margin says by how much.

# %%
channels = {"loss 0.6": GaussianChannel.loss([0.6]),
            "thermal loss 0.6, N_th = 1": GaussianChannel.loss([0.6], thermal=1.0),
            "amplifier G = 2": GaussianChannel.amplifier([2.0]),
            "rotation 0.3 rad": GaussianChannel.rotation([0.3]),
            "squeezer r = 0.5": GaussianChannel.squeezer([0.5]),
            "noiseless amplifier": GaussianChannel(np.sqrt(2.0) * np.eye(2), np.zeros((2, 2)), name="noiseless amplifier")}
print(f"{'channel':28s} {'kind':>14s} {'physical':>9s} {'margin':>8s} {'ent. breaking':>14s} {'added noise':>12s}")
for name, ch in channels.items():
    c = ch.classify()
    margin = np.round(ch.physicality_margin(), 10) + 0.0
    print(f"{name:28s} {c.kind:>14s} {str(c.physical):>9s} {margin:8.3f} {str(c.entanglement_breaking):>14s} "
          f"{c.added_noise:12.3f}")

# %% [markdown]
# ## 2. Loss on squeezing and entanglement
#
# A squeezed vacuum through loss keeps the variance $V_{\min} = \eta\,e^{-2r}/2 + (1-\eta)/2$: the squeezing in dB,
# $-10\log_{10}(2V_{\min})$, saturates at $-10\log_{10}(1-\eta)$ however strong the source. `GaussianChannel.on`
# applies a channel to a state.

# %%
etas = np.linspace(0.05, 1.0, 40)
fig, ax = plt.subplots()
for r in (0.5, 1.0, 2.0):
    sv = GaussianState.squeezed_vacuum(r)
    db = [-10 * np.log10(2 * np.linalg.eigvalsh(GaussianChannel.loss([eta]).on(sv).cov).min()) for eta in etas]
    ax.plot(etas, db, label=f"r = {r} ({20 * r / np.log(10):.1f} dB at the source)")
ax.plot(etas, -10 * np.log10(1 - np.minimum(etas, 0.999)), "k:", label=r"ceiling $-10\log_{10}(1-\eta)$")
ax.set(ylim=(0, 18), xlabel=r"transmissivity $\eta$", ylabel="squeezing below vacuum (dB)",
       title="Squeezed vacuum after loss")
ax.legend(fontsize=8)
fig.tight_layout()

sv1 = GaussianState.squeezed_vacuum(1.0)
v_loss = np.linalg.eigvalsh(GaussianChannel.loss([0.6]).on(sv1).cov).min()
print(f"r = 1, eta = 0.6: V_min = {v_loss:.6f}; eta e^(-2r)/2 + (1 - eta)/2 = {0.6 * np.exp(-2) / 2 + 0.2:.6f}")

# %% [markdown]
# The state the last line computed, squeezed vacuum with $r = 1$ after a transmissivity of 0.6: its Wigner function,
# still squeezed but wider than the source's, against the vacuum's $1/e$ contour.

# %%
viz.mechanism(GaussianChannel.loss([0.6]).on(sv1), "phase_space")

# %% [markdown]
# Pure loss never destroys the entanglement of a two-mode squeezed vacuum completely: its log-negativity falls with
# $\eta$ but stays positive. With thermal noise in the environment a channel becomes *entanglement breaking* (Holevo's
# criterion, `is_entanglement_breaking`) once $N_{\rm th} \ge \eta/(1-\eta)$; then no entanglement survives
# whatever the input. The plot shows both for loss on both arms of a TMSV with $r = 1$. A given state can lose its
# entanglement earlier, as here, where both arms are noisy and the squeezing is finite: the threshold (dotted) is
# where *no* input keeps any.

# %%
tmsv = MultimodeGaussianState.two_mode_squeezed(1.0)
etas2 = np.linspace(0.02, 1.0, 50)
fig, ax = plt.subplots()
for nth in (0.0, 0.2, 1.0):
    EN = [GaussianChannel.loss([e, e], thermal=nth).on(tmsv).log_negativity([0]) for e in etas2]
    ax.plot(etas2, EN, label=f"$N_{{th}}$ = {nth}")
    if nth > 0:
        ax.axvline(nth / (1 + nth), color=ax.lines[-1].get_color(), ls=":", lw=1)
ax.set(xlabel=r"transmissivity $\eta$ of each arm", ylabel="log-negativity $E_N$ (bits)",
       title="TMSV, r = 1, under loss (dotted: entanglement-breaking threshold)")
ax.legend(fontsize=8)
fig.tight_layout()

eta_eb = 0.5                                         # the threshold N_th = eta / (1 - eta) = 1
print("eta = 0.5, N_th = 0.99 breaks entanglement:", GaussianChannel.loss([eta_eb], thermal=0.99).is_entanglement_breaking())
print("eta = 0.5, N_th = 1.01 breaks entanglement:", GaussianChannel.loss([eta_eb], thermal=1.01).is_entanglement_breaking())

# %% [markdown]
# ## 3. Composition and bounds
#
# `a.compose(b)` is $a \circ b$ (apply $b$ first), and `compose(c1, c2, ...)` composes in the order of application.
# Loss followed by amplification multiplies the transmissivity by the gain and adds the noise of both.
#
# `bounds(mode)` gives the channel-theory numbers of one mode. Its transmissivity or gain is $|\det X_k|$ of the
# mode's $2\times2$ block, and it says whether the mode is phase-insensitive ($X_k$ a transmissivity or gain times a
# rotation, $Y_k$ proportional to the identity). Only then do the capacity bounds apply: the repeaterless (PLOB) ceiling
# $-\log_2(1-\eta)$ bits per use (that of pure loss) and the entanglement-breaking thermal occupation $\eta/(1-\eta)$
# for an attenuator, Caves' noise floor $(G-1)/2$ for an amplifier. A rotation or a squeezer is a unitary: it transmits
# everything, and no capacity bound applies.

# %%
L, A = GaussianChannel.loss([0.6]), GaussianChannel.amplifier([2.0])
chain = compose(L, A)                                 # loss first, then the amplifier
print(f"{chain.name}: X^2 = {chain.X[0, 0] ** 2:.3f} (eta G = 1.2), Y = {chain.Y[0, 0]:.3f} "
      f"(G (1 - eta)/2 + (G - 1)/2 = {2 * 0.4 / 2 + 0.5:.3f}), kind {chain.classify().kind}")
bound_rows = {"loss 0.6": L, "amplifier 2": A, "rotation 0.3": GaussianChannel.rotation([0.3]),
              "squeezer 0.5": GaussianChannel.squeezer([0.5])}
for name, ch in bound_rows.items():
    b = ch.bounds()
    extra = {k: round(b[k], 4) for k in ("plob_ceiling_bits", "eb_threshold_thermal_photons", "caves_noise_floor") if k in b}
    print(f"{name:12s} {b['kind']:10s} transmissivity or gain {b['transmissivity_or_gain']:.3f}, phase-insensitive "
          f"{b['phase_insensitive']!s:5s} {extra if extra else b['note']}")

# %% [markdown]
# ## 4. The one propagator
#
# `propagate(state, layout)` applies a list of channels (and emission sources, which add their Gaussian moments
# slab by slab; chapter 5) in order, and returns the final state with a record of every item and its classification,
# and the bounds of the composed channel (per mode for several modes). Here a squeezed state passes three lossy
# elements and a phase-sensitive amplifier: the composition transmits $0.9 \times 0.8 \times 0.95 = 0.684$ but is
# phase-sensitive, so no capacity bound applies. Without the squeezer, a rotation and two losses compose into a
# rotated attenuator of transmissivity $0.72$, which carries the attenuator's bounds.

# %%
layout = [GaussianChannel.loss([0.9]), GaussianChannel.loss([0.8]), GaussianChannel.squeezer([0.3]),
          GaussianChannel.loss([0.95])]
result = propagate(GaussianState.squeezed_vacuum(1.0), layout)
for kind, name, cls in result.record:
    print(f"  {kind:8s} {name:9s} -> {cls.kind:9s} physical {cls.physical}, added noise {cls.added_noise:.3f}")
manual = layout[3].on(layout[2].on(layout[1].on(layout[0].on(GaussianState.squeezed_vacuum(1.0)))))
print(f"{result.n_channels} channels; final variances {np.diag(result.state.cov).round(5)}; "
      f"same as applying them by hand: {np.allclose(result.state.cov, manual.cov)}")
print(f"composed: {result.bounds['kind']}, transmissivity {result.bounds['transmissivity_or_gain']:.3f}, "
      f"phase-insensitive {result.bounds['phase_insensitive']}: {result.bounds['note']}")
rotated = propagate(GaussianState.squeezed_vacuum(1.0),
                    [GaussianChannel.rotation([0.2]), GaussianChannel.loss([0.9]), GaussianChannel.loss([0.8])]).bounds
print(f"rotation 0.2, loss 0.9, loss 0.8: {rotated['kind']}, transmissivity {rotated['transmissivity_or_gain']:.3f}, "
      f"PLOB ceiling {rotated['plob_ceiling_bits']:.4f} bits = -log2(0.28)")

# %% [markdown]
# The propagation as `viz.draw` shows a result: the strip of its four channels from the record, and the state they
# leave. The propagator states no validity for its result, so the badge reads "? no validity statement".

# %%
viz.draw(result)

# %% [markdown]
# ## 5. Stochastic channels: a fluctuating phase
#
# A fibre adds loss and a slowly fluctuating phase (guided acoustic-wave Brillouin scattering, GAWBS): a *mixture* of
# rotations, not one Gaussian channel. `fibre(...)` returns a `StochasticChannel` whose members are rotations at the
# nodes of `numerics.gaussian_phase_nodes`: the Gauss-Hermite rule of the Gaussian phase, or the Gauss rule of the
# wrapped normal distribution where Gauss-Hermite misses. Either rule reproduces, to rounding, the two phase averages
# a Gaussian state depends on, $\langle\cos\phi\rangle = e^{-v/2}$ and $\langle\cos2\phi\rangle = e^{-2v}$, and
# `propagate` carries the state as `MixtureMoments`, the exact first and second moments of the mixture. For a bright
# coherent state ($\alpha = 3$) through $\eta = e^{-0.1}$ and a phase variance $v = 0.01$ rad$^2$, the closed forms of
# the continuous phase noise are $\mathrm{Var}\,p = \tfrac12 + \eta|\mu|^2(1 - e^{-2v})/2$ and
# $\mathrm{Var}\,x = \tfrac12 + \eta|\mu|^2(1 - e^{-v})^2/2$ with $|\mu| = 3\sqrt2$: phase noise of a bright beam shows
# up as excess noise in the quadrature across its mean. The mixture gives both at every node count from three; two
# nodes cannot carry both phase averages and are refused.

# %%
coh = GaussianState.coherent(3.0)
eta_f, v_phase, mu = np.exp(-0.1), 0.01, 3 * np.sqrt(2)
var_x_closed = 0.5 + eta_f * mu**2 * (1 - np.exp(-v_phase)) ** 2 / 2
var_p_closed = 0.5 + eta_f * mu**2 * (1 - np.exp(-2 * v_phase)) / 2
print(f"closed forms: Var x = {var_x_closed:.7f}, Var p = {var_p_closed:.7f}")
var_x, var_p = {}, {}
for nodes in (3, 16, 64):
    scheme = numerics.gaussian_phase_nodes(v_phase, nodes)[2]
    out = propagate(coh, [fibre(10.0, loss_per_length=0.01, gawbs_phase_variance_per_length=1e-3, n_phase_nodes=nodes)])
    var_x[nodes], var_p[nodes] = out.state.cov[0, 0], out.state.cov[1, 1]
    print(f"{nodes:3d} phase nodes ({scheme['scheme']}): mixture {out.is_mixture}, record {out.record[0][:2]}, "
          f"Var x {var_x[nodes]:.7f}, Var p {var_p[nodes]:.7f}")
try:
    fibre(10.0, loss_per_length=0.01, gawbs_phase_variance_per_length=1e-3, n_phase_nodes=2)
except ValueError as exc:
    refusal = str(exc)
    print("2 phase nodes refused:", refusal)

# %% [markdown]
# The mixture the fibre leaves for the coherent state, 64 phase nodes: its moments, which the noise of the phase
# fluctuations widens along $p$ more than along $x$. No validity is stated for a mixture, so its badge reads "?".

# %%
viz.draw(out.state)

# %% [markdown]
# Averaging the *channel* is not averaging its *outputs*. The averaged matrices $\bar X$, $\bar Y$ of the members
# (`StochasticChannel.mean_channel`) shrink the mean without the noise that comes with it, and the result is not even
# a physical channel, which `classify()` flags: it would put a coherent state below the vacuum. Keep the mixture.

# %%
stoch = fibre(10.0, loss_per_length=0.01, gawbs_phase_variance_per_length=1e-3, n_phase_nodes=64)
averaged = stoch.mean_channel()
c_avg = averaged.classify()
print(f"averaged channel: kind {c_avg.kind}, physical {c_avg.physical}, "
      f"physicality margin {averaged.physicality_margin():.4f}")
print("its output covariance for the coherent state:", np.diag(averaged.on(coh).cov).round(5), "(vacuum: 0.5)")

# %% [markdown]
# ## 6. Beyond Gaussian channels
#
# The channel algebra has three more kinds: `KrausChannel` (a discrete-variable channel by Kraus operators, on a
# density matrix), `ComponentChannel` (acting component by component on a sum of Gaussians) and `ProbabilisticMap`
# (a heralded, trace-decreasing map with its success probability). Two examples: amplitude damping of an excited
# two-level system, and the noiseless linear amplifier of Ralph and Lund, $|n\rangle \to g^n|n\rangle$ up to a cutoff
# $N$, which succeeds with probability $g^{-2N}$ and, on a weak coherent state, amplifies the amplitude by $g$.

# %%
gamma = 0.3
damping = KrausChannel((np.array([[1, 0], [0, np.sqrt(1 - gamma)]]), np.array([[0, np.sqrt(gamma)], [0, 0]])),
                       name="amplitude damping")
excited = np.diag([0.0, 1.0])                      # basis (ground, excited)
print(f"{damping.name}: trace preserving {damping.is_trace_preserving()}, populations after "
      f"{np.real(np.diag(damping.on(excited))).round(3)}")
nla = noiseless_amplifier(1.5, cutoff=3)
weak = MultimodeGaussianState(np.array([np.sqrt(2) * 0.2, 0.0]), 0.5 * np.eye(2))
heralded, p_success = nla.on(weak)
print(f"noiseless amplifier g = 1.5, N = 3: <x> {weak.mean[0]:.4f} -> {heralded.mean[0]:.4f}, "
      f"success probability {p_success:.4f} = 1.5^-6")

# %% [markdown]
# ## Checks
#
# The physicality verdicts, the squeezing-after-loss law, the entanglement-breaking threshold, the composed
# transmissivity and noise, the PLOB ceiling, the unitaries without capacity bounds, the composed layouts'
# transmissivities (0.684 without a bound, 0.72 with one), the propagator against applying the channels by hand, the
# mixture's quadrature variances equal to their closed forms at 3, 16 and 64 phase nodes and the refusal of two, the
# unphysical averaged channel, and the success probability of the heralded amplifier.

# %%
assert all(ch.classify().physical for name, ch in channels.items() if name != "noiseless amplifier")
assert not channels["noiseless amplifier"].classify().physical
assert abs(channels["noiseless amplifier"].physicality_margin() + 0.5) < 1e-12        # -(G - 1)/2
assert channels["rotation 0.3 rad"].classify().kind == "unitary" and channels["amplifier G = 2"].classify().kind == "amplifier"
assert abs(v_loss - (0.6 * np.exp(-2) / 2 + 0.2)) < 1e-12
assert not GaussianChannel.loss([0.5], thermal=0.99).is_entanglement_breaking()
assert GaussianChannel.loss([0.5], thermal=1.01).is_entanglement_breaking()
assert GaussianChannel.loss([0.3, 0.3]).on(tmsv).log_negativity([0]) > 0
assert GaussianChannel.loss([0.3, 0.3], thermal=1.0).on(tmsv).log_negativity([0]) < 1e-12
assert abs(chain.X[0, 0] ** 2 - 1.2) < 1e-12 and abs(chain.Y[0, 0] - 0.9) < 1e-12
assert abs(L.bounds()["plob_ceiling_bits"] + np.log2(0.4)) < 1e-12 and abs(A.bounds()["caves_noise_floor"] - 0.5) < 1e-12
for name in ("rotation 0.3", "squeezer 0.5"):
    b = bound_rows[name].bounds()
    assert b["kind"] == "unitary" and abs(b["transmissivity_or_gain"] - 1) < 1e-12 and "plob_ceiling_bits" not in b
assert np.allclose(result.state.cov, manual.cov) and len(result.record) == 4
assert abs(result.bounds["transmissivity_or_gain"] - 0.684) < 1e-12 and not result.bounds["phase_insensitive"]
assert "plob_ceiling_bits" not in result.bounds
assert abs(rotated["transmissivity_or_gain"] - 0.72) < 1e-12 and abs(rotated["plob_ceiling_bits"] + np.log2(0.28)) < 1e-12
assert all(abs(var_x[n] - var_x_closed) < 1e-12 and abs(var_p[n] - var_p_closed) < 1e-12 for n in var_p)
assert "at least 3" in refusal
assert not averaged.classify().physical and averaged.on(coh).cov[0, 0] < 0.5
assert damping.is_trace_preserving() and abs(np.real(damping.on(excited))[0, 0] - gamma) < 1e-12
assert abs(p_success - 1.5**-6) < 1e-15 and abs(heralded.mean[0] - 1.5 * weak.mean[0]) < 1e-15
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `GaussianChannel.loss`, `amplifier`, `rotation`, `squeezer` (and any $X$, $Y$, $d$) act on Gaussian states with
#   `on`; `classify`, `physicality_margin`, `is_entanglement_breaking` and `bounds` describe them; the capacity
#   bounds hold for phase-insensitive channels, and a composed layout reports $|\det X|$ per mode.
# - Loss caps squeezing at $-10\log_{10}(1-\eta)$; thermal noise above $\eta/(1-\eta)$ breaks entanglement.
# - `propagate(state, layout)` is the one propagator, with a record; stochastic channels are carried as exact mixture
#   moments, never as an averaged channel.
# - Next: measurements, which are channels followed by an outcome kernel (notebook 0.6). Propagation through real
#   media is chapter 5 ([Propagation and decoherence](../05_propagation_and_decoherence/README.md)).
