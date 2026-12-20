# %% [markdown]
# A classical laser driving a far-off-resonant atom emits harmonics that are, to first order, coherent states. Near a
# resonance this changes. Yi et al., Phys. Rev. X 15, 011023 (2025), showed that when the laser dresses a resonant
# transition, harmonic emission that *bridges* two dressed states acts as an effective pair generator: two harmonic
# photons are emitted together, so the comb is squeezed and its harmonics are entangled with each other, from a purely
# classical driver. `ultrafastq.resonant_hhg_entangler` implements the dressed-state engine of this mechanism as a
# multimode Gaussian state of the comb.
#
# The model is **structural**: it computes the symplectic form of the output (the rank of the pair matrix, the
# resonance weighting) exactly, while the magnitudes of the coherent and pair couplings $\kappa_c$, $\kappa_p$ and the
# relative strengths of the comb lines are inputs. The strengths are an assumed gain profile with a centre and a width
# in harmonic orders (`gain_center`, `gain_width`: by default the lowest harmonic of the comb and five orders), in
# place of the dipole calculation that would give them; `microscopic_coupling_estimate` gives the order of magnitude
# of the couplings from microscopic quantities. The numbers below are therefore statements about structure and
# scaling, not absolute predictions.
#
# **You will learn**
# - the dressed-state structure of a resonant two-level medium and the resonance factor of the bridge channel;
# - that the bridge channel alone turns a coherent comb into a squeezed, entangled one;
# - how the pump strength, the detuning and the pump shape control the entanglement;
# - why a single pair channel sits exactly at the Cauchy-Schwarz boundary, and how Mollow sidebands and several
#   pathways go beyond it.
#
# Library modules used: `ultrafastq.resonant_hhg_entangler`, `ultrafastq.gaussian_multimode`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

from ultrafastq.resonant_hhg_entangler import STRUCTURAL_SCOPE

print("scope:", STRUCTURAL_SCOPE)

# %% [markdown]
# The entangler of this notebook, drawn by the `resonant_entangler` view: five harmonics, H11-H19, coupled in pairs
# by the bridge channel of a resonant pump of peak Rabi frequency 0.4 (the couplings $|\xi|$), and the
# log-negativity of H11 against the rest as the pump is detuned, the scan of section 3. The badge reads "? validity
# unknown": the model is structural, its couplings inputs, and the view checks nothing.

# %%
viz.mechanism(name="resonant_entangler", orders=(11, 13, 15, 17, 19), rabi_peak=0.4, scan="detuning")

# %% [markdown]
# ## 1. Dressed states and the bridge channel
#
# In the rotating-wave approximation a two-level transition of Rabi frequency $\Omega$ and detuning $\Delta$ (both in
# atomic units, a.u.) has two dressed states split by $\sqrt{\Omega^2 + \Delta^2}$, with mixing angle
# $\tan 2\theta = \Omega/\Delta$. The emission lines (Mollow sidebands) sit at the laser frequency and at $\pm$ the splitting. The pair (bridge-and-return) channel is
# weighted by $R = \sin^2 2\theta = \Omega^2/(\Omega^2 + \Delta^2)$, which is largest on resonance
# (`dressed_state_transitions`).

# %%
from ultrafastq.resonant_hhg_entangler import dressed_state_transitions

d = dressed_state_transitions(0.4, 0.3)
print(f"Omega = 0.4, Delta = 0.3: splitting {d['splitting']:.4f} (sqrt(Omega^2 + Delta^2) = {np.hypot(0.4, 0.3):.4f}), "
      f"sidebands at {np.round(d['sideband_frequencies'], 4)}, R = {d['resonance_enhancement']:.4f}")
Ds = np.linspace(0.0, 1.5, 151)
fig, ax = plt.subplots()
for Om in (0.3, 0.6):
    R = [dressed_state_transitions(Om, D)["resonance_enhancement"] for D in Ds]
    ax.plot(Ds, R, label=rf"$\Omega = {Om}$")
    ax.plot(Ds, Om**2 / (Om**2 + Ds**2), "k:", lw=0.8)
ax.set(xlabel=r"detuning $\Delta$ (a.u.)", ylabel=r"pair-channel factor $R$", title=r"$R = \Omega^2/(\Omega^2+\Delta^2)$ (dotted)")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 2. The mechanism, isolated
#
# Five harmonics, H11-H19. With the bridge channel off the comb is a product of coherent states: its covariance is the
# vacuum's. With the bridge on (resonant pump, peak Rabi frequency 0.5) the comb is a pure squeezed state with one
# squeezed supermode spread over all five harmonics, and every harmonic is entangled with the rest of the comb, the
# "massive" entanglement of the reference (`entangled_harmonic_state`, `squeezing_per_harmonic`). The supermode is
# the gain profile: its squeezing is $r=\kappa_p^2R_{\rm eff}\sum_q|\hat G_q|^2$ and harmonic $q$ carries the weight
# $|\hat G_q|^2$ of it, so a profile narrower than the line spacing leaves one squeezed harmonic and no entanglement
# (last line of the output).

# %%
from ultrafastq.gaussian_multimode import multipartite_structure
from ultrafastq.resonant_hhg_entangler import entangled_harmonic_state, squeezing_per_harmonic

Q = [11, 13, 15, 17, 19]
off = entangled_harmonic_state(Q, include_bridge=False)
on = entangled_harmonic_state(Q, rabi_peak=0.5, detuning=0.0)
sqz = squeezing_per_harmonic(on["state"])
ms = multipartite_structure(on["state"])
print(f"bridge off: covariance = vacuum: {np.allclose(off['state'].cov, 0.5 * np.eye(10))}")
print(f"bridge on : purity {on['state'].purity:.6f}, squeezed supermodes {ms['n_squeezed_supermodes']} (r = {ms['supermode_r'][0]:.4f})")
print(f"            local squeezing (dB) {np.array2string(sqz['local_squeezing_db'], precision=3)}, "
      f"supermode {sqz['joint_squeezing_db']:.3f} dB")
print(f"            E_N(harmonic | rest) {np.array2string(ms['one_vs_rest'], precision=3)}")
print(f"            coupling magnitudes: {on['magnitude_provenance']}")
gain = on["gain_profile"]
one_line = entangled_harmonic_state(Q, rabi_peak=0.5, detuning=0.0, gain_width=0.5)
print(f"            gain profile |G_q| {np.array2string(gain['weights'], precision=3)}: "
      f"r = kappa_p^2 R_eff sum |G_q|^2 = {0.35**2 * on['r_eff'] * np.sum(gain['weights']**2):.4f}")
print(f"a profile half an order wide: |G_q| {np.array2string(np.round(one_line['gain_profile']['weights'], 3))}, "
      f"E_N(H11 | rest) = {one_line['state'].log_negativity([0]):.1e}")

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
for ax, out, lab in ((axes[0], off, "bridge off"), (axes[1], on, "bridge on")):
    dv = out["state"].cov - 0.5 * np.eye(10)
    m = max(np.abs(dv).max(), 1e-12)
    ax.imshow(dv, cmap="RdBu_r", vmin=-m, vmax=m)
    ax.grid(False)
    ax.set_title(f"{lab}: covariance minus vacuum")
    ax.set_xticks(range(0, 10, 2), [f"H{q}" for q in Q])
    ax.set_yticks(range(0, 10, 2), [f"H{q}" for q in Q])
fig.tight_layout()

# %% [markdown]
# The same entanglement pair by pair, drawn by the `comb_graph` view from the bridge-on state, its modes 0-4 the
# harmonics H11-H19: every pair is entangled, most strongly H11 with H13 and H15. The badge reads "? validity
# unknown", and the view's model line notes that pairs do not give the multipartite structure printed above.

# %%
viz.mechanism(on["state"], "comb_graph")

# %% [markdown]
# ## 3. Pump control
#
# The entanglement is controlled by the pump: it grows with the peak Rabi frequency and falls with the detuning from
# resonance (`logneg_vs_pump`, here the log-negativity of H11 against the rest). The pump's temporal shape enters
# through the envelope-weighted resonance factor (`effective_resonance_factor`): a flat-top pulse spends more time at
# the peak Rabi frequency than a $\sin^2$ pulse.

# %%
from ultrafastq.resonant_hhg_entangler import effective_resonance_factor, logneg_vs_pump, pump_envelope

lp = logneg_vs_pump(Q, scan="rabi_peak", detuning=0.5)
ld = logneg_vs_pump(Q, scan="detuning", rabi_peak=0.4)
tt = np.linspace(0.0, 1.0, 2001)
reff = {kind: effective_resonance_factor(tt, pump_envelope(tt, kind=kind), 0.5, 0.3) for kind in ("sin2", "flat_top")}
reff_resonant = {kind: effective_resonance_factor(tt, pump_envelope(tt, kind=kind), 0.5, 0.0) for kind in ("sin2", "flat_top")}
print("effective resonance factor at Omega = 0.5, Delta = 0.3:", {k: round(v, 4) for k, v in reff.items()},
      f"(constant pump: {0.25 / (0.25 + 0.09):.4f}); on resonance:", {k: round(v, 6) for k, v in reff_resonant.items()})

# %% [markdown]
# The strength scan, `lp`, drawn by the same view at the detuning 0.5: $E_N$ grows with the peak Rabi frequency, as
# the pair weight $R = \Omega^2/(\Omega^2 + \Delta^2)$ grows; the detuning scan `ld` at $\Omega = 0.4$ is the one
# the notebook opened with. The badge reads "? validity unknown", as there.

# %%
viz.mechanism(name="resonant_entangler", orders=tuple(Q), rabi_peak=0.5, scan="rabi_peak", detuning=0.5)

# %% [markdown]
# ## 4. Beyond one pair channel: Mollow sidebands and several pathways
#
# One pair channel gives a rank-one pair matrix, a single squeezed supermode, and such a comb sits *exactly* at the
# Cauchy-Schwarz boundary between any two harmonics: correlated, but not beyond what classical light allows in
# intensity. Restoring the Mollow structure, with the two photons of a pair on opposite dressed sidebands
# (`mollow_pair_state`), makes two combs whose cross pairs are a twin beam: their cross-correlation violates the
# Cauchy-Schwarz inequality strictly, while pairs within one comb stay at the boundary. Time-slicing a chirped pump
# (`multipath_harmonic_state`) adds pathways: the number of pair supermodes $K_{\rm pair}$, from the Takagi spectrum of the
# pair matrix, grows from 1 for one slice to about 1.7 for eight (two and four slices give the same value here).

# %%
from ultrafastq.gaussian_multimode import cross_g2
from ultrafastq.resonant_hhg_entangler import mollow_pair_state, multipath_harmonic_state

mol = mollow_pair_state(Q, rabi_peak=0.5, detuning=0.0)
cc = cross_g2(mol["state"], mol["upper_modes"][0], mol["lower_modes"][1])
ss = cross_g2(mol["state"], mol["upper_modes"][0], mol["upper_modes"][1])
en_epr = mol["state"].log_negativity(mol["upper_modes"])
print(f"cross-comb pair (H11+, H13-): g2 = {cc['g2_cross']:.3f}, autos {cc['g2_auto_i']:.3f}, "
      f"CS ratio {cc['cs_ratio']:.3f}, violated {cc['cs_violated']}")
print(f"same-comb pair (H11+, H13+): CS ratio {ss['cs_ratio']:.6f} (the boundary), violated {ss['cs_violated']}")
print(f"E_N(upper comb | lower comb) = {en_epr:.3f}")
kpair = {}
for S in (1, 2, 4, 8):
    out = multipath_harmonic_state(Q, n_time_slices=S, chirp=0.002, rabi_peak=0.5, detuning=0.3)
    kpair[S] = out["rank"]["k_pair"]
    print(f"time slices S = {S}: Takagi values {np.array2string(out['rank']['takagi_values'][:3], precision=4)}, K_pair = {kpair[S]:.3f}")

# %% [markdown]
# ## 5. From microscopic quantities to couplings
#
# `illustrative_gas_jet_couplings` is the worked order-of-magnitude example of the reference's supplement: a dipole of
# 1 a.u., the emitters of a coherence volume adding their amplitudes, a constant energy denominator. It returns the
# couplings with the assumptions it makes and the steps still missing; the structural results above do not depend on it.

# %%
from ultrafastq.resonant_hhg_entangler import illustrative_gas_jet_couplings

ill = illustrative_gas_jet_couplings()
print(f"kappa_c = {ill['kappa_c']:.3f}, kappa_p = {ill['kappa_p']:.3f} ({ill['units']})")
for a in ill["assumptions"]:
    print("  assumption:", a)
print("  missing:", ill["missing_steps"][0][:110], "...")

# %% [markdown]
# ## Checks
#
# The dressed-state splitting and resonance factor; the vacuum covariance without the bridge; a pure comb with one
# squeezed supermode, every harmonic entangled with the rest and the supermode squeezing above every local value; the
# pump dependence; the Cauchy-Schwarz boundary of the rank-one comb and the strict violation across Mollow combs; and
# the growth of $K_{\rm pair}$.

# %%
assert abs(d["splitting"] - np.hypot(0.4, 0.3)) < 1e-12 and abs(d["resonance_enhancement"] - 0.16 / 0.25) < 1e-12
assert np.allclose([dressed_state_transitions(0.3, D)["resonance_enhancement"] for D in Ds], 0.09 / (0.09 + Ds**2))
assert np.allclose(off["state"].cov, 0.5 * np.eye(10))
assert abs(on["state"].purity - 1) < 1e-9 and ms["n_squeezed_supermodes"] == 1 and np.all(ms["one_vs_rest"] > 0.01)
assert sqz["joint_squeezing_db"] > sqz["local_squeezing_db"].max() > 0
assert abs(ms["supermode_r"][0] - 0.35**2 * on["r_eff"] * np.sum(gain["weights"]**2)) < 1e-9 and gain["center"] == 11
assert one_line["state"].log_negativity([0]) < 1e-6 and np.allclose(one_line["gain_profile"]["weights"][1:], 0, atol=1e-6)
assert np.all(np.diff(lp["log_negativity"]) > 0) and ld["log_negativity"][0] > ld["log_negativity"][-1]
assert reff["sin2"] < reff["flat_top"] < 0.25 / 0.34 and all(abs(v - 1) < 1e-9 for v in reff_resonant.values())
assert cc["cs_violated"] and cc["cs_ratio"] > 1 and abs(ss["cs_ratio"] - 1) < 1e-9 and not ss["cs_violated"]
assert abs(kpair[1] - 1) < 1e-9 and kpair[1] < kpair[4] < kpair[8]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Near a resonance, emission that bridges dressed states makes harmonic pairs: a classical pump produces a squeezed
#   comb in which every harmonic is entangled with the rest.
# - The pump's strength, detuning and shape control the entanglement through the resonance factor $\Omega^2/(\Omega^2 +
#   \Delta^2)$.
# - One pair channel sits on the Cauchy-Schwarz boundary; Mollow sidebands give twin-beam combs that violate it, and
#   several pathways raise the pair-mode number.
# - The engine is structural: the coupling magnitudes and the gain profile over the comb are inputs.
# - Next: a weak quantum seed opens sideband channels in high-harmonic generation
#   ([2.12](12_sideband_entanglement.ipynb)).
