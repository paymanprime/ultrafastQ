# %% [markdown]
# An SU(1,1) interferometer replaces the beam splitters of a Mach-Zehnder interferometer by two parametric amplifiers
# (Yurke, McCall and Klauder, Phys. Rev. A 33, 4033 (1986)). The first amplifier turns vacuum into twin-beam BSV; the
# signal arm picks up the phase $\varphi$ to be measured; the second amplifier, set against the first, undoes the
# squeezing. At $\varphi = 0$ the output is vacuum again (the dark fringe), and near it the output photon number grows
# with $\varphi$ while its noise stays tiny: the phase error falls as $1/N$ (Heisenberg scaling) with the number $N$
# of photons inside the interferometer, instead of the shot-noise $1/\sqrt N$. There is a practical bonus. The second
# amplifier amplifies the phase signal *before* the detector, so with a stronger second gain the readout tolerates
# large detection losses (Manceau, Leuchs, Khalili and Chekhova, Phys. Rev. Lett. 119, 223604 (2017); Frascella et al.,
# npj Quantum Inf. 7, 72 (2021)). `ultrafastq.su11_interferometer` builds the whole chain exactly as a two-mode
# Gaussian state.
#
# **You will learn**
# - the exact Gaussian chain (squeezer, internal loss, phase, unbalanced squeezer, detection loss) and its dark fringe;
# - the Yurke law $\Delta\varphi = 1/\sqrt{N(N+2)}$, $N = 2\sinh^2 r_1$, against the shot-noise limit;
# - detection-loss tolerance by gain unbalancing, and why internal loss is never protected;
# - what Manceau et al.'s 2.3 dB at 80 % detection loss implies about the first-stage gain;
# - the quantum and classical Fisher information of the probe, of the detected light and of three readouts.
#
# Library modules used: `ultrafastq.su11_interferometer`, `ultrafastq.gaussian_multimode`, `ultrafastq.benchmarks`,
# `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The chain and its dark fringe
#
# `su11_state(r1, phi, unbalance=k, eta_internal, eta_detection)` returns the two-mode Gaussian state that reaches
# the detectors: a two-mode squeezer of gain $r_1$, internal transmission, the phase on the signal arm, a squeezer
# of gain $-k r_1$ and detection transmission. For the balanced, lossless chain the output is a two-mode squeezed
# state of effective gain $\cosh r_{\rm eff} = |\cosh^2 r_1 - e^{i\varphi}\sinh^2 r_1|$, so it holds
# $N_{\rm out} = 2\sinh^2(2r_1)\sin^2(\varphi/2)$ photons: vacuum at $\varphi = 0$.
#
# The chain as `su11_state` builds it, drawn as a setup: the first amplifier makes twin beams from vacuum, the
# signal arm carries the phase, the arms rejoin at the second amplifier (at its two inputs, as at a beam splitter in
# a Mach-Zehnder interferometer), and both of its outputs reach one direct detector, which counts the total photon
# number. The library models these elements with functions, so the drawing names the functions (`viz.modelled`).

# %%
r1 = 1.0
by = "ultrafastq.su11_interferometer.su11_state"
amplifier_1 = viz.modelled("amplifier 1", by=by, glyph="su11_amplifier", gives=("quantum",), outputs=2, r1=r1)
phase = viz.modelled("phase φ", by=by, glyph="delay_stage", takes=("quantum",), gives=("same",), phi="−π … π")
amplifier_2 = viz.modelled("amplifier 2", by=by, glyph="su11_amplifier", takes=("quantum",), gives=("same",),
                           outputs=2, unbalance=(1.0, 2.0))
detector = viz.modelled("direct detection", by="ultrafastq.su11_interferometer.phase_sensitivity",
                        glyph="photodiode", takes=("quantum",))
viz.setup(amplifier_1, [viz.arm(phase), viz.arm()], amplifier_2, [viz.arm(), viz.arm()], detector)

# %%
from ultrafastq.su11_interferometer import su11_state

phis = np.linspace(-np.pi, np.pi, 241)
n_out = {k: np.array([su11_state(r1, p, unbalance=k).mean_photon_numbers().sum() for p in phis]) for k in (1.0, 2.0)}
closed = 2 * np.sinh(2 * r1) ** 2 * np.sin(phis / 2) ** 2
print(f"r1 = {r1}: photons inside the interferometer N = 2 sinh^2 r1 = {2 * np.sinh(r1) ** 2:.4f}")
print(f"balanced chain against 2 sinh^2(2 r1) sin^2(phi/2): max deviation {np.max(np.abs(n_out[1.0] - closed)):.1e}")
print(f"output at the dark fringe: k = 1: {abs(n_out[1.0][120]):.1e} photons;  k = 2: {n_out[2.0][120]:.4f} photons "
      f"(= 2 sinh^2 r1, the second amplifier over-compensates)")

fig, ax = plt.subplots()
for k, n in n_out.items():
    ax.plot(phis, n, label=f"gain unbalance k = {k:g}")
ax.plot(phis[::12], closed[::12], "k.", label=r"$2\sinh^2(2r_1)\sin^2(\varphi/2)$")
ax.set(xlabel=r"phase $\varphi$ (rad)", ylabel="output photons", yscale="log", ylim=(1e-3, 300),
       title=r"SU(1,1) fringe, $r_1$ = 1")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. Heisenberg scaling: the Yurke law
#
# With direct detection of the total output photon number, error propagation gives
# $\Delta\varphi = \sqrt{\mathrm{Var}\,N_{\rm out}}\,/\,|\partial_\varphi\langle N_{\rm out}\rangle|$.
# `phase_sensitivity` computes both exactly from the Gaussian state (the photon-number covariance includes shot noise),
# scans the working point and returns the best $\Delta\varphi$ together with the shot-noise limit $1/\sqrt N$ and the
# Yurke dark-fringe law $1/\sqrt{N(N+2)}$ for the same $N = 2\sinh^2 r_1$ photons inside the interferometer.

# %%
from ultrafastq.su11_interferometer import heisenberg_limit, phase_sensitivity, snr_enhancement

rows = []
print(f"{'r1':>4s} {'N':>8s} {'delta phi':>10s} {'Yurke':>10s} {'shot noise':>10s} {'1/N':>8s} {'dB below SNL':>13s}")
for r in (0.3, 0.6, 1.0, 1.5, 2.0):
    out = phase_sensitivity(r)
    hl = heisenberg_limit(out["n_phase_sensing"])
    rows.append((out["n_phase_sensing"], out["delta_phi"], out["heisenberg"], out["snl"], hl["delta_phi_heisenberg"]))
    print(f"{r:4.1f} {out['n_phase_sensing']:8.3f} {out['delta_phi']:10.5f} {out['heisenberg']:10.5f} "
          f"{out['snl']:10.5f} {hl['delta_phi_heisenberg']:8.4f} {out['db_below_snl']:13.2f}")
best = phase_sensitivity(1.0)
print(f"r1 = 1: optimal working point phi = {best['phi_opt']:.1e} rad (the dark fringe)")
print(f"signal gain of a parametric amplifier (G + g)^2 = {snr_enhancement(1.0)['enhancement']:.4f} = e^2r "
      f"({np.exp(2.0):.4f})")

# %% [markdown]
# The chain reproduces the Yurke law to five digits at every gain: 6.8 dB below the shot-noise limit at $r_1 = 1$ and
# 14.5 dB at $r_1 = 2$. The law is not put in by hand: it follows from the Gaussian state and the readout.
#
# ## 3. Detection loss, internal loss and gain unbalancing
#
# Loss before the detector adds shot noise to a signal that is small near the dark fringe. In a balanced
# interferometer ($k = 1$) the output at the dark fringe is vacuum, which loss does not change, and the phase variance
# grows by the factor $(1 + \eta)/(2\eta)$ at detection efficiency $\eta$: at $r_1 = 1$ the 6.8 dB fall to 2.0 dB at
# 80 % loss, and the advantage is lost at 88 %. A stronger second amplifier ($k > 1$) lifts the phase signal by
# about $e^{2kr_1}$ above that noise before it reaches the detector and recovers most of the remaining decibels:
# 5.2 dB at 80 % loss with $k = 2$, 6.5 dB with $k = 3$. Internal loss, between the amplifiers, destroys
# the correlations that the second amplifier needs, and nothing downstream can restore them. `loss_tolerance_curve`
# scans the detection loss and reports the dB below the shot-noise limit; the shot-noise reference is always the
# $1/\sqrt N$ of the photons inside the interferometer. Without loss the unbalance costs nothing (a few thousandths of a dB).

# %%
from ultrafastq.su11_interferometer import loss_tolerance_curve

losses = np.linspace(0.0, 0.95, 20)
curves = {k: loss_tolerance_curve(1.0, unbalance=k, detection_losses=losses) for k in (1.0, 2.0, 3.0)}
for k, c in curves.items():
    i80 = int(np.argmin(np.abs(losses - 0.8)))
    print(f"k = {k:g}: {c['db_below_snl'][0]:.2f} dB without loss, {c['db_below_snl'][i80]:.2f} dB at "
          f"{losses[i80]:.0%} detection loss; supersensitive up to {c['max_tolerable_loss']:.0%} loss (grid end 95 %)")
internal = phase_sensitivity(1.0, unbalance=2.0, eta_internal=0.5)
detection = phase_sensitivity(1.0, unbalance=2.0, eta_detection=0.5)
print(f"k = 2, 50 % INTERNAL loss : {internal['db_below_snl']:+.2f} dB (supersensitive: {internal['sub_shot_noise']})")
print(f"k = 2, 50 % DETECTION loss: {detection['db_below_snl']:+.2f} dB (supersensitive: {detection['sub_shot_noise']})")

fig, ax = plt.subplots()
for k, c in curves.items():
    ax.plot(100 * losses, c["db_below_snl"], "o-", ms=3, label=f"gain unbalance k = {k:g}")
ax.axhline(0, color="k", lw=0.8)
ax.axhline(2.3, color="C3", ls=":", label="Manceau et al.: 2.3 dB at 80 % loss")
ax.axvline(80, color="C3", ls=":")
ax.set(xlabel="detection loss (%)", ylabel="dB below the shot-noise limit", title=r"$r_1$ = 1", ylim=(-4, 8))
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# **What the measurement implies.** Manceau et al. report 2.3 dB below the shot-noise limit with $k = 2$ at 80 %
# detection loss; the record holds neither their first-stage gain nor their internal transmission. If the internal
# loss is negligible, the chain reaches 2.3 dB at one first-stage gain, found below by root finding: an inference of a
# parameter the paper does not give, not a test of the model. The number alone does not show the unbalancing: a
# balanced chain at $r_1 = 1$ gives 2.0 dB at the same loss. Frascella et al. report about 3 dB at 50 % loss and
# tolerance up to about 87 %; at $r_1 = 1$ and $k = 2$ the chain stays supersensitive there too.

# %%
from ultrafastq.benchmarks.datasets import get_benchmark

man = get_benchmark("manceau2017")
q = {k: v["value"] for k, v in man.quantities.items()}
print(f"{man.paper}\n{man.reference}: {q}")
eta_det = 1.0 - q["detection_loss_tolerated"]


def db_at(r):
    return phase_sensitivity(r, unbalance=q["gain_unbalance"], eta_detection=eta_det)["db_below_snl"]


r_star = brentq(lambda r: db_at(r) - q["db_below_snl"], 0.05, 1.0, xtol=1e-8)
print(f"inferred first-stage gain r1 = {r_star:.4f} (N = {2 * np.sinh(r_star) ** 2:.3f} photons inside), "
      f"giving {db_at(r_star):.3f} dB")
fras = loss_tolerance_curve(1.0, unbalance=2.0, detection_losses=np.array([0.5, 0.87]))
print(f"r1 = 1, k = 2: {fras['db_below_snl'][0]:.2f} dB at 50 % and {fras['db_below_snl'][1]:.2f} dB at 87 % "
      "detection loss (Frascella et al.: about 3 dB at 50 %, tolerant to about 87 %)")

# %% [markdown]
# ## 4. The Fisher-information layer
#
# Error propagation is one estimator. Estimation theory bounds them all: the quantum Fisher information (QFI) of the
# state family $\varphi \mapsto \rho_\varphi$ gives the quantum Cramér-Rao bound $\Delta\varphi \ge 1/\sqrt{F_Q}$, and
# the classical Fisher information (CFI) of a readout gives the best that readout can do. The chain of bounds is
# QFI after the phase $\ge$ QFI at the detector $\ge$ CFI of a readout. `gaussian_qfi` evaluates the QFI of any
# Gaussian family; `fisher_summary` collects both QFIs and the CFI of direct detection, of the best homodyne readout of
# the signal arm and of photon-number-resolving (PNR) detection (by QuTiP in a truncated Fock space).

# %%
from ultrafastq.su11_interferometer import classical_fisher_information, fisher_summary, quantum_fisher_information

r_f = 0.7
N_f = 2 * np.sinh(r_f) ** 2
summary = fisher_summary(r_f)
print(f"r1 = {r_f}: QFI after the phase {summary['qfi_post_encoding']:.4f}, at the detector "
      f"{summary['qfi_at_detector']:.4f};  N(N + 2) = {N_f * (N_f + 2):.4f}")
for readout, eff in summary["readout_efficiency"].items():
    print(f"  {readout:9s}: CFI = {summary['cfi'][readout]:.4f}, CFI/QFI = {eff:.4f}")

print("\n80 % detection loss, working point optimized:")
qfi_loss = {}
for k in (1.0, 2.0, 3.0, 4.0):
    qd = quantum_fisher_information(r_f, unbalance=k, eta_detection=0.2, stage="at_detector", scan_phi=True)
    cd = classical_fisher_information(r_f, "direct", phi=qd["phi_opt"], unbalance=k, eta_detection=0.2)
    qfi_loss[k] = (qd["qfi"], cd["cfi"])
    print(f"  k = {k:g}: QFI at the detector {qd['qfi']:.3f} (phi = {qd['phi_opt']:.2f}), direct-detection CFI "
          f"{cd['cfi']:.3f};  QFI after the phase {summary['qfi_post_encoding']:.3f}")
dark = {nu: phase_sensitivity(r_f, dark_counts=nu)["db_below_snl"] for nu in (0.0, 1.0, 5.0)}
print("dark counts per detector and shot -> dB below SNL:", {k: round(v, 2) for k, v in dark.items()})

# %% [markdown]
# Without loss, direct detection and PNR detection both reach the QFI, which equals $N(N+2)$: the Yurke sensitivity
# *is* the quantum Cramér-Rao bound. A homodyne measurement of the signal arm sees nothing at the dark fringe. Under
# 80 % detection loss the QFI of the detected light grows with the gain unbalance towards the loss-free value: the
# Manceau protection in the language of estimation theory. Dark counts add a phase-independent noise floor that
# erodes the direct readout.
#
# ## Checks
#
# The fringe follows its closed form; the sensitivity follows the Yurke law at every gain; detection loss is tolerated
# better the larger $k$, and the balanced chain loses the factor $(1 + \eta)/(2\eta)$; internal loss is not tolerated;
# the inferred gain reproduces 2.3 dB; the probe QFI equals
# $N(N+2)$ and is saturated by direct and PNR detection; the QFI under loss grows with $k$ and stays below the probe
# QFI; and dark counts reduce the advantage.

# %%
assert np.max(np.abs(n_out[1.0] - closed)) < 1e-9 and n_out[1.0][120] < 1e-12
for N, dphi, yurke, snl, inv_n in rows:
    assert abs(dphi / yurke - 1) < 1e-5 and dphi < snl
for c in curves.values():
    assert np.all(np.diff(c["db_below_snl"]) < 0)
assert np.all(curves[2.0]["db_below_snl"][1:] > curves[1.0]["db_below_snl"][1:])
assert np.all(curves[3.0]["db_below_snl"][1:] > curves[2.0]["db_below_snl"][1:])
assert max(abs(c["db_below_snl"][0] - curves[1.0]["db_below_snl"][0]) for c in curves.values()) < 1e-2
assert curves[1.0]["max_tolerable_loss"] < 0.9 <= curves[2.0]["max_tolerable_loss"]
eta_grid = 1.0 - losses
assert np.allclose(10 ** ((curves[1.0]["db_below_snl"][0] - curves[1.0]["db_below_snl"]) / 10), (1 + eta_grid) / (2 * eta_grid),
                   rtol=1e-4)                                # the balanced chain: variance times (1 + eta)/(2 eta)
assert not internal["sub_shot_noise"] and detection["sub_shot_noise"]
assert abs(db_at(r_star) - 2.3) < 1e-6 and 0.05 < r_star < 1.0
assert fras["db_below_snl"][0] > 3.0 and fras["db_below_snl"][1] > 0.0
assert abs(summary["qfi_post_encoding"] / (N_f * (N_f + 2)) - 1) < 1e-6
assert summary["readout_efficiency"]["direct"] > 0.999 and summary["readout_efficiency"]["pnr"] > 0.999
assert summary["readout_efficiency"]["homodyne"] < 1e-3
qfis = [qfi_loss[k][0] for k in (1.0, 2.0, 3.0, 4.0)]
assert np.all(np.diff(qfis) > 0) and qfis[-1] < summary["qfi_post_encoding"]
assert all(cfi <= qfi * (1 + 1e-6) for qfi, cfi in qfi_loss.values())
assert dark[0.0] > dark[1.0] > dark[5.0]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Two parametric amplifiers around a phase make an interferometer whose dark-fringe sensitivity reaches the
#   Heisenberg-scaling Yurke law $1/\sqrt{N(N+2)}$, which is also its quantum Cramér-Rao bound.
# - A stronger second amplifier protects the advantage against detection loss; internal loss is not protected.
# - Measured sensitivities without the gain on record become inferences of that gain, not tests.
# - Choosing $r_1$ and $k$ for a given loss is an inverse-design problem: [1.13](13_inverse_design.ipynb). Detection
#   and estimation in general: [chapter 7](../07_detection_inference_evidence/README.md).
