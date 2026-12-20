# %% [markdown]
# Loss is never only a loss of photons: the port through which light leaves also lets noise in. A cavity mode that
# leaks through its coupling mirror at rate $\kappa_\mathrm{out}$ and is absorbed or scattered at rate
# $\kappa_\mathrm{abs}$ sees two reservoirs, each with its own Langevin noise tied to its own damping by the
# fluctuation-dissipation relation (Semenov, Vasylyev, Vogel, Khanbekyan and Welsch, PRA 74, 033803 (2006)).
# `ultrafastq.channels.leaky_cavity` carries the single-mode Markovian content of that bookkeeping. The second half of
# the notebook undoes loss: a heralded noiseless linear amplifier restores the entanglement a lossy channel took
# (Ulanov, Fedorov, Pushkina, Kurochkin, Ralph and Lvovsky, Nat. Photon. 9, 764 (2015)), in `channels.nla_recovery`.
#
# **You will learn**
# - why each loss channel adds the noise of its own reservoir, weighted by its rate;
# - that a resonant leaky cavity is a beam splitter, and what critical coupling means for the reflected field;
# - why the squeezing that leaves an optical parametric oscillator is capped by its escape efficiency
#   $\eta = \kappa_\mathrm{out}/\kappa$, while the intracavity field never exceeds 3 dB;
# - how a noiseless amplifier maps a lossy two-mode squeezed state onto a stronger, less lossy one, checked by an
#   explicit Fock-space construction.
#
# Library modules used: `ultrafastq.channels` (`leaky_cavity`, `nla_recovery`, `propagate`, `gaussian`),
# `ultrafastq.open_systems` (`generators`, `macroscopic`), `ultrafastq.propagation` (`xuv_optics`), `ultrafastq.states`,
# `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.channels import (escape_efficiency, intracavity_squeezing, opo_output_spectrum, output_quadrature_variance,
                                 rate_weighted_occupation, resonant_channel, resonant_scattering, squeezing_bandwidth)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The oscillator of section 3 as `viz.setup` draws it: a pump into a cavity around a $\chi^{(2)}$ crystal, below
# threshold at the pump parameter $x = 0.9$ with the escape efficiency $\eta = 0.9$, and a balanced homodyne
# detector on the output, whose quadrature spectrum $S_-(\omega)$ section 3 computes. The crystal and the homodyne
# are modelled elements of `channels.opo_output_spectrum`; the cavity is drawn around them for orientation (°).

# %%
from ultrafastq.drivers import CoherentDriver

opo = viz.modelled("χ(2) crystal", by="ultrafastq.channels.opo_output_spectrum", glyph="bulk_crystal",
                   takes=("driver",), gives=("quantum",), pump_parameter="x = 0.9", escape_efficiency="η = 0.9")
hom = viz.modelled("homodyne", by="ultrafastq.channels.opo_output_spectrum", glyph="balanced_homodyne",
                   takes=("quantum",), gives=("signal",), spectrum="S₋(ω)")
viz.setup(CoherentDriver(), viz.optics.cavity(opo, label="OPO cavity"), hom)

# %% [markdown]
# ## 1. Two reservoirs on an equal footing
#
# A mode damped into several thermal reservoirs with rates $\kappa_j$ and occupations $n_j$ settles at the
# rate-weighted occupation $\sum_j\kappa_j n_j / \sum_j\kappa_j$: no bath is privileged
# (`rate_weighted_occupation`). The same number comes from a Lindblad generator with one pair of jump operators per
# bath, $\sqrt{\kappa_j(n_j+1)}\,a$ and $\sqrt{\kappa_j n_j}\,a^\dagger$ (`open_systems.thermal_pair`), solved for its
# steady state on a truncated Fock space. Here the output port looks at the vacuum and the absorber is warm
# ($n_\mathrm{abs} = 2$).

# %%
from ultrafastq.open_systems import LindbladGenerator, thermal_pair

k_out, k_abs, n_abs = 0.8, 0.4, 2.0
rw = rate_weighted_occupation([k_out, k_abs], [0.0, n_abs])
n_fock = 25
a = np.diag(np.sqrt(np.arange(1, n_fock)), 1).astype(complex)
gen = LindbladGenerator(np.zeros((n_fock, n_fock), complex), thermal_pair(k_out, a, 0.0) + thermal_pair(k_abs, a, n_abs))
rho = gen.steady_state()
n_lindblad = float(np.real(np.trace(a.conj().T @ a @ rho)))
print(f"escape efficiency eta = {escape_efficiency(k_out, k_abs):.4f}")
print(f"steady-state photons: rate-weighted {rw['occupation']:.6f}, Lindblad steady state {n_lindblad:.6f}")

# %% [markdown]
# The two baths as `lindblad_channels` draws them, on the same mode cut at six Fock levels for the drawing (the 25
# above hold the steady state; six give its law within 0.5 %): with $H = 0$ the levels are degenerate and drawn
# apart, one per photon number. The cold output port and the warm absorber take a photon away at
# $n[\kappa_\mathrm{out} + \kappa_\mathrm{abs}(n_\mathrm{abs} + 1)] = 2n$ and add one at
# $(n + 1)\kappa_\mathrm{abs}n_\mathrm{abs} = 0.8(n + 1)$, and the populations relax to the thermal law of the
# rate-weighted occupation, $P(n) = 0.6 \times 0.4^n$. The badge reads "? validity unknown": this generator has no
# bath model.

# %%
a6 = np.diag(np.sqrt(np.arange(1, 6)), 1).astype(complex)
viz.mechanism(LindbladGenerator(np.zeros((6, 6), complex), thermal_pair(k_out, a6, 0.0) + thermal_pair(k_abs, a6, n_abs)),
              "lindblad_channels")

# %% [markdown]
# ## 2. On resonance the leaky cavity is a beam splitter
#
# The input-output relation of the two-port cavity is $a_\mathrm{out} = r\,a_\mathrm{in} + t\,b_\mathrm{in}$ with
# $r(\Delta) = [(\kappa_\mathrm{out} - \kappa_\mathrm{abs})/2 + i\Delta]/[\kappa/2 - i\Delta]$ and
# $t(\Delta) = \sqrt{\kappa_\mathrm{out}\kappa_\mathrm{abs}}/[\kappa/2 - i\Delta]$, unitary at every detuning $\Delta$
# (`resonant_scattering`). The unwanted port acts as the extra input of a beam splitter. At critical coupling,
# $\kappa_\mathrm{out} = \kappa_\mathrm{abs}$, nothing is reflected on resonance: all light reaching the cavity is
# absorbed and the reflected field is pure absorber noise. `resonant_channel` is this beam splitter as a library
# Gaussian channel, with the absorber's occupation as the noise of its environment.

# %%
det = np.linspace(-3.0, 3.0, 241)
fig, ax = plt.subplots()
unitarity = 0.0
for ka, label in ((0.1, "$\\kappa_\\mathrm{abs} = 0.1$ (over-coupled)"), (0.8, "$\\kappa_\\mathrm{abs} = 0.8$ (critical)"),
                  (2.0, "$\\kappa_\\mathrm{abs} = 2$ (under-coupled)")):
    sc = [resonant_scattering(k_out, ka, detuning=d) for d in det]
    unitarity = max(unitarity, max(abs(s["unitarity"] - 1) for s in sc))
    ax.plot(det / k_out, [s["reflectivity"] for s in sc], label=label)
ax.set(xlabel="detuning $\\Delta / \\kappa_\\mathrm{out}$", ylabel="$|r|^2$ (reflected power)",
       title="A leaky cavity seen from its coupling mirror")
ax.legend(fontsize=8)
fig.tight_layout()

from ultrafastq.states import GaussianState
squeezed = GaussianState.squeezed_vacuum(1.0)
ch = resonant_channel(k_out, k_abs, n_abs=n_abs)
reflected = ch.on(squeezed)
V_out = output_quadrature_variance(0.5 * np.exp(-2.0), k_out, k_abs, n_abs=n_abs)
print(f"unitarity |r|^2 + |t|^2 - 1: largest {unitarity:.1e}")
print(f"resonant channel: {ch.classify().kind}, transmissivity |r|^2 = {resonant_scattering(k_out, k_abs)['reflectivity']:.4f}")
print(f"squeezed input (r = 1) reflected: V = {np.linalg.eigvalsh(reflected.cov)[0]:.6f} (channel), {V_out:.6f} (closed form) "
      f"-> no squeezing left with a warm absorber")

# %% [markdown]
# The reflected state as `phase_space` draws it: the squeezed vacuum of $r = 1$ after the resonant channel of
# $|r|^2 = 0.11$ with the warm absorber's noise, a nearly round mixed state of smallest variance 2.23 (the vacuum's
# is 1/2), $\langle n\rangle$ = 1.93 and purity 0.21: no squeezing is left. Its check: the Wigner function
# integrates to one.

# %%
viz.mechanism(reflected, "phase_space")

# %% [markdown]
# ## 3. The squeezing that leaves an optical parametric oscillator
#
# For a degenerate parametric oscillator below threshold (pump parameter $x < 1$) the output quadrature spectra,
# normalized to shot noise, are (Collett and Gardiner)
#
# $$S_\pm(\omega) = 1 \pm \frac{4\eta x}{(1 \mp x)^2 + (2\omega/\kappa)^2}, \qquad \eta = \frac{\kappa_\mathrm{out}}{\kappa},$$
#
# so the best output squeezing, at threshold and zero frequency, is $1 - \eta$. The intracavity field is never squeezed
# by more than 3 dB ($1/(1+x)$, `intracavity_squeezing`, the steady state of the lossy build-up of
# [5.8](08_qutip_decoherence.ipynb)), while an ideal output approaches perfect squeezing. Unwanted losses of the same
# order as the wanted ones cap the output at 3 dB. The squeezing band has the half-width $(1+x)\kappa/2$
# (`squeezing_bandwidth`), independent of $\eta$.

# %%
w = np.linspace(0.0, 2.0, 201)
x_p = 0.9
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
for eta in (1.0, 0.9, 0.5):
    spec = opo_output_spectrum(x_p, w, eta=eta)
    ax1.plot(w, spec["S_minus"], label=f"$\\eta$ = {eta}")
ax1.axvline(squeezing_bandwidth(x_p), color="gray", ls=":", lw=1)
ax1.set(xlabel="$\\omega/\\kappa$", ylabel="$S_-(\\omega)$ (shot noise = 1)", title=f"output spectrum at x = {x_p}")
ax1.legend()
etas = np.linspace(0.3, 0.999, 60)
ax2.plot(etas, [opo_output_spectrum(0.999, 0.0, eta=e)["squeezing_db"] for e in etas], label="output, x = 0.999")
ax2.plot(etas, -10 * np.log10(1 - etas), "k:", label="$-10\\log_{10}(1 - \\eta)$")
ax2.axhline(intracavity_squeezing(0.999)["squeezing_db"], color="gray", ls="--", label="intracavity, x = 0.999")
ax2.set(xlabel="escape efficiency $\\eta$", ylabel="best squeezing (dB)", ylim=(0, 25), title="escape efficiency caps the output")
ax2.legend(fontsize=9)
fig.tight_layout()
half = opo_output_spectrum(x_p, squeezing_bandwidth(x_p), eta=0.9)["S_minus"]
zero = opo_output_spectrum(x_p, 0.0, eta=0.9)["S_minus"]
print(f"x = {x_p}, eta = 0.9: S_-(0) = {zero:.4f}; at the half-width (1 + x)/2 = {squeezing_bandwidth(x_p)}: "
      f"S_- - 1 = {half - 1:.4f}, half of {zero - 1:.4f}")
print(f"at threshold: S_-(0) -> {opo_output_spectrum(0.999999, 0.0, eta=0.9)['S_minus']:.5f}, 1 - eta = 0.1; "
      f"intracavity {intracavity_squeezing(0.999999)['squeezing_db']:.3f} dB")

# %% [markdown]
# ## 4. Undoing loss with a noiseless linear amplifier
#
# A two-mode squeezed vacuum (TMSV) of parameter $\lambda = \tanh r$ loses entanglement when one arm crosses a loss of
# transmission $\eta$. An ideal noiseless linear amplifier $g^{\hat n}$ on that arm (probabilistic and heralded) maps
# the state onto a TMSV sent through an effective channel,
#
# $$\lambda' = \lambda\sqrt{1 + (g^2-1)\eta}, \qquad \eta' = \frac{g^2\eta}{1 + (g^2-1)\eta},$$
#
# raising both the squeezing and the transmission, as long as $\lambda' < 1$ (`effective_parameters`). `recovery` gives
# the logarithmic negativity before and after from the closed-form covariances; `fock_amplified_negativity` builds the
# state in Fock space (TMSV, Kraus operators of the loss, $g^{\hat n}$, renormalization, partial transpose) without the
# closed form. The provenance registry holds the experiment:

# %% [markdown]
# The experiment of this section as `viz.setup` draws it: down-conversion of $r = \operatorname{artanh}\lambda$
# ($\lambda = 0.5$) into one pair of modes, the signal through the loss of $\eta = 0.3$ and the heralded noiseless
# amplifier of gain $g$, the idler straight on. The amplifier is a modelled element of `channels.recovery`, which
# computes its effect in closed form.

# %%
from ultrafastq.channels import GaussianChannel

nla = viz.modelled("heralded noiseless amplifier", by="ultrafastq.channels.recovery", glyph="su11_amplifier",
                   takes=("quantum",), gives=("same",), gain="1 to 3.3", operation="g^n̂, on success only",
                   success="g^(−2N) at the photon cutoff N")
viz.setup(viz.sources.pdc(float(np.arctanh(0.5)), n_modes=1),
          [viz.arm(GaussianChannel.loss([0.3]), nla, name="signal"), viz.arm(name="idler")])

# %%
from ultrafastq.channels import effective_parameters, fock_amplified_negativity, lossy_tmsv_covariance, recovery
from ultrafastq.channels.nla_recovery import log_negativity
from ultrafastq.provenance import PREPRINTS

ref = PREPRINTS["nphoton.2015.195"]
print(f"{ref['authors']}, '{ref['title']}', {ref['journal']} ({ref['status']}, doi {ref['doi']})")
lam, eta_l = 0.5, 0.3
source = log_negativity(lossy_tmsv_covariance(lam, 1.0)) / np.log(2)
gains = np.linspace(1.0, 3.3, 47)
after = np.array([recovery(lam, eta_l, g)["after"] for g in gains]) / np.log(2)
fock = {g: fock_amplified_negativity(lam, eta_l, g, cutoff=30) for g in (1.0, 1.5, 2.0)}
fig, ax = plt.subplots()
ax.plot(gains, after, label="after the amplifier (closed form)")
ax.plot(list(fock), [v["log_negativity_log2"] for v in fock.values()], "ko", ms=5, label="Fock-space construction")
ax.axhline(recovery(lam, eta_l, 1.0)["before"] / np.log(2), color="C1", ls="--", label="lossy state, no amplifier")
ax.axhline(source, color="gray", ls=":", label="source before the loss")
ax.set(xlabel="amplifier gain g", ylabel="$E_N$ (log$_2$)", title=f"TMSV $\\lambda$ = {lam}, one arm at $\\eta$ = {eta_l}")
ax.legend(fontsize=9)
fig.tight_layout()
for g, v in fock.items():
    rc = recovery(lam, eta_l, g)
    print(f"g = {g}: lambda' = {rc['lambda']:.4f}, eta' = {rc['transmission']:.4f}; E_N closed form {rc['after'] / np.log(2):.8f}, "
          f"Fock space {v['log_negativity_log2']:.8f}")
print("the Fock construction is truncated at 30 photons per mode: its agreement degrades as lambda' grows towards 1")
print("beyond lambda' = 1 the closed form refuses:", recovery(lam, eta_l, 3.5))

# %% [markdown]
# Above $g \approx 2.1$ the amplified state is more entangled than the source was before any loss: the amplifier
# concentrates entanglement, at a price. A physical amplifier is truncated at some photon number $N$, and it succeeds
# with a probability of order $g^{-2N}$ (the experiment reports successes of order one in a million).
# `channels.noiseless_amplifier(gain, cutoff)` is the amplifier as a probabilistic map of the channel algebra: on a weak
# coherent state it acts as $\alpha \to g\alpha$ with that success probability.

# %%
from ultrafastq.channels import noiseless_amplifier
from ultrafastq.gaussian_multimode import MultimodeGaussianState

weak = MultimodeGaussianState(np.array([np.sqrt(2) * 0.1, 0.0]), 0.5 * np.eye(2))
for N in (1, 2, 4):
    nla = noiseless_amplifier(1.5, N)
    amp = nla.apply(weak)
    print(f"g = 1.5, truncated at N = {N}: success probability {nla.success_probability:.3e}; "
          f"alpha 0.1 -> {amp.mean[0] / np.sqrt(2):.3f}")

# %% [markdown]
# ## 5. Loss from first principles, and when one number suffices
#
# In macroscopic QED the field transmitted through a homogeneous absorbing slab is
# $a_\mathrm{out} = t(\omega)\,a_\mathrm{in} + \text{noise}$, with $t = e^{in(\omega)\omega L/c}$ and the noise fixed by
# the fluctuation-dissipation theorem: a loss $\eta(\omega) = |t|^2$ with the added noise
# $(1 - \eta)(\tfrac12 + \bar n(\omega, T))$. `open_systems.channel_from_green_function(n, omegas, length)` builds this
# channel over a band and reports whether it equals the one-number phenomenological loss channel of the previous
# sections: homogeneity, weak dispersion of $\eta$ over the band (1 % by default), the far field, and zero
# temperature. Here the 21st harmonic of 800 nm (32.6 eV) crosses 1 mm of argon at 30 mbar, with the complex XUV index
# of the Henke tables (`propagation.xuv_index`), over a narrow band ($\pm$0.05 %) and over the bandwidth of a
# femtosecond harmonic ($\pm$0.5 %).

# %%
from ultrafastq.open_systems import channel_from_green_function
from ultrafastq.propagation import RHO_ATM, xuv_index

AU_TIME_S, BOHR_M = 2.4188843265857e-17, 5.29177210903e-11
w21 = 21 * 2 * np.pi * 2.99792458e8 / 800e-9                       # rad/s
mqed = {}
for half_band in (0.0005, 0.005):
    w_band = w21 * np.linspace(1 - half_band, 1 + half_band, 41)
    n_xuv = np.asarray(xuv_index(w_band, "Ar", 0.03 * RHO_ATM))
    channel, report = channel_from_green_function(n_xuv, w_band * AU_TIME_S, 1e-3 / BOHR_M)
    mqed[half_band] = report
    print(f"+-{100 * half_band:.2f} % band: eta = {report.transmissivity:.4f}, valid as one loss channel: {report.valid}; "
          f"conditions {report.conditions}")
    print(f"{'':16s}{report.note}")
warm = channel_from_green_function(np.full(5, 1 + 1e-7j), np.linspace(0.0569, 0.0571, 5), 1e6, temperature=0.05)[1]
print(f"a warm medium (k_B T = 0.05 hartree at omega = 0.057): n_th = {warm.thermal_occupation:.3f}, valid: {warm.valid}")

# %% [markdown]
# The wide band's report as `viz.draw` draws an `MQEDReport`: the added noise within its tolerance of the
# phenomenological $(1-\eta)/2$, but the loss $1 - \eta$ dispersed by 1.3 % over the band, beyond the 1 % that one
# loss number allows, hence "outside validity" (×); below, the channel at the centre frequency, $\eta = 0.204$.

# %%
viz.draw(mqed[0.005])

# %% [markdown]
# On the steep falling edge of argon's absorption (about −11 %/eV at 32.6 eV) the cross-section changes fast with
# the photon energy, so across the bandwidth of a femtosecond harmonic the transmission varies by 5 %: one loss
# number no longer describes the channel, and the report says so. A warm medium adds thermal photons that the vacuum
# loss channel lacks.
#
# ## Checks
#
# The rate-weighted occupation against the Lindblad steady state; unitarity of the cavity at every detuning, zero
# reflection at critical coupling, and the reflected variance from the channel and from the closed form; the OPO's
# threshold limit $1 - \eta$ and its half-width; the noiseless amplifier's closed form against the Fock-space
# construction, its gain in entanglement, and its refusal beyond $\lambda' = 1$; the macroscopic-QED channel valid
# as one loss number over a narrow band, and refused over a femtosecond bandwidth and in a warm medium.

# %%
assert abs(n_lindblad / rw["occupation"] - 1) < 1e-6
assert unitarity < 1e-12 and resonant_scattering(0.8, 0.8)["reflectivity"] < 1e-30
assert abs(np.linalg.eigvalsh(reflected.cov)[0] - V_out) < 1e-12
assert abs(opo_output_spectrum(0.999999, 0.0, eta=0.9)["S_minus"] - 0.1) < 1e-5
assert abs((half - 1) / (zero - 1) - 0.5) < 1e-12
assert intracavity_squeezing(0.999999)["squeezing_db"] < 10 * np.log10(2)
for g, v in fock.items():
    assert abs(v["log_negativity_log2"] - recovery(lam, eta_l, g)["after"] / np.log(2)) < 1e-6      # 30-photon truncation
assert np.all(np.diff(after) > 0) and after[-1] > source
assert not recovery(lam, eta_l, 3.5)["valid"] and np.isnan(recovery(lam, eta_l, 3.5)["after"])
assert abs(noiseless_amplifier(1.5, 2).success_probability - 1.5 ** -4) < 1e-15
assert mqed[0.0005].valid and not mqed[0.005].valid and not mqed[0.005].conditions["weak_dispersion"]
assert abs(mqed[0.0005].added_noise - 0.5 * (1 - mqed[0.0005].transmissivity)) < 1e-12
assert not warm.valid and not warm.conditions["zero_temperature"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Every loss channel adds the noise of its own reservoir, weighted by its rate; a Lindblad generator with one pair of
#   jumps per bath agrees.
# - On resonance a leaky cavity is a beam splitter; at critical coupling it reflects only absorber noise.
# - The squeezing that leaves a cavity is capped by the escape efficiency, $1 - \eta$ at threshold.
# - A noiseless linear amplifier maps a lossy TMSV onto a stronger, less lossy one, heralded and rare; the closed form
#   and the Fock-space construction agree.
# - Macroscopic QED derives the loss channel of an absorbing slab and says when a single loss number is enough.
# - Next: many emitters coupled to one propagating mode, with spontaneous emission as noise
#   ([5.10](10_maxwell_bloch.ipynb)). Channels in general are introduced in [0.5](../00_fundamentals/05_channels.ipynb).
