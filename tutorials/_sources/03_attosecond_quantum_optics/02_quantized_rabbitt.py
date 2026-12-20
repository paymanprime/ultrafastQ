# %% [markdown]
# RABBITT (reconstruction of attosecond beating by interference of two-photon transitions) is the workhorse of
# attosecond metrology. An attosecond pulse train of odd harmonics ionizes an atom while a weak copy of the infrared
# (IR) driver, delayed by $\tau$, is present. The photoelectron sideband between harmonics $q$ and $q+2$ is reached by
# two paths: absorb an IR photon after harmonic $q$, or emit one after harmonic $q+2$. The two paths interfere, and the
# sideband oscillates with the delay:
#
# $$S(\tau) = A + B\cos\!\left(2\omega\tau - \Delta\varphi_{\rm XUV} - \Delta\varphi_{\rm at}\right),$$
#
# where $\Delta\varphi_{\rm XUV}$ is the phase difference of the two harmonics (their attochirp) and
# $\Delta\varphi_{\rm at}$ the two-photon atomic phase. When the harmonics are quantum modes rather than classical
# fields, the interference needs their first-order cross-coherence,
#
# $$g^{(1)}_{q,q+2} = \frac{\langle a_q^\dagger a_{q+2}\rangle}{\sqrt{\bar n_q\,\bar n_{q+2}}}.$$
#
# For equal two-photon matrix elements the two-path signal is
# $\bar n_q + \bar n_{q+2} + 2\,{\rm Re}[\langle a_q^\dagger a_{q+2}\rangle e^{-i(2\omega\tau - \Delta\varphi_{\rm at})}]$,
# so the contrast is
#
# $$\frac{B}{A} = |g^{(1)}_{q,q+2}|\,\frac{2\sqrt{\bar n_q\,\bar n_{q+2}}}{\bar n_q + \bar n_{q+2}}:$$
#
# for harmonics of equal intensity it measures $|g^{(1)}|$, and unequal intensities lower it by the classical
# two-path factor. The phase picks up $\arg g^{(1)}$. This is the quantized-field RABBITT of Dubois et al. (a
# preprint).
#
# **You will learn**
# - the classical RABBITT pipeline: phase extraction and the visibility lost to IR phase noise;
# - how the contrast follows $|g^{(1)}|$ for coherent, noisy, thermal and two-mode-squeezed harmonics of equal
#   intensity, and what unequal intensities change;
# - why classical jitter of the probe cannot mimic a contrast that depends on the harmonic pair.
#
# Library modules used: `ultrafastq.expdesign`, `ultrafastq.atto_interferometry`, `ultrafastq.gaussian_multimode`,
# `ultrafastq.measure`, `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

W = 0.057                                   # IR frequency, 800 nm (a.u.)
AU_AS = 24.188843
T_IR = 2 * np.pi / W
delays = np.linspace(0.0, 2 * T_IR, 400)   # two IR cycles of delay (a.u.)

# %% [markdown]
# The beamline as `viz.setup` draws it: the driver is split into two arms. One makes the harmonics in an argon jet
# ($I_p$ = 15.76 eV) whose aluminium filter blocks the infrared; the other is delayed by $\tau$. The arms rejoin at
# a second beam splitter (its unused port on a beam dump), and the harmonics with the delayed infrared ionize the
# target atom, modelled by `expdesign.rabbitt_sidebands`, into the electron spectrometer. The driver, the jet and
# the spectrometer are built for the drawing: the sections compute with the functions they name. Elements marked °
# are drawn for orientation and not modelled.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.media import GasJet
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer

target = viz.modelled("target atom", by="ultrafastq.expdesign.rabbitt_sidebands", glyph="atom",
                      takes=("driver", "harmonic"), gives=("electron",), atomic_phase=0.17)
viz.setup(CoherentDriver(), viz.optics.beam_splitter(),
          [viz.arm(GasJet(Ip=0.579), viz.optics.filter("Al")), viz.arm(viz.optics.delay_stage(label="τ"))],
          viz.optics.beam_splitter(), target, ElectronSpectrometer())

# %% [markdown]
# ## 1. The classical pipeline
#
# `expdesign.rabbitt_sidebands` builds the sideband trace from the two pathways and fits
# $a + b\cos 2\omega\tau + c\sin 2\omega\tau$ by least squares. The fitted phase is
# $\Delta\varphi_{\rm at} + \Delta\varphi_{\rm XUV}$. If the IR phase varies from shot to shot with a Gaussian
# spread $\sigma$, each shot's fringe is shifted by $2\sigma$ in the $2\omega\tau$ argument, and the average keeps the
# visibility $e^{-2\sigma^2}$. The trace is averaged over 2000 seeded shots.

# %%
from ultrafastq.expdesign import rabbitt_sidebands

coh_probe = rabbitt_sidebands(delays, W, atomic_phase=0.17, xuv_phase_difference=0.40)
print(f"coherent probe: visibility {coh_probe['visibility']:.6f}, extracted phase {coh_probe['extracted_phase']:.6f} rad "
      f"(atomic 0.17 + XUV 0.40)")

sigmas = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
vis = np.array([rabbitt_sidebands(delays, W, atomic_phase=0.17, xuv_phase_difference=0.40, ir_phase_noise_std=s,
                                  n_noise_samples=2000, rng=np.random.default_rng(1))["visibility"] for s in sigmas])
for s, v in zip(sigmas, vis):
    print(f"  IR phase noise {s:.1f} rad: visibility {v:.4f}   (law exp(-2 sigma^2) = {np.exp(-2 * s**2):.4f})")

# %% [markdown]
# One of these traces as `viz.draw` draws it, at $\sigma$ = 0.6 rad with the same seed: the sideband's yield against
# the delay, averaged over the 2000 shots, beside the noise-free trace of the coherent probe. The visibility falls
# to 0.48, the law's $e^{-2\cdot 0.6^2} = 0.49$, while the fitted phase stays at $0.17 + 0.40$ rad within the spread
# of the shots (0.60 rad here); the panel prints the phase the trace was made with, the atomic 0.17 plus the XUV's
# 0.40 rad, beside it. The badge reads "? no validity statement": `rabbitt_sidebands` states no validity for its
# trace.

# %%
noisy = rabbitt_sidebands(delays, W, atomic_phase=0.17, xuv_phase_difference=0.40, ir_phase_noise_std=0.6,
                          n_noise_samples=2000, rng=np.random.default_rng(1))
viz.draw(noisy, delays=delays, input_phase=0.17 + 0.40)

# %% [markdown]
# ## 2. Harmonics as quantum modes
#
# `quantum_rabbitt_sidebands` takes the two harmonic modes as a two-mode Gaussian state
# (`MultimodeGaussianState`, quadratures with vacuum variance 1/2). It returns the normalized trace
# $1 + C\cos(2\omega\tau - \varphi)$, the contrast $C$, the complex $g^{(1)}$ and the two-path factor of the
# intensities (`"intensity_balance"`), with $C = |g^{(1)}|$ times that factor. The four pairs below have equal
# intensities, so their contrast is $|g^{(1)}|$:
#
# - **coherent** harmonics with amplitudes $2$ and $2e^{0.4i}$: $|g^{(1)}| = 1$ and $\arg g^{(1)} = 0.4$ rad, the
#   classical case with $\Delta\varphi_{\rm XUV} = 0.4$;
# - the same with **thermal noise** of $\bar n_{\rm th} = 1$ photon added to each mode independently:
#   $|g^{(1)}| = |\alpha|^2/(|\alpha|^2 + \bar n_{\rm th}) = 0.8$;
# - two **independent thermal** modes: no first-order coherence, no sideband oscillation;
# - **two-mode squeezed vacuum**: the photon numbers of the two modes are perfectly correlated, but
#   $\langle a_q^\dagger a_{q+2}\rangle = 0$, so again no oscillation. Intensity correlations do not make RABBITT
#   fringes; first-order coherence does.

# %%
from ultrafastq.atto_interferometry import quantum_rabbitt_sidebands
from ultrafastq.gaussian_multimode import MultimodeGaussianState

alpha = np.array([2.0, 2.0 * np.exp(0.4j)])
states = {
    "coherent": MultimodeGaussianState.vacuum(2).displace(alpha),
    "coherent + thermal (n_th = 1)": MultimodeGaussianState(np.zeros(4), 1.5 * np.eye(4)).displace(alpha),
    "independent thermal (n = 4)": MultimodeGaussianState(np.zeros(4), 4.5 * np.eye(4)),
    "two-mode squeezed vacuum (r = 1)": MultimodeGaussianState.two_mode_squeezed(1.0),
}
res = {}
for name, st in states.items():
    res[name] = quantum_rabbitt_sidebands(delays, W, st, atomic_phase=0.17)
    g1 = res[name]["g1_cross"]
    print(f"{name:34s} n = {np.round(st.mean_photon_numbers(), 3)}  |g1| = {abs(g1):.4f}  contrast = {res[name]['contrast']:.4f}"
          + (f"  phase = {res[name]['extracted_phase']:.4f} rad" if abs(g1) > 1e-9 else ""))

fig, ax = plt.subplots()
for name, r in res.items():
    ax.plot(delays * AU_AS / 1000, r["signal"], label=name)
ax.set(xlabel="XUV-IR delay (fs)", ylabel="sideband signal (normalized)", ylim=(-0.05, 2.75),
       title="Quantized-field RABBITT, sideband between harmonics q and q+2")
ax.legend(fontsize=8, ncol=2, loc="upper center")
fig.tight_layout()

# %% [markdown]
# The coherent pair returns the classical pipeline's phase exactly (0.17 + 0.40 rad). The contrast is linear in
# $|g^{(1)}|$: the cell below adds thermal noise of growing size to the coherent pair and compares the contrast with
# the closed form. A classical visibility factor, such as the IR phase noise of section 1 (here the argument
# `envelope_sigma`), multiplies it. So does an imbalance of the two harmonics: coherent harmonics of amplitudes 1 and
# 3 keep $|g^{(1)}| = 1$ and show the classical two-path contrast $2\cdot3/(1 + 9) = 0.6$, which the classical
# pipeline gives with `amplitude_ratio=3`.

# %%
n_th = np.linspace(0.0, 12.0, 13)
contrast = np.array([quantum_rabbitt_sidebands(delays, W, MultimodeGaussianState(np.zeros(4), (n + 0.5) * np.eye(4))
                                               .displace(alpha))["contrast"] for n in n_th])
law = 4.0 / (4.0 + n_th)
noisy = np.array([quantum_rabbitt_sidebands(delays, W, MultimodeGaussianState(np.zeros(4), (n + 0.5) * np.eye(4))
                                            .displace(alpha), envelope_sigma=0.4)["contrast"] for n in n_th])
fig, ax = plt.subplots()
ax.plot(law, contrast, "o", label="quantum_rabbitt_sidebands")
ax.plot(law, noisy, "s", label="with IR phase noise 0.4 rad")
ax.plot([0, 1], [0, 1], "k:", label="$C = |g^{(1)}|$")
ax.plot([0, 1], [0, np.exp(-2 * 0.4**2)], "k--", lw=0.8, label="$C = e^{-2\\sigma^2}|g^{(1)}|$")
ax.set(xlabel="$|g^{(1)}| = |\\alpha|^2/(|\\alpha|^2 + \\bar n_{th})$", ylabel="sideband contrast",
       title="Contrast against the harmonics' cross-coherence")
ax.legend(fontsize=8)
fig.tight_layout()
print(f"largest deviation from the law: {np.max(np.abs(contrast - law)):.1e}")
unequal = quantum_rabbitt_sidebands(delays, W, MultimodeGaussianState.vacuum(2).displace([1.0, 3.0]))
unequal_classical = rabbitt_sidebands(delays, W, amplitude_ratio=3.0)["visibility"]
print(f"coherent harmonics of amplitudes 1 and 3: |g1| = {abs(unequal['g1_cross']):.4f}, contrast {unequal['contrast']:.4f} "
      f"(two-path factor {unequal['intensity_balance']:.4f}; classical pipeline {unequal_classical:.4f})")

# %% [markdown]
# ## 3. Classical jitter or quantum decoherence?
#
# A reduced contrast alone does not say why it is reduced. Classical noise of the IR probe multiplies every
# sideband's contrast by a factor (`measure.rabbitt_classical_contrast`). A delay jitter $\sigma_\tau$ gives
# $e^{-(2\omega)^2\sigma_\tau^2/2}$, a CEP jitter $\sigma_\varphi$ gives $e^{-2\sigma_\varphi^2}$, and an intensity
# jitter acts through the intensity dependence of the phase. All sidebands oscillate at $2\omega$, so delay and CEP
# jitter give every sideband the same factor. A loss of coherence between the harmonics instead depends on the pair.

# %%
from ultrafastq.measure import rabbitt_classical_contrast, rabbitt_contrast_discrimination

for sig_as in (50.0, 100.0, 200.0):
    f = rabbitt_classical_contrast(W, delay_jitter=sig_as / AU_AS, cep_jitter=0.1)
    print(f"delay jitter {sig_as:4.0f} as and CEP jitter 0.1 rad: factors delay {f['factor_delay']:.3f}, "
          f"CEP {f['factor_cep']:.3f}, total {f['total_factor']:.3f}")

# %% [markdown]
# Five harmonics H13-H21 with thermal noise that grows towards the cutoff make a comb whose cross-coherence falls
# from pair to pair. The noise also makes the intensities of neighbours unequal, so each sideband's contrast lies a
# little below its $|g^{(1)}|$, by the two-path factor. `rabbitt_contrast_discrimination` fits the best single delay
# jitter to a set of observed contrasts and compares its residual with that of the quantum prediction. Two data sets
# are tested: contrasts that follow the comb's prediction, and contrasts that are the same at every sideband, as a
# 150 as jitter makes them.

# %%
n_noise = np.array([0.2, 0.5, 1.5, 3.0, 6.0])            # thermal photons per harmonic, H13 ... H21
comb = MultimodeGaussianState(np.zeros(10), np.diag(np.repeat(n_noise + 0.5, 2))).displace(np.full(5, 2.0))
pairs = {14 + 2 * k: quantum_rabbitt_sidebands(delays, W, comb, mode_pair=(k, k + 1)) for k in range(4)}
g1_comb = {sb: r["g1_cross"] for sb, r in pairs.items()}
contrast_comb = {sb: r["contrast"] for sb, r in pairs.items()}
for sb, r in pairs.items():
    print(f"sideband {sb}: |g1| = {abs(r['g1_cross']):.3f}, two-path factor {r['intensity_balance']:.3f}, contrast {r['contrast']:.3f}")

quantum_data = dict(contrast_comb)
jitter = rabbitt_classical_contrast(W, delay_jitter=150.0 / AU_AS)["total_factor"]
jitter_data = {sb: jitter for sb in g1_comb}
verdicts = {}
for label, data in (("pair-dependent contrasts", quantum_data), ("uniform contrasts (150 as jitter)", jitter_data)):
    d = rabbitt_contrast_discrimination(data, contrast_comb, W)
    verdicts[label] = d
    print(f"{label:33s}: best delay jitter {d['best_delay_jitter'] * AU_AS:5.1f} as, residuals classical "
          f"{d['classical_residual']:.2e} / quantum {d['quantum_residual']:.2e} -> classical preferred: {d['classical_preferred']}")

# %% [markdown]
# The model behind the contrast law is a preprint, and the library's provenance registry says so:

# %%
from ultrafastq.provenance import PREPRINTS

ref = PREPRINTS["2606.13447"]
print(f"{ref['authors']}, '{ref['title']}' (arXiv:2606.13447, {ref['year']}): status {ref['status']}")

# %% [markdown]
# ## Checks
#
# The classical pipeline returns the input phase and the $e^{-2\sigma^2}$ visibility law (within the Monte-Carlo
# spread of 2000 shots). The quantized model reproduces the classical phase for coherent harmonics, the mixing law
# $|g^{(1)}| = |\alpha|^2/(|\alpha|^2 + \bar n_{\rm th})$, zero contrast for thermal and two-mode-squeezed pairs,
# and the classical factor $e^{-2\sigma^2}$ on top. Unequal coherent harmonics show the classical two-path contrast,
# and each sideband of the noisy comb a contrast below its $|g^{(1)}|$. The discrimination prefers the classical
# jitter for uniform contrasts and the quantum prediction for the pair-dependent ones.

# %%
assert abs(coh_probe["extracted_phase"] - 0.57) < 1e-9 and abs(coh_probe["visibility"] - 1) < 1e-9
assert np.all(np.abs(vis - np.exp(-2 * sigmas**2)) < 0.02)
c = res["coherent"]
assert abs(c["contrast"] - 1) < 1e-12 and abs(c["extracted_phase"] - coh_probe["extracted_phase"]) < 1e-9
assert abs(res["coherent + thermal (n_th = 1)"]["contrast"] - 0.8) < 1e-12
assert res["independent thermal (n = 4)"]["contrast"] < 1e-12
assert res["two-mode squeezed vacuum (r = 1)"]["contrast"] < 1e-12
assert np.max(np.abs(contrast - law)) < 1e-12
assert np.max(np.abs(noisy - np.exp(-2 * 0.4**2) * law)) < 1e-12
assert abs(rabbitt_classical_contrast(W, delay_jitter=20 / AU_AS)["factor_delay"] - np.exp(-0.5 * (2 * W * 20 / AU_AS) ** 2)) < 1e-12
assert abs(abs(unequal["g1_cross"]) - 1) < 1e-12 and abs(unequal["contrast"] - 0.6) < 1e-12
assert abs(unequal_classical - 0.6) < 1e-9
assert all(abs(g1_comb[s]) > abs(g1_comb[s + 2]) for s in (14, 16, 18))
assert all(contrast_comb[s] < abs(g1_comb[s]) for s in contrast_comb)
assert not verdicts["pair-dependent contrasts"]["classical_preferred"]
assert verdicts["uniform contrasts (150 as jitter)"]["classical_preferred"]
assert ref["status"] == "preprint"
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Classical RABBITT returns $\Delta\varphi_{\rm at} + \Delta\varphi_{\rm XUV}$; IR phase noise lowers the
#   visibility as $e^{-2\sigma^2}$.
# - With quantized harmonics of equal intensity the contrast is $|g^{(1)}_{q,q+2}|$, with unequal ones
#   $|g^{(1)}|$ times the two-path factor $2\sqrt{\bar n_q\bar n_{q+2}}/(\bar n_q + \bar n_{q+2})$, and the phase
#   gains $\arg g^{(1)}$: RABBITT is a meter of the first-order coherence between neighbouring harmonics, blind to
#   their intensity correlations.
# - Delay and CEP jitter lower every sideband alike; a contrast that changes from pair to pair points to the
#   harmonics' coherence.
# - Next: quantize the IR dressing field instead ([3.3](03_quantum_dressing_rabbitt.ipynb)).
# - Related: the photon statistics and coherence of the harmonics, [chapter 2](../02_quantum_hhg/README.md);
#   detection and inference in general, [chapter 7](../07_detection_inference_evidence/README.md).
