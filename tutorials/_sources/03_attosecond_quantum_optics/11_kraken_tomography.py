# %% [markdown]
# An attosecond pulse that ionizes argon can leave the ion in either of two spin-orbit states, Ar$^+$ $^2P_{3/2}$ or
# $^2P_{1/2}$, 177 meV apart. The photoelectron carries this difference in its energy, so it is entangled with the
# ion. Measured alone, it is in a mixed state, described by the reduced density matrix
#
# $$\rho(\varepsilon,\varepsilon') = \sum_k w_k\,a_k(\varepsilon)\,a_k^*(\varepsilon'),$$
#
# a sum over the ionic channels $k$ with weights $w_k$ and spectral amplitudes $a_k$. Its purity
# $\mathrm{Tr}\rho^2$ measures the entanglement. KRAKEN (Laurell et al., *Measuring the quantum state of
# photoelectrons*, Nat. Photon. 19, 352 (2025)) reconstructs $\rho$. A bichromatic infrared probe with components
# split by $\delta\omega$ couples each pair of energies $(\varepsilon, \varepsilon + \delta\omega)$ into a common
# sideband. The sideband oscillates with the XUV-probe delay at frequency $\delta\omega$, with the amplitude and phase
# of the coherence $\rho(\varepsilon, \varepsilon + \delta\omega)$. Scanning $\delta\omega$ maps $\rho$ one
# subdiagonal at a time. For argon at 30 eV the experiment found a purity of $0.65 \pm 0.02$ (RRPAE theory 0.61), and
# for helium, with a single channel, $0.94 \pm 0.06$.
#
# **You will learn**
# - the two-channel density matrix of argon and how its purity depends on the XUV bandwidth;
# - the ion's reduced state and the entanglement entropy;
# - the KRAKEN forward model, its inversion, and how many probe splittings a state needs;
# - a realistic reconstruction with spectrometer resolution and shot noise, and the single-scan rainbow variant.
#
# Library modules used: `ultrafastq.measure` (`tomography`, `kraken_noise`, `rainbow_kraken`), `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

SPLIT = 0.1775            # Ar+ 2P3/2 - 2P1/2 (eV)
P32 = 2.0 / 3.0           # statistical branching to 2P3/2

# %% [markdown]
# The measurement as `viz.setup` draws it: the XUV pulse ionizes argon, leaving the ion in one of its two spin-orbit
# states 177.5 meV apart, while the bichromatic infrared probe, its two components split by $\delta\omega$, couples
# pairs of photoelectron energies into common sidebands that the electron spectrometer reads. The atom and the probe
# are modelled by `kraken_signal`, the two channels of the XUV's photoelectron by `spin_orbit_channels`.

# %%
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer

xuv = viz.modelled("XUV pulse", by="ultrafastq.measure.spin_orbit_channels", glyph="attosecond_pulse",
                   gives=("harmonic",), rms_width="72 meV")
probe = viz.modelled("IR pair", by="ultrafastq.measure.kraken_signal", glyph="two_colour_pulse", gives=("driver",),
                     splitting="δω")
argon = viz.modelled("argon", by="ultrafastq.measure.kraken_signal", glyph="atom", takes=("harmonic", "driver"),
                     gives=("electron",), spin_orbit="177.5 meV")
viz.setup((xuv, probe), argon, ElectronSpectrometer())

# %% [markdown]
# ## 1. The density matrix of an argon photoelectron
#
# `spin_orbit_channels` builds $\rho$ from two Gaussian wave packets, one per ionic channel, shifted by the spin-orbit
# splitting. Their spectral width is that of the XUV pulse (rms width $s$ of the intensity), and the weights follow
# the statistical branching 2:1. The library's spin-orbit TDCIS of argon's 3p shell gives a branching within 2 % of
# 2 at 28-32 eV (validation record `argon_kraken`). Energies are in eV relative to the line centre. `purity`,
# `vn_entropy` (bits) and `coherence_length` (the rms width of $|\rho|$ across the diagonal) are the diagnostics.

# %%
from ultrafastq.measure import coherence_length, purity, spin_orbit_channels, vn_entropy

E = np.linspace(-0.6, 0.6, 121)                     # 10 meV grid
dE = E[1] - E[0]
widths = {"narrow (s = 30 meV)": 0.03, "measured case (s = 72 meV)": 0.0718, "broad (s = 150 meV)": 0.15}
rhos = {name: spin_orbit_channels(E, 0.0, s, SPLIT, branching=P32) for name, s in widths.items()}
for name, rho in rhos.items():
    print(f"{name:27s}: purity {purity(rho, E):.4f}, entropy {vn_entropy(rho, E):.4f} bits, "
          f"coherence length {1000 * coherence_length(rho, E):.0f} meV, trace {np.trace(rho).real * dE:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
for ax, (name, rho) in zip(axes, rhos.items()):
    ax.pcolormesh(E, E, np.abs(rho), shading="auto", cmap="viridis")
    ax.set(xlabel="$\\varepsilon$ (eV)", title=f"{name}\npurity {purity(rho, E):.2f}")
    ax.set_aspect("equal")
axes[0].set_ylabel("$\\varepsilon'$ (eV)")
fig.tight_layout()

# %% [markdown]
# A narrow bandwidth resolves the two replicas: the electron's energy reveals the ion's state, and the purity falls
# to $w_{3/2}^2 + w_{1/2}^2 = 5/9$. A broad bandwidth makes them overlap, and the electron stays nearly pure. In
# between, with Gaussian amplitudes of rms width $s$, the overlap of the two channels is
# $O = e^{-\Delta^2/8s^2}$ and the purity is $w_{3/2}^2 + w_{1/2}^2 + 2w_{3/2}w_{1/2}O^2$. The measured 0.65 needs an
# XUV width of about 170 meV FWHM.
#
# `ion_electron_state` treats the pair as a pure joint state $\sum_c\sqrt{w_c}|c\rangle_{\rm ion}|\psi_c\rangle$. It
# returns the ion's reduced state, whose coherence is the channel overlap, and the entanglement entropy in nats, the
# same as the electron's entropy.

# %%
from scipy.optimize import brentq

from ultrafastq.measure import gaussian_wavepacket, ion_electron_state

closed = lambda s: P32**2 + (1 - P32) ** 2 + 2 * P32 * (1 - P32) * np.exp(-SPLIT**2 / (4 * s**2))   # noqa: E731
s_grid = np.linspace(0.02, 0.4, 60)
E_wide = np.linspace(-2.5, 2.5, 501)                # a wider grid holds the broadest wave packets
lib = [purity(spin_orbit_channels(E_wide, 0.0, s, SPLIT, branching=P32), E_wide) for s in s_grid]
s_065 = brentq(lambda s: closed(s) - 0.65, 0.02, 0.4)
fwhm = 2 * np.sqrt(2 * np.log(2))
print(f"purity 0.65 at s = {1000 * s_065:.1f} meV, an XUV intensity FWHM of {1000 * fwhm * s_065:.0f} meV")

fig, ax = plt.subplots()
ax.plot(fwhm * s_grid * 1000, lib, "o", ms=3, label="spin_orbit_channels")
ax.plot(fwhm * s_grid * 1000, closed(s_grid), "k:", label="two-channel closed form")
ax.axhline(0.65, color="C3", lw=0.8, label="Laurell et al.: 0.65 +- 0.02")
ax.axhline(5 / 9, color="k", lw=0.5, ls="--", label="resolved channels: 5/9")
ax.set(xlabel="XUV bandwidth, intensity FWHM (meV)", ylabel="photoelectron purity", title="Argon: purity against the XUV bandwidth")
ax.legend(fontsize=8)
fig.tight_layout()

s_meas = 0.0718
joint = ion_electron_state(E, [gaussian_wavepacket(E, SPLIT / 2, s_meas), gaussian_wavepacket(E, -SPLIT / 2, s_meas)], [P32, 1 - P32])
print("ion density matrix:\n", np.round(joint["rho_ion"].real, 4))
print(f"channel overlap {joint['channel_overlaps'][0, 1].real:.4f} (closed form {np.exp(-SPLIT**2 / (8 * s_meas**2)):.4f}); "
      f"entanglement entropy {joint['entanglement_entropy']:.4f} nats = {joint['entanglement_entropy'] / np.log(2):.4f} bits")

# %% [markdown]
# ## 2. The KRAKEN measurement and its inversion
#
# `kraken_signal` is the forward model at one probe splitting $\delta\omega$:
# $S(\varepsilon,\tau) = \rho(\varepsilon,\varepsilon) + \rho(\varepsilon',\varepsilon') + 2|\rho(\varepsilon,\varepsilon')|\cos(\delta\omega\,\tau + \arg\rho)$
# with $\varepsilon' = \varepsilon + \delta\omega$. Delays are in units of $\hbar/\mathrm{eV}$ (0.658 fs), and 64
# delays span one period of the smallest splitting. `kraken_reconstruct` fits each sideband trace with the regressors
# $[1, \cos\delta\omega\tau, \sin\delta\omega\tau]$ and fills one subdiagonal per splitting. Subdiagonals that are not
# probed stay zero, so the splittings must cover the coherence of the state. Here the coherences reach about
# 0.5 eV across the diagonal.

# %%
from ultrafastq.measure import fidelity, kraken_reconstruct, kraken_signal

rho = rhos["measured case (s = 72 meV)"]
delays = np.linspace(0, 2 * np.pi / dE, 64)
S8 = kraken_signal(rho, E, 8 * dE, delays)
fig, ax = plt.subplots()
im = ax.pcolormesh(delays * 0.6582, E[:-8], S8, shading="auto", cmap="magma")
ax.set(xlabel="XUV-probe delay (fs)", ylabel="base energy $\\varepsilon$ (eV)", title="Sideband traces at $\\delta\\omega$ = 80 meV")
fig.colorbar(im, ax=ax, label="signal")
fig.tight_layout()

all_dw = [k * dE for k in range(1, 61)]
signals = [kraken_signal(rho, E, dw, delays) for dw in all_dw]
diag = np.real(np.diag(rho))
coverage = {}
for k in (10, 20, 40, 60):
    rec = kraken_reconstruct(E, all_dw[:k], signals[:k], delays, diagonal=diag)
    coverage[k] = (purity(rec, E), fidelity(rec * dE, rho * dE))
    print(f"splittings up to {1000 * k * dE:3.0f} meV ({k:2d} subdiagonals): purity {coverage[k][0]:.4f} (true {purity(rho, E):.4f}), "
          f"fidelity {coverage[k][1]:.4f}")

# %% [markdown]
# ## 3. A realistic measurement
#
# `kraken_measurement` adds what a spectrometer does. It blurs each trace along the energy axis with the instrument
# resolution and replaces the signal by Poisson counts, so that every delay bin holds a given number of electrons.
# `kraken_invert` fits all subdiagonals at once: a Tikhonov-regularized least-squares fit, projected onto the
# physical density matrices, then a maximum-likelihood refinement with positivity. A parametric bootstrap of the noise
# gives the errors of the purity and the entropy. The full linear model has one parameter per diagonal element and
# two per coherence, so the cell uses a coarser 45 meV grid with 21 points and probes all 20 subdiagonals, with a
# resolution of 10 meV. It compares two campaigns, with 20 000 and 200 000 electrons per delay bin.
#
# The purity is quadratic in $\rho$, and its estimate after the positivity constraint is biased low by the noise,
# by more than the bootstrap spread `purity_se`. The same bootstrap estimates that bias. `purity_bias` is the mean of
# the bootstrap purities minus the estimate, and `purity_bias_corrected` removes it (likewise for the entropy). The
# correction needs about ten bootstrap samples or more; the cell uses 12.

# %%
from ultrafastq.measure import kraken_invert, kraken_measurement

Ec = np.linspace(-0.45, 0.45, 21)
dEc = Ec[1] - Ec[0]
rho_c = spin_orbit_channels(Ec, 0.0, s_meas, SPLIT, branching=P32) * dEc       # unit-trace matrix on the coarse grid
inv = {}
for n_e in (20000, 200000):
    meas = kraken_measurement(rho_c, Ec, [k * dEc for k in range(1, 21)], np.linspace(0, 2 * np.pi / dEc, 24),
                              resolution_sigma=0.010, n_shots=n_e, rng=np.random.default_rng(0))
    meas["rho_true"] = rho_c
    inv[n_e] = kraken_invert(meas, n_boot=12, rng=np.random.default_rng(1))
    r = inv[n_e]
    print(f"{n_e:6d} electrons per delay bin ({r['n_parameters']} parameters, residual {r['relative_residual']:.3f}, "
          f"fidelity {r['fidelity']:.4f}):")
    print(f"    purity {r['purity']:.4f} +- {r['purity_se']:.4f}, bias {r['purity_bias']:+.4f}, bias-corrected "
          f"{r['purity_bias_corrected']:.4f} (true {r['true_purity']:.4f}); entropy {r['entropy']:.3f}, bias-corrected "
          f"{r['entropy_bias_corrected']:.3f} nats")

# %% [markdown]
# ## 4. Rainbow KRAKEN: every splitting in one scan
#
# The single-scan variant uses a broadband probe whose spectral components address all the splittings at once; each
# subdiagonal appears at its own final sideband energy. `rainbow_kraken_signal` and `rainbow_kraken_reconstruct`
# multiplex and demultiplex those traces and reuse the reconstruction above. As in the multi-scan protocol, the
# fidelity grows with the number of subdiagonals resolved, and passes the 0.98 that the single-scan experiment reported
# once they cover the state's coherence.

# %%
from ultrafastq.measure import rainbow_kraken_reconstruct, rainbow_kraken_signal

rainbow = {}
for k in (20, 40, 60):
    dws = all_dw[:k]
    rec = rainbow_kraken_reconstruct(E, dws, rainbow_kraken_signal(rho, E, dws, delays), delays, diagonal=diag)
    rainbow[k] = fidelity(rec, rho)
    print(f"rainbow scan resolving {k} subdiagonals: fidelity {rainbow[k]:.4f}")

# %% [markdown]
# ## Checks
#
# The purity limits (5/9 for resolved channels, approaching 1 for overlapping ones) and the closed form, the ion's state
# and entropy against the electron's, an exact reconstruction once the splittings cover the coherence (and a purity
# underestimated when they do not), the realistic inversion with a fidelity above 0.97, a raw purity biased low, and
# a bias-corrected purity closer to the truth (within 0.015 at 20 000 electrons per bin and 0.008 at 200 000), and
# the rainbow fidelity of the single-scan record.

# %%
assert abs(purity(rhos["narrow (s = 30 meV)"], E) - 5 / 9) < 0.01 and purity(rhos["broad (s = 150 meV)"], E) > 0.85
assert np.max(np.abs(np.array(lib) - closed(s_grid))) < 1e-3
assert abs(1000 * fwhm * s_065 - 170) < 5
assert np.allclose(joint["ion_populations"], [P32, 1 - P32]) and abs(joint["rho_ion"][0, 1].real - np.sqrt(P32 * (1 - P32))
                                                                     * np.exp(-SPLIT**2 / (8 * s_meas**2))) < 1e-6
assert abs(joint["entanglement_entropy"] / np.log(2) - vn_entropy(rho, E)) < 1e-3
assert abs(coverage[60][0] - purity(rho, E)) < 1e-6 and coverage[60][1] > 0.999
assert coverage[10][0] < coverage[20][0] < coverage[40][0]
assert all(r["fidelity"] > 0.97 for r in inv.values())
assert inv[20000]["purity"] < inv[200000]["purity"] < inv[200000]["true_purity"]
for n_e, tol in ((20000, 0.015), (200000, 0.008)):
    r = inv[n_e]
    assert r["purity_bias"] < 0 and abs(r["purity_bias_corrected"] - r["true_purity"]) < tol
    assert abs(r["purity_bias_corrected"] - r["true_purity"]) < abs(r["purity"] - r["true_purity"])
assert rainbow[20] < rainbow[40] < rainbow[60] and rainbow[60] >= 0.98
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - An argon photoelectron entangled with the spin-orbit state of its ion has a purity between 5/9 and 1, set by the
#   XUV bandwidth against the 177 meV splitting; the measured 0.65 corresponds to about 170 meV of bandwidth.
# - KRAKEN reads $\rho$ one subdiagonal per probe splitting; the splittings must cover the coherence, or the purity
#   comes out too low.
# - With resolution and shot noise, the constrained maximum-likelihood inversion returns the state with a high
#   fidelity; its purity is biased low by the noise beyond the bootstrap spread, and the bootstrap's own estimate of
#   that bias corrects it. The rainbow variant measures every splitting in one scan.
# - Next: what the measured density matrix says about the dynamics of the entanglement
#   ([3.12](12_photoelectron_ion_entanglement.ipynb)).
# - Related: detector models and tomography in general, [chapter 7](../07_detection_inference_evidence/README.md);
#   many-electron dynamics of the ion, [chapter 10](../10_atoms_and_molecules/README.md).
