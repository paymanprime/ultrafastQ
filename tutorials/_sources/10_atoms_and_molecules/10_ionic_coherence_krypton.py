# %% [markdown]
# A few-cycle pulse that ionizes krypton removes a 4p electron and leaves Kr$^+$ in its two fine-structure states,
# $4p^{-1}_{3/2}$ and $4p^{-1}_{1/2}$, 0.666 eV apart. If the removal happens fast compared with $h/\Delta E = 6.2$ fs,
# the ion is left in a *coherent* superposition, and its hole oscillates between the two. Goulielmakis et al.
# (Nature 466, 739 (2010)) watched this with attosecond transient absorption (ATA): a delayed attosecond XUV pulse
# lifts a 3d electron into the 4p hole, and the strengths of the $3d \to 4p^{-1}$ lines beat with the 6.2-fs period.
# The depth of the beat measures the **degree of coherence** of the two ionic states,
#
# $$g = \frac{|\rho_{IJ}|}{\sqrt{\rho_{II}\,\rho_{JJ}}} ,$$
#
# $g = 1$ for a pure superposition and 0 for a mixture; they measured $g = 0.63$. The partial coherence is the
# signature of the photoelectron left entangled with the ion (Santra, Yakovlev, Pfeifer and Loh, Phys. Rev. A 83,
# 033405 (2011)). Krypton has no SAE potential in the library (10.4): here the ion comes from TDCIS with
# spin-orbit-split holes, whose ionic density matrix is exactly the object the experiment probes.
#
# **You will learn**
# - the ATA model of `atto_interferometry.ionic_coherence`: line strengths, the transient absorption spectrum and the
#   retrieval of $g$ from the depths of two beating lines;
# - how to get the ion's density matrix after strong-field ionization from TDCIS (`ion_density_matrix`), and its
#   degree of coherence;
# - what the library's converged runs give against the measured 0.63, and what is still open.
#
# Library modules used: `ultrafastq.atto_interferometry.ionic_coherence`, `ultrafastq.manybody` (`hartree_fock`,
# `tdcis`), `ultrafastq.tdse3d.pulses`, `ultrafastq.benchmarks.runner` (the stored runs), `ultrafastq.viz`.

# %%
import json
import math
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.atto_interferometry.ionic_coherence import (AU_FS, coherence_from_beats, degree_of_coherence,
                                                            ion_beat_period_fs, kr_dipole_setup, line_strengths,
                                                            transient_absorption)
from ultrafastq.manybody import TDCIS, hartree_fock
from ultrafastq.tdse3d import LibraryPulse
from ultrafastq.utils import HARTREE_EV
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The probe: krypton's 3d core and 4p valence holes
#
# `kr_dipole_setup` builds the six spin-orbital valence holes $|4p\,j\,m_j\rangle$, the ten core-excited states
# $|3d\,j\,m_j\rangle^{-1}$, their energies (the measured fine structures of the 4p$^{-1}$ ion, 0.666 eV, and of the
# 3d hole, 1.21 eV) and the dipoles $d_{cI} = \langle\varphi_I|z|\varphi_c\rangle$ from the Hartree-Fock radial
# integral $\langle 4p|r|3d\rangle$ and the angular algebra of the spin orbitals. A probe along $z$ conserves $m_j$,
# so the core state $3d_{3/2}\,(m_j = +1/2)$ connects to both valence holes with $m_j = +1/2$: its two lines share a
# core state and carry the coherence.

# %%
kr = hartree_fock("Kr", r_max=40.0)
setup = kr_dipole_setup(kr)
valence = [h.label for h in setup["valence"]]
core = [h.label for h in setup["core"]]
a, b = valence.index("4p3/2 mj=+1/2"), valence.index("4p1/2 mj=+1/2")
c = core.index("3d3/2 mj=+1/2")
splitting = float(setup["E_valence"][b] - setup["E_valence"][a])
period_fs = ion_beat_period_fs(splitting)
print(f"<4p|r|3d> = {setup['radial']:.4f} bohr; valence holes: {', '.join(valence)}")
print(f"4p fine structure {splitting * HARTREE_EV:.4f} eV: beat period h/dE = {period_fs:.3f} fs")
print(f"dipoles of the shared core state 3d3/2 (mj = +1/2) to the two holes: {setup['dipoles'][c, a]:+.4f}, "
      f"{setup['dipoles'][c, b]:+.4f} bohr")

# %% [markdown]
# The experiment as a setup: the 750-nm pump of §3 ($1.5\times10^{14}$ W/cm², four cycles) ionizes krypton, run by
# TDCIS with the six spin-orbital 4p holes split by 0.666 eV, and a delayed attosecond XUV probe, drawn with the
# function that builds its 3d–4p dipoles, `kr_dipole_setup`, records the transient absorption, drawn with
# `transient_absorption` (the 3d hole's 88-meV width). No view draws the absorption scheme itself.

# %%
viz.setup((LibraryPulse(math.sqrt(1.5e14 / 3.50944758e16), 45.5633525 / 750.0, 4.0),
           viz.modelled("XUV probe, delayed", by="ultrafastq.atto_interferometry.ionic_coherence.kr_dipole_setup",
                        glyph="attosecond_pulse", gives=("harmonic",))),
          TDCIS(kr, [(4, 1)], l_max=3, coupling="full", spin="spin_orbital", splitting={(4, 1): 0.6658 / HARTREE_EV},
                e_cut=3.0, cap=(30.0, 2e-3, 2)),
          viz.modelled("XUV absorption", by="ultrafastq.atto_interferometry.ionic_coherence.transient_absorption",
                       glyph="xuv_spectrometer", takes=("harmonic",), gives=("signal",), width_ev=0.088))

# %% [markdown]
# ## 2. Reading the coherence from the beats
#
# After the pump the ion evolves freely, $\rho_{IJ}(\tau) = \rho_{IJ}\,e^{-i(E_I - E_J)\tau}$. A weak probe sees lines
# at $\omega = E_c - E_J$ with strengths $\mathrm{Re}\sum_I \rho_{IJ}(\tau)\,d_{cI}^*d_{cJ}$ (`line_strengths`). Two
# lines that share a core state oscillate with depths $m_I$ and $m_J$ whose product is $g^2$, whatever the dipoles:
# `coherence_from_beats` fits $A + B\cos\omega\tau + C\sin\omega\tau$ to each line and returns $g = \sqrt{m_I m_J}$.
# Test it on ion states of known coherence (populations 0.6 and 0.4).

# %%
T_beat = 2 * math.pi / splitting
taus = np.linspace(0.0, 2 * T_beat, 801)
retrieval_dev = 0.0
for g_true in (0.0, 0.3, 0.63, 1.0):
    rho = np.zeros((len(valence), len(valence)), complex)
    rho[a, a], rho[b, b] = 0.6, 0.4
    rho[a, b] = g_true * math.sqrt(0.24) * np.exp(0.7j)
    rho[b, a] = np.conj(rho[a, b])
    S = line_strengths(rho, setup["E_valence"], setup["dipoles"], taus)
    found = coherence_from_beats(S[:, c, a], S[:, c, b], taus, splitting)
    retrieval_dev = max(retrieval_dev, abs(found["g"] - g_true), abs(degree_of_coherence(rho, a, b) - g_true))
    print(f"g = {g_true:4.2f}: depths {found['depth_I']:.4f} and {found['depth_J']:.4f}, retrieved g = {found['g']:.6f}")

# %% [markdown]
# The full transient absorption spectrum $\sigma(\omega, \tau)$ (`transient_absorption`, with the measured 88-meV width
# of the 3d hole) for the measured coherence, around the two lines of the $3d_{3/2}$ core state. Its Fourier transform
# along the delay peaks at the fine-structure period.

# %%
rho_meas = np.zeros((len(valence), len(valence)), complex)
rho_meas[a, a], rho_meas[b, b] = 0.6, 0.4
rho_meas[a, b] = rho_meas[b, a] = 0.63 * math.sqrt(0.24)
omega = np.linspace(setup["E_core"][c] - setup["E_valence"][b] - 0.02, setup["E_core"][c] - setup["E_valence"][a] + 0.02, 600)
delays = np.linspace(0.0, 3 * T_beat, 96, endpoint=False)
sigma = transient_absorption(rho_meas, setup["E_valence"], setup["E_core"], setup["dipoles"], omega, delays,
                             gamma=0.088 / HARTREE_EV)
line = sigma[:, int(np.argmin(np.abs(omega - (setup["E_core"][c] - setup["E_valence"][b]))))]
spectrum = np.abs(np.fft.rfft(line - line.mean()))
beat_from_map_fs = 3 * T_beat / int(np.argmax(spectrum)) * AU_FS
print(f"beat of the 3d3/2 <- 4p1/2 line: {beat_from_map_fs:.3f} fs (h/dE = {period_fs:.3f} fs)")

fig, ax = plt.subplots()
im = ax.pcolormesh(omega * HARTREE_EV, delays * AU_FS, sigma, shading="auto", cmap="viridis")
ax.set(xlabel="XUV photon energy (eV)", ylabel="delay (fs)", title=r"Kr$^+$ transient absorption ($g = 0.63$)")
fig.colorbar(im, ax=ax, label=r"$\sigma$ (a.u.)")
fig.tight_layout()

# %% [markdown]
# ## 3. The ion from TDCIS
#
# Krypton at 750 nm and $1.5\times10^{14}$ W/cm² in a four-cycle $\sin^2$ pulse (an intensity FWHM of 3.6 fs, close to
# the experiment's sub-4-fs pulse), TDCIS in the length gauge with the six 4p spin-orbital holes, split by the 0.666-eV fine structure, and
# interchannel coupling. `run` returns the ion's density matrix at the end of the pulse: the part still in the box
# plus the part carried away by the photoelectrons into the absorber, propagated with the ion's own Hamiltonian
# (`ion_density_matrix`). This is a reduced run ($l_{\max} = 3$, a box of 40 bohr, a CAP from 30 bohr, $e_{\rm cut} = 3$
# hartree, steps of 0.4 a.u.; under a minute); the library's runs use $l_{\max}$ 6 and 10 with 50 bohr and steps of
# 0.2 a.u. (17 and 30 minutes). A second run without channel coupling shows how much of the decoherence the
# particle-hole interaction makes.

# %%
EV = HARTREE_EV
pump = LibraryPulse(math.sqrt(1.5e14 / 3.50944758e16), 45.5633525 / 750.0, 4.0)
t_pump = np.linspace(0.0, pump.tau, int(round(pump.tau / 0.4)) + 1)
ions = {}
for coupling in ("full", "none"):
    t0 = time.perf_counter()
    e = TDCIS(kr, [(4, 1)], l_max=3, coupling=coupling, spin="spin_orbital", splitting={(4, 1): 0.6658 / EV},
              e_cut=3.0, cap=(30.0, 2e-3, 2))
    r = e.run(pump, t_pump, observe_every=50)
    rho_ion = np.asarray(r["ion_density_matrix"])
    labels = [h.label for h in e.holes]
    i32, i12 = labels.index("4p3/2 mj=+1/2"), labels.index("4p1/2 mj=+1/2")
    ions[coupling] = {"rho": rho_ion, "labels": labels, "g": degree_of_coherence(rho_ion, i32, i12),
                      "ratio": float(np.real(rho_ion[i12, i12]) / np.real(rho_ion[i32, i32])),
                      "ionization": 1 - r["norm"][-1], "seconds": time.perf_counter() - t0}
    print(f"coupling {coupling:4s}: ionization {ions[coupling]['ionization']:.4f}, g(mj = 1/2) = "
          f"{ions[coupling]['g']:.3f}, populations j=1/2 : j=3/2 = {ions[coupling]['ratio']:.3f} "
          f"({ions[coupling]['seconds']:.0f} s)")

# %% [markdown]
# The holes and channels of the coupled run as the `tdcis_channels` view draws it: the $4p_{3/2}^{-1}$ and
# $4p_{1/2}^{-1}$ holes 0.666 eV apart at their Koopmans energies against the measured thresholds, and the particle
# waves of each channel up to $l = 3$.

# %%
viz.mechanism(TDCIS(kr, [(4, 1)], l_max=3, coupling="full", spin="spin_orbital",
                    splitting={(4, 1): 0.6658 / HARTREE_EV}, e_cut=3.0, cap=(30.0, 2e-3, 2)), "tdcis_channels")

# %% [markdown]
# The probe model on the TDCIS ion: reorder its holes to the setup's, compute the two lines over two beat periods and
# retrieve $g$ from their depths. The retrieval returns the ion's own coherence (an identity of the model), which is
# the step the experiment relies on.

# %%
full = ions["full"]
perm = [full["labels"].index(lab) for lab in valence]
rho_v = full["rho"][np.ix_(perm, perm)]
S_tdcis = line_strengths(rho_v, setup["E_valence"], setup["dipoles"], taus)
retrieved = coherence_from_beats(S_tdcis[:, c, a], S_tdcis[:, c, b], taus, splitting)
print(f"g retrieved from the beats of the TDCIS ion: {retrieved['g']:.4f} (its density matrix: {full['g']:.4f})")

fig, ax = plt.subplots()
for idx, name in ((a, r"$3d_{3/2} \leftarrow 4p_{3/2}^{-1}$"), (b, r"$3d_{3/2} \leftarrow 4p_{1/2}^{-1}$")):
    ax.plot(taus * AU_FS, S_tdcis[:, c, idx] / S_tdcis[:, c, idx].mean(), label=name)
ax.set(xlabel="delay (fs)", ylabel="line strength / mean", title="The two lines of the TDCIS ion beat in antiphase")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. The library's runs against the measurement
#
# The stored runs of the record `ionic_coherence_ata`: with interchannel coupling $g = 0.633$ at $l_{\max} = 6$ and
# $0.637$ at $l_{\max} = 10$, against the measured 0.63; without it $g = 0.72$. What is not converged: the ratio of the
# two fine-structure populations still moves by 16 % between $l_{\max}$ 6 and 10, and neither the energy cut nor the
# focal average of the experiment is included (tasks of the requested long runs). The reduced run above lands within
# a few hundredths of the converged $g$; its populations differ more.

# %%
from ultrafastq.benchmarks.runner import data_path

stored = json.loads(data_path("ultrafastq/benchmarks/data/ionic_coherence_ata.json").read_text())
for key in sorted(stored, key=lambda k: (stored[k]["l_max"], stored[k]["coupling"])):
    s = stored[key]
    print(f"l_max {s['l_max']:2d}, coupling {s['coupling']:4s}: g = {s['g_m_half']:.3f} (retrieved "
          f"{s['retrieval']['g']:.3f}), j=1/2 : j=3/2 = {s['ratio_j12_over_j32']:.3f}, ionization {s['ionization']:.4f}, "
          f"{s['runtime_s'] / 60:.0f} min")
g6, g10 = stored["kr_l6_full"]["g_m_half"], stored["kr_l10_full"]["g_m_half"]
print("measured (Goulielmakis et al. 2010): g = 0.63")

# %% [markdown]
# ## Checks
#
# The retrieval exact for any coherence ($10^{-10}$) and the beat at $h/\Delta E$; the TDCIS ion's retrieval equal
# to its density matrix's $g$; a Hermitian ion density matrix with positive populations; coupling lowering the
# coherence; the stored converged runs within 0.01 of each other and of the measured 0.63; the reduced run within
# 0.05 of them.

# %%
assert retrieval_dev < 1e-10
assert abs(beat_from_map_fs / period_fs - 1) < 1e-6
assert abs(retrieved["g"] - full["g"]) < 1e-4
assert np.max(np.abs(full["rho"] - full["rho"].conj().T)) < 1e-12 and np.all(np.real(np.diag(full["rho"])) > 0)
assert ions["full"]["g"] < ions["none"]["g"]
assert abs(g10 - g6) < 0.01 and abs(g10 - 0.63) < 0.01
assert abs(full["g"] - g10) < 0.05
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The beat of two ATA lines that share a core state measures the coherence of an ion's states, whatever the
#   dipoles; the period is $h/\Delta E$.
# - TDCIS with spin-orbit-split holes gives the ion's density matrix after strong-field ionization; for krypton at
#   750 nm the library's converged coherence, 0.633-0.637, meets the measured 0.63. Interchannel coupling (the
#   photoelectron's interaction with the hole) lowers it from 0.72.
# - The population ratio, the energy cut and the focal average are open (a requested long run).
# - Attosecond interferometry with quantum light: [chapter 3](../03_attosecond_quantum_optics/README.md). Next:
#   correlation beyond singles, TD-CASSCF (10.11).
