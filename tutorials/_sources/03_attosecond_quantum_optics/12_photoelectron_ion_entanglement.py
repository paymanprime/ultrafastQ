# %% [markdown]
# Photoionization splits one quantum system into two: a photoelectron and an ion. Whenever the ion can be left in
# more than one state, and the electron's energy or timing depends on which, the two are entangled. Measured alone,
# the electron is then in a mixed state with a reduced density matrix $\rho(\varepsilon, \varepsilon')$, the object
# that KRAKEN reconstructs ([3.11](11_kraken_tomography.ipynb)). This notebook follows two mechanisms that make
# and tune that entanglement on attosecond to femtosecond time scales.
#
# - **A light-dressed ion.** An intense XUV pulse, tuned to a transition of the ion, keeps driving the ion it has
#   just created (Nandi et al., Sci. Adv. 10, eado0668 (2024), at a seeded free-electron laser; Stenquist and
#   Dahlström, Phys. Rev. Research 7, 013270 (2025)). An electron born at $t_0$ leaves the ion to a Rabi rotation by
#   $\theta(t_0) = \int_{t_0}^\infty\Omega\,dt$, so the joint state is
#   $\int d\varepsilon\,[c_g(\varepsilon)|g\rangle + c_e(\varepsilon)|e\rangle]|\varepsilon\rangle$.
# - **Vibrational channels.** Ionizing H$_2$ leaves H$_2^+$ in a superposition of vibrational levels. Two identical
#   XUV pulses separated by $\tau$ make each channel's spectrum an interference pattern that depends on the level's
#   energy. Tuning $\tau$ against the vibrational period tunes the entanglement (Berkane et al., Phys. Rev. A 111,
#   L041101 (2025)).
#
# **You will learn**
# - how the Autler-Townes doublet and the electron-ion entropy grow with the dressing, up to $\ln 2$;
# - why coincidences with the ion cannot reveal the entanglement for an ordinary pulse, and an odd pulse can;
# - how the delay of two XUV pulses turns the vibronic entanglement on and off, while the spectrum barely changes;
# - that the electron's density matrix alone retrieves the whole time-resolved entanglement dynamics.
#
# Library modules used: `ultrafastq.atto_interferometry.dressed_ion_entanglement`,
# `ultrafastq.atto_interferometry.entangled_photoemission`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The experiment of sections 1-3 as `viz.setup` draws it: a seeded free-electron laser at $1.25\times10^{13}$ W/cm²
# for 50 fs ionizes helium and keeps driving the 1s-2p transition of the He$^+$ it creates, and the photoelectrons
# go to the electron spectrometer. The laser and the dressed ion are modelled by `fermi_entanglement` and
# `channel_amplitudes`.

# %%
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer

fel = viz.modelled("seeded FEL", by="ultrafastq.atto_interferometry.dressed_ion_entanglement.fermi_entanglement",
                   glyph="fel_undulator", gives=("harmonic",), intensity="1.25e13 W/cm²", duration="50 fs")
helium = viz.modelled("helium → He⁺ (1s–2p dressed)",
                      by="ultrafastq.atto_interferometry.dressed_ion_entanglement.channel_amplitudes", glyph="atom",
                      takes=("harmonic",), gives=("electron",))
viz.setup(fel, helium, ElectronSpectrometer())

# %% [markdown]
# ## 1. The Autler-Townes doublet and the entanglement of a dressed ion
#
# `channel_amplitudes` gives $c_g(\varepsilon)$ and $c_e(\varepsilon)$ for a Gaussian ionization amplitude and a
# dressing $\Omega(t) = \Omega_0 e^{-t^2}$ (energies in units of the inverse pulse duration). `ion_state` traces out
# the electron: the ion's density matrix, its purity, and the entanglement entropy (in nats). As the dressing
# strengthens, the total electron spectrum splits into a doublet whose spacing follows the field. The entanglement
# approaches the bound $\ln 2$ of a two-level ion, and the ion is left maximally mixed.

# %%
from ultrafastq.atto_interferometry.dressed_ion_entanglement import (
    channel_amplitudes, channel_distinguishability, doublet_splitting, ion_state)

eps = np.linspace(-25, 25, 1201)
dressed = {}
fig, ax = plt.subplots()
for rabi in (1.0, 4.0, 8.0):
    cg, ce = channel_amplitudes(eps, kind="even", rabi=rabi)
    st = ion_state(eps, cg, ce)
    split = doublet_splitting(eps, cg, ce)
    dressed[rabi] = (cg, ce, st, split)
    total = np.abs(cg) ** 2 + np.abs(ce) ** 2
    ax.plot(eps, total / total.max(), label=f"$\\Omega_0$ = {rabi:.0f}: splitting {split:.2f}, S = {st['entropy']:.3f}")
    print(f"Rabi coupling {rabi:3.0f}: doublet splitting {split:5.2f}, entropy {st['entropy']:.4f} nats ({st['entropy'] / np.log(2):.3f} ln 2), "
          f"ion purity {st['purity']:.4f}, populations {st['p_ground']:.3f} / {st['p_excited']:.3f}")
ax.set(xlim=(-10, 10), xlabel="electron energy from the line centre (1/duration)", ylabel="electron spectrum (normalized)",
       title="Photoelectron spectrum with a dressed ion (even envelope)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. The parity of the pulse
#
# Stenquist and Dahlström point out that for an ordinary, time-symmetric (even) envelope the electron spectra
# recorded in coincidence with the ion in $|g\rangle$ or in $|e\rangle$ look almost alike. A coincidence
# measurement then cannot reveal the entanglement, although it is near $\ln 2$. An antisymmetric (odd) envelope of
# zero area makes the two channels distinct. `channel_distinguishability` is the total-variation distance between the
# two normalized channel spectra.

# %%
from ultrafastq.atto_interferometry.dressed_ion_entanglement import envelope_area

parity = {}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
for ax, kind in zip(axes, ("even", "odd")):
    cg, ce = channel_amplitudes(eps, kind=kind, rabi=8.0)
    parity[kind] = (channel_distinguishability(cg, ce), ion_state(eps, cg, ce)["entropy"])
    ax.plot(eps, np.abs(cg) ** 2 / np.sum(np.abs(cg) ** 2), label="ion in $|g\\rangle$")
    ax.plot(eps, np.abs(ce) ** 2 / np.sum(np.abs(ce) ** 2), "--", label="ion in $|e\\rangle$")
    ax.set(xlim=(-10, 10), xlabel="electron energy (1/duration)",
           title=f"{kind} envelope: distinguishability {parity[kind][0]:.3f}, S = {parity[kind][1]:.3f}")
    ax.legend(fontsize=8)
axes[0].set_ylabel("channel spectrum (normalized)")
fig.tight_layout()
print(f"pulse areas per unit coupling: even {envelope_area('even'):.4f} (sqrt(pi) = {np.sqrt(np.pi):.4f}), odd {envelope_area('odd'):.1e}")
print(f"odd/even distinguishability: {parity['odd'][0] / parity['even'][0]:.1f}")

# %% [markdown]
# ## 3. The free-electron-laser numbers
#
# For He$^+$ dressed on its 1s-2p transition (dipole 0.372 a.u.) at the effective intensity $1.25\times10^{13}$
# W/cm² of the seeded-FEL experiment, `rabi_physical` gives the Autler-Townes splitting and the Rabi period.
# `fermi_entanglement` applies the model of section 1 to a 50 fs pulse.

# %%
from ultrafastq.atto_interferometry.dressed_ion_entanglement import fermi_entanglement, rabi_physical

rp = rabi_physical(1.25e13)
fe = fermi_entanglement(1.25e13, 50.0)
print(f"He+ 1s-2p at 1.25e13 W/cm^2: field {rp['field_au']:.4f} a.u., splitting {rp['splitting_ev']:.3f} eV, Rabi period {rp['period_fs']:.1f} fs")
print(f"50 fs pulse: dressing Omega_0 tau = {fe['dressing']:.1f}, entanglement {fe['entropy']:.4f} nats = {fe['entropy_over_bound']:.4f} of ln 2")

# %% [markdown]
# ## 4. Vibronic entanglement in H$_2$ ionized by two XUV pulses
#
# `franck_condon_amplitudes` gives the overlaps of the H$_2$ ground vibrational state with the levels of H$_2^+$
# (Morse potentials with the spectroscopic constants); the first spacing, 271 meV, sets a vibrational half-period of
# 7.6 fs. `vibronic_amplitudes` gives each channel's amplitude $A_v(\varepsilon)$ for two identical pulses (54.29 eV,
# 1.60 fs $\sin^2$ envelopes) separated by $\tau$, in first-order perturbation theory with a flat continuum.
# `photoelectron_rdm` builds $\rho(\varepsilon,\varepsilon') = \sum_v A_v^*(\varepsilon)A_v(\varepsilon')$. This is a
# Franck-Condon model, not the reference's two-dimensional TDSE, so its purities are close to the reported ones
# rather than equal.
#
# One pulse leaves the electron nearly pure. A second pulse half a vibrational period later halves the purity. The
# even- and odd-parity channel combs then interleave, and two Schmidt modes of nearly equal weight carry them. The
# total spectrum, which ignores the ion, barely changes.

# %% [markdown]
# The molecular experiment as `viz.setup` draws it: two identical XUV pulses (54.29 eV, 1.60 fs), $\tau$ apart,
# ionize H$_2$, and the photoelectrons go to the electron spectrometer. The pulses and the molecule are modelled by
# `vibronic_amplitudes`, which gives each vibrational channel of H$_2^+$ its amplitude; no view draws the
# Franck-Condon factors, which the cells below print.

# %%
pulses = viz.modelled("two XUV pulses", by="ultrafastq.atto_interferometry.entangled_photoemission.vibronic_amplitudes",
                      glyph="attosecond_pulse", gives=("harmonic",), photon_energy="54.29 eV", duration="1.60 fs",
                      delay="τ")
h2 = viz.modelled("H₂ → H₂⁺(v)", by="ultrafastq.atto_interferometry.entangled_photoemission.vibronic_amplitudes",
                  glyph="molecule", takes=("harmonic",), gives=("electron",))
viz.setup(pulses, h2, ElectronSpectrometer())

# %%
from ultrafastq.atto_interferometry.entangled_photoemission import (
    EV, FS, franck_condon_amplitudes, ion_purity, photoelectron_rdm, purity, schmidt_modes, vibronic_amplitudes)

fc = franck_condon_amplitudes(17)
half = fc["period01_fs"] / 2
print(f"H2+ v=0-1 spacing {fc['gap01_ev'] * 1000:.1f} meV, half vibrational period {half:.3f} fs")
eps_v = np.linspace(26, 52, 420) * EV
cases = {}
for tag, tau in (("one pulse", 0.0), ("two pulses, T/2 apart", half), ("two pulses, T apart", 2 * half)):
    va = vibronic_amplitudes(eps_v, delay_fs=tau)
    rho = photoelectron_rdm(va["amplitudes"], eps_v)
    sm = schmidt_modes(rho, eps_v)
    cases[tag] = {"va": va, "rho": rho, "p": purity(rho), "w": sm["weights"], "sm": sm,
                  "ion_p": ion_purity(va["amplitudes"], eps_v)}
    print(f"{tag:22s}: electron purity {cases[tag]['p']:.4f}, ion purity {cases[tag]['ion_p']:.4f}, "
          f"Schmidt weights {np.round(100 * sm['weights'][:3], 1)} %")
s1 = np.real(np.diag(cases["one pulse"]["rho"]))
s2 = np.real(np.diag(cases["two pulses, T/2 apart"]["rho"]))
corr = float(np.corrcoef(s1 / s1.sum(), s2 / s2.sum())[0, 1])
print(f"correlation of the two total spectra: {corr:.3f}, while the purity falls by x{cases['one pulse']['p'] / cases['two pulses, T/2 apart']['p']:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
axes[0].plot(eps_v / EV, s1 / s1.max(), label="one pulse")
axes[0].plot(eps_v / EV, s2 / s2.max(), label="two pulses, T/2 apart")
axes[0].set(xlabel="electron energy (eV)", ylabel="spectrum (normalized)", title="The spectrum hides the entanglement")
axes[0].legend(fontsize=8)
sm = cases["two pulses, T/2 apart"]["sm"]
for m in range(2):
    axes[1].plot(eps_v / EV, sm["spectra"][m], label=f"Schmidt mode {m + 1}: {100 * sm['weights'][m]:.1f} %")
axes[1].set(xlim=(34, 43), xlabel="electron energy (eV)", ylabel="mode spectrum", title="Two interleaved Schmidt modes (T/2)")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. Complete retrieval of the entanglement dynamics
#
# A measurement blind to the ion, such as KRAKEN, gives only $\rho$. Its Schmidt modes are a valid set of channel
# amplitudes for an unknown basis of the ion, related to the true channels by a unitary. The time-resolved quantities
# of the reference are linear in the amplitudes and summed over the channel index: the time-resolved density matrix,
# the purity $p(t)$, the Schmidt weights and the ionization rate. So they are invariant under that unitary.
# `compare_retrieval` builds them from the true channels and from the Schmidt modes of $\rho$ and returns the
# differences. With a flat continuum the retrieved rate follows the intensity of the two pulses, and the purity drops
# only during the second pulse. `entanglement_speed` finds the fastest decoherence.

# %%
from ultrafastq.atto_interferometry.entangled_photoemission import compare_retrieval, entanglement_speed

t = np.linspace(-4, 14, 520) * FS
cr = compare_retrieval(cases["two pulses, T/2 apart"]["va"]["amplitudes"], eps_v, t, snapshot_times=[7.21 * FS, 7.41 * FS])
print(f"retrieved against true: purity {cr['purity_difference']:.1e}, rate {cr['rate_difference']:.1e}, "
      f"density-matrix snapshots {cr['snapshot_difference']:.1e}")
ret = cr["retrieved"]
es = entanglement_speed(t, ret["purity"], yields=ret["yield"])
mid = float(ret["purity"][int(np.argmin(np.abs(t - 3.8 * FS)))])
print(f"purity between the pulses {mid:.4f} (one-pulse value {cases['one pulse']['p']:.4f}); final {ret['purity'][-1]:.4f}; "
      f"fastest decoherence {es['max_rate'] * FS:.2f} per fs at {es['time'] / FS:.2f} fs")

fig, ax = plt.subplots()
ax.plot(t / FS, ret["purity"], label="purity $p(t)$ (retrieved from $\\rho$)")
ax.plot(t / FS, ret["rate"] / ret["rate"].max(), "--", label="ionization rate (normalized)")
ax.set(xlabel="time (fs)", ylabel="purity / rate", ylim=(0, 1.05), title="Entanglement dynamics retrieved from the electron alone")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The doublet unresolved for weak dressing and splitting about twice as far for twice the field; the entropy rising to
# $\ln 2$ (never above) with a maximally mixed ion; the odd envelope of zero area five times more distinguishable
# than the even one; the FEL case at the reported 20 fs Rabi cycle and full entanglement. The vibronic model: the
# 271 meV spacing, purities 0.95 and 0.48 within 0.02 and Schmidt weights 97.6, 49.4 and 47.9 % within 1.5 points
# (the validation record `berkane2025`), equal electron and ion purities, a spectrum that hides the change, an
# exact retrieval, and the fastest decoherence at 1.07 per fs near 7.40 fs.

# %%
assert dressed[1.0][3] == 0.0 and 1.7 < dressed[8.0][3] / dressed[4.0][3] < 2.3
ent = [dressed[r][2]["entropy"] for r in (1.0, 4.0, 8.0)]
assert ent[0] < ent[1] < ent[2] <= np.log(2) + 1e-9 and abs(ent[2] - np.log(2)) < 0.01
assert abs(dressed[8.0][2]["purity"] - 0.5) < 0.01 and abs(dressed[8.0][2]["p_ground"] - 0.5) < 0.03
assert parity["even"][0] < 0.1 and parity["even"][1] > 0.68 and parity["odd"][0] > 5 * parity["even"][0]
assert abs(envelope_area("even") - np.sqrt(np.pi)) < 1e-6 and abs(envelope_area("odd")) < 1e-9
assert abs(rp["period_fs"] / 20.0 - 1) < 0.2 and 0.15 < rp["splitting_ev"] < 0.25 and fe["entropy_over_bound"] > 0.99
assert abs(fc["gap01_ev"] * 1000 - 271.0) < 2.0 and abs(half - 7.62) < 0.05
assert abs(cases["one pulse"]["p"] - 0.95) < 0.02 and abs(cases["two pulses, T/2 apart"]["p"] - 0.48) < 0.02
w1, w2 = 100 * cases["one pulse"]["w"], 100 * cases["two pulses, T/2 apart"]["w"]
assert abs(w1[0] - 97.6) < 1.5 and abs(w2[0] - 49.4) < 1.5 and abs(w2[1] - 47.9) < 1.5
assert all(abs(c["p"] - c["ion_p"]) < 1e-9 for c in cases.values())
assert corr > 0.9
assert cr["purity_difference"] < 1e-10 and cr["rate_difference"] < 1e-10 and cr["snapshot_difference"] < 1e-10
assert abs(mid - cases["one pulse"]["p"]) < 1e-3 and abs(ret["purity"][-1] - cases["two pulses, T/2 apart"]["p"]) < 1e-3
assert abs(es["max_rate"] * FS - 1.07) < 0.06 and abs(es["time"] / FS - 7.40) < 0.1
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - An ion dressed by the ionizing pulse splits the electron spectrum into an Autler-Townes doublet and entangles the
#   pair up to $\ln 2$; with an even pulse, coincidences with the ion barely see it, with an odd pulse they do.
# - Two XUV pulses half a vibrational period apart halve the purity of an H$_2$ photoelectron while its spectrum
#   hardly changes; two interleaved Schmidt modes carry the entanglement.
# - The electron's density matrix alone, as KRAKEN measures it, retrieves the time-resolved purity, Schmidt weights
#   and rate exactly.
# - Next: the direction showcase of this chapter, the timing jitter of attosecond bursts from a quantum driver
#   ([3.13](13_showcase_attosecond_metrology.ipynb)).
# - Related: ionic coherence in transient absorption and many-electron dynamics,
#   [chapter 10](../10_atoms_and_molecules/README.md).
