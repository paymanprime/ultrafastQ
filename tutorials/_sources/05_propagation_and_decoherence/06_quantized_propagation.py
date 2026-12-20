# %% [markdown]
# A bright quantum driver is not one field but a distribution of them: bright squeezed vacuum (BSV) has a broad
# intensity law, and each shot of it ionizes the gas differently. Rivera-Dean et al. (Nat. Commun. (2026),
# doi:10.1038/s41467-026-75173-8) showed that this makes the driver decohere as it propagates through argon.
# `propagation.propagate_driver_state` follows their picture at the Gaussian-channel level: the driver is sampled by
# intensity nodes $k$ (weights $w_k$), and in every slice of the medium each node
#
# - loses the energy it spends on ionization: a loss channel of transmission $T_k$,
#   $\sigma \to T_k\sigma + (1 - T_k)\tfrac12\mathbb 1$;
# - acquires the plasma phase $\phi_k(z) = -\tfrac12 (4\pi n\,\eta_k/\omega^2)(\omega/c)\,z$ of its own ionization
#   fraction $\eta_k$: a rotation.
#
# Since $\eta_k$ differs from node to node, the phases fan out along the medium, and the state at the exit is a mixture
# of components with different phases. Its coherence factor
# $C(z) = |\sum_k w_k\alpha_k(z)| / \sum_k w_k|\alpha_k(z)|$ and its purity fall with length, and any squeezing of the
# driver turns into phase diffusion. The harmonics generated along the medium inherit the node phases; their build-up,
# and with it the squeezing they take from the driver, is bounded by the phase mismatch and, above the ionization
# threshold of the gas, by absorption.
#
# **You will learn**
# - the channel algebra behind the slice-by-slice integration;
# - how fast coherent, single-mode and four-mode BSV drivers decohere in 0.1 mm of a dense gas;
# - what the medium does to the squeezing of the harmonics of an amplitude-squeezed driver;
# - what the yield side of the same physics looks like (a preprint model), and when the linearized back-action on a
#   driver holds.
#
# Library modules used: `ultrafastq.propagation` (`quantum_medium`, `quantum`), `ultrafastq.dynamics` (`backaction`),
# `ultrafastq.drivers`, `ultrafastq.media`, `ultrafastq.states`, `ultrafastq.results`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.drivers import BSVDriver, CoherentDriver
from ultrafastq.media import GasJet
from ultrafastq.propagation import channel_composition_check, harmonic_nonclassicality_vs_length, propagate_driver_state
from ultrafastq.states import GaussianState
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The run of section 2 as `viz.setup` draws it: single-mode BSV of mean intensity $1.5\times10^{14}$ W/cm$^2$ at 800
# nm into the gas of `GasJet(0.5)`, whose ionization potential, 13.6 eV, is hydrogen's (the record's density of
# $2\times10^{19}$ cm$^{-3}$ sets the plasma phase). The medium's exit carries the decohered driver; this notebook
# detects nothing.

# %%
viz.setup(BSVDriver(1), GasJet(0.5), run={"E0": intensity_wcm2_to_E0_au(1.5e14),
                                        "omega": wavelength_nm_to_omega_au(800.0)})

# %% [markdown]
# ## 1. Slices compose into one channel
#
# A loss followed by a rotation is a Gaussian channel, and a chain of them with transmissions $T_j$ and phases $\phi_j$
# is one channel with transmission $\prod_j T_j$ and phase $\sum_j\phi_j$. This identity is what makes the
# slice-by-slice integration exact for a single node; `channel_composition_check` verifies it on a squeezed state.

# %%
cc = channel_composition_check([0.9, 0.8, 0.95, 0.7], [0.1, -0.2, 0.3, 0.05], GaussianState.squeezed_vacuum(0.5).cov)
print(f"composed slices against one channel: max |difference| = {cc['max_abs_difference']:.1e}")

# %% [markdown]
# ## 2. Three drivers through 0.1 mm of gas
#
# The physical settings of the validation record `riveradean2026`: 800 nm, mean intensity $1.5\times10^{14}$ W/cm², a
# gas of $n = 3\times10^{-6}$ a.u. ($2.0\times10^{19}\ \mathrm{cm^{-3}}$, the ionization potential of
# `media.GasJet(0.5)`, 0.5 hartree = 13.6 eV: hydrogen's, below argon's 15.76 eV; the strong-field approximation with
# ADK depletion), a medium of $1.89\times10^6$ a.u. (0.1 mm), 6-cycle pulses, $2\times10^{12}$ driver photons per
# pulse; here in 12 slices with 8 intensity nodes (the record takes 6 slices and 12 nodes). A coherent driver is a
# single node; BSV with $M$ modes has the Gamma intensity law of $M$ modes, narrower for larger $M$.
#
# The node means are quadratures in units of the mean field; each node's own noise (the vacuum's $\tfrac12$ in
# photon units) enters them through the photon number, as $1/(2\bar n)$, and the purity is the Gaussian purity of
# the mixture's moments in photon units (`n_photons=`; without it the nodes' noise is dropped, as for a macroscopic
# driver, and no purity is defined).

# %%
w = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
n_au, L_au = 3e-6, 1.89e6
print(f"density {n_au / (5.29177e-9) ** 3:.2e} cm^-3, length {L_au * 5.29177e-8:.3f} mm")
kw = dict(n_slices=12, n_samples=8, n_cycles=6, pts_per_cycle=100, n_photons=2e12)
drivers = {"coherent": CoherentDriver(), "BSV, M = 1": BSVDriver(1), "BSV, M = 4": BSVDriver(4)}
hist = {name: propagate_driver_state(d, GasJet(0.5), E0, w, n_au, L_au, **kw)["history"] for name, d in drivers.items()}
print(f"{'driver':>12s} {'coherence':>17s} {'purity':>17s} {'phase spread':>13s} {'transmission':>13s}")
for name, h in hist.items():
    print(f"{name:>12s} {h['coherence'][0]:.3f} -> {h['coherence'][-1]:.3f}   {h['purity'][0]:.2e} -> {h['purity'][-1]:.2e}"
          f" {h['phase_spread'][-1]:10.2f} rad {h['mean_transmission'][-1]:13.4f}")

# %% [markdown]
# The single-mode driver's shots as `intensity_ensemble` draws them: its $\chi^2_1$ law, the eight nodes of the runs
# above with their weights, and each node's single-atom SFA spectrum for $I_p$ = 13.6 eV and six-cycle pulses. The
# badge reads "outside validity": the strongest node lies far above the barrier-suppression intensity of this $I_p$
# (the view's undepleted SFA fails there), and its cutoff, H72, lies beyond the drawn range; the runs above deplete
# the ground state by ADK rates.

# %%
viz.mechanism(name="intensity_ensemble", driver_kind="bsv", n_modes=1.0, mean_E0=E0, omega=w, Ip=0.5, n_cycles=6.0,
              pts_per_cycle=100)

# %%
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
for name, h in hist.items():
    zmm = h["z"] * 5.29177e-8
    axes[0].plot(zmm, h["coherence"], "o-", ms=3, label=name)
    axes[1].plot(zmm, h["purity"], "o-", ms=3, label=name)
    axes[2].plot(zmm, h["phase_spread"], "o-", ms=3, label=name)
axes[0].set(xlabel="z (mm)", ylabel="coherence factor C(z)")
axes[1].set(xlabel="z (mm)", ylabel="Gaussian purity of the node mixture", yscale="log")
axes[2].set(xlabel="z (mm)", ylabel="node phase spread (rad)")
axes[0].legend(fontsize=9)
fig.suptitle("Driver decoherence along the medium (2e19 cm$^{-3}$, Ip = 13.6 eV, 1.5e14 W/cm$^2$)", fontsize=11)
fig.tight_layout()

# %% [markdown]
# The coherent driver loses 2.5 % of its energy but stays pure: one node, one phase. The single-mode BSV driver
# loses most of its coherence within 0.1 mm, because its strong nodes ionize and dephase; the four-mode driver, with
# a narrower intensity law, keeps more. The Gaussian purity of a BSV node mixture is small from the start, about
# $10^{-6}$ at the entrance: at $2\times10^{12}$ photons, shots of different intensities are macroscopically
# distinct amplitudes, so the mixture spreads over many vacuum units before any phase fans out; once the phases fan
# out, after the first slice, the purity falls to $10^{-12}$. The coherence factor, a ratio of amplitudes, does not
# depend on the photon number.
#
# The coherence factor of single-mode BSV passes a minimum near 0.085 mm and rises again. The strongest shots, which
# carry most of the amplitude, ionize the gas almost fully, and their plasma phase keeps growing until it turns back
# towards the phase of the weak shots. This is not an artefact of the eight nodes: doubling them moves the curve by
# a few hundredths.

# %%
fine = propagate_driver_state(BSVDriver(1), GasJet(0.5), E0, w, n_au, L_au, **{**kw, "n_samples": 16})["history"]
print("coherence factor of BSV (M = 1) along z")
print("  8 nodes:", np.round(hist["BSV, M = 1"]["coherence"], 3))
print(" 16 nodes:", np.round(fine["coherence"], 3))

# %% [markdown]
# The same run can come back as a typed result with units and scope (`typed=True`, a `results.PropagationRecord`):

# %%
rec = propagate_driver_state(BSVDriver(1), GasJet(0.5), E0, w, n_au, L_au, typed=True, **kw)
print(type(rec).__name__, "| units:", rec.units)
print("scope:", rec.scope)

# %% [markdown]
# The typed record as `viz.draw` draws a `PropagationRecord`: along the 0.1 mm, the loss of coherence $1 - C$, which
# reaches 0.62 at the exit, the Gaussian purity of the node mixture in photon units of the $2\times10^{12}$-photon
# driver, and its smallest variance in mean-field units (the vacuum's is $1/2\bar n = 2.5\times10^{-13}$). The
# entrance's $1 - C = 0$ has no place on the log axis and is left out. The badge reads "? no validity statement":
# the record states its scope (printed above), not a validity.

# %%
viz.draw(rec)

# %% [markdown]
# ## 3. The harmonics: how long does their squeezing survive?
#
# `harmonic_nonclassicality_vs_length` generates the harmonics along the medium: at $z$ each node emits the
# single-atom harmonic, scaled with its local field, with the phase $\int_0^z\Delta k_q\,dz'$ of the wavevector
# mismatch $\Delta k_q = qk_1 - k_q$. The driver's plasma dispersion enters this phase once, as $q\phi_k(z)$; the rest
# is the neutral dispersion $qk_1\Delta n(1 - \eta_k)$ and the harmonic's own plasma term $r_e\lambda n\eta_k/q$
# (together the budget of `propagation.delta_k_budget`, notebook [5.1](01_phase_matching.ipynb)). The harmonic is
# absorbed over the rest of the medium with the photoionization cross-section of the gas, `gas="Ar"` by default, which
# is zero below the first ionization threshold (15.76 eV for argon). Phase and absorption are integrated exactly within
# each slice. The driver's fluctuations are passed to the harmonics by the linear map of the minimal-noise transfer,
# slice by slice, and add coherently because they come from the same driver fluctuation. The witnesses are computed on
# the node mixture.
#
# The driver is amplitude-squeezed, $D(\alpha)S(r)|0\rangle$ with $r = 1$ and $\alpha = 100$, and the electron-photon
# `coupling` is set to 300 (as in the record) to make the transferred squeezing visible. We compare two harmonics, H3
# (4.65 eV, below argon's threshold) and H15 (23.2 eV, above it), at the record's two densities, $2\times10^{19}$ and
# $6\times10^{20}\ \mathrm{cm^{-3}}$ (the denser medium in 24 slices: its driver changes faster).

# %%
sq = GaussianState.squeezed_vacuum(1.0).displaced(100.0)
harm = {}
for label, dens, n_slices in (("2e19 cm^-3", n_au, 6), ("6e20 cm^-3", 30 * n_au, 24)):
    out = harmonic_nonclassicality_vs_length(CoherentDriver(), GasJet(0.5), E0, w, dens, L_au, orders=(3, 15),
                                             n_slices=n_slices, n_samples=1, driver_state=sq, coupling=300.0, n_cycles=6,
                                             pts_per_cycle=100)
    harm[label] = out
    hd = out["driver"]["history"]
    print(f"{label}: driver transmission {hd['mean_transmission'][-1]:.3f}, ionization fraction "
          f"{hd['ion_nodes'][0, 0]:.3f} -> {hd['ion_nodes'][-1, 0]:.3f}")
    six = slice(n_slices // 6 - 1, None, n_slices // 6)                # the six positions of the first run
    for q in (3, 15):
        r = out[q]
        l_abs_um = r["absorption_length"] * 5.29177e-5
        print(f"   H{q:<2d} L_abs = {'infinite' if np.isinf(l_abs_um) else f'{l_abs_um:.2g} um':>8s}; yield / first sixth "
              f"{np.round(r['yield'][six] / r['yield'][six][0], 2)}")
        print(f"   {'':17s} 1/2 - V_min [{' '.join(f'{v:.1e}' for v in 0.5 - r['min_variance'][six])}]")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.4))
for label, out in harm.items():
    zmm = out["z"] * 5.29177e-8
    for q, style in ((3, "o-"), (15, "s--")):
        ax1.semilogy(zmm, out[q]["yield"] / out[q]["yield"][-1], style, ms=3, label=f"H{q}, {label}")
    ax2.plot(zmm, 0.5 - out[3]["min_variance"], "o-", ms=3, label=f"H3, {label}")
ax1.set(xlabel="z (mm)", ylabel="yield / yield at the exit")
ax2.set(xlabel="z (mm)", ylabel="$1/2 - V_{\\min}$ of H3")
ax1.legend(fontsize=8)
ax2.legend(fontsize=8)
fig.suptitle("Harmonics of an amplitude-squeezed driver along the medium", fontsize=11)
fig.tight_layout()

# %% [markdown]
# The driver of this section as `phase_space` draws it: the amplitude-squeezed state $D(\alpha)S(r)|0\rangle$ of
# $\alpha = 100$ and $r = 1$, an ellipse narrow along $x$ at $x = \sqrt2\,\alpha$, pure, with $10^4$ photons. Its
# check: the Wigner function integrates to one.

# %%
viz.mechanism(sq, "phase_space")

# %% [markdown]
# H3 lies below argon's ionization threshold, where the gas does not photoabsorb. At the lower density it builds up
# almost as $z^2$ (35 times the first slice at the exit; a lossless, phase-matched medium gives 36), and the squeezing
# it takes from the driver grows with it: $\tfrac12 - V_{\min}$ reaches 0.046 at the exit (0.41 dB) at this coupling.
# What bounds such a harmonic is the phase mismatch. At thirty times the density the driver loses more than a quarter
# of its energy to ionization, its ionization fraction falls from 6 % through argon's critical 3.8 % to 1 %, and the
# mismatch changes sign on the way: yield and squeezing oscillate along the medium (Maker fringes), and the exit
# variance, 0.494, is nearer the vacuum's than at the lower density. More gas does not buy more squeezing.
#
# H15 is absorbed within 15 µm at the lower density. Only the last absorption lengths radiate, so its yield saturates
# within a few of them, and the squeezing it carries saturates with it, $4\times10^{-5}$ below the vacuum's
# variance; at thirty times the density ($L_\mathrm{abs}$ = 0.5 µm) its yield follows the driver, which weakens along
# the medium, and the difference is $4\times10^{-8}$. Absorption
# caps the squeezing of a harmonic above the threshold, the phase mismatch that of a harmonic below it; neither returns
# to the vacuum's variance within this medium. Notebook [5.12](12_design_squeezing_survival.ipynb) turns the survival
# of squeezing into a design.
#
# ## 4. The yield side: BSV drivers in thick media (preprint model)
#
# `propagation.bsv_ensemble_propagation` (after Rivera-Dean et al., arXiv:2509.19608, a preprint) averages the
# macroscopic yield of harmonic $q$ over the driver's intensity law: each intensity component ionizes with a steep
# saturation law $\eta(I) = 1 - \exp[-(I/I_s)^m]$ (a compact stand-in for the pulse-integrated ADK exponent, with
# $I_s$ and $m$ as parameters), survives with its neutral fraction, and phase-matches with its own plasma mismatch
# through the Constant formula. The ratio of the coherent to the BSV yield at equal mean intensity is the suppression:
# above one where the BSV tail is punished by ionization, below one where the coherent driver itself over-ionizes and
# the weak shots of BSV still radiate.

# %%
from ultrafastq.propagation import bsv_ensemble_propagation

means = np.linspace(0.4e14, 2.2e14, 19)
sup = np.array([bsv_ensemble_propagation("bsv", I, q=15, medium_length=3e-3)["suppression"] for I in means])
fig, ax = plt.subplots()
ax.semilogy(means / 1e14, sup, "o-", ms=4)
ax.axhline(1.0, color="k", lw=0.8)
ax.set(xlabel="mean intensity ($10^{14}$ W/cm$^2$)", ylabel="coherent / BSV yield",
       title="H15, 3 mm argon jet at 30 mbar (stand-in ionization law)")
fig.tight_layout()
one = bsv_ensemble_propagation("bsv", 1.2e14, q=15, medium_length=3e-3)
print(f"at 1.2e14 W/cm^2: suppression {one['suppression']:.2f}, the integrand peaks at {one['optimal_intensity']:.2e} W/cm^2 "
      f"(below the mean); critical ionization of argon {100 * one['eta_critical']:.2f} %")
print("a coherent driver against itself:", bsv_ensemble_propagation("coherent", 1.2e14, q=15)["suppression"])

# %% [markdown]
# ## 5. The driver's own state: linearized back-action and its domain
#
# For a driver with small intensity fluctuations, the intensity-dependent plasma phase acts on its quantum
# fluctuations as a Kerr-type shear, $\delta p \to \delta p + s\,\delta x$ with $s = 2I\,\partial\phi/\partial I$, and the
# driver leaves the medium squeezed. `dynamics.self_consistent_driver` integrates this mean-field plus
# linearized-fluctuation picture with the shear at the peak intensity, an upper bound;
# `dynamics.temporal_mode_backaction` resolves the ionization within the pulse and projects the shear on the pulse's
# dominant temporal mode. `dynamics.linearization_check` says when the linearization holds: the second-order change of
# the plasma phase must be small against the first-order one for the driver's actual intensity fluctuation,
# $1/\sqrt{\bar n}$ for a coherent pulse of $\bar n$ photons and about one for BSV. For BSV it fails, and the node
# ensemble of section 2 is the treatment to use.

# %%
from ultrafastq.dynamics import linearization_check, self_consistent_driver, temporal_mode_backaction

bound = self_consistent_driver(GasJet(0.5), E0, w, n_au, L_au, n_slices=6, n_cycles=6, pts_per_cycle=100)
tm = temporal_mode_backaction(GasJet(0.5), E0, w, n_au, L_au, n_cycles=6, pts_per_cycle=100)
print(f"peak-shear bound: shear {bound['shear']:+.2f}, plasma phase {bound['phase_plasma']:+.3f} rad, energy lost "
      f"{100 * bound['energy_loss_fraction']:.1f} %, V_min = {bound['driver_min_variance']:.3f} "
      f"({-10 * np.log10(2 * bound['driver_min_variance']):.1f} dB)")
print(f"temporal mode:    shear {tm['shear_effective']:+.2f} (peak {tm['shear_peak']:+.2f}), mode matching "
      f"{tm['mode_matching']:.3f}, V_min = {tm['driver_min_variance']:.3f} ({-10 * np.log10(2 * tm['driver_min_variance']):.1f} dB)")
lin = {"coherent, 2e12 photons": linearization_check(GasJet(0.5), E0, w, n_au, L_au, photons_per_pulse=2e12, n_cycles=6,
                                                     pts_per_cycle=100),
       "BSV (dI/I = 1)": linearization_check(GasJet(0.5), E0, w, n_au, L_au, relative_intensity_fluctuation=1.0, n_cycles=6,
                                             pts_per_cycle=100)}
for name, v in lin.items():
    print(f"{name:24s}: second/first-order phase = {v['ratio_second_to_first']:.2e}, linearization valid: {v['linearization_valid']}")

# %% [markdown]
# ## Checks
#
# The composition identity; the coherent driver pure with transmission below one; BSV losing over 40 % of its
# coherence with a phase spread above 0.5 rad, and four modes decohering less than one (the record's criteria); the
# coherence curve stable when the nodes are doubled; H3 not absorbed, its yield and its squeezing growing along the
# medium at the low density and oscillating at the high one, where less squeezing is left; H15 saturating in yield
# and squeezing; the stand-in yield model above and below one; the temporal-mode shear below the peak bound; the
# linearization valid for the coherent pulse and not for BSV.

# %%
assert cc["max_abs_difference"] < 1e-12
hc, h1, h4 = hist["coherent"], hist["BSV, M = 1"], hist["BSV, M = 4"]
assert abs(hc["purity"][-1] - 1) < 1e-9 and abs(hc["coherence"][-1] - 1) < 1e-9 and hc["mean_transmission"][-1] < 1
assert h1["coherence"][-1] < 0.6 * h1["coherence"][0] and h1["purity"][-1] < h1["purity"][0] and h1["phase_spread"][-1] > 0.5
assert h4["coherence"][-1] > h1["coherence"][-1] and h4["phase_spread"][-1] < h1["phase_spread"][-1]
assert np.allclose(rec.coherence, h1["coherence"])
assert np.max(np.abs(fine["coherence"] - h1["coherence"])) < 0.06 and np.argmin(fine["coherence"]) == np.argmin(h1["coherence"])
lo, hi = harm["2e19 cm^-3"], harm["6e20 cm^-3"]
assert np.isinf(lo[3]["absorption_length"]) and 30 < lo[3]["yield"][-1] / lo[3]["yield"][0] <= 36
assert np.all(np.diff(lo[3]["min_variance"]) < 0) and lo[3]["squeezed_at_exit"]
assert abs(0.5 - lo[3]["min_variance"][-1] - 0.046) < 0.002 and abs(hi[3]["min_variance"][-1] - 0.494) < 0.001
assert np.any(np.diff(hi[3]["min_variance"]) > 0) and lo[3]["min_variance"][-1] < hi[3]["min_variance"][-1] < 0.5
assert abs(lo[15]["absorption_length"] * 5.29177e-5 - 15.0) < 0.5 and lo[15]["yield"][-1] / lo[15]["yield"][0] < 6
assert 2e-5 < 0.5 - lo[15]["min_variance"][-1] < 6e-5 and 0 < 0.5 - hi[15]["min_variance"][-1] < 1e-6
assert sup.max() > 1 and sup.min() < 1
assert abs(tm["shear_effective"]) < abs(tm["shear_peak"]) and 0 < tm["mode_matching"] <= 1
assert tm["driver_min_variance"] > bound["driver_min_variance"]            # the resolved result squeezes less
assert lin["coherent, 2e12 photons"]["linearization_valid"] and not lin["BSV (dI/I = 1)"]["linearization_valid"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `propagate_driver_state` propagates a quantum driver node by node through ionization loss and plasma phase; the
#   node phases fan out, so BSV decoheres within 0.1 mm of a dense gas while a coherent driver stays pure.
# - Narrower intensity laws (more modes) decohere less.
# - `harmonic_nonclassicality_vs_length` follows the harmonics' witnesses along the medium: the phase mismatch bounds
#   the squeezing of a harmonic below the ionization threshold of the gas, absorption that of a harmonic above it.
# - Linearized back-action describes coherent drivers; for BSV the node ensemble is required, and
#   `linearization_check` says so.
# - Next: decoherence in general, from Lindblad generators ([5.7](07_open_systems.ipynb)). The BSV source itself is the
#   subject of chapter 1 ([Bright squeezed vacuum](../01_bright_squeezed_vacuum/README.md)).
