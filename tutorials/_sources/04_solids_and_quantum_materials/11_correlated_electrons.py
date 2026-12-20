# %% [markdown]
# In a Mott insulator the electrons are localized not by a band gap but by their mutual repulsion: a half-filled band
# that would conduct becomes insulating when the on-site interaction $U$ exceeds the bandwidth, because moving an
# electron creates a doubly occupied site (a doublon) and an empty one (a holon) at a cost of about $U$. A strong field
# breaks this insulator down by creating doublon-holon pairs, much as Zener tunnelling does in a band insulator (Oka and
# Aoki), and the pairs radiate harmonics (Silva et al., Nat. Photon. 12, 266 (2018); Murakami et al.). Independent
# electrons cannot describe this, and Wick's theorem does not hold for the emitted light. The library has two levels:
#
# - `media.MottInsulator`, a compact medium with a phenomenological breakdown factor, for scaling studies;
# - `theory.HubbardHHG`, the driven Fermi-Hubbard ring
#   $H(t) = -t_0\sum_{i\sigma}(e^{iaA(t)}c^\dagger_{i+1\sigma}c_{i\sigma} + \mathrm{h.c.}) + U\sum_i n_{i\uparrow}n_{i\downarrow}$
#   $(+\,V\sum_i n_in_{i+1})$, solved exactly by sparse diagonalization and Krylov propagation, for small rings
#   ($4^L$ states).
#
# **You will learn**
# - the threshold behaviour of the compact Mott medium, also under a quantum driver;
# - exact harmonics of a Hubbard ring, metallic ($U = 0$) and Mott insulating, and the free-band identity;
# - dielectric breakdown seen in the doublon number;
# - the quantum state of the light emitted by a correlated chain from its exact connected current correlation: exactly
#   coherent without interaction (closed shell), and the Mott exciton that a nearest-neighbour interaction binds,
#   with the squeezing it produces (Lange, Hansen and Madsen, Phys. Rev. A 109, 033110 (2024); Phys. Rev. Lett. 135,
#   043603 (2025)).
#
# Library modules used: `ultrafastq.media.targets`, `ultrafastq.theory.hubbard_hhg`, `ultrafastq.theory.mott_source`,
# `ultrafastq.experiment`, `ultrafastq.viz`.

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
# ## 1. A compact Mott medium
#
# `MottInsulator` models the current as $J(t) = \sigma(E)E(t)$ with the breakdown factor
# $\sigma(E) = e^{-E_\mathrm{th}/|E|}$ (the Landau-Zener form of Oka and Aoki): transparent below the threshold field
# $E_\mathrm{th}$, strongly nonlinear around it. Like every medium it goes through `run_experiment`, where the rare
# strong shots of BSV cross the threshold that a coherent driver of the same mean intensity does not reach.

# %%
from ultrafastq.drivers import BSVDriver, CoherentDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import MottInsulator

w_mir = 45.5634 / 3200                        # 3.2 um
mott_toy = MottInsulator(E_threshold=0.08)
fields = np.array([0.01, 0.02, 0.04, 0.08, 0.16])
toy_yields = np.array([mott_toy.total_yield(E0, w_mir) for E0 in fields])
print("harmonic yield above H2 against the peak field:", " ".join(f"{E0:.2f}: {y:.2e}" for E0, y in zip(fields, toy_yields)))


def yield_above_h2(r):
    h, s = np.asarray(r["harmonics"]), np.asarray(r["spectrum"])
    return np.trapezoid(s[h > 2.0], h[h > 2.0])


Y_coh = yield_above_h2(run_experiment(CoherentDriver(), mott_toy, 0.02, w_mir, n_samples=32))
run_bsv = run_experiment(BSVDriver(n_modes=1), mott_toy, 0.02, w_mir, n_samples=32)
Y_bsv = yield_above_h2(run_bsv)
print(f"mean field 0.02 a.u. (a quarter of the threshold): BSV / coherent harmonic yield = {Y_bsv / Y_coh:.0f}")

# %% [markdown]
# The experiment of this section as `viz.setup` draws it: single-mode BSV at a mean field of 0.02 a.u. and 3.2 µm on
# the compact Mott medium, whose threshold field of 0.08 a.u. is shown as the intensity it stands for,
# $2.2\times10^{14}$ W/cm$^2$, and a spectrometer. The medium is marked "correlated": its breakdown factor stands
# for the physics of a correlated insulator, which the Hubbard ring below computes.

# %%
from ultrafastq.measure import Spectrometer

viz.setup(BSVDriver(n_modes=1), mott_toy, Spectrometer(), run=dict(mean_E0=0.02, omega=w_mir))

# %% [markdown]
# The BSV run at a mean field of 0.02 a.u., a quarter of the threshold, as `viz.draw` draws it: the ensemble
# spectrum against the coherent drive at the same mean intensity, jointly normalized, with the coherent knee, H13.9
# (the ensemble's two-segment knee, H30.7, lies past its −25 dB end, H29.0: its spectrum has no plateau, and the
# view marks no knee for it), and the 32 nodes of the intensity law. No node reaches the threshold, which lies at
# $16\langle I\rangle$ (the top node at $5.85\langle I\rangle$, 0.6 of the threshold field); the strong shots carry
# the ensemble's plateau through the breakdown factor $e^{-E_\mathrm{th}/E}$, 0.19 at the top node against 0.018 at
# the mean. The badge reads "bright limit": the average over the Husimi function is the bright limit of the
# photon-number average.

# %%
viz.draw(run_bsv)

# %% [markdown]
# ## 2. The exact Hubbard ring: metal and Mott insulator
#
# Four sites at half filling ($4^4 = 256$ states), hopping $t_0 = 0.026$ hartree (bandwidth $4t_0 = 0.104$), lattice
# constant 7.6 bohr, driven at 3.2 µm. `spectrum` propagates the ground state through a $\sin^2$ pulse and returns the
# spectrum of $dJ/dt$. At $U = 0$ the ring is a metal of free Bloch electrons; at $U = 0.5$ ($U/4t_0 = 4.8$) it is a
# Mott insulator: at this weak field its response at the fundamental is four orders of magnitude weaker than the
# metal's, and its spectrum falls more slowly with the order. The $U = 0$ limit has a closed form: the many-body
# current must equal the sum of the single-particle currents of the occupied Bloch orbitals, which keep their crystal
# momenta (`mott_source` and `free_band_current`, on a six-site ring); for the same reason the free band has no
# connected current fluctuations, while the interaction turns them on (`kernel_strength`).

# %%
from ultrafastq.theory import HubbardHHG
from ultrafastq.theory.mott_source import free_band_current, kernel_strength, mott_source

spectra = {}
for U in (0.0, 0.5):
    spectra[U] = HubbardHHG(L=4, t0=0.026, U=U).spectrum(0.0015, w_mir, n_cycles=4, pts_per_cycle=60)
odd = (1, 3, 5, 7)
Y_ring = {U: np.array([s[np.abs(h - q) < 0.3].sum() for q in odd]) for U, (h, s) in spectra.items()}
for U in Y_ring:
    print(f"U = {U}: yields H1-H7 " + " ".join(f"{y:.2e}" for y in Y_ring[U]))
src_free = mott_source(HubbardHHG(L=6, t0=0.026, U=0.0), 0.008, 0.0075, [1, 3, 5], n_cycles=2.0, pts_per_cycle=12)
band = free_band_current(HubbardHHG(L=6, t0=0.026, U=0.0), 0.008, 0.0075, times=src_free.t, n_cycles=2.0, pts_per_cycle=12)
dev_free = np.max(np.abs(src_free.d_mean - band["current"])) / np.max(np.abs(band["current"]))
k_free = kernel_strength(src_free)
k_mott = kernel_strength(mott_source(HubbardHHG(L=6, t0=0.026, U=4 * 0.026), 0.008, 0.0075, [1, 3, 5], n_cycles=2.0, pts_per_cycle=12))
print(f"six-site ring, U = 0: many-body current against the {band['n_electrons']} occupied Bloch orbitals {dev_free:.1e}; "
      f"connected kernel {k_free:.1e}; at U = 4 t0: {k_mott:.2f}")

fig, ax = plt.subplots()
for U, (h, s) in spectra.items():
    ax.semilogy(h, s / spectra[0.0][1].max(), label=f"U = {U} hartree" + (" (metal)" if U == 0 else " (Mott insulator)"))
ax.set(xlim=(0, 12), ylim=(1e-14, 2), xlabel="harmonic order", ylabel="spectrum (relative to the metal's peak)",
       title="Four-site Hubbard ring at 0.0015 a.u., 3.2 µm")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The Mott ring of this section and the next as `hubbard_doublon` draws it: four sites joined by the hopping $t_0$ =
# 0.71 eV, with $U$ = 0.5 hartree (13.6 eV, $U/4t_0 = 4.8$), and the double occupancy of each site in the exact
# ground state, $\langle n_\uparrow n_\downarrow\rangle = 0.0075$ against $1/4$ for uncorrelated electrons: the
# interaction all but empties the doubly occupied sites. Their sum, $\langle D\rangle = 0.030$, is the ground-state
# value section 3 subtracts. The badge reads "? validity unknown": the view checks nothing it draws.

# %%
viz.mechanism(HubbardHHG(L=4, t0=0.026, U=0.5), "hubbard_doublon")

# %% [markdown]
# ## 3. Dielectric breakdown in the doublon number
#
# `doublon_number` returns the number of doubly occupied sites after the pulse. Subtracting the value at a vanishing
# field (the ground state's own doublons, which quantum fluctuations create) leaves the pairs the field produced: none
# within $10^{-4}$ up to about 0.01 a.u., then a steep rise by four orders of magnitude, the breakdown of the Mott
# insulator. Above it the number is not monotonic: in a ring of four sites the field drives the excitation coherently
# back and forth, a finite-size effect.

# %%
mott_ring = HubbardHHG(L=4, t0=0.026, U=0.5)
d0 = mott_ring.doublon_number(1e-6, w_mir, n_cycles=4, pts_per_cycle=60)
E_scan = np.geomspace(0.002, 0.03, 12)
produced = np.array([mott_ring.doublon_number(E0, w_mir, n_cycles=4, pts_per_cycle=60) - d0 for E0 in E_scan])
print(f"ground-state doublons {d0:.5f}")
print("produced doublons:", " ".join(f"{E0:.4f}: {d:.1e}" for E0, d in zip(E_scan, produced)))

fig, ax = plt.subplots()
ax.loglog(E_scan, np.maximum(np.abs(produced), 1e-12), "o-")
ax.set(xlabel="peak field (a.u.)", ylabel="doublons produced", title="Breakdown of the Mott ring (U = 0.5 hartree)")
fig.tight_layout()

# %% [markdown]
# ## 4. The quantum state of light from a correlated chain
#
# For a Slater determinant the connected current correlations follow from Wick's theorem (notebook 4.8); for a
# correlated chain they do not. `hubbard_current_correlation` computes $C(t, t') = \langle J(t)J(t')\rangle -
# \langle J(t)\rangle\langle J(t')\rangle$ exactly, propagating $J(t')|\psi(t')\rangle$ forward, and
# `hubbard_quantum_state` turns it into the Gaussian state of each emitted mode with the library's shared builder. Its
# Fourier sums are guarded: frequencies above 0.8 of the Nyquist frequency of the retained times are refused.
#
# Without interaction the Peierls Hamiltonian conserves the crystal momenta, so on a closed shell (a non-degenerate
# free-fermion ground state: $L$ even and $L/2$ odd) the current has no fluctuation and the light is exactly coherent.
# On an open shell ($L = 4$) the degenerate ground manifold is not an occupation eigenstate, and the correlation does
# not vanish even at $U = 0$.

# %%
from ultrafastq.theory import closed_shell, hubbard_current_correlation, hubbard_quantum_state

w5, E5 = 0.005, 0.008
print("closed shells:", {L: closed_shell(L) for L in (2, 4, 6, 8, 10)})
c6 = hubbard_current_correlation(HubbardHHG(L=6, t0=0.026, U=0.0), E5, w5, n_cycles=3.0, omega_max=5 * w5)
st6 = hubbard_quantum_state(HubbardHHG(L=6, t0=0.026, U=0.0), E5, w5, np.array([2 * w5, 3 * w5, 5 * w5]), coupling=1e-3, corr=c6)
c4 = hubbard_current_correlation(HubbardHHG(L=4, t0=0.026, U=0.0), E5, w5, n_cycles=3.0, omega_max=5 * w5)
print(f"L = 6, U = 0 ({c6['dim']} states): max |C| = {c6['max_abs_C']:.1e}; fluctuation photons {np.max(st6['n']):.1e}; "
      f"minimum variance {np.min(st6['min_variance']):.12f} (vacuum 1/2)")
print(f"L = 4, U = 0 (open shell): max |C| = {c4['max_abs_C']:.3f}; Hermiticity residual {c4['hermiticity_residual']:.1e}")
try:
    hubbard_quantum_state(HubbardHHG(L=4, t0=0.026, U=0.0), E5, w5, np.array([20 * w5]), coupling=1e-3, corr=c4)
except ValueError as err:
    print("refused:", str(err)[:150], "...")

# %% [markdown]
# ## 5. The Mott exciton and squeezed light
#
# A nearest-neighbour interaction $V$ binds a doublon and a holon on adjacent sites into a Mott exciton below the
# upper Hubbard band. `exciton_energy` finds the brightest optical excitation (largest $|\langle n|J|0\rangle|^2$) of
# the half-filled sector. With $V = 0.05$ hartree its line sits at 34 drive frequencies; Lange, Hansen and Madsen found
# that binding the exciton switches squeezing on at that line. Here the emitted modes from 20 to 45 drive frequencies
# are computed for $V = 0$ and $V = 0.05$ (four sites, $U = 0.26$, three cycles).
#
# The time grid of the correlation must be converged, and the Nyquist guard alone does not ensure that: it says which
# frequencies a grid can represent. With 114 points per cycle, the grid the Nyquist rule gives for 45 drive frequencies,
# the ring without $V$ shows a spurious minimum near 0.475. With 151 points per cycle (the grid of the record
# `lange2025exciton`) the minima are converged: when this notebook was written, 227 points per cycle changed them by
# less than 0.1 %. `hubbard_convergence` automates such refinements.

# %%
from ultrafastq.theory import exciton_energy

ex = {V: exciton_energy(HubbardHHG(L=4, t0=0.026, U=0.26, V=V)) for V in (0.0, 0.05, 0.10)}
for V, e in ex.items():
    print(f"V = {V:.2f}: brightest excitation {e['exciton_energy']:.4f} hartree = {e['exciton_energy'] / w5:.1f} omega, "
          f"bound {e['binding']:.4f} hartree below U = 0.26")
og = np.linspace(20 * w5, 45 * w5, 101)


def emitted_state(V, pts_per_cycle):
    ring = HubbardHHG(L=4, t0=0.026, U=0.26, V=V)
    corr = hubbard_current_correlation(ring, E5, w5, n_cycles=3.0, pts_per_cycle=pts_per_cycle, stride=1)
    return hubbard_quantum_state(ring, E5, w5, og, coupling=1e-3, corr=corr)


coarse = emitted_state(0.0, 114)
print(f"V = 0.00 on 114 points per cycle: minimum variance {coarse['min_variance'].min():.4f} (not converged)")
squeeze = {}
for V in (0.0, 0.05):
    st = emitted_state(V, 151)
    i = int(np.argmin(st["min_variance"]))
    squeeze[V] = (st["min_variance"], og[i])
    print(f"V = {V:.2f} on 151 points per cycle: minimum variance {st['min_variance'][i]:.4f} at {og[i] / w5:.2f} omega "
          f"({st['squeezing_db'][i]:.3f} dB); frequency resolution {st['frequency_resolution'] / w5:.2f} omega")

fig, ax = plt.subplots()
ax.axhline(0.5, color="k", ls=":", lw=0.8, label="vacuum")
ax.plot(og / w5, coarse["min_variance"], color="0.7", lw=1, label="V = 0, unconverged grid")
for V, (var, _) in squeeze.items():
    ax.plot(og / w5, var, lw=2, label=f"V = {V:.2f} hartree")
ax.axvline(ex[0.05]["exciton_energy"] / w5, color="C1", ls="--", lw=1, label="exciton line, V = 0.05")
ax.set(xlabel=r"emitted frequency $\Omega/\omega$", ylabel="minimum quadrature variance", title="Squeezing at the Mott exciton")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The compact medium's monotone threshold and the BSV gain below it; the free-band identity (record `lange2025exciton`:
# within $10^{-10}$, with a vanishing connected kernel and a finite one with interaction); the Mott ring's suppressed
# response; the breakdown threshold in the doublon number; the exact coherence of the closed shell (record
# `lange2024correlation`: $|C| < 10^{-9}$, vacuum variance within $10^{-10}$) against the open shell; the Nyquist guard;
# the exciton bound more strongly with $V$; and, on the converged grid, squeezing switched on at the exciton line
# (within 1 % of the vacuum without $V$; with $V = 0.05$ more than 0.005 below it, within three resolution units of the
# line), while the coarse grid's spurious minimum lies below 0.49.

# %%
assert np.all(np.diff(toy_yields) > 0) and Y_bsv > 10 * Y_coh
assert dev_free < 1e-10 and k_free < 1e-10 and k_mott > 1e8 * max(k_free, 1e-300)
assert Y_ring[0.5][0] < Y_ring[0.0][0]
assert np.all(np.abs(produced[E_scan < 0.01]) < 1e-4) and np.max(produced) > 0.1
assert c6["max_abs_C"] < 1e-9 and np.max(st6["n"]) < 1e-10 and np.max(np.abs(st6["min_variance"] - 0.5)) < 1e-10
assert c4["max_abs_C"] > 1e-3 and c4["hermiticity_residual"] < 1e-12
assert ex[0.0]["exciton_energy"] > ex[0.05]["exciton_energy"] > ex[0.10]["exciton_energy"] and ex[0.10]["exciton_energy"] < 0.26
assert np.min(squeeze[0.0][0]) > 0.495 and np.min(squeeze[0.05][0]) < np.min(squeeze[0.0][0]) - 0.005
assert coarse["min_variance"].min() < 0.49
assert abs(squeeze[0.05][1] - ex[0.05]["exciton_energy"]) <= 3 * w5 / 3.0
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `MottInsulator` is a threshold medium for scaling studies; under BSV its rare strong shots cross the threshold.
# - `HubbardHHG` solves small driven Hubbard rings exactly: the metal's free-band limit is exact, the Mott ring
#   responds four orders of magnitude more weakly at the fundamental, and the doublon number shows the breakdown above
#   about 0.01 a.u.
# - The light of a correlated chain needs the exact connected correlation: a closed shell without interaction emits a
#   coherent state; a nearest-neighbour interaction binds a Mott exciton and squeezes the light at its line.
# - These rings are small ($4^L$ states), so the results describe finite rings, not the thermodynamic limit. Next: the
#   certified showcase of the chapter, [4.12 The solid clamp](12_showcase_solid_clamp.ipynb).
