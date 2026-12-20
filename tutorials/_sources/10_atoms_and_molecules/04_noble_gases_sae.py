# %% [markdown]
# Most strong-field experiments use noble gases, not hydrogen. In the single-active-electron (SAE) approximation one
# valence electron moves in a model potential that reproduces the screened field of the nucleus and the frozen
# core: $-Z/r$ near the nucleus, $-1/r$ far away. The library carries the potentials of Tong and Lin (J. Phys. B 38,
# 2593 (2005), Table 1),
#
# $$V(r) = -\frac{Z_c + a_1 e^{-a_2 r} + a_3\, r\, e^{-a_4 r} + a_5 e^{-a_6 r}}{r},$$
#
# for helium, neon and argon, and parameters of the same form for xenon whose source is not traced (they are not in
# that paper; the library checks them by their valence level alone). **Krypton has no SAE potential in the library**:
# Tong and Lin's table lists H, He, Ne, Ar, Rb, Ne$^+$ and Ar$^+$, no published krypton parameters of this form are
# in the library, and it refuses a 3D run of krypton rather than invent one. Krypton is treated with Hartree-Fock and
# TDCIS later in this chapter (10.7, 10.10).
#
# **You will learn**
# - the `TongLin` potentials, their charge at the origin and their published sources (`meta`);
# - their valence levels on converged FE-DVR grids against the measured ionization potentials (the model's own
#   offsets, below 1.5 mHa);
# - how the library refuses krypton, in `tdse3d` and in the scenario layer;
# - how close the SAE orbital of argon is to its Hartree-Fock orbital, and where the model's continuum misses (the
#   Cooper minimum);
# - how a closed p shell is run in a strong field (`TDSEAtom3D(shell="closed")`), channel by channel in $m$.
#
# Library modules used: `ultrafastq.tdse3d` (`potentials`, `fedvr`, `continuum`), `ultrafastq.media.tdse3d`,
# `ultrafastq.manybody` (Hartree-Fock), `ultrafastq.scenario`, `ultrafastq.strong_field.shells`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.tdse3d import TONG_LIN_PARAMETERS, FEDVRGrid, TongLin, fedvr_bound_states, graded_elements
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The run of §5 as a setup: a coherent driver at 800 nm and $10^{14}$ W/cm² for four cycles (the values the medium's
# `response` takes, printed as set) on argon as the 3D medium `TDSEAtom3D`, with the Tong–Lin potential, the closed
# 3p shell run channel by channel in $m$, on graded FE-DVR elements ($l_{\max} = 30$).

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.media import TDSEAtom3D
from ultrafastq.utils import intensity_wcm2_to_E0_au

viz.setup(CoherentDriver(), TDSEAtom3D(TongLin("Ar"), shell="closed", radial="fedvr",
                                       grid={"l_max": 30, "dr": 0.1, "r_abs": 50.0, "width": 30.0, "dt": 0.05}),
          run=dict(E0=intensity_wcm2_to_E0_au(1e14), omega=0.057, n_cycles=4.0))

# %% [markdown]
# ## 1. The potentials
#
# For each atom: the seven parameters $(Z_c, a_1, \dots, a_6)$, the valence shell $(n, l)$ that the model's
# eigenstate stands for, the measured ionization potential, and the charge at the origin $Z_c + a_1 + a_5$, which
# must equal the nuclear charge (a check of the transcription). The effective charge $Z_{\rm eff}(r) = -rV(r)$ falls
# from $Z$ at the nucleus to 1 outside the core.

# %%
atoms = ("He", "Ne", "Ar", "Xe")
for atom in atoms:
    pot, entry = TongLin(atom), TONG_LIN_PARAMETERS[atom]
    print(f"{atom}: Z = {entry['Z']:2d}, charge at the origin {pot.z_origin:6.3f}, valence {entry['valence']}, "
          f"Ip = {pot.ionization_potential} a.u.")
    print(f"    {pot.meta['reference']}")

r = np.logspace(-3, 1.5, 400)
fig, ax = plt.subplots()
for atom in atoms:
    ax.semilogx(r, -r * TongLin(atom).V(r), label=atom)
ax.set(xlabel="r (bohr)", ylabel=r"$Z_{\rm eff}(r) = -rV(r)$", yscale="log",
       title="Tong-Lin potentials: from the nucleus to the ion")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 2. Valence levels against the measured ionization potentials
#
# The valence state is the eigenstate of the valence $l$ nearest $-I_p$ (the model's core states lie far below and are
# not counted). On two graded FE-DVR grids (elements of 0.1 and 0.05 bohr near the nucleus, 912 and 2092 points to
# 60 bohr) the levels agree to $10^{-8}$ a.u.: the solver is converged. What remains, $-0.2$ to $+1.0$ mHa, is the
# model's own offset from the measured $I_p$. It is a property of the parameters, not of the solver; in the harmonic
# cutoff it moves $N_c$ by about $1.3\,\Delta I_p/\omega$, at most 0.02 order at 800 nm.

# %%
levels, solver_change = {}, 0.0
for atom in atoms:
    pot = TongLin(atom)
    l_val = TONG_LIN_PARAMETERS[atom]["valence"][1]
    es = []
    for h_inner, h_outer, order in ((0.1, 1.0, 12), (0.05, 0.5, 14)):
        g = FEDVRGrid(graded_elements(60.0, inner=2.0, h_inner=h_inner, h_outer=h_outer), order)
        es.append(float(fedvr_bound_states(g, pot, l_val, k=1, sigma=-pot.ionization_potential)[0][0]))
    solver_change = max(solver_change, abs(es[1] - es[0]))
    levels[atom] = es[1]
    print(f"{atom}: valence level {es[1]:.8f} a.u. against -Ip = {-pot.ionization_potential:.4f} "
          f"({1e3 * (es[1] + pot.ionization_potential):+.2f} mHa); change between the grids {abs(es[1] - es[0]):.0e}")

# %% [markdown]
# Argon in this potential as the `orbitals` view draws it on its FE-DVR grid: the bound orbitals with their levels,
# the 3p among them at the model's $-15.77$ eV (the measured $-I_p$, $-15.76$ eV, is what the potential is fitted
# to), and the continuum waves with their phases, the short-range phase $\delta_l$ now beside the Coulomb phase.

# %%
viz.mechanism(name="orbitals", species="Ar")

# %% [markdown]
# ## 3. Krypton is refused
#
# There are no krypton parameters, so `TongLin("Kr")` cannot be built, and the scenario layer refuses a 3D target of
# krypton with the reason. (Krypton's ionization potential is in the library and the SFA's models accept krypton; what
# is missing is a 3D model potential.)

# %%
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec

print("krypton in TONG_LIN_PARAMETERS:", "Kr" in TONG_LIN_PARAMETERS)
try:
    TongLin("Kr").params
except KeyError as missing:
    print("TongLin('Kr'): KeyError", missing)
try:
    Scenario(driver=DriverSpec("coherent", 1e14, omega_au=0.057, n_cycles=8.0), target=TargetSpec("atom", "Kr", "tdse3d"))
except ValueError as refusal:
    print("Scenario refuses:", refusal)

# %% [markdown]
# ## 4. The SAE orbital and its continuum
#
# How good is one active electron? The 3p orbital of the Tong-Lin argon and the 3p orbital of closed-shell
# Hartree-Fock argon (notebook 10.7) overlap at 0.9999, and its level lies 0.49 mHa below the measured $-I_p$, where
# Koopmans' theorem gives $-0.5910$ a.u. The continuum is a harder test. Argon's 3p $\to$ d dipole changes sign at the
# Cooper minimum; in this potential the zero lies at 38.2 eV, against about 48 eV measured in photoionization (51-53
# eV in harmonic spectra), a documented limit of the SAE continuum (record `engines_continuum`).

# %%
from ultrafastq.manybody import fedvr_values, hartree_fock
from ultrafastq.tdse3d.continuum import photoionization_cross_section
from ultrafastq.utils import HARTREE_EV

ar_hf = hartree_fock("Ar")
g = FEDVRGrid(graded_elements(60.0, inner=2.0, h_inner=0.2, h_outer=2.0), 10)
E3p, c3p = fedvr_bound_states(g, TongLin("Ar"), 1, k=1, sigma=-0.5792)
P_sae = c3p[0] / np.sqrt(g.W)                                    # P(r_a) = c_a / sqrt(W_a) on the FE-DVR grid
P_hf = fedvr_values(ar_hf.grid, ar_hf.orbitals[(3, 1)], g.r)
overlap = abs(float(np.sum(P_sae * P_hf * g.W)))
print(f"|<3p SAE|3p HF>| = {overlap:.5f}; SAE level {E3p[0]:.5f}, Koopmans {ar_hf.energies[(3, 1)]:.5f}, "
      f"measured -0.5792 a.u.")

w_ph = np.linspace(20.0, 80.0, 121) / HARTREE_EV
pc = photoionization_cross_section(TongLin("Ar"), 3, 1, w_ph)
R_d = pc["R"][2]                                                  # the 3p -> d radial dipole
i = int(np.nonzero(np.diff(np.sign(R_d)))[0][0])
cooper_ev = float((w_ph[i] - R_d[i] * (w_ph[i + 1] - w_ph[i]) / (R_d[i + 1] - R_d[i])) * HARTREE_EV)
print(f"the d-wave dipole changes sign at {cooper_ev:.2f} eV")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
ax1.plot(g.r, np.sign(np.dot(P_sae, P_hf * g.W)) * P_sae, label="Tong-Lin 3p")
ax1.plot(g.r[::6], P_hf[::6], "k.", ms=3, label="Hartree-Fock 3p")
ax1.set(xlim=(0, 8), xlabel="r (bohr)", ylabel=r"$P_{3p}(r)$", title="Argon's valence orbital")
ax1.legend()
AU_MB = 0.529177210903**2 * 100.0
ax2.semilogy(w_ph * HARTREE_EV, pc["sigma"] * AU_MB)
ax2.axvline(cooper_ev, color="k", ls=":", lw=1, label=f"d-wave zero ({cooper_ev:.1f} eV)")
ax2.set(xlabel="photon energy (eV)", ylabel=r"$\sigma_{3p}$ per electron (Mb)", title="Argon 3p, SAE continuum")
ax2.legend()
fig.tight_layout()

# %% [markdown]
# The continuum of the Cooper minimum as the `orbitals` view draws it: the $\varepsilon d$ wave and its phases over
# the photoelectron energies of the cross-section above (photons of 20 to 80 eV), with the waves drawn at the zero
# of the d-wave dipole (38.2 eV, a photoelectron of 22.4 eV). Its ✓ checks the numerics only: the
# single-active-electron zero lies about 10 eV below the measured Cooper minimum, near 48 eV.

# %%
viz.mechanism(name="orbitals", species="Ar", E_continuum=(cooper_ev - 15.76) / HARTREE_EV, l_continuum=2,
              E_min=(20.0 - 15.76) / HARTREE_EV, E_max=(80.0 - 15.76) / HARTREE_EV)

# %% [markdown]
# Closed-shell Hartree–Fock argon, the reference of the overlap above, as the `hf_orbitals` view draws the
# notebook's `ar_hf`: its orbitals with their energies, Koopmans' $-\varepsilon$ of the 3s and 3p against the
# measured ionization energies (open markers).

# %%
viz.mechanism(ar_hf, "hf_orbitals")

# %% [markdown]
# ## 5. A closed p shell in a strong field
#
# Argon has six 3p electrons: two in the $m = 0$ orbital (aligned with the field) and four in $m = \pm1$. A field along
# $z$ conserves $m$, so `TDSEAtom3D(shell="closed")` runs the $m = 0$ and $m = 1$ channels separately and combines them
# as independent electrons: the depletion is $1 - P_0^2 P_1^4$ and the acceleration $2a_0 + 4a_1$. `radial="fedvr"`
# uses graded elements (the charge 18 at the nucleus needs them). Here: 800 nm, $10^{14}$ W/cm², four cycles,
# $l_{\max} = 30$ (production: eight cycles, $l_{\max} = 60$, four minutes per channel).
#
# Tunnelling favours the orbital that points along the field: in the ADK theory the $m = \pm1$ rate is suppressed by
# $F/2\kappa^3$ ($\kappa = \sqrt{2I_p}$), 0.021 at the peak field (`strong_field.shells.shell_static_rate`). The 3D
# channels show the same suppression; at $\gamma \approx 1.1$ the agreement can only be approximate.

# %%
import time

from ultrafastq.media import TDSEAtom3D
from ultrafastq.strong_field.shells import shell_static_rate
from ultrafastq.utils import intensity_wcm2_to_E0_au

E0, omega = intensity_wcm2_to_E0_au(1e14), 0.057
argon = TDSEAtom3D(TongLin("Ar"), shell="closed", radial="fedvr",
                   grid={"l_max": 30, "dr": 0.1, "r_abs": 50.0, "width": 30.0, "dt": 0.05})
t0 = time.perf_counter()
resp = argon.response(E0, omega, n_cycles=4.0)
P0, P1 = resp["channels"]["m0"], resp["channels"]["m1"]
ratio_3d = (1 - P1) / (1 - P0)
w_m = {m: float(shell_static_rate(np.array([E0]), 0.5792, 1, occupation=occ)[0])
       for m, occ in ((0, {0: 1.0, 1: 0.0, -1: 0.0}), (1, {0: 0.0, 1: 1.0, -1: 0.0}))}
ratio_adk = w_m[1] / w_m[0]
print(f"run time {time.perf_counter() - t0:.0f} s for the two channels")
print(f"ground populations: m = 0 {P0:.6f}, m = 1 {P1:.8f}")
print(f"closed-shell depletion 1 - P0^2 P1^4 = {resp['ground_state_depletion']:.5f}")
print(f"depletion ratio m = 1 / m = 0: 3D {ratio_3d:.4f}; ADK at the peak field {ratio_adk:.4f}")

h, S = resp["harmonics"], resp["spectrum"]
N_c = (0.5792 + 3.17 * E0**2 / (4 * omega**2)) / omega

# %% [markdown]
# Argon's closed-shell spectrum as its result view draws it, a typed `Spectrum` of the response
# (`Spectrum.from_run`), with the setup above as its strip, on H0–H40 and with the three-step value $I_p + 3.17U_p$
# = H22.4 (dotted). Its badge, ?, says that the medium's response states no validity of its own.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.results import Spectrum

viz.draw(Spectrum.from_run({**resp, "three_step_cutoff": N_c}), xlim=(0, 40), setup=viz.setup(CoherentDriver(), argon, run=dict(E0=E0, omega=omega, n_cycles=4.0)))

# %% [markdown]
# ## Checks
#
# The charges at the origin are the nuclear charges; the levels are converged ($10^{-6}$ a.u.) and within 1.5 mHa of
# the measured $I_p$; krypton is refused; the SAE and Hartree-Fock 3p orbitals overlap to better than 0.999; the
# Cooper zero of this potential lies at 38.2 eV; and the closed-shell bookkeeping holds, with the $m = \pm1$ channel
# suppressed as tunnelling theory says (within a factor of 1.5 of ADK, the regime being $\gamma \approx 1.1$).

# %%
assert all(abs(TongLin(a).z_origin - TONG_LIN_PARAMETERS[a]["Z"]) < 1e-9 for a in atoms)
assert solver_change < 1e-6
assert all(abs(levels[a] + TongLin(a).ionization_potential) < 1.5e-3 for a in atoms)
assert "Kr" not in TONG_LIN_PARAMETERS
assert overlap > 0.999
assert 37.5 < cooper_ev < 39.0
assert abs(resp["ground_state_depletion"] - (1 - P0**2 * P1**4)) < 1e-12
assert 0 < 1 - P1 < 1 - P0 and 1 / 1.5 < ratio_3d / ratio_adk < 1.5
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `TongLin` gives the SAE potentials of He, Ne and Ar (Tong and Lin 2005) and of that form for Xe (source not
#   traced; checked by its level). Their levels sit within 1 mHa of the measured $I_p$ once the solver is converged.
# - Krypton has no SAE potential: the library refuses it, in `tdse3d` and in the scenarios.
# - One active electron reproduces argon's valence orbital, not its continuum everywhere: the Cooper minimum sits
#   10 eV low in this potential.
# - A closed p shell runs as two channels; the $m = \pm1$ electrons are suppressed by tunnelling.
# - Next: the numerical machinery behind these runs, gauges, absorbers and batches (10.5); many-electron atoms from
#   Hartree-Fock (10.7) on.
