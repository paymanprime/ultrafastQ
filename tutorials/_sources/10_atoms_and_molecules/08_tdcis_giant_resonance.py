# %% [markdown]
# Time-dependent configuration interaction singles (TDCIS; Rohringer, Gordon and Santra, Phys. Rev. A 74, 043420
# (2006); Greenman et al., Phys. Rev. A 82, 023406 (2010)) writes the atom as its Hartree-Fock ground state plus every
# state with one electron promoted from an occupied orbital $i$ (the **hole**) to a virtual orbital $a$ (the
# **particle**):
#
# $$|\Psi(t)\rangle = \alpha_0(t)\,|\Phi_0\rangle + \sum_{i,a}\alpha_i^a(t)\,|\Phi_i^a\rangle .$$
#
# Each hole defines an ionic channel. The Coulomb interaction of the particle with the hole couples the channels: with
# `coupling="none"` the particle moves in the field of the neutral atom, `"intra"` keeps the interaction within each
# channel, and `"full"` couples the channels to each other (**interchannel coupling**). The engine works in the length
# or velocity gauge, absorbs the outgoing particle with a complex absorbing potential (CAP) or exterior complex scaling
# (irECS), and gives the photoabsorption cross-section directly from linear response,
# $\sigma(\omega) = 4\pi\alpha\,\omega\,\mathrm{Im}\,\alpha(\omega)$.
#
# The physics example is xenon's 4d **giant resonance**: a hump in the photoabsorption near 100 eV, about 40 eV wide,
# that a single 4d electron cannot produce. It is a collective response of the ten 4d electrons, and TDCIS reproduces
# it only with interchannel coupling.
#
# **You will learn**
# - the identity that anchors TDCIS: for one electron it is the single-active-electron TDSE;
# - cross-sections in the length and velocity forms, and what their difference means (CIS is not gauge invariant);
# - irECS against the CAP in TDCIS;
# - the giant resonance with and without channel coupling, and the hole-resolved cross-sections;
# - a time-dependent run with spin-orbit-split holes and the ionic density matrix.
#
# Library modules used: `ultrafastq.manybody` (`hartree_fock`, `tdcis`), `ultrafastq.tdse3d` (FE-DVR grid,
# continuum states), `ultrafastq.viz`.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.manybody import TDCIS, CentralPotentialReference, SAEEigenbasis, atomic_grid, hartree_fock
from ultrafastq.tdse3d import Coulomb, FEDVRGrid, LibraryPulse
from ultrafastq.tdse3d.continuum import photoionization_cross_section
from ultrafastq.utils import HARTREE_EV
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# Xenon, the atom of §3's giant resonance, as the `tdcis_channels` view draws its TDCIS: the 4d, 5s and 5p holes at
# their Koopmans energies, the 5p against its measured threshold (the view's table holds no other), and the
# ionization channels that one photon opens from each, with the particle waves up to $l = 3$ (the view's own
# Hartree–Fock xenon, on its grid to 25 bohr; its TDCIS keeps the channels of both parities and no energy cut,
# unlike §3's run).

# %%
viz.mechanism(name="tdcis_channels", atom="Xe", holes=((4, 2), (5, 0), (5, 1)), l_max=3)

# %% [markdown]
# ## 1. One electron: TDCIS is the TDSE
#
# `CentralPotentialReference` gives one electron in a central potential the interface of a Hartree-Fock atom (the
# "Fock operator" is $T + V$). With one spin-orbital hole and no coupling, TDCIS propagates exactly the
# single-active-electron TDSE in the same eigenbasis with the same fourth-order commutator-free Magnus propagator
# (`SAEEigenbasis`), which makes the two agree to round-off.

# %%
grid30 = FEDVRGrid(np.arange(0.0, 30.0 + 1e-9, 2.0), 10)
pulse = LibraryPulse(0.05, 0.5, 2.0)
n_t = 40
n_sub = int(np.ceil(pulse.tau / n_t / 0.32 - 1e-9))
steps = np.arange(n_t * n_sub + 1) * (pulse.tau / n_t / n_sub)
one = TDCIS(CentralPotentialReference(Coulomb(1.0), grid30), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital",
            coupling="none", l_max=3, e_cut=30.0)
d_cis = one.run(pulse, steps, observe_every=n_sub)["dipole"][:n_t]
d_sae = SAEEigenbasis(Coulomb(1.0), grid30, l_max=3, e_cut=30.0).run(pulse, steps, observe_every=n_sub)["dipole"][:n_t]
identity_dev = float(np.max(np.abs(d_cis - d_sae)))
print(f"hydrogen, 2 cycles at 0.5 a.u.: TDCIS against the SAE TDSE {identity_dev:.1e} (dipoles up to "
      f"{np.max(np.abs(d_sae)):.2f})")

# %% [markdown]
# The cross-section of hydrogen from TDCIS's linear response (a box of 150 bohr with a quadratic CAP from 80 bohr)
# against the continuum states of `tdse3d.continuum` (Stobbe's exact result to $10^{-8}$): the CAP reflects slow
# electrons, so the comparison starts at photoelectron momenta near 0.8 a.u. In the velocity form the dipole is
# replaced by $\partial_z$; for exact eigenstates of a local Hamiltonian the two forms agree.

# %%
w_h = np.array([0.8, 1.0, 1.5, 2.0])
exact = photoionization_cross_section(Coulomb(1.0), 1, 0, w_h)["sigma"]
cap_atom = TDCIS(CentralPotentialReference(Coulomb(1.0), FEDVRGrid(np.arange(0.0, 150.0 + 1e-9, 2.0), 10)),
                 hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=1, parity=-1,
                 e_cut=10.0, cap=(80.0, 3e-4, 2))
H_cap = cap_atom.hamiltonian_matrix()
dev_len = float(np.max(np.abs(cap_atom.cross_section(w_h, H=H_cap)["sigma"] / exact - 1)))
dev_vel = float(np.max(np.abs(cap_atom.cross_section(w_h, form="velocity", H=H_cap)["sigma"] / exact - 1)))
print(f"hydrogen's cross-section against the exact one: length form {dev_len:.1e}, velocity form {dev_vel:.1e}")

# %% [markdown]
# ## 2. Gauges
#
# In the time domain `TDCIS(gauge="velocity")` couples $A(t)\,p_z$ instead of $E(t)\,z$. For one electron the CIS
# space is the whole one-electron space, so the two gauges propagate one TDSE: their dipoles converge to each other
# as the partial waves are completed. For many electrons they do not: CIS truncates the space, and the length and
# velocity forms of neon's cross-section (2s and 2p holes, interchannel coupling) differ by about 25 %. That
# difference measures what the singles leave out, not a numerical error. Exterior complex scaling (velocity gauge
# only, the particle's radius scaled beyond $R_0 = 40$ bohr) gives the same neon cross-sections as the CAP.

# %%
ts = np.linspace(0.0, pulse.tau, 251)
gauge_dev = {}
for L in (3, 5):
    d = {}
    for gauge in ("length", "velocity"):
        e = TDCIS(CentralPotentialReference(Coulomb(1.0), grid30), hole_states=[(1, 0, 0.5, 0.5)],
                  spin="spin_orbital", coupling="none", l_max=L, e_cut=None, gauge=gauge)
        d[gauge] = e.run(pulse, ts, observe_every=10)["dipole"]
    gauge_dev[L] = float(np.max(np.abs(d["length"] - d["velocity"])))
    print(f"one electron, l_max {L}: length against velocity gauge {gauge_dev[L]:.1e}")

grid_ne = atomic_grid(10, 150.0, order=8, growth=1.5, h_max=2.0)
neon = hartree_fock("Ne", grid=grid_ne)
w_ne = np.array([1.5, 2.0, 2.5, 3.0, 4.0])
kw = dict(l_max=2, coupling="full", e_cut=10.0, parity=-1)
ne_cap = TDCIS(neon, [(2, 0), (2, 1)], cap=(80.0, 3e-4, 2), **kw)
R0 = float(grid_ne.bounds[np.argmin(np.abs(grid_ne.bounds - 40.0))])  # an element boundary near 40 bohr
ne_ecs = TDCIS(neon, [(2, 0), (2, 1)], gauge="velocity", ecs={"R0": R0, "theta": 0.4, "n_inf": 30, "alpha": 0.5}, **kw)
sig = {(name, form): eng.cross_section(w_ne, form=form)["sigma_mb"]
       for name, eng in (("CAP", ne_cap), ("irECS", ne_ecs)) for form in ("length", "velocity")}
print(f"\n{'photon (eV)':>11s} {'CAP L':>7s} {'CAP V':>7s} {'irECS L':>8s} {'irECS V':>8s}   (neon, Mb)")
for i, w in enumerate(w_ne):
    print(f"{w * HARTREE_EV:11.1f} {sig[('CAP', 'length')][i]:7.3f} {sig[('CAP', 'velocity')][i]:7.3f} "
          f"{sig[('irECS', 'length')][i]:8.3f} {sig[('irECS', 'velocity')][i]:8.3f}")
ecs_vs_cap = max(float(np.max(np.abs(sig[("irECS", f)] / sig[("CAP", f)] - 1))) for f in ("length", "velocity"))
form_gap = float(np.mean(sig[("CAP", "velocity")] / sig[("CAP", "length")] - 1))
print(f"irECS against CAP: {ecs_vs_cap:.1e}; velocity form against length form: {100 * form_gap:+.0f} % on average")

# %% [markdown]
# ## 3. Xenon's giant resonance
#
# Holes 4d, 5s and 5p; particle waves $l \le 3$ of odd parity (one photon from the even ground state); virtual
# orbitals below the energy cut. First the reduced grid of the validation check (Hartree-Fock to 40 bohr, CAP from 25
# bohr, $e_{\rm cut} = 6$ hartree; CIS dimension 427) for the three couplings. Without coupling the particle sees the
# neutral atom and the 4d$\to$f channel peaks near 100 eV but only 16 eV wide; the intrachannel interaction pulls it
# down to a narrow line near 85 eV; the interchannel coupling of all ten 4d electrons spreads it into the broad hump.

# %%
def peak_and_width(w_ev, s):
    """The maximum of a sampled curve (parabolic refinement) and its full width at half maximum."""
    i = int(np.argmax(s))
    den = s[i - 1] - 2 * s[i] + s[i + 1]
    x = 0.5 * (s[i - 1] - s[i + 1]) / den
    peak, height = w_ev[i] + x * (w_ev[1] - w_ev[0]), s[i] - 0.25 * (s[i - 1] - s[i + 1]) * x
    above = np.flatnonzero(s >= height / 2)
    lo, hi = above[0], above[-1]
    w_lo = np.interp(height / 2, [s[lo - 1], s[lo]], [w_ev[lo - 1], w_ev[lo]])
    w_hi = np.interp(height / 2, [s[hi + 1], s[hi]], [w_ev[hi + 1], w_ev[hi]])
    return peak, w_hi - w_lo, height


xe = hartree_fock("Xe")
w_ev = np.arange(60.0, 200.0 + 1e-9, 1.0)
curves, models = {}, {}
for coupling in ("none", "intra", "full"):
    e = TDCIS(xe, [(4, 2), (5, 0), (5, 1)], l_max=3, parity=-1, coupling=coupling, e_cut=6.0, cap=(25.0, 1e-2, 2))
    curves[coupling] = e.cross_section(w_ev / HARTREE_EV)["sigma_mb"]
    models[coupling] = peak_and_width(w_ev, curves[coupling])
    print(f"{coupling:>5s}: peak {models[coupling][0]:6.1f} eV, FWHM {models[coupling][1]:5.1f} eV, "
          f"{models[coupling][2]:5.1f} Mb (CIS dimension {e.dim})")
print("measured: a nearly symmetric hump near 100 eV, about 40 eV wide (Becker et al. 1989; as described by Chen,"
      " Pabst, Karamatskou and Santra, Phys. Rev. A 91, 032503 (2015))")

# %% [markdown]
# The production settings of the record (Hartree-Fock to 120 bohr, CAP from 70 bohr with $\eta = 10^{-3}$,
# $e_{\rm cut} = 10$ hartree; dimension 1692) run in about 20 seconds and move the full model by a few tenths of an
# eV. The flux into the CAP splits the cross-section by the hole left behind (`partial_cross_sections`): at 100 eV
# almost everything leaves a 4d hole. The record compared these curves with the R-matrix code RMT on the same
# atom (consistent: peak 107.97 against 108.63 eV, width 43.71 against 44.23 eV).

# %%
t0 = time.perf_counter()
xe120 = hartree_fock("Xe", r_max=120.0)
prod = TDCIS(xe120, [(4, 2), (5, 0), (5, 1)], l_max=3, parity=-1, coupling="full", e_cut=10.0, cap=(70.0, 1e-3, 2))
H_prod = prod.hamiltonian_matrix()
curve_prod = prod.cross_section(w_ev / HARTREE_EV, H=H_prod)["sigma_mb"]
model_prod = peak_and_width(w_ev, curve_prod)
partial = prod.partial_cross_sections([100.0 / HARTREE_EV], H=H_prod)
print(f"production: dimension {prod.dim}, peak {model_prod[0]:.1f} eV, FWHM {model_prod[1]:.1f} eV "
      f"({time.perf_counter() - t0:.0f} s)")
print("hole-resolved at 100 eV:", {k: f"{v[0]:.2f} Mb" for k, v in partial["sigma_mb"].items()},
      f"total {partial['sigma_total_mb'][0]:.2f} Mb")

fig, ax = plt.subplots()
for coupling, label in (("none", "no coupling"), ("intra", "intrachannel"), ("full", "interchannel (reduced grid)")):
    ax.plot(w_ev, curves[coupling], label=label)
ax.plot(w_ev, curve_prod, "k--", lw=1, label="interchannel (production)")
ax.axvspan(80, 120, color="0.85", zorder=0, label="measured hump (about 100 eV, 40 eV wide)")
ax.set(xlabel="photon energy (eV)", ylabel=r"$\sigma$ (Mb)", title="Xenon's 4d giant resonance by TDCIS")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. A time-dependent run with spin-orbit holes
#
# For strong or short pulses TDCIS is propagated in time (`run`). With `spin="spin_orbital"` the holes are the
# spin orbitals $|n\,l\,j\,m_j\rangle$, split by the ion's fine structure (`splitting`); with zero splitting they must
# reproduce the singlet form, which here propagates only $m \ge 0$ by the mirror symmetry. Neon (2s and 2p holes,
# interchannel coupling) in a one-cycle pulse: the dipole, the hole populations and the ion's density matrix
# $\rho_{IJ} = \langle\chi_J|\chi_I\rangle$ (Rohringer and Santra 2009), the object 10.10 builds on.

# %%
neon20 = hartree_fock("Ne", grid=atomic_grid(10, 20.0, order=8, growth=1.5, h_max=2.0))
p1 = LibraryPulse(0.1, 1.0, 1.0)
t1 = np.linspace(0.0, p1.tau, 31)
kw1 = dict(l_max=2, coupling="full", e_cut=10.0)
singlet = TDCIS(neon20, [(2, 0), (2, 1)], mirror=True, **kw1).run(p1, t1)
spin_orb = TDCIS(neon20, [(2, 0), (2, 1)], spin="spin_orbital", **kw1).run(p1, t1)
spin_dev = float(np.max(np.abs(singlet["dipole"] - spin_orb["dipole"])))
pop_dev = abs(float(singlet["hole_populations"][-1].sum() - spin_orb["hole_populations"][-1].sum()))
print(f"singlet against spin-orbital form: dipole {spin_dev:.1e}, total hole population {pop_dev:.1e}; "
      f"norm drift {np.max(np.abs(spin_orb['norm'] - 1)):.1e}")
rho = spin_orb["ion_density_matrix"]
print(f"{len(spin_orb['hole_labels'])} spin-orbital holes; ion density matrix {rho.shape}, trace {np.trace(rho).real:.3e}, "
      f"Hermitian to {np.max(np.abs(rho - rho.conj().T)):.0e}")
for label, p in zip(spin_orb["hole_labels"], spin_orb["hole_populations"][-1]):
    if p > 1e-6:
        print(f"    {label:16s} {p:.3e}")

# %% [markdown]
# ## Checks
#
# The one-electron identity ($10^{-11}$) and the cross-sections against the exact ones ($10^{-3}$); the gauges of one
# electron converging to each other; irECS against the CAP ($5\times10^{-3}$) and neon's two forms differing by more
# than 10 % (CIS); the giant resonance within 15 eV of 100 eV and 40 eV wide only with interchannel coupling, and the
# production run within 1 eV of the reduced grid; the hole-resolved sum equal to the total; the spin-orbital form.

# %%
assert identity_dev < 1e-11 and max(dev_len, dev_vel) < 1e-3
assert gauge_dev[5] < gauge_dev[3] / 100 and gauge_dev[5] < 1e-7
assert ecs_vs_cap < 5e-3 and form_gap < -0.10


def like_measured(m):
    return abs(m[0] - 100.0) <= 15.0 and abs(m[1] - 40.0) <= 15.0


assert like_measured(models["full"]) and not like_measured(models["intra"]) and not like_measured(models["none"])
assert abs(model_prod[0] - models["full"][0]) < 1.0 and abs(model_prod[1] - models["full"][1]) < 1.0
assert abs(sum(v[0] for v in partial["sigma_mb"].values()) - partial["sigma_total_mb"][0]) < 1e-9
assert partial["sigma_mb"]["4d"][0] > 0.9 * partial["sigma_total_mb"][0]
assert spin_dev < 1e-10 and pop_dev < 1e-10
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - TDCIS adds the response of the whole electron cloud to one-electron dynamics: for xenon's 4d shell the
#   interchannel coupling turns a narrow line into the measured 40-eV hump.
# - For one electron TDCIS is the TDSE, in both gauges; for many electrons the length and velocity forms
#   differ, which measures the truncation to singles.
# - The CAP and irECS absorb the particle; linear response gives cross-sections without propagation; the ion's
#   density matrix comes with every run.
# - Strong-field TDCIS of xenon near the giant resonance is not shown here: the library's runs saturate there, and
#   their comparison with RMT is not consistent (6 dB; a requested long run continues it).
# - Next: TDCIS in fields of any polarization and the entanglement of ion and photoelectron (10.9).
