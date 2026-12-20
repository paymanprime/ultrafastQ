# %% [markdown]
# A field along $z$ conserves the magnetic quantum number; a circularly polarized field does not. `VectorTDCIS`
# extends TDCIS to fields of any polarization: the particle of every hole carries all partial waves $(l, m)$,
# coupled by
#
# $$\mathbf E\cdot\mathbf r = r\Big[E_z\cos\theta + \tfrac{E_x - iE_y}{2}\sin\theta\,e^{i\phi}
# + \tfrac{E_x + iE_y}{2}\sin\theta\,e^{-i\phi}\Big],$$
#
# and the ion's dipole couples the holes. The particle moves in the Fock operator of the neutral atom, optionally with
# the monopole of its hole's charge (`ion_potential="monopole"`, which gives it the ion's $-1/r$ tail); the full
# particle-hole Coulomb coupling is not included in such fields.
#
# The physics example follows Ruberti, Averbukh and Mintert (Phys. Rev. X 14, 041042 (2024)): argon ionized by a
# circularly polarized pulse leaves an Ar$^+$ ion whose fine-structure state $|j, m_j\rangle$ is entangled with the
# photoelectron's spin, because the spin-orbit coupling of the 3p hole ties the hole's orbital motion to its spin.
# The density matrix of the ion and the photoelectron's spin then allows a Bell test: the CHSH value $S$ of its
# two-qubit reductions exceeds the classical bound 2.
#
# **You will learn**
# - how to run TDCIS in fields of any polarization, and the checks that anchor it (a field along $z$ is TDCIS, the two
#   helicities are mirror images, a circular field on one electron is the 3D TDSE);
# - the density matrix of the ion and the photoelectron's spin, its negativity and its largest CHSH value
#   (Horodecki's criterion);
# - the result of argon's Bell test, from a reduced run here and from the library's converged runs.
#
# Library modules used: `ultrafastq.manybody` (`tdcis_vector`, `tdcis`, `hartree_fock`), `ultrafastq.tdse3d.polarized`,
# `ultrafastq.benchmarks.runner` (the stored runs), `ultrafastq.viz`.

# %%
import json
import math
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.manybody import TDCIS, CentralPotentialReference, VectorTDCIS, hartree_fock, ion_spin_entanglement
from ultrafastq.tdse3d import Coulomb, FEDVRGrid, LibraryPulse
from ultrafastq.tdse3d.polarized import PolarizedAtom, PolarizedPulse
from ultrafastq.utils import HARTREE_EV
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The run of §2 as a setup: a circularly polarized pulse of 2-eV photons (620 nm, three cycles) on argon in the
# vector TDCIS (`VectorTDCIS`, Hartree–Fock to 40 bohr, the six spin-orbital 3p holes split by 0.1775 eV), and the
# ion and the photoelectron's spin, drawn with the method that collects their density matrix,
# `ion_spin_density_matrix`. The pulse's card prints the intensity of the circular field, $10^{14}$ W/cm²; each of
# its two components carries the $5\times10^{13}$ W/cm² that §2 quotes.

# %%
viz.setup(PolarizedPulse(math.sqrt(5e13 / 3.50944758e16) * math.sqrt(2.0), 2.0 / HARTREE_EV, 3.0, eps=1.0, helicity=1),
          VectorTDCIS(hartree_fock("Ar", r_max=40.0), holes=[(3, 1)], spin="spin_orbital",
                      splitting={(3, 1): 0.1775 / HARTREE_EV}, l_max=2, e_cut=3.0, cap=(30.0, 2e-3, 2),
                      ion_potential="monopole"),
          viz.modelled("ion and spin", by="ultrafastq.manybody.VectorTDCIS.ion_spin_density_matrix", glyph="electron_tof",
                       takes=("electron",), gives=("signal",)))

# %% [markdown]
# ## 1. The checks on one electron
#
# Hydrogen as a one-electron reference with one spin-orbital hole, $l_{\max} = 3$, two cycles at $\omega = 0.5$ a.u.
# and $E_0 = 0.05$ a.u. A field along $z$ must give the m-conserving TDCIS (same eigenbasis, same propagator); a
# field along $x$ the same run rotated; the two helicities of a circular field mirror images ($d_x$ equal, $d_y$
# opposite). The 3D TDSE in all $(l, m)$ on the same FE-DVR grid (`tdse3d.polarized.PolarizedAtom`, a split-step
# propagator) is an independent route: the difference must fall as $\Delta t^2$.

# %%
bounds = np.arange(0.0, 30.0 + 1e-9, 2.0)
reference = CentralPotentialReference(Coulomb(1.0), FEDVRGrid(bounds, 10))
E0, w, L = 0.05, 0.5, 3
linear = LibraryPulse(E0, w, 2.0)
n_t = 40
n_sub = int(np.ceil(linear.tau / n_t / 0.32 - 1e-9))
steps = np.arange(n_t * n_sub + 1) * (linear.tau / n_t / n_sub)

tdcis = TDCIS(reference, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=L, e_cut=30.0)
d_lin = tdcis.run(linear, steps, observe_every=n_sub)["dipole"][:n_t]
vt = VectorTDCIS(reference, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", l_max=L, e_cut=30.0)
Ez = vt.run(None, steps, observe_every=n_sub, field=lambda x: (0.0, 0.0, float(linear.field(np.array([x]))[0])))
Ex = vt.run(None, steps, observe_every=n_sub, field=lambda x: (float(linear.field(np.array([x]))[0]), 0.0, 0.0))
dz, dx = Ez["dipole"][:n_t], Ex["dipole"][:n_t]
scale = float(np.abs(d_lin).max())
dev_z = max(float(np.abs(dz[:, 2] - d_lin).max()), float(np.abs(dz[:, :2]).max())) / scale
dev_x = max(float(np.abs(dx[:, 0] - dz[:, 2]).max()), float(np.abs(dx[:, 1:]).max())) / scale
print(f"field along z against TDCIS: {dev_z:.1e}; field along x against the z run rotated: {dev_x:.1e}")

plus, minus = PolarizedPulse(E0, w, 2.0, eps=1.0, helicity=1), PolarizedPulse(E0, w, 2.0, eps=1.0, helicity=-1)
d_plus = vt.run(plus, steps, observe_every=n_sub)["dipole"][:n_t]
d_minus = vt.run(minus, steps, observe_every=n_sub)["dipole"][:n_t]
mirror = max(float(np.abs(d_plus[:, 0] - d_minus[:, 0]).max()),
             float(np.abs(d_plus[:, 1] + d_minus[:, 1]).max())) / float(np.abs(d_plus).max())
print(f"helicities: mirror images within {mirror:.1e}")

errs, dts = [], []
for dt in (0.1, 0.05):
    r = PolarizedAtom(Coulomb(1.0), l_max=L, bounds=bounds, order=10, r_abs=30.0, width=1.0).run(
        plus, dt=dt, pts_per_cycle=n_t // 2)
    errs.append(float(np.max(np.abs(r["dipole"] - d_plus))))
    dts.append(float(r["dt"]))
order = math.log(errs[0] / errs[1]) / math.log(dts[0] / dts[1])
print(f"circular field, VectorTDCIS against the 3D TDSE: {errs[0]:.2e} and {errs[1]:.2e} at dt = "
      f"{dts[0]:.3f} and {dts[1]:.3f}: order {order:.3f}")

# %% [markdown]
# ## 2. Argon in a circularly polarized pulse
#
# The pulse of Ruberti et al.: 2-eV photons (620 nm), $5\times10^{13}$ W/cm² per component, three cycles with a
# $\sin^2$ envelope, circularly polarized in the $xy$ plane. Argon's six 3p electrons give six spin-orbital holes
# $|3p\,j\,m_j\rangle$, split by the ion's fine structure (0.1775 eV between $^2P_{1/2}$ and $^2P_{3/2}$). This is a
# reduced run: Hartree-Fock to 40 bohr, particle waves $l \le 2$ below 3 hartree, a quadratic CAP from 30 bohr,
# steps of 0.4 a.u. (under a minute). The library's runs use 60 bohr, $l \le 6$ and 8, 4 hartree and steps of 0.2
# a.u. (25 and 63 minutes).
#
# At the end, `ion_spin_density_matrix` collects the particle's states of positive energy (the photoelectron),
# traced over its orbital motion, into the density matrix of the ion's hole and the electron's spin (12 x 12).
# `ion_spin_entanglement` gives the negativity of its partial transpose over the spin and the largest CHSH value of
# its two-qubit reductions onto any two holes, $S = 2\sqrt{t_1 + t_2}$ from the correlation matrix
# $T_{ij} = \mathrm{Tr}\,\rho\,\sigma_i\otimes\sigma_j$ (Horodecki, Horodecki and Horodecki, Phys. Lett. A 200, 340
# (1995)).

# %%
EV = HARTREE_EV
t0 = time.perf_counter()
argon = hartree_fock("Ar", r_max=40.0)
ar_vt = VectorTDCIS(argon, holes=[(3, 1)], spin="spin_orbital", splitting={(3, 1): 0.1775 / EV}, l_max=2, e_cut=3.0,
                    cap=(30.0, 2e-3, 2), ion_potential="monopole")
w_ar = 2.0 / EV
E0_ar = math.sqrt(5e13 / 3.50944758e16) * math.sqrt(2.0)       # PolarizedPulse divides by sqrt 2 at eps = 1
circ = PolarizedPulse(E0_ar, w_ar, 3.0, eps=1.0, helicity=1)
t_ar = np.linspace(0.0, circ.tau, int(round(circ.tau / 0.4)) + 1)
run_ar = ar_vt.run(circ, t_ar, observe_every=len(t_ar) // 50)
den = ar_vt.ion_spin_density_matrix(run_ar["state"])
ent = ion_spin_entanglement(den["rho"], len(ar_vt.holes))
print(f"CIS dimension {ar_vt.dim}, {len(t_ar) - 1} steps, {time.perf_counter() - t0:.0f} s")
print(f"ionized (positive-energy particle) {den['trace']:.3e}; negativity {ent['negativity']:.4f}; "
      f"largest CHSH value S = {ent['chsh_max']:.4f}")
a, b, weight = ent["pair"]
print(f"the best pair of holes: {ar_vt.holes[a].label} and {ar_vt.holes[b].label} ({100 * weight:.0f} % of the ions)")

# %% [markdown]
# The holes and channels of this run as the `tdcis_channels` view draws `ar_vt`: the six spin-orbital holes, the
# $3p_{3/2}^{-1}$ and $3p_{1/2}^{-1}$ levels 0.1775 eV apart at their Koopmans energies against the measured
# thresholds, and the particle waves of each channel up to $l = 2$.

# %%
viz.mechanism(ar_vt, "tdcis_channels")

# %% [markdown]
# Where the ionization went: the populations of the ion's $(j, m_j)$ states, the photoelectron's spin polarization
# along the propagation axis, and the share of each orbital $m_l$ of the hole. The pulse rotates with helicity $+1$,
# and the hole is mostly $m_l = -1$: the electron that left rotated against the field. This preference of circular
# fields for counter-rotating electrons is what imprints the hole's orbital state, and through the spin-orbit
# coupling its spin.

# %%
rho = den["rho"] / den["trace"]
labels = den["labels"]
spin_pol = float(np.real(sum(rho[k, k] * (1 if s > 0 else -1) for k, (_, s) in enumerate(labels))))
hole_pop = {}
for k, (lab, s) in enumerate(labels):
    hole_pop[lab] = hole_pop.get(lab, 0.0) + float(np.real(rho[k, k]))
m_share = {-1: 0.0, 0: 0.0, 1: 0.0}
for I, h in enumerate(ar_vt.holes):
    p_I = sum(float(np.real(rho[2 * I + s, 2 * I + s])) for s in range(2))
    for sigma, m_l, amp in h.components:
        if amp != 0.0:
            m_share[int(m_l)] += p_I * amp**2
print(f"photoelectron spin polarization {spin_pol:+.3f}; orbital m_l shares of the hole: "
      + ", ".join(f"{m:+d}: {v:.3f}" for m, v in m_share.items()))

# %% [markdown]
# ## 3. The converged result
#
# The library's runs at $l_{\max} = 6$ and 8 (record `vector_tdcis`, stored with the library) agree to $10^{-4}$ in
# $S$ and within 7 % in the ionization, the record's criterion for convergence (0.05 and 10 %): $S = 2.732$. The
# reduced run lands about 0.01 below it, while its ionization is a third too high: the normalized state of ion and
# spin is set by the angular algebra of the 3p shell, the yield by the continuum.
#
# What this is and is not: the library's $S$ is for photoelectrons integrated over energy and angle, without the
# particle-hole Coulomb coupling beyond the hole's monopole. Ruberti et al. report $S$ up to 2.17 with the
# photoelectron energy selected and 2.45 with energy and angle (R-matrix with time dependence, RMT, with full
# coupling): a different observable, not a number to compare with. RMT's relativistic inner region, which the
# library's own comparison would need, is distributed by its authors with a password and is not available.

# %%
from ultrafastq.benchmarks.runner import data_path

stored = json.loads(data_path("ultrafastq/benchmarks/data/vector_tdcis.json").read_text())
for key in ("argon_l6", "argon_l8"):
    s = stored[key]
    print(f"l_max {s['l_max']}: dimension {s['dim']:6d}, ionized {s['ionized']:.3e}, negativity {s['negativity']:.4f}, "
          f"S = {s['chsh_max']:.4f}, spin polarization {s['spin_polarization']:+.3f}, run time {s['runtime_s'] / 60:.0f} min")
l6, l8 = stored["argon_l6"], stored["argon_l8"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
names = list(hole_pop)
ax1.bar(range(len(names)), [hole_pop[n] for n in names], color="C0", label="reduced run (live)")
ax1.plot(range(len(names)), [l8["hole_populations"][n] for n in names], "ko", label="l_max 8 (stored)")
ax1.set_xticks(range(len(names)))
ax1.set_xticklabels([n.replace("3p", "").replace(" mj=", "\n") for n in names], fontsize=8)
ax1.set(ylabel="population of the ion state", title=r"Ar$^+$ $(j, m_j)$ after the pulse")
ax1.legend(fontsize=8)
values = [ent["chsh_max"], l6["chsh_max"], l8["chsh_max"]]
ax2.bar([0, 1, 2], values, color=["C0", "C1", "C1"])
ax2.axhline(2.0, color="k", ls="--", lw=1, label="local realism: S = 2")
ax2.axhline(2 * math.sqrt(2), color="k", ls=":", lw=1, label=r"quantum bound $2\sqrt{2}$")
ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels(["reduced\n(live)", "l_max 6\n(stored)", "l_max 8\n(stored)"])
ax2.set(ylim=(1.5, 3.3), ylabel="largest CHSH value S", title="Bell test of ion and photoelectron spin")
ax2.legend(fontsize=8, loc="upper center", ncol=2)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The polarized TDCIS against the m-conserving one and its rotation ($10^{-12}$), the helicity mirror ($10^{-12}$),
# second order against the 3D TDSE; argon's stored runs converged by the record's criterion with $S = 2.732$; the
# reduced run's $S$ within 0.02 of it and above 2, its negativity within 0.01; a positive-definite, unit-trace
# density matrix; the counter-rotating $m_l = -1$ hole dominant.

# %%
assert dev_z < 1e-12 and dev_x < 1e-12 and mirror < 1e-12
assert abs(order - 2) < 0.05 and errs[1] < 1e-4 * float(np.abs(d_plus).max())
assert abs(l8["chsh_max"] - l6["chsh_max"]) < 0.05 and abs(l8["ionized"] / l6["ionized"] - 1) < 0.1
assert abs(l8["chsh_max"] - 2.732) < 0.001
assert abs(ent["chsh_max"] - l8["chsh_max"]) < 0.02 and ent["chsh_max"] > 2.0
assert abs(ent["negativity"] - l8["negativity"]) < 0.01
assert np.linalg.eigvalsh(0.5 * (rho + rho.conj().T)).min() > -1e-10 and abs(np.trace(rho).real - 1) < 1e-12
assert m_share[-1] > 0.5
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `VectorTDCIS` runs TDCIS in fields of any polarization; along $z$ it is TDCIS, on one electron it is the 3D TDSE.
# - Circularly polarized light ionizes argon's counter-rotating 3p electrons first, and the ion's spin-orbit coupling
#   entangles the ion's fine-structure state with the photoelectron's spin: the reductions violate the CHSH
#   inequality, $S = 2.732$ in the library's converged runs.
# - The 3D TDSE in fields of any polarization, two-colour fields and their selection rules are in
#   [chapter 9](../09_structured_and_chiral_fields/README.md). Next: the coherence of an ion's fine-structure states,
#   probed by attosecond transient absorption (10.10).
