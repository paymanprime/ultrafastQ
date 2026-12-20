# %% [markdown]
# The dipole approximation drops the spatial variation of the laser field, $E(t - x/c) \approx E(t)$, and with it the
# magnetic field: light then carries energy but no momentum to the atom. Each absorbed photon brings momentum
# $\hbar\omega/c$ along the propagation direction $x$, and the electron and the ion share it. To first order in $1/c$
# the field adds two terms to the length-gauge Hamiltonian (field along $z$, propagating along $x$, electron charge
# $-1$):
#
# $$H_{\rm ND}(t) = \tfrac12\,\mathbf B(t)\cdot\mathbf L - \frac{(\hat{\mathbf k}\cdot\mathbf r)(\mathbf r\cdot\dot{\mathbf E})}{2c}
# = -\frac{E(t)}{2c}\,L_y - \frac{x\,z\,\dot E(t)}{2c},$$
#
# the magnetic dipole and the electric quadrupole term. They change $m$ by $\pm1$, so the solver keeps the channels
# $|m| \le 1$ (`NondipoleAtom`, on the FE-DVR grid). Ehrenfest's theorem then gives an exact balance: the momentum
# the field transfers to electron and ion together is the absorbed energy over $c$,
#
# $$P_e + P_{\rm ion} = \frac{W}{c}, \qquad P_{\rm ion} = \int \langle \partial_x V\rangle\,dt,
# \qquad W = -\int E(t)\,\frac{d\langle z\rangle}{dt}\,dt .$$
#
# **You will learn**
# - how to run the 3D TDSE with the first-order nondipole terms (`tdse3d.NondipoleAtom`) and switch each term;
# - the photon-momentum identity: exact for the magnetic term, converging with the partial waves for the quadrupole;
# - the $1/c^2$ law of the $m = \pm1$ populations and the dipole limit;
# - the photoelectron's share of $I_p/c$ at 800 nm, converged on the cluster, against the nondipole SFA.
#
# Library modules used: `ultrafastq.tdse3d.nondipole3d`, `ultrafastq.tdse3d.polarized` (the pulse),
# `ultrafastq.benchmarks.runner` (the stored cluster results), `ultrafastq.viz`.

# %%
import json
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.tdse3d import NondipoleAtom
from ultrafastq.tdse3d.nondipole3d import C_LIGHT
from ultrafastq.tdse3d.polarized import PolarizedPulse
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}; c = {C_LIGHT} a.u.")

# %% [markdown]
# ## 1. One run with both terms
#
# Hydrogen in two cycles of 400-nm light ($\omega = 0.114$ a.u.) with $E_0 = 0.05$ a.u., on FE-DVR elements of 2
# bohr to 60 bohr, $l_{\max} = 6$. The run accumulates $W$ and $P_{\rm ion}$ at every step and returns the electron's
# momentum $P_e = \langle p_x\rangle$ after the pulse, the defect of the identity, and the populations of each $m$.
# `terms` selects the nondipole terms; `c=None` is the dipole approximation.

# %%
def run(l_max, terms=("magnetic", "quadrupole"), c=C_LIGHT):
    atom = NondipoleAtom(l_max=l_max, m_max=1, c=c, bounds=np.arange(0.0, 60.0 + 1e-9, 2.0), r_abs=50.0, width=10.0)
    atom.terms = tuple(terms)
    return atom.run(PolarizedPulse(0.05, 0.114, 2.0), dt=0.1, pts_per_cycle=40)


t0 = time.perf_counter()
both6 = run(6)
print(f"{time.perf_counter() - t0:.1f} s: W = {both6['W']:.6e} hartree (absorbed energy from <H0>: "
      f"{both6['W_energy']:.6e})")
print(f"P_e = {both6['P_e']:.4e}, P_ion = {both6['P_ion']:.4e}, W/c = {both6['W'] / C_LIGHT:.4e} a.u.")
print(f"(P_e + P_ion)/(W/c) = {(both6['P_e'] + both6['P_ion']) / (both6['W'] / C_LIGHT):.4f}; "
      f"populations of m = -1, 0, +1: {np.array2string(both6['pop_m'][-1], precision=3)}")

# %% [markdown]
# The run of this section as a setup: two cycles of 400-nm light ($E_0 = 0.05$ a.u., linear) on hydrogen in the
# nondipole 3D solver `NondipoleAtom` ($l_{\max} = 6$, $|m| \le 1$, FE-DVR elements of 2 bohr to 60 bohr), with the
# magnetic and the quadrupole terms at the speed of light $c = 137.036$ a.u.

# %%
viz.setup(PolarizedPulse(0.05, 0.114, 2.0),
          NondipoleAtom(l_max=6, m_max=1, c=C_LIGHT, bounds=np.arange(0.0, 60.0 + 1e-9, 2.0), r_abs=50.0, width=10.0))

# %% [markdown]
# ## 2. The identity against the partial waves
#
# Each term transfers half of the photon momentum. The magnetic term $L_y$ acts within each $l$ and commutes with the
# truncation of the partial waves, so its half of the identity, $(P_e + P_{\rm ion})/(W/2c)$, holds at any $l_{\max}$.
# The quadrupole term $r^2\,\Omega$ couples $l$ to $l \pm 2$ and grows with $r$: it needs the partial waves that the
# outer part of the wave function occupies, and its half converges as $l_{\max}$ grows. Together they meet
# $W/c$ within 0.6 % at $l_{\max} = 20$ (record `nondipole_3d`).

# %%
cases = [(6, ("magnetic",)), (6, ("quadrupole",)), (10, ("quadrupole",)), (20, ("quadrupole",)),
         (6, ("magnetic", "quadrupole")), (10, ("magnetic", "quadrupole")), (20, ("magnetic", "quadrupole"))]
ratio = {}
print(f"{'l_max':>5s} {'terms':>20s} {'(P_e + P_ion) / (its share of W/c)':>36s}")
for l_max, terms in cases:
    r = both6 if (l_max, terms) == (6, ("magnetic", "quadrupole")) else run(l_max, terms)
    share = 0.5 if len(terms) == 1 else 1.0                     # each term carries half of the photon momentum
    key = (l_max, "+".join(terms))
    ratio[key] = (r["P_e"] + r["P_ion"]) / (share * r["W"] / C_LIGHT)
    print(f"{l_max:5d} {key[1]:>20s} {ratio[key]:36.4f}")

# %% [markdown]
# ## 3. The 1/c² law and the dipole limit
#
# Starting from $m = 0$, the nondipole terms put amplitudes of order $1/c$ into $m = \pm1$, so those populations grow
# as $1/c^2$: doubling $c$ divides them by four. Without the terms (`c=None`) the field along $z$ conserves $m$, and
# the $m = \pm1$ channels stay empty.

# %%
double_c = run(6, c=2 * C_LIGHT)
dipole = run(6, c=None)
pop_c = both6["pop_m"][-1][[0, 2]].sum()
pop_2c = double_c["pop_m"][-1][[0, 2]].sum()
print(f"m = +-1 population: {pop_c:.4e} at c, {pop_2c:.4e} at 2c, ratio {pop_c / pop_2c:.4f} (1/c^2 law: 4)")
print(f"dipole approximation: m = +-1 population {dipole['pop_m'][-1][[0, 2]].sum():.1e}")

# %% [markdown]
# ## 4. The photoelectron's share at 800 nm
#
# In tunnel ionization the electron receives the momentum of the photons it absorbed beyond its kinetic share,
# $\langle p_x\rangle = \langle E_{\rm kin}\rangle/c + r\,I_p/c$. The fraction $r$ of the binding energy's momentum
# given to the electron is a known strong-field question: Klaiber et al. (2013) find $r = 1/3$ at the peak of the
# distribution in the tunnelling limit, Chelkowski et al. (2014) about 0.3 on average, and the library's nondipole
# SFA (`strong_field.nondipole`) 0.22. `NondipoleAtom.photon_momentum_share` computes $r$ from the momentum of the
# atom (the ion's and the bound electron's), which does not need the photoelectrons on the grid.
#
# At 800 nm this needs $l_{\max} \ge 60$ on boxes of 1,000 bohr that keep every photoelectron: hours per run, so the
# converged values come from the cluster (record `photon_momentum_share`), stored with the library. Every check
# stated before those runs passed: the momentum balance within 1 %, the share from $l_{\max}$ 60 to 80 within 0.02,
# $|m| \le 2$ against $|m| \le 1$ within 0.01. The 3D share is far below the SFA's; the consistency cell
# `nondipole-3d-longitudinal` documents the difference.

# %%
from ultrafastq.benchmarks.runner import data_path

pc3 = json.loads(data_path("ultrafastq/benchmarks/data/long_runs/2026-11-03_independent_codes.json").read_text())["pc3"]
print("checks of the cluster runs:", pc3["checks"])
print(f"share change l_max 60 -> 80: {pc3['l_max_change']['1e+14']:.4f} (1e14), {pc3['l_max_change']['2e+14']:.4f} (2e14); "
      f"|m| <= 2 against <= 1: {pc3['m_max_change']:.4f}")
best = {}
for case in pc3["cell"]["by_case"]:
    key = (case["wavelength"], case["intensity"])
    if key not in best or case["l_max"] > best[key]["l_max"]:
        best[key] = case
for (lam, inten), case in sorted(best.items()):
    print(f"{lam:6.0f} nm {inten:8.1e} W/cm^2, l_max {case['l_max']:3d}: share 3D {case['share_3d']:+.3f}, "
          f"SFA {case['share_sfa']:.3f}")

at800 = sorted((k[1], v) for k, v in best.items() if k[0] == 800.0)
fig, ax = plt.subplots()
ax.plot([i for i, _ in at800], [v["share_3d"] for _, v in at800], "o-", label="3D TDSE (cluster, converged)")
ax.plot([i for i, _ in at800], [v["share_sfa"] for _, v in at800], "s--", label="nondipole SFA")
ax.axhline(0.3, color="k", ls=":", lw=1, label="Chelkowski et al. 2014 (mean)")
ax.set(xlabel="peak intensity (W/cm$^2$)", ylabel=r"share $r$ of $I_p/c$", title="Hydrogen, 800 nm, four cycles")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The nondipole SFA behind the plot's dashed line, as the `nondipole_momentum` view draws it for hydrogen at 800 nm,
# $10^{14}$ W/cm², four cycles of linear light: the longitudinal momentum along the light-front ridge, with its
# offset $I_p/3c$ at the radial peak (Klaiber et al.'s share 1/3). Its badge, ✕ outside validity, says that at
# $\gamma = 1.07$ hydrogen lies outside the tunnelling domain ($\gamma < 1$) in which the model's ridge holds. The
# 3D share of the cluster runs is far below the SFA's, as the plot shows.

# %%
viz.mechanism(name="nondipole_momentum", Ip=0.5, omega=0.057, intensity_wcm2=1e14, n_cycles=4, ellipticity=0.0)

# %% [markdown]
# ## Checks
#
# The magnetic half exact within 1 % at $l_{\max} = 6$; both terms within 1 % at $l_{\max} = 20$ and closer than at
# 6; the quadrupole half converging; the $1/c^2$ law within 1 %; no $m = \pm1$ population in the dipole limit; and the
# stored cluster runs' checks all passed.

# %%
assert abs(ratio[(6, "magnetic")] - 1) < 0.01
assert abs(ratio[(20, "magnetic+quadrupole")] - 1) < 0.01
assert abs(ratio[(20, "magnetic+quadrupole")] - 1) < abs(ratio[(6, "magnetic+quadrupole")] - 1)
assert abs(ratio[(20, "quadrupole")] - 1) < abs(ratio[(6, "quadrupole")] - 1)
assert abs(pop_c / pop_2c / 4 - 1) < 0.01
assert dipole["pop_m"][-1][[0, 2]].sum() < 1e-25
assert all(pc3["checks"].values()) and best[(800.0, 1e14)]["share_3d"] < best[(800.0, 1e14)]["share_sfa"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `NondipoleAtom` adds the magnetic and quadrupole terms of $A(t - x/c)$ to the 3D TDSE; the photon-momentum identity
#   $P_e + P_{\rm ion} = W/c$ is the check (exact for the magnetic term, converging for the quadrupole term).
# - The $m = \pm1$ channels open as $1/c^2$.
# - At 800 nm the converged 3D share of $I_p/c$ is 0.032 at $10^{14}$ W/cm², against the SFA's 0.22: a documented
#   difference between the models, decided by runs the library stores with their convergence checks.
# - The nondipole SFA itself (photon-momentum shifts of photoelectron distributions, for any ellipticity) belongs to
#   [chapter 6](../06_strong_field_quantum_optics/README.md). Next: many-electron atoms (10.7).
