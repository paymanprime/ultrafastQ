# %% [markdown]
# The many-electron core of the library (`ultrafastq.manybody`) starts from the Hartree-Fock determinant of a
# closed-shell atom: every electron moves in the mean field of the others, with exchange between electrons of the same
# spin. For subshells $(n, l)$ filled with $q_{nl} = 2(2l+1)$ electrons and radial functions $P_{nl}(r)$, the orbitals
# of each $l$ are the lowest eigenvectors of the Fock operator (C. Froese Fischer, *The Hartree-Fock Method for
# Atoms*, 1977)
#
# $$F_l\,u = -\tfrac12 u'' + \frac{l(l+1)}{2r^2}u - \frac{Z}{r}u + V_H(r)\,u - (K_l u),$$
#
# with the Hartree potential $V_H$ of the total density and the exchange operator $K_l$, both from multipole
# integrals $Y^k(f, g; r)/r$. The library solves them on the FE-DVR grid of the 3D solver, graded for the nuclear
# charge, with an exact Poisson solver for the multipoles and DIIS acceleration of the self-consistent field. These
# orbitals are the reference of TDCIS, TD-CASSCF and the ionic coherences in the next notebooks.
#
# **You will learn**
# - how to run `hartree_fock` for the closed-shell atoms He, Be, Ne, Mg, Ar, Ca, Kr, Sr and Xe (or any nuclear
#   charge with a configuration);
# - how close it comes to the Hartree-Fock limit (Saito 2009) and to the virial theorem $-V/T = 2$;
# - Koopmans' ionization energies $-\varepsilon_{nl}$ against the measured ones;
# - the shell structure of the radial density, and the Poisson solver against a closed form.
#
# Library modules used: `ultrafastq.manybody.hartree_fock`, `ultrafastq.scenario` (the measured ionization
# potentials), `ultrafastq.viz`.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.manybody import (CLOSED_SHELL_CONFIGURATIONS, HF_REFERENCE, RadialPoisson, atomic_grid,
                                 hartree_fock)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
print("closed-shell atoms:", ", ".join(f"{s} (Z = {z})" for s, (z, _) in CLOSED_SHELL_CONFIGURATIONS.items()))

# %% [markdown]
# ## 1. Five atoms at the Hartree-Fock limit
#
# `hartree_fock(symbol)` builds the default grid (`atomic_grid`: a first element of $0.01/Z$ bohr at the nucleus,
# growing by 1.25 per element up to 2 bohr, ten Gauss-Lobatto points each, to 40 bohr), starts from the bare-nucleus
# orbitals and iterates until the energy changes by less than $10^{-10}$ hartree. `summary()` compares with the
# Hartree-Fock-limit energies of S. L. Saito, At. Data Nucl. Data Tables 95, 836 (2009), as tabulated in
# arXiv:2108.05850 (Waide, Green and Gribakin; a preprint in the library's provenance registry).

# %%
atoms, rows = {}, []
for symbol in ("He", "Ne", "Ar", "Kr", "Xe"):
    t0 = time.perf_counter()
    atoms[symbol] = hf = hartree_fock(symbol)
    s = hf.summary()
    rows.append((symbol, s["n_points"], hf.info["iterations"], s["E"], s["E_error"], s["virial_ratio"] - 2,
                 time.perf_counter() - t0))
print(f"{'atom':>4s} {'points':>6s} {'SCF':>4s} {'E (hartree)':>17s} {'E - E_limit':>11s} {'-V/T - 2':>9s} {'time':>6s}")
for symbol, n, it, E, dE, vir, sec in rows:
    print(f"{symbol:>4s} {n:6d} {it:4d} {E:17.9f} {dE:11.1e} {vir:9.1e} {sec:5.1f}s")
print("reference:", atoms["Xe"].summary()["reference"])
print("provenance of the table:", uq.provenance.status_of("2108.05850"))

# %% [markdown]
# Argon from this table as the `hf_orbitals` view draws the notebook's `HFAtom`: its occupied orbitals on the FE-DVR
# grid, their energies (§2's reference energies are in the table above), and Koopmans' $-\varepsilon$ of the 3s and
# 3p against the measured ionization energies (open markers).

# %%
viz.mechanism(atoms["Ar"], "hf_orbitals")

# %% [markdown]
# ## 2. Orbital energies and Koopmans' theorem
#
# The orbital energies of the outer subshells match the reference's six decimals. By Koopmans' theorem
# $-\varepsilon_{\rm HOMO}$ approximates the first ionization energy: the frozen orbitals overestimate it (no
# relaxation of the ion), and the missing correlation works the other way. The net error is 1.6 to 2.6 % for helium,
# argon, krypton and xenon, and 7.3 % for neon.

# %%
from ultrafastq.scenario import SPECIES

for symbol in ("Ar", "Xe"):
    hf = atoms[symbol]
    for (n, l), ref in HF_REFERENCE[symbol]["eps"].items():
        print(f"{symbol} {n}{'spdf'[l]}: {hf.energies[(n, l)]:12.6f} hartree (reference {ref:12.6f})")
print()
print(f"{'atom':>4s} {'HOMO':>5s} {'Koopmans':>9s} {'measured Ip':>11s} {'difference':>10s}")
koopmans_dev = {}
for symbol, hf in atoms.items():
    homo = max(hf.configuration, key=lambda nl: hf.energies[nl])
    ip = SPECIES[symbol]["Ip"]
    koopmans_dev[symbol] = -hf.energies[homo] / ip - 1
    name = f"{homo[0]}{'spdf'[homo[1]]}"
    print(f"{symbol:>4s} {name:>5s} {-hf.energies[homo]:9.4f} {ip:11.4f} {100 * koopmans_dev[symbol]:+9.1f}%")

# %% [markdown]
# ## 3. Shells
#
# The radial density $D(r) = \sum_{nl} q_{nl} P_{nl}(r)^2$ integrates to the number of electrons. On a logarithmic
# radius the shells of argon, krypton and xenon stand out as separate maxima: K, L, M, N (and O for xenon), each
# closer to the nucleus as $Z$ grows.

# %%
fig, ax = plt.subplots()
electrons = {}
for symbol in ("Ar", "Kr", "Xe"):
    hf = atoms[symbol]
    D = sum(2 * (2 * l + 1) * hf.radial_function(n, l) ** 2 for n, l in hf.configuration)
    electrons[symbol] = float(np.sum(D * hf.grid.W))                 # FE-DVR quadrature
    ax.semilogx(hf.r, D * hf.r, label=f"{symbol} ({electrons[symbol]:.6f} electrons)")
ax.set(xlim=(1e-3, 10), xlabel="r (bohr)", ylabel=r"$r\,D(r)$ (electrons per unit $\ln r$)",
       title="Shell structure from Hartree-Fock")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. The Poisson solver and other configurations
#
# The multipole integrals come from radial Poisson equations, solved exactly in the basis (one banded factorization
# per multipole $k$; McCurdy, Baertschy and Rescigno, J. Phys. B 37, R137 (2004)). For the density of a hydrogenic 1s
# orbital of charge $Z$ the Hartree potential is $1/r - (Z + 1/r)\,e^{-2Zr}$.
#
# A nuclear charge with an explicit configuration gives any closed-shell ion: the neon sequence Ne, Na$^+$,
# Mg$^{2+}$, Al$^{3+}$ binds its 2p electrons ever more strongly, and each converged determinant obeys the virial
# theorem.

# %%
Z = 3.0
grid = atomic_grid(Z, 30.0)
P1s = 2 * Z**1.5 * grid.r * np.exp(-Z * grid.r)
c1s = P1s * np.sqrt(grid.W)                                          # FE-DVR coefficients P(r_a) sqrt(W_a)
V0 = RadialPoisson(grid).potential(c1s, c1s, 0)
closed = 1 / grid.r - (Z + 1 / grid.r) * np.exp(-2 * Z * grid.r)
poisson_dev = float(np.max(np.abs(V0 - closed)))
print(f"Hartree potential of a 1s density (Z = {Z:.0f}): largest deviation from the closed form {poisson_dev:.1e}")

neon_conf = CLOSED_SHELL_CONFIGURATIONS["Ne"][1]
virials = {}
for Zion, name in ((10, "Ne"), (11, "Na+"), (12, "Mg2+"), (13, "Al3+")):
    ion = hartree_fock(Zion, configuration=neon_conf)
    virials[name] = ion.virial_ratio
    print(f"{name:>5s}: E = {ion.total_energy:12.6f} hartree, eps_2p = {ion.energies[(2, 1)]:8.4f}, "
          f"-V/T = {ion.virial_ratio:.9f}")

# %% [markdown]
# ## Checks
#
# Every atom within $10^{-8}$ hartree of the Hartree-Fock limit and its virial ratio within $10^{-7}$ of 2; the
# listed orbital energies within $10^{-6}$; Koopmans above the measured ionization potentials by at most 8 %; the densities
# integrate to $Z$; the Poisson solver within $10^{-10}$ of the closed form; the ions virial.

# %%
assert all(abs(dE) < 1e-8 and abs(vir) < 1e-7 for _, _, _, _, dE, vir, _ in rows)
assert all(abs(atoms[s].energies[nl] - ref) < 1e-6 for s in ("Ar", "Xe") for nl, ref in HF_REFERENCE[s]["eps"].items())
assert all(0 < d < 0.08 for d in koopmans_dev.values())
assert all(abs(electrons[s] - CLOSED_SHELL_CONFIGURATIONS[s][0]) < 1e-8 for s in electrons)
assert poisson_dev < 1e-10
assert all(abs(v - 2) < 1e-6 for v in virials.values())
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `hartree_fock` reaches the Hartree-Fock limit within a few $10^{-9}$ hartree for He to Xe in a few seconds,
#   with the virial theorem as an independent check.
# - Its orbitals and Fock operators are the reference of the correlated methods: TDCIS (10.8, 10.9, 10.10) and
#   TD-CASSCF (10.11). The same grid carries the SAE solver of 10.1-10.6, which makes the two directly comparable.
# - Koopmans' theorem overestimates the noble gases' ionization energies by 1.6 to 7.3 %; TDCIS adds the response of the
#   other electrons.
