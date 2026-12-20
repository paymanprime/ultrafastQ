# %% [markdown]
# The library's native 3D solver (`ultrafastq.tdse3d`) integrates the time-dependent Schrödinger equation of one
# active electron in a central potential $V(r)$, driven by a field along $z$. Because the field along $z$ conserves
# the magnetic quantum number $m$, the wave function is expanded in partial waves,
#
# $$\psi(\mathbf r, t) = \sum_{l=|m|}^{l_{\max}} \frac{\varphi_l(r,t)}{r}\, Y_{lm}(\theta,\phi),$$
#
# and the three-dimensional problem becomes one radial equation per $l$,
# $H_l = -\tfrac12 \partial_r^2 + l(l+1)/(2r^2) + V(r)$, coupled to its neighbours $l \pm 1$ only by the field.
# Everything later in this chapter rests on how well the radial axis is discretized. This notebook checks the two
# radial discretizations of the library on the one atom where every bound energy is known exactly: hydrogen, with
# $E_n = -1/(2n^2)$ hartree for every $l < n$.
#
# **You will learn**
# - how the uniform Numerov grid of Qprop (`RadialGrid`) and its bound states (`bound_states`) work, and that they
#   reproduce Qprop's own discretization;
# - the convergence orders of that grid (fourth order for $s$ states, third for $p$);
# - how the finite-element discrete-variable representation (`FEDVRGrid`) reaches machine precision with fewer points;
# - that the propagator keeps an eigenstate stationary, the first check of any time-dependent solver.
#
# Library modules used: `ultrafastq.tdse3d` (`grid`, `states`, `fedvr`, `solver`), `ultrafastq.benchmarks.runner`, `ultrafastq.viz`.

# %%
import json

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.tdse3d import (TDSE3D, Coulomb, FEDVRGrid, LibraryPulse, RadialGrid, bound_states,
                               fedvr_bound_states, graded_elements)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The Numerov grid and its bound states
#
# `RadialGrid(dr, r_max, z_origin)` holds the reduced radial functions at $r_j = j\,\Delta r$. The kinetic energy uses
# the Numerov scheme of Qprop (Bauer and Koval 2006): with $\Delta_2 = \mathrm{tridiag}(1,-2,1)/\Delta r^2$ and
# $M = \mathrm{tridiag}(1,10,1)/12$ the radial eigenproblem is $(-\tfrac12\Delta_2 + M V_l)\varphi = E M \varphi$,
# fourth-order accurate for smooth functions. For $l = 0$ the first diagonal elements are corrected so that the
# Coulomb cusp at the origin is handled (Qprop's corner correction, which needs the charge at the origin,
# `z_origin`). `bound_states` returns the lowest eigenpairs by shift-invert Lanczos. Here is the 1s energy at five
# grid spacings, with the values Qprop itself gives on the same grids (stored with the validation records).

# %%
from ultrafastq.benchmarks.runner import data_path

qprop = json.loads(data_path("ultrafastq/benchmarks/data/external/qprop_1s_energies.json").read_text())
qprop_1s = {float(k): v for k, v in qprop["energies_hartree"].items()}

spacings = (0.2, 0.15, 0.1, 0.05, 0.025)
e1s = {dr: bound_states(RadialGrid(dr, 200.0, 1.0), Coulomb(1.0), 0)[0][0] for dr in spacings}
print(f"{'dr (bohr)':>9s} {'points':>7s} {'E_1s (hartree)':>16s} {'E_1s + 1/2':>11s} {'Qprop':>11s}")
for dr in spacings:
    q = f"{qprop_1s[dr]:>11}" if dr in qprop_1s else ""             # the digits Qprop's run recorded
    print(f"{dr:9.3f} {RadialGrid(dr, 200.0).n:7d} {e1s[dr]:16.10f} {e1s[dr] + 0.5:11.2e} {q}")
print("source of the Qprop values:", qprop["code"], "-", qprop["program"])

# %% [markdown]
# Hydrogen as the `orbitals` view draws it, on the view's own FE-DVR grid (graded elements to 80 bohr; §3's grid
# runs to 200 bohr): the bound radial functions $u_{nl}$ for $n \le 3$ and $l \le 2$ at their levels ($-13.61$ eV
# for 1s), the continuum waves $\varepsilon s$ and $\varepsilon p$ at 13.6 eV, and their Coulomb phases, with no
# short-range phase for the pure Coulomb potential. §1 and §2 check the Numerov grid of the strong-field runs, which
# keeps its own figure.

# %%
viz.mechanism(name="orbitals", species="H")

# %% [markdown]
# The error falls by a factor of about 16 per halving of $\Delta r$: fourth order, as the scheme promises for the
# $s$ wave with the corner correction. The $p$ wave, which starts as $r^2$ at the origin, meets the uncorrected
# centrifugal term at the first grid point and converges at third order (a factor of 8). For $l \ge 2$ the function
# vanishes fast enough at the origin for fourth order to return. The cell computes the 1s, 2p and 3d errors and the
# ratio of successive errors.

# %%
dr_list = np.array([0.2, 0.1, 0.05, 0.025])
states = {"1s": (0, 1), "2p": (1, 2), "3d": (2, 3)}        # name: (l, n)
errors = {}
for name, (l, n) in states.items():
    errors[name] = np.array([abs(bound_states(RadialGrid(dr, 200.0, 1.0), Coulomb(1.0), l)[0][0] + 0.5 / n**2)
                             for dr in dr_list])
    ratios = errors[name][:-1] / errors[name][1:]
    print(f"{name}: errors {', '.join(f'{e:.2e}' for e in errors[name])} hartree;"
          f" ratio per halving {', '.join(f'{x:.1f}' for x in ratios)}")

fig, ax = plt.subplots()
for name, err in errors.items():
    ax.loglog(dr_list, err, "o-", label=name)
ax.loglog(dr_list, errors["1s"][0] * (dr_list / dr_list[0]) ** 4, "k:", label=r"$\propto \Delta r^4$")
ax.loglog(dr_list, errors["2p"][0] * (dr_list / dr_list[0]) ** 3, "k--", label=r"$\propto \Delta r^3$")
ax.set(xlabel=r"radial spacing $\Delta r$ (bohr)", ylabel=r"$|E - E_{\rm exact}|$ (hartree)",
       title="Convergence of the Numerov grid (hydrogen)")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 2. Every bound state up to n = 5
#
# On the production grid of the strong-field runs ($\Delta r = 0.1$ bohr, the grid rule of the Qprop campaigns that
# `auto_grid` encodes) all states with $n \le 5$ lie within $2\times10^{-5}$ hartree of the exact levels; above
# $l = 1$ the error is far smaller, because those states stay away from the origin.

# %%
grid = RadialGrid(0.1, 200.0, 1.0)
worst_numerov = 0.0
for l in range(5):
    E, _ = bound_states(grid, Coulomb(1.0), l, k=5 - l)
    exact = -0.5 / np.arange(l + 1, 6) ** 2
    worst_numerov = max(worst_numerov, float(np.max(np.abs(E - exact))))
    print(f"l = {l}: n = {l + 1}..5, largest |E - E_n| = {np.max(np.abs(E - exact)):.1e} hartree")
print(f"{grid.n} grid points, worst error {worst_numerov:.1e} hartree")

# %% [markdown]
# ## 3. The FE-DVR basis
#
# The finite-element discrete-variable representation (Rescigno and McCurdy, Phys. Rev. A 62, 032706 (2000)) cuts
# the radial axis into elements, each carrying the Gauss-Lobatto points of a polynomial of order `order`. The basis
# is orthonormal, potentials are diagonal, and the kinetic matrix is exact for the polynomials: a banded matrix.
# Elements of 2 bohr with ten points each give hydrogen's levels to round-off with fewer than half the points of the
# Numerov grid. `graded_elements` makes the elements small near the nucleus and large outside: the grid the heavy
# model atoms and the many-electron engines of this chapter use.

# %%
fe_uniform = FEDVRGrid(np.arange(0.0, 200.0 + 1e-9, 2.0), 10)
fe_graded = FEDVRGrid(graded_elements(200.0, inner=2.0, h_inner=0.2, h_outer=2.0), 10)
worst_fedvr = {}
for label, g in (("uniform elements of 2 bohr", fe_uniform), ("graded elements", fe_graded)):
    worst = 0.0
    for l in range(5):
        E, _ = fedvr_bound_states(g, Coulomb(1.0), l, k=5 - l)
        worst = max(worst, float(np.max(np.abs(E + 0.5 / np.arange(l + 1, 6) ** 2))))
    worst_fedvr[label] = worst
    print(f"FE-DVR, {label:27s}: {g.n:4d} points, n <= 5 and l <= 4 within {worst:.1e} hartree")
print(f"Numerov at dr = 0.1            : {grid.n:4d} points, within {worst_numerov:.1e} hartree")

# %% [markdown]
# The radial functions themselves are right too. The plot compares the computed 1s, 2s and 2p functions on the
# Numerov grid with the closed forms $P_{1s} = 2re^{-r}$, $P_{2s} = (r/\sqrt2)(1 - r/2)e^{-r/2}$ and
# $P_{2p} = r^2 e^{-r/2}/(2\sqrt6)$ (normalized as $\int |P|^2 dr = 1$).

# %%
r = grid.r
E0, P0 = bound_states(grid, Coulomb(1.0), 0, k=2)
E1, P1 = bound_states(grid, Coulomb(1.0), 1, k=1)
closed = {"1s": 2 * r * np.exp(-r), "2s": r / np.sqrt(2) * (1 - r / 2) * np.exp(-r / 2),
          "2p": r**2 * np.exp(-r / 2) / (2 * np.sqrt(6))}
computed = {"1s": P0[0], "2s": P0[1], "2p": P1[0]}
fig, ax = plt.subplots()
func_dev = {}
for name in ("1s", "2s", "2p"):
    sign = np.sign(np.dot(computed[name], closed[name]))
    func_dev[name] = float(np.max(np.abs(sign * computed[name] - closed[name])))
    ax.plot(r, sign * computed[name], label=f"{name} computed")
    ax.plot(r[::8], closed[name][::8], "k.", ms=2)
ax.plot([], [], "k.", label="closed forms")
ax.set(xlim=(0, 20), xlabel="r (bohr)", ylabel=r"reduced radial function $P(r)$ (bohr$^{-1/2}$)",
       title="Hydrogen's lowest radial functions")
ax.legend()
fig.tight_layout()
print("largest deviation from the closed forms:", {k: f"{v:.1e}" for k, v in func_dev.items()})

# %% [markdown]
# ## 4. A stationary state stays stationary
#
# `TDSE3D` propagates with a Strang splitting: a Crank-Nicolson step of each $H_l$ (the Cayley transform of the same
# Numerov Hamiltonian, so the norm is conserved exactly) around the field's coupling of $l$ and $l\pm1$. Without a
# field the ground state must stay in place, with only its phase turning. A zero-amplitude `LibraryPulse` over two
# optical cycles of 800-nm light (about 220 a.u. of time) checks this: the ground-state population and the norm stay
# 1 to round-off. The absorber, an imaginary potential $-i\,a\,((r-r_{\rm abs})/w)^{16}$ beyond $r_{\rm abs}$, does
# not touch a bound state that has died out long before it.

# %%
solver = TDSE3D(Coulomb(1.0), l_max=10, dr=0.1, r_abs=40.0, width=20.0)
run = solver.run(LibraryPulse(0.0, 0.057, 2.0), dt=0.05, pts_per_cycle=20, record_ground=True)
drift = float(np.max(np.abs(run["ground_population_t"] - 1)))
print(f"initial energy {solver.E_init:.8f} hartree; ground population after {run['t'][-1]:.0f} a.u.: "
      f"{run['ground_population']:.15f}")
print(f"largest change of the ground population on the way: {drift:.1e}; norm at the end {run['norm'][-1]:.15f}")

# %% [markdown]
# ## Checks
#
# The Numerov energies equal Qprop's discretization to its recorded digits; the 1s error converges at fourth order
# (ratio 14-18 per halving) and the 2p error at third order (ratio 6-10); the FE-DVR levels for $n \le 5$ are exact
# to $10^{-12}$; the computed radial functions match the closed forms; and the field-free run keeps the ground state.

# %%
assert all(abs(e1s[dr] - q) < 1e-6 for dr, q in qprop_1s.items())
r1s = errors["1s"][1] / errors["1s"][2]
r2p = errors["2p"][1] / errors["2p"][2]
assert 14 < r1s < 18 and 6 < r2p < 10
assert worst_numerov < 2e-5
assert max(worst_fedvr.values()) < 1e-12 and fe_uniform.n < grid.n / 2
assert max(func_dev.values()) < 1e-3
assert drift < 1e-10 and abs(run["norm"][-1] - 1) < 1e-10
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The library's Numerov grid is Qprop's: same energies, fourth-order convergence for $s$ states (third for $p$).
#   $\Delta r = 0.1$ bohr, the grid rule of the strong-field runs, puts hydrogen's levels within $2\times10^{-5}$
#   hartree.
# - The FE-DVR basis reaches round-off with 899 points to 200 bohr; graded elements carry the heavy atoms and the
#   many-electron engines later in this chapter.
# - The propagator leaves an eigenstate alone: the base of every strong-field run that follows.
# - Next: harmonics from hydrogen in 3D (10.2). For the one-dimensional TDSE and the strong-field approximation see
#   [chapter 6](../06_strong_field_quantum_optics/README.md); for units and scales,
#   [0.1 Getting started](../00_fundamentals/01_getting_started.ipynb).
