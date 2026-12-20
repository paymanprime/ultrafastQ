# %% [markdown]
# In two dimensions a band insulator can carry a quantized Hall conductance without a magnetic field. The integer is
# the Chern number of the occupied bands, $C = \frac{1}{2\pi}\int_\mathrm{BZ}\Omega(k)\,d^2k$, the flux of the Berry
# curvature through the zone (Thouless, Kohmoto, Nightingale and den Nijs, TKNN, 1982): $\sigma_{xy} = C\,e^2/h$, i.e.
# a current per cell $j_y = C\,A_\mathrm{cell}E_x/2\pi$ in atomic units. The sign of $C$ is a convention: the library
# takes $\Omega = \partial_{k_x}A_y - \partial_{k_y}A_x$ with the connection $A = i\langle u|\nabla_k u\rangle$ and
# integrates in Cartesian momenta, so that $C$ does not depend on the order in which a model lists its lattice
# vectors and the Hall current of the library's solvers (electron charge $-1$) has the sign of $C$. On a ribbon, $|C|$ chiral states cross the
# bulk gap on each edge. Haldane's model (Phys. Rev. Lett. 61, 2015 (1988)) is the honeycomb with a staggered
# potential $M$ and complex next-nearest-neighbour hoppings $t_2e^{i\phi}$; the Kane-Mele model (Phys. Rev. Lett. 95,
# 226801 (2005)) is two time-reversed copies of it, one per spin, with a spin Chern number instead.
#
# **You will learn**
# - Chern numbers from the gauge-invariant link variables of Fukui, Hatsugai and Suzuki, and the phase diagram of the
#   Haldane model;
# - the Qi-Wu-Zhang model and the spin Chern number of the Kane-Mele model;
# - ribbons with explicit edges and the bulk-boundary correspondence;
# - the quantized Hall response, recovered from the time-dependent SBE of notebook 4.2.
#
# Library modules used: `ultrafastq.solids.topology`, `ultrafastq.solids.topological_models`, `ultrafastq.solids.sbe`, `ultrafastq.viz`.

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
# ## 1. The Haldane model and its Chern number
#
# `haldane(t1, t2, phi, M, d)` builds the model as a `TightBinding` on the honeycomb (nearest-neighbour distance $d$).
# `chern_number` computes the Chern number of the chosen bands on an $N\times N$ grid from link variables, so the
# result is an integer up to round-off as soon as the grid resolves the curvature. The lower band has
# $C = -\mathrm{sign}(\sin\phi)$ for $|M| < 3\sqrt3\,t_2|\sin\phi|$ ($C = -1$ at $\phi = +\pi/2$) and $C = 0$ otherwise.

# %% [markdown]
# The model of this notebook as `lattice` draws it: the Haldane model with $t_1 = 1$, $t_2 = 0.1$, $\phi = \pi/2$
# and $M = 0.3$ (in units of $t_1$, here 1 hartree) on a patch of the honeycomb, the A and B orbitals joined by the
# real nearest-neighbour hoppings $t_1$ (solid) and the complex second-neighbour hoppings $t_2 e^{\pm i\phi}$
# (dashed). Its check: the Chern number of the lower band, $-1$, an integer to round-off on a 24 × 24 grid.

# %%
from ultrafastq.solids import haldane

viz.mechanism(haldane(1.0, 0.1, np.pi / 2, 0.3), "lattice")

# %%
from ultrafastq.solids import chern_number, haldane

points = ((np.pi / 2, 0.3, -1), (-np.pi / 2, 0.3, 1), (np.pi / 2, 0.8, 0), (np.pi / 3, 0.4, -1), (np.pi / 3, 0.5, 0))
dev_C = 0.0
for phi, M, expected in points:
    C = chern_number(haldane(1.0, 0.1, phi, M), n_k=24, bands=[0])
    dev_C = max(dev_C, abs(C - expected))
    print(f"phi = {phi / np.pi:+.3f} pi, M = {M}: C = {C:+.6f} (expected {expected:+d}; boundary at |M| = {3 * np.sqrt(3) * 0.1 * abs(np.sin(phi)):.3f})")

phis = np.linspace(-np.pi, np.pi, 41)
Ms = np.linspace(-0.8, 0.8, 33)
Cmap = np.array([[chern_number(haldane(1.0, 0.1, ph, M), n_k=12, bands=[0]) for ph in phis] for M in Ms])
fig, ax = plt.subplots()
im = ax.pcolormesh(phis / np.pi, Ms, np.round(Cmap), cmap="coolwarm", vmin=-1.5, vmax=1.5, shading="nearest")
ax.plot(phis / np.pi, 3 * np.sqrt(3) * 0.1 * np.abs(np.sin(phis)), "k--", lw=1)
ax.plot(phis / np.pi, -3 * np.sqrt(3) * 0.1 * np.abs(np.sin(phis)), "k--", lw=1, label=r"$|M| = 3\sqrt{3}\,t_2|\sin\phi|$")
fig.colorbar(im, ax=ax, ticks=[-1, 0, 1], label="Chern number")
ax.set(xlabel=r"$\phi/\pi$", ylabel=r"$M$ (units of $t_1$)", title=r"Haldane model, $t_2 = 0.1\,t_1$ ($12\times12$ grid)")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()

# %% [markdown]
# Its zone as `brillouin_zone` draws it: the gap between the two bands over a 9 × 9 Monkhorst-Pack grid folded into
# the hexagon (an odd grid divisible by three holds Γ, K and K′), in eV for $t_1$ = 1 hartree. The gap is smallest
# at K, $2|M - 3\sqrt3\,t_2\sin\phi| = 0.44\,t_1$ = 11.95 eV, against $1.64\,t_1$ at K′: the mass term and the flux
# compete in one valley and add in the other. The view's check: the zone's area equals the reciprocal cell's.

# %%
viz.mechanism(haldane(1.0, 0.1, np.pi / 2, 0.3), "brillouin_zone", n_grid=9)

# %% [markdown]
# ## 2. Qi-Wu-Zhang and Kane-Mele
#
# The Qi-Wu-Zhang model $H = t[\sin k_x\sigma_x + \sin k_y\sigma_y + (m + \cos k_x + \cos k_y)\sigma_z]$ on a square
# lattice is a Chern insulator for $0 < |m| < 2$: its lower band has $C = -1$ for $0 < m < 2$ and $C = +1$ for
# $-2 < m < 0$. The Kane-Mele model
# without Rashba coupling keeps the spin $S_z$: each spin block is a Haldane model with $t_2e^{i\phi} = \pm i\lambda_{SO}$,
# the total Chern number vanishes (time reversal), and the spin Chern number $(C_\uparrow - C_\downarrow)/2$ is $\pm1$
# for a staggered potential $\lambda_v < 3\sqrt3\,\lambda_{SO}$ and 0 above; its parity is the $\mathbb{Z}_2$ index.

# %%
from ultrafastq.solids import kane_mele, qi_wu_zhang, spin_chern_number

qwz = {m: chern_number(qi_wu_zhang(m), n_k=24, bands=[0]) for m in (-3.0, -1.0, 1.0, 3.0)}
print("Qi-Wu-Zhang:", {m: round(C, 6) for m, C in qwz.items()})
spin = {lv: spin_chern_number(1.0, 0.06, lv, n_k=24) for lv in (0.1, 0.4)}
C_total = chern_number(kane_mele(1.0, 0.06, 0.1), n_k=24, bands=[0, 1])
print(f"Kane-Mele, lambda_SO = 0.06 (critical lambda_v = {3 * np.sqrt(3) * 0.06:.3f}): spin Chern number "
      f"{spin[0.1]:+.6f} at lambda_v = 0.1, {spin[0.4]:+.6f} at 0.4; total Chern number {C_total:+.1e}")

# %% [markdown]
# ## 3. Ribbons and the bulk-boundary correspondence
#
# `ribbon(model, n_rows)` cuts a two-dimensional model into a strip periodic along one lattice vector and `n_rows` cells
# wide (zigzag edges for the honeycomb), keeping the row of every orbital. In the plot each state is coloured by where
# its weight lies: in the outer quarter of rows on one side, on the other, or in between. In the Chern phase a pair of
# edge states crosses the gap, one on each edge with opposite velocities. `edge_crossings` counts, at an energy inside
# the gap, the crossings by states localized on each edge: $|C|$ per edge, one per spin for Kane-Mele. (At mid-gap the
# finite width hybridizes the two edges and opens a tiny gap, so the count is taken away from it.)

# %%
from ultrafastq.solids import edge_crossings, ribbon

rib = ribbon(haldane(1.0, 0.1, np.pi / 2, 0.3), 40)
rows = rib.meta["rows"]
L = rib.lattice[0, 0]
kr = np.linspace(-np.pi / L, np.pi / L, 241)
E_r, V_r = np.linalg.eigh(rib.H(kr[:, None]))
w_low = np.sum(np.abs(V_r[:, rows < 10, :]) ** 2, axis=1)
w_up = np.sum(np.abs(V_r[:, rows >= 30, :]) ** 2, axis=1)
gap_bulk = 2 * abs(0.3 - 3 * np.sqrt(3) * 0.1)
counts = {"Haldane, C = -1": edge_crossings(rib, gap_bulk / 4),
          "Haldane, trivial (M = 0.8)": edge_crossings(ribbon(haldane(1.0, 0.1, np.pi / 2, 0.8), 40), 0.1),
          "Kane-Mele, lambda_v = 0.1": edge_crossings(ribbon(kane_mele(1.0, 0.06, 0.1), 40), 0.05)}
for name, c in counts.items():
    print(f"{name:28s} edge crossings: {c}")

fig, ax = plt.subplots()
kk = np.repeat(kr[:, None] * L / np.pi, E_r.shape[1], axis=1)
bulk = (w_low < 0.5) & (w_up < 0.5)
ax.scatter(kk[bulk], E_r[bulk], s=0.3, color="0.7")
ax.scatter(kk[w_low >= 0.5], E_r[w_low >= 0.5], s=2, color="C3", label="lower edge")
ax.scatter(kk[w_up >= 0.5], E_r[w_up >= 0.5], s=2, color="C0", label="upper edge")
ax.axhspan(-gap_bulk / 2, gap_bulk / 2, color="C2", alpha=0.08, label="bulk gap")
ax.set(xlabel=r"$k L/\pi$", ylabel=r"energy (units of $t_1$)", ylim=(-1.2, 1.2), title="Zigzag ribbon of the Haldane model, 40 rows")
ax.legend(fontsize=8, markerscale=4, loc="upper right")
fig.tight_layout()

# %% [markdown]
# ## 4. The Hall response from the Bloch equations
#
# The velocity-gauge SBE return every Cartesian component of the current for models without Wannier position elements
# (`current_vector`). Drive the Haldane insulator ($C = -1$, gap 0.44 $t_1$) along $x$ with a weak, slow field
# ($\omega = 0.02$, far below the gap; two cycles): the occupied band follows adiabatically, and the current
# perpendicular to the field, in phase with it, must be the TKNN value $j_y/E_x = C\,A_\mathrm{cell}/2\pi$ per cell,
# with $A_\mathrm{cell} = 3\sqrt3 d^2/2$. The time step must resolve the bandwidth (here bandwidth $\times\,dt = 0.63$),
# and the grid the Berry curvature ($36\times36$ points).

# %%
from ultrafastq.solids import sbe_velocity_gauge

hh = haldane(1.0, 0.1, np.pi / 2, 0.3)
wq, Eq = 0.02, 1e-4
Tq = 2 * 2 * np.pi / wq


def slow(t):
    return Eq * np.sin(np.pi * np.asarray(t) / Tq) ** 2 * np.cos(wq * np.asarray(t))


rq = sbe_velocity_gauge(hh, slow, np.linspace(0.0, Tq, 6001), direction=[1.0, 0.0], n_k=36, record_every=4)
jy, Ex = rq["current_vector"][:, 1], slow(rq["t"])
strong = np.abs(Ex) > 0.5 * Eq
sigma_xy = np.sum(jy[strong] * Ex[strong]) / np.sum(Ex[strong] ** 2)
tknn = -1 * (3 * np.sqrt(3) / 2) / (2 * np.pi)
print(f"in-phase Hall response j_y/E_x = {sigma_xy:+.5f} per cell; TKNN C A_cell / 2 pi = {tknn:+.5f} "
      f"({100 * (sigma_xy / tknn - 1):+.2f} %); conduction population after the pulse below {max(abs(rq['conduction_population'][-1]), 1e-16):.0e}")

fig, ax = plt.subplots()
ax.plot(rq["t"] / (2 * np.pi / wq), jy, label=r"$j_y(t)$ from the SBE")
ax.plot(rq["t"] / (2 * np.pi / wq), tknn * Ex, "--", label=r"$C A_\mathrm{cell} E_x(t)/2\pi$")
ax.set(xlabel="time (cycles)", ylabel="current per cell (a.u.)", title="Quantized Hall response of the Haldane insulator")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The thresholds of the record `solids`: the five points of Haldane's phase diagram exact, the spin Chern numbers
# $\pm1$ and 0 with a vanishing total Chern number, $|C|$ crossings per edge (one per spin for Kane-Mele, none in the
# trivial phase), and the Hall response within 1.5 % of TKNN. Also the Qi-Wu-Zhang numbers and the analytic phase
# boundary of the map.

# %%
assert dev_C < 1e-6
inside = np.abs(Ms)[:, None] < 3 * np.sqrt(3) * 0.1 * np.abs(np.sin(phis))[None, :] - 0.03
outside = np.abs(Ms)[:, None] > 3 * np.sqrt(3) * 0.1 * np.abs(np.sin(phis))[None, :] + 0.03
assert np.all(np.abs(np.round(Cmap[inside])) == 1) and np.all(np.round(Cmap[outside]) == 0)
assert [round(qwz[m]) for m in (-3.0, -1.0, 1.0, 3.0)] == [0, 1, -1, 0] and max(abs(C - round(C)) for C in qwz.values()) < 1e-6
assert abs(abs(spin[0.1]) - 1) < 1e-6 and abs(spin[0.4]) < 1e-6 and abs(C_total) < 1e-6
assert counts["Haldane, C = -1"] == {"lower": 1, "upper": 1} and counts["Haldane, trivial (M = 0.8)"] == {"lower": 0, "upper": 0}
assert counts["Kane-Mele, lambda_v = 0.1"] == {"lower": 2, "upper": 2}
assert abs(sigma_xy / tknn - 1) < 0.015
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `chern_number` gives integer Chern numbers from link variables; Haldane's phase diagram, the Qi-Wu-Zhang model and
#   the spin Chern number of Kane-Mele follow their analytic boundaries.
# - `ribbon` and `edge_crossings` show the bulk-boundary correspondence: $|C|$ chiral modes per edge.
# - The time-dependent SBE reproduce the quantized Hall response of TKNN, here to 0.1 %.
# - Topological invariants are bulk properties; which harmonic signatures follow them is a separate question (notebook
#   4.8 and the registry `benchmarks.topology_flags`, after Neufeld et al. 2023). Next:
#   [4.10 Forbidden harmonics under structured quantum light](10_forbidden_harmonics.ipynb).
