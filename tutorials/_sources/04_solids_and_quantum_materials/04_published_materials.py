# %% [markdown]
# The library keeps a registry of crystals whose parameters come from the literature, each entry with its references:
# monolayer hBN and graphene (the $\pi$ bands of the honeycomb), monolayer MoS$_2$ (the three-band $d$-orbital model of
# Liu et al.), bulk silicon (Vogl's $sp^3s^*$ model, ten orbitals), the ZnO lines of notebook 4.3, and optical
# constants for the thick crystals of chapter 5. Materials without a published parameter set (GaSe and LiNbO$_3$ band
# models, amorphous silicon) are deliberately absent: the library does not invent them.
#
# This notebook checks the published models against their closed forms, then drives the two-dimensional ones with the
# velocity-gauge SBE of notebook 4.2, which handles any number of bands, and shows which results are converged. It ends
# with the comparison of that solver against an independent code, CUED (Wilhelm et al., Phys. Rev. B 103, 125419
# (2021)).
#
# **You will learn**
# - what the registry holds and where each parameter set comes from;
# - the band structures of hBN, graphene, MoS$_2$ and silicon, with their closed forms at high-symmetry points;
# - symmetry-reduced $k$ grids, and how to check that a harmonic spectrum is converged in the grid;
# - the multi-band SBE of MoS$_2$, the even harmonics of hBN and the exact inversion identity of graphene;
# - the agreement of the velocity-gauge SBE with CUED.
#
# Library modules used: `ultrafastq.solids.materials`, `ultrafastq.solids.sbe`, `ultrafastq.solids.sbe_tools`,
# `ultrafastq.benchmarks.independent.cued_sbe`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
EV, ANG, VPA = 27.211386245988, 0.529177210903, 1 / 51.422067   # hartree in eV, bohr in A, V/A in a.u.

# %% [markdown]
# The run of section 4 as `viz.setup` draws it with the notebook's values (`run=`): an eight-cycle coherent pulse at
# 3.25 µm with a peak field of 0.2 V/Å drives monolayer MoS$_2$ (`CrystalMedium`, the medium that runs the
# velocity-gauge SBE on a material, here on 24 × 24 k points).

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.solids import material
from ultrafastq.solids.medium import CrystalMedium

viz.setup(CoherentDriver(), CrystalMedium(material("MoS2"), n_k=24),
          run={"E0": 0.2 * VPA, "omega": 45.5634 / 3250, "n_cycles": 8})

# %% [markdown]
# ## 1. The registry

# %%
from ultrafastq.solids import list_materials, material

for name, entry in list_materials().items():
    print(f"{name:20s} {entry['kind']:10s} {entry['reference']}")
mats = {name: material(name) for name in ("hBN", "graphene", "MoS2", "Si:sp3s*")}
for name, m in mats.items():
    print(f"\n{name}: {m.model.name}; {m.model.n_bands} orbitals in {m.model.dim}D, {m.n_occupied} filled band(s), "
          f"field along {m.direction}")
    print("   T2:", m.meta.get("T2"), "| damage threshold:", m.meta.get("damage_threshold"))

# %% [markdown]
# ## 2. Band structures and their closed forms
#
# For the honeycomb with nearest-neighbour distance $d$, the corners of the zone are at
# $K = (2\pi/3d,\ 2\pi/3\sqrt3 d)$. There hBN has its gap between the boron and nitrogen levels, $\pm 1.96$ eV, and
# graphene its Dirac point at zero energy; at $\Gamma$ the bands are $\pm\sqrt{M^2 + 9t^2}$ ($\pm 3t = \pm 8.1$ eV for
# graphene). For MoS$_2$ the energies at $K$ and $\Gamma$ follow from the parameters of Liu et al. (2013, Table II):
# $\epsilon_1 - 3t_0$ and $\epsilon_2 - \tfrac32(t_{11} + t_{22}) \mp 3\sqrt3\,t_{12}$ at $K$ (a direct gap of 1.663 eV).
# For silicon at $\Gamma$ they are $E_s \mp |V_{ss}|$, $E_p \mp V_{xx}$ (threefold) and $E_{s^*}$ (twofold), and the
# conduction band has its minimum on Γ-X near 0.73 X: Vogl's indirect gap of 1.17 eV.

# %%
from ultrafastq.solids.materials import MOS2_LIU2013


def path(points, n=60):
    """Straight segments through the given k points; returns the k points and a cumulative distance."""
    ks = [np.linspace(points[i], points[i + 1], n, endpoint=False) for i in range(len(points) - 1)] + [points[-1][None]]
    ks = np.vstack(ks)
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ks, axis=0), axis=1))])
    return ks, dist


d_hbn, d_gr = 2.51 / ANG / np.sqrt(3.0), 1.42 / ANG
honey = lambda d: [np.zeros(2), np.array([2 * np.pi / (3 * d), 2 * np.pi / (3 * np.sqrt(3) * d)]),
                   np.array([2 * np.pi / (3 * d), 0.0]), np.zeros(2)]                      # Gamma, K, M, Gamma
a_mos2 = MOS2_LIU2013["GGA"]["a"] / ANG
tri = [np.zeros(2), np.array([4 * np.pi / (3 * a_mos2), 0.0]), np.array([np.pi / a_mos2, np.pi / (np.sqrt(3) * a_mos2)]),
       np.zeros(2)]                                                                           # Gamma, K, M, Gamma
a_si = 5.431 / ANG
fcc = [np.pi / a_si * np.ones(3), np.zeros(3), np.array([2 * np.pi / a_si, 0.0, 0.0])]       # L, Gamma, X
paths = {"hBN": (honey(d_hbn), ["Γ", "K", "M", "Γ"]), "graphene": (honey(d_gr), ["Γ", "K", "M", "Γ"]),
         "MoS2": (tri, ["Γ", "K", "M", "Γ"]), "Si:sp3s*": (fcc, ["L", "Γ", "X"])}

fig, axes = plt.subplots(1, 4, figsize=(10, 3.6), sharey=False)
for ax, (name, (pts, labels)) in zip(axes, paths.items()):
    ks, dist = path(pts)
    E = mats[name].model.bands(ks)[0] * EV
    ax.plot(dist, E, color="C0", lw=1)
    ticks = np.concatenate([[0.0], np.cumsum([np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)])])
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_title(name, fontsize=10)
    ax.set_xlim(0, dist[-1])
axes[0].set_ylabel("energy (eV)")
fig.suptitle("Published band models of the registry", fontsize=11)
fig.tight_layout()

# %%
K_hbn = np.array([[2 * np.pi / (3 * d_hbn), 2 * np.pi / (3 * np.sqrt(3) * d_hbn)]])
K_gr = np.array([[2 * np.pi / (3 * d_gr), 2 * np.pi / (3 * np.sqrt(3) * d_gr)]])
dev = {"hBN at K": np.max(np.abs(mats["hBN"].model.bands(K_hbn)[0][0] * EV - [-1.96, 1.96])),
       "hBN at Gamma": np.max(np.abs(mats["hBN"].model.bands(np.zeros((1, 2)))[0][0] * EV - np.hypot(1.96, 3 * 2.33) * np.array([-1, 1]))),
       "graphene at K": np.max(np.abs(mats["graphene"].model.bands(K_gr)[0][0] * EV)),
       "graphene at Gamma": np.max(np.abs(mats["graphene"].model.bands(np.zeros((1, 2)))[0][0] * EV - [-8.1, 8.1]))}
p = MOS2_LIU2013["GGA"]
s3 = np.sqrt(3.0)
closed_K = np.sort([p["e1"] - 3 * p["t0"], p["e2"] - 1.5 * (p["t11"] + p["t22"]) - 3 * s3 * p["t12"],
                    p["e2"] - 1.5 * (p["t11"] + p["t22"]) + 3 * s3 * p["t12"]])
closed_G = np.sort([p["e1"] + 6 * p["t0"], p["e2"] + 3 * (p["t11"] + p["t22"]), p["e2"] + 3 * (p["t11"] + p["t22"])])
dev["MoS2 at K"] = np.max(np.abs(mats["MoS2"].model.bands(np.array([[4 * np.pi / (3 * a_mos2), 0.0]]))[0][0] * EV - closed_K))
dev["MoS2 at Gamma"] = np.max(np.abs(mats["MoS2"].model.bands(np.zeros((1, 2)))[0][0] * EV - closed_G))
vss, vxx = 4 * -2.0750, 4 / 3 * 2.7163 + 8 / 3 * -0.7150
closed_si = np.sort([-4.2 + vss, -4.2 - vss] + [1.715 - vxx] * 3 + [1.715 + vxx] * 3 + [6.685] * 2)
dev["Si at Gamma"] = np.max(np.abs(mats["Si:sp3s*"].model.bands(np.zeros((1, 3)))[0][0] * EV - closed_si))
for key, v in dev.items():
    print(f"{key:18s} largest deviation from the closed form {v:.1e} eV")
gap_mos2_K = closed_K[1] - closed_K[0]
s = np.linspace(0.0, 1.0, 201)
cb = mats["Si:sp3s*"].model.bands(np.outer(s, [2 * np.pi / a_si, 0.0, 0.0]))[0][:, 4] * EV
i_min = int(np.argmin(cb))
print(f"MoS2 direct gap at K {gap_mos2_K:.4f} eV; Si conduction minimum {cb[i_min]:.3f} eV at {s[i_min]:.3f} X "
      f"(valence maximum at Gamma, {closed_si[3]:.0e} eV)")

# %% [markdown]
# MoS$_2$'s bands as `band_transitions` draws them at the field of section 4: the three bands along Γ-K-M-Γ with the
# direct gap of 1.66 eV at K, the zone with the path $k(t) = K + A(t)$ along the zigzag field, and the transition
# energy along that path. The badge reads "? validity unknown": the view checks no regime.

# %%
viz.mechanism(mats["MoS2"], "band_transitions", E0=0.2 * VPA, omega=45.5634 / 3250, n_cycles=8)

# %% [markdown]
# The zone as `brillouin_zone` draws it: the gap of MoS$_2$ over the 18 × 18 Monkhorst-Pack grid of section 4, each
# point folded into the hexagonal zone. The gap is smallest at K and K′, which this even grid does not contain: its
# smallest gap is 1.72 eV, against 1.66 eV at K. The view's check: the zone's area equals the reciprocal cell's,
# $|b_1 \times b_2|$.

# %%
viz.mechanism(mats["MoS2"], "brillouin_zone", n_grid=18)

# %% [markdown]
# ## 3. Symmetry-reduced grids
#
# A point operation that leaves the field direction invariant and is a symmetry of the crystal maps the driven dynamics
# at $k$ onto that at its image, so one point per orbit, weighted by the orbit's size, gives the same current.
# `find_symmetries` tests candidate operations against the grid and dynamically (a short propagation at random points
# and their images); `symmetry_reduced_grid` builds the orbits. For hBN driven along $x$ (the armchair direction) the
# mirror $y \to -y$ survives and halves the grid.

# %%
from ultrafastq.solids import sbe_velocity_gauge
from ultrafastq.solids.sbe_tools import find_symmetries, symmetry_reduced_grid

hbn = mats["hBN"]
ops = find_symmetries(hbn.model, hbn.direction, 24)
grid = symmetry_reduced_grid(hbn.model, 24, hbn.direction, ops)
print(f"operations found: {[op.round(3).tolist() for op in ops]}; {grid['n_reduced']} of {grid['n_full']} points "
      f"(reduction x{grid['reduction']:.2f})")
w = 45.5634 / 3250                                     # 3.25 um
T_short = 2 * 2 * np.pi / w
t_short = np.linspace(0.0, T_short, 401)


def short_pulse(tt):
    return 0.3 * VPA * np.sin(np.pi * np.asarray(tt) / T_short) ** 2 * np.cos(w * np.asarray(tt))


full = sbe_velocity_gauge(hbn.model, short_pulse, t_short, direction=hbn.direction, n_k=24, T2=100.0)
reduced = sbe_velocity_gauge(hbn.model, short_pulse, t_short, direction=hbn.direction, k_points=grid["k_points"],
                             k_weights=grid["k_weights"], T2=100.0)
dev_sym = np.max(np.abs(reduced["current"] - full["current"])) / np.max(np.abs(full["current"]))
print(f"current on the reduced grid against the full grid: {dev_sym:.1e} of the peak")

# %% [markdown]
# ## 4. Harmonics of MoS$_2$: three bands, converged
#
# The velocity-gauge solver needs nothing but $H(k)$ and its gradient, so the three-band model of MoS$_2$ (one filled
# band) runs like a two-band one. The drive: 3.25 µm, 0.2 V/Å along the zigzag direction, an eight-cycle $\sin^2$
# pulse, and a dephasing time $T_2 = 100$ a.u. (2.4 fs; none is stated for this model). A spectrum is a result only
# once it no longer changes with the grid: here the yields of the odd orders H1-H13 change by less than 0.05 decades
# from $18\times18$ to $24\times24$ points. The even orders along the field are forbidden by the mirror $x \to -x$ of
# the crystal; they stay below $10^{-5}$ of H1, more than a hundred times under the weakest odd order up to H9.

# %%
from ultrafastq.solids import harmonic_spectrum

n_cycles = 8
T8 = n_cycles * 2 * np.pi / w
t8 = np.linspace(0.0, T8, n_cycles * 200 + 1)


def drive(field_vpa):
    return lambda tt: field_vpa * VPA * np.sin(np.pi * np.asarray(tt) / T8) ** 2 * np.cos(w * np.asarray(tt))


def yields(t_, j_, orders):
    q_, S_ = harmonic_spectrum(t_, j_, w)
    return np.array([S_[np.abs(q_ - h) < 0.3].sum() for h in orders]), q_, S_


mos2 = mats["MoS2"]
orders = np.arange(1, 16)
Y_mos2, spectra = {}, {}
for nk in (18, 24):
    r = sbe_velocity_gauge(mos2.model, drive(0.2), t8, direction=mos2.direction, n_k=nk, T2=100.0, n_occupied=1)
    Y_mos2[nk], q, S = yields(r["t"], r["current"], orders)
    spectra[nk] = (q, S)
change = np.abs(np.log10(Y_mos2[24] / Y_mos2[18]))
print(f"conduction population after the pulse {r['conduction_population'][-1]:.3f}")
print("odd-order yields (24x24, relative to H1):", " ".join(f"H{h} {y:.1e}" for h, y in zip(orders[::2], Y_mos2[24][::2] / Y_mos2[24][0])))
print("change from 18x18 to 24x24 (decades):  ", " ".join(f"H{h} {c:.3f}" for h, c in zip(orders[::2], change[::2])))

fig, ax = plt.subplots()
for nk, style in ((18, "-"), (24, "--")):
    q, S = spectra[nk]
    ax.semilogy(q, S / S.max(), style, lw=1.2, label=f"{nk} x {nk} k points")
ax.set(xlim=(0, 16), ylim=(1e-9, 2), xlabel="harmonic order", ylabel=r"$|\omega j(\omega)|^2$ (normalized)",
       title=r"MoS$_2$ (three bands), 0.2 V/A at 3.25 µm, $T_2$ = 2.4 fs")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. hBN against graphene: what inversion symmetry does
#
# Graphene is centrosymmetric: reversing the field reverses its current exactly, $j[-E] = -j[E]$, and its even
# harmonics are forbidden. In hBN the two sublattices carry different atoms, inversion is broken and even harmonics
# appear along the armchair direction. At 0.3 V/Å with $T_2 = 2.4$ fs the low orders H1-H5 of hBN are converged on a
# $24\times24$ grid (they change by less than 0.02 decades up to $48\times48$ points); its higher orders need much
# finer grids, and so do the orders above H3 of gapless graphene, whose Dirac points need fine sampling (its H5 still
# moves by 0.3 decades from $24\times24$ to $36\times36$). Graphene enters here through its symmetry, which holds
# exactly on any inversion-symmetric grid.

# %%
low = np.arange(1, 6)
Y_low, reversal = {}, {}
for name in ("hBN", "graphene"):
    m = mats[name]
    rp = sbe_velocity_gauge(m.model, drive(0.3), t8, direction=m.direction, n_k=24, T2=100.0)
    rmin = sbe_velocity_gauge(m.model, lambda tt: -drive(0.3)(tt), t8, direction=m.direction, n_k=24, T2=100.0)
    reversal[name] = np.max(np.abs(rp["current"] + rmin["current"])) / np.max(np.abs(rp["current"]))
    Y_low[name] = yields(rp["t"], rp["current"], low)[0]
    print(f"{name:8s}: |j[E] + j[-E]| / max|j| = {reversal[name]:.1e};  yields relative to H1:",
          " ".join(f"H{h} {y:.1e}" for h, y in zip(low, Y_low[name] / Y_low[name][0])))

# %% [markdown]
# The orders a linearly polarized field may generate, as `selection_rules` draws them for hBN's threefold rotation
# (crystal order 3) and graphene's sixfold one (order 6): without inversion every order is allowed; with it ($C_6$
# contains the inversion) the even orders are struck through, which the exact identity $j[-E] = -j[E]$ above shows.
# The ladder counts what the rotation allows in any direction: a mirror can still forbid the even orders along the
# field, as MoS$_2$'s does in section 4.

# %%
display(viz.mechanism(name="selection_rules", components=((1, 0),), crystal_order=3, n_max=8),
        viz.mechanism(name="selection_rules", components=((1, 0),), crystal_order=6, n_max=8))

# %% [markdown]
# ## 6. An independent code: CUED
#
# CUED solves the two-band SBE in the band basis of $k + A(t)$ with the dipoles of a symbolic Hamiltonian and an ODE
# integrator; the library propagates the density matrix in the orbital basis with exact unitary steps. The two share no
# code and not even the representation. `compare_sbe_velocity_gauge` runs CUED's regression tests 01 and 02 (a
# two-band Dirac model, a 25 THz Gaussian pulse of 5 MV/cm, $T_1 = 1000$ fs, $T_2 = 1$ fs) with the library and
# compares the currents with CUED's stored outputs over the whole pulse.

# %%
from ultrafastq.benchmarks.independent.cued_sbe import compare_sbe_velocity_gauge

cued = compare_sbe_velocity_gauge()
print(f"CUED commit {cued['commit'][:8]}: passed {cued['passed']}, largest deviation {cued['max']:.1e} of the peak "
      f"current (tolerance {cued['tolerance']:.0e}), half CUED's step")
for test, row in cued["by_test"].items():
    print(f"  test {test}: {row['points']} time points, deviation {row['max_relative']:.1e}")

# %% [markdown]
# ## Checks
#
# The band energies at high-symmetry points against their closed forms (record `sbe_grids_and_films`: within $10^{-10}$ eV),
# the MoS$_2$ gap and the silicon indirect gap, the symmetry-reduced grid (record `sbe_grids_and_films`: within $10^{-11}$), the
# grid convergence of the MoS$_2$ harmonics, the inversion identity of graphene against the even harmonics of hBN, and
# the CUED comparison.

# %%
assert max(dev.values()) < 1e-10
assert abs(gap_mos2_K - 1.663) < 1e-3
assert 1.1 < cb[i_min] < 1.25 and 0.65 < s[i_min] < 0.9
assert len(ops) == 1 and grid["n_reduced"] < grid["n_full"] and dev_sym < 1e-11
assert np.max(change[::2][:7]) < 0.05                                      # H1-H13
assert np.min(Y_mos2[24][[0, 2, 4, 6, 8]]) > 100 * np.max(Y_mos2[24][[1, 3, 5, 7]])   # H1-H9 above the even floor
assert np.max(Y_mos2[24][[1, 3, 5, 7]]) < 1e-5 * Y_mos2[24][0]
assert reversal["graphene"] < 1e-12 and reversal["hBN"] > 1e-2
assert Y_low["hBN"][1] / Y_low["hBN"][0] > 100 * Y_low["graphene"][1] / Y_low["graphene"][0]
assert cued["passed"] and cued["max"] < 2e-4
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The registry holds published band models with their references; each reproduces its closed forms to $10^{-10}$ eV.
# - The velocity-gauge SBE drives any of them; check the grid before you trust an order (MoS$_2$: H1-H13 converged at
#   $24\times24$; hBN: H1-H5 at this field; gapless graphene needs finer grids).
# - Inversion symmetry separates graphene ($j[-E] = -j[E]$ exactly, even orders at the envelope floor) from hBN (even
#   orders, H2 at $2\times10^{-3}$ of H1 here).
# - The solver agrees with the independent code CUED to $2\times10^{-5}$.
# - Silicon's ten-band model runs the same way (four filled bands), but a converged three-dimensional grid is beyond the
#   minute budget of these notebooks. Next: [4.5 Dephasing](05_dephasing.ipynb); thick crystals and the propagation of
#   the driver through them are in [chapter 5](../05_propagation_and_decoherence/README.md).
