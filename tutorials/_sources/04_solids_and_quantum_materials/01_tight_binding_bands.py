# %% [markdown]
# Every solid-state calculation of this chapter starts from a crystal written in a basis of localized orbitals
# (Wannier functions). With $N_b$ orbitals per cell at positions $\tau_a$ and hoppings $t_{ab}(R)$ between the orbital
# $a$ in cell $0$ and the orbital $b$ in cell $R$, the Bloch Hamiltonian is
#
# $$H_{ab}(k) = \sum_R t_{ab}(R)\, e^{i k\cdot(R + \tau_b - \tau_a)} .$$
#
# In this convention the position operator is $i\nabla_k$, so a field enters exactly by the minimal coupling
# $k \to k + A(t)$, intracell positions included. Diagonalizing $H(k)$ gives the bands $\varepsilon_n(k)$ and the cell
# periodic states $|u_n(k)\rangle$, and from them the two quantities that couple a crystal to light: the dipole
# (Berry-connection) matrix $D_{nm}(k) = i\langle u_n|\partial_k u_m\rangle$ and the velocity matrix
# $v_{nm} = \delta_{nm}\,\partial_k\varepsilon_n + (1-\delta_{nm})\, i(\varepsilon_n - \varepsilon_m) D_{nm}$.
# Atomic units throughout: energies in hartree (27.211 eV), lengths in bohr (0.529 Å); see
# [0.1 Getting started](../00_fundamentals/01_getting_started.ipynb) for the units and scales of the library.
#
# **You will learn**
# - how to build a `TightBinding` model from its hoppings, and the Rice-Mele and SSH chains;
# - band gaps in closed form, and the Monkhorst-Pack grids of the Brillouin zone;
# - the Zak (Berry) phase as a Wilson loop, and why it measures the position of the Wannier centre;
# - the dipoles and velocity matrix of `BandModel.from_tight_binding` and the identities they obey;
# - how to write and read a Wannier90 `_hr.dat` file.
#
# Library modules used: `ultrafastq.solids.tight_binding`, `ultrafastq.solids.topology`,
# `ultrafastq.solids.band_models`, `ultrafastq.solids.wannier`, `ultrafastq.viz`.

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
# The crystal of the next notebooks as the `lattice` view draws it: the Rice-Mele chain over five cells, its
# orbitals A and B (both at the cell origin, so drawn apart across the chain) joined by the intracell hopping $t_1$
# and the intercell hopping $t_2$. Its check: the Zak phase of the lower band from the Wilson loop, the same on 400
# and 800 momenta; section 4 explains what it measures.

# %%
from ultrafastq.solids import rice_mele

viz.mechanism(rice_mele(), "lattice")

# %% [markdown]
# ## 1. A chain from its hoppings
#
# The simplest crystal has one orbital per cell and a hopping $-t$ to each neighbour, so that
# $\varepsilon(k) = -2t\cos ka$. A `TightBinding` takes the hoppings as a dictionary from the integer cell index $n$
# to the $N_b \times N_b$ matrix $t(R = n a)$. $H(k)$ is Hermitian at every $k$ exactly when $t(-R) = t(R)^\dagger$ for
# every $R$, and the constructor checks that condition for each cell index (a missing $-R$ counts as zero). A set with
# $t(+a) = -t$ and $t(-a) = -2t$ gives a real $H(0)$, yet $H(k)$ is not Hermitian anywhere else; it is refused, and so
# is a hopping without its partner. `single_band_chain` is the same model, ready made.

# %%
from ultrafastq.solids import TightBinding, single_band_chain

a, t = 8.0, 0.02                                   # lattice constant (bohr) and hopping (hartree)
chain = TightBinding({(0,): np.zeros((1, 1)), (1,): np.array([[-t]]), (-1,): np.array([[-t]])},
                     np.array([[a]]), name="hand-made chain")
k = np.linspace(-np.pi / a, np.pi / a, 201)[:, None]          # one Brillouin zone, k in 1/bohr
eps = chain.bands(k)[0][:, 0]
dev_chain = np.max(np.abs(eps + 2 * t * np.cos(k[:, 0] * a)))
dev_ready = np.max(np.abs(eps - single_band_chain(a, t).bands(k)[0][:, 0]))
print(f"{chain.name}: {chain.n_bands} band, dimension {chain.dim}, reciprocal vector G = {chain.reciprocal()[0, 0]:.5f} 1/bohr")
print(f"bandwidth {np.ptp(eps) * 27.2114:.3f} eV (4t = {4 * t * 27.2114:.3f} eV); "
      f"largest deviation from -2t cos(ka): {dev_chain:.1e} hartree; from single_band_chain: {dev_ready:.1e}")
bad_sets = {"t(-a) = 2 t(+a)": {(0,): np.zeros((1, 1)), (1,): np.array([[-t]]), (-1,): np.array([[-2 * t]])},
            "no partner of t(+a)": {(0,): np.zeros((1, 1)), (1,): np.array([[-t]])}}
refused = []
for label, hop in bad_sets.items():
    try:
        TightBinding(hop, np.array([[a]]))
    except ValueError as err:
        refused.append(label)
        print(f"{label}: refused ({err})")

# %% [markdown]
# ## 2. The Rice-Mele chain and its gaps
#
# Two orbitals A and B per cell with on-site energies $\pm\delta/2$, an intracell hopping $t_1$ and an intercell hopping
# $t_2$ form the Rice-Mele chain; $\delta = 0$ is the Su-Schrieffer-Heeger (SSH) chain. Its gap is
# $2\sqrt{(\delta/2)^2 + (t_1+t_2)^2}$ at $k = 0$ and $2\sqrt{(\delta/2)^2 + (t_1-t_2)^2}$ at the zone edge. The
# default model of `rice_mele` ($a = 8$ bohr, $t_1 = 0.05$, $t_2 = 0.03$, $\delta = 0.06$ hartree) is the two-band
# test crystal of the next notebooks.

# %%
from ultrafastq.solids import rice_mele

rm = rice_mele()
p = rm.meta
print(f"{rm.name}: {p}; orbital positions {rm.positions[:, 0].tolist()} bohr")
for n, tR in rm.hoppings.items():
    print(f"  t(R = {n[0]:+d} a) = {np.real(tR).round(3).tolist()}")
E = rm.bands(k)[0]
gap = E[:, 1] - E[:, 0]
gap_edge = 2 * np.sqrt((p["delta"] / 2) ** 2 + (p["t1"] - p["t2"]) ** 2)
gap_gamma = 2 * np.sqrt((p["delta"] / 2) ** 2 + (p["t1"] + p["t2"]) ** 2)
print(f"gap at the zone edge {gap[0] * 27.2114:.4f} eV (closed form {gap_edge * 27.2114:.4f} eV), "
      f"at k = 0 {gap[100] * 27.2114:.4f} eV (closed form {gap_gamma * 27.2114:.4f} eV)")

# %% [markdown]
# The plot shows the two SSH phases, $t_1 > t_2$ and $t_1 < t_2$, next to the Rice-Mele chain. Swapping $t_1$ and
# $t_2$ leaves the bands $\pm|t_1 + t_2 e^{ika}|$ unchanged: the two SSH curves lie on top of each other. What tells
# the phases apart is not in the bands; section 4 finds it in the eigenvectors.

# %%
ssh_triv, ssh_top = rice_mele(t1=0.05, t2=0.03, delta=0.0), rice_mele(t1=0.03, t2=0.05, delta=0.0)
fig, ax = plt.subplots()
for model, label, style, color, lw in ((ssh_triv, r"SSH, $t_1 > t_2$", "-", "C0", 4), (ssh_top, r"SSH, $t_1 < t_2$", "--", "C1", 1.5),
                                       (rm, r"Rice-Mele, $\delta = 0.06$", ":", "C3", 1.5)):
    Ek = model.bands(k)[0] * 27.2114
    for n in range(2):
        ax.plot(k[:, 0] * a / np.pi, Ek[:, n], style, color=color, lw=lw, alpha=0.6 if lw > 2 else 1.0,
                label=label if n == 0 else None)
ax.set(xlabel=r"$ka/\pi$", ylabel="energy (eV)", title="Bands of the SSH and Rice-Mele chains")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The Rice-Mele chain as `band_transitions` draws it under the view's default drive: four cycles of a $\sin^2$ pulse
# of $E_0 = 0.005$ a.u. at $\omega = 0.014$ a.u. (3.25 µm). The crystal momentum follows $k(t) = k_0 + A(t)$ from
# the gap at the zone edge, and the transition energy along that path sweeps from the 1.96 eV gap up towards the
# 4.65 eV at $k = 0$ as $A(t)$ grows. The badge reads "? validity unknown": the view checks no regime.

# %%
viz.mechanism(rm, "band_transitions")

# %% [markdown]
# ## 3. Monkhorst-Pack grids
#
# The equations of motion of the next notebooks sample the zone on a Monkhorst-Pack grid: $n$ points
# $k_i = (2i - n - 1)\,G/2n$, with equal weights $1/n$. The grid is symmetric under $k \to -k$, which keeps the
# inversion symmetry of a model exact on the grid.

# %%
from ultrafastq.solids import monkhorst_pack

kmp, wmp = monkhorst_pack(rm, 8)
G = rm.reciprocal()[0, 0]
print("points (units of G):", np.round(kmp[:, 0] / G, 4).tolist())
print(f"weights {wmp[0]:.3f} each, sum {wmp.sum():.3f}; symmetric under k -> -k: {np.allclose(np.sort(kmp[:, 0]), np.sort(-kmp[:, 0]))}")

# %% [markdown]
# ## 4. The Zak phase is the Wannier centre
#
# The Berry phase of the occupied band across the zone, the Zak phase $\gamma$, follows from the gauge-invariant
# Wilson loop $\gamma = -\arg\prod_k \langle u_k|u_{k+\Delta k}\rangle$ (`zak_phase`). In the orbital-phase convention it
# includes the intracell positions, and $\gamma a/2\pi$ (modulo $a$) is the centre of the occupied band's Wannier
# function, the polarization of the cell. For the SSH chain with both orbitals at the cell origin $\gamma$ is $0$
# ($t_1 > t_2$) or $\pi$ ($t_1 < t_2$): the electron sits on the intracell or on the intercell bond. With B moved to
# $a/2$, the bond centres lie at $a/4$ and $3a/4$, and $\gamma = \pm\pi/2$. Either way the two phases differ by $\pi$;
# a finite $\delta$ breaks the quantization.

# %%
from ultrafastq.solids import zak_phase

rows = [("SSH t1 > t2, B at 0", rice_mele(t1=0.05, t2=0.03, delta=0.0)),
        ("SSH t1 < t2, B at 0", rice_mele(t1=0.03, t2=0.05, delta=0.0)),
        ("SSH t1 > t2, B at a/2", rice_mele(t1=0.05, t2=0.03, delta=0.0, separation=4.0)),
        ("SSH t1 < t2, B at a/2", rice_mele(t1=0.03, t2=0.05, delta=0.0, separation=4.0)),
        ("Rice-Mele, B at 0", rice_mele())]
zak = {}
print(f"{'model':24s} {'gamma/pi':>9s} {'Wannier centre (bohr)':>22s}")
for label, model in rows:
    zak[label] = zak_phase(model, n_k=400)
    print(f"{label:24s} {zak[label] / np.pi:9.4f} {(zak[label] * a / (2 * np.pi)) % a:22.3f}")

# %% [markdown]
# ## 5. Dipoles and velocities along the field
#
# The band-basis equations of motion (notebooks 4.2 and 4.3) need the bands along the field direction as a table:
# energies, velocities $\partial_k\varepsilon_n$ and the dipole matrix $D_{nm}(k)$. `BandModel.from_tight_binding`
# fixes the phases of the eigenvectors by parallel transport around the closed loop and spreads each band's Zak phase
# evenly, so that the gauge is smooth and periodic: the diagonal connection $D_{nn}$ is then a constant whose integral
# over the zone is the Zak phase, and the interband dipole $D_{cv}$ peaks where the gap is smallest.

# %%
from ultrafastq.solids import BandModel

bm = BandModel.from_tight_binding(rm, n_tab=2048)
g_lo, g_hi = bm.gap_range()
D00 = np.real(bm.dipoles[:, 0, 0])
loop = D00.mean() * bm.period                                   # the integral of D_00 over the zone
print(f"{bm.n_bands} bands tabulated at {bm.k.size} momenta over one period {bm.period:.5f} 1/bohr")
print(f"gap range {g_lo * 27.2114:.3f}-{g_hi * 27.2114:.3f} eV; D_00 constant to {np.ptp(D00):.1e} bohr; "
      f"its loop integral {loop:.5f} against the Zak phase {zak['Rice-Mele, B at 0']:.5f}")
dev_herm = np.max(np.abs(bm.dipoles - np.conj(np.swapaxes(bm.dipoles, 1, 2))))
dev_vel = np.max(np.abs(np.gradient(bm.energies, bm.k, axis=0) - bm.velocities)[2:-2]) / np.max(np.abs(bm.velocities))
print(f"D Hermitian to {dev_herm:.1e}; velocities equal d eps/dk to {dev_vel:.1e} (relative)")

fig, ax = plt.subplots()
ax.plot(bm.k * a / np.pi, np.abs(bm.dipoles[:, 0, 1]), label=r"$|D_{cv}(k)|$ (bohr)")
ax.set(xlabel=r"$ka/\pi$", ylabel=r"$|D_{cv}|$ (bohr)", title="Interband dipole and gap of the Rice-Mele chain")
ax2 = ax.twinx()
ax2.plot(bm.k * a / np.pi, (bm.energies[:, 1] - bm.energies[:, 0]) * 27.2114, color="C1", label="gap")
ax2.set_ylabel("gap (eV)", color="C1")
ax2.grid(False)
ax.legend(loc="upper center", fontsize=8)
fig.tight_layout()

# %% [markdown]
# The off-diagonal velocity $i(\varepsilon_n - \varepsilon_m)D_{nm}$ built from the table must equal the matrix element
# $\langle u_n|\partial_k H|u_m\rangle$ computed directly from the tight-binding model, up to the phases of the
# eigenvectors (compare the moduli).

# %%
kq = np.array([-0.31, -0.12, 0.05, 0.27])
vm_table = bm.velocity_matrix(kq)
_, V = rm.bands(kq[:, None])
dH = rm.grad_H(kq[:, None])[:, 0]
vm_direct = np.einsum("kan,kab,kbm->knm", V.conj(), dH, V)
dev_vm = np.max(np.abs(np.abs(vm_table) - np.abs(vm_direct))) / np.max(np.abs(vm_direct))
print("|v_cv| from the table :", np.round(np.abs(vm_table[:, 0, 1]), 6).tolist())
print("|v_cv| from grad H    :", np.round(np.abs(vm_direct[:, 0, 1]), 6).tolist())
print(f"largest relative difference {dev_vm:.1e} (the table's linear interpolation and finite differences)")

# %% [markdown]
# ## 6. Wannier90 files
#
# A model fitted to a first-principles calculation arrives as a Wannier90 `seedname_hr.dat` file (energies in eV, cell
# indices, degeneracy weights). The file holds neither the lattice vectors nor the Wannier centres, so the reader
# takes them in ångström. Here the Rice-Mele chain goes to a file in the working directory and back.

# %%
from ultrafastq.solids import read_wannier90_hr, write_wannier90_hr

path = write_wannier90_hr(rm, "rice_mele_hr.dat")
print("".join(open(path).readlines()[:6]))
back = read_wannier90_hr(path, [[a * 0.529177210903]], centres_angstrom=[[0.0], [0.0]], name="read back")
dev_w90 = np.max(np.abs(back.H(k) - rm.H(k)))
print(f"{back.name}: {back.n_bands} orbitals, lattice {back.lattice[0, 0]:.6f} bohr; "
      f"largest difference of H(k) {dev_w90:.1e} hartree")

# %% [markdown]
# ## Checks
#
# The dispersion and the gaps against their closed forms, both non-Hermitian hopping sets refused, the Zak phases
# (quantized for the SSH chain, $\pi$ apart between the phases wherever the orbitals sit, the loop integral of
# $D_{00}$), the Monkhorst-Pack weights, the Hermitian dipoles, the velocity identities, and an exact Wannier90 round
# trip.

# %%
assert dev_chain < 1e-14 and dev_ready < 1e-15 and refused == list(bad_sets)
assert abs(gap.min() - gap_edge) < 1e-12 and abs(gap.max() - gap_gamma) < 1e-12
assert abs(zak["SSH t1 > t2, B at 0"]) < 1e-9 and abs(abs(zak["SSH t1 < t2, B at 0"]) - np.pi) < 1e-9
assert abs(abs(zak["SSH t1 > t2, B at a/2"]) - np.pi / 2) < 1e-9
assert abs(abs(zak["SSH t1 > t2, B at a/2"] - zak["SSH t1 < t2, B at a/2"]) - np.pi) < 1e-9
assert 1e-3 < abs(zak["Rice-Mele, B at 0"]) < np.pi - 1e-3                    # not quantized when delta != 0
assert abs(loop - zak["Rice-Mele, B at 0"]) < 1e-4 and np.ptp(D00) < 1e-3
assert abs(wmp.sum() - 1) < 1e-14 and np.allclose(np.sort(kmp[:, 0]), np.sort(-kmp[:, 0]))
assert dev_herm < 1e-14 and dev_vel < 1e-4 and dev_vm < 1e-4
assert dev_w90 < 1e-12
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A `TightBinding` is a dictionary of hoppings plus the lattice and the orbital positions; in its convention the
#   field enters as $k \to k + A(t)$ and the position operator is $i\nabla_k$.
# - The two SSH phases have the same bands; their Zak phases differ by $\pi$, because the Wannier centre moves from one
#   bond to the other.
# - `BandModel` tabulates energies, velocities and Hermitian dipoles in a smooth periodic gauge; these feed the band
#   basis Bloch equations.
# - Next: [4.2 The semiconductor Bloch equations in two gauges](02_sbe_two_gauges.ipynb). The topology of finite
#   chains returns in [4.8](08_topological_chains.ipynb), two-dimensional models in [4.9](09_chern_insulators.ipynb).
