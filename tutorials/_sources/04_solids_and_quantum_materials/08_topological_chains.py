# %% [markdown]
# The Su-Schrieffer-Heeger (SSH) chain is the smallest topological insulator: two sites A and B per cell, an intracell
# hopping $v$ and an intercell hopping $w$. For $v < w$ the bulk winding number of $h(k) = v + w e^{ika}$ around the
# origin is $\nu = 1$ and an open chain carries two states at zero energy, exponentially localized at its ends; for
# $v > w$, $\nu = 0$ and there are none. Lange and Madsen (arXiv:2602.16454, a preprint) asked what the strong-field
# harmonics of finite chains, and their quantum state, reveal about the phase. To second order in the light-matter
# coupling $g$ the emitted mode at frequency $\Omega$ is Gaussian: the displacement comes from $\langle\hat J(\Omega)\rangle$
# and the fluctuations from the connected current correlations of the Slater determinant (Wick's theorem),
# $n = g^2\langle\hat J^\dagger\hat J\rangle_c$ and $m = g^2\langle\hat J\hat J\rangle_c$; the quadrature variances are
# $\tfrac12 + n \pm |m|$, so the mode is squeezed when $|m| > n$.
#
# A caution runs through this notebook. Swapping $v$ and $w$ leaves the bulk bands $\pm|v + we^{ika}|$ unchanged while
# the winding number flips, so nothing computed from the bulk alone can tell the phases apart (Neufeld et al., Phys.
# Rev. X 13, 031011 (2023), make the same point for harmonic signatures in general). The library keeps a registry of
# which signatures are topology-specific; this notebook tests them.
#
# **You will learn**
# - the closed forms of the SSH chain: winding number, edge states, their energies and localization length;
# - the strong-field response of finite chains and where the difference between the phases sits;
# - the squeezing spectrum of the emitted harmonics, and the squeezing near the gap in both phases;
# - how the discrimination of the phases by harmonics and by squeezing falls with the chain length, and why;
# - the registry of topology flags.
#
# Library modules used: `ultrafastq.media.finite_chain`, `ultrafastq.qed.current_correlation`,
# `ultrafastq.solids.topology`, `ultrafastq.benchmarks.topology_flags`, `ultrafastq.viz`.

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
# ## 1. Closed forms of the SSH chain
#
# `SSHChain(n_cells, v, w, a)` is the real-space chain (here $v = 0.06$, $w = 0.10$ hartree, $a = 5$ bohr, the B site
# at $a/2$). The gap is $2|v - w|$; in the topological phase the two edge states lie at
# $\pm w(1 - (v/w)^2)(v/w)^N$ for $N$ cells, split by twice that, and decay into the bulk over $\xi = a/\ln(w/v)$.

# %%
from ultrafastq.media import SSHChain

top, triv = SSHChain(n_cells=10, v=0.06, w=0.10), SSHChain(n_cells=10, v=0.10, w=0.06)
es = {}
for name, ch in (("topological", top), ("trivial", triv)):
    es[name] = ch.edge_states()
    e = es[name]
    print(f"{name:11s}: winding {ch.winding_number()}, Zak phase {ch.zak_phase():.4f}, gap {e['gap']:.3f} hartree, "
          f"{e['n_edge']} in-gap states {np.round(e['edge_energies'], 6).tolist()}, localization length {e['localization_length']:.2f} bohr")
split_closed = 0.10 * (1 - 0.6**2) * 0.6**10
print(f"edge-state energy {abs(es['topological']['edge_energies'][0]):.4e} hartree against w(1 - (v/w)^2)(v/w)^N = {split_closed:.4e}")

# %% [markdown]
# The chain driven as in section 3, as `viz.setup` draws it: four cycles of coherent light at 0.002 a.u. and
# $\omega = 0.02$ a.u. (2.28 µm) on the topological chain of 10 cells, one of the lengths section 3 compares.

# %%
from ultrafastq.drivers import CoherentDriver

viz.setup(CoherentDriver(), top, run={"E0": 0.002, "omega": 0.02, "n_cycles": 4})

# %% [markdown]
# The two phases as `lattice` draws them, topological ($v < w$) and trivial ($v > w$): the sites with the bonds
# drawn as wide as their hopping, and the open chain's spectrum, with the two in-gap states at
# $\pm 3.9\times10^{-4}$ hartree in the topological phase and none in the trivial one. Each view's check is the
# bulk-boundary correspondence: two in-gap states per unit of the bulk's winding number.

# %%
display(viz.mechanism(top, "lattice"), viz.mechanism(triv, "lattice"))

# %% [markdown]
# One of the two in-gap states of the topological chain: its weight sits at both ends of the chain.

# %%
E_top, U_top = np.linalg.eigh(top.hamiltonian())
i_edge = int(np.argmin(np.abs(E_top)))
fig, bx = plt.subplots(figsize=(6.4, 3.4))
x_sites = top.positions()
bx.bar(x_sites, np.abs(U_top[:, i_edge]) ** 2, width=1.2, color="C0")
bx.set(xlabel="position (bohr)", ylabel=r"$|\psi|^2$", title="A zero-energy state: weight at both ends")
fig.tight_layout()

# %% [markdown]
# ## 2. The registry of topology flags, and the swap test
#
# `benchmarks.topology_flags` states for each proposed signature whether it is topology-specific, with its reason and
# source. `swap_test` makes the exact point about the bulk: the sorted bulk bands of $(v, w)$ and $(w, v)$ coincide
# while the winding numbers differ.

# %%
from ultrafastq.benchmarks.topology_flags import TOPOLOGY_SIGNATURES, is_topology_specific, swap_test

for name, entry in TOPOLOGY_SIGNATURES.items():
    print(f"{name:34s} topology-specific: {str(entry['topology_specific']):5s} ({entry['source']}) {entry['reason']}")
swap = swap_test(0.06, 0.10)
print(f"\nswap test: bulk bands differ by {swap['band_difference']:.1e}, winding numbers {swap['winding']}")

# %% [markdown]
# ## 3. The squeezing spectrum of the emitted harmonics
#
# `squeezing_spectrum(chain, E0, omega, omega_grid, coupling)` runs the chain's response with `keep_correlations=True`
# (Crank-Nicolson propagation of the occupied orbitals and of the propagator, here in the length gauge
# $H(t) = H_0 + E(t)X$), accumulates the frequency-resolved current operators and builds the Gaussian state of every
# mode on the grid. The pair moment $m$ comes from the time-ordered correlator, as the Dyson series requires
# (`pair_moment = "time-ordered"`). The coupling $g$ is a free scale of the second-order treatment; at $g = 0.05$ every
# mode stays far inside it (`second_order_small`: $n + |m| < 1/4$), and the squeezing coefficient $(|m| - n)/g^2$ is
# independent of $g$. The drive: 0.002 a.u. at $\omega = 0.02$, four cycles, so that the gap ($0.08 = 4\omega$) sits on the
# fourth harmonic; the grid spans the window $2.5\omega$-$5.5\omega$ around it. In both phases the coefficient is
# positive in this window, the modes are squeezed, with the largest value at the third harmonic; the short topological
# chain squeezes far more.

# %%
from ultrafastq.qed import squeezing_spectrum

w, E0, g = 0.02, 0.002, 0.05
grid = np.linspace(2.5 * w, 5.5 * w, 25)
kw = dict(coupling=g, n_cycles=4, pts_per_cycle=60, gauge="length")
results = {}
for N in (6, 10, 20, 30):
    for name, (v, ww) in (("topological", (0.06, 0.10)), ("trivial", (0.10, 0.06))):
        results[(N, name)] = squeezing_spectrum(SSHChain(n_cells=N, v=v, w=ww), E0, w, grid, **kw)
sq30 = results[(30, "topological")]
print(f"pair moment: {sq30['states'][0]['pair_moment']}; all modes second-order small: "
      f"{all(s['second_order_small'] for r in results.values() for s in r['states'])}; largest added noise "
      f"{max(np.max(r['added_noise']) for r in results.values()):.1e}")
coef = {key: (r["abs_m"] - r["n"]) / g**2 for key, r in results.items()}
for name in ("topological", "trivial"):
    c = coef[(30, name)]
    print(f"30 cells, {name:11s}: largest squeezing coefficient (|m| - n)/g^2 = {c.max():.4f} at {grid[np.argmax(c)] / w:.2f} omega")

fig, ax = plt.subplots()
for (N, name), c in coef.items():
    if N in (6, 30):
        ax.plot(grid / w, c, "-" if name == "topological" else "--", color="C0" if N == 6 else "C3", label=f"{N} cells, {name}")
ax.axhline(0.0, color="k", lw=1)
ax.axvline(0.08 / w, color="k", ls=":", lw=1)
ax.set(xlabel=r"emitted frequency $\Omega/\omega$", ylabel=r"$(|m| - n)/g^2$",
       title=r"Squeezing coefficient around the gap (dotted, $\Omega = 4\omega$)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The topological chain of 30 cells as `viz.draw` draws its `ChainResponse`: the harmonic spectrum of the drive
# above, with the gap at H4, and the squeezing of each mode on the grid as $(1/2 - V_\mathrm{min})/g^2$, its
# smallest quadrature variance below the vacuum's 1/2 per $g^2$, largest near the third harmonic as the coefficient
# above. The badge reads "? no validity statement": the response states none; the modes' second-order smallness is
# printed above.

# %%
from ultrafastq.results import ChainResponse

viz.draw(ChainResponse.from_squeezing(SSHChain(n_cells=30, v=0.06, w=0.10), sq30))

# %% [markdown]
# ## 4. Discrimination of the phases versus length
#
# Two contrasts between the phases follow from the same runs: the ratio of their largest squeezing coefficients, and the
# ratio of their third-harmonic yields (in decades). Both are carried by the edge states, whose weight in a chain of
# $N$ cells is of order $1/N$: both fall with the length. The test of a bulk origin is a ring with uniform site spacing
# (`periodic=True`, the B site at $a/2$, velocity gauge): there the two phases are the same Hamiltonian relabelled,
# and every observable coincides. (`qed.phase_discrimination` packages a similar comparison: the H3 contrast and the
# difference of the minimum variances near the gap at a fixed coupling.)

# %%
from ultrafastq.media.sbe_multiband import harmonic_yields

lengths = (6, 10, 20, 30)
ratio_sq, contrast_h3 = {}, {}
for N in lengths:
    h3 = {name: harmonic_yields({"harmonics": results[(N, name)]["harmonics"], "spectrum": results[(N, name)]["spectrum"]}, (3,))[3]
          for name in ("topological", "trivial")}
    ratio_sq[N] = coef[(N, "topological")].max() / coef[(N, "trivial")].max()
    contrast_h3[N] = np.log10(h3["topological"] / h3["trivial"])
    print(f"{N:2d} cells: squeezing ratio topological/trivial {ratio_sq[N]:8.2f}; H3 contrast {contrast_h3[N]:+.2f} decades")
ring = [harmonic_yields({"harmonics": r["harmonics"], "spectrum": r["spectrum"]}, (3,))[3] for r in
        (squeezing_spectrum(SSHChain(n_cells=20, v=v, w=ww, periodic=True), E0, w, grid, coupling=g, n_cycles=4, pts_per_cycle=60,
                            gauge="velocity") for v, ww in ((0.06, 0.10), (0.10, 0.06)))]
ring_dev = abs(ring[0] / ring[1] - 1)
print(f"ring of 20 cells: H3 yields of the two phases equal to {ring_dev:.1e}")

fig, ax = plt.subplots()
ax.semilogy(lengths, [ratio_sq[N] for N in lengths], "o-", label="squeezing ratio (topological / trivial)")
ax.semilogy(lengths, [10 ** contrast_h3[N] for N in lengths], "s--", label="H3 yield ratio")
ax.axhline(1.0, color="k", lw=1)
ax.set(xlabel="chain length (cells)", ylabel="ratio between the phases", title="Both contrasts are edge effects")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The closed forms (winding numbers, two in-gap states only in the topological phase, the edge energy within 25 %, the
# gap), the swap test and the flag registry; the thresholds of the record `lange2026ssh`: a positive squeezing
# coefficient in the window around the gap in both phases at 30 cells with the time-ordered pair moment, a squeezing
# ratio that falls by
# more than ten from 6 to 30 cells, an H3 contrast that falls with the length, and a ring whose phases give equal yields
# to $10^{-9}$.

# %%
assert top.winding_number() == 1 and triv.winding_number() == 0
assert es["topological"]["n_edge"] == 2 and es["trivial"]["n_edge"] == 0
assert 0.8 < abs(es["topological"]["edge_energies"][0]) / split_closed < 1.25 and abs(es["topological"]["gap"] - 0.08) < 1e-12
assert swap["band_difference"] < 1e-12 and swap["winding"] == (1, 0)
assert not is_topology_specific("near_gap_harmonic_squeezing") and is_topology_specific("edge_weighted_squeezing_contrast")
assert coef[(30, "topological")].max() > 0 and coef[(30, "trivial")].max() > 0 and sq30["states"][0]["pair_moment"] == "time-ordered"
assert ratio_sq[6] > 10 * ratio_sq[30]
assert contrast_h3[10] > contrast_h3[20] > contrast_h3[30]
assert ring_dev < 1e-9
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The SSH chain's invariant, edge states and their splitting follow closed forms; the bulk bands of the two phases
#   are identical.
# - To second order in the coupling the emitted harmonics are Gaussian; the modes in the window around the gap are
#   squeezed in both phases, so this squeezing is not a topological signature.
# - The contrasts between the phases, in the harmonic yields and in the squeezing, live on the edges and fall with the
#   chain length; on a ring with uniform spacing the phases cannot be told apart.
# - Next: topology in two dimensions, [4.9 Chern insulators](09_chern_insulators.ipynb). The quantum state of
#   harmonics in general is the subject of [chapter 2](../02_quantum_hhg/README.md).
