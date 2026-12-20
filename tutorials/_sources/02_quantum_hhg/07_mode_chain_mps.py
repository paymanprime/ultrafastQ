# %% [markdown]
# With $N$ quantized harmonic modes and a Fock cutoff $n_c$ per mode, the dense joint state of notebook 2.6 grows as
# $(n_c + 1)^N$: two modes are easy, sixteen are not. `qedhhg.mode_chain.MultimodeQEDChain` writes
# the electron and many modes as one matrix-product state (MPS). The electron couples to every mode through the same
# operator,
#
# $$H(t) = H_A + xE(t) + \sum_n \omega_n \hat a_n^\dagger\hat a_n + x f(t)\sum_n c_n(\hat a_n + \hat a_n^\dagger),
# \qquad c_n = \lambda\sqrt{\omega_n/2},$$
#
# a star. An orthogonal change of modes, the chain mapping of Chin, Rivas, Huelga and Plenio, J. Math. Phys. 51, 092109
# (2010), turns the star into a chain: the Lanczos tridiagonalization of ${\rm diag}(\omega_n)$ started from
# $c/|c|$ gives modes $\hat b_k = \sum_n Q_{nk}\hat a_n$ with
#
# $$\sum_n\omega_n\hat a_n^\dagger\hat a_n = \sum_k\epsilon_k\hat b_k^\dagger\hat b_k
# + \sum_k t_k(\hat b_k^\dagger\hat b_{k+1} + {\rm h.c.}),$$
#
# $$\sum_n c_n(\hat a_n + \hat a_n^\dagger) = |c|(\hat b_0 + \hat b_0^\dagger),$$
#
# exactly. The electron (first site, its lowest eigenstates, no absorber, so the evolution is unitary) couples to the
# first chain mode only, and every term acts on neighbouring sites: the natural form for an MPS, propagated by the
# two-site time-dependent variational principle (TDVP, `tensornet.tdvp_evolve`). The photon numbers and amplitudes of
# the original modes follow from the chain modes'
# one-body correlations, $\langle\hat a_m^\dagger\hat a_n\rangle = \sum_{kl}Q_{mk}Q_{nl}\langle\hat b_k^\dagger\hat b_l\rangle$.
#
# Status: the chain and the star in the original modes are two truncations of one Hamiltonian; they meet as the Fock
# cutoff grows (1.3e-4 apart at cutoff 4), and the check at cutoffs 5-6 awaits the requested long runs. At the low
# cutoffs used here the chain works and is checked below against an independent propagator.
#
# **You will learn**
# - that the chain mapping is exact, and what it does to the couplings;
# - how `MultimodeQEDChain` reproduces the grid propagator of `HarmonicModeQED` for two modes;
# - that at weak coupling the coherent photons are those of the classical current of the electron;
# - how six modes run as an MPS, and how to check convergence in the bond dimension.
#
# Library modules used: `ultrafastq.qedhhg`, `ultrafastq.tensornet`, `ultrafastq.viz`.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The chain mapping is exact
#
# Thirty-two odd harmonics (H3-H65 of 800 nm) with the reference coupling $\lambda = 0.015$. `chain_mapping` returns the
# orthogonal $Q$, the chain energies $\epsilon_k$, the hoppings $t_k$ and the coupling $|c|$ of the first chain mode.
# Three identities hold to round-off: $Q^TQ = 1$, $Q^T{\rm diag}(\omega)Q$ is the tridiagonal chain, and the coupling
# vector is $|c|$ times the first chain mode.

# %%
from ultrafastq.qedhhg.mode_chain import chain_mapping

w_modes = 0.057 * np.arange(3, 67, 2)
c = 0.015 * np.sqrt(w_modes / 2)
ch = chain_mapping(w_modes, c)
Q = ch["Q"]
dev_orth = np.abs(Q.T @ Q - np.eye(w_modes.size)).max()
dev_couple = np.abs(Q.T @ c - np.eye(w_modes.size)[0] * np.linalg.norm(c)).max()
print(f"{w_modes.size} modes: tridiagonal residual {ch['residual']:.1e}, orthogonality {dev_orth:.1e}, coupling {dev_couple:.1e}")
print(f"|c| = {ch['coupling']:.5f} = sqrt(sum c_n^2) = {np.linalg.norm(c):.5f}")

# %% [markdown]
# The star and its chain, drawn by the `mode_chain` view for these 32 modes and couplings: the couplings $|c_q|$
# grow as $\sqrt{\omega_q}$, and in the chain the electron couples to the first site only, through $|c|$, while the
# on-site energies settle at the band's centre and the hoppings fall towards the chain's end.

# %%
viz.mechanism(name="mode_chain", orders=tuple(range(3, 67, 2)), omega=0.057, couplings=tuple(c * 1e3))

# %% [markdown]
# ## 2. Two modes: the MPS against the grid propagator
#
# The setting of the library's record `qed_mode_chain`: the neon well on a box of 80 atomic units (a.u.; spacing
# 0.4, no absorber,
# so both engines are unitary in the same periodic box), the third and fifth harmonics, $10^{14}$ W/cm², a two-cycle
# pulse and the default coupling $\lambda = 0.015$. The chain keeps the 60 lowest electron states and three quanta in
# each chain mode; `HarmonicModeQED` propagates the full electron grid with three quanta per original mode. Both report
# the photon state given the electron in its ground state. The first chain modes carry the length-gauge dressing of an
# electron far from the core, so its two-photon correlations converge more slowly in the cutoff than a star's
# (`fock_cutoff` accepts one value per chain mode).

# %%
from ultrafastq.qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom, photon_observables
from ultrafastq.qedhhg.mode_chain import MultimodeQEDChain

atom = ModelAtom(ElectronGrid(80.0, 0.4), absorber_width=0.0)
t0 = time.perf_counter()
mc2 = MultimodeQEDChain(atom, orders=(3, 5), fock_cutoff=(3, 3), n_electron_states=60, cycles=2.0)
chain2 = mc2.propagate(dt=0.1, max_bond=None, correlations=True)
t_chain = time.perf_counter() - t0
t0 = time.perf_counter()
grid2 = HarmonicModeQED(atom, orders=(3, 5), fock_cutoff=3, cycles=2.0, dt=0.05).propagate()
obs2 = photon_observables(grid2["photon_state"])
t_grid = time.perf_counter() - t0
G_chain = chain2["correlations"]["G"]
G_grid = np.array([[obs2["aa1"], obs2["cross"]], [obs2["cross"], obs2["aa2"]]])
n_grid = np.array([obs2["n1"], obs2["n2"]])
print(f"MPS chain ({t_chain:.0f} s, bond dimension {chain2['max_bond']}) and grid propagator ({t_grid:.0f} s):")
for i, q in enumerate((3, 5)):
    print(f"  H{q}: photons {chain2['photon_numbers'][i]:.6e} against {n_grid[i]:.6e}; "
          f"<a+^2 a^2> {G_chain[i, i]:.4e} against {G_grid[i, i]:.4e}")
print(f"  R_35: {chain2['correlations']['cauchy_schwarz'][0, 1]:.4f} against {obs2['R']:.4f}")
print(f"  probability of the electron's ground state: {chain2['ground_population']:.7f}")

# %% [markdown]
# The two-mode chain of this comparison as its card: its harmonics, three quanta per chain mode, the 60 electron
# states it keeps and the two-cycle pulse it holds.

# %%
viz.draw(mc2)

# %% [markdown]
# ## 3. Weak coupling: the classical current
#
# At first order in the coupling, the coherent amplitudes of the modes are those of the classical current of the
# electron alone, $\langle\hat a_n\rangle(T) = -ic_n e^{-i\omega_nT}\int f(t)\langle x\rangle(t)e^{i\omega_n t}dt$
# (`classical_amplitudes`, notebook 2.3's displacement picture). Scaling the couplings by $s$ (`coupling_scale`), the
# relative deviation of the MPS's coherent photons, traced over the electron, falls as $s^2$.

# %%
weak = {}
for s in (0.2, 0.1):
    mc = MultimodeQEDChain(atom, orders=(3, 5), fock_cutoff=2, n_electron_states=60, cycles=2.0, coupling_scale=s)
    r = mc.propagate(dt=0.1, max_bond=None)
    cl = mc.classical_amplitudes(n_steps=4000)
    weak[s] = np.abs(r["traced"]["coherent_photons"] / cl["coherent_photons"] - 1)
    print(f"s = {s}: |coherent photons / classical current - 1| = {weak[s][0]:.2e} (H3), {weak[s][1]:.2e} (H5)")
ratio = weak[0.2] / weak[0.1]
print(f"halving s divides the deviation by {ratio[0]:.2f} (H3) and {ratio[1]:.2f} (H5)")

# %% [markdown]
# ## 4. Six modes as an MPS
#
# Six harmonics, H3-H13, at $s = 0.1$, with 30 electron states and two quanta per chain mode: the dense state would hold
# $30 \times 3^6 \approx 2\times10^4$ amplitudes, the MPS of bond dimension $D$ far fewer. The TDVP step is
# $\Delta t = 0.2$ a.u. here (second order in $\Delta t$; the record uses 0.1). Two bond dimensions show the
# convergence; the discarded weight measures what the truncation drops. Production runs take more electron states,
# more modes and larger $D$ (sixteen modes at $D = 32$ in the record).

# %%
six = {}
orders6 = (3, 5, 7, 9, 11, 13)
mc6 = MultimodeQEDChain(atom, orders=orders6, fock_cutoff=2, n_electron_states=30, cycles=2.0, coupling_scale=0.1)
cl6 = mc6.classical_amplitudes(n_steps=4000)
for D in (8, 16):
    t0 = time.perf_counter()
    six[D] = mc6.propagate(dt=0.2, max_bond=D)
    print(f"D = {D:2d}: {time.perf_counter() - t0:4.0f} s, bond {six[D]['max_bond']}, discarded weight {six[D]['discarded']:.1e}")
print(f"{'order':>5s} {'n (D = 8)':>12s} {'n (D = 16)':>12s} {'rel. change':>12s} {'coherent / classical':>21s}")
for i, q in enumerate(orders6):
    n8, n16 = six[8]["photon_numbers"][i], six[16]["photon_numbers"][i]
    print(f"{q:5d} {n8:12.4e} {n16:12.4e} {abs(n8 / n16 - 1):12.1e} "
          f"{six[16]['traced']['coherent_photons'][i] / cl6['coherent_photons'][i]:21.4f}")

fig, ax = plt.subplots()
ax.semilogy(orders6, six[16]["photon_numbers"], "o-", label="MPS, D = 16: photons given the ground state")
ax.semilogy(orders6, cl6["coherent_photons"], "s--", label="classical current (first order)")
ax.set(xlabel="harmonic order", ylabel="photons per mode", title="Six quantized harmonics, s = 0.1")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The three identities of the chain mapping; the two-mode MPS against the grid propagator (photon numbers within
# $10^{-4}$, $R$ and the two-photon moments within a few per cent at three quanta); the $s^2$ fall of the
# deviation from the classical current; and the convergence of six modes in the bond dimension.

# %%
assert ch["residual"] < 1e-12 and dev_orth < 1e-12 and dev_couple < 1e-12
assert np.max(np.abs(chain2["photon_numbers"] / n_grid - 1)) < 1e-4
assert abs(chain2["correlations"]["cauchy_schwarz"][0, 1] / obs2["R"] - 1) < 0.03
assert np.max(np.abs(np.diag(G_chain) / np.diag(G_grid) - 1)) < 0.03
assert 0.99999 < chain2["ground_population"] < 1.0
assert np.all((ratio > 3.0) & (ratio < 5.0)) and weak[0.1].max() < 5e-3
assert np.max(np.abs(six[8]["photon_numbers"] / six[16]["photon_numbers"] - 1)) < 5e-3
assert six[16]["discarded"] < six[8]["discarded"]
assert np.all(np.abs(six[16]["traced"]["coherent_photons"] / cl6["coherent_photons"] - 1) < 0.05)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The chain mapping turns the star of $N$ modes into a nearest-neighbour chain exactly; the electron couples to one
#   chain mode.
# - `MultimodeQEDChain` propagates the electron and the chain as an MPS by two-site TDVP and reports the photon state
#   of the original modes, given the electron's ground state; for two modes it agrees with the grid propagator.
# - At weak coupling its coherent photons are those of the classical current, with a deviation falling as $s^2$.
# - Many modes cost polynomially in the bond dimension; check convergence in $D$ and the discarded weight.
# - Next: the comb of many modes as a Gaussian state, where only first and second moments are kept
#   ([2.8](08_gaussian_comb.ipynb)).
