# %% [markdown]
# An attosecond pulse that excites two electronic states at once launches an electronic coherence: the charge
# oscillates with the period $h/\Delta E$. The nuclei, which start moving at the same time, slowly destroy it: the
# nuclear wave packets on the two surfaces separate, their overlap falls (decoherence), and when they meet again the
# coherence can return (revival). Matselyukh et al. (Nat. Phys. 18, 1206 (2022), arXiv:2110.00357) measured this in
# silane, SiH$_4$: a 5.2-fs pump excites the valence states B ($2t_2^{-1}4a_1$) and C ($2t_2^{-1}5a_1$) of the neutral
# molecule, and their coherence beats with a period of 1.31-1.39 fs, decoheres within 15 fs and revives after
# 40-55 fs. (The coherence measured is that of the neutral's excited states, not of SiH$_4^+$, as the library's
# `nuclear_motion` module records.)
#
# Both states are triply degenerate ($T_2$), and the molecule's nine vibrations come in four symmetry types: the
# totally symmetric stretch $a_1$, the bend $e$ (2), the bend $t_2$ and the stretch $t_2$ (3 each). The library's
# vibronic-coupling model (`manybody.vibronic`; Köppel, Domcke and Cederbaum, Adv. Chem. Phys. 57, 59 (1984)) couples
# the six electronic components to the dimensionless normal coordinates $q_k$,
#
# $$H = \sum_k \omega_k\frac{p_k^2 + q_k^2}{2} + \sum_{IJ}|I\rangle\langle J|\Big[E_I\delta_{IJ} + \sum_k\kappa^k_{IJ}q_k
# + \sum_k\gamma^k_{IJ}\frac{q_k^2}{2}\Big],$$
#
# with the gradients of the $a_1$ stretch on the diagonal and the Jahn-Teller couplings of the $e$ and $t_2$ modes
# between the components of each state, and propagates it as a matrix product state (or a dense vector for small
# models). The parameters come from EOM-CCSD/aug-cc-pVDZ scans along each mode type (the independent-code runs of 2026-11-03), stored
# with the library.
#
# **You will learn**
# - how to build and check a vibronic-coupling model (MPO against Kronecker products, MPS against the dense vector);
# - the coherence of two degenerate manifolds (`manifold_coherence`) and its decoherence and revival times;
# - what the B-C model of SiH$_4$ gives, mode type by mode type, and where it stands against the measurement.
#
# Library modules used: `ultrafastq.manybody` (`vibronic`, `nuclear_motion`), `ultrafastq.tensornet`,
# `ultrafastq.benchmarks.runner` (the stored parameters), `ultrafastq.viz`.

# %%
import json
import math
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.manybody import (VibronicModel, decoherence_times, manifold_coherence, oscillator_operators,
                                 t2_coupling_matrices, tetrahedral_t2_model)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
EV, AU_FS = 27.211386245988, 2.4188843265857e-2

# %% [markdown]
# ## 1. The engine on small models
#
# A model of three states and three modes with random symmetric couplings: its MPO (the electronic site coupled to
# every mode, `tensornet.SumOfProductsMPO`) against the Hamiltonian built from Kronecker products. Then a $T_2$ state
# coupled to one $t_2$ mode (a Jahn-Teller system): two-site TDVP against the dense vector.

# %%
rng = np.random.default_rng(3)
lin = rng.normal(size=(3, 3, 3)) * 0.01
quad = rng.normal(size=(3, 3, 3)) * 0.004
small = VibronicModel(np.array([0.0, 0.02, 0.05]), np.array([0.01, 0.007, 0.004]), lin + lin.transpose(0, 2, 1),
                      quad + quad.transpose(0, 2, 1))
W, lay = small.mpo([5, 4, 6])
dims, e_site = lay["dims"], lay["electronic"]


def embed(ops):
    mats = [np.eye(d) for d in dims]
    for j, op in ops.items():
        mats[j] = op
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


H_kron = embed({e_site: np.diag(small.energies)})
for k in range(3):
    j, n_b = lay["mode_site"][k], lay["n_basis"][k]
    ops = oscillator_operators(n_b)
    H_kron = (H_kron + embed({j: small.omega[k] * (ops["number"] + 0.5 * np.eye(n_b))})
              + embed({j: ops["q"], e_site: small.linear[k]}) + embed({j: ops["q2"], e_site: 0.5 * small.quadratic[k]}))
mpo_dev = float(np.abs(W.dense().toarray() - H_kron).max())
print(f"MPO against the Kronecker Hamiltonian ({H_kron.shape[0]} states): {mpo_dev:.1e}")

jt = VibronicModel(np.zeros(3), np.full(3, 0.01), np.array([0.006 * A for A in t2_coupling_matrices("t2")]))
t_jt = np.linspace(0.0, 1200.0, 13)
dense = jt.propagate(np.array([0.0, 0.0, 1.0]), t_jt, n_basis=8, method="dense")
mps = jt.propagate(np.array([0.0, 0.0, 1.0]), t_jt, n_basis=8, method="mps", max_bond=40, n_steps=16)
mps_dev = float(np.abs(mps["rho"] - dense["rho"]).max())
print(f"Jahn-Teller T2 x t2: TDVP against the dense vector {mps_dev:.1e}; the pumped component keeps "
      f"{dense['rho'][-1, 2, 2].real:.3f} of its population after {t_jt[-1] * AU_FS:.0f} fs")

# %% [markdown]
# ## 2. The B-C model of SiH$_4$
#
# The stored parameters: the vertical energies of B and C, the frequency of each mode type, the gradient $\kappa$ and
# curvature change $\gamma$ of the $a_1$ stretch, and the Jahn-Teller constants $F$ of the degenerate modes. B and C
# share their $2t_2$ hole, and their Jahn-Teller constants come out within 5 % of each other with one sign: the
# splittings are the hole's.

# %%
from ultrafastq.benchmarks.runner import data_path

par = json.loads(data_path("ultrafastq/benchmarks/data/vibronic_sih4.json").read_text())["parameters"]
print("source:", par["source"])
print(f"vertical energies: B {par['vertical_ev']['B']:.3f} eV, C {par['vertical_ev']['C']:.3f} eV "
      f"(gap {par['vertical_ev']['C'] - par['vertical_ev']['B']:.3f} eV)")
for name, m in par["modes"].items():
    if m["symmetry"] == "a1":
        print(f"{name:10s} omega {m['omega_ev']:.4f} eV: kappa B {m['B']['kappa_ev']:+.3f}, C {m['C']['kappa_ev']:+.3f} eV; "
              f"gamma B {m['B']['gamma_ev']:+.3f}, C {m['C']['gamma_ev']:+.3f} eV")
    else:
        print(f"{name:10s} omega {m['omega_ev']:.4f} eV: F B {m['B']['F_ev']:.3f}, C {m['C']['F_ev']:.3f} eV "
              f"(C/B {m['F_ratio_C_over_B']:.3f}, F/omega {m['B']['F_ev'] / m['omega_ev']:.2f})")


def sih4_model(mode_types):
    """The linear vibronic model of B and C for the given mode types (the a1 stretch with its curvature change)."""
    states, omega = {}, {}
    for lab in ("B", "C"):
        st = {"E": par["vertical_ev"][lab] / EV}
        for name in mode_types:
            m = par["modes"][name]
            omega[name] = m["omega_ev"] / EV
            if m["symmetry"] == "a1":
                st[name] = (m[lab]["kappa_ev"] / EV, m[lab]["gamma_ev"] / EV)
            else:
                sign = 1.0 if lab == "B" else float(np.sign(np.nansum([s for s in m["relative_sign"] if s is not None])))
                st[name] = (sign * m[lab]["F_ev"] / EV, 0.0)
        states[lab] = st
    return tetrahedral_t2_model(states, omega, mode_types=mode_types)

# %% [markdown]
# The B–C model of all four mode types as the `vibronic_surfaces` view draws a stated cut through it: of its six
# electronic components and nine modes, the two components $B_x$ and $B_y$ of the B manifold along the $e$ bend that
# tunes them apart ($e_1$) and the $t_2$ bend that couples them ($t_{2,2}$): the Jahn–Teller intersection of the
# $2t_2$ hole, where the two adiabatic surfaces touch.

# %%
viz.mechanism(sih4_model(list(par["modes"])), "vibronic_surfaces", modes=(2, 5), states=(0, 1))

# %% [markdown]
# ## 3. Decoherence and revival, mode type by mode type
#
# The pump (linearly polarized, orientation-averaged) starts $(|B_z\rangle + |C_z\rangle)/\sqrt2$ times the ground
# vibrational state. `manifold_coherence` is the coherence of the two manifolds, the trace of the B-C block over the
# paired components normalized by the populations; `decoherence_times` reads the first fall below $1/e$ and the next
# maximum. The $a_1$ stretch couples through the identity on each state's components and commutes with the rest, so
# the full coherence is exactly the product $C(t) = C_{a_1}(t)\,C_{\rm deg}(t)$: the mode types can be computed
# apart. Here each type alone, dense, over 80 fs.

# %%
t_fs = np.arange(0.0, 80.0 + 1e-9, 0.2)
start = np.array([0, 0, 1, 0, 0, 1]) / math.sqrt(2)
coherence, info = {}, {}
for name, n_basis in (("a1_stretch", 24), ("e_bend", 28), ("t2_bend", 18), ("t2_stretch", 10)):
    t0 = time.perf_counter()
    res = sih4_model((name,)).propagate(start, t_fs / AU_FS, n_basis=n_basis, method="dense")
    coherence[name] = manifold_coherence(res["rho"], [0, 1, 2], [3, 4, 5])
    info[name] = decoherence_times(t_fs, coherence[name])
    times = ("never below 1/e" if np.isnan(info[name]["decoherence"]) else
             f"below 1/e at {info[name]['decoherence']:.1f} fs, next maximum {info[name]['revival']:.1f} fs")
    print(f"{name:10s} ({n_basis:2d} functions per mode, {time.perf_counter() - t0:4.1f} s): smallest |C| "
          f"{np.abs(coherence[name]).min():.3f}, {times}; beat {info[name]['beat_period']:.3f} fs")

a1_coarse = sih4_model(("a1_stretch",)).propagate(start, t_fs / AU_FS, n_basis=16, method="dense")
basis_dev = float(np.max(np.abs(np.abs(manifold_coherence(a1_coarse["rho"], [0, 1, 2], [3, 4, 5]))
                                - np.abs(coherence["a1_stretch"]))))
product = np.prod([np.abs(c) for c in coherence.values()], axis=0)
joint = decoherence_times(t_fs, product.astype(complex))
print(f"a1 stretch with 16 against 24 functions: {basis_dev:.1e}")
print(f"product of the four mode types: decoherence {joint['decoherence']:.1f} fs, revival {joint['revival']:.1f} fs "
      f"(height {joint['revival_height']:.2f})")

fig, ax = plt.subplots()
for name, c in coherence.items():
    ax.plot(t_fs, np.abs(c), lw=1, label=name.replace("_", " "))
ax.plot(t_fs, product, "k", lw=1.5, label="product (the B-C model)")
ax.axhline(math.exp(-1), color="0.5", ls=":", lw=1)
ax.axvspan(40, 55, color="0.85", zorder=0, label="measured revival (40-55 fs)")
ax.set(xlabel="time (fs)", ylabel=r"$|C(t)|$", title=r"B-C coherence of SiH$_4$ by mode type")
ax.legend(fontsize=8, loc="center right")
fig.tight_layout()

# %% [markdown]
# ## 4. Against the measurement
#
# The degenerate modes keep $|C|$ above 0.8: the Jahn-Teller couplings of B and C are those of their common hole and
# move both states' wave packets alike. The $a_1$ stretch alone, with different gradients for B and C, separates the
# packets: $|C|$ falls below $1/e$ at 40 fs and returns to 0.47 at 51 fs, inside the measured 40-55-fs window of the
# revival. The measured *decoherence*, within 15 fs, is not reproduced: this B-C model leaves out what the paper's
# fifteen-state model has, the population of B moving to the dark state A within 7 fs, and the eight degenerate modes
# coupled together (a matrix-product run at bond dimensions 32-64, a requested long run). The beat
# periods printed above (1.30-1.34 fs) follow from the vertical gap of the aug-cc-pVDZ calculation, shifted by the
# vibronic couplings. That gap is not converged in the basis: the vertical EOM-CCSD beat is 1.310 fs with aug-cc-pVDZ
# and 1.458 fs with aug-cc-pVTZ, both outside the measured 1.31-1.39 fs, and a larger basis is pending. The beat is
# therefore not a result of this model, only its input.

# %% [markdown]
# ## Checks
#
# The MPO exact ($10^{-14}$) and TDVP on the dense vector ($10^{-6}$); the $a_1$ stretch converged in its basis
# ($10^{-2}$); the degenerate mode types alone keeping $|C| > 0.75$; the $a_1$ stretch alone decohering between 35
# and 45 fs and reviving in the measured window; B's and C's Jahn-Teller constants within 10 % of each other.

# %%
assert mpo_dev < 1e-14 and mps_dev < 1e-6
assert basis_dev < 1e-2
assert all(np.abs(coherence[n]).min() > 0.75 for n in ("e_bend", "t2_bend", "t2_stretch"))
assert 35.0 < info["a1_stretch"]["decoherence"] < 45.0 and 40.0 <= info["a1_stretch"]["revival"] <= 55.0
assert 35.0 < joint["decoherence"] < 45.0 and 40.0 <= joint["revival"] <= 55.0
assert all(0.9 < par["modes"][n]["F_ratio_C_over_B"] < 1.1 for n in ("e_bend", "t2_bend", "t2_stretch"))
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `VibronicModel` propagates electronic states coupled to normal modes, as a matrix product state or densely, and
#   `tetrahedral_t2_model` builds the $T_2$ couplings of a tetrahedral molecule from computed scans.
# - In SiH$_4$'s B-C model the totally symmetric stretch decoheres the coherence by 40 fs and revives it near 51 fs;
#   the degenerate modes, coupling both states through their common hole, barely touch it.
# - The measured 15-fs decoherence needs more than this model (the dark state A, all modes together); the beat needs
#   a larger basis. Both are open.
# - Electronic coherences probed by attosecond transient absorption in an ion: 10.10. The decoherence of quantum
#   light in propagation: [chapter 5](../05_propagation_and_decoherence/README.md).
