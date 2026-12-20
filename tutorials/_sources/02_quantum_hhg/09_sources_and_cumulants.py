# %% [markdown]
# Every medium in the library talks to the quantized field through one interface. An **emission source**
# (`correlations.EmissionSource`) is not a state of light: it is a set of connected correlation functions of the
# medium's dipole or current, a coupling $g$ and a set of field modes. Contracting the $k$-th connected correlation
# with the mode functions gives the $k$-th cumulant of the emitted field, and the order $n$ at which a source stops
# fixes which field representation it can reach: order 1 a coherent state, order 2 a Gaussian state, order 3 a
# non-Gaussian correction (the Edgeworth rung). This is the **cumulant ladder** (`ultrafastq.correlations`).
# `ultrafastq.sources` adapts every medium to it: a driven two-level emitter, a Hubbard ring, a dissipative emitter
# through the quantum regression theorem, an intraband Bloch current, and atoms in one and three dimensions solved by
# the time-dependent Schrödinger equation (TDSE).
#
# For an atom, the second rung is the connected two-time kernel
# $K(t, t') = \langle d(t)d(t')\rangle - \langle d(t)\rangle\langle d(t')\rangle$: the mean dipole gives the coherent
# emission, $K$ the photons that the dipole's fluctuations add, which a classical current cannot carry.
#
# **You will learn**
# - how to build any registered source and check it against the protocol;
# - what the cumulant ladder of a source contains, and which representation each order reaches;
# - how the library chooses a route from a source's capability;
# - how the cumulants of $N$ independent emitters scale, and why many emitters make the field Gaussian;
# - that three routes to one atom's harmonics agree where their domains overlap, and what the classical route misses.
#
# Library modules used: `ultrafastq.sources`, `ultrafastq.correlations`, `ultrafastq.capability`, `ultrafastq.viz`.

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
# ## 1. The registry, and the protocol checks
#
# `sources.SOURCES` lists the registered media and `sources.protocol.EXAMPLES` a small instance of each (seconds to
# build). `check_source` runs the protocol on a source: the interface and its declared capability, the nesting of the
# ladder, the time grid against the modes' Nyquist frequency, a real mean, the exported kernel against the one the
# contractions use, a Hermitian positive semidefinite kernel, a physical Gaussian state, the declared regime, the
# homogeneity of the contractions, the third order where declared, and the exact joint state where one exists.

# %%
import time

from ultrafastq.sources import SOURCES, check_source, example_source
from ultrafastq.sources.protocol import EXAMPLES

reports = {}
print(f"{'source':14s} {'order':>5s} {'modes':>6s} {'times':>6s} {'checks':>7s} {'passed':>7s}  build")
for name in SOURCES:
    t0 = time.perf_counter()
    src = example_source(name)
    rep = check_source(src)
    reports[name] = (src, rep)
    print(f"{name:14s} {src.order:5d} {len(src.modes):6d} {rep['n_times']:6d} {len(rep['checks']):7d} {str(rep['passed']):>7s}"
          f"  {time.perf_counter() - t0:4.1f} s")
print("\nthe two-level emitter:", EXAMPLES["two_level"][1])

# %% [markdown]
# The six example sources as their cards: each with its coupling, its order and modes, what its engine provides, the
# regime of its model and $|K(t, t')|$, and a glyph by its kernel (a lattice for the Hubbard ring, a crystal's band
# for the intraband current, an atom for the emitters and the TDSE atoms). The dissipative emitter's class has no
# adapter of its own, so it is drawn through the source protocol, as its card says.

# %%
display(*(viz.draw(s) for s, _ in reports.values()))

# %% [markdown]
# The checks of the two-level emitter in detail. One check is informational (`required` false): whether the
# three-point provider is the symmetric trilinear form off the diagonal, which the ladder never uses.

# %%
for key, chk in reports["two_level"][1]["checks"].items():
    flag = "" if chk.get("required", True) else "   (informational)"
    val = chk.get("value")
    print(f"{key:30s} {str(chk['passed']):5s} value {val if val is None else f'{val:.3g}'}{flag}")

# %% [markdown]
# ## 2. The cumulant ladder
#
# `correlations.reachable_representation(order)` names the representation each order reaches: G (Gaussian) for orders
# 1-2, L (the third-order, non-Gaussian rung) beyond. A source's `cumulants(k)` returns its contractions; `moments()`
# gives the coherent amplitude $\alpha = \langle\hat a\rangle$, the normal moment $N = \langle\delta\hat a^\dagger\delta\hat a\rangle$
# and the pair moment $M = \langle\delta\hat a\,\delta\hat a\rangle$, and `third()` the third cumulant $\kappa_3$.
# `classify()` and `correlations.anti_bunching_condition` compare the third cumulant with the second: the deficit
# $|\kappa_3|/|\kappa_2|^{3/2}$ says whether the Gaussian rung suffices. For the strongly driven two-level emitter it
# does not: the light needs the third rung, and a Gaussian description cannot show anti-bunching.

# %%
from ultrafastq.correlations import anti_bunching_condition, reachable_representation

print("reachable representation by order:", {k: reachable_representation(k) for k in (1, 2, 3, 4)})
two = reports["two_level"][0]
c3 = two.cumulants(3)
mom = c3.moments()
print(f"two-level emitter (g = {two.coupling}): alpha = {complex(mom.alpha[0]):.5f}, N = {mom.normal[0, 0].real:.3e}, "
      f"M = {complex(mom.pair[0, 0]):.3e}, kappa_3 = {complex(c3.third(0)):.3e}")
print("classification:", c3.classify())
print("anti-bunching condition:", anti_bunching_condition(c3))
print("capability provides:", sorted(two.capability().provides))

# %% [markdown]
# ## 3. Which route serves which observable
#
# `route_table_for_source` reads a source's capability and its kernel and recommends a route to each observable: the
# ensemble of classical emissions only when the connected kernel carries less than 1 % of the photons, the current
# correlation (the Gaussian rung) when the kernel matters, the exact joint state when the source has one. For the
# two-level emitter the kernel carries more than half of the photons, so the ensemble is excluded.

# %%
from ultrafastq.sources import route_table_for_source

for name in ("two_level", "tdse_atomic"):
    print(f"{name}:")
    for obs, row in route_table_for_source(reports[name][0]).items():
        print(f"  {obs:22s} recommended: {str(row['recommended']):20s} applicable: {row['applicable']}")
reason = route_table_for_source(two)["traced_spectrum"]["excluded"]["ensemble"]
print("\nwhy not the ensemble for the two-level emitter:", reason)

# %% [markdown]
# ## 4. Many independent emitters
#
# $N$ identical, independently driven emitters coupled to the same mode add their cumulants (`n_emitter_scaling`): every
# cumulant grows as $N$, so the coherent intensity $|\alpha|^2$ grows as $N^2$ while the connected parts grow as $N$.
# The deficit $|\kappa_3|/|\kappa_2|^{3/2}$ therefore falls as $N^{-1/2}$, the central limit theorem of the emitted
# field: many emitters make the light Gaussian, and the Gaussian $g^{(2)}$ falls towards one as the coherent part
# takes over. A macroscopic jet (chapter 5) is the large-$N$ end of this scaling.

# %%
from ultrafastq.correlations import n_emitter_scaling

Ns = np.array([1, 2, 5, 10, 30, 100])
scal = {}
for n in Ns:
    cN = n_emitter_scaling(c3, int(n))
    ab = anti_bunching_condition(cN)
    scal[n] = (cN.moments(), complex(cN.third(0)), ab)
    print(f"N = {n:3d}: |alpha|^2 = {abs(scal[n][0].alpha[0])**2:.3e}, N_normal = {scal[n][0].normal[0, 0].real:.3e}, "
          f"deficit = {ab['deficit']:.4f}, Gaussian g2 = {ab['g2_gaussian']:.4f}")

fig, ax = plt.subplots()
ax.loglog(Ns, [scal[n][2]["deficit"] for n in Ns], "o-", label=r"deficit $|\kappa_3|/|\kappa_2|^{3/2}$")
ax.loglog(Ns, scal[1][2]["deficit"] / np.sqrt(Ns), "k:", label=r"$\propto N^{-1/2}$")
ax.set(xlabel="emitters $N$", ylabel="deficit", title="Many emitters make the field Gaussian")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 5. Three routes to one atom agree
#
# `sources.protocol.atomic_route_agreement` computes the photon numbers and coherent amplitudes of H3 and H5 of the 1D
# neon atom (400 nm, $10^{14}$ W/cm², two cycles, a weak cavity coupling) by three routes: the kernel route (the
# source's cumulants), the classical route (one member of the ensemble: the coherent emission of the mean dipole) and
# the exact electron-plus-two-modes wavefunction (`qedhhg.HarmonicModeQED`). The tolerances are stated before the
# computation (1 %, and round-off for two expressions of the same dipole). The classical route reproduces the coherent
# amplitudes but not the photon numbers: it misses the photons of the connected kernel.
# `two_level_route_agreement` does the same for the two-level emitter at order 3, against its exact joint state and
# the regression route.

# %%
from ultrafastq.sources.protocol import atomic_route_agreement, two_level_route_agreement

t0 = time.perf_counter()
ag = atomic_route_agreement()
print(f"atomic route agreement ({time.perf_counter() - t0:.0f} s), tolerances {ag['tolerances']}")
routes = ag["routes"]
for i, q in enumerate(ag["setup"]["orders"]):
    pk, pe, pc = routes["current_correlation"]["photons"][i], routes["fock_exact"]["photons"][i], routes["ensemble"]["photons"][i]
    print(f"  H{q}: photons kernel {pk:.5e}, exact {pe:.5e} ({100 * (pk / pe - 1):+.3f} %), "
          f"classical {pc:.5e} ({100 * (pc / pe - 1):+.1f} %)")
tl = two_level_route_agreement()
print("two-level emitter, kernel against exact joint state (relative deviations):",
      {k: f"{v:.1e}" for k, v in tl["deviations"].items()})
print("tolerances:", tl["tolerances"])

# %% [markdown]
# ## Checks
#
# Every registered source passes its protocol; the ladder's representations; the two-level emitter needs the third
# rung; the $N$-emitter scaling of every cumulant and the $N^{-1/2}$ fall of the deficit; and the route agreements
# within their stated tolerances, with the classical route short of the exact photon numbers.

# %%
assert all(rep["passed"] for _, rep in reports.values())
assert [reachable_representation(k) for k in (1, 2, 3)] == ["G", "G", "L"]
assert c3.classify()["kind"] == "non_gaussian" and anti_bunching_condition(c3)["needs_third_rung"]
for n in Ns:
    m, k3, ab = scal[n]
    assert np.allclose(m.alpha, n * mom.alpha, rtol=1e-12) and np.allclose(m.normal, n * mom.normal, rtol=1e-12)
    assert abs(k3 - n * complex(c3.third(0))) < 1e-12 * abs(n * c3.third(0)) + 1e-18
    assert abs(ab["deficit"] * np.sqrt(n) / scal[1][2]["deficit"] - 1) < 1e-9
assert scal[100][2]["g2_gaussian"] < scal[1][2]["g2_gaussian"]
tol = ag["tolerances"]
for i in range(2):
    pk, pe, pc = routes["current_correlation"]["photons"][i], routes["fock_exact"]["photons"][i], routes["ensemble"]["photons"][i]
    assert abs(pk / pe - 1) < tol["photons_kernel_vs_exact"] and pc < pe
assert all(tl["deviations"][k] < tl["tolerances"]["moments_kernel_vs_exact"] for k in ("alpha", "normal", "pair", "photons"))
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - An emission source exports connected correlation functions, a coupling and modes; `check_source` verifies the
#   protocol on any of them, including your own (`sources.register_source`).
# - The cumulant ladder decides the representation: order 2 gives the Gaussian comb of notebook 2.8, order 3 the
#   non-Gaussian rung that anti-bunching needs.
# - $N$ independent emitters add cumulants; the field becomes Gaussian as $N^{-1/2}$.
# - For one atom, the kernel route matches the exact two-mode wavefunction within 1 %, while the classical current
#   misses the fluctuation photons.
# - Next: photon counting with click detectors, and the witnesses of non-classical and non-Gaussian light
#   ([2.10](10_click_statistics.ipynb)).
#   Collective emission of real media is in [chapter 5](../05_propagation_and_decoherence/README.md).
