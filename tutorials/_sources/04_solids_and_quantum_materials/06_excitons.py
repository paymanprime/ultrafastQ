# %% [markdown]
# The independent-electron SBE miss the attraction between an excited electron and the hole it leaves. Bound
# electron-hole pairs, excitons, appear as sharp lines below the gap; in two-dimensional materials, where screening is
# weak, they bind by hundreds of meV. The library adds the attraction in the screened Hartree-Fock approximation: in
# the velocity gauge and the orbital basis,
#
# $$i\,\partial_t\rho(k) = [H(k + A) + \Sigma(k, t), \rho(k)], \qquad
# \Sigma_{ab}(k, t) = -\sum_{k'} K_{ab}(k - k')\,[\rho(k', t) - \rho_\mathrm{eq}(k' + A)]_{ab},$$
#
# the exchange self-energy of a model interaction $V$ (Haug and Koch, *Quantum Theory of the Optical and Electronic
# Properties of Semiconductors*, 5th ed. (2009); in the orbital basis, Molinero et al., Sci. Adv. 10, eadn6985 (2024)).
# Linearized about the ground state, the equations give the Wannier equation, whose eigenvalues are the exciton
# energies.
#
# **You will learn**
# - the interactions of `solids.excitonic`: soft Coulomb in 1D, Coulomb and Rytova-Keldysh in 2D;
# - the Wannier equation on a box grid and the two-dimensional hydrogen series, $E_{1s} = E_g - 4\,\mathrm{Ry}^*$;
# - how the screening length of a 2D material reduces the binding;
# - that the excitonic SBE reduce to the plain SBE without interaction, and ring at the exciton line under a weak probe;
# - what the attraction does to the excitation by a strong field.
#
# Library modules used: `ultrafastq.solids.excitonic`, `ultrafastq.solids.sbe`, `ultrafastq.viz`.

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
# ## 1. The two-dimensional hydrogen series
#
# The textbook check is the two-band semiconductor with parabolic bands (`ParabolicTwoBand`: gap $E_g$, masses $m_e$,
# $m_h$, a constant interband dipole) in two dimensions with $V(r) = 1/\varepsilon r$. Its bound states are
# $E_n = E_g - \mathrm{Ry}^*/(n - 1/2)^2$ with $\mathrm{Ry}^* = \mu/2\varepsilon^2$: the 1s exciton is bound by
# $4\,\mathrm{Ry}^*$, four times the three-dimensional value. Here $m_e = m_h = 2$ ($\mu = 1$), $\varepsilon = 1$, so
# $\mathrm{Ry}^* = 0.5$ hartree. `wannier_equation` solves the linearized problem on a box grid of momenta (spacing
# $h = 0.5$ bohr$^{-1}$, half-width $L$); the singular point $q = 0$ of $V(q) = 2\pi/\varepsilon q$ gets the corrected
# weight of Lyness (Math. Comp. 30, 1 (1976)). The truncation of the box costs $O(1/L^2)$, so two box sizes extrapolate.

# %% [markdown]
# The model of this section as `exciton_levels` draws it: the two-band semiconductor with $E_g = 1$ hartree and
# $m_e = m_h = 2$ in two dimensions, with the attraction $1/\varepsilon r$ at $\varepsilon = 1$, on the box of the
# second run below ($L = 16$ bohr$^{-1}$, $64^2$ points, $h = 0.5$ bohr$^{-1}$). Its 1s is bound by 3.91 Ry* (53.2
# eV), 2.2 % short of the closed form $4\,\mathrm{Ry}^* = 54.4$ eV, which the view's check holds to 4 %; the boxes
# of $L$ = 8, 16 and 32 bohr$^{-1}$ below give 3.70, 3.91 and 3.98 Ry*, and their $1/L^2$ extrapolation 3.9985 Ry*.
# The binding exceeds the gap: the model checks the solver and is no material.

# %%
from ultrafastq.solids.excitonic import ParabolicTwoBand

pm = ParabolicTwoBand(gap=1.0, mass_e=2.0, mass_h=2.0, dim=2)
viz.mechanism(pm, "exciton_levels", epsilon=1.0, n_k=64, k_max=16.0)

# %%
from ultrafastq.solids.excitonic import BoxKernel, box_grid, coulomb_2d, wannier_equation

Ry = pm.reduced_mass / 2.0
print(f"{pm.name}: reduced mass {pm.reduced_mass:.3f}, Ry* = {Ry:.3f} hartree")
binding = {}
for L in (8.0, 16.0, 32.0):
    r = wannier_equation(pm, BoxKernel(coulomb_2d(1.0), box_grid(L, int(4 * L), 2)), tda=True, method="sparse", n_states=1)
    binding[L] = (pm.gap - r["energies"][0]) / Ry
    print(f"L = {L:4.0f} bohr^-1 ({int(4 * L)}^2 points): E_g - E_1s = {binding[L]:.5f} Ry*")
extrapolated = (4 * binding[32.0] - binding[16.0]) / 3
ratio_trunc = (4 - binding[16.0]) / (4 - binding[32.0])
print(f"truncation error ratio from L = 16 to 32: {ratio_trunc:.2f} (1/L^2 gives 4); extrapolated binding {extrapolated:.5f} Ry*")

fig, ax = plt.subplots()
Ls = np.array(sorted(binding))
ax.plot(1 / Ls**2, [binding[L] for L in Ls], "o", label="Wannier equation on the box grid")
ax.plot([0, 1 / 16**2], [extrapolated, binding[16.0]], "--", label=r"$1/L^2$ extrapolation")
ax.axhline(4.0, color="k", lw=1, label=r"closed form $4\,\mathrm{Ry}^*$")
ax.set(xlabel=r"$1/L^2$ (bohr$^2$)", ylabel=r"$E_g - E_{1s}$ (Ry*)", title="The 1s exciton of the 2D two-band model")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Excited states come from the same solver: `n_states` asks for the lowest few. On box grids it uses LOBPCG,
# restarted from its own block until every residual $|Ax - Ex|$ is below $10^{-7}$ (`max_residual`), which degenerate
# pairs such as $2p_\pm$ need. In two dimensions all states of a shell $n$ are degenerate, at
# $E_g - E_n = 4\,\mathrm{Ry}^*/(2n - 1)^2$: 0.444 Ry* for $n = 2$ ($2s$, $2p_\pm$) and 0.16 Ry* for $n = 3$. The
# excited excitons are larger, so they need a finer spacing $h$ (a longer real-space period $2\pi/h$) than the 1s.

# %%
shells = {}
for L, n, ns in ((16.0, 128, 5), (16.0, 256, 8)):
    r = wannier_equation(pm, BoxKernel(coulomb_2d(1.0), box_grid(L, n, 2)), tda=True, method="sparse", n_states=ns)
    h = 2 * L / n
    shells[h] = r
    bright = r["oscillator"] / r["oscillator"][0]
    print(f"h = {h} bohr^-1 ({n}^2 points), {ns} states, largest residual {r['max_residual']:.0e}: bindings "
          + ", ".join(f"{(pm.gap - e) / Ry:.4f}" for e in r["energies"]) + " Ry*")
    print("   oscillator strengths relative to 1s: " + ", ".join(f"{x:.3f}" for x in bright))

# %% [markdown]
# With $h = 0.25$ the $n = 2$ shell lies within 1 % of 4/9 Ry* (the $2p$ pair degenerate, the $2s$ state slightly
# below), but the fifth state, the first of the $n = 3$ shell, is bound 24 % too strongly. Halving the spacing puts the
# $n = 2$ shell within 0.7 % and four states of the $n = 3$ shell within 3 % of 4/25 Ry*. Only the $s$ states are
# bright.

# %% [markdown]
# ## 2. Screening in a two-dimensional material
#
# In a monolayer the field lines of the electron-hole pair run mostly outside the layer, and the polarizable layer
# screens them only at short distance. The Rytova-Keldysh potential (Keldysh, JETP Lett. 29, 658 (1979); Cudazzo,
# Tokatly and Rubio, Phys. Rev. B 84, 085406 (2011)) captures this with a screening length $r_0$:
# $V(q) = 2\pi/q(\varepsilon + r_0 q)$. It is Coulomb for $r_0 \to 0$, and a larger $r_0$ weakens the binding. Bigger
# excitons need a finer momentum spacing (a larger real-space period $2\pi/h$): for $r_0 \le 2$ bohr the bindings change
# by less than 0.005 Ry* from $h = 0.25$ to $0.125$ bohr$^{-1}$ (the two columns); larger screening lengths need finer
# spacings still.

# %%
from ultrafastq.solids.excitonic import keldysh_2d

keldysh = {}
print(f"{'r0 (bohr)':>9s} {'binding (Ry*), h = 0.25':>24s} {'h = 0.125':>10s}")
for r0 in (1e-6, 0.5, 1.0, 2.0):
    pair = []
    for L, n in ((16.0, 128), (16.0, 256)):
        r = wannier_equation(pm, BoxKernel(keldysh_2d(r0, 1.0), box_grid(L, n, 2)), tda=True, method="sparse", n_states=1)
        pair.append((pm.gap - r["energies"][0]) / Ry)
    keldysh[r0] = pair
    print(f"{r0:9.0e} {pair[0]:24.5f} {pair[1]:10.5f}")
coulomb_16 = wannier_equation(pm, BoxKernel(coulomb_2d(1.0), box_grid(16.0, 128, 2)), tda=True, method="sparse", n_states=1)
coulomb_16 = (pm.gap - coulomb_16["energies"][0]) / Ry
print(f"Coulomb on the same grid: {coulomb_16:.5f} Ry*")

# %% [markdown]
# ## 3. The excitonic SBE: zero interaction and conservation
#
# `sbe_excitonic` propagates the equations above with a predicted midpoint self-energy (second order in the step,
# unitary). With the interaction scaled to zero it must be the SBE of notebook 4.2 bit for bit; with the interaction
# the trace of $\rho$ stays one. The test crystal is the Rice-Mele chain (B displaced by 2 bohr) with the soft-Coulomb
# potential $V(x) = s\,e^{-\kappa\sqrt{x^2 + a^2}}/\sqrt{x^2 + a^2}$ (Javanainen, Eberly and Su, Phys. Rev. A 38, 3430
# (1988), with a screening factor). The local-field (Hartree) term, `hartree=True`, vanishes when all orbitals sit at
# one site and changes the current when they do not.

# %%
from ultrafastq.solids import rice_mele, sbe_velocity_gauge
from ultrafastq.solids.excitonic import sbe_excitonic, soft_coulomb_1d

w = 0.014
T15 = 1.5 * 2 * np.pi / w


def pulse15(t):
    return 0.004 * np.sin(np.pi * np.asarray(t) / T15) ** 2 * np.cos(w * np.asarray(t))


t15 = np.linspace(0.0, T15, 301)
chain = rice_mele(separation=2.0)
V1 = soft_coulomb_1d(0.3, 8.0, 100.0)
zero = sbe_excitonic(chain, pulse15, t15, interaction=V1.scaled(0.0), n_k=8, T2=200.0, T1=1000.0)
plain = sbe_velocity_gauge(chain, pulse15, t15, n_k=8, T2=200.0, T1=1000.0)
identical = np.array_equal(zero["current"], plain["current"]) and np.array_equal(zero["conduction_population"],
                                                                                 plain["conduction_population"])
withV = sbe_excitonic(chain, pulse15, t15, interaction=V1, n_k=8)
dev_trace = np.max(np.abs(withV["trace"] - 1))
print(f"interaction scaled by zero: identical to sbe_velocity_gauge bit for bit: {identical}")
print(f"with the interaction: trace conserved to {dev_trace:.1e}; largest |Sigma| {np.max(withV['sigma_max']):.2e} hartree")
hartree = {}
for sep in (0.0, 2.0):
    m = rice_mele(separation=sep)
    a = sbe_excitonic(m, pulse15, t15, interaction=V1, n_k=8)
    b = sbe_excitonic(m, pulse15, t15, interaction=V1, n_k=8, hartree=True)
    hartree[sep] = np.max(np.abs(a["current"] - b["current"])) / np.max(np.abs(a["current"]))
    print(f"B displaced by {sep} bohr: the Hartree term changes the current by {hartree[sep]:.1e} of its peak")

# %% [markdown]
# ## 4. The exciton line of the SBE
#
# A weak, short probe excites the chain (Rice-Mele, soft Coulomb $s = 0.5$, $a = 8$ bohr, screening length 100 bohr,
# 16 points); afterwards the current rings at the excitation energies. `peak_frequency` locates the line (a
# Blackman-Harris window over 250-1850 a.u.), and it must sit at the lowest eigenvalue of the full linearized problem
# (`wannier_equation` on the same grid and the same $V$), well below the edge of the continuum. The integrator is second
# order, so the offset of the line falls fourfold when the step halves, and the Richardson value meets the eigenvalue.

# %%
from ultrafastq.solids.excitonic import LatticeKernel, peak_frequency

rm = rice_mele()
K16 = LatticeKernel(rm, soft_coulomb_1d(0.5, 8.0, 100.0), 16)
full = wannier_equation(rm, K16)
tda = wannier_equation(rm, K16, tda=True)
E_x, edge = full["energies"][0], full["transition_min"]
print(f"lowest exciton {E_x:.6f} hartree = {E_x * 27.2114:.3f} eV; continuum edge on the grid {edge * 27.2114:.3f} eV; "
      f"binding {full['binding'][0] * 27.2114:.3f} eV")
print(f"oscillator strengths of the four lowest states: {np.round(full['oscillator'][:4] / full['oscillator'][0], 3).tolist()}; "
      f"Tamm-Dancoff shift {(tda['energies'][0] - E_x) * 27.2114e3:+.3f} meV")
A0, tc, tau, wc = 1e-5, 120.0, 20.0, 0.04


def probe(t):
    t = np.asarray(t, float)
    g = np.exp(-((t - tc) ** 2) / (2 * tau**2))
    return -A0 * g * (wc * np.cos(wc * (t - tc)) - (t - tc) / tau**2 * np.sin(wc * (t - tc)))


lines, runs = {}, {}
for dt in (2.0, 1.0):
    tt = np.arange(0.0, 1850.0 + dt / 2, dt)
    runs[dt] = sbe_excitonic(rm, probe, tt, kernel=K16, record_every=int(round(4.0 / dt)))
    lines[dt] = peak_frequency(runs[dt]["t"], runs[dt]["current"], (0.02, 0.05), t_start=250.0)["omega"]
    print(f"dt = {dt} a.u.: line at {lines[dt]:.7f} hartree, offset {lines[dt] - E_x:+.2e}")
richardson = (4 * lines[1.0] - lines[2.0]) / 3
print(f"offset ratio {(lines[2.0] - E_x) / (lines[1.0] - E_x):.2f}; Richardson value {richardson - E_x:+.1e} hartree from the eigenvalue")

r1 = runs[1.0]
sel = r1["t"] >= 250.0
win = np.blackman(int(np.sum(sel)))
dt_rec = r1["t"][1] - r1["t"][0]
J = np.abs(np.fft.rfft(r1["current"][sel] * win, n=8 * int(np.sum(sel))))
om = 2 * np.pi * np.fft.rfftfreq(8 * int(np.sum(sel)), dt_rec)
fig, ax = plt.subplots()
band = (om > 0.015) & (om < 0.2)
ax.semilogy(om[band] * 27.2114, J[band] / J[band].max(), label="current after the probe")
for i, Ei in enumerate(full["energies"][:4]):
    ax.axvline(Ei * 27.2114, color="C3", ls=":", lw=1, label="Wannier-equation eigenvalues" if i == 0 else None)
ax.axvline(edge * 27.2114, color="k", ls="--", lw=1, label="continuum edge")
ax.set(xlabel="energy (eV)", ylabel=r"$|j(\omega)|$ (normalized)", ylim=(1e-5, 2),
       title="Weak-field response of the excitonic SBE")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The interaction of this section as `exciton_levels` draws a lattice kernel: the soft-Coulomb attraction $-V(r)$
# ($s = 0.5$, $a = 8$ bohr, screening length 100 bohr) at the nine distances between the orbitals of the 16-cell
# grid, where `LatticeKernel` holds it. A and B both sit at the cell origin, so the distances are 0, 8, ..., 64
# bohr, the nearest image of each on the periodic grid. The view's check: every point lies on the curve.

# %%
viz.mechanism(K16, "exciton_levels")

# %% [markdown]
# ## 5. A strong field: the attraction raises the excitation
#
# The same chain and interaction under a six-cycle pulse of 0.1 V/Å at 3.25 µm, with $T_2 = 200$ a.u.: the lowest
# exciton lies at 2.6 photon energies, the continuum edge at 5.3. The attraction lowers the energy of the pairs the
# field creates, and the final conduction population rises about fourfold. The population is converged in the grid
# (16 and 32 points agree within 5 %); the harmonic spectrum of this chain is not, on these grids, and is not shown.

# %%
T6 = 6 * 2 * np.pi / w


def strong(t):
    return 0.002 * np.sin(np.pi * np.asarray(t) / T6) ** 2 * np.cos(w * np.asarray(t))


t6 = np.linspace(0.0, T6, 6 * 300 + 1)
pops = {}
for nk in (16, 32):
    Kn = LatticeKernel(rm, soft_coulomb_1d(0.5, 8.0, 100.0), nk)
    with_x = sbe_excitonic(rm, strong, t6, kernel=Kn, T2=200.0)["conduction_population"][-1]
    free = sbe_velocity_gauge(rm, strong, t6, n_k=nk, T2=200.0)["conduction_population"][-1]
    pops[nk] = (with_x, free)
    print(f"{nk} k points: conduction population {with_x:.3e} with the interaction, {free:.3e} without (x{with_x / free:.2f})")

# %% [markdown]
# ## Checks
#
# The thresholds of the validation record `engines_excitonic`: the 1s binding rises towards $4\,\mathrm{Ry}^*$ with a
# truncation ratio of 3 to 5 and extrapolates within 0.02 Ry*; the excited shells (every residual below $10^{-7}$; the
# $n = 2$ shell within 1 % of 4/9 Ry* at both spacings, the $n = 3$ shell within 3 % of 4/25 Ry* only on the finer one;
# the $2p$ pair degenerate and dark); zero interaction reproduces the SBE bit for bit and the
# trace is conserved within $10^{-12}$; the exciton line converges at second order (offset ratio 3 to 5) and its
# Richardson value meets the eigenvalue within $2\times10^{-6}$ hartree, the lowest exciton being the brightest of the
# three lowest and bound by more than 0.03 hartree. Also the Coulomb limit and the monotone screening of the Keldysh
# potential, converged in the spacing, the Hartree term's zero for co-located orbitals, and the grid-converged
# enhancement of the excitation.

# %%
assert binding[8.0] < binding[16.0] < binding[32.0] < 4.0
assert 3.0 < ratio_trunc < 5.0 and abs(extrapolated - 4.0) < 0.02
n2 = {h: (pm.gap - r["energies"][1:4]) / Ry for h, r in shells.items()}
assert all(r["max_residual"] <= 1e-7 for r in shells.values())
assert np.max(np.abs(n2[0.25] / (4 / 9) - 1)) < 0.01 and np.max(np.abs(n2[0.125] / (4 / 9) - 1)) < 0.007
assert abs((pm.gap - shells[0.25]["energies"][4]) / Ry / 0.16 - 1) > 0.1
assert np.max(np.abs((pm.gap - shells[0.125]["energies"][4:8]) / Ry / 0.16 - 1)) < 0.03
assert abs(n2[0.125][0] - n2[0.125][1]) < 1e-6 and np.max(shells[0.125]["oscillator"][1:3]) < 1e-6 * shells[0.125]["oscillator"][0]
assert abs(keldysh[1e-6][0] - coulomb_16) < 1e-3
assert keldysh[1e-6][0] > keldysh[0.5][0] > keldysh[1.0][0] > keldysh[2.0][0] > 0
assert all(abs(p[0] - p[1]) < 5e-3 for p in keldysh.values())
assert identical and dev_trace < 1e-12
assert hartree[0.0] < 1e-12 and hartree[2.0] > 1e-3
osc = np.asarray(full["oscillator"])
assert osc[0] >= osc[:3].max() and full["binding"][0] > 0.03
assert 3.0 < (lines[2.0] - E_x) / (lines[1.0] - E_x) < 5.0 and abs(richardson - E_x) < 2e-6
assert abs(pops[32][0] / pops[16][0] - 1) < 0.05 and pops[32][0] > 3 * pops[32][1]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `wannier_equation` gives exciton energies and oscillator strengths on box or lattice grids; the 2D Coulomb problem
#   reproduces the closed form $4\,\mathrm{Ry}^*$ and, with a finer spacing, the $n = 2$ and $n = 3$ shells, and the
#   Keldysh screening length weakens the binding.
# - `sbe_excitonic` adds the exchange (and optionally the Hartree) self-energy to the velocity-gauge SBE; it reduces
#   to them exactly without interaction and rings at the exciton line under a weak probe.
# - Under a strong field the attraction raises the number of excited carriers about fourfold in this chain.
# - Next: the driver becomes quantum, [4.7 Quantum light drives a solid](07_quantum_light_drives_a_solid.ipynb).
