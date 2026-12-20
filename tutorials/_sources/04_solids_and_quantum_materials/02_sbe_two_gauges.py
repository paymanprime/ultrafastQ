# %% [markdown]
# A strong mid-infrared pulse drives the electrons of a crystal across its Brillouin zone and between its bands; the
# current they carry radiates harmonics. The semiconductor Bloch equations (SBE) follow the one-body density matrix
# $\rho(k, t)$ of the independent electrons. The library solves them in three formulations that share no code:
#
# - **velocity gauge, orbital basis** (`sbe_velocity_gauge`): $i\,\partial_t\rho = [H(k + A(t)), \rho]$ with
#   $A(t) = -\int E\,dt$, each step the exact unitary of $H$ at the step's midpoint, and the current
#   $j(t) = -\sum_k w_k \mathrm{Tr}[\rho\,\partial_k H(k + A)]$ (electron charge $-1$);
# - **length gauge** (`sbe_length_gauge_1d`): $i\,\partial_t\rho = [H(k), \rho] + iE(t)\,\partial_k\rho$, with a spectral
#   $k$-derivative and Runge-Kutta steps, for one-dimensional crystals with their orbitals at the cell origin;
# - **band basis, moving frame** (`sbe_band_basis`): $\partial_t\rho = -i[\varepsilon(k(t)) + E(t)D(k(t)), \rho]$ on the
#   tabulated bands and dipoles of a `BandModel`, which splits the current into intraband and interband parts.
#
# Physics fixes the answer, not the gauge: the three currents must agree. Without relaxation the equations are
# unitary, so the trace of $\rho$ (the number of electrons per cell) is conserved.
#
# **You will learn**
# - how to drive a crystal with a pulse and read its current, conduction population and harmonic spectrum;
# - that the velocity gauge, the length gauge and the band basis give the same current;
# - how inversion symmetry shows up as the exact identity $j[-E] = -j[E]$, and what breaks it;
# - the step-size control and the batching of shots of the velocity-gauge solver.
#
# Library modules used: `ultrafastq.solids.sbe`, `ultrafastq.solids.sbe_bands`, `ultrafastq.solids.band_models`,
# `ultrafastq.solids.sbe_tools`, `ultrafastq.viz`.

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
# ## 1. The crystal and the pulse
#
# The Rice-Mele chain of notebook 4.1 (gap 1.96-4.65 eV) under a six-cycle $\sin^2$ pulse at 3.25 µm
# ($\omega = 0.014$ a.u., photon energy 0.38 eV) with a peak field of 0.004 a.u. (0.21 V/Å). The gap spans the
# harmonic orders 5.2 to 12.2. The vector potential reaches $A_0 = E_0/\omega$, so an electron crosses
# $A_0 a/2\pi = 0.36$ of the zone: far beyond the perturbative regime.

# %%
from ultrafastq.solids import rice_mele

rm = rice_mele()
w, E0, n_cycles = 0.014, 0.004, 6
T = n_cycles * 2 * np.pi / w


def pulse(t):
    t = np.asarray(t, float)
    return E0 * np.sin(np.pi * t / T) ** 2 * np.cos(w * t)


t = np.linspace(0.0, T, 6001)                     # 1000 steps per cycle
gaps = 2 * np.sqrt(0.03**2 + np.array([0.02, 0.08]) ** 2)
print(f"pulse: {T * 0.02418884:.1f} fs, peak field {E0 * 51.422:.3f} V/A, time step {t[1] - t[0]:.3f} a.u.")
print(f"gap from {gaps[0] / w:.1f} to {gaps[1] / w:.1f} photon energies; A0 a / 2 pi = {E0 / w * 8.0 / (2 * np.pi):.2f}")

# %% [markdown]
# The run as `viz.setup` draws it with the notebook's values (`run=`): a six-cycle coherent pulse at 3.25 µm with a
# peak field of 0.004 a.u. drives the Rice-Mele chain, modelled by `sbe_velocity_gauge` (one of the three solvers
# below) on 96 k points.

# %%
from ultrafastq.drivers import CoherentDriver

chain = viz.modelled("Rice-Mele chain", by="ultrafastq.solids.sbe_velocity_gauge", glyph="lattice_chain",
                     takes=("driver",), gives=("same", "harmonic"), n_k=96, gap="1.96-4.65 eV")
viz.setup(CoherentDriver(), chain, run={"E0": E0, "omega": w, "n_cycles": n_cycles})

# %% [markdown]
# The bands and the drive as `band_transitions` draws them at the notebook's field: the two bands along the zone,
# with the model gap of 1.96 eV at its edge, and the transition energy $E_c - E_v$ along the driven path
# $k(t) = k_0 + A(t)$ from the zone edge, which $A_0 = E_0/\omega$ carries 0.36 of the zone towards $k = 0$ and up
# to 4.3 eV. The badge reads "? validity unknown": the view checks no regime (its gap is the model's, and its drift
# leaves recombination out).

# %%
viz.mechanism(rm, "band_transitions", E0=E0, omega=w, n_cycles=n_cycles)

# %% [markdown]
# ## 2. Velocity gauge and length gauge
#
# Both solvers take the model, the field as a function of time and the time grid; `n_k` sets the Monkhorst-Pack grid
# and `n_occupied` the filled bands. The length-gauge solver differentiates $\rho$ along $k$, which requires $H(k)$ to be
# periodic: it refuses a model whose orbitals sit away from the cell origin and points to the velocity gauge.

# %%
from ultrafastq.solids import sbe_length_gauge_1d, sbe_velocity_gauge

vg = sbe_velocity_gauge(rm, pulse, t, n_k=96, n_occupied=1)
lg = sbe_length_gauge_1d(rm, pulse, t, n_k=96, n_occupied=1)
j_v, j_l = vg["current"], lg["current"]
dev_lv = np.max(np.abs(j_l - j_v)) / np.max(np.abs(j_v))
dev_trace = np.max(np.abs(vg["trace"] - 1))
print(f"{vg['gauge']} gauge: {vg['k_points']} k points; trace of rho conserved to {dev_trace:.1e}; "
      f"conduction population after the pulse {vg['conduction_population'][-1]:.4f}")
print(f"length gauge against velocity gauge: largest difference {dev_lv:.1e} of the peak current")
try:
    sbe_length_gauge_1d(rice_mele(separation=2.0), pulse, t[:10])
except ValueError as err:
    print("refused:", str(err)[:110], "...")

# %% [markdown]
# ## 3. The band basis: intraband and interband currents
#
# `sbe_band_basis` works on the tabulated bands of a `BandModel` in the frame that moves with the crystal momentum
# $k(t) = K + A(t)$. It returns the intraband current $j_\mathrm{intra} = \sum \rho_{nn} v_n$, the interband current
# $j_\mathrm{inter} = \sum_{n\neq m}\rho_{mn}v_{nm}$ and their sum, as velocity sums per unit length of electrons; the
# physical current per cell is $-j_\mathrm{total}$ times the lattice constant, i.e. divided by the zone's period.

# %%
from ultrafastq.solids import BandModel, sbe_band_basis

bm = BandModel.from_tight_binding(rm, n_tab=2048)
bb = sbe_band_basis(bm, pulse, t, n_k=96)
j_b = -bb["j_total"] / bm.period
dev_bv = np.max(np.abs(j_b - j_v)) / np.max(np.abs(j_v))
dev_pop = abs(bb["excited_fraction"] - vg["conduction_population"][-1])
print(f"band basis against velocity gauge: largest difference {dev_bv:.1e} of the peak current")
print(f"conduction population: band basis {bb['excited_fraction']:.5f}, velocity gauge {vg['conduction_population'][-1]:.5f}")

fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 5.0), sharex=True)
tc = t / (2 * np.pi / w)
ax.plot(tc, j_v, lw=2.5, alpha=0.5, label="velocity gauge")
ax.plot(tc, j_l, "--", lw=1, label="length gauge")
ax.plot(tc, j_b, ":", lw=1.5, label="band basis")
ax.set(ylabel="current per cell (a.u.)", title="One current, three formulations")
ax.legend(fontsize=8, ncol=3)
bx.plot(tc, -bb["j_intra"] / bm.period, label="intraband")
bx.plot(tc, -bb["j_inter"] / bm.period, label="interband")
bx2 = bx.twinx()
bx2.plot(tc, vg["conduction_population"], color="k", lw=1, label="conduction population")
bx2.set_ylabel("population", fontsize=9)
bx2.grid(False)
bx.set(xlabel="time (optical cycles)", ylabel="current (a.u.)")
bx.legend(fontsize=8, loc="upper left")
fig.tight_layout()

# %% [markdown]
# ## 4. The harmonic spectrum
#
# The emitted spectrum is that of the dipole radiation of the current, $|\omega\,j(\omega)|^2$ with a Hann window
# (`harmonic_spectrum`). The interband plateau spans the orders between the smallest and the largest gap; below it the
# spectrum falls through its perturbative orders. Without dephasing the plateau is not a clean comb: interband
# coherences created in different half cycles keep radiating and interfere. Section 5 and notebook 4.5 show how a
# dephasing time sharpens the harmonics.

# %%
from ultrafastq.solids import harmonic_spectrum

q, S = harmonic_spectrum(t, j_v, w)
fig, ax = plt.subplots()
ax.semilogy(q, S / S.max())
ax.axvspan(gaps[0] / w, gaps[1] / w, color="C1", alpha=0.15, label="between the gap extremes")
ax.set(xlim=(0, 20), ylim=(1e-9, 2), xlabel="harmonic order", ylabel=r"$|\omega j(\omega)|^2$ (normalized)",
       title="Harmonics of the Rice-Mele chain, 0.21 V/A at 3.25 µm")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. Inversion symmetry: $j[-E] = -j[E]$
#
# The SSH chain ($\delta = 0$) is symmetric under inversion, which maps $k$ to $-k$ and swaps A and B. Reversing the
# field then reverses the current exactly, for any pulse shape: every even order of the response in the field
# vanishes, and the even harmonics fall to the floor that the finite pulse envelope leaves. The staggered potential
# $\delta$ of the Rice-Mele chain breaks the symmetry.
# The even part of the current, $(j[E] + j[-E])/2$, isolates the even-order response and the odd part the odd-order
# response. A dephasing time $T_2 = 100$ a.u. (2.4 fs; notebook 4.5) damps the interband coherence within a cycle, so
# that the emission collapses onto sharp harmonic orders: then the even part radiates the even harmonics and the odd
# part the odd ones. (Without dephasing, at this field, the emission between the gap extremes is a continuum.)

# %%
t_half = np.linspace(0.0, T, 3001)


def minus(tt):
    return -pulse(tt)


parts = {}
for name, model in (("SSH", rice_mele(delta=0.0)), ("Rice-Mele", rm)):
    jp = sbe_velocity_gauge(model, pulse, t_half, n_k=96, T2=100.0)["current"]
    jm = sbe_velocity_gauge(model, minus, t_half, n_k=96, T2=100.0)["current"]
    parts[name] = (0.5 * (jp + jm), 0.5 * (jp - jm))
    print(f"{name:9s}: largest |j[E] + j[-E]| / max|j[E]| = {np.max(np.abs(jp + jm)) / np.max(np.abs(jp)):.1e}")

orders = np.arange(1, 13)
yields = {}
fig, ax = plt.subplots()
for label, j_part, color in (("odd part", parts["Rice-Mele"][1], "C0"), ("even part", parts["Rice-Mele"][0], "C3")):
    qp, Sp = harmonic_spectrum(t_half, j_part, w)
    yields[label] = np.array([Sp[np.abs(qp - h) < 0.3].sum() for h in orders])
    ax.semilogy(qp, Sp, color=color, label=label)
ax.set(xlim=(0, 13), ylim=(1e-12, None), xlabel="harmonic order", ylabel=r"$|\omega j(\omega)|^2$ (a.u.)",
       title="Rice-Mele chain: odd and even parts of the response ($T_2$ = 2.4 fs)")
ax.set_xticks(orders)
ax.legend(fontsize=8)
fig.tight_layout()
for label, Y in yields.items():
    print(f"{label:9s} yields (H1-H12, normalized):", " ".join(f"{y:.0e}" for y in Y / Y.max()))

# %% [markdown]
# ## 6. Step-size control and batched shots
#
# Two tools of `solids.sbe_tools` serve heavier runs. `sbe_velocity_gauge_adaptive` controls the step by step
# doubling: over every interval it compares one step with two half steps and halves the interval until the difference
# is below `rtol`, then keeps the Richardson combination. The reference is the Richardson extrapolation of two fixed-step
# runs. `sbe_velocity_gauge_batch` propagates the shots of an ensemble (several fields on one time grid) as one batch of
# (shot, $k$) points: every shot equals its single run.

# %%
from ultrafastq.solids.sbe_tools import sbe_velocity_gauge_adaptive, sbe_velocity_gauge_batch

W2, L2 = 0.0114, 2 * 2 * np.pi / 0.0114


def weak(tt):
    return 0.003 * np.sin(np.pi * tt / L2) ** 2 * np.cos(W2 * tt)


t_out = np.linspace(0.0, L2, 101)
fixed = {n: sbe_velocity_gauge(rm, weak, np.linspace(0.0, L2, 100 * n + 1), n_k=32, record_every=n)["current"] for n in (100, 200)}
reference = (4 * fixed[200] - fixed[100]) / 3
adaptive = {}
print(f"{'rtol':>7s} {'steps':>6s} {'error against the reference':>28s}")
for rtol in (1e-5, 1e-6, 1e-7, 1e-8):
    r = sbe_velocity_gauge_adaptive(rm, weak, t_out, n_k=32, rtol=rtol)
    adaptive[rtol] = (r["steps"], np.max(np.abs(r["current"] - reference)) / np.max(np.abs(reference)))
    print(f"{rtol:7.0e} {adaptive[rtol][0]:6d} {adaptive[rtol][1]:28.1e}")

t_b = np.linspace(0.0, 4 * 2 * np.pi / W2, 1200)
shots = [lambda tt, amp=amp: amp * np.sin(np.pi * tt / t_b[-1]) ** 2 * np.cos(W2 * tt) for amp in (0.001, 0.003, 0.005)]
batch = sbe_velocity_gauge_batch(rm, shots, t_b, n_k=32, T2=300.0, T1=1000.0)
singles = [sbe_velocity_gauge(rm, f, t_b, n_k=32, T2=300.0, T1=1000.0) for f in shots]
dev_batch = max(np.max(np.abs(b["current"] - s["current"])) for b, s in zip(batch, singles))
print(f"three shots as one batch of {batch[0]['batch']} x {batch[0]['k_points']} points: "
      f"largest difference from the single runs {dev_batch:.1e} a.u.")

# %% [markdown]
# ## Checks
#
# The three formulations agree within $10^{-3}$ of the peak current (the record `solids` holds the band basis
# against the velocity gauge to that level), the trace is conserved, the populations agree, the SSH chain obeys the
# inversion identity to round-off while the Rice-Mele chain does not (and its even part radiates the even harmonics),
# the step control meets its tolerance (the record
# `sbe_grids_and_films`: within $10^{-7}$ at `rtol` = $10^{-8}$) and tightens with it, and the batch equals its single runs.

# %%
assert dev_lv < 1e-3 and dev_bv < 1e-3
assert dev_trace < 1e-12 and dev_pop < 1e-4
ssh_even = np.max(np.abs(parts["SSH"][0])) / np.max(np.abs(parts["SSH"][1]))
rm_even = np.max(np.abs(parts["Rice-Mele"][0])) / np.max(np.abs(parts["Rice-Mele"][1]))
assert ssh_even < 1e-12 and rm_even > 1e-2
Ye, Yo = yields["even part"], yields["odd part"]
assert min(Ye[[1, 3, 5]]) > 100 * max(Ye[[2, 4, 6]])           # even part: H2, H4, H6 above H3, H5, H7
assert min(Yo[[0, 2]]) > 1e3 * max(Yo[[1, 3]])                  # odd part: H1, H3 above H2, H4
assert adaptive[1e-8][1] < 1e-7
assert all(adaptive[a][1] > adaptive[b][1] for a, b in ((1e-5, 1e-6), (1e-6, 1e-7), (1e-7, 1e-8)))
assert dev_batch < 1e-14
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `sbe_velocity_gauge`, `sbe_length_gauge_1d` and `sbe_band_basis` solve the same equations in different gauges and
#   bases; their currents agree to $10^{-4}$ here, and the trace of $\rho$ is conserved to round-off.
# - Inversion symmetry is the exact identity $j[-E] = -j[E]$; a staggered potential breaks it and opens even orders.
# - The adaptive solver meets its tolerance and the batched solver reproduces single shots bit for bit, for the
#   ensembles of quantum drivers.
# - Next: what the intraband and interband currents contribute in a real semiconductor,
#   [4.3 Intraband and interband harmonics of ZnO](03_intraband_interband_zno.ipynb). The basics of harmonic
#   generation in gases are in [chapter 6](../06_strong_field_quantum_optics/README.md).
