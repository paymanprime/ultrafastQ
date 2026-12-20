# %% [markdown]
# Two colours need not share a polarization. With the fundamental $\omega$ along $x$ and its second harmonic along $y$,
#
# $$\mathbf F(t) = E_0\,f(t)\,[\cos(\omega t)\,\hat x + \rho\cos(2\omega t + \phi)\,\hat y],$$
#
# the field has no rotational symmetry, but it keeps one dynamical symmetry: shifting time by half a period flips
# $\cos\omega t$ and leaves $\cos 2\omega t$ unchanged, so the reflection $x \to -x$ combined with $t \to t + T/2$ maps
# the field onto itself. A medium that shares the reflection (any atom) then emits odd harmonics polarized along $x$
# and even harmonics along $y$ (notebook 9.1). Orthogonal two-colour fields are used to steer recollisions in two
# dimensions and to tell the even from the odd orders by polarization alone.
#
# `tdse3d.polarized.TwoColourVectorPulse` gives two colours of any relative polarization to the 3D solver. This notebook
# checks the parallel case against the linearly polarized solver and the orthogonal case against the selection rules,
# and shows how the finite envelope and the strength of the second colour enter.
#
# **You will learn**
# - how to set up a two-colour vector pulse and why its symmetry gives the polarization of every order;
# - how to check the vector solver against the scalar one;
# - how cleanly hydrogen obeys the rules ab initio, and why the second colour enters the even orders at first order.
#
# Library modules used: `ultrafastq.tdse3d`, `ultrafastq.symmetry`, `ultrafastq.numerics.spectra`, `ultrafastq.viz`.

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
# The experiment of §3 as a setup: the two-colour vector pulse, 400 nm along $x$ with its second harmonic along $y$
# at half the field ($\rho = 0.5$), 0.05 a.u. ($8.8 \times 10^{13}$ W/cm²) for the fundamental, 10 cycles with
# one-cycle ramps, on hydrogen in the 3D TDSE of `PolarizedAtom` on §2's grid (partial waves up to $l = 6$ in a
# 50-bohr box).

# %%
from ultrafastq.tdse3d.fedvr import graded_elements
from ultrafastq.tdse3d.polarized import PolarizedAtom, TwoColourVectorPulse

viz.setup(TwoColourVectorPulse(0.05, 0.114, 10, ratio=0.5, angle=np.pi / 2, flat=1.0),
          PolarizedAtom(l_max=6, bounds=graded_elements(50.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8,
                        r_abs=35.0, width=15.0, n_bound=3, l_bound=2))

# %% [markdown]
# ## 1. The field and its symmetry
#
# `TwoColourVectorPulse(E0, omega, n_cycles, ratio=rho, phase=phi, angle=theta)` puts the second colour along
# $\cos\theta\,\hat x + \sin\theta\,\hat y$ ($\theta = \pi/2$: orthogonal, $\theta = 0$: parallel), with a flat-top envelope
# and $\sin^2$ ramps of `flat` cycles. The relative phase $\phi$ changes the shape the field draws, but not its
# symmetry group, which `symmetry.dynamical_symmetry_group` lists.

# %%
from ultrafastq.symmetry import dynamical_symmetry_group
from ultrafastq.tdse3d.polarized import TwoColourVectorPulse

omega, E0 = 0.114, 0.05                       # 400 nm fundamental, 200 nm second colour; 0.05 a.u. = 8.8e13 W/cm^2
T = 2 * np.pi / omega
fig, ax = plt.subplots(figsize=(5.6, 3.2))
tt = np.linspace(3 * T, 4 * T, 600)
for phi in (0.0, np.pi / 2):
    F = TwoColourVectorPulse(E0, omega, 8, ratio=0.5, phase=phi, angle=np.pi / 2, flat=1.0).field_vector(tt)
    ax.plot(F[:, 0], F[:, 1], label=rf"$\phi = {phi / np.pi:.1f}\pi$")
ax.set(aspect="equal", xlabel="$F_x$ (a.u.)", ylabel="$F_y$ (a.u.)", title=r"Orthogonal $\omega$-$2\omega$, one cycle")
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.tight_layout()

x, y, z = np.eye(3)
for phi in (0.0, np.pi / 2):
    group = dynamical_symmetry_group([(1, x), (2, y * np.exp(1j * phi))], max_order=6, time_steps=12)
    ops = ", ".join(f"{'R' if g['proper'] else 'S'}[{np.rint(np.diag(g['R'])).astype(int).tolist()}] tau={g['tau']:.1f}T"
                    for g in group)
    print(f"phi = {phi / np.pi:.1f} pi: {len(group)} operations: {ops}")

# %% [markdown]
# Each operation is printed as its diagonal (all are diagonal here) and its time shift; `S` marks the improper ones.
# Besides the identity and the mirror $z \to -z$ of the field's plane, the group contains the reflection
# $x \to -x$ with $\tau = T/2$, which forces $d_x$ of even orders and $d_y$ of odd orders to vanish, and its product with
# the mirror, a two-fold rotation about $y$.
#
# ## 2. Parallel colours: the vector solver against the scalar one
#
# With $\theta = 0$ the two colours are parallel and the field stays on one axis. `PolarizedAtom` rotates its angular
# basis to follow the field direction, while `TDSE3DFEDVR` solves the problem with the field along $z$ in the $m = 0$
# channels only. On the same radial grid the two must agree to round-off, the $x$ dipole of one against the $z$ dipole
# of the other (two cycles, $\rho = 0.4$, $\phi = 0.3$, the case of the validation record `tdse3d_kernels_and_fields`).

# %%
from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, graded_elements
from ultrafastq.tdse3d.polarized import PolarizedAtom
from ultrafastq.tdse3d.pulses import TwoColourPulse

grid = dict(l_max=6, bounds=graded_elements(50.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8, r_abs=35.0,
            width=15.0, n_bound=3, l_bound=2)
atom = PolarizedAtom(**grid)
t0 = time.perf_counter()
vec = atom.run(TwoColourVectorPulse(E0, omega, 2, ratio=0.4, phase=0.3, angle=0.0, flat=0.5), dt=0.05, pts_per_cycle=50)
scal = TDSE3DFEDVR(**grid).run(TwoColourPulse(E0, omega, 2, eps=0.4, phi=0.3, ramp_cycles=0.5), dt=0.05, pts_per_cycle=50)
scale = np.abs(scal["dipole"]).max()
par_dev = np.abs(vec["dipole"][:, 0] - scal["dipole"]).max() / scale
par_transverse = np.abs(vec["dipole"][:, 1:]).max() / scale
print(f"{atom.n_ch} channels (vector) against {grid['l_max'] + 1} (scalar), {time.perf_counter() - t0:.0f} s")
print(f"dipole: largest difference {par_dev:.1e} of the largest dipole; transverse dipole {par_transverse:.1e}")

# %% [markdown]
# ## 3. Orthogonal colours: odd along $x$, even along $y$
#
# Now $\theta = \pi/2$ and $\rho = 0.5$, with one-cycle ramps, for pulses of 6 and 10 cycles. For each order $n$, the
# power of the acceleration spectrum in a window $|q - n| < 0.25$ (from `numerics.spectra.spectrum_from_acceleration`)
# is taken along $x$ and along $y$. The **leak** of an odd order is its $y$ power over its $x$ power, and of an even order
# the $x$ power over the $y$ power: the selection rules make both zero.

# %%
from ultrafastq.numerics.spectra import spectrum_from_acceleration


def band_powers(run, n_max=11):
    """Power of the x and y acceleration spectra in windows |q - n| < 0.25, for n = 1..n_max."""
    out = []
    for k in (0, 1):
        sp = spectrum_from_acceleration(run["t"], run["acceleration"][:, k], omega)
        h, S = np.asarray(sp["harmonics"]), np.asarray(sp["spectrum"])
        out.append([np.trapezoid(S[np.abs(h - n) < 0.25], h[np.abs(h - n) < 0.25]) for n in range(1, n_max + 1)])
    return np.array(out).T                      # rows: orders 1..n_max; columns: x, y


bands, leaks, runs = {}, {}, {}
for n_cycles in (6, 10):
    t0 = time.perf_counter()
    runs[n_cycles] = atom.run(TwoColourVectorPulse(E0, omega, n_cycles, ratio=0.5, angle=np.pi / 2, flat=1.0),
                              dt=0.05, pts_per_cycle=60)
    b = band_powers(runs[n_cycles])
    bands[n_cycles] = b
    odd = max(b[n - 1, 1] / b[n - 1, 0] for n in (1, 3, 5, 7, 9))
    even = max(b[n - 1, 0] / b[n - 1, 1] for n in (2, 4, 6, 8, 10))
    leaks[n_cycles] = (odd, even)
    print(f"{n_cycles:2d} cycles ({time.perf_counter() - t0:.0f} s, norm left {runs[n_cycles]['norm'][-1]:.3f}): "
          f"largest leak of the odd orders {odd:.1e}, of the even orders {even:.1e}")

# %%
b = bands[10]
n = np.arange(1, b.shape[0] + 1)
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
axes[0].semilogy(n - 0.12, b[:, 0], "s", color="tab:blue", label="polarized along $x$")
axes[0].semilogy(n + 0.12, b[:, 1], "o", color="tab:orange", label="polarized along $y$")
axes[0].set(xlabel="harmonic order", ylabel="band power (arb. u.)", xticks=n, title="10 cycles: the two polarizations")
axes[0].legend(fontsize=8)
for nc, mk in ((6, "v"), (10, "^")):
    lk = [bands[nc][k - 1, 1] / bands[nc][k - 1, 0] if k % 2 else bands[nc][k - 1, 0] / bands[nc][k - 1, 1] for k in n]
    axes[1].semilogy(n, lk, mk + "-", label=f"{nc} cycles")
axes[1].set(xlabel="harmonic order", ylabel="wrong / right polarization", xticks=n,
            title="Leakage through the envelope")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The rules hold within the leakage that the envelope allows: the ramps make one half-cycle differ from the next, and
# the longer flat top of the 10-cycle pulse leaves less room for that. The even orders leak more than the odd ones
# because they are weaker, being first order in the second colour (next section).
#
# ## 4. The second colour enters the even orders at first order
#
# The mirror $y \to -y$ maps the field with $\rho$ onto the field with $-\rho$, and the atom is symmetric under it, so
# $a_y$ is odd and $a_x$ even in $\rho$. In the photon picture, harmonic $q$ absorbs $n_1$ photons $\omega$ (along $x$)
# and $n_2$ photons $2\omega$ (along $y$) with $q = n_1 + 2n_2$; parity needs $n_1 + n_2$ odd, and the $y$ polarization
# needs $n_2$ odd. H2 ($n_2 = 1$) and H4 ($n_1 = 2, n_2 = 1$) have only channels linear in the second colour, so their
# power grows as $\rho^2$: doubling $\rho$ multiplies it by four. H6 has two channels, $(n_1, n_2) = (4, 1)$ and
# $(0, 3)$; the second, three photons of $2\omega$, is cubic in $\rho$ but of lower total order, and at these strengths
# it already interferes with the first.

# %%
weak = {}
t0 = time.perf_counter()
for rho in (0.05, 0.1):
    r = atom.run(TwoColourVectorPulse(E0, omega, 6, ratio=rho, angle=np.pi / 2, flat=1.0), dt=0.05, pts_per_cycle=60)
    weak[rho] = band_powers(r)
growth = {k: weak[0.1][k - 1, 1] / weak[0.05][k - 1, 1] for k in (2, 4, 6)}       # H6: two interfering channels
odd_change = {k: weak[0.1][k - 1, 0] / weak[0.05][k - 1, 0] for k in (1, 3, 5)}
print(f"two runs at rho = 0.05 and 0.1: {time.perf_counter() - t0:.0f} s")
print("y power of the even orders, rho = 0.1 over 0.05: " + ", ".join(f"H{k} {v:.3f}" for k, v in growth.items()))
print("x power of the odd orders, rho = 0.1 over 0.05:  " + ", ".join(f"H{k} {v:.3f}" for k, v in odd_change.items()))

# %% [markdown]
# ## Checks
#
# The parallel field reproduces the scalar solver to $10^{-12}$ of the largest dipole with no transverse dipole; with
# orthogonal colours the odd orders keep less than 1 % of their power in $y$ at either length, the even orders less than
# 5 % in $x$ with 10 cycles, and both leaks fall by more than a factor of two from 6 to 10 cycles (the thresholds of the
# validation record); the $y$ power of H2 and H4 grows as $\rho^2$ within 5 %, while the odd orders change by less than
# 10 %.

# %%
assert par_dev < 1e-12 and par_transverse < 1e-12
assert leaks[6][0] < 1e-2 and leaks[10][0] < 5e-3 and leaks[10][1] < 5e-2
assert leaks[10][0] < leaks[6][0] / 2 and leaks[10][1] < leaks[6][1] / 2
assert all(abs(growth[k] / 4 - 1) < 0.05 for k in (2, 4))
assert all(abs(v - 1) < 0.1 for v in odd_change.values())
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `TwoColourVectorPulse` gives the 3D solver two colours of any relative polarization; with parallel colours it
#   reproduces the scalar solver to round-off.
# - Orthogonal $\omega$-$2\omega$ keeps the reflection $x \to -x$ with a half-period shift: in hydrogen the odd harmonics
#   come out along the fundamental and the even ones along the second colour, up to a leakage through the envelope that
#   falls as the flat top grows.
# - The lowest even orders are first order in the second colour, so their power scales as $\rho^2$; higher orders can
#   also be reached by several photons of the second colour, which interfere.
# - The production settings for 800 nm drivers need a larger box and $l_{\max} \gtrsim 30$; the symmetry arguments do
#   not change. Next: the improper operations of such fields and what a chiral medium does with them
#   ([9.4](04_chiral_media.ipynb)).
