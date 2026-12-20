# %% [markdown]
# A **bicircular** field superposes a circularly polarized fundamental $\omega$ and its second harmonic $2\omega$
# rotating the opposite way. Its tip draws a trefoil, and the harmonics it drives in a gas are circularly polarized
# with alternating helicity, which made it the standard source of circularly polarized extreme-ultraviolet light
# (Fleischer et al., Nat. Photonics 8, 543 (2014)). Two pictures give the same rules:
#
# - **symmetry** (notebook 9.1): a rotation by $120^\circ$ combined with a time shift of a third of the period
#   $T = 2\pi/\omega$ leaves the field unchanged, so the orders $3n$ are forbidden;
# - **photons**: harmonic $q$ absorbs $n_1$ photons $\omega$ of spin $+1$ and $n_2$ photons $2\omega$ of spin $-1$, so
#   $q = n_1 + 2n_2$ and its spin $\sigma_q = n_1 - n_2 = \pm 1$; hence $q = 3n_2 \pm 1$, with helicity $+1$ for $3k+1$
#   and $-1$ for $3k+2$.
#
# This notebook builds the field, lists the photon channels, and then checks both rules ab initio: a hydrogen atom in
# the three-dimensional time-dependent Schrödinger equation (TDSE) of `ultrafastq.tdse3d`, driven by the bicircular
# field and, for comparison, by a single circular and a single linear colour.
#
# **You will learn**
# - the photon channels of each order and how spin conservation selects them;
# - the bicircular driver object of `ultrafastq.media` and the matching pulse of the 3D solver;
# - how to read a helicity-resolved harmonic spectrum, and how well an atom obeys the rules when the pulse is finite.
#
# Library modules used: `ultrafastq.structured_light`, `ultrafastq.media`, `ultrafastq.tdse3d`,
# `ultrafastq.benchmarks`, `ultrafastq.viz`.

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
# The experiment of §3 as a setup: the bicircular driver of §2, $\omega = 0.114$ a.u. (400 nm, $\sigma^+$) and
# $2\omega$ ($\sigma^-$), each colour of amplitude 0.03 a.u. on both axes, which is $6.3 \times 10^{13}$ W/cm² per
# colour, on hydrogen, solved by the three-dimensional TDSE of `PolarizedAtom` (partial waves up to $l = 6$ in a
# 50-bohr box); the run's 12 cycles are printed as set. §3 gives the solver the same field as `BicircularPulse`.

# %%
from ultrafastq.media import BicircularDriver
from ultrafastq.tdse3d.fedvr import graded_elements
from ultrafastq.tdse3d.polarized import PolarizedAtom

viz.setup(BicircularDriver(0.03, 0.03, 0.114, envelope="flat", ramp_cycles=2.0),
          PolarizedAtom(l_max=6, bounds=graded_elements(50.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8,
                        r_abs=35.0, width=15.0, n_bound=3, l_bound=2),
          run=dict(n_cycles=12))

# %% [markdown]
# ## 1. Photon channels and spin conservation
#
# `structured_light.bicircular_channels(q, r)` solves $q = n_1 + r n_2$ with $n_1 - n_2 = \pm 1$ in non-negative photon
# numbers for the counter-rotating pair $(\omega, r\omega)$; an empty list means the order is forbidden. The validation
# suite holds the reference behind the rule.

# %%
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.structured_light import bicircular_channels

ref = get_benchmark("fleischer2014")
print(f"reference: {ref.paper} (doi {ref.doi})\n")
for r in (2, 3):
    print(f"counter-rotating (w, {r}w):")
    for q in range(1, 12):
        ch = bicircular_channels(q, r=r)
        text = ", ".join(f"{c['n1']} x w(+1) + {c['n2']} x {r}w(-1) -> spin {c['helicity']:+d}" for c in ch)
        print(f"  q = {q:2d}: {text or 'no channel: forbidden'}")

# %% [markdown]
# The rule of this notebook's pair, $\omega$ ($\sigma^+$) with $2\omega$ ($\sigma^-$), as the `selection_rules` view
# draws it from the field's dynamical symmetry (notebook 9.1's route) rather than from a photon count: the orders of
# the channels listed above, $3k + 1$ with the helicity of $\omega$ and $3k + 2$ with that of $2\omega$, and the
# orders $3k$ forbidden.

# %%
viz.mechanism(name="selection_rules", components=((1, +1), (2, -1)), n_max=11)

# %% [markdown]
# ## 2. The driver and its trefoil
#
# `media.BicircularDriver(E1, E2, omega)` holds the two classical components (peak fields $E_1$, $E_2$ in atomic
# units) and, optionally, a quantum mode added to them (used in notebook 9.11). `phi_rel`, the phase of the
# $2\omega$ component, rotates the trefoil by $\varphi/3$. `classical_field(t, n_cycles)` returns the field on a
# time grid, with a flat-top envelope and $\sin^2$ ramps of `ramp_cycles` cycles.
#
# The 3D solver has the same field as `tdse3d.polarized.BicircularPulse`; the cell checks that the two agree, that
# the field inside the flat top has the three-fold dynamical symmetry, and that $\varphi = \pi/2$ turns the trefoil
# by $30°$: $\mathbf E_\varphi(t) = R(\varphi/3)\,\mathbf E_0\big(t - \varphi/(3\omega)\big)$.

# %%
from ultrafastq.media import BicircularDriver
from ultrafastq.tdse3d.polarized import BicircularPulse

omega, E0, n_cycles = 0.114, 0.03, 12            # 400 nm and 200 nm; 0.03 a.u. per colour (6.3e13 W/cm^2 each)
driver = BicircularDriver(E0, E0, omega, envelope="flat", ramp_cycles=2.0)
pulse = BicircularPulse(E0, omega, n_cycles, ratio=1.0, flat=2.0)
T = 2 * np.pi / omega
t = np.linspace(0.0, n_cycles * T, 6000, endpoint=False)
E_driver = driver.classical_field(t, n_cycles)
E_pulse = pulse.field_vector(t)
print(f"driver against the solver's pulse: max difference {np.abs(E_driver - E_pulse[:, :2]).max():.1e} a.u.; "
      f"z component {np.abs(E_pulse[:, 2]).max():.1e}")

flat = (t > 2.5 * T) & (t < (n_cycles - 3.5) * T)
c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
rotated_later = driver.classical_field(t + 2 * T / 3, n_cycles) @ np.array([[c, s], [-s, c]])
c3_error = np.abs(rotated_later[flat] - E_driver[flat]).max()
print(f"R(120 deg) E(t + 2T/3) - E(t) in the flat top: {c3_error:.1e} a.u.")

c6, s6 = np.cos(np.pi / 6), np.sin(np.pi / 6)
E_quarter = BicircularDriver(E0, E0, omega, phi_rel=np.pi / 2).classical_field(t, n_cycles)
turned = driver.classical_field(t - (np.pi / 2) / (3 * omega), n_cycles) @ np.array([[c6, s6], [-s6, c6]])
phi_error = np.abs(turned[flat] - E_quarter[flat]).max()
print(f"phi = pi/2 against R(30 deg) E(t - phi/(3w)) in the flat top: {phi_error:.1e} a.u.")

# %% [markdown]
# One period of `driver` in the middle of the flat top, as the `bicircular_rosette` view draws it
# ($E_1 = E_2 = 0.03$ a.u., $\varphi = 0$, the 12-cycle pulse): the trefoil, whose field at $t_1$, $t_1 + T/3$ and
# $t_1 + 2T/3$ is one vector turned by $120°$, and the orders its symmetry allows, $3n \pm 1$, with the helicity of
# $\omega$ for $3n + 1$ and of $2\omega$ for $3n - 1$ (§1's rule). The figure after it draws the whole pulse.

# %%
viz.mechanism(driver, "bicircular_rosette", n_cycles=n_cycles, q_max=14)

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.plot(t / T, E_driver[:, 0], lw=0.7, color="tab:blue", label="$E_x$")
ax.plot(t / T, E_driver[:, 1], lw=0.7, color="tab:orange", label="$E_y$")
ax.set(xlabel="time (cycles of $\\omega$)", ylabel="field (a.u.)", title="The pulse: 2-cycle ramps, flat top")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()

# %% [markdown]
# ## 3. Hydrogen in the bicircular field, ab initio
#
# `tdse3d.polarized.PolarizedAtom` propagates one electron in all partial waves $(l, m)$ on a finite-element radial
# grid, with the field vector entering through rotations of the angular basis. The grid below is small (partial waves
# up to $l = 6$, a 50-bohr box with an absorber from 35 bohr) so that the run takes a few tens of seconds: the
# selection rules are exact consequences of symmetry and hold on any grid, while the line strengths are not converged
# (that needs $l_{\max} \gtrsim 20$ and a larger box, and longer wavelengths need more). A run returns the dipole and the
# dipole acceleration $\mathbf a(t)$ as vectors.
#
# `media.helicity_spectrum` splits the emission into helicities: the Fourier transform of $a_x + i a_y$ at $+q\omega$
# is the counterclockwise ($\sigma_+$) part of harmonic $q$, at $-q\omega$ the clockwise ($\sigma_-$) part.

# %%
import time

from ultrafastq.media import helicity_spectrum
from ultrafastq.tdse3d.fedvr import graded_elements
from ultrafastq.tdse3d.polarized import PolarizedAtom

atom = PolarizedAtom(l_max=6, bounds=graded_elements(50.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8,
                     r_abs=35.0, width=15.0, n_bound=3, l_bound=2)
print(f"hydrogen: {atom.n_ch} angular channels x {atom.r.size} radial points")
t0 = time.perf_counter()
run = atom.run(pulse, dt=0.05, pts_per_cycle=60)
print(f"bicircular run: {time.perf_counter() - t0:.0f} s, {run['t'].size} samples, "
      f"norm left in the box {run['norm'][-1]:.3f}")
orders = range(1, 15)
hel = helicity_spectrum(run["acceleration"][:, 0], run["acceleration"][:, 1], run["t"], omega, orders)
print(f"{'q':>3s} {'sigma+':>10s} {'sigma-':>10s} {'helicity':>9s}")
for q in orders:
    print(f"{q:3d} {hel['yield_plus'][q]:10.2e} {hel['yield_minus'][q]:10.2e} {hel['helicity_contrast'][q]:+9.3f}")

# %%
F = hel["frequency"] / omega
S = hel["spectrum"]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
pos, neg = (F > 0.5) & (F < 14.5), (F < -0.5) & (F > -14.5)
ax.semilogy(F[pos], S[pos], lw=0.9, color="tab:green", label=r"$\sigma_+$ (counterclockwise)")
ax.semilogy(-F[neg], S[neg], lw=0.9, color="tab:red", label=r"$\sigma_-$ (clockwise)")
for q in range(3, 15, 3):
    ax.axvline(q, color="grey", ls=":", lw=0.8)
ax.set(xlabel="harmonic order", ylabel="spectral power (arb. u.)", ylim=(1e-11 * S[pos].max(), 3 * S[pos].max()),
       title="Hydrogen in the bicircular field (dotted: the forbidden orders 3n)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The allowed lines alternate in helicity exactly as spin conservation demands: $q = 1, 4, 7, \dots$ rotate with the
# fundamental, $q = 2, 5, 8, \dots$ with the second harmonic. The $3n$ lines sit orders of magnitude below their
# neighbours. They are not exactly zero because the symmetry includes a time translation: the ramps of the envelope and
# the depletion of the ground state (a third of the electron is left in the box at the end) make the response differ
# from one cycle to the next.

# %%
forbidden_ratio = {q: hel["yield"][q] / max(hel["yield"][q - 1], hel["yield"][q + 1]) for q in (3, 6, 9, 12)}
purity = {q: (hel["yield_plus"][q] / hel["yield_minus"][q] if q % 3 == 1 else hel["yield_minus"][q] / hel["yield_plus"][q])
          for q in (1, 2, 4, 5, 7, 8)}
for q, v in forbidden_ratio.items():
    print(f"H{q:<2d} relative to its stronger neighbour: {v:.1e}")
print("helicity purity (right helicity over wrong) of the allowed lines:",
      ", ".join(f"H{q} {v:.0f}" for q, v in purity.items()))

# %% [markdown]
# ## 4. One circular colour: only the fundamental
#
# A single circular colour is symmetric under every rotation combined with a time shift, so in an isotropic atom it
# drives no harmonics at all, while the same atom in a linearly polarized field of the same intensity emits the odd
# orders. `PolarizedPulse` gives both (`eps=1` circular, `eps=0` linear, at equal intensity).

# %%
from ultrafastq.tdse3d.polarized import PolarizedPulse

ratios = {}
for name, p in (("linear", PolarizedPulse(0.05, omega, 8, axis="x", flat=2.0)),
                ("circular", PolarizedPulse(0.05, omega, 8, eps=1.0, flat=2.0))):
    r = atom.run(p, dt=0.05, pts_per_cycle=60)
    h = helicity_spectrum(r["acceleration"][:, 0], r["acceleration"][:, 1], r["t"], omega, (1, 3, 5))
    ratios[name] = (h["yield"][3] / h["yield"][1], h["yield"][5] / h["yield"][1])
    print(f"{name:8s}: H3/H1 = {ratios[name][0]:.1e}, H5/H1 = {ratios[name][1]:.1e}")
print(f"the circular field suppresses H3 by a factor {ratios['linear'][0] / ratios['circular'][0]:.1e}")

# %% [markdown]
# ## Checks
#
# The photon channels satisfy energy and spin conservation and leave exactly the orders $3n$ empty; the driver and
# the solver's pulse are the same field, with the three-fold symmetry in the flat top and the trefoil turned by
# $\varphi/3$; in the 3D TDSE every $3n$ line lies below 1 % of its stronger neighbour, every allowed line carries
# the predicted helicity with a purity above 20 (the threshold of the validation record `tdse3d_methods`), and
# the circular driver suppresses H3, relative to the fundamental, more than a thousand times below the linear one.

# %%
for q in range(1, 30):
    ch = bicircular_channels(q, r=2)
    assert (len(ch) == 0) == (q % 3 == 0)
    for c in ch:
        assert c["n1"] + 2 * c["n2"] == q and c["n1"] - c["n2"] == c["helicity"]
        assert c["helicity"] == (+1 if q % 3 == 1 else -1)
assert np.abs(E_driver - E_pulse[:, :2]).max() < 1e-12 and c3_error < 1e-12 and phi_error < 1e-12
assert all(v < 1e-2 for v in forbidden_ratio.values())
assert all(v > 20 for v in purity.values())
assert all(hel["helicity_contrast"][q] > 0.9 for q in (1, 4, 7)) and all(hel["helicity_contrast"][q] < -0.9 for q in (2, 5, 8))
assert ratios["linear"][0] / ratios["circular"][0] > 1e3
assert 0.05 < run["norm"][-1] < 1.0
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Counter-rotating $\omega$ and $2\omega$ allow $q = 3k \pm 1$: energy $q = n_1 + 2n_2$ and spin $n_1 - n_2 = \pm 1$
#   (`bicircular_channels`), the same rule as the three-fold dynamical symmetry.
# - `media.BicircularDriver` and `tdse3d.polarized.BicircularPulse` describe the same field; `PolarizedAtom` solves the
#   3D TDSE in it and `media.helicity_spectrum` resolves the helicity of each line.
# - In hydrogen the rules hold to better than 1 % in intensity, with the helicity predicted for each allowed line; the
#   residual $3n$ lines measure how much the finite pulse breaks the time-translation part of the symmetry.
# - Next: orthogonal two-colour fields in the 3D TDSE ([9.3](03_two_colour_vector_tdse.ipynb)); what quantum
#   fluctuations of one colour do to the $3n$ lines ([9.11](11_bicircular_quantum_leakage.ipynb)).
