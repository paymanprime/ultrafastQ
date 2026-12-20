# %% [markdown]
# Notebook [5.1](01_phase_matching.ipynb) treated a uniform medium with one number per harmonic, $\Delta k$. Real
# media are not uniform: the intensity, the Gouy phase and the ionization change along a focus, and the harmonic beam
# diffracts. The library builds the macroscopic field as a coherent sum of thin slabs,
#
# $$E_q(L) = \sum_j d_q(z_j)\, e^{i\phi(z_j)}\, e^{-\kappa (L - z_j)/2}\, \Delta z, \qquad \phi(z) = \int_0^z \Delta k\, dz',$$
#
# ($d_q$ the source per unit length, $\kappa = \rho\sigma_q$ the intensity absorption coefficient), and, one level up,
# integrates the paraxial wave equation of the harmonic with a source on a radial grid. This notebook checks both levels
# against closed forms and then uses the second to place a gas jet in a focus.
#
# **You will learn**
# - how `thin_slab_propagator` builds a harmonic up along $z$, and how many slabs it needs;
# - why harmonics of a focused beam need a positive phase mismatch (the Bjorklund integral);
# - how `harmonic_rz.macroscopic_hhg` adds diffraction, and its thin-jet limit;
# - where to put a jet in a focus for short and for long trajectories.
#
# Library modules used: `ultrafastq.propagation` (`propagate1d`, `phasematching`, `harmonic_rz`, `hankel`,
# `macroscopic_bsv`), `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from math import factorial
import ultrafastq as uq
from ultrafastq.propagation import constant_yield, thin_slab_propagator
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The beamline of notebook 5.1 as `viz.setup` draws it for section 3: the 800 nm driver at $2.5\times10^{14}$
# W/cm$^2$ focused to $w_0$ = 30 µm, a 0.5 mm jet of argon at 50 mbar moved through the focus, an aluminium filter
# and a spectrometer. The jet and the focus are modelled elements of `harmonic_rz.macroscopic_hhg`, which computes
# the jet's emission and takes the focus as its waist; the filter is drawn for orientation (°).

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.measure import Spectrometer
from ultrafastq.utils import intensity_wcm2_to_E0_au

jet = viz.modelled("argon jet", by="ultrafastq.propagation.harmonic_rz.macroscopic_hhg", glyph="gas_jet",
                   takes=("driver",), gives=("same", "harmonic"), length="0.5 mm", pressure="50 mbar",
                   position="−z_R to +z_R")
focus = viz.modelled("focus", by="ultrafastq.propagation.harmonic_rz.macroscopic_hhg", glyph="lens",
                     takes=("driver",), gives=("same",), w0="30 µm")
viz.setup(CoherentDriver(), focus, jet, viz.optics.filter("Al"), Spectrometer(),
          run={"E0": intensity_wcm2_to_E0_au(2.5e14), "omega": 45.5634 / 800})

# %% [markdown]
# ## 1. The thin-slab sum
#
# `thin_slab_propagator(z, source_fn, delta_k_fn, kappa_fn)` takes the slab positions and three functions of $z$: the
# complex source, the local mismatch (1/m) and the absorption coefficient (1/m). It returns:
#
# - the exit field and its intensity;
# - `field_at_z`, the field at the end of a medium that ends at $z$, i.e. the growth curve;
# - `buildup`, the exit intensity accumulated slab by slab, each slab absorbed over the rest of the medium, which says
#   where in the medium the exit field was generated.
#
# Without absorption $|E_q(z)|^2$ from `field_at_z` and `buildup` are the same curve; with absorption they differ. For a
# uniform medium the exit intensity must be the Constant formula of [5.1](01_phase_matching.ipynb). The sum is a
# trapezoid rule, second order in the slab thickness, so its error falls as $1/N^2$ (a rectangle sum before release
# 2.32.0, first order); the rule is several slabs per coherence length and per absorption length.

# %%
L_coh, L_abs, L = 1.0e-3, 0.4e-3, 3.0e-3
exact = constant_yield(L, L_abs, L_coh)
errors = {}
for n in (301, 3001, 30001):
    z = np.linspace(0.0, L, n)
    run = thin_slab_propagator(z, lambda zz: np.ones_like(zz), lambda zz: np.full_like(zz, np.pi / L_coh),
                               lambda zz: np.full_like(zz, 1.0 / L_abs))
    errors[n] = run["intensity"] / exact - 1.0
    print(f"{n:6d} slabs: |E(L)|^2 / Constant - 1 = {errors[n]:+.2e}")

# %% [markdown]
# The left panel follows one medium without absorption: a phase-matched harmonic grows as $z^2$, a mismatched one
# oscillates with period $2L_\mathrm{coh}$ (the Maker fringes, dotted: $z^2\,\mathrm{sinc}^2(\Delta k z/2)$).
#
# The right panel adds absorption ($L_\mathrm{abs} = 0.4$ mm). One run gives $|E_q(z)|^2$ from `field_at_z` (lines),
# which follows the Constant formula at every length (markers). It agrees within $2\times10^{-8}$, the error of the
# trapezoid rule with 30001 slabs. Both curves settle,
# since the medium forgets what it generated more than a few absorption lengths before its exit. The dashed curve is
# `buildup` of the phase-matched run: the exit intensity accumulated slab by slab. It stays small until the last
# absorption lengths, because only the slabs near the exit reach it.

# %%
z = np.linspace(0.0, L, 3001)
dk = np.pi / L_coh
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
for d, label in ((0.0, "$\\Delta k = 0$"), (dk, "$L_\\mathrm{coh}$ = 1 mm")):
    run = thin_slab_propagator(z, lambda zz: np.ones_like(zz), lambda zz, d=d: np.full_like(zz, d))
    ax1.plot(1e3 * z, 1e6 * np.abs(run["field_at_z"]) ** 2, label=label)
ax1.plot(1e3 * z, 1e6 * z**2 * np.sinc(dk * z / 2 / np.pi) ** 2, "k:", lw=1)
ax1.set(xlabel="z (mm)", ylabel="$|E_q(z)|^2$ (mm$^2$)", ylim=(0, 2.5), title="no absorption")
ax1.legend()
zf = np.linspace(0.0, L, 30001)
idx = np.linspace(1000, 30000, 30).astype(int)                 # comparison lengths 0.1-3 mm
growth_dev, runs = {}, {}
for Lc, label, name in ((np.inf, "$\\Delta k = 0$", "Delta k = 0"), (L_coh, "$L_\\mathrm{coh}$ = 1 mm", "L_coh = 1 mm")):
    d = 0.0 if np.isinf(Lc) else np.pi / Lc
    runs[Lc] = run = thin_slab_propagator(zf, lambda zz: np.ones_like(zz), lambda zz, d=d: np.full_like(zz, d),
                                          lambda zz: np.full_like(zz, 1.0 / L_abs))
    growth = np.abs(run["field_at_z"]) ** 2
    closed = np.array([constant_yield(zf[k], L_abs, Lc) for k in idx])
    growth_dev[name] = float(np.max(np.abs(growth[idx] / closed - 1)))
    line, = ax2.plot(1e3 * zf, 1e6 * growth, label=label)
    ax2.plot(1e3 * zf[idx], 1e6 * closed, "o", ms=3, color=line.get_color())
pm = runs[np.inf]
ax2.plot(1e3 * zf, 1e6 * pm["buildup"], "--", lw=1, color="C0", label="buildup, $\\Delta k = 0$")
ax2.set(xlabel="z, or medium length (mm)", ylabel="intensity (mm$^2$)", title="absorbing, $L_\\mathrm{abs}$ = 0.4 mm")
ax2.legend(fontsize=8)
fig.tight_layout()
for name, dev in growth_dev.items():
    print(f"{name}: |field_at_z|^2 against the Constant formula of each length, largest deviation {dev:.1e}")
k_mid = len(zf) // 2
print(f"at z = {1e3 * zf[k_mid]:.1f} mm (Delta k = 0): |field_at_z|^2 = {1e6 * abs(pm['field_at_z'][k_mid])**2:.4f} mm^2, "
      f"buildup = {1e6 * pm['buildup'][k_mid]:.5f} mm^2; at the exit both are {1e6 * pm['intensity']:.4f} mm^2")

# %% [markdown]
# The mismatched, absorbing medium of the right panel as the `buildup` view draws it: the thin-slab sum along 3 mm
# with $L_\mathrm{coh}$ = 1 mm and $L_\mathrm{abs}$ = 0.4 mm against the Constant formula, with slabs of
# $0.02\,L_\mathrm{abs}$ (375 over the medium). Its check: within $10^{-4}$ at every length, the trapezoid rule's
# second-order error.

# %%
viz.mechanism(name="buildup", L_abs_um=400.0, L_coh_um=1000.0, medium_length_um=3000.0)

# %% [markdown]
# ## 2. Focused harmonic generation: the Bjorklund integral
#
# In a focused Gaussian beam of confocal parameter $b = 2z_R$ the driver carries the Gouy phase $-\arctan(2z/b)$. The
# perturbative source $E_1^q$ is then itself a Gaussian beam of waist $w_0/\sqrt q$ with the same $b$, and the harmonic in
# that mode has the amplitude of Bjorklund (IEEE J. Quantum Electron. 11, 287 (1975)),
#
# $$H_q = \int e^{i\,\Delta k\, z}\,(1 + 2iz/b)^{-(q-1)}\, dz .$$
#
# `harmonic_rz.propagate_harmonic` integrates the paraxial equation of the harmonic with this source on the radial
# points of a quasi-discrete Hankel transform (`hankel.QDHT`), with diffraction and the Gouy phase, without using the
# closed form. We compare its on-axis field with the mode times $H_q$.

# %%
from ultrafastq.propagation.hankel import QDHT
from ultrafastq.propagation.harmonic_rz import bjorklund_integral, gaussian_driver, propagate_harmonic

lam1, w0 = 0.8, 20.0                                  # micrometres: any consistent length unit
b = 2 * np.pi * w0**2 / lam1
qd = QDHT(400, 8 * w0)
qh = 5
print(f"confocal parameter b = {b:.0f} um; harmonic H{qh}; medium from -b to +b")
pde_vs_closed = []
for dk_b in (-4.0, 0.0, 4.0):
    dk = dk_b / b
    zz = np.linspace(-b, b, 801)
    res = propagate_harmonic(lambda rr, zq: gaussian_driver(rr, zq, w0, b) ** qh * np.exp(1j * dk * zq), zz, lam1 / qh, qd)
    zeta = 2 * zz[-1] / b
    mode = np.exp(-qh * qd.r[0] ** 2 / (w0**2 * (1 + 1j * zeta))) / (1 + 1j * zeta)
    H = bjorklund_integral(qh, b, dk, zz[0], zz[-1])
    pde_vs_closed.append(abs(res["on_axis"][-1] / mode / H - 1))
    print(f"dk b = {dk_b:+.0f}: |H_q|^2 = {abs(H)**2 / b**2:.4e} b^2, paraxial PDE / Bjorklund - 1 = {pde_vs_closed[-1]:.1e}")

# %% [markdown]
# For a medium much longer than the focus the integral has a closed form, from the pole of the integrand at $z = ib/2$:
# with $a = \Delta k\, b/2$,
#
# $$H_q = \frac{b}{2}\,\frac{2\pi\, a^{q-2} e^{-a}}{(q-2)!}\quad (a > 0), \qquad H_q = 0 \quad (a \le 0).$$
#
# A tight focus therefore radiates nothing at $\Delta k \le 0$: the harmonic generated before the focus cancels the
# harmonic generated after it, because the source's Gouy phase turns $q - 1$ times faster than the harmonic's own. The
# medium has to supply a positive mismatch (here $\Delta k$ is the source's phase advance over the harmonic's), and the
# yield peaks at $\Delta k\, b = 2(q-2)$.

# %%
dkb = np.linspace(-6.0, 20.0, 131)
fig, ax = plt.subplots()
closed_dev = []
for q, color in ((3, "C0"), (5, "C1"), (7, "C2")):
    num = np.array([abs(bjorklund_integral(q, b, x / b, -20 * b, 20 * b, n=200001)) ** 2 for x in dkb]) / b**2
    a = dkb / 2
    cf = np.where(a > 0, (np.pi * np.clip(a, 0, None) ** (q - 2) * np.exp(-a) / factorial(q - 2)) ** 2, 0.0)
    ax.plot(dkb, num, color=color, label=f"H{q}, medium of 40 b")
    ax.plot(dkb, cf, "k:", lw=1)
    if q >= 5:
        sel = a > 0.5
        closed_dev.append(float(np.max(np.abs(num[sel] / cf[sel] - 1))))
ax.plot([], [], "k:", lw=1, label="closed form (infinite medium)")
ax.set(xlabel="$\\Delta k\\, b$", ylabel="$|H_q|^2 / b^2$", title="Third-, fifth- and seventh-harmonic generation in a tight focus")
ax.legend()
fig.tight_layout()
print("largest deviation from the closed form at a > 0.5 (H5, H7):", [f"{d:.1e}" for d in closed_dev])

# %% [markdown]
# ## 3. A gas jet in a focus, with diffraction
#
# `harmonic_rz.macroscopic_hhg(grid, I_peak_wcm2=..., w0=..., jet_length=..., jet_position=..., pressure_bar=...)`
# puts a jet of argon in the focus of a Gaussian driver and propagates each harmonic with the same paraxial solver. The
# source of every point $(r, z)$ is the single-atom yield at the local intensity (from a grid of strong-field
# approximation spectra with ground-state depletion, `macroscopic_bsv.single_atom_grid`) with the phase
# $q\phi_1 + \Delta k_\mathrm{neutral} z - \alpha_q I + q\phi_\mathrm{plasma}$: the driver's Gouy phase, the neutral
# dispersion, the intensity-dependent dipole phase and the plasma phase. The harmonic propagates with its own plasma
# term and absorption, and the yield is its energy at the exit. The driver itself is not reshaped by the jet (the
# propagated driver is an option, `driver="propagated"`).
#
# First the grid (14 intensities, a few seconds), then the thin-jet limit: a jet much thinner than the Rayleigh and
# coherence lengths radiates the incoherent focal integral of the thin-target model (`thin_limit`), by Parseval's
# theorem.

# %%
from ultrafastq.propagation.harmonic_rz import macroscopic_hhg
from ultrafastq.propagation.macroscopic_bsv import single_atom_grid

grid = single_atom_grid(np.geomspace(2e13, 1e15, 14), Ip=0.5792, omega=0.057, n_cycles=8, pts_per_cycle=200)
thin = macroscopic_hhg(grid, I_peak_wcm2=2e14, w0=50e-6, jet_length=20e-6, pressure_bar=0.001, n_z=30, n_r=96,
                       orders=[15, 21, 27])
print("thin jet (20 um, 1 mbar): yield / focal integral =", np.round(thin["yield"] / thin["thin_limit"], 4))

# %% [markdown]
# Now a 0.5 mm jet at 50 mbar in the focus of a $w_0 = 30\ \mu$m beam ($z_R = 3.5$ mm) at $2.5\times10^{14}$ W/cm², moved
# along the beam. The dipole phase $-\alpha_q I$ decides where each family of trajectories phase-matches: for the short
# trajectories ($\alpha_s = 3\times10^{-14}$ cm²/W) its gradient after the focus offsets the Gouy phase, for the long
# ones ($\alpha_l = 22\times10^{-14}$ cm²/W) the larger phase favours the jet before the focus. Without the dipole
# phase the scan is nearly symmetric.

# %%
zR = np.pi * (30e-6) ** 2 / 800e-9
positions = np.linspace(-1.0, 1.0, 17) * zR
order = 21
curves = {}
for label, kw in (("short trajectories", dict(trajectory="short")), ("long trajectories", dict(trajectory="long")),
                  ("no dipole phase", dict(dipole_phase=False))):
    y = np.array([macroscopic_hhg(grid, I_peak_wcm2=2.5e14, w0=30e-6, jet_length=0.5e-3, jet_position=zp,
                                  pressure_bar=0.05, n_z=60, n_r=96, orders=[order], **kw)["yield"][0] for zp in positions])
    curves[label] = y / y.max()
fig, ax = plt.subplots()
for label, y in curves.items():
    ax.plot(positions / zR, y, "o-", ms=3, label=label)
ax.axvline(0.0, color="k", lw=0.8)
ax.set(xlabel="jet position / $z_R$ (positive: after the focus)", ylabel=f"H{order} yield (each curve normalized)",
       title="A 0.5 mm argon jet moved through the focus")
ax.legend(fontsize=9)
fig.tight_layout()
for label, y in curves.items():
    print(f"{label:20s}: best position {positions[np.argmax(y)] / zR:+.3f} z_R")

# %% [markdown]
# The budget of H21 at the short trajectories' best position, $+0.25\,z_R$ (0.88 mm after the focus), as
# `phase_matching` draws it at $2.5\times10^{14}$ W/cm$^2$ and 50 mbar: behind the focus the falling intensity gives
# the short-trajectory dipole phase +0.94/mm, which offsets a sixth of the Gouy term (−5.6/mm) with the atoms'
# 2.3/mm. The view's ionization fraction is its default, 2 %: the budget drawn is the low-ionization limit, where
# the coherence length, 0.88 mm, exceeds the 0.5 mm jet (its check: $\eta/\eta_c$ = 0.53). The run of section 3
# ionizes up to 7.1 %, where the plasma term grows to −4.2/mm, the coherence length falls to 0.47 mm, below the jet,
# and $\eta/\eta_c$ = 1.9, beyond the critical ionization.

# %%
viz.mechanism(name="phase_matching", q=21, gas="Ar", pressure_bar=0.05, medium_length_mm=0.5, w0_um=30.0,
              jet_position_mm=0.25e3 * zR, peak_intensity=2.5e14)

# %% [markdown]
# ## Checks
#
# The slab sum converges to the Constant formula as $1/N^2$; `field_at_z` is the Constant formula of every length and ends
# where `buildup` ends, far above it inside an absorbing medium; the paraxial solver equals the Bjorklund integral; the long
# medium follows the closed form and radiates nothing at $\Delta k \le 0$; the thin jet equals the focal integral; short
# trajectories phase-match after the focus and long ones before it, and without the dipole phase the scan is symmetric
# within 10 %.

# %%
assert abs(errors[3001]) < 2e-6 and abs(errors[30001]) < 2e-8
assert 80 < errors[301] / errors[3001] < 120                      # second order in the slab width
assert max(growth_dev.values()) < 3e-8
assert np.isclose(pm["field_at_z"][-1], pm["field"], rtol=1e-12) and np.isclose(pm["buildup"][-1], pm["intensity"], rtol=1e-12)
assert pm["buildup"][k_mid] < 0.1 * abs(pm["field_at_z"][k_mid]) ** 2
assert max(pde_vs_closed) < 1e-5
assert max(closed_dev) < 1e-4
H_neg = abs(bjorklund_integral(5, b, -2.0 / b, -20 * b, 20 * b, n=200001)) ** 2 / b**2
assert H_neg < 1e-9
assert np.all(np.abs(thin["yield"] / thin["thin_limit"] - 1) < 0.01)
best = {k: positions[np.argmax(v)] for k, v in curves.items()}
assert best["short trajectories"] > 0 and best["long trajectories"] < 0
sym = curves["no dipole phase"]
assert np.max(np.abs(sym - sym[::-1])) < 0.1
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `thin_slab_propagator` is the coherent sum of the emitters along $z$ with any $z$-dependent source, mismatch and
#   absorption; for a uniform medium it is the Constant formula. `field_at_z` is the growth curve, and `buildup` says
#   which slabs the exit field comes from.
# - In a tight focus the Gouy phase cancels the harmonic unless the medium supplies a positive mismatch; the yield peaks
#   at $\Delta k\, b = 2(q-2)$.
# - With diffraction and the dipole phase, short trajectories phase-match after the focus and long ones before it.
# - Next: the quantum state of a harmonic carried through the same medium ([5.3](03_covariance_propagator.ipynb)).
#   The time-resolved $(r, z, t)$ level and the driver propagated through the jet are in `propagation.rzt` and
#   `propagation.driver_rzt`; the carrier-resolved driver is the UPPE of [5.4](04_uppe_thick_crystals.ipynb).
