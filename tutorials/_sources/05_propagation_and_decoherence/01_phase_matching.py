# %% [markdown]
# A single atom radiates a weak harmonic field; a gas jet holds $10^{15}$ to $10^{18}$ atoms in the focus. Their fields
# add constructively only if the harmonic of order $q$ (frequency $q\omega$) and the driver's polarization at $q\omega$
# travel with the same phase velocity. The mismatch of their wavevectors, $\Delta k_q = q k_1 - k_q$, makes the
# contributions from positions $z$ and $z + L_\mathrm{coh}$ cancel, with the **coherence length**
# $L_\mathrm{coh} = \pi / |\Delta k_q|$. Re-absorption of the harmonic by the gas caps the useful medium at a few
# **absorption lengths** $L_\mathrm{abs} = 1/(\rho\sigma_q)$ ($\rho$ the number density, $\sigma_q$ the photoabsorption
# cross-section). This notebook computes both lengths with `ultrafastq.propagation` and shows how they set the yield.
#
# The mismatch has four terms (Constant et al., PRL 82, 1668 (1999); Weissenbilder et al., arXiv:2202.08202, preprint):
#
# $$\Delta k_q = \underbrace{q k_1 (1-\eta)\,\Delta n\,p}_{\text{neutral gas} > 0}
#   \;\underbrace{-\,(q - 1/q)\, r_e \lambda\, \eta \rho}_{\text{free electrons} < 0}
#   \;\underbrace{-\, q\, \frac{z_R}{z_R^2 + z^2}}_{\text{Gouy phase} < 0}
#   \;\underbrace{-\,\alpha_q\, \frac{\partial I}{\partial z}}_{\text{dipole phase}},$$
#
# with $\eta$ the ionization fraction, $\Delta n$ the refractivity $n - 1$ of the gas at 1 bar, $p$ the pressure in bar,
# $r_e$ the classical electron radius, $\lambda$ the driver wavelength, $z_R$ the Rayleigh length and $\alpha_q$ the
# dipole-phase coefficient. The library works in SI units here (metres, $\mathrm{m^{-1}}$).
#
# **You will learn**
# - how to read the mismatch budget of `delta_k_budget`, with and without the XUV index of the Henke tables;
# - why phase matching is impossible above the critical ionization fraction $\eta_c$, and where it sits for each gas;
# - how a focused beam is phase-matched at one pressure, which follows in closed form;
# - the absorption-limited yield of Constant et al., its two limits and its design criteria;
# - how to put any single-atom spectrum of the library through phase matching.
#
# Library modules used: `ultrafastq.propagation` (`phasematching`, `propagate1d`, `xuv_optics`),
# `ultrafastq.semiclassical.sfa`, `ultrafastq.utils`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.propagation import (GAS_DELTA_N_800, RHO_ATM, absorption_length, apply_macroscopic_response,
                                    coherence_length, constant_yield, critical_ionization, delta_k_budget,
                                    henke_cross_section, phase_matching_report, xuv_cross_section)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The beamline of this notebook as `viz.setup` draws it: the 800 nm driver at section 6's $2\times10^{14}$ W/cm$^2$,
# focused into a gas jet of argon (its $I_p$ = 15.76 eV), an aluminium filter that blocks the driver, and a
# spectrometer. The focus is drawn with the function that takes its waist, `delta_k_budget` (w0 = 40 µm, the Gouy
# term), and the filter is marked ° (drawn for orientation): the phase-matching functions model no filter.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.measure import Spectrometer
from ultrafastq.media import GasJet
from ultrafastq.utils import HARTREE_EV, intensity_wcm2_to_E0_au

viz.setup(CoherentDriver(),
          viz.modelled("focus", by="ultrafastq.propagation.phasematching.delta_k_budget", glyph="lens",
                       takes=("driver",), gives=("same",), w0="40 µm"),
          GasJet(Ip=15.7596 / HARTREE_EV),
          viz.optics.filter("Al"), Spectrometer(), run={"E0": intensity_wcm2_to_E0_au(2e14), "omega": 45.5634 / 800})

# %% [markdown]
# ## 1. The mismatch budget of one harmonic
#
# `delta_k_budget(q, gas, pressure_bar, ionization_fraction, w0_um=...)` returns every term in $\mathrm{m^{-1}}$ and the
# coherence length. Here is the 21st harmonic of an 800 nm driver (32.6 eV) in 30 mbar of argon, 2 % ionized, at the
# focus of a beam of waist $w_0 = 40\ \mu$m. At the focus $\partial I/\partial z = 0$, so the dipole term vanishes.
# With `xuv_index="henke"` the neutral term also holds the XUV refractive index $\delta(q\omega)$ of the Henke tables
# (defined from 29.3 eV); the default takes $n(q\omega) = 1$.

# %%
q, gas, p_bar, eta = 21, "Ar", 0.03, 0.02
budget = delta_k_budget(q, gas=gas, pressure_bar=p_bar, ionization_fraction=eta, w0_um=40.0)
henke = delta_k_budget(q, gas=gas, pressure_bar=p_bar, ionization_fraction=eta, w0_um=40.0, xuv_index="henke")
print(f"H{q} in {gas}, {1e3 * p_bar:.0f} mbar, eta = {100 * eta:.0f} %, focus of w0 = 40 um   (all in 1/mm)")
print(f"{'term':>10s} {'n(q w) = 1':>12s} {'Henke XUV':>12s}")
for term in ("neutral", "xuv", "plasma", "gouy", "dipole", "total"):
    print(f"{term:>10s} {1e-3 * budget[term]:12.3f} {1e-3 * henke[term]:12.3f}")
print(f"coherence length: {1e3 * budget['coherence_length']:.2f} mm (n(q w) = 1), "
      f"{1e3 * henke['coherence_length']:.2f} mm (Henke)")

# %% [markdown]
# The Henke budget as `phase_matching` draws it (`xuv_index="henke"`): the atoms' term at $n(q\omega) = 1$ with the
# XUV term beside it, 0.80/mm on 1.36/mm, the plasma's and the dominant Gouy term, and no dipole phase at the focus;
# the lengths against Constant's criteria for the view's default jet of 1 mm ($L_\mathrm{coh}$ = 1.66 mm,
# $L_\mathrm{abs}$ = 0.63 mm); and the focus of $w_0$ = 40 µm with the jet. Its check: $\eta/\eta_c$ = 0.34, below
# one, with the Henke index's $\eta_c$ = 5.8 %.

# %%
viz.mechanism(name="phase_matching", q=21, gas="Ar", pressure_bar=0.03, ionization_fraction=0.02, w0_um=40.0,
              xuv_index="henke")

# %% [markdown]
# The Gouy term dominates: a tight focus is the strongest source of mismatch, and the positive neutral dispersion is
# what can compensate it. The XUV index of argon at 32.6 eV adds about 60 % to the neutral term.
#
# ## 2. The critical ionization fraction
#
# Neutral atoms push $\Delta k$ up, free electrons pull it down, and both scale with the pressure. Without the Gouy
# term the two balance at one ionization fraction for every pressure:
#
# $$\eta_c = \left[1 + \frac{\rho_\mathrm{atm}\, r_e \lambda^2}{2\pi\,\Delta n}\right]^{-1},$$
#
# the critical ionization. Above $\eta_c$ the plasma wins at any pressure, and no amount of gas can phase-match the
# focus. Since the plasma term carries $(q - 1/q)$ and the neutral term $q$, at $\eta_c$ a residual of exactly
# $1/q^2$ of the neutral term is left. The library takes $\Delta n$ at 1 bar and 273 K (Börzsönyi's table) with
# $\rho_\mathrm{atm} = 2.5\times10^{25}$ m$^{-3}$, the density at 1 atm and 294 K, as the commonly quoted values do:
# with both at one temperature $\eta_c$ is 6 % lower (3.55 % for argon), a documented limit of the module.

# %%
print(f"{'gas':>4s} {'Delta n (1 bar)':>16s} {'eta_c':>8s} {'closed form':>12s} {'eta_c, Henke at H25':>20s}")
lam = 800e-9
r_e = 2.8179403262e-15
for g in ("He", "Ne", "Ar", "Kr", "Xe"):
    closed = 1.0 / (1.0 + RHO_ATM * r_e * lam**2 / (2 * np.pi * GAS_DELTA_N_800[g]))
    print(f"{g:>4s} {GAS_DELTA_N_800[g]:16.2e} {100 * critical_ionization(g):7.2f}% {100 * closed:11.2f}% "
          f"{100 * critical_ionization(g, q=25, xuv_index='henke'):19.2f}%")
residual = {}
for g in ("He", "Ne", "Ar"):
    b = delta_k_budget(q, gas=g, pressure_bar=0.1, ionization_fraction=critical_ionization(g))
    residual[g] = (b["neutral"] + b["plasma"]) / b["neutral"]
print("\n(neutral + plasma) / neutral at eta_c for H21:", {g: f"{v:.6f}" for g, v in residual.items()},
      f" 1/q^2 = {1 / q**2:.6f}")

# %% [markdown]
# The coherence length against the ionization fraction shows the same balance: $L_\mathrm{coh}$ diverges where the
# plasma cancels the neutral dispersion, just above $\eta_c$ (dotted lines), and falls steeply on either side. Light
# noble gases have a small refractivity and so a much lower $\eta_c$: helium tolerates only 0.5 % ionization.

# %%
etas = np.linspace(0.0, 0.08, 801)
fig, ax = plt.subplots()
for g, color in (("He", "C0"), ("Ne", "C1"), ("Ar", "C2")):
    lc = [coherence_length(delta_k_budget(q, gas=g, pressure_bar=0.1, ionization_fraction=e)["total"]) for e in etas]
    ax.plot(100 * etas, 1e3 * np.array(lc), color=color, label=g)
    ax.axvline(100 * critical_ionization(g), color=color, ls=":")
ax.set(yscale="log", ylim=(0.05, 200), xlabel="ionization fraction $\\eta$ (%)", ylabel="$L_\\mathrm{coh}$ (mm)",
       title="H21 at 100 mbar, no focusing")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 3. The phase-matching pressure of a focus
#
# In a focus the Gouy term does not depend on the pressure, while the neutral and plasma terms grow linearly with it.
# Below $\eta_c$ their sum is positive, so it cancels the Gouy term at one pressure,
#
# $$p^\ast = \frac{-\Delta k_\mathrm{Gouy}}{\partial(\Delta k_\mathrm{neutral} + \Delta k_\mathrm{plasma})/\partial p},$$
#
# where $L_\mathrm{coh}$ diverges. We read the slopes from the budget at 1 bar and check the root.

# %%
eta_pm, w0_um = 0.01, 40.0
ref = delta_k_budget(q, gas="Ar", pressure_bar=1.0, ionization_fraction=eta_pm, w0_um=w0_um)
p_star = -ref["gouy"] / (ref["neutral"] + ref["plasma"])
at_star = delta_k_budget(q, gas="Ar", pressure_bar=p_star, ionization_fraction=eta_pm, w0_um=w0_um)
print(f"slopes per bar: neutral {1e-3 * ref['neutral']:.2f}/mm, plasma {1e-3 * ref['plasma']:.2f}/mm; "
      f"Gouy {1e-3 * ref['gouy']:.3f}/mm")
print(f"phase-matching pressure p* = {1e3 * p_star:.1f} mbar; total mismatch there {at_star['total']:.2e} 1/m")

pressures = np.linspace(0.0, 0.3, 301)
terms = {k: np.array([delta_k_budget(q, gas="Ar", pressure_bar=p, ionization_fraction=eta_pm, w0_um=w0_um)[k]
                      for p in pressures]) for k in ("neutral", "plasma", "gouy", "total")}
fig, ax = plt.subplots()
for k, style in (("neutral", "-"), ("plasma", "-"), ("gouy", "--"), ("total", "-")):
    ax.plot(1e3 * pressures, 1e-3 * terms[k], style, lw=2.5 if k == "total" else 1.5, label=k)
ax.axvline(1e3 * p_star, color="k", ls=":", label=f"$p^* = {1e3 * p_star:.0f}$ mbar")
ax.axhline(0.0, color="k", lw=0.8)
ax.set(xlabel="argon pressure (mbar)", ylabel="$\\Delta k$ (1/mm)", title="H21, 1 % ionized, focus of $w_0 = 40\\ \\mu$m")
ax.legend(ncol=2, fontsize=9)
fig.tight_layout()

# %% [markdown]
# The budget at $p^*$ = 98.6 mbar as `phase_matching` draws it: the atoms' 4.5/mm and the plasma's −1.2/mm cancel
# the Gouy phase, the total vanishes and the coherence length diverges (drawn at 1000 times the medium). The
# absorption length falls to 0.19 mm: the view's 1 mm jet is longer than $3L_\mathrm{abs}$, Constant's first
# criterion. Its check: $\eta/\eta_c$ = 0.27.

# %%
viz.mechanism(name="phase_matching", q=21, gas="Ar", pressure_bar=p_star, ionization_fraction=eta_pm, w0_um=w0_um)

# %% [markdown]
# ## 4. Absorption
#
# The harmonic is re-absorbed by photoionization of the gas. Two cross-section sources are in the library: the coarse
# interpolation table `xuv_cross_section` used by the phase-matching functions (flagged illustrative in the module), and
# the full Henke tables of `xuv_optics.henke_cross_section` (10 eV to 30 keV). They agree within a factor of two over
# the plateau of argon; note the Cooper minimum near 48 eV, where argon becomes nearly transparent. The coarse table
# holds the photoionization continuum: below the first ionization threshold of the gas (15.76 eV for argon, so H9 of
# 800 nm and the orders below it) it returns zero, and such a harmonic has no absorption length.

# %%
E = np.linspace(16.0, 80.0, 129)
fig, ax = plt.subplots()
ax.semilogy(E, [xuv_cross_section("Ar", e) / 1e-22 for e in E], label="xuv_cross_section (coarse table)")
ax.semilogy(E, henke_cross_section("Ar", E) / 1e-22, "--", label="henke_cross_section (Henke tables)")
ax.set(xlabel="photon energy (eV)", ylabel="$\\sigma$ (Mb)", title="Photoabsorption of argon")
ax.legend()
fig.tight_layout()
L_abs_anchor = absorption_length(RHO_ATM, 30e-22)
print(f"anchor: sigma = 30 Mb at 1 bar gives L_abs = {1e6 * L_abs_anchor:.1f} um")
print(f"H21 (32.6 eV) in 30 mbar of argon: L_abs = {1e3 * absorption_length(0.03 * RHO_ATM, xuv_cross_section('Ar', 21 * 1.55)):.2f} mm")
sigma_h9 = xuv_cross_section("Ar", 9 * 1.55)
print(f"H9 (13.9 eV, below the threshold): sigma = {sigma_h9 / 1e-22:.1f} Mb, L_abs = {absorption_length(0.03 * RHO_ATM, sigma_h9)}")

# %% [markdown]
# ## 5. The absorption-limited yield
#
# A uniform medium of length $L$ radiates, at its exit, the harmonic intensity of Constant et al.,
#
# $$F(L) = \frac{1 + e^{-L/L_\mathrm{abs}} - 2\cos(\pi L/L_\mathrm{coh})\, e^{-L/2L_\mathrm{abs}}}
# {\Delta k^2 + 1/(4L_\mathrm{abs}^2)},$$
#
# per unit source strength squared (`constant_yield`). It has two limits: without mismatch it saturates at
# $4L_\mathrm{abs}^2$, independent of the density, since only the last absorption lengths reach the exit; without
# absorption it is the Maker fringe $L^2\,\mathrm{sinc}^2(\Delta k L/2)$. Constant et al. derived two design
# criteria, $L > 3L_\mathrm{abs}$ and $L_\mathrm{coh} > 5L_\mathrm{abs}$, for a yield of about half of the maximum.
# The formula gives 0.46 of it at the boundary and, for $L_\mathrm{coh} = 5L_\mathrm{abs}$, between 0.38 and 0.48 at
# every $L > 3L_\mathrm{abs}$. A long medium yields $1/(1 + R_0^2)$ of the maximum, $R_0 = 2\pi
# L_\mathrm{abs}/L_\mathrm{coh}$, so one half needs $L_\mathrm{coh} > 2\pi L_\mathrm{abs}$.

# %%
La = 0.4e-3
L = np.linspace(0.0, 6e-3, 601)
fig, ax = plt.subplots()
for Lc, label in ((np.inf, "$L_\\mathrm{coh} = \\infty$"), (5 * La, "$L_\\mathrm{coh} = 5L_\\mathrm{abs}$"),
                  (1.5 * La, "$L_\\mathrm{coh} = 1.5L_\\mathrm{abs}$")):
    ax.plot(1e3 * L, [constant_yield(x, La, Lc) / (4 * La**2) for x in L], label=label)
ax.plot(1e3 * L, [constant_yield(x, np.inf, 5 * La) / (4 * La**2) for x in L], "k:", lw=1,
        label="no absorption, $L_\\mathrm{coh} = 2$ mm")
ax.axvline(3e3 * La, color="gray", ls="--", lw=0.8)
ax.set(xlabel="medium length $L$ (mm)", ylabel="yield / $4L_\\mathrm{abs}^2$", ylim=(0, 2.6),
       title=f"Constant et al., $L_\\mathrm{{abs}}$ = {1e3 * La:.1f} mm")
ax.legend(fontsize=9)
fig.tight_layout()
criteria = constant_yield(3 * La, La, 5 * La) / (4 * La**2)
print(f"yield at L = 3 L_abs, L_coh = 5 L_abs: {criteria:.3f} of the absorption limit")
beyond = np.array([constant_yield(x, La, 5 * La) / (4 * La**2) for x in np.linspace(3 * La, 40 * La, 3701)])
long_medium = 1.0 / (1.0 + (2 * np.pi / 5) ** 2)
print(f"L_coh = 5 L_abs at every L > 3 L_abs: between {beyond.min():.3f} and {beyond.max():.3f}; a long medium "
      f"1/(1 + R0^2) = {long_medium:.3f}")
half = constant_yield(60 * La, La, 2 * np.pi * La) / (4 * La**2)
print(f"L_coh = 2 pi L_abs, long medium: {half:.3f}")

# %% [markdown]
# The middle curve, $L_\mathrm{coh} = 5L_\mathrm{abs}$, as the `buildup` view draws it: the coherent thin-slab sum
# along 6 mm against the closed form of Constant et al., in units of the closed form's maximum, which it reaches
# near 1.5 mm before settling at 0.8 of it. Its check: the sum, with slabs of $0.02\,L_\mathrm{abs}$, follows the
# closed form within $10^{-5}$ at every length.

# %%
viz.mechanism(name="buildup", L_abs_um=1e6 * La, L_coh_um=5e6 * La, medium_length_um=6000.0)

# %% [markdown]
# ## 6. What a detector behind the medium sees
#
# `apply_macroscopic_response` multiplies each harmonic of a single-atom spectrum by its own factor
# $\rho^2 F_q(L; L_\mathrm{abs}(q), L_\mathrm{coh}(q))$, normalized so that the largest is one. Here the single-atom
# spectrum is the strong-field approximation of argon at $2\times10^{14}$ W/cm² (`semiclassical.sfa`, with ground-state
# depletion), integrated over each odd harmonic. With `normalize_to_single_atom=False` the factors keep their absolute
# size, so the two ionization fractions can be compared on one scale. The low orders of a 3 mm jet at 30 mbar are
# absorption-limited ($L_\mathrm{abs} \approx 0.4$ mm, below every coherence length); above the Cooper minimum the
# absorption length grows to centimetres and the yield becomes coherence-limited. At 10 % ionization (above $\eta_c$)
# the plasma shortens every coherence length, and these high orders lose most.

# %%
from ultrafastq.semiclassical.sfa import sfa_dipole_response
from ultrafastq.utils import intensity_wcm2_to_E0_au

sfa = sfa_dipole_response(intensity_wcm2_to_E0_au(2e14), 0.057, 0.5792, n_cycles=8, pts_per_cycle=200, depletion=True)
h, s = np.asarray(sfa["harmonics"]), np.asarray(sfa["spectrum"])
orders = np.arange(11, 41, 2).astype(float)
single = np.array([np.trapezoid(s[(h >= o - 0.5) & (h < o + 0.5)], h[(h >= o - 0.5) & (h < o + 0.5)]) for o in orders])
macro = {e: apply_macroscopic_response(orders, single, gas="Ar", pressure_bar=0.03, medium_length=3e-3,
                                       ionization_fraction=e, normalize_to_single_atom=False) for e in (0.01, 0.10)}
top = macro[0.01]["spectrum"].max()
print(f"{'order':>5s} {'L_coh (1 %)':>12s} {'L_coh (10 %)':>13s} {'L_abs':>8s}   (mm)")
for i in range(0, len(orders), 3):
    print(f"{orders[i]:5.0f} {1e3 * macro[0.01]['coherence_lengths'][i]:12.2f} "
          f"{1e3 * macro[0.10]['coherence_lengths'][i]:13.2f} {1e3 * macro[0.01]['absorption_lengths'][i]:8.2f}")
fig, ax = plt.subplots()
ax.semilogy(orders, single / single.max(), "k:o", ms=3, label="single atom (own scale)")
for e, mk in ((0.01, "o-"), (0.10, "s-")):
    ax.semilogy(orders, macro[e]["spectrum"] / top, mk, ms=4, label=f"3 mm jet, $\\eta$ = {100 * e:.0f} %")
ax.set(xlabel="harmonic order", ylabel="yield (normalized)", title="Argon, 30 mbar, $2\\times10^{14}$ W/cm$^2$")
ax.legend()
fig.tight_layout()

# %% [markdown]
# `phase_matching_report` gives the same numbers for one harmonic in one call, with the two Constant criteria as
# booleans. It takes the cross-section from the coarse table at the harmonic's photon energy, $q\,hc/\lambda$ of the
# driver's wavelength (1.5498 eV per order at 800 nm; `photon_ev` in the report), and the critical ionization at that
# wavelength.

# %%
rep = phase_matching_report(21, "Ar", 0.03, 0.01, 3e-3)
print({k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in rep.items() if k != "budget"})

# %% [markdown]
# ## Checks
#
# The critical ionization against its closed form and the anchors of the module (Ar 3.8 %, Ne 0.9 %, He 0.5 %), the
# residual $1/q^2$ at $\eta_c$, the root of the pressure scan, the two limits and the design criterion of the Constant
# formula, the absorption-length anchor, and the report and the spectrum route agreeing on H21.

# %%
for g, anchor in (("Ar", 0.038), ("Ne", 0.009), ("He", 0.005)):
    closed = 1.0 / (1.0 + RHO_ATM * r_e * lam**2 / (2 * np.pi * GAS_DELTA_N_800[g]))
    assert abs(critical_ionization(g) - closed) < 1e-12 and abs(critical_ionization(g) - anchor) < 0.0005
    assert abs(residual.get(g, 1 / q**2) - 1 / q**2) < 1e-9
assert abs(at_star["total"]) < 1e-9 * abs(ref["gouy"])                                 # p* is the root
assert abs(constant_yield(60 * La, La) / (4 * La**2) - 1) < 1e-6                         # saturation at 4 L_abs^2
Lm, dk = 1.3e-3, np.pi / (5 * La)
maker = Lm**2 * np.sinc(dk * Lm / 2 / np.pi) ** 2
assert abs(constant_yield(Lm, np.inf, 5 * La) / maker - 1) < 1e-12                      # Maker fringe
assert abs(criteria - 0.460) < 1e-3 and 0.38 < beyond.min() < beyond.max() < 0.482         # Constant's criteria: below half
assert abs(beyond[-1] - long_medium) < 1e-6 and abs(half - 0.5) < 1e-9                      # half needs L_coh > 2 pi L_abs
assert sigma_h9 == 0.0                                                                   # no absorption below the threshold
assert abs(1e6 * L_abs_anchor - 13.33) < 0.01
i21 = int(np.argmin(np.abs(orders - 21)))
assert abs(macro[0.01]["yield_factors"][i21] / rep["yield_factor"] - 1) < 1e-12
assert np.all(macro[0.10]["coherence_lengths"] < macro[0.01]["coherence_lengths"])
high = orders >= 29                                                    # the coherence-limited orders lose most
assert np.all(macro[0.10]["spectrum"][high] < 0.8 * macro[0.01]["spectrum"][high])
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Four terms set the mismatch; at the focus of a tight beam the Gouy phase dominates and the neutral gas
#   compensates it at one pressure, $p^\ast$, which follows in closed form.
# - Above the critical ionization fraction $\eta_c$ (3.8 % for argon, 0.5 % for helium at 800 nm) no pressure
#   phase-matches.
# - Absorption caps the yield at $4L_\mathrm{abs}^2$; Constant's criteria $L > 3L_\mathrm{abs}$ and
#   $L_\mathrm{coh} > 5L_\mathrm{abs}$ give 0.38 to 0.48 of it, and half of it needs
#   $L_\mathrm{coh} > 2\pi L_\mathrm{abs}$. A harmonic below the ionization threshold of the gas is not absorbed.
# - Next: the coherent sum of the emitters along the medium, slab by slab and with diffraction
#   ([5.2](02_harmonic_buildup.ipynb)). The single-atom response itself is the subject of chapter 2
#   ([Quantum high-harmonic generation](../02_quantum_hhg/README.md)).
