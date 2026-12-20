# %% [markdown]
# The three-step cutoff $\hbar\omega_{\max} = I_p + 3.17\,U_p$ grows linearly with the intensity, through the
# ponderomotive energy $U_p = I/4\omega^2$ (atomic units). A driver whose intensity fluctuates from shot to shot
# therefore has a cutoff that fluctuates too, and a heavy-tailed driver such as bright squeezed vacuum (BSV) reaches
# cutoffs far beyond that of its mean intensity. This notebook quantifies that reach, the ceiling that ground-state
# depletion puts on it, the shot-to-shot cutoff variance as a witness of the driver's photon statistics, and the
# trajectory picture behind it: the photon-statistics force of Even Tzur et al., Nat. Photonics 17, 501 (2023), in
# which the uncertainty of the driving field perturbs the electron's excursion and its return energy.
#
# **You will learn**
# - how far the tail of an $M$-mode BSV law reaches, and the cutoff law evaluated there (`cutoff_extension_estimate`);
# - why shots above the saturation intensity do not radiate from their peak, and how that caps the extension;
# - how fast the measured plateau end moves with the intensity, against $3.17\,U_p$, and why a slope belongs to the
#   range it is taken over;
# - the cutoff variance as a self-calibrated measure of the driver's Fano factor (a preprint model), with its
#   linear-response guard rail and the resolution limit of the knee;
# - the photon-statistics force on trajectories, and the superbunching of an order-$p$ process, $(2p-1)!!$.
#
# Library modules used: `ultrafastq.qhhg`, `ultrafastq.semiclassical.sfa`, `ultrafastq.drivers`, `ultrafastq.media`,
# `ultrafastq.utils`, `ultrafastq.viz`.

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
# The setting as a setup: single-mode BSV driving a dilute argon jet ($I_p = 15.76$ eV) at a mean intensity of
# $1.5\times10^{14}$ W/cm² and 800 nm, the experiment whose cutoff this notebook follows.

# %%
from ultrafastq.drivers.sources import BSVDriver
from ultrafastq.media import GasJet

viz.setup(BSVDriver(n_modes=1), GasJet(Ip=0.579),
          run=dict(mean_intensity_wcm2=1.5e14, wavelength_nm=800.0, n_cycles=8))

# %% [markdown]
# ## 1. Where the tail reaches
#
# `qhhg.cutoff_extension_estimate` reads the intensity $I^*$ below which a fraction $1 - p_{\rm tail}$ of the shots
# lies (2 % of the shots above it, by default) and evaluates the cutoff law there. For BSV with $M$ Schmidt modes the
# intensity follows a gamma law of shape $M/2$, so $I^*/\bar I$ is its quantile; for single-mode BSV it is the 98 %
# quantile of $\chi^2_1$, 5.41. The setting is argon ($I_p = 0.579$ a.u.) at a mean intensity of
# $1.5\times10^{14}$ W/cm² and 800 nm.

# %%
from scipy.stats import gamma

from ultrafastq.qhhg import cutoff_extension_estimate
from ultrafastq.semiclassical.sfa import cutoff_energy
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

omega = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
Ip_ar = 0.579
modes = [1, 2, 4, 8, 16, 32, 64]
est = {M: cutoff_extension_estimate("bsv", E0, omega, Ip_ar, n_modes=M) for M in modes}
print(f"classical cutoff at the mean intensity: H{est[1]['classical_cutoff_order']:.1f}")
print(f"{'M':>3s} {'I*/I_mean':>10s} {'gamma quantile':>15s} {'cutoff at I*':>13s} {'with the cap':>13s} {'saturated':>10s}")
for M in modes:
    e = est[M]
    q = gamma.ppf(0.98, a=M / 2, scale=2.0 / M)
    print(f"{M:3d} {e['I_star_over_mean']:10.3f} {q:15.3f} {'H%.1f' % e['quantum_cutoff_order_undepleted']:>13s} "
          f"{'H%.1f' % e['quantum_cutoff_order']:>13s} {str(e['saturated']):>10s}")

# %% [markdown]
# The tail as an ensemble: the `intensity_ensemble` view runs single-mode BSV on eight equal-probability nodes in
# the notebook's eight-cycle pulse (160 points per cycle, harmonics up to H80), with each node's cutoff law stopped
# at the saturation intensity of section 2 (H69.9). Its badge reads "outside validity": the top node lies at 2.1
# times argon's barrier-suppression intensity, beyond the undepleted strong-field approximation the view runs, and
# its notes add that eight nodes under-weight the tail.

# %%
viz.mechanism(BSVDriver(n_modes=1), "intensity_ensemble", mean_E0=E0, omega=omega, Ip=Ip_ar, n_cycles=8.0,
              pts_per_cycle=160, saturation=True)

# %% [markdown]
# ## 2. The saturation cap
#
# A shot far above the mean empties the ground state on the rising edge of its pulse, before its peak. The estimate
# therefore caps the tail at the saturation intensity $I_{\rm sat}$ at which an eight-cycle $\sin^2$ pulse leaves 90 %
# of the atoms ionized (`qhhg.saturation_field`, with the absolute tunnelling rate of Ammosov, Delone and Krainov).
# For argon $I_{\rm sat}$ lies only about three
# times above this mean intensity, so single-mode BSV (98 % quantile at 5.4 times the mean) and two-mode BSV (3.9) are
# capped, while BSV with four modes or more is not. We check $I_{\rm sat}$ by propagating the ground-state survival through that
# pulse.

# %%
from ultrafastq.qhhg import saturation_field
from ultrafastq.semiclassical.sfa import ground_state_survival

E_sat = saturation_field(omega, Ip_ar, n_cycles=8.0)
T = 2 * np.pi / omega
t = np.linspace(0.0, 8 * T, 8 * 400)
surv = ground_state_survival(t, E_sat * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t), Ip_ar)
print(f"I_sat = {E_sat**2 * 3.50944758e16:.3g} W/cm^2 = {E_sat**2 / E0**2:.2f} x the mean intensity")
print(f"ionization fraction at the end of the pulse: {surv['ionization_fraction']:.4f}")
print(f"cutoff law at I_sat: H{cutoff_energy(Ip_ar, E_sat, omega) / omega:.1f}")

Ms = np.array(modes)
fig, ax = plt.subplots()
ax.semilogx(Ms, [est[M]["quantum_cutoff_order_undepleted"] for M in modes], "o--", label="cutoff law at $I^*$ (undepleted)")
ax.semilogx(Ms, [est[M]["quantum_cutoff_order"] for M in modes], "s-", label=r"capped at $I_{\rm sat}$")
ax.axhline(est[1]["classical_cutoff_order"], color="k", ls=":", label="coherent driver")
ax.set(xlabel="Schmidt modes $M$", ylabel="cutoff harmonic order", title="BSV cutoff extension, argon")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The same survival check drawn by the `depletion` view at $I_{\rm sat}$: the ground state empties in steps at the
# field crests and 10 % is left at the end. Its badge reads "outside validity": $I_{\rm sat}$ lies above argon's
# barrier-suppression intensity ($E_0/F_{\rm BSI} = 1.41$), where the ADK rate, and the cap that rests on it, leave
# their regime.

# %%
viz.mechanism(GasJet(Ip=Ip_ar), "depletion", intensity_wcm2=E_sat**2 * 3.50944758e16, omega=omega, n_cycles=8)

# %% [markdown]
# ## 3. How fast the plateau end moves with the intensity
#
# The estimate above uses the cutoff law. The spectrum of one shot in the strong-field approximation (SFA) gives the
# plateau end directly (`semiclassical.plateau_knee`, a two-segment fit of the log spectrum). Its slope against the
# relative intensity should be $3.17\,U_p/\omega$ harmonic orders per unit of $I/\bar I$. The knee is a staircase: it
# locks onto discrete harmonic peaks and jumps by about one order every several per cent of intensity, so a slope
# belongs to the range it is taken over. `qhhg.cutoff_slope` fits the knee by least squares at five intensities in
# $\pm 20$ % of the mean and returns the standard error of the fit. Its `within_bound` asks whether the slope lies
# significantly (by more than two standard errors) above the law, and `below_bound_strictly` compares without the
# uncertainty. The two-point derivative over $\pm 5$ % (`rel_step=0.05, n_points=2`), the default before release
# 2.29.0, reads a single step of the staircase.

# %%
from ultrafastq.media import GasJet
from ultrafastq.qhhg import cutoff_slope
from ultrafastq.semiclassical import plateau_knee

jet = GasJet(Ip=Ip_ar)
pulse = dict(n_cycles=8, pts_per_cycle=200)


def knee_at(rel_intensity):
    r = jet.response(E0 * np.sqrt(rel_intensity), omega, **pulse)
    return plateau_knee(r["harmonics"], r["spectrum"])


law_slope = 3.17 * E0**2 / (4 * omega**2) / omega
sl = cutoff_slope(jet, E0, omega, **pulse)                               # least squares, +-20 %, five points
two = cutoff_slope(jet, E0, omega, rel_step=0.05, n_points=2, **pulse)   # a two-point derivative over +-5 %
s_fit, s_err = sl["slope_orders_per_relative_intensity"], sl["slope_stderr"]
print(f"law: 3.17 U_p / omega = {law_slope:.3f} orders per unit relative intensity")
print(f"least squares over +-20 %: {s_fit:.3f} +- {s_err:.3f} (within_bound {sl['within_bound']}, "
      f"below_bound_strictly {sl['below_bound_strictly']})")
print(f"two-point derivative over +-5 %: {two['slope_orders_per_relative_intensity']:.2f} (within_bound {two['within_bound']})")

f = np.linspace(0.8, 1.2, 21)
knees = np.array([knee_at(x) for x in f])
fig, ax = plt.subplots()
ax.plot(f, knees, ".-", lw=0.6, label="plateau knee of the SFA spectrum")
ax.plot(sl["relative_intensities"], sl["knees"], "o", mfc="none", ms=8, label="the five points of cutoff_slope")
ax.plot(f, np.mean(sl["knees"]) + s_fit * (f - 1.0), "-", label=f"least-squares slope {s_fit:.1f}")
ax.plot(f, (Ip_ar + 3.17 * f * E0**2 / (4 * omega**2)) / omega, "k:", label=r"$I_p + 3.17\,U_p$")
ax.set(xlabel=r"shot intensity $I/\bar I$", ylabel="harmonic order", title="Plateau end against intensity")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The mean shot depletes less than 1 % of the ground state, so the slope sits on the law, within its standard error
# (`within_bound` True, while the strict comparison is False by 0.02 %). The two-point derivative lands 12 % above the
# bound because its two intensities straddle one jump of the staircase.

# %% [markdown]
# ## 4. Cutoff fluctuations as a witness of the driver's statistics
#
# Because the cutoff is linear in the intensity, its shot-to-shot variance transduces the variance of the driver's
# photon number $N$. Relative to a coherent driver of the same mean,
#
# $$R = \frac{{\rm Var}(E_{\rm cut})}{{\rm Var}(E_{\rm cut})_{\rm coh}} = F = \frac{{\rm Var}(N)}{\langle N\rangle},$$
#
# the driver's Fano factor: 1 for coherent light, $1 + \bar n$ for thermal light, $2 + 2\bar n/M$ for $M$-mode BSV
# (${\rm Var}\,N = 2\bar n^2/M + 2\bar n$) and, for a bright amplitude-squeezed driver, $e^{-2r} < 1$, which has no
# positive $P$ function; at a finite photon number the squeezed driver has
# $F = e^{-2r}(1 - \sinh^2 r/\bar n) + 2\sinh^2 r\cosh^2 r/\bar n$ (`qhhg.driver_fano`). A ratio below one, below the
# standard quantum limit (SQL) that coherent light sets, certifies a nonclassical driver. The coherent reference follows
# from the mean photon number, so no separate shot-noise calibration is needed. The ratio $e^{-2r}$ of a displaced
# squeezed driver and its self-calibration are the result of Khurelbaatar, Sang and Litvinyuk (arXiv:2605.21925,
# preprint), who compare quadrature variances; reading the ratio as a Fano factor, with the thermal and BSV values, is
# this library's generalization.
#
# `qhhg.sub_sql_witness` samples the cutoff over the driver's law, with the cutoff slope taken over the range the
# driver explores. The knee moves in steps of the discrete spectrum, about 11 % of the intensity here (two harmonic
# orders at 18.3 orders per unit), so it cannot resolve the fluctuations of a driver narrower than one step. A bright
# coherent or amplitude-squeezed driver, whose relative spread (two standard deviations) is $2/\sqrt{\bar n}$ or less,
# is reported unresolved (`knee_resolved` False, with the reason): its ratio is then the Fano factor of the driver, an
# input of the calculation (`ratio_source`), and the witness returns no significance for it. Thermal light spans many
# steps: its ratio is measured on the sampled cutoffs (their variance over the coherent reference, plus one for the
# shot noise a classical ensemble does not carry). It comes out at 0.88 of the driver's Fano factor: the cutoff
# follows the intensity linearly, and the 16 stratified nodes underweight the tail of the thermal law. Single-mode BSV
# does not respond linearly: its brightest node lies at 4.6 times the mean intensity, where the plateau end approaches
# the top of the computed range and the knee detector fails, and the sampled ratio is a third of the Fano factor.

# %%
from ultrafastq.drivers.sources import AmplitudeSqueezedDriver, BSVDriver, CoherentDriver, ThermalDriver
from ultrafastq.qhhg import cutoff_variance, driver_fano, fano_reference, shots_to_certify_sub_sql, sub_sql_witness

nbar = 1e6
witness = {}
print(f"{'driver':24s} {'Fano F':>9s} {'R':>9s} {'sub-SQL':>8s} {'resolved':>9s} {'linear response':>16s}  R from")
for label, drv in (("coherent", CoherentDriver()), ("amplitude squeezed r=0.5", AmplitudeSqueezedDriver(r=0.5)),
                   ("thermal", ThermalDriver()), ("BSV, M = 1", BSVDriver(n_modes=1))):
    w = sub_sql_witness(drv, jet, E0, omega, n_photons=nbar, n_samples=16, **pulse)
    witness[label] = w
    print(f"{label:24s} {driver_fano(drv, nbar)['fano']:9.4g} {w['ratio']:9.4g} {str(w['sub_sql']):>8s} "
          f"{str(w['knee_resolved']):>9s} {str(w['linear_response_valid']):>16s}  {w['ratio_source']}")
for label in ("coherent", "thermal", "BSV, M = 1"):
    print(f"  {label}: {witness[label]['linear_response_reason']}")
cv_bsv = cutoff_variance(BSVDriver(n_modes=1), jet, E0, omega, n_photons=nbar, n_samples=16, **pulse)
u_top = cv_bsv["nodes"][-1] ** 2 / E0**2
print(f"  brightest BSV node: I = {u_top:.2f} times the mean, knee H{cv_bsv['knees'][-1]:.1f}, law "
      f"H{(Ip_ar + 3.17 * u_top * E0**2 / (4 * omega**2)) / omega:.1f}, computed range up to H{pulse['pts_per_cycle'] / 2:.0f}")
ref = fano_reference("amplitude_squeezed", n_photons=nbar, squeezing=0.5)
shots = shots_to_certify_sub_sql(witness["amplitude squeezed r=0.5"]["ratio"], confidence=0.95)
print(f"\nclosed form for the squeezed driver: {ref['ratio']:.4f} (e^(-2r) = {np.exp(-1.0):.4f} for a bright driver)")
print(f"shots to place R below one at 95 % confidence: {shots.value:.0f} (band {shots.band[0]:.0f}-{shots.band[1]:.0f}); "
      f"normal approximation {shots.extra['normal_approximation']:.1f}")

# %% [markdown]
# The shot budget as its result view: 14 repetitions place the squeezed driver's ratio below one at 95 %
# confidence, with the band up to four times that. The budget comes from the chi-square law of a variance estimate;
# its normal approximation would give 3.6 repetitions, a number of shots at which the approximation does not hold.
# The badge reads "? no validity statement": `shots_to_certify_sub_sql` states none, and its scope note says the band
# is not an uncertainty.

# %%
viz.draw(shots)

# %% [markdown]
# ## 5. The photon-statistics force
#
# In the trajectory picture, an electron born at a phase $\varphi_b$ past the field crest and driven by a field of
# amplitude $E_0(1 + \epsilon)$ follows the same trajectory scaled by $1 + \epsilon$, so it returns at the same time
# with a kinetic energy scaled by $(1+\epsilon)^2$. `qhhg.photon_statistics_force` propagates the trajectories at
# $E_0$ and $E_0 \pm \delta E$ and returns the spread of the return energies in units of $U_p(E_0)$, which is therefore
# exactly $4k\epsilon$ with $k$ the return energy in units of $U_p$ at that birth phase. The default birth phase,
# 0.3 rad, is the trajectory of the cutoff ($k = 3.17$). The field uncertainty of a coherent state with $\bar n$
# photons is $\epsilon = 1/(2\sqrt{\bar n})$, negligible for a bright pulse; for single-mode BSV the field amplitude
# spreads by about 60 % of its root-mean-square value.

# %%
from ultrafastq.qhhg import photon_statistics_force
from ultrafastq.semiclassical.sfa import classical_trajectories, ponderomotive_energy

Up = ponderomotive_energy(E0, omega)
traj = classical_trajectories(E0, omega, n_phases=2000)
k = float(np.interp(0.3, traj["phase"], traj["return_energy"] / Up))
amp = np.abs(np.random.default_rng(1).standard_normal(400_000))       # |z|: the BSV field amplitude, sqrt of chi^2_1
eps_bsv = amp.std() / np.sqrt(np.mean(amp**2))
eps_coh = 1.0 / (2.0 * np.sqrt(2e12))
print(f"return energy at birth phase 0.3 rad: k = {k:.4f} U_p (maximum over phases {traj['max_return_energy'] / Up:.4f})")
print(f"relative field spread: coherent with 2e12 photons {eps_coh:.1e}, single-mode BSV {eps_bsv:.3f}")

eps = np.array([0.0, 0.02, 0.1, 0.3, 0.6])
spread = np.array([photon_statistics_force(E0, omega, delta_E=e * E0)["return_energy_spread_up"] for e in eps])
for e, s in zip(eps, spread):
    print(f"eps = {e:4.2f}: return-energy spread {s:7.4f} U_p   (4 k eps = {4 * k * e:7.4f})")

r = photon_statistics_force(E0, omega, delta_E=eps_bsv * E0)

# %% [markdown]
# The return energies of the 2000 birth phases as their result view: their maximum, 1.046 a.u. or $3.17\,U_p$ near
# 0.3 rad, is the $k$ of the cutoff trajectory. The badge reads "? no validity statement", since
# `classical_trajectories` states none.

# %%
viz.draw(traj)

# %% [markdown]
# The force on the cutoff trajectory at the BSV field spread, $\delta E/E_0 = 0.60$, as its result view: the
# excursions at $E_0$ and $E_0 \pm \delta E$, which return together, with the spread of their return energies,
# $4k\epsilon$ in units of $U_p$. Its badge reads "? no validity statement", as `photon_statistics_force` states
# none.

# %%
viz.draw(r)

# %% [markdown]
# ## 6. Superbunching of an order-$p$ process
#
# A process whose yield grows as $I^p$ (a perturbative harmonic, multiphoton ionization) is enhanced at equal mean
# intensity by $\langle I^p\rangle/\langle I\rangle^p$, the $p$-th order correlation of the driver: $p!$ for thermal
# light and $(2p-1)!!$ for single-mode BSV, 15 at $p = 3$ and 945 at $p = 5$. Averaging multiplies the yield but leaves
# the power-law exponent unchanged, so a mean-intensity scan with BSV measures the medium's own exponent (the analysis
# of Rasputnyi et al. 2024, done there for solids). `qhhg.bsv_husimi_average` computes the average by quadrature over
# the field amplitude.

# %%
from ultrafastq.qhhg import bsv_husimi_average, effective_exponent, superbunching, thermal_bunching

print(f"{'p':>2s} {'thermal p!':>11s} {'BSV (2p-1)!!':>13s} {'BSV, quadrature':>16s}")
quad = {}
for p in (1, 2, 3, 4, 5):
    quad[p] = bsv_husimi_average(lambda i, p=p: i**p, 1.0)
    print(f"{p:2d} {thermal_bunching(p):11.0f} {superbunching(p):13.0f} {quad[p]:16.4f}")
p_fit = effective_exponent(5.0, driver="bsv")
print(f"exponent fitted to the BSV-averaged yields of an I^5 process: {p_fit:.4f}")

# %% [markdown]
# ## Checks
#
# The tail quantiles against the gamma law; the capped cutoff against the law at $\min(I^*, I_{\rm sat})$; the
# saturation intensity against the survival it is defined by; the measured slope of the plateau end against
# $3.17\,U_p/\omega$, and the two-point form above it; the witness ratios against the Fano factors, with the resolution
# and linear-response flags; the force against
# $4k\epsilon$; and the superbunching numbers against $(2p-1)!!$.

# %%
E_sat_cut = cutoff_energy(Ip_ar, E_sat, omega) / omega
for M in modes:
    e = est[M]
    assert abs(e["I_star_over_mean"] / gamma.ppf(0.98, a=M / 2, scale=2.0 / M) - 1) < 2e-3
    I_eff = min(e["I_star_over_mean"], E_sat**2 / E0**2)
    assert abs(e["quantum_cutoff_order"] - cutoff_energy(Ip_ar, np.sqrt(I_eff) * E0, omega) / omega) < 1e-6
assert est[1]["saturated"] and est[2]["saturated"] and not any(est[M]["saturated"] for M in modes[2:])
assert abs(surv["ionization_fraction"] - 0.9) < 1e-3
assert abs(s_fit / law_slope - 1) < 0.02 and sl["within_bound"] and 0 < s_err < 0.05 * s_fit
assert two["slope_orders_per_relative_intensity"] > 1.1 * law_slope and not two["within_bound"]
assert witness["coherent"]["ratio"] == 1.0 and not witness["coherent"]["sub_sql"]
assert abs(witness["amplitude squeezed r=0.5"]["ratio"] - np.exp(-1.0)) < 1e-5 and witness["amplitude squeezed r=0.5"]["sub_sql"]
assert witness["thermal"]["ratio_source"] == "sampled cutoffs" and 0.75 < witness["thermal"]["ratio"] / (1 + nbar) < 1.1
assert witness["BSV, M = 1"]["ratio_source"] == "sampled cutoffs" and witness["BSV, M = 1"]["ratio"] < 0.5 * (2 + 2 * nbar)
for label in ("coherent", "amplitude squeezed r=0.5"):
    assert not witness[label]["knee_resolved"] and not witness[label]["linear_response_valid"]
    assert witness[label]["ratio_source"].endswith("(input)") and witness[label]["significance"] is None
assert shots.value == 14 and abs(shots.extra["normal_approximation"] - 3.6) < 0.05
assert "cannot resolve" in witness["coherent"]["linear_response_reason"]
assert witness["thermal"]["knee_resolved"] and witness["thermal"]["linear_response_valid"]
assert witness["BSV, M = 1"]["knee_resolved"] and not witness["BSV, M = 1"]["linear_response_valid"]
assert cv_bsv["knees"][-1] < 0.5 * (Ip_ar + 3.17 * u_top * E0**2 / (4 * omega**2)) / omega
assert abs(k - 3.17) < 0.01 and spread[0] == 0.0
assert np.allclose(spread[1:], 4 * k * eps[1:], rtol=5e-3)
assert abs(eps_bsv - np.sqrt(1 - 2 / np.pi) / 1.0) < 5e-3
for p in quad:
    assert abs(superbunching(p) - np.prod(np.arange(2 * p - 1, 0, -2))) < 1e-9 * superbunching(p)
    assert abs(quad[p] / superbunching(p) - 1) < 1e-6
assert abs(p_fit - 5.0) < 1e-6
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The BSV tail reaches cutoffs far above that of the mean intensity, but shots beyond $I_{\rm sat}$ saturate:
#   for argon at $1.5\times10^{14}$ W/cm² single-mode BSV is capped at the law of $I_{\rm sat}$.
# - The plateau end moves at the rate $3.17\,U_p/\omega$ of the law; `cutoff_slope` measures it by a least-squares fit
#   over $\pm 20$ %, with its standard error, because the knee is a staircase in the intensity.
# - The cutoff variance reads the driver's Fano factor against a self-calibrated coherent reference (preprint model);
#   it is meaningful only where the cutoff responds linearly, which the witness tests, and the knee of a discrete
#   spectrum cannot resolve the fluctuations of a bright coherent or squeezed driver.
# - The photon-statistics force scales the return energy as $(1+\epsilon)^2$; BSV's 60 % field spread moves the
#   cutoff trajectory by several $U_p$.
# - Next: the quantum state of the harmonics in the displacement picture
#   ([2.3](03_displacement_and_conditioning.ipynb)). The single-shot electron side of the
#   same physics is in [chapter 6](../06_strong_field_quantum_optics/README.md).
