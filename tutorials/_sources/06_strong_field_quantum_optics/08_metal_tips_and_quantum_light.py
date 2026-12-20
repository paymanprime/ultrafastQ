# %% [markdown]
# Electrons leave a metal surface under a strong laser field the way they leave an atom: by absorbing several photons
# at weak fields, by tunnelling through the surface barrier at strong ones, and in between by both. At the apex of a
# needle tip the field is enhanced several times, so a modest pulse reaches the strong-field regime and the electrons
# can be counted one shot at a time. Driven by bright squeezed vacuum (BSV), the tip shows what a quantum driver does
# to electrons: extreme multi-electron events (Heimerl et al., Nat. Phys. 20, 945 (2024)) and a strong-field plateau
# that appears only when the shots are post-selected by their photon number (Heimerl et al., Nat. Phys. 21, 1899
# (2025)).
#
# **You will learn**
# - the surface-emission model of Yalunin, Gulde and Ropers (PRB 84, 195426 (2011)) and its multiphoton and tunnelling
#   limits;
# - how the library turns a first-principles yield curve into the electron-number statistics of a tip under BSV, and
#   why the answer depends on where on that curve the tip operates;
# - how post-selection on the driver's photon number restores a sharp plateau edge.
#
# Library modules used: `ultrafastq.strong_field.metal_emission`, `ultrafastq.strong_field.tip_statistics`,
# `ultrafastq.questions` (`electron_number_statistics`), `ultrafastq.applications.nanotip`,
# `ultrafastq.expdata.nanotip_bsv_emission`, `ultrafastq.viz`.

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
# The experiment of section 3 as a setup: single-mode BSV at 1600 nm, $2\times10^{11}$ W/cm² and 4 cycles (the run
# values that section passes) on a tungsten tip, `NanotipMedium(4.5, enhancement=10.0)`, whose electrons an electron
# spectrometer counts shot by shot. Sections 1 and 2 model the tip's emission itself.

# %%
from ultrafastq.applications import NanotipMedium
from ultrafastq.drivers import BSVDriver
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

viz.setup(BSVDriver(1), NanotipMedium(4.5, enhancement=10.0), ElectronSpectrometer(),
          run={"E0": intensity_wcm2_to_E0_au(2e11), "omega": wavelength_nm_to_omega_au(1600.0), "n_cycles": 4})

# %% [markdown]
# ## 1. Photoemission from a metal surface
#
# The model: free electrons of Fermi energy $E_F$ behind a potential step of height $E_F + W$ ($W$ the work function),
# a local field $F\cos\omega t$ normal to the surface, no image potential. An electron of normal momentum $k$ escapes
# through the open $n$-photon channels; `channel_probabilities` returns the probability $w_n(k)$ of each, with the
# surface reflection of the outgoing wave (YGR Eqs. 22-24), and `transmission_probability` their sum. A surface with
# $W = 5.5$ eV and $E_F = 4.5$ eV at 800 nm needs $N = 4$ photons. In the field units of the experiments, 1 V/nm is
# $1.94\times10^{-3}$ a.u.

# %%
from ultrafastq.strong_field.metal_emission import channel_probabilities, keldysh_gamma

ev, vnm = 1 / 27.211386, 1 / 514.22067
W, EF, omega = 5.5 * ev, 4.5 * ev, 0.057
kF = np.sqrt(2 * EF)
fig, ax = plt.subplots()
for Fv, c in ((1.0, "C0"), (20.0, "C1"), (60.0, "C3")):
    ch = channel_probabilities(kF, Fv * vnm, omega, W, EF, n_extra=60)
    ax.semilogy(ch["n"], ch["w"] / ch["w"].max(), "o-", ms=3, color=c,
                label=f"{Fv:g} V/nm ($\\gamma$ = {keldysh_gamma(Fv * vnm, omega, W):.2f})")
    print(f"{Fv:5.1f} V/nm: lowest open channel N = {ch['N']}, most probable n = {ch['n'][np.argmax(ch['w'])]}, "
          f"total probability {ch['w'].sum():.3e}")
ax.set(ylim=(1e-8, 2), xlabel="photons absorbed n", ylabel="$w_n(k_F)$ / max",
       title="above-threshold channels of a Fermi-level electron")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# At weak fields the lowest channel carries almost everything. At strong fields (Keldysh parameter
# $\gamma = \sqrt{W/2U_p}$ below one) the threshold itself moves up with $U_p$ ($N = 22$ at 60 V/nm) and the
# probability spreads over many channels above it. The two limits are consequences of the formula, not inputs:
# the multiphoton power law $w \propto F^{2N}$ (an intensity exponent of $N = 4$) and, at strong fields, the
# cycle-averaged WKB tunnelling probability of YGR's Eq. 42 (`tunneling_limit_probability`). With surface reflection
# the effective nonlinearity rises with the field (YGR Sec. VII E).

# %%
from ultrafastq.strong_field.metal_emission import transmission_probability, tunneling_limit_probability


def intensity_exponent(Fv, reflection):
    a = transmission_probability(kF, Fv * vnm, omega, W, EF, reflection=reflection)
    b = transmission_probability(kF, 1.2 * Fv * vnm, omega, W, EF, reflection=reflection)
    return np.log(b / a) / np.log(1.2) / 2


expo_free = [intensity_exponent(F, False) for F in (0.5, 1.0, 2.0)]
expo_refl = [intensity_exponent(F, True) for F in (0.5, 4.0)]
print(f"intensity exponent without reflection at 0.5, 1, 2 V/nm: {np.round(expo_free, 3)}")
print(f"with reflection at 0.5 and 4 V/nm: {np.round(expo_refl, 3)}")
ratio_tl = {}
for Fv in (40.0, 60.0, 90.0):
    F = Fv * vnm
    ratio_tl[Fv] = transmission_probability(kF, F, omega, W, EF, reflection=False, n_extra=200) / tunneling_limit_probability(kF, F, W, EF)
    print(f"{Fv:4.0f} V/nm (gamma {keldysh_gamma(F, omega, W):.2f}): channel sum / tunnelling limit = {ratio_tl[Fv]:.3f}")

# %%
Fs = np.geomspace(0.3, 90.0, 36)
w_sum = np.array([transmission_probability(kF, F * vnm, omega, W, EF, reflection=False, n_extra=40 + int(2.5 * F)) for F in Fs])
w_tl = np.array([tunneling_limit_probability(kF, F * vnm, W, EF) for F in Fs])
fig, ax = plt.subplots()
ax.loglog(Fs, w_sum, "k-", label="channel sum (YGR Eq. 19)")
ax.loglog(Fs, w_sum[0] * (Fs / Fs[0]) ** 8, "C0--", label="multiphoton $F^{8}$")
ax.loglog(Fs[Fs > 5], w_tl[Fs > 5], "C3--", label="tunnelling limit (Eq. 42)")
ax.set(ylim=(w_sum[0] / 10, 10 * w_sum.max()), xlabel="local field (V/nm)", ylabel="transmission probability w($k_F$)",
       title="W = 5.5 eV, $E_F$ = 4.5 eV, 800 nm")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. Electron statistics of a tungsten tip under BSV
#
# Under $M$-mode BSV the shot intensity $u$ (in units of the mean) follows a gamma law of shape $M/2$, the local peak
# field is $F_{\rm op}\sqrt u$, and the electron number of a shot is Poissonian with the mean $\lambda(u)$ set by the
# pulse yield $Y(F) = \int J(F e(t))\,dt$ of the emission current $J$ (`tip_statistics`). In the multiphoton limit
# $J \propto F^{2N}$ this reduces to the gamma-mixed Poisson law of the Heimerl 2024 analysis
# (`expdata.nanotip_bsv_emission.electron_distribution`), with $g^{(2)} = \Gamma(a + 2N)\Gamma(a)/\Gamma(a + N)^2$,
# $a = M/2$. The library's own check, with a pure $F^8$ current:

# %%
from scipy.special import gammaln

from ultrafastq.expdata.nanotip_bsv_emission import electron_distribution
from ultrafastq.strong_field import tip_statistics

N, mean_e = 4, 0.27
Fg = np.geomspace(0.3, 40.0, 48) * vnm
power_law = {"F": Fg, "J": (Fg / Fg[0]) ** (2 * N), "omega": 0.0285, "W": 4.5 * ev, "EF": 9.0 * ev}
st_pl = tip_statistics.electron_statistics(power_law, 3.0 * vnm, mean_e, 1.0, n_max=200)
ref = electron_distribution(mean_e, order=N, n_modes=1, n_max=200)
g2_closed = float(np.exp(gammaln(0.5 + 2 * N) + gammaln(0.5) - 2 * gammaln(0.5 + N)))
rel_pl = float(np.max(np.abs(st_pl["pmf"][:66] / ref[:66] - 1)[ref[:66] > 1e-8]))
print(f"F^8 current: g2 = {st_pl['g2']:.3f} (closed form {g2_closed:.3f}), Fano {st_pl['fano']:.2f}, "
      f"P(N >= 30) = {st_pl['tail'][30]:.3e}; distribution against the gamma-mixed Poisson law: {rel_pl:.1e}")

# %% [markdown]
# A real tip is not a power law. The question `electron_number_statistics` (the photoelectron direction of the question
# layer) takes a tip in the first-principles model (`TargetSpec("tip", ..., "metal_emission", ...)`: work function,
# Fermi energy, local peak field at the mean intensity, spectral bandwidth) and uses the library's stored yield curves
# of tungsten at 1600 nm (YGR currents with surface reflection, averaged over a 9 % bandwidth, as for a 25 fs pulse).
# Its answer is the electron $g^{(2)}$, with the Fano factor, the tail probabilities, the effective order of the yield
# at the mean,
# model ranges (Fermi energy 9 against 11 eV, bandwidth against a single frequency) and a validity diagnostic: the
# share of the yield from shots beyond the top of the stored curve, which would be extrapolated.

# %%
from ultrafastq.questions import ask
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec


def tip_scenario(local_field_vnm):
    return Scenario(DriverSpec("bsv", 1e11, wavelength_nm=1600.0, n_cycles=5.0, params={"n_modes": 1}),
                    TargetSpec("tip", "tungsten", "metal_emission",
                               {"work_function_ev": 4.5, "fermi_energy_ev": 9.0, "local_field_vnm": local_field_vnm,
                                "rel_bandwidth_fwhm": 0.09}), None, None, {})


answers = {}
for Fv in (1.75, 3.34, 5.84, 10.1):
    answers[Fv] = ask("electron_number_statistics", tip_scenario(Fv), mean_electrons=mean_e, certify=(Fv == 1.75))
    a = answers[Fv]
    share = a.validity.diagnostics["yield from shots inside the curve"]
    print(f"{Fv:5.2f} V/nm: g2 = {a.value:7.1f}, Fano {a.extra['fano_emitted']:6.1f}, effective order at the mean "
          f"{a.extra['effective_order_at_mean']:.2f}, P(N >= 30) = {a.extra['tail_probabilities'][30]:.1e}, "
          f"yield beyond the curve {share[0]:.3f}, validity {a.validity.verdict}")
c0 = answers[1.75].certificates[0]
print(f"\ncertificate at 1.75 V/nm: {c0.parameter} {list(c0.schedule)} -> {[round(x, 2) for x in c0.observable]}, "
      f"tolerance {c0.tolerance:.2g}, converged {c0.converged}")
print("summary:", answers[1.75].summary())

# %% [markdown]
# The tip scenario of the question at 1.75 V/nm as `Scenario.draw()` draws it from its plain data: single-mode BSV
# at 1600 nm and 5 cycles on the tungsten tip of the first-principles model, with its work function, Fermi energy,
# local field and bandwidth; the scenario states no detector.

# %%
tip_scenario(1.75).draw()

# %% [markdown]
# The answer at 1.75 V/nm as the `electron_counting` view draws it from the same scenario: the distribution of the
# electron number for a mean of 0.27 electrons under single-mode BSV, on tungsten's stored first-principles $J(F)$
# averaged over the scenario's 9 % bandwidth, against the Poisson law of a coherent drive. Its $g^{(2)}$ = 510.5,
# Fano factor 139, $P(N \ge 30)$ = 1.7 × 10⁻³ and effective order 5.86 at the mean field are the question's.

# %%
viz.mechanism(tip_scenario(1.75), "electron_counting", mean_electrons=mean_e)

# %% [markdown]
# The same mean of 0.27 electrons gives $g^{(2)}$ from about 20 to 500 depending on the local field, and the model
# ranges in the summary (Fermi energy 11 instead of 9 eV, a single frequency instead of the 9 % bandwidth) move it by a
# few hundred at 1.75 V/nm: the yield curve of
# a metal is not a single power law (channel closings make its local order oscillate), and the BSV tail samples it far
# above the operating point. An effective order measured with a coherent driver therefore does not fix the operating
# point: for tungsten at 1600 nm the effective order of the yield equals 4 at a dozen different local fields (record
# `tip_emission`). At 10 V/nm a little over 1 % of the yield would come from shots beyond the stored curve, and the
# answer is downgraded to *marginal*. One more limit, from the validation suite: at every operating point where the
# effective order is 4, this first-principles tip overpredicts the measured probability of 30 or more electrons of
# Heimerl 2024 by 1.5 to 2.6 times; its documented validity excludes that far tail, so the numbers above are the
# model's, not a fit to the data.
#
# ## 3. Post-selection restores the plateau (Heimerl et al. 2025)
#
# `applications.nanotip.NanotipMedium` is a deliberately simple tip: the work function as binding energy, a field
# enhancement, the shape of the direct electrons from the SFA amplitude at the local field (normalized to unit
# integral) and a rescattering plateau that ends at $10.007\,U_p + 0.538\,W$ (built in, from the cutoff law), times
# the tunnelling rate at the local field, which counts the emission of a shot once. The tunnelling weight applies
# below the barrier-suppression field $W^2/4$ (3.5 V/nm for tungsten); the local field here, 12.3 V/nm at the mean, is
# 3.5 times larger, where the weight is the formula's extrapolation. It is a model of the
# ensemble logic, not of the emission itself. A coherent shot has a sharp plateau edge; the BSV shot average
# superposes plateaus of very different cutoffs and smears the edge; post-selecting the shots by the driver's photon
# number $N/\langle N\rangle$ (`postselected_spectra`) restores an edge whose position grows with the selected photon
# number.

# %%
from ultrafastq.applications import NanotipMedium, edge_sharpness, postselected_spectra, spectrum_cutoff_energy
from ultrafastq.drivers import BSVDriver
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

w16 = wavelength_nm_to_omega_au(1600.0)
tip = NanotipMedium(4.5, enhancement=10.0)
E0 = intensity_wcm2_to_E0_au(2e11)
en = np.linspace(0.005, 4.0, 400)
coh = tip.spectrum(E0, w16, en, n_cycles=4, pts_per_cycle=60)
print(f"coherent shot: local Up = {coh['Up_local'] * 27.211:.2f} eV, cutoff {spectrum_cutoff_energy(en, coh['spectrum']) * 27.211:.1f} eV "
      f"(model edge 10 Up + 0.54 W = {coh['cutoff_classical'] * 27.211:.1f} eV)")
ps = postselected_spectra(BSVDriver(1), tip, E0, w16, en, n_samples=16, n_cycles=4, pts_per_cycle=60)
bins = [b for b in ps["bins"] if b["cutoff_classical"] < 0.9 * en[-1]]      # bins whose edge lies on the energy grid
for b in bins:
    b["cut5"] = spectrum_cutoff_energy(en, b["spectrum"], fraction_of_max=0.05)      # the 5 %-cut-off of the experiment
    print(f"N/<N> in {b['N_over_mean']}: share of shots {b['weight']:.2f}, 5 %-cut-off {b['cut5'] * 27.211:6.1f} eV "
          f"(10 Up + 0.54 W of the selected amplitude: {b['cutoff_classical'] * 27.211:5.1f} eV)")
sharp = {"coherent": edge_sharpness(en, coh["spectrum"]), "shot average": edge_sharpness(en, ps["shot_averaged"]),
         "post-selected (median)": float(np.median([edge_sharpness(en, b["spectrum"]) for b in bins]))}
print("edge sharpness (per eV):", {k: round(v, 2) for k, v in sharp.items()})

# %%
fig, ax = plt.subplots()
ax.semilogy(en * 27.211, coh["spectrum"] / coh["spectrum"].max(), "k-", lw=1, label="coherent shot at the mean")
ax.semilogy(en * 27.211, ps["shot_averaged"] / ps["shot_averaged"].max(), "C7-", lw=2, label="BSV, all shots")
for b, c in zip(bins, ("C0", "C1", "C3")):
    ax.semilogy(en * 27.211, b["spectrum"] / b["spectrum"].max(), color=c, lw=1, label=f"BSV, N/<N> in {b['N_over_mean']}")
ax.set(ylim=(1e-5, 2), xlim=(0, 108), xlabel="electron energy (eV)", ylabel="spectrum (normalized)",
       title="tungsten tip, 1600 nm, single-mode BSV")
ax.legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# ### The cutoff against the pulse energy
#
# Heimerl et al. measure two scalings. The 5 %-cut-off of the shot-averaged spectra (where the count rate has dropped to
# 5 % of each spectrum's maximum) grows sub-linearly with the mean pulse energy, with a fitted exponent of 0.65 ± 0.2;
# the cutoff of the post-selected spectra grows linearly with the selected photon number, as under coherent driving.
# `cutoff_energy_scaling` fits both exponents with that cut-off. The shot average is a tail average: the tunnelling
# weight favours shots well above the mean intensity, so the energy grid must reach its cutoff (here 435 eV) and the
# ensemble needs enough nodes (here 128) to resolve the bright shots. Each row reports whether its cut-off sits at the
# top of the grid and how much of the shot average the brightest node carries there; `valid` is False, with a warning,
# when either would set the exponent.

# %%
from ultrafastq.applications import cutoff_energy_scaling

sc = cutoff_energy_scaling(BSVDriver(1), tip, [E0 * f for f in (0.8, 1.0, 1.25)], w16, np.linspace(0.005, 16.0, 800),
                           n_samples=128, n_cycles=4, pts_per_cycle=60)
for row in sc["rows"]:
    print(f"mean pulse energy x {row['pulse_energy_rel'] / E0**2:.2f}: shot-averaged cut-off {row['cutoff'] * 27.211:6.1f} eV, "
          f"coherent {row['cutoff_coherent'] * 27.211:5.1f} eV; brightest node's share at the cut-off {row['top_node_share']:.2f}")
print(f"exponents: shot-averaged {sc['exponent']:.2f}, coherent {sc['exponent_coherent']:.2f} (valid: {sc['valid']}, "
      f"{sc['valid_coherent']}); measured for the shot average: 0.65 +- 0.2")

# %% [markdown]
# The coherent cutoff follows $10\,U_p \propto$ pulse energy (exponent close to 1), and the shot average grows more
# slowly, as measured. A saddle-point estimate gives the reason: the shot average is dominated by the field $E_*$
# where the tunnelling exponent $-2\kappa^3/3E$ balances the Gaussian field law of single-mode BSV, $E_*^3 =
# \tfrac23\kappa^3\langle E^2\rangle$, so the dominant intensity, and the cutoff with it, grows as
# $\langle I\rangle^{2/3}$. With 128 nodes the fitted exponent still moves by about 0.03 with the node count; the
# record `heimerl2025` of the validation suite uses these settings.
#
# ## Checks
#
# The surface model reaches its two limits (intensity exponent 4 within 0.02 at weak fields without reflection, the
# tunnelling limit within 0.95-1.3 at strong fields) and reflection raises the effective nonlinearity; the tip
# statistics reduce to the gamma-mixed Poisson law for a power-law current; the question's answer is certified in the
# shot quadrature, depends strongly on the operating point and flags the extrapolated case; post-selected edges grow
# with the selected photon number and are sharper than the shot average; the shot-averaged 5 %-cut-off grows
# sub-linearly with the pulse energy (inside the measured 0.65 ± 0.2) and the coherent one close to linearly, with
# every row valid.

# %%
assert max(abs(x - 4) for x in expo_free) < 0.02
assert 4.0 < expo_refl[0] < 4.1 and expo_refl[1] > 4.3
assert all(0.95 < r < 1.3 for r in ratio_tl.values())
assert abs(st_pl["g2"] / g2_closed - 1) < 1e-3 and rel_pl < 1e-3
assert c0.converged and answers[1.75].validity.verdict == "valid"
g2s = [answers[F].value for F in (1.75, 3.34, 5.84, 10.1)]
assert g2s[0] > 10 * g2s[-1] and all(abs(answers[F].extra["mean_electrons"] - mean_e) < 1e-9 for F in answers)
assert answers[10.1].validity.verdict == "marginal" and answers[5.84].validity.verdict == "valid"
cuts = [b["cut5"] for b in bins]
assert len(cuts) >= 3 and all(a < b for a, b in zip(cuts, cuts[1:]))
assert sharp["post-selected (median)"] > 1.3 * sharp["shot average"] and sharp["coherent"] > 1.3 * sharp["shot average"]
assert abs(spectrum_cutoff_energy(en, coh["spectrum"]) / coh["cutoff_classical"] - 1) < 0.1
assert sc["valid"] and sc["valid_coherent"] and abs(sc["exponent"] - 0.65) < 0.2 and 0.85 < sc["exponent_coherent"] < 1.05
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `metal_emission` gives the YGR channel probabilities and current of a metal surface, from the multiphoton power law
#   to the tunnelling limit.
# - `tip_statistics` and the question `electron_number_statistics` turn a yield curve into electron statistics under
#   BSV; the result depends on the operating point, and the answer carries its certificate, model ranges and validity.
# - `applications.nanotip` shows why a plateau appears only under post-selection, and why the shot-averaged cutoff
#   grows sub-linearly with the pulse energy (`cutoff_energy_scaling`, with the paper's 5 %-cut-off).
# - Next: the electron counting and the driver's photon counting as read-outs (6.9). The source of the BSV:
#   [Chapter 1](../01_bright_squeezed_vacuum/README.md).
