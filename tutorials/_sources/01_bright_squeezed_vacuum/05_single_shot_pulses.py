# %% [markdown]
# A BSV pulse is not a fixed waveform with a fluctuating amplitude. Each shot is a random superposition of the source's
# temporal Schmidt modes, $E(t) = \sum_k c_k u_k(t)$, with independent random amplitudes $c_k$ of variance $n_k$. With
# one mode the shape is fixed and only the energy fluctuates; with several modes the modes beat against each other and
# the pulse shape, and with it the duration, changes from shot to shot. Kern et al. (Optica 13, 395 (2026)) measured
# this on single femtosecond BSV pulses by spectral interferometry: a mean duration of 27.2 fs with a shot-to-shot
# spread of 5.5 fs, and a global phase that can be retrieved only modulo $\pi$. This notebook reproduces that picture
# with `ultrafastq.bsv_source`, calibrates the source to the measured statistics, and ends with the photon numbers and
# intensities of HHG-grade BSV pulses.
#
# **You will learn**
# - how `single_shot_pulse` builds one shot from the Schmidt occupations, and how its global phase depends on the
#   statistics: uniform for one arm of a twin beam (the default), 0 or $\pi$ for degenerate, single-beam BSV;
# - why one mode gives no duration jitter, a few modes the most, and many modes less again;
# - the preset calibrated to the Kern anchors with the real amplitudes of single-beam BSV, and
#   `calibrate_to_duration_statistics`, which finds **two** sources with the same statistics and tells you that
#   durations alone cannot decide between them;
# - the photons per pulse of HHG-grade sources and the peak intensity they reach at a focus.
#
# Library modules used: `ultrafastq.bsv_source`, `ultrafastq.benchmarks`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp, skew
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The experiment of this notebook as the preset `kern2026` records it: femtosecond BSV from high-gain PDC, its
# Schmidt weights from the library's preset, the mean duration 27.2 fs and the spread 5.5 fs measured by single-shot
# spectral interferometry; the intensity and the wavelength are unstated, and the measurement is no library
# detector.

# %%
from ultrafastq.scenario import Scenario

Scenario.preset("kern2026").draw()

# %% [markdown]
# ## 1. One shot
#
# `single_shot_pulse(n_k, t_char_fs)` draws complex Gaussian amplitudes $c_k$ with $\langle|c_k|^2\rangle = n_k$ on
# Hermite-Gauss temporal modes $u_k(t)$ of characteristic time $t_{\rm char}$, and returns the field, the intensity
# $|E(t)|^2$, the duration (the FWHM-equivalent $2\sqrt{2\ln 2}$ times the RMS width) and the global phase. The
# `kern2026_preset` holds a double-Gaussian source at gain 1.6 with 25 Schmidt modes and $t_{\rm char}$ = 13.36 fs.
# The global phase is reported modulo $\pi$: BSV is invariant under $E \to -E$, so a shot and its sign-flipped twin are
# equally likely and no measurement can tell them apart.
#
# Complex amplitudes are the statistics of one arm of a twin beam, whose global phase is uniform. Kern et al. measured
# single-beam (degenerate) BSV, whose Schmidt amplitudes are real: its global phase is 0 or $\pi$, so that modulo
# $\pi$ it is always 0, and they found the two signs equally often. `statistics="degenerate"` draws real amplitudes, and
# `kern2026_preset("degenerate")` is the source calibrated to the Kern anchors with them (27.20 and 5.47 fs over
# $10^5$ shots). The default preset, fitted to the anchors with 300 shots, gives 27.75 and 6.02 fs over
# $3\times10^5$ shots.

# %%
from ultrafastq.bsv_source import kern2026_preset, single_shot_pulse

preset = kern2026_preset()
print(f"preset: {len(preset['n_k'])} Schmidt modes, participation number M = {preset['m_eff']:.3f}, "
      f"t_char = {preset['t_char_fs']} fs  ({preset['reference']})")
print("occupations n_k:", preset["n_k"][:5].round(4), "...")
rng = np.random.default_rng(7)
shots = [single_shot_pulse(preset["n_k"], preset["t_char_fs"], rng=rng) for _ in range(4)]
for j, shot in enumerate(shots):
    print(f"shot {j + 1}: {shot['duration_fs']:.1f} fs, phase mod pi = {shot['global_phase_mod_pi']:.2f}")
phases = np.array([single_shot_pulse(preset["n_k"], preset["t_char_fs"], rng=rng)["global_phase_mod_pi"]
                   for _ in range(400)])
print(f"global phase of 400 shots: min {phases.min():.3f}, max {phases.max():.3f} (in [0, pi)); "
      f"fraction below pi/2: {np.mean(phases < np.pi / 2):.3f}")
deg = kern2026_preset("degenerate")
signs = np.array([single_shot_pulse(deg["n_k"], deg["t_char_fs"], rng=rng, statistics="degenerate")["global_phase_rad"]
                  for _ in range(400)])
print(f"degenerate BSV, 400 shots: global phases {sorted(set(np.round(signs % (2 * np.pi), 3)))} rad, "
      f"fraction at pi {np.mean(np.isclose(signs % (2 * np.pi), np.pi)):.3f}")

# %% [markdown]
# The four shots of this cell as the single-shot view draws them (the same preset, the same seed): one source,
# durations from 20 to 38 fs (the view numbers them from 0, the cell above from 1). Below them, four waveforms of a
# library BSV driver of 4 equal modes at the view's default field: the stand-in temporal modes that the ensemble
# layer samples. Sampled shots carry no check, so the badge reads "? validity unknown".

# %%
viz.mechanism(name="single_shots", n_shots=4, seed=7, statistics="twin_beam")

# %% [markdown]
# ## 2. Duration jitter comes from mode beating
#
# `single_shot_ensemble` draws many shots and returns the duration statistics. The relative fluctuation
# std/mean depends only on the mode content, not on $t_{\rm char}$. One mode has none: every shot has the same shape.
# A few modes of comparable weight beat strongly. Many modes average out, and the fluctuation falls again. The scan
# varies the phase-matching width of the source at the preset's gain, using the same random numbers at every point
# (common random numbers) so the curve is smooth. From here on the shots carry the real amplitudes of single-beam
# BSV, `statistics="degenerate"`, the law of the measurement.

# %%
from ultrafastq.bsv_source import schmidt_spectrum, single_shot_ensemble

one_mode = single_shot_ensemble(np.array([1.0]), 13.36, n_shots=200, rng=np.random.default_rng(0))
print(f"one mode: mean {one_mode['mean_fs']:.3f} fs, std {one_mode['std_fs']:.1e} fs")
scan = []
for spm in np.geomspace(0.03, 0.97, 9):
    sp = schmidt_spectrum(1.6, pump_sigma=1.0, phasematch_sigma=spm, n_modes=40)
    ens = single_shot_ensemble(sp["n_k"], 1.0, n_shots=400, rng=np.random.default_rng(0), statistics="degenerate")
    scan.append((spm, sp["m_eff"], ens["relative_fluctuation"]))
    print(f"sigma_pm = {spm:.3f}: M = {sp['m_eff']:6.3f}, relative duration fluctuation {ens['relative_fluctuation']:.4f}")
scan = np.array(scan)
target = 5.5 / 27.2

# %% [markdown]
# ## 3. The Kern anchors and the preset
#
# The measured values are in the library's benchmark registry. `kern2026_preset("degenerate")` is fitted to them with
# the real amplitudes of single-beam BSV; a sample of 1000 shots shows how close it is.

# %%
from ultrafastq.benchmarks.datasets import get_benchmark

kern = get_benchmark("kern2026")
anchors = {k: kern.quantities[k]["value"] for k in ("mean_duration_fs", "duration_std_fs", "phase_ambiguity_rad")}
print(f"{kern.paper}\n{kern.reference}, doi:{kern.doi}")
print("anchors:", anchors)
ens_preset = single_shot_ensemble(deg["n_k"], deg["t_char_fs"], n_shots=1000, rng=np.random.default_rng(7),
                                  statistics="degenerate")
se_mean = ens_preset["std_fs"] / np.sqrt(1000)
print(f"preset, 1000 shots: mean {ens_preset['mean_fs']:.2f} +- {se_mean:.2f} fs, std {ens_preset['std_fs']:.2f} fs, "
      f"relative fluctuation {ens_preset['relative_fluctuation']:.3f} (measured {target:.3f})")

# %% [markdown]
# The preset meets the mean and the spread to about 0.5 %, inside the sampling error of 1000 shots.
# `calibrate_to_duration_statistics` does the fit; its `statistics` argument is the amplitude law of the simulated
# shots, by default that of one arm of a twin beam, so the law of the measurement is passed explicitly. The relative
# fluctuation fixes the mode content (the phase-matching width at a given gain) and the mean
# fixes $t_{\rm char}$. Because the relative fluctuation rises and falls with the mode number (section 2), a measured
# value is reached on **two** branches, a few-mode and a many-mode source. The function returns both, flags the
# source as not `identifiable`, and gives each width a one-standard-error interval from a bootstrap over the
# simulated shots. Common random numbers make the fit deterministic. Its precision is that of the simulated sample:
# 600 shots here, 1000 by default. With 600 shots the branches hold 1.11 and 8.1 effective modes; with 16,000 shots
# 1.09 and 7.9, and over seeds 1.08 to 1.11 and 7.7 to 7.9. The amplitude law decides them: twin-beam amplitudes
# would reach the same two numbers near 1.36 and 3.4 modes.

# %%
from ultrafastq.bsv_source import calibrate_to_duration_statistics

cal = calibrate_to_duration_statistics(anchors["mean_duration_fs"], anchors["duration_std_fs"], n_shots=600,
                                       n_boot=40, n_scan=10, statistics="degenerate")
print(f"identifiable from the duration statistics alone: {cal['identifiable']}")
for b in cal["branches"]:
    lo, hi = b["phasematch_sigma_interval"]
    print(f"  sigma_pm = {b['phasematch_sigma']:.4f} [{lo:.4f}, {hi:.4f}]:  Schmidt number {b['schmidt_K']:.2f}, "
          f"M = {b['m_eff']:.3f}, t_char = {b['t_char_fs']:.2f} fs  ->  {b['mean_fs']:.2f} fs +- {b['std_fs']:.2f} fs")

# %% [markdown]
# **Independent check.** Fresh shots (another seed) of each calibrated source reproduce the anchors to within the
# precision of the calibration. The two sources differ in the *shape* of the duration histogram: the few-mode source
# has a long tail of stretched shots (strong skew), the many-mode source an almost symmetric one. A measured histogram,
# which the benchmark record lacks, would decide between them.

# %%
fresh = {}
for b, name in zip(cal["branches"], ("many-mode", "few-mode")):
    ens = single_shot_ensemble(b["n_k"], b["t_char_fs"], n_shots=1500, rng=np.random.default_rng(2024),
                               statistics="degenerate")
    fresh[name] = ens
    print(f"{name:9s} source, 1500 fresh shots: mean {ens['mean_fs']:.2f} +- {ens['std_fs'] / np.sqrt(1500):.2f} fs, "
          f"std {ens['std_fs']:.2f} fs, skewness {skew(ens['durations_fs']):.2f}")
ks = ks_2samp(fresh["many-mode"]["durations_fs"], fresh["few-mode"]["durations_fs"])
print(f"two-sample Kolmogorov-Smirnov test of the two histograms: statistic {ks.statistic:.3f}, p = {ks.pvalue:.1e}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].semilogx(scan[:, 1], scan[:, 2], "o-", label="gain 1.6, 400 shots per point")
axes[0].axhline(target, color="C3", ls="--", label="Kern et al.: 5.5 / 27.2")
for b, name in zip(cal["branches"], ("many-mode", "few-mode")):
    axes[0].plot(b["m_eff"], b["relative_fluctuation"], "s", ms=9, mfc="none", label=f"calibrated, {name}")
axes[0].set(xlabel="participation number M", ylabel="std / mean of the duration", title="mode beating")
axes[0].legend(fontsize=8)
bins = np.linspace(10, 55, 46)
for name, ens in fresh.items():
    axes[1].hist(ens["durations_fs"], bins=bins, histtype="step", lw=1.5, density=True, label=f"{name} source")
axes[1].axvline(anchors["mean_duration_fs"], color="k", ls=":", label="measured mean")
axes[1].set(xlabel="single-shot duration (fs)", ylabel="probability density", title="same mean and std, other shape")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. Photon numbers and intensities of HHG-grade pulses
#
# `photons_per_pulse` sums $\sinh^2 r_k$ over the Schmidt modes. Driving harmonic generation takes $10^{12}$ to
# $10^{13}$ photons per pulse: Rasputnyi et al. (Nat. Phys. 20, 1960 (2024)) report single-mode BSV shots whose
# photon number spans 0 to $2\times10^{13}$. `peak_intensity_from_photons` converts a photon number into the peak
# intensity at a Gaussian focus, $I = N\hbar\omega / [(\pi w_0^2/2)\,T_{\rm eff}]$ with $T_{\rm eff} = 3\tau/8$ for the
# library's $\sin^2$ envelope of full duration $\tau = \mathrm{FWHM}/0.364$; `photons_for_peak_intensity` inverts it.
# For a BSV pulse the photon number is that of the shot, so the mean photon number gives the mean peak intensity.
# The example is a 1600 nm pulse of 30 fs FWHM at a 20 µm waist.

# %%
from ultrafastq.bsv_source import peak_intensity_from_photons, photons_for_peak_intensity, photons_per_pulse

ras = get_benchmark("rasputnyi2024")
print(f"{ras.reference}: photon number of one shot up to {ras.quantities['photon_number_span_max']['value']:.0e}")
for G in (12.0, 14.0, 16.0):
    s = schmidt_spectrum(G, 1.0, 0.25)
    print(f"dominant-mode gain {G:4.1f}: {photons_per_pulse(s['r_k']):.2e} photons per pulse, M = {s['m_eff']:.6f}")
focus = dict(wavelength_nm=1600.0, fwhm_fs=30.0, waist_um=20.0)
for N in (1e11, 1e12, 1e13):
    print(f"N = {N:.0e} photons -> peak intensity {peak_intensity_from_photons(N, **focus):.2e} W/cm^2")
for I in (1e12, 1e14):
    print(f"peak intensity {I:.0e} W/cm^2 needs {photons_for_peak_intensity(I, **focus):.2e} photons")

h_c_eV_nm, e_charge = 1239.84193, 1.602176634e-19
energy_J = 1e13 * h_c_eV_nm / 1600.0 * e_charge
by_hand = energy_J / (np.pi * (20e-4) ** 2 / 2 * 3 * (30e-15 / 0.36397) / 8)
print(f"by hand for 1e13 photons: pulse energy {energy_J * 1e6:.3f} uJ, peak intensity {by_hand:.2e} W/cm^2")

# %% [markdown]
# ## Checks
#
# One mode has a fixed pulse shape; the jitter is largest for a few modes; the preset meets the anchors within
# 0.6 fs, three standard errors of the mean of 1000 shots; the calibration finds two branches, both exact on their own
# shots, and fresh shots reproduce the anchors within the calibration's precision while the histogram shapes differ;
# the phases lie in $[0, \pi)$; and the photon-to-intensity conversion inverts exactly and matches the hand
# calculation.

# %%
assert one_mode["std_fs"] < 1e-9 * one_mode["mean_fs"]
assert scan[:, 2].max() > max(scan[0, 2], scan[-1, 2]) + 0.05 and scan[-1, 2] < 0.06
assert abs(ens_preset["mean_fs"] - 27.2) < 0.6 and abs(ens_preset["std_fs"] - 5.5) < 0.6
assert not cal["identifiable"] and len(cal["branches"]) == 2
many, few = cal["branches"]
assert few["m_eff"] < 1.2 < 6.0 < many["m_eff"]
for b in cal["branches"]:
    assert abs(b["mean_fs"] / 27.2 - 1) < 1e-6 and abs(b["std_fs"] / 5.5 - 1) < 1e-4
for ens in fresh.values():
    assert abs(ens["mean_fs"] / 27.2 - 1) < 0.03 and abs(ens["std_fs"] / 5.5 - 1) < 0.10
assert skew(fresh["few-mode"]["durations_fs"]) > 2 * skew(fresh["many-mode"]["durations_fs"]) and ks.pvalue < 1e-3
assert np.all((phases >= 0) & (phases < np.pi)) and abs(np.mean(phases < np.pi / 2) - 0.5) < 0.1
assert abs(photons_for_peak_intensity(peak_intensity_from_photons(1e13, **focus), **focus) / 1e13 - 1) < 1e-12
assert abs(peak_intensity_from_photons(1e13, **focus) / by_hand - 1) < 1e-6
assert 2.6e12 < photons_per_pulse(schmidt_spectrum(15.0, 1.0, 0.25)["r_k"]) < 2.8e12
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A BSV shot is a random superposition of Schmidt temporal modes; its sign is undetermined (phase mod $\pi$).
# - Duration jitter measures mode beating: zero for one mode, largest for a few, smaller for many.
# - The measured mean and spread of the durations fix a source only up to a two-fold ambiguity; the library returns
#   both solutions and the histogram shape tells them apart.
# - HHG-grade BSV holds $10^{12}$-$10^{13}$ photons per pulse: $6\times10^{11}$-$6\times10^{12}$ W/cm² at a 20 µm,
#   30 fs focus (four times more at 10 µm), the range of harmonics in solids; gas targets at $10^{14}$ W/cm² need
#   a tighter focus or more photons.
# - How such pulses enter a strong-field calculation as a driver: [1.6](06_bsv_driver_phase_space.ipynb); BSV-driven
#   harmonics: [2.2 BSV-driven HHG](../02_quantum_hhg/02_bsv_cutoff_and_force.ipynb).
