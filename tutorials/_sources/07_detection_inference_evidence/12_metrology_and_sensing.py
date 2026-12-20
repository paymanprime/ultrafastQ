# %% [markdown]
# Detection is where quantum light pays off. The precision with which a parameter $\theta$ imprinted on a state can be
# estimated from $M$ repetitions is bounded by the quantum Cramer-Rao bound
# $$\delta\theta \ge \frac{1}{\sqrt{M F_Q}},$$
# where the quantum Fisher information $F_Q$ is a property of the state family alone, and a given measurement reaches
# its own, smaller or equal, classical Fisher information $F$ (notebook 7.1). For a phase on a pure state,
# $F_Q = 4\,\mathrm{Var}(n)$: $4|\alpha|^2$ for a coherent state (the standard quantum limit, $\delta\phi = 1/\sqrt{\bar n}$),
# $2\sinh^2 2r$ for squeezed vacuum, and up to the Heisenberg scaling $1/\bar n$. `ultrafastq.applications` turns these
# bounds into the numbers of concrete experiments and keeps the detector in them: loss and detection efficiency decide
# how much of the advantage survives.
#
# **You will learn**
# - the phase QFI of coherent, squeezed and displaced-squeezed probes and their scaling with the photon number;
# - how much of the QFI a homodyne measurement collects;
# - how detection efficiency caps the gain of squeezed-light sensing, with the Advanced LIGO numbers as an example;
# - twin-beam absorption sensing and the Fisher information per absorbed photon of a dose-limited measurement.
#
# Library modules used: `ultrafastq.applications` (metrology, sensing, quantum imaging, gravitational-wave squeezing, dose
# metrology), `ultrafastq.povm`, `ultrafastq.states`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import povm
from ultrafastq.applications import (cramer_rao_bound, interferometer_phase_sensitivity, optimal_probe_dose_limited,
                                     phase_qfi, phase_qfi_lossy, probe_comparison, scaling_comparison, sensing_advantage,
                                     simulate_twin_beam_currents, transmission_qfi, twin_beam_absorption)
from ultrafastq.applications import gw_squeezing
from ultrafastq.states import GaussianState
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The interferometer of §3 as a setup: a carrier of $|\alpha| = 100$ and squeezed vacuum with $r = 1.15$ (10 dB) in
# the dark port of a Mach-Zehnder interferometer, read out by two photodiodes. The optics are grey, "not modelled":
# `interferometer_phase_sensitivity` is the closed form $\delta\phi = e^{-r}/(|\alpha|\sqrt M)$ of this arrangement
# with ideal optics, and the two states are its only inputs.

# %%
viz.setup((viz.sources.state(GaussianState.coherent(100.0), label="carrier, |α| = 100"),
           viz.sources.state(GaussianState.squeezed_vacuum(1.15), label="squeezed vacuum, r = 1.15")),
          viz.optics.beam_splitter(), [viz.arm(viz.optics.delay_stage(label="φ")), viz.arm()],
          viz.optics.beam_splitter(), [viz.arm(viz.optics.photodiode()), viz.arm(viz.optics.photodiode())])

# %% [markdown]
# ## 1. The phase QFI of Gaussian probes and its scaling
#
# `phase_qfi(alpha, r)` is $4\mathrm{Var}(n)$ of a displaced squeezed state with the displacement along the
# anti-squeezed axis, the optimal orientation: $4(|\alpha|^2e^{2r} + 2\sinh^2 r\cosh^2 r)$. `scaling_comparison` puts a
# fraction of the photons into squeezing and the rest into displacement: the bound then falls as $1/\bar n$, the
# Heisenberg scaling, instead of the standard quantum limit's $1/\sqrt{\bar n}$.

# %%
print(f"coherent |alpha| = 3: F_Q = {phase_qfi(3.0):.1f} (4|alpha|^2 = 36); bound for 100 shots {cramer_rao_bound(phase_qfi(3.0), 100):.4f} rad")
print(f"squeezed vacuum r = 1: F_Q = {phase_qfi(0.0, 1.0):.3f} (2 sinh^2 2r = {2 * np.sinh(2.0)**2:.3f})")
print(f"displaced squeezed, |alpha| = 3, r = 0.5: aligned {phase_qfi(3.0, 0.5):.2f}, misaligned {phase_qfi(3.0, 0.5, aligned=False):.2f}")
n = np.logspace(0, 4, 40)
sc = scaling_comparison(n, squeezed_fraction=0.1)
fig, ax = plt.subplots()
ax.loglog(n, sc["sql"], label=r"standard quantum limit $1/\sqrt{\bar n}$")
ax.loglog(n, sc["squeezed"], label="10 % of the photons squeezed")
ax.loglog(n, sc["heisenberg"], "--", label=r"Heisenberg scaling $1/\bar n$")
slope = np.polyfit(np.log(n[-10:]), np.log(sc["squeezed"][-10:]), 1)[0]
print(f"slope of the squeezed probe's bound at large n: {slope:.3f}")
ax.set(xlabel=r"mean photon number $\bar n$", ylabel=r"$\delta\phi$ per shot (rad)", title="Phase-estimation bounds")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The aligned probe of this section, $|\alpha| = 3$ and $r = 0.5$ with the displacement along the antisqueezed
# quadrature, as the `phase_space` view draws its Wigner function (the vacuum's circle dashed). A phase rotates the
# ellipse about the origin and so moves it along its narrow axis, which is why this orientation has the larger QFI
# (100.6 against 16.0 misaligned).

# %%
viz.mechanism(GaussianState.squeezed_vacuum(0.5, phi=np.pi / 2).displaced(3.0), "phase_space")

# %% [markdown]
# ## 2. How much of the QFI does homodyne detection collect?
#
# For the displaced squeezed probe, homodyne detection of the phase quadrature measures the displacement's rotation with
# the squeezed noise: its Fisher information is $4|\alpha|^2 e^{2r}$, the displacement term of the QFI. The squeezed
# vacuum's own term, $8\sinh^2 r\cosh^2 r$, needs a different measurement (photon counting, for instance). The POVM's
# Fisher information is computed numerically.

# %%
alpha, r = 3.0, 0.5
probe = lambda phi: GaussianState.squeezed_vacuum(r, phi=phi + np.pi / 2).displaced(alpha * np.exp(1j * phi))  # noqa: E731
hom = povm.from_homodyne(np.pi / 2, np.linspace(-10, 10, 4001))
F_hom = hom.fisher(probe, 0.0)
F_Q = phase_qfi(alpha, r)
print(f"homodyne of p: F = {F_hom:.3f}; displacement term 4|alpha|^2 e^(2r) = {4 * alpha**2 * np.exp(2 * r):.3f}; "
      f"QFI {F_Q:.3f} ({100 * F_hom / F_Q:.1f} % collected)")
print(f"coherent probe of the same displacement: F_Q = {phase_qfi(alpha):.1f}: squeezing multiplies the homodyne "
      f"information by e^(2r) = {np.exp(2 * r):.3f}")

# %% [markdown]
# ## 3. Squeezed-light sensing and the detection efficiency
#
# An interferometer read out with a bright beam and squeezed vacuum in its dark port reaches
# $\delta\phi = e^{-r}/|\alpha|$ per shot. With an overall efficiency $\eta$ the detected noise is
# $\eta 10^{-S/10} + 1 - \eta$ of the shot noise for $S$ dB of squeezing (`sensing_advantage`), so the gain saturates at
# $1/(1-\eta)$ however much squeezing the source makes.

# %%
ifo = interferometer_phase_sensitivity(100.0, r=1.15, n_shots=1000)
print(f"|alpha| = 100, r = 1.15, 1000 shots: {ifo['delta_phi']:.3e} rad against the shot-noise limit "
      f"{ifo['shot_noise_limit']:.3e} ({ifo['enhancement_db']:.1f} dB)")
etas = np.linspace(0.3, 1.0, 71)
fig, ax = plt.subplots()
for db in (3.0, 6.0, 10.0, 15.0):
    ax.plot(etas, [sensing_advantage(db, efficiency=e)["snr_gain"] for e in etas], label=f"{db:.0f} dB generated")
ax.plot(etas, 1 / (1 - etas + 1e-9), "k:", label=r"limit $1/(1-\eta)$")
ax.set(xlabel=r"overall detection efficiency $\eta$", ylabel="signal-to-noise gain (power)", ylim=(1, 12),
       title="What survives of the squeezing")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Advanced LIGO's third observing run (Tse et al., Phys. Rev. Lett. 123, 231107 (2019)) is the large-scale example: the
# source generated 7.2 dB, Livingston detected 2.7 dB. `gw_squeezing.report` reads the efficiency of the chain from the
# two levels, the reduction of the shot-noise amplitude, the radiation-pressure noise that frequency-independent
# squeezing raises at low frequency, and the event-rate gain from the measured 14 % range gain (volume $\propto$ range$^3$).

# %%
for det in ("L1", "H1"):
    rep = gw_squeezing.report(det)
    print(f"{det}: detected {rep['detected_squeezing_db']} dB -> chain efficiency {rep['efficiency']:.3f}; shot-noise amplitude "
          f"x{rep['shot_noise_amplitude_factor']:.3f}; radiation-pressure noise x{rep['radiation_pressure_factor']:.2f}; "
          f"range +{100 * rep['range_gain']:.0f} % -> rate +{100 * rep['rate_gain']:.0f} %")

# %% [markdown]
# ## 4. Twin-beam absorption sensing
#
# The two beams of a two-mode squeezed vacuum carry the same photon number, so the difference of their photocurrents
# has no noise from the source: only photons whose twin is lost in detection contribute. With the detection efficiency
# $\eta$ in each beam the noise-reduction factor is
# $$\mathrm{NRF} = \frac{\mathrm{Var}(n_s - n_i)}{\langle n_s\rangle + \langle n_i\rangle} = 1 - \eta$$
# at any gain. With $N$ photons detected per beam, an absorption $\alpha$ of the probe beam shifts the difference by
# $\alpha N$ against a noise $\sqrt{2N\,\mathrm{NRF}}$, so the smallest detectable absorption is
# $\sqrt{2\,\mathrm{NRF}/N}$. The same difference measurement with two coherent beams reaches $\sqrt{2/N}$, and a single
# coherent beam of known mean photon number $1/\sqrt N$: the twin beams beat the first by $1/\sqrt{\mathrm{NRF}}$ at
# any efficiency and the second only for $\eta > 1/2$.

# %%
tbs = {eta: twin_beam_absorption(1.5, detection_efficiency=eta, probe_photons=1e8, absorption=7e-5) for eta in (0.95, 0.8, 0.5, 0.3)}
for eta, tb in tbs.items():
    print(f"eta = {eta}: NRF = {tb['nrf']:.3f}, minimum absorption {tb['alpha_min_quantum']:.2e} against "
          f"{tb['alpha_min_classical']:.2e} for two coherent beams ({tb['improvement']:.2f}x) and "
          f"{tb['alpha_min_single_beam']:.2e} for a single one; 7e-5 detectable: {tb['detectable']}")
ns, ni = simulate_twin_beam_currents(np.sinh(1.5) ** 2, m_modes=1, eta_s=0.8, eta_i=0.8, n_shots=200_000,
                                     rng=np.random.default_rng(12))
nrf_sim = np.var(ns - ni) / (ns.mean() + ni.mean())
print(f"simulated photocurrents at r = 1.5, eta = 0.8: NRF = {nrf_sim:.4f} (1 - eta = 0.2; "
      f"a squeezed quadrature behind the same loss would have 1 - eta + eta e^(-2r) = {0.2 + 0.8 * np.exp(-3.0):.4f})")

# %% [markdown]
# ## 5. Dose-limited metrology: information per absorbed photon
#
# When the sample is fragile, the figure of merit is the Fisher information per photon the sample absorbs. For
# estimating a transmission $\eta$ with one photon per use, a coherent probe gives $F_Q = 1/\eta$ and a single photon
# $F_Q = 1/[\eta(1-\eta)]$: the Fock state wins by $1/(1-\eta)$ at the same dose (`probe_comparison`).

# %%
pc = probe_comparison(0.7, 1.0)
for name in ("coherent", "fock", "squeezed_vacuum"):
    row = pc[name]
    print(f"{name:16s}: F_Q = {row['qfi']:.4f}, absorbed per use {row['absorbed_per_use']:.2f}, "
          f"per absorbed photon {row['fisher_per_absorbed_photon']:.3f}")
print(f"Fock advantage per dose: {pc['fock_advantage_per_dose']:.3f} (1/(1 - eta) = {1 / 0.3:.3f})")

# %% [markdown]
# A phase imprinted on a lossy sample works the same way. `phase_qfi_lossy(N, f, eta, orientation=...)` builds a probe
# of $N$ photons, a fraction $f$ of them in squeezing and the rest in displacement, passes it through the transmission
# $\eta$, and returns the phase QFI. The squeezed axis must be chosen:
# - `"phase"` squeezes the quadrature that the phase moves, the aligned probe of section 1;
# - `"amplitude"` squeezes the other quadrature;
# - `"optimal"` searches the axis and lands on `"phase"`.
#
# Without loss the two orientations give section 1's aligned and misaligned closed forms. Loss removes most of the
# squeezing's gain. `optimal_probe_dose_limited` searches the split for the most information at a given transmission.

# %%
for eta in (1.0, 0.7, 0.3):
    qfis = {o: phase_qfi_lossy(4.0, 0.5, eta, orientation=o) for o in ("phase", "amplitude", "optimal")}
    print(f"N = 4, half squeezed, eta = {eta}: phase {qfis['phase']:.2f}, amplitude {qfis['amplitude']:.2f}, "
          f"optimal {qfis['optimal']:.2f} (coherent probe 4 eta N = {16 * eta:.1f})")
best = {eta: optimal_probe_dose_limited(eta, 4.0) for eta in (0.9, 0.3)}
for eta, row in best.items():
    print(f"eta = {eta}: best squeezed fraction {row['squeeze_fraction']:.2f}, F_Q = {row['qfi']:.2f} "
          f"(coherent {row['coherent_only_qfi']:.2f}, all squeezed {row['all_squeezed_qfi']:.2f})")

# %% [markdown]
# ## Checks
#
# The QFI closed forms, homodyne collecting exactly the displacement term, the efficiency cap of squeezed sensing, the
# LIGO rate from the range, the twin-beam noise-reduction factor $1 - \eta$ at two gains and in simulated photocurrents
# with its two shot-noise references, the transmission QFIs of coherent and Fock probes, the
# lossless phase QFI of both orientations against the closed forms with the optimal axis on the phase one, and the
# best split at least as informative as either end.

# %%
assert abs(phase_qfi(3.0) - 36.0) < 1e-12 and abs(phase_qfi(0.0, 1.0) - 2 * np.sinh(2.0) ** 2) < 1e-9
assert abs(phase_qfi(3.0, 0.5) - 4 * (9 * np.exp(1.0) + 2 * np.sinh(0.5) ** 2 * np.cosh(0.5) ** 2)) < 1e-9
assert abs(cramer_rao_bound(36.0, 100) - 1 / 60) < 1e-12
assert np.allclose(sc["sql"], 1 / np.sqrt(n)) and np.all(sc["squeezed"] < sc["sql"]) and abs(slope + 1) < 0.02
assert abs(F_hom - 4 * alpha**2 * np.exp(2 * r)) < 1e-4 * F_hom and F_hom < F_Q
assert abs(ifo["delta_phi"] - np.exp(-1.15) / (100 * np.sqrt(1000))) < 1e-15
for e in (0.5, 0.9):
    assert sensing_advantage(30.0, efficiency=e)["snr_gain"] < 1 / (1 - e)
rep = gw_squeezing.report("L1")
assert abs(rep["rate_gain"] - (1.14**3 - 1)) < 1e-12 and 0.5 < rep["efficiency"] < 0.65
assert all(abs(twin_beam_absorption(r_tb, detection_efficiency=0.8)["nrf"] - 0.2) < 1e-12 for r_tb in (0.3, 1.5))
assert abs(nrf_sim - 0.2) < 0.005
assert all((tb["alpha_min_quantum"] < tb["alpha_min_single_beam"]) == (eta > 0.5) for eta, tb in tbs.items())
assert all(abs(tb["improvement"] - 1 / np.sqrt(1 - eta)) < 1e-12 for eta, tb in tbs.items())
assert abs(transmission_qfi("coherent", 0.7, 1.0) - 1 / 0.7) < 1e-6 and abs(transmission_qfi("fock", 0.7, 1.0) - 1 / 0.21) < 1e-6
r_half = np.arcsinh(np.sqrt(2.0))                    # N = 4 split evenly: sinh^2 r = |alpha|^2 = 2
assert abs(phase_qfi_lossy(4.0, 0.5, 1.0, orientation="phase") - phase_qfi(np.sqrt(2.0), r_half)) < 1e-6
assert abs(phase_qfi_lossy(4.0, 0.5, 1.0, orientation="amplitude") - phase_qfi(np.sqrt(2.0), r_half, aligned=False)) < 1e-6
assert abs(qfis["optimal"] - qfis["phase"]) < 1e-6 * qfis["phase"] and qfis["phase"] > qfis["amplitude"]
assert all(row["qfi"] >= (1 - 1e-6) * max(row["coherent_only_qfi"], row["all_squeezed_qfi"]) for row in best.values())
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `phase_qfi`, `cramer_rao_bound` and `scaling_comparison` give the quantum limits of phase estimation; a POVM's own
#   Fisher information (homodyne here) says how much of them a real measurement collects.
# - Detection efficiency caps every squeezing advantage at $1/(1-\eta)$; `gw_squeezing.report` reads Advanced LIGO's
#   numbers through the same loss model.
# - Twin beams and Fock probes give sub-shot-noise absorption and transmission estimates, the latter with more
#   information per absorbed photon. The photocurrent difference of twin beams has $\mathrm{NRF} = 1 - \eta$ at any
#   gain and beats a single coherent beam only for $\eta > 1/2$. For a phase on a lossy sample, `phase_qfi_lossy` takes the squeezed axis as an
#   argument, and `optimal_probe_dose_limited` finds the best split between squeezing and displacement.
# - Next: imaging, entangled-photon spectroscopy and quantum key distribution (7.13).
