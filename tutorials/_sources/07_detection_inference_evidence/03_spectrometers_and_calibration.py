# %% [markdown]
# Strong-field experiments record electrons and XUV photons through spectrometers, and every detector needs an
# absolute calibration before its counts mean photons. This notebook treats the two spectrometers of the library as
# detector models and then calibrates and reconstructs detectors from data:
#
# - the **electron spectrometer** (`povm.electron_spectrometer.ElectronSpectrometer`): detection efficiency, a
#   momentum resolution $\sigma(p) = \sqrt{\sigma_0^2 + (\tfrac12\,\delta E/E\; p)^2}$, an acceptance window and a
#   uniform background;
# - the **XUV spectrometer** (`povm.from_spectrometer`): metal filters, a grating and a CCD, whose product decides the
#   highest harmonic that is *recorded*, which can differ from the highest one *emitted*;
# - **absolute efficiency** from photon pairs (the Klyshko method, which needs no calibrated reference) and from twin-beam
#   noise reduction;
# - **detector tomography**: the POVM of an unknown click detector reconstructed from coherent probes of known mean
#   photon number.
#
# **You will learn**
# - what an analyser does to a delay's photoelectron momenta, in closed form and by sampling;
# - how filters and a finite dynamic range set the recorded cutoff, and how to carry that as an uncertainty;
# - why the naive coincidence ratio is a biased efficiency estimate and what the exact Klyshko estimator does instead;
# - how to reconstruct a detector's POVM, read off its efficiency and dark counts, and design the probe set.
#
# Library modules used: `ultrafastq.povm`, `ultrafastq.applications` (detector calibration), `ultrafastq.expdata`
# (absolute calibration, detector tomography), `ultrafastq.measure`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import povm
from ultrafastq.applications import klyshko_efficiency, nrf_quantum_efficiency, simulate_pair_clicks, simulate_twin_beam_currents
from ultrafastq.capability import UnsupportedCapability
from ultrafastq.expdata import (click_povm_model, cross_check_calibration, nrf_efficiency, probe_matrix,
                                reconstruct_detector, reconstruct_povm, squeezing_efficiency)
from ultrafastq.expdata import klyshko_efficiency as klyshko_ratio
from ultrafastq.measure import ClickDetector
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The electron spectrometer as a detector model
#
# A delay's photoelectrons arrive with a Gaussian momentum distribution (here mean 2.0 a.u., width 0.05 a.u.). The
# analyser keeps 60 % of them, smears each with an absolute resolution of 0.01 a.u. and a relative energy resolution of
# 2 %, accepts momenta in $[1.5, 2.5]$ a.u. and adds on average 20 uniform background counts. The closed-form
# `moments` predicts the detected mean and variance; sampling 400 delays checks them.

# %%
spec = ElectronSpectrometer(efficiency=0.6, resolution=0.01, relative_resolution=0.02, background_per_delay=20.0,
                            window=(1.5, 2.5))
rng = np.random.default_rng(3)
m_true, s_true, n_e = 2.0, 0.05, 2000
pred = spec.moments(m_true, s_true**2, n_e)
detected = [spec.detect(rng.normal(m_true, s_true, n_e), rng) for _ in range(400)]
print(f"true variance {s_true**2:.3e} a.u.^2; resolution adds {pred['resolution_var']:.3e}; "
      f"background fraction {pred['background_fraction']:.3f}")
print(f"detected per delay: {np.mean([d.size for d in detected]):.1f} counts (predicted {pred['n']:.1f})")
print(f"mean of the detected means     {np.mean([d.mean() for d in detected]):.5f}  (closed form {pred['mean']:.5f})")
print(f"mean of the detected variances {np.mean([d.var(ddof=1) for d in detected]):.4e}  (closed form {pred['var']:.4e})")
pg = np.linspace(1.5, 2.5, 201)
Rm = spec.response_matrix(pg)
col = Rm[:, 100] / Rm[:, 100].sum()
print(f"response matrix on {pg.size} momenta: column p = {pg[100]:.2f} a.u. sums to {Rm[:, 100].sum():.3f} (the efficiency), "
      f"rms width {np.sqrt(col @ (pg - pg[100])**2):.4f} a.u. (sigma(p) = {float(spec.sigma(2.0)):.4f})")
print("an analyser with default parameters is ideal:", ElectronSpectrometer().is_ideal)

# %% [markdown]
# The analyser as its card: the efficiency 0.6, the absolute resolution 0.01 a.u., the relative energy resolution
# 0.02, the background of 20 counts per delay and the window [1.5, 2.5] a.u., with its rms resolution $\sigma(p)$
# from 0 to 3 a.u.: 0.0224 a.u. at the 2.0 a.u. of this section's electrons, more than twice the absolute
# resolution.

# %%
viz.draw(spec)

# %%
fig, ax = plt.subplots()
bins = np.linspace(1.5, 2.5, 101)
ax.hist(rng.normal(m_true, s_true, n_e), bins=bins, histtype="step", lw=1.5, label="arriving electrons")
ax.hist(detected[0], bins=bins, histtype="step", lw=1.5, label="detected (one delay)")
ax.set(xlabel="momentum (a.u.)", ylabel="counts per bin", title="What the analyser does to a delay's electrons")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. The XUV spectrometer: the recorded end of a harmonic spectrum
#
# A recorded spectrum is the emitted one times the filter transmission, the grating efficiency and the CCD's quantum
# efficiency. The recorded end is the highest harmonic within the dynamic range (30 dB here) of the brightest
# recorded one. The curves are representative analytic forms with the right edges (aluminium transmits from about 17 eV
# to its L edge at 72.7 eV, zirconium from about 60 to 180 eV); measured curves should replace them for a given
# apparatus. The emitted spectrum is a model plateau of odd harmonics of 800 nm (1.55 eV) up to H45 that falls by 10 dB
# per order pair beyond.

# %%
h = np.linspace(9, 61, 2601)
orders = np.arange(11, 60, 2)
emitted = np.zeros_like(h)
for q in orders:
    amp = 1.0 if q <= 45 else 10 ** (-(q - 45) / 2.0)
    emitted += amp * np.exp(-0.5 * ((h - q) / 0.15) ** 2)
ev = h * 1.5498
responses = {"flat (ideal)": None, "200 nm Al": povm.SpectrometerResponse(filters=(("Al", 200.0),)),
             "200 nm Zr": povm.SpectrometerResponse(filters=(("Zr", 200.0),))}
ends = {}
for name, resp in responses.items():
    rec = povm.from_spectrometer(response=resp, dynamic_range_db=30.0).record(h, emitted)
    ends[name] = rec["end_order"]
    print(f"{name:13s}: recorded end H{rec['end_order']:.0f} ({rec['end_ev']:.1f} eV)")
end_uv = povm.recorded_end_uncertain(h, emitted, response=responses["200 nm Al"])
print(f"with its uncertainty: {end_uv}; ranges {end_uv.budget.ranges()}")

# %% [markdown]
# The aluminium-filtered spectrometer as its card: the POVM `from_spectrometer` returns, with the 30 dB dynamic
# range set here (the default's value, which the card marks), and under it its response, 200 nm of aluminium, the
# grating and the CCD, whose product the inset draws. The response falls by three orders of magnitude between 70 and
# 80 eV at the aluminium L edge, which ends the recorded spectrum at H47 (72.8 eV), where a flat response records up
# to H51.

# %%
viz.draw(povm.from_spectrometer(response=responses["200 nm Al"], dynamic_range_db=30.0))

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
for mat, d in (("Al", 200.0), ("Zr", 200.0)):
    ax1.semilogy(ev, povm.filter_transmission(mat, d, ev), label=f"{d:.0f} nm {mat}")
ax1.semilogy(ev, povm.grating_efficiency(ev), "--", label="grating")
ax1.semilogy(ev, povm.ccd_quantum_efficiency(ev), ":", label="CCD QE")
ax1.set(xlabel="photon energy (eV)", ylabel="transmission / efficiency", ylim=(1e-5, 2), title="Representative responses")
ax1.legend(fontsize=8)
for (name, resp), mk in zip(responses.items(), ("o", "s", "^")):
    rec = povm.from_spectrometer(response=resp, dynamic_range_db=30.0).record(h, emitted)
    peak = np.array([rec["recorded"][np.abs(h - q) < 0.5].max() for q in orders])
    ax2.semilogy(orders, peak / peak.max(), mk + "-", ms=4, lw=1, label=f"{name}: end H{ends[name]:.0f}")
ax2.axhline(1e-3, color="k", ls=":", lw=1, label="30 dB floor")
ax2.set(xlabel="harmonic order", ylabel="recorded peak (normalised)", ylim=(3e-4, 2), title="Recorded harmonics")
ax2.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 3. Absolute efficiency from photon pairs (Klyshko)
#
# A pair source sends one photon to each detector. With click detectors the naive estimate of the signal detector's
# efficiency, coincidences over idler clicks, is biased: dark counts dilute it at low flux, multi-pair events inflate it
# at high flux. `applications.klyshko_efficiency` uses the exact estimator of the no-click probabilities, which for
# Poisson pair statistics is invariant under dark counts and independent of the idler's efficiency, with a bootstrap
# interval. Here $\eta_s = 0.6$, $\eta_i = 0.4$ and both detectors have a dark-click probability of $10^{-3}$.

# %%
rows = []
for n_mean in (0.01, 0.1, 0.5):
    rec = simulate_pair_clicks(n_mean, 0.6, 0.4, dark_s=1e-3, dark_i=1e-3, n_shots=200_000, rng=np.random.default_rng(13))
    k = klyshko_efficiency(rec, dark_i=1e-3, n_boot=200, rng=np.random.default_rng(113))
    rows.append((n_mean, k))
    print(f"mean pairs {n_mean:4.2f}: exact estimator {k['eta_signal']:.4f} +- {k['se']:.4f} "
          f"(95 % CI {k['ci'][0]:.3f}-{k['ci'][1]:.3f}); naive coincidence ratio {k['raw_coincidence_ratio']:.4f}")
print("(at 0.1 pairs per shot the two biases of the naive ratio happen to cancel)")

# %% [markdown]
# With bright twin beams and photocurrents instead of clicks, the noise-reduction factor
# $\mathrm{NRF} = \mathrm{Var}(n_s - n_i)/(\langle n_s\rangle + \langle n_i\rangle) = 1 - \eta$ holds exactly for
# balanced arms. With unbalanced arms the excess noise $(\eta_s - \eta_i)^2\mathrm{Var}(n)$ swamps the estimate; the
# library measures the imbalance and warns instead of returning a number to trust.

# %%
ns, ni = simulate_twin_beam_currents(1e4, m_modes=2, eta_s=0.8, eta_i=0.8, n_shots=20000, rng=np.random.default_rng(9))
bal = nrf_quantum_efficiency(ns, ni, n_boot=200, rng=np.random.default_rng(10))
print(f"balanced arms (0.8, 0.8): NRF = {bal['nrf']:.4f}, eta = {bal['eta']:.4f} +- {bal['se']:.4f}, warning: {bal['warning']}")
ns2, ni2 = simulate_twin_beam_currents(1e4, m_modes=2, eta_s=0.8, eta_i=0.7, n_shots=20000, rng=np.random.default_rng(9))
unbal = nrf_quantum_efficiency(ns2, ni2, n_boot=200, rng=np.random.default_rng(10))
print(f"unbalanced arms (0.8, 0.7): NRF = {unbal['nrf']:.2f}, balanced: {unbal['balanced']}, warning: {unbal['warning']}")

# %% [markdown]
# Three routes to the same efficiency rest on different assumptions. `expdata.cross_check_calibration` compares them
# and lists what they share and where they differ; here a detector of efficiency 0.8 is calibrated by the Klyshko ratio
# (from counts), by the noise-reduction factor and by the measured variance of a source of known squeezing.

# %%
eta_det = 0.8
v_src = 0.5 * np.exp(-2 * 0.5)
routes = (klyshko_ratio(singles_signal=1.0e6, coincidences=8.0e5),
          nrf_efficiency(1 - eta_det, uncertainty=0.002),
          squeezing_efficiency(eta_det * v_src + (1 - eta_det) * 0.5, v_src))
cc = cross_check_calibration(*routes)
print("routes and efficiencies:", {r: round(float(e), 4) for r, e in zip(cc["routes"], cc["efficiencies"])}, "| agree:", cc["agree"])
print("assumptions that differ between the routes:")
for route, assumptions in cc["differing_assumptions"].items():
    print(f"  {route:10s}: {'; '.join(assumptions)}")

# %% [markdown]
# ## 4. Detector tomography: a click detector's POVM from coherent probes
#
# A phase-insensitive detector is diagonal in the photon-number basis: its click element is
# $\Pi_{\rm click} = \sum_n \theta_n |n\rangle\langle n|$ with $\theta_n = P(\text{click} \mid n)$. Coherent probes of known
# mean photon number $|\alpha|^2$ give click frequencies $f(\alpha) = \sum_n P_\alpha(n)\,\theta_n$, a linear inverse
# problem that `expdata.reconstruct_povm` solves with positivity, completeness and a smoothness penalty along $n$
# (weight $\lambda = 10^{-4}$ here, against the shot noise of the frequencies). The "unknown" detector
# is a click detector of efficiency 0.5 with a dark-click probability of 0.02 per gate; `POVM.adjoint` turns its POVM
# into the reconstruction problem for the chosen probes, and each probe is measured with 20 000 shots.

# %%
truth_povm = povm.from_click_detector(ClickDetector(efficiency=0.5, dark_count_prob=0.02), n_detectors=1)
alphas = np.sqrt(np.linspace(0.05, 6.0, 40))
model = truth_povm.adjoint(alphas, n_max=12)
rng = np.random.default_rng(2009)
freq = np.array([rng.multinomial(20000, truth_povm.probability(probe_matrix([a], 40)[0])) / 20000 for a in alphas])
theta, report = reconstruct_detector(model, freq, model=click_povm_model(0.5, 12, dark=0.02), regularization=1e-4)
eta_hat = 1 - theta[0, 1] / theta[0, 0]
print(f"{model.n_probes} probes, Fock cutoff {model.n_max}: fidelity to the true POVM {report.fidelity_to_model:.4f}, "
      f"residual {report.residual:.1e}, probe matrix of rank {report.rank} of {model.n_max + 1} "
      f"(identified {report.identified}), condition number {report.condition_number:.1e}")
print(f"read off the elements: dark-click probability {theta[1, 0]:.4f} (true 0.02), efficiency {eta_hat:.3f} (true 0.5)")

# %% [markdown]
# The reconstruction problem that `POVM.adjoint` built, as `viz.draw` draws it with the true POVM: the 40 probes
# from $|\alpha|^2$ = 0.05 to 6 and the probabilities of no click and of a click that the detector of efficiency 0.5
# and dark-click probability 0.02 gives them, which the measured frequencies sample. The dotted line marks the
# probes whose Poisson tail beyond the cutoff $n = 12$ exceeds $10^{-6}$: the brightest, at $|\alpha|^2 = 6$, misses
# 0.9 % of its distribution, below the 1 % at which `reconstruct_povm` refuses a probe. The badge reads "? no
# validity statement": `POVM.adjoint` states none.

# %%
viz.draw(model, povm=truth_povm)

# %% [markdown]
# The probes must span the photon numbers to be resolved. Each probe gives one equation per element, so the probe
# matrix $P_\alpha(n)$ needs full rank: one row per probe, one column per photon number up to the cutoff
# ($n_{\max} + 1 = 13$ columns here). With fewer independent probes, part of every element is not measured at all.
# Only the smoothness prior fills it in, and the fit to the data stays perfect whatever the truth.
#
# `reconstruct_povm` computes the rank and refuses such a probe set. With `allow_underdetermined=True` it returns the
# prior-filled reconstruction marked `identified=False`. Here the smooth true POVM is filled in well from 5 or 10 probes
# but not from 3. The library cannot know that the truth is smooth, so a small residual is no proof of a good POVM.
# Thirteen or more distinct probe intensities identify the detector. Probes brighter than the Fock cutoff can
# represent are refused as well.

# %%
truth = click_povm_model(0.5, 12, dark=0.02)
a3 = np.sqrt(np.linspace(0.05, 6.0, 3))
try:
    reconstruct_povm(a3, probe_matrix(a3, 12) @ truth.T, 12, model=truth)
    refused_3 = False
except UnsupportedCapability as err:
    refused_3 = True
    print("3 probes refused:", err)
probe_sets = {}
for n_probes in (3, 5, 10, 13, 40):
    a = np.sqrt(np.linspace(0.05, 6.0, n_probes))
    _, rep = reconstruct_povm(a, probe_matrix(a, 12) @ truth.T, 12, model=truth, allow_underdetermined=True)
    probe_sets[n_probes] = rep
    print(f"{n_probes:3d} probes (exact frequencies): rank {rep.rank} of 13, identified {rep.identified}, "
          f"residual {rep.residual:.1e}, fidelity {rep.fidelity_to_model:.4f}")
try:
    reconstruct_povm(np.sqrt(np.linspace(0.05, 20.0, 40)), freq, 12)
except UnsupportedCapability as err:
    print("refused:", err)

# %% [markdown]
# The reconstruction from the 40 probes as `viz.draw` draws its report, with the elements, the true ones and the
# measured frequencies: the diagnostics against their limits (rank 13 of the 13 needed, a condition number of
# $1.3\times10^{8}$ below the refusal at $10^{10}$, 1 − fidelity = 0.0031 below 0.05), the reconstructed elements
# beside the true ones (dashed; largest deviation 0.037), and the 40 measured frequencies on the curves the
# reconstruction predicts.

# %%
viz.draw(report, theta=theta, model=truth, alphas=alphas, frequencies=freq)

# %% [markdown]
# ## Checks
#
# The analyser's sampled moments against the closed form, the recorded end set by the aluminium edge and its range,
# the exact Klyshko estimate within its interval at every flux while the naive ratio misses, the balanced
# noise-reduction efficiency and the refusal of unbalanced arms, the three routes in agreement, the reconstructed
# POVM against the true one, the 3-probe set refused as underdetermined (rank 3 of 13), and 13 or 40 probes identifying
# the detector.

# %%
dm = np.mean([d.mean() for d in detected])
dv = np.mean([d.var(ddof=1) for d in detected])
assert abs(dm - pred["mean"]) < 1e-3 and abs(dv / pred["var"] - 1) < 0.03
assert ends["200 nm Al"] < ends["flat (ideal)"] and 1.5498 * ends["200 nm Al"] < 75.0
assert end_uv.value == ends["200 nm Al"]
for n_mean, k in rows:
    assert k["ci"][0] <= 0.6 <= k["ci"][1] and abs(k["eta_signal"] - 0.6) < 3 * k["se"]
assert abs(rows[0][1]["raw_coincidence_ratio"] - 0.6) > 0.05 and abs(rows[2][1]["raw_coincidence_ratio"] - 0.6) > 0.05
assert abs(bal["eta"] - 0.8) < 3 * bal["se"] + 1e-3 and bal["warning"] is None
assert not unbal["balanced"] and unbal["warning"]
assert cc["agree"] and np.allclose(cc["efficiencies"], eta_det, atol=1e-9)
assert report.fidelity_to_model > 0.99 and abs(eta_hat - 0.5) < 0.05 and abs(theta[1, 0] - 0.02) < 0.01
assert report.identified and refused_3 and probe_sets[3].rank == 3 and not probe_sets[3].identified
assert probe_sets[13].identified and probe_sets[40].identified and probe_sets[40].fidelity_to_model > 0.999
assert probe_sets[3].fidelity_to_model < probe_sets[40].fidelity_to_model - 0.01
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `ElectronSpectrometer` passes a delay's electrons through efficiency, resolution, window and background, with
#   closed-form moments and a response matrix; an ideal analyser is the identity, bit for bit.
# - `from_spectrometer` records an emitted harmonic spectrum through filters, grating and CCD; the recorded end can be
#   set by a filter edge rather than by the source, and `recorded_end_uncertain` carries the dynamic range and the
#   resolution as ranges.
# - Absolute efficiencies: the exact Klyshko estimator is unbiased where the coincidence ratio is not; the
#   noise-reduction route needs balanced arms and says when they are not.
# - Detector tomography reconstructs a POVM from coherent probes. The probe set, not the residual, decides whether the
#   result can be trusted. `reconstruct_povm` refuses a set whose probe matrix leaves part of the POVM unmeasured.
# - Next: what a detector's outcome does to the state of a partner mode, heralding (7.4). The electron spectrometer in a
#   squeezing certification: notebook 7.9; KRAKEN and attosecond measurements: [chapter 3](../03_attosecond_quantum_optics/README.md).
