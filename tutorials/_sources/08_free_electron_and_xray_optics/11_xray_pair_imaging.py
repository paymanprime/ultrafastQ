# %% [markdown]
# Goodrich et al. imaged X-ray photon pairs with an area detector (arXiv:2310.13078; journal version in Optica, 2026).
# A 15 keV synchrotron pump ($10^{11}$ photons/s) Bragg-diffracts from diamond (111) at $\theta_B = 11.576°$; detuned by
# $\Delta\theta = 0.022°$, phase matching emits the pairs on rings around the diffracted beam, each photon at an angle
# $\alpha$ set by its energy,
#
# $$E(\alpha) = \frac{E_p}{\alpha^2/a + 1}, \qquad a = 2\Delta\theta\,\sin 2\theta,$$
#
# so the two photons of a pair sit on opposite sides of the Bragg peak with $\alpha_1\alpha_2 = a$, and the pair spectrum
# is the inverted parabola $x(1-x)$ in the energy fraction $x = E/E_p$. A Timepix3 camera (512 x 512 pixels of 55 µm,
# 69.7 cm away, behind a 12.7 mm beamstop) records both photons. After energy-sum and collinearity selections the
# reported rate is 4,145 ± 39 pairs per hour. `xray_qo.xray_spdc_imaging` holds this geometry, and `xray_qo.pair_covariance`
# the entanglement witness such data can certify.
#
# **You will learn**
# - the energy-angle law, its conjugate-pair property and the pair spectrum (two forms of it);
# - the detector acceptance, by quadrature and by Monte Carlo, and the energies where the detector edge and the beamstop
#   cut in;
# - the rate of accidental coincidences of one detector stream, and from which coincidence window on they dominate before
#   the selections;
# - the Schmidt number of a double-Gaussian pair, Reid's bound for its widths, and what pixels, accidentals and counting
#   time do to the product of the widths;
# - the acquisition time of X-ray ghost imaging, with a simulated ghost image.
#
# Library modules used: `ultrafastq.xray_qo` (`xray_spdc_imaging`, `pair_covariance`), `ultrafastq.applications.imaging`,
# `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import provenance
from ultrafastq.applications.imaging import ghost_imaging
from ultrafastq.measure import PixelGrid
from ultrafastq.xray_qo import (accidental_limited_product, accidental_pair_rate, acceptance_edges, certification_time,
                                cross_section_eisenberger, detected_pair_fraction, detected_pair_fraction_mc,
                                detected_widths, double_gaussian_pair, emission_angle, ghost_imaging_time,
                                measurement_time, pair_acceptance, phase_matching_constant, photon_energy,
                                single_acceptance, spdc_spectrum)
from ultrafastq.xray_qo.xray_spdc_imaging import SETUP
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
ref = provenance.PREPRINTS["2310.13078"]
print(f"reference: '{ref['title']}' (arXiv:2310.13078, {ref['status']}; {ref['journal']})")
print("setup:", {k: SETUP[k] for k in ("pump_kev", "pump_flux", "bragg_deg", "detuning_deg", "distance_mm", "detector_mm",
                                        "beamstop_mm", "pairs_per_hour")})

# %% [markdown]
# The reference's experiment as a setup: the 15 keV synchrotron pump ($10^{11}$ photons/s) Bragg-diffracts from
# diamond (111), detuned by 0.022° from $\theta_B = 11.576°$, where the pairs are made, and both photons of a pair
# land on one camera, the Timepix3's 512 × 512 pixels of 55 µm, 69.7 cm away (its 12.7 mm beamstop is not drawn).
# The pump and the crystal are drawn in colour with the functions that model them: `photon_energy` takes the pump's
# energy, `emission_angle` the crystal's angles.

# %%
viz.setup(viz.modelled("synchrotron pump", by="ultrafastq.xray_qo.photon_energy", glyph="fel_undulator",
                       gives=("harmonic",), pump_kev=SETUP["pump_kev"], flux="1e11 photons/s"),
          viz.modelled("diamond (111)", by="ultrafastq.xray_qo.emission_angle", glyph="xray_pair_crystal",
                       takes=("harmonic",), gives=("quantum",), outputs=2, bragg_deg=SETUP["bragg_deg"],
                       detuning_deg=SETUP["detuning_deg"]),
          [viz.arm(), viz.arm()], PixelGrid(shape=(SETUP["pixels"], SETUP["pixels"]), pitch=SETUP["pixel_um"] * 1e-6))

# %% [markdown]
# ## 1. Where the photons go
#
# `phase_matching_constant` gives $a$, `emission_angle(E)` the angle of a photon of energy $E$ and `photon_energy(alpha)`
# the inverse. Degenerate photons (7.5 keV) leave at about 1°, the reference's 0.995°; on the detector 69.7 cm away that
# is a ring of 12 mm radius.

# %%
a = phase_matching_constant()
energies = np.linspace(3.0, 12.0, 10)
alphas = emission_angle(energies)
conj = emission_angle(energies) * emission_angle(SETUP["pump_kev"] - energies) / a
print(f"a = 2 dtheta sin 2theta = {a:.4e} rad^2; degenerate angle {np.degrees(emission_angle(7.5)):.4f} deg, "
      f"ring radius {SETUP['distance_mm'] * np.tan(emission_angle(7.5)):.2f} mm")
print(f"alpha(E) alpha(Ep - E)/a over 3-12 keV: {conj.min():.12f} to {conj.max():.12f}")
print(f"round trip photon_energy(emission_angle(E)) - E: {np.max(np.abs(photon_energy(alphas) - energies)):.1e} keV")

e_grid = np.linspace(1.0, 14.0, 300)
fig, ax = plt.subplots()
ax.plot(e_grid, np.degrees(emission_angle(e_grid)), lw=2)
for e in (4.0, 6.0, 7.5, 9.0, 11.0):
    ax.plot([e, SETUP["pump_kev"] - e], np.degrees(emission_angle(np.array([e, SETUP["pump_kev"] - e]))), "o--", ms=4)
ax.set(xlabel="photon energy (keV)", ylabel=r"emission angle $\alpha$ (deg)", title="energy-angle law; dots: the two photons of a pair")
fig.tight_layout()

# %% [markdown]
# ## 2. The pair spectrum
#
# The Eisenberger-McCall cross-section, $d\sigma/d\Omega \propto [R(x) + R(1-x)]^{-2}$ with $R(x) = \sqrt{a(1-x)/x}$
# (`cross_section_eisenberger`), equals $x(1-x)/a$ (`spdc_spectrum` up to the constant): the energy fraction of a photon is
# distributed as a Beta(2, 2) law, peaked at the degenerate split.

# %%
x = np.linspace(0.02, 0.98, 97)
ratio = cross_section_eisenberger(x) * a / spdc_spectrum(x)
print(f"Eisenberger-McCall form times a, over x(1 - x): {ratio.min():.15f} to {ratio.max():.15f}")

# %% [markdown]
# ## 3. What the detector sees
#
# The square detector loses photons whose ring leaves it (low energies, large angles), the square beamstop blocks those
# close to the Bragg peak (high energies), and a pair counts only if both photons land. `single_acceptance` and
# `pair_acceptance` give these fractions against energy, `acceptance_edges` the energies where the squares start and finish
# cutting the ring, and `detected_pair_fraction` (quadrature over the $x(1-x)$ spectrum) and `detected_pair_fraction_mc`
# (Monte Carlo) the overall fraction. The reference reports that the detector loses part of the photons below about 6 keV
# and all below about 4 keV, and that about 30 % of the pairs are detected after its time-over-threshold filtering. A
# Monte-Carlo sample of pairs shows the geometry.

# %%
edges = acceptance_edges()
for k_, v in edges.items():
    print(f"{k_:22s} {v:6.2f} keV")
frac_q = detected_pair_fraction()
frac_mc = detected_pair_fraction_mc(200_000, seed=7)
print(f"detected pair fraction: quadrature {frac_q:.4f}, Monte Carlo (200,000 pairs) {frac_mc:.4f}; reported about "
      f"{SETUP['detected_fraction']:.2f} including the filtering")

e_acc = np.linspace(1.0, 14.0, 261)
rng = np.random.default_rng(3)
xs = rng.beta(2.0, 2.0, 4000)
phi = rng.uniform(0.0, 2 * np.pi, 4000)
r1 = SETUP["distance_mm"] * np.tan(emission_angle(xs * SETUP["pump_kev"]))
r2 = SETUP["distance_mm"] * np.tan(emission_angle((1 - xs) * SETUP["pump_kev"]))
p1 = np.stack([r1 * np.cos(phi), r1 * np.sin(phi)], axis=1)
p2 = np.stack([-r2 * np.cos(phi), -r2 * np.sin(phi)], axis=1)


def on_detector(pt):
    inside = np.all(np.abs(pt) < SETUP["detector_mm"] / 2, axis=1)
    blocked = np.all(np.abs(pt) < SETUP["beamstop_mm"] / 2, axis=1)
    return inside & ~blocked


both = on_detector(p1) & on_detector(p2)
print(f"sampled pairs with both photons recorded: {both.mean():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
axes[0].plot(e_acc, single_acceptance(e_acc), label="one photon")
axes[0].plot(e_acc, pair_acceptance(e_acc), label="both photons of the pair")
for name, v in edges.items():
    axes[0].axvline(v, color="k", ls=":", lw=0.8)
axes[0].set(xlabel="photon energy (keV)", ylabel="acceptance", title="detector and beamstop acceptance")
axes[0].legend(fontsize=8)
sc = axes[1].scatter(np.concatenate([p1[both, 0], p2[both, 0]]), np.concatenate([p1[both, 1], p2[both, 1]]), s=2,
                     c=np.concatenate([xs[both], 1 - xs[both]]) * SETUP["pump_kev"], cmap="viridis")
half_d, half_s = SETUP["detector_mm"] / 2, SETUP["beamstop_mm"] / 2
axes[1].plot([-half_d, half_d, half_d, -half_d, -half_d], [-half_d, -half_d, half_d, half_d, -half_d], "k-", lw=1)
axes[1].fill([-half_s, half_s, half_s, -half_s], [-half_s, -half_s, half_s, half_s], color="0.6")
axes[1].set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal", title=f"recorded pairs ({both.sum()} of 4000)")
axes[1].grid(False)
fig.colorbar(sc, ax=axes[1], label="photon energy (keV)")
fig.tight_layout()

# %% [markdown]
# ## 4. Accidental coincidences
#
# Scattered pump photons arrive on the camera at about $R = 7.3$ kHz after the time-over-threshold cut, and two of them
# falling within the coincidence window ($\pm n\sigma_{\Delta t}$ with $\sigma_{\Delta t} = 16.3$ ns) mimic a pair. Each
# photon of this one stream has $R\cdot2n\sigma_{\Delta t}$ others within its window, and a coincidence is a pair counted
# once, so `accidental_pair_rate` gives $R^2\,n\sigma_{\Delta t}$ (two separate detectors of rates $R_a$ and $R_b$ would
# give $R_aR_b\cdot2n\sigma_{\Delta t}$). Before the energy-sum and collinearity selections these accidentals outnumber the
# 1.15 Hz of true pairs for windows wider than about $\pm1.3\sigma_{\Delta t}$, among them the $\pm2\sigma_{\Delta t}$ that
# keeps 95 % of the pairs; at $\pm1\sigma_{\Delta t}$ they do not.

# %%
true_rate = SETUP["pairs_per_hour"] / 3600.0
for n_sigma in (1.0, 2.0, 3.0):
    acc = accidental_pair_rate(n_sigma=n_sigma)
    print(f"window +-{n_sigma:.0f} sigma: accidentals {acc:.2f} Hz against {true_rate:.2f} Hz of pairs (ratio {acc / true_rate:.2f})")
equal_at = true_rate / accidental_pair_rate(n_sigma=1.0)
print(f"the accidentals equal the pairs at a window of +-{equal_at:.2f} sigma")

# %% [markdown]
# ## 5. Certifying entanglement from coincidences
#
# Momentum conservation anticorrelates the transverse momenta of the two photons to within the pump's divergence, while
# both are born within the pump spot. In the double-Gaussian description of one transverse dimension
# $\Delta(k_1+k_2) = \sigma_p$ and $\Delta(x_1-x_2) = \sigma_s$, and the product $P = \sigma_p\sigma_s$ of the two widths
# ($\hbar = 1$, wavenumbers in the inverse of the unit of length) fixes the state: its Schmidt number is
# $K = (P + 1/P)/2$, so the pair occupies more than one transverse mode, and is entangled, whenever $P \neq 1$. Two bounds
# apply to the measured product. A separable pair has $P \ge 1$. A product below Reid's bound, $P < 1/2$, shows the
# Einstein-Podolsky-Rosen paradox: the pair steers. Reid's criterion is stated for the conditional widths, whose product
# is $\Delta(x_1|x_2)\,\Delta(k_1|k_2) = 1/(P + 1/P) = 1/(2K)$, below $1/2$ for every entangled double Gaussian; the sum
# and difference widths that a coincidence image gives are larger, so $P < 1/2$ is the stricter test, and the one the
# functions here apply. A pixelated camera adds the pitch's variance to each coordinate ($p^2/12$ in position and
# $(k_0p/L)^2/12$ in wavenumber for a far-field camera at a distance $L$, with $k_0$ the photon's wavenumber), accidentals
# erode the widths (the camera estimators of `measure.camera_entanglement` decide how much), and each width estimated from
# $N$ coincidences has a relative error $\sqrt{1/2N}$. The pair below is illustrative, with lengths in units of the
# reduced wavelength $1/k_0$ (`wavenumber=1`, the default of `detected_widths`).

# %%
pair = double_gaussian_pair(0.05, 1.0)
print(f"double-Gaussian pair: product of the widths P = {pair['epr_product']:.3f}, Schmidt number K = "
      f"{pair['schmidt_number']:.3f}, product of the conditional widths {pair['conditional_product']:.4f} = 1/(2K); "
      f"entangled {pair['entangled']}, widths below Reid's bound {pair['widths_below_reid_bound']}")
for sp, ss in ((0.5, 0.9), (0.5, 1.0), (1.0, 1.0)):
    pr = double_gaussian_pair(sp, ss)
    print(f"  P = {pr['epr_product']:.2f}: K = {pr['schmidt_number']:.3f}, conditional product "
          f"{pr['conditional_product']:.3f}, entangled {pr['entangled']}, widths below Reid's bound "
          f"{pr['widths_below_reid_bound']}")
for pitch in (0.0, 0.5, 2.0):
    dw = detected_widths(pair, pixel=pitch, distance=10.0)
    print(f"  pixel pitch {pitch}: detected product {dw['product']:.4f}")
for f in (0.01, 0.1):
    formal = accidental_limited_product(pair, f, extent_x=40.0, extent_k=2.0, method="formal")
    fit = accidental_limited_product(pair, f, extent_x=40.0, extent_k=2.0, method="fit")
    print(f"  {f:.0%} accidentals: formal variances give {formal['product']:.3f} (certified: {formal['violated']}), "
          f"a Gaussian fit {fit['product']:.3f} (certified: {fit['violated']})")
for rate, label in ((SETUP["pairs_per_hour"], "this experiment"), (SETUP["previous_record_per_hour"], "earlier record")):
    mt = measurement_time(0.05, rate)
    print(f"widths to 5 %: {mt['pairs']:.0f} coincidences, {mt['minutes']:.1f} minutes at {rate:.0f} pairs/hour ({label})")
for prod in (0.30, 0.40, 0.45):
    ct = certification_time({"product": prod, "epr_product": prod}, SETUP["pairs_per_hour"])
    print(f"certify a product of {prod:.2f} at 5 sigma: {ct['pairs']:.1f} coincidences ({ct['hours'] * 3600:.1f} s)")

# %% [markdown]
# ## 6. Ghost imaging with X-ray pairs
#
# In ghost imaging one photon of each pair crosses the object and hits a single-pixel ("bucket") detector, while its
# partner is recorded with position resolution; the correlation of the two reconstructs the object. A pixel needs about
# $\mathrm{SNR}^2$ pairs, so `ghost_imaging_time(target_snr, n_pixels)` turns the measured pair rate into an acquisition
# time. `applications.imaging.ghost_imaging` simulates the acquisition for a one-dimensional object of 64 pixels, with
# the pairs the two rates deliver in 23 minutes.

# %%
budget = ghost_imaging_time(5.0, 64)
budget_old = ghost_imaging_time(5.0, 64, pairs_per_hour=SETUP["previous_record_per_hour"])
print(f"SNR 5 on 64 pixels: {budget['pairs_needed']:.0f} pairs, {budget['seconds'] / 60:.1f} minutes at the reported rate, "
      f"{budget_old['seconds'] / 3600:.1f} hours at the earlier 317 pairs/hour")

pixels = np.arange(64)
obj = ((pixels > 10) & (pixels < 20)).astype(float) + 0.5 * ((pixels > 35) & (pixels < 50))
minutes = budget["seconds"] / 60
images = {}
for rate in (SETUP["pairs_per_hour"], SETUP["previous_record_per_hour"]):
    n_pairs = int(rate * minutes / 60)
    images[rate] = (n_pairs, ghost_imaging(obj, n_pairs, rng=np.random.default_rng(1)))
    print(f"{rate:5.0f} pairs/hour for {minutes:.1f} min -> {n_pairs} pairs, image fidelity {images[rate][1]['fidelity']:.3f}")

fig, ax = plt.subplots()
ax.step(pixels, obj, where="mid", color="k", lw=2, label="object")
for rate in (SETUP["previous_record_per_hour"], SETUP["pairs_per_hour"]):        # the sparse image first, underneath
    n_pairs, res = images[rate]
    ax.step(pixels, res["image"], where="mid", lw=1.5, alpha=0.8, label=f"{n_pairs} pairs (fidelity {res['fidelity']:.2f})")
ax.set(xlabel="pixel", ylabel="transmission (normalized)", title="simulated X-ray ghost images after 23 minutes")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The degenerate angle and the conjugate-pair law; the cross-section identity; the acceptance edges near the reported 6
# and 4 keV, quadrature against Monte Carlo, and a fraction at least the reported 0.30; accidentals above the true rate
# at $\pm2\sigma_{\Delta t}$ and below it at $\pm1\sigma_{\Delta t}$; the Schmidt number $(P + 1/P)/2$ and the conditional
# product $1/(2K)$, the product's inflation by pixels, formal against fitted widths; the counting budgets; the ghost
# image improves with the number of pairs.

# %%
assert abs(np.degrees(emission_angle(7.5)) - 0.995) < 0.005
assert np.allclose(conj, 1.0, atol=1e-12) and np.max(np.abs(photon_energy(alphas) - energies)) < 1e-12
assert np.max(np.abs(ratio - 1)) < 1e-12
assert abs(edges["detector_partial_kev"] - 6.0) < 0.5 and abs(edges["detector_full_kev"] - 4.0) < 0.5
assert abs(frac_q - frac_mc) < 5e-3 and 0.30 <= frac_q < 0.5 and abs(both.mean() - frac_q) < 0.03
assert accidental_pair_rate() > true_rate > accidental_pair_rate(n_sigma=1.0) and 1.3 < equal_at < 1.4
assert abs(accidental_pair_rate() - SETUP["background_rate_hz"] ** 2 * 2 * SETUP["sigma_dt_ns"] * 1e-9) < 1e-12
assert abs(pair["schmidt_number"] - 0.5 * (0.05 + 1 / 0.05)) < 1e-12 and pair["entangled"]
assert abs(2 * pair["schmidt_number"] * pair["conditional_product"] - 1) < 1e-12 and pair["widths_below_reid_bound"]
at_bound = double_gaussian_pair(0.5, 1.0)
assert at_bound["entangled"] and not at_bound["widths_below_reid_bound"] and abs(at_bound["schmidt_number"] - 1.25) < 1e-12
prods = [detected_widths(pair, pixel=p, distance=10.0)["product"] for p in (0.0, 0.5, 2.0)]
assert prods[0] < prods[1] < prods[2] and abs(prods[0] - pair["epr_product"]) < 1e-12
assert accidental_limited_product(pair, 0.1, extent_x=40.0, extent_k=2.0, method="formal")["product"] > 0.5
assert accidental_limited_product(pair, 0.1, extent_x=40.0, extent_k=2.0, method="fit")["product"] < 0.1
assert abs(measurement_time(0.05, SETUP["pairs_per_hour"])["pairs"] - 200) < 1e-6
assert abs(budget["pairs_needed"] - 1600) < 1e-9 and abs(budget_old["seconds"] / budget["seconds"] - 4145 / 317) < 1e-9
assert images[SETUP["pairs_per_hour"]][1]["fidelity"] > 0.98 > images[SETUP["previous_record_per_hour"]][1]["fidelity"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - X-ray pairs leave a diamond crystal on rings whose radius encodes the photon energy, with $\alpha_1\alpha_2 = a$ for
#   the two photons of a pair and an $x(1-x)$ energy spectrum.
# - The detector's edge and beamstop let through about a third of the pairs; before the selections, accidental
#   coincidences of scattered pump photons within $\pm2\sigma_{\Delta t}$ outnumber them (from about
#   $\pm1.3\sigma_{\Delta t}$ on).
# - A double-Gaussian pair is entangled whenever the product of its sum and difference widths differs from one, and
#   shows steering when that product falls below Reid's bound of 1/2; pixels and accidentals inflate the product, and
#   a Gaussian fit resists accidentals better than formal variances.
# - At 4,145 pairs per hour a 64-pixel ghost image at SNR 5 takes 23 minutes, against 5 hours at the earlier record.
# - Camera-based entanglement certification in general: [chapter 7](../07_detection_inference_evidence/README.md).
