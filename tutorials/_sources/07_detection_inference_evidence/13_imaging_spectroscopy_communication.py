# %% [markdown]
# Three applications whose payoff is decided at the detector:
#
# - **Ghost imaging**: one photon of a pair probes the object and lands in a bucket detector without spatial
#   resolution; its twin, which never touched the object, is recorded by a camera. The image is in the correlation of the
#   two records, $G(x) = \langle b\,\mathbb 1_x\rangle - \langle b\rangle\langle\mathbb 1_x\rangle$.
# - **Entangled two-photon absorption (ETPA)**: frequency-anticorrelated pairs drive a two-photon transition at a rate
#   linear in the flux, $R = \sigma_e\Phi + \delta\Phi^2$, against the purely quadratic classical rate; whether the linear
#   term can be *detected* above background is a question of counting statistics.
# - **Continuous-variable quantum key distribution (CV-QKD)**: the secret-key rate of a Gaussian channel from the
#   covariance shared by the two parties, under homodyne or heterodyne detection, asymptotically and with finite data,
#   and never above the repeaterless (PLOB) bound $-\log_2(1-T)$.
#
# **You will learn**
# - to simulate and score a ghost image, and why pairs beat thermal light at low photon number per shot;
# - the linear-to-quadratic crossover of ETPA from a joint spectral amplitude, and the counting time a claimed cross
#   section needs;
# - to compare CV-QKD protocols and reconciliation directions, see the finite-size penalty and the value of trusting the
#   detector's noise, and how the library refuses a rate above the PLOB bound.
#
# X-ray ghost imaging and pair sources: [chapter 8](../08_free_electron_and_xray_optics/README.md). Library modules
# used: `ultrafastq.applications`, `ultrafastq.theory`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.applications import (PROTOCOLS, coincidence_imaging_snr, discrete_modulation_rate, etpa_detectability,
                                     etpa_rates, finite_size_key_rate, ghost_image_snr, ghost_imaging,
                                     key_rate_with_ceiling, plob_ceiling, protocol_comparison, tmsv_channel_key_rate,
                                     trusted_noise_rate)
from ultrafastq.measure import ClickDetector, PixelGrid
from ultrafastq.theory import sfpg_jsa
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The ghost-imaging arrangement of §1 as a setup: photon pairs, one photon per shot; one photon through the object
# $T(x)$ of 100 pixels into a click detector of efficiency 0.5, the bucket; its twin onto the reference camera, a
# grid of 100 pixels; and the image as the correlation $G(x)$ of the two records. The pairs, the object and the
# correlation are drawn in colour with the function that models them, `ghost_image_snr` (§1's second cell); the
# first cell's `ghost_imaging` counts detected pairs, with a position blur of one pixel and no detector model.

# %%
by = "ultrafastq.applications.ghost_image_snr"
viz.setup(viz.modelled("photon pairs", by=by, glyph="pdc_crystal", gives=("quantum",), outputs=2,
                       mean_photons_per_shot=1.0),
          [viz.arm(PixelGrid(shape=(100,))),
           viz.arm(viz.modelled("object T(x)", by=by, glyph="slm", takes=("quantum",), gives=("same",), pixels=100),
                   ClickDetector(efficiency=0.5))],
          viz.modelled("correlation G(x)", by=by, glyph="unit", takes=("signal",), gives=("signal",)))

# %% [markdown]
# ## 1. Ghost imaging with photon pairs
#
# A one-dimensional object of 100 pixels with three slits of different transmissions; the position correlation between
# the twins is blurred by one pixel. `ghost_imaging` reconstructs the object from the coincidences and scores it by its
# correlation with the true mask; the fidelity improves with the number of detected pairs, as the per-pixel
# signal-to-noise ratio $\propto\sqrt{N}$ (`coincidence_imaging_snr`).

# %%
xpix = np.linspace(0, 1, 100)
mask = 0.1 + 0.85 * ((xpix > 0.2) & (xpix < 0.32)) + 0.6 * ((xpix > 0.5) & (xpix < 0.58)) + 0.75 * ((xpix > 0.72) & (xpix < 0.86))
images = {}
for n_pairs in (3_000, 30_000, 300_000):
    images[n_pairs] = ghost_imaging(mask, n_pairs=n_pairs, psf_sigma_pixels=1.0, rng=np.random.default_rng(1))
    print(f"{n_pairs:7d} pairs: fidelity {images[n_pairs]['fidelity']:.4f}, per-pixel SNR ~ "
          f"{coincidence_imaging_snr(n_pairs / 100):.1f}")

fig, ax = plt.subplots()
ax.plot(xpix, (mask - mask.min()) / (mask.max() - mask.min()), "k", lw=2, label="object")
for n_pairs, ls in ((3_000, ":"), (300_000, "-")):
    ax.plot(xpix, images[n_pairs]["image"], ls, label=f"{n_pairs:,} pairs".replace(",", " "))
ax.set(xlabel="position", ylabel="transmission (normalised)", title="Ghost image from bucket-camera coincidences")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Pairs against thermal light at the same mean of one photon per shot (spread over the 100 pixels), both with a 50 %
# efficient bucket detector: `ghost_image_snr` simulates 20 000 shots of each and scores the contrast against the noise
# of the dark pixels. The twin photon tells exactly which pixel was probed; a thermal speckle pattern of one photon in
# 100 pixels hardly does.

# %%
snr = {light: ghost_image_snr(mask, 20000, mean_photons_per_shot=1.0, light=light, efficiency=0.5,
                              rng=np.random.default_rng(2)) for light in ("pairs", "thermal")}
for light, out in snr.items():
    print(f"{light:7s}: bucket click rate {out['click_rate']:.3f}, contrast {out['contrast']:.2e}, SNR {out['snr']:.2f}")

# %% [markdown]
# ## 2. Entangled two-photon absorption
#
# `theory.sfpg_jsa` gives the joint spectral amplitude of pairs from strong-field pair generation (here: third order,
# a narrow pump, a broad plateau); `etpa_rates` derives the entanglement time $T_e$ from the spread of the frequency
# difference, the entangled cross section $\propto 1/T_e$ and the flux at which the quadratic term takes over.

# %%
ws = np.linspace(0.05, 1.4, 200)
jsa = sfpg_jsa(ws, ws, q=3, omega0=0.4, pump_sigma=0.01, plateau_cutoff=0.9)
flux = np.logspace(-4, 2, 61)
et = etpa_rates(jsa, ws, ws, flux)
print(f"entanglement time T_e = {et['entanglement_time']:.2f} a.u.; crossover flux {et['crossover_flux']:.3f} (scaled units)")
fig, ax = plt.subplots()
ax.loglog(flux, et["rate_entangled"], label="entangled pairs")
ax.loglog(flux, et["rate_classical"], "--", label="classical (quadratic)")
ax.axvline(et["crossover_flux"], color="k", ls=":", label="crossover")
ax.set(xlabel="photon-pair flux (scaled)", ylabel="two-photon absorption rate", title="Linear against quadratic")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The pairs of this joint spectral amplitude as the `pair_generation` view draws them, with this section's values
# ($q = 3$, $\omega_0 = 0.4$, a pump width of 0.01 and the plateau cutoff 0.9, that is $2.25\,\omega_0$, on 200
# frequencies): three drive photons make a signal and an idler photon, and the amplitude lies on the line
# $\omega_s + \omega_i = 3\,\omega_0$ between $0.75$ and $2.25\,\omega_0$, so narrow across it (the pump's width)
# that the frequency difference spreads over the whole plateau. That spread sets the entanglement time printed
# above, $T_e$ = 2.66 a.u.

# %%
viz.mechanism(name="pair_generation", q=3, omega0=0.4, pump_sigma=0.01, plateau_cutoff=0.9, n_grid=200)

# %% [markdown]
# A linear rate is only useful if it can be seen. `etpa_detectability` turns a claimed cross section into a counting
# requirement: with signal rate $S = \eta\sigma_e\Phi$ over a background rate $b$, the significance after a time $T$ is
# $z = ST/\sqrt{(S+b)T}$, so the time to $5\sigma$ is $25(S+b)/S^2$. With 10 background counts per second, a flux of
# $10^{12}$ and 50 % efficiency, four cross sections that give signal rates from 10 to 0.01 per second:

# %%
detect = {}
for s_rate in (10.0, 1.0, 0.1, 0.01):
    d = etpa_detectability(s_rate / (0.5 * 1e12), 1e12, background_rate=10.0, efficiency=0.5, integration_time=3600.0)
    detect[s_rate] = d
    print(f"signal {d['signal_rate']:6.2f}/s: 5 sigma after {d['time_for_significance']:.3g} s; one hour gives z = "
          f"{d['achieved_significance']:.1f}")
print("once the background dominates, ten times less signal costs a hundred times more counting time")

# %% [markdown]
# ## 3. CV-QKD: key rates from the shared covariance
#
# Alice keeps one mode of a two-mode squeezed vacuum ($r = 1$) and sends the other through a lossy channel of
# transmission $T$. With reverse reconciliation (Alice corrects towards Bob's data) the rate stays positive at any loss.
# With direct reconciliation the Devetak-Winter difference $\beta I_{AB} - \chi$ turns negative below $T \approx 0.56$
# for $r = 1$; the threshold approaches the 3 dB point, $T = 1/2$, as the squeezing grows. No key can be distilled
# there: `tmsv_channel_key_rate` reports a rate of 0 with `positive_key` False and keeps the signed difference as
# `secret_fraction_signed`, whose zero crossing is the threshold. Neither rate can exceed the PLOB bound of a
# repeaterless pure-loss channel.

# %%
Ts = np.logspace(-2, -0.02, 60)
rr = np.array([tmsv_channel_key_rate(1.0, T)["key_rate"] for T in Ts])
direct = [tmsv_channel_key_rate(1.0, T, reconciliation="direct") for T in Ts]
dr = np.array([d["key_rate"] for d in direct])
dr_signed = np.array([d["secret_fraction_signed"] for d in direct])
t_direct = Ts[np.argmax(dr_signed > 0)]
print(f"no loss: {tmsv_channel_key_rate(1.0, 1.0)['key_rate']:.4f} bits per use (log2 cosh 2r = {np.log2(np.cosh(2.0)):.4f})")
half = tmsv_channel_key_rate(1.0, 0.5, reconciliation="direct")
print(f"T = 0.5: reverse {tmsv_channel_key_rate(1.0, 0.5)['key_rate']:.4f}; direct {half['key_rate']:.4f} "
      f"(positive key {half['positive_key']}, signed difference {half['secret_fraction_signed']:.4f})")
print(f"direct reconciliation gives a key from T = {t_direct:.3f} on (the first transmission of the grid with a "
      f"positive difference)")
fig, ax = plt.subplots()
ax.loglog(Ts, rr, label="reverse reconciliation")
ax.loglog(Ts[dr > 0], dr[dr > 0], "--", label=f"direct reconciliation (no key below T = {t_direct:.2f})")
ax.loglog(Ts, [plob_ceiling(T) for T in Ts], "k:", label=r"PLOB bound $-\log_2(1-T)$")
ax.set(xlabel="channel transmission T", ylabel="secret key (bits per use)", title="Two-mode squeezed vacuum, r = 1")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The same covariance under three protocols (`protocol_comparison`; Alice's modulation variance $V_A = 4$, $T = 0.5$,
# excess noise $\xi = 0.01$): squeezed states with homodyne, coherent states with homodyne, coherent states with
# heterodyne. Then the finite-size rate (`finite_size_key_rate`, worst-case parameter estimation, half the signals used
# for the key, reconciliation efficiency 0.95) against the number of signals exchanged, and the gain from *trusting* the
# detector's own noise (efficiency 0.6, electronic noise 0.1) rather than attributing it to the eavesdropper. Attributed
# to the eavesdropper, the same noise leaves no key at all. The trusted rate keeps the detector's loss and noise out of
# the eavesdropper's Holevo bound. The untrusted rate makes them part of her channel, of transmission $T\eta$ and
# excess noise $\xi + v_{\rm el}/(T\eta)$, which leaves Bob's data as they are.

# %%
V_A, T, xi = 4.0, 0.5, 0.01
V = V_A + 1
c = np.sqrt(T * (V**2 - 1))
b = T * (V + xi) + 1 - T
cov_ab = np.array([[V, 0, c, 0], [0, V, 0, -c], [c, 0, b, 0], [0, -c, 0, b]])      # shot-noise units
cmp = protocol_comparison(cov_ab)
for p in PROTOCOLS:
    print(f"{p:20s}: mutual information {cmp[p]['mutual_information']:.3f}, Holevo bound {cmp[p]['holevo_bound']:.3f}, "
          f"key {cmp[p]['key_rate']:.3f} bits per use")
fs = {N: finite_size_key_rate(V_A, T, xi, int(N), beta=0.95) for N in (1e6, 1e8, 1e10)}
for N, row in fs.items():
    print(f"N = {N:.0e} signals: finite-size rate {row['finite_size_rate']:.4f} (asymptotic {row['asymptotic_rate']:.4f}, "
          f"key fraction 0.5); worst-case T {row['T_min']:.4f}, excess noise {row['xi_max']:.4f}")
tn = trusted_noise_rate(V_A, T, xi, 0.6, 0.1)
print(f"detector efficiency 0.6, electronic noise 0.1: {tn['rate_trusted']:.3f} bits per use if trusted, "
      f"{tn['rate_untrusted']:.3f} if attributed to the eavesdropper (positive key {tn['positive_key_untrusted']}, "
      f"signed difference {tn['secret_fraction_signed_untrusted']:.3f}); trusting gains {tn['advantage_bits']:.3f}")

# %% [markdown]
# The four-state protocol of Leverrier and Grangier sends one of four coherent states $|\pm\alpha\rangle$,
# $|\pm i\alpha\rangle$ instead of a Gaussian modulation. `discrete_modulation_rate(alpha, T, xi)` bounds its key with the
# $Z_4$ correlation term. The mutual information is that of coherent states and homodyne detection,
# $\tfrac12\log_2[1 + TV_A/(1 + T\xi)]$ with $V_A = 2\alpha^2$, as for a Gaussian modulation of the same variance; the
# two rates differ by the Holevo bound, which $Z_4$ raises. The bound holds for small modulation only:
# $\alpha \le 0.5$, where $Z_4$ lies within 2 % of the Gaussian correlation. A larger $\alpha$ is refused. Where no
# key can be distilled, the rate is 0 and `positive_key` is False.

# %%
four = {a: discrete_modulation_rate(a, 0.5, 0.01) for a in (0.3, 0.5)}
for a, row in four.items():
    print(f"four states, alpha = {a}: key {row['rate_four_state']:.4f} bits per use (Gaussian modulation of the same "
          f"variance {row['rate_gaussian']:.4f}); Z4 {row['Z4']:.4f} against {row['Z_gaussian']:.4f}")
no_key = discrete_modulation_rate(0.3, 0.05, 0.05)
print(f"T = 0.05, excess noise 0.05: rate {no_key['rate_four_state']}, positive key {no_key['positive_key']}")
try:
    discrete_modulation_rate(1.0, 0.5, 0.01)
    refused_four = False
except ValueError as err:
    refused_four = True
    print("refused:", err)

# %% [markdown]
# A rate above the PLOB bound would mean that the security accounting is wrong; `key_rate_with_ceiling` checks every
# rate against it and refuses one that exceeds it.

# %%
ok = key_rate_with_ceiling(tmsv_channel_key_rate(1.0, 0.1), 0.1)
print(f"T = 0.1: rate {ok['key_rate']:.4f} = {100 * ok['fraction_of_ceiling']:.1f} % of the ceiling {ok['plob_ceiling']:.4f}")
try:
    key_rate_with_ceiling(0.5, 0.1)
except ValueError as err:
    print("refused:", err)

# %% [markdown]
# ## Checks
#
# The ghost image improves with the pair number and beats thermal light; the ETPA rates are linear plus quadratic with
# the stated crossover and the counting time grows as $1/S^2$ below the background; the pure-channel key is
# $\log_2\cosh 2r$; reverse reconciliation stays below the PLOB bound at every transmission and positive where direct
# reconciliation gives no key (a rate of 0 and a negative signed difference, the threshold between 0.5 and 0.7); the
# finite-size rate approaches the asymptotic one times the key fraction; trusting the detector noise gives a key where
# the untrusted treatment gives none; the four-state rate lies below the Gaussian one in its regime, which is the
# coherent-state homodyne rate of the same variance, is zero without a key and is refused outside the regime; and the
# over-bound rate is refused.

# %%
fids = [images[n]["fidelity"] for n in (3_000, 30_000, 300_000)]
assert fids[0] < fids[1] < fids[2] and fids[2] > 0.95
assert snr["pairs"]["snr"] > 10 * snr["thermal"]["snr"]
assert np.allclose(et["rate_entangled"] - et["rate_classical"], et["sigma_entangled"] * flux)
assert abs(et["crossover_flux"] * 1e-4 - et["sigma_entangled"]) < 1e-15
assert abs(detect[0.01]["time_for_significance"] / detect[0.1]["time_for_significance"] - 100) < 1.0 and detect[10.0]["detectable"]
assert abs(tmsv_channel_key_rate(1.0, 1.0)["key_rate"] - np.log2(np.cosh(2.0))) < 1e-9
assert np.all(rr > 0) and np.all(rr < [plob_ceiling(t) for t in Ts])
assert np.all(dr[Ts < 0.5] == 0) and np.all(dr_signed[Ts < 0.5] < 0) and np.array_equal(dr, np.maximum(dr_signed, 0.0))
assert not half["positive_key"] and half["key_rate"] == 0.0 and 0.5 < t_direct < 0.7
assert cmp["squeezed_homodyne"]["key_rate"] > cmp["coherent_heterodyne"]["key_rate"] > cmp["coherent_homodyne"]["key_rate"] > 0
assert fs[1e6]["finite_size_rate"] < fs[1e8]["finite_size_rate"] < fs[1e10]["finite_size_rate"]
assert abs(fs[1e10]["finite_size_rate"] - 0.5 * fs[1e10]["asymptotic_rate"]) < 0.01
assert tn["rate_trusted"] > 0 == tn["rate_untrusted"] and not tn["positive_key_untrusted"]
assert tn["secret_fraction_signed_untrusted"] < 0 and abs(tn["advantage_bits"] - tn["rate_trusted"]) < 1e-12
assert all(0 < four[a]["rate_four_state"] < four[a]["rate_gaussian"] and four[a]["positive_key"] for a in four)
assert all(abs(four[a]["rate_gaussian"] - finite_size_key_rate(2 * a**2, 0.5, 0.01, 10**10)["asymptotic_rate"]) < 1e-9 for a in four)
assert all(abs(four[a]["Z4"] / four[a]["Z_gaussian"] - 1) < 0.02 for a in four)
assert no_key["rate_four_state"] == 0.0 and not no_key["positive_key"] and refused_four
try:
    key_rate_with_ceiling(0.5, 0.1)
    refused = False
except ValueError:
    refused = True
assert refused
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `ghost_imaging` and `ghost_image_snr` simulate correlation imaging; the pair correlation is what makes the image at
#   low photon numbers.
# - `etpa_rates` gives the linear-plus-quadratic ETPA law from a joint spectral amplitude; `etpa_detectability` turns a
#   claimed cross section into the counting time that would reveal it.
# - The CV-QKD tools compute rates from any shared covariance under three protocols, with finite-size and trusted-noise
#   variants. A key rate is never negative: where no key can be distilled it is 0, with `positive_key` False and the
#   signed Devetak-Winter difference kept as `secret_fraction_signed`. `discrete_modulation_rate` bounds the four-state
#   protocol in its small-modulation regime and refuses beyond it, and `key_rate_with_ceiling` refuses rates above the
#   PLOB bound.
# - Next: how the library builds evidence for its own claims, the validation suite (7.14).
