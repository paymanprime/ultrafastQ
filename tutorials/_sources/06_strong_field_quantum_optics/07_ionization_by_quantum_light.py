# %% [markdown]
# A quantum driver such as bright squeezed vacuum (BSV) or thermal light is, for an intensity-dependent observable, an
# ensemble of classical shots whose peak intensity fluctuates from shot to shot: exponentially for thermal light, as a
# gamma law of shape $M/2$ for $M$-mode BSV ($g^{(2)} = 1 + 2/M$; one mode gives $g^{(2)} = 3$). Strong-field
# ionization is a steep function of the intensity, so it samples the whole distribution: the yield is
# $\langle\Gamma(I)\rangle$, not $\Gamma(\langle I\rangle)$, and the rare bright shots can dominate it. This notebook
# follows that mechanism through the multiphoton and the tunnelling regimes, with saturation, and reads a published
# measurement with it (Jiang et al., Nature 654, 356 (2026): BSV with $g^{(2)} = 1.5$ ionizes sodium like a coherent
# pulse of 23.7 times its energy).
#
# **You will learn**
# - the closed-form multiphoton boosts $\langle I^n\rangle/\langle I\rangle^n$ and how to invert a measured boost;
# - the quasi-static (QADK) tunnelling boost, and where it is valid;
# - ionization probabilities with PPT rates and saturation, with the library's validity diagnostics;
# - what conditioning on ionization selects, and how far the rescattering cutoff spreads under quantum light.
#
# Library modules used: `ultrafastq.strong_field.quantum_light_ionization`, `ultrafastq.strong_field.ionization_rates`,
# `ultrafastq.semiclassical.qadk`, `ultrafastq.theory` (`quantum_tunneling_enhancement`), `ultrafastq.drivers`,
# `ultrafastq.viz`.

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
# ## 1. Intensity moments: the multiphoton boost
#
# In the multiphoton regime the rate of an $n$-photon process is $\propto I^n$, so the boost at equal mean intensity is
# the normalized moment $\langle I^n\rangle/\langle I\rangle^n$: $n!$ for thermal light, $(2n-1)!!$ for single-mode
# BSV and $\Gamma(k + n)/(\Gamma(k)k^n)$ for a gamma law of shape $k$ (Milošević and Becker, Ann. Phys. (Berlin) 538,
# e00620 (2026); Habibović and Milošević, PRA 112, L051103 (2025)). `intensity_samples` draws shots from the
# Husimi-Kano picture of each driver; `multiphoton_enhancement` and `semiclassical.multiphoton_boost` give the closed
# forms.

# %%
from ultrafastq.strong_field import intensity_samples, multiphoton_enhancement

sampled = {}
for drv in ("coherent", "thermal", "bsv"):
    s = intensity_samples(drv, 1.0, n=1_000_000, seed=2)
    sampled[drv] = [float(np.mean(s**k)) for k in (2, 3, 4)]
    print(f"{drv:9s} sampled <I^n>/<I>^n for n = 2, 3, 4: {np.round(sampled[drv], 2)}, "
          f"closed form: {[round(multiphoton_enhancement(k, drv), 2) for k in (2, 3, 4)]}")

# %% [markdown]
# The intensity laws whose moments these are, as the `intensity_law` view draws them on a logarithmic axis: thermal
# light's exponential, the gamma laws of one- and four-mode BSV, and coherent light's single intensity (dashed). The
# $n$-photon boost is the $n$-th moment of these laws, so their tails set it: beyond about three times the mean,
# single-mode BSV lies above thermal light and four-mode BSV below both. The badge reads "caution": the BSV laws are
# the bright-limit gamma laws, exact for a large mean photon number.

# %%
viz.mechanism(name="intensity_law", modes=(1, 4), thermal=True, log=True, x_max=8.0, y_min=1e-4, y_max=10.0)

# %%
from ultrafastq.drivers import BSVDriver, ThermalDriver
from ultrafastq.semiclassical import multiphoton_boost

print("multiphoton boost <I^n>/<I>^n of M-mode BSV (rows) for n = 2..6 (columns):")
boost_table = {}
for M in (1, 2, 4, 8):
    boost_table[M] = [multiphoton_boost(BSVDriver(M), n)["boost"] for n in range(2, 7)]
    print(f"  M = {M} (g2 = {1 + 2 / M:.2f}): {np.round(boost_table[M], 1)}")
print(f"thermal, n = 3: {multiphoton_boost(ThermalDriver(), 3)['boost']:.1f} ({multiphoton_boost(ThermalDriver(), 3)['route']})")

# %% [markdown]
# ## 2. The tunnelling boost (QADK) in its domain
#
# In the tunnelling regime the cycle-averaged ADK rate $\propto\exp(-2\kappa^3/3E)$ is averaged over the driver's
# amplitude law, and the **effective intensity** is the coherent intensity with the same rate
# (`semiclassical.qadk_rate`). The quasi-static average is valid for Keldysh parameter $\gamma < 1$ and fields below the
# barrier-suppression field $E_{\rm BSI} = I_p^2/4$; the result reports the mean field over $E_{\rm BSI}$. For hydrogen
# at 1600 nm both hold between about $3\times10^{13}$ and $1.4\times10^{14}$ W/cm². The boost is far smaller than the
# multiphoton one, and falls as the exponent flattens with the intensity.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.semiclassical import keldysh_parameter, qadk_rate
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

w16 = wavelength_nm_to_omega_au(1600.0)
drivers = {"coherent": CoherentDriver(), "BSV M=4": BSVDriver(4), "thermal": ThermalDriver(), "BSV M=1": BSVDriver(1)}
qadk = {}
print(f"{'I (W/cm^2)':>11s} {'gamma':>6s} {'E/E_BSI':>8s}  " + "  ".join(f"{k:>9s}" for k in drivers))
for I in (3e13, 6e13, 1.2e14):
    E0 = intensity_wcm2_to_E0_au(I)
    qadk[I] = {k: qadk_rate(d, E0, 0.5) for k, d in drivers.items()}
    first = qadk[I]["coherent"]
    print(f"{I:11.1e} {keldysh_parameter(E0, w16, 0.5):6.2f} {first['field_over_bsi_at_mean']:8.2f}  "
          + "  ".join(f"{qadk[I][k]['I_eff_over_I_mean']:9.2f}" for k in drivers))

# %% [markdown]
# `theory.quantum_tunneling_enhancement` is a second route to the same physics, with the field prefactor
# $E^{1-2n^*}$ of the static rate (instead of the cycle-averaged ADK prefactor) and the driver's intensity law from
# `states`. Both give the effective-intensity ratio; the different prefactors move it by a few per cent.

# %%
from ultrafastq.theory import quantum_tunneling_enhancement

E0_mid = intensity_wcm2_to_E0_au(6e13)
qte = {d: quantum_tunneling_enhancement(d, mean_E0=E0_mid, Ip=0.5) for d in ("coherent", "thermal", "bsv")}
for d, r in qte.items():
    print(f"{d:9s}: rate ratio {r['enhancement']:.3g}, effective-intensity ratio {r['effective_intensity_ratio']:.2f}, "
          f"E/E_BSI {r['field_over_bsi_at_mean']:.2f}")
print(f"QADK at the same mean: thermal {qadk[6e13]['thermal']['I_eff_over_I_mean']:.2f}, "
      f"single-mode BSV {qadk[6e13]['BSV M=1']['I_eff_over_I_mean']:.2f}")

# %% [markdown]
# ## 3. Ionization probabilities across the regimes, with saturation
#
# A rate ratio is not a measurement: shots saturate. `ionization_rates.probability_enhancement` uses cycle-averaged
# Perelomov-Popov-Terent'ev (PPT) rates with the photon-channel sum taken from the next integer threshold (the value
# of the PPT sum at a channel closing, smooth in the intensity; `ppt_rate(..., channel_sum="ppt")` is the published
# sum with the fractional offset, up to 2.6 times larger at $\gamma = 2$), valid from the multiphoton to the
# tunnelling regime, integrates them over a
# Gaussian pulse (30 fs) with $P = 1 - e^{-\int w\,dt}$, counts shots above $E_{\rm BSI}$ as fully ionized, and returns
# the enhancement over a coherent pulse of the same mean intensity together with its diagnostics: the Keldysh
# parameter at the mean, the share of the ionization carried by over-the-barrier shots and a `valid` flag (that share
# below 10 %). Helium at 800 nm:

# %%
from ultrafastq.strong_field import RateTable, probability_enhancement, saturation_intensity
from ultrafastq.strong_field.ionization_rates import AU_INTENSITY_W_CM2

table = RateTable(0.057, 0.9036)                       # PPT rates of helium at 800 nm, tabulated in intensity
I_sat = saturation_intensity(table) * AU_INTENSITY_W_CM2
means = (3e13, 1e14, 3e14, 1e15, 3e15)
pe = {d: [probability_enhancement(I / AU_INTENSITY_W_CM2, d, table, n=60000, seed=1) for I in means] for d in ("thermal", "bsv")}
print(f"coherent saturation intensity (P = 0.5) {I_sat:.2e} W/cm^2")
print(f"{'mean I':>9s} {'gamma':>6s} {'P coherent':>11s} {'thermal':>9s} {'BSV':>9s} {'BSV share > BSI':>16s} {'valid':>6s}")
for k, I in enumerate(means):
    b, t = pe["bsv"][k], pe["thermal"][k]
    print(f"{I:9.1e} {b['keldysh_at_mean']:6.2f} {b['coherent_probability']:11.2e} {t['enhancement']:9.3g} "
          f"{b['enhancement']:9.3g} {b['ionization_share_above_bsi']:16.2f} {str(b['valid']):>6s}")

# %% [markdown]
# The rate table of these probabilities as its card: the PPT rates of helium ($I_p$ = 24.59 eV) at ω = 0.057 a.u.
# (799.4 nm), tabulated over 360 intensities from $3.5\times10^{11}$ to $10^{17}$ W/cm² (outside them the table
# continues as a power law with its slope at that end), and the rate against the
# intensity, which climbs by nearly fifty decades and flattens above helium's barrier-suppression intensity,
# $1.46\times10^{15}$ W/cm² (the saturation of the probability, at $1.26\times10^{15}$ W/cm², is the cell's above).

# %%
viz.draw(table)

# %%
fig, ax = plt.subplots()
for d, c in (("thermal", "C1"), ("bsv", "C3")):
    ax.loglog(means, [r["enhancement"] for r in pe[d]], "o-", color=c, label=d)
    bad = [k for k, r in enumerate(pe[d]) if not r["valid"]]
    ax.loglog([means[k] for k in bad], [pe[d][k]["enhancement"] for k in bad], "x", ms=10, color="k")
ax.axhline(1.0, color="k", lw=0.8)
ax.axvline(I_sat, ls=":", color="k", label="coherent saturation")
ax.set(xlabel="mean intensity (W/cm$^2$)", ylabel="<P> / P$_{\\rm coherent}$",
       title="helium, 800 nm, 30 fs (x: over-the-barrier share > 10 %)")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Far below saturation, rare strong shots raise the ionization probability by seven (thermal) to nine (BSV) orders of
# magnitude; once the coherent pulse saturates, the many weak shots of the quantum driver lose and the gain becomes a
# loss. Above about
# $10^{14}$ W/cm² a growing share of the BSV ionization comes from shots above the barrier, where no tunnelling rate
# applies: the library marks those points invalid instead of quoting a number as a prediction.
#
# ## 4. Reading the Jiang et al. measurement
#
# Sodium ($I_p = 5.139$ eV) at 1580 nm, a coherent reference of about $10^{13}$ W/cm², and BSV with $g^{(2)} = 1.5$
# ($M = 4$) ionizing like a coherent pulse of 23.7 times the energy. At these conditions $\gamma \approx 1$ and the mean
# field is about twice $E_{\rm BSI}$: the quasi-static QADK average is outside its domain, as its own diagnostic says.
# For sodium at 1580 nm no intensity meets both conditions ($\gamma < 1$ needs a field above about $2E_{\rm BSI}$). The
# library's validation record `jiang2026` makes the same distinction: it checks the tail ordering of the QADK boost
# inside the stated domain (sodium at a quarter and a half of $E_{\rm BSI}$, where $\gamma < 1$ needs wavelengths beyond
# 6 µm) and that the published conditions lie outside it. Read as a multiphoton moment instead, the boost fixes an
# effective nonlinearity (`infer_nonlinearity_from_boost`): about five photons, below the seven-photon threshold,
# between the multiphoton and the tunnelling limits.

# %%
from ultrafastq.semiclassical import infer_nonlinearity_from_boost

Ip_Na = 5.139 / 27.211386
w_j = wavelength_nm_to_omega_au(1580.0)
E_j = intensity_wcm2_to_E0_au(1e13)
q_j = qadk_rate(BSVDriver(4), E_j, Ip_Na)
print(f"published conditions: gamma = {keldysh_parameter(E_j, w_j, Ip_Na):.2f}, "
      f"E/E_BSI = {q_j['field_over_bsi_at_mean']:.2f} (QADK valid only below 1)")
inf = infer_nonlinearity_from_boost(BSVDriver(4), 23.7)
n_thr = int(np.ceil(Ip_Na / w_j))
print(f"boost 23.7 at g2 = 1.5 -> effective nonlinearity n = {inf['n_photons']:.2f} (bracketed: {inf['bracketed']}); "
      f"photon threshold {n_thr}")

# %% [markdown]
# ## 5. Conditioning on ionization
#
# Ionization is a measurement of the driver: the shots that ionize are the bright ones. `ionization_conditioned_state`
# returns the posterior amplitude law $P(E\,|\,{\rm ion}) \propto P(E)\,p(E)$ with the per-shot probability
# $p = \min(1, \tau\,\Gamma(E))$ ($\tau$ = `p_ion_scale`, here 1000 a.u. or 24 fs), the mean intensity of the ionizing
# shots and the mutual information between the outcome and the field. Hydrogen, four-mode BSV, mean $6\times10^{13}$
# W/cm² (inside the QADK domain at 1600 nm).

# %%
from ultrafastq.semiclassical import ionization_conditioned_state

cond = ionization_conditioned_state(BSVDriver(4), E0_mid, 0.5, p_ion_scale=1000.0)
print(f"P(ionization) = {cond['p_ionization']:.3e}")
print(f"mean intensity of the ionizing shots / mean intensity = {cond['conditioned_over_mean_intensity']:.2f}")
print(f"mutual information = {cond['mutual_information_bits']:.3e} bits "
      f"({cond['mutual_information_over_H_ion']:.2f} of the outcome's entropy)")

fig, ax = plt.subplots()
ax.plot(cond["E"] / E0_mid, cond["prior"], label="all shots")
ax.plot(cond["E"] / E0_mid, cond["posterior"], label="shots that ionized")
ax.set(xlim=(0, 4), xlabel="field amplitude / mean-intensity field", ylabel="probability density",
       title="four-mode BSV, hydrogen, 6e13 W/cm$^2$")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 6. The spread of the rescattering cutoff
#
# Each shot has its own $10\,U_p$ cutoff, so the photoelectron plateau of a quantum driver is a superposition of
# plateaus. `cutoff_spread` gives the 99th percentile of the shot cutoffs over the cutoff of the mean intensity and
# the fraction of shots beyond twice it. The channel closings of coherent-light ATI (intensities where $I_p + U_p$ is
# a multiple of $\omega$) are spread the same way: `channel_closing_weight` gives the share of shots within
# $0.1\,\omega$ of a closing when the mean sits on one.

# %%
from ultrafastq.strong_field import channel_closing_weight, cutoff_spread

spread = {d: cutoff_spread(d, n=200000, seed=5) for d in ("thermal", "bsv")}
for d, s in spread.items():
    print(f"{d:8s}: 99th-percentile cutoff = {s['quantile_over_mean']:.2f} x 10 Up(mean); "
          f"{100 * s['fraction_beyond_twice']:.1f} % of the shots beyond twice it")
I_close = (np.ceil(0.5 / 0.057) * 0.057 - 0.5) * 4 * 0.057**2        # hydrogen at 800 nm: Ip + Up = 9 omega
w_cc = {d: channel_closing_weight(d, I_close, n=200000, seed=6) for d in ("coherent", "bsv")}
print(f"mean intensity on a channel closing ({I_close * AU_INTENSITY_W_CM2:.2e} W/cm^2): share of shots within "
      f"0.1 omega of a closing: coherent {w_cc['coherent']:.2f}, BSV {w_cc['bsv']:.2f}")

# %% [markdown]
# ## Checks
#
# Sampled moments match the closed forms ($n!$, $(2n-1)!!$) within 3 %; the gamma-law table is exact; the QADK boost is
# one for a coherent driver, ordered by the tail weight and falling with the intensity; the two tunnelling routes agree
# within 10 %;
# the PPT enhancement falls with the mean, turns into a loss beyond saturation and is flagged invalid where
# over-the-barrier shots matter; the measured boost implies $n \approx 5$ below the photon threshold; ionizing shots
# are brighter than the mean; BSV spreads the cutoff further than thermal light and dilutes a channel closing.

# %%
for drv, closed in (("thermal", (2, 6, 24)), ("bsv", (3, 15, 105))):
    assert all(abs(s / c - 1) < 0.03 for s, c in zip(sampled[drv], closed))
assert np.allclose(boost_table[1][:3], [3, 15, 105]) and np.allclose(boost_table[4][3], 22.5)
for I in qadk:
    b = [qadk[I][k]["I_eff_over_I_mean"] for k in drivers]
    assert abs(b[0] - 1) < 0.01 and b[0] < b[1] < b[2] < b[3]
assert qadk[3e13]["BSV M=1"]["I_eff_over_I_mean"] > qadk[1.2e14]["BSV M=1"]["I_eff_over_I_mean"]
assert all(qadk[I]["coherent"]["field_over_bsi_at_mean"] < 1 for I in qadk)
assert abs(qte["thermal"]["effective_intensity_ratio"] / qadk[6e13]["thermal"]["I_eff_over_I_mean"] - 1) < 0.1
assert abs(qte["bsv"]["effective_intensity_ratio"] / qadk[6e13]["BSV M=1"]["I_eff_over_I_mean"] - 1) < 0.1
for d in ("thermal", "bsv"):
    e = [r["enhancement"] for r in pe[d]]
    assert all(a > b for a, b in zip(e, e[1:])) and e[0] > 1e6 and e[-1] < 1
assert pe["bsv"][0]["valid"] and not pe["bsv"][2]["valid"]
assert q_j["field_over_bsi_at_mean"] > 1
assert inf["bracketed"] and 4.5 < inf["n_photons"] < 5.5 and inf["n_photons"] < n_thr
assert cond["conditioned_over_mean_intensity"] > 1.5
assert spread["bsv"]["quantile_over_mean"] > spread["thermal"]["quantile_over_mean"] > 4
assert w_cc["coherent"] == 1.0 and w_cc["bsv"] < 0.5
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Quantum light ionizes through its intensity tail: multiphoton boosts are normalized moments, tunnelling boosts are
#   ADK averages (valid for $\gamma < 1$ below $E_{\rm BSI}$), and saturating PPT probabilities turn the gain into a loss
#   beyond saturation.
# - The library returns the diagnostics with every number (Keldysh parameter, over-the-barrier share, field over
#   $E_{\rm BSI}$); read them before quoting a result.
# - A measured boost is a measurement of the driver's statistics and of the process's effective order.
# - Next: the same physics for electrons from metal tips (6.8), electron counting (6.9) and the photoelectron plateau
#   (6.12); the entanglement of the electron with the light (6.11). The driver itself: [Chapter 1](../01_bright_squeezed_vacuum/README.md).
