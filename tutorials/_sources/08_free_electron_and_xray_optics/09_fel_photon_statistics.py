# %% [markdown]
# An X-ray free-electron laser operated by self-amplified spontaneous emission (SASE) amplifies the shot noise of the
# electron bunch. Its pulses are chaotic light: a pulse holds $M$ independent modes (longitudinal spikes times transverse
# modes), its pulse energy follows a Gamma law of shape $M$, the photon number per pulse a negative binomial law with
# $M$ cells, and the intensity correlation is
#
# $$g^{(2)}(0) = 1 + \frac1M .$$
#
# A seeded FEL starts from an external laser seed instead and inherits its coherence. Gorobtsov et al. measured the
# pulses of the seeded FEL FERMI by Hanbury Brown-Twiss (HBT) interferometry, compared them with SASE, and found
# laser-like statistics for the seeded pulses (Nat. Commun. 9, 4498 (2018)). This notebook builds both statistics, reads a mode number from an HBT contrast, and
# shows why the statistics matter for every multiphoton experiment at an FEL.
#
# **You will learn**
# - SASE and seeded photon statistics with `fel_photon_statistics`, and the chaotic-source model `ChaoticSource`
#   (photon numbers, pulse energies, and the intensity ensemble on the library's ensemble core);
# - the HBT contrast `hbt_contrast`, its reduction by the detector's resolution, its inversion
#   `mode_number_from_contrast` with the resolution bias, and the comparison of seeded and SASE pulses `seeded_vs_sase`;
# - how chaotic statistics boost an $n$-photon process by $g^{(n)}$ and broaden the counts of its products
#   (`strong_field.intensity_ensemble_rate`, `compound_electron_distribution`).
#
# Library modules used: `ultrafastq.xray_qo`, `ultrafastq.states`, `ultrafastq.strong_field`, `ultrafastq.benchmarks`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln
import ultrafastq as uq
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.states.core import g2_from_pn, intensity_correlation_orders
from ultrafastq.strong_field import compound_electron_distribution, extreme_event_probability, intensity_ensemble_rate
from ultrafastq.xray_qo import ChaoticSource, fel_photon_statistics, hbt_contrast, mode_number_from_contrast, seeded_vs_sase
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The measurement of this notebook as a setup: SASE pulses of 50 photons on average in 8 longitudinal modes (§1's
# case, `viz.sources.fel`, drawn with its $g^{(2)} = 1 + 1/M$) split on a beam splitter onto two detectors, the
# Hanbury Brown-Twiss arrangement of §3, whose contrast $g^{(2)}(0) - 1 = 1/M$ `hbt_contrast` computes. The
# detectors are grey, "not modelled": the function gives the contrast a detector of finite resolution records, not
# the detectors themselves.

# %%
viz.setup(viz.sources.fel("sase", 50.0, n_longitudinal_modes=8, n_max=1500),
          viz.modelled("beam splitter", by="ultrafastq.xray_qo.hbt_contrast", glyph="beam_splitter",
                       takes=("harmonic",), gives=("same",), outputs=2),
          [viz.arm(viz.optics.photodiode()), viz.arm(viz.optics.photodiode())])

# %% [markdown]
# ## 1. SASE and seeded photon statistics
#
# `fel_photon_statistics(mode, mean_photons, n_longitudinal_modes, n_max)` returns the photon-number distribution and
# its $g^{(2)}(0)$: thermal for one SASE mode, negative binomial for $M$ modes, Poissonian (coherent) for a seeded FEL.
# Here the mean is 50 photons in the analysed window.

# %%
NBAR = 50.0
cases = {"SASE, M = 1": fel_photon_statistics("sase", NBAR, 1, n_max=1500),
         "SASE, M = 2": fel_photon_statistics("sase", NBAR, 2, n_max=1500),
         "SASE, M = 8": fel_photon_statistics("sase", NBAR, 8, n_max=1500),
         "SASE, M = 20": fel_photon_statistics("sase", NBAR, 20, n_max=1500),
         "seeded": fel_photon_statistics("seeded", NBAR, n_max=1500)}
n = np.arange(1501)
for name, c in cases.items():
    p = c["pn"]
    print(f"{name:13s}: sum {p.sum():.10f}, mean {p @ n:7.3f}, g2 = {c['g2']:.6f} (theory {c['g2_theory']:.6f}), "
          f"relative photon-number spread {np.sqrt(p @ n**2 - (p @ n) ** 2) / (p @ n):.3f}")

fig, ax = plt.subplots()
for name in ("SASE, M = 1", "SASE, M = 8", "seeded"):
    ax.plot(n[:200], cases[name]["pn"][:200], label=f"{name} (g2 = {cases[name]['g2']:.3f})")
ax.set(xlabel="photons per pulse in the window", ylabel="probability", title=f"FEL photon statistics, mean {NBAR:.0f} photons")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. The chaotic-source model
#
# `ChaoticSource(n_modes, mean_photons)` describes SASE pulses as $M$ equally weighted chaotic modes. It gives the
# negative binomial photon law (an independent implementation of the one above), the Gamma law of the pulse energy,
# whose relative spread is $1/\sqrt M$, and the same intensity statistics as an ensemble on the library's generalized
# ensemble core (Gauss-Laguerre nodes, exact for polynomial moments). `degeneracy` counts the photons per coherence cell.

# %%
src8 = ChaoticSource(8.0, NBAR)
nb_diff = np.max(np.abs(src8.photon_distribution(1500) - cases["SASE, M = 8"]["pn"]))
ens = src8.ensemble(16)
g2_ens = ens.average(lambda m: m["intensity"] ** 2) / ens.average(lambda m: m["intensity"]) ** 2
print(f"ChaoticSource vs fel_photon_statistics, M = 8: largest difference of the photon laws {nb_diff:.1e}")
print(f"g2 = 1 + 1/M = {src8.g2():.6f}; from the photon law {g2_from_pn(src8.photon_distribution(1500)):.6f}; "
      f"from the 16-node intensity ensemble {g2_ens:.6f}")

energies = np.linspace(1e-4, 20.0, 8001) * NBAR             # wide enough for the exponential tail of M = 1
spreads = {}
for M in (1.0, 3.0, 8.0, 30.0):
    pdf = ChaoticSource(M, NBAR).intensity_distribution(energies)
    mean = np.trapezoid(energies * pdf, energies)
    spreads[M] = np.sqrt(np.trapezoid((energies - mean) ** 2 * pdf, energies)) / mean
print("relative spreads of the pulse energy: " + ", ".join(f"M = {M:.0f}: {s_:.3f} (1/sqrt M = {1 / np.sqrt(M):.3f})"
                                                         for M, s_ in spreads.items()))

bright = ChaoticSource(30.0, 1e12)
print(f"a pulse of 1e12 photons in 30 longitudinal modes (bandwidth x duration = 30), one transverse mode: "
      f"{bright.degeneracy(bandwidth=30.0, duration=1.0):.1e} photons per coherence cell")

# %% [markdown]
# The pulse-energy laws as the `intensity_law` view draws them from `src8`: the gamma law of shape $M$ for the
# source's $M = 8$ and for $M$ = 1, 3 and 30 beside it, in units of the mean, each with its relative spread
# $1/\sqrt M$ (the spreads printed above); coherent light is the line at the mean.

# %%
viz.mechanism(src8, "intensity_law", modes=(1, 3, 30))

# %% [markdown]
# ## 3. Counting modes with Hanbury Brown and Twiss
#
# The HBT contrast $g^{(2)}(0) - 1 = 1/M$ counts the modes. A detector that integrates over `resolution_modes` further
# modes (finite time or pixel resolution) lowers the measured contrast by that factor; `mode_number_from_contrast`
# inverts a contrast and states the bias the resolution introduces. The validation suite holds the numbers Gorobtsov et
# al. report. `seeded_vs_sase` compares the two kinds of pulses. A seeded FEL approaches laser statistics, so its
# contrast is the lower one. Written as a chaotic source, its residual contrast corresponds to an apparent mode number
# $1/{\rm contrast}$; that number measures the residual intensity fluctuations, not longitudinal modes (a seeded pulse
# has nearly one).

# %%
ds = get_benchmark("gorobtsov2018")
q = ds.quantities
print(f"{ds.paper}")
for key in ("contrast_sase", "contrast_seeded", "modes_sase"):
    print(f"  {key:16s} {q[key]['value']:6.3f}  ({q[key]['note']})")
sase = mode_number_from_contrast(q["contrast_sase"]["value"])
print(f"\nSASE: contrast {q['contrast_sase']['value']} -> M = {sase['n_modes']:.2f} (reported about {q['modes_sase']['value']:.0f})")
src = ChaoticSource(sase["n_modes"], 1e4)
for res in (1.0, 2.0, 4.0):
    measured = hbt_contrast(src, resolution_modes=res)["contrast"]
    naive = mode_number_from_contrast(measured)["n_modes"]
    corrected = mode_number_from_contrast(measured, resolution_modes=res)
    print(f"detector averaging over {res:.0f} mode(s): measured contrast {measured:.4f}; naive M = {naive:.1f}, "
          f"corrected M = {corrected['n_modes']:.2f} (bias {corrected['resolution_bias']:.1f})")
seeded = fel_photon_statistics("seeded", 1e4, n_max=11000)
cmp = seeded_vs_sase(ChaoticSource(1 / q["contrast_seeded"]["value"], 1e4), ChaoticSource(1 / q["contrast_sase"]["value"], 1e4))
print(f"\nseeded_vs_sase: contrast {cmp['contrast_seeded']:.3f} (seeded) against {cmp['contrast_sase']:.3f} (SASE), ratio "
      f"{cmp['contrast_ratio']:.2f}; seeded closer to a laser: {cmp['seeded_closer_to_laser']}")
print(f"  note: {cmp['note']}")
print(f"apparent mode number of the seeded pulses 1/{q['contrast_seeded']['value']} = {1 / q['contrast_seeded']['value']:.0f}; "
      f"g2 of a fully coherent pulse = {seeded['g2']:.6f}")

# %% [markdown]
# ## 4. Why the statistics matter: multiphoton processes
#
# An $n$-photon process (two-photon absorption, nonlinear ionization) has a rate $\propto I^n$. Averaged over chaotic pulses
# it is boosted by $g^{(n)} = \langle I^n\rangle/\langle I\rangle^n = \Gamma(M+n)/(\Gamma(M)M^n)$ relative to coherent pulses of
# the same mean intensity: $n!$ for one mode. `strong_field.intensity_ensemble_rate` averages any rate law over the
# source's ensemble, and `compound_electron_distribution` gives the counts of the products (a compound Poisson law),
# whose Fano factor exceeds one and whose tail holds far more large events than a Poisson law of the same mean. The
# ensemble's $n$ Gauss-Laguerre nodes average every polynomial of degree up to $2n - 1$ exactly, so 24 nodes give the
# moments exactly. The tail of a count distribution is not a polynomial average. `ChaoticSource.ensemble` documents
# how many nodes it needs: for one mode and a two-photon law, 24 nodes miss $P(k = 25)$ by 36 % and 160 reach $10^{-5}$.
# We use 160 for the counts and show the 24-node tail beside it.

# %%
print(f"{'M':>4s} {'n':>2s} {'boost <I^n>/<I>^n':>18s} {'Gamma law':>10s} {'intensity_correlation_orders':>29s}")
boosts = {}
for M in (1.0, 3.0, 8.0):
    e = ChaoticSource(M, 1.0).ensemble(24)
    for order in (2, 3):
        b = intensity_ensemble_rate(lambda I, order=order: I**order, e)["boost"]
        closed = np.exp(gammaln(M + order) - gammaln(M) - order * np.log(M))
        orders = intensity_correlation_orders([order], n_modes=int(M), statistics="twin_beam")[0]
        boosts[(M, order)] = (b, closed, orders)
        print(f"{M:4.0f} {order:2d} {b:18.6f} {closed:10.6f} {orders:29.6f}")

print("\ntwo-photon process with 2 products per pulse at the mean intensity (rate 2 I^2):")
counts = {}
for M in (1.0, 3.0, 8.0):
    e = ChaoticSource(M, 1.0).ensemble(160)       # moments need few nodes; the tail of the counts needs many
    d = compound_electron_distribution(lambda I: 2.0 * I**2, e, k_max=3000)   # the M = 1 tail is long
    tail = extreme_event_probability(d, 12)
    g2, g4 = (np.exp(gammaln(M + k) - gammaln(M) - k * np.log(M)) for k in (2, 4))
    fano_closed = 1 + 2.0 * (g4 - g2**2) / g2
    counts[M] = (d, tail, fano_closed)
    print(f"  M = {M:.0f}: mean {d['mean']:.4f} (2 g2 = {2 * g2:.4f}), Fano factor {d['fano']:.4f} (closed form {fano_closed:.4f}), "
          f"P(k >= 12) = {tail['probability']:.2e}, {tail['enhancement']:.0f} times the Poisson value; truncated mass {d['truncated_mass']:.0e}")

d24 = compound_electron_distribution(lambda I: 2.0 * I**2, ChaoticSource(1.0, 1.0).ensemble(24), k_max=3000)
p25 = (d24["distribution"][25], counts[1.0][0]["distribution"][25])
print(f"M = 1, P(k = 25): 24 nodes {p25[0]:.4e}, 160 nodes {p25[1]:.4e} ({100 * (p25[0] / p25[1] - 1):.0f} % apart); "
      f"means {d24['mean']:.12f} and {counts[1.0][0]['mean']:.12f}")

fig, ax = plt.subplots()
for M in (1.0, 3.0, 8.0):
    d = counts[M][0]
    ax.semilogy(d["k"][:30], d["distribution"][:30], "o-", ms=3, label=f"SASE, M = {M:.0f} (Fano {d['fano']:.2f})")
ax.semilogy(d["k"][:30], d["poisson_reference"][:30], "k--", label="Poisson of the M = 8 mean")
ax.set(xlabel="products per pulse", ylabel="probability", ylim=(1e-9, 1), title="counts of a two-photon process under SASE")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# $g^{(2)} = 1 + 1/M$ from the photon laws, the source model and the ensemble; the two negative-binomial implementations
# agree; the pulse-energy spread is $1/\sqrt M$; the HBT inversion returns the reported mode number and removes the
# resolution bias; seeded pulses have the lower contrast; the multiphoton boosts equal the Gamma-law moments and the
# library's intensity moments; the compound counts have the closed-form mean and Fano factor, and 24 nodes give the same
# mean but miss the single-mode tail.

# %%
for name, c in cases.items():
    assert abs(c["g2"] - c["g2_theory"]) < 1e-6 and abs(c["pn"].sum() - 1) < 1e-9
assert nb_diff < 1e-12 and abs(g2_ens - 1.125) < 1e-12 and abs(src8.g2() - 1.125) < 1e-15
assert all(abs(s - 1 / np.sqrt(M)) < 2e-3 for M, s in spreads.items())
assert abs(sase["n_modes"] - q["modes_sase"]["value"]) / q["modes_sase"]["value"] < 0.25
for res in (1.0, 2.0, 4.0):
    measured = hbt_contrast(src, resolution_modes=res)["contrast"]
    assert abs(mode_number_from_contrast(measured, resolution_modes=res)["n_modes"] - sase["n_modes"]) < 1e-9
assert q["contrast_seeded"]["value"] < q["contrast_sase"]["value"] and abs(seeded["g2"] - 1) < 1e-6
assert cmp["seeded_closer_to_laser"] and abs(cmp["contrast_ratio"] - 0.035 / 0.12) < 1e-12
for (M, order), (b, closed, orders) in boosts.items():
    assert abs(b - closed) < 1e-9 and abs(orders - closed) < 1e-9
assert abs(boosts[(1.0, 3)][0] - 6.0) < 1e-9
for M, (d, tail, fano_closed) in counts.items():
    g2 = np.exp(gammaln(M + 2) - gammaln(M) - 2 * np.log(M))
    assert abs(d["mean"] - 2 * g2) < 1e-3 and abs(d["fano"] - fano_closed) / fano_closed < 1e-3 and tail["enhancement"] > 10
assert abs(d24["mean"] - counts[1.0][0]["mean"]) < 1e-9 and abs(p25[0] / p25[1] - 1) > 0.3
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - SASE pulses are chaotic: negative binomial photon numbers, Gamma-law pulse energies with spread $1/\sqrt M$, and
#   $g^{(2)}(0) = 1 + 1/M$; seeded pulses approach the coherent statistics of their seed, so their HBT contrast is the
#   lower one.
# - The HBT contrast counts the modes once the detector's resolution is accounted for; the reported SASE contrast of
#   0.12 corresponds to about eight modes.
# - Chaotic statistics boost an $n$-photon process by $\Gamma(M+n)/(\Gamma(M)M^n)$, $n!$ for a single mode, and fill the tail
#   of its product counts.
# - Next: X-ray photon pairs from parametric down-conversion ([8.10](10_xray_parametric_down_conversion.ipynb)). Driver statistics in strong-field physics:
#   [chapter 1](../01_bright_squeezed_vacuum/README.md) and [chapter 6](../06_strong_field_quantum_optics/README.md).
