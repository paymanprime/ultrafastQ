# %% [markdown]
# A hard X-ray photon can split in a crystal into two photons whose energies add up to the pump's, $E_s + E_i = E_p$.
# The nonlinearity comes from the electrons of the crystal and is tiny, and phase matching uses a reciprocal-lattice
# vector, so the pump is set close to a Bragg reflection. Conversion efficiencies are of order $10^{-11}$ to $10^{-14}$
# per pump photon. The output is a two-mode squeezed vacuum at very small gain $r$: pairs are rare, but each detected
# idler photon heralds a signal photon, and the heralded X-ray photon is non-classical (sub-Poissonian, with a negative
# Wigner function at the origin). Shwartz et al. observed the down-conversion and its phase matching (Phys. Rev. Lett.
# 109, 013602 (2012)), and Sofer et al. used the heralded photons for quantum-enhanced X-ray detection (Phys. Rev. X 9,
# 031033 (2019)); the validation suite holds both as records.
#
# **You will learn**
# - pair rates and energy conservation with `xray_spdc_rates`;
# - the two-mode squeezed vacuum with $\mathrm{sinc}^2$ phase matching, `xray_pair_source`, and its refusal when no pair
#   is made;
# - the heralded X-ray photon: herald probability, mean photon number, Fano factor, Wigner function and the numerical
#   report of its signed-Gaussian representation;
# - how detector efficiency and gain degrade the heralded state.
#
# Library modules used: `ultrafastq.xray_qo`, `ultrafastq.nongaussian` (through the heralded state), `ultrafastq.benchmarks`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.measure import ClickDetector
from ultrafastq.xray_qo import xray_pair_source, xray_spdc_rates
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
for key in ("shwartz2012", "sofer2019"):
    ds = get_benchmark(key)
    print(f"{key}: {ds.paper}, {ds.reference} (doi:{ds.doi}); " + "; ".join(v["note"] for v in ds.quantities.values()))

# %% [markdown]
# ## 1. How many pairs?
#
# `xray_spdc_rates(pump_photons_per_pulse, conversion_efficiency, pump_energy_kev, signal_fraction)` multiplies the
# pump photons by the conversion efficiency $\eta$ and splits the pump energy. The pairs are spread over $K$ pairs of
# signal and idler modes (`mode_pairs`), each a two-mode squeezed vacuum of parameter $r$ with
# $K\sinh^2 r = \eta N_{\rm pump}$, so $r = \mathrm{asinh}\sqrt{\eta N_{\rm pump}/K}$ grows with the pump's photons per
# mode pair. The signal-idler cross-correlation of the two beams, for background-free pairs, is
# $g^{(2)}_{si} = 1 + 1/K + 1/N_{\rm pairs}$: $1 + 1/N_{\rm pairs}$ for the many modes of a real source, and
# $2 + 1/N_{\rm pairs}$ for a single mode pair. Without `mode_pairs` the function takes one mode pair per pump photon
# ($K = N_{\rm pump}$, a pump of one photon per mode), for which $r \approx \sqrt{\eta}$ whatever the pump. Two sources
# at 15 keV: an XFEL pulse of $10^{12}$ photons, and one second of a synchrotron beam of $10^{11}$ photons; then the
# same XFEL pulse with its pairs in $10^6$ mode pairs and in one.

# %%
for label, n_pump in (("XFEL pulse, 1e12 photons", 1e12), ("synchrotron, 1 s at 1e11 photons/s", 1e11)):
    for eta in (1e-11, 1e-12, 1e-13):
        r = xray_spdc_rates(n_pump, conversion_efficiency=eta, pump_energy_kev=15.0, signal_fraction=0.5)
        print(f"{label:36s} eta = {eta:.0e}: {r['pairs_per_pulse']:8.3f} pairs, r = {r['squeeze_parameter']:.1e}, "
              f"g2_si = {r['g2_cross_estimate']:8.2f}")
modes = {}
for k_modes in (1e6, 1.0):
    modes[k_modes] = xray_spdc_rates(1e12, conversion_efficiency=1e-12, mode_pairs=k_modes)
    m = modes[k_modes]
    print(f"XFEL pulse, eta = 1e-12, {k_modes:.0e} mode pairs: {m['pairs_per_mode_pair']:.0e} pairs per mode pair, "
          f"r = {m['squeeze_parameter']:.2e}, g2_si = {m['g2_cross_estimate']:.2f}")
r = xray_spdc_rates(1e12, conversion_efficiency=1e-12, pump_energy_kev=15.0, signal_fraction=0.6)
print(f"\nnon-degenerate split: signal {r['signal_energy_kev']} keV + idler {r['idler_energy_kev']} keV = 15 keV")

# %% [markdown]
# The pair source as a setup: the 15 keV pump of an XFEL (the pump of `xray_spdc_rates`) splits in the crystal of
# `xray_pair_source` into a signal and an idler photon, here at the gain $r = 0.3$ of §2 and §3 (an illustration:
# the conversion efficiencies above give $r \approx 10^{-6}$), and a click of the idler detector, of efficiency 1 in
# §3, heralds the signal, which leaves open.

# %%
viz.setup(viz.modelled("XFEL pump", by="ultrafastq.xray_qo.xray_spdc_rates", glyph="fel_undulator",
                       gives=("harmonic",), pump_energy_kev=15.0),
          viz.sources.xray_pairs(0.3), [viz.arm(name="signal"), viz.arm(ClickDetector(efficiency=1.0))])

# %% [markdown]
# ## 2. Phase matching
#
# `xray_pair_source(gain, phase_mismatch, length)` models the pair as a two-mode squeezed vacuum whose effective gain
# carries the phase matching of a crystal of length $L$: $r_{\rm eff} = r\,\mathrm{sinc}(\Delta k L/2)$, so the pair number
# $\sinh^2 r_{\rm eff}$ follows $\mathrm{sinc}^2$ at small gain. We use the gain $r = 0.3$ of the validation record, much larger
# than a real X-ray source, so that multi-pair effects are visible; section 4 returns to realistic gains. At exactly
# $\Delta kL = 2\pi$ no pair is made, and the library refuses to herald.

# %%
dk = np.linspace(0.0, 6.2, 63)
pairs = np.array([xray_pair_source(0.3, phase_mismatch=d)["pairs_per_shot"] for d in dk])
reff = np.array([xray_pair_source(0.3, phase_mismatch=d)["effective_gain"] for d in dk])
sinc2 = np.sinc(dk / (2 * np.pi)) ** 2
print(f"effective gain vs 0.3 sinc(dk L/2): largest difference {np.max(np.abs(reff - 0.3 * np.sinc(dk / (2 * np.pi)))):.1e}")
print(f"pair number at dk L = 6 relative to perfect matching: {xray_pair_source(0.3, phase_mismatch=6.0)['pairs_per_shot'] / pairs[0]:.4f}")
try:
    xray_pair_source(0.3, phase_mismatch=2 * np.pi)
except ValueError as exc:
    print(f"phase mismatch 2 pi refused: {exc}")

fig, ax = plt.subplots()
ax.plot(dk, pairs / pairs[0], lw=2, label=r"$\sinh^2 r_{\rm eff}$ / matched")
ax.plot(dk, sinc2, "k--", lw=1, label=r"$\mathrm{sinc}^2(\Delta k L/2)$")
ax.set(xlabel=r"phase mismatch $\Delta k L$", ylabel="relative pair number", title="phase matching of X-ray down-conversion")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 3. The heralded X-ray photon
#
# A click of the idler detector (efficiency 1 here) heralds the signal. Its photon number is the thermal law of the
# pair without its vacuum term, $p_n \propto \tanh^{2n} r$ for $n \ge 1$: a single photon with a small multi-pair admixture.
# The returned dictionary carries the herald probability, the heralded mean photon number $1/(1 - \tanh^2 r)$, the Fano
# factor $\sinh^2 r$ (below one: sub-Poissonian) and the Wigner function at the origin,
# $W(0) = -(1/\pi)(1 - \tanh^2 r)/(1 + \tanh^2 r)$ (negative: no classical description). The state itself is a signed
# sum of Gaussians, whose `numerical_report` states whether the representation is numerically usable.

# %%
xp = xray_pair_source(0.3)
t2 = np.tanh(0.3) ** 2
print(f"pairs per shot {xp['pairs_per_shot']:.5f} (sinh^2 0.3 = {np.sinh(0.3) ** 2:.5f}); herald probability {xp['herald_probability']:.5f}")
print(f"heralded mean photon number {xp['heralded_mean_photons']:.6f} (1/(1 - tanh^2 r) = {1 / (1 - t2):.6f})")
print(f"Fano factor {xp['heralded_fano']:.5f} -> sub-Poissonian: {xp['sub_poissonian']}")
print(f"W(0) = {xp['wigner_origin']:.6f} (closed form {-(1 - t2) / (1 + t2) / np.pi:.6f}) -> photon-like: {xp['photon_like']}")
state = xp["heralded_state"]
print("numerical report:", {k: v for k, v in state.numerical_report().items() if k in ("n_components", "norm_deviation", "usable")})

# %% [markdown]
# The heralded signal at $r = 0.3$, as the `phase_space` view draws the signed sum of Gaussians: a single photon's
# ring with a negative centre, $\pi W(0, 0) = -0.84$ on the view's grid (the closed form $-0.8436$), against the
# vacuum's circle (dashed). The cuts below show how multi-pair events fill the hole as the gain grows.

# %%
viz.mechanism(state, "phase_space")

# %%
x = np.linspace(-3.5, 3.5, 141)
fig, ax = plt.subplots()
for gain in (0.1, 0.3, 0.6, 1.0):
    s = xray_pair_source(gain)["heralded_state"]
    ax.plot(x, s.wigner(x, np.array([0.0]))[:, 0], label=f"$r = {gain}$")
ax.axhline(-1 / np.pi, color="k", ls=":", lw=1, label=r"$|1\rangle$: $-1/\pi$")
ax.set(xlabel="$x$ (at $p = 0$)", ylabel="$W(x, 0)$", title="multi-pair events fill the hole")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. Gain and detector efficiency
#
# At realistic X-ray gains the heralded state is a single photon to the precision of the numbers: at $r = 10^{-3}$
# ($10^{-6}$ pairs per mode) the Fano factor is $10^{-6}$ and $W(0) = -1/\pi$. An idler detector of efficiency $\eta$ lowers
# the herald probability in proportion and, because multi-pair events click more easily, slightly raises the heralded
# photon number; the Wigner function stays negative. A detector that clicks with probability $1 - (1-\eta)^n$ on $n$
# photons heralds the law $p_n \propto \lambda^n - \mu^n$, with $\lambda = \tanh^2 r$ and $\mu = \lambda(1 - \eta)$. The
# dictionary's `heralded_fano` is the Fano factor of that law: it rises from $\sinh^2 r$ at $\eta = 1$ toward
# $2\lambda/(1 - \lambda^2)$ as $\eta \to 0$, and the state's own mean photon number is the mean of the same law.

# %%
for gain in (1e-3, 1e-2, 0.1):
    s = xray_pair_source(gain)
    print(f"r = {gain:6.0e}: pairs {s['pairs_per_shot']:.2e}, Fano {s['heralded_fano']:.2e}, W(0) = {s['wigner_origin']:.6f} "
          f"(-1/pi = {-1 / np.pi:.6f})")
eff, law = {}, {}
n_law = np.arange(4000)
for eta in (1.0, 0.5, 0.1):
    s = xray_pair_source(0.3, efficiency=eta)
    eff[eta] = s
    p_law = t2**n_law * (1 - (1 - eta) ** n_law)
    p_law = p_law / p_law.sum()
    m_law = p_law @ n_law
    law[eta] = (m_law, (p_law @ n_law**2 - m_law**2) / m_law)
    print(f"idler efficiency {eta:3.1f}: herald probability {s['herald_probability']:.5f}, heralded mean photons "
          f"{s['heralded_mean_photons']:.4f} (law {law[eta][0]:.4f}), Fano factor {s['heralded_fano']:.4f} "
          f"(law {law[eta][1]:.4f}), W(0) = {s['wigner_origin']:.4f}")
print(f"Fano factor as the idler efficiency goes to zero: 2 lambda/(1 - lambda^2) = {2 * t2 / (1 - t2**2):.4f}")

# %% [markdown]
# ## Checks
#
# Energy conservation, the pair rate and the squeeze parameter of its mode pairs; the $\mathrm{sinc}^2$ law of the effective gain and the refusal at zero gain; the
# heralded state's mean photon number, Fano factor and Wigner origin against their closed forms; a single photon at
# realistic gain; the herald probability falls with the idler efficiency while the heralded state stays non-classical,
# and the Fano factor and mean follow the efficiency-weighted law.

# %%
r = xray_spdc_rates(1e12, conversion_efficiency=1e-12, pump_energy_kev=15.0, signal_fraction=0.6)
assert abs(r["signal_energy_kev"] + r["idler_energy_kev"] - 15.0) < 1e-12 and abs(r["pairs_per_pulse"] - 1.0) < 1e-12
assert abs(r["squeeze_parameter"] - 1e-6) < 1e-18 and abs(r["g2_cross_estimate"] - (2.0 + 1e-12)) < 1e-14
assert r["mode_pairs"] == 1e12 and abs(r["mode_pairs"] * np.sinh(r["squeeze_parameter"]) ** 2 - r["pairs_per_pulse"]) < 1e-9
assert abs(modes[1.0]["squeeze_parameter"] - np.arcsinh(1.0)) < 1e-12 and abs(modes[1.0]["g2_cross_estimate"] - 3.0) < 1e-12
assert abs(modes[1e6]["squeeze_parameter"] - 1e-3) < 1e-9 and abs(modes[1e6]["g2_cross_estimate"] - 2.0) < 2e-6
assert np.max(np.abs(reff - 0.3 * np.sinc(dk / (2 * np.pi)))) < 1e-15
assert np.allclose(pairs, np.sinh(reff) ** 2, rtol=1e-12)
assert xray_pair_source(0.3, phase_mismatch=6.0)["pairs_per_shot"] < 0.05 * pairs[0]
assert abs(xp["heralded_mean_photons"] - 1 / (1 - t2)) < 1e-9 and abs(xp["heralded_fano"] - np.sinh(0.3) ** 2) < 1e-9
assert abs(xp["wigner_origin"] + (1 - t2) / (1 + t2) / np.pi) < 1e-9 and xp["sub_poissonian"] and xp["photon_like"]
assert state.numerical_report()["usable"]
small = xray_pair_source(1e-3)
assert abs(small["wigner_origin"] + 1 / np.pi) < 1e-6 and small["heralded_fano"] < 2e-6
assert eff[1.0]["herald_probability"] > eff[0.5]["herald_probability"] > eff[0.1]["herald_probability"]
assert eff[0.1]["heralded_mean_photons"] > eff[1.0]["heralded_mean_photons"] and all(s["wigner_origin"] < 0 for s in eff.values())
for eta, s in eff.items():
    assert abs(s["heralded_mean_photons"] - law[eta][0]) < 1e-9 and abs(s["heralded_fano"] - law[eta][1]) < 1e-12
assert eff[1.0]["heralded_fano"] < eff[0.5]["heralded_fano"] < eff[0.1]["heralded_fano"] < 2 * t2 / (1 - t2**2)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - X-ray down-conversion delivers about one pair per $10^{12}$ pump photons; the pairs conserve energy and follow the
#   crystal's $\mathrm{sinc}^2$ phase matching.
# - An idler click heralds a sub-Poissonian signal photon with a negative Wigner function; multi-pair events and an
#   inefficient idler detector fill the Wigner hole and raise the Fano factor, and at realistic gains the heralded state
#   is a single photon.
# - Next: imaging the pairs on an area detector, the entanglement witness, and ghost imaging with X-rays ([8.11](11_xray_pair_imaging.ipynb)). Photon
#   pairs from strong-field processes: [chapter 2](../02_quantum_hhg/README.md).
