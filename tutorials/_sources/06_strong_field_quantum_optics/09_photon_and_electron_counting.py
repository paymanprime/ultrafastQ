# %% [markdown]
# Two read-outs make the quantum side of strong-field physics measurable shot by shot. The **IR photon-counting
# spectrometer** records the driver's photon-number distribution after the interaction: the photons the matter took
# show up as a depletion of the driver (Gonoskov et al. 2016; Tsatrafyllis et al. 2017).
# **Electron counting** records how many electrons each shot frees: under a fluctuating driver the count is a
# compound-Poisson variable, Poissonian at fixed intensity and mixed over the shots, with extreme events that a
# coherent driver never produces (Heimerl et al., Nat. Phys. 20, 945 (2024): up to 65 electrons in one pulse at a mean
# of 0.27).
#
# **You will learn**
# - how the library propagates a coherent driver coupled to an emitter in the displaced frame and reads its photon
#   distribution back in the lab frame;
# - how a photon-number-resolving detector distorts that distribution and how it is unfolded;
# - how to build electron-number distributions over an intensity ensemble, with their Fano factors, extreme-event
#   probabilities and truncation diagnostics, and three routes that agree on them.
#
# Library modules used: `ultrafastq.strong_field` (`DepletedDriver`, `ir_photon_counting`,
# `compound_electron_distribution`, `extreme_event_probability`, `intensity_ensemble_rate`), `ultrafastq.measure`,
# `ultrafastq.ensembles`, `ultrafastq.theory`, `ultrafastq.expdata.nanotip_bsv_emission`, `ultrafastq.viz`.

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
# ## 1. A depleted driver in the displaced frame
#
# `DepletedDriver` is a coherent mode $|\alpha\rangle$ of frequency $\omega_c$ coupled with strength $g$ to a two-level
# emitter of splitting $\delta$, $H = \omega_c a^\dagger a + \tfrac{\delta}{2}\sigma_z + g\,\sigma_x(a + a^\dagger)$
# (units of $\omega_c$, coupling switched on at $t = 0$). In the frame displaced by $\alpha$ the emitter sees the
# classical field $2g\,\mathrm{Re}(\alpha e^{-i\omega_c t})$ and the field mode only carries the quantum fluctuations,
# which keeps the Fock space small even for a bright driver; the state is transformed back to the lab frame at the end
# (`hybrid.FrameTransform`). The lab Hamiltonian is static, so its energy is conserved: the run reports the
# conservation error as the check of the frame bookkeeping.

# %%
from ultrafastq.strong_field import DepletedDriver

drv = DepletedDriver(alpha=3.0, g=0.02, delta=1.2, n_fock=48, pts_per_cycle=80)
out = drv.run()
print(f"initial mean photon number {out['initial_mean']:.3f}, after {drv.n_cycles:g} cycles {out['mean_photons']:.4f} "
      f"(depletion {out['depletion']:.4f} photons)")
print(f"emitter excitation {out['emitter_excitation']:.4f}, lab-energy conservation {out['energy_conservation']:+.1e} "
      f"(units of omega_c), population of the top Fock state {out['top_fock_population']:.1e}")
cap = drv.capability()
inside, why = cap.in_regime(n_fock=drv.n_fock, top_fock_population=out["top_fock_population"])
print(f"capability {cap.engine}: provides {sorted(cap.provides)}, regime {dict(cap.regime)}, flags {cap.flags}")
print(f"this run inside the declared regime: {inside} {why}")

# %% [markdown]
# The measurement as a setup: the depleted driver of this section, a coherent mode of $\alpha = 3$ coupled to a
# two-level emitter (`DepletedDriver` at its defaults, $g$ = 0.02 and $\delta$ = 1.2), read by the
# photon-number-resolving detector of section 2, which section 2 applies to the same driver at $\alpha = 2$.

# %%
from ultrafastq.measure import PNRDetector

viz.setup(drv, PNRDetector(efficiency=0.9))

# %% [markdown]
# The energy error is a property of the time step; halving the step reduces it. The capability record states the
# domain: a closed system, one emitter, and a Fock space whose top state stays empty.

# %%
finer = DepletedDriver(alpha=3.0, g=0.02, delta=1.2, n_fock=48, pts_per_cycle=160).run()
print(f"energy conservation: {out['energy_conservation']:+.2e} at 80 points per cycle, "
      f"{finer['energy_conservation']:+.2e} at 160")

scan = {g: DepletedDriver(alpha=3.0, g=g, delta=1.2, n_fock=48, pts_per_cycle=80).run() for g in (0.01, 0.02, 0.05)}
for g, o in scan.items():
    print(f"g = {g:4.2f}: depletion {o['depletion']:.4f} photons, emitter excitation {o['emitter_excitation']:.4f}, "
          f"energy error {o['energy_conservation']:+.1e}")

# %%
n = np.arange(drv.n_fock)
fig, ax = plt.subplots()
ax.plot(n, scan[0.02]["poisson_reference"], "k--", lw=1, label="Poisson, $|\\alpha|^2 = 9$ (before)")
ax.plot(n, scan[0.02]["photon_distribution"], "o-", ms=3, label="after, g = 0.02")
ax.plot(n, scan[0.05]["photon_distribution"], "s-", ms=3, label="after, g = 0.05")
ax.set(xlim=(0, 25), xlabel="driver photon number n", ylabel="P(n)", title="the driver after the interaction")
ax.legend()
fig.tight_layout()

# %% [markdown]
# At the stronger coupling the emitter is driven through half a Rabi cycle, takes up to one photon and leaves the
# driver as a mixture of $|\alpha\rangle$ and a photon-subtracted state: the distribution shifts by up to one photon.
#
# ## 2. Reading the photons with a real detector
#
# `ir_photon_counting(driver, pnr_detector, n_max)` applies a photon-number-resolving detector (`measure.PNRDetector`:
# Gaussian number resolution, here with its default 0.3 photons; the efficiency enters the detector's own
# `measured_distribution`, not the assignment matrix) as a confusion matrix, then unfolds the reported distribution
# back to the incident one (Tikhonov-regularized inversion, with a report of the condition number and the residual).

# %%
from ultrafastq.measure import PNRDetector
from ultrafastq.strong_field import ir_photon_counting

res = ir_photon_counting(DepletedDriver(alpha=2.0, g=0.02, n_fock=32), PNRDetector(efficiency=0.9), n_max=31)
true = res["photon_distribution"][:32]
unfold_err = float(np.abs(res["unfolded_distribution"] - true).max())
print(f"largest |reported - incident| = {np.abs(res['reported_distribution'] - true).max():.3f}")
print(f"largest |unfolded - incident| = {unfold_err:.1e}")
print("unfolding report:", res["unfolding"])

# %% [markdown]
# The detector's POVM as the `povm_elements` view draws it, with the efficiency and the resolution together: the
# probability $\Pi_k(n)$ that $n$ incident photons give the outcome $k$ through the efficiency 0.9 and a Gaussian
# number resolution of 0.3 photons, and the elements of the outcomes 0, 4, 8 and 12, with the sum over all 13
# outcomes, one at every $n$. The confusion matrix that `ir_photon_counting` inverts holds the resolution alone (the
# paragraph above).

# %%
viz.mechanism(PNRDetector(efficiency=0.9), "povm_elements")

# %% [markdown]
# The unfolding as `viz.draw` draws its report: the reported distribution (bars) and the unfolded one (points), by
# Tikhonov's regularization with $\lambda = 10^{-6}$, with the condition number 1.24 and the residual
# $9\times10^{-9}$. The badge reads "? no validity statement": the report states none.

# %%
viz.draw(res["unfolding"])

# %% [markdown]
# ## 3. Electron counting under a fluctuating driver
#
# For an $N$-photon emission process the mean electron number of a shot of intensity $I$ is
# $\lambda(I) = c\,I^N$, and the count is Poissonian at fixed $\lambda$. Over a driver's intensity ensemble,
# `compound_electron_distribution(rate_law, ensemble, k_max)` gives $P(k) = \sum_w P_{\rm Poisson}(k; \lambda(I_w))$
# for $k \le$ `k_max`, its mean and Fano factor (the exact moments of the compound law, $\sum_w w\lambda_w$ and
# $1 + (\sum_w w\lambda_w^2 - \langle\lambda\rangle^2)/\langle\lambda\rangle$, which do not depend on `k_max`), and what
# the truncation loses: the probability mass beyond `k_max` and the shares of the first and second moments it carries,
# with `complete` when both shares stay below $10^{-3}$. The ensembles are Gauss-gamma quadratures
# (`ensembles.gauss_gamma_nodes(shape, mean, n)`): shape 1/2 for single-mode BSV, 1 for thermal light. Heimerl et al.'s
# operating point: $N = 4$ and a mean of 0.27 electrons per shot.

# %%
from ultrafastq.ensembles import gauss_gamma_nodes
from ultrafastq.strong_field import compound_electron_distribution, extreme_event_probability
from scipy.special import gammaln

N_order, mean_e = 4, 0.27
dists = {}
for name, shape in (("BSV (1 mode)", 0.5), ("thermal", 1.0)):
    ens = gauss_gamma_nodes(shape, 1.0, 512)
    moment = float(np.exp(gammaln(shape + N_order) - gammaln(shape) - N_order * np.log(shape)))   # <I^N>/<I>^N
    c = mean_e / moment
    d = compound_electron_distribution(lambda I, c=c: c * I**N_order, ens, k_max=10000)
    g2_exact = float(np.exp(gammaln(shape + 2 * N_order) + gammaln(shape) - 2 * gammaln(shape + N_order)))
    d.update(ensemble_mean=float(ens.average(lambda m, c=c: c * m["intensity"] ** N_order)),
             fano_exact=1 + mean_e * (g2_exact - 1), extreme=extreme_event_probability(d, 30))
    dists[name] = d
    print(f"{name:13s}: mean {d['mean']:.5f} (ensemble average {d['ensemble_mean']:.5f}), Fano {d['fano']:.2f} "
          f"(closed form {d['fano_exact']:.2f}); beyond k = 10000: mass {d['truncated_mass']:.1e}, "
          f"second-moment share {d['truncated_second_moment_share']:.1e}, complete {d['complete']}")
    print(f"{'':15s}P(k >= 30) = {d['extreme']['probability']:.3e}, Poisson at the same mean "
          f"{d['extreme']['poisson_probability']:.1e}")
const = compound_electron_distribution(lambda I: 3.0, gauss_gamma_nodes(0.5, 1.0, 32), k_max=60)
print(f"a rate that does not depend on the intensity: Fano {const['fano']:.6f} (Poisson)")
c_bsv = mean_e / 105.0                                       # <I^4> = 7!! = 105 for single-mode BSV
short = compound_electron_distribution(lambda I: c_bsv * I**N_order, gauss_gamma_nodes(0.5, 1.0, 512), k_max=400)
m_d = float(short["distribution"] @ short["k"])
fano_d = (float(short["distribution"] @ short["k"] ** 2) - m_d**2) / m_d
print(f"single-mode BSV cut at k = 400: Fano {short['fano']:.2f}; mass beyond {short['truncated_mass']:.1e}, "
      f"second-moment share beyond {short['truncated_second_moment_share']:.2f}, complete {short['complete']}; "
      f"the Fano factor of the cut distribution itself {fano_d:.2f}")

# %% [markdown]
# The single-mode law as the `electron_counting` view draws it: the electron number of a 4-photon process at a mean
# of 0.27 electrons under single-mode BSV, against the Poisson law of a coherent drive, with the 65 electrons of
# Heimerl et al. marked. Its $g^{(2)}$ = 183.9, Fano factor 50.4 and $P(N \ge 30)$ = 1.33 × 10⁻³ are those of
# `compound_electron_distribution` above. The badge reads "? validity unknown": the power law $\lambda \propto I^4$
# is assumed for every shot, not checked; it holds while the Keldysh parameter of the strongest shots stays above
# about one (6.8 draws a tip's own yield curve instead).

# %%
viz.mechanism(name="electron_counting", order=N_order, mean_electrons=mean_e, n_modes=1)

# %% [markdown]
# The Fano factor of the compound law is $1 + \langle\lambda\rangle(g^{(2)}_\lambda - 1)$ with
# $g^{(2)}_\lambda = \langle I^{2N}\rangle/\langle I^N\rangle^2$; for single-mode BSV and $N = 4$ that is 184, so the
# electrons are bunched far beyond the Poissonian Fano factor of 1. Thirty electrons in one shot, at a mean of 0.27, are
# a one-in-a-thousand event under BSV and a $10^{-50}$ event under coherent light.
#
# The truncation matters for anything read off the distribution. Cut at $k = 400$, single-mode BSV leaves only
# $9\times10^{-6}$ of the probability beyond the cut, but 28 % of the second moment: the cut distribution's own Fano
# factor is 37 instead of 50, while the returned moments stay exact and `complete` says the distribution does not hold
# them.

# %%
fig, ax = plt.subplots()
k = np.arange(61)
ax.semilogy(k, dists["BSV (1 mode)"]["poisson_reference"][:61], "k--", lw=1, label="Poisson (coherent driver)")
for name, c in (("thermal", "C1"), ("BSV (1 mode)", "C3")):
    ax.semilogy(k, dists[name]["distribution"][:61], color=c, label=name)
ax.set(ylim=(1e-8, 1.5), xlabel="electrons per shot k", ylabel="P(k)",
       title="4-photon emission, 0.27 electrons per shot on average")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. Three routes to the same tail
#
# The same distribution comes from two other places in the library: `theory.bsv_photoemission_statistics` integrates
# over the driver's intensity law from `states`, and `expdata.nanotip_bsv_emission.electron_distribution` (the model
# behind the library's reproduction of the Heimerl 2024 data) integrates on a dense grid after a change of variables
# that removes the singularity of the one-mode law at zero intensity. They agree with the ensemble route on the
# extreme-event probability.

# %%
from ultrafastq.expdata.nanotip_bsv_emission import electron_distribution
from ultrafastq.theory import bsv_photoemission_statistics

routes = {"ensemble core (512 Gauss-gamma nodes)": dists["BSV (1 mode)"]["extreme"]["probability"],
          "theory.bsv_photoemission_statistics": bsv_photoemission_statistics("bsv", mean_e, N_order, n_modes=1,
                                                                              n_max_electrons=400)["p_extreme"],
          "expdata electron_distribution": float(electron_distribution(mean_e, order=N_order, n_modes=1, n_max=400)[30:].sum())}
for name, p in routes.items():
    print(f"{name:38s} P(k >= 30) = {p:.4e}")
spread = max(routes.values()) / min(routes.values()) - 1
print(f"largest relative difference {spread:.1%}")

# %% [markdown]
# ## 5. Rates averaged over the ensemble
#
# `intensity_ensemble_rate(rate_law, ensemble)` compares $\langle\Gamma(I)\rangle$ with $\Gamma(\langle I\rangle)$ for any
# rate law; `strong_field.adk_rate(Ip)` is the tunnelling exponent $\exp(-2(2I_p)^{3/2}/3\sqrt I)$. For hydrogen at a
# mean intensity of $0.0025$ a.u. ($8.8\times10^{13}$ W/cm², Keldysh parameter 0.57 at 1600 nm, mean field below the
# barrier-suppression field) the convexity of the rate turns the wider BSV law into a larger boost than thermal light;
# [6.7](07_ionization_by_quantum_light.ipynb) discusses where such rates are valid.

# %%
from ultrafastq.strong_field import adk_rate, intensity_ensemble_rate

rate = adk_rate(0.5)
boosts = {name: intensity_ensemble_rate(rate, gauss_gamma_nodes(shape, 0.05**2, 24))
          for name, shape in (("thermal", 1.0), ("BSV (1 mode)", 0.5))}
for name, b in boosts.items():
    print(f"{name:13s}: <Gamma(I)> / Gamma(<I>) = {b['boost']:.1f} (mean intensity {b['mean_intensity']:.4f} a.u.)")

# %% [markdown]
# ## Checks
#
# The frame bookkeeping conserves the lab energy and improves with the step; the Fock space is not truncated; the
# driver loses photons, about half a photon once the emitter is driven through half a Rabi cycle; the unfolding recovers the incident distribution; the compound
# laws reproduce the ensemble mean and the closed-form Fano factors exactly, at any cut, and flag a cut that loses
# a share of the moments; a constant rate is Poissonian; BSV produces more
# extreme events than thermal light and many orders of magnitude more than Poisson; three independent routes agree on
# $P(k \geq 30)$ within 1 %; the ensemble rate boost is ordered by the width of the law.

# %%
assert abs(out["energy_conservation"]) < 5e-5 and abs(finer["energy_conservation"]) < abs(out["energy_conservation"])
assert out["top_fock_population"] < 1e-12 and np.isclose(out["photon_distribution"].sum(), 1.0) and inside
assert all(0 < o["depletion"] for o in scan.values()) and scan[0.05]["depletion"] > 0.4 > 0.1 > scan[0.02]["depletion"]
assert unfold_err < 5e-3
for d in dists.values():
    assert abs(d["mean"] / d["ensemble_mean"] - 1) < 1e-12 and d["truncated_mass"] < 1e-8 and d["complete"]
    assert abs(d["fano"] / d["fano_exact"] - 1) < 1e-9
assert abs(const["fano"] - 1) < 1e-6
assert abs(short["fano"] / dists["BSV (1 mode)"]["fano"] - 1) < 1e-12 and not short["complete"]
assert short["truncated_mass"] < 1e-4 and short["truncated_second_moment_share"] > 0.1 and fano_d < 0.9 * short["fano"]
assert dists["BSV (1 mode)"]["extreme"]["probability"] > dists["thermal"]["extreme"]["probability"] > 1e40 * dists["thermal"]["extreme"]["poisson_probability"]
assert spread < 0.01
assert boosts["BSV (1 mode)"]["boost"] > boosts["thermal"]["boost"] > 20
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `DepletedDriver` follows a bright coherent driver and an emitter in the displaced frame and returns the lab-frame
#   photon distribution, with the energy conservation as its check; `ir_photon_counting` adds a photon-number-resolving
#   detector and unfolds it.
# - `compound_electron_distribution` gives electron-count statistics over any intensity ensemble, with exact moments
#   and the truncation's shares of them as its diagnostic; `extreme_event_probability` the tail against Poisson.
# - Next: where the electron yield of a metal tip comes from (6.8), relativistic plasma surfaces (6.10). Detectors and
#   inference in depth: [Chapter 7](../07_detection_inference_evidence/README.md).
