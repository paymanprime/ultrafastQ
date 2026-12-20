# %% [markdown]
# A quantum driver does not have one field amplitude: from shot to shot its intensity follows a distribution. For
# coherent light the distribution is sharp, for thermal light exponential, and for single-mode bright squeezed vacuum
# (BSV) it is the heavy-tailed $\chi^2_1$ law, $P(I) \propto I^{-1/2}e^{-I/2\langle I\rangle}$, whose rare strong shots
# reach many times the mean intensity (BSV itself is the subject of
# [chapter 1](../01_bright_squeezed_vacuum/README.md)). A crystal's harmonic response is strongly nonlinear, so the rare
# shots dominate the ensemble; but a crystal also breaks down or is damaged above some field. This notebook drives
# solids with quantum light through the medium interface of the library and through a closed-form theory, and ends
# with a measurement.
#
# **You will learn**
# - the intraband Bloch-current medium `BlochSolid` and its Bessel-function harmonics, and the two-channel
#   `SemiconductorMedium`;
# - how `run_experiment` averages a medium's response over a driver, and what its validity flag says;
# - how a damage threshold clips or excludes the strong shots, and what that does to the cutoff;
# - the Floquet theory of intraband harmonics driven by coherent, Fock, thermal and BSV light (Gothelf, Lange and
#   Madsen, Phys. Rev. A 111, 063105 (2025)): the cutoff law and the perturbative factorials;
# - the BSV-driven harmonics of Mg:LN measured by Rasputnyi et al., Nat. Phys. 20, 1960 (2024), against their
#   coherent single-shot response.
#
# Library modules used: `ultrafastq.media.targets`, `ultrafastq.experiment`, `ultrafastq.drivers`,
# `ultrafastq.theory.intraband_quantum_drive`, `ultrafastq.expdata.rasputnyi`, `ultrafastq.viz`.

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
# ## 1. A crystal as a medium: the Bloch current
#
# `BlochSolid` is the intraband picture of Ghimire et al. (2011): a filled-band electron in the band
# $\varepsilon(k) = -(\Delta/2)\cos ka$ follows $k(t) = k_0 + A(t)$, with the library's $A(t) = -\int_0^t E\,dt'$,
# and carries the current $J(t) \propto \sin(aA(t))$. In a flat-top field $E_0\cos\omega t$ the Jacobi-Anger
# expansion gives odd harmonics with amplitudes $J_q(x)$, $x = aE_0/\omega$: the radiated intensity of order $q$ is
# $\propto q^2 J_q(x)^2$, and the cutoff grows linearly with the field (quadratically in a gas). Like every medium
# it returns a spectrum for one field amplitude, here for a 40-cycle flat-top pulse passed as `field_fn`. (These
# compact media are built for scaling studies and comparisons of drivers, not for quantitative predictions of a
# material.)

# %%
from scipy.special import jv

from ultrafastq.media import BlochSolid

w = 45.5634 / 3250                              # 3.25 um
crystal = BlochSolid(lattice_a=8.0, bandwidth=0.15)
E0, n_flat, T = 0.006, 40, 2 * np.pi / w


def flat_top(t):
    t = np.asarray(t, float)
    ramp, end = 4 * T, n_flat * T
    env = np.where(t < ramp, np.sin(np.pi * t / (2 * ramp)) ** 2, 1.0)
    env = np.where(t > end - ramp, np.sin(np.pi * (end - t) / (2 * ramp)) ** 2, env)
    return E0 * env * np.cos(w * t)


h, s = crystal.spectrum(E0, w, n_cycles=n_flat, pts_per_cycle=220, field_fn=flat_top)
odd = np.array([1, 3, 5, 7, 9])
x = crystal.lattice_a * E0 / w
Y = np.array([s[np.abs(h - q) < 0.3].sum() for q in odd])
B = (odd * jv(odd, x)) ** 2
print(f"x = a E0 / omega = {x:.3f}")
print("harmonic yields relative to H1:", " ".join(f"H{q} {y:.3g}" for q, y in zip(odd, Y / Y[0])))
print("closed form q^2 J_q(x)^2:      ", " ".join(f"H{q} {b:.3g}" for q, b in zip(odd, B / B[0])))

# %% [markdown]
# The experiment of sections 2 and 4 as `viz.setup` draws it: single-mode BSV of mean field 0.004 a.u.
# ($5.6\times10^{11}$ W/cm$^2$) at 3.25 µm on this Bloch-current crystal ($a = 8$ bohr, $\Delta = 0.15$ hartree),
# its harmonics on a spectrometer. The run values are the ones `run_experiment` takes in section 2.

# %%
from ultrafastq.drivers import BSVDriver
from ultrafastq.measure import Spectrometer

viz.setup(BSVDriver(n_modes=1), crystal, Spectrometer(), run={"E0": 0.004, "omega": w})

# %% [markdown]
# The crystal as `band_transitions` draws a Bloch solid: the crystal momentum $k(t) = k_0 + A(t)$ and the intraband
# current $-v(k_0 + A)$ under an eight-cycle $\sin^2$ pulse of this section's peak field, $E_0 = 0.006$ a.u. at 3.25
# µm (the view's pulse; the section's is a 40-cycle flat top). Since $aA_0 = aE_0/\omega = 3.42$ exceeds $\pi$, the
# electron crosses the zone edge at the extremes of $A(t)$ and the current reverses within each half cycle: the
# Bloch oscillations behind the harmonics. The badge reads "? validity unknown": the view checks no regime.

# %%
viz.mechanism(crystal, "band_transitions", E0=0.006, omega=w, n_cycles=8)

# %% [markdown]
# ## 2. Coherent, thermal and bright squeezed light
#
# `run_experiment(driver, medium, mean_E0, omega)` averages the medium's single-shot spectra over the driver's
# intensity distribution (stratified nodes of its cumulative law) and returns the ensemble (photon-counting) spectrum
# with its cutoff (the end of the fall-off, at -25 dB), next to the medium's spectrum at the mean field. Its
# `validity` states how the average relates to the quantum state: exact for drivers with a positive $P$ function
# (coherent, thermal), the bright limit of a Husimi average for squeezed light. At the same mean intensity the broad
# drivers extend the cutoff: the strong shots of thermal light and, further, of single-mode BSV; four BSV modes narrow
# the distribution again.

# %% [markdown]
# The intensity laws of the drivers compared below, as `intensity_law` draws them in units of the common mean:
# thermal light's exponential, single-mode BSV's $\chi^2_1$ law and four-mode BSV's narrower gamma law of shape 2;
# coherent light is the line at $\langle I\rangle$. The badge reads "caution": the BSV laws are the bright limit of
# their photon-number laws.

# %%
viz.mechanism(name="intensity_law", modes=(1, 4), thermal=True)

# %%
from ultrafastq.drivers import BSVDriver, CoherentDriver, ThermalDriver
from ultrafastq.experiment import run_experiment

mean_E0 = 0.004
runs = {}
for label, driver in (("coherent", CoherentDriver()), ("thermal", ThermalDriver()), ("BSV, 1 mode", BSVDriver(n_modes=1)),
                      ("BSV, 4 modes", BSVDriver(n_modes=4))):
    runs[label] = run_experiment(driver, crystal, mean_E0, w, n_samples=32)
    r = runs[label]
    print(f"{label:13s} cutoff H{r['cutoff']:.1f} (mean field alone: H{r['classical_cutoff']:.1f}); validity: {r['validity']['status']}")
print("BSV note:", runs["BSV, 1 mode"]["validity"]["notes"][0])

fig, ax = plt.subplots()
for label, r in runs.items():
    ax.semilogy(r["harmonics"], r["spectrum"] / r["spectrum"].max(), lw=1.2, label=label)
ax.set(xlim=(0, 16), ylim=(1e-12, 2), xlabel="harmonic order", ylabel="ensemble spectrum (normalized)",
       title="Bloch-current crystal under quantum drivers, equal mean intensity")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The single-mode BSV run as `viz.draw` draws a run: its ensemble spectrum against the coherent drive at the same
# mean intensity, jointly normalized, with the knees of their fall-off (H13 and H9), and the 32 nodes of the
# intensity law with their weights. The badge reads "bright limit": the average over the Husimi function is the
# bright limit of the photon-number average, as the validity note above says.

# %%
viz.draw(runs["BSV, 1 mode"])

# %% [markdown]
# ## 3. A two-channel toy: the Zener-gated interband channel
#
# `SemiconductorMedium` adds an interband channel to the Bloch current: a dipole oscillating at the gap $E_g$, switched
# on at each field crest with the Landau-Zener probability $\exp(-\pi E_g^2/4|E|v)$, $v = \Delta a/2$ the largest
# band velocity (bandwidth $\Delta$, lattice constant $a$). Without
# that channel (`interband_strength=0`) it is `BlochSolid` exactly. The emission near the gap order ($E_g/\omega = 8.6$
# here) then rises steeply with the field, and a broad driver gains by its rare strong shots far more than in the
# intraband channel alone.

# %%
from ultrafastq.media import SemiconductorMedium

two_channel = SemiconductorMedium(E_gap=0.12, lattice_a=8.0, bandwidth=0.15, interband_strength=1.0)
h0, s0 = SemiconductorMedium(E_gap=0.12, lattice_a=8.0, bandwidth=0.15, interband_strength=0.0).spectrum(mean_E0, w)
dev_toy = np.max(np.abs(s0 - crystal.spectrum(mean_E0, w)[1])) / s0.max()
q_gap = 0.12 / w


def gap_yield(h_, s_):
    return np.asarray(s_)[np.abs(np.asarray(h_) - q_gap) < 1.0].sum()


zener = {E0_: gap_yield(*two_channel.spectrum(E0_, w)) for E0_ in (0.002, 0.004, 0.008)}
print(f"without the interband channel: largest difference from BlochSolid {dev_toy:.1e}")
print("yield within one order of the gap order:", " ".join(f"E0 = {k}: {v:.2e}" for k, v in zener.items()))
gain_toy = {}
for label, driver in (("coherent", CoherentDriver()), ("BSV, 1 mode", BSVDriver(n_modes=1))):
    r = run_experiment(driver, two_channel, 0.003, w, n_samples=32)
    gain_toy[label] = gap_yield(r["harmonics"], r["spectrum"])
print(f"mean field 0.003 a.u.: BSV / coherent yield near the gap order = {gain_toy['BSV, 1 mode'] / gain_toy['coherent']:.0f}")

# %% [markdown]
# ## 4. The damage threshold
#
# A medium with a `damage_threshold_wcm2` reports the field at which the sample is damaged
# (`max_field_amplitude`), and `run_experiment` treats the shots above it by its `damage_policy`: `"clip"` saturates
# them at the threshold field (the sample survives with a saturated response), `"exclude"` drops them and renormalizes.
# Put the threshold at twice the mean intensity: for single-mode BSV the fraction of shots above it is
# $P(\chi^2_1 > 2) = \mathrm{erfc}(1) = 0.157$. Clipped, the cutoff falls back part of the way; excluded, it returns to
# the coherent value. The extension under BSV came from the shots beyond the threshold: notebook 4.12 asks the same
# question of a real band model and a breakdown criterion.

# %% [markdown]
# The threshold of this section on the law of single-mode BSV, as `intensity_law` draws it with `threshold=2`: the
# probability above twice the mean intensity is $\mathrm{erfc}(1) = 0.157$, the fraction of shots that would damage
# the sample; the view's check integrates the drawn law above the line against that closed form. The badge reads
# "caution": the law is the bright limit.

# %%
viz.mechanism(BSVDriver(n_modes=1), "intensity_law", threshold=2.0)

# %%
from scipy.special import erfc

au_intensity = 3.50944758e16                    # W/cm^2 per atomic unit of intensity
fragile = BlochSolid(lattice_a=8.0, bandwidth=0.15, damage_threshold_wcm2=2.0 * mean_E0**2 * au_intensity)
print(f"damage threshold {fragile.damage_threshold_wcm2:.3g} W/cm^2, field {fragile.max_field_amplitude():.5f} a.u. "
      f"(sqrt(2) x the mean field)")
damaged = {}
for policy in ("clip", "exclude"):
    damaged[policy] = run_experiment(BSVDriver(n_modes=1), fragile, mean_E0, w, n_samples=32, damage_policy=policy)
    r = damaged[policy]
    print(f"{policy:8s}: cutoff H{r['cutoff']:.1f}; probability above the threshold {r['damage_fraction']:.4f} "
          f"(erfc(1) = {erfc(1.0):.4f})")

# %% [markdown]
# The clipped run as `viz.draw` draws it: the nodes above the threshold now sit at $2\langle I\rangle$, so the mean
# intensity of the nodes falls to 0.74 $\langle I\rangle$, and the ensemble's end of the fall-off moves back from
# H11.2 to H9.1, between BSV's unclipped end and the coherent H7.4. The badge reads "bright limit", as above.

# %%
viz.draw(damaged["clip"])

# %% [markdown]
# ## 5. Intraband harmonics driven by quantum light, in closed form
#
# Gothelf, Lange and Madsen treat the intraband current of a crystal band $\mathcal{E}(q) = \sum_l b_l\cos(alq)$
# driven by a quantum mode expanded over coherent states. In the Floquet limit the harmonic strength of order $n$
# (odd) is an average over the driver's radial distribution $P(|\alpha|)$:
#
# $$S(n) \propto n^2\int d|\alpha|\,P(|\alpha|)\Big[\sum_l C_l\,J_n(l\,\tilde g_0|\alpha|)\Big]^2 .$$
#
# Since $J_n(x)$ vanishes for $x < n$, the cutoff follows the reach of $P(|\alpha|)$:
# $\gamma = l_\mathrm{max}\tilde g_0(\mu_P + 3\sigma_P)$, with closed-form ratios for thermal light
# ($\sqrt\pi/2 + 3\sqrt{1 - \pi/4}$) and BSV ($\sqrt{2/\pi} + 3\sqrt{1 - 2/\pi}$) over coherent light. In the
# perturbative regime $S(n) \propto g^{(n)}(0)\langle N\rangle^n$, so thermal light and BSV beat coherent light by
# $n!$ and $(2n-1)!!$. The defaults are the reference's ZnO band ($a = 5.32$ bohr, five cosine coefficients,
# $\langle N\rangle = 7.35\times10^{11}$ photons). A Fock state's Husimi distribution is a narrow ring around
# $\sqrt n$, so its spectrum equals the coherent one.

# %%
from ultrafastq.theory.intraband_quantum_drive import coupling, floquet_spectrum, perturbative_limit, predicted_cutoff

orders_q = np.array([1, 5, 11, 21, 33, 41, 51, 61])
S = {d: floquet_spectrum(d, orders=orders_q)["strength"] for d in ("coherent", "fock", "thermal", "bsv")}
base = 5 * coupling() * np.sqrt(7.35e11)
closed = {"coherent": 1.0, "thermal": np.sqrt(np.pi) / 2 + 3 * np.sqrt(1 - np.pi / 4), "bsv": np.sqrt(2 / np.pi) + 3 * np.sqrt(1 - 2 / np.pi)}
cut = {d: predicted_cutoff(d) for d in ("coherent", "thermal", "bsv")}
for d in cut:
    print(f"{d:8s}: predicted cutoff H{cut[d]:.1f} (closed form H{base * closed[d]:.1f}); "
          f"largest mean photon number of the perturbative regime at H5: {perturbative_limit(d, 5):.2e}")
dev_fock = np.max(np.abs(S["fock"] / S["coherent"] - 1))
print(f"Fock against coherent: largest relative difference {dev_fock:.1e}")
pert = {}
for n in (3, 5):
    s_n = {d: floquet_spectrum(d, orders=[n], g0=4e-11)["strength"][0] for d in ("coherent", "thermal", "bsv")}
    pert[n] = (s_n["thermal"] / s_n["coherent"], s_n["bsv"] / s_n["coherent"])
    print(f"weak coupling, H{n}: thermal/coherent {pert[n][0]:.4f} (n! = {np.prod(np.arange(1, n + 1))}), "
          f"BSV/coherent {pert[n][1]:.4f} ((2n-1)!! = {np.prod(np.arange(1, 2 * n, 2))})")

fig, ax = plt.subplots()
for d, style in (("coherent", "o-"), ("fock", "x"), ("thermal", "s--"), ("bsv", "^:")):
    ax.semilogy(orders_q, S[d], style, label=d)
ax.set(xlabel="harmonic order", ylabel="S(n) (a.u.)", ylim=(1e-40, 1), title="Intraband harmonics of ZnO under quantum light")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 6. A measurement: harmonics of Mg:LN driven by BSV
#
# Rasputnyi et al. drove a 6 µm x-cut Mg:LN crystal with single-mode BSV and, for comparison, with a coherent pump;
# their Source Data (Fig. 3, CC BY 4.0) are packaged with the library. A coherent shot has a fixed intensity, so the
# coherent curves are the single-shot response; `joint_fit` fits each with a saturating power law and averages it over
# the $\chi^2_1$ law of single-mode BSV, with a free offset per harmonic (the panels are in arbitrary units) and one
# factor $\kappa$ on the saturation intensity of the BSV shots, shared by all harmonics. A shared $\kappa = 7.5$
# reproduces the BSV curves of H4-H6 to 0.09-0.17 decades, two to four times better than $\kappa = 1$. H7 is not
# reproduced at any $\kappa$ (0.21 decades): its coherent response is an unsaturated power law of order 2.0, which BSV
# averaging keeps, while its BSV curve is steeper. The BSV axis reaches 13.6 TW/cm$^2$, above the stated damage
# threshold of 3 TW/cm$^2$; divided by $\kappa$ it would end near 1.8 TW/cm$^2$, which favours a calibration mismatch
# between the two intensity axes over a physical saturation shift.

# %% [markdown]
# The experiment of this section as `Scenario.draw()` draws the preset `rasputnyi2024-LN` from its plain data,
# without building anything: each field marked as stated, derived or assumed as the preset's notes say, the notes as
# numbered footnotes, and the detector unstated. Its target model is phenomenological (an assumption): the library
# holds no band model of Mg:LN, which is why this section fits the coherent curves instead.

# %%
from ultrafastq.scenario import Scenario

Scenario.preset("rasputnyi2024-LN").draw()

# %%
from ultrafastq.expdata.rasputnyi import bsv_prediction, joint_fit, load_fig3

jf = joint_fit()
data = load_fig3()
kappa = jf["shared"]["kappa"]
print(f"shared kappa {kappa:.2f}; rms per harmonic (decades):",
      {q: round(v, 3) for q, v in jf["shared"]["rms_per_harmonic"].items()})
print("rms at kappa = 1:", {q: round(jf["per_harmonic"][q]["rms_kappa_1"], 3) for q in (4, 5, 6, 7)})
print("coherent power-law orders p:", {q: round(jf["coherent_fits"][q]["p"], 2) for q in (4, 5, 6, 7)})
print(f"largest mean BSV intensity {jf['bsv_axis_max_tw_cm2']:.1f} TW/cm^2")

fig, axes = plt.subplots(1, 4, figsize=(10, 3.2), sharey=False)
for ax, q in zip(axes, (4, 5, 6, 7)):
    Ib, Yb = data[q]["bsv"]
    pred = bsv_prediction(Ib, jf["coherent_fits"][q], kappa)
    offset = np.mean(np.log10(Yb) - pred)
    order = np.argsort(Ib)
    ax.loglog(Ib, Yb, ".", ms=2, color="0.6", label="BSV, measured")
    ax.loglog(Ib[order], 10 ** (pred[order] + offset), color="C3", label=rf"model, $\kappa$ = {kappa:.1f}")
    ax.set_title(f"H{q}", fontsize=10)
    ax.set_xlabel("mean intensity (TW/cm$^2$)", fontsize=8)
    ax.set_xticks([1, 3, 10])
    ax.set_xticklabels(["1", "3", "10"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
axes[0].set_ylabel("yield (arb. units)")
axes[0].legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The Bloch current against $q^2J_q(x)^2$ (within 5 %), the ordering of the ensemble cutoffs, the validity flags; the
# two-channel toy reducing to the Bloch current exactly, its gap-order yield rising with the field and gaining more
# than tenfold under BSV; the
# damaged fraction against $\mathrm{erfc}(1)$ and the return to the coherent cutoff when the damaged shots are excluded;
# the closed forms of the Floquet theory (record `gothelf2025crystal`: cutoffs within $10^{-3}$, Fock = coherent within
# $10^{-6}$, the factorials within $3\times10^{-3}$, coherent > thermal > BSV for the perturbative limit); and the
# Rasputnyi fit (record `solids`: H4-H6 within 0.2 decades at the shared $\kappa$, better than at $\kappa = 1$).

# %%
assert np.max(np.abs(Y / Y[0] / (B / B[0]) - 1)) < 0.05
c = {k: r["cutoff"] for k, r in runs.items()}
assert c["coherent"] < c["BSV, 4 modes"] < c["BSV, 1 mode"] and c["coherent"] < c["thermal"] < c["BSV, 1 mode"]
assert runs["coherent"]["validity"]["status"] == "exact" and runs["BSV, 1 mode"]["validity"]["status"] == "bright-limit"
assert dev_toy == 0.0 and zener[0.002] < zener[0.004] < zener[0.008] and gain_toy["BSV, 1 mode"] > 10 * gain_toy["coherent"]
assert abs(damaged["clip"]["damage_fraction"] / erfc(1.0) - 1) < 0.01
assert np.isclose(damaged["exclude"]["cutoff"], c["coherent"]) and c["coherent"] < damaged["clip"]["cutoff"] < c["BSV, 1 mode"]
assert all(abs(cut[d] / (base * closed[d]) - 1) < 1e-3 for d in cut) and dev_fock < 1e-6
assert all(abs(pert[n][0] / np.prod(np.arange(1, n + 1)) - 1) < 3e-3 for n in pert)
assert all(abs(pert[n][1] / np.prod(np.arange(1, 2 * n, 2)) - 1) < 3e-3 for n in pert)
assert perturbative_limit("coherent", 5) > perturbative_limit("thermal", 5) > perturbative_limit("bsv", 5)
assert all(jf["shared"]["rms_per_harmonic"][q] < 0.2 < jf["per_harmonic"][q]["rms_kappa_1"] for q in (4, 5, 6))
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Media expose one interface: a spectrum for one field amplitude; `run_experiment` averages it over any driver and
#   flags the validity of that average.
# - Broad intensity distributions extend a solid's cutoff through their rare strong shots; a damage threshold removes
#   exactly those shots, and with them the extension.
# - In the Floquet theory of intraband harmonics the cutoff follows the reach of $P(|\alpha|)$, and perturbative orders
#   carry the factorial moments of the driver.
# - The coherent single-shot response of Mg:LN, averaged over BSV with one shared saturation factor, reproduces the
#   measured BSV harmonics H4-H6 but not H7.
# - Next: [4.8 Topological chains](08_topological_chains.ipynb). The certified version of the damage question for ZnO
#   is the showcase [4.12](12_showcase_solid_clamp.ipynb).
