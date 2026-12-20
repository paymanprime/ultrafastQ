# %% [markdown]
# Two-colour drivers turn harmonic generation into an interferometer. A strong field at $\omega$ drives the electron,
# and a weak second field shifts the phase of each trajectory. When the weak field is quantum, its fluctuations
# become the fluctuations of the harmonics. This notebook works through three models of the library, all built on
# the same idea: a classical trajectory calculation averaged over the phase-space distribution of the quantum field.
#
# - **$\omega/2\omega$** (Rivera-Dean, Petrovic, Lewenstein and Stammer, *Attosecond quantum optical
#   interferometry*). A weak $2\omega$ field $\varepsilon$ perturbs the complex action, $\sigma = \sigma_0 + \kappa\varepsilon$.
#   The odd harmonics scale as $|\cos\sigma|^2$, the even ones as $|\sin\sigma - \sin\sigma_0|^2$, averaged over the
#   Husimi distribution of the $2\omega$ state.
# - **$\omega$-$\omega/2$** (Even Tzur et al., preprints). Bright squeezed vacuum (BSV) at $\omega/2$ opens four
#   families of lines: odd, even and the two half-integer families. Their amplitudes grow as powers of the BSV
#   quadrature, so their photon statistics follow from its $\chi^2$ statistics.
# - **Attosecond quantum tomography (AQT).** The two-colour phase serves as the local oscillator of an internal
#   homodyne measurement, reconstructed by maximum likelihood.
#
# All three produce classical mixtures of coherent harmonic states: they can mimic the asymmetry of squeezing but
# never go below the vacuum noise. The library reports this as `genuine_squeezing = False`.
#
# **You will learn**
# - the photon statistics of odd and even harmonics in the weak-coupling limit, $g^{(2)}_{\rm even} = 2 + \tanh^2 r$;
# - the four-family $g^{(2)}$ laws in $M$ effective modes, and the mode numbers that the measured values imply;
# - what internal-homodyne tomography reconstructs, and why it is flagged.
#
# Library modules used: `ultrafastq.atto_interferometry`, `ultrafastq.analysis`, `ultrafastq.provenance`, `ultrafastq.viz`.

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
# The interferometer as `viz.setup` draws it: a coherent driver at $\omega$ and single-mode BSV merge on an argon
# jet, and the aluminium filter passes the harmonics to the spectrometer. The drawing shows neither the second
# field's frequency ($2\omega$ in section 1, $\omega/2$ in section 2) nor the coupling $\kappa$: the driver cards
# hold no such fields, and the functions below take them as arguments.

# %%
from ultrafastq.drivers import BSVDriver, CoherentDriver
from ultrafastq.measure import Spectrometer
from ultrafastq.media import GasJet

viz.setup((CoherentDriver(), BSVDriver(n_modes=1)), GasJet(Ip=0.579), viz.optics.filter("Al", blocks=("driver",)),
          Spectrometer())

# %% [markdown]
# ## 1. The $\omega/2\omega$ harmonic state
#
# `harmonic_quantum_state` samples the $2\omega$ field from its Husimi distribution: a squeezed vacuum $S(r)|0\rangle$
# has quadrature variances $(e^{\mp2r} + 1)/2$ there. For each sample it evaluates the two harmonic intensities and
# returns their $g^{(2)}$. For weak coupling ($\kappa|\varepsilon| \ll 1$, here $\kappa = 0.01$) the odd harmonics
# hardly notice the perturbation ($g^{(2)} \approx 1$). The even ones are $|\kappa\cos\sigma_0\,\varepsilon|^2$, so
# they inherit the statistics of $|\varepsilon|^2$:
#
# $$g^{(2)}_{\rm even} = \frac{3(v_x^2+v_y^2) + 2v_xv_y}{(v_x+v_y)^2} = 2 + \tanh^2 r,$$
#
# between the thermal value 2 (vacuum at $2\omega$, $r = 0$) and the single-quadrature value 3 (strong squeezing).
# Larger couplings leave this limit: the harmonic intensities depend exponentially on the imaginary part of the
# action, and the tails of the distribution take over.

# %%
from ultrafastq.atto_interferometry import harmonic_quantum_state

KAPPA = 0.01
r_values = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
hq = [harmonic_quantum_state(squeeze_r=r, action_coupling=KAPPA, n_samples=200000, rng=np.random.default_rng(0))
      for r in r_values]
g2_odd = np.array([h["g2_odd"] for h in hq])
g2_even = np.array([h["g2_even"] for h in hq])
for r, h in zip(r_values, hq):
    print(f"r = {r:4.2f}: g2 odd {h['g2_odd']:.4f}, even {h['g2_even']:.4f} (2 + tanh^2 r = {2 + np.tanh(r)**2:.4f}); "
          f"min quadrature variance {h['min_quadrature_variance']:.4f}, genuine squeezing {h['genuine_squeezing']}")

rr = np.linspace(0, 2.2, 100)
fig, ax = plt.subplots()
ax.plot(r_values, g2_even, "o", label="even harmonics (Husimi ensemble)")
ax.plot(r_values, g2_odd, "s", label="odd harmonics")
ax.plot(rr, 2 + np.tanh(rr) ** 2, "k:", label="$2 + \\tanh^2 r$")
ax.set(xlabel="squeezing $r$ of the $2\\omega$ field", ylabel="$g^{(2)}$", ylim=(0.8, 3.2),
       title=f"$\\omega/2\\omega$ harmonics, weak coupling $\\kappa$ = {KAPPA}")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The $2\omega$ field at $r = 1$, as `phase_space` draws it: the Wigner function of the squeezed vacuum
# $S(r)|0\rangle$. `harmonic_quantum_state` samples its Husimi function instead, this Wigner function smoothed by
# the vacuum, whose quadrature variances $(e^{\mp2r} + 1)/2$ give the even harmonics their $g^{(2)}$.

# %%
viz.mechanism(name="phase_space", state="squeezed", r=1.0, theta=0.0)

# %% [markdown]
# A coherent $2\omega$ field (the displacement `epsilon_mean`) adds a deterministic part to the even harmonics and
# pulls their $g^{(2)}$ below 2, towards the coherent value 1. The quadrature variances of the even-harmonic ensemble
# show the asymmetry of a squeezed state, and more so at a stronger coupling. Their minimum, however, never falls
# below the vacuum level 1/2: the harmonic state is a mixture of coherent states, squeezing-like but not squeezed.

# %%
for eps in (0.0, 1.0, 2.0):
    h = harmonic_quantum_state(squeeze_r=0.0, epsilon_mean=eps, action_coupling=KAPPA, n_samples=200000,
                               rng=np.random.default_rng(1))
    print(f"coherent 2omega field, mean amplitude {eps}: g2 even {h['g2_even']:.4f}")
asym = {}
for kappa in (0.01, 0.1):
    for r in (0.5, 1.5):
        h = harmonic_quantum_state(squeeze_r=r, action_coupling=kappa, n_samples=200000, rng=np.random.default_rng(2))
        asym[(kappa, r)] = h
        print(f"kappa {kappa:4.2f}, r {r}: variance ratio min/max {h['variance_ratio']:.3f}, "
              f"minimum variance {h['min_quadrature_variance']:.4f} (vacuum 0.5), genuine squeezing {h['genuine_squeezing']}")

# %% [markdown]
# ## 2. The $\omega$-$\omega/2$ four-family interferometer
#
# With BSV at $\omega/2$ the half-integer lines are reached by absorbing one BSV photon, so their amplitude is
# proportional to the BSV quadrature $X$; the even lines need two, so theirs scales as $X^2$. Over $M$ independent
# modes $\sum X_k^2$ follows a $\chi^2_M$ law, which gives the exact laws of `four_family_interferometer`:
#
# $$g^{(2)}_{\rm half} = 1 + \frac{2}{M},\qquad g^{(2)}_{\rm even} = \frac{(M+4)(M+6)}{M(M+2)},$$
#
# 3 and $35/3$ for single-mode BSV; the odd lines stay coherent. The measured values quoted by the model's source,
# $g^{(2)}_{\rm half} = 2.3$ and $g^{(2)}_{\rm even} = 4.8$, each imply an effective mode number. They differ, so a
# single $M$ does not describe both families.
#
# The mean half-integer intensity against the two-colour phase $\varphi$ is the variance of the BSV quadrature at
# that phase, $I(\varphi) \propto V_+\cos^2\varphi + V_-\sin^2\varphi$ with $V_\pm = e^{\pm2r}/2$. It is
# $\pi$-periodic (the half-cycle periodicity) with contrast $\tanh 2r$; a phase-insensitive field at $\omega/2$
# ($r = 0$) gives none.

# %%
from scipy.optimize import brentq

from ultrafastq.atto_interferometry import four_family_interferometer

M = np.logspace(0, 1.5, 60)
laws = [four_family_interferometer(m) for m in M]
M_half = brentq(lambda m: four_family_interferometer(m)["g2_half"] - 2.3, 0.5, 50)
M_even = brentq(lambda m: four_family_interferometer(m)["g2_even"] - 4.8, 0.5, 50)
one = four_family_interferometer(1.0)
print(f"single mode: g2 half {one['g2_half']:.4f}, even {one['g2_even']:.4f} (35/3 = {35 / 3:.4f}), odd {one['g2_odd']}")
print(f"measured g2_half = 2.3 -> M = {M_half:.3f};  measured g2_even = 4.8 -> M = {M_even:.3f}")

fig, ax = plt.subplots()
ax.plot(M, [l["g2_half"] for l in laws], label="half-integer family, $1 + 2/M$")
ax.plot(M, [l["g2_even"] for l in laws], label="even family, $(M+4)(M+6)/M(M+2)$")
ax.plot(M, [l["g2_odd"] for l in laws], label="odd family (coherent)")
ax.plot([M_half], [2.3], "o", color="C0")
ax.plot([M_even], [4.8], "o", color="C1")
ax.set(xscale="log", yscale="log", xlabel="effective BSV mode number $M$", ylabel="$g^{(2)}$",
       title="$\\omega$-$\\omega/2$ four-family laws (dots: measured values)")
ax.legend(fontsize=8)
fig.tight_layout()

phase_curves = {r: four_family_interferometer(1.0, squeeze_r=r) for r in (0.0, 0.5, 1.5)}
fig, ax = plt.subplots()
for r, ff in phase_curves.items():
    ax.plot(ff["phases"] / np.pi, ff["intensity_vs_phase"] / ff["intensity_vs_phase"].max(),
            label=f"r = {r}: contrast {ff['phase_contrast']:.3f} (tanh 2r = {np.tanh(2 * r):.3f})")
ax.set(xlabel="two-colour phase $\\varphi/\\pi$", ylabel="half-integer intensity (normalized)",
       title="Half-integer family against the two-colour phase")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The BSV intensity laws behind the four families, as `intensity_law` draws them: single-mode BSV and the two
# effective mode numbers that the measured values imply, $M$ = 1.54 (half-integer family) and 2.57 (even family).
# The half-integer lines sample the intensity and the even lines its square, so the narrower laws of larger $M$
# lower both $g^{(2)}$. The badge reads "caution": the gamma laws are the bright limit of BSV's photon-number law.

# %%
viz.mechanism(name="intensity_law", modes=(1, M_half, M_even))

# %% [markdown]
# ## 3. Attosecond quantum tomography by internal homodyne
#
# Scanning the two-colour phase $\varphi$ rotates the quadrature that the harmonic yield samples, as a local
# oscillator does. `attosecond_quantum_tomography` simulates such records: 20 phases with 500 shots each, from
# coherent-state centres with a classical spread `squeeze_like_r` in one quadrature plus the vacuum noise. It
# reconstructs the state by maximum likelihood (`analysis.mlqst_homodyne`) in a 12-photon Fock space. The source
# papers flag two limits, and the function reports them. The local oscillator comes from the same process as the
# state, so the reconstruction depends on that basis and is not genuine state tomography. And a classical mixture
# keeps the minimum variance at or above 1/2.

# %%
from ultrafastq.analysis import rho_quadrature_variance
from ultrafastq.atto_interferometry import attosecond_quantum_tomography

theta = np.linspace(0, np.pi, 61)
aqt = {}
fig, ax = plt.subplots()
for s in (0.0, 0.3, 0.6):
    out = attosecond_quantum_tomography(displacement=0.5, squeeze_like_r=s, rng=np.random.default_rng(4))
    aqt[s] = out
    var = [rho_quadrature_variance(out["rho"], th) for th in theta]
    ax.plot(theta / np.pi, var, label=f"classical spread {s}")
    print(f"spread {s}: displacement ratio {out['displacement_ratio']:.3f}, variance ratio {out['variance_ratio']:.3f}, "
          f"minimum variance {out['min_variance']:.4f}, trace {np.trace(out['rho']).real:.4f}, genuine squeezing {out['genuine_squeezing']}")
ax.axhline(0.5, color="k", ls=":", label="vacuum 1/2")
ax.set(xlabel="quadrature angle $\\theta/\\pi$", ylabel="Var $X_\\theta$ of the reconstruction",
       title="Internal-homodyne reconstruction")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The provenance registry records the status of each source, and every output carries it: the $\omega/2\omega$ paper
# is published, the four-family laws and the internal homodyne rest on preprints.

# %%
from ultrafastq.provenance import PREPRINTS

for key in ("2511.01097", "2502.09427", "2511.18362"):
    e = PREPRINTS[key]
    print(f"arXiv:{key}: {e['authors'][:45]}..., '{e['title']}': {e['status']}" + (f", {e['journal']}" if e["journal"] else ""))
print("tags in the outputs:", hq[0]["provenance"], "|", one["provenance"], "|", aqt[0.0]["provenance"])

# %% [markdown]
# ## Checks
#
# Weak coupling: odd harmonics within 1 % of $g^{(2)} = 1$, even harmonics within 2 % of $2 + \tanh^2 r$, and a
# minimum variance never below 1/2. A coherent $2\omega$ field lowers the even $g^{(2)}$. The four-family laws give
# 3 and $35/3$ for one mode, the inversions of the measured values, and a $\pi$-periodic phase curve with contrast
# $\tanh 2r$ (none without squeezing). The AQT reconstructions are normalized, at or
# above the vacuum within their statistical error, more asymmetric with a larger spread, and never genuinely squeezed.

# %%
assert np.all(np.abs(g2_odd - 1) < 0.01)
assert np.all(np.abs(g2_even / (2 + np.tanh(r_values) ** 2) - 1) < 0.02)
assert all(h["min_quadrature_variance"] >= 0.5 and not h["genuine_squeezing"] for h in hq)
assert all(h["min_quadrature_variance"] >= 0.5 for h in asym.values())
assert asym[(0.1, 1.5)]["variance_ratio"] < asym[(0.01, 1.5)]["variance_ratio"] < 1
assert abs(one["g2_half"] - 3) < 1e-12 and abs(one["g2_even"] - 35 / 3) < 1e-12 and one["g2_odd"] == 1.0
assert abs(M_half - 2 / 1.3) < 1e-9 and abs(M_even - (0.4 + np.sqrt(0.16 + 4 * 3.8 * 24)) / 7.6) < 1e-6
assert phase_curves[0.0]["phase_contrast"] < 1e-9
for r in (0.5, 1.5):
    ff = phase_curves[r]
    assert abs(ff["phase_contrast"] - np.tanh(2 * r)) < 0.01 and ff["phase_period"] == np.pi
    shifted = four_family_interferometer(1.0, squeeze_r=r, phases=ff["phases"] + np.pi)["intensity_vs_phase"]
    assert np.allclose(shifted, ff["intensity_vs_phase"], atol=1e-15)
for s, out in aqt.items():
    assert abs(np.trace(out["rho"]).real - 1) < 1e-6 and out["min_variance"] > 0.48 and not out["genuine_squeezing"]
assert aqt[0.6]["variance_ratio"] < aqt[0.3]["variance_ratio"] < aqt[0.0]["variance_ratio"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - In the $\omega/2\omega$ model the odd harmonics stay coherent and the even ones inherit the $2\omega$ statistics,
#   $g^{(2)} = 2 + \tanh^2 r$ for weak coupling; the harmonic state is squeezing-like, never squeezed.
# - The $\omega$-$\omega/2$ families obey $1 + 2/M$ and $(M+4)(M+6)/M(M+2)$; the measured values imply different
#   effective mode numbers for the two families (1.5 and 2.6). The half-integer intensity follows the BSV quadrature
#   variance with the two-colour phase, with period $\pi$ and contrast $\tanh 2r$.
# - Internal-homodyne tomography reconstructs a basis-dependent state; the library flags it, and its minimum variance
#   stays at the vacuum level.
# - Next: two-mode BSV perturbing the harmonics, and the correlations between the families it creates
#   ([3.6](06_correlation_interferometry.ipynb)).
# - Related: BSV-driven harmonic generation, [chapter 2](../02_quantum_hhg/README.md).
