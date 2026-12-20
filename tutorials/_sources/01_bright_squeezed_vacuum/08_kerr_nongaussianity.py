# %% [markdown]
# A Kerr medium, whose refractive index grows with the intensity ($n = n_0 + n_2 I$), gives every pulse a phase
# proportional to its own intensity: self-phase modulation. For a coherent laser that phase is the same in every shot.
# For BSV, whose shots range from almost dark to many times the mean, it is different in every shot, and it is tied to
# the shot's amplitude. The Gaussian, elliptical phase-space distribution of BSV is sheared into an S: a
# **deterministic** non-Gaussian state, made without any heralding or post-selection. Rasputnyi, Karuseichyk, Leuchs,
# Tani, Seletskiy and Chekhova (Optica 13, 1232 (2026); arXiv:2512.17797) observed it with 25 fs BSV pulses of about
# $10^{12}$ photons, sampled shot by shot with an f-2f interferometer, and showed that lossy BSV is a mixture of pure
# squeezed coherent states. `ultrafastq.kerr_bsv` implements their picture.
#
# **You will learn**
# - the nonlinear phase of a shot and the mean-field Kerr map $\alpha \to \alpha e^{i\gamma|\alpha|^2}$, which leaves
#   the photon statistics exactly unchanged;
# - how the Husimi distribution turns from an ellipse into an S and then a spiral as the nonlinear phase grows, and how
#   `husimi_s_shape` tells the two apart;
# - the small-phase laws of the S (conditional mean $\gamma x^3$, cross moment $\approx 3\gamma v^2$) and where they
#   stop holding;
# - single-shot f-2f records and the retrieval of the Kerr constant;
# - lossy BSV as a mixture of pure squeezed coherent states, and why its Wigner negativity is hidden while each
#   component carries some (a small Fock-space demonstrator).
#
# Library modules used: `ultrafastq.kerr_bsv`, `ultrafastq.nongaussian`, `ultrafastq.propagation`, `ultrafastq.states`,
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
# ## 1. The nonlinear phase and the preset
#
# A shot of intensity $I$ through a length $L$ of Kerr medium acquires $\Delta\varphi = 2\pi n_2 I L/\lambda$
# (`kerr_phase`). In fused silica ($n_2 \approx 2.7\times10^{-20}$ m²/W) a 1 mm path at $10^{12}$ W/cm² and 1600 nm
# gives about 1 rad; a shot five times brighter than the mean gets five times the phase. In the amplitude units of the
# library, $\alpha \to \alpha\,e^{i\gamma|\alpha|^2}$, and the relevant scale is the mean nonlinear phase
# $\gamma\langle|\alpha|^2\rangle$. `rasputnyi2026_preset` records the experiment ($10^{12}$ photons, i.e.
# $r \approx 14.5$, 25 fs) and a sampling ensemble at $r = 1.5$ with $\gamma$ chosen so that $\gamma\langle I\rangle = 1$
# (the records give the photon number and the duration, not the phase). Sampling at $r = 1.5$ keeps the vacuum noise
# floor of the Husimi function small but visible; the shape of the distribution depends on the mean nonlinear phase,
# not on the absolute photon number. The preset's docstring places the S of this model at mean nonlinear phases up to
# about 0.1, a tenth of its `kerr_gamma`; at the preset's own phase the distribution has already become a spiral
# (section 3).

# %%
from ultrafastq.drivers import BSVDriver
from ultrafastq.kerr_bsv import kerr_phase, rasputnyi2026_preset

print(f"fused silica, 1 mm, 1e12 W/cm^2 (1e16 W/m^2), 1600 nm: "
      f"{kerr_phase(1e16, 2.7e-20, 1e-3, 1.6e-6):.3f} rad")
preset = rasputnyi2026_preset()
for key, value in preset.items():
    print(f"  {key:18s} {value}")

# %% [markdown]
# The experiment as the library models it: a single-mode BSV driver, a Kerr medium that `kerr_bsv.kerr_map_ensemble`
# models at the preset's $\gamma$, and the f-2f interferometer that `kerr_bsv.f2f_single_shot` simulates at the
# phase noise of section 4. Both are functions, not classes, so the drawing names them (`viz.modelled`) and their
# values are `set`.

# %%
kerr = viz.modelled("Kerr medium", by="ultrafastq.kerr_bsv.kerr_map_ensemble", glyph="kerr_crystal",
                    takes=("driver",), gives=("same",), kerr_gamma=preset["kerr_gamma"])
f2f = viz.modelled("f-2f interferometer", by="ultrafastq.kerr_bsv.f2f_single_shot", glyph="spectrometer",
                   takes=("driver",), phase_noise=0.5)
viz.setup(BSVDriver(1), kerr, f2f)

# %% [markdown]
# ## 2. The Kerr map: same photons, new shape
#
# `sample_bsv_husimi(r, n_samples)` draws the Husimi function of BSV in amplitude units, anti-squeezed along
# $x = \mathrm{Re}\,\alpha$ (variances $(e^{\pm 2r}+1)/4$). `kerr_map_ensemble(samples, gamma)` applies the mean-field
# Kerr map shot by shot; the photon number of every draw is unchanged, because the Kerr unitary
# $e^{i(\gamma/2)\hat n(\hat n - 1)}$, whose mean-field limit is this map, commutes with $\hat n$. The panels show the
# distribution at four mean nonlinear phases.

# %%
from ultrafastq.kerr_bsv import kerr_map_ensemble, sample_bsv_husimi

r = preset["r_sample"]
s = sample_bsv_husimi(r, n_samples=200000, rng=np.random.default_rng(2))
I = np.abs(s[0]) ** 2
mean_I = I.mean()
v, v_perp = np.var(s[0].real), np.var(s[0].imag)
print(f"r = {r}: <|alpha|^2> = {mean_I:.3f},  Var x = {v:.3f} ((e^2r+1)/4 = {(np.exp(2 * r) + 1) / 4:.3f}),  "
      f"Var p = {v_perp:.4f} ((e^-2r+1)/4 = {(np.exp(-2 * r) + 1) / 4:.4f})")

phases = (0.0, 0.1, 0.3, 1.0)
mapped = {phi: kerr_map_ensemble(s, phi / mean_I) for phi in phases}
invariant = all(np.allclose(np.abs(out["samples"]) ** 2, np.abs(s) ** 2, rtol=1e-12) for out in mapped.values())
g2_before = np.mean(I**2) / mean_I**2
I_after = np.abs(mapped[1.0]["samples"][0]) ** 2
g2_after = np.mean(I_after**2) / np.mean(I_after) ** 2
print(f"photon number of every draw unchanged: {invariant};  intensity g2 before {g2_before:.6f}, after {g2_after:.6f}")

# %% [markdown]
# The `kerr_husimi` view draws these samples (its sampler at the notebook's $r$, size and seed) at the three
# nonlinear phases on one grid, with the cubic fit of the conditional mean in each panel; its badge reads "outside
# validity" because the view states the S up to $\gamma\langle I\rangle \approx 0.1$ (0.1 itself is at the edge,
# "caution" in its checks) and the fit no longer describes the conditional mean at 0.3 and 1.

# %%
viz.mechanism(name="kerr_husimi", r=r, gamma_I=phases[1:], n_samples=200000, seed=2)

# %% [markdown]
# At $\gamma\langle I\rangle = 0.1$ the ellipse bends into an S: bright shots (large $|x|$) are rotated more than dim
# ones. At 0.3 the arms of the S curl, and at the preset's $\gamma\langle I\rangle = 1$ the brightest shots, five or
# more times the mean intensity, wind almost a full turn: the S has become a spiral.
#
# ## 3. The small-phase laws, and where they end
#
# For a small phase, $p' \approx p + \gamma x(x^2 + p^2)$, so the conditional mean of the rotated quadrature is
# $\langle p'|x\rangle = \gamma x^3 + \gamma v_\perp x$ and the odd cross moment is
# $\langle x p'\rangle = \gamma(3v^2 + v v_\perp) \approx 3\gamma v^2$. Both vanish for any Gaussian state.
# `husimi_s_shape` fits the conditional mean with $c_1 x + c_3 x^3$ and flags an S when the cubic term is visible
# (its contribution at $3\sigma_x$ exceeds 5 % of $3\sigma_p$) and the fit explains the conditional mean ($R^2 \ge 0.9$,
# the argument `r2_min`); `nongaussianity_measures` returns the cross moment, the third cross cumulant and the excess
# kurtosis of $p$. The table follows them over the nonlinear phase.

# %%
from ultrafastq.kerr_bsv import husimi_s_shape, nongaussianity_measures

print(f"{'phase':>6s} {'gamma':>8s} {'c3/gamma':>9s} {'fit R^2':>8s} {'S flag':>7s} {'<x p>':>8s} "
      f"{'gamma(3v^2+v v_perp)':>21s} {'excess kurtosis of p':>21s}")
witness = {}
for phi in (0.0, 0.01, 0.03, 0.1, 0.2, 0.3, 1.0):
    g = phi / mean_I
    a = kerr_map_ensemble(s, g)["samples"]
    sh, ng = husimi_s_shape(a), nongaussianity_measures(a)
    predicted = g * (3 * v**2 + v * v_perp)
    witness[phi] = (g, sh, ng, predicted)
    ratio = f"{sh['cubic_coeff'] / g:9.3f}" if g > 0 else f"{'-':>9s}"
    print(f"{phi:6.2f} {g:8.5f} {ratio} {sh['fit_r2']:8.3f} {str(sh['s_shaped']):>7s} {ng['xp_moment']:8.4f} "
          f"{predicted:21.4f} {ng['excess_kurtosis_p']:21.3f}")

# %% [markdown]
# Up to $\gamma\langle I\rangle \approx 0.03$ the cubic coefficient equals $\gamma$ and the cross moment follows its
# law to a few per cent. At 0.1 the S is clearest to the eye and the cubic still explains the conditional mean
# ($R^2 = 0.99$), but its coefficient overshoots $\gamma$ by 40 %: the phase of the brightest shots is no longer small.
# By 0.2 that phase wraps, the cubic explains only 65 % of the conditional mean and the flag drops; from 0.3 on the
# conditional mean is no longer a cubic at all (negative $R^2$). The distribution there is a spiral: plainly
# non-Gaussian, but not an S. The kurtosis of $p$ peaks near 0.1 and falls again as the spiral wraps the tail around.
# So the cubic coefficient measures $\gamma$ only at small phase; at larger phase $\gamma$ is read off directly, as
# below.
#
# ## 4. Single-shot f-2f records and the Kerr constant
#
# The experiment records, for every shot, its energy and its nonlinear phase (from an f-2f interferometer).
# `f2f_single_shot` simulates the records $(I_k, \varphi_k = \gamma I_k + \text{noise})$ and `retrieve_kerr_constant`
# regresses the phase on the energy. The regression is unbiased at any noise level; the noise only lowers the
# correlation.

# %%
from ultrafastq.kerr_bsv import f2f_single_shot, retrieve_kerr_constant

g_true = preset["kerr_gamma"]
retrieved = {}
for noise in (0.1, 0.5, 1.0):
    rec = f2f_single_shot(s, g_true, phase_noise=noise, rng=np.random.default_rng(4))
    retrieved[noise] = (rec, retrieve_kerr_constant(rec))
    ret = retrieved[noise][1]
    print(f"phase noise {noise:3.1f} rad: retrieved gamma = {ret['gamma']:.5f} (true {g_true:.5f}), "
          f"correlation {ret['correlation']:.3f}")

rec, ret = retrieved[0.5]
fig, ax = plt.subplots()
ax.plot(rec["intensity"][::200], rec["phase"][::200], ".", ms=3, alpha=0.5, label="1000 of 200000 shots")
Ifit = np.linspace(0, rec["intensity"][::200].max(), 50)
ax.plot(Ifit, ret["gamma"] * Ifit + ret["offset"], color="C3", label=rf"fit: $\gamma$ = {ret['gamma']:.4f}")
ax.set(xlabel=r"shot energy $|\alpha|^2$", ylabel="f-2f phase (rad)", title="phase noise 0.5 rad")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 5. Loss: a mixture of pure squeezed coherent states
#
# Behind a loss $1 - \eta$ BSV is mixed, and its covariance is $\mathrm{diag}(v_{\max}, v_{\min})$ with
# $v_{\min} = (\eta e^{-2r} + 1 - \eta)/2$. Rasputnyi et al. write it as a mixture of **pure** squeezed coherent
# states: each component is squeezed by $r_c = -\tfrac12\ln(\eta e^{-2r} + 1 - \eta)$, so that it absorbs the whole
# squeezed variance, and the components are displaced along the anti-squeezed axis with a Gaussian spread
# $v_{\max} - e^{2r_c}/2$. The component squeezing is the effective squeezing of the absorption channel, so three
# modules of the library give it independently: `kerr_bsv`, `nongaussian.bsv_mixture_decomposition` and the
# absorption channel of `propagation`.

# %%
from ultrafastq.kerr_bsv import squeezed_coherent_mixture_decomposition
from ultrafastq.nongaussian import bsv_mixture_decomposition, mixture_covariance_residual
from ultrafastq.propagation import absorption_channel
from ultrafastq.states import GaussianState

r0 = 1.2
print(f"{'eta':>4s} {'r_c kerr_bsv':>13s} {'r_c nongaussian':>16s} {'r_c absorption':>15s} {'spread':>7s} "
      f"{'single component':>17s} {'covariance residual':>20s}")
routes = []
for eta in (1.0, 0.9, 0.7, 0.5):
    a = squeezed_coherent_mixture_decomposition(r0, eta)
    b = bsv_mixture_decomposition(r0, eta)
    lossy = absorption_channel(GaussianState.squeezed_vacuum(r0, phi=0.0), eta)
    c = -0.5 * np.log(2 * np.linalg.eigvalsh(lossy.cov).min())
    routes.append((a, b["component_squeezing"], c, mixture_covariance_residual(b)))
    print(f"{eta:4.1f} {a['component_squeezing']:13.10f} {b['component_squeezing']:16.10f} {c:15.10f} "
          f"{a['displacement_variance']:7.3f} {str(a['pure_single_component']):>17s} {routes[-1][3]:20.1e}")
print("Wigner negativity observable in the mixture:", routes[-1][0]["wigner_negativity_observable_mixture"],
      "-- carried by:", routes[-1][0]["negativity_carrier"])

# %% [markdown]
# **A Fock-space demonstrator.** The Kerr evolution of one pure component, $e^{i\kappa\hat n^2}$ applied to a displaced
# squeezed state, develops Wigner negativity, and that negativity survives moderate loss. Averaged over the spread of
# displacements, the negativities of the components partly cancel. `nongaussian` computes this exactly in a truncated
# Fock space (QuTiP) at a toy scale: $r_0 = 0.6$, transmission 0.8, $\kappa = 0.05$, 40 sampled components. The
# macroscopic statement for $10^{12}$ photons, where loss of order $1/N$ already mixes the state, is taken from the
# paper and is not simulated.

# %%
from ultrafastq.nongaussian import kerr_component_negativity, kerr_mixture_negativity

toy = kerr_mixture_negativity(0.6, 0.8, 0.05, n_samples=40, rng=np.random.default_rng(3))
r_toy = toy["decomposition"]["component_squeezing"]
print(f"component squeezing {r_toy:.4f}, displacement spread {toy['decomposition']['spread_var_beta']:.4f}")
print(f"minimum of the Wigner function: pure component {toy['wigner_min_pure_component']:.4f}, "
      f"mixture {toy['wigner_min_mixture']:.4f}  (ratio {toy['suppression_ratio']:.3f})")
after_loss = {loss: kerr_component_negativity(1.0, r_toy, 0.05, loss=loss)["wigner_min"] for loss in (0.9, 0.7)}
print("pure component through a further loss channel:",
      ", ".join(f"transmission {k}: W_min = {w:.4f}" for k, w in after_loss.items()))

# %% [markdown]
# ## Checks
#
# The Kerr map leaves every photon number and the intensity $g^{(2)}$ unchanged; the null state has no S and no
# witness; at small phase the cubic coefficient equals $\gamma$ and the cross moment follows its law; the S flag is
# raised up to $\gamma\langle I\rangle = 0.1$ and drops from 0.2 on, where the cubic no longer explains the
# conditional mean while the distribution stays non-Gaussian; the f-2f regression recovers $\gamma$ at every noise
# level while the correlation falls; the three routes to the component squeezing agree to round-off and the mixture
# covariance is reproduced exactly; and the toy demonstrator shows a negative pure component, suppressed in the
# mixture, surviving further loss.

# %%
assert invariant and abs(g2_after - g2_before) < 1e-10
g0, sh0, ng0, _ = witness[0.0]
assert not sh0["s_shaped"] and abs(sh0["cubic_coeff"]) < 2e-4 and abs(ng0["excess_kurtosis_p"]) < 0.05
for phi in (0.01, 0.03):
    g, sh, ng, predicted = witness[phi]
    assert abs(sh["cubic_coeff"] / g - 1) < 0.05 and sh["fit_r2"] > 0.99 and sh["s_shaped"]
    assert abs(ng["xp_moment"] / predicted - 1) < 0.05
assert witness[0.1][1]["s_shaped"] and witness[0.1][1]["fit_r2"] > 0.98
assert not any(witness[phi][1]["s_shaped"] for phi in (0.2, 0.3, 1.0))
assert witness[0.2][1]["fit_r2"] < 0.9 and witness[0.3][1]["fit_r2"] < 0 and witness[1.0][1]["fit_r2"] < 0
assert witness[1.0][2]["excess_kurtosis_p"] > 0.5 and witness[1.0][2]["xp_moment"] < 0.1 * witness[1.0][3]
for noise, (rec_n, ret_n) in retrieved.items():
    assert abs(ret_n["gamma"] / g_true - 1) < 0.01
assert retrieved[0.1][1]["correlation"] > retrieved[0.5][1]["correlation"] > retrieved[1.0][1]["correlation"]
for a, b_rc, c_rc, residual in routes:
    assert abs(a["component_squeezing"] - b_rc) < 1e-12 and abs(a["component_squeezing"] - c_rc) < 1e-12
    assert residual < 1e-14 and a["valid"] and a["displacement_variance"] >= 0
assert routes[0][0]["pure_single_component"] and not routes[1][0]["pure_single_component"]
assert toy["wigner_min_pure_component"] < -0.02 and 0.0 < toy["suppression_ratio"] < 0.5
assert all(w < 0 for w in after_loss.values())
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A Kerr medium writes each BSV shot's own intensity onto its phase: the photon statistics are untouched, the
#   phase-space distribution becomes an S and, at a mean nonlinear phase of order one, a spiral; `husimi_s_shape`
#   calls it an S only while the cubic explains the conditional mean ($\gamma\langle I\rangle \lesssim 0.1$ at
#   $r = 1.5$).
# - The cubic law of the S measures $\gamma$ only at small phase ($\gamma\langle I\rangle \lesssim 0.03$); the f-2f
#   regression of phase on energy measures it at any phase.
# - Lossy BSV is exactly a mixture of pure squeezed coherent states; their Kerr-induced Wigner negativity is real but
#   largely averaged away in the mixture.
# - Loss channels and decoherence in general: [chapter 5](../05_propagation_and_decoherence/README.md); witnesses of
#   non-Gaussianity and tomography: [chapter 7](../07_detection_inference_evidence/README.md).
