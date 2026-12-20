# %% [markdown]
# In attosecond streaking an XUV pulse ionizes an atom at a delay $\tau$ inside an infrared (IR) field. The
# photoelectron then gains the momentum kick of the IR vector potential at its birth, $p = p_0 - A(\tau)$, so the
# spectrogram of photoelectron momenta against delay maps out the IR field. If the IR field is quantum, the kick is
# an operator: the vector potential is proportional to a field quadrature, $p \to p_0 - \kappa f(\tau)\hat X_{\omega\tau}$,
# with $\hat X_\theta = \cos\theta\,\hat x + \sin\theta\,\hat p$. The electron samples the quadrature at the phase
# $\omega\tau$, delay by delay (Stammer, Rivera-Dean, Pisanty and Lewenstein; Zhou, Mao, He and He; both preprints):
#
# $$\langle p(\tau)\rangle = p_0 - \kappa f\,\langle\hat X_{\omega\tau}\rangle,\qquad
# \langle\Delta p^2(\tau)\rangle = \sigma_0^2 + \kappa^2 f^2\,\mathrm{Var}\,\hat X_{\omega\tau}.$$
#
# The first moment oscillates at $\omega$ with the coherent amplitude and never sees squeezing. The second moment of
# a squeezed field, $\mathrm{Var}\,\hat X_\theta = \tfrac12[\cosh 2r - \sinh 2r\cos(2\theta - \theta_s)]$, oscillates
# at $2\omega$ and dips below the vacuum value $1/2$.
#
# **You will learn**
# - the spectrogram of a squeezed-coherent IR field, and the split between its first and second moments;
# - how one trace returns $|\alpha|$, $\varphi$, $r$ and $\theta_s$ and certifies squeezing below shot noise;
# - why classical noise, which also modulates the variance, never certifies, and where $g^{(2)}$ is blind;
# - how long the photoelectron wavepacket may be before the certification fails, and what a full SFA spectrogram adds.
#
# Library modules used: `ultrafastq.quantum_streaking`, `ultrafastq.atto_interferometry`, `ultrafastq.states`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

W = 0.057                                            # IR frequency, 800 nm (a.u.)
AU_AS = 24.188843
TAU = np.linspace(0, 6 * 2 * np.pi / W, 400)       # six IR cycles of delay

# %% [markdown]
# ## 1. The spectrogram of a squeezed-coherent IR field
#
# `streaking_trace` gives the photoelectron momentum distribution at each delay: a Gaussian with the two moments
# above, in the impulsive single-mode model. The IR state is a coherent amplitude $2e^{0.786i}$ squeezed by
# $r = 0.6$ at $\theta_s = 1.572$ rad (`squeezed_vacuum(r, phi)` squeezes at $\theta_s = 2\phi$). The coupling
# $\kappa = 0.08$ a.u. is the momentum kick per unit quadrature, and $\sigma_0^2 = 2\times10^{-4}$ a.u. is the
# intrinsic width that the XUV bandwidth gives.

# %%
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState

alpha, phi, r, theta_s = 2.0, 0.786, 0.6, 1.572
squeezed = GaussianState.squeezed_vacuum(r, phi=theta_s / 2).displaced(alpha * np.exp(1j * phi))
coherent = GaussianState.vacuum().displaced(alpha * np.exp(1j * phi))
p_grid = np.linspace(1.6, 2.4, 300)
tr = streaking_trace(squeezed, TAU, omega=W, coupling=0.08, sigma0_sq=2e-4, p_grid=p_grid)
tr_c = streaking_trace(coherent, TAU, omega=W, coupling=0.08, sigma0_sq=2e-4)
print(f"provenance tag: {tr['provenance']}")
print(f"largest difference of the means: {np.max(np.abs(tr['mean_p'] - tr_c['mean_p'])):.1e} a.u.")

# %% [markdown]
# The experiment as `viz.setup` draws it: the XUV pulse (its intrinsic momentum width $\sigma_0^2$) and the
# squeezed-coherent IR field (a state as a source) meet on the target atom, modelled by `streaking_trace` with the
# coupling $\kappa$, whose photoelectrons go to the electron spectrometer.

# %%
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer

xuv = viz.modelled("XUV pulse", by="ultrafastq.quantum_streaking.streaking_trace", glyph="attosecond_pulse",
                   gives=("harmonic",), sigma0_sq="2e-4")
atom = viz.modelled("target atom", by="ultrafastq.quantum_streaking.streaking_trace", glyph="atom",
                    takes=("harmonic", "quantum"), gives=("electron",), coupling="0.08 a.u.")
viz.setup((xuv, viz.sources.state(squeezed, label="squeezed-coherent IR")), atom, ElectronSpectrometer())

# %% [markdown]
# The IR state as `phase_space` draws it: the coherent amplitude $2e^{0.786i}$ squeezed by $r = 0.6$ at
# $\theta_s = 1.572$ rad, with $\langle n\rangle = 4 + \sinh^2 r = 4.41$ photons.

# %%
viz.mechanism(squeezed, "phase_space")

# %% [markdown]
# The spectrogram as `streaking_map` draws it from the same state, over two IR periods: the momentum distribution
# with its mean $p_0 - \kappa\langle\hat X_{\omega\tau}\rangle$ (dashed), which a coherent field of the same
# amplitude shares, and the variance, oscillating at $2\omega$ and dipping below the shot noise of a coherent field,
# $\sigma_0^2 + \kappa^2/2$. The badge reads "outside validity": $\rho = \kappa^2/2\sigma_0^2 = 16$ exceeds the
# capability's 10. A photoelectron that narrow lasts about $1/\omega$, where the impulsive model overstates the
# $2\omega$ modulation (section 5 shows by how much).

# %%
viz.mechanism(squeezed, "streaking_map", omega=W, coupling=0.08, sigma0_sq=2e-4)

# %% [markdown]
# ## 2. One trace, the full retrieval and a certification
#
# `first_moment_displacement` fits the $\omega$ oscillation of the mean and returns $|\alpha|$ and $\varphi$.
# `second_moment_2omega` fits the $2\omega$ oscillation of the variance and returns its extremes in vacuum units,
# $r$ and $\theta_s$. `certify_squeezing` combines the two and certifies squeezing when the minimum variance lies
# below the vacuum reference $1/2$. A squeezing of $r = 0.6$ is $10\log_{10}e^{2r} = 5.21$ dB below shot noise. The
# coherent control has no $2\omega$ modulation at all.

# %%
from ultrafastq.quantum_streaking import certify_squeezing, second_moment_2omega

cert = certify_squeezing(tr)
print(f"|alpha| = {cert['alpha_abs']:.4f} (true {alpha}), phi = {cert['coherent_phase']:.4f} (true {phi}), "
      f"r = {cert['r_retrieved']:.4f} (true {r}), theta_s = {cert['squeeze_phase']:.4f} (true {theta_s})")
print(f"certified: {cert['certified']}, minimum variance {cert['var_min']:.4f}, {cert['db_below_shot_noise']:.2f} dB below "
      f"shot noise (10 log10 e^2r = {10 * np.log10(np.exp(2 * r)):.2f} dB)")
m2c = second_moment_2omega(tr_c)
print(f"coherent control: modulation depth {m2c['modulation_depth']:.1e}, certified {certify_squeezing(tr_c)['certified']}")

# %% [markdown]
# The same moments follow from the parametrized forward model of Zhou and He, `streaking_quantum_noise`, once its
# field amplitudes are matched to the quantized ones: $E_c/\omega = \kappa\sqrt2|\alpha|$ for the coherent part,
# $E_V/\omega = \kappa/\sqrt2$ for the vacuum. That model also retrieves $\varphi$ and $\theta_s$ by least squares.

# %%
from ultrafastq.atto_interferometry import streaking_quantum_noise

zh = streaking_quantum_noise(TAU, r, theta_s, W, phi=phi, E_c=0.08 * np.sqrt(2) * alpha * W, E_v=0.08 * W / np.sqrt(2),
                             sigma0_sq=2e-4, p0=2.0, envelope_fn=np.ones_like)
print(f"largest difference: mean {np.max(np.abs(zh['mean_p'] - tr['mean_p'])):.1e}, variance "
      f"{np.max(np.abs(zh['var_p'] - tr['var_p'])):.1e}; retrieved phi {zh['phi_retrieved']:.4f}, theta_s {zh['theta_retrieved']:.4f}")

# %% [markdown]
# ## 3. Classical noise modulates, but never certifies
#
# A classical mixture of coherent states also gives a $2\omega$-modulated variance: amplitude noise, phase (CEP)
# noise and delay jitter all spread the streaked mean (`classical_noise_trace`). Its field variance stays at or above
# the vacuum value $1/2$, because classical randomness only adds variance to the vacuum noise. The cell below adds 5 %
# amplitude noise, 0.1 rad phase noise and 5 a.u. (121 as) of delay jitter to the coherent field.

# %%
from ultrafastq.quantum_streaking import classical_noise_trace

cl = classical_noise_trace(alpha, TAU, omega=W, coupling=0.08, sigma0_sq=2e-4, phi=phi, amplitude_noise=0.05,
                           phase_noise=0.1, delay_jitter=5.0)
m2_cl = second_moment_2omega(cl)
cert_cl = certify_squeezing(cl)
print(f"classical mixture: 2w modulation depth {m2_cl['modulation_depth']:.3f}, minimum field variance {m2_cl['var_min']:.4f} "
      f"(vacuum 0.5; closed form {cl['var_min_apparent']:.4f}), certified {cert_cl['certified']}; "
      f"retrieved phase {cert_cl['coherent_phase']:.4f} rad (phi = {phi})")

fig, ax = plt.subplots()
for name, t_ in (("squeezed-coherent (r = 0.6)", tr), ("classical noise", cl), ("coherent", tr_c)):
    ax.plot(TAU * AU_AS / 1000, (t_["var_p"] - 2e-4) / 0.08**2, label=name)
ax.axhline(0.5, color="k", ls=":", label="vacuum 1/2")
ax.set(xlim=(0, 6), xlabel="XUV-IR delay (fs)", ylabel="field quadrature variance (vacuum units)",
       title="Streaked variance in vacuum units")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. The $g^{(2)}$ blind spot
#
# `g2_blind_spot_demo` builds a constructed case. Two balanced degenerate BSV modes with $\bar n = 25$ photons each
# have $g^{(2)} = 1 + 2/M + 1/(M\bar n) = 2.02$, almost the value 2 of single-mode thermal light, as the mode-number
# law predicts for $M = 2$. One second-order intensity moment cannot tell the two fields apart. The delay-resolved
# variance can: the BSV modulates with depth $\tanh 2r \approx 1$ and is certified, the thermal field does not
# modulate at all. More moments or more modes would also separate them; the point is what one measured $g^{(2)}$ does
# not say. The certificate is that of the impulsive limit: squeezing this strong ($r = 2.31$, 20 dB) leaks into the
# minimum for any wavepacket longer than 42 as (section 5), so with a real photoelectron only the contrast survives,
# a variance that modulates against one that does not.

# %%
from ultrafastq.quantum_streaking import g2_blind_spot_demo

demo = g2_blind_spot_demo(nbar_per_mode=25.0)
print(f"g2: two-mode BSV {demo['g2_bsv']:.3f}, thermal {demo['g2_thermal']:.3f} (gap {demo['g2_gap']:.3f})")
print(f"2w modulation depth: BSV {demo['bsv']['modulation_depth']:.4f}, thermal {demo['thermal']['modulation_depth']:.1e}; "
      f"certified: BSV {demo['bsv_certified']}, thermal {demo['thermal_certified']}")
print(f"the BSV's squeezing stays certifiable up to a wavepacket of {demo['wavepacket_limit_as']:.0f} as rms")

# %% [markdown]
# ## 5. A finite photoelectron wavepacket
#
# The electron is not released at one instant. A Gaussian spread $\tau_e$ of release times makes it sample a range of
# quadrature phases, with the Fourier weight $B = e^{-\omega^2\tau_e^2/2}$ at the IR frequency. The anti-squeezed
# quadrature then leaks into the minimum:
#
# $$V_{\rm min,eff} = V_X + \tfrac12(V_P - V_X)(1 - B^4),$$
#
# and the bright mean field adds a classical blur, which a coherent reference with the same $|\alpha|$ and wavepacket
# cancels (`certification_limits`). Stronger squeezing leaks more, so it tolerates a shorter wavepacket: for a given
# $B$ the best squeezing is $r_{\rm opt} = \tfrac14\ln[(1+B^4)/(1-B^4)]$. Without a calibration the blur stays, and
# what it adds to the minimum depends on the angle between the squeezed quadrature and the coherent amplitude
# (`squeezing_angle`). The state of this notebook is amplitude-squeezed ($\theta_s/2 = \varphi$): its variance
# minimum lies where the blur is smallest, the most favourable alignment, and the trace with $\tau_e = 5$ a.u.
# (121 as) confirms the uncalibrated value. Phase-squeezed light of the same $r$ and $|\alpha|$ has its minimum where
# the blur is largest.

# %%
from ultrafastq.quantum_streaking import certification_limits

tau_e = np.linspace(0.0, 14.0, 141)
fig, ax = plt.subplots()
limits = {}
for rr in (0.3, 0.6, 1.0):
    lim = certification_limits(rr, W, alpha, tau_e)
    limits[rr] = lim
    ax.plot(tau_e * AU_AS, lim["v_min_effective"], label=f"r = {rr}: certifiable up to {lim['tau_e_max_calibrated'] * AU_AS:.0f} as")
ax.axhline(0.5, color="k", ls=":", label="vacuum 1/2")
ax.set(xlabel="rms release-time spread $\\tau_e$ (as)", ylabel="$V_{min,eff}$ (calibrated)", ylim=(0, 0.9),
       title="Squeezing seen by a finite wavepacket")
ax.legend(fontsize=8)
fig.tight_layout()

tw = streaking_trace(squeezed, TAU, omega=W, coupling=0.08, sigma0_sq=2e-4, wavepacket=dict(tau_e=5.0))
m2w = second_moment_2omega(tw)
unc = certification_limits(r, W, alpha, 5.0, calibrated=False, squeezing_angle=theta_s / 2 - phi)
print(f"tau_e = 5 a.u.: B = {tw['blur_factor']:.4f}; fitted minimum variance {m2w['var_min']:.4f} "
      f"(uncalibrated limit {unc['v_min_effective'][0]:.4f}, calibrated {certification_limits(r, W, alpha, 5.0)['v_min_effective'][0]:.4f})")
phase_sq = GaussianState.squeezed_vacuum(r, phi=phi + np.pi / 2).displaced(alpha * np.exp(1j * phi))
m2p = second_moment_2omega(streaking_trace(phase_sq, TAU, omega=W, coupling=0.08, sigma0_sq=2e-4, wavepacket=dict(tau_e=5.0)))
unc_p = certification_limits(r, W, alpha, 5.0, calibrated=False, squeezing_angle=np.pi / 2)
print(f"phase-squeezed, same r and |alpha|: fitted minimum variance {m2p['var_min']:.4f} (uncalibrated limit "
      f"{unc_p['v_min_effective'][0]:.4f}); without a calibration certifiable up to {unc['tau_e_max_uncalibrated'] * AU_AS:.0f} as "
      f"(amplitude-squeezed) and {unc_p['tau_e_max_uncalibrated'] * AU_AS:.0f} as (phase-squeezed)")
print(f"optimal squeezing for B = {unc['blur_factor'][0]:.3f}: r = {unc['r_optimal'][0]:.3f}, V_min = {unc['v_min_optimal'][0]:.4f}")

# %% [markdown]
# ## 6. Beyond the impulsive model: the SFA spectrogram
#
# `measure.sfa_streaking_spectrogram` computes the spectrogram from the strong-field-approximation amplitude. It
# includes a finite XUV pulse (here of 4 a.u., about 100 as, rms intensity duration), the $A^2$ phase and a hydrogenic
# dipole. The quantum field enters by Wigner sampling of classical vector potentials (60 samples). The same call also
# returns the mean-field spectrogram. Even for a coherent field, the width oscillates at $2\omega$. The electrons are
# born over the XUV pulse, and the vector potential changes across their birth times, which adds the classical
# streaking blur
#
# $$\mathrm{Var}_t[A] \ni \tfrac12A_0^2\left(e^{-2\omega^2\sigma_t^2} - e^{-\omega^2\sigma_t^2}\right)\cos 2\omega\tau,$$
#
# the `var_p_blur` of the wavepacket model above with $\tau_e = \sigma_t$. A vacuum-units reading of the width
# would mistake it for a modulated quadrature variance. `retrieve_from_spectrogram` therefore also fits the mean-field
# spectrogram. It returns the quadrature variance of the excess over it: 1/2 for a coherent field, and the squeezing,
# reduced by the release-time leakage of section 5, for a squeezed one. These are Monte-Carlo estimates. The same 60
# samples serve every delay, so a sample variance carries a relative error of about $\sqrt{2/60} \approx 18\,\%$,
# and the sampling noise also lowers the minimum a little.

# %%
from ultrafastq.measure import retrieve_from_spectrogram, sfa_streaking_spectrogram

d_sfa = np.linspace(0, 2 * np.pi / W, 16, endpoint=False)
p_sfa = np.linspace(1.0, 3.2, 200)
sfa = {}
for name, st in (("coherent", GaussianState.vacuum().displaced(alpha)),
                 ("squeezed, r = 0.6", GaussianState.squeezed_vacuum(r).displaced(alpha))):
    spec = sfa_streaking_spectrogram(st, d_sfa, p_sfa, omega=W, coupling=0.08, xuv_duration=4.0, n_samples=60,
                                     rng=np.random.default_rng(0))
    sfa[name] = (spec, retrieve_from_spectrogram(spec))
A0 = 0.08 * np.sqrt(2) * alpha
blur = 0.5 * A0**2 * (np.exp(-(W * 4.0) ** 2) - np.exp(-2 * (W * 4.0) ** 2))
v_leak = certification_limits(r, W, alpha, 4.0)["v_min_quantum"][0]
for name, (spec, ret) in sfa.items():
    print(f"{name:18s}: width modulation {ret['var_p_modulation']:.5f} (classical spectrogram {ret['classical_modulation']:.5f}); "
          f"vacuum-units quadrature variance {ret['quadrature_variance_min_plus_floor']:.3f}-{ret['quadrature_variance_max_plus_floor']:.3f}; "
          f"excess over the mean field {ret['excess_quadrature_variance_min']:.3f}-{ret['excess_quadrature_variance_max']:.3f}")
print(f"classical blur 1/2 A0^2 (e^-w2s2 - e^-2w2s2) = {blur:.5f}; wavepacket model's minimum at tau_e = 4 a.u.: {v_leak:.3f}")

fig, ax = plt.subplots()
for name, (spec, ret) in sfa.items():
    ax.plot(d_sfa * AU_AS / 1000, spec["var_p"], "o-", ms=3, label=f"{name}, Wigner-sampled SFA")
S_cl = sfa["coherent"][0]["classical_spectrogram"]
nrm = np.trapezoid(S_cl, p_sfa, axis=1)
m_cl = np.trapezoid(S_cl * p_sfa, p_sfa, axis=1) / nrm
ax.plot(d_sfa * AU_AS / 1000, np.trapezoid(S_cl * (p_sfa[None, :] - m_cl[:, None]) ** 2, p_sfa, axis=1) / nrm, "k--",
        label="mean field (classical)")
ax.set(xlabel="XUV-IR delay (fs)", ylabel="Var $p$ (a.u.)", title="SFA streaking: width against delay (4 a.u. XUV pulse)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The coupling $\kappa = 0.08$ a.u. used throughout is large. It is the single-photon vector-potential kick of a
# field confined to about $(1.7\ \mathrm{nm})^3$; a free-space focus gives $\kappa \approx 10^{-7}$ a.u. What the
# certification costs in electrons as the coupling shrinks is the subject of [3.10](10_streaking_certification.ipynb).
#
# ## Checks
#
# The coherent and squeezed means coincide; the retrieval returns the four parameters and the 5.21 dB; the coherent
# control is flat and not certified; the Zhou-He forward model agrees to round-off; the classical mixture stays at or
# above the vacuum, is not certified and returns the phase $\varphi$ of its coherent amplitude; the $g^{(2)}$ blind spot
# separates the fields only in streaking; the wavepacket's trace agrees with the uncalibrated closed form for the
# amplitude- and the phase-squeezed alignment; and the SFA
# spectrogram's coherent width modulation is the classical blur (within 8 %), with an excess of 1/2 for coherent light
# and a squeezed minimum at the wavepacket model's, both within two Monte-Carlo standard errors.

# %%
assert np.max(np.abs(tr["mean_p"] - tr_c["mean_p"])) < 1e-12
assert cert["certified"] and abs(cert["alpha_abs"] - alpha) < 1e-9 and abs(cert["coherent_phase"] - phi) < 1e-9
assert abs(cert["r_retrieved"] - r) < 1e-9 and abs(cert["squeeze_phase"] - theta_s) < 1e-9
assert abs(cert["db_below_shot_noise"] - 10 * np.log10(np.exp(2 * r))) < 1e-6
assert m2c["modulation_depth"] < 1e-12 and not certify_squeezing(tr_c)["certified"]
assert np.max(np.abs(zh["mean_p"] - tr["mean_p"])) < 1e-12 and np.max(np.abs(zh["var_p"] - tr["var_p"])) < 1e-12
assert m2_cl["modulates_at_2w"] and m2_cl["var_min"] >= 0.5 and not cert_cl["certified"]
assert abs(m2_cl["var_min"] - cl["var_min_apparent"]) < 1e-3
assert demo["g2_gap"] < 0.05 and demo["bsv_certified"] and not demo["thermal_certified"]
assert limits[1.0]["tau_e_max_calibrated"] < limits[0.6]["tau_e_max_calibrated"] < limits[0.3]["tau_e_max_calibrated"]
assert abs(m2w["var_min"] - unc["v_min_effective"][0]) < 1e-3
assert abs(m2p["var_min"] - unc_p["v_min_effective"][0]) < 1e-3 and m2p["var_min"] > m2w["var_min"]
assert unc_p["tau_e_max_uncalibrated"] < unc["tau_e_max_uncalibrated"] < limits[0.6]["tau_e_max_calibrated"]
assert abs(cert_cl["coherent_phase"] - phi) < 1e-9
ret_c, ret_s = sfa["coherent"][1], sfa["squeezed, r = 0.6"][1]
assert abs(ret_c["classical_modulation"] / blur - 1) < 0.05 and abs(ret_c["var_p_modulation"] / blur - 1) < 0.08
mc = 2 * np.sqrt(2 / 60)                        # two Monte-Carlo standard errors (relative) of a 60-sample variance
assert abs(0.5 * (ret_c["excess_quadrature_variance_min"] + ret_c["excess_quadrature_variance_max"]) - 0.5) < 0.5 * mc
assert ret_c["quadrature_variance_max_plus_floor"] - ret_c["quadrature_variance_min_plus_floor"] > 0.3
assert ret_s["excess_quadrature_variance_min"] < 0.5 and abs(ret_s["excess_quadrature_variance_min"] - v_leak) < v_leak * mc
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Streaking samples the IR field's quadrature at the phase $\omega\tau$: the mean gives the coherent amplitude,
#   the $2\omega$ oscillation of the variance gives the squeezing.
# - One trace returns $|\alpha|$, $\varphi$, $r$ and $\theta_s$; squeezing is certified when the minimum variance falls
#   below the vacuum. Classical noise modulates the variance but stays above the vacuum.
# - One $g^{(2)}$ can coincide for squeezed and thermal light; the delay-resolved variance separates them.
# - A finite wavepacket leaks anti-squeezing into the minimum; stronger squeezing needs shorter wavepackets.
# - At the SFA level a finite XUV pulse adds a classical $2\omega$ blur of the width, coherent light included; the
#   excess over the mean-field spectrogram isolates the quantum part.
# - Next: what it takes to certify from counted electrons, with a measured shot-noise reference
#   ([3.10](10_streaking_certification.ipynb)).
