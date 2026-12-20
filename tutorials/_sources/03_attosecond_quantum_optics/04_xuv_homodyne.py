# %% [markdown]
# RABBITT reads the coherence between harmonics through photoelectrons. To read the quantum state of one harmonic
# mode itself, the proposals of attosecond quantum optics borrow the tools of optical quantum optics. **Homodyne
# detection** overlaps the harmonic with a phase-locked XUV local oscillator (LO) and records the quadrature
# $X_\theta = (a e^{-i\theta} + a^\dagger e^{i\theta})/\sqrt2$, whose vacuum variance is $1/2$. **Photon counting** of
# two harmonic channels gives their correlation functions $g^{(2)}$. This notebook designs both measurements: what
# loss, mode mismatch and LO noise do to measured squeezing, what a heralded harmonic photon looks like in a
# homodyne record, and which correlation witnesses certify a non-classical harmonic pair from a finite number of shots.
#
# A detector of efficiency $\eta$ is a beam splitter that mixes in vacuum:
#
# $$\mathrm{Var}\,X_\theta^{\rm meas} = \eta\,\mathrm{Var}\,X_\theta + \frac{1-\eta}{2},$$
#
# so the measured squeezing of a mode squeezed by $r$ is $-10\log_{10}(\eta e^{-2r} + 1 - \eta)$ dB.
#
# **You will learn**
# - the homodyne trace of a squeezed harmonic mode and the loss it tolerates;
# - how mode mismatch and LO phase noise eat the measured squeezing;
# - the homodyne distribution of a single harmonic photon, and its Wigner function read by displaced parity, negative
#   only above 50 % efficiency;
# - the Cauchy-Schwarz witness with errors, and the Schmidt number of a multi-channel harmonic record.
#
# Library modules used: `ultrafastq.expdesign`, `ultrafastq.measure`, `ultrafastq.nongaussian`, `ultrafastq.states`,
# `ultrafastq.analysis`, `ultrafastq.viz`.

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
# The measurement as `viz.setup` draws it: the harmonic mode squeezed by $r = 1$ (a state as a source) and the
# phase-locked XUV local oscillator, modelled by `xuv_homodyne_trace` with its phase swept from 0 to $\pi$, meet in
# a balanced homodyne detector (`povm.from_homodyne` at $\theta = 0$ and $\eta = 0.5$).

# %%
from ultrafastq.povm import from_homodyne
from ultrafastq.states import GaussianState

lo_source = viz.modelled("XUV local oscillator", by="ultrafastq.expdesign.xuv_homodyne_trace", glyph="attosecond_pulse",
                         gives=("harmonic",), lo_phase="0 to π")
viz.setup((viz.sources.state(GaussianState.squeezed_vacuum(1.0), label="harmonic (r = 1)"), lo_source),
          from_homodyne(0.0, efficiency=0.5))

# %% [markdown]
# ## 1. The homodyne trace of a squeezed harmonic
#
# `expdesign.xuv_homodyne_trace` returns $\mathrm{Var}\,X_\theta$ against the LO phase for a Gaussian state, with the
# detection loss applied. A harmonic mode squeezed by $r = 1$ (8.7 dB) keeps 2.5 dB at $\eta = 0.5$ and 0.8 dB at
# $\eta = 0.2$; the anti-squeezed quadrature survives loss much better than the squeezed one.

# %%
from ultrafastq.expdesign import xuv_homodyne_trace
from ultrafastq.states import GaussianState

r = 1.0
mode = GaussianState.squeezed_vacuum(r)
lo = np.linspace(0.0, np.pi, 181)
fig, ax = plt.subplots()
traces = {}
for eta in (1.0, 0.5, 0.2):
    traces[eta] = xuv_homodyne_trace(mode, lo, detection_efficiency=eta)
    closed = -10 * np.log10(eta * np.exp(-2 * r) + 1 - eta)
    print(f"eta = {eta:.1f}: best squeezing {traces[eta]['squeezing_db']:.3f} dB at theta = {traces[eta]['phase_of_min']:.3f} rad "
          f"(closed form {closed:.3f} dB)")
    ax.plot(lo / np.pi, traces[eta]["variances"], label=f"$\\eta$ = {eta}")
ax.axhline(0.5, color="k", ls=":", label="vacuum 1/2")
ax.set(yscale="log", xlabel="LO phase $\\theta/\\pi$", ylabel="Var $X_\\theta$", title="Homodyne trace, squeezed harmonic (r = 1)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The detector as `povm_elements` draws it at $\eta = 0.5$: the homodyne POVM by its outcome densities for the
# squeezed harmonic ($r = 1$) and for vacuum, along the squeezed quadrature ($\theta = 0$) and the antisqueezed one.
# Loss pulls the squeezed variance from $e^{-2}/2 = 0.068$ up to 0.284, the 2.5 dB of the trace above; the check
# compares both densities with the Gaussians of the loss formula.

# %%
viz.mechanism(name="povm_elements", detector="homodyne", efficiency=0.5, r=r, theta=0.0)

# %% [markdown]
# The measured squeezing against the total efficiency, for three squeezing levels: below $\eta \approx 0.5$ even
# strong squeezing gives less than 3 dB, so the efficiency budget of an XUV homodyne (overlap, grating, detector)
# decides what can be seen.

# %%
etas = np.linspace(0.05, 1.0, 96)
fig, ax = plt.subplots()
for rr in (0.5, 1.0, 1.5):
    sq_db = [xuv_homodyne_trace(GaussianState.squeezed_vacuum(rr), np.array([0.0]), detection_efficiency=e)["squeezing_db"]
             for e in etas]
    ax.plot(etas, sq_db, label=f"r = {rr} ({20 * rr / np.log(10):.1f} dB at the source)")
ax.set(xlabel="total detection efficiency $\\eta$", ylabel="measured squeezing (dB)", title="Squeezing that survives detection")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. Mode mismatch and LO noise
#
# `measure.xuv_homodyne_distribution` gives the measured quadrature distribution of a state written as a sum of
# Gaussians (`nongaussian.SumOfGaussians`). Three effects of a real XUV homodyne enter:
#
# - a mode overlap $\xi$ with the LO acts as loss, $\eta = \xi^2\eta_{\rm det}$;
# - LO phase noise $\sigma_\varphi$ averages the measured angle, mixing in the anti-squeezed quadrature:
#   $\mathrm{Var} = V_x\langle\cos^2\rangle + V_p\langle\sin^2\rangle$, with $\langle\sin^2\rangle = (1 - e^{-2\sigma_\varphi^2})/2$;
# - LO amplitude noise rescales the outcomes.
#
# The squeezed harmonic of section 1 with a 90 % detector:

# %%
from ultrafastq.measure import xuv_homodyne_distribution
from ultrafastq.nongaussian import SumOfGaussians

state = SumOfGaussians.from_gaussian(mode.mean, mode.cov)
x = np.linspace(-6, 6, 481)
rows = []
for xi in (1.0, 0.8):
    for s_phi in (0.0, 0.1, 0.2, 0.3):
        out = xuv_homodyne_distribution(state, x, lo_phase=0.0, mode_overlap=xi, detection_efficiency=0.9, lo_phase_noise=s_phi)
        e = out["effective_efficiency"]
        vx, vp = e * np.exp(-2 * r) / 2 + (1 - e) / 2, e * np.exp(2 * r) / 2 + (1 - e) / 2
        s2 = 0.5 * (1 - np.exp(-2 * s_phi**2))
        rows.append((xi, s_phi, out["variance"], vx * (1 - s2) + vp * s2, out["squeezing_db"]))
        print(f"overlap {xi:.1f}, LO phase noise {s_phi:.1f} rad: eta = {e:.3f}, Var = {out['variance']:.4f} "
              f"(closed form {vx * (1 - s2) + vp * s2:.4f}), squeezing {out['squeezing_db']:.2f} dB")
noisy_amp = xuv_homodyne_distribution(state, x, detection_efficiency=0.9, lo_amplitude_noise=0.1)
print(f"LO amplitude noise 10 %: Var = {noisy_amp['variance']:.4f}, squeezing {noisy_amp['squeezing_db']:.2f} dB")

# %% [markdown]
# A phase noise of 0.3 rad costs more than a 20 % mode mismatch: the anti-squeezed quadrature is 54 times
# larger than the squeezed one, and a little of it is enough.
#
# ## 3. A heralded harmonic photon
#
# Detecting one photon in one harmonic of a twin pair heralds one photon in the other. `heralded_xuv_photon`
# describes the heralded harmonic in a twin-beam model with pair squeezing $r$ and herald efficiency 0.6. The herald
# cannot tell one photon from two, so the state carries a multi-photon tail, $\rho = \sum_n P(n)|n\rangle\langle n|$
# with $P(1) = 0.78$. It stays diagonal in the Fock basis under a loss $\eta$, so its homodyne distribution is
# $\sum_k P'(k)\psi_k(x)^2$, and its Wigner function at the origin is $W(0) = \sum_n P(n)(1-2\eta)^n/\pi$. The
# function returns these, and the same quantities for an ideal $|1\rangle$ (`ideal_fock_*`):
# $P(x) = e^{-x^2}\left[(1-\eta) + 2\eta x^2\right]/\sqrt\pi$, with a dip at $x = 0$, and $W(0) = (1-2\eta)/\pi$.
# Both are negative at the origin only for $\eta > 1/2$; the multi-photon tail makes the heralded state less
# negative and fills the dip.

# %%
from ultrafastq.measure import heralded_xuv_photon

h = heralded_xuv_photon(eta_total=0.7, r=0.6, herald_efficiency=0.6)
print(f"heralded harmonic (r = 0.6, herald efficiency 0.6): g2(0) = {h['g2']:.3f}, mean photons {h['mean_n']:.3f}, "
      f"P(1) = {h['single_photon_fidelity']:.3f}")

fig, ax = plt.subplots()
W0, W0_ideal, herald = {}, {}, {}
for eta in (1.0, 0.7, 0.5, 0.3):
    he = heralded_xuv_photon(eta_total=eta)
    herald[eta] = he
    hd, hi = he["homodyne"], he["ideal_fock_homodyne"]
    W0[eta], W0_ideal[eta] = he["wigner_origin_after_loss"], he["ideal_fock_wigner_origin_after_loss"]
    line = ax.plot(hd["x"], hd["distribution"], label=f"$\\eta$ = {eta}: W(0) = {W0[eta]:+.3f} (ideal {W0_ideal[eta]:+.3f})")
    ax.plot(hi["x"], hi["distribution"], ":", color=line[0].get_color(), lw=1)
    closed = np.exp(-hi["x"] ** 2) * ((1 - eta) + 2 * eta * hi["x"] ** 2) / np.sqrt(np.pi)
    print(f"eta = {eta}: heralded W(0) {W0[eta]:+.4f}, negative {he['negative_after_loss']}; ideal |1> W(0) {W0_ideal[eta]:+.4f} "
          f"(its P(x) within {np.max(np.abs(hi['distribution'] - closed)):.0e} of the closed form); homodyne variance "
          f"{hd['variance']:.4f} (1/2 + eta <n> = {0.5 + eta * he['mean_n']:.4f})")
ax.set(xlabel="quadrature $x$", ylabel="$P(x)$", title="Homodyne distribution of a heralded harmonic photon (dotted: ideal $|1\\rangle$)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# A homodyne marginal never shows a negative Wigner function directly. Displaced parity measurements do, here for an
# ideal single photon after loss. The parity
# of the state displaced by $-\alpha$ is $\langle\Pi(\alpha)\rangle = \pi W(x, p)$ at $x + ip = \sqrt2\alpha$, and each
# shot gives $\pm1$. `displaced_parity_reconstruction` simulates 2000 such shots at each of 17 displacements along
# the real axis. With $\eta = 0.9$ and $0.6$ the negative value at the origin is certified (three standard errors
# below zero); at $\eta = 0.4$ the lossy photon has a positive Wigner function, and nothing is certified.

# %%
from ultrafastq.measure import displaced_parity_reconstruction

photon = SumOfGaussians.fock1()
alphas = np.linspace(-1.6, 1.6, 17).astype(complex)
parity = {}
fig, ax = plt.subplots()
for eta in (0.9, 0.6, 0.4):
    rec = displaced_parity_reconstruction(photon, alphas, n_shots=2000, efficiency=eta, rng=np.random.default_rng(2))
    parity[eta] = rec
    line = ax.errorbar(alphas.real, rec["W_reconstructed"], yerr=3 * rec["se"], fmt="o", ms=3, capsize=2,
                       label=f"$\\eta$ = {eta}: negativity certified {rec['negativity_certified']}")
    ax.plot(alphas.real, rec["W_true"], "-", lw=0.8, color=line[0].get_color())
    k = len(alphas) // 2
    print(f"eta = {eta}: W(0) = {rec['W_reconstructed'][k]:+.4f} +- {rec['se'][k]:.4f} (true {rec['W_true'][k]:+.4f}); "
          f"negativity certified: {rec['negativity_certified']}")
ax.axhline(0, color="k", lw=0.5)
ax.set(xlabel="displacement Re $\\alpha$", ylabel="$W$ (bars: 3 standard errors)",
       title="Displaced parity of a single photon after loss")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The ideal photon itself, as `phase_space` draws it (`SumOfGaussians.fock1()`, the state the parity shots measure):
# its Wigner function is negative around the origin, $\pi W(0, 0) = -1$. Loss $\eta$ raises that value to
# $1 - 2\eta$, so the shots above see it negative at $\eta$ = 0.9 and 0.6 and positive at 0.4.

# %%
viz.mechanism(photon, "phase_space")

# %% [markdown]
# ## 4. Photon-correlation witnesses for a harmonic pair
#
# Two harmonic modes made in pairs, a two-mode squeezed vacuum with $\bar n$ photons per mode, have thermal
# marginals ($g^{(2)}_{11} = g^{(2)}_{22} = 2$) and a cross-correlation $g^{(2)}_{12} = 2 + 1/\bar n$. Classical
# fields obey the Cauchy-Schwarz inequality $g^{(2)}_{12} \le \sqrt{g^{(2)}_{11}g^{(2)}_{22}}$, so the pair
# violates it by $1/\bar n$. Losses thin the counts but leave these normalized moments unchanged. The cell below
# draws 20 000 shots of the pair at $\bar n = 1$ (seeded), detected with 30 % efficiency in each arm. It estimates
# the three $g^{(2)}$ with a bootstrap covariance and passes them to `expdesign.cauchy_schwarz_witness`, which
# requires a margin of three standard errors. It does the same for a classical control: one thermal mode split
# in two, which sits exactly on the bound.

# %%
from ultrafastq.analysis import cross_g2_estimate
from ultrafastq.expdesign import cauchy_schwarz_witness

rng = np.random.default_rng(7)
n_shots, nbar, eff = 20000, 1.0, 0.3
pairs = rng.geometric(1.0 / (1.0 + nbar), n_shots) - 1                     # thermal photon number, shared by the pair
twin = (rng.binomial(pairs, eff), rng.binomial(pairs, eff))
split = rng.geometric(1.0 / (1.0 + 2 * nbar), n_shots) - 1                  # one thermal mode on a 50:50 splitter
classical = rng.binomial(split, 0.5)
classical = (rng.binomial(classical, eff), rng.binomial(split - classical, eff))


def g2_set(a, b):
    ma, mb = a.mean(), b.mean()
    return np.array([(a * (a - 1)).mean() / ma**2, (b * (b - 1)).mean() / mb**2, (a * b).mean() / (ma * mb)])


witness = {}
for name, (a, b) in (("two-mode squeezed pair", twin), ("split thermal mode", classical)):
    est = g2_set(a, b)
    idx = rng.integers(0, n_shots, size=(300, n_shots))
    cov = np.cov(np.array([g2_set(a[i], b[i]) for i in idx]).T)
    witness[name] = cauchy_schwarz_witness(*est, cov=cov, z_min=3.0)
    w = witness[name]
    boot = cross_g2_estimate(a, b, n_bootstrap=300, rng=np.random.default_rng(3))
    print(f"{name:23s}: g2_11 {est[0]:.3f}, g2_22 {est[1]:.3f}, g2_12 {est[2]:.3f}; ratio {w['ratio']:.3f}, "
          f"margin {w['margin']:+.3f} +- {w['margin_se']:.3f} (z = {w['z']:+.1f}) -> violated: {w['violated']}; "
          f"bootstrap 95 % lower bound of the ratio {boot['ci95'][0]:.3f}")

# %% [markdown]
# A spectrometer that records many harmonic channels shot by shot gives an intensity covariance matrix.
# `expdesign.schmidt_mode_decomposition` normalizes it and counts its effective modes, the Schmidt number $K$.
# Five channels whose intensities all follow one fluctuating driver form a single supermode ($K \approx 1$). Five
# channels that fluctuate independently give $K = 5$.

# %%
from ultrafastq.expdesign import schmidt_mode_decomposition

rng = np.random.default_rng(11)
drive = rng.gamma(1.0, 1.0, 5000)                                           # one exponential (single-mode BSV) driver
gain = np.array([1.0, 0.8, 0.6, 0.45, 0.3])
common = drive[:, None] * gain[None, :] + 0.05 * rng.standard_normal((5000, 5))
independent = rng.gamma(1.0, 1.0, (5000, 5)) * gain[None, :]
K, decs = {}, {}
for name, shots in (("one common driver", common), ("independent channels", independent)):
    dec = schmidt_mode_decomposition(np.cov(shots.T))
    K[name], decs[name] = dec["schmidt_number"], dec
    print(f"{name:21s}: Schmidt number {dec['schmidt_number']:.3f}, leading weights {np.round(dec['weights'][:3], 3)}")

# %% [markdown]
# The two decompositions as `viz.draw` draws them, each by its Schmidt weights with $K$: one common driver puts the
# weight in one supermode ($K = 1.02$), independent channels share it among five ($K = 5.00$). The badges read "? no
# validity statement": `schmidt_mode_decomposition` states none.

# %%
display(viz.draw(decs["one common driver"]), viz.draw(decs["independent channels"]))

# %% [markdown]
# ## Checks
#
# The homodyne traces against the loss formula, the LO phase-noise variances against their closed form (within the
# 2 % of the library's 21-point phase average), the heralded photon's $W(0)$ and homodyne variance against their
# closed forms with the sign change at $\eta = 1/2$ (and the ideal photon below it), the displaced-parity
# reconstruction (within five standard errors of the true
# Wigner function, negativity certified exactly where it exists), the Cauchy-Schwarz verdicts (violated for the twin
# pair, not for the split thermal mode), and the Schmidt numbers.

# %%
for eta, tr in traces.items():
    assert abs(tr["squeezing_db"] + 10 * np.log10(eta * np.exp(-2 * r) + 1 - eta)) < 1e-9
    assert abs(tr["phase_of_min"]) < 1e-12
assert all(abs(v_lib / v_cf - 1) < 0.02 for _, _, v_lib, v_cf, _ in rows)
assert rows[0][4] > rows[3][4] and rows[4][4] < rows[0][4]
for eta, he in herald.items():
    pn = he["p_n"]
    assert abs(W0[eta] - np.sum(pn * (1 - 2 * eta) ** np.arange(pn.size)) / np.pi) < 1e-12
    assert abs(W0_ideal[eta] - (1 - 2 * eta) / np.pi) < 1e-9
    assert np.isclose(he["homodyne"]["variance"], 0.5 + eta * he["mean_n"], rtol=1e-3)
assert W0[0.7] < 0 < W0[0.3] and abs(W0[0.5]) < 1e-9 and W0_ideal[0.7] < W0[0.7]
assert h["g2"] < 1.0
assert parity[0.9]["negativity_certified"] and parity[0.6]["negativity_certified"]
assert not parity[0.4]["negativity_certified"]
for eta, rec in parity.items():
    assert np.all(np.abs(rec["W_reconstructed"] - rec["W_true"]) <= 5 * rec["se"] + 1e-12)
assert witness["two-mode squeezed pair"]["violated"] and witness["two-mode squeezed pair"]["z"] > 3
assert not witness["split thermal mode"]["violated"]
assert abs(K["one common driver"] - 1) < 0.05 and abs(K["independent channels"] - 5) < 0.2
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Homodyne detection of a harmonic mode measures its quadratures; loss pulls the variance towards the vacuum
#   1/2, and below $\eta \approx 0.5$ even 13 dB of squeezing shows less than 3 dB.
# - LO phase noise mixes in the anti-squeezed quadrature and costs more than a moderate mode mismatch.
# - A heralded harmonic photon shows a dip at $x = 0$, partly filled by its multi-photon tail; its Wigner function is
#   negative at the origin only above $\eta = 1/2$, and displaced parity reads it.
# - Photon counting certifies a non-classical harmonic pair through the Cauchy-Schwarz margin with its error; the
#   Schmidt number of a multi-channel record counts its supermodes.
# - Next: interferometers in which the quantum field drives the harmonics ([3.5](05_two_colour_interferometers.ipynb)).
# - Related: the quantum states of the harmonics, [chapter 2](../02_quantum_hhg/README.md); detectors and statistical
#   inference, [chapter 7](../07_detection_inference_evidence/README.md).
