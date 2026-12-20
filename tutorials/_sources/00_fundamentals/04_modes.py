# %% [markdown]
# A quantum state of light is a state *of some modes*: the harmonics $q\omega$ of a driver, the temporal Schmidt modes
# of a squeezed-light source, the orbital-angular-momentum (OAM) modes of a vortex beam. ultrafastQ makes the mode
# explicit. A `Mode` names its *carrier* (time, frequency, space, OAM, polarization, an atomic mode, ...), a label, a
# centre and a width; a mode spec is the ordered tuple of modes a state, a channel or a measurement refers to, and two
# objects compose only when their specs are compatible. On top of the registry sit temporal modes, the quantum pulse
# gate that selects one of them, and one Schmidt routine for every carrier.
#
# **You will learn**
# - the carriers, the spec builders and the compatibility check, with the refusal of a mismatch;
# - Hermite-Gauss temporal modes on a grid, their overlaps, and the quantum pulse gate with its selectivity and its
#   declared regime;
# - the Schmidt decomposition of a joint spectral amplitude against its closed form, and the supermodes of a
#   covariance;
# - basis changes of Gaussian states, and the spatiotemporal carrier with its optical vortices.
#
# Library modules used: `ultrafastq.modes`, `ultrafastq.numerics.quadrature`, `ultrafastq.gaussian_multimode`,
# `ultrafastq.channels`, `ultrafastq.povm`, `ultrafastq.states`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import modes
from ultrafastq.numerics import quadrature
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The measurement of section 3 as a setup: squeezed vacuum ($r = 0.6$) in the first Hermite–Gauss mode $u_0$, a
# quantum pulse gate matched to $u_0$ (conversion 0.5) and a homodyne detector at phase 0 behind it. The objects are
# built here with the values sections 2 and 3 use.

# %%
from ultrafastq.povm import from_homodyne
from ultrafastq.states import GaussianState

t0 = np.linspace(-8.0, 8.0, 1601)
u0 = modes.hermite_gauss_modes(t0, 0.0, 1.0, 1)[0]
viz.setup(viz.sources.state(GaussianState.squeezed_vacuum(0.6), label="squeezed vacuum in u0"),
          modes.QuantumPulseGate(u0, conversion=0.5, weights=quadrature.weights(t0)),
          from_homodyne(0.0, modes=(u0,)))

# %% [markdown]
# ## 1. Carriers, mode specs and compatibility
#
# The registry knows these carriers; an extension adds its own with `modes.register_carrier` (section 6 shows one).
# Spec builders return tuples of `Mode`: the harmonics $q\omega$ of a driver at $\omega$ (atomic units), OAM modes
# $\ell$ at one frequency, polarization modes from Jones vectors. `merge` concatenates specs (a tensor product across
# carriers).

# %%
omega = 0.057                                        # 800 nm, atomic units
harmonics = modes.harmonic_spec(omega, [3, 5, 7])
vortex = modes.oam_spec([-1, 0, 1], omega)
pol = modes.polarization_spec([[1, 1j], [1, -1j]], omega)          # the two circular polarizations
print("carriers:", ", ".join(modes.CARRIERS))
for m in modes.merge(harmonics, vortex[:1], pol[:1]):
    print(f"  {m.carrier:12s} label {str(m.label):3s} centre {m.center:.3f} a.u.  basis {m.basis}")

print("\nharmonics vs harmonics:", modes.compatible(harmonics, harmonics).compatible)
print("harmonics vs vortex:   ", modes.compatible(harmonics, vortex).reasons[0], "...")
print("harmonics vs two of them:", modes.compatible(harmonics, harmonics[:2]).reasons)

# %% [markdown]
# The second comparison as a report: the two specs differ in carrier, so no channel or measurement of one can act on
# the other; the badge reads "incompatible", and the report lists every difference.

# %%
viz.draw(modes.compatible(harmonics, vortex))

# %% [markdown]
# Specs travel with the objects. A channel built for the OAM mode cannot act on a state of the third harmonic: the
# mismatch is a `ConventionMismatch`, a structural error, not a number. (Channels are notebook 0.5.)

# %%
from ultrafastq.capability import ConventionMismatch
from ultrafastq.channels import GaussianChannel
from ultrafastq.gaussian_multimode import MultimodeGaussianState

h3 = MultimodeGaussianState.vacuum(1)
h3.modes = harmonics[:1]
try:
    GaussianChannel.loss([0.5], modes=vortex[2:]).on(h3)
except ConventionMismatch as exc:
    print("refused:", exc)
print("matching spec:", GaussianChannel.loss([0.5], modes=harmonics[:1]).on(h3).modes[0].label, "(the 3rd harmonic)")

# %% [markdown]
# ## 2. Temporal modes
#
# `hermite_gauss_modes` samples the orthonormal Hermite-Gauss modes
# $u_n(t) \propto \mathrm{He}_n((t - t_0)/\sigma)\,e^{-(t-t_0)^2/2\sigma^2}$ on a grid and attaches each function to its
# `Mode`. `overlap_matrix` integrates $\langle u_i | u_j\rangle$ with the library's one quadrature rule
# (`numerics.quadrature.weights`, trapezoid), here on a grid in units of the width $\sigma$.

# %%
t = np.linspace(-8.0, 8.0, 1601)
w = quadrature.weights(t)
family = modes.hermite_gauss_modes(t, 0.0, 1.0, 5)
O = modes.overlap_matrix(family, family, weights=w)
print(f"{len(family)} modes on the '{family[0].carrier}' carrier; largest |<u_i|u_j> - delta_ij| = "
      f"{np.abs(O - np.eye(len(family))).max():.1e}")

fig, ax = plt.subplots()
for m in family[:4]:
    ax.plot(t, m.meta["function"], label=f"$u_{m.label}$")
ax.set(xlim=(-5, 5), xlabel=r"time $t/\sigma$", ylabel=r"$u_n(t)\,\sqrt{\sigma}$", title="Hermite-Gauss temporal modes")
ax.legend(fontsize=8, ncol=4)
fig.tight_layout()

# %% [markdown]
# ## 3. The quantum pulse gate
#
# A quantum pulse gate (QPG) is a sum-frequency process whose pump shape selects the temporal mode it converts. In the
# single-conversion picture it converts input mode $u_k$ with efficiency
# $\eta_k = \eta_0 |\langle u_{\rm gate}|u_k\rangle|^2$, and its *selectivity* is the share of the converted light that
# came from the target. A gate matched to $u_0$ is perfectly selective; a gate of the wrong width also converts
# $u_2, u_4, \dots$. The QPG declares its own regime: time-ordering corrections at high conversion are not included,
# so its capability admits $\eta_0 \le 0.5$, and a larger conversion is outside it.

# %%
matched = modes.QuantumPulseGate(family[0], conversion=0.5, weights=w)
wide = modes.QuantumPulseGate(modes.hermite_gauss_modes(t, 0.0, 2.0, 1)[0], conversion=0.5, weights=w)
for name, gate in (("matched gate", matched), ("gate twice as wide", wide)):
    print(f"{name:19s} efficiencies {np.round(gate.efficiencies(family), 4)}  selectivity {gate.selectivity(family):.4f}")
cap = matched.capability()
print("capability regime:", cap.regime, "| flags:", cap.flags)
print("conversion 0.5 in regime:", cap.in_regime(conversion=0.5)[0], "| conversion 1.0:", cap.in_regime(conversion=1.0))

scan = modes.selectivity_vs_gate_width(family[0], t, np.linspace(0.4, 2.5, 43), 8)
fig, ax = plt.subplots()
ax.plot(scan["widths"], scan["selectivity"], "o-", ms=3)
ax.set(xlabel=r"gate width / mode width", ylabel="selectivity for $u_0$", title="Quantum pulse gate: width mismatch")
fig.tight_layout()

# %% [markdown]
# Used as a measurement, the gate puts a mode filter in front of a detector: the target reaches it with transmissivity
# $\eta = \eta_0|\langle u_{\rm gate}|u_0\rangle|^2$, and the rest is vacuum. Behind a homodyne detector, a squeezed
# vacuum ($r = 0.6$) in $u_0$ shows the variance $\eta\,e^{-2r}/2 + (1 - \eta)/2$. (POVMs are notebook 0.6.)

# %%
from ultrafastq.povm import from_homodyne
from ultrafastq.states import GaussianState

squeezed = GaussianState.squeezed_vacuum(0.6)
qpg_var = {}
for name, gate in (("matched", matched), ("wide", wide)):
    povm = gate.povm(family, from_homodyne(0.0, modes=(family[0],)))
    p = povm.probability(squeezed)
    grid = povm.outcomes.grid
    eta = gate.efficiencies(family)[0]
    qpg_var[name] = (np.sum(p * grid**2) / p.sum(), eta * np.exp(-1.2) / 2 + (1 - eta) / 2)
    print(f"{name:8s} eta = {eta:.3f}: homodyne variance {qpg_var[name][0]:.6f}, mode-filter law {qpg_var[name][1]:.6f}")

# %% [markdown]
# ## 4. One Schmidt routine for every carrier
#
# A pure two-photon (or two-mode) state with joint amplitude $f(\omega_s, \omega_i)$ decomposes as
# $f = \sum_n \sqrt{\lambda_n}\, u_n(\omega_s) v_n(\omega_i)$, with the Schmidt number $K = 1/\sum_n\lambda_n^2$
# counting the effective modes. `modes.schmidt(kernel, carrier)` does this on any carrier. For the double-Gaussian
# amplitude $f \propto e^{-(\omega_s+\omega_i)^2/4\sigma_+^2}\,e^{-(\omega_s-\omega_i)^2/4\sigma_-^2}$ the result is known in
# closed form: $\lambda_n = (1-\mu)\mu^n$ with $\mu = ((\sigma_+ - \sigma_-)/(\sigma_+ + \sigma_-))^2$ and
# $K = (\sigma_+/\sigma_- + \sigma_-/\sigma_+)/2$.

# %%
sp, sm = 1.0, 0.25
xf = np.linspace(-8.0, 8.0, 401)
Ws, Wi = np.meshgrid(xf, xf, indexing="ij")
jsa = np.exp(-(Ws + Wi) ** 2 / (4 * sp**2)) * np.exp(-(Ws - Wi) ** 2 / (4 * sm**2))
res = modes.schmidt(jsa, "frequency", n_modes=8)
mu = ((sp - sm) / (sp + sm)) ** 2
print(f"Schmidt number K = {res.K:.6f}; closed form {(sp / sm + sm / sp) / 2:.6f}")
print("weights:     ", np.round(res.weights[:5], 6))
print("(1 - mu) mu^n:", np.round((1 - mu) * mu ** np.arange(5), 6))

# %%
fig, ax = plt.subplots(figsize=(4.4, 3.8))
ax.pcolormesh(xf, xf, np.abs(jsa.T) ** 2, cmap="magma", shading="auto")
ax.set(xlim=(-4, 4), ylim=(-4, 4), xlabel=r"$\omega_s$ (units of $\sigma_+$)", ylabel=r"$\omega_i$",
       title="joint spectral intensity", aspect="equal")
fig.tight_layout()

# %% [markdown]
# The decomposition as `viz.draw` shows it: the eight weights of `res` with $K$, and its mode functions $|u_k|$
# against $\omega_s$ on the notebook's grid of 401 frequencies (the amplitudes; the signs of the Hermite-Gauss modes
# are not drawn).

# %%
viz.draw(res, grid=xf, grid_label="ω_s (units of σ₊)")

# %% [markdown]
# The same double-Gaussian amplitude ($\sigma_+ = 1$, $\sigma_- = 0.25$) in the view of its mode shapes: the signal
# Schmidt modes, their weights against the geometric law $(1 - \mu)\mu^n$, and the same modes in time, their Fourier
# transforms, computed on the view's own grid of 121 frequencies.

# %%
viz.mechanism(name="mode_shapes", pump_sigma=sp, phasematch_sigma=sm)

# %% [markdown]
# The same call with `convention="intensity"` (or `supermodes`) decomposes a *covariance* of shot-to-shot intensities,
# normalized to a correlation kernel, and counts the supermodes of the fluctuations. A covariance built from two
# independent fluctuating patterns plus a small noise floor has about two supermodes:

# %%
rng = np.random.default_rng(3)
patterns = rng.normal(size=(6, 2))
cov = patterns @ patterns.T + 0.1 * np.eye(6)
sup = modes.supermodes(cov, carrier="frequency")
print(f"supermode weights {np.round(sup.weights, 3)}; K = {sup.K:.3f} ({sup.convention} convention)")

# %% [markdown]
# ## 5. Basis changes
#
# `basis_change(state, U, new_basis)` applies a passive mode transformation $a' = Ua$ to a Gaussian state (through its
# symplectic matrix, `unitary_to_symplectic`) and relabels the spec. The two-mode squeezed vacuum of notebook 0.3 is
# entangled in the basis of its two arms; in the basis $(a \pm b)/\sqrt2$ it is two independent single-mode squeezed
# vacua with variances $e^{-2r}/2$ and $e^{2r}/2$: its *supermodes*.

# %%
r = 0.5
tmsv = MultimodeGaussianState.two_mode_squeezed(r)
tmsv.modes = modes.harmonic_spec(omega, [4, 6])
U = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
super_basis = modes.basis_change(tmsv, U, "supermode", labels=["+", "-"])
print("covariance in the supermode basis:\n", super_basis.cov.round(5) + 0.0)
print("new spec:", [(m.label, m.basis) for m in super_basis.modes])
print(f"e^(-2r)/2 = {np.exp(-2 * r) / 2:.5f}, e^(2r)/2 = {np.exp(2 * r) / 2:.5f}; "
      f"log-negativity {tmsv.log_negativity([0]):.4f} -> {super_basis.log_negativity([0]):.1e}")

# %% [markdown]
# ## 6. The spatiotemporal carrier
#
# The carrier `spatiotemporal` (registered by `modes.spatiotemporal` through `register_carrier`, with the overlap rule
# of separable products) holds modes whose function depends on a transverse coordinate $x$ and time $t$ together. A
# spatiotemporal optical vortex (STOV) $u \propto (x/w_x + i t/w_t)^{\ell} e^{-x^2/2w_x^2 - t^2/2w_t^2}$ carries transverse
# OAM $\ell$; it does not factorize into a function of $x$ times a function of $t$, so its space-time Schmidt number
# exceeds one. For equal widths it is $K = 4^{\ell}/\binom{2\ell}{\ell}$: 2, 8/3, 16/5 for $\ell = 1, 2, 3$.

# %%
from math import comb

xs = np.linspace(-6, 6, 121)
print("carrier rule:", modes.carrier_rule("spatiotemporal"))
stovs = [modes.stov_mode(xs, xs, transverse_oam=ell) for ell in (0, 1, 2, 3)]
K_stov = modes.stov_schmidt(stovs)["schmidt_numbers"]
for ell, K in zip((0, 1, 2, 3), K_stov):
    print(f"l = {ell}: K = {K:.6f}, 4^l / C(2l, l) = {4**ell / comb(2 * ell, ell):.6f}")
gauss = np.exp(-xs**2 / 2)
sep = modes.separable_mode(gauss, gauss)
print(f"overlap of the separable Gaussian with the l = 0 STOV: {abs(modes.spatiotemporal_overlap(sep, stovs[0])):.6f}")

# %% [markdown]
# ## Checks
#
# Orthonormal temporal modes, the gate's efficiencies and the mode-filter law of its measurement, the regime refusal
# at conversion 1, the Schmidt weights and $K$ against the closed forms, the supermode basis of the TMSV, and the STOV
# Schmidt numbers $4^\ell/\binom{2\ell}{\ell}$.

# %%
assert np.abs(O - np.eye(len(family))).max() < 1e-10
assert abs(matched.selectivity(family) - 1) < 1e-12 and abs(wide.efficiencies(family)[0] - 0.4) < 1e-6
assert abs(wide.selectivity(family) - scan["selectivity"][np.argmin(np.abs(scan["widths"] - 2.0))]) < 2e-2
assert cap.in_regime(conversion=0.5)[0] and not cap.in_regime(conversion=1.0)[0]
for measured, law in qpg_var.values():
    assert abs(measured - law) < 1e-9
assert abs(res.K - (sp / sm + sm / sp) / 2) < 1e-9
assert np.allclose(res.weights[:6], (1 - mu) * mu ** np.arange(6), atol=1e-9)
assert np.allclose(np.sort(np.diag(super_basis.cov)), [np.exp(-2 * r) / 2] * 2 + [np.exp(2 * r) / 2] * 2)
assert super_basis.log_negativity([0]) < 1e-9 and abs(tmsv.log_negativity([0]) - 2 * r / np.log(2)) < 1e-12
assert np.allclose(K_stov, [4**ell / comb(2 * ell, ell) for ell in (0, 1, 2, 3)], rtol=1e-5)
assert 1.5 < sup.K < 2.5
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Every state, channel and measurement can carry a mode spec; `compatible` explains a mismatch and composition
#   refuses one (`ConventionMismatch`).
# - `hermite_gauss_modes`, `overlap_matrix` and `QuantumPulseGate` handle temporal modes; the gate states its regime
#   (conversion $\le 0.5$) in its capability.
# - `schmidt` and `supermodes` decompose amplitudes and covariances on any carrier; `basis_change` rotates a Gaussian
#   state into its supermodes; new carriers enter through `register_carrier`.
# - Next: what happens to these states in loss, amplification and noise, the Gaussian channels (notebook 0.5). Schmidt
#   modes of real sources are in chapter 1 ([Bright squeezed vacuum](../01_bright_squeezed_vacuum/README.md)) and
#   structured light in chapter 9 ([Structured and chiral fields](../09_structured_and_chiral_fields/README.md)).
