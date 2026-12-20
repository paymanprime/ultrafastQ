# %% [markdown]
# In the fully quantized picture of high-harmonic generation (HHG) with a coherent driver (Lewenstein et al., Nat. Phys.
# 17, 1104 (2021); Stammer et al., PRX Quantum 4, 010201 (2023)), the electron's dipole acts on every field mode as a
# classical current to first order in the light-matter coupling $g$. Each mode is displaced by the Fourier component of
# the mean dipole
# at its frequency,
#
# $$|\alpha\rangle_1 \otimes_q |0\rangle_q \;\longrightarrow\; |\alpha + \delta\alpha\rangle_1 \otimes_q |\chi_q\rangle_q,
# \qquad \chi_q = -ig\int dt\,\langle d(t)\rangle e^{i\omega_q t},$$
#
# where the driver (mode 1) loses the amplitude $\delta\alpha$ that the harmonics gain. This is a product of coherent
# states. Conditioning on "harmonics were emitted", which projects out the branch in which nothing happened, turns the
# driver into a coherent-state superposition (an optical cat, or a kitten for small $\delta\alpha$),
#
# $$|\psi\rangle \propto |\alpha + \delta\alpha\rangle - \langle\alpha|\alpha+\delta\alpha\rangle\,|\alpha\rangle,$$
#
# and the driver and the harmonics become entangled. All states here are finite superpositions of coherent states, so
# every inner product is analytic and no Fock truncation is needed.
#
# **You will learn**
# - how to turn a computed dipole into the displacements of the harmonic modes (`qed.displacement_from_dipole`);
# - what the conditioned driver looks like in phase space, and how its Wigner negativity depends on $\delta\alpha$;
# - when the conditioned driver-harmonic state is entangled (`qed.entangled_coherent_entropy`,
#   `theory.conditioned_harmonic_entanglement`);
# - how conditioning a Gaussian joint state on one harmonic photon creates a non-Gaussian driver
#   (`qed.condition_on_harmonic`);
# - why a fluctuating driver washes the negativity out (`qed.conditioned_mixtures`).
#
# Library modules used: `ultrafastq.qed`, `ultrafastq.theory`, `ultrafastq.media`, `ultrafastq.gaussian_multimode`,
# `ultrafastq.states`, `ultrafastq.viz`.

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
# The experiment as a setup: a coherent driver at $1.5\times10^{14}$ W/cm² and 800 nm, 8 cycles, through the argon
# jet; a dichroic mirror sends the harmonics to a click detector, and the driver leaves as the state that a click
# conditions (section 2).

# %%
from ultrafastq.drivers.sources import CoherentDriver
from ultrafastq.measure import ClickDetector
from ultrafastq.media import GasJet

viz.setup(CoherentDriver(), GasJet(Ip=0.579), viz.optics.dichroic_mirror(),
          [viz.arm(name="conditioned driver"), viz.arm(ClickDetector())],
          run=dict(intensity_wcm2=1.5e14, wavelength_nm=800.0, n_cycles=8))

# %% [markdown]
# ## 1. Displacements from a dipole
#
# The mean dipole of one argon atom in the strong-field approximation (`GasJet.response`, 800 nm,
# $1.5\times10^{14}$ W/cm², eight cycles)
# gives, through `qed.displacement_from_dipole`, the coherent amplitude of every harmonic mode. The coupling $g$
# absorbs the mode volume and, for a macroscopic jet, the coherent sum over atoms; it is a scale here, so we plot
# $|\chi_q|/g$ in atomic units (a.u.). The comb of displacements is the HHG spectrum seen as coherent amplitudes: a plateau and a cutoff.

# %%
from ultrafastq.media import GasJet
from ultrafastq.qed import displacement_from_dipole
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

omega = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
resp = GasJet(Ip=0.579).response(E0, omega, n_cycles=8, pts_per_cycle=200)
t, d = resp["t"], resp["dipole"]
orders = np.arange(1, 50, 2)
g = 1e-3
chi = np.array([displacement_from_dipole(d, t, q * omega, coupling=g) for q in orders])
chi_2g = np.array([displacement_from_dipole(d, t, q * omega, coupling=2 * g) for q in orders])
print(f"|chi_q|/g at H1, H11, H21, H31: " + ", ".join(f"{abs(chi[list(orders).index(q)]) / g:.3e}" for q in (1, 11, 21, 31)))
print(f"doubling g doubles every displacement: max |chi(2g)/chi(g) - 2| = {np.max(np.abs(chi_2g / chi - 2)):.1e}")

fig, ax = plt.subplots()
ax.semilogy(orders, np.abs(chi) / g, "o-", ms=4)
ax.set(xlabel="harmonic order $q$", ylabel=r"$|\chi_q|/g$ (a.u.)", title="Coherent displacements of the harmonic modes")
fig.tight_layout()

# %% [markdown]
# ## 2. The conditioned driver: kittens and cats
#
# Unconditioned, the driver is the coherent state $|\alpha + \delta\alpha\rangle$ (`qed.hhg_displacement`), whose
# Wigner function is a positive Gaussian. Conditioned on harmonic emission it is the superposition above
# (`qed.conditioned_cat`). We take $\alpha = 3$ (a small amplitude keeps the plots readable; the state depends on
# $\alpha$ only through a shift) and three shifts. For small $|\delta\alpha|$ the two components almost cancel and the
# state approaches the displaced single photon $D(\alpha)|1\rangle$, the kitten; for large $|\delta\alpha|$ the overlap
# $\xi = \langle\alpha|\alpha+\delta\alpha\rangle$ vanishes and the state returns to a coherent state. In between it is
# a cat with interference fringes. The quadratures are $x = \sqrt2\,{\rm Re}\,\beta$, $p = \sqrt2\,{\rm Im}\,\beta$
# (vacuum variance 1/2).

# %%
from ultrafastq.qed import coherent_overlap, conditioned_cat, hhg_displacement
from ultrafastq.qed.conditioned_mixtures import wigner_negativity

alpha = 3.0
x = np.linspace(-2.0, 14.0, 321)
p = np.linspace(-6.0, 6.0, 241)
shifts = (0.15 + 0.10j, 0.8 + 0.5j, 2.4 + 1.5j)
for da in shifts:
    st = conditioned_cat(alpha, da)
    W = st.wigner(x, p)                                    # rows p, columns x
    xi = coherent_overlap(alpha, alpha + da)
    print(f"|delta alpha| = {abs(da):.2f}, |xi| = {abs(xi):.2f}: <n> = {st.mean_photon_number():6.3f}, "
          f"min W = {W.min():+.4f}, negativity volume = {wigner_negativity(W, x, p):.4f}")

W_coh = hhg_displacement(alpha, shifts[1]).wigner(x, p)
print(f"unconditioned driver |alpha + delta alpha>: min W = {W_coh.min():.2e} (a positive Gaussian)")

# %% [markdown]
# The three conditioned drivers, drawn by the `conditioning` view at $\alpha = 3$ and the three shifts, each with
# the 1/e contour of the input state $|\alpha\rangle$: the kitten, negative at the centre of $|\alpha\rangle$; the
# cat with its displaced lobe; and, with $|\xi| = 0.02$, an almost coherent state. The view checks each state's
# photon number in the frame of $\alpha$ against the closed form of `qhhg.mean_photons_cat` and the normalization of
# each drawn Wigner function; its negativity volumes are on its own grid.

# %%
viz.mechanism(name="conditioning", alpha=alpha, delta_alpha=shifts)

# %% [markdown]
# The negativity volume $\int (|W| - W)/2\,dx\,dp$ starts at $2/\sqrt{e} - 1 = 0.213$, the value of a displaced single
# photon, and falls as the overlap $|\xi|^2$ falls: the conditioning removes less and less of the state.

# %%
das = np.linspace(0.02, 4.0, 40)
neg = np.array([wigner_negativity(conditioned_cat(alpha, a).wigner(x, p), x, p) for a in das])
ovl = np.abs([coherent_overlap(alpha, alpha + a) for a in das]) ** 2
fig, ax = plt.subplots()
ax.plot(das, neg, label="negativity volume of the conditioned driver")
ax.plot(das, ovl, "--", label=r"overlap $|\langle\alpha|\alpha+\delta\alpha\rangle|^2$")
ax.axhline(2 / np.sqrt(np.e) - 1, color="k", ls=":", label=r"kitten $D(\alpha)|1\rangle$: $2/\sqrt{e} - 1$")
ax.set(xlabel=r"$|\delta\alpha|$ (real shift)", ylabel="value", title="From kitten to coherent state")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 3. Driver-harmonic entanglement
#
# Before conditioning, driver and harmonic are a product of coherent states. After it, the joint state of the driver
# and $N$ harmonic modes is the two-branch entangled coherent state
#
# $$|\Psi\rangle \propto |\alpha + \delta\alpha\rangle \otimes_q |\chi_q\rangle - \xi\,|\alpha\rangle\otimes_q|0\rangle,
# \qquad \xi = \langle\alpha|\alpha+\delta\alpha\rangle\prod_q\langle 0|\chi_q\rangle .$$
#
# Its entanglement entropy follows in closed form from the overlaps (`theory.conditioned_harmonic_entanglement`, and
# `qed.entangled_coherent_entropy` for any two-branch state). It vanishes in two limits: when the harmonic branches
# coincide ($\chi \to 0$) and when the subtracted branch has no weight left ($\xi \to 0$, bright harmonics or a large
# depletion). Entanglement lives in between, and needs both a depleted driver and a weakly excited harmonic.

# %%
from ultrafastq.qed import entangled_coherent_entropy
from ultrafastq.theory import conditioned_harmonic_entanglement

chis = np.linspace(0.0, 3.0, 61)
fig, ax = plt.subplots()
peak = {}
for da in (0.3, 0.8, 2.0):
    S = np.array([conditioned_harmonic_entanglement(alpha, -da, [c])["entropy_bits"] for c in chis])
    peak[da] = (S.max(), chis[S.argmax()])
    ax.plot(chis, S, label=rf"driver depletion $\delta\alpha = -{da}$")
ax.set(xlabel=r"harmonic amplitude $|\chi|$", ylabel="entanglement entropy (bits)",
       title="Conditioned driver-harmonic entanglement")
ax.legend()
fig.tight_layout()
for da, (smax, cmax) in peak.items():
    print(f"delta alpha = -{da}: largest entropy {smax:.3f} bits at |chi| = {cmax:.2f}")
print("product-state limits:", entangled_coherent_entropy(alpha, alpha, 0.0, 2.0),
      entangled_coherent_entropy(alpha, alpha - 1.0, 1.5, 1.5))
print("orthogonal branches, equal weights:", round(entangled_coherent_entropy(4.0, -4.0, 4.0j, -4.0j), 12))

# %% [markdown]
# ## 4. Conditioning a Gaussian joint state on one harmonic photon
#
# Beyond the coherent picture, the driver and a harmonic share Gaussian correlations. `qed.condition_on_harmonic`
# projects the harmonic mode of a two-mode Gaussian state on the Fock state $|0\rangle$ or $|1\rangle$ and returns the
# driver as an exact sum-of-Gaussians state (notebook 2.4 describes the representation). Two anchors: for a two-mode
# squeezed vacuum of parameter $r$, detecting one photon heralds the Fock state $|1\rangle$ with probability
# $\tanh^2 r/\cosh^2 r$, and detecting none heralds the vacuum with probability $1/\cosh^2 r$.
#
# `qed.joint_driver_harmonic_state` builds the joint state of a linear, passive transfer: the harmonic receives a
# fraction $\ell^2$ of the driver's fluctuations and the driver keeps $1 - \ell^2$. For a squeezed driver, detecting one
# harmonic photon subtracts a photon from the driver: its Wigner function becomes negative, with $W(0) = -1/\pi$.
# The subtraction also raises the driver's mean photon number (towards $3\sinh^2 r + 1$ for an ideal subtraction),
# a known property of super-Poissonian light: detecting a photon makes the photon-rich components more likely.

# %%
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.qed import condition_on_harmonic, joint_driver_harmonic_state
from ultrafastq.states import GaussianState

r = 0.6
tmsv = MultimodeGaussianState.two_mode_squeezed(r)
one = condition_on_harmonic(tmsv, n=1, mode=1)
zero = condition_on_harmonic(tmsv, n=0, mode=1)
print(f"two-mode squeezed vacuum, r = {r}:")
print(f"  one photon : probability {one['probability']:.6f} (tanh^2 r / cosh^2 r = {np.tanh(r)**2 / np.cosh(r)**2:.6f}), "
      f"min W = {one['state'].wigner_minimum():.6f} (-1/pi = {-1 / np.pi:.6f})")
print(f"  no photon  : probability {zero['probability']:.6f} (1 / cosh^2 r = {1 / np.cosh(r)**2:.6f})")

driver = GaussianState.squeezed_vacuum(0.8)
print("\nsqueezed driver (r = 0.8), passive transfer to one harmonic:")
cond = {}
for ell in (0.1, 0.3, 0.5):
    joint = joint_driver_harmonic_state(driver.cov, ell)
    c = condition_on_harmonic(joint, n=1, mode=1)
    cond[ell] = c
    print(f"  l = {ell:.1f}: P(one harmonic photon) = {c['probability']:.5f}, driver <n> = {c['state'].mean_photon_number():.3f} "
          f"(before {np.sinh(0.8)**2:.3f}), min W = {c['state'].wigner_minimum():+.5f}")

# %% [markdown]
# The driver conditioned on one harmonic photon at $\ell = 0.3$, drawn by the `phase_space` view from its exact sum
# of Gaussians: a photon-subtracted squeezed state, negative at the origin with $\pi W(0, 0) = -1$, against the
# vacuum's 1/e contour.

# %%
viz.mechanism(cond[0.3]["state"], "phase_space")

# %% [markdown]
# ## 5. A fluctuating driver washes the negativity out
#
# A shot driven by bright squeezed vacuum is, approximately, coherent with its own random amplitude. Conditioning
# each shot gives a kitten
# around that amplitude, and the conditioned driver is the mixture of these kittens (`qed.conditioned_mixtures`). In a
# fixed phase-space frame the mixture convolves the Wigner function along the shift with the amplitude distribution of
# width $\sigma$: once $\sigma \gg |\delta|$ the fringes average out and the negativity vanishes, while the momentum
# marginal of the kitten is unchanged. A bright fluctuating driver has $\sigma$ far beyond one vacuum unit, so its
# conditioned state carries no Wigner negativity in a fixed frame, whatever the conditioning did to each shot.

# %%
from ultrafastq.qed.conditioned_mixtures import washout_curve

sigmas = [0.0, 0.1, 0.3, 0.6, 1.0, 2.0, 3.0]
wo = washout_curve(1.0, sigmas)
for s_, n_ in zip(wo["sigma"], wo["negativity"]):
    print(f"sigma = {s_:3.1f}: negativity volume {n_:.4f}")
print(f"largest change of the p-marginal over the scan: {np.max(wo['marginal_deviation']):.1e}")

fig, ax = plt.subplots()
ax.plot(wo["sigma"], wo["negativity"], "o-")
ax.set(xlabel=r"spread of the shot amplitudes $\sigma$ (shift $\delta = 1$)", ylabel="negativity volume",
       title="Washout of the conditioned driver")
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# Linearity of the displacements in $g$; the normalization and mean photon number of the conditioned driver against
# their closed forms; the kitten limit of the negativity; the positive Wigner function of the unconditioned driver;
# the product-state and orthogonal-branch limits of the entropy; the heralding probabilities of the two-mode squeezed
# vacuum and $W(0) = -1/\pi$ of the subtracted states; and the washout with its invariant marginal.

# %%
assert np.max(np.abs(chi_2g / chi - 2)) < 1e-12
da = shifts[1]
st = conditioned_cat(alpha, da)
W = st.wigner(x, p)
assert abs(W.sum() * (x[1] - x[0]) * (p[1] - p[0]) - 1) < 1e-6
xi = coherent_overlap(alpha, alpha + da)
n_closed = (abs(alpha + da) ** 2 - 2 * np.real(np.conj(xi) * alpha * (alpha + da) * xi) + abs(xi) ** 2 * alpha**2) / (1 - abs(xi) ** 2)
assert abs(st.mean_photon_number() - n_closed) < 1e-9
assert abs(neg[0] - (2 / np.sqrt(np.e) - 1)) < 5e-3 and np.all(np.diff(neg) < 1e-6) and neg[-1] < 0.02
assert W_coh.min() > -1e-15
assert entangled_coherent_entropy(alpha, alpha, 0.0, 2.0) == 0.0 and entangled_coherent_entropy(alpha, alpha - 1.0, 1.5, 1.5) == 0.0
assert abs(entangled_coherent_entropy(4.0, -4.0, 4.0j, -4.0j) - 1.0) < 1e-12
assert all(0.0 < peak[k][0] <= 1.0 for k in peak)
assert abs(one["probability"] - np.tanh(r) ** 2 / np.cosh(r) ** 2) < 1e-12 and abs(zero["probability"] - 1 / np.cosh(r) ** 2) < 1e-12
assert abs(one["state"].wigner_minimum() + 1 / np.pi) < 1e-9
assert all(abs(c["state"].wigner_minimum() + 1 / np.pi) < 1e-6 for c in cond.values())
assert cond[0.1]["probability"] < cond[0.3]["probability"] < cond[0.5]["probability"]
assert abs(wo["negativity"][0] - wo["kitten_negativity"]) < 1e-9 and np.all(np.diff(wo["negativity"]) <= 1e-12)
assert wo["negativity"][-1] < 1e-3 and np.max(wo["marginal_deviation"]) < 1e-10
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - To first order in the coupling, HHG displaces every mode by the Fourier component of the mean dipole; the joint
#   state is a product of coherent states.
# - Conditioning on emission leaves the driver in a coherent-state superposition, a kitten with the negativity of a
#   displaced photon for small shifts, a coherent state for large ones; driver and harmonics are then entangled.
# - Conditioning a Gaussian joint state on one harmonic photon subtracts a photon from a squeezed driver.
# - A fluctuating driver washes the negativity out in a fixed frame.
# - Next: these non-Gaussian states as exact sums of Gaussians, with their witnesses
#   ([2.4](04_cats_kittens_negativity.ipynb)). Beyond the first order in
#   the coupling, the exact electron-photon wavefunction is the subject of 2.5 and 2.6.
