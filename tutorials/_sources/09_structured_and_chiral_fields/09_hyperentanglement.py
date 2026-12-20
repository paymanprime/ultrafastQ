# %% [markdown]
# A harmonic pair from strong-field pair generation is entangled in two degrees of freedom at once: in frequency,
# through energy conservation $\omega_s + \omega_i = q\omega_0$, and in orbital angular momentum, through
# $\ell_s + \ell_i = q\ell_p$ (notebook 9.8). When the two amplitudes factorize,
#
# $$\Psi(\omega_s, \ell_s; \omega_i, \ell_i) = J(\omega_s, \omega_i)\; c(\ell_s, \ell_i),$$
#
# the pair is **hyperentangled**: its Schmidt weights are the products of the two sets, so the Schmidt numbers multiply,
# $K_{\rm total} = K_\omega K_\ell$, and the entanglement entropies add. `structured_light.hybrid_frequency_oam_state`
# builds such a state from the joint spectral amplitude (JSA) of `theory.sfpg` (Sloan et al., Nat. Photonics 19, 751
# (2025)) and the OAM amplitude, and checks the product rule by a singular-value decomposition of the full amplitude.
# The second half of the notebook links the spiral bandwidth to down-conversion, where the library's bright squeezed
# vacuum sources come from.
#
# **You will learn**
# - the frequency JSA of a harmonic pair, its energy ridge and its Schmidt number;
# - the product rule for hyperentangled pairs, and that it needs the two amplitudes to factorize;
# - the spiral bandwidth of down-conversion and how high gain reduces the number of angular modes.
#
# Library modules used: `ultrafastq.structured_light`, `ultrafastq.theory.sfpg`, `ultrafastq.modes`, `ultrafastq.viz`.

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
# ## 1. The frequency amplitude
#
# `theory.sfpg.sfpg_jsa(omega_s, omega_i, q, omega0, pump_sigma)` returns the JSA of $q$-photon pair generation: a flat
# plateau amplitude for each photon (up to `plateau_cutoff`, by default $1.2\,q\omega_0/2$) times the $q$-photon pump
# envelope of width $\sqrt q\,\sigma$ around $\omega_s + \omega_i = q\omega_0$. `sfpg_energy_ridge` locates the ridge and
# `sfpg_schmidt_analysis` decomposes the JSA. Here $q = 3$ photons of $\omega_0 = 0.4$ a.u., so the ridge runs from
# $\omega_s = 0.48$ to $0.72$ a.u.; the narrower the pump, the more frequency modes the pair has.

# %%
from ultrafastq.theory.sfpg import sfpg_energy_ridge, sfpg_jsa, sfpg_schmidt_analysis

q, omega0 = 3, 0.4
ws = np.linspace(0.05, 1.4, 240)
jsa = sfpg_jsa(ws, ws, q, omega0, 0.02)
ridge = sfpg_energy_ridge(jsa, ws, ws)
print(f"energy ridge: <omega_s + omega_i> = {ridge['sum_mean']:.4f} a.u. (q omega0 = {q * omega0}), "
      f"width {ridge['sum_std']:.4f} a.u. (sqrt(q) sigma = {np.sqrt(q) * 0.02:.4f})")
K_freq = {}
for sigma in (0.005, 0.01, 0.02, 0.04):
    K_freq[sigma] = {n: sfpg_schmidt_analysis(sfpg_jsa(np.linspace(0.05, 1.4, n), np.linspace(0.05, 1.4, n), q, omega0, sigma))["schmidt_number"]
                     for n in (120, 240)}
    print(f"pump width {sigma}: K_omega = {K_freq[sigma][240]:.3f} (on a grid of 120 points: {K_freq[sigma][120]:.3f})")

# %% [markdown]
# The pair source of this section as the `pair_generation` view draws it ($q = 3$, $\omega_0 = 0.4$ a.u.,
# $\sigma = 0.02$, each photon's plateau to `sfpg_jsa`'s default $1.2\,q\omega_0/2 = 0.72$ a.u., on the view's own
# grid of 240 points from 0.02 to 0.98 $q\omega_0$): the energy diagram of three drive photons turned into a signal
# and an idler, and the JSA's modulus $|F|$ about the ridge $\omega_s + \omega_i = 3\omega_0$, with the energies in
# units of $\omega_0$ (the ridge runs from 1.2 to 1.8 $\omega_0$, the 0.48 to 0.72 a.u. above).

# %%
viz.mechanism(name="pair_generation", q=q, omega0=omega0, pump_sigma=0.02, plateau_cutoff=1.2 * q * omega0 / 2,
              n_grid=240)

# %% [markdown]
# The Schmidt decomposition of the same JSA (`sfpg_schmidt_analysis` on the cell's 240 points from 0.05 to 1.4 a.u.)
# as its result view draws it: the weights of the first modes and $K$, with the entropy and the heralded purity. Its
# badge, ?, says that the function states no validity of its own.

# %%
viz.draw(sfpg_schmidt_analysis(jsa), window=(ws[0], ws[-1]))

# %% [markdown]
# ## 2. Hyperentanglement: Schmidt numbers multiply, entropies add
#
# `hybrid_frequency_oam_state` takes the frequency grids, the pump and the OAM parameters, and returns $K_\omega$,
# $K_\ell$, the $K_{\rm total}$ of the full product amplitude (from its own SVD) and the three entropies. A scan over the
# pump width and the spiral bandwidth tests the product rule everywhere.

# %%
from ultrafastq.structured_light import hybrid_frequency_oam_state

wgrid = np.linspace(0.05, 1.4, 100)
rows = []
for sigma in (0.01, 0.02, 0.04):
    for w in (0.5, 1.0, 2.0):
        out = hybrid_frequency_oam_state(wgrid, wgrid, q=q, omega0=omega0, pump_sigma=sigma, l_pump=1, l_max=6,
                                         spiral_width=w)
        rows.append((sigma, w, out))
        print(f"sigma {sigma:.2f}, w {w:.1f}: K_omega {out['K_freq']:6.3f} x K_l {out['K_oam']:6.3f} = "
              f"{out['K_freq'] * out['K_oam']:7.3f}; K_total {out['K_total']:7.3f}; entropies "
              f"{out['entropy_freq_bits']:.3f} + {out['entropy_oam_bits']:.3f} = {out['entropy_total_bits']:.3f} bits")

# %% [markdown]
# ## 3. The product rule needs factorization
#
# The rule holds because the Schmidt weights of a product are the products of the weights. Suppose instead that the
# spiral bandwidth depended on how the photon energy is shared between signal and idler, here $w = w_0\,\omega_s/\omega_i$
# (an illustrative coupling, of the kind a frequency-dependent mode size would give), on a plateau broad enough
# (`plateau_cutoff=1.1`) for the ratio to vary widely along the ridge. Building the full amplitude on a coarser grid and
# decomposing it with the library's carrier-independent `modes.schmidt` shows that $K_{\rm total}$ is then no longer
# $K_\omega K_\ell$.

# %%
from ultrafastq.modes import schmidt
from ultrafastq.structured_light import oam_pair_amplitude

wc = np.linspace(0.05, 1.4, 60)
J = sfpg_jsa(wc, wc, q, omega0, 0.02, plateau_cutoff=1.1)
J = J / np.linalg.norm(J)
L0 = q * 1
ls = np.arange(L0 // 2 - 6, L0 // 2 + 7)
li = L0 - ls[::-1]


def joint(spiral):
    """Psi[(omega_s, l_s), (omega_i, l_i)] with a spiral bandwidth spiral(omega_s, omega_i)."""
    T = np.zeros((wc.size, ls.size, wc.size, li.size))
    for a, w_s in enumerate(wc):
        for b, w_i in enumerate(wc):
            T[a, :, b, :] = J[a, b] * oam_pair_amplitude(ls, li, q, 1, spiral(w_s, w_i))
    return T.reshape(wc.size * ls.size, wc.size * li.size)


w0 = 1.5
K_w = schmidt(J, "frequency").K
K_l = schmidt(oam_pair_amplitude(ls, li, q, 1, w0), "oam").K
K_fact = schmidt(joint(lambda a, b: w0), "frequency").K                    # the carrier name only labels the modes
K_coupled = schmidt(joint(lambda a, b: w0 * a / b), "frequency").K
print(f"K_omega = {K_w:.4f}, K_l = {K_l:.4f}, product {K_w * K_l:.4f}")
print(f"full amplitude, constant bandwidth:  K_total = {K_fact:.4f}")
print(f"full amplitude, coupled bandwidth:   K_total = {K_coupled:.4f}")

# %% [markdown]
# ## 4. Spiral bandwidth in down-conversion, at low and high gain
#
# In parametric down-conversion (the source of the library's bright squeezed vacuum), the angular two-photon
# amplitude of a Gaussian pump of waist $w_p$ through a thin crystal is, in the Gaussian approximation of Torres,
# Alexandrescu and Torner, a ridge $\ell_s + \ell_i = \ell_p$ with a Gaussian envelope in the OAM difference set by
# the pump waist (`angular_kernel`; its phase-matching factor weighs the OAM sum, which the conservation fixes, so
# it is one on the ridge). `spiral_bandwidth` gives the spiral spectrum and its Schmidt number; `oam_schmidt`
# decomposes the same kernel with the mode algebra's routine on the `oam` carrier. At high parametric gain $g$ the
# low-gain Schmidt weights $\lambda_k$ turn into mode populations $\sinh^2(g\sqrt{\lambda_k})$, which favour the
# strongest modes, so the effective number of angular modes $K_{\rm eff} = (\sum n_k)^2/\sum n_k^2$ falls with gain
# (`high_gain_angular_schmidt`).

# %%
from ultrafastq.structured_light import high_gain_angular_schmidt, oam_schmidt, spiral_bandwidth

waists = np.linspace(0.5, 4.0, 8)
K_spdc = np.array([spiral_bandwidth(20, pump_waist=wp)["schmidt_number"] for wp in waists])
K_algebra = np.array([oam_schmidt(20, pump_waist=wp).K for wp in waists])
gains = np.linspace(0.05, 8.0, 40)
hg = [high_gain_angular_schmidt(g, 20, pump_waist=2.0) for g in gains]
K_eff = np.array([h["effective_mode_number"] for h in hg])
print(f"low-gain Schmidt number at w_p = 2: {hg[0]['low_gain_schmidt_number']:.4f}; K_eff at g = {gains[0]}: {K_eff[0]:.4f}, "
      f"at g = {gains[-1]}: {K_eff[-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
axes[0].plot(waists, K_spdc, "o-", label="spiral_bandwidth")
axes[0].plot(waists, K_algebra, "k:", label="oam_schmidt")
axes[0].set(xlabel="pump waist (units of the mode waist)", ylabel="Schmidt number", title="Spiral bandwidth of PDC")
axes[0].legend(fontsize=8)
axes[1].plot(gains, K_eff)
axes[1].axhline(hg[0]["low_gain_schmidt_number"], color="k", ls=":", label="low-gain Schmidt number")
axes[1].set(xlabel="parametric gain $g$", ylabel=r"$K_{\rm eff}$", title="High gain narrows the angular spectrum")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The low-gain angular decomposition at $w_p = 2$, the kernel of the gain scan, as the `schmidt_modes` view draws it
# from `oam_schmidt` (the 41 OAM values from −20 to 20): the weights of the spiral spectrum, with the low-gain $K$
# printed above, and the first five modes, which are OAM states: $\ell = 0$, then the pairs $\ell = \pm 1$ and
# $\pm 2$, each pair of equal weight and drawn as its joint profile. At high gain the populations
# $\sinh^2(g\sqrt{\lambda_k})$ favour the first of them (the right panel above).

# %%
viz.mechanism(oam_schmidt(20, pump_waist=2.0), "schmidt_modes", n_modes=5, grid=np.arange(-20, 21),
              grid_label="signal OAM ℓ")

# %% [markdown]
# ## Checks
#
# The energy ridge at $q\omega_0$ with width $\sqrt q\sigma$; $K_\omega$ converged in the grid within 1 % and falling as the
# pump widens; the product rule and additive entropies at every point of the scan; the product rule on the coarse grid
# for a constant bandwidth and its failure (by more than 5 %) for the coupled one; the two routes to the down-conversion
# Schmidt number;
# $K_{\rm eff}$ starting at the low-gain value and falling monotonically with gain.

# %%
assert abs(ridge["sum_mean"] - q * omega0) < 0.01 and abs(ridge["sum_std"] / (np.sqrt(q) * 0.02) - 1) < 0.05
assert all(abs(v[120] / v[240] - 1) < 0.01 for v in K_freq.values())
assert all(K_freq[a][240] > K_freq[b][240] for a, b in ((0.005, 0.01), (0.01, 0.02), (0.02, 0.04)))
for sigma, w, out in rows:
    assert abs(out["K_total"] / (out["K_freq"] * out["K_oam"]) - 1) < 1e-8
    assert abs(out["entropy_total_bits"] - out["entropy_freq_bits"] - out["entropy_oam_bits"]) < 1e-8
assert abs(K_fact / (K_w * K_l) - 1) < 1e-8 and abs(K_coupled / (K_w * K_l) - 1) > 0.05
assert np.allclose(K_spdc, K_algebra, rtol=1e-10) and np.all(np.diff(K_spdc) > 0)
assert abs(K_eff[0] / hg[0]["low_gain_schmidt_number"] - 1) < 1e-3 and np.all(np.diff(K_eff) < 0)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The frequency JSA of a harmonic pair sits on the energy ridge $\omega_s + \omega_i = q\omega_0$; a narrower pump gives
#   more frequency modes.
# - With factorized frequency and OAM amplitudes the pair is hyperentangled: $K_{\rm total} = K_\omega K_\ell$ and the
#   entropies add; a coupling between the two degrees of freedom breaks the rule.
# - In down-conversion the pump waist sets the spiral bandwidth, and high gain concentrates the light in fewer angular
#   modes.
# - Bright squeezed vacuum and its modes: [chapter 1](../01_bright_squeezed_vacuum/README.md). Next: what quantum
#   fluctuations of the driver do to selection rules ([9.10](10_squeezed_forbidden_geometry.ipynb)).
