# %% [markdown]
# In quantum-seeded high-harmonic generation (HHG) a strong classical pump drives the emitter while a weak, quantum
# seed mode at $\omega_p$
# perturbs it. The seed opens sidebands at $q\omega \pm \omega_p$ next to every harmonic $q$. Boroumand et al.,
# arXiv:2505.22536 (preprint), give the closed-form theory, and Lemieux et al., Nat. Photonics 19, 767 (2025), measured
# super-bunched sidebands of ZnO harmonics seeded by bright squeezed vacuum. The two kinds of sideband are different
# channels:
#
# - **lower sidebands** ($q\omega - \omega_p$): pump photons split into a sideband photon *and* a seed photon, a
#   two-mode squeezer $e^{r_k(\hat s^\dagger\hat b_k^\dagger - {\rm h.c.})}$ that creates seed-sideband entanglement even
#   from a vacuum seed;
# - **upper sidebands** ($q\omega + \omega_p$): a seed photon is up-converted, a beam splitter
#   $e^{\theta_k(\hat s^\dagger\hat b_k - {\rm h.c.})}$ that only transfers the seed's statistics; on a vacuum seed it does
#   nothing.
#
# `ultrafastq.qshhg_sidebands` builds the seed and sideband modes as one multimode Gaussian state from this channel
# network. Like notebook 2.11 it is a structural model: the network fixes the symplectic form exactly, while the
# conversion gain and the seed squeezing are inputs.
#
# **You will learn**
# - the two sideband channels, with their exact limits;
# - the entanglement of a seed with a network of sidebands;
# - measurement-based state engineering: homodyne conditioning and Fock heralding, with the library's guard rail;
# - the super-bunching cascade of an $m$-photon sideband of a BSV seed.
#
# Library modules used: `ultrafastq.qshhg_sidebands`, `ultrafastq.hhg_click_statistics`, `ultrafastq.qed`,
# `ultrafastq.gaussian_multimode`, `ultrafastq.viz`.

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
# The experiment of Lemieux et al. as its scenario: a coherent pump and a BSV seed on ZnO, the observable the
# $g^{(2)}$ of the sidebands. The seed is described, not yet a library driver, and the record leaves the detector
# and several values unstated, which the drawing marks `?` with its footnotes.

# %%
from ultrafastq.scenario import Scenario

Scenario.preset("lemieux2025").draw()

# %% [markdown]
# ## 1. The two channels
#
# A single lower sideband of H13 with gain $r = 0.8$ and a vacuum seed is an exact two-mode squeezed vacuum: its
# logarithmic negativity is $2r/\ln 2$ in bits (here `multimode_entanglement` reports base 2) and the Duan-Simon sum is
# $2e^{-2r}$. An upper sideband leaves a vacuum seed in vacuum; with a squeezed seed ($r_s = 1$) and full conversion
# ($\theta = \pi/2$) the sideband inherits the seed's statistics, $g^{(2)} = 3 + 1/\sinh^2 r_s$.

# %%
from ultrafastq.hhg_click_statistics import gaussian_photon_statistics
from ultrafastq.qshhg_sidebands import multimode_entanglement, sideband_modes

lower = sideband_modes(0.8, orders=[13], kinds=["lower"])
ent = multimode_entanglement(lower["state"])
print(f"lower sideband of H13 at {lower['frequencies'][0] / 0.057:.2f} omega (seed at {lower['seed_omega'] / 0.057:.2f} omega):")
print(f"  E_N = {ent['logneg_seed_vs_sidebands']:.4f} bits "
      f"(2r/ln 2 = {2 * 0.8 / np.log(2):.4f}); Duan-Simon {ent['duan_simon_pairs'][0]['value']:.4f} (2 e^-2r = {2 * np.exp(-1.6):.4f})")
up_vac = sideband_modes(np.pi / 2, orders=[13], kinds=["upper"], seed_r=0.0)
up_sq = sideband_modes(np.pi / 2, orders=[13], kinds=["upper"], seed_r=1.0)
g2_sb = gaussian_photon_statistics(up_sq["state"].reduced_single(1))["g2"]
print(f"upper sideband, vacuum seed: covariance = vacuum: {np.allclose(up_vac['state'].cov, 0.5 * np.eye(4))}")
print(f"upper sideband, squeezed seed, full conversion: g2 = {g2_sb:.4f} (seed: 3 + 1/sinh^2(1) = {3 + 1 / np.sinh(1)**2:.4f})")
print("model scope:", lower["model_scope"])

# %% [markdown]
# ## 2. A network of sidebands
#
# Three lower sidebands (H11, H13, H15) share one seed, with pump weights 1, 0.8 and 0.5. The seed is entangled with the
# network and every sideband with the rest; the state stays pure. Entanglement against the gain shows the trade-off:
# the seed's entanglement with all sidebands grows with the gain, but it is shared among them.

# %%
net3 = sideband_modes(0.5, orders=[11, 13, 15], kinds=["lower"] * 3, pump_weights=[1.0, 0.8, 0.5])
e3 = multimode_entanglement(net3["state"])
print(f"E_N(seed | sidebands) = {e3['logneg_seed_vs_sidebands']:.3f} bits; per sideband against the rest: "
      f"{np.array2string(e3['logneg_sideband_vs_rest'], precision=3)}; purity {e3['purity']:.6f}")

gains = np.linspace(0.05, 1.2, 24)
seed_vs = [multimode_entanglement(sideband_modes(g, orders=[11, 13, 15], kinds=["lower"] * 3,
                                                 pump_weights=[1.0, 0.8, 0.5])["state"])["logneg_seed_vs_sidebands"] for g in gains]
single = [multimode_entanglement(sideband_modes(g, orders=[13], kinds=["lower"])["state"])["logneg_seed_vs_sidebands"] for g in gains]
fig, ax = plt.subplots()
ax.plot(gains, seed_vs, label="seed against three lower sidebands")
ax.plot(gains, single, "--", label="seed against one lower sideband")
ax.set(xlabel="perturbation gain", ylabel=r"$E_N$ (bits)", title="Seed-sideband entanglement")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The network's pairs, drawn by the `comb_graph` view from its state: the seed is entangled with each sideband, most
# with H11's (pump weight 1), and no two sidebands with each other. The badge reads "? validity unknown": the view
# checks nothing here, and pairs are not the multipartite structure.

# %%
viz.mechanism(net3["state"], "comb_graph")

# %% [markdown]
# ## 3. Measurement-based state engineering
#
# Measuring part of the network conditions the rest (`projective_state_engineering`):
#
# - **homodyne on the seed**: the partner sideband of a two-mode squeezer, thermal on its own, is squeezed below vacuum
#   once the seed's quadrature is known (measurement-induced squeezing);
# - **Fock heralding on a lower sideband** of a vacuum-seed pair: the pair is an exact two-mode squeezed vacuum, so
#   detecting $n$ sideband photons projects the seed onto a loss-smeared Fock state, Mandel $Q = -\eta$.
#
# Heralding is exact only for an isolated pair. On a network where other sidebands share the seed, the library refuses
# (a guard rail added after an independent check against QuTiP found the earlier answer wrong); for $n \le 1$ the seed
# can then be heralded exactly with `qed.condition_on_harmonic` on the reduced seed-sideband state.

# %%
from ultrafastq.qed import condition_on_harmonic
from ultrafastq.qshhg_sidebands import projective_state_engineering

hom = projective_state_engineering(lower, "homodyne_seed")
sb_alone = np.linalg.eigvalsh(lower["state"].reduced_single(1).cov)[0]
print(f"sideband alone: smallest quadrature variance {sb_alone:.4f} (thermal, above 1/2); after homodyning the seed: "
      f"{hom['min_variances'].min():.4f} (squeezed: {hom['measurement_induced_squeezing']})")
herald = {eta: projective_state_engineering(lower, "fock_herald", herald_n=1, eta=eta) for eta in (1.0, 0.8, 0.5)}
for eta, h in herald.items():
    print(f"Fock herald n = 1, efficiency {eta}: seed Mandel Q = {h['seed_mandel_q']:+.4f}, herald probability {h['herald_probability']:.4f}")
try:
    projective_state_engineering(net3, "fock_herald", herald_n=1)
    refused = False
except ValueError as exc:
    refused = True
    print("three-sideband network, Fock herald refused:", str(exc)[:150], "...")
pair = net3["state"].reduced([0, 2])                      # the seed and the H13 sideband
cond = condition_on_harmonic(pair, n=1, mode=1)
print(f"exact alternative: seed given one H13 photon, probability {cond['probability']:.4f}, "
      f"<n> = {cond['state'].mean_photon_number():.4f}, min W = {cond['state'].wigner_minimum():+.4f}")

# %% [markdown]
# The seed of the exact alternative, heralded on one H13 photon, drawn by the `phase_space` view from its sum of
# Gaussians: a ring around a negative centre, less negative than a single photon's ($\pi W(0, 0) = -0.39$ against
# $-1$), since the other sidebands leave the seed-H13 pair mixed.

# %%
viz.mechanism(cond["state"], "phase_space")

# %% [markdown]
# ## 4. The super-bunching cascade
#
# A sideband produced by mixing $m$ photons of an $M$-mode BSV seed has an intensity proportional to $S^m$, with $S$ the
# seed's squeezed-quadrature power distributed as $\chi^2_M$. Its correlation is then
# $g^{(2)}_m = \Gamma(M/2 + 2m)\Gamma(M/2)/\Gamma(M/2 + m)^2$ (`sideband_g2_cascade`): 3, 105/9 and 46.2 for a
# single-mode seed, above the thermal value 2 at every order; for two seed modes the first-order sideband is exactly
# thermal and the higher orders are super-bunched. This is the super-bunched comb measured by Lemieux et al.

# %%
from scipy.special import gammaln

from ultrafastq.qshhg_sidebands import sideband_g2_cascade

ms_ = [1, 2, 3, 4]
fig, ax = plt.subplots()
casc = {}
for M in (1.0, 2.0, 4.0):
    casc[M] = sideband_g2_cascade(ms_, n_modes=M)
    ax.semilogy(ms_, casc[M]["g2"], "o-", label=f"M = {M:.0f} seed modes")
    print(f"M = {M:.0f}: g2 = {np.array2string(casc[M]['g2'], precision=3)}, super-bunched {casc[M]['super_bunched']}")
ax.axhline(2.0, color="gray", ls=":", label="thermal light")
ax.set_xticks(ms_)
ax.set(xlabel="mixing order m", ylabel="$g^{(2)}$ of the sideband", title="Super-bunched sidebands")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The two-mode-squeezing limits of a lower sideband; the inert upper sideband on vacuum and the transferred
# statistics; a pure network with every sideband entangled; measurement-induced squeezing; $Q = -\eta$ for heralding
# and the refusal on a shared seed; the exact conditioned seed; and the cascade law.

# %%
assert abs(ent["logneg_seed_vs_sidebands"] - 2 * 0.8 / np.log(2)) < 1e-9
assert abs(ent["duan_simon_pairs"][0]["value"] - 2 * np.exp(-1.6)) < 1e-9 and ent["duan_simon_pairs"][0]["violated"]
assert np.allclose(up_vac["state"].cov, 0.5 * np.eye(4)) and abs(g2_sb - (3 + 1 / np.sinh(1) ** 2)) < 1e-9
assert abs(e3["purity"] - 1) < 1e-9 and np.all(e3["logneg_sideband_vs_rest"] > 0)
assert np.all(np.diff(seed_vs) > 0)
assert sb_alone > 0.5 and hom["min_variances"].min() < 0.5 and hom["measurement_induced_squeezing"]
assert all(abs(h["seed_mandel_q"] + eta) < 1e-9 for eta, h in herald.items())
assert refused
assert 0 < cond["probability"] < 1 and cond["state"].wigner_minimum() < 0
for M, c in casc.items():
    h = M / 2
    assert np.allclose(c["g2"], np.exp(gammaln(h + 2 * np.array(ms_)) + gammaln(h) - 2 * gammaln(h + np.array(ms_))))
assert np.allclose(casc[1.0]["g2"][:3], [3.0, 105 / 9, 46.2], rtol=1e-9) and np.all(casc[1.0]["super_bunched"])
assert abs(casc[2.0]["g2"][0] - 2.0) < 1e-12 and np.all(casc[2.0]["g2"][1:] > 2)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Lower sidebands are two-mode squeezers with the seed: entangled light even from a vacuum seed. Upper sidebands are
#   beam splitters: they only pass on the seed's statistics.
# - Homodyning the seed squeezes its partner sidebands; heralding an isolated pair gives Fock-like seeds with
#   $Q = -\eta$, and the library refuses heralding where the network makes it inexact.
# - An $m$-photon sideband of a BSV seed is super-bunched, $g^{(2)}_m$ growing steeply with $m$.
# - Next: the fluctuation-operator expansion of HHG with a quantum driver
#   ([2.13](13_fluctuation_operator.ipynb)). Seeded HHG in solids is in
#   [chapter 4](../04_solids_and_quantum_materials/README.md).
