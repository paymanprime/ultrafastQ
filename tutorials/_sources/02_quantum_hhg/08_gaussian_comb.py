# %% [markdown]
# When the light-matter coupling is weak, the joint state of all harmonic modes is Gaussian to second order: a mean
# vector of $2N$ quadratures and a $2N\times2N$ covariance matrix $\sigma$ (ordering $x_1, p_1, x_2, p_2, \dots$, vacuum
# variance 1/2). `ultrafastq.gaussian_multimode` holds this joint object for the harmonic comb, with the symplectic
# tools that read it. Experiments have measured such a comb: Theidel et al. observed a multimode displaced squeezed
# state of high harmonics (Phys. Rev. Research 7, 033223 (2025)).
#
# Two decompositions organise everything. **Williamson**: every covariance is a symplectic transformation of a thermal
# one, $\sigma = S\,{\rm diag}(\nu_1,\nu_1,\dots)\,S^T$ with symplectic eigenvalues $\nu_k \ge 1/2$; the state is pure when all
# $\nu_k = 1/2$. **Bloch-Messiah**: every symplectic matrix is passive optics, single-mode squeezers and passive optics,
# $S = O_1 D O_2$; the squeezed modes of $D$ are the comb's *supermodes*.
#
# **You will learn**
# - how to obtain the comb of one atom from its connected dipole correlation, and what it contains;
# - Williamson and Bloch-Messiah, and how they recover the supermodes of a comb;
# - why measuring the right superposition of harmonics (a supermode) shows more squeezing than any single harmonic;
# - which bipartitions of a comb are entangled, and the two-mode tests: cross $g^{(2)}$ against Cauchy-Schwarz,
#   Duan-Simon and the logarithmic negativity, with loss;
# - the shot-to-shot intensity covariance an experiment records.
#
# Library modules used: `ultrafastq.gaussian_multimode`, `ultrafastq.sources`, `ultrafastq.media`,
# `ultrafastq.hhg_click_statistics`, `ultrafastq.propagation`, `ultrafastq.viz`.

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
# ## 1. The comb of one atom
#
# To second order in the coupling $g$, the harmonic state is fixed by the mean dipole $\langle d(t)\rangle$ and its
# connected two-time correlation $K(t, t') = \langle d(t)d(t')\rangle - \langle d(t)\rangle\langle d(t')\rangle$
# (Stammer et al., PRX Quantum 5, 010316 (2024)): the mean gives the coherent displacements, $K$ the normally ordered
# moments $N_{qq'} = \langle\delta\hat a_q^\dagger\delta\hat a_{q'}\rangle$ and $M_{qq'} = \langle\delta\hat a_q\delta\hat a_{q'}\rangle$.
# `sources.atomic.tdse_source` propagates a one-dimensional atom with the time-dependent Schrödinger equation and
# returns both on a grid of source times;
# `joint_harmonic_state_from_kernel` assembles the Gaussian state of the modes $q\omega$. The coupling is switched with
# the pulse envelope, as in the second-quantized engines, so that the modes are free at the start and the end. Here:
# a soft-core atom ($I_p = 0.5$ atomic units), 800 nm, $1.5\times10^{14}$ W/cm², two cycles, harmonics 1 to 9.

# %%
import time

from ultrafastq.gaussian_multimode import joint_harmonic_state_from_kernel
from ultrafastq.media.tdse1d import TDSEAtom1D
from ultrafastq.qedhhg.harmonic_modes import field_from_intensity
from ultrafastq.sources.atomic import tdse_source

w = 0.057
atom = TDSEAtom1D(x_max=100.0, n_x=512, dt=0.05, mask_fraction=0.2)
t = np.linspace(0.0, 2 * 2 * np.pi / w, 441)
env = np.sin(np.pi * t / t[-1]) ** 2
field = field_from_intensity(1.5e14) * env * np.cos(w * t)
orders = np.array([1, 3, 5, 7, 9])
t0 = time.perf_counter()
src = tdse_source(atom, field, t, omega=w, orders=tuple(orders), coupling=1e-3, stride=4, envelope=env)
print(f"kernel on {src.t.size} source times: {time.perf_counter() - t0:.0f} s")
comb = {g: joint_harmonic_state_from_kernel(src.d_mean, src.kernel, src.t, w * orders, coupling=g) for g in (1e-4, 2e-4)}
st1 = comb[1e-4]
n1 = st1.mean_photon_numbers()
coh1 = np.abs(st1.mean[0::2] + 1j * st1.mean[1::2]) ** 2 / 2
nu1 = st1.symplectic_eigenvalues()
print(f"{'order':>5s} {'photons':>11s} {'coherent part':>14s}")
for q, n, c in zip(orders, n1, coh1):
    print(f"{q:5d} {n:11.3e} {c / n:14.3f}")
print(f"symplectic eigenvalues - 1/2: {np.array2string(nu1 - 0.5, precision=2)};  purity {st1.purity:.6f}")
print(f"doubling g multiplies the photon numbers by {np.mean(comb[2e-4].mean_photon_numbers() / n1):.4f}")

# %% [markdown]
# The source and its atom as their cards: the kernel source with its coupling, its order, its five harmonic modes
# and $|K(t, t')|$ on the source times, what its engine provides and the regime of its model; and the
# one-dimensional TDSE atom that computed the kernel.

# %%
display(viz.draw(src), viz.draw(atom))

# %% [markdown]
# Each harmonic of one atom is mostly *incoherent* at this coupling: the coherent part, which a classical current would
# give, is a small fraction of the photons, the rest comes from the connected fluctuations of the dipole. The state is
# nearly pure (symplectic eigenvalues just above 1/2) and all its numbers scale as $g^2$. A macroscopic jet multiplies
# the coherent part by $N_{\rm atoms}^2$ and the connected part by $N_{\rm atoms}$, the subject of
# [chapter 5](../05_propagation_and_decoherence/README.md). To study the tools on a comb with visible squeezing, the
# next sections build one from its supermodes.
#
# ## 2. A squeezed comb, and Bloch-Messiah
#
# Four harmonic modes, two of them squeezed ($r = 0.6$ and $0.3$) and then mixed by a passive network of beam
# splitters: $S = O\,D(r)$. `bloch_messiah` decomposes $S$ and recovers the squeezing parameters exactly;
# `squeezed_supermodes` reads them from the state's covariance alone, with the weight of each supermode on each
# harmonic.

# %%
from ultrafastq.gaussian_multimode import MultimodeGaussianState, beamsplitter_symplectic, bloch_messiah
from ultrafastq.gaussian_multimode import is_symplectic, squeezed_supermodes, squeezer_symplectic

N = 4
O = beamsplitter_symplectic(N, 0, 1, 0.7) @ beamsplitter_symplectic(N, 1, 2, 0.5) @ beamsplitter_symplectic(N, 2, 3, 0.9)
S = O @ squeezer_symplectic([0.6, 0.3, 0.0, 0.0])
sq = MultimodeGaussianState.vacuum(N).apply_symplectic(S)
O1, D, O2 = bloch_messiah(S)
r_bm = np.sort(np.abs(np.log(np.diag(D)[::2])))[::-1]
sm = squeezed_supermodes(sq)
print(f"S symplectic: {is_symplectic(S)};  Bloch-Messiah squeezing: {np.array2string(r_bm, precision=6)}")
print(f"supermodes from the covariance: r = {np.array2string(sm['r'], precision=6)}, pure: {sm['pure']}")
for k, wts in enumerate(sm["mode_weights"]):
    print(f"  supermode {k}: weight on the four harmonics {np.array2string(wts, precision=3)}")

# %% [markdown]
# ## 3. Supermode squeezing beats local squeezing
#
# A homodyne detector on one harmonic sees that harmonic's smallest quadrature variance. The comb's squeezing, however,
# lives in superpositions of harmonics: a detector whose local oscillator is shaped like the first supermode sees the
# full $e^{-2r}$ (5.2 dB at $r = 0.6$). `squeezing_spectrum` returns both views. Loss mixes vacuum into every mode:
# after 20 % loss the symplectic eigenvalues of the two squeezed supermodes rise above 1/2 (Williamson), the state is
# mixed and the supermode squeezing drops.

# %%
from ultrafastq.gaussian_multimode import williamson

spec = sq.squeezing_spectrum()
lossy = sq.loss([0.8] * N)
spec_l = lossy.squeezing_spectrum()
Sw, Dw = williamson(lossy.cov)
print(f"local squeezing per harmonic (dB): {np.array2string(spec['local_squeezing_db'], precision=3)}")
print(f"supermode (joint) squeezing     : {spec['joint_squeezing_db']:.3f} dB   (10 log10 e^(1.2) = {10 * np.log10(np.e**1.2):.3f} dB)")
print(f"after 20 % loss: joint {spec_l['joint_squeezing_db']:.3f} dB, "
      f"symplectic eigenvalues {np.array2string(np.diag(Dw)[::2], precision=4)}, "
      f"purity {lossy.purity:.4f}; |S D S^T - sigma| = {np.abs(Sw @ Dw @ Sw.T - lossy.cov).max():.1e}")

fig, ax = plt.subplots()
xh = np.arange(N)
ax.bar(xh - 0.2, spec["local_squeezing_db"], 0.4, label="lossless")
ax.bar(xh + 0.2, spec_l["local_squeezing_db"], 0.4, label="20 % loss")
ax.axhline(spec["joint_squeezing_db"], color="C0", ls="--", label="supermode, lossless")
ax.axhline(spec_l["joint_squeezing_db"], color="C1", ls="--", label="supermode, 20 % loss")
ax.set_xticks(xh, [f"mode {k}" for k in xh])
ax.set(ylabel="squeezing (dB below vacuum)", title="Local against supermode squeezing")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. Multimode entanglement
#
# A pure Gaussian state is entangled across a bipartition when the reduced state of one side is mixed;
# `log_negativity(side)` quantifies it and `multipartite_structure` scans every bipartition. Two squeezed supermodes
# spread over three of the four modes entangle those three; the fourth, untouched mode is separable.

# %%
from ultrafastq.gaussian_multimode import multipartite_structure

ms = multipartite_structure(sq)
print(ms["classification"])
for k, e in enumerate(ms["one_vs_rest"]):
    print(f"  mode {k} against the rest: E_N = {e:.4f}")

# %% [markdown]
# The pairs of the squeezed comb, drawn by the `comb_graph` view from its covariance: an edge for each pair of modes
# whose reduced state is entangled, weighted by its log-negativity; the untouched mode 3 has none. The badge reads
# "? validity unknown": the view checks nothing here, and its model line notes that pairwise entanglement is not the
# multipartite structure printed above.

# %%
viz.mechanism(sq, "comb_graph")

# %% [markdown]
# ## 5. Two-mode tests: Cauchy-Schwarz, Duan-Simon, and loss
#
# For two modes the library has three standard witnesses. The cross-correlation $g^{(2)}_{12}$ of a two-mode squeezed
# vacuum is $2 + 1/\sinh^2 r$ while each mode alone is thermal ($g^{(2)} = 2$): the Cauchy-Schwarz inequality
# $g^{(2)}_{12} \le \sqrt{g^{(2)}_{11}g^{(2)}_{22}}$ of classical light fails (`cross_g2`). The Duan-Simon sum of the
# Einstein-Podolsky-Rosen (EPR) variances, 2 for separable states, is $2e^{-2r}$. The logarithmic negativity through symmetric loss has a closed form
# (`propagation.two_mode_entanglement_after_loss`).

# %%
from ultrafastq.gaussian_multimode import cross_g2
from ultrafastq.hhg_click_statistics import duan_simon_criterion
from ultrafastq.propagation import two_mode_entanglement_after_loss

r = 0.8
tm = MultimodeGaussianState.two_mode_squeezed(r)
cg = cross_g2(tm, 0, 1)
ds = duan_simon_criterion(tm.cov)
print(f"g2_12 = {cg['g2_cross']:.4f} (2 + 1/sinh^2 r = {2 + 1 / np.sinh(r)**2:.4f}), autos {cg['g2_auto_i']:.3f}, "
      f"Cauchy-Schwarz ratio {cg['cs_ratio']:.3f}, violated: {cg['cs_violated']}")
print(f"Duan-Simon: {ds['value']:.4f} (2 e^-2r = {2 * np.exp(-2 * r):.4f}), entangled: {ds['violated']}")
etas = np.linspace(1.0, 0.05, 20)
en_lib = np.array([tm.loss([e, e]).log_negativity([0]) for e in etas])
en_cf = np.array([two_mode_entanglement_after_loss(r, e)["log_negativity"] for e in etas])
print(f"log-negativity through loss: largest difference to the closed form {np.max(np.abs(en_lib - en_cf)):.1e}")

fig, ax = plt.subplots()
ax.plot(etas, en_lib, "o", label="MultimodeGaussianState.loss")
ax.plot(etas, en_cf, "-", label="closed form")
ax.set(xlabel=r"transmission $\eta$ of each arm", ylabel=r"$E_N$ (natural log)", title=rf"Two-mode squeezed vacuum, $r = {r}$")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 6. What an experiment records: the intensity covariance
#
# Photon counting on every harmonic, shot after shot, gives the covariance of the photon numbers,
# ${\rm Cov}(n_i, n_j)$, which `intensity_covariance` computes from the Gaussian moments; subtracting the shot noise
# $\delta_{ij}\bar n_i$ leaves the excess covariance that carries the correlations (the analysis of Theidel et al.).
# For the two-mode squeezed vacuum the photon numbers are perfectly correlated: ${\rm Cov}(n_1, n_2) = {\rm Var}(n_1) =
# \bar n(\bar n + 1)$.

# %%
from ultrafastq.gaussian_multimode import intensity_covariance

C_tm = intensity_covariance(tm)
nb = np.sinh(r) ** 2
print(f"two-mode squeezed vacuum: Cov(n1, n2) = {C_tm[0, 1]:.5f}, Var(n1) = {C_tm[0, 0]:.5f}, nbar(nbar + 1) = {nb * (nb + 1):.5f}")
C_comb = intensity_covariance(sq, subtract_shot_noise=True)
print("excess intensity covariance of the squeezed comb:")
print(np.array2string(C_comb, precision=4, suppress_small=True))

# %% [markdown]
# ## Checks
#
# The atom's comb: physical (every symplectic eigenvalue at least 1/2), nearly pure and quadratic in $g$. The squeezed
# comb: Bloch-Messiah and the covariance recover the squeezers; the joint squeezing equals $e^{-2r}$ and beats every
# local value; loss raises the Williamson eigenvalues and the reconstruction is exact; the untouched mode is
# separable. The two-mode witnesses against their closed forms.

# %%
assert np.all(nu1 >= 0.5 - 1e-12) and st1.purity > 0.99
assert np.allclose(comb[2e-4].mean_photon_numbers() / n1, 4.0, rtol=1e-9)
assert np.all(coh1 / n1 < 0.5)
assert is_symplectic(S) and np.allclose(r_bm[:2], [0.6, 0.3], atol=1e-9) and np.allclose(sm["r"], [0.6, 0.3], atol=1e-9)
assert abs(spec["joint_squeezing_db"] - 10 * np.log10(np.e**1.2)) < 1e-6
assert spec["joint_squeezing_db"] > spec["local_squeezing_db"].max() > 0
assert spec_l["joint_squeezing_db"] < spec["joint_squeezing_db"] and np.all(np.diag(Dw)[::2] >= 0.5 - 1e-12) and lossy.purity < 1
assert np.abs(Sw @ Dw @ Sw.T - lossy.cov).max() < 1e-12
assert ms["one_vs_rest"][3] < 1e-9 and np.all(ms["one_vs_rest"][:3] > 0.1)
assert abs(cg["g2_cross"] - (2 + 1 / np.sinh(r) ** 2)) < 1e-9 and cg["cs_violated"]
assert abs(ds["value"] - 2 * np.exp(-2 * r)) < 1e-9 and ds["violated"]
assert np.max(np.abs(en_lib - en_cf)) < 1e-9 and np.all(en_lib > 0)
assert abs(C_tm[0, 1] - nb * (nb + 1)) < 1e-9 and abs(C_tm[0, 0] - nb * (nb + 1)) < 1e-9
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - To second order in the coupling the comb is a multimode Gaussian state, assembled from the mean dipole and its
#   connected correlation; one atom's harmonics are mostly incoherent, and every number scales as $g^2$.
# - Williamson reads purity and thermal noise; Bloch-Messiah and `squeezed_supermodes` find the squeezed supermodes,
#   whose squeezing exceeds that of any single harmonic.
# - Entanglement is a property of bipartitions; for two modes, cross $g^{(2)}$, Duan-Simon and the log-negativity
#   witness it, and the library's loss channel matches the closed forms.
# - Next: the sources behind these kernels, and the cumulant ladder beyond second order
#   ([2.9](09_sources_and_cumulants.ipynb)).
