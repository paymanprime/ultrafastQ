# %% [markdown]
# Homodyne tomography reconstructs a quantum state from quadrature samples $(x_i, \theta_i)$ taken at several
# local-oscillator phases. **Maximum likelihood** (ML) picks the density matrix that makes the observed record most
# probable, $\hat\rho = \arg\max_\rho \sum_i \ln p_i(\rho)$ with $p_i = \langle x_i,\theta_i|\rho|x_i,\theta_i\rangle$, and
# keeps it physical (positive, unit trace) by construction. The iteration of Hradil and Lvovsky,
# $$\rho_{k+1} \propto R(\rho_k)\,\rho_k\,R(\rho_k), \qquad R = \frac1N\sum_i \frac{|x_i,\theta_i\rangle\langle x_i,\theta_i|}{p_i},$$
# never lowers the likelihood. The library has two implementations: `analysis.mlqst_homodyne` on the raw samples and
# `expdata.fock_homodyne_mle` on binned histograms, the latter with an optional rank truncation chosen by
# cross-validation. For Gaussian states of several modes, `expdata.gaussian_homodyne_mle` estimates the covariance
# matrix directly, with the uncertainty of every element.
#
# **You will learn**
# - to simulate homodyne records from library states and reconstruct squeezed and cat states, with the fidelity and
#   the monotone likelihood as diagnostics;
# - why a physical ML estimate of a nonlinear quantity (the minimum quadrature variance) is biased at finite data, and
#   how a low-rank prior chosen by cross-validation helps a pure state and is rejected for a mixed one;
# - to estimate a two-mode covariance and carry its error bars to the logarithmic negativity.
#
# Photoelectron state tomography (KRAKEN) is in [chapter 3](../03_attosecond_quantum_optics/README.md). Library modules
# used: `ultrafastq.analysis`, `ultrafastq.expdata`, `ultrafastq.uq`, `ultrafastq.states`, `ultrafastq.qed`,
# `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
import ultrafastq as uq
from ultrafastq.analysis import fidelity, mlqst_homodyne, rho_quadrature_variance, sample_homodyne, state_to_fock_rho
from ultrafastq.channels import GaussianChannel
from ultrafastq.expdata import (cross_validated_rank, fock_homodyne_mle, gaussian_homodyne_mle, homodyne_settings,
                                simulate_homodyne_histograms)
from ultrafastq.expdata import sample_homodyne as sample_multimode
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.qed import CoherentSuperposition
from ultrafastq.qhhg.entangled_xuv import two_mode_squeezed_covariance
from ultrafastq.states import GaussianState
from ultrafastq.uq import propagate_linear, propagate_sampling
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. A squeezed vacuum from 20 000 shots
#
# `analysis.sample_homodyne` draws exact samples from any library state at 12 phases in $[0, \pi)$ (the
# simulate-then-analyse loop that validates a pipeline before it meets lab data). The reconstruction runs in a Fock
# space of 12 states, ample for $r = 0.6$; it stops when the mean log-likelihood changes by less than $10^{-10}$ per
# iteration.

# %%
r = 0.6
sq = GaussianState.squeezed_vacuum(r)
x, th = sample_homodyne(sq, 20000, rng=np.random.default_rng(2))
ml = mlqst_homodyne(x, th, n_max=12, n_iter=800)
rho = ml["rho"]
angles = np.linspace(0, np.pi, 91)
v_ml = np.array([rho_quadrature_variance(rho, a) for a in angles])
phases = np.unique(th)
v_data = np.array([x[th == a].var() for a in phases])
print(f"{ml['iterations']} iterations; log-likelihood never decreased: {bool(np.all(np.diff(ml['log_likelihood']) > -1e-12))}")
print(f"fidelity with the true state {fidelity(rho, state_to_fock_rho(sq, 12)):.4f}, purity {np.trace(rho @ rho).real:.4f}, "
      f"mean photon number {ml['mean_n']:.4f} (true {np.sinh(r)**2:.4f})")
print(f"minimum variance: ML {v_ml.min():.4f}, sample variance at theta = 0 {v_data[0]:.4f}, true {0.5 * np.exp(-2 * r):.4f}")
print(f"maximum variance: ML {v_ml.max():.4f}, true {0.5 * np.exp(2 * r):.4f}")

# %% [markdown]
# The measurement as a setup: the squeezed vacuum of $r = 0.6$ (a state as a source) and a local oscillator meet on
# the balanced homodyne detector, drawn as the element that `mlqst_homodyne` models, which reconstructs the state
# from 20 000 shots at 12 phases.

# %%
from ultrafastq.drivers import CoherentDriver

hom = viz.modelled("homodyne", by="ultrafastq.analysis.mlqst_homodyne", glyph="balanced_homodyne",
                   takes=("quantum", "driver"), gives=("signal",), phases="12 in [0, π)", shots="20 000")
viz.setup((viz.sources.state(sq, label="squeezed vacuum"), CoherentDriver(name="local oscillator")), hom)

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
ax1.hist2d(th, x, bins=[12, 60], cmap="viridis")
ax1.grid(False)
ax1.set(xlabel=r"local-oscillator phase $\theta$", ylabel=r"$x_\theta$", title="The record: 20 000 homodyne shots")
ax2.plot(angles, v_ml, label="ML reconstruction")
ax2.plot(phases, v_data, "o", ms=4, label="sample variance per phase")
ax2.plot(angles, 0.5 * np.exp(-2 * r) * np.cos(angles) ** 2 + 0.5 * np.exp(2 * r) * np.sin(angles) ** 2, "k:", label="truth")
ax2.set(xlabel=r"$\theta$", ylabel=r"Var $x_\theta$", yscale="log", title="Quadrature variance")
ax2.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The ML state is physical and close to the truth (fidelity above 0.99), but its minimum variance lies a few percent
# above the true one. This is not a failure of convergence: with finite data the most likely *physical* state is
# slightly mixed, and mixing a squeezed state raises its smallest variance. ML estimates of nonlinear quantities carry
# such biases at finite $N$; the remedies are more data, a prior that the state is pure (section 3) or an error bar
# from resampling.
#
# ## 2. A cat state: interference fringes and a negative Wigner function
#
# The even cat $|\alpha\rangle + |{-\alpha}\rangle$ with $\alpha = 1.6$ is non-Gaussian; its homodyne marginals at
# $\theta = \pi/2$ show interference fringes and its Wigner function is negative near the origin. The reconstruction
# recovers both.

# %%
cat = CoherentSuperposition([1.6 + 0j, -1.6 + 0j], [1.0, 1.0])
xc, thc = sample_homodyne(cat, 20000, thetas=np.linspace(0, np.pi, 12, endpoint=False), rng=np.random.default_rng(3))
ml_cat = mlqst_homodyne(xc, thc, n_max=16, n_iter=200)
ref_cat = state_to_fock_rho(cat, 16)
parity = np.cos(np.pi * np.arange(16))
F_cat = fidelity(ml_cat["rho"], ref_cat)
print(f"fidelity {F_cat:.4f}; mean photon number {ml_cat['mean_n']:.3f} (true {np.real(np.trace(ref_cat @ np.diag(np.arange(16)))):.3f}); "
      f"parity {np.real(np.diag(ml_cat['rho'])) @ parity:.4f} (true {np.real(np.diag(ref_cat)) @ parity:.4f})")
xv = np.linspace(-4, 4, 81)
W_rec = qt.wigner(qt.Qobj(ml_cat["rho"]), xv, xv)
W_true = qt.wigner(qt.Qobj(ref_cat), xv, xv)
print(f"Wigner minimum: reconstructed {W_rec.min():.4f}, true {W_true.min():.4f}")

# %% [markdown]
# The reconstruction as the `phase_space` view draws it from the ML density matrix, a QuTiP `Qobj` in the library's
# convention $x = (a + a^\dagger)/\sqrt2$: the two lobes at $x = \pm 2.26$ and the fringes between them, negative
# beside the origin and positive at it, $\pi W(0, 0) = 0.984$, the parity the reconstruction prints above (an even
# cat has 1). The minimum of the true Wigner function is printed beside the reconstructed one.

# %%
viz.mechanism(qt.Qobj(ml_cat["rho"]), "phase_space")

# %% [markdown]
# ## 3. A low-rank prior, chosen by cross-validation
#
# `expdata.fock_homodyne_mle` works on binned histograms (here 40 bins at 6 phases, 4 000 shots each) and can truncate
# the state to rank $k$ after every iteration: rank 1 is the prior that the state is pure. Which rank to trust is
# decided by the data: `cross_validated_rank` leaves out one phase at a time, reconstructs from the others and scores the
# held-out histogram. For the pure squeezed vacuum rank 1 wins and raises the fidelity; for the same state after 40 %
# loss (a mixed state) rank 1 would be badly wrong, and cross-validation picks rank 2.

# %%
dim = 16
edges = np.linspace(-5, 5, 41)
thetas6 = np.linspace(0, np.pi, 6, endpoint=False)
lossy = GaussianChannel.loss([0.6]).on(sq)
rank_rows = {}
for name, st in (("pure", sq), ("40 % loss", lossy)):
    rho_t = state_to_fock_rho(st, dim)
    hist = simulate_homodyne_histograms(rho_t, edges, thetas6, 4000, rng=np.random.default_rng(5))
    cv = cross_validated_rank(hist, edges, thetas6, ranks=(1, 2, 3), dim=dim, n_iter=60)
    fids = {}
    for rank in (None, 1, 2):
        fids[rank] = fidelity(fock_homodyne_mle(hist, edges, thetas6, dim=dim, n_iter=150, rank=rank)["rho"], rho_t)
    rank_rows[name] = (cv, fids)
    print(f"{name:10s}: held-out log-likelihood by rank {', '.join(f'{k}: {v:.4f}' for k, v in cv['scores'].items())} "
          f"-> rank {cv['best_rank']}")
    print(f"{'':10s}  fidelity: full rank {fids[None]:.4f}, rank 1 {fids[1]:.4f}, rank 2 {fids[2]:.4f}")

# %% [markdown]
# ## 4. Two modes: the covariance and the entanglement, with error bars
#
# For a Gaussian state the covariance matrix is the whole story. `gaussian_homodyne_mle` measures each mode at four
# phases and the four joint quadratures $(x_i \pm \ldots)/\sqrt2$ of the pair, 20 000 shots per setting, and fits the
# ten independent elements by weighted least squares with the sampling variance $2V^2/(n-1)$ of every sample variance.
# The parameter covariance it returns carries the error to any derived quantity: here the logarithmic negativity (base
# 2) of a two-mode squeezed vacuum with $r = 0.5$ after 20 % loss, by linear propagation and by sampling
# (`ultrafastq.uq`).

# %%
cov2 = two_mode_squeezed_covariance(0.5, transmission=0.8)
state2 = MultimodeGaussianState(np.zeros(4), cov2)
settings = homodyne_settings(2, n_angles=4)
fit2 = gaussian_homodyne_mle(sample_multimode(state2, settings, 20000, rng=np.random.default_rng(7)), settings, 2)
idx = fit2["parameter_index"]
theta_hat = np.array([fit2["covariance"][i, j] for i, j in idx])
C_theta = fit2["cov_of_parameters"]


def log_negativity(theta):
    S = np.zeros((4, 4))
    for k, (i, j) in enumerate(idx):
        S[i, j] = S[j, i] = theta[k]
    return MultimodeGaussianState(np.zeros(4), S).log_negativity([0])


lin = propagate_linear(log_negativity, theta_hat, C_theta, name="sampling noise (linear)")
smp = propagate_sampling(log_negativity, lambda g: g.multivariate_normal(theta_hat, C_theta), n=2000,
                             rng=np.random.default_rng(3), name="sampling noise (draws)")
true_en = state2.log_negativity([0])
print(f"{len(settings)} settings; fitted covariance (true in brackets):")
for i in range(4):
    print("  " + "  ".join(f"{fit2['covariance'][i, j]:+.3f} ({cov2[i, j]:+.3f})" for j in range(4)))
print(f"physical: {fit2['physical']}; log-negativity {lin.value:.4f} +- {lin.error:.4f} (linear), "
      f"{smp.value:.4f} +- {smp.error:.4f} (sampling); true {true_en:.4f}; pull {(lin.value - true_en) / lin.error:+.2f}")

# %% [markdown]
# ## Checks
#
# The ML reconstructions against the true states (fidelity, the monotone likelihood, the photon number and the cat's
# parity), the cross-validated ranks (1 for the pure state, not 1 for the mixed one) and the gain of the rank-1 prior,
# and the two-mode estimate within three of its own standard errors of the truth.

# %%
assert np.all(np.diff(ml["log_likelihood"]) > -1e-12) and ml["iterations"] < 800
assert fidelity(rho, state_to_fock_rho(sq, 12)) > 0.99 and abs(ml["mean_n"] - np.sinh(r) ** 2) < 0.03
assert abs(v_ml.min() / (0.5 * np.exp(-2 * r)) - 1) < 0.1 and abs(v_ml.max() / (0.5 * np.exp(2 * r)) - 1) < 0.05
assert F_cat > 0.97 and W_rec.min() < -0.15 and np.real(np.diag(ml_cat["rho"])) @ parity > 0.95
assert rank_rows["pure"][0]["best_rank"] == 1 and rank_rows["pure"][1][1] > rank_rows["pure"][1][None]
assert rank_rows["40 % loss"][0]["best_rank"] != 1 and rank_rows["40 % loss"][1][1] < 0.95
assert fit2["physical"] and abs(lin.value - true_en) < 3 * lin.error and abs(smp.error / lin.error - 1) < 0.2
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `analysis.sample_homodyne` and `mlqst_homodyne` close the simulate-then-reconstruct loop: squeezed and cat states
#   come back with fidelities above 0.97, the cat with its negative Wigner function.
# - A physical ML estimate is biased for nonlinear quantities at finite data; a rank-1 prior helps a pure state, and
#   `expdata.cross_validated_rank` lets the data reject it for a mixed one.
# - `expdata.gaussian_homodyne_mle` returns the covariance with the covariance of its elements, which `uq.propagate_linear`
#   and `propagate_sampling` carry to the log-negativity.
# - Next: error bars for photon statistics from shot records (7.7).
