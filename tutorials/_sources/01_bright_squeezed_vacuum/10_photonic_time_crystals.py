# %% [markdown]
# A photonic time crystal (PTC) is a medium whose refractive index is modulated periodically in **time**,
# $n(t) = n_0[1 + 2\delta\cos(\Omega t)]$ (Lyubarov et al., Science 377, 425 (2022)). A time-periodic medium conserves
# the wave number $k$ instead of the frequency, and around $\omega_k = \Omega/2$ it opens a *momentum band gap*: there
# the Floquet exponent turns imaginary and the field of every mode grows exponentially. In quantum terms each pair of
# counter-propagating modes $(k, -k)$ is two-mode squeezed, starting from vacuum: the PTC amplifies the vacuum into
# broadband twin-beam BSV, with the same Bogoliubov transformation as parametric down-conversion. A modulation at
# several frequencies couples the pairs into continuous-variable (CV) cluster states (Lyubarov, Gorlach, Segal, Birk,
# Nemirovsky-Levy, Plotnik and Segev, Optica Quantum 3, 366 (2025)). The anchors of `ultrafastq.photonic_time_crystal`
# are formula-level: optical-frequency PTCs need modulation rates beyond current experiments.
#
# **You will learn**
# - the momentum band gap three ways: the first Mathieu tongue in closed form, the exact Floquet monodromy of the
#   Mathieu equation, and a general monodromy engine for any periodic permittivity;
# - vacuum amplification: the photon spectrum of a detuned parametric amplifier against the exact evolution of the
#   mode, and the PTC pair built from the monodromy against the PDC twin beam;
# - the exact Gaussian evolution of a lossy PTC mode and its lasing threshold;
# - CV cluster states from squeezers and CZ gates, the nullifier law $\tfrac12 e^{-2r}$ and the 10 dB threshold.
#
# Library modules used: `ultrafastq.photonic_time_crystal`, `ultrafastq.bsv_source`, `ultrafastq.gaussian_multimode`,
# `ultrafastq.benchmarks`, `ultrafastq.viz`.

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
# ## 1. The momentum band gap, three ways
#
# Each mode obeys $\ddot x + \omega_k^2/\varepsilon(t)\,x = 0$. To first order in $\delta$ this is the Mathieu
# equation $y'' + [a - 2q\cos 2\tau]y = 0$ with $\tau = \Omega t/2$, $a = (2\omega_k/\Omega)^2$ and
# $q \approx -2\delta a$, whose first instability tongue gives the closed form of `floquet_band_structure`: gap
# half-width $\kappa = \delta\Omega/2$ around $\Omega/2$ and growth rate
# $g = \sqrt{\kappa^2 - (\omega_k - \Omega/2)^2}$. `floquet_monodromy(a, q)` integrates the Mathieu equation over
# one period and takes the growth from the eigenvalues of the monodromy matrix (no approximation in $q$).
# `ptc_bands_general` does the same for any modulation: its `eps_fn` is the permittivity $\varepsilon(t) = n(t)^2$,
# so the index modulation above is passed as $(1 + 2\delta\cos\Omega t)^2$, which carries the $O(\delta^2)$ terms
# the Mathieu mapping drops. The lossy solvers of section 3 take the same `eps_fn`. Units: $c = 1$, $n_0 = 1$,
# $\Omega = 2$ (so the gap sits at $\omega_k = k = 1$), $\delta = 0.05$.
#
# The `floquet_tongue` view draws the first tongue over frequency and modulation depth, with its cut at the
# notebook's $\delta = 0.05$ against five exact Floquet rates of the general engine; its frequency axis is
# $\omega/\Omega$, so the gap centre sits at 0.5.

# %%
from ultrafastq.photonic_time_crystal import floquet_band_structure, floquet_monodromy, ptc_bands_general

delta, Om = 0.05, 2.0
T_mod = 2 * np.pi / Om


def eps_index(t):
    return (1.0 + 2 * delta * np.cos(Om * t)) ** 2       # permittivity of the index modulation n(t)

viz.mechanism(name="floquet_tongue", mod_depth=delta, mod_freq=Om)

# %% [markdown]
# The three routes across the gap, the two exact ones at 21 frequencies:

# %%
om = np.linspace(0.9, 1.1, 201)
band = floquet_band_structure(delta, Om, om)
om_exact = om[::10]                                      # every 0.01, including the centre 1.0
g_mathieu = np.array([floquet_monodromy((2 * w / Om) ** 2, -2 * delta * (2 * w / Om) ** 2)["mu"] * Om / 2
                      for w in om_exact])
general = ptc_bands_general(om_exact, eps_index, T_mod)
print(f"kappa = {band['kappa']:.4f}, gap edges {band['gap_edges']}")
i0 = int(np.argmin(np.abs(om_exact - 1.0)))
print(f"growth rate at the gap centre: closed form {band['growth'][100]:.5f}, Mathieu monodromy {g_mathieu[i0]:.5f}, "
      f"general engine {general['growth_rate'][i0]:.5f}")
print(f"stable outside the gap (omega = 1.1): Mathieu {g_mathieu[-1]:.1e}, general {general['growth_rate'][-1]:.1e}")

fig, ax = plt.subplots()
ax.plot(om, band["growth"], label=r"closed form $\sqrt{\kappa^2 - \Delta^2}$")
ax.plot(om_exact, g_mathieu, "o", ms=5, mfc="none", label="Mathieu monodromy")
ax.plot(om_exact, general["growth_rate"], "s", ms=4, label=r"general engine, $\varepsilon = n^2$")
ax.axvspan(*band["gap_edges"], color="C3", alpha=0.1, label="first-order gap")
ax.set(xlabel=r"mode frequency $\omega_k = ck$", ylabel="growth rate (1/time)", title=r"momentum gap, $\delta$ = 0.05")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The three routes agree at the gap centre to 0.2 %. Off centre the two exact routes depart from the symmetric
# first-order law in opposite directions, by amounts of the order of the modulation: the Mathieu mapping scales $q$ with
# $\omega_k^2$ and tilts the tongue towards higher frequency, while the exact permittivity $(1 + 2\delta\cos)^2$
# raises the mean of $1/\varepsilon$ by $6\delta^2$ and moves the gap down. For a quantitative band edge use the
# general engine with the actual $\varepsilon(t)$.
#
# ## 2. Vacuum amplification and the PDC identity
#
# After a modulation time $T$ each pair is the two-mode squeezed vacuum of a parametric amplifier of coupling $\kappa$
# detuned by $\Delta = \omega_k - \Omega/2$. With $g = \sqrt{\kappa^2 - \Delta^2}$ it holds
# $\langle n(\omega)\rangle = (\kappa/g)^2\sinh^2(gT)$ photons per mode inside the gap, $\kappa^2T^2$ at its edges and
# $(\kappa/|g|)^2\sin^2(|g|T)$ outside, where $g$ is imaginary: exponential growth inside the gap, a bounded
# oscillation outside, and the peak $\sinh^2(\kappa T)$ at the gap centre (`vacuum_amplification`, which also returns
# the squeezing parameter $r$ of each pair, $\sinh^2 r = \langle n\rangle$). The exact Gaussian evolution of the mode
# equation (`ptc_lossy_output` without loss, the solver of section 3) tests the closed form. At a modulation depth of
# 0.005 the two agree within 1 % inside, at and outside the gap; at the notebook's $\delta = 0.05$ the exact spectrum
# is displaced towards lower frequency and exceeds the closed form by 2 % at the centre, the second-order terms of
# section 1.
#
# The pair state is the twin beam of [1.2](02_schmidt_modes_and_gain_narrowing.ipynb):
# `ptc_output_state(r_k)` is built by `bsv_source.bogoliubov_evolve`. An independent route builds the pair from the
# monodromy matrix itself, propagating the vacuum covariance of the standing waves period by period and transforming
# to the travelling pair (`benchmarks.identities.ptc_pair_state_from_monodromy`). It agrees with the twin beam of the
# same squeezing in every invariant, up to a local phase of one mode, which no invariant sees.

# %%
from ultrafastq.benchmarks.identities import ptc_pair_state_from_monodromy
from ultrafastq.bsv_source import bogoliubov_evolve
from ultrafastq.photonic_time_crystal import entanglement_spectrum, ptc_lossy_output, vacuum_amplification

n_amp = 10                                               # modulation periods; kappa T = pi/2
va = vacuum_amplification(delta, Om, duration=n_amp * T_mod)
print(f"{n_amp} periods: peak photon number {va['n_photons'].max():.4f} = sinh^2(kappa T) = {va['n_max']:.4f}")
x_det = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])  # detuning in units of the gap half-width
n_closed = vacuum_amplification(delta, Om, n_amp * T_mod, omega_grid=Om / 2 + x_det * band["kappa"])["n_photons"]
n_exact = np.array([ptc_lossy_output(w, eps_index, T_mod, n_amp)["photons"] for w in Om / 2 + x_det * band["kappa"]])
print("detuning / kappa:              ", x_det)
print(f"closed form, delta = {delta}:     ", n_closed.round(3))
print(f"exact evolution, delta = {delta}: ", n_exact.round(3))
d_weak, n_weak = 0.005, 100                              # a tenth of the depth, the same kappa T
k_weak = 0.5 * d_weak * Om
n_closed_weak = vacuum_amplification(d_weak, Om, n_weak * T_mod, omega_grid=Om / 2 + x_det * k_weak)["n_photons"]
n_exact_weak = np.array([ptc_lossy_output(w, lambda t: (1.0 + 2 * d_weak * np.cos(Om * t)) ** 2, T_mod, n_weak)["photons"]
                         for w in Om / 2 + x_det * k_weak])
print(f"closed form, delta = {d_weak}:    ", n_closed_weak.round(3))
print(f"exact evolution, delta = {d_weak}:", n_exact_weak.round(3))
pairs = []
for n_periods in (10, 20, 40):
    mono = ptc_pair_state_from_monodromy(0.02, n_periods)
    twin = bogoliubov_evolve(np.array([mono["r_eff"]]), kind="twin_beam")
    pairs.append((mono, twin))
    print(f"{n_periods:3d} periods (delta = 0.02): r from the monodromy {mono['r_eff']:.6f} vs Floquet mu pi n "
          f"{mono['r_floquet']:.6f};  E_N {mono['log_negativity']:.6f} vs twin beam {twin.log_negativity([0]):.6f};  "
          f"photons {mono['state'].mean_photon_numbers()[0]:.6f} vs {twin.mean_photon_numbers()[0]:.6f}")
es = entanglement_spectrum(va["r"][[100, 90, 80]])
print("pairs at three detunings: r =", es["r_k"].round(4), " E_N =", es["log_negativity"].round(4),
      " (2r/ln 2 =", es["log_negativity_exact"].round(4), ")")
print("Duan-Simon criterion (violated below 2):", [round(d["value"], 4) for d in es["duan_simon"]])

fig, ax = plt.subplots()
ax.plot(va["omega"], va["n_photons"], label="detuned parametric amplifier")
ax.plot(Om / 2 + x_det * band["kappa"], n_exact, "o", ms=5, mfc="none", label=r"exact evolution, $\varepsilon = n^2$")
ax.axvspan(*band["gap_edges"], color="C3", alpha=0.1, label="first-order gap")
ax.set(xlabel=r"$\omega_k$", ylabel=r"$\langle n(\omega)\rangle$ per mode",
       title=r"vacuum amplification after 10 periods ($\kappa T = \pi/2$)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 3. Loss and the lasing threshold
#
# With a damping rate $\gamma$ the mode equation becomes $\ddot x + 2\gamma\dot x + \omega_k^2/\varepsilon(t)\,x = 0$.
# `ptc_lossy_output` propagates the Gaussian covariance of one mode exactly, by integrating the Lyapunov equation
# $\dot\Sigma = A\Sigma + \Sigma A^T + D$ with the fluctuation-dissipation noise $D$ that keeps the vacuum stationary;
# `ptc_lossy_output_lumped` is the per-period recursion, first order in $\gamma T$. Loss mixes the state and
# lowers the squeezing; when $\gamma$ reaches the growth rate the mode no longer grows: `lasing_threshold` returns the
# root of the net growth rate in $\gamma$. At a smaller loss the photon number grows without bound, at a larger loss
# it saturates. The threshold comes out a little above the lossless growth rate at $\omega_k = 1$: writing
# $x = e^{-\gamma t}y$ turns the damping into a frequency shift $\omega_k^2 \to \omega_k^2 - \gamma^2$, which moves the
# mode towards the exact gap centre.

# %%
from ultrafastq.photonic_time_crystal import lasing_threshold, ptc_lossy_output_lumped

n_periods = 10
ideal = ptc_lossy_output(1.0, eps_index, T_mod, n_periods)
print(f"lossless, {n_periods} periods: {ideal['photons']:.4f} photons (sinh^2(kappa T) = "
      f"{np.sinh(0.05 * n_periods * T_mod) ** 2:.4f}), squeezing {ideal['squeezing_db']:.2f} dB, purity {ideal['purity']:.6f}")
lossy_rows = []
for gam in (0.005, 0.01, 0.02):
    exact = ptc_lossy_output(1.0, eps_index, T_mod, n_periods, loss_rate=gam)
    lumped = ptc_lossy_output_lumped(1.0, eps_index, T_mod, n_periods, loss_rate=gam)
    lossy_rows.append((gam, exact, lumped))
    print(f"gamma = {gam:5.3f}: {exact['photons']:.4f} photons (lumped recursion {lumped['photons']:.4f}), "
          f"squeezing {exact['squeezing_db']:.2f} dB, purity {exact['purity']:.4f}")
thr = lasing_threshold(1.0, eps_index, T_mod, np.linspace(0.04, 0.06, 21))
print(f"lossless growth rate {thr['lossless_growth']:.5f}; growth stops at gamma = {thr['threshold_loss']:.5f} "
      f"(net growth rate there {thr['growth_at_threshold']:.0e})")
side_rows = []
for gam in (0.045, 0.06):
    path = ptc_lossy_output(1.0, eps_index, T_mod, 160, loss_rate=gam)["log_trace_path"]   # ln tr(Sigma), per period
    photons = 0.5 * (np.exp(path[[39, 79, 159]]) - 1.0)
    side_rows.append((gam, photons))
    print(f"gamma = {gam}: photons after 40, 80 and 160 periods: " + ", ".join(f"{v:.3f}" for v in photons))

# %% [markdown]
# ## 4. Cluster states
#
# A CV cluster state on a graph with adjacency matrix $A$ is made from momentum-squeezed modes by CZ gates
# ($p_i \to p_i + A_{ij}x_j$). Its nullifiers $\delta_i = p_i - \sum_j A_{ij}x_j$ are the squeezed input quadratures,
# so $\mathrm{Var}(\delta_i) = \tfrac12 e^{-2r}$ for **every** graph, below the vacuum level $\tfrac12$ for any
# $r > 0$. `cluster_state_synthesis` builds it on the PTC module's side and `gaussian_multimode.cluster_state` on the
# comb side (Menicucci et al. 2006). `cluster_from_squeezers` reports which nodes reach the nullifier squeezing of
# about 10 dB that is commonly quoted for fault-tolerant GKP-encoded CV computation. The paper's recipe that maps the
# modulation frequencies onto graph edges is not built in; the library provides the general CZ network.

# %%
from ultrafastq.gaussian_multimode import MultimodeGaussianState, cluster_state, squeezer_symplectic
from ultrafastq.photonic_time_crystal import cluster_from_squeezers, cluster_state_synthesis, nullifier_variances

A_line = np.diag(np.ones(3), 1) + np.diag(np.ones(3), -1)
r_c = 0.8
ptc_cluster = cluster_state_synthesis(A_line, r_c)
nv = nullifier_variances(ptc_cluster, A_line)
squeezed = MultimodeGaussianState.vacuum(4).apply_symplectic(squeezer_symplectic([r_c] * 4, [np.pi / 2] * 4))
comb_cluster = cluster_state(squeezed, A_line)
print(f"linear 4-node cluster, r = {r_c}: nullifier variances {nv['variances'].round(6)} (e^-2r/2 = "
      f"{0.5 * np.exp(-2 * r_c):.6f}); certified: {nv['cluster_certified']}")
print(f"same covariance from gaussian_multimode.cluster_state: {np.allclose(ptc_cluster.cov, comb_cluster['state'].cov)}")
print(f"single-node cuts entangled: E_N = {[round(ptc_cluster.log_negativity([k]), 3) for k in range(4)]}")

# %% [markdown]
# The `comb_graph` view draws the linear cluster that `cluster_state_synthesis` built, given its graph: the four
# modes joined by the graph's C_Z gates, and their nullifier variances, all at $\tfrac12 e^{-2r} = 0.101$, below the
# vacuum's $\tfrac12$.

# %%
viz.mechanism(ptc_cluster, "comb_graph", adjacency=A_line)

# %% [markdown]
# The same law on a square $3\times3$ cluster, over the input squeezing, against the 10 dB threshold:

# %%
rs = np.linspace(0.0, 1.5, 16)
square = [cluster_from_squeezers(9, r, geometry="square") for r in rs]
fig, ax = plt.subplots()
ax.semilogy(rs, [c["nullifier_variances"].max() for c in square], "o", label="square 3x3 cluster, largest nullifier")
ax.semilogy(rs, 0.5 * np.exp(-2 * rs), "k:", label=r"$\frac{1}{2}e^{-2r}$")
ax.axhline(0.5, color="gray", ls="--", lw=0.8, label="vacuum")
ax.axhline(square[0]["gkp_threshold_variance"], color="C3", ls="--", lw=0.8, label="10 dB threshold")
ax.set(xlabel="input squeezing r", ylabel="nullifier variance", title="CV cluster states")
ax.legend(fontsize=8)
fig.tight_layout()
for r in (1.0, 1.2):
    c = cluster_from_squeezers(9, r, geometry="square")
    print(f"r = {r}: {c['squeezing_db']:.1f} dB of squeezing, fraction of nodes below the 10 dB threshold: "
          f"{c['fraction_below_gkp_threshold']:.0%}")

# %% [markdown]
# ## Checks
#
# The three gap computations agree at the centre and vanish outside the gap; the photon spectrum peaks at
# $\sinh^2(\kappa T)$ and follows the exact evolution of the mode inside, at and outside the gap; the monodromy pair
# equals the Bogoliubov twin beam in entanglement and photon number, with $E_N = 2r/\ln 2$ and the Duan-Simon
# criterion violated; the lossless Lyapunov evolution is pure with the Floquet squeezing, loss lowers it, the
# threshold is the root of the net growth rate, with growth below it and saturation above; and the nullifiers follow
# $\tfrac12e^{-2r}$ exactly in both cluster constructions.

# %%
assert abs(g_mathieu[i0] / band["growth"][100] - 1) < 2e-3 and abs(general["growth_rate"][i0] / band["growth"][100] - 1) < 2e-3
assert abs(g_mathieu[-1]) < 1e-9 and abs(general["growth_rate"][-1]) < 1e-9 and band["growth"][-1] == 0.0
assert abs(va["n_photons"].max() / va["n_max"] - 1) < 1e-12
assert np.allclose(n_closed_weak, n_exact_weak, rtol=0.01) and n_exact_weak[[1, 5]].min() > 2.0
assert np.allclose(n_closed[1:6], n_exact[1:6], rtol=0.03) and n_exact[0] > n_exact[-1]
for mono, twin in pairs:
    assert abs(mono["log_negativity"] - twin.log_negativity([0])) < 1e-6
    assert np.allclose(mono["state"].mean_photon_numbers(), twin.mean_photon_numbers(), rtol=1e-6)
    assert abs(mono["r_eff"] - mono["r_floquet"]) < 1e-3 and mono["symplectic_eigenvalues"].min() > 0.5 - 1e-6
assert np.allclose(es["log_negativity"], es["log_negativity_exact"], atol=1e-9)
assert all(d["violated"] for d in es["duan_simon"])
r_ideal = ideal["squeezing_db"] / (20 * np.log10(np.e))
assert abs(ideal["purity"] - 1) < 1e-4 and abs(r_ideal / (0.05 * n_periods * T_mod) - 1) < 0.01
assert all(row[1]["photons"] < ideal["photons"] and row[1]["purity"] < 0.99 for row in lossy_rows)
assert all(abs(row[2]["photons"] / row[1]["photons"] - 1) < 0.05 for row in lossy_rows)
assert abs(thr["growth_at_threshold"]) < 1e-9 and 0 < thr["threshold_loss"] - thr["lossless_growth"] < 5e-4
assert side_rows[0][0] < thr["threshold_loss"] < side_rows[1][0]
assert side_rows[0][1][2] > 3 * side_rows[0][1][1] and abs(side_rows[1][1][2] / side_rows[1][1][1] - 1) < 0.02
assert np.allclose(nv["variances"], 0.5 * np.exp(-2 * r_c), rtol=1e-9) and nv["cluster_certified"]
assert np.allclose(ptc_cluster.cov, comb_cluster["state"].cov, atol=1e-12)
assert all(np.allclose(c["nullifier_variances"], 0.5 * np.exp(-2 * r), rtol=1e-9) for c, r in zip(square, rs))
assert cluster_from_squeezers(9, 1.0)["fraction_below_gkp_threshold"] == 0.0
assert cluster_from_squeezers(9, 1.2)["fraction_below_gkp_threshold"] == 1.0
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A time-periodic index opens a momentum gap at $\omega_k = \Omega/2$ with growth $\sqrt{\kappa^2 - \Delta^2}$; the
#   exact monodromy confirms the closed form at small modulation, and a general engine handles any $\varepsilon(t)$
#   (pass the permittivity, $n^2$).
# - Inside the gap the vacuum is amplified into twin-beam BSV: the same Bogoliubov physics as parametric
#   down-conversion, confirmed independently from the monodromy. Each pair is a detuned parametric amplifier, with
#   $(\kappa/g)^2\sinh^2(gT)$ photons inside the gap and a bounded oscillation outside.
# - Loss mixes the pairs, and the mode stops growing when the damping rate reaches the growth rate.
# - Squeezed modes and CZ gates make CV cluster states whose nullifiers follow $\tfrac12 e^{-2r}$ on any graph;
#   about 10 dB of squeezing is needed for the commonly quoted fault-tolerance threshold.
# - Twin beams on other carriers, atoms included: [1.11](11_twin_beams_and_matter_waves.ipynb).
