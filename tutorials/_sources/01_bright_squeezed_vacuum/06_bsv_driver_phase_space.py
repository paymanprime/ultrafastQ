# %% [markdown]
# To drive a strong-field process with BSV, the library needs the light as an object a medium can use: a **driver**.
# Every driver of `ultrafastq.drivers` offers the same interface: the distribution of the shot's field amplitude (for the
# intensity ensemble), the photon-number distribution, a phase-space state on temporal modes with a carrier, and
# samplers of waveforms. Squeezed light makes the phase-space part subtle. Its Glauber-Sudarshan $P$ function is not a
# positive density, so it cannot be sampled; averages have to come from the Wigner or Husimi function, which add
# vacuum noise and need ordering corrections, or from the positive-$P$ representation, which doubles the phase space.
# This notebook goes through the driver kinds and the five representations of `drivers.sample_drive` for a BSV
# driver, and checks every route against exact moments.
#
# **You will learn**
# - the driver kinds and their intensity statistics;
# - the phase-space state of a BSV driver (`Driver.phase_space`): the normally ordered moments, the covariances of
#   $P$, $W$ and $Q$, and why the library refuses to sample $P$;
# - Wigner, Husimi and positive-$P$ draws, `normal_order_moment` with exact ordering corrections, and Gauss-Hermite
#   nodes that make the moments exact;
# - the gauge of the positive-$P$ representation, and how the library tells a heavy tail of the draws from a light one;
# - stochastic waveforms on temporal modes, single-mode and multimode, with unequal Schmidt weights;
# - a driver built from a source, with its fractional mode number.
#
# Library modules used: `ultrafastq.drivers`, `ultrafastq.phasespace`, `ultrafastq.bsv_source`, `ultrafastq.utils`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.units import AU_TIME_S
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
E0 = intensity_wcm2_to_E0_au(1e14)               # mean peak field of the drivers below (atomic units)
omega = wavelength_nm_to_omega_au(1600.0)
print(f"mean peak field E0 = {E0:.4f} a.u. (1e14 W/cm^2), carrier omega = {omega:.5f} a.u. (1600 nm)")

# %% [markdown]
# ## 1. The driver kinds
#
# The drivers differ in their intensity statistics. `amplitude_distribution(mean_E0)` is the law of the shot's peak
# field $E$ with $\langle E^2\rangle$ = `mean_E0**2`; its $\langle I^2\rangle/\langle I\rangle^2$ is the bright-limit
# $g^{(2)}$. `photon_distribution(nbar, n_max)` is the exact $P(n)$ where a driver defines one, with the $1/\bar n$
# term of [1.1](01_squeezed_vacuum_statistics.ipynb). A `BSVDriver(M)` holds $M$ equal degenerate modes
# (`statistics="degenerate"`, a gamma intensity law of shape $M/2$) or one arm of an $M$-mode twin beam
# (`statistics="twin_beam"`, shape $M$). The amplitude- and phase-squeezed drivers are bright displaced squeezed states
# (Even Tzur et al., Nat. Photon. 17, 501 (2023)), here with $r = 1$ on $\bar n = 100$ photons.

# %%
from ultrafastq.drivers import (AmplitudeSqueezedDriver, BSVDriver, CoherentDriver, PhaseSqueezedDriver,
                                ThermalDriver)
from ultrafastq.states import g2_from_pn

drivers = [CoherentDriver(), ThermalDriver(), BSVDriver(1), BSVDriver(4), BSVDriver(2, statistics="twin_beam"),
           AmplitudeSqueezedDriver(r=1.0, nbar=100.0), PhaseSqueezedDriver(r=1.0, nbar=100.0)]
print(f"{'driver':26s} {'<I>/I0':>7s} {'g2 of the intensity law':>24s} {'g2 of P(n), nbar = 10':>22s} "
      f"{'P function positive':>20s}")
zoo = {}
for d in drivers:
    E, P = d.amplitude_distribution(E0)
    m1, m2 = np.trapezoid(E**2 * P, E), np.trapezoid(E**4 * P, E)
    label = f"{type(d).__name__}" + (f"({d.n_modes}, {d.statistics})" if isinstance(d, BSVDriver) else "")
    g2_pn = g2_from_pn(d.photon_distribution(10.0, 3000)) if not d.name.endswith("squeezed") else float("nan")
    positive = d.phase_space(E0, omega, nbar=10.0).is_positive("P")
    zoo[label] = (m1 / E0**2, m2 / m1**2, g2_pn, positive)
    pn_text = f"{g2_pn:22.4f}" if np.isfinite(g2_pn) else f"{'(not defined)':>22s}"
    print(f"{label:26s} {m1 / E0**2:7.4f} {m2 / m1**2:24.4f} {pn_text} {str(positive):>20s}")

# %% [markdown]
# The driver this notebook samples as a card: `BSVDriver(1)`, one degenerate mode, its $g^{(2)} = 3$ computed from
# its own law and the inset of its intensity law against coherent light; its field, intensity and pulse are set when
# it runs (notebook 0.8 draws the other kinds).

# %%
viz.draw(BSVDriver(1))

# %% [markdown]
# The intensity law of `BSVDriver(4)` as the intensity-law view draws a driver's: the gamma law of shape $M/2 = 2$
# against the single mode's (dashed) and coherent light. The badge reads "caution": it is the bright limit, without
# the $1/\bar n$ term of the exact $P(n)$.

# %%
viz.mechanism(BSVDriver(4), "intensity_law")

# %% [markdown]
# The tabulated BSV and thermal laws reproduce the mean intensity to 1e-4 and the g2 of the law to 0.05 % (the tables
# end at twelve times the mean intensity); the next notebook integrates the gamma laws exactly with Gauss-Laguerre
# nodes. The squeezed-coherent drivers put Gaussian amplitude noise of variance $\sigma^2$ on top of the mean field, so
# their mean intensity is $E_0^2 + \sigma^2$: 1.9 % above $E_0^2$ for the anti-squeezed amplitude of the
# phase-squeezed driver.
#
# ## 2. A BSV driver in phase space
#
# `driver.phase_space(mean_E0, omega, nbar=...)` returns a `phasespace.GaussianState` over complex amplitudes
# $\alpha$ in photon units (so $\langle|\alpha|^2\rangle$ counts photons), fixed by the normally ordered moments
# $N = \langle a^\dagger a\rangle$ and $M_m = \langle a a\rangle$. For squeezed vacuum $N = \sinh^2 r$ and
# $M_m = \sinh r\cosh r$, anti-squeezed along the real axis $x = \mathrm{Re}\,\alpha$ (the cosine carrier). The state
# carries a `FieldMap`: the temporal envelope, the carrier frequency and the field per unit amplitude
# $\epsilon = E_0/(2\sqrt{\bar n})$, which turns any amplitude into a waveform. The real covariances of the three
# representations differ by the vacuum: $W = P + 1/4$ and $Q = P + 1/2$ per real component. For squeezed light the $P$
# covariance has a negative eigenvalue, so no positive $P$ density exists. A small photon number, $\bar n = 4$, keeps
# the vacuum terms visible here; physical BSV drivers use the default $\bar n = 10^{12}$.

# %%
nbar = 4.0
st = BSVDriver(1).phase_space(E0, omega, nbar=nbar)
r = np.arcsinh(np.sqrt(nbar))
fm = st.field_map
print(f"N = {st.N[0, 0].real:.4f} (sinh^2 r = {np.sinh(r) ** 2:.4f}),  Mm = {st.Mm[0, 0].real:.4f} "
      f"(sinh r cosh r = {np.sinh(r) * np.cosh(r):.4f})")
print(f"field map: omega = {fm.omega:.5f} a.u., pulse {fm.t_total * AU_TIME_S * 1e15:.1f} fs, "
      f"eps = {fm.eps[0]:.5f} a.u. per photon amplitude (E0 / 2 sqrt(nbar) = {E0 / (2 * np.sqrt(nbar)):.5f})")
for rep in ("P", "W", "Q"):
    ev = np.linalg.eigvalsh(st.cov_real(rep))
    print(f"covariance eigenvalues of {rep}: {ev.round(4)}   positive density: {st.is_positive(rep)}")

# %% [markdown]
# The driver's phase-space state at $\bar n = 4$ as a Wigner function: squeezed vacuum anti-squeezed along $x$, the
# real axis of the cosine carrier, against the vacuum's $1/e$ contour.

# %%
viz.mechanism(st)

# %% [markdown]
# The single-mode Gaussian state that quadrature measurements use, `gaussian_state(alpha)` with
# $\langle n\rangle = |\alpha|^2$, follows the statistics of the driver: the squeezed vacuum for a degenerate beam, and
# for one arm of a twin beam the thermal state with covariance $(\bar n + \tfrac12)\mathbb{1}$, the reduced state of a
# two-mode squeezed vacuum. Its photon-number variance gives the $g^{(2)}$ of the driver's $P(n)$: $3 + 1/\bar n$
# and 2.

# %%
gstates = {}
for stats in ("degenerate", "twin_beam"):
    gs = BSVDriver(1, statistics=stats).gaussian_state(np.sqrt(nbar))
    n_gs = gs.mean_photon_number
    var_n = 0.5 * np.trace(gs.cov @ gs.cov) - 0.25                 # zero-mean single-mode Gaussian state
    g2_pn_stats = g2_from_pn(BSVDriver(1, statistics=stats).photon_distribution(nbar, 400))
    gstates[stats] = (n_gs, gs.purity, 1 + (var_n - n_gs) / n_gs**2, g2_pn_stats)
    print(f"{stats:10s}: <n> = {n_gs:.4f}, purity {gs.purity:.4f}, covariance eigenvalues {np.linalg.eigvalsh(gs.cov).round(4)}, "
          f"g2 = {gstates[stats][2]:.4f} (P(n): {g2_pn_stats:.4f})")

# %% [markdown]
# ## 3. Five representations behind one sampler
#
# `sample_drive(state, representation, n, ...)` draws a driver or a state in `"P"`, `"wigner"`, `"husimi"`,
# `"positive-p"` or `"temporal-mode"`. Each representation reproduces one operator ordering: $P$ and positive-$P$ give
# normally ordered averages, $W$ symmetric and $Q$ antinormal ones. `normal_order_moment(samples, p, q)` returns
# $\langle a^{\dagger p}a^q\rangle$ from any of them, correcting $W$ and $Q$ exactly for their vacuum noise
# $\sigma = 1/2$ and $1$ per mode (Cahill and Glauber 1969):
# $\langle a^{\dagger p}a^q\rangle = \sum_j(-\sigma)^j j!\binom{p}{j}\binom{q}{j}\langle\alpha^{*p-j}\alpha^{q-j}\rangle$.
# Asking for the $P$ function of squeezed light is refused. The exact values are $\langle a^\dagger a\rangle = 4$ and
# $\langle a^{\dagger 2}a^2\rangle = 3\bar n^2 + \bar n = 52$.

# %%
from ultrafastq.drivers import estimate, normal_order_moment, sample_drive
from ultrafastq.drivers.sampling import ORDERINGS

try:
    sample_drive(BSVDriver(1), "P", 100, nbar=nbar)
except ValueError as exc:
    print("P refused:", exc)

draws = {}
print(f"\n{'representation':16s} {'ordering':>11s} {'<a+ a>':>16s} {'<a+2 a2>':>17s}   (20000 draws)")
for rep in ("wigner", "husimi", "positive-p"):
    s = sample_drive(BSVDriver(1), rep, 20000, rng=11, nbar=nbar)
    draws[rep] = s
    m1, m2 = normal_order_moment(s, 1, 1), normal_order_moment(s, 2, 2)
    print(f"{rep:16s} {ORDERINGS[rep]:>11s} {m1.value.real:8.3f} +- {m1.standard_error:5.3f} "
          f"{m2.value.real:8.2f} +- {m2.standard_error:5.2f}")
s_th = sample_drive(ThermalDriver(), "P", 20000, rng=11, nbar=nbar)
m2_th = normal_order_moment(s_th, 2, 2)
print(f"{'P (thermal light)':16s} {ORDERINGS['P']:>11s} {'':16s} {m2_th.value.real:8.2f} +- "
      f"{m2_th.standard_error:5.2f}   (exact 2 nbar^2 = 32)")

# %% [markdown]
# The three sets of draws as `viz.draw` shows a driver's samples, with the driver as their strip (`setup=`: the
# samples record their sampling design, not the driver): 3000 of each 20000 draws, the $1/e$ contour of their
# covariance, and their intensities with the weighted mean, whose value is the moment of each ordering
# ($\bar n + \frac12$, $\bar n + 1$, $\bar n$). The positive-$P$ draws are shown as their quadratures, and their
# intensities as $\mathrm{Re}\,\beta\alpha$, the normally ordered estimator, which is negative for some draws.
# Samples state no validity, so the badges read "?".

# %%
display(*(viz.draw(draws[rep], setup=BSVDriver(1)) for rep in ("wigner", "husimi", "positive-p")))

# %% [markdown]
# The Wigner estimate of $\langle a^{\dagger 2}a^2\rangle$ as a result, against its exact value 52 (dashed): the
# estimate with its standard error, and the effective sample size. The badge reads "?": the estimator states no
# validity of its own.

# %%
viz.draw(normal_order_moment(draws["wigner"], 2, 2), reference=3 * nbar**2 + nbar, reference_label="3 n̄² + n̄")

# %% [markdown]
# The Monte Carlo estimates agree with 4 and 52 within their standard errors. The Wigner and Husimi draws are positive
# densities only because they add vacuum noise to the $P$ function, whose squeezed variance is negative; the ordering
# correction removes that noise exactly. In the positive-$P$ draws the anti-squeezed quadrature $x$ is real and the
# squeezed quadrature $y$ is purely imaginary, the signature of a normally ordered variance below zero.
#
# **Exact nodes.** With `method="quadrature"` the draws are replaced by tensor Gauss-Hermite nodes, `n` per noise
# direction, exact for every moment of polynomial degree below $2n$. Six nodes per direction (36 points in all)
# reproduce $\langle a^{\dagger k}a^k\rangle$ for $k \le 3$ to round-off in all three representations
# ($\langle a^{\dagger 3}a^3\rangle = 15\bar n^3 + 9\bar n^2 = 1104$).

# %%
exact = {1: nbar, 2: 3 * nbar**2 + nbar, 3: 15 * nbar**3 + 9 * nbar**2}
quad = {}
for rep in ("wigner", "husimi", "positive-p"):
    s = sample_drive(BSVDriver(1), rep, 6, method="quadrature", nbar=nbar)
    quad[rep] = [normal_order_moment(s, k, k).value.real for k in (1, 2, 3)]
    print(f"{rep:12s} {s.n:3d} nodes: " + "  ".join(f"<a+{k} a{k}> = {v:.10f}" for k, v in zip((1, 2, 3), quad[rep])))

# %% [markdown]
# ## 4. The gauge of the positive-$P$ representation
#
# A positive-$P$ representation is not unique: any pair $(\alpha, \beta)$ whose correlations reproduce the normally
# ordered moments will do, and the choice (the gauge) sets the spread of the draws. The library's `"minimal"` gauge
# (the Takagi factor of the moment matrix) has the least spread; the `"canonical"` gauge of Drummond and Gardiner is
# built from the Husimi function. Both are exact on average; the smaller spread of the minimal gauge gives smaller
# errors for the same number of draws.

# %%
for gauge in ("minimal", "canonical"):
    s = sample_drive(BSVDriver(1), "positive-p", 20000, rng=12, nbar=nbar, gauge=gauge)
    m2 = normal_order_moment(s, 2, 2)
    print(f"{gauge:9s} gauge: noise dimensions {s.meta['noise_dimensions']},  mean |alpha|^2 = "
          f"{np.mean(np.abs(s.points) ** 2):.3f},  <a+2 a2> = {m2.value.real:.2f} +- {m2.standard_error:.2f}")

# %% [markdown]
# A positive-$P$ average is exact in expectation, but its per-draw values can have a heavy tail, and then the standard
# error means nothing. `phasespace.sample_verdict` reads the Hill tail index of the values, and only when the tail is a
# power law: the estimate from the top 0.5 % must agree with the one from the top 5 %. The values of
# $\langle a^{\dagger 2}a^2\rangle$ are polynomials of Gaussian draws, with every moment finite; their 5 % Hill estimate
# is below 2, but it rises deeper in the tail, so the tail is lighter than any power law and the verdict is "exact".
# A power law with tail index 0.31, the heavy-tailed BSV of [1.7](07_intensity_ensemble.ipynb), is "unreliable".

# %%
from ultrafastq.bsv_source import sample_pareto_photons
from ultrafastq.drivers import normal_order_values
from ultrafastq.phasespace import sample_verdict

s_pp = sample_drive(BSVDriver(1), "positive-p", 20000, rng=6, nbar=nbar)
verdicts = {"positive-P <a+2 a2> values": sample_verdict(normal_order_values(s_pp, 2, 2)),
            "power law, tail index 0.31": sample_verdict(sample_pareto_photons(1.31, 1.0, 1e14, 20000, np.random.default_rng(1)))}
for label, v in verdicts.items():
    print(f"{label:28s}: Hill index from the top 5 % {v['tail_index_hill']:.2f}, top 0.5 % {v['tail_index_deep']:.2f}; "
          f"power-law tail {v['power_law_tail']} -> {v['verdict']}")

# %% [markdown]
# ## 5. Stochastic waveforms on temporal modes
#
# The `"temporal-mode"` representation draws classical waveforms
# $E(t) = E_0\,\mathrm{Re}[\sum_k c_k u_k(t) e^{i\omega t}]$ on envelope-weighted orthonormal temporal modes $u_k$
# (`drivers.temporal_modes`; $u_0$ is the pulse envelope itself). For degenerate BSV the coefficients $c_k$ are real
# Gaussians, so the relative pulse energy $X = \sum_k c_k^2$ follows the gamma law of shape $M/2$. One mode gives a
# fixed pulse shape with a random amplitude and sign; several modes change the shape from shot to shot. These are the
# bright-limit (classical-order) draws that strong-field engines integrate shot by shot.

# %%
from ultrafastq.drivers import temporal_modes

t = np.linspace(0, fm.t_total, 1500)
t_fs = t * AU_TIME_S * 1e15
U = temporal_modes(fm.t_total, 4)(t)
gram = np.trapezoid(U[:, None, :] * U[None, :, :], t, axis=-1)
print("Gram matrix of the first four temporal modes (normalized to the envelope's):\n", (gram / gram[0, 0]).round(8))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
energies, sample_X = {}, {}
for ax, M in zip(axes, (1, 4)):
    s = sample_drive(BSVDriver(M), "temporal-mode", 4000, rng=20 + M, mean_E0=E0, omega=omega)
    energies[M], sample_X[M] = s.intensities, s
    W = s.waveforms(t)
    for j in range(3):
        ax.plot(t_fs, W[j] / E0, lw=0.8, label=f"shot {j + 1}: X = {s.intensities[j]:.2f}")
    ax.set(xlabel="t (fs)", title=f"BSVDriver({M}): {M} temporal mode" + ("s" if M > 1 else ""))
    ax.legend(fontsize=7, loc="upper right")
axes[0].set_ylabel(r"$E(t)/E_0$")
fig.tight_layout()
second = {}
for M, X in energies.items():
    second[M] = estimate(sample_X[M], X**2)
    print(f"M = {M}: <X> = {X.mean():.3f}, <X^2> = {second[M].value:.3f} +- {second[M].standard_error:.3f} "
          f"(gamma law of shape M/2: 1 and {1 + 2 / M:.3f})")

# %% [markdown]
# ## 6. Unequal Schmidt weights
#
# A real source does not have equal modes. `mode_weights` gives a BSV driver the Schmidt weights $w_k$ of a source,
# for example the occupations of `bsv_source.schmidt_spectrum`; the phase-space state then records the participation
# number $1/\sum_k w_k^2$, and the energy law becomes a weighted $\chi^2$ with $g^{(2)} = 1 + 2\sum_k w_k^2$
# (degenerate) or $1 + \sum_k w_k^2$ (one arm of a twin beam). With Gauss-Hermite nodes the moments are exact. Any
# multimode Gaussian state of the library also becomes a driver state on the same temporal modes through
# `drivers.phase_space.multimode_phase_space`.

# %%
from ultrafastq.bsv_source import bogoliubov_evolve, schmidt_spectrum
from ultrafastq.drivers.phase_space import multimode_phase_space

spec = schmidt_spectrum(1.0, pump_sigma=1.0, phasematch_sigma=0.25, n_modes=40)
w = spec["n_k"][:4] / spec["n_k"][:4].sum()
weighted = BSVDriver(4).phase_space(E0, omega, nbar=1e12, mode_weights=w)
print(f"Schmidt weights {w.round(4)};  participation number {weighted.meta['participation_number']:.4f}")
g2_weighted = {}
for stats, factor in (("degenerate", 2.0), ("twin_beam", 1.0)):
    s = sample_drive(BSVDriver(4, statistics=stats), "temporal-mode", 3, method="quadrature", mode_weights=w)
    X, wt = s.intensities, s.weights
    g2_weighted[stats] = (np.sum(wt * X**2) / np.sum(wt * X) ** 2, 1 + factor * np.sum(w**2))
    print(f"{stats:10s}: {s.n:5d} nodes, g2 = {g2_weighted[stats][0]:.10f}  (closed form {g2_weighted[stats][1]:.10f})")
source_state = bogoliubov_evolve(spec["r_k"][:4], kind="degenerate")
drv_state = multimode_phase_space(source_state, E0, omega)
print(f"multimode_phase_space: {drv_state.n_modes} modes, photons per mode {drv_state.nbar.round(4)} "
      f"(sinh^2 r_k = {(np.sinh(spec['r_k'][:4]) ** 2).round(4)})")

# %% [markdown]
# **A driver from a source.** `bsv_source.driver_from_source(F, G)` runs the gain-dependent solver of
# [1.3](03_gain_dependent_modes_and_time_ordering.ipynb) on a joint spectral amplitude and returns a `BSVDriver` with
# the source's effective mode number $K$, fractional in general, and its Schmidt weights. The intensity law then has
# $g^{(2)} = 1 + 2/K$, continuous in the gain; the table integrates the returned amplitude law on its grid, which
# reproduces it to 0.2 %. The waveform samplers use the Schmidt weights, since a field of $K$ temporal modes needs an
# integer number of modes; a bare `BSVDriver(1.5)` without weights is refused there.

# %%
from ultrafastq.bsv_source import driver_from_source, gaussian_jsa

F_src = gaussian_jsa(np.linspace(-6, 6, 61), pump_width=1.0, gvm=3.0)
src_rows = []
for G in (0.05, 0.5, 1.0, 1.5):
    d_src = driver_from_source(F_src, G, n_z=30)
    E, P = d_src.amplitude_distribution(E0)
    g2_src = np.trapezoid(E**4 * P, E) / np.trapezoid(E**2 * P, E) ** 2
    src_rows.append((d_src.n_modes, g2_src))
    print(f"G = {G:4.2f}: K = {d_src.n_modes:.4f}, g2 of the intensity law {g2_src:.4f} (1 + 2/K = {1 + 2 / d_src.n_modes:.4f}), "
          f"{d_src.schmidt_weights.size} Schmidt weights")
s_src = sample_drive(d_src, "temporal-mode", 4000, rng=30, mean_E0=E0, omega=omega)
X_src = s_src.intensities
g2_X = estimate(s_src, X_src**2)
print(f"temporal-mode draws of the G = 1.5 driver: {s_src.n_modes} modes, <X^2> = {g2_X.value:.3f} +- "
      f"{g2_X.standard_error:.3f} (1 + 2 sum w^2 = {1 + 2 * np.sum(d_src.schmidt_weights**2):.3f})")
try:
    sample_drive(BSVDriver(1.5), "temporal-mode", 10)
except ValueError as exc:
    print("BSVDriver(1.5) without weights, refused:", str(exc).split(":")[1].strip()[:70], "...")

# %% [markdown]
# ## Checks
#
# The drivers' intensity laws have the documented $g^{(2)}$ and only the classical states have a positive $P$
# function; the phase-space state holds $N = \sinh^2 r$ and $M_m = \sinh r\cosh r$; the single-mode Gaussian state is
# the squeezed vacuum (pure, $g^{(2)} = 3 + 1/\bar n$) or the thermal arm (purity $1/(2\bar n + 1)$, $g^{(2)} = 2$), as
# the photon law; the Monte Carlo moments agree with the exact ones within four standard errors and the quadrature
# nodes to round-off; the tail verdicts tell the light tail from the power law; the temporal modes are orthonormal and
# their energy law has $g^{(2)} = 1 + 2/M$; the weighted drivers reproduce the closed forms exactly; and the drivers
# from the source keep $g^{(2)} = 1 + 2/K$ for a fractional $K$, rising with the gain, with waveform draws that follow
# the Schmidt weights.

# %%
assert abs(zoo["CoherentDriver"][1] - 1) < 1e-3 and abs(zoo["ThermalDriver"][1] - 2) < 2e-3
assert all(abs(zoo[k][0] - 1) < 2e-4 for k in ("ThermalDriver", "BSVDriver(1, degenerate)", "BSVDriver(4, degenerate)",
                                               "BSVDriver(2, twin_beam)"))
assert abs(zoo["BSVDriver(1, degenerate)"][1] - 3) < 1e-3 and abs(zoo["BSVDriver(4, degenerate)"][1] - 1.5) < 1e-3
assert abs(zoo["BSVDriver(2, twin_beam)"][1] - 1.5) < 1e-3 and abs(zoo["BSVDriver(1, degenerate)"][2] - 3.1) < 1e-9
assert [v[3] for v in zoo.values()] == [True, True, False, False, True, False, False]
assert abs(st.N[0, 0] - np.sinh(r) ** 2) < 1e-12 and abs(st.Mm[0, 0] - np.sinh(r) * np.cosh(r)) < 1e-12
assert not st.is_positive("P") and np.linalg.eigvalsh(st.cov_real("P")).min() < 0
for rep, s in draws.items():
    m1, m2 = normal_order_moment(s, 1, 1), normal_order_moment(s, 2, 2)
    assert abs(m1.value - exact[1]) < 4 * m1.standard_error and abs(m2.value - exact[2]) < 4 * m2.standard_error
assert abs(m2_th.value - 32) < 4 * m2_th.standard_error
for vals in quad.values():
    assert np.allclose(vals, [exact[1], exact[2], exact[3]], rtol=1e-10)
assert np.allclose(gram / gram[0, 0], np.eye(4), atol=1e-6)
for M, X in energies.items():
    assert abs(X.mean() - 1) < 0.05 and abs(second[M].value - (1 + 2 / M)) < 4 * second[M].standard_error
for g2_q, g2_cf in g2_weighted.values():
    assert abs(g2_q - g2_cf) < 1e-10
assert np.allclose(drv_state.nbar, np.sinh(spec["r_k"][:4]) ** 2, rtol=1e-10)
assert abs(gstates["degenerate"][2] - (3 + 1 / nbar)) < 1e-9 and abs(gstates["degenerate"][1] - 1) < 1e-9
assert abs(gstates["twin_beam"][2] - 2) < 1e-9 and abs(gstates["twin_beam"][1] - 1 / (2 * nbar + 1)) < 1e-9
assert all(abs(g[2] - g[3]) < 1e-3 for g in gstates.values())
v_pp, v_pl = verdicts.values()
assert v_pp["verdict"] == "exact" and not v_pp["power_law_tail"] and v_pp["tail_index_hill"] < 2 < v_pp["tail_index_deep"]
assert v_pl["verdict"] == "unreliable" and v_pl["power_law_tail"] and abs(v_pl["tail_index"] - 0.31) < 0.05
for K_src, g2_src in src_rows:
    assert 1 < K_src < 2 and abs(g2_src / (1 + 2 / K_src) - 1) < 5e-3
assert np.all(np.diff([g for _, g in src_rows]) > 0)
assert abs(g2_X.value - (1 + 2 * np.sum(d_src.schmidt_weights**2))) < 4 * g2_X.standard_error
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Every driver has the same interface; a `BSVDriver(M)` carries the gamma intensity law of $M$ degenerate modes or
#   of one arm of an $M$-mode twin beam, its exact $P(n)$ and the matching single-mode Gaussian state. $M$ may be
#   fractional, as for a driver built from a source by `driver_from_source`.
# - Squeezed light has no positive $P$ function: the library samples it in the Wigner, Husimi or positive-$P$
#   representation and corrects the ordering exactly; Gauss-Hermite nodes give exact moments, and `sample_verdict`
#   flags a heavy tail of the draws only when it is a power law.
# - The temporal-mode representation turns a BSV driver into stochastic classical waveforms with the source's mode
#   content, including unequal Schmidt weights.
# - How the intensity ensemble is integrated, and what its tails demand: [1.7](07_intensity_ensemble.ipynb). BSV
#   driving high-harmonic generation: [2.1 HHG with classical and quantum drivers](../02_quantum_hhg/01_quantum_driven_spectra.ipynb); ionization:
#   [6.7 Ionization by quantum light](../06_strong_field_quantum_optics/07_ionization_by_quantum_light.ipynb). The driver
#   interface in general: [0.8 Drivers, media and experiments](../00_fundamentals/08_drivers_media_experiments.ipynb).
