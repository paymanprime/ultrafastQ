# %% [markdown]
# The Schmidt picture of [1.2](02_schmidt_modes_and_gain_narrowing.ipynb) keeps the mode *shapes* of the low-gain
# joint spectral amplitude (JSA) and lets only their gains grow. That is exact when the JSA is the same at every depth
# $z$ of the crystal. In a real crystal the phase mismatch $\Delta k$ makes the local amplitude
# $F(\omega_s, \omega_i; z) \propto e^{i\Delta k z}$ change along the crystal; the generators at different depths do
# not commute, the evolution is time ordered (here: $z$ ordered), and at high gain the Schmidt modes reshape and
# their number falls faster than the fixed-shape picture predicts (Sharapova et al., Phys. Rev. Research 2, 013371
# (2020)). This notebook runs the library's solvers on a crystal with group-velocity mismatch between signal and idler
# (a type-II source, for example) and measures how far the high-gain source departs from the fixed-shape picture.
#
# **You will learn**
# - the scale of the gain of a $z$-dependent JSA, which does not depend on the numerical frequency window, and a
#   spectral width that the sinc tails of the phase matching do not spoil;
# - the gain-dependent modes: reshaping of the dominant mode and the fall of the mode number;
# - time ordering: the Magnus series, its linear growth with gain, and what neglecting it does to the photon number;
# - the gain-induced group delay of the amplified modes (Thekkadath et al., Phys. Rev. Lett. 133, 203601 (2024));
# - why the Bloch-Messiah decomposition of a twin-beam source is degenerate in pairs (Horoshko et al., Phys. Rev. A
#   100, 013837 (2019)).
#
# Library modules used: `ultrafastq.bsv_source`, `ultrafastq.gaussian_multimode`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.drivers import CoherentDriver
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The crystal of this notebook as a setup: a pump drives a $\chi^{(2)}$ crystal whose joint amplitude changes along
# its length (walk-off `gvm = 3`, pump width 1, 30 steps), an element the library models with the function
# `gain_dependent_modes` rather than a class, so the drawing names it. The PDC card of notebook 1.2 would print the
# fixed-shape Schmidt number that this notebook tests.

# %%
xtal = viz.modelled("χ(2) crystal", by="ultrafastq.bsv_source.gain_dependent_modes", glyph="thick_crystal",
                    takes=("driver",), gives=("quantum",), gvm=3.0, pump_width=1.0, n_z=30)
viz.setup(CoherentDriver(name="pump"), xtal)

# %% [markdown]
# ## 1. A phase-mismatched crystal and the scale of the gain
#
# `gaussian_jsa(omega, pump_width, gvm)` is a Gaussian pump in $\omega_s + \omega_i$ times the phase
# $e^{i\Delta k z}$ with $\Delta k = \mathrm{gvm}\,(\omega_s - \omega_i)$, over a crystal of unit length; `gvm = 3`
# is the walk-off time between signal and idler in units of the inverse pump bandwidth. At each depth the amplitude is a
# ridge along the whole anti-diagonal; averaged over the crystal it becomes the familiar
# $\mathrm{sinc}[\mathrm{gvm}(\omega_s - \omega_i)/2]$ phase matching, whose slowly decaying tails need a wide window.
#
# The solvers take the `gain` $G$ on a physical scale: the coupling is set so that the crystal-integrated generator
# $\Gamma\int F\,dz$ has leading singular value $G$, i.e. $G$ is the squeezing parameter of the dominant Schmidt mode
# of the first-order (time-ordering-neglected) solution, and its low-gain limit with ordering. That does not depend on
# the numerical frequency window. The alternative, `gain_normalization="local"`, normalizes the coupling to the local
# amplitude $F(z=0)$, whose norm grows with the window because the pump ridge fills the whole anti-diagonal, so the
# same `gain` means a weaker crystal on a wider grid. The table runs both on three windows.

# %%
from ultrafastq.bsv_source import gain_dependent_modes, gaussian_jsa

N_Z = 30
print(f"{'window':>8s} {'points':>6s} | {'G = 1.5:  r_0':>14s} {'photons':>9s} | {'local, gain = 5:  r_0':>22s} "
      f"{'photons':>9s} | {'low-gain width: 68 %':>21s} {'RMS':>6s}")
window_rows = []
for half, npts in ((4.0, 41), (6.0, 61), (8.0, 81)):
    Fw = gaussian_jsa(np.linspace(-half, half, npts), pump_width=1.0, gvm=3.0)
    a = gain_dependent_modes(Fw, 1.5, n_z=N_Z, stride=N_Z)
    b = gain_dependent_modes(Fw, 5.0, n_z=N_Z, stride=N_Z, gain_normalization="local")
    window_rows.append((a["r_k"][-1].max(), a["photons"], b["photons"], a["marginal_width_lowgain"],
                        a["marginal_width_rms_lowgain"]))
    print(f"{'+-' + str(half):>8s} {npts:6d} | {a['r_k'][-1].max():14.4f} {a['photons']:9.3f} | "
          f"{b['r_k'][-1].max():22.4f} {b['photons']:9.3f} | {a['marginal_width_lowgain']:21.4f} "
          f"{a['marginal_width_rms_lowgain']:6.4f}")

om = np.linspace(-6, 6, 61)
dw = om[1] - om[0]
F = gaussian_jsa(om, pump_width=1.0, gvm=3.0)
F_bar = sum(F((k + 0.5) / N_Z) for k in range(N_Z)) / N_Z
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
for ax, A, title in ((axes[0], np.abs(F(0.0)), "local |F(z)| (any depth)"),
                     (axes[1], np.abs(F_bar), r"crystal average $|\bar F|$")):
    ax.imshow(A, origin="lower", extent=(om[0], om[-1], om[0], om[-1]), cmap="magma")
    ax.set(xlabel=r"$\omega_i$ (units of $\sigma_p$)", ylabel=r"$\omega_s$", title=title)
    ax.grid(False)
fig.tight_layout()

# %% [markdown]
# From here on the window is $\pm 6$ with 61 points: at a given $G$ the leading squeezing agrees with the $\pm 8$ window
# to four digits and the photon number to 0.2 %, while with the local normalization the photon number falls by a
# factor of 3.4 and then 1.9 from one window to the next. The solver's `marginal_width` and `broadening` are likewise
# defined for this spectrum: the width is the half-width of the central 68 % of the spectral marginal ($\sigma$ for a
# Gaussian), which the slowly decaying $\mathrm{sinc}^2$ tails barely move (by 1 % from the $\pm 6$ to the $\pm 8$
# window). The RMS width, returned as `marginal_width_rms`, is not defined for a $\mathrm{sinc}^2$ spectrum (its second
# moment diverges): it grows by 13 % between the same windows.
#
# ## 2. Gain-dependent modes
#
# `gain_dependent_modes` integrates the coupled-mode equations $da/dz = \Gamma F(z)\,b^\dagger$,
# $db^\dagger/dz = \Gamma F(z)^\dagger a$ as a $z$-ordered product of exact steps and re-diagonalizes the transfer
# matrix: the singular values of its $a \leftarrow b^\dagger$ block are $\sinh r_k$ and its singular vectors are the
# Schmidt modes at that gain. The fixed-shape solution keeps the low-gain modes of $\bar F$ and sets
# $r_k = G\sqrt{\lambda_k/\lambda_0}$ (the solver returns it as `r_k_fixed_shape`); it includes gain narrowing. The
# overlap $|\langle\psi_0^{\rm low}|\psi_0(G)\rangle|^2$ of the dominant mode with its low-gain shape measures the
# reshaping. `fixed_shape_error` turns both into a verdict: the fixed-shape picture is valid when the overlap exceeds
# 0.99 and the mode number is within 5 % of the fixed-shape one at the same gain.

# %%
from ultrafastq.bsv_source import double_gaussian_jsa, fixed_shape_error

G_values = np.array([0.05, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
rows = []
for G in G_values:
    out = gain_dependent_modes(F, G, n_z=N_Z, stride=N_Z)
    n_fixed = np.sinh(out["r_k_fixed_shape"]) ** 2
    verdict = fixed_shape_error(F, G, n_z=N_Z, stride=N_Z)
    rows.append({"G": G, "M": out["mode_number"][-1], "M_fixed": n_fixed.sum() ** 2 / np.sum(n_fixed**2),
                 "overlap": out["mode_shape_overlap"][0], "photons": out["photons"], "photons_fixed": n_fixed.sum(),
                 "r0": out["r_k"][-1].max(), "residual": out["bogoliubov_residual"], "broadening": out["broadening"],
                 "valid": verdict["fixed_shape_valid"], "out": out})
print(f"low-gain Schmidt number of this crystal K = {rows[0]['out']['mode_number_lowgain']:.4f}")
print(f"{'G':>5s} {'M solver':>9s} {'M fixed':>8s} {'overlap':>8s} {'r_0':>7s} {'photons':>9s} "
      f"{'fixed-shape photons':>20s} {'broadening':>10s} {'fixed shape valid':>18s} {'U U+ - V V+ - 1':>16s}")
for row in rows:
    print(f"{row['G']:5.2f} {row['M']:9.4f} {row['M_fixed']:8.4f} {row['overlap']:8.4f} {row['r0']:7.4f} "
          f"{row['photons']:9.3f} {row['photons_fixed']:20.3f} {row['broadening']:10.4f} {str(row['valid']):>18s} "
          f"{row['residual']:16.1e}")
F_dg = double_gaussian_jsa(om, 1.0, 0.25)
dg_valid = [fixed_shape_error(F_dg, G, n_z=4)["fixed_shape_valid"] for G in (0.5, 1.0, 2.0)]
print(f"the z-independent double-Gaussian source of 1.2: fixed shape valid at G = 0.5, 1, 2: {dg_valid}")

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
axes[0].plot(G_values, [r["M"] for r in rows], "o-", label="gain-dependent modes")
axes[0].plot(G_values, [r["M_fixed"] for r in rows], "s--", mfc="none", label="fixed-shape solution")
axes[0].plot(G_values, [r["overlap"] for r in rows], "^-", color="C3", label="dominant-mode overlap")
axes[0].set(xlabel="G (squeezing of the dominant mode, first order)", ylabel="mode number / overlap")
axes[0].legend(fontsize=8)
for row in (rows[0], rows[-1]):
    psi0 = row["out"]["modes"][-1][:, 0]
    axes[1].plot(om, np.abs(psi0) ** 2 / dw, label=f"G = {row['G']}")
axes[1].set(xlabel=r"$\omega_s$ (units of $\sigma_p$)", ylabel=r"$|\psi_0(\omega)|^2$", title="dominant signal mode",
            xlim=(-4, 4))
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The source at $G = 2$ along its length, as `viz.draw` shows a `ModeSpectrum`: a thin slice phase-matches broadly
# and holds 3.5 modes, and as the gain builds the mode number falls below the low-gain $K$ of the whole crystal to
# about 1; the marginal width ends 11 % above its low-gain value. The badge checks the solver's Bogoliubov residual.

# %%
from ultrafastq.results import ModeSpectrum

along = ModeSpectrum.from_gain_dependent(gain_dependent_modes(F, 2.0, n_z=N_Z, stride=1))
viz.draw(along)

# %% [markdown]
# For contrast, the $z$-independent double-Gaussian source of notebook 1.2 on this grid ($\pm 6$, 61 points) at
# $G = 2$: its mode shapes are the same at every gain, so only their weights narrow.

# %%
viz.mechanism(name="schmidt_modes", gain=2.0, pump_sigma=1.0, phasematch_sigma=0.25, omega_max=6.0, n_grid=61,
              n_z=4)

# %% [markdown]
# At $G = 0.25$ the solver and the fixed-shape picture agree to 1 %. From $G \approx 0.5$ the mode number falls below
# the fixed-shape prediction and the photon number exceeds it; above $G \approx 1$ the dominant mode also reshapes
# (overlap 0.74 at $G = 2$, where the source holds five times the fixed-shape photon number): the $z$-ordered
# amplification concentrates the gain in fewer, reshaped modes. `fixed_shape_error` gives the verdict of the last
# column but one: valid up to $G = 0.5$, where the mode number is 3 % below the fixed-shape one, invalid from
# $G = 0.75$ (6 % below), and from $G = 1$ on the overlap fails too. For the $z$-independent double-Gaussian source of
# [1.2](02_schmidt_modes_and_gain_narrowing.ipynb) it stays valid at every gain, since there the fixed-shape picture is
# exact. The width of the marginal (`broadening`) first narrows, as it does for a fixed-shape source, to 0.92 of its
# low-gain value near $G = 1.25$, and then broadens as the modes reshape: at $G = 2$ the spectrum is 11 % wider than at
# low gain. A fixed-shape source can only narrow; the broadening needs the $z$-dependent phase mismatch (Sharapova
# et al. 2020). A source designed at low gain and run above $G \approx 0.5$ therefore needs the gain-dependent solver.
#
# ## 3. Time ordering and the Magnus series
#
# The exact transfer matrix is the $z$-ordered exponential $T = \mathcal{T}\exp\int_0^L A(z)\,dz$. Its Magnus
# expansion $T = \exp(\Omega_1 + \Omega_2 + \dots)$ starts with $\Omega_1 = \int A\,dz$, the solution that neglects
# time ordering, and $\Omega_2 = \tfrac12\int dz_1\int^{z_1} dz_2\,[A(z_1), A(z_2)]$, which vanishes when the
# generators commute. Since $\Omega_1 \propto \Gamma$ and $\Omega_2 \propto \Gamma^2$, the ratio
# $\|\Omega_2\|/\|\Omega_1\|$ grows linearly with gain; `magnus_correction` returns it with a 10 % criterion
# (`ordering_negligible`), and `time_ordering_report` compares the ordered solution with $e^{\Omega_1}$ and
# $e^{\Omega_1 + \Omega_2}$.

# %%
from ultrafastq.bsv_source import magnus_correction, time_ordering_report

G_magnus = np.array([0.1, 0.25, 0.5, 1.0, 1.5, 2.0])
magnus = [magnus_correction(F, G, n_z=N_Z) for G in G_magnus]
ratios = np.array([m["magnus_ratio"] for m in magnus])
print("Magnus ratio / G:", (ratios / G_magnus).round(8), "  negligible:", [m["ordering_negligible"] for m in magnus])
reports = {G: time_ordering_report(F, G, n_z=N_Z) for G in (0.25, 1.0)}
for G, rep in reports.items():
    print(f"G = {G}: ratio {rep['magnus_ratio']:.3f}; transfer-matrix error of exp(O1) {rep['error_first_order']:.2e}, "
          f"of exp(O1 + O2) {rep['error_magnus2']:.2e}; photons unordered / ordered = {rep['photon_ratio']:.4f}; "
          f"mode number ordered {rep['mode_number_time_ordered']:.4f}, unordered {rep['mode_number_unordered']:.4f}")

# %% [markdown]
# The second Magnus term brings the single exponential an order of magnitude closer to the ordered solution at
# $G = 0.25$ and a factor 3 closer at $G = 1$, where the ratio already exceeds 0.4 and the series converges slowly.
# Neglecting time ordering underestimates the photon number by 21 % at $G = 1$.
#
# ## 4. The gain-induced group delay
#
# Time ordering also leaves a spectral phase on the amplified modes: their group delay
# $\langle -\partial_\omega \arg\psi\rangle$ moves with the parametric gain (Thekkadath et al. 2024).
# `gain_induced_group_delay` refers the delay of the leading modes to the low-gain modes of the same crystal, so the
# trivial propagation phase cancels; with `time_ordering=False` (the $e^{\Omega_1}$ solution) the shift vanishes.
# The delay is in the time unit of the JSA, the inverse pump bandwidth (the signal-idler walk-off is 3 units).

# %%
from ultrafastq.bsv_source import gain_induced_group_delay

G_delay = np.array([0.25, 0.5, 1.0, 1.5, 2.0])
delays = np.array([gain_induced_group_delay(F, G, n_z=N_Z)["dominant_delay"] for G in G_delay])
delay_unordered = gain_induced_group_delay(F, 2.0, n_z=N_Z, time_ordering=False)["dominant_delay"]
print("group delay of the dominant mode:", "  ".join(f"G = {G}: {d:+.4f}" for G, d in zip(G_delay, delays)))
print(f"same at G = 2 without time ordering: {delay_unordered:.1e}")

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
axes[0].plot(G_magnus, ratios, "o-")
axes[0].plot(G_magnus, G_magnus * ratios[0] / G_magnus[0], "k:", label="linear in G")
axes[0].axhline(0.1, color="C3", ls="--", lw=0.8, label="10 % criterion")
axes[0].set(xlabel="G", ylabel=r"$\|\Omega_2\| / \|\Omega_1\|$", title="Magnus ratio")
axes[0].legend(fontsize=8)
axes[1].plot(G_delay, np.abs(delays), "o-", label="time ordered")
axes[1].plot([2.0], [abs(delay_unordered)], "s", color="C3", label=r"$e^{\Omega_1}$ (no ordering)")
axes[1].set(xlabel="G", ylabel=r"|group delay| (units of $1/\sigma_p$)", title="gain-induced delay, dominant mode")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. Twin beams are degenerate in pairs
#
# The symplectic (Bloch-Messiah) decomposition of the same source returns every squeezing parameter **twice**: a
# two-mode squeezer of strength $r$ is equivalent to two single-mode squeezers of strength $r$ acting on the
# combinations $(a \pm b)/\sqrt2$. Inside each degenerate pair the supermodes are fixed only up to a rotation, so a
# further physical requirement is needed to pick a basis; the library takes localization in the signal or the idler
# arm. `twin_beam_degeneracy_report` runs the symplectic solver (`high_gain_pdc`) and the transfer solver on one
# source and compares them. A coarser grid suffices for this structural check.

# %%
from ultrafastq.bsv_source import twin_beam_degeneracy_report

F_coarse = gaussian_jsa(np.linspace(-6, 6, 25), pump_width=1.0, gvm=3.0)
deg = twin_beam_degeneracy_report(F_coarse, 1.5, n_z=20)
print("multiplicities of the leading squeezing eigenvalues:", deg["multiplicities"][:6])
print(f"pairwise degenerate: {deg['pairwise_degenerate']};  unique basis without a further condition: "
      f"{deg['basis_unique']}")
print("squeezing parameters, transfer solver:", deg["r_schmidt"][:3].round(6))
print("squeezing parameters, symplectic     :", deg["r_symplectic"][:6].round(6))
print(f"max deviation {deg['schmidt_vs_symplectic_max_deviation']:.1e};  signal-arm weight of the resolved "
      f"supermodes {np.abs(deg['arm_weights'][:6]).round(3)} -> arm localized: {deg['arm_localized']}")

# %% [markdown]
# ## Checks
#
# At a fixed physical gain the results do not depend on the window, while with the local normalization they do; the
# 68 % width barely moves with the window and the RMS width grows; the Bogoliubov identity holds to round-off; the
# solver reduces to the fixed-shape picture at low gain and departs from it at high gain (reshaping, a smaller mode
# number, more photons, a marginal that narrows and then broadens), `fixed_shape_error` says so and accepts the
# $z$-independent source at every gain; the Magnus ratio is linear in the gain and the second Magnus term improves on
# the first;
# the group delay grows with gain and vanishes without time ordering; and the symplectic spectrum is pairwise
# degenerate and equals the Schmidt spectrum.

# %%
(r0_6, ph_6, local_6, w68_6, wrms_6), (r0_8, ph_8, local_8, w68_8, wrms_8) = window_rows[1], window_rows[2]
assert abs(r0_6 / r0_8 - 1) < 1e-4 and abs(ph_6 / ph_8 - 1) < 3e-3
assert window_rows[0][2] > 3 * local_6 and local_6 > 1.8 * local_8
assert abs(w68_6 / w68_8 - 1) < 0.02 and wrms_8 > 1.1 * wrms_6
assert all(row["residual"] < 1e-10 for row in rows)
low_row, hi_row = rows[0], rows[-1]
assert abs(low_row["M"] / low_row["M_fixed"] - 1) < 1e-3 and low_row["overlap"] > 0.9999
assert abs(low_row["r0"] / low_row["G"] - 1) < 1e-3 and abs(rows[1]["M"] / rows[1]["M_fixed"] - 1) < 0.01
assert hi_row["overlap"] < 0.8 and hi_row["M"] < hi_row["M_fixed"] and hi_row["photons"] > 2 * hi_row["photons_fixed"]
assert all(row["valid"] for row in rows[:3]) and not any(row["valid"] for row in rows[3:]) and all(dg_valid)
widths = np.array([row["broadening"] for row in rows])
assert widths.min() < 0.95 and widths[-1] > 1.05 and 0 < np.argmin(widths) < len(widths) - 1
assert np.allclose(ratios / G_magnus, ratios[0] / G_magnus[0], rtol=1e-8) and ratios[-1] > 0.1
assert all(rep["error_magnus2"] < rep["error_first_order"] for rep in reports.values())
assert abs(reports[0.25]["photon_ratio"] - 1) < 0.02 and reports[1.0]["photon_ratio"] < 0.85
assert np.all(np.diff(np.abs(delays)) > 0) and abs(delay_unordered) < 1e-9
assert deg["pairwise_degenerate"] and all(m == 2 for m in deg["multiplicities"][:4])
assert deg["schmidt_vs_symplectic_max_deviation"] < 1e-9 and deg["arm_localized"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - When the phase mismatch makes the local JSA depend on the depth in the crystal, the high-gain Schmidt modes
#   reshape, their number falls faster than the fixed-shape picture predicts, and the spectrum broadens again after
#   narrowing; at $G \lesssim 0.25$ the two pictures agree.
# - The solvers take the gain as the squeezing of the dominant mode of the first-order solution, a scale that does not
#   depend on the numerical window, and measure the spectral width by the central 68 % of the marginal, which the sinc
#   tails barely move; `fixed_shape_error` says when the fixed-shape picture still holds (here up to $G \approx 0.5$).
# - Time ordering matters once the Magnus ratio exceeds about 0.1: it changes the photon number and the mode number,
#   and it gives the amplified modes a gain-dependent group delay.
# - A twin-beam source has a pairwise degenerate symplectic spectrum; the Schmidt (arm-localized) basis resolves it.
# - The mode number $M$ is what the intensity statistics see: $g^{(2)} = 1 + 1/M$ for one arm of a twin beam,
#   $1 + 2/M$ for a degenerate beam ([1.4](04_g2_conventions.ipynb)), and how unequal Schmidt weights enter a driver
#   is shown in [1.6](06_bsv_driver_phase_space.ipynb).
