# %% [markdown]
# Let an electron cross two optical near fields one after the other. Each interaction is a PINEM operator $U(g)$ on the
# electron's energy ladder (notebook 8.1), and when nothing happens in between the two compose additively,
#
# $$U(g_2 e^{i\varphi})\,U(g_1) = U(g_1 + g_2 e^{i\varphi}),$$
#
# where $\varphi$ is the relative optical phase of the two fields. Equal couplings add at $\varphi = 0$ and cancel at
# $\varphi = \pi$: the second field then undoes the first and returns the electron to its initial energy. Scanning
# $\varphi$ gives Ramsey fringes of the zero-loss line,
#
# $$P_0(\varphi) = J_0^2\big(4|g|\,|\cos(\varphi/2)|\big).$$
#
# Echternkamp, Feist, Schäfer and Ropers demonstrated this constructive and destructive quantum interference with two
# near fields of one nanostructure whose relative phase is set by the light's polarization (Nat. Phys. 12, 1000 (2016)).
# The module `dynamics.free_electron_ramsey` implements the sequence and the two ways it loses contrast.
#
# **You will learn**
# - the composition law of sequential interactions and the Ramsey fringes it makes;
# - how fluctuations of the relative phase wash the fringes out, and how stable that phase has to be;
# - how free drift between the fields breaks the additivity, and the Talbot revival that restores it;
# - why two levels of the energy ladder make a leaky qubit.
#
# Library modules used: `ultrafastq.dynamics` (`free_electron_ramsey`, `electron_tomography`), `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv
import ultrafastq as uq
from ultrafastq import provenance
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.dynamics import (fringe_closed_form, fringe_visibility, jittered_fringe, pinem_amplitudes,
                                 qubit_leakage, ramsey_sequence, zero_loss_probability)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
ref = provenance.PREPRINTS["1605.00534"]
print(f"reference: {ref['authors']}, '{ref['title']}', {ref['journal']} ({ref['status']})")

# %% [markdown]
# ## 1. Two interactions compose additively
#
# `ramsey_sequence(g1, g2, phase, drift=0, n_max)` starts the electron on the zero-loss level of a ladder of
# $2n_{\max} + 1$ levels, applies $U(g_1)$, an optional free drift, and $U(g_2 e^{i\varphi})$, and returns the final
# amplitudes. Without drift they equal the single-interaction amplitudes of the summed coupling.

# %%
N_MAX = 30
g = 0.8
for phi in (0.0, np.pi / 3, np.pi / 2, np.pi):
    psi = ramsey_sequence(g, g, phi, n_max=N_MAX)
    single = pinem_amplitudes(g + g * np.exp(1j * phi), N_MAX)
    print(f"phi = {phi:5.3f}: |g1 + g2 e^(i phi)| = {abs(g + g * np.exp(1j * phi)):.4f}, "
          f"max |psi - c(g1 + g2 e^(i phi))| = {np.max(np.abs(psi - single)):.1e}, zero-loss P0 = {abs(psi[N_MAX])**2:.6f}")

# %% [markdown]
# The Ramsey sequence as a setup: an electron on its zero-loss level crosses two near fields of $|g| = 0.8$, the
# second at the relative phase $\varphi$, with a free drift between them (none in §1 to §3; §4 scans it), and its
# energies are read by an ideal spectrometer, the default `ElectronSpectrometer` (the notebook reads the final
# amplitudes). The electron, the fields and the drift are drawn in colour with the function that models the
# sequence, `ramsey_sequence`.

# %%
by = "ultrafastq.dynamics.ramsey_sequence"
viz.setup(viz.modelled("electrons", by=by, glyph="electron_gun", gives=("electron",), start="zero-loss level"),
          viz.modelled("near field 1", by=by, glyph="near_field_structure", takes=("electron",), gives=("electron",),
                       g1=g),
          viz.modelled("free drift", by=by, glyph="pass", takes=("electron",), gives=("electron",),
                       drift="0; 0 to 4π in §4"),
          viz.modelled("near field 2", by=by, glyph="near_field_structure", takes=("electron",), gives=("electron",),
                       g2=g, phase="−π to π"),
          ElectronSpectrometer())

# %% [markdown]
# One field's ladder, as the `pinem_ladder` view draws it at $|g| = 0.8$ on the notebook's 61 levels: the Bessel
# comb $J_n^2(1.6)$, and the comb as the coupling grows to 1.6, the summed coupling $g_1 + g_2$ at $\varphi = 0$
# whose comb §2 finds after the two fields.

# %%
viz.mechanism(name="pinem_ladder", coupling=g, photons="none", n_max=N_MAX)

# %% [markdown]
# ## 2. Ramsey fringes
#
# The zero-loss probability against the relative phase, from the ladder (`zero_loss_probability`) and from the closed
# form (`fringe_closed_form`), and the whole final spectrum as a map: at $\varphi = 0$ the comb is that of the doubled
# coupling, at $\varphi = \pi$ the electron is back on its initial level.

# %%
phases = np.linspace(-np.pi, np.pi, 181)
p0_ladder = np.array([zero_loss_probability(g, g, p, n_max=N_MAX) for p in phases])
p0_closed = fringe_closed_form(g, phases)
spectra = np.array([np.abs(ramsey_sequence(g, g, p, n_max=N_MAX)) ** 2 for p in phases])
k = np.arange(-N_MAX, N_MAX + 1)
print(f"largest difference ladder vs closed form: {np.max(np.abs(p0_ladder - p0_closed)):.1e}")
print(f"P0(pi) = {zero_loss_probability(g, g, np.pi, n_max=N_MAX):.12f}, P0(0) = {zero_loss_probability(g, g, 0.0, n_max=N_MAX):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
axes[0].plot(phases / np.pi, p0_ladder, lw=2, label="ladder")
axes[0].plot(phases / np.pi, p0_closed, "k--", lw=1, label=r"$J_0^2(4|g||\cos\varphi/2|)$")
axes[0].set(xlabel=r"relative phase $\varphi/\pi$", ylabel="zero-loss probability $P_0$", title=f"Ramsey fringe, $|g| = {g}$")
axes[0].legend(fontsize=8)
mesh = axes[1].pcolormesh(phases / np.pi, k, spectra.T, shading="nearest", cmap="viridis")
axes[1].set(xlabel=r"relative phase $\varphi/\pi$", ylabel="sideband index $k$", ylim=(-6, 6), title="final spectrum")
fig.colorbar(mesh, ax=axes[1], label="probability")
fig.tight_layout()

# %% [markdown]
# ## 3. Phase noise washes the fringes out
#
# If the relative phase fluctuates from shot to shot by a Gaussian of standard deviation $\sigma_\varphi$, the
# recorded fringe is the average. `jittered_fringe` performs that average on the closed form; we check it against a
# Monte-Carlo average of the ladder simulation. At 800 nm a phase of 1 rad is a delay of 0.42 fs, so the two
# interactions must be locked to a fraction of a femtosecond; the reference sets the relative phase with the light's
# polarization on a single nanostructure, so that both near fields share one optical path.

# %%
g_j = 0.4
grid = np.linspace(-np.pi, np.pi, 81)
jitters = (0.0, 0.3, 0.8, 2.0)
fringes = {j: jittered_fringe(g_j, grid, jitter=j) for j in jitters}
vis = {j: fringe_visibility(f) for j, f in fringes.items()}
for j in jitters:
    print(f"phase jitter {j:3.1f} rad ({j / (2 * np.pi) * 2.6685:4.2f} fs at 800 nm): visibility {vis[j]:.3f}")

rng = np.random.default_rng(16)
eps = rng.normal(0.0, 0.8, 4000)
mc_points = grid[::10]
mc = np.array([np.mean([zero_loss_probability(g_j, g_j, p + e, n_max=12) for e in eps]) for p in mc_points])
mc_dev = np.max(np.abs(mc - fringes[0.8][::10]))
print(f"Monte-Carlo average of the ladder (4000 draws) vs jittered_fringe at 0.8 rad: largest difference {mc_dev:.4f}")

fig, ax = plt.subplots()
for j in jitters:
    ax.plot(grid / np.pi, fringes[j], label=fr"$\sigma_\varphi$ = {j} rad (V = {vis[j]:.2f})")
ax.plot(mc_points / np.pi, mc, "ko", ms=4, label="Monte Carlo, 0.8 rad")
ax.set(xlabel=r"relative phase $\varphi/\pi$", ylabel="zero-loss probability $P_0$", title=f"fringes with phase noise, $|g| = {g_j}$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. Free drift between the fields and the Talbot revival
#
# Between the two near fields the electron propagates freely. Its energy components travel at slightly different
# speeds, which on the ladder is the quadratic phase $e^{i\beta n^2/2}$ (`dispersion_operator`, a shear of the
# energy-time phase space that notebook 8.3 studies). The drift breaks the additivity: at $\varphi = \pi$ the second field
# no longer undoes the first. Because $n^2$ and $n$ have the same parity, the phase pattern repeats: $\beta = 4\pi$ is
# no drift at all (the Talbot revival), and $\beta = 2\pi$ multiplies each amplitude by $(-1)^n$, which is the same as
# shifting the relative phase by $\pi$.

# %%
g_d = 0.5
betas = np.linspace(0.0, 4 * np.pi, 241)
p_pi = np.array([zero_loss_probability(g_d, g_d, np.pi, drift=b, n_max=N_MAX) for b in betas])
p_zero = np.array([zero_loss_probability(g_d, g_d, 0.0, drift=b, n_max=N_MAX) for b in betas])
phi_t = 0.7
talbot = {"no drift": zero_loss_probability(g_d, g_d, phi_t, n_max=N_MAX),
          "beta = 4 pi": zero_loss_probability(g_d, g_d, phi_t, drift=4 * np.pi, n_max=N_MAX),
          "beta = 2 pi": zero_loss_probability(g_d, g_d, phi_t, drift=2 * np.pi, n_max=N_MAX),
          "phase + pi, no drift": zero_loss_probability(g_d, g_d, phi_t + np.pi, n_max=N_MAX),
          "beta = pi": zero_loss_probability(g_d, g_d, phi_t, drift=np.pi, n_max=N_MAX)}
for name, value in talbot.items():
    print(f"P0 at phi = {phi_t}, {name:22s}: {value:.12f}")

fig, ax = plt.subplots()
ax.plot(betas / np.pi, p_pi, lw=2, label=r"$\varphi = \pi$ (undo)")
ax.plot(betas / np.pi, p_zero, lw=2, label=r"$\varphi = 0$ (add)")
ax.set(xlabel=r"drift $\beta/\pi$", ylabel="zero-loss probability $P_0$", title=f"free drift between two fields, $|g| = {g_d}$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# What the drift does to the electron after one field, as the `electron_bunching` view draws it at this section's
# $|g| = 0.5$: its Wigner function in phase and energy after the near field, and after the drift $\beta = 0.82$ that
# bunches it most, a shear $\theta \to \theta + \beta n$; its density over one optical period then peaks to 0.21 of
# a period. The second field of this section meets such a sheared electron, which is why it no longer undoes the
# first.

# %%
viz.mechanism(name="electron_bunching", coupling=g_d, n_max=N_MAX)

# %% [markdown]
# ## 5. Two ladder levels as a qubit
#
# Two adjacent levels, the zero-loss level and the one-quantum-loss level, can be read as a qubit. A single interaction
# does not stay inside it: from the zero-loss level it populates both neighbours equally and more. `qubit_leakage`
# reports the population inside the chosen pair and the leakage, here $1 - J_0^2(2|g|) - J_1^2(2|g|)$. An equal
# superposition of the two levels, which needs $J_0^2 = J_1^2$, comes with about 40 % of the electron outside them.

# %%
g_scan = np.linspace(0.01, 1.5, 150)
leak = np.array([qubit_leakage(gg)["leakage"] for gg in g_scan])
p_zero_level = jv(0, 2 * g_scan) ** 2
p_loss_level = jv(1, 2 * g_scan) ** 2
i_eq = np.argmin(np.abs(p_zero_level - p_loss_level))
print(f"equal populations of the two levels at |g| = {g_scan[i_eq]:.3f}: P0 = {p_zero_level[i_eq]:.3f}, "
      f"P-1 = {p_loss_level[i_eq]:.3f}, leakage {leak[i_eq]:.3f}")
for gg in (0.1, 0.4, 0.8):
    q = qubit_leakage(gg)
    print(f"|g| = {gg}: inside {q['inside']:.4f}, leakage {q['leakage']:.4f}")

fig, ax = plt.subplots()
ax.plot(g_scan, p_zero_level, label="zero-loss level")
ax.plot(g_scan, p_loss_level, label="one-quantum-loss level")
ax.plot(g_scan, leak, "k", lw=2, label="leakage out of the pair")
ax.axvline(g_scan[i_eq], color="C3", ls=":")
ax.set(xlabel="coupling $|g|$", ylabel="population", title="a ladder qubit after one interaction")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# Additive composition to machine precision; the fringe against its closed form and the perfect return at
# $\varphi = \pi$; the jittered fringe against a Monte-Carlo average and its falling visibility; the Talbot identities;
# the leakage against $1 - J_0^2 - J_1^2$.

# %%
for phi in (0.0, np.pi / 3, np.pi / 2, np.pi):
    assert np.max(np.abs(ramsey_sequence(g, g, phi, n_max=N_MAX) - pinem_amplitudes(g + g * np.exp(1j * phi), N_MAX))) < 1e-12
assert np.max(np.abs(p0_ladder - p0_closed)) < 1e-12
assert abs(zero_loss_probability(g, g, np.pi, n_max=N_MAX) - 1) < 1e-12 and zero_loss_probability(g, g, 0.0, n_max=N_MAX) < 0.2
assert vis[0.0] > vis[0.3] > vis[0.8] > vis[2.0] and vis[2.0] < 0.2 * vis[0.0]
assert mc_dev < 0.01
assert abs(talbot["beta = 4 pi"] - talbot["no drift"]) < 1e-12
assert abs(talbot["beta = 2 pi"] - talbot["phase + pi, no drift"]) < 1e-12
assert abs(talbot["beta = pi"] - talbot["no drift"]) > 0.05
assert abs(p_pi[0] - 1) < 1e-12 and p_pi.min() < 0.8 and abs(p_pi[-1] - 1) < 1e-12
assert np.allclose(leak, 1 - p_zero_level - p_loss_level, atol=1e-12)
assert 0.35 < leak[i_eq] < 0.45
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Sequential near-field interactions add their complex couplings; at $\varphi = \pi$ equal couplings cancel and the
#   electron leaves with its initial energy, and the zero-loss line traces $J_0^2(4|g||\cos\varphi/2|)$.
# - Phase noise of a fraction of a radian, a fraction of a femtosecond at 800 nm, already costs visible contrast.
# - Free drift breaks the additivity, with the Talbot revival at $\beta = 4\pi$ and the half revival at $2\pi$ equivalent
#   to a $\pi$ phase shift.
# - Two ladder levels are a leaky qubit: an equal superposition leaves about 40 % of the electron outside them.
# - Next: what the drift does to the electron's quantum state, and the attosecond pulse trains it makes ([8.3](03_electron_wigner_attosecond_trains.ipynb)).
