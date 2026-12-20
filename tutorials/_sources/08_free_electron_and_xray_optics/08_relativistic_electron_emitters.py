# %% [markdown]
# Electrons driven to relativistic speeds by an intense laser radiate hard photons: nonlinear Compton scattering in a
# laser focus, synchrotron-like emission from the electrons of a laser-driven plasma surface. Two quantum aspects of
# that emission are modelled in `ultrafastq.media.plasma`, each as a closed-form layer on top of the classical electron
# motion, which comes from any trajectory model.
#
# - **Emission into a squeezed vacuum.** Di Piazza and Qu showed that the probability of nonlinear Compton emission into
#   a mode prepared in squeezed vacuum (squeezing amplitude $\zeta_0$, angle $\theta_0$) is the emission into ordinary
#   vacuum times $C = 1 + F_1$, with $F_1 = 2\sinh\zeta_0\,[e^{\zeta_0}\sin^2(\theta_0/2) - e^{-\zeta_0}\cos^2(\theta_0/2)]$
#   (Phys. Rev. Lett. 136, 085001 (2026)). The emission can be suppressed by $e^{-2\zeta_0}$ or enhanced by $e^{2\zeta_0}$.
#   The result is perturbative in the squeezed field, with $\xi_{\rm sq} \approx \sqrt\alpha\,(\omega_{\rm sq}/m)e^{\zeta_0} \ll 1$.
# - **Two-photon synchrotron emission.** Dewan, Zheltikov and Mikhailova estimate that an electron of Lorentz factor
#   $\gamma$ turning at the frequency $\omega_{\rm turn}$ emits photon pairs at the rate $w \approx \alpha^2\gamma\,\omega_{\rm turn}$,
#   of which a fraction $\eta = \gamma E_\perp/E_S$ ($E_S$ the Schwinger field) is coherent, entangled pairs. These are
#   order-of-magnitude rates, valid for $\eta \ll 1$.
#
# **You will learn**
# - the squeezed-vacuum control factor `nlc_squeezing_factor`, its limits, and why it equals a quadrature variance of
#   the squeezed vacuum;
# - the validity parameter `nlc_validity_xi` and the warning the library raises outside the perturbative regime;
# - the two-photon synchrotron rates `two_photon_synchrotron_rate`, their scaling with $\gamma$, and their limits;
# - how to read the publication status of a model from `ultrafastq.provenance`.
#
# Library modules used: `ultrafastq.media` (`plasma`), `ultrafastq.states`, `ultrafastq.measure`, `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import provenance
from ultrafastq.measure import quadrature_variance
from ultrafastq.media import (gamma_max_surface, nlc_squeezing_factor, nlc_validity_xi, squeezing_db_to_zeta,
                              two_photon_synchrotron_rate)
from ultrafastq.media.plasma import FINE_STRUCTURE
from ultrafastq.states import GaussianState
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}; fine-structure constant alpha = 1/{1 / FINE_STRUCTURE:.6f}")

# %% [markdown]
# The mode into which this notebook's electrons emit, as the `phase_space` view draws its Wigner function: the
# squeezed vacuum of 10 dB ($\zeta_0 = 1.151$), narrow along $x$ and wide along $p$, against the vacuum's circle
# (dashed). Its quadrature variance at the angle $\theta_0/2$, in units of the vacuum's, is the factor by which it
# changes the electron's emission (§2): from $e^{-2\zeta_0} = 0.1$ to $e^{2\zeta_0} = 10$.

# %%
viz.mechanism(GaussianState.squeezed_vacuum(squeezing_db_to_zeta(10.0)), "phase_space")

# %% [markdown]
# ## 1. Nonlinear Compton emission into a squeezed vacuum
#
# The squeezing level in decibels converts to the amplitude by $\zeta_0 = s\ln 10/20$ (`squeezing_db_to_zeta`). At
# $\theta_0 = 0$ the emission is suppressed by $e^{-2\zeta_0}$, at $\theta_0 = \pi$ enhanced by $e^{2\zeta_0}$, and an
# unsqueezed vacuum ($\zeta_0 = 0$) leaves it unchanged.

# %%
print(f"{'squeezing':>10s} {'zeta0':>7s} {'C(theta0 = 0)':>14s} {'exp(-2 zeta0)':>14s} {'C(theta0 = pi)':>15s} {'C(pi/2)':>8s}")
for s_db in (3.0, 6.0, 10.0, 15.0):
    z = squeezing_db_to_zeta(s_db)
    print(f"{s_db:7.0f} dB {z:7.4f} {nlc_squeezing_factor(z, 0.0):14.5f} {np.exp(-2 * z):14.5f} "
          f"{nlc_squeezing_factor(z, np.pi):15.4f} {nlc_squeezing_factor(z, np.pi / 2):8.4f}")

theta = np.linspace(0.0, 2 * np.pi, 361)
fig, ax = plt.subplots()
for s_db in (3.0, 6.0, 10.0, 15.0):
    z = squeezing_db_to_zeta(s_db)
    ax.semilogy(theta / np.pi, [nlc_squeezing_factor(z, t) for t in theta], label=f"{s_db:.0f} dB")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set(xlabel=r"squeezing angle $\theta_0/\pi$", ylabel="emission relative to vacuum, $C$",
       title="nonlinear Compton emission into a squeezed vacuum")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. The control factor is a quadrature variance
#
# Expanding $F_1$ gives $C = e^{2\zeta_0}\sin^2(\theta_0/2) + e^{-2\zeta_0}\cos^2(\theta_0/2)$: the variance of the squeezed
# vacuum's quadrature at the angle $\theta_0/2$, in units of the vacuum variance $1/2$. The emission follows the field
# fluctuations of the mode it emits into. The library's Gaussian states give the same number by an independent route:
# `GaussianState.squeezed_vacuum(r)` (squeezed along $x$) and `measure.quadrature_variance(state, angle)`.

# %%
z10 = squeezing_db_to_zeta(10.0)
sv = GaussianState.squeezed_vacuum(z10)
dev_var = max(abs(nlc_squeezing_factor(z10, t) - quadrature_variance(sv, t / 2) / 0.5) for t in theta)
print(f"10 dB: largest |C(zeta0, theta0) - 2 Var(x_theta0/2)| over the angle scan: {dev_var:.1e}")
theta_neutral = 2 * np.arcsin(np.sqrt((1 - np.exp(-2 * z10)) / (np.exp(2 * z10) - np.exp(-2 * z10))))
print(f"emission is unchanged (C = 1) at theta0 = {theta_neutral:.4f} rad, C there = {nlc_squeezing_factor(z10, theta_neutral):.12f}")

# %% [markdown]
# ## 3. When the perturbative result holds
#
# The control factor treats the squeezed field to first order. `nlc_validity_xi(zeta0, omega_sq_over_m)` returns the
# effective nonlinearity $\xi_{\rm sq} = \sqrt\alpha\,(\omega_{\rm sq}/m)e^{\zeta_0}$ of a squeezed mode of photon energy
# $\omega_{\rm sq}$ (in units of the electron rest energy $m = 511$ keV) and warns above 0.1. A squeezed optical mode is
# far inside the domain; a squeezed mode in the MeV range would not be.

# %%
for label, e_photon_kev in (("1.55 eV (800 nm)", 1.55e-3), ("10 keV", 10.0), ("1 MeV", 1000.0)):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        xi = nlc_validity_xi(z10, e_photon_kev / 510.99895)
    note = f"warning: '{caught[0].message}'" if caught else "no warning"
    print(f"squeezed mode at {label:17s}, 10 dB: xi_sq = {xi:.2e}; {note}")
for bad in (-0.1,):
    try:
        nlc_squeezing_factor(bad, 0.0)
    except ValueError as exc:
        print(f"nlc_squeezing_factor({bad}, 0) refused: {exc}")

# %% [markdown]
# ## 4. Two-photon synchrotron emission
#
# `two_photon_synchrotron_rate(gamma, omega_turn, E_perp_over_schwinger)` returns the total rate $\alpha^2\gamma\omega_{\rm turn}$
# in the unit of $\omega_{\rm turn}$ and, given the transverse field in Schwinger units, the quantum parameter $\eta$ and the
# coherent pair rate $\eta w$. As an illustration take electrons of a laser-driven plasma surface that turn once per
# 800 nm cycle, $\omega_{\rm turn} = 2.35\times10^{15}$ s$^{-1}$, with the surface's Lorentz factor
# $\gamma = \sqrt{1 + a_0^2}$ (`gamma_max_surface`) and the laser field as $E_\perp$, $E_L/E_S = a_0\hbar\omega/mc^2$.
# These inputs are an order-of-magnitude choice; a trajectory model or a particle-in-cell code would supply them in a
# real study. Per turn ($2\pi/\omega_{\rm turn}$) the expected number of pairs is $2\pi\alpha^2\gamma$.

# %%
omega_turn = 2.35e15                          # rad/s, the 800 nm laser frequency
hw_over_mc2 = 1.5498e-3 / 510.99895
a0_scan = np.logspace(0, 3, 61)
rows = []
for a0 in a0_scan:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = two_photon_synchrotron_rate(gamma_max_surface(a0), omega_turn, E_perp_over_schwinger=a0 * hw_over_mc2)
    rows.append((a0, gamma_max_surface(a0), r["total_rate"], r["eta"], r["coherent_rate"], bool(caught)))
rows = np.array(rows)
for a0 in (10.0, 100.0, 1000.0):
    i = int(np.argmin(np.abs(rows[:, 0] - a0)))
    a, gam, w, eta, wc, warned = rows[i]
    print(f"a0 = {a:6.0f}: gamma = {gam:7.1f}, pairs per turn {w * 2 * np.pi / omega_turn:.3e}, eta = {eta:.2e}, "
          f"coherent pairs per turn {wc * 2 * np.pi / omega_turn:.2e}{'  (outside perturbative QED: warned)' if warned else ''}")
first_warn = rows[rows[:, 5] > 0, 0].min()
print(f"the library warns from a0 = {first_warn:.0f} on, where eta = gamma a0 hbar omega/m c^2 exceeds 0.1")
try:
    two_photon_synchrotron_rate(0.5, omega_turn)
except ValueError as exc:
    print(f"two_photon_synchrotron_rate(gamma = 0.5) refused: {exc}")

fig, ax = plt.subplots()
ok = rows[:, 5] == 0
ax.loglog(rows[:, 0], rows[:, 2] * 2 * np.pi / omega_turn, label="pairs per turn, $2\\pi\\alpha^2\\gamma$")
ax.loglog(rows[ok, 0], rows[ok, 4] * 2 * np.pi / omega_turn, label=r"coherent pairs per turn, $\eta w$")
ax.loglog(rows[~ok, 0], rows[~ok, 4] * 2 * np.pi / omega_turn, "C1:", label=r"$\eta > 0.1$ (outside the model)")
ax.set(xlabel="normalized laser amplitude $a_0$", ylabel="photon pairs per electron per turn",
       title="two-photon synchrotron emission (illustrative inputs)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. Where the models come from
#
# `provenance` records the publication status of the models derived from arXiv preprints. The two-photon synchrotron
# model has since appeared in a journal; the squeezed-vacuum control factor comes from a journal article and has no
# arXiv entry in the registry. `stamp` turns the status into the fields a result can carry.

# %%
for arxiv in ("2604.20672",):
    e = provenance.PREPRINTS[arxiv]
    print(f"arXiv:{arxiv}: '{e['title']}', {e['authors']}; status {provenance.status_of(arxiv)}, {e['journal']}")
    print("stamp:", provenance.stamp(arxiv))

# %% [markdown]
# ## Checks
#
# The control factor's limits $e^{\mp2\zeta_0}$ and $C(0, \theta) = 1$, its identity with the squeezed vacuum's quadrature
# variance, the neutral angle; the validity warning above $\xi_{\rm sq} = 0.1$ only; the synchrotron rate
# $\alpha^2\gamma\omega$, $\eta = \gamma E_\perp/E_S$, the coherent rate $\eta w$ and the warning above $\eta = 0.1$; the
# refusals of unphysical inputs.

# %%
for s_db in (3.0, 10.0, 15.0):
    z = squeezing_db_to_zeta(s_db)
    assert abs(nlc_squeezing_factor(z, 0.0) - 10 ** (-s_db / 10)) < 1e-12
    assert abs(nlc_squeezing_factor(z, np.pi) - 10 ** (s_db / 10)) < 1e-9
assert all(abs(nlc_squeezing_factor(0.0, t) - 1) < 1e-15 for t in theta)
assert dev_var < 1e-12 and abs(nlc_squeezing_factor(z10, theta_neutral) - 1) < 1e-12
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    nlc_validity_xi(z10, 1.55e-3 / 510.99895)
    assert not caught
    nlc_validity_xi(z10, 1000.0 / 510.99895)
    assert len(caught) == 1
r = two_photon_synchrotron_rate(43.0, 1.0e15, E_perp_over_schwinger=1e-4)
assert abs(r["total_rate"] - FINE_STRUCTURE**2 * 43.0 * 1.0e15) < 1e-3 and abs(r["eta"] - 43e-4) < 1e-15
assert abs(r["coherent_rate"] - r["eta"] * r["total_rate"]) < 1e-6
assert np.allclose(rows[:, 2] * 2 * np.pi / omega_turn, 2 * np.pi * FINE_STRUCTURE**2 * rows[:, 1], rtol=1e-12)
assert np.all(rows[rows[:, 3] > 0.1, 5] == 1) and np.all(rows[rows[:, 3] <= 0.1, 5] == 0)
assert provenance.status_of("2604.20672") == "published" and not provenance.stamp("2604.20672")["provisional"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Squeezing the vacuum of the mode a relativistic electron emits into multiplies its nonlinear Compton emission by
#   the mode's normalized quadrature variance at half the squeezing angle: from $e^{-2\zeta_0}$ (0.1 at 10 dB) to
#   $e^{2\zeta_0}$ (10 at 10 dB). The perturbative result holds far beyond the optical range.
# - Plasma electrons emit photon pairs at about $2\pi\alpha^2\gamma$ per turn, a fraction $\eta = \gamma E_\perp/E_S$ of them
#   coherent; the library warns once $\eta$ exceeds 0.1.
# - Both are closed-form quantum layers on classical trajectories, which have to come from a trajectory model.
# - Plasma mirrors, relativistic harmonics and plasma parametric sources: [chapter 6](../06_strong_field_quantum_optics/README.md).
