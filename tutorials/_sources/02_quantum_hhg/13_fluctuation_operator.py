# %% [markdown]
# The ensemble average of notebook 2.1 treats every shot as a classical field. Liu, Zhang, Wang and Yuan, Phys. Rev.
# Research 8, 023326 (2026), start instead from the dipole-correlation operator: the spectrum of harmonic $q$ is
# $S_q = \langle\hat d_q^\dagger\hat d_q\rangle$ over the driver's quantum state. Writing the driving field as
# $E_0(1 + \delta q)\cos(\omega t + \delta p)$ with relative amplitude and phase fluctuation operators $\delta q,
# \delta p$ ($\delta_i$ below), the harmonic amplitude expands as
#
# $$\alpha_q = \bar\alpha_q + \alpha_{q,i}\,\delta_i + \tfrac12\alpha_{q,ij}\,\delta_i\delta_j + \dots,$$
#
# with response derivatives taken from the medium. For a Gaussian driver every moment follows from the symmetric
# (Wigner) covariance $C$ of the fluctuations (Wick). To first order in $C$ the spectrum is a mean-field part with its
# fluctuation-induced shift plus a linear fluctuation part:
#
# $$S_q = |\bar\alpha_q|^2 + {\rm Re}\big(\bar\alpha_q^*\alpha_{q,ij}C_{ij}\big) + \alpha_{q,i}\alpha^*_{q,j}C_{ij}.$$
#
# This is the spectrum `qhhg.fluctuation_hhg` returns: it is complete to first order in the covariance. The second
# order has three terms. The amplitude cut at second derivatives gives one of them, the mean of
# $|\tfrac12\alpha_{q,ij}\delta_i\delta_j|^2$,
#
# $$\tfrac14\alpha_{q,ij}\alpha^*_{q,kl}(C_{ij}C_{kl} + C_{ik}C_{jl} + C_{il}C_{jk}),$$
#
# and the other two need the third and fourth derivatives. The library therefore reports this term as an estimate of
# the neglected order and does not add it to the spectrum. (A pure phase fluctuation multiplies $\alpha_q$ by a
# phase and cannot change the yield; the first order reproduces that exactly, while the single second-order term
# alone would add $\tfrac34 q^4{\rm Var}(\delta p)^2$.)
#
# For a coherent driver the fluctuation part is the vacuum contribution, of order $1/\bar n$. The expansion is valid
# when the fluctuations are small on the scale of the response's nonlinearity, which `qhhg.fluctuation_hhg` checks by the
# ratio of the estimated second order to the spectrum; it excludes zero-mean bright squeezed vacuum, where the ensemble
# remains the tool. The same linearization gives the photon statistics the harmonics inherit from the driver, and a
# joint driver-harmonic state that can be conditioned on a harmonic click.
#
# **You will learn**
# - how to compute the response derivatives of a medium and the amplitude exponents $p_q$;
# - the vacuum contribution of a coherent driver;
# - the bunching that harmonics inherit, $g^{(2)}_q - 1 \approx (2p_q)^2{\rm Var}(\delta q)$, and its exact Isserlis form;
# - why moment ordering matters (normally ordered against Husimi averages);
# - where the expansion stops being valid against the ensemble route;
# - how conditioning the joint state on a harmonic click selects the strong driver shots, the physics of the driver
# back-action direction.
#
# Library modules used: `ultrafastq.qhhg`, `ultrafastq.qhhg.harmonic_state`, `ultrafastq.media`, `ultrafastq.states`, `ultrafastq.viz`.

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
# The setting as a setup: an amplitude-squeezed driver ($r = 1$, the driver of section 5) at $10^{14}$ W/cm² and 800
# nm, 6 cycles, on a hydrogen-like jet ($I_p = 0.5$ a.u.). The driver stands in for the Gaussian state of the
# field's fluctuations that the notebook computes with: a state is drawn as a source of quantum light, which a jet
# does not take as its driver.

# %%
from ultrafastq.drivers.sources import AmplitudeSqueezedDriver
from ultrafastq.media import GasJet

viz.setup(AmplitudeSqueezedDriver(r=1.0), GasJet(Ip=0.5),
          run=dict(mean_intensity_wcm2=1.0e14, wavelength_nm=800.0, n_cycles=6))

# %% [markdown]
# ## 1. Response derivatives
#
# `response_derivatives` evaluates the medium's complex harmonic amplitudes at the driver's mean and differentiates them
# by central differences in the relative amplitude and the phase. The medium is a hydrogen-like jet in the
# strong-field approximation ($I_p = 0.5$ atomic units, 13.6 eV),
# 800 nm, $10^{14}$ W/cm², six cycles, harmonics 3 to 11. The amplitude exponent
# $p_q = d\ln|\alpha_q|/d\ln E = {\rm Re}(\bar\alpha_q^*\alpha_{q,\delta q})/|\bar\alpha_q|^2$ says how steeply each harmonic
# follows the field: positive and moderate below the cutoff, large where the amplitude sits near an interference minimum
# (H7 here, whose yield falls steeply with the field).

# %%
from ultrafastq.media import GasJet
from ultrafastq.qhhg import response_derivatives
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

w = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.0e14)
orders = (3, 5, 7, 9, 11)
jet = GasJet(Ip=0.5)
d = response_derivatives(jet, E0, w, orders, n_cycles=6, pts_per_cycle=100)
p = np.real(np.conj(d["alpha0"]) * d["d1"][0]) / np.abs(d["alpha0"]) ** 2
for q, a0, pq in zip(orders, d["alpha0"], p):
    print(f"H{q:2d}: |alpha| = {abs(a0):.3e}, amplitude exponent p = {pq:+7.3f}")

# %% [markdown]
# ## 2. A coherent driver: the vacuum term
#
# `driver_covariance` turns a Gaussian driver's quadrature covariance into the covariance of $(\delta q, \delta p)$,
# $C = \Sigma/(2\bar n)$ with $\bar n = |\bar\alpha|^2$ the photon number of the mean field. A coherent state with
# $\bar n = 10^4$ photons has $C = \mathbb{1}/(4\bar n)$, and `hhg_spectrum_fluctuation` gives the spectrum as the
# classical one plus the vacuum contribution: a correction of order $1/\bar n$ (ten times more photons, a correction ten
# times smaller), largest on the order whose response is most nonlinear (H7, 12 % at $10^4$ photons). The estimated
# second order is a few thousandths of the spectrum at most.

# %%
from ultrafastq.qhhg import driver_covariance, hhg_spectrum_fluctuation
from ultrafastq.states import GaussianState

cov_coh = driver_covariance(GaussianState.coherent(100.0))
s_coh = hhg_spectrum_fluctuation(d, cov_coh["C"])
print(f"nbar = {cov_coh['nbar']:.0f}, C = diag({cov_coh['C'][0, 0]:.2e}, {cov_coh['C'][1, 1]:.2e})")
print("relative deviation from the classical spectrum:", np.array2string(s_coh["spectrum"] / s_coh["coherent_only"] - 1, precision=5))
print(f"estimated second order / spectrum (validity ratio): {s_coh['expansion_ratio']:.4f}, valid: {s_coh['valid']}")
s_coh10 = hhg_spectrum_fluctuation(d, driver_covariance(GaussianState.coherent(np.sqrt(1e5)))["C"])
scale = (s_coh["spectrum"] / s_coh["coherent_only"] - 1) / (s_coh10["spectrum"] / s_coh10["coherent_only"] - 1)
print("ten times more photons divides the correction by:", np.array2string(scale, precision=3))

# %% [markdown]
# ## 3. Inherited bunching
#
# A driver whose amplitude jitters classically with variance $V = {\rm Var}(\delta q)$ hands its fluctuations to every
# harmonic. With the linearized amplitude $\alpha_q = \bar\alpha_q + \alpha'_q\,\delta q$ and Gaussian $\delta q$, the
# intensity correlation follows from Isserlis' theorem exactly,
#
# $$g^{(2)}_q = \frac{a^2 + (b^2 + 2ac)V + 3c^2V^2}{(a + cV)^2},\qquad a = |\bar\alpha_q|^2,\; b = 2{\rm Re}(\bar\alpha_q^*\alpha'_q),\; c = |\alpha'_q|^2,$$
#
# whose leading term is $1 + (2p_q)^2V$ (`inheritance_closed_form`). `harmonic_correlations` computes the same numbers
# exactly from the Gaussian $P$ function of the linearized amplitudes (`method="exact"`) or by sampling.

# %%
from ultrafastq.qhhg import harmonic_correlations, inheritance_closed_form

V = 2e-4
Cj = np.diag([V, 0.0])
exact = harmonic_correlations(d, Cj)
sampled = harmonic_correlations(d, Cj, method="sampled", n_samples=200_000, rng=np.random.default_rng(1))
closed = inheritance_closed_form(d, V)
lead = 1 + (2 * p) ** 2 * V
print(f"{'order':>5s} {'exact g2-1':>11s} {'Isserlis':>11s} {'sampled':>11s} {'(2p)^2 V':>11s}")
for i, q in enumerate(orders):
    print(f"{q:5d} {exact['g2_intra'][i] - 1:11.6f} {closed[i] - 1:11.6f} {sampled['g2_intra'][i] - 1:11.6f} {lead[i] - 1:11.6f}")

fig, ax = plt.subplots()
xq = np.arange(len(orders))
ax.bar(xq - 0.2, exact["g2_intra"] - 1, 0.4, label="exact (Isserlis)")
ax.bar(xq + 0.2, lead - 1, 0.4, label=r"leading term $(2p_q)^2V$")
ax.set_xticks(xq, [f"H{q}" for q in orders])
ax.set(yscale="log", ylabel=r"$g^{(2)} - 1$", title=rf"Bunching inherited from an amplitude jitter, $V = {V:g}$")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. Moment ordering matters
#
# Photon counting measures normally ordered moments. The Husimi ($Q$-function) average of the ensemble route is
# anti-normally ordered, and the difference does not vanish for a bright squeezed vacuum: its exact
# $g^{(2)} = 3 + 1/\bar n$ against the Husimi $(3\bar n + 2)/(\bar n + 1)$ (`ordering_comparison`). For $\bar n = 10$ the
# two differ by 0.19; they meet only as $\bar n \to \infty$, the bright limit in which the ensemble of notebook 2.1 holds.

# %%
from ultrafastq.qhhg import ordering_comparison

for nb in (1.0, 10.0, 1e3, 1e6):
    oc = ordering_comparison(nb)
    print(f"nbar = {nb:9.0f}: exact g2 = {oc['g2_exact']:.6f}, Husimi {oc['g2_husimi']:.6f}, difference {oc['difference']:.2e}")

# %% [markdown]
# ## 5. The validity edge: expansion against ensemble
#
# `fluctuation_hhg` runs the operator expansion (`route="gaussian_expansion"`) and the Husimi ensemble
# (`route="ensemble"`) with common keys. For an amplitude-squeezed driver ($r = 1$) with $10^4$ photons in its mean
# field the relative fluctuations are small, the validity ratio is small, and the two routes agree to a few per mille.
# With 100 photons the phase spreads over 0.14 rad, the estimated second order is six times the first-order spectrum
# at H9 (a ratio of 6.3, far above the library's threshold of 0.3), and the expansion flags itself invalid. The
# first-order spectrum then differs from the ensemble by a third at H9 (16 samples), while H3 and H5 still agree
# within 5 %: the flag marks where the neglected order has the size of the answer, and the ensemble is the route
# there.

# %%
from ultrafastq.qhhg import fluctuation_hhg

edge = {}
for nbar, label in ((1e4, "nbar = 1e4"), (1e2, "nbar = 100")):
    st = GaussianState.squeezed_vacuum(1.0).displaced(np.sqrt(nbar))
    ge = fluctuation_hhg(jet, st, w, (3, 5, 9), route="gaussian_expansion", E0=E0, n_cycles=6, pts_per_cycle=100)
    en = fluctuation_hhg(jet, st, w, (3, 5, 9), route="ensemble", E0=E0, n_samples=16, n_cycles=6, pts_per_cycle=100)
    edge[nbar] = (ge, en)
    print(f"amplitude squeezed r = 1, {label:10s}: expansion / ensemble = {np.array2string(ge['spectrum'] / en['spectrum'], precision=3)}, "
          f"validity ratio {ge['expansion_ratio']:.3f}, valid {ge['valid']}, phase spread {np.sqrt(ge['C'][1, 1]):.3f} rad")

# %% [markdown]
# ## 6. The joint driver-harmonic state, conditioned on a click
#
# `HarmonicState.from_linearized` builds the exact Gaussian state of the linearized amplitudes, with the driver's
# relative amplitude as its first mode (`include_driver=True`). Its $g^{(2)}$ matrix holds the harmonic-driver
# intensity correlations. Conditioning on a click in one harmonic (`condition_on_click`) reweights the driver's shots by
# their emission: for a rare click the driver's mean photon number is multiplied by $g^{(2)}_{\rm driver,q}$. Harmonics
# that grow with the field select the strong shots. This *selection*, against the photons the harmonic costs the
# driver, is the question of the driver back-action direction (notebook 2.15), where the driver is kept quantum.

# %%
from ultrafastq.qhhg.harmonic_state import HarmonicState

hs = HarmonicState.from_linearized(d, Cj, include_driver=True)
G = hs.g2_matrix()
print("modes:", hs.orders)
print("g2(driver, H_q):", {q: round(float(G[0, i + 1]), 6) for i, q in enumerate(orders)})
sel = {}
for q in (5, 9):
    j = hs.orders.index(q)
    rest, pc = hs.condition_on_click(j)
    gain = rest.photon_numbers()[0] / hs.photon_numbers()[0]
    sel[q] = (gain, G[0, j], pc)
    print(f"click on H{q} (probability {pc:.2e}): driver photons x{gain:.6f}; g2(driver, H{q}) = {G[0, j]:.6f}")

# %% [markdown]
# ## Checks
#
# The coherent driver's vacuum correction of order $1/\bar n$; the exact inherited $g^{(2)}$ against Isserlis' closed
# form and the sampled estimate, with the leading term on the smoothly responding orders; the ordering closed forms;
# the validity edge; and the click-conditioned driver against $g^{(2)}_{\rm driver,q}$.

# %%
assert s_coh["valid"] and np.allclose(scale, 10.0, rtol=1e-6) and abs(s_coh["spectrum"][2] / s_coh["coherent_only"][2] - 1.119) < 2e-3
assert np.allclose(exact["g2_intra"], closed, rtol=1e-10)
assert np.allclose(sampled["g2_intra"] - 1, exact["g2_intra"] - 1, rtol=0.05)
assert abs((exact["g2_intra"][0] - 1) / (lead[0] - 1) - 1) < 0.01
for nb in (1.0, 10.0, 1e3):
    oc = ordering_comparison(nb)
    assert abs(oc["g2_exact"] - (3 + 1 / nb)) < 1e-12 and abs(oc["g2_husimi"] - (3 * nb + 2) / (nb + 1)) < 1e-12
ge4, en4 = edge[1e4]
ge2, en2 = edge[1e2]
assert ge4["valid"] and np.allclose(ge4["spectrum"] / en4["spectrum"], 1.0, atol=0.01)
assert not ge2["valid"] and ge2["expansion_ratio"] > 5 and 0.2 < np.max(np.abs(ge2["spectrum"] / en2["spectrum"] - 1)) < 0.5
assert np.max(np.abs(ge2["spectrum"][:2] / en2["spectrum"][:2] - 1)) < 0.06
for q, (gain, g2dq, pc) in sel.items():
    assert abs(gain / g2dq - 1) < 1e-4 and pc < 1e-5
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The fluctuation-operator expansion writes the harmonic spectrum of a Gaussian driver as a mean-field part plus
#   fluctuation parts, from the medium's response derivatives and the driver's covariance.
# - Harmonics inherit the driver's intensity fluctuations: $g^{(2)}_q - 1 \approx (2p_q)^2{\rm Var}(\delta q)$, exactly
#   given by Isserlis' theorem for the linearized amplitudes.
# - Normally ordered and Husimi averages differ at finite photon number; the expansion is complete to first order in
#   the driver's covariance, estimates the order it neglects, and gives way to the ensemble for large relative
#   fluctuations.
# - Conditioning the joint state on a harmonic click selects the strong driver shots.
# - Next: the two direction showcases, the photon statistics of a harmonic of BSV-driven argon
#   ([2.14](14_showcase_harmonic_statistics.ipynb)) and the driver conditioned on a harmonic click
#   ([2.15](15_showcase_conditional_driver.ipynb)).
