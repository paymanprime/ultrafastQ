# %% [markdown]
# A counter-rotating bicircular field, a circular $\omega$ component with a circular $2\omega$ component of the
# opposite helicity, traces a trefoil. It is invariant under a rotation by $2\pi/3$ combined with a time shift by $T/3$.
# In a crystal with threefold symmetry this dynamical symmetry forbids the harmonic orders $3n$ and fixes the helicity
# of the allowed ones: $\sigma_+$ for $3n+1$, $\sigma_-$ for $3n-1$. Prabhu and Dixit (Phys. Rev. B (2026),
# doi:10.1103/v886-ypf7) asked what happens when one component is a quantum mode. Its quadrature fluctuations break the
# dynamical symmetry shot by shot while the crystal symmetry stays intact, so the forbidden orders appear in the
# photon-counting spectrum $\langle|J(\Omega)|^2\rangle$, average over shots, but not in the mean-field spectrum
# $|\langle J(\Omega)\rangle|^2$, and they inherit the statistics of the mode that opened them. The forbidden orders
# become sensors of the driver's quantum fluctuations. (The selection rules of bicircular fields in atoms are in
# [chapter 9](../09_structured_and_chiral_fields/README.md).)
#
# **You will learn**
# - the multiband SBE medium `SBEMedium` on a symmetric lattice grid, driven by a vector field;
# - the bicircular selection rule and the helicity of the allowed orders, from helicity-resolved spectra;
# - how a component with a different polarization profile opens the forbidden orders;
# - photon-counting against mean-field spectra over the Husimi distribution of a squeezed $2\omega$ mode;
# - the statistics of a fluctuation-activated yield: the $\chi^2_1$ value $g^{(2)} = 3$ and how a classical floor
#   changes it;
# - the perturbative route `fluctuation_response_linear` and where its expansion holds.
#
# Library modules used: `ultrafastq.media.sbe_multiband`, `ultrafastq.media.quantum_material`,
# `ultrafastq.applications.forbidden_harmonics`, `ultrafastq.viz`.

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
# ## 1. The medium and the driver
#
# `SBEMedium` integrates the band-basis density matrix of a tight-binding Hamiltonian $H(k)$ in the length gauge with
# the crystal momentum drifting as $k(t) = k_0 + A(t)$, the eigenvectors fixed by parallel transport; `propagate_vector`
# accepts a two-dimensional field and returns both current components. The crystal is gapped graphene, the honeycomb
# with a staggered mass $m = 0.03$ hartree: pristine graphene's inversion symmetry would forbid the lowest mixing
# process $\omega + 2\omega$ (second order), and the mass lifts that restriction while keeping the threefold rotation.
# `grid="lattice"` samples the zone on a Γ-centred grid of the reciprocal lattice, which the point group maps onto
# itself, so that symmetry-forbidden harmonics cancel by symmetry, not by convergence. The driver: 800 nm
# ($\omega = 0.057$), both components of 0.012 a.u., six cycles with $\sin^2$ ramps of two cycles.

# %%
from ultrafastq.media import BicircularDriver, SBEMedium, gapped_graphene

w = 0.057
medium = SBEMedium(gapped_graphene(m=0.03), n_k=12, T2=100.0, dt_max=0.25, grid="lattice")
classical = BicircularDriver(0.012, 0.012, w)
print(f"{medium.name}: {medium.k0.shape[0]} k points on the lattice grid, {medium.N} bands, T2 = {medium.T2} a.u.")
T = 2 * np.pi / w
t = np.linspace(0.0, 6 * T, 6 * 50, endpoint=False)

# %% [markdown]
# The experiment of sections 3 to 5 as `viz.setup` draws it: the bicircular driver whose $2\omega$ component carries
# a quantum mode polarized along $x$ (its anti-squeezed quadrature at section 4's $\sigma = 0.004$ a.u.; section 5
# uses 0.001), on the SBE medium of gapped graphene, and the helicity analysis as a quarter-wave plate and a
# polarizer before the spectrometer. The plate and the polarizer are marked ° (drawn for orientation): the library
# resolves the helicities from the current, $J_x + iJ_y$, and models neither.

# %%
from ultrafastq.measure import Spectrometer

viz.setup(BicircularDriver(0.012, 0.012, w, quantum_frequency=2, quantum_polarization="linear_x",
                           sigma_max=0.004, sigma_min=0.0), medium,
          viz.optics.quarter_wave_plate(), viz.optics.polarizer(), Spectrometer())

# %% [markdown]
# One period of the classical field as `bicircular_rosette` draws it on the flat top of the pulse (six cycles with
# two-cycle ramps, as above): the trefoil, invariant under a rotation by 120° with a shift by $T/3$, and the orders
# its dynamical symmetry allows, $3n \pm 1$, with their helicity, $+1$ for $3n + 1$ and $-1$ for $3n - 1$; the
# orders $3n$ are forbidden. Its check: the symmetry defect of the drawn period, $4\times10^{-15}$ of the peak.

# %%
viz.mechanism(classical, "bicircular_rosette")

# %% [markdown]
# ## 2. The selection rule and the helicities
#
# `forbidden_harmonic_spectrum` runs the vector SBE and resolves the spectrum of the planar current by helicity,
# $S(\Omega) = |\mathrm{FT}[(J_x + iJ_y)w(t)]|^2$ with $\sigma_+$ at $+q\omega$ and $\sigma_-$ at $-q\omega$. For the
# classical field the forbidden orders H3 and H6 sit at the floor left by the finite pulse (a periodic field would give
# zero): a few per cent or less of their allowed neighbours. The allowed orders alternate in helicity.

# %% [markdown]
# The rule as `selection_rules` draws it for the counter-rotating pair, $1\omega$ as $\sigma_+$ and $2\omega$ as
# $\sigma_-$, in a crystal of threefold rotation: the orders $3n + 1$ allowed as $\sigma_+$, $3n - 1$ as $\sigma_-$,
# the orders $3n$ struck through. Its check is the selection rule's own verdict: exact.

# %%
viz.mechanism(name="selection_rules", components=((1, 1), (2, -1)), crystal_order=3, n_max=8)

# %%
from ultrafastq.applications import forbidden_harmonic_spectrum

orders = range(1, 8)
coh = forbidden_harmonic_spectrum(classical, medium, orders=orders, n_cycles=6, pts_per_cycle=50)
ratio = {q: r["photon_counting"] for q, r in coh["forbidden_ratio"].items()}
print("forbidden/allowed-neighbour ratios:", {q: f"{r:.4f}" for q, r in ratio.items()})
print("helicity contrast (+1 = sigma+, -1 = sigma-):", {q: round(c, 3) for q, c in coh["helicity_contrast"].items()})

# %% [markdown]
# The classical run as `viz.draw` draws its `HelicitySpectrum`: the yields of H1-H7 with their helicity contrast,
# $+1$ at $3n + 1$ and $-1$ at $3n - 1$, and the forbidden H3 and H6 at the floor the finite pulse leaves, 0.0018
# and 0.019 of their allowed neighbours, with mixed helicity. One run: its photon-counting and mean-field yields are
# the same. The badge reads "? no validity statement": the result states none.

# %%
from ultrafastq.results import HelicitySpectrum

viz.draw(HelicitySpectrum.from_dict(coh))

# %% [markdown]
# ## 3. Opening the forbidden orders
#
# A component with the profile of the classical $2\omega$ component would only rescale and rotate the trefoil. A
# component with a different profile, here a linearly polarized $2\omega$ field of amplitude $\delta$ (one sample of a
# squeezed $2\omega$ mode polarized along $x$), breaks the dynamical symmetry. `BicircularDriver.field(t, n_cycles,
# delta)` adds it, and `vector_response` returns the helicity-resolved yields. The third-order process that feeds H6
# grows with $\delta$.

# %%
from ultrafastq.media import vector_response

quantum = BicircularDriver(0.012, 0.012, w, quantum_frequency=2, quantum_polarization="linear_x")
opened = {0.0: ratio[6]}
for delta in (0.003, 0.006):
    r = vector_response(medium, quantum.field(t, 6, delta=delta), t, w, orders)
    opened[delta] = r["yield"][6] / max(r["yield"][5], r["yield"][7])
    print(f"admixture {delta:.3f} a.u.: Y6/max(Y5, Y7) = {opened[delta]:.4f} ({opened[delta] / ratio[6]:.1f} x the classical floor)")

# %% [markdown]
# ## 4. Photon counting against the mean field
#
# Now the $2\omega$ mode carries squeezed-vacuum fluctuations. A strongly squeezed mode fluctuates along one quadrature:
# take its Husimi distribution along the anti-squeezed quadrature, $q \sim N(0, \sigma^2)$ with $\sigma = 0.004$ a.u.,
# and neglect the squeezed one. Each value of $q$ is a classical vector field (`BicircularDriver.field(t, n_cycles,
# delta=q)`). The photon-counting yield of an order averages the yields over the distribution, $\langle|J(\Omega)|^2\rangle$;
# the mean-field yield averages the currents first, $|\langle J(\Omega)\rangle|^2$ (`helicity_spectrum` of the averaged
# current). A five-point Gauss-Hermite rule in $q$, exact for polynomials of degree nine, does the averages
# deterministically. (`forbidden_harmonic_spectrum` with `n_samples` does the same with random Husimi samples of both
# quadratures, at a few seconds per sample.) The fluctuations largely average out of the mean current, so the
# mean-field H6 stays near the classical floor (the second-order response keeps a little of it), while the
# photon-counting H6 rises to about two and a half times the floor. The yields at the nodes are not symmetric in $q$:
# the fluctuation response interferes with the floor.

# %%
from ultrafastq.media import helicity_spectrum

sigma = 0.004
x_gh, w_gh = np.polynomial.hermite_e.hermegauss(5)
w_gh = w_gh / w_gh.sum()
runs = [vector_response(medium, quantum.field(t, 6, delta=sigma * x), t, w, orders) for x in x_gh]
Y6 = np.array([r["yield"][6] for r in runs])
pc6 = float(w_gh @ Y6)
Jx = sum(wi * r["current_x"] for wi, r in zip(w_gh, runs))
Jy = sum(wi * r["current_y"] for wi, r in zip(w_gh, runs))
mf6 = helicity_spectrum(Jx, Jy, t, w, orders)["yield"][6]
g2_6 = float(w_gh @ Y6**2) / pc6**2
floor6 = coh["yield_photon_counting"][6]
print("nodes q (a.u.):", np.round(sigma * x_gh, 4).tolist(), " H6 yields:", np.round(Y6, 4).tolist())
print(f"H6: photon counting {pc6:.4f}, mean field {mf6:.4f}, classical floor {floor6:.4f}")
print(f"g2 of the H6 yield over the distribution: {g2_6:.2f}")

# %% [markdown]
# ## 5. The statistics of a fluctuation-activated yield
#
# For small fluctuations the forbidden order's spectral amplitudes are linear in the quadratures $(q, p)$ of the
# quantum mode, $J_k = J_{0k} + qA_k + pB_k$, so the yield is quadratic in Gaussian variables. `gaussian_yield_moments`
# gives its exact mean and variance (Isserlis' theorem). When one quadrature dominates and there is no classical floor
# ($J_0 = 0$), the activated yield is $\chi^2$ with one degree of freedom: $g^{(2)} = 3$, the photon statistics of
# squeezed vacuum itself. A floor that interferes with the fluctuation response pulls $g^{(2)}$ towards 1: for a floor
# along the response, $J_0 = c\,\sigma A$, the closed form is $g^{(2)} = 1 + (2 + 4c^2)/(1 + c^2)^2$. A Monte Carlo of
# the same quadratic model checks the algebra. The H6 yield of section 4, with its floor, lies between the two limits.

# %%
from ultrafastq.applications import gaussian_yield_moments

rng = np.random.default_rng(11)
A = rng.normal(size=9) + 1j * rng.normal(size=9)
s_q = 2e-3
pure = gaussian_yield_moments(np.zeros(9), A, np.zeros(9), s_q, 0.0)
print(f"no floor: g2 of the activated yield {pure['g2_activated']:.12f}; one-quadrature limit valid: {pure['one_quadrature_limit_valid']}")
g2_floor = {}
for cf in (0.5, 1.0, 2.0, 4.0):
    m = gaussian_yield_moments(cf * s_q * A, A, np.zeros(9), s_q, 0.0)
    g2_floor[cf] = (m["g2_total"], 1 + (2 + 4 * cf**2) / (1 + cf**2) ** 2)
    print(f"floor c = {cf}: g2 of the yield {g2_floor[cf][0]:.6f}, closed form {g2_floor[cf][1]:.6f}")
mc = gaussian_yield_moments(1.0 * s_q * A, A, np.zeros(9), s_q, 0.0, n_samples=200000, rng=np.random.default_rng(1))
print(f"Monte Carlo of the quadratic model (c = 1): variance {mc['mc']['var_yield']:.4e} against {mc['var_yield']:.4e} "
      f"({100 * (mc['mc']['var_yield'] / mc['var_yield'] - 1):+.2f} %)")

# %% [markdown]
# ## 6. The perturbative route
#
# `fluctuation_response_linear` computes the same averages from deterministic runs at small displacements of the
# quantum mode: five-point differences along each quadrature expand the forbidden order's spectral amplitudes to
# fourth order, $J(q) = J_0 + qJ_1 + q^2J_2 + q^3J_3 + q^4J_4$, and the moments of the yield follow exactly for the
# expanded amplitude (Gauss-Hermite quadrature). The second-order response interferes with the classical floor at the
# order of the linear term: the mean yield is $Y_0 + \sigma^2(|J_1|^2 + 2\,\mathrm{Re}\,J_0^*J_2) + O(\sigma^4)$. The
# expansion holds for small fluctuations, and the function says whether it does: `expansion_residual` is the change
# of the moments from the third to the fourth order, and `expansion_valid` requires it below 0.05. Here the
# anti-squeezed quadrature fluctuates with $\sigma = 0.001$ a.u., and a three-point Gauss-Hermite rule over the SBE
# yield (exact for polynomials of degree five; the node $q = 0$ is the classical run of section 2) is the reference.

# %%
from ultrafastq.applications import fluctuation_response_linear

s1 = 0.001
small = BicircularDriver(0.012, 0.012, w, quantum_frequency=2, quantum_polarization="linear_x", sigma_max=s1, sigma_min=0.0)
lr = fluctuation_response_linear(small, medium, order=6, n_cycles=6, pts_per_cycle=50)
x3, w3 = np.polynomial.hermite_e.hermegauss(3)
w3 = w3 / w3.sum()
Y3 = [floor6 if x == 0 else vector_response(medium, quantum.field(t, 6, delta=s1 * x), t, w, orders)["yield"][6] for x in x3]
act_ref = float(w3 @ np.array(Y3)) - floor6
act_route = lr["predicted_yield"] - lr["floor_yield_masked"]
act_linear = lr["linear_slope_q"] * s1**2
print(f"sigma = {s1} a.u.: expansion residual {lr['expansion_residual']:.3f}, valid: {lr['expansion_valid']}")
print(f"sigma^2 terms of the mean: linear {act_linear:.4e}, interference with the floor {lr['interference_slope_q'] * s1**2:+.4e} "
      f"({lr['interference_slope_q'] / lr['linear_slope_q']:+.1%} of the linear term)")
print(f"activated H6 yield: route {act_route:.4e}, three-point Gauss-Hermite {act_ref:.4e} ({act_route / act_ref - 1:+.1e}); "
      f"the linear term alone {act_linear / act_ref - 1:+.1%}")
print(f"g2 of the activated yield {lr['g2_activated_exact']:.3f}; of the whole yield {lr['g2_total_predicted']:.4f}")

# %% [markdown]
# The expansion holds at this fluctuation. The interference with the floor adds about a quarter to the linear term,
# and with it the predicted activated yield meets the quadrature within $10^{-3}$, where the linear term alone falls
# 17 % short. The activated yield's $g^{(2)}$ exceeds the $\chi^2_1$ value 3, as the floor's interference with the
# fluctuation response makes it (section 5). At the $\sigma = 0.004$ of section 4, a third of the classical $2\omega$
# field, the expansion breaks down (`expansion_valid` false; checked offline: 16 % off in the mean and a factor 25 in
# the variance against a Gauss-Hermite average), and the quadrature of section 4 is the tool.

# %% [markdown]
# ## Checks
#
# The thresholds of the record `prabhu2026`: forbidden H3 below 2 % and H6 below 5 % of their allowed neighbours for the
# classical field; helicity contrasts above 0.9 (H1), 0.8 (H4) and 0.5 (H7) and below -0.9 (H2) and -0.5 (H5); a
# linear admixture of half the field amplitude raising the H6 ratio more than twofold; $g^{(2)} = 3$ to $10^{-12}$
# without a floor, and the Monte Carlo within 3 % with one. Also the closed form of $g^{(2)}$ with a floor
# ($10^{-12}$), and under the squeezed mode the photon-counting H6 above 1.5 times the mean field and twice the
# classical floor, the mean field within 50 % of the floor, and the H6 statistics between 1 and 3. The perturbative
# route at $\sigma = 0.001$: its expansion valid, the interference with the floor 20-30 % of the linear term, the
# activated yield within $3\times10^{-3}$ of the three-point quadrature (the linear term alone more than 10 % short), and
# the activated $g^{(2)}$ above 3.

# %%
assert ratio[3] < 2e-2 and ratio[6] < 5e-2
c = coh["helicity_contrast"]
assert c[1] > 0.9 and c[4] > 0.8 and c[7] > 0.5 and c[2] < -0.9 and c[5] < -0.5
assert opened[0.006] > 2 * ratio[6] and opened[0.003] > ratio[6]
assert pc6 > 1.5 * mf6 and pc6 > 2 * floor6 and abs(mf6 / floor6 - 1) < 0.5 and 1.0 < g2_6 < 3.0
assert abs(pure["g2_activated"] - 3.0) < 1e-12 and pure["one_quadrature_limit_valid"]
assert all(abs(a_ - b_) < 1e-12 for a_, b_ in g2_floor.values())
assert mc["var_interference"] > 0 and abs(mc["mc"]["var_yield"] / mc["var_yield"] - 1) < 0.03
assert lr["expansion_valid"] and 0.2 < lr["interference_slope_q"] / lr["linear_slope_q"] < 0.3
assert abs(act_route / act_ref - 1) < 3e-3 and act_linear < 0.9 * act_ref and 3.0 < lr["g2_activated_exact"] < 4.5
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - On a C3-symmetric lattice grid the vector SBE obey the bicircular selection rule: H3 and H6 forbidden, the allowed
#   orders alternating in helicity.
# - A $2\omega$ component with a different polarization profile breaks the dynamical symmetry and opens H6.
# - Under a squeezed $2\omega$ mode the forbidden order appears in the photon-counting spectrum, not in the mean field:
#   the forbidden harmonic senses the mode's fluctuations.
# - A fluctuation-activated yield without a classical floor has the $\chi^2_1$ statistics $g^{(2)} = 3$; a classical
#   floor pulls it towards 1, by a closed form.
# - `fluctuation_response_linear` gives the same averages from nine deterministic runs where its expansion holds,
#   including the interference of the second-order response with the floor, and flags where it does not.
# - Next: [4.11 Correlated electrons](11_correlated_electrons.ipynb).
