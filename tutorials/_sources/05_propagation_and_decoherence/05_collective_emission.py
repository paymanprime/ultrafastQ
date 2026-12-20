# %% [markdown]
# A macroscopic harmonic is the sum of the fields of $N$ emitters. Their coherent amplitudes add, so the coherent photon
# number grows as $N^2$; the fluctuations of independent emitters add in variance, as $N$. Every normalized measure of
# quantumness therefore dilutes. For the intensity correlation this is the **coherence law**,
#
# $$g^{(2)}(N) - 1 = \frac{g^{(2)}(1) - 1}{N}.$$
#
# It is exact for the counts of independent emitters, whose means and variances add, whatever the statistics of one
# emitter. For fields that add in one mode it holds to leading order in the emitters' noise, about a mean amplitude
# that dominates the photon number; without a mean field such fields keep their statistics ($N$ thermal emitters in
# one mode are thermal). With a pairwise correlation $c$ between the emitters' fluctuations the dilution becomes
# $[1 + (N-1)c]/N$ (Pizzi, Gorlach, Rivera, Nunnenkamp and Kaminer, Nat. Phys. 19, 551 (2023)): correlated
# fluctuations survive. A quantum driver is the extreme case: every atom sees the same shot of the driver, so the
# driver's fluctuations are common to all emitters. This notebook works through these laws with the library and ends
# with a real gas jet: how many emitters radiate together, and what share of the harmonic its intrinsic quantum
# fluctuations carry.
#
# **You will learn**
# - the coherence law, exact for the counts of independent emitters of any statistics, and its correlated
#   generalization;
# - the two documented behaviours of squeezing over $N$ emitters (enhancement, dilution) and what they share;
# - the coherent, shared-driver and intrinsic parts of the intensity, against an explicit $N$-emitter Monte Carlo;
# - the number of emitters per coherence cell of a jet, its absorption-limited gain, and the generalized share law.
#
# Library modules used: `ultrafastq.theory`, `ultrafastq.propagation`, `ultrafastq.sources`,
# `ultrafastq.correlations` (`collective`, `jet`), `ultrafastq.channels`, `ultrafastq.states`, `ultrafastq.viz`.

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
# The experiment of section 5 as `viz.setup` draws it: single-mode BSV of mean intensity $1.5\times10^{14}$ W/cm$^2$
# at 800 nm on a jet of argon (its $I_p$ = 15.76 eV), an aluminium filter that blocks the driver (drawn for
# orientation, °) and a photon-number-resolving detector, which counts the harmonic photons whose statistics
# notebook 5.11 certifies.

# %%
from ultrafastq.drivers import BSVDriver
from ultrafastq.measure.detectors import PNRDetector
from ultrafastq.media import GasJet
from ultrafastq.utils import intensity_wcm2_to_E0_au

viz.setup(BSVDriver(n_modes=1), GasJet(Ip=0.5792), viz.optics.filter("Al"), PNRDetector(),
          run={"E0": intensity_wcm2_to_E0_au(1.5e14), "omega": 0.057})

# %% [markdown]
# ## 1. The coherence law, exactly
#
# `theory.hhg_field_coherence(pn, n_emitters)` takes the photon-number distribution of one emitter's harmonic mode and
# builds the distribution of the summed counts of $N$ independent emitters by repeated convolution, without
# approximation. A phase-averaged emitter has no mean field ($g^{(1)} = |\langle a\rangle|^2/\langle n\rangle = 0$)
# but well-defined intensity correlations (Stammer, PRR 6, L032033 (2024), for one emitter): coherence is a property
# of correlation functions, not of mean fields. The counts of the emitters add, and their sum approaches the
# Poissonian $g^{(2)} = 1$ as $1/N$ whatever the statistics of one emitter. We take a thermal emitter
# ($g^{(2)} = 2$) and a squeezed-vacuum emitter ($g^{(2)} = 3 + 1/\bar n$).

# %%
from ultrafastq.states import squeezed_vacuum_pn, thermal_pn
from ultrafastq.theory import hhg_field_coherence

single = {"thermal, n = 0.8": thermal_pn(0.8, 80), "squeezed vacuum, r = 0.5": squeezed_vacuum_pn(0.5, 80)}
Ns = [1, 2, 3, 5, 10, 20, 50]
law_dev = 0.0
print(f"{'N':>4s} " + " ".join(f"{k:>26s}" for k in single))
for N in Ns:
    cells = []
    for pn in single.values():
        o = hhg_field_coherence(pn, n_emitters=N)
        law = 1 + (o["g2_single"] - 1) / N
        law_dev = max(law_dev, abs(o["g2"] - law))
        cells.append(f"g2 = {o['g2']:.5f} (law {law:.5f})")
    print(f"{N:4d} " + " ".join(f"{c:>26s}" for c in cells))
print(f"g1 of a phase-averaged emitter: {hhg_field_coherence(single['thermal, n = 0.8'])['g1']}")

# %% [markdown]
# The squeezed-vacuum emitter of the table as `photon_ladder` draws it: the photon-number law of $r = 0.5$
# ($\bar n = \sinh^2 r = 0.272$), on even numbers only, whose $g^{(2)} = 3 + 1/\bar n = 6.68$ the table's first row
# holds and its later rows dilute as $1/N$. Its check: the drawn law sums to one.

# %%
viz.mechanism(name="photon_ladder", kind="squeezed_vacuum", nbar=float(np.sinh(0.5) ** 2))

# %% [markdown]
# ## 2. Correlated emitters
#
# `theory.correlated_emitter_g2(g2_single, N, correlation)` interpolates between the coherence law ($c = 0$) and a fully
# correlated ensemble ($c = 1$), which keeps the single-emitter statistics however large it is. The correlation enters
# only through the connected variance of the total dipole, a statistics-level statement (the function says so in its
# `scope`).

# %%
from ultrafastq.propagation import n_emitter_scaling
from ultrafastq.theory import correlated_emitter_g2

g2_1 = 3.0
Nn = np.unique(np.logspace(0, 4, 41).astype(int))
fig, ax = plt.subplots()
for c in (0.0, 1e-3, 1e-2, 0.1, 1.0):
    ax.loglog(Nn, [correlated_emitter_g2(g2_1, int(N), c)["g2"] - 1 for N in Nn], label=f"c = {c:g}")
ax.set(xlabel="number of emitters N", ylabel="$g^{(2)}(N) - 1$", title="Dilution of $g^{(2)} = 3$ over N emitters")
ax.legend()
fig.tight_layout()
c0_vs_scaling = max(abs(correlated_emitter_g2(g2_1, N, 0.0)["g2"] - n_emitter_scaling(1.0, 0.5, g2_1, N)["g2"])
                    for N in (1, 10, 1000))
print(f"c = 0 against propagation.n_emitter_scaling: {c0_vs_scaling:.1e}")
print(correlated_emitter_g2(g2_1, 1000, 0.1)["scope"])

# %% [markdown]
# ## 3. Squeezing over N emitters: enhancement and dilution
#
# For the quadrature variance two behaviours are documented, and `propagation.n_emitter_scaling(alpha_1, variance_1,
# g2_1, N, mode=...)` carries both: in `"enhancement"` the excess variance $V - \tfrac12$ grows linearly in $N$
# (absolute squeezing is collectively enhanced; Lange, Lassen, Gothelf and Madsen, Phys. Rev. A 113, 053115 (2026),
# arXiv:2512.14174), in `"dilution"` the quantum corrections add incoherently and the excess stays that of one
# emitter. In both the coherent photon number grows as $N^2$, so the *relative* quantumness
# $|V - \tfrac12|/\langle n\rangle$ vanishes as $N$ grows. The mode's $g^{(2)} - 1$, to leading order in the emitters'
# noise, falls as $1/N$ in `"enhancement"` (the coherence law: every emitter's noise enters the mode) and as $1/N^2$ in
# `"dilution"` (the mode keeps one emitter's noise); `noise_over_mean` is the small parameter of that order. A guard
# caps the variance at $0.025$ (13 dB) where the perturbative picture ends; we stay far from it.
#
# The enhancement law is what the slab-by-slab propagator of [5.3](03_covariance_propagator.ipynb) gives for emitters
# radiating in phase: we check it with `channels.propagate` and a two-level-emitter source. The same source wrapped in
# `sources.CollectiveSource(source, N, correlation)` scales its cumulants instead: the displacement by $N$, the connected
# second moments by $N[1 + (N-1)c]$. At $c = 0$ it must give the state of $N$ slabs in phase.

# %%
from ultrafastq.channels import propagate, slab_layout
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.sources import two_level_source

alpha_1, V_1 = 0.05, 0.4999
Ne = np.unique(np.logspace(0, 3, 31).astype(int))
rows = {m: [n_emitter_scaling(alpha_1, V_1, 1.8, int(N), mode=m) for N in Ne] for m in ("enhancement", "dilution")}
k10 = int(np.argmin(np.abs(Ne - 10)))
print(f"g2 - 1 of the mode at N = {Ne[k10]} (0.8 for one emitter): "
      + ", ".join(f"{m} {rows[m][k10]['g2'] - 1:.4f}" for m in rows))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
for m, rr in rows.items():
    ax1.semilogx(Ne, [r["squeezing_db"] for r in rr], label=m)
    ax2.loglog(Ne, [r["relative_quantumness"] for r in rr], label=m)
ax1.set(xlabel="N", ylabel="squeezing (dB)", title="absolute squeezing")
ax2.set(xlabel="N", ylabel="$|V - 1/2| / \\langle n\\rangle$", title="relative quantumness")
ax1.legend()
ax2.legend()
fig.tight_layout()

src = two_level_source()
one = src.cumulants(2).to_state("G")
dV1 = np.linalg.eigvalsh(one.cov)[0] - 0.5
slab_vs_law = 0.0
for N in (2, 8, 25):
    st = propagate(MultimodeGaussianState.vacuum(1), slab_layout(src, N)).state
    law = n_emitter_scaling(0.0, 0.5 + dV1, 1.0, N, mode="enhancement")["variance"]
    slab_vs_law = max(slab_vs_law, abs(np.linalg.eigvalsh(st.cov)[0] - law))
print(f"slab propagator against the enhancement law (N = 2, 8, 25): largest difference {slab_vs_law:.1e}")

from ultrafastq.sources.collective import CollectiveSource

slabs8 = propagate(MultimodeGaussianState.vacuum(1), slab_layout(src, 8)).state
coll = {c: CollectiveSource(src, 8, c).cumulants(2).to_state("G") for c in (0.0, 0.3)}
coll_vs_slabs = float(max(np.max(np.abs(coll[0.0].mean - slabs8.mean)), np.max(np.abs(coll[0.0].cov - slabs8.cov))))
excess_ratio = (coll[0.3].cov - 0.5 * np.eye(2))[1, 1] / (coll[0.0].cov - 0.5 * np.eye(2))[1, 1]
print(f"CollectiveSource(N = 8, c = 0) against 8 slabs in phase: {coll_vs_slabs:.1e}")
print(f"c = 0.3: the connected moments grow by {excess_ratio:.4f} = 1 + 7 x 0.3")
print("capability:", CollectiveSource(src, 8, 0.3).capability().engine)

# %% [markdown]
# The eight slabs in phase as `viz.draw` draws their `PropagationResult`: the strip of the eight sources and mode 0
# after them, displaced by $8|\alpha_1|$ (the coherent photons grow as $N^2$) with its smallest variance
# $1/2 + 8\,\Delta V_1 = 0.49953$, the state `CollectiveSource(src, 8, 0)` gives within $10^{-15}$. The badge reads
# "? no validity statement": the result states none.

# %%
viz.draw(propagate(MultimodeGaussianState.vacuum(1), slab_layout(src, 8)))

# %% [markdown]
# `correlations.n_emitter_scaling(cumulants, N)` is the same law on the cumulant ladder: every connected cumulant of the
# field is $N$ times the single emitter's, at every order. The third cumulant then shrinks relative to the second: the
# Gaussianity deficit $|\kappa_3|/|\kappa_2|^{3/2}$ of `correlations.anti_bunching_condition` falls as $1/\sqrt N$, and
# the field of many independent emitters becomes Gaussian.

# %%
from ultrafastq.correlations import anti_bunching_condition
from ultrafastq.correlations import n_emitter_scaling as cumulant_scaling

ladder_vs_coll = float(np.max(np.abs(cumulant_scaling(src.cumulants(2), 8).to_state("G").cov - coll[0.0].cov)))
third = src.cumulants(3)
deficit = {N: anti_bunching_condition(cumulant_scaling(third, N))["deficit"] for N in (1, 4, 16, 64)}
print(f"cumulant ladder against CollectiveSource (N = 8, c = 0): {ladder_vs_coll:.1e}")
print("Gaussianity deficit:", {N: round(d, 4) for N, d in deficit.items()}, "-> times sqrt(N):",
      {N: round(float(d * np.sqrt(N)), 4) for N, d in deficit.items()})

# %% [markdown]
# ## 4. A shared driver: coherent, shared and intrinsic parts
#
# Each emitter $j$ sees the same driver sample; its dipole is $d_j = m(\alpha) + \delta d_j$, with $m$ the mean dipole
# at that sample and $\delta d_j$ an intrinsic fluctuation of variance $v(\alpha)$, independent between emitters. With
# phases $\theta_j$ in the observed mode, $|\sum_j e^{i\theta_j}|^2 = N + N(N-1)F$ ($F$ the pair phase correlation), the
# mean intensity splits exactly into
#
# $$\langle I\rangle = \underbrace{G\,|E[m]|^2}_{\text{coherent}} + \underbrace{G\,\mathrm{Var}(m)}_{\text{shared driver}}
#   + \underbrace{N\,E[v]}_{\text{intrinsic}}, \qquad G = N + N(N-1)F$$
#
# (`correlations.collective.shared_driver_intensity`). The driver's fluctuations carry the coherent gain $G$; only the
# intrinsic part grows as $N$. `monte_carlo_emitters` draws the $N$ emitters explicitly and is the reference.

# %%
from ultrafastq.correlations.collective import intrinsic_from_share, monte_carlo_emitters, shared_driver_intensity
from ultrafastq.theory.laws import get_law

rng = np.random.default_rng(7)
m = (1.0 + 0.5 * rng.normal(size=(64, 1))).astype(complex)        # 64 driver samples of a fluctuating mean dipole
v = intrinsic_from_share(m, 0.3)                                   # each emitter alone: 30 % intrinsic share
pulls = []
print(f"{'N':>3s} {'F':>7s} {'coherent':>9s} {'shared':>8s} {'intrinsic':>9s} {'total':>8s} {'Monte Carlo':>18s}")
for N, phases in ((3, np.linspace(0.0, 0.3 * np.pi, 3)), (6, rng.uniform(0, 2 * np.pi, 6)), (12, np.zeros(12))):
    mc = monte_carlo_emitters(m, v, phases, n_trials=100000, rng=np.random.default_rng(N))
    th = shared_driver_intensity(m, v, n_emitters=N, F=mc["F"])
    pulls.append(float(abs(mc["mean"][0] - th["total"][0]) / mc["se"][0]))
    print(f"{N:3d} {mc['F']:7.3f} {th['coherent'][0]:9.3f} {th['shared'][0]:8.3f} {th['intrinsic'][0]:9.3f} "
          f"{th['total'][0]:8.3f} {mc['mean'][0]:9.3f} +- {mc['se'][0]:.3f}")
law = get_law("collective_share_pair")
print(f"\nthe scaling law {law.name!r}: s(N) = s1 / [s1 + (1 + (N - 1) F)(1 - s1)], derived in {law.derived_in!r}")
print("one emitter with s1 = 0.3, N = 1000 in phase: s =", f"{law.evaluate(s1=0.3, n_emitters=1000, F=1.0):.2e}")
try:
    law.evaluate(s1=1.3, n_emitters=10, F=0.5)
except ValueError as err:
    print("refused:", err)

# %% [markdown]
# ## 5. A real jet: emitters per coherence cell and the absorption-limited gain
#
# How large is $N$ for a gas jet? The coherent emission of a thin slice concentrates in the forward lobe, and by
# Parseval's theorem area elements of size $\lambda_q^2$ add in intensity. Per emitter the jet radiates
# $N_c |m b|^2 + \tau_q v$, with
#
# $$N_c = \frac{\rho L \lambda_q^2}{\Omega}, \qquad \Omega = 8\pi/3 \ \text{(the full sphere)},$$
#
# the number of emitters per coherence cell, $b$ the longitudinal build-up of [5.1](01_phase_matching.ipynb) and
# $\tau_q$ the mean transmission of light emitted along the jet (`correlations.jet.emitters_per_coherence_cell`). A jet
# much longer than the absorption length reaches the gain
#
# $$G_\infty = \frac{\rho\lambda_q^2}{\Omega L_\mathrm{abs}\,(\Delta k^2 + 1/4L_\mathrm{abs}^2)}$$
#
# (`absorption_limited_gain`, at a uniform ionization $\eta$). It does not depend on the pressure, since $\rho$,
# $\Delta k$ and $1/L_\mathrm{abs}$ all scale with it: only the last absorption lengths radiate. With perfect phase
# matching it would be $3\lambda_q^2/(2\pi\sigma_q)$; the neutral gas's own mismatch at $\eta = 0$ keeps it below.

# %%
from ultrafastq.correlations.jet import absorption_limited_gain, emitters_per_coherence_cell
from ultrafastq.propagation import xuv_cross_section

q = 19
print(f"H{q} of 800 nm in argon (lambda_q = {800 / q:.1f} nm)")
for p in (0.01, 0.1, 1.0):
    print(f"  {1e3 * p:6.0f} mbar, 1 mm: N_c = {emitters_per_coherence_cell(q, pressure_bar=p, length_m=1e-3):.3e}; "
          f"absorption-limited gain G = {absorption_limited_gain(q, 0.0, pressure_bar=p):.4e}")
from ultrafastq.propagation.macroscopic_bsv import phase_matching_amplitude
from ultrafastq.propagation import RHO_ATM

lam_q = 800e-9 / q
pm = phase_matching_amplitude([q], np.array([0.0]), pressure_bar=0.1, length_m=1.0)
dk_q, la_q = float(pm["delta_k"][0, 0]), float(np.ravel(pm["l_abs"])[0])
G_closed = 0.1 * RHO_ATM * lam_q**2 / (8 * np.pi / 3 * la_q * (dk_q**2 + 0.25 / la_q**2))
sigma_q = xuv_cross_section("Ar", q * 1239.84193 / 800.0)
print(f"  closed form at 100 mbar: dk = {1e-3 * dk_q:.3f}/mm, L_abs = {1e3 * la_q:.3f} mm -> G = {G_closed:.4e}")
print(f"  perfect phase matching would give 3 lambda_q^2 / (2 pi sigma_q) = {3 * lam_q**2 / (2 * np.pi * sigma_q):.4e}")

# %% [markdown]
# The budget of H19 at 100 mbar and no ionization as `phase_matching` draws it, for a 1 mm jet in a wide focus
# ($w_0$ = 200 µm): the atoms' term alone against a small Gouy term, $|\Delta k|$ = 4.06/mm where the plane wave of
# the closed form above has 4.18/mm, and the same absorption length, 0.13 mm. The jet is absorption-limited: it is
# longer than $3L_\mathrm{abs}$. Its check: $\eta/\eta_c$ = 0.

# %%
viz.mechanism(name="phase_matching", q=19, gas="Ar", pressure_bar=0.1, ionization_fraction=0.0, medium_length_mm=1.0,
              w0_um=200.0)

# %% [markdown]
# `jet_shells(grid, mean_wcm2, harmonic, n_modes=..., share=..., pressure_bar=..., length_m=...)` samples a real jet:
# for every shot of single-mode BSV (the Gamma law of its intensity, both signs of the field) and every focal shell of
# a thin target, the dipole $m = \pm\sqrt{S_q(Iu)}$ from a grid of single-atom spectra, the build-up $b$ at the shell's
# ionization, and an intrinsic variance from a single-emitter share $s_1$. `jet_decomposition` then gives the parts per
# emitter and the generalized law
#
# $$s_\mathrm{jet} = \frac{\bar s}{\bar s + (1 - \bar s)\,G}, \qquad G = N_c F_\mathrm{eff}/\tau_q,$$
#
# with $\bar s$ the photon-weighted single-emitter share and $F_\mathrm{eff}$ the yield-weighted phase matching. Here
# argon under BSV at $1.5\times10^{14}$ W/cm², 0.1 bar, 1 mm, with $s_1 = 0.5$ assumed for every atom.

# %%
from ultrafastq.correlations.jet import jet_decomposition, jet_shells
from ultrafastq.propagation.macroscopic_bsv import single_atom_grid

grid = single_atom_grid(np.geomspace(2e13, 6e15, 12), Ip=0.5792, omega=0.057, n_cycles=8, pts_per_cycle=200, rate_model="adk")
jet = jet_decomposition(jet_shells(grid, 1.5e14, q, share=0.5, pressure_bar=0.1, length_m=1e-3, n_shots=200))
for key in ("N_c", "tau", "F_eff", "gain", "s_bar", "share", "law"):
    print(f"{key:>6s} = {jet[key]:.4e}")
print(f"parts per emitter: coherent {jet['coherent']:.3e}, shared driver {jet['shared']:.3e}, intrinsic {jet['intrinsic']:.3e}")
long_jet = jet_decomposition(jet_shells(grid, 1.5e14, q, n_modes=0, share=0.5, pressure_bar=0.1, length_m=0.2,
                                        focal=False, phase_matching="no_plasma"))
print(f"a 20 cm jet (coherent driver, no plasma): G = {long_jet['gain']:.6e}, closed form {absorption_limited_gain(q, 0.0, pressure_bar=0.1):.6e}")

# %% [markdown]
# The driver's shots as `intensity_ensemble` draws them at the jet's mean intensity: the $\chi^2_1$ law of
# single-mode BSV, the eight nodes of `run_experiment` with their weights, and the single-atom SFA spectrum of each
# node with its cutoff. The badge reads "outside validity": the strongest node lies at 2.1 times the
# barrier-suppression intensity of argon, where the view's undepleted SFA fails; the jet model above takes its
# single-atom spectra from a grid that depletes the ground state by ADK rates instead.

# %%
viz.mechanism(name="intensity_ensemble", driver_kind="bsv", n_modes=1.0, mean_E0=intensity_wcm2_to_E0_au(1.5e14),
              omega=0.057, Ip=0.5792, n_cycles=8.0, pts_per_cycle=200)

# %% [markdown]
# Even with half of every atom's harmonic photons coming from intrinsic fluctuations, the jet's gain of $6\times10^4$
# leaves them about $10^{-5}$ of the harmonic. The coherent part vanishes: BSV has no phase, the odd harmonic changes
# sign with the field from shot to shot, and its mean field averages to zero. The harmonic is therefore all
# shared-driver fluctuation, which rides on the coherent gain of the jet: its photon statistics are those of the
# driver's shots, filtered by phase matching. Notebook [5.11](11_showcase_macroscopic_g2.ipynb) certifies them.
#
# ## 6. Beyond the second rung: the closure against exact emitters
#
# The intensity needs only the first two cumulants of the dipoles; photon statistics need more. The jet model treats
# the intrinsic fluctuations of each driver branch (each shot) as Gaussian, a second-order closure. `closure_scan`
# tests it against the exact propagation of $N$ identical two-level emitters driven in phase under single-mode BSV
# (`qhhg.bsv_continuum.ContinuumBSV`, the Dicke subspace), branch by branch, for H3 and H5. The global closure, which
# treats the driver's fluctuations at second order too, is the cautionary contrast: its third cumulants vanish by the
# driver's parity (a branch and its mirror flip every odd moment), so they cannot reveal that it fails.

# %%
from ultrafastq.correlations.jet import closure_scan

cs = closure_scan((1, 2, 4), n_branches=64)
print(f"{'N':>2s} {'order':>5s} {'g2 exact':>9s} {'closure':>8s} {'error':>7s} {'third-order term':>17s} {'global closure':>15s}")
closure_rows = []
for row in cs["per_n"]:
    for h in ("H3", "H5"):
        r = row[h]
        closure_rows.append((row["n_emitters"], r))
        print(f"{row['n_emitters']:2d} {h:>5s} {r['g2_exact']:9.3f} {r['g2_closure']:8.3f} {r['closure_error']:+7.3f} "
              f"{r['third_order']:+17.3f} {r['g2_global_closure']:15.3f}")

# %% [markdown]
# Per branch, the Gaussian closure is good to a few per cent, and the third-order term
# $4\,\mathrm{Re}(\beta^*\kappa_{21})$ carries the sign of the error; the global closure misses $g^{(2)}$ by factors of
# three to eleven while its third cumulants are zero. Treat the driver as a mixture of shots and the intrinsic noise at
# second order, as the jet model and the showcase do.
#
# ## Checks
#
# The convolution against the coherence law; the correlated law at $c = 0$ against `n_emitter_scaling`; the slab
# propagator against the enhancement law and against `CollectiveSource`; the three-part intensity against the
# Monte Carlo within four standard errors; the absorption-limited gain independent of the pressure and equal to its
# closed form and to a long jet; the generalized share law exact; the cumulant ladder and its $1/\sqrt N$ Gaussianity
# deficit; the branch closure within 20 % with the third-order term carrying the sign of its error, and the global
# closure off by more than a factor of two with vanishing third cumulants (the criteria of the record `theory_core`).

# %%
assert law_dev < 1e-9
assert c0_vs_scaling < 1e-12
assert correlated_emitter_g2(g2_1, 10**4, 1.0)["g2"] == g2_1
assert coll_vs_slabs < 1e-12 and abs(excess_ratio - (1 + 7 * 0.3)) < 1e-9
assert slab_vs_law < 1e-9
assert all(r["variance"] > 0.025 for r in rows["enhancement"])                  # far from the perturbative guard
assert all(abs(r["g2"] - (1 + 0.8 / N)) < 1e-12 for r, N in zip(rows["enhancement"], Ne))      # the coherence law
assert all(abs(r["g2"] - (1 + 0.8 / N**2)) < 1e-12 for r, N in zip(rows["dilution"], Ne))      # one emitter's noise
assert max(pulls) < 4.0
gains = [absorption_limited_gain(q, 0.0, pressure_bar=p) for p in (0.01, 0.1, 1.0)]
assert max(gains) / min(gains) - 1 < 1e-12
assert abs(gains[1] / G_closed - 1) < 1e-9 and gains[1] < 3 * lam_q**2 / (2 * np.pi * sigma_q)
assert jet["coherent"] < 1e-20 * jet["shared"]                                  # BSV: no mean harmonic field
assert abs(long_jet["gain"] / gains[1] - 1) < 1e-9
assert abs(jet["share"] / jet["law"] - 1) < 1e-12 and abs(jet["s_bar"] - 0.5) < 1e-12
assert jet["share"] < 1e-4
assert ladder_vs_coll < 1e-12 and max(abs(d * np.sqrt(N) - deficit[1]) for N, d in deficit.items()) < 1e-9
assert max(abs(r["closure_error"]) for _, r in closure_rows) < 0.2
assert all(np.sign(r["third_order"]) == np.sign(r["closure_error"]) for _, r in closure_rows)
assert all(r["g2_exact"] / r["g2_global_closure"] > 2.0 and r["global_third_cumulants"] < 1e-12 for _, r in closure_rows)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Independent emitters dilute $g^{(2)} - 1$ as $1/N$ exactly; correlated fluctuations dilute as $[1 + (N-1)c]/N$.
# - Absolute squeezing over $N$ emitters is enhanced or diluted depending on how quantum corrections add, but relative
#   quantumness vanishes in both.
# - A shared driver's fluctuations ride on the coherent gain; only intrinsic fluctuations dilute.
# - A real jet has $10^5$-$10^6$ emitters per coherence cell, and its absorption-limited gain does not depend on the
#   pressure.
# - Next: the quantum driver itself as it propagates and decoheres ([5.6](06_quantized_propagation.ipynb)). The
#   single-emitter harmonic state is the subject of chapter 2 ([Quantum high-harmonic generation](../02_quantum_hhg/README.md)).
