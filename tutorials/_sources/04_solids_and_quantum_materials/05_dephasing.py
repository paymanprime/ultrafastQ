# %% [markdown]
# Electrons in a crystal lose the phase of their interband coherence through scattering with phonons, defects and each
# other. The semiconductor Bloch equations model this loss as relaxation: interband coherences decay with $1/T_2$,
# populations with $1/T_1$, in the instantaneous band basis of $H(k + A(t))$. Measured spectra need a short $T_2$, of
# the order of a femtosecond, to show clean harmonics. The plain operator has a weakness: the band basis is arbitrary
# inside a degenerate subspace and turns abruptly where two bands nearly cross. `solids.dephasing` provides three
# remedies and the outputs of `sbe_velocity_gauge`:
#
# - relaxation reduced inside near-degenerate subspaces: `"subspace"` (coherences within a subspace relax as
#   populations) and `"smooth"`, the soothed operator of Thümmler, Lettau, Croy, Peschel and Gräfe, Comput. Phys.
#   Commun. 320, 109958 (2026), with the weight $g_{mn} = e^{-((E_m - E_n)/w)^2}$, $w = 25$ meV;
# - distance-dependent dephasing in the Wannier basis, a rate $\gamma(|r|)$ for the coherence between orbitals a
#   distance $r$ apart (Cárdenas et al., arXiv:2512.01712, a preprint; Brown et al., Phys. Rev. Research 6, 043005
#   (2024));
# - a frozen-phonon ensemble: static distortions averaged over realizations (Cárdenas et al., ibid.), rigid in $k$
#   space or per site in a real-space supercell.
#
# **You will learn**
# - why a short $T_2$ resolves the harmonic comb;
# - why the plain band-basis operator fails at a narrowly avoided crossing, and how the reduced operators fix it;
# - that the reduced operators agree with an independent band solver and have the right coherent limit;
# - distance-dependent dephasing and its uniform limit;
# - the phonon-jitter ensemble as inhomogeneous dephasing, against its closed form, and per-site and correlated jitter
#   in a supercell.
#
# Library modules used: `ultrafastq.solids.dephasing`, `ultrafastq.solids.sbe`, `ultrafastq.solids.sbe_bands`,
# `ultrafastq.theory.bloch_quantum_optics`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")


def sin2_pulse(E0, n_cycles, w=0.014):
    """E0 sin^2(pi t / T) cos(w t) over T = n_cycles 2 pi / w, and T."""
    T = n_cycles * 2 * np.pi / w
    return (lambda t: E0 * np.sin(np.pi * np.asarray(t, float) / T) ** 2 * np.cos(w * np.asarray(t, float))), T

# %% [markdown]
# The crystal of section 2 as `band_transitions` draws it: an SSH chain with $t_1 = 0.05 + \epsilon$ and
# $t_2 = 0.05 - \epsilon$ ($\epsilon = 2.5 \times 10^{-5}$ hartree), whose bands nearly cross at the zone edge with
# a gap of $4\epsilon = 2.7$ meV, under section 2's two-cycle $\sin^2$ pulse of $E_0 = 0.003$ a.u. at
# $\omega = 0.014$ a.u. The electron starts at that gap; $A(t)$ carries it towards $k = 0$, where the transition
# energy reaches about 4 eV, back through the near-crossing at mid-pulse, where the band basis turns, and out again.
# The badge reads "? validity unknown": the view checks no regime.

# %%
from ultrafastq.solids import rice_mele

viz.mechanism(rice_mele(t1=0.05 + 2.5e-5, t2=0.05 - 2.5e-5, delta=0.0), "band_transitions", E0=0.003, omega=0.014,
              n_cycles=2)

# %% [markdown]
# ## 1. A short $T_2$ resolves the harmonic comb
#
# The ZnO model of notebook 4.3 under the pulse of Rivera-Dean et al. (0.5 V/Å, 3.25 µm, nine-cycle FWHM), with and
# without their dephasing time of 1 fs. `peak_contrast` measures the comb: the mean height of the odd harmonics H5-H19
# above the valleys between them, in decades.

# %%
from ultrafastq.theory.bloch_quantum_optics import MidInfraredPulse, harmonic_spectrum, peak_contrast, solve_bloch, zno_bands

eta = np.arange(1.0, 30.01, 0.05)
spec, contrast = {}, {}
for label, t2 in (("T2 = 1 fs", 1.0), ("no dephasing", None)):
    sol = solve_bloch(zno_bands("x"), MidInfraredPulse(0.5), t2_fs=t2)
    spec[label] = harmonic_spectrum(sol, eta)
    contrast[label] = peak_contrast(spec[label], eta, range(5, 21))
    print(f"{label:13s}: comb contrast {contrast[label]:+.2f} decades")

fig, ax = plt.subplots()
for label, S in spec.items():
    ax.semilogy(eta, S / S.max(), label=label, lw=1.2)
ax.set(xlabel="harmonic order", ylabel="intensity (normalized)", ylim=(1e-12, 2),
       title="ZnO, 0.5 V/A: dephasing turns a continuum into a comb")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. A narrowly avoided crossing and the plain operator
#
# An SSH chain with $t_1 = 0.05 + \epsilon$, $t_2 = 0.05 - \epsilon$ has a gap of only $4\epsilon = 2.7$ meV at the zone
# edge. The field drives the electrons through it, and the passage is coherent: the two bands nearly cross. The plain
# operator dephases in the band basis, which rotates by 90 degrees within a few meV of the crossing; the passage is
# then broken into jumps of the density matrix, which raise a flat floor far above the cutoff. The smooth and the
# subspace operators treat the two nearly degenerate bands as one, keep the passage coherent and remove the floor.
# `high_order_floor` measures the mean of $|\omega j(\omega)|^2$ over orders 40-80 relative to the spectrum's peak.

# %%
from ultrafastq.solids import harmonic_spectrum as sbe_spectrum
from ultrafastq.solids import rice_mele
from ultrafastq.solids.dephasing import high_order_floor, sbe_velocity_gauge_dephasing

eps = 2.5e-5
crossing = rice_mele(t1=0.05 + eps, t2=0.05 - eps, delta=0.0)
f2, T2c = sin2_pulse(0.003, 2)
floors, curves = {}, {}
for name, kind, T2, ppc in (("plain", "plain", 200.0, 400), ("smooth", "smooth", 200.0, 400),
                            ("subspace", "subspace", 200.0, 400), ("coherent", "plain", None, 400),
                            ("smooth, half step", "smooth", 200.0, 800)):
    r = sbe_velocity_gauge_dephasing(crossing, f2, np.linspace(0.0, T2c, 2 * ppc + 1), n_k=16, dephasing=kind, T2=T2,
                                     record_every=ppc // 400)
    floors[name] = high_order_floor(r["t"], r["current"], 0.014, orders=(40.0, 80.0))["mean"]
    if ppc == 400:
        curves[name] = sbe_spectrum(r["t"], r["current"], 0.014)
    print(f"{name:18s} floor over orders 40-80: {floors[name]:.2e}")
print(f"plain / smooth {floors['plain'] / floors['smooth']:.0f}, plain / subspace {floors['plain'] / floors['subspace']:.0f}; "
      f"smooth at half the step changes by a factor {floors['smooth, half step'] / floors['smooth']:.3f}")

fig, ax = plt.subplots()
for name in ("plain", "smooth", "subspace", "coherent"):
    q, S = curves[name]
    sel = q <= 150
    ax.semilogy(q[sel], S[sel] / S[sel & (q >= 0.5)].max(), lw=1, label=name)
ax.axvspan(40, 80, color="0.85", zorder=0)
ax.set(xlabel="harmonic order", ylabel=r"$|\omega j(\omega)|^2$ (normalized)", ylim=(1e-22, 2),
       title="Avoided crossing of 2.7 meV, $T_2$ = 200 a.u.")
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()

# %% [markdown]
# ## 3. The smooth operator against an independent band solver
#
# The Wannier-basis propagator with the smooth operator and the band-basis (Houston-gauge) solver `sbe_band_basis` of
# notebook 4.2 share no code. On the same 16 points of the Rice-Mele chain, with $T_2 = 200$ a.u. (whose bands never
# come within 25 meV of each other, so the smooth operator is the plain one there), their currents must agree within
# the sum of their own step errors, and the difference must fall at second order in the step.

# %%
from ultrafastq.solids import BandModel, sbe_band_basis

rm = rice_mele()
bm = BandModel.from_tight_binding(rm, n_tab=2048)
K16 = -0.5 * bm.period + bm.period * np.arange(16) / 16
f13, T13 = sin2_pulse(0.004, 2)
res = {}
for ppc in (150, 300):
    tt = np.linspace(0.0, T13, 2 * ppc + 1)
    rec = ppc // 150
    j_houston = -sbe_band_basis(bm, f13, tt, n_k=16, T2=200.0, record_every=rec)["j_total"] / bm.period
    j_wannier = sbe_velocity_gauge_dephasing(rm, f13, tt, k_points=K16[:, None], dephasing="smooth", T2=200.0,
                                             record_every=rec)["current"]
    res[ppc] = (j_houston, j_wannier)
scale = np.max(np.abs(res[300][0]))
diff = {ppc: np.max(np.abs(res[ppc][1] - res[ppc][0])) / scale for ppc in res}
err_w = np.max(np.abs(res[150][1] - res[300][1])) / 3 / scale
err_h = np.max(np.abs(res[150][0] - res[300][0])) / 3 / scale
print(f"difference {diff[150]:.2e} at 150 and {diff[300]:.2e} at 300 steps per cycle (ratio {diff[150] / diff[300]:.2f})")
print(f"step errors |j(dt) - j(dt/2)|/3: Wannier {err_w:.2e}, Houston {err_h:.2e}")

# %% [markdown]
# ## 4. The coherent limit
#
# With $T_2 = \infty$ (rate zero for the distance forms) every variant must reduce to the coherent SBE, and the smooth
# operator's deviation from it must be linear in $1/T_2$. The model: the Rice-Mele chain with B displaced by 2 bohr,
# on 8 points, under a one-cycle pulse.

# %%
from ultrafastq.solids import sbe_velocity_gauge

rm2 = rice_mele(separation=2.0)
f1, T1c = sin2_pulse(0.004, 1)
t1 = np.linspace(0.0, T1c, 241)
coh = sbe_velocity_gauge(rm2, f1, t1, n_k=8)["current"]
scale1 = np.max(np.abs(coh))
variants = {"plain": dict(dephasing="plain", T2=np.inf), "subspace": dict(dephasing="subspace", T2=np.inf, T1=np.inf),
            "smooth": dict(dephasing="smooth", T2=np.inf),
            "distance, equilibrium": dict(dephasing="distance", rate=lambda d: 0.0 * d),
            "distance, interband": dict(dephasing="distance", rate=lambda d: 0.0 * d, target="interband")}
limit = {name: np.max(np.abs(sbe_velocity_gauge_dephasing(rm2, f1, t1, n_k=8, **kw)["current"] - coh)) / scale1
         for name, kw in variants.items()}
for name, v in limit.items():
    print(f"{name:22s} at zero rate: {v:.1e} of max |j|")
lin = [np.max(np.abs(sbe_velocity_gauge_dephasing(rm2, f1, t1, n_k=8, dephasing="smooth", T2=T2)["current"] - coh)) / scale1
       for T2 in (1e5, 1e6)]
print(f"smooth operator at T2 = 1e5 and 1e6 a.u.: {lin[0]:.2e}, {lin[1]:.2e} (ratio {lin[0] / lin[1]:.3f})")

# %% [markdown]
# ## 5. Distance-dependent dephasing
#
# On the Monkhorst-Pack grid the orbital-basis density matrix is a lattice Fourier series; the coherence between orbital
# $a$ in cell 0 and orbital $b$ in cell $R$ decays with a rate $\gamma(|R + \tau_b - \tau_a|)$, applied by one FFT pair.
# Two targets exist: `"equilibrium"` relaxes all of $\rho$ towards the field-free ground state (Cárdenas et al.),
# `"interband"` damps only its interband part (Brown et al.). With a constant rate $\gamma$ the first is the band-basis
# operator with $T_1 = T_2 = 1/\gamma$ and the second the one with $T_2 = 1/\gamma$ alone; a rate that grows with the
# distance keeps the number of electrons.

# %% [markdown]
# The chain of sections 4, 5 and 7 as `lattice` draws it: B sits 2 bohr from A in a cell of 8 bohr
# (`separation=2.0`), so the coherence between the A and the B of one cell spans 2 bohr and that with the B of the
# cell to the left 6 bohr. A rate $\gamma(|R + \tau_b - \tau_a|)$ that grows with the distance damps the two
# differently, a constant one alike. The view's check is its Zak phase, the same on 400 and 800 momenta.

# %%
viz.mechanism(rm2, "lattice")

# %%
const = lambda d: 0.0 * d + 1 / 150.0
eq = sbe_velocity_gauge_dephasing(rm2, f1, t1, n_k=8, dephasing="distance", rate=const)["current"]
ib = sbe_velocity_gauge_dephasing(rm2, f1, t1, n_k=8, dephasing="distance", rate=const, target="interband")["current"]
ref_eq = sbe_velocity_gauge(rm2, f1, t1, n_k=8, T2=150.0, T1=150.0)["current"]
ref_ib = sbe_velocity_gauge(rm2, f1, t1, n_k=8, T2=150.0)["current"]
dev_eq = np.max(np.abs(eq - ref_eq)) / np.max(np.abs(ref_eq))
dev_ib = np.max(np.abs(ib - ref_ib)) / np.max(np.abs(ref_ib))
grow = sbe_velocity_gauge_dephasing(rm2, f1, t1, n_k=8, dephasing="distance",
                                    rate=lambda d: np.where(d >= 16.0, 2.4e-3 * (d - 16.0) / 8.0, 0.0))
dev_trace = np.max(np.abs(grow["trace"] - 1))
print(f"constant rate 1/150 a.u.: equilibrium form vs T1 = T2 = 150: {dev_eq:.1e}; interband form vs T2 = 150: {dev_ib:.1e}")
print(f"rate growing beyond two lattice constants: trace conserved to {dev_trace:.1e}")

# %% [markdown]
# ## 6. Frozen phonons: inhomogeneous dephasing
#
# A frozen optical phonon shifts the bands by a random amount $\sigma u$, $u \sim N(0, 1)$, in each realization;
# averaging the currents over realizations dephases the response. `phonon_jitter_ensemble` propagates shots at the
# Gauss-Hermite nodes of $u$ and returns the coherent average of the currents. The closed form: a crystal of isolated
# dimers (Rice-Mele with $t_2 = 0$, one two-level system of transition frequency $\omega_0$ per cell) has the linear
# response $j(t) = 2|\mu|^2\int E(t')\,S'(t - t')\,dt'$ with $S(\tau) = \sin(\omega_0\tau)\,e^{-\sigma^2\tau^2/2}$:
# Gaussian (inhomogeneous) dephasing of the free-induction decay.

# %%
from ultrafastq.solids.dephasing import phonon_jitter_ensemble

Delta, J, sep, sig = 0.06, 0.03, 2.0, 0.015
dimers = rice_mele(t1=J, t2=0.0, delta=Delta, separation=sep)
w0 = np.sqrt(Delta**2 + 4 * J**2)
E0, tc, tau = 1e-5, 100.0, 15.0


def probe(t):
    t = np.asarray(t, float)
    return E0 * np.exp(-((t - tc) ** 2) / (2 * tau**2)) * np.cos(w0 * (t - tc))


tj = np.arange(0.0, tc + 3.0 / sig + 0.5, 1.0)
kp = np.array([[0.0]])
ens = phonon_jitter_ensemble(dimers, probe, tj, shifts=[0.0, sig], kind="bands", n_shots=12, k_points=kp, record_every=2)
_, V = dimers.bands(kp)
mu = sep * np.conj(V[0, 1, 1]) * V[0, 1, 0]
tq = np.arange(0.0, tj[-1] + 1e-9, 0.05)
Eq = probe(tq)
closed = np.zeros(len(ens["t"]))
for i, ti in enumerate(ens["t"]):
    n = int(round(ti / 0.05)) + 1
    x = ti - tq[:n]
    Sp = (w0 * np.cos(w0 * x) - sig**2 * x * np.sin(w0 * x)) * np.exp(-0.5 * sig**2 * x**2)
    closed[i] = 2 * abs(mu) ** 2 * np.trapezoid(Eq[:n] * Sp, tq[:n])
scale_j = np.max(np.abs(closed))
err_jit = np.max(np.abs(ens["current"] - closed)) / scale_j
one = [sbe_velocity_gauge_dephasing(dimers, probe, np.arange(0.0, tj[-1] + 0.25, dt), k_points=kp, record_every=rec)["current"]
       for dt, rec in ((1.0, 2), (0.5, 4))]
step_err = np.max(np.abs(one[0] - one[1])) * 4 / 3 / scale_j
print(f"{len(ens['nodes'])} Gauss-Hermite shots; ensemble against the closed form: {err_jit:.2e} of the peak "
      f"(step error of one shot {step_err:.2e})")

fig, ax = plt.subplots()
ax.plot(ens["t"], closed / scale_j, lw=3, alpha=0.4, label="closed form (Gaussian dephasing)")
ax.plot(ens["t"], ens["current"] / scale_j, "--", lw=1, label="phonon-jitter ensemble, 12 shots")
ax.plot(ens["t"], one[0] / scale_j, lw=0.6, color="0.5", label="one undistorted shot")
ax.set(xlabel="time (a.u.)", ylabel="current (normalized)", title="Inhomogeneous dephasing of a dimer crystal")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 7. Per-site jitter in a supercell
#
# The ensemble of section 6 shifts every cell alike. Uncorrelated local phonons give each site its own shift, which
# breaks the translation symmetry and mixes crystal momenta: a $k$-space ensemble cannot describe it. `sbe_supercell`
# propagates the density matrix of a real-space supercell of $N$ cells (Peierls phases, a boundary twist that selects
# the points of the Monkhorst-Pack grid); without disorder it is the $k$-space SBE on that grid, here with the subspace
# operator in both. `supercell_jitter_ensemble` draws on-site shifts per site (`correlation="site"`), one shift for
# every site (`"global"`, the ensemble of section 6), or shifts correlated over a length $\xi$ in cells
# (`correlation=xi`): the Gaussian $e^{-d^2/2\xi^2}$ folded onto the periodic supercell, a sum over its images that
# is positive semi-definite by construction (`supercell.periodic_gaussian_correlation`). It returns the spectrum of
# the averaged current (coherent) and the average of the shots' spectra (incoherent). In a 15-cell supercell the
# per-site jitter self-averages: each shot already holds many independent sites, the shots look alike, and the
# coherent emission keeps almost all of its power. The longer the correlation, the fewer independent regions a shot
# holds and the more power the coherent emission loses; one global shift per shot dephases it strongly.

# %%
from ultrafastq.solids import Supercell, sbe_supercell, supercell_jitter_ensemble

f14, T14 = sin2_pulse(0.003, 2)
t14 = np.arange(0.0, T14, 0.5)
supercell_dev = {}
for N in (5, 6):
    ref_k = sbe_velocity_gauge_dephasing(rm2, f14, t14, dephasing="subspace", T2=300.0, tolerance=1e-8, n_k=N)["current"]
    cell = sbe_supercell(Supercell(rm2, N), f14, t14, T2=300.0, tolerance=1e-8)["current"]
    supercell_dev[N] = np.max(np.abs(cell - ref_k)) / np.max(np.abs(ref_k))
    print(f"{N} cells (twist {'0' if N % 2 else 'pi'}): supercell against the k-space SBE {supercell_dev[N]:.1e}")
from ultrafastq.solids.supercell import periodic_gaussian_correlation

C15 = periodic_gaussian_correlation(15, 2.0)
d_min = np.minimum(np.arange(15), 15 - np.arange(15))                  # minimum-image distances (cells)
c_eig, c_dev = np.linalg.eigvalsh(C15).min(), np.max(np.abs(C15[0] - np.exp(-d_min**2 / (2 * 2.0**2))))
print(f"xi = 2 cells on 15 cells: smallest eigenvalue {c_eig:.1e}; largest deviation from exp(-d^2 / 2 xi^2) {c_dev:.1e}")
coherence = {}
labels = {"site": "per site", 2.0: "xi = 2 cells", 5.0: "xi = 5 cells", "global": "global"}
for corr, label in labels.items():
    e = supercell_jitter_ensemble(rm2, f14, t14, n_cells=15, shifts=[0.004, -0.004], correlation=corr, n_shots=8, seed=2,
                                  omega=0.014, T2=300.0, tolerance=1e-8)
    qo = np.asarray(e["orders"])
    coherence[corr] = [np.interp(h, qo, e["spectrum_coherent"]) / np.interp(h, qo, e["spectrum_incoherent"]) for h in (1, 3, 5)]
    print(f"{label:12s} jitter ({e['n_shots']} shots, 15 cells): coherent / incoherent power at H1, H3, H5 = "
          + ", ".join(f"{x:.3f}" for x in coherence[corr]))

# %% [markdown]
# At H3 the coherent emission keeps 99.1 % of the power with per-site jitter, 96.1 % and 89.9 % with correlation
# lengths of 2 and 5 cells, and 37.8 % with one global shift per shot.

# %% [markdown]
# ## Checks
#
# The thresholds of the validation records `riveradean2024bloch` and `engines_dephasing`: dephasing raises the comb
# contrast by more than a decade; the plain operator's floor lies more than ten times above the smooth and subspace
# ones, and the smooth floor changes by less than 25 % at half the step; the smooth Wannier propagator agrees with the
# Houston solver within their step errors, with a second-order ratio of 3 to 5.5; every variant has the coherent limit
# within $10^{-12}$ and the smooth deviation is linear in $1/T_2$; the constant-rate distance forms are the uniform
# operators within $10^{-12}$; the jitter ensemble meets the closed form within 1.5 times the step error plus $10^{-4}$;
# the supercell reproduces the $k$-space SBE within $10^{-11}$ (record `xuv_tdcis_and_sbe_methods`); per-site jitter keeps
# more than 95 % of the coherent H3 power where a global shift keeps less than 60 %, correlated jitter lies in between
# and loses more with a longer correlation, and its correlation matrix is positive semi-definite and within $10^{-3}$
# of the Gaussian.

# %%
assert contrast["T2 = 1 fs"] > contrast["no dephasing"] + 1.0
assert floors["plain"] > 10 * floors["smooth"] and floors["plain"] > 10 * floors["subspace"]
assert abs(floors["smooth, half step"] / floors["smooth"] - 1) < 0.25
assert diff[300] <= err_w + err_h and 3.0 < diff[150] / diff[300] < 5.5
assert max(limit.values()) < 1e-12 and 9.5 < lin[0] / lin[1] < 10.5
assert dev_eq < 1e-12 and dev_ib < 1e-12 and dev_trace < 1e-12
assert err_jit < 1.5 * step_err + 1e-4
assert max(supercell_dev.values()) < 1e-11
assert coherence["site"][1] > 0.95 and coherence["global"][1] < 0.6
assert coherence["site"][1] > coherence[2.0][1] > coherence[5.0][1] > coherence["global"][1]
assert c_eig > -1e-12 and c_dev < 1e-3
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A dephasing time of a femtosecond turns the coherent continuum into a comb of harmonics.
# - Near a band crossing the plain band-basis operator breaks the coherent passage and raises a spurious floor; the
#   smooth (Thümmler et al.) and subspace operators remove it and keep the right coherent limit.
# - Distance-dependent dephasing in the Wannier basis reduces to the uniform operator for a constant rate, and a
#   frozen-phonon ensemble is inhomogeneous dephasing, both checked against closed forms.
# - A real-space supercell carries per-site disorder: uncorrelated local jitter self-averages in a large cell, a global
#   shift dephases the coherent emission, and jitter correlated over a few cells lies in between.
# - Next: interactions between the electron and the hole, [4.6 Excitons](06_excitons.ipynb). Decoherence of the
#   emitted light itself is the subject of [chapter 5](../05_propagation_and_decoherence/README.md).
