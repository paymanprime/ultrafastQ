# %% [markdown]
# H$_2^+$ is the molecule with one electron: no single-active-electron model is needed, and its energies are known
# to many digits. The library treats linear molecules in the partial-wave basis of the 3D solver
# (`tdse3d.molecular`). Point charges $Z_k$ at $z_k$ on the molecular axis give, by the Laplace expansion,
#
# $$V(r,\theta) = \sum_\lambda V_\lambda(r)\,P_\lambda(\cos\theta), \qquad
# V_\lambda(r) = -\sum_k Z_k\,\mathrm{sign}(z_k)^\lambda\,\frac{\min(r,|z_k|)^\lambda}{\max(r,|z_k|)^{\lambda+1}},$$
#
# an exact expansion whose terms couple the partial waves $l$ and $l'$ through $\langle l\,m|P_\lambda|l'\,m\rangle$.
# For a molecule aligned with the field $m$ is still conserved; for a tilted one it is not
# (`tdse3d.molecular_tilted`). This notebook builds H$_2^+$ at its equilibrium distance $R = 2$ bohr, checks its
# energies against the exact values and against PySCF, and shows what its harmonic spectrum looks like.
#
# **You will learn**
# - the multipole expansion and the angular matrices, and their checks;
# - why the energy converges from both sides (the $l$ truncation is variational, the Numerov grid overbinds at the
#   nuclear cusps) and how to refine $l_{\max}$ and $\Delta r$ together;
# - the independent check by PySCF (`linear_molecule_from_pyscf`), the electron density of the two lowest states;
# - the split propagator's order, tilted molecules with every $m$, and the dips of the multi-trajectory spectrum.
#
# Library modules used: `ultrafastq.tdse3d` (`molecular`, `molecular_structure`, `molecular_tilted`, `pulses`,
# `propagate`), `ultrafastq.benchmarks.runner` (stored runs), `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from scipy.special import eval_legendre, sph_harm_y
from ultrafastq.tdse3d.molecular import (H2PLUS_R2, axial_multipoles, legendre_matrix, molecular_bound_states,
                                         molecular_tdse_run)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
print("exact electronic energies at R = 2 bohr (arXiv:1705.03608, Olivares-Pilon and Turbiner;",
      uq.provenance.status_of("1705.03608") + "):", {k: round(v, 7) for k, v in H2PLUS_R2.items()})

# %% [markdown]
# ## 1. The multipoles and the angular matrices
#
# For two charges on the axis (here a heteronuclear pair, 1 and 0.6 at $z = \pm1$, to keep the odd multipoles) the
# series summed to $\lambda = 120$ reproduces the direct two-centre Coulomb potential, inside and outside $r = 1$.
# `legendre_matrix(l_max, lam, m)` is $\langle l\,m|P_\lambda|l'\,m\rangle$; its $\lambda = 1$ off-diagonal is the
# dipole coupling of the atomic propagator.

# %%
from ultrafastq.tdse3d.propagate import coupling_coefficients

centres = [(1.0, 1.0), (-1.0, 0.6)]
series_dev = 0.0
for r_, th in ((3.0, 0.7), (0.6, 2.1), (1.7, 1.2)):
    V = axial_multipoles(np.array([r_]), centres, 120)[:, 0]
    series = float(sum(V[lam] * eval_legendre(lam, np.cos(th)) for lam in range(121)))
    x, z = r_ * np.sin(th), r_ * np.cos(th)
    direct = -sum(Zk / np.hypot(x, z - zk) for zk, Zk in centres)
    series_dev = max(series_dev, abs(series - direct))
    print(f"r = {r_}, theta = {th}: series {series:.12f}, direct {direct:.12f}")
P1 = legendre_matrix(12, 1)
angular_dev = max(float(np.max(np.abs(np.diag(P1, 1) - coupling_coefficients(12)))),
                  float(np.max(np.abs(legendre_matrix(8, 0) - np.eye(9)))),
                  abs(legendre_matrix(8, 2)[0, 2] - 1 / np.sqrt(5)))
print(f"angular matrices: <l|P1|l+1> against the dipole couplings, P0 = 1, <0|P2|2> = 1/sqrt 5: {angular_dev:.1e}")

# %% [markdown]
# The molecule of this notebook as a scenario, drawn from its plain data: H$_2^+$ at $R = 2$ bohr, aligned with the
# field, in the molecular 3D TDSE (partial waves to 50), driven at 780 nm and $2\times10^{14}$ W/cm² for five
# cycles, the first of §4's stored runs; its detector is unstated (?), as the scenario records none. The scenario's
# kind is the aligned molecule, so §3's tilted molecule is not drawn.

# %%
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec

Scenario(DriverSpec("coherent", 2e14, omega_au=45.5634 / 780.0, n_cycles=5.0),
         TargetSpec("molecule", "H2+", "tdse3d", {"R_bohr": 2.0, "l_max": 50}), label="aligned H2+ at R = 2").draw()

# %% [markdown]
# ## 2. The ground state from both sides
#
# `molecular_bound_states(centres, l_max, dr, r_max, parity)` solves the coupled radial equations by shift-invert
# (`parity=+1` keeps the even $l$ of the gerade states of a homonuclear molecule). Two errors of opposite sign meet:
# truncating $l$ is variational (the energy too high, falling with $l_{\max}$), while the Numerov scheme is not
# variational and overbinds at the nuclear cusps ($r = R/2$), which a larger $l_{\max}$ resolves ever more sharply.
# Raising $l_{\max}$ on a coarse grid therefore drives the energy *below* the exact value. Refined together they
# converge: $10^{-6}$ hartree at $l_{\max} = 40$, $\Delta r = 0.00625$ bohr.

# %%
h2p = [(1.0, 1.0), (-1.0, 1.0)]
table = {}
spacings = (0.05, 0.025, 0.0125, 0.00625)
for l_max in (10, 20, 30, 40):
    for dr in spacings:
        E = molecular_bound_states(h2p, l_max=l_max, dr=dr, r_max=25.0, n_states=1, sigma=-1.3, parity=+1)["energies"][0]
        table[(l_max, dr)] = E - H2PLUS_R2["1s_sigma_g"]
print("E(1s sigma_g) - E_exact (hartree):")
print(f"{'l_max':>5s}" + "".join(f"{'dr ' + str(d):>12s}" for d in spacings))
for l_max in (10, 20, 30, 40):
    print(f"{l_max:5d}" + "".join(f"{table[(l_max, d)]:+12.2e}" for d in spacings))
E_u = molecular_bound_states(h2p, l_max=30, dr=0.0125, r_max=40.0, n_states=1, sigma=-0.8, parity=-1)["energies"][0]
print(f"2p sigma_u at l_max 30, dr 0.0125: {E_u:.7f} ({E_u - H2PLUS_R2['2p_sigma_u']:+.1e} hartree)")

# %% [markdown]
# PySCF is the independent code: for one electron its restricted open-shell Hartree-Fock is exact within the Gaussian
# basis, and it converges from above as the basis grows (`linear_molecule_from_pyscf`, which also returns the point
# charges in the form of `tdse3d.molecular`).

# %%
from pyscf import lib as pyscf_lib
from ultrafastq.tdse3d.molecular_structure import linear_molecule_from_pyscf

pyscf_err = {}
with pyscf_lib.with_omp_threads(1):                                  # the same bits in every run
    for basis in ("cc-pvdz", "aug-cc-pvtz", "aug-cc-pvqz", "aug-cc-pv5z"):
        mol = linear_molecule_from_pyscf([("H", 1.0), ("H", -1.0)], charge=1, basis=basis)
        pyscf_err[basis] = mol["e_electronic"] - H2PLUS_R2["1s_sigma_g"]
        print(f"PySCF {basis:12s}: E - E_exact = {pyscf_err[basis]:+.2e} hartree")
print("point charges for tdse3d.molecular:", mol["centres"])
grid_vs_pyscf = table[(40, 0.00625)] - pyscf_err["aug-cc-pv5z"]
print(f"partial-wave grid (l_max 40, dr 0.00625) against aug-cc-pV5Z: {grid_vs_pyscf:+.1e} hartree")

# %% [markdown]
# The electron density $|\psi(x, z)|^2$ of the two lowest states, assembled from the partial waves,
# $\psi = \sum_l \varphi_l(r)/r\;Y_{l0}(\theta)$: the bonding $1s\sigma_g$ piles charge between the nuclei, the
# antibonding $2p\sigma_u$ has a node there.

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
xs = np.linspace(-4, 4, 160)                                          # an even count: no point at r = 0
X, Z = np.meshgrid(xs, xs)
Rg, Th = np.hypot(X, Z), np.arctan2(np.abs(X), Z)
for ax, (parity, name, sigma, r_max) in zip(axes, ((+1, r"$1s\sigma_g$", -1.3, 25.0), (-1, r"$2p\sigma_u$", -0.8, 40.0))):
    st = molecular_bound_states(h2p, l_max=20, dr=0.025, r_max=r_max, n_states=1, sigma=sigma, parity=parity)
    ls, r = st["l_values"], st["r"]
    phi = st["states"][:, 0].reshape(ls.size, r.size)
    psi = sum(np.interp(Rg, r, phi[i], left=0.0) / Rg * np.real(sph_harm_y(l, 0, Th, 0.0))
              for i, l in enumerate(ls))
    im = ax.pcolormesh(X, Z, psi**2 / np.max(psi**2), shading="auto", cmap="viridis")
    ax.plot([0, 0], [-1, 1], "w+", ms=10)
    ax.set(aspect="equal", xlabel="x (bohr)", ylabel="z (bohr, the molecular axis)",
           title=f"{name}: E = {st['energies'][0]:.5f} hartree")
colorbar = fig.colorbar(im, ax=axes, label="density (normalized)")

# %% [markdown]
# ## 3. Propagation
#
# `molecular_tdse_run` propagates with the atomic split step plus the anisotropic part of the potential, which at
# every radius is a real symmetric matrix in $l$, diagonalized once and applied exactly. The ground state propagated
# without a field must only turn its phase, $e^{-iEt}$. The scheme is second order, but the cusps make the commutator
# with the kinetic energy large, so the phase error reaches its factor 4 per halving only below the steps of this
# cell: the observed order is 1.3 and 1.7 here, and 1.9 and 2.0 over the next two halvings (the check
# `molecules/split_propagator_converges` of the validation suite runs them). The production runs use
# $\Delta t = 0.025$, where the phase drifts 0.04 rad in 20 a.u., an energy offset of 2 mHa.

# %%
phase_err = []
for dt in (0.05, 0.025, 0.0125):
    ff = molecular_tdse_run(h2p, None, l_max=30, dr=0.05, r_abs=20.0, width=10.0, dt=dt, field_free_time=20.0)
    phase_err.append(abs(np.angle(ff["overlap"] * np.exp(1j * ff["energy"] * 20.0))))
    print(f"dt = {dt:6.4f}: phase error after 20 a.u. {phase_err[-1]:.4f} rad, |overlap| = {abs(ff['overlap']):.8f}")
print(f"ratios per halving: {phase_err[0] / phase_err[1]:.2f}, {phase_err[1] / phase_err[2]:.2f} "
      f"(observed orders {np.log2(phase_err[0] / phase_err[1]):.2f}, {np.log2(phase_err[1] / phase_err[2]):.2f}; second order: 4)")

# %% [markdown]
# A molecule tilted by $\theta$ against the field couples $m$ to $m \pm 1$: `tilted_molecule_run` carries every
# channel $(l, m)$. Its rotational invariance is the check: hydrogen (one centre at the origin) must give the same
# dipole along the field at any tilt, and none across it. (The tilt dependence of H$_2^+$'s two-centre minimum is
# documented as not following $kR\cos\theta = \pi$ at 20 degrees, the 400-sample bunching runs: the aligned case is the
# one this chapter certifies.)

# %%
from ultrafastq.tdse3d.molecular_tilted import tilted_molecule_run
from ultrafastq.tdse3d.pulses import TwoColourPulse

short = TwoColourPulse(0.03, 0.057, 0.5, ramp_cycles=0.25)
kwt = dict(l_max=5, dr=0.12, r_abs=15.0, width=8.0, dt=0.05, pts_per_cycle=60, sigma=-0.6, m_max=5)
aligned = tilted_molecule_run([(0.0, 1.0)], short, 0.0, **kwt)
tilted = tilted_molecule_run([(0.0, 1.0)], short, 0.9, **kwt)
tilt_dev = max(float(np.max(np.abs(aligned["dipole_parallel"] - tilted["dipole_parallel"]))),
               float(np.max(np.abs(tilted["dipole_perpendicular"]))))
print(f"l <= {tilted['l_max']}, |m| <= {tilted['m_max']}: tilt 0 against 0.9 rad, largest difference {tilt_dev:.1e}")

# %% [markdown]
# ## 4. Harmonics of aligned H$_2^+$
#
# The library stores two five-cycle 3D runs of aligned H$_2^+$ at 780 nm ($l_{\max} = 50$, 2.5 minutes each), at
# $2\times10^{14}$ and $2.6\times10^{14}$ W/cm². In such spectra the short and long trajectories interfere, and the
# deepest dip among the odd harmonics moves when the intensity changes: a dip there is not yet a structural minimum.
# The single-trajectory analysis of the showcase (10.15) isolates the two-centre minimum.

# %%
from ultrafastq.benchmarks.runner import data_path


def odd_harmonic_peaks(path):
    d = np.load(path)
    t, w = d["t"], float(d["omega"])
    D = np.fft.rfft((d["dipole_molecule"] - d["dipole_molecule"].mean()) * np.hanning(t.size))
    om = 2 * np.pi * np.fft.rfftfreq(t.size, t[1] - t[0])
    S = om**4 * np.abs(D) ** 2                                            # the dipole acceleration's power
    qs = np.arange(11, 43, 2)
    return qs, np.array([S[(om / w > q - 0.4) & (om / w < q + 0.4)].max() for q in qs]), float(d["intensity_wcm2"])


fig, ax = plt.subplots()
deepest = {}
for name in ("h2plus_r2_hhg.npz", "h2plus_r2_hhg_2p6e14.npz"):
    qs, peaks, inten = odd_harmonic_peaks(data_path(f"ultrafastq/benchmarks/data/h2plus/{name}"))
    depth = peaks[1:-1] / np.sqrt(peaks[:-2] * peaks[2:])                  # each harmonic against its neighbours
    deepest[inten] = int(qs[1:-1][np.argmin(depth)])
    ax.semilogy(qs, peaks / peaks.max(), "o-", label=f"{inten:.1e} W/cm$^2$ (deepest dip H{deepest[inten]})")
ax.set(xlabel="harmonic order", ylabel="odd-harmonic peak (normalized)", title="Aligned H$_2^+$, five cycles, 780 nm")
ax.legend()
fig.tight_layout()
print("deepest dip:", {f"{k:.1e} W/cm^2": f"H{v}" for k, v in deepest.items()})

# %% [markdown]
# The two-centre interference that a structural minimum would come from, as the `two_centre` view draws it for
# H$_2^+$ at $R = 2$ in §4's field (780 nm, $2\times10^{14}$ W/cm²): the recombination dipole of the $\sigma_g$
# orbital in the plane-wave model with its zero at $kR = \pi$, and where that zero falls on the harmonic orders. Its
# badge reads "caution": with $\Omega = I_p + k^2/2$ the minimum's order, H40.0, lies within 10 % of the cutoff,
# H41.5. In the 3D spectra above it is masked by the interference of the short and long trajectories; 10.15 isolates
# it.

# %%
viz.mechanism(name="two_centre", R=2.0, omega=45.5634 / 780.0, intensity_wcm2=2e14)

# %% [markdown]
# ## Checks
#
# The multipole series ($10^{-9}$) and the angular matrices ($10^{-12}$); the converged ground state within
# $10^{-5}$ hartree, overbinding on a coarse grid at large $l_{\max}$, and the $2p\sigma_u$ state within $10^{-4}$;
# PySCF converging from above and meeting the grid within $2\times10^{-5}$; the propagator's phase error at second
# order; rotational invariance of the tilted solver; the dips moving with the intensity.

# %%
assert series_dev < 1e-9 and angular_dev < 1e-12
assert abs(table[(40, 0.00625)]) < 1e-5 and table[(40, 0.05)] < 0 and table[(20, 0.05)] < 0
assert abs(E_u - H2PLUS_R2["2p_sigma_u"]) < 1e-4
errs = list(pyscf_err.values())
assert all(e > 0 for e in errs) and all(x > y for x, y in zip(errs, errs[1:])) and abs(grid_vs_pyscf) < 2e-5
assert phase_err[0] > phase_err[1] > phase_err[2] and phase_err[1] / phase_err[2] > 2.5 and phase_err[2] < 0.02
assert tilt_dev < 1e-10
assert len(set(deepest.values())) == 2
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Linear molecules enter the partial-wave solver through exact multipoles; H$_2^+$ at $R = 2$ comes within
#   $2\times10^{-6}$ hartree of the exact energy once $l_{\max}$ and $\Delta r$ are refined together, and agrees with
#   PySCF.
# - Aligned molecules conserve $m$; tilted ones run in all $(l, m)$ channels.
# - Multi-trajectory spectra have dips that move with intensity; the structural two-centre minimum needs one
#   trajectory (10.15).
# - The library has no single-active-electron potential for many-electron molecules (bare point charges cannot
#   screen); those go through PySCF, Dyson orbitals and molecular channels (10.13).
