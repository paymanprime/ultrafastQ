# %% [markdown]
# Molecules with many electrons have no single-active-electron potential in the library (bare point charges cannot
# screen; 10.12). They enter through quantum chemistry: PySCF (an optional dependency, installed here) supplies the
# orbitals and correlated states, and the library turns them into the objects of strong-field and attosecond
# physics:
#
# - **Dyson orbitals** $\phi_f(\mathbf r) = \sqrt N\,\langle\Psi^f_{N-1}|\Psi_N(\mathbf r, \dots)\rangle$, the amplitude
#   of removing an electron and leaving the cation in state $f$; their squared norms (pole strengths) obey a sum rule;
# - **plane-wave transition dipoles** $\langle\mathbf k|\mathbf r|\phi\rangle$, the recombination or ionization
#   dipoles of the strong-field approximation, where two-centre interference shows up as zeros;
# - **orientation averages** on Lebedev rules, for molecules that are not aligned;
# - **circular dichroism**, of the photoelectrons (CDAD, PECD) and of the bound excitations (rotatory strengths);
# - **molecular channels**: TDCIS for molecules, with Koopmans holes of a single-centre Hartree-Fock (haCC style).
#
# **You will learn** what each of these computes, the check that anchors it, and where the method stops: the
# plane-wave approximation predicts no PECD for randomly oriented chiral molecules, and the single-centre expansion
# converges slowly for nuclei off the centre.
#
# Library modules used: `ultrafastq.tdse3d.molecular_dyson`, `ultrafastq.semiclassical.qrs_molecular`,
# `ultrafastq.manybody` (`molecular_channels`, `hartree_fock`, `tdcis`), `ultrafastq.viz`.

# %%
import json
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from pyscf import lib as pyscf_lib
from ultrafastq.tdse3d.molecular_dyson import (build_molecule, dyson_orbitals, orbital_dipole, orientation_average,
                                               orientations, photoelectron_dichroism, rotatory_strengths)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
pyscf_lib.num_threads(1)                    # one OpenMP thread: PySCF's sums in the same order in every run
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Dyson orbitals of H$_2$
#
# `dyson_orbitals(mol, method="fci")` solves the neutral and the cation by full configuration interaction in the
# canonical orbitals of the neutral; `method="koopmans"` takes the occupied Hartree-Fock orbitals (pole strength 1,
# ionization energy $-\varepsilon$). Correlation and relaxation lower the pole strengths below one; summed over all
# cation states they give the number of electrons of the removed spin, $N/2 = 1$ for H$_2$, exactly in any basis.

# %%
h2 = build_molecule([("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))], basis="cc-pvdz")
fci = dyson_orbitals(h2, method="fci", n_states=10)
koop = dyson_orbitals(h2, method="koopmans", n_states=1)
EV = 27.211386245988
print(f"first cation state: IE {fci['ionization_energies'][0]:.5f} hartree ({fci['ionization_energies'][0] * EV:.2f} eV), "
      f"pole strength {fci['pole_strengths'][0]:.4f}; Koopmans {koop['ionization_energies'][0]:.5f} hartree")
print("pole strengths of the ten lowest cation states:", np.array2string(fci["pole_strengths"], precision=4))
sum_rule = float(fci["pole_strengths"].sum())
print(f"sum = {sum_rule:.15f} (N/2 = 1)")

# %% [markdown]
# The measurement of §4 as a setup: one photon of circular light (grey: the photoelectron's momentum, $k = 1$ a.u.,
# is a parameter of the analysis) ionizes the HOMO of hydrogen peroxide, drawn with `dyson_orbitals` (Koopmans,
# 6-31G, dihedral angle 111°), and the angular distributions for the two helicities are compared at a fixed
# orientation (CDAD) and averaged over orientations (PECD), drawn with `photoelectron_dichroism`.

# %%
viz.setup(viz.optics.element("circular photon", glyph="laser_pulse", gives=("driver",)),
          viz.modelled("H₂O₂ HOMO", by="ultrafastq.tdse3d.molecular_dyson.dyson_orbitals", glyph="molecule",
                       takes=("driver",), gives=("electron",), method="koopmans", basis="6-31g", dihedral="111°"),
          viz.modelled("CDAD and PECD analysis", by="ultrafastq.tdse3d.molecular_dyson.photoelectron_dichroism",
                       glyph="vmi", takes=("electron",), gives=("signal",), k=1.0, degree=31))

# %% [markdown]
# ## 2. Plane-wave dipoles and two-centre zeros
#
# `orbital_dipole` gives $\langle\mathbf k|\mathbf r|\phi\rangle = (2\pi)^{-3/2}\,i\nabla_k\tilde\phi(\mathbf k)$ from
# PySCF's analytic Fourier transform of the Gaussian basis; a direct quadrature of $\int e^{-i\mathbf k\cdot\mathbf r}
# \mathbf r\,\phi\,d^3r$ on PySCF's integration grid checks it.

# %%
from pyscf.dft import gen_grid

c_dyson = fci["ao_coefficients"][0]
grids = gen_grid.Grids(h2)
grids.level = 7
grids.build()
phi_grid = h2.eval_gto("GTOval", grids.coords) @ c_dyson
dipole_dev = 0.0
for k in (np.array([0.3, -0.2, 0.5]), np.array([1.2, 0.4, -0.9])):
    quad = np.sum(grids.weights[:, None] * grids.coords * (phi_grid * np.exp(-1j * grids.coords @ k))[:, None],
                  axis=0) / (2 * np.pi) ** 1.5
    analytic = orbital_dipole(h2, c_dyson, k)[0]
    dipole_dev = max(dipole_dev, float(np.max(np.abs(analytic - quad)) / np.max(np.abs(quad))))
print(f"analytic transform against the grid quadrature: {dipole_dev:.1e}")

# %% [markdown]
# For a two-centre orbital $\chi(\mathbf r - \mathbf R/2) \pm \chi(\mathbf r + \mathbf R/2)$ the plane wave sees the
# two centres with the phase difference $\mathbf k\cdot\mathbf R$: the dipole of a $\sigma_g$ orbital vanishes at
# $kR\cos\theta = \pi$ in the velocity form (a double slit), with $\theta$ the angle between the molecular axis and
# the electron's momentum. `semiclassical.qrs_molecular` builds such LCAO orbitals and finds the zeros; this is the
# picture behind the two-centre minimum of the showcase (10.15), which the 3D TDSE then tests.

# %%
from ultrafastq.semiclassical import qrs_molecular as qm

R = 2.0
sigma_g = qm.two_centre_orbital(R, 1.0, parity="g", radial="slater")      # hydrogen 1s functions on both centres
ks = np.linspace(0.05, 4.0, 400)
zero_dev = 0.0
fig, ax = plt.subplots()
for theta in (0.0, 0.4, 0.8):
    d_par, _ = qm.channel_dipole(sigma_g, ks, [theta], form="velocity", Ip=1.1)
    ax.semilogy(ks, np.abs(d_par[:, 0]), label=fr"$\theta$ = {theta} rad")
    zero = qm.dipole_zeros(sigma_g, theta, (0.3, 4.0), form="velocity", Ip=1.1)[0]
    zero_dev = max(zero_dev, abs(zero * R * np.cos(theta) - np.pi))
    ax.axvline(np.pi / (R * np.cos(theta)), color="k", lw=0.6, ls=":")
ax.set(xlabel="electron momentum k (a.u.)", ylabel=r"$|d_\parallel(k)|$ (velocity form)", ylim=(1e-4, None),
       title=r"$\sigma_g$ of H$_2^+$ (R = 2): zeros at $kR\cos\theta = \pi$")
ax.legend()
fig.tight_layout()
print(f"zeros against k R cos(theta) = pi: largest deviation {zero_dev:.1e}")

# %% [markdown]
# The same zero as the `two_centre` view draws it for the $\sigma_g$ of hydrogen 1s functions at $R = 2$ (the
# hydrogenic model, $I_p = 1.1$): the velocity-form recombination dipole with its zero at $kR = \pi$, and $|d|^2$ of
# its plane-wave model against the harmonic order, with the minimum that zero makes; the orders and the cutoff
# (H136.1) are those of the view's default drive, 1600 nm and $10^{14}$ W/cm², which this notebook does not use. The
# view draws the molecule aligned with the field, $\theta = 0$, the first curve above.

# %%
viz.mechanism(name="two_centre", R=2.0, Ip=1.1, model="hydrogenic")

# %% [markdown]
# ## 3. Orientation averages
#
# `orientations(degree)` returns the directions of a Lebedev rule with weights adding to one (exact for spherical
# harmonics up to that degree), or, with `n_gamma`, full rotations. Two closed forms: $\langle(\hat n\cdot\hat e)^2
# \rangle = 1/3$ and $\langle(\hat n\cdot\hat e)^4\rangle = 1/5$. `axis_distribution_average` does the same for an
# aligned distribution of the axis.

# %%
n_dirs, w_dirs = orientations(17)
e = np.array([0.3, -0.5, 0.81])
e /= np.linalg.norm(e)
avg2 = float(orientation_average((n_dirs @ e) ** 2, w_dirs))
avg4 = float(orientation_average((n_dirs @ e) ** 4, w_dirs))
print(f"{len(w_dirs)} Lebedev directions: <(n.e)^2> = {avg2:.15f}, <(n.e)^4> = {avg4:.15f}")

# %% [markdown]
# ## 4. Circular dichroism
#
# Hydrogen peroxide (O-O 1.452 Å, O-H 0.965 Å, O-O-H 100°) is chiral for a dihedral angle between 0 and 180°. One
# photon of circular light ionizing its HOMO in the plane-wave approximation: at a fixed orientation the angular
# distributions for the two helicities differ strongly (circular dichroism in the angular distribution, CDAD).
# Averaged over orientations the difference must vanish for *any* orbital, chiral or not (the helicity-odd part is
# a flux of a curl through a sphere), so photoelectron circular dichroism (PECD) of randomly oriented chiral molecules
# needs the continuum's interaction with the molecule (Dreissigacker and Lein, Phys. Rev. A 89, 053406 (2014)): a
# limit of the plane-wave model that `photoelectron_dichroism` exhibits.
#
# Bound-state circular dichroism has no such cancellation: `rotatory_strengths` gives the rotatory strengths of the
# lowest singlet excitations (Tamm-Dancoff on Hartree-Fock), in the length form and in the velocity form, which does
# not depend on the gauge origin. Mirror images have opposite strengths; the planar cis and trans forms none.

# %%
def h2o2(phi_deg, mirror=False):
    """H2O2 in angstrom: O-O along x, dihedral angle phi (mirror: z -> -z)."""
    roo, roh, ang = 1.452, 0.965, np.deg2rad(100.0)
    O1, O2 = np.array([-roo / 2, 0, 0]), np.array([roo / 2, 0, 0])
    ph = np.deg2rad(phi_deg) / 2
    d1 = np.array([np.cos(ang), np.sin(ang) * np.cos(-ph), np.sin(ang) * np.sin(-ph)])
    d2 = np.array([-np.cos(ang), np.sin(ang) * np.cos(ph), np.sin(ang) * np.sin(ph)])
    xyz = np.array([O1, O2, O1 + roh * d1, O2 + roh * d2])
    if mirror:
        xyz[:, 2] *= -1
    return [(s, tuple(v)) for s, v in zip("OOHH", xyz)]


t0 = time.perf_counter()
mol = build_molecule(h2o2(111.0), basis="6-31g", unit="Angstrom")
homo = dyson_orbitals(mol, method="koopmans", n_states=1)["ao_coefficients"][0]
pecd = photoelectron_dichroism(mol, homo, 1.0, degree=31, n_gamma=16, n_theta=7)
print(f"HOMO of H2O2 at k = 1 a.u.: CDAD at a fixed orientation {pecd['dichroism_fixed']:.2f}; averaged over "
      f"{pecd['n_orientations']} orientations {pecd['dichroism_averaged']:.1e}")

rs = rotatory_strengths(mol, nstates=6)
rs_far = rotatory_strengths(mol, nstates=6, origin=(3.0, -2.0, 1.0))
rs_mirror = rotatory_strengths(build_molecule(h2o2(111.0, mirror=True), basis="6-31g", unit="Angstrom"), nstates=6)
rs_trans = rotatory_strengths(build_molecule(h2o2(180.0), basis="6-31g", unit="Angstrom"), nstates=6)
origin_dev = float(np.max(np.abs(rs["R_velocity"] - rs_far["R_velocity"])))
mirror_dev = float(np.max(np.abs(rs_mirror["R_velocity"] + rs["R_velocity"])))
achiral = float(np.max(np.abs(rs_trans["R_velocity"])))
print(f"{'E (eV)':>8s} {'R velocity':>11s} {'R length':>10s}   (a.u.; {time.perf_counter() - t0:.0f} s)")
for E, Rv, Rl in zip(rs["energies"], rs["R_velocity"], rs["R_length"]):
    print(f"{E * EV:8.2f} {Rv:+11.4f} {Rl:+10.4f}")
print(f"velocity form: origin moved {origin_dev:.0e}; mirror image {mirror_dev:.0e}; trans form {achiral:.0e}")

# %% [markdown]
# ## 5. Molecular channels
#
# `manybody.molecular_channels` carries TDCIS to linear molecules in the style of haCC (Majety, Zielinski and
# Scrinzi, New J. Phys. 17, 063002 (2015); Chundayil, Majety and Scrinzi, Comput. Phys. Commun. 303, 109279 (2024)):
# a single-centre expansion of the orbitals in partial waves on the FE-DVR grid, a closed-shell Hartree-Fock in that
# basis (`SingleCentreHF`, from PySCF's orbitals), and channels of Koopmans holes times an electron
# (`MolecularChannels`), with the TDCIS equations in molecular orbitals. For an atom (one nucleus at the centre) it
# must be TDCIS itself: helium's Hartree-Fock energy and polarizability agree with the atomic engines to the SCF
# tolerance.

# %%
from ultrafastq.manybody import TDCIS, hartree_fock
from ultrafastq.manybody.molecular_channels import (MolecularChannels, SingleCentreBasis, SingleCentreHF,
                                                    space_without_nucleus)

he = hartree_fock("He", r_max=20.0)
basis_he = SingleCentreBasis(space_without_nucleus(he.grid, 2), [0], full_radial=True)
scf_he = SingleCentreHF(basis_he, [(0.0, 2.0)], {0: 1}).scf(tol=1e-12, comm_tol=1e-10)
channels_he = MolecularChannels(scf_he, [(0, 0)], e_cut=3.0)
omegas = [0.0, 0.3, 0.6]
alpha_mc = np.real(channels_he.polarizability(omegas))
alpha_cis = np.real(TDCIS(he, [(1, 0)], l_max=2, e_cut=3.0).polarizability(omegas))
channel_dev = float(np.max(np.abs(alpha_mc - alpha_cis)))
print(f"helium: single-centre Hartree-Fock {scf_he.energy:.10f} against {he.total_energy:.10f}; polarizabilities "
      f"{np.array2string(alpha_mc, precision=6)} against TDCIS within {channel_dev:.1e}")

# %% [markdown]
# For a real molecule the nuclei sit off the centre, and their cusps need many partial waves: the known cost of
# single-centre expansions, which haCC's multi-centre Gaussian shells avoid. The record `molecular_channels` holds
# N$_2$ (cc-pVTZ 1s cores from PySCF frozen, the valence on the single-centre grid): its Hartree-Fock energy lies
# 0.90 hartree above PySCF's at $L = 8$ and 0.54 at $L = 12$, and on the cluster it stays 0.69 hartree above at $L =
# 12$-20, converged in $L$ but not to the reference. The molecular channels of real molecules are therefore
# not shown here as results: the comparison with tRecX's haCC waits for input data that only haCC's developers hold, and
# until then the channels of a molecule are a tool whose single-centre convergence has to be checked case by case.

# %%
from ultrafastq.benchmarks.runner import data_path

c16 = json.loads(data_path("ultrafastq/benchmarks/data/engines/molecular_channels.json").read_text())
for row in c16["n2"]["rows"]:
    print(f"N2, L = {row['l_max']:2d}, e_cut {row['e_cut']:5.0f}: E = {row['energy']:.4f} hartree, "
          f"{row['difference']:+.3f} from PySCF ({row['pyscf_energy']:.4f}); sigma orbitals "
          f"{np.round(row['eps_sigma'], 3).tolist()}, pi {np.round(row['eps_pi'], 3).tolist()} ({row['seconds']:.0f} s)")
print("PySCF valence orbital energies:", np.round(c16["n2"]["pyscf_mo_energy"][2:7], 3).tolist())
n2_rows = c16["n2"]["rows"]

# %% [markdown]
# ## Checks
#
# The Dyson sum rule ($10^{-12}$) and pole strengths below one; the analytic dipole against quadrature ($10^{-6}$);
# the two-centre zeros at $kR\cos\theta = \pi$ ($10^{-10}$); the Lebedev averages; the orientation-averaged PECD
# below $10^{-8}$ while one orientation's CDAD exceeds 0.1; the rotatory strengths' origin, mirror and achiral limits
# ($10^{-10}$); the channels of an atom equal to TDCIS ($10^{-7}$); the stored single-centre energies of N$_2$ above
# PySCF's (variational) and falling with $L$.

# %%
assert abs(sum_rule - 1) < 1e-12 and 0.9 < fci["pole_strengths"][0] < 1.0
assert dipole_dev < 1e-6 and zero_dev < 1e-10
assert abs(avg2 - 1 / 3) < 1e-13 and abs(avg4 - 1 / 5) < 1e-13
assert pecd["dichroism_averaged"] < 1e-8 and pecd["dichroism_fixed"] > 0.1
assert origin_dev < 1e-10 and mirror_dev < 1e-10 and achiral < 1e-10
assert channel_dev < 1e-7 and abs(scf_he.energy - he.total_energy) < 1e-9
assert all(r["difference"] > 0 for r in n2_rows) and n2_rows[1]["difference"] < n2_rows[0]["difference"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Through PySCF the library builds Dyson orbitals (with their sum rule), plane-wave dipoles (with two-centre zeros),
#   orientation averages and both kinds of circular dichroism; each comes with an exact check.
# - The plane-wave approximation gives no PECD after orientation averaging: a stated limit, not a result about
#   molecules.
# - The molecular channels equal TDCIS for atoms; for molecules their single-centre convergence is slow and is to be
# checked case by case (cell molecular-channels-trecx against haCC pending).
# - The quantitative-rescattering factors of molecules (`semiclassical.qrs_molecular`) and the SFA belong to
#   [chapter 6](../06_strong_field_quantum_optics/README.md); chiral light and its selection rules to
#   [chapter 9](../09_structured_and_chiral_fields/README.md). Next: nuclear motion (10.14).
