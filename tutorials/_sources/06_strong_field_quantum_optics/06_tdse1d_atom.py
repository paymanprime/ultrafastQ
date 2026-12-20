# %% [markdown]
# The SFA, the quantum orbits and the Coulomb orbits of the previous notebooks are approximations. The time-dependent
# Schrödinger equation (TDSE) is not: it contains the bound states, the Coulomb field, tunnelling, rescattering and
# depletion at once. `ultrafastq.media.TDSEAtom1D` solves it for a one-dimensional atom,
#
# $$i\partial_t\psi = \Big[-\tfrac12\partial_x^2 - \frac{Z}{\sqrt{x^2 + a^2}} + x\,E(t)\Big]\psi,$$
#
# (length gauge, dipole approximation) with a second-order split-operator scheme on an FFT grid, an absorbing mask at
# the edges and the imaginary-time ground state; $a = \sqrt2$ and $Z = 1$ give the binding energy of hydrogen. It
# has the same `response(E0, omega, ...)` interface as the other media, so it can stand in for the SFA anywhere in the
# library, and it is fast enough (a few seconds per pulse) for convergence studies and checks of trends. A 1D atom is a
# model: its electrons cannot miss the ion sideways, so rescattering and ionization are stronger than in 3D. Quantitative
# atoms are the 3D TDSE of [Chapter 10](../10_atoms_and_molecules/README.md).
#
# **You will learn**
# - how to set up the 1D atom and run a pulse through it;
# - how its harmonic spectrum and its ionization compare with the SFA;
# - how to get its photoelectron spectrum when the box absorbs the electrons during the pulse (the mask method);
# - how the split-operator time step converges.
#
# Library modules used: `ultrafastq.media.tdse1d`, `ultrafastq.semiclassical`, `ultrafastq.viz`.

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
# ## 1. The atom
#
# The default grid spans $\pm200$ bohr with 2048 points, the time step is 0.05 a.u. (sub-steps of the field grid are
# taken automatically) and the mask absorbs over the outer 20 % of each side. The ground state comes from
# imaginary-time propagation.

# %%
from ultrafastq.media import TDSEAtom1D

atom = TDSEAtom1D()
print(f"grid: {atom.x.size} points, dx = {atom.dx:.4f} bohr, x in [{atom.x[0]:.0f}, {atom.x[-1] + atom.dx:.0f}) bohr; "
      f"time step {atom.dt} a.u.")
print(f"ground-state energy {atom.E0_bound:.8f} a.u. -> Ip = {atom.Ip:.8f} a.u. (hydrogen: 0.5)")

# %% [markdown]
# The runs of this notebook as a setup: a coherent driver of $10^{14}$ W/cm² at 800 nm and 8 cycles (the run values
# that sections 2 and 3 pass) on this atom, `TDSEAtom1D()` at its defaults, and the electron spectrometer whose
# counts section 3 computes. The atom gives the driver, its harmonics and the photoelectrons.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

omega = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1e14)
viz.setup(CoherentDriver(), atom, ElectronSpectrometer(), run={"E0": E0, "omega": omega, "n_cycles": 8})

# %% [markdown]
# ## 2. Harmonics against the SFA
#
# `response(E0, omega, n_cycles, pts_per_cycle)` propagates through a $\sin^2$ pulse and returns the dipole, the dipole
# acceleration (from the Ehrenfest theorem), the harmonic spectrum of the acceleration, the ionization (norm absorbed
# plus the population beyond 20 bohr) and the ground-state depletion $1 - |\langle\psi_0|\psi(\tau)\rangle|^2$;
# `photoelectrons=True` also records what the photoelectron spectrum of section 3 needs. 800 nm, $10^{14}$ W/cm²,
# 8 cycles, against the SFA of [6.2](02_sfa_harmonics_and_depletion.ipynb) with the same $I_p$ and ground-state
# depletion.

# %%
from ultrafastq.semiclassical import plateau_knee, sfa_dipole_response

Up = E0**2 / (4 * omega**2)
tdse = atom.response(E0, omega, n_cycles=8, pts_per_cycle=200, photoelectrons=True)
sfa = sfa_dipole_response(E0, omega, atom.Ip, n_cycles=8, pts_per_cycle=200, depletion=True)
q_law = (1.3 * atom.Ip + 3.17 * Up) / omega
knee_tdse = plateau_knee(tdse["harmonics"], tdse["spectrum"])
knee_sfa = plateau_knee(sfa["harmonics"], sfa["spectrum"])
print(f"plateau knee: 1D TDSE H{knee_tdse:.1f}, SFA H{knee_sfa:.1f}; quantum cutoff law (1.3 Ip + 3.17 Up)/omega = H{q_law:.1f}")
print(f"1D TDSE: ionization {tdse['ionization_fraction']:.3f}, ground-state depletion {tdse['ground_state_depletion']:.3f}; "
      f"SFA with the ADK rate of 3D hydrogen: {sfa['ionization_fraction']:.4f}")

# %%
fig, ax = plt.subplots()
ax.semilogy(tdse["harmonics"], tdse["spectrum"] / tdse["spectrum"].max(), lw=0.8, label="1D TDSE")
ax.semilogy(sfa["harmonics"], sfa["spectrum"] / sfa["spectrum"].max(), lw=0.8, label="SFA (3D hydrogenic, ADK depletion)")
ax.axvline(q_law, ls=":", color="k", label="$1.3\\,I_p + 3.17\\,U_p$")
ax.set(xlim=(0, 40), ylim=(1e-13, 2), xlabel="harmonic order", ylabel="spectrum (normalized)",
       title="800 nm, 1e14 W/cm$^2$, 8 cycles")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()

# %% [markdown]
# The plateau and its cutoff agree: both end near $1.3\,I_p + 3.17\,U_p$. The ionization does not: the 1D atom loses
# about a fifth of its ground state where the ADK rate of 3D hydrogen predicts less than one per cent. In one
# dimension the electron cannot spread sideways and the soft-core potential has a different barrier: use the 1D atom
# for the cutoff, the plateau shape and trends, not for absolute yields.
#
# The classical picture of this run as the `three_step` view draws it on the 1D atom: the atom's own soft-core
# potential ($a = \sqrt2$, a well of −19.2 eV at the core) bent by the peak field, with the tunnel exit 6.59 bohr
# from the core; the return energies of 200 classical trajectories with the cutoff law $I_p + 3.17\,U_p$ = 32.55 eV;
# and 16 of the paths. That classical cutoff lies below the knees above by the quantum correction $0.3\,I_p$ of 6.2
# and 6.3. The badge reads "outside validity": the field lies below the soft-core atom's barrier suppression
# ($E_0/F_{\rm BSI}$ = 0.79), but the Keldysh parameter, 1.07 at 800 nm and $10^{14}$ W/cm², lies just above one,
# where the tunnelling picture of the first step begins to fail.

# %%
viz.mechanism(atom, "three_step", intensity_wcm2=1e14, omega=omega)

# %% [markdown]
# ## 3. Photoelectrons by the mask method
#
# `photoelectron_spectrum(response, p_grid)` gives the momentum distribution along the axis. The default box is far
# too small to hold the electrons of this pulse: a $10\,U_p$ electron at $10^{14}$ W/cm² travels some 1800 bohr
# before the pulse ends, so the mask absorbs most of the ionized electrons while the field is on. The mask method
# counts them anyway: every piece the mask removes is projected onto the Volkov states of the field at the moment of
# its removal (the electron in the field alone, labelled by its final momentum), and these amplitudes are summed
# coherently with the projection of the part still beyond 20 bohr at the end. The electrons are thus counted at
# their final momentum, with their interference; the potential beyond the mask is left out. `photoelectrons=True`
# recorded the Volkov amplitudes during the propagation (without it, `photoelectron_spectrum` propagates the shot
# again). `method="flux"` gives, for comparison, the incoherent estimate: each removed piece's
# momentum distribution at the moment of removal, summed incoherently. `plateau_end` (from
# [6.4](04_sfa_photoelectrons.ipynb)) locates the end of the rescattering plateau.

# %%
from ultrafastq.semiclassical.sfa_photoelectrons import ati_comb_phase, classical_cutoffs, plateau_end

print(f"norm left on the grid at the end of the pulse: {tdse['norm'][-1]:.3f}")
cc = classical_cutoffs(tdse["field"], tdse["t"], omega=omega)
law = 10.007 * Up + 0.538 * atom.Ip
en = np.linspace(0.01, 14 * Up, 700)
p = np.sqrt(2 * en)
pes, ends = {}, {}
for method in ("mask", "flux"):
    for name, sign in (("forward", 1.0), ("backward", -1.0)):
        dens = atom.photoelectron_spectrum(tdse, sign * p, method=method) / p      # dP/dE = (dP/dp) / p
        pes[(method, name)] = dens
        ends[(method, name)] = plateau_end(en, dens, omega, (0.5 * cc["rescattered_end"], 1.4 * cc["rescattered_end"]))
        print(f"{method:4s} {name:8s}: the rescattering plateau ends at {ends[(method, name)] / Up:5.2f} Up "
              f"({100 * (ends[(method, name)] / law - 1):+5.1f} % from 10.007 Up + 0.538 Ip = {law / Up:.2f} Up)")

# %%
fig, ax = plt.subplots()
top = pes[("mask", "forward")].max()
ax.semilogy(en / Up, pes[("mask", "forward")] / top, lw=0.8, color="C0", label="mask method, forward")
ax.semilogy(en / Up, pes[("mask", "backward")] / top, lw=0.8, color="C1", label="mask method, backward")
ax.semilogy(en / Up, pes[("flux", "forward")] / top, "--", lw=0.8, color="0.5", label="flux estimate, forward")
ax.axvline(law / Up, ls=":", color="k", label="$10.007\\,U_p + 0.538\\,I_p$")
ax.set(xlim=(0, 14), ylim=(1e-9, 2), xlabel="electron energy / $U_p$", ylabel="dP/dE (normalized)",
       title="1D TDSE, default box, 800 nm, 1e14 W/cm$^2$, 8 cycles")
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()

# %% [markdown]
# With the mask method the rescattered electrons form a plateau six to seven decades below the peak that ends where
# the quantum-orbit law puts it, within 3 % in both directions, as the SFA of [6.4](04_sfa_photoelectrons.ipynb) does.
# The flux estimate counts the absorbed electrons at the momentum they had in the field and without their interference:
# it buries the plateau under a floor four decades below the peak, and its "end" falls near 6 $U_p$.
#
# The ATI comb is the finest test of the momenta. A flat-top pulse (2 + 4 + 2 cycles, which makes the comb sharp) at
# $6.3\times10^{13}$ W/cm², where $U_p \approx 2.4\,\omega$: a comb at $n\omega - I_p - U_p$ is then half a photon away
# from one at $n\omega - I_p$. `ati_comb_phase` (also from 6.4) measures where the comb sits, here on the default box.

# %%
from ultrafastq.media.tdse1d import ati_direct_amplitude

T = 2 * np.pi / omega
E1 = intensity_wcm2_to_E0_au(6.3e13)
Up1 = E1**2 / (4 * omega**2)


def flat_top(t):
    env = np.ones_like(t)
    env[t < 2 * T] = np.sin(0.25 * np.pi * t[t < 2 * T] / T) ** 2
    env[t > 6 * T] = np.sin(0.25 * np.pi * (8 * T - t[t > 6 * T]) / T) ** 2
    return E1 * env * np.cos(omega * t)


run = atom.response(E1, omega, n_cycles=8, pts_per_cycle=200, field_fn=flat_top, photoelectrons=True)
print(f"Up = {Up1 / omega:.2f} omega; norm left on the grid at the end {run['norm'][-1]:.4f}")
en1 = np.linspace(0.005, 1.8 * Up1, 600)
p1 = np.sqrt(2 * en1)
comb = {}
for name, sign in (("forward", 1.0), ("backward", -1.0)):
    dens = atom.photoelectron_spectrum(run, sign * p1) / p1
    comb[name] = (dens, ati_comb_phase(en1, dens, omega, atom.Ip + Up1), ati_comb_phase(en1, dens, omega, atom.Ip))
    print(f"TDSE {name:8s}: comb at {comb[name][1][0]:+.3f} omega from n omega - Ip - Up, "
          f"{comb[name][2][0]:+.3f} omega from n omega - Ip")
flux_back = ati_comb_phase(en1, atom.photoelectron_spectrum(run, -p1, method="flux") / p1, omega, atom.Ip + Up1)
print(f"flux estimate, backward: comb at {flux_back[0]:+.3f} omega from n omega - Ip - Up")
d_sfa = np.abs(ati_direct_amplitude(run["field"], run["t"], p1, atom.Ip)) ** 2 / p1
phase_sfa = ati_comb_phase(en1, d_sfa, omega, atom.Ip + Up1)
print(f"direct SFA on the same field: comb at {phase_sfa[0]:+.3f} omega from n omega - Ip - Up")

# %%
fig, ax = plt.subplots()
x_ph = (en1 + atom.Ip + Up1) / omega
ax.semilogy(x_ph, comb["forward"][0] / comb["forward"][0].max(), lw=0.9, label="1D TDSE, forward")
ax.semilogy(x_ph, comb["backward"][0] / comb["forward"][0].max(), lw=0.9, label="1D TDSE, backward")
ax.semilogy(x_ph, d_sfa / d_sfa.max(), "k--", lw=0.7, label="direct SFA, same field")
ax.set(xlim=(x_ph[0], x_ph[-1]), ylim=(1e-4, 3), xlabel="$(E + I_p + U_p)/\\omega$ (photons absorbed)",
       ylabel="dP/dE (normalized)", title="ATI comb, 6.3e13 W/cm$^2$, flat-top pulse, default box")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Both directions of the TDSE comb peak within about a tenth of a photon of $n\omega - I_p - U_p$, like the direct SFA;
# a comb without the ponderomotive shift would sit half a photon away, and the flux estimate puts the backward comb a
# third of a photon off. The remaining offsets are the Stark shift and the Coulomb field of the 1D atom, which the SFA
# leaves out, and, for the electrons the mask absorbed, the potential beyond the mask, which the mask method leaves
# out.
#
# ## 4. Convergence of the time step
#
# The split-operator step has an error of second order in $\Delta t$. `propagate_magnus` propagates the same grid with
# a Magnus integrator of order 6 (commutator-free, Lanczos exponentials with a defect bound) as the reference. One
# cycle at 400 nm and $2\times10^{14}$ W/cm² on a small box without absorber:

# %%
w2, E2 = 0.114, np.sqrt(2e14 / 3.50944758e16)
t2 = np.linspace(0, 2 * np.pi / w2, 101)
field2 = E2 * np.sin(np.pi * t2 / t2[-1]) ** 2 * np.cos(w2 * t2)
ref_atom = TDSEAtom1D(x_max=60.0, n_x=512, dt=0.05, mask_fraction=0.0)
ref = ref_atom.propagate_magnus(field2, t2, "cfm6", dt=0.05)
errors = {}
for dt in (0.1, 0.05, 0.025):
    trial = TDSEAtom1D(x_max=60.0, n_x=512, dt=dt, mask_fraction=0.0)
    trial.psi0 = ref_atom.psi0                       # the same initial state as the reference
    errors[dt] = float(np.max(np.abs(trial.propagate(field2, t2, record_flux=False)["dipole"] - ref["dipole"])))
print(f"CFM6 reference: summed Krylov error bound {ref['krylov_error_bound']:.1e}")
for dt, e in errors.items():
    print(f"split operator, dt = {dt:5.3f}: largest dipole error {e:.2e} a.u.")
order = np.log2(errors[0.1] / errors[0.05]), np.log2(errors[0.05] / errors[0.025])
print(f"observed order: {order[0]:.2f}, {order[1]:.2f}")

# %% [markdown]
# ## Checks
#
# The ground state is hydrogen's; the TDSE and SFA knees lie within 10 % of the quantum cutoff law; the 1D atom ionizes
# more than the 3D ADK rate predicts; the default box absorbs part of the electrons during the pulse, and with the mask
# method the rescattering plateau still ends within 6 % of $10.007\,U_p + 0.538\,I_p$ in both directions, where the flux
# estimate's ends fall short by more than 30 %; both directions of the TDSE comb sit at $n\omega - I_p - U_p$ within
# 0.15 $\omega$ and at least 0.3 $\omega$ away from $n\omega - I_p$, as the direct SFA, where the flux estimate moves the
# backward comb by more than 0.25 $\omega$; the split operator converges with order 2.

# %%
assert abs(atom.E0_bound + 0.5) < 1e-6 and abs(atom.Ip - 0.5) < 1e-6
assert abs(knee_tdse / q_law - 1) < 0.1 and abs(knee_sfa / q_law - 1) < 0.1
assert tdse["ground_state_depletion"] > 10 * sfa["ionization_fraction"]
assert tdse["norm"][-1] < 0.95 and run["norm"][-1] < 0.99
assert all(abs(ends[("mask", n)] / law - 1) < 0.06 and ends[("flux", n)] < 0.7 * law for n in ("forward", "backward"))
for dens, with_up, without_up in comb.values():
    assert abs(with_up[0]) < 0.15 and abs(without_up[0]) > 0.3
assert abs(flux_back[0]) > 0.25 and abs(phase_sfa[0]) < 0.03
assert all(1.8 < o < 2.2 for o in order) and ref["krylov_error_bound"] < 1e-5
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `TDSEAtom1D` is a full solution of a model atom: ground state, dipole, harmonics, ionization and photoelectrons
#   through the same interface as the SFA.
# - Its harmonic cutoff agrees with the SFA's; its ionization is that of a 1D model, larger than in 3D.
# - `photoelectron_spectrum` counts the electrons the mask absorbed at their final momentum (the mask method), so the
#   default box reaches the $10\,U_p$ end; `photoelectrons=True` records the Volkov amplitudes in the first propagation.
# - The 1D atom also serves as an ensemble medium under quantum drivers ([Chapter 2](../02_quantum_hhg/README.md)) and as
#   the light-matter model of the second-quantized engines; the 3D TDSE is in [Chapter 10](../10_atoms_and_molecules/README.md).
# - Next: ionization by quantum light (6.7).
