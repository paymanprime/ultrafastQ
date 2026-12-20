# %% [markdown]
# The ensemble and displacement pictures of notebooks 2.1-2.3 rest on approximations: a classical field per shot, and
# light-matter coupling to first order. `ultrafastq.qedhhg.single_mode` drops both. Following de-la-Peña, Neufeld,
# Even Tzur, Cohen, Appel and Rubio, J. Chem. Theory Comput. 21, 283 (2025), one active electron and one quantized
# driving mode share a single wavefunction $\Psi(x, y, t)$ on a two-dimensional grid: $x$ is the electron coordinate
# and $y$ the photon coordinate, $\hat y = (\hat a + \hat a^\dagger)/\sqrt{2\omega_L}$. The Hamiltonian, in the length
# gauge, is
#
# $$\hat H = -\tfrac12\partial_x^2 + V(x) + \tfrac{\lambda^2}{2}x^2 - \tfrac12\partial_y^2 + \tfrac{\omega_L^2}{2}y^2
# - \lambda\omega_L f(t)\,x\,y,$$
#
# where $\lambda = \sqrt{8\pi/L_C}$ is the coupling of a cavity of length $L_C$, $\lambda^2x^2/2$ the dipole
# self-energy and $f(t)$ the envelope that switches the coupling on and off. The mode starts in a squeezed coherent
# state $|\alpha_0, \xi\rangle$; its peak field is $E_0 = \sqrt{2\omega_L}\,\lambda\alpha_0$. With $s = e^{2\xi}$,
# $s > 1$ widens the amplitude quadrature (phase squeezing) and $s < 1$ narrows it (amplitude squeezing).
#
# The reference's approximation, multitrajectory Ehrenfest (MTEF), samples classical fields from the mode's Wigner
# function, propagates the electron in each and averages the dipoles: it keeps the field's statistics and drops the
# electron-photon entanglement. Comparing it with the exact solution measures what that entanglement does.
#
# **You will learn**
# - how to set up `SingleModeQED` from a model atom and a cavity coupling, and how its squeezed initial states are
#   defined in three representations that agree;
# - that the exact solution approaches the classical one as the photon number grows at a fixed field, and that the
#   electron-photon entanglement falls with it;
# - what squeezing the driver does to the harmonic yields in the exact engine and in MTEF, at the settings that run
#   here, and what is still pending (the reference's nine-cycle result).
#
# Library modules used: `ultrafastq.qedhhg`, `ultrafastq.provenance`, `ultrafastq.viz`.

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
# ## 1. The model and its parameters
#
# The atom is the reference's one-dimensional neon: a soft-Coulomb well $V = -1/\sqrt{x^2 + 0.816^2}$ with
# $I_p = 0.7925$ atomic units (a.u.). The propagators use a Fourier (spectral) kinetic energy, so they start from
# the ground state of that same discretized Hamiltonian (`ModelAtom.ground_state(kinetic="spectral")`), which is
# stationary under the propagation. The reference's coupling $\lambda = 0.015$ is a cavity of about 6 μm, and with
# $\alpha_0 = 10.46$ it gives $E_0 = 0.053$ a.u. ($10^{14}$ W/cm²) at 800 nm ($\omega_L = 0.057$). The provenance
# registry holds the reference.

# %%
from ultrafastq.provenance import PREPRINTS
from ultrafastq.qedhhg import ElectronGrid, ModelAtom, cavity_length, duration_jctc

ref = PREPRINTS["2409.13614"]
print(f"{ref['authors']}, '{ref['title']}', {ref['journal']} [{ref['status']}]")
w, lam_ref, alpha_ref = 0.057, 0.015, 10.46
print(f"E0 = sqrt(2 omega) lambda alpha0 = {np.sqrt(2 * w) * lam_ref * alpha_ref:.4f} a.u.; "
      f"cavity L_C = 8 pi / lambda^2 = {cavity_length(lam_ref) * 0.0529177e-3:.2f} um; "
      f"reference pulse {duration_jctc(w) * w / (2 * np.pi):.0f} cycles")
atom_fine = ModelAtom(ElectronGrid(200.0, 0.3), coupling=0.0)
for kinetic in ("finite_difference", "spectral"):
    gs = atom_fine.ground_state(kinetic=kinetic)
    print(f"ground state ({kinetic:17s}): I_p = {gs['ionization_potential']:.5f} a.u.")

# %% [markdown]
# The model at the reference's parameters, as its card: one active electron in the soft-Coulomb neon well and one
# quantized driving mode of 800 nm starting in the coherent state $\alpha_0 = 10.46$; the card computes the coupling
# $\lambda = 0.015$ from the atom, the peak field 0.053 a.u. and the duration of the reference's pulse, and nests
# the atom's own card with its potential and absorbing mask.

# %%
from ultrafastq.qedhhg import SingleModeQED

viz.draw(SingleModeQED(ModelAtom(ElectronGrid(200.0, 0.3), coupling=lam_ref), omega=w, alpha0=alpha_ref))

# %% [markdown]
# ## 2. Squeezed coherent states in three representations
#
# The engine needs the initial state as a wavefunction in $y$ (`squeezed_coherent_wavefunction`), MTEF needs samples of
# its Wigner function (`wigner_samples`), and the moments follow in closed form (`squeezed_moments`:
# $\langle n\rangle = \alpha_0^2 + \sinh^2\xi$, amplitude variance $e^{2\xi}/4$). `squeezed_fock_mean` builds the state
# explicitly in the Fock basis. The reference's printed Wigner function (its Eq. 9) is not normalizable; the library
# uses the standard one, whose amplitude variance grows with $s$, as the reference's spectra show. The photon statistics
# of the initial state follow the squeezing: $g^{(2)} < 1$ for amplitude squeezing, $> 1$ for phase squeezing.

# %%
from ultrafastq.qedhhg import squeezed_coherent_wavefunction, squeezed_correlation, squeezed_fock_mean
from ultrafastq.qedhhg import squeezed_moments, wigner_samples

a0, xi = 3.0, 0.4
mom = squeezed_moments(a0, xi)
samples = wigner_samples(a0, xi, 200_000, np.random.default_rng(11))
y = np.linspace(-40, 40, 20001)
prob = np.abs(squeezed_coherent_wavefunction(y, a0, xi, w)) ** 2
prob /= np.trapezoid(prob, y)
var_y = np.trapezoid((y - np.trapezoid(y * prob, y)) ** 2 * prob, y) * w / 2     # in units of the amplitude quadrature
print(f"amplitude variance: closed form {mom['var_amplitude']:.5f}, wavefunction {var_y:.5f}, "
      f"Wigner samples {samples.real.var():.5f}")
print(f"<n>: closed form {mom['mean_photons']:.6f}, Fock construction {squeezed_fock_mean(a0, xi):.6f}")
g2 = {s: squeezed_correlation(2, a0, 0.5 * np.log(s)) for s in (0.2, 1.0, 5.0)}
print("g2 of the initial state:", {s: round(v, 4) for s, v in g2.items()})

# %% [markdown]
# ## 3. The semiclassical limit and electron-photon entanglement
#
# At a fixed peak field $E_0 = 0.053$, a larger photon number $\alpha_0^2$ means a weaker coupling
# $\lambda = E_0/(\sqrt{2\omega_L}\alpha_0)$ (a larger cavity). The exact dipole should then approach that of the
# electron in the classical field $E_0 f(t)\cos\omega_L t$ (`semiclassical_dipole`), and the joint state should approach
# a product. `entanglement_entropy` reads the von Neumann entropy of the electron-photon Schmidt spectrum of the final
# state. The grid is small (a 60 a.u. box, 0.4 a.u. spacing, 1.5 cycles, step 0.1 a.u.), the settings of the library's
# validation record; production runs use the reference's 120 a.u. box and nine cycles.

# %%
import time

from ultrafastq.qedhhg import SingleModeQED, entanglement_entropy

E_ref = 0.053


def engine(alpha0, xi=0.0, cycles=1.5):
    lam = E_ref / (np.sqrt(2 * w) * alpha0)
    atom = ModelAtom(ElectronGrid(60.0, 0.4), coupling=lam, absorber_width=12.0)
    return SingleModeQED(atom, omega=w, alpha0=alpha0, squeezing=xi, dt=0.1, cycles=cycles)


limit = {}
t0 = time.perf_counter()
for alpha0 in (2.0, 4.0, 8.0):
    q = engine(alpha0)
    ex = q.propagate(keep_state=True)
    cl = q.semiclassical_dipole()
    dev = float(np.max(np.abs(ex["dipole"] - cl["dipole"])) / np.max(np.abs(cl["dipole"])))
    ent = entanglement_entropy(ex["state"], q.atom.grid.spacing, ex["photon_grid"]["dy"])
    limit[alpha0] = {"dev": dev, "S": ent["entropy"], "K": ent["schmidt_number"], "n": q.photon_number(ex["state"]),
                     "t": ex["t"], "exact": ex["dipole"], "classical": cl["dipole"], "ny": ex["photon_grid"]["n"]}
    print(f"alpha0 = {alpha0:3.0f} (lambda = {q.coupling:.4f}, photon grid {limit[alpha0]['ny']:4d}): "
          f"max |d_exact - d_classical| / max|d| = {dev:.4f}, entropy = {ent['entropy']:.2e}, "
          f"photons at the end {limit[alpha0]['n']:.4f} (initially {alpha0**2:.0f})")
print(f"three exact runs: {time.perf_counter() - t0:.0f} s")

L2 = limit[2.0]
T = 2 * np.pi / w
fig, ax = plt.subplots()
ax.plot(L2["t"] / T, L2["classical"], lw=1.0, label="classical field")
ax.plot(L2["t"] / T, L2["exact"], "--", lw=1.0, label=r"quantized mode, $\alpha_0 = 2$")
ax.plot(L2["t"] / T, 10 * (L2["exact"] - L2["classical"]), lw=0.8, label="difference x 10")
ax.set(xlabel="time (optical cycles)", ylabel=r"dipole $\langle x\rangle$ (a.u.)", title="Exact against classical driving")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The deviation falls roughly as $1/\alpha_0^2$, and the entanglement entropy falls with it: the classical driver is
# the limit of a product state, which is why the semiclassical theory of high-harmonic generation works for bright
# lasers.
#
# ## 4. Squeezed drivers: exact engine against Ehrenfest trajectories
#
# The reference asks what squeezing the driver does to the harmonics. Here $\alpha_0 = 5$ (at $E_0 = 0.053$), two-cycle
# pulses, and two initial states: coherent ($s = 1$) and phase-squeezed ($s = 5$). The yield of harmonic $n$ is
# $Y_n = \int_{(n-1)\omega}^{(n+1)\omega}\omega^4|d(\omega)|^2 d\omega$ (`harmonic_yield`), and
# $y_n = Y_n(s)/Y_n(1)$ normalizes it to the coherent driver. MTEF runs 64 Wigner-sampled trajectories (seeded).
#
# What this shows, honestly labelled: at these two-cycle settings phase squeezing *raises* the plateau yields in the
# exact engine, and MTEF follows the rise but undershoots it. The reference reports a suppression of the plateau with
# its nine-cycle pulse, and the library's validation record states that this suppression is **not reproduced** at the
# two-cycle settings; the exact engine at the reference's settings (nine cycles, $\alpha_0 = 10.46$, a 120 a.u. box)
# awaits the requested long runs. So the plot below is what the engines give here, not the reference's figure.

# %%
from ultrafastq.qedhhg import dipole_spectrum, harmonic_yield

orders = (1, 3, 5, 7)
yields = {}
t0 = time.perf_counter()
for s in (1.0, 5.0):
    q = engine(5.0, xi=0.5 * np.log(s), cycles=2.0)
    ex = q.propagate()
    mt = q.mtef_dipole(n_trajectories=64, seed=3)
    sp_ex = dipole_spectrum(ex["t"], ex["dipole"], ex["envelope"])
    sp_mt = dipole_spectrum(mt["t"], mt["dipole"], mt["envelope"])
    yields[s] = {"exact": np.array([harmonic_yield(sp_ex, n, w) for n in orders]),
                 "mtef": np.array([harmonic_yield(sp_mt, n, w) for n in orders])}
print(f"two exact runs and 128 Ehrenfest trajectories: {time.perf_counter() - t0:.0f} s")
y_exact = yields[5.0]["exact"] / yields[1.0]["exact"]
y_mtef = yields[5.0]["mtef"] / yields[1.0]["mtef"]
print(f"{'order':>5s} {'exact y_n(s=5)':>15s} {'MTEF y_n(s=5)':>14s}")
for n, ye, ym in zip(orders, y_exact, y_mtef):
    print(f"{n:5d} {ye:15.3f} {ym:14.3f}")
print(f"coherent driver, H7: MTEF / exact = {yields[1.0]['mtef'][3] / yields[1.0]['exact'][3]:.3f}")

fig, ax = plt.subplots()
xpos = np.arange(len(orders))
ax.bar(xpos - 0.2, y_exact, 0.4, label="exact (SingleModeQED)")
ax.bar(xpos + 0.2, y_mtef, 0.4, label="multitrajectory Ehrenfest (64)")
ax.axhline(1.0, color="k", lw=0.8)
ax.set_xticks(xpos, [f"H{n}" for n in orders])
ax.set(ylabel=r"$Y_n(s = 5)/Y_n(s = 1)$", title="Phase squeezing, two-cycle pulses (not the reference's nine)")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The model's parameters against the reference; the three representations of the squeezed state; the initial
# statistics; the semiclassical limit (deviation and entropy falling, photon number conserved); and, for the squeezed
# drivers, the fundamental unchanged within 5 %, the plateau raised in both engines at these settings, and the
# Ehrenfest value below the exact one at H7 (MTEF follows the exact engine's trend, not its value).

# %%
assert abs(np.sqrt(2 * w) * lam_ref * alpha_ref - 0.053) < 5e-4 and abs(cavity_length(lam_ref) * 0.0529177e-3 - 6.0) < 0.2
assert abs(atom_fine.ground_state(kinetic="spectral")["ionization_potential"] - 0.7925) < 3e-3
assert abs(var_y / mom["var_amplitude"] - 1) < 1e-3 and abs(samples.real.var() / mom["var_amplitude"] - 1) < 0.02
assert abs(squeezed_fock_mean(a0, xi) - mom["mean_photons"]) < 1e-6
assert abs(g2[1.0] - 1) < 1e-9 and g2[5.0] > 1 > g2[0.2]
assert limit[2.0]["dev"] > limit[4.0]["dev"] > limit[8.0]["dev"] and limit[8.0]["dev"] < 0.02
assert limit[2.0]["S"] > limit[4.0]["S"] > limit[8.0]["S"]
assert all(abs(limit[a]["n"] / a**2 - 1) < 1e-3 for a in limit)
assert abs(y_exact[0] - 1) < 0.05 and abs(y_mtef[0] - 1) < 0.05
assert y_exact[3] > 2.0 and y_mtef[3] > 1.5 and y_mtef[3] < y_exact[3]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `SingleModeQED` solves the electron and one quantized driving mode exactly on a joint grid; its initial squeezed
#   coherent states are consistent across the wavefunction, Wigner and Fock representations.
# - At a fixed field, more photons mean a weaker coupling: the exact dipole approaches the classical one and the
#   electron-photon entanglement vanishes.
# - At two-cycle settings, phase squeezing raises the plateau yields in the exact engine; Ehrenfest trajectories
#   follow the trend but not the value. The reference's nine-cycle suppression is not reproduced here and awaits a run
#   at its settings.
# - Next: the harmonics themselves as quantized modes, their correlations and many modes as a matrix-product state
#   ([2.6](06_quantized_harmonic_modes.ipynb)).
