# %% [markdown]
# Notebook 2.5 quantized the driver. Here the harmonics are quantized instead: one active electron in a cavity whose
# modes are kept at two harmonics of the driver, $\omega_i = p\,\omega_L$ and $\omega_j = q\,\omega_L$, both starting
# in vacuum, under a classical driving field. This is the model of de-la-Peña, Appel, Rubio and Neufeld,
# arXiv:2512.03987 (preprint). In the frame displaced by the laser's coherent amplitude,
#
# $$\hat H(t) = -\tfrac12\partial_x^2 + V(x) + \tfrac{\lambda^2}{2}N_{\rm modes}\,x^2 + \sum_n \omega_n\hat a_n^\dagger\hat a_n
# + x f(t)\Big[\sum_n \lambda\sqrt{\omega_n/2}\,(\hat a_n + \hat a_n^\dagger) + E_0\cos\omega_L t\Big],$$
#
# and the modes are populated only by the interaction. At the end of the pulse the photon state is conditioned on the
# electron being back in its ground state, and the correlations between the harmonics are read from it:
#
# $$g^{(2)}_{ij} = \frac{\langle \hat a_i^\dagger\hat a_j^\dagger\hat a_i\hat a_j\rangle}{\langle n_i\rangle\langle n_j\rangle},
# \qquad R_{ij} = \frac{\langle \hat a_i^\dagger\hat a_j^\dagger\hat a_i\hat a_j\rangle^2}
# {\langle \hat a_i^{\dagger 2}\hat a_i^2\rangle\langle \hat a_j^{\dagger 2}\hat a_j^2\rangle}.$$
#
# Every classical two-mode state has $R \le 1$ (a Cauchy-Schwarz inequality), so $R > 1$ witnesses non-classical
# correlations. The reference reports $R$ up to 1.7. **The library does not reproduce that violation**: started from
# the stationary ground state and with a converged Fock cutoff, $R$ stays below one (a recorded
# finding of the validation suite, record `delapena2026entanglement`). This notebook shows what the engine does give,
# including an exact, small entanglement between the harmonics.
#
# **You will learn**
# - why the propagation must start from the ground state of the Hamiltonian it propagates;
# - how many photons the drive puts into the modes, and how they scale with the coupling;
# - the strongly bunched inter-harmonic correlations, the Cauchy-Schwarz ratio and its convergence in the Fock cutoff;
# - the exact entanglement of the two harmonics, and the share of photons from dipole fluctuations;
# - the focal average over intensities, and the cylindrical atom that is exact in three dimensions.
#
# Library modules used: `ultrafastq.qedhhg`, `ultrafastq.qhhg.harmonic_state`, `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

from ultrafastq.provenance import PREPRINTS

ref = PREPRINTS["2512.03987"]
print(f"{ref['authors']}, '{ref['title']}' (arXiv:2512.03987, {ref['status']})")

# %% [markdown]
# ## 1. A stationary initial state
#
# The propagator uses a Fourier (spectral) kinetic energy and the dipole self-energy of both modes,
# $\lambda^2 N_{\rm modes} x^2/2$. The finite-difference ground state with one mode's self-energy is not an
# eigenstate of that Hamiltonian: started there, the electron evolves and radiates photons without any drive. `ModelAtom.ground_state(kinetic="spectral", self_energy_modes=2)` returns the eigenstate of the propagated
# Hamiltonian. The residual $\|H\psi - E\psi\|$ shows the difference. The overlap of the two states is $1 - 3\times10^{-5}$,
# small, yet that start radiates without any drive about 4 % of the fifth harmonic's driven photons (record
# `qed_mode_chain`): the emitted light is that weak.

# %%
from ultrafastq.qedhhg import ElectronGrid, ModelAtom

lam = 0.05
atom = ModelAtom(ElectronGrid(60.0, 0.4), coupling=lam, absorber_width=12.0)
x = atom.grid.x
H = atom.spectral_kinetic_matrix() + np.diag(atom.static_potential() + 0.5 * lam**2 * x**2)   # two modes' self-energy
starts = {"finite differences, one mode": atom.ground_state(),
          "spectral, two modes": atom.ground_state(kinetic="spectral", self_energy_modes=2)}
residual = {}
for label, gs in starts.items():
    psi = gs["psi"]
    E = np.real(np.vdot(psi, H @ psi) / np.vdot(psi, psi))
    residual[label] = np.linalg.norm(H @ psi - E * psi) / np.linalg.norm(psi)
    print(f"{label:45s} <H> = {E:.8f}, residual |H psi - E psi| = {residual[label]:.1e}")
p_old, p_new = (gs["psi"] for gs in starts.values())
overlap = abs(np.vdot(p_old, p_new) * atom.grid.spacing) ** 2
print(f"overlap |<old|new>|^2 = {overlap:.7f}")

# %% [markdown]
# The model of section 2 as its card: this atom with two quantized modes at the third and fifth harmonics of 800 nm,
# two quanta per mode, and the two-cycle pulse of $10^{14}$ W/cm² that the model holds as its own classical drive;
# the card computes the modes' frequencies and couplings and the pulse's envelope, and nests the atom's card.

# %%
from ultrafastq.qedhhg import HarmonicModeQED

viz.draw(HarmonicModeQED(atom, omega=0.057, orders=(3, 5), intensity_w_cm2=1e14, fock_cutoff=2, dt=0.05, cycles=2.0))

# %% [markdown]
# ## 2. Photons from the drive
#
# The setting of the library's validation record: the neon well, a box of 60 atomic units (a.u.) with a 12 a.u.
# absorber, the third and
# fifth harmonics of 800 nm, a two-cycle $\sin^2$ pulse at $10^{14}$ W/cm², coupling $\lambda = 0.05$, two quanta per
# mode and a fourth-order (Yoshida) time step. The photon numbers grow as $\lambda^2$, the leading order of the
# emission. Without a drive the modes are populated only by switching the coupling on and off, at a level seven orders
# lower.

# %%
import time

from ultrafastq.qedhhg import HarmonicModeQED, photon_observables


def run(intensity=1e14, coupling=lam, fock=2):
    a = ModelAtom(ElectronGrid(60.0, 0.4), coupling=coupling, absorber_width=12.0)
    q = HarmonicModeQED(a, omega=0.057, orders=(3, 5), intensity_w_cm2=intensity, fock_cutoff=fock, dt=0.05, cycles=2.0)
    res = q.propagate(order=4)
    return photon_observables(res["photon_state"]), res


t0 = time.perf_counter()
driven, res_driven = run()
dark, _ = run(intensity=0.0)
weak, _ = run(coupling=0.025)
print(f"three runs: {time.perf_counter() - t0:.0f} s")
print(f"driven at 1e14 W/cm^2 : n_3 = {driven['n1']:.3e}, n_5 = {driven['n2']:.3e}, "
      f"ground-state weight {res_driven['ground_state_weight']:.6f}")
print(f"no drive              : n_3 = {dark['n1']:.1e}, n_5 = {dark['n2']:.1e}  (ratio {driven['n1'] / dark['n1']:.1e})")
scaling = (weak["n1"] / 0.025**2) / (driven["n1"] / lam**2)
print(f"n_3 / lambda^2 at lambda = 0.025 over the same at 0.05: {scaling:.4f}")

# %% [markdown]
# ## 3. Correlations, and the Cauchy-Schwarz ratio
#
# The harmonics are strongly bunched with each other ($g^{(2)}_{35} \sim 10^4$): a photon in one harmonic is far more
# likely together with a photon in the other, and the bunching falls as the intensity rises. The Cauchy-Schwarz ratio
# needs care: it is built from two-photon amplitudes, and two quanta per mode overestimate it. Raising the cutoff to
# three and five quanta converges $R$ below one, while the photon numbers hardly move and the weight in the top Fock
# level stays negligible.

# %%
from ultrafastq.qedhhg import fock_tail_weights

hot, _ = run(intensity=2e14)
series = {}
for fock in (2, 3, 5):
    obs, res = (driven, res_driven) if fock == 2 else run(fock=fock)
    series[fock] = (obs, res)
    tails = fock_tail_weights(res["photon_state"])
    print(f"{fock} quanta per mode: n_3 = {obs['n1']:.4e}, n_5 = {obs['n2']:.4e}, g2_35 = {obs['g2_12']:.3e}, "
          f"R = {obs['R']:.4f}, top-level weight {max(tails):.1e}")
print(f"g2_35 at 2e14 W/cm^2 (two quanta): {hot['g2_12']:.3e}")
R_conv = series[5][0]["R"]

# %% [markdown]
# ## 4. Entanglement between the harmonics, and the fluctuation share
#
# `qhhg.harmonic_state.HarmonicState.from_harmonic_mode_qed` turns the result into the library's harmonic-state object
# (notebook 2.13 and the harmonic-statistics showcase use the same class). For a Fock-space state it computes the exact logarithmic
# negativity from the partial transpose. The two harmonics are entangled, weakly: the pair amplitude
# $\psi_{11} \sim 4\times10^{-5}$ is much larger than the product $\psi_{10}\psi_{01}$ of the single-photon amplitudes,
# while the Cauchy-Schwarz ratio stays below one. An entangled state need not violate this inequality.
#
# Traced over the electron, the photon density matrix also says how many photons come from the coherent dipole
# $|\langle\hat a\rangle|^2$, the classical-current picture of notebook 2.3, and how many from the dipole's
# fluctuations $\langle\hat a^\dagger\hat a\rangle - |\langle\hat a\rangle|^2$ (`fluctuation_share_from_rdm`).

# %%
from ultrafastq.qedhhg import fluctuation_share_from_rdm
from ultrafastq.qhhg.harmonic_state import HarmonicState

res5 = series[5][1]
hs = HarmonicState.from_harmonic_mode_qed(res5, (3, 5))
ent = hs.entanglement(0, 1)
psi = res5["photon_state"]
print(f"conditioned photon state: g2_33 = {hs.g2(0):.3g}, g2_55 = {hs.g2(1):.3g}, g2_35 = {hs.g2(0, 1):.4g}, "
      f"R = {hs.cauchy_schwarz_ratio(0, 1):.4f}")
print(f"exact log-negativity {ent['log_negativity']:.3e} ({ent['method']}); entangled: {ent['entangled']}")
print(f"pair amplitude |psi_11| = {abs(psi[1, 1]):.2e} against |psi_10 psi_01| / |psi_00| = "
      f"{abs(psi[1, 0] * psi[0, 1] / psi[0, 0]):.2e}")
neg_by_cut = {}
for fock in (2, 3, 5):
    neg_by_cut[fock] = HarmonicState.from_harmonic_mode_qed(series[fock][1], (3, 5)).entanglement(0, 1)["log_negativity"]
print("log-negativity against the Fock cutoff:", {k: f"{v:.3e}" for k, v in neg_by_cut.items()})
share = fluctuation_share_from_rdm(res5["photon_rdm"])
for k, q in (("mode1", 3), ("mode2", 5)):
    print(f"H{q}: {share[k]['n']:.3e} photons, of which {100 * share[k]['share']:.1f} % from dipole fluctuations")

# %% [markdown]
# ## 5. The focal average
#
# A real beam illuminates atoms at many intensities. The reference averages the photon state over the focal
# distribution $g(I) = 1/[I\ln(I_0/I_{\min})]$, uniform in $\ln I$ (`focal_weights`, `log_intensity_grid`), with
# $I_{\min} = 3.2\times10^{13}$ W/cm². The moments of the mixed state are averaged, so its $R$ is not the average of
# the single-intensity values. Three intensities with five quanta per mode keep the run short; the conclusion, $R < 1$,
# holds at each of them.

# %%
from ultrafastq.qedhhg import focal_average, focal_weights, log_intensity_grid

inten = log_intensity_grid(2e14, 0.32e14, 3)
t0 = time.perf_counter()
focal_obs = [run(intensity=float(I), fock=5)[0] for I in inten]
av = focal_average(focal_obs, inten)
print(f"three intensities, five quanta: {time.perf_counter() - t0:.0f} s")
for I, o, wgt in zip(inten, focal_obs, focal_weights(inten)):
    print(f"I = {I:.3g} W/cm^2 (weight {wgt:.3f}): n_3 = {o['n1']:.3e}, R = {o['R']:.4f}")
print(f"focal-averaged state: R = {av['R']:.4f}; plain mean of the R values {np.mean([o['R'] for o in focal_obs]):.4f}")

fig, ax = plt.subplots()
ax.semilogx(inten, [o["R"] for o in focal_obs], "o-", label="single intensity (five quanta)")
ax.axhline(av["R"], color="C1", ls="--", label="focal-averaged state")
ax.axhline(1.0, color="k", ls=":", label="Cauchy-Schwarz bound")
ax.set(xlabel="peak intensity (W/cm$^2$)", ylabel=r"$R_{35}$", ylim=(0, 1.2),
       title="Inter-harmonic Cauchy-Schwarz ratio (no violation)")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 6. The cylindrical atom
#
# The one-dimensional soft-core atom over-ionizes: compared with the three-dimensional time-dependent Schrödinger
# equation (TDSE) of hydrogen it ionizes 2-12
# times more and misses the plateau peaks by 5-6 dB. A linearly polarized field conserves the magnetic quantum number
# of an s state, so the three-dimensional problem reduces to two cylindrical coordinates $(\rho, z)$, exactly for
# $m = 0$ (`qedhhg.cylindrical`). The core parameter of the potential $-1/\sqrt{\rho^2 + z^2 + a^2}$ is set so that
# the grid's ground state has $I_p = 0.5$ exactly. The validation suite stores the comparison with the 3D TDSE code
# Qprop for the library's eight-cycle pulse (record `cylindrical_electron`); here a small grid runs a two-cycle pulse.
# `CylindricalHarmonicQED` couples the same electron to two quantized harmonics; its runs need the record's larger
# grid and more quanta per mode, beyond a tutorial's budget.

# %%
import json
from importlib.resources import files

from ultrafastq.qedhhg.cylindrical import CylindricalAtom, CylindricalGrid, sin2_pulse

cyl = CylindricalAtom(CylindricalGrid(rho_max=30.0, z_max=40.0, spacing=0.4, absorber_width=10.0))
gs = cyl.ground_state()
print(f"grid {cyl.grid.n_rho} x {cyl.grid.n_z}: core a = {gs['core']:.5f}, E_0 = {gs['energy']:.10f}, <r> = {gs['mean_radius']:.4f}")
pulse = sin2_pulse(1e14, 0.057, 2.0)
out = cyl.propagate(pulse, pulse.duration, dt=0.05)
print(f"two cycles at 1e14 W/cm^2: ionization {out['ionization']:.5f}, ground-state population {out['ground_population']:.5f}")

stored = json.loads(files("ultrafastq.benchmarks.data").joinpath("cylindrical_electron.json").read_text())
print("\nstored comparison with the 3D TDSE (eight cycles, rho <= 50, |z| <= 80, spacing 0.25):")
for row in stored["electron_h0.25"]:
    print(f"  {row['I_wcm2']:.1e} W/cm^2: ionization {row['ionization']:.4f} against 3D {row['ionization_3d']:.4f} "
          f"(ratio {row['ionization_ratio']:.3f}; the 1D atom {row['ionization_1d_ratio']:.1f}x)")

# %% [markdown]
# The cylindrical atom of this section as its card: the $(\rho, z)$ grid with its absorbing mask, and the core
# parameter fitted so that the grid's ground state has $I_p = 0.5$ exactly.

# %%
viz.draw(cyl)

# %% [markdown]
# ## Checks
#
# The stationary start; the drive against the vacuum and the $\lambda^2$ scaling; the bunching and its fall with
# intensity; the convergence of $R$ below one in the Fock cutoff (the recorded finding) with stable photon numbers; the
# exact entanglement; the focal average as a mixture; and the cylindrical atom's exact ionization potential with the
# stored agreement with 3D.

# %%
assert residual["spectral, two modes"] < 1e-12 < 1e-3 < residual["finite differences, one mode"]
assert 0.9999 < overlap < 1.0
assert driven["n1"] / dark["n1"] > 1e5 and driven["n2"] > 0
assert abs(scaling - 1) < 0.05
assert driven["g2_12"] > 1e3 and hot["g2_12"] < driven["g2_12"]
assert series[2][0]["R"] > 1.2 * series[3][0]["R"] and abs(series[5][0]["R"] / series[3][0]["R"] - 1) < 0.05
assert R_conv < 1.0 and all(o["R"] < 1.0 for o in focal_obs)
assert abs(series[5][0]["n1"] / series[3][0]["n1"] - 1) < 0.01 and max(fock_tail_weights(res5["photon_state"])) < 1e-10
assert ent["entangled"] and ent["log_negativity"] > 0 and abs(neg_by_cut[5] / neg_by_cut[3] - 1) < 0.05
assert abs(psi[1, 1]) > 10 * abs(psi[1, 0] * psi[0, 1] / psi[0, 0])
assert abs(np.sum(focal_weights(inten)) - 1) < 1e-12 and min(o["R"] for o in focal_obs) <= av["R"] <= max(o["R"] for o in focal_obs)
assert abs(gs["energy"] + 0.5) < 1e-8 and 0 < out["ionization"] < 0.05
assert all(abs(r["ionization_ratio"] - 1) < 0.05 for r in stored["electron_h0.25"])
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `HarmonicModeQED` propagates one electron and two quantized harmonics from the stationary ground state of release
#   2.28.0; the drive fills the modes, with photon numbers proportional to $\lambda^2$.
# - The harmonics are strongly bunched with each other and weakly entangled (exact log-negativity of order
#   $10^{-4}$), but the Cauchy-Schwarz ratio converges below one: the reference's violation is not reproduced, a
#   recorded finding.
# - Two quanta per mode overestimate $R$: correlation measures need a converged Fock cutoff.
# - The cylindrical atom is exact in 3D for $m = 0$ and agrees with a 3D TDSE code on the ionization.
# - Next: many harmonic modes at once, as a matrix-product state ([2.7](07_mode_chain_mps.ipynb)).
