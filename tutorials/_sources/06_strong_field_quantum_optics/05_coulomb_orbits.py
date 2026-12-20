# %% [markdown]
# The SFA lets the photoelectron move in the laser field alone, as a plane wave. The ion's Coulomb field, $-Z/r$, bends
# the slow electrons, focuses them towards the polarization axis, captures some of them into Rydberg states and shifts
# the phases with which the orbits interfere. `ultrafastq.strong_field.orbits` keeps the first step of the SFA
# (tunnelling at its saddle, or its quasi-static limit) and replaces the plane waves by classical orbits in the laser
# field plus the ionic potential, each carrying its semiclassical phase:
#
# - the **semiclassical two-step model** (SCTS; Shvetsov-Shilovski et al., PRA 94, 013415 (2016)): an ensemble of
#   orbits with tunnelling weights, binned incoherently (classical trajectory Monte Carlo) or coherently with the phase
#   $\Phi = -\mathbf v_0\cdot\mathbf r_0 + I_p t_0 - \int[\tfrac12 v^2 + V - \mathbf r\cdot\nabla V]\,dt$ (plus the
#   Kepler asymptote);
# - **Coulomb quantum orbits** (CQSFA; Lai et al., PRA 92, 043407 (2015); Maxwell et al., PRA 96, 023420 (2017)): for
#   each final momentum, the orbits that reach it, found by a Newton solve, with their stability prefactor and Maslov
#   index.
#
# **You will learn**
# - how to run SCTS ensembles with and without the ion, and what the Coulomb field does to the momentum distribution;
# - how to compute Coulomb quantum orbits, whose coherent sum carries the interference, check with the library that
#   their seed grid is fine enough, and compare them with the SFA and the ADK Coulomb factor;
# - the documented domain of these models.
#
# Library modules used: `ultrafastq.strong_field.orbits`, `ultrafastq.viz`.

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
# ## 1. The pulse and the ensemble without the ion
#
# `Sin2Pulse(E0, omega, n_cycles)` is the library's $\sin^2$ field pulse (the field of the 3D TDSE's
# `LibraryPulse`), continued to complex times in closed form. Hydrogen, 800 nm, $10^{14}$ W/cm², four cycles: the
# configuration of the library's orbit records. `scts_ensemble(pulse, Ip, n_traj, potential=..., initial="adk")`
# draws birth times and transverse velocities with the quasi-static tunnelling weights
# $w = e^{-2\kappa^3/3F}e^{-\kappa v_\perp^2/F}$, starts each electron at the tunnel exit $I_p/F$ and integrates it
# (DOP853 with step control, a compiled kernel when numba is present). Without the ion ($Z = 0$) every orbit must end
# at the simple-man drift momentum $\mathbf v_0 - A(t_0)\hat z$, with a unit stability determinant, no focal points,
# and the SFA action as its phase.

# %%
from ultrafastq.strong_field.orbits import Sin2Pulse, coulomb_potential, scts_ensemble

Ip = 0.5
pulse = Sin2Pulse(np.sqrt(1e14 / 3.50944758e16), 0.057, 4)
print(f"Up = {pulse.Up:.3f} a.u., pulse length {pulse.t_end:.0f} a.u.")

# %% [markdown]
# The pulse as its card: the peak intensity and the wavelength set (ω = 0.057 a.u. is 799.4 nm), four cycles, a
# cosine carrier and linear polarization, with $U_p$ and the pulse length computed and $E_z(t)$ drawn.

# %%
viz.draw(pulse)

# %% [markdown]
# The beamline of [6.4](04_sfa_photoelectrons.ipynb) with this notebook's atom: the pulse on hydrogen, drawn as an
# element that `scts_ensemble` models (and `coulomb_quantum_orbits` in section 3) with the ion's Coulomb potential,
# before the electron spectrometer that records the final momenta.

# %%
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer

atom = viz.modelled("hydrogen atom", by="ultrafastq.strong_field.orbits.scts_ensemble", glyph="atom", takes=("driver",),
                    gives=("electron",), Ip="0.5 a.u. (13.6 eV)", potential="Coulomb, Z = 1")
viz.setup(pulse, atom, ElectronSpectrometer())

# %%
free = scts_ensemble(pulse, Ip, 40000, potential=coulomb_potential(0.0), initial="adk", prefactor=True,
                     rng=np.random.default_rng(1))
g = free["good"]
drift = np.stack([free["v0"][:, 0], free["v0"][:, 1] - pulse.Az(free["t0"])], axis=1)   # (p_x, p_z)
p, t0 = free["p"][g], free["t0"][g]
S_sfa = (0.5 * np.sum(p**2, axis=1) + Ip) * t0 + p[:, 1] * pulse.alpha_z(t0) + 0.5 * pulse.intA2(t0)
dev_drift = float(np.max(np.abs(free["p"][g] - drift[g])))
dev_phase = float(np.max(np.abs(free["phase"][g] - S_sfa)))
dev_J = float(np.max(np.abs(free["J3D"][g] - 1)))
print(f"{g.sum()} of {g.size} orbits leave; |p - simple-man drift| <= {dev_drift:.1e}, |J - 1| <= {dev_J:.1e}, "
      f"Maslov indices all zero: {bool(np.all(free['nu'][g] == 0))}, |phase - SFA action| <= {dev_phase:.1e}")

# %% [markdown]
# ## 2. What the ion does
#
# The same ensemble with the Coulomb potential of hydrogen (same seed, so the same starts). About a third of the
# electrons never leave: the field slows them near the ion and they end bound (frustrated tunnelling into Rydberg
# states). The others are focused towards the polarization axis (a smaller transverse momentum) and pushed along it:
# the ion's attraction acts mostly on the electrons born near a crest, which leave slowly in one direction, so the
# momentum distribution of a short pulse becomes asymmetric.

# %%
ion = scts_ensemble(pulse, Ip, 40000, potential=coulomb_potential(1.0), initial="adk", rng=np.random.default_rng(1))
stats = {}
for name, ens in (("no ion", free), ("with the ion", ion)):
    gg = ens["good"]
    w, pp = ens["weight"][gg], ens["p"][gg]
    stats[name] = {"bound": float(ens["bound"].mean()), "perp": float(np.sum(w * np.abs(pp[:, 0])) / np.sum(w)),
                   "par": float(np.sum(w * pp[:, 1]) / np.sum(w))}
    print(f"{name:13s}: bound fraction {stats[name]['bound']:.3f}, weighted <|p_perp|> = {stats[name]['perp']:.3f}, "
          f"<p_par> = {stats[name]['par']:+.3f} a.u.")

# %% [markdown]
# The same two ensembles as the `coulomb_orbits` view draws them, on 1,000 orbits of its own (the runs above have
# 40,000) with the same births with and without the ion: the final momentum along the field against the birth time,
# where without the ion every orbit lies on the drift $-A(t_0)$, and the momentum the ion's field adds to each
# orbit. Of the 1,000, 321 end bound and are not drawn. The badge reads "outside validity": its check, the Keldysh
# parameter γ = 1.07 of 800 nm and $10^{14}$ W/cm², lies just above the tunnelling regime that the quasi-static
# births assume (at 1600 nm, the view's default, γ = 0.53); the notebook keeps the configuration of the library's
# orbit records.

# %%
viz.mechanism(name="coulomb_orbits", intensity_wcm2=1e14, omega=pulse.omega, Ip=Ip, n_cycles=pulse.n_cycles,
              n_traj=1000)

# %% [markdown]
# `momentum_map` bins an ensemble on $(p_\parallel, p_\perp)$ as a density per $d^3p$ (planar orbits are folded,
# $p_\perp = |p_x|$, with the measure of the rings they represent). `mode="incoherent"` is the classical density;
# `mode="coherent"` sums the complex weights $\sqrt w\,e^{i\Phi}$ of the orbits in each bin before squaring (the SCTS
# sum, whose phases section 1 checked against the SFA action) and `mode="semiclassical"` adds the stability prefactor
# (`prefactor=True` in the ensemble). A coherent map needs many more orbits than the classical one before each bin's
# interference converges, so here we show the classical maps and take the interference from the quantum orbits of
# section 3.

# %%
from ultrafastq.strong_field.orbits import momentum_map

par_edges, perp_edges = np.linspace(-1.2, 1.2, 97), np.linspace(0.0, 0.8, 33)
maps = {name: momentum_map(ens, par_edges, perp_edges, mode="incoherent") for name, ens in (("no ion", free), ("with the ion", ion))}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
top = max(np.nanmax(m["map"]) for m in maps.values())
for ax, (name, m) in zip(axes, maps.items()):
    im = ax.pcolormesh(m["p_par"], m["p_perp"], np.log10(np.maximum(m["map"].T, 1e-30) / top), vmin=-4, vmax=0,
                       shading="nearest", cmap="magma")
    ax.set(title=f"SCTS, incoherent, {name}", xlabel="$p_\\parallel$ (a.u.)")
    ax.grid(False)
axes[0].set_ylabel("$p_\\perp$ (a.u.)")
cbar = fig.colorbar(im, ax=axes, label="log$_{10}$ density (normalized)")

# %% [markdown]
# ## 3. Coulomb quantum orbits
#
# `coulomb_quantum_orbits(pulse, Ip, p_par, p_perp, potential=...)` finds, for each final momentum, every orbit of every
# half-cycle family that reaches it: a forward map of each family on an `n_t0` x `n_pperp` grid of starts seeds a damped
# Newton solve. Each orbit carries the saddle-point SFA prefactor, the Coulomb-corrected complex action, the stability
# factor $|J|^{-1/2}$ and the Maslov phase; `r_min_cut` leaves out hard recollisions (the rescattering plateau, which
# these models do not describe). The orbit types 1-4 of Maxwell et al. classify the starts.
#
# The orbit search is only as good as its seeds: where the forward map folds, several orbits reach the same momentum
# and a coarse grid of starts misses some of them, while every orbit it does find converges. `seed_check=True`
# repeats the search on a grid refined by 1.5 in both directions and reports, for each momentum, whether the orbits
# and the amplitude stayed the same (`seed_converged`, the amplitude within $10^{-3}$) and by how much the amplitude
# moved (`seed_change`). Along a cut at $p_\perp = 0.15$ a.u., with 24 x 24 starts per family against 36 x 36:

# %%
from ultrafastq.strong_field.orbits import coulomb_quantum_orbits, sfa_saddle_amplitudes

pz = np.linspace(-1.2, 1.2, 49)
px = np.full_like(pz, 0.15)
spa = sfa_saddle_amplitudes(pulse, Ip, pz, px)
cq = coulomb_quantum_orbits(pulse, Ip, pz, px, potential=1.0, n_t0=24, n_pperp=24, r_min_cut=1.0, seed_check=True)
ok = cq["seed_converged"]
types = sorted(set(cq["type"].tolist()))
print(f"{cq['target'].size} orbits for {pz.size} momenta, orbit types {types}, largest Newton residual {np.max(cq['residual']):.1e}")
print(f"seed grid converged at {ok.sum()} of {pz.size} momenta: |p_par| >= {np.abs(pz[ok]).min():.2f} a.u.; "
      f"elsewhere the amplitude moves by up to {np.max(cq['seed_change'][~ok]):.1f} times itself")

cq0 = coulomb_quantum_orbits(pulse, Ip, pz, px, potential=coulomb_potential(0.0), n_t0=24, n_pperp=24)
dev_identity = float(np.max(np.abs(cq0["M"] / spa["M"] - 1)))
print(f"with Z = 0 the quantum orbits reproduce the saddle-point SFA on the whole cut: largest relative deviation {dev_identity:.1e}")
neg, pos = ok & (pz < 0), ok & (pz > 0)
ratio_sfa = float(np.sum(np.abs(spa["M"][neg]) ** 2) / np.sum(np.abs(spa["M"][pos]) ** 2))
ratio_cq = float(np.sum(np.abs(cq["M"][neg]) ** 2) / np.sum(np.abs(cq["M"][pos]) ** 2))
print(f"backward over forward yield where the seeds converged: SFA {ratio_sfa:.3f}, Coulomb quantum orbits {ratio_cq:.3f}")

fig, ax = plt.subplots()
norm_s, norm_c = np.max(np.abs(spa["M"]) ** 2), np.max(np.abs(cq["M"][ok]) ** 2)
ax.semilogy(pz, np.abs(spa["M"]) ** 2 / norm_s, "k--", lw=1, label="saddle-point SFA")
for sel in (neg, pos):
    ax.semilogy(pz[sel], np.abs(cq["M"][sel]) ** 2 / norm_c, "C3-o", ms=3, label="Coulomb quantum orbits" if sel is neg else None)
ax.semilogy(pz[~ok], np.abs(cq["M"][~ok]) ** 2 / norm_c, "o", ms=3, mfc="none", color="0.5", label="seed grid not converged")
ax.set(xlim=(-1.25, 1.25), xlabel="$p_\\parallel$ (a.u.) at $p_\\perp$ = 0.15", ylabel="$|M|^2$ (normalized)",
       title="hydrogen, 800 nm, 1e14 W/cm$^2$, 4 cycles")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The two curves are normalized separately. The fast electrons are converged; for the slow ones, which pass near the
# ion where the forward map folds, the finer grid finds other orbits and the amplitude moves by up to several times
# itself: those points (grey) need a finer grid still, which the same check would test. For this pulse (a whole number
# of cycles, cosine carrier) the field is symmetric about the centre of the pulse and the vector potential
# antisymmetric, so the SFA yields at $p_\parallel$ and $-p_\parallel$ are equal. On the converged segments the ion fills
# in the interference minimum near $|p_\parallel| \approx 0.8$ a.u. and moves it outwards, makes the yield fall more
# slowly towards large momenta, and breaks the forward-backward symmetry.
#
# ## 4. The tunnelling step: the Coulomb factor of the ADK rate
#
# Under the barrier the quantum orbits integrate the Coulomb potential along the complex path of the electron.
# In a constant field $F$ that integral must give the Coulomb factor $(2\kappa^3/F)^{Z/\kappa}$ of the ADK rate.
# `subbarrier_coulomb` takes any field object with `Az` and `alpha_z`; a static field is three lines:

# %%
from ultrafastq.strong_field.orbits import subbarrier_coulomb


class StaticField:
    """A constant field F along z: A_z = -F t and alpha_z = int A_z = -F t^2 / 2, for complex t."""

    def __init__(self, F):
        self.F = F

    def Az(self, t):
        return -self.F * np.asarray(t)

    def alpha_z(self, t):
        return -0.5 * self.F * np.asarray(t) ** 2


adk_dev = {}
for ip_, Z, F in ((0.5, 1.0, 0.05), (0.9036, 1.0, 0.08), (0.5792, 2.0, 0.04)):
    kappa = np.sqrt(2 * ip_)
    C = subbarrier_coulomb(StaticField(F), np.array([10.0 + 1j * kappa / F]), 0.0, F * 10.0, ip_, Z)
    adk_dev[(ip_, Z, F)] = float(abs(np.exp(1j * C[0]) / (2 * kappa**3 / F) ** (Z / kappa) - 1))
    print(f"Ip = {ip_}, Z = {Z:g}, F = {F}: exp(i C) / (2 kappa^3/F)^(Z/kappa) - 1 = {adk_dev[(ip_, Z, F)]:.1e}")

# %% [markdown]
# ## 5. The domain of these models
#
# The closed forms above test the machinery; how close the models come to the full answer was measured against the
# library's 3D TDSE for hydrogen with the full Coulomb tail (validation records `engines_orbits`,
# `coulomb_orbits_against_3d`): the Coulomb quantum orbits meet two of the three measures of the 3D momentum map (Hellinger
# distance 0.23 against the 0.2 asked; the uniform sum at the fold caustics, `caustics="uniform"`, leaves it unchanged),
# and the coherent SCTS map stays far from it (Hellinger distance 0.49). Use these models for the mechanisms (Coulomb
# focusing, the asymmetry, the interference structures and their origin in families of orbits), and the 3D TDSE for
# quantitative maps ([Chapter 10](../10_atoms_and_molecules/README.md)).
#
# ## Checks
#
# Without the ion the SCTS orbits reproduce the simple-man drift, a unit Jacobian, no focal points and the SFA action;
# the ion captures part of the electrons, focuses the rest (smaller transverse momentum) and makes the distribution
# asymmetric; the seed check finds the Coulomb quantum orbits converged for the fast electrons of the cut and flags the
# slow ones; with $Z = 0$ they equal the saddle-point SFA, whose yields are forward-backward symmetric, and with the ion
# they are not; the sub-barrier Coulomb integral equals the ADK Coulomb factor.

# %%
assert dev_drift < 1e-8 and dev_J < 1e-9 and dev_phase < 1e-5 and bool(np.all(free["nu"][g] == 0))
assert stats["no ion"]["bound"] == 0.0 and stats["with the ion"]["bound"] > 0.1
assert stats["with the ion"]["perp"] < 0.9 * stats["no ion"]["perp"]
assert abs(stats["no ion"]["par"]) < 0.02 and abs(stats["with the ion"]["par"]) > 0.05
assert dev_identity < 1e-6
assert set(types) <= {1, 2, 3, 4} and np.max(cq["residual"]) < 1e-8
assert ok[np.abs(pz) >= 0.6].all() and not ok[np.abs(pz) < 0.5].any() and np.all(cq["seed_change"][ok] <= 1e-3)
assert abs(ratio_sfa - 1) < 1e-3 and abs(ratio_cq - 1) > 0.02
assert max(adk_dev.values()) < 1e-10
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `scts_ensemble` and `momentum_map` give classical photoelectron maps with any central potential
#   (`coulomb_potential`, `tong_lin_potential` for the noble gases, truncated potentials); a coherent SCTS map needs
#   many more orbits per bin.
# - `coulomb_quantum_orbits` gives the orbit-resolved Coulomb-corrected amplitudes, with `caustics="uniform"` at folds;
#   `seed_check=True` tells, momentum by momentum, whether its seed grid was fine enough.
# - Both reduce to the SFA without the ion; neither replaces the 3D TDSE for quantitative maps.
# - Next: a full solution of the Schrödinger equation in one dimension (6.6).
