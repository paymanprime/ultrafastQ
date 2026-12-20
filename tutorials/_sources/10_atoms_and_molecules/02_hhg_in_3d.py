# %% [markdown]
# An electron tunnels out near a crest of the laser field, is driven away and back, and recombines with its parent
# ion, emitting a photon of energy up to $I_p + 3.17\,U_p$ (the three-step model; $U_p = E_0^2/4\omega^2$ is the
# ponderomotive energy). The strong-field approximation (SFA, [chapter 6](../06_strong_field_quantum_optics/README.md))
# builds the spectrum from that picture. The 3D time-dependent Schrödinger equation (TDSE) needs no picture: it
# propagates the electron in the full Coulomb potential, and the harmonic spectrum is the Fourier transform of the
# dipole acceleration, by Ehrenfest's theorem
#
# $$a(t) = \frac{d^2\langle z\rangle}{dt^2} = -\Big\langle \cos\theta\, \frac{dV}{dr}\Big\rangle - E(t),
# \qquad S(\omega) \propto |\tilde a(\omega)|^2 .$$
#
# This notebook runs hydrogen at 800 nm and $10^{14}$ W/cm² (eight cycles, the library's $\sin^2$ pulse) through the
# medium `media.TDSEAtom3D`, the interface the ensemble and propagation layers of the library consume, and compares
# the result with the Qprop run stored in the validation records.
#
# **You will learn**
# - the grid rules of the strong-field runs (`auto_grid`) and how to pass a reduced grid of your own;
# - what the medium's `response` returns: spectrum, ionization, depletion, the output-sampling headroom;
# - two measures of the cutoff (the plateau's knee and the $-25$ dB end) against $I_p + 3.17U_p$;
# - how close a reduced grid comes to the converged reference (depletion within 0.1 %).
#
# Library modules used: `ultrafastq.media.tdse3d`, `ultrafastq.tdse3d` (`rules`), `ultrafastq.numerics.spectra`,
# `ultrafastq.semiclassical.sfa`, `ultrafastq.theory.laws`, `ultrafastq.benchmarks.runner`, `ultrafastq.viz`.

# %%
import json
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.media import TDSEAtom3D
from ultrafastq.tdse3d import Coulomb, auto_grid
from ultrafastq.numerics.spectra import cutoff_order, plateau_level_db
from ultrafastq.semiclassical.sfa import spectrum_cutoff
from ultrafastq.theory.laws import get_law
from ultrafastq.utils import HARTREE_EV, intensity_wcm2_to_E0_au, keldysh_gamma
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The scales and the grid rules
#
# At $I = 10^{14}$ W/cm² and $\omega = 0.057$ a.u. (800 nm) the field amplitude is $E_0 = 0.0534$ a.u. and the
# electron's excursion $\alpha = E_0/\omega^2 \approx 16$ bohr. The Keldysh parameter
# $\gamma = \omega\sqrt{2I_p}/E_0 = 1.07$ puts hydrogen between the multiphoton and the tunnelling regimes: the
# scaling law `three_step_cutoff` of `theory.laws` is stated for $\gamma < 1$ and refuses to evaluate here, so in
# what follows $I_p + 3.17U_p$ serves as a guide, not as a prediction. The TDSE has no such limit.
#
# `auto_grid` returns the grid that the Qprop campaigns found converged in this intensity band (plan Appendix C):
# partial waves up to $l_{\max} = 60$, spacing 0.1 bohr, the absorber from 100 bohr over 100 bohr, time step 0.05 a.u.
# That run takes about two minutes on one core. Here we keep the spacing and the step and reduce $l_{\max}$ to 40 and
# the absorber's width to 50 bohr, which brings it to about a minute.

# %%
I_wcm2, omega, n_cycles = 1e14, 0.057, 8.0
E0 = intensity_wcm2_to_E0_au(I_wcm2)
Up = E0**2 / (4 * omega**2)
N_c = cutoff_order(I_wcm2, omega=omega, Ip=0.5)
gamma = keldysh_gamma(0.5, E0, omega)
print(f"E0 = {E0:.4f} a.u., Up = {Up:.4f} a.u. ({Up * HARTREE_EV:.2f} eV), excursion E0/w^2 = {E0 / omega**2:.1f} bohr")
print(f"three-step cutoff N_c = (Ip + 3.17 Up)/w = {N_c:.2f}; Keldysh gamma = {gamma:.2f}")
try:                                   # the law objects of theory.laws know their domains
    get_law("three_step_cutoff")(Ip=0.5, omega=omega, intensity_wcm2=I_wcm2)
except ValueError as refusal:
    print("theory.laws refuses:", refusal)
production = auto_grid(I_wcm2, omega)
print("production grid (auto_grid):", {k: production[k] for k in ("l_max", "dr", "r_abs", "width", "dt", "verified")})
grid = {"l_max": 40, "dr": 0.1, "r_abs": 100.0, "width": 50.0, "dt": 0.05}
print("this notebook's grid:        ", grid)

# %% [markdown]
# The run of §2 as a setup: a coherent driver at 800 nm and $10^{14}$ W/cm² for eight cycles (the values the
# medium's `response` takes, printed as set) on hydrogen as the 3D medium `TDSEAtom3D`, in the length gauge on this
# notebook's grid ($l_{\max} = 40$, 0.1 bohr, the absorber from 100 bohr over 50 bohr).

# %%
from ultrafastq.drivers import CoherentDriver

viz.setup(CoherentDriver(), TDSEAtom3D(Coulomb(1.0), gauge="length", grid=grid),
          run=dict(E0=E0, omega=omega, n_cycles=n_cycles))

# %% [markdown]
# The three steps at these scales, as the `three_step` view draws them for the same atom: tunnelling through the
# field-bent Coulomb barrier, the classical excursion and the return energies, with the cutoff $I_p + 3.17U_p$. Its
# badge, ✕ outside validity, names the regime: at $\gamma = 1.07$ hydrogen lies outside the tunnelling domain
# ($\gamma < 1$) of the classical model, between multiphoton and tunnelling ionization, where, as §1 says, the
# classical picture is a guide and not a prediction.

# %%
viz.mechanism(TDSEAtom3D(Coulomb(1.0), gauge="length", grid=grid), "three_step", intensity_wcm2=I_wcm2, omega=omega)

# %% [markdown]
# ## 2. One response of the 3D medium
#
# `TDSEAtom3D(potential, gauge, grid)` is hydrogen (a `Coulomb` potential) by default. `response(E0, omega,
# n_cycles)` builds the library's pulse $E(t) = E_0 \sin^2(\pi t/\tau)\cos\omega t$, runs `tdse3d.TDSE3D` in the
# length gauge, and returns the spectrum with the populations. The output is sampled at
# $\max(400,\ 2.6(N_c + 30))$ points per cycle (`pts_per_cycle="auto"`), so the Nyquist order lies well beyond the
# cutoff; `headroom` reports that check.

# %%
medium = TDSEAtom3D(Coulomb(1.0), gauge="length", grid=grid)
t0 = time.perf_counter()
resp = medium.response(E0, omega, n_cycles=n_cycles)
runtime = time.perf_counter() - t0
print(f"run time {runtime:.0f} s on one thread")
print("keys:", ", ".join(sorted(resp)))
print(f"ground-state depletion {resp['ground_state_depletion']:.6f}; ionization (1 - bound) "
      f"{resp['ionization_fraction']:.6f}; norm left on the grid {resp['norm'][-1]:.6f}")
print(f"output sampling: {resp['headroom']['pts_per_cycle']} per cycle, Nyquist order {resp['nyquist_order']:.0f}, "
      f"headroom ok: {resp['headroom']['ok']}")
print("provenance:", resp["provenance"])

# %% [markdown]
# The field and the dipole acceleration over the pulse: the acceleration follows the field (the bound electron's
# polarization) and carries the bursts of recombining electrons on top of it, twice per cycle.

# %%
t, acc, field = resp["t"], resp["acceleration"], resp["field"]
T0 = 2 * np.pi / omega
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 4.2))
ax1.plot(t / T0, field, lw=0.8)
ax1.set(ylabel="E(t) (a.u.)", title="Hydrogen, 800 nm, 1e14 W/cm$^2$, 8 cycles")
ax2.plot(t / T0, acc, lw=0.5, color="C1")
ax2.set(xlabel="time (optical cycles)", ylabel="a(t) (a.u.)")
fig.tight_layout()

# %% [markdown]
# ## 3. The spectrum and its cutoff
#
# Two operational measures of the cutoff, both from `semiclassical.sfa.spectrum_cutoff`: the **knee**, where a
# two-segment fit puts the end of the plateau, and the **$-25$ dB end**, where the smoothed spectrum falls 25 dB
# below the plateau's median and stays there (the measure of the library's stored rows and of the long runs, a few
# orders beyond the knee, since the fall-off is gradual). `plateau_level_db` is the plateau level of the same rows.
# The knee lies about two orders above the three-step value, in the direction of Lewenstein's quantum correction of
# the tunnelling limit ($1.32\,I_p$ in place of $I_p$, which would give H23.8; the law `quantum_cutoff` is stated for
# $I_p/U_p < 2$, and here $I_p/U_p = 2.3$).

# %%
h, S = resp["harmonics"], resp["spectrum"]
knee = spectrum_cutoff(h, S, method="knee", plateau_band=(11.0, N_c))
end = spectrum_cutoff(h, S, plateau_band=(11.0, N_c))
plateau = plateau_level_db(h, S, I_wcm2)
print(f"knee of the plateau: H{knee:.2f} ({knee - N_c:+.2f} orders from the three-step value H{N_c:.2f})")
print(f"-25 dB end: H{end:.2f}; plateau level {plateau:.2f} dB")

# %% [markdown]
# The spectrum as its result view draws it, a typed `Spectrum` of the response (`Spectrum.from_run`) with the two
# cutoffs of this cell, the knee (solid) and the $-25$ dB end (dashed), and the three-step value $I_p + 3.17U_p$
# (dotted), and the setup above as its strip. Its badge, ?, says that the medium's response states no validity of
# its own.

# %%
from ultrafastq.results import Spectrum

viz.draw(Spectrum.from_run({**resp, "cutoff": end, "cutoff_knee": knee, "three_step_cutoff": N_c}),
         setup=viz.setup(CoherentDriver(), medium, run=dict(E0=E0, omega=omega, n_cycles=n_cycles)))

# %% [markdown]
# ## 4. Against the converged reference
#
# The validation records store this very case computed with Qprop 3.2 (velocity gauge, on the converged grid of the
# Qprop campaigns), the reference of the record `tdse3d_native`. The reduced grid of this notebook (two thirds of the
# partial waves, three quarters of the box) reproduces its depletion to a few parts in $10^4$, its $-25$ dB end to a
# hundredth of an order and its plateau to a hundredth of a dB. The record's check holds the library's production
# grid to 1 %, 0.1 order and 0.5 dB; the checks below hold this reduced grid to 0.3 %, 0.3 order and 0.3 dB.

# %%
from ultrafastq.benchmarks.runner import data_path

rows = json.loads(data_path("ultrafastq/benchmarks/data/tdse3d_hydrogen.json").read_text())
ref = [row for row in rows["comparison"] if abs(row["I_wcm2"] - I_wcm2) < 1.0][0]
print("reference:", rows["source"][:120], "...")
dep_dev = resp["ground_state_depletion"] / ref["ground_depletion_3d"] - 1
print(f"depletion  {resp['ground_state_depletion']:.6f} against {ref['ground_depletion_3d']:.6f} ({100 * dep_dev:+.3f} %)")
print(f"-25 dB end H{end:.3f} against H{ref['end_3d']:.3f} ({end - ref['end_3d']:+.3f} order)")
print(f"plateau    {plateau:.3f} dB against {ref['plateau_db']:.3f} dB ({plateau - ref['plateau_db']:+.3f} dB)")

# %% [markdown]
# ## Checks
#
# The reduced run against the stored Qprop row (depletion within 0.3 %, the end within 0.3 order, the plateau within
# 0.3 dB); the knee between the three-step value and the $-25$ dB end; the sampling headroom; and the probability
# balance: the absorber took less than what left the ground state (the rest is bound, excited or still on the grid).

# %%
assert abs(dep_dev) < 3e-3
assert abs(end - ref["end_3d"]) < 0.3 and abs(plateau - ref["plateau_db"]) < 0.3
assert N_c < knee < end
assert resp["headroom"]["ok"] and resp["nyquist_order"] > end + 30
assert 0.0 < 1 - resp["norm"][-1] < resp["ground_state_depletion"]
assert abs(N_c - (0.5 + 3.17 * Up) / omega) < 1e-12
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `TDSEAtom3D` turns the 3D solver into a medium: one call gives the harmonic spectrum, the depletion and the
#   ionization, with its grid, sampling and provenance.
# - The plateau's knee lies two orders above $I_p + 3.17U_p$ at $\gamma = 1.07$; the $-25$ dB end lies a few orders
#   beyond, as in every stored 3D row. The library's scaling laws state their domains and refuse outside them.
# - A reduced grid ($l_{\max} = 40$, box 150 bohr) reproduces the converged depletion within 0.1 %; production runs
#   use `auto_grid` (or `grid="auto"`).
# - Next: the photoelectrons of the same solver (10.3). Quantum light drivers for these media: chapters
#   [1](../01_bright_squeezed_vacuum/README.md) and [2](../02_quantum_hhg/README.md).
